# Storage and Object Stores

Status: steps 1 and 2 below are built. Steps 3 and 4 work and are
experimental. A [syncing writer](../guide/operations.md#bucket-sync-experimental)
keeps its index locally and copies commits to a bucket. A
[direct S3 writer](../guide/operations.md#direct-s3-writer-experimental)
keeps its index in the bucket and needs only local scratch. Read-only
nodes serve bucket snapshots through a cache. Replication followers
currently copy from a writer. This page records the storage plan and the
contract for publication and reads.

## Roadmap

1. Standalone: a node keeps its collections on a local filesystem
   (`--store.backend=fs`) or in RAM (`--store.backend=ram`).
2. Replication: followers copy finished commits from a writer
   ([replication guide](../guide/replication.md)).
3. Object store for durability, and as a source that followers can replicate
   from.
4. The object store as a source that nodes read from, with a local cache over
   it that can cache just needed parts.

The order is the original plan, not a requirement. Work on step 4 can come
first as long as it does not preclude step 3. In practice that means both
steps use the publication contract below.

## Publication contract

Bucket sync and direct S3 writing use the same layout in the store.

- The store has the layout of a data directory: `t/<tenant>/CATALOG`, and
  `t/<tenant>/i/<incarnation>/` with the files of one collection.
- Data files and commit manifests are immutable. Bucket sync preserves their
  local names. An incarnation uses each name for one content, and uploads
  create objects under fresh names.
- Two control objects are overwritten, always by a conditional write against
  the version last read. `STATE` names the current manifest of an incarnation
  and carries a revision. `CATALOG` maps collection names to incarnations.
- A create-only `BUCKET_OWNER` reservation binds the prefix to one writer
  mode and identity before the writer initializes the layout.

With bucket sync, the writer indexes, flushes, merges and commits to local
storage. The background syncer publishes
finished snapshots in order: the files the store does not have yet, then the
manifest, then `STATE`. While a snapshot is being published it is pinned, the
same way a follower's fetch pins it. If the syncer falls behind, it finishes
the snapshot it is on and then moves to the newest one, so snapshots that were
superseded in between are never uploaded. A new collection appears in the
bucket's `CATALOG` once its first snapshot is there, so a name never leads to
missing files. A rename or swap is one `CATALOG` write.

One writer owns a prefix. It claims the `CATALOG` at startup, and each control
write is recorded on local disk before it is sent. When a reply is lost, the
writer reads the object back: it finds its own write, or it repeats it against
the same version. If it finds another writer's, it stops syncing and keeps
serving and accepting local writes.

Remote durability is reported separately from local visibility. Flushes and
commits do not wait for the store. A commit request can ask to wait until the
bucket serves it. That is answered only after a check, later than the publication
of the commit, that this writer still owns the names.

A direct S3 writer claims CATALOG and STATE in the bucket. Segment files can
grow to 5 TiB. Files up to 8 MiB use one create-only PUT. Larger files take
one Begin, one PUT per part, and one create-only Complete, which installs the
final key. The first 1,000 parts are 8 MiB. The next groups of 1,000 use
32, 128 and 512 MiB, and later parts use 768 MiB. An 8 MiB + 1 byte file
takes four requests, as does a 16 MiB file. Retries and proof reads can add
requests. The writer and readers fetch file ranges through their caches.
Local scratch is disposable.

Direct output allocates tails lazily. Independent foreground and bulk flight
windows charge queued and active transfers through retries. The
`s3.merge-tail-bytes` option defaults to 128 MiB and limits concurrent streams
per merge at ordinary part sizes. Node stats expose current and peak tail and
flight bytes. Indexing RAM estimates include retained inverter tails.

`s3.upload-max-age-ms` (900000 by default) schedules an idle inverter flush
from the oldest unfinished Begin. Subsequent batches keep that deadline and a
busy inverter checks it at batch release. A latched upload failure wakes the
same reclaim path immediately. A flush finishes private files. Commit
publishes the manifest and then conditionally advances STATE. A superseded
writer stops accepting writes and cancels its uploads. Snapshot retention
and local file handles defer deletion of retired files.

With staging enabled on a direct writer, merge admission reserves the
physical bytes of the admitted numbered input files from one node
allowance. Automatic and forced merges stage when they fit. When the
allowance is busy, automatic merges defer and forced merges use the cache.
Inputs larger than the usable allowance use the cache. The merge copies and
verifies every input before opening private mmap cores. Live docs, source
blobs, overlays and publication use their existing storage paths. Stage
files are removed after the private cores are closed. A cleanup failure
keeps those bytes charged and reduces the usable allowance until startup
clears private scratch. A cache fallback proceeds even if removal of its
incomplete stage fails.

Restart loads the committed tip and can sweep unreferenced completed files
from older writer epochs. It leaves incomplete multipart uploads to the
bucket's `AbortIncompleteMultipartUpload` lifecycle rule on the writer
prefix. Set the rule to at least one day and longer than the slowest complete
write plus margin. The client needs `s3:AbortMultipartUpload` for live
cancellation. [AWS incomplete-upload lifecycle rules](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpu-abort-incomplete-mpu-lifecycle-config.html).

Segment backlog is uncapped when indexing outpaces the bucket. Takeover
by another node ID and periodic orphan collection are outside the direct
writer's current behavior.

### Deleting from the bucket

The syncer deletes objects that no commit uses, and the trees of collections
that are gone. An object is a candidate if it is in the listing, but not in the
confirmed commit, the newest local one or the writer's own directory. Before
anything is deleted the writer rewrites the control object that covers the
candidates, `STATE` for files and `CATALOG` for trees. The rewrite fails if
another writer took over, and it makes every older conditional write fail, also
one from a restored copy of this writer. Deletion starts a retention window
later, which gives readers time to leave the old commit. Nothing about this is
stored: after a restart, the next listing finds the same objects.

## Catalog ownership

Each tenant's CATALOG records `nodes`, a map from node id to process-lifetime
UUID. If two processes use one id on a store without a node lock, the newer
process replaces its lifetime at startup in every tenant that already mentions
the id, before cleanup or opening writers. The older process's mutations and
STATE claims fail with UNAVAILABLE, and it logs the takeover once per tenant.
A tenant not mentioning the id is stamped lazily: a zombie that first touches a
tenant the replacement never touched holds it until the replacement restarts.
Exclusive startup resets the map to just its current node and lifetime.

## Local STATE publication

A writer installs an immutable manifest before publishing its tip in STATE
against the predecessor's version. A backend certificate from the first
conditional write lets the writer discard the candidate and use a fresh
generation if that write cannot apply. An unknown outcome can be observed and
replayed with the same predecessor and bytes within the backend's budget. Only
one conditional write can apply, and a refused condition leaves read-only
recovery. The writer can confirm a visible candidate by syncing it. If a new
owner retained the tip, confirmation succeeds and the displaced writer stops
admitting updates. A durability barrier failure after possible installation, or during confirmation,
fails the writer and retains the candidate and its dependencies. An outcome
still unknown when the budget runs out leaves the writer usable but blocked:
it retains the candidate, retires no file, and publishes nothing else until a
later publication resumes the same swap (a replay that cannot certify
non-application, since the first request may still land) and settles it. A
resumed swap that installs or observes the candidate makes it the writer's
published state before that publication is assembled.

CATALOG updates and STATE creation, claims, and follower installs can accept
an observed publication after a failed durability barrier if the bytes match
and a subsequent sync succeeds.

## Local storage and the cache

Proposed, not implemented for a writer that keeps a local copy: once a file
is published, its local copy is a cache entry and can be evicted, since it
can be fetched again by name and digest. Local storage on any node would
then hold the files that are not published yet plus a cache of published
files. For log-style data that rolls over to a new collection
periodically, a writer keeps only the collection it is writing, and older
collections are closed and read from the store, so its local storage scales
with recent data rather than total history.

Local storage can be RAM. A RAM-backed writer has no disk at all, and the
store is its durable copy. Data that is not published yet is lost if the
process dies, so commits that must survive a crash wait for remote
durability.

## Remote readers and retention

Superseded commits and their files are kept for X from local publication of
their successor, after its STATE tip is installed. Holds use a steady clock;
commit timestamps and publication stalls do not shorten the window. Readers on
other nodes must refresh their view more often than X. `--store.retention-ms`
sets X: by default 0 on exclusive stores and 5 minutes on shared stores.
A new writer holds every older manifest and its files for a full X from startup,
since their supersession times are unknown. If its opening listing has an older
manifest, it holds every unreferenced file of older epochs there, so the older
manifests are not read and the open takes no longer with more of them. Files no
commit ever referenced then wait for the same deadline. Snapshot holds need no
new metadata.

A previously active incarnation also keeps its tree for X after retirement.
The catalog records its retirement wall time after retirement is visible, so
the deadline survives restart and handoff; allow a margin for node clock skew.
Never-active reservations are removed immediately. The assigned node sweeps due
trees at startup and on the HTTP expiry tick. Without HTTP, pending trees wait
for the next startup.

## Reading from the store

`Directory::openFile` returns an `InputFile` image: a RAM allocation, a file
mapping, or an image backed by a cache and a positional `ReadSource`.
`Directory::openSource` opens the immutable source, with its size and identity;
RAM sources retain the allocation and pread sources retain the opened file.
Source operations fill caller-owned destinations and complete independently.
The cache handles residency, concurrent fill sharing and eviction. Each
operation tells its source whether it is advisory and whether it includes
metadata, so a remote source can schedule demand and metadata first. A fill
becomes required when a required read joins it before the cache issues the
next operation. A scope can carry a `ReadContext`: a deadline, a stop token and
counters for the requests and bytes sources spend. A fill passes the context of
the read that started it (or of the first demand to join it as unissued advice)
to its operations and keeps it alive until they complete. The cache enforces
neither the deadline nor the stop token; they tell a remote source when to stop
waiting for connections, admission or retries on a reader's behalf. A source
gives such an op up with `ReadAbandonedError` (the pread source does so for ops
still queued), and a round whose own context still holds reads the slots that
joined that fill again. A search's scopes carry its gRPC call deadline and its
transport's stop token.

The built-in `cache` storage layer is opt-in: `--store.layer=cache` requires
`--store.option cache.bytes=SIZE`. `CacheDirFactory` owns one production range
cache shared by its directory views. It preserves backend ownership and
freshness policy, and sits inside the checked and read-only wrappers. RAM and
FS remain direct without it; shared_fs still uses mmap by default. Cached
views advertise `CACHED` instead of `MEMORY_MAPPED`, preserving `REMOTE` for
shared_fs. Positional sources and atomic publication reads bypass the cache;
checksum verification streams from the source and hands its opened handle to
the later cached image.

Each cached file has one anonymous `MAP_NORESERVE` address reservation the
size of the file, and positional reads fill its chunks in place; a discarded
chunk gives its pages back. Under the default heuristic overcommit the
reservation costs no memory, and cgroup memory limits count only filled pages.
Strict overcommit (`vm.overcommit_memory=2`) and an address space limit
(`RLIMIT_AS`) count the whole reservation, so the open files' sizes must fit
under them. The layer warns at startup when either is set, and a reservation
that fails with ENOMEM names the setting. There is no reservation mode for
strict hosts (one sized to the cache rather than to its files); it can be
added if a deployment needs one.

The cache reserves the source's `queuedBytes` with the bookkeeping for each
new fetch. Before calling completion on any outcome, the source stops
accessing the destination and frees the storage counted in `queuedBytes`.
Completion can reuse the reservation, reissue the range or destroy the fetch.
The FS pread source reports one queue node per cache op. Inline RAM adds zero
bytes.

The cache issues up to the advertised concurrency per file, with at most one
operation outstanding per fetch. The shared FS pread pool uses four workers
(`cache.io-threads`)
and queues ordinary bursts without waiting for a worker slot. It drains
accepted reads and reports stopping as ECANCELED. The S3 source advertises its
whole read limit (`s3.active-transfers`, 64 by default) per file, so a cold
column of 100 one-MiB fetches takes two waves rather than seven. Since one
file can fill every slot, the transport orders what waits for a slot itself:
control requests (an open's HEAD, listings, manifest PUTs) first, then ranged
reads in `ReadServiceQueue` order, by class and then by turns between
`ReadContext`s. A metadata read or a HEAD therefore waits for the next free
slot rather than for every range wave queued ahead of it. A queued read
whose context has expired fails with `ReadAbandonedError` without a request,
and a read promoted by `ReadSource::promote` moves to its required class.

Both queues, the file's queue of fetches in the cache and the pread pool's
queue of operations (`ReadServiceQueue`), serve required metadata first, then
required data, then advice. Within a class each `ReadContext` has a lane and
lanes take turns, so a small read of one request is not queued behind the
hundreds another request has queued: on a 25 ms source with four workers it
waits about one operation instead of about 1.6 s. Advice still takes every
fourth turn while required reads wait, because a required read may join an
advisory operation already issued. A fetch still queued moves up when a
required or metadata read joins it. Ops issued as advice can fill a file's
concurrency while they still wait in the pool behind other advice, so while
advice holds a slot a required read of that file may issue one op beyond it.
When a required read joins an advisory op already issued, the cache asks the
source to `promote` it, and the pread pool moves the op to the required
classes. Otherwise the required read would wait out another request's whole
advice backlog: about ten times its latency on a 25 ms source with four
workers, and thirty times under required load. Advice still queued once its
context has expired is given back unread, since no reader waits on it; the
pread pool runs any operation whose context has expired first, because it
gives the operation up without reading.

Within a round, the cache merges each file's missing runs into one fetch, up
to `cache.max-read-bytes` (4 MiB) or the source's smaller preference, across
gaps of missing chunks. A gap is read through when the merged fetch stays within
`cache.merge-amplification` (1.25) times the bytes it was asked for, or when the gap is no wider than the source's declared
`ReadSource::Shape::gapBytes` (overridden by `cache.merge-gap-bytes`). A ratio
fits a local disk, whose cost is per byte; a remote source pays per request,
so a scattered ask set (every other chunk, say) should be one request rather
than one per run. Gap chunks become resident but unpinned, a gap through a
resident or loading chunk is never read through, and the bytes read through
count in the `gapBytes` stat. The built-in sources declare no gap.

Planners can ask for that width too (`CacheCore::readThroughBytes`, the gap
within the file's fetch size). Retrieval reads a dictionary's block offset
table whole when it is at most 8 KiB or no wider than that gap. The table needs
no ordinal, so it joins the ordinals' wave and a cold returned string takes two
waves (ordinals and table, then the block) rather than three. Without a gap a
larger table is read as the window for each block, in a wave of its own.

Readers name a `ReadPart` by file, extent and `PartKind`, then ask for its whole
range or a checked subrange. Kinds describe structures such as term blocks,
block offsets, the trie, docs and positions; they do not change the bytes or
choose their lifetime. Logical parts and physical cache chunks are separate.
Most readers currently pin whole parts. Postings streams open only when a found
term needs them, and a vector overlay retains its mapped lists for its lifetime.
`Directory::readAll` copies control files into owned bytes, distinguishing a
missing file from an empty one; its operation scopes bound each read to 4 MiB.

Under a request pin ceiling, a conjunction of exact terms whose whole docs
in a segment would not fit what is left of the ceiling reads that segment by
postings group windows: one term's docs and the other terms' group entries in
one wave, then only the groups its docs land in. Unscored, that term is the
rarest and every read is released once decoded; the conjunction's weight
iterates the matches, a sorted doc list per segment, and the terms' streams
stay unbound there. A scored term with term filters is read and bound whole
with its norms, as scoring needs them; the windows give its filters, whose
streams stay unbound, and the matches become the filter domain. Consumers of
one query share its windows. It costs one dependent wait more than whole
reads.

`SegmentCore::slice(part, kind)` returns a direct pointer on RAM and mmap before
consulting a scope. On cached images it requires `currentReadScope`, which
requests and explicit operations bind and propagate through task fan-out.
A missing binding is a logic error. `adjacentSlices` asserts catalog adjacency,
checks one covering extent on direct images and returns a view per part. On
cached images it pins the covering extent once; if cold, one round keeps the
individual part kinds for the reads.

### Held ranges

`ReadView` is a non-owning span. A `ReadScope` retains cached coverage for a
request, an operation or a persistent resource, and releases its pins together.
Re-asking for resident coverage performs no I/O. Copying or destroying a view
does not change ownership. Keep the scope and the file owner alive while using
borrowed views, and join their users before destroying the scope. Direct RAM
and mmap pins allocate no ledger, register nothing and charge no pin account.

Nonempty ranges protect the next 16 readable bytes up to EOF. Addresses are
congruent to their file offsets modulo 16. Writers pad data-only files, and the
catalog follows the data in file 0, so decoder over-reads have backing bytes.
Empty ranges pin nothing. Cached views keep stable addresses for overlapping
asks; a pin protects both the requested bytes and their readable slack.

`ReadScope::tryPin` returns a resident view or a miss and throws on admission
failure. `pin` also fetches missing bytes. A `ReadRound` collects required and
advisory ranges across files and submits them before waiting. `wait()` drains
the required fills, including live fills joined before a planning error, and
settles pins on the owner's thread. Each fetch publishes its outcome at once,
on the thread that brings it to a terminal state, so a completed read never
waits behind the issuer's next source call. Within a slot a planning error takes
precedence, followed by the first failing dependency in extent order and then
any error from settling the pin. Callers inspect
`ok`, `view` and `error`. `adopt()` transfers successful coverage into the scope.
Destroying an unadopted round drops pending protection and releases its pins,
including during exception unwinding. Call `wait()` explicitly to drain. The cache
can continue submitted fills after their owners leave. Advisory reads fill the
cache without charging scope pins. Advice has no result slot. A required slot
that joins an advisory fill receives that fill's error if it fails.
Direct advisory ranges use mmap advice.

`ReadRange::asOnePass()` marks data a reader takes once, in order, and does not
expect back, such as the windows of a flat vector scan. The reader names each
range with `InputFile::finishedReading()` when it is done. A reclaim pass takes
those chunks before the clock looks at any other, oldest first; without pressure
they stay. A chunk whose fill an ordinary read joined, or that one hit since, is
kept like any other; a hit before the cache first runs short may not count. The
hint changes neither results nor the memory bound: fills and pins are charged as
usual, and the cache remembers a fixed number of finished ranges. It concerns
this cache only; layers below it, such as a disk cache, do not see it.

A round captures the caller at its first nonempty cached declaration, including advice.
The caller and the scope are independent borrows. A signaled caller leaves
an unpublished round by throwing RequestInterrupted and dropping all its
unadopted protection, including settled slots. Repeated waits report the
same interruption. The shared fill continues with its cache-owned outcome.
A controlled wait sleeps for up to 32 ms at a time, clipped to its steady
deadline. This bounds extra pin retention while asleep after a stop or
sibling failure. Scheduling and cleanup follow the wake. Completion wakes registered
owners immediately. Independent operations use an unbounded wait.

A search over cached images reads its exact terms in waves. When the first
weight misses, the request projects the reads its remaining queries declare
and resolves them together: routing data, then term blocks, then postings and
norms. Prefixes, string ranges with a bound, and automata with a fixed
beginning or a single value declare their byte bounds, and so do the last
word of a phrase prefix and a fuzzy term with a fixed beginning in ASCII. For an uncached dictionary
window, the planner routes both ends through the trie or term directory. It
retains one contiguous block view and its packed offsets, including the
following block or directory group so the scan can visit its first rejected
term. A held or resident whole dictionary can serve a scan immediately.
Otherwise resident routing selects the blocks. A cold dictionary with a body
of at most 256 KiB can be read whole in the first wave when the read scope
has no pin ceiling for that file.

An unanchored normal DFA with no common suffix declares its immutable plan.
Each cached segment covers live comparison keys using the floors of byte
prefixes in its trie or directory. It keeps the floor of each expanded key,
refines live byte ranges until their floors agree, and widens unfinished
ranges when its routing budget runs out. Each run also keeps two following
blocks, or the next directory group and a further group if that next group
has one block. These blocks cover a ceil landing and the step that can
follow a singleton landing. Overlapping and adjacent pieces are joined.
Past 64 pieces the smallest gaps are closed too. A cover of half
the blocks requests the whole dictionary when the file has no recorded pin
ceiling.

A cover is published by plan identity only after all its views are ready.
The cursor dispatches seeks by each piece's lower comparison key and uses
block ordinals for sequential loads. Every DFA scan starts at its accepted
fixed beginning or the first live byte extension of that beginning, then
uses the usual scan loop. Unrestricted scans, total-transition automata and
unanchored linear walks still read whole dictionaries.

The lists of consecutive terms are adjacent in a docs stream. Once its
dictionary blocks are bound, a scan finds the byte spans of its own lists in
every segment: with two seeks for an interval, and with a bounded walk for the
rest, where only the accepted terms count. Spans less than a cache chunk apart
are joined, and a walk that would be too long uses the extent of its pieces.
The walks of a weight share one allowance, no more than the request has left.
The spans of all segments go out as advice, smallest first, and nothing waits
for them. The cursor pins the spans of a segment when it needs the first list
there, or those of one run at a time under a limit and for an extent. So a
segment that is not read, or whose set the filter cache has, costs no pin and
cannot fail the request. Only an automaton without a fixed beginning still
pins the docs stream of each run, where a large dictionary is held or
resident whole. A lookup of a single list pins that list.

A typo query collects the lists of all the spellings it has chosen and binds
them in one wave at the end of its construction. Before that it may sample a
word that is divided in two: the documents and positions of both halves are
one wave for all fields, in the segments that have both. Lists that are read
only to see whether a rare term has a live document are advised together.

A value still being typed can project the other-case and beginning scans
alongside its exact lookup. These scans use the whole index in the field's
own row space. The resolver can batch their dictionary ranges and defers
storage failures until a reading needs the range. Requests with a pin or
query-memory ceiling leave the additional scans to the choice so the
earlier reading has its usual allowance.

A numeric range declares the parts its suppliers read whole, settled by each
segment's bounds: nothing where it misses them, the documents with a value
where it covers them, else the number column (and the points where the
supplier reaches them). They join the postings wave of the request's terms,
in the segments the root's proof leaves possible, and stay pinned for the
request. A request with no term to resolve reads them in one shared round
when the first supplier is built.

Geo and range field queries choose their leaves of the points index. They
declare only its directory (or the column of a segment without points), which
is enough to price a segment's plan: subtrees and leaf bounds are in it, and
every leaf but the last is full. The first leaf or column value that is not
resident then starts one round for all segments execution visits. In each it
reads what the plan predicted there needs: the leaves the shape contains or
crosses, only the crossing ones for an exact count, or the column where the
plan checks or scans values. A page that may stop early reads the first segment
it visits alone, and shares rounds from the second on. Nearby leaves are read
together, across 16 KiB or the source's gap if that is wider. The whole part is
read once when the leaves are four fifths of it, where each run of them after
the first counts as another eighth of the part, at most 1 MiB. Leaves are
pinned in the scope of the reader that decodes them, and a wrong prediction
costs that segment a round of its own. Direct images, and leaves that are all
resident, are read through one pointer.

Snapshot open puts headers and catalogs from all new segments in one transient
round. It drains started reads and reports the lowest failing segment's error.
Each core pins only its validated catalog into a dedicated persistent scope;
headers are released with the round. Lazy resources own separate persistent
scopes: versions, ownership columns, stored names and metadata, dictionaries
and dense live docs. Sparse live docs release their operation pins after
decoding. Vector overlays pin nothing for their life on cached storage: a kNN
query loads the FAISS headers and list sizes of all its overlays in one
operation round released after decoding, and each IVF round reads the lists it
scans, of every segment, in one operation round released when the scan joins
(at most `knn.list-round-bytes` at a time). Failed builders publish nothing, and published objects
never borrow the constructing request's pins.

Allocation accounts charge cache data and bookkeeping through `StorageMemory`
using bounded, non-reclaiming reservations. File allocations belong to their
incarnation and tenant under the node account; shared engine bookkeeping belongs
to the node. RAM sources retain their original charged allocation without a
second charge at open. The cache cap includes its data and bookkeeping, not the
OS page cache or virtual-memory overhead. Pin accounts charge retained coverage
separately from request heap memory; `cache.request-pin-bytes` is an optional
request ceiling, unlimited by default. A cache hard cap drops advice, and sends
required work that finds no room past the cache: into an unlinked scratch file
under `Directory::privateTemps` (or the system's temporary directory), mapped shared and held by the asking ledger like
its pins, and charged to the pin account (`OverflowFiles`). The overflow reads of a round start together,
through the file's fetch queue. Those bytes are reclaimable file pages, outside the cap, and
`OverflowLimits` bounds them; only bookkeeping may exceed the cap, by `overdraftBytes`. On the RAM
backend, or without scratch space, the ask waits for room as long as waiting can help, and then fails. An opened source keeps its immutable
identity when a name is replaced. Local descriptors normally survive unlink;
a proved post-open loss, such as NFS ESTALE, is a `ReadExpiredError`, not an
ordinary missing-name result. At the API it is `UNAVAILABLE` /
`storage_read_expired`, with identity and cause. Failed cache admission maps to
`RESOURCE_EXHAUSTED` / `cache_memory_limit`; a request pin ceiling maps to
`RESOURCE_EXHAUSTED` / `request_pin_limit_exceeded`. Expiry does not substitute
a snapshot already bound to a request.

The manifest identifies the segment catalog at the end of file 0 by offset,
length and xxh3, and rejects a segment without that range. Every open from
the manifest checks the catalog bytes against the hash before decoding them,
whether the bytes are mapped locally or fetched as a range, so a damaged
catalog fails the open as a segment corruption error instead of decoding
wrong offsets. A catalog found from file 0's trailer alone has no manifest
hash and is not checked. The catalog holds a field table for each row space, then
the directory and its length. A field table contains name-sorted records
and their offsets. Each record contains a header followed by the parts
present in its part mask. A separately placed extent has an absolute file
number and offset. Adjacent pieces share that location and carry lengths
where the reader cannot derive them from the record and row-space counts.

The parts are the term dictionary and its postings, one column, points,
norms, a stored-fields resource, a docs bitmap, end value ranks, vector
owners, and the id filter. The id filter is a part of the root `id` field
only: a membership filter over the dictionary's terms. Its keys are the XXH3
of each term as the dictionary stores it (the fitted form, so a long id is
never falsely absent), the same hash whose low byte the term blocks keep.
Every flush and merge rebuilds it from the terms it writes, so it has exactly
one key per term. The writer checks an id against the exact dictionary bounds
and then the filter, and looks up only the segments and ids that pass.
Writers build `fuse16` unless `--indexing.id-filter` names another kind (see
the operations guide).

The part starts with a 24-byte header that names its kind and parameters, so
a reader needs nothing else and the writer may choose them per segment. A
part that does not parse is a corrupt segment. Two kinds exist:

- `bloom`: a split-block Bloom filter in 32-byte blocks, sized for the
  segment's document count at 16 bits per id unless configured otherwise
  (about 0.13% of absent ids pass), and at least 16 KiB so a small segment
  almost always excludes an absent id. Built in one pass.
- `fuse8` and `fuse16`: a 3-wise binary fuse filter with 8- or 16-bit
  fingerprints, 1.13 (millions of ids) to about 1.25 (thousands) fingerprints
  per id. 0.39% or 0.0015% of absent ids pass. It is static: the writer holds
  every key's hash until the dictionary ends and then builds it, about 34
  bytes per key in all. So a writer whose upper bound on the keys is above a
  cap (`IdFilter::maxFuseKeysFor`: 2^24 keys, or fewer when a quarter of the
  indexing RAM budget holds fewer) builds `bloom` at 32 or more bits per key
  instead.

A batch of ids skips a segment only when every id misses, so the false
positive rate that matters is per batch: at 2,000 ids per commit, a 16-bit
Bloom filter skips about 7% of segments and `fuse16` about 97%. Measured on
40-44 segment layouts with 2,000 new random ids per commit, `fuse16` looks up
1.0-1.4 segments, a 32-bit Bloom filter 1.8-2.3 and a 16-bit one 13-21, at
2.28, 4.04 and 2.05 bytes per document. Hence the `fuse16` default.

Each field record encodes the schema flags as an unsigned vint, excluding
`ABSTRACT` and `DERIVED`. Bits 0-2 encode the cumulative postings level
(0, 1, 3 or 7). Bits 3-7 are `COLUMN_STORED`, `MULTI_VALUED`, `STORED`,
`INDEX_RANGE` and `MULTI_ARRAY`. Bits 8 and 9 are `NUM_TOKENS_APPROX` and
`NUM_TOKENS_EXACT`. Bit 10 is `OMIT_NORMS`. A text field with frequencies
and this bit clear requires a norms part. All other fields omit that part.
Intervals set the multi-valued and array bits for their
physical endpoint pairs. The state byte carries the segment-specific
`MAY_HAVE_FITTED` flag and records the presence of bounds and an explicit
column value count. The field type determines the bounds kind.

Every field with frequencies stores impact frontiers in block headers,
at each group, and in the term dictionary. A field without norms uses norm 0,
so each frontier is a single point with the span's maximum term frequency.
Headerless tails and pulsed terms have only the term frontier. A group table
entry is 9 bytes for the last doc and body offset, plus 6 bytes of cumulative
term frequency when positions are indexed, plus 4 bytes for the packed frontier
end offset when frequencies are indexed. The dictionary stores the total
group-frontier byte count for ranged reads of the group metadata. DOCS fields
have implicit frequency 1 and no impact data.

The term dictionary stores consecutive blocks, packed field-relative block
starts, and the trie with its decoder padding. When the starts and padded
trie exceed 65,520 bytes, an unaligned term directory follows them. The
Terms catalog record stores its byte length as an unsigned vlong, with
zero for a dictionary without a directory.

The directory greedily groups whole dictionary blocks into spans of at most
65,520 bytes. Each entry encodes the same packed separator key as the trie,
the span byte length as a little-endian u16, and the number of blocks as an
unsigned vint. The first key is empty. The summed lengths and block counts
cover the dictionary exactly. On a cold exact lookup, the reader batches
directories across segments, then batches the spans selected by separator
floor. A span is walked using the term block headers. Resident exact lookups
keep using the trie and packed starts. Cold lookups read those whole in two
cases: when both together take at most 1 MiB, about one request, and once the
directory has selected as many bytes as the trie and starts take. The count
includes the groups selected by exact lookups and the endpoint and guard
groups of each selected scan piece, counted once per directory pass. A node
that stays up thus gets resident routing back. Small dictionaries can still
co-read their routing and blocks.

Over an object store the rounds of requests that a query waits on in sequence
decide its latency, so work on reads counts both requests and rounds. Each read
depends on the one before it: the catalog, the term index, term blocks, then
postings. What grows with the index and not with the query, such as a whole term
index or norms column, decides the cost of a single query on a large index.

Merging requests reduces their number but not the rounds, so the index
format can change too. A later layout could let a reader know, from
metadata it already holds, where all of a query's data lies, and gather it
in one pass where that pays: for example, small postings stored with their
term entries, or a term block placed next to its terms' postings. Today a
field's postings are spread across all of a segment's files.

### Lazy segment opening

Opening a snapshot builds and holds a reader for every segment, and a mapped
file keeps its disk space until its reader goes away. Both pruning and
eviction therefore need segments to open lazily. A segment starts with only
its catalog loaded and its data files closed. Planning and pruning work
from the catalog, and a segment opens fully only when a query needs its
data.

### Local eviction for a syncing writer (proposed)

A syncing writer keeps its index locally today. One possible extension
would let it evict older segments of a large collection that still accepts
writes, using the bucket to recover those files. A direct S3 writer
already keeps its authoritative files in the bucket and uses the cache
and optional merge staging described above. Local eviction would need:

- a merge policy that leaves old, large segments alone, or merges that fetch
  their inputs through the cache. A collection on remote storage defaults to
  1 GiB / 10M-doc merge caps (`merge_policy.max_merged_segment_bytes` and
  `max_merged_segment_docs`, set per collection), and its delete-reclaim
  rewrites are off until the writer can tell which segments are local;
- id lookups for updates and deletes that skip cold segments without
  fetching them. Append-only collections need no lookups. Otherwise the
  exact id bounds in each segment's catalog do the skipping, and the id
  filter part, a small metadata read, skips most of what the bounds keep;
- the syncer reporting which files are published, so that eviction knows
  what it may drop.

Delete application uses at most two potentially nonempty prefetch rounds for
base-file reads after the target cores are open. Core opens, live docs and
retries after a failed batch are outside that count. The first round acquires
whole id filters across segments. For segments with a surviving id, the second
acquires routing data, the whole dictionary, run streams and version runs.
The core retains these whole parts, including speculative reads a lookup may
never use. RAM and mmap follow the same selection and declaration stages with
no prefetch submissions. Sparse reads for cold updates are future work.

## Pruning metadata

Field record headers in the catalog hold per-segment bounds, counts, and
type information. The bounds include encoded
numeric extrema, dictionary endpoints, and geo and interval extrema.
Dictionary endpoints can be rounded to a prefix lower bound or an
exclusive prefix successor upper bound. Each endpoint uses one length byte
followed by its bytes.

A numeric column's index holds per-block metadata, min/max zones per
4096-value block and per 512-value leaf, the leaf visit orders, and a counted
value sketch. INT, DATE, BOOLEAN and DECIMAL columns with one value per document,
however the field is declared, append the exact sum of each leaf's stored
integers. Each sum occupies 10 bytes (an unsigned
low 64 bits followed by a signed high 16 bits). The counted sketch fixes the
trailer offset. A nonempty trailer must contain one sum per leaf.

### Numeric block kinds

Each block of a field value column takes the smallest of these kinds
(`NumBlockKind`, chosen per block at flush and merge by
`codec/NumBlockPlanner.h`, deterministically from the block's values). The
kind sits in the top 4 bits of the descriptor's offset word, so the 32-byte
descriptor and the one-compare FOR test stay. Every kind decodes to the same
int64s, and zones, leaf sums and sketches are computed on those.

| kind | payload | targets |
| --- | --- | --- |
| FOR | base + gcd * (slope term + residual), or raw int64s; width 0 with no slope is a constant block with no payload | anything |
| FOR_PATCHED | constant FOR over all but up to 128 least or greatest values, which are uint16 rank + int64 exceptions | outliers |
| DICT | sorted dictionary of at most 256 int64s, then packed codes | low cardinality |
| ALP_DOUBLE, ALP_FLOAT | decimal-scaled integers, FOR-packed, with patched exceptions | decimal-origin floats and doubles |
| RUNS | a uint16 first-run entry per 128-value frame, uint16 run ends, then the run values FOR-packed (or plain int64s when too wide) | sorted and clustered columns |

Every kind but FOR point-reads slower, which sorts and sparse walks feel, so
each is chosen only when it saves a minimum over the FOR plan, scaled to its
point-read cost: DICT 1 bit per value (its read goes through the code),
FOR_PATCHED 2 (exceptions are searched only at a 0 slot) and ALP 8 (a
division per value). RUNS needs runs of 8 values on average, and its point
read searches the runs of its 128-value frame through the skip entry: runs
shorter than a frame on average must save 2 bits per value, so a flag set
here and there, which FOR packs in a bit a value and reads fastest, stays
FOR; runs of a frame or more (a sorted or clustered column) are found with
one compare at most and need only be smaller than FOR.
Monotonic sidecars, version and ownership columns and OrdMap columns stay
FOR.

Readers use a kind's structure rather than decoding where they can. Range
filters compare FOR residuals, DICT codes, ALP integers and patched
residuals against bounds mapped into the slot domain once per block
(`NumBlockInfo::slotComparable`); the bits of a block's exceptions, whose
slots read 0, are then replaced by what their stored values say. An exact
set tests each value a slot of at most 8 bits can stand for once per block,
and probes the slots in the resulting bits. In a multivalued column, exact
sets and blocks with exceptions decode instead. A RUNS block is not compared in its
slot domain: its run values are decoded and each run is compared once
against the value bounds, which settles the block's leaves one compare per
run (a block whose matching runs are adjacent as one interval). Zone walks (`walkIntColZones`, used
by metrics, range facets and date histograms, and int term facets) hand a
constant block or a RUNS block's runs to the consumer whole, as a value with
its in-domain count or documents, and a DICT block's values as its
dictionary entries with code counts. Under an array domain too sparse for
a block's runs, a walk point-reads a DICT or RUNS block through a reader
opened once per block (`NumBlockPointReader`): a DICT read is a code and an
entry load, and a RUNS block of at most 32 runs counts its run ends in
vector registers instead of searching them. The run layout
(`codec/BlockRuns.h`) is independent of what a run holds, for reuse by other
column kinds.

Retrieval point reads (`codec/NumColumnPoints.h`) fetch a window of a
block rather than the block: the slots of the wanted ranks for FOR and for
a patched block without exceptions, the dictionary and the codes up to the
last wanted rank for DICT, the slots onward through the exceptions that end
the payload for a patched block with exceptions, and all of a RUNS block,
whose layout bounds it to a few kilobytes. A window is validated before it
is decoded (run ends ascending to the block's count with consistent frame
entries, exception ranks ascending and inside the block, dictionary codes
inside the dictionary) and a payload that fails is reported as a corrupt
segment; so is a block a merge copies whole. The unchecked scan and point
decodes clamp what they index instead, so a damaged payload yields wrong
values but never a read or write outside the block or the output.

An indexed string's ord column holds a term ordinal per doc (DOC_ID, 0 for a
missing doc) or per value (RANK), bit-packed DIRECT or in 4096-value PREDICTED
blocks of residuals against a fitted line, each with a 32-byte descriptor. A
DIRECT column that stores no zero (dense, or RANK) packs each ordinal less one
in bit_width(numTerms - 1) bits: 2^k terms take k bits, and a dense
single-term column has no payload. Sort, facets, collapse and merge index
dictionary-sized arrays by ordinal, so every ord column read checks what it
decodes instead of clamping: a PREDICTED descriptor against the payload before
its block is read, and each ordinal against the term count (a bulk read
compares the largest of its 128 values once). Damage is reported as a corrupt
segment.

Integer sums and averages and numeric extrema can use this metadata for
fully selected leaves. A filtered request can select by value rank on a dense
single-valued column. Partial leaves are decoded, as are floating maxima
whose bounds mix NaN and other values. The field record alone answers
whole-column integer sums and averages over a constant field and most
whole-column extrema. Floating sums and averages use the
ordered additions of the ordinary value walk.

A column-only string column is plain or a dictionary, chosen per segment. A
plain column concatenates the values in rank order, with monotonic end offsets
unless every value has one size. A dictionary column stores each distinct value
once, sorted, with end offsets of its own, and the entry ordinal of every value
rank as an ord column, the layout an indexed string keeps for its term
ordinals: ordinals counted from 1, indexed by value rank, in 4096-value
PREDICTED blocks followed by one 32-byte block descriptor each, written by the
same block writer. A 0-bit block, constant (as a single entry gives) or
exactly linear, stores no payload. The record keeps the entry count and the
values' plain size. Flush and merge write a dictionary when its entries and
ordinals take at most half the plain bytes, estimating the ordinals at
bit_width(entries - 1) bits per value plus the block descriptors, and
stop building one past that budget, 2^20 entries or 16 MiB of entry bytes. Before
building, both sample 1/16 of the values as tiles spread over the whole column
and keep the column
plain when at most 1/64 of the sampled values, by count and by bytes, repeat one
sampled before: the shape of ids and UUIDs. Columns under 8192 values are not
sampled. Flush samples 16-value tiles. A merge samples its inputs, deleted
values included, in tiles of about 256 KiB (at least 16 tiles per column), since
it reads them in 64 KiB pages and short tiles would fetch every page. A merge
tries plain inputs as well,
so values that repeat only across small flushes still become a dictionary.
Vector columns are always plain. A merge input holds the dictionary entries
whole and a 64 KiB window of the ordinals, or of the values of a plain column.
Because entries sort as their bytes do, a top-k sort compares a candidate with
a retained slot by entry ordinal, after one binary search per slot and segment;
a slot copied from a dictionary segment knows its entry there.

A planner can use the header without touching column or dictionary data.
On a cold node the manifest's `SegmentInfo` identifies the catalog bytes
for a range read. The catalog directory points to the separate version runs.
Per-field bounds stay in the catalog so manifests do not repeat them for
every segment.

A collection-level summary in each manifest is planned: per-field bounds
over all of its segments. It would be per field, not per segment, so it stays
small, and it would change only when the set of segments does. A search
across many collections could then skip a whole collection from the manifest
alone, without reading any segment's catalog or opening the collection.

### Ordinal column runs

A string or ID ordinal column (`OrdColReader`) is DIRECT (fixed-width
ordinals), PREDICTED (residuals against a line per 4096-value block) or RUNS.
A RUNS block stores its 4096 values as maximal runs of one ordinal, in the
numeric run block's layout (`BlockRuns`): a uint16 first-run entry per
128-value frame and the uint16 end of each run, then one packed residual per
run against the block's lowest ordinal. Its descriptor is a PREDICTED one with
a flat line and a run count, so the two modes share the metadata table and
everything that addresses it. A block of one run is its
descriptor alone, with no payload.

The writer sizes every layout in one pass over the values, at flush and at
merge alike, and takes RUNS when runs average at least 16 values and the
column is at most half its DIRECT or PREDICTED size. From 128 values, where a
PREDICTED column can be nearly empty too, RUNS may instead be up to a quarter
bit per value larger, so a sort key of few terms is counted by runs. A dense
column of one term stays DIRECT, at no bytes. Missing docs of a
docid-indexed column are runs of ordinal 0. Sorted and clustered columns
(index sort, time-partitioned or batched ingest) qualify; unsorted
low-cardinality and random columns stay DIRECT.

Reads check a block's descriptor, that a run walk always advances inside the
block, and every run's ordinal, as for the other modes. A read of selected
bytes (cold storage, pinned scopes) takes a RUNS block whole: only its layout
says which residual a value has.

A point read searches the runs of one frame. Readers that visit docs in
order (sort comparators, collapse keys, value retrieval, sparse domain
walks) keep a run cursor, so a doc in the current run costs one compare, the
next run a few loads. Bulk frames fill by runs. On a docid-indexed RUNS
column, `forEachOrdRun` walks a domain a run at a time: the all-docs domain
by runs, a bitset domain (or its complement) by a popcount of the run's doc
range, an array domain with at least as many docs as the column has runs
by grouping its docs per run (a sparser one decodes value by value through
the cursor). String terms facets (column-domain counting into every counter
representation, and the complement strategies' staging) add a run's count
once; keyed metric
batches and inline calculators read a run's docs without decoding; nested
bucket domains add a run as a doc range; parent-bucket replay looks a run's
owner up once; ordinal cardinality adds one value per run; and a string sort
maps a run's global ordinal once. Rank-indexed run columns (sparse or
multi-valued) are read value by value: a run of value ranks is not a doc
range, and in an array column not a count of docs.

### Query-time pruning

`Query::mayMatch` uses the physical field's record in one segment to prove
that no row matches, including deleted rows. `CatalogSummaryView` reads
the decoded record through `FieldSegments::at`. The segment core owns both
the record and its catalog bytes. Field lookups, including misses, are shared
across the request on each reader view.

A missing record proves that the segment lacks the field. Every present
record represents at least one document. An unreadable record or a
schema/persisted type mismatch supplies no evidence. Proofs add no request
errors. Weight construction checks the fields that execution uses.

| Query | Proof of absence |
| --- | --- |
| term, term set, combined fields | a term is absent if its field has no record or no indexed terms, or its dictionary bounds exclude the term. Every alternative must be absent for a term set or combined-field query. |
| phrase | an absent term, or a segment without positions where verification is disabled or the stored resource is absent. The field's absence within a stored resource is found on open. |
| prefix, term range | no record, no indexed terms, or dictionary bounds disjoint from the prefix or range |
| wildcard, regexp | as prefix, for the literal every match starts with; as a term when only one matches |
| fuzzy | as prefix, for the first `prefix_length` characters |
| other expansions | no record or no indexed terms |
| numeric range or value set | no record or no admitted value inside the scalar bounds |
| exists | no record |
| geo box, distance, polygon | no record or a query bounding box disjoint from the geo bounds |
| range field | no record or a relation box disjoint from the interval bounds on either the low or high endpoints |
| to_parent | the segment has no rows in the child space, or the child query is proven empty over them |
| match-no-docs | always |

Term comparisons use the analyzed and fitted bytes used for the dictionary
seek. A segment overlay that implements `TermMembership` may also prove a term
absent from a segment (see docs/dev/plugins.md); its proof is consulted where
the term bounds are, with the same effect. An exact lower or inclusive upper
endpoint may itself be present. A
`ROUNDED` lower endpoint is a strict prefix of the smallest term. An
`EXCLUSIVE` upper endpoint is greater than every term. An `UNBOUNDED` upper
endpoint supplies no upper limit.

A Boolean reads the compiled plan in the row space where logical validation
ran. An empty required or filter clause proves the conjunction empty.
Distinct optional clauses must be able to meet the plan's adjusted
`minShouldMatch`. Prohibited clauses supply no proof. A Boolean without a
validated plan, or a query without a proof rule, answers `UNKNOWN`.

`QueryPruning` memoizes a membership mask per query and validation context.
A root weight carries the mask if it excludes any segments. In an excluded
segment the weight returns a null supplier or scorer and a zero metadata
count. Materializing the filter gives an empty domain. An eligible filter
cache use still probes its slot and can publish raw empty membership.
Field totals include every segment. A term's statistics omit a dictionary
seek only where the field record proves that particular term absent.

On cached files each clause below the root also has a set of segments: its
parent's set, less those where the clause itself is proven empty. The
clause reads docs, positions and norms only for that set. The same query
under two parents has two sets, so a live sibling does not widen what
another use reads. A conjunction of exact terms takes its proof from its own
lookups, without another pass over the catalog. Other compound clauses
check the field records, and an absence found during a lookup narrows the
set further. Products wait until the set is settled. A segment excluded by
a parent says nothing about the clause's own matches, so it cannot be
published as empty raw membership in the filter cache.

If every segment of a nonempty reader excludes a root, the planner selects
the empty weight unless its context may require whole-index preparation.
This also proves requests that fall in a gap between segments' bounds. The
authored query retains its cache key and its filters. A field error detectable
only by the elided weight can consequently go unreported. There is no
in-memory or persisted collection summary. A summary outside the collection
would be useful for a search that must skip a collection it cannot open.

After preparation, TopDocs can finish a segment early when its own result
and every domain variant it owes are empty. A routed ANY filter requires
every source to be empty. A reset variant can produce rows even from an empty
input. Children receive their domains and collectors finish through the
ordinary path, including named zero-count buckets. A filter or incoming
domain alone cannot establish zero raw membership for the main query's
cache key. Pruning leaves upstream domains intact, so a mapped kNN filter
chooses its global top k before the consuming op skips collection.

Explain lists the selected roots whose proofs exclude segments. An empty
weight gets one representative segment and reason. A cache hit that omits
the weight has no root proof to report. The `pruning` execution profile
records the segment skips actually taken and their reasons.

## Many collections

Searching several collections is a direction, not scheduled. The likely shape
is one search over the segments of each collection's pinned snapshot, so that
existing execution merges results across segments. Each open reader can use
its own segment bounds. Three questions remain for multi-collection execution.

- segment identity across collections, which the filter cache keys on;
- per-reader ordinal maps, which would rebuild whenever any member commits;
- schema compatibility, including analysis.

Scoring uses term statistics from every segment in the search by default.
Statistics from only the segments or collections that can match will be an
option, which keeps a cold query's reads within the segments it did not
prune.

## Open questions

- Cache policy, and a layout that keeps a single cold query on a very large
  index from reading whole term indexes and columns.
- One very large collection over a long time span, as an alternative to
  rolling over to new collections. This needs cheap retention (deleting
  whole segments when a time predicate covers all of their documents, which
  per-segment bounds can prove), a merge policy that keeps segments' time
  ranges tight while holding the segment count to around a hundred, partly
  resident segments, since those segments are large, and a writer over cold
  data.
- Shards within a collection. Today a collection is stored as one shard
  holding one index, and the shard level is a placeholder that appears in the
  stats and cache-control APIs. Splitting a collection into several shards
  would need an atomic commit across them, a STATE, syncer and lease per
  shard, routing of updates by id, and per-shard scoring statistics. The
  alternative is several collections behind one name: writes routed by a key
  such as time, searches over the group as above, retention by dropping a
  member, and later placement of members on different nodes.
  It may be better to just drop the shard concept...
- Whether RAM-backed writers wait for remote durability by default.
