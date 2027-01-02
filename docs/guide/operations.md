# Operating Luxir

Luxir runs as one process that uses the whole machine and hosts many
collections. [Replication](replication.md) keeps followers that serve searches.
[What a deployment supplies](#what-a-deployment-supplies), at the end of this
page, lists the parts that stay with your application and platform.

The defaults are good for evaluation. Before you keep real data, decide on
persistence and network isolation. The other settings on this page can stay
at their defaults until you have a reason to change them.

## Node identity

`--node.id` sets this node's identity. If empty (the default), Luxir derives
`hostname:port` from the HTTP listener when HTTP is enabled, otherwise from the
gRPC listener. Without a usable hostname or positive port, it generates a random
UUID for this node's lifetime. The id is resolved once when the node is constructed.
Set it explicitly when hostnames and ports do not uniquely identify your nodes.
Shared storage requires a stable id and refuses the random UUID fallback.

An id must be 1 to 255 bytes of printable ASCII, contain neither `/` nor `\`, and
must not be `.` or `..`.

Each writable instance has a fresh process-lifetime UUID. On a store without a
node lock, starting another process with the same id replaces that id's lifetime
in every tenant CATALOG that already mentions it, before cleanup or STATE claims.
The older process's catalog mutations and claims then fail with
`collection_unavailable` (HTTP 503); it logs the takeover once per tenant and
keeps running. The map is per tenant: a zombie that first touches a tenant the
replacement never touched holds it until the replacement restarts.

## Persistent storage

The default backend is in-memory and loses every collection when the process
exits:

```bash
./luxir
```

Use the filesystem backend on local storage for durable data:

```bash
./luxir --store.backend=fs --store.data-dir=/srv/luxir/data
```

Each collection is an independent index below the data directory. Collections
present there are discovered at startup; a write to a new collection creates
its storage by default.

A commit makes updates durable and visible to searches. After a crash, Luxir
reopens the last durable commit. Updates accepted since that commit can be lost.

Use [`luxir pull`](replication.md#copy-restore-or-promote) for an online copy,
then `luxir promote` to restore it as a writer under new collection incarnations.
Do not restore a raw directory copy over an existing writer identity.

### Copying the authoritative tree

The portable tree is `LAYOUT` and `t/`. Copy each file's bytes under the same
relative key; do not copy `node/`, which contains the local `write.lock`,
replication state and other node-private state. Omit `.luxir-publish.lock` files,
which are local publication locks. The destination needs a compatible
Luxir build and the plugins referenced by the stored schemas. Hard links can
become independent objects: link counts, inode numbers, timestamps, permissions
and empty directories carry no index identity. Publication versions are computed
by the destination backend, not stored in `STATE` or `CATALOG`.

For a stopped node, copy into an empty destination in any order, then open the
destination only after the entire copy finishes. A filesystem snapshot of a
stopped node has the same rule. The format can be served by a backend that reads
these keys directly, including a cache over an object store; this does not require
rewriting manifests or catalog entries.

For an online copy, dependency order is necessary but is not sufficient by
itself. Capture the catalog and selected STATE bodies first and hold their
snapshots and dependencies against retirement while copying. Install data files
first, then their manifests, then the captured STATE bodies, and finally the
captured CATALOG bodies. Install LAYOUT before exposing the destination. Never
read a newer STATE or CATALOG midway through the copy: it could name files that
were created after the data pass. Keep the captured catalogs stable against
collection deletion or replacement as well. A coherent filesystem snapshot can
provide the frozen source; otherwise use `luxir pull`, which pins snapshots.
Plain recursive copying of a running writer provides none of those protections.
For an online copy, omit the `bucket-sync-*.json` journals or capture each
before its local CATALOG or STATE. A stopped copy carrying these journals and
the prefix reservation beside local LAYOUT can compete for a bucket claim.

Readers ignore publication lock files, node-private temps and
unrelated names, even if a raw copy included them. These are
not dependencies and may be omitted. Corruption markers are portable diagnostic
metadata and should be preserved. A new writer over the copied namespace claims
a new epoch there; it does not fence the original namespace. Do not combine the
subsequent histories of independently written copies. Use promotion when a
restore should start a new lineage.

### Backends, layers and options

`--store.backend` names the storage backend: `ram`, `fs`, `shared_fs` and `s3` are built in, and a
plugin build may add more (an unknown name fails startup with the list of
registered ones). `--store.layer NAME` (repeatable, innermost first) wraps the
backend in layers. The range `cache` layer is built in; plugins can add others.
`--store.option COMPONENT.KEY=VALUE` (repeatable) passes settings to the named
backend or layer. Unknown keys and components that are not configured fail
startup.

```bash
./luxir --store.backend=shared_fs --store.data-dir=/srv/luxir/shared --node.id=search-a \
  --store.layer=cache --store.option cache.bytes=10G
```

Luxir's own `--store.checked-dir.sync` and `--read-only` wrappers always sit
outside the layers. The effective stack is logged at startup as
`storage: ...`. Storage plugin authors implement `Directory::openSource` and
positional `ReadSource` operations; the image and scope layer supplies reader
views and pinning. See [reading files in a storage plugin](../dev/plugins.md#reading-files).

### S3 readers (experimental)

Use `--read-only --store.backend=s3 --store.layer=cache --store.option cache.bytes=10G`
over a bucket containing a published FS layout. Set `s3.bucket`, and optionally
`s3.prefix`, `s3.region`, `s3.endpoint` and `s3.path-style=true` with
`--store.option`. The default endpoint is regional AWS HTTPS. Use an explicit
`http://` endpoint for a local HTTP fixture. HTTPS verifies certificates.
For an S3-compatible store under a private or internal certificate authority,
set `s3.ca-file=PATH` to a PEM bundle of at most 1 MiB; the server is then
verified against that bundle instead of the system trust store. The bundle is
validated at startup and loaded each time a store opens, which bucket sync
does when it first has data to publish. An intermediate or the server's own
certificate in the bundle also anchors trust, and the host name is still
checked. Virtual-hosted HTTPS, the default, requires a bucket name without
dots; set `s3.path-style=true` for a dotted bucket.

Credentials come from the one source that `s3.credentials` selects, `env` by
default. There is no chain and no fallback: a source that is selected and
fails is an error, and no other source is tried. Bucket sync takes the same
choice as `--bucket-sync.option credentials=...`.

- `s3.credentials=env` reads `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`
  and, for session credentials, `AWS_SESSION_TOKEN`, once, when a store
  opens. These never change while the node runs. A session token cannot
  renew itself, so the node logs a warning and has to be restarted with new
  credentials before the session expires. Use `container`, `imds` or
  `web-identity` for a node that runs on temporary credentials.
- `s3.credentials=container` reads temporary credentials from the local
  endpoint that ECS task roles and EKS Pod Identity provide, and renews them
  in the background before they expire. It ignores `AWS_ACCESS_KEY_ID`,
  `AWS_SECRET_ACCESS_KEY` and `AWS_SESSION_TOKEN`. The endpoint is
  `AWS_CONTAINER_CREDENTIALS_RELATIVE_URI`, a path under
  `http://169.254.170.2`, or, only when that is unset,
  `AWS_CONTAINER_CREDENTIALS_FULL_URI`. A full URI may use HTTPS to any host
  that the system trust store verifies. Plain HTTP is accepted only for a
  loopback address, the name `localhost`, `169.254.170.2`, `169.254.170.23`
  and `[fd00:ec2::23]`. If `AWS_CONTAINER_AUTHORIZATION_TOKEN_FILE` is set,
  the file's content is sent as the `Authorization` header, and the file is
  read again for every request, so a rotated token is picked up. Otherwise
  `AWS_CONTAINER_AUTHORIZATION_TOKEN` is sent, if set. A token file that
  cannot be read is an error, not a reason to use the variable. These
  variables are read when a store opens, and checked at startup.
- On EC2, use `--store.option s3.credentials=imds` or
  `--bucket-sync.option credentials=imds` with one instance profile role and
  IMDSv2 enabled. Luxir renews the credentials automatically. Reopen the store
  after a role change. Role names alone cannot detect a replacement by a
  principal with the same name. `AWS_EC2_METADATA_DISABLED=true` prevents
  startup with this source. IPv4 is the default. IPv6 requires
  `AWS_EC2_METADATA_SERVICE_ENDPOINT_MODE=IPv6` and an enabled IPv6 metadata
  endpoint on a Nitro instance in an IPv6-capable subnet.
  [AWS IMDSv2 documentation](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/configuring-instance-metadata-service.html)

  `AWS_EC2_METADATA_SERVICE_ENDPOINT` overrides the address mode. It accepts
  only the literal HTTP origins `http://169.254.169.254` and
  `http://[fd00:ec2::254]` with optional port 80, or `http://127.0.0.1` and
  `http://[::1]` with an optional decimal port from 1 to 65535 for a local
  agent. Each permits one trailing slash. The IMDS source ignores static
  keys and container settings.
  [AWS metadata endpoint settings](https://docs.aws.amazon.com/sdkref/latest/guide/feature-imds-credentials.html)
- For EKS IAM roles for service accounts (IRSA), use
  `--store.option s3.credentials=web-identity` or
  `--bucket-sync.option credentials=web-identity`. Set `AWS_ROLE_ARN` to
  the commercial AWS IAM role ARN (`arn:aws:iam::<account>:role/[path/]name`)
  and `AWS_WEB_IDENTITY_TOKEN_FILE` to the projected service account token
  file. The account has 12 digits, the IAM path is at most 512 bytes
  including its slashes, and the role name is 1 to 64 bytes. Luxir checks
  the settings and regular file at startup and reopens the file for every
  STS request to pick up rotations. The token must contain 4 to 20000
  visible ASCII bytes, with an optional final LF or CRLF. Set
  `AWS_ROLE_SESSION_NAME` if the issuer or role trust policy requires a
  particular name. It must be 2 to 64 ASCII letters, digits or characters
  from `_+=,.@-`. By default each store generates one name starting with
  `luxir-` and reuses it for renewal.

  Allow HTTPS access to `sts.<region>.amazonaws.com` with system CA trust.
  The region comes from `s3.region` or the bucket-sync `region` option,
  defaulting to `us-east-1`. Use a commercial region in the form
  `xx-name-number` with lowercase letters and digits, at most 63 bytes,
  and without the `cn-` prefix. The STS request ignores static AWS keys,
  `AWS_REGION`, `AWS_DEFAULT_REGION`, `AWS_STS_REGIONAL_ENDPOINTS`,
  `AWS_CA_BUNDLE` and the S3 endpoint and CA settings. Leave
  `AWS_ENDPOINT_URL_STS` and `AWS_ENDPOINT_URL` unset or empty. STS defaults
  to a one-hour session, and Luxir schedules renewal using the expiry STS
  returns. EKS Pod Identity uses `credentials=container`.
  [AWS EKS IRSA configuration](https://docs.aws.amazon.com/eks/latest/userguide/pod-configuration.html)
  [AWS STS session settings](https://docs.aws.amazon.com/STS/latest/APIReference/API_AssumeRoleWithWebIdentity.html)

A container can add a network hop. For intended instance-role access from
a container, the IMDS PUT response hop limit may need to be 2.
[AWS metadata access considerations](https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/instancedata-data-retrieval.html)

Renewable sources require HTTPS for the S3 endpoint. Plain HTTP is
accepted only with `s3.path-style=true` and an endpoint whose host is a
loopback address or `localhost`. Virtual-hosted addressing sends requests to
the bucket's host name.

Renewal starts five to six minutes before the credentials expire, or in the
last third of a shorter lifetime. While it fails it is repeated after 1, 2,
4 and up to 60 seconds, but never later than half the time the credentials
in use still have, so several attempts fit before they run out. Credentials
that are still valid stay in use through a failed renewal. They stop being
used 30 seconds before they expire. From then on renewal is attempted about
once a second, and a request waits, within its own timeout, for the attempt
that is under way and fails if that attempt does, as a retryable failure for
an outage of the endpoint and as a configuration error when the endpoint
refuses the request. The store resumes by itself once a renewal succeeds.

S3 can call a token expired before the time that the endpoint stated for
it. On an `ExpiredToken` or `TokenRefreshRequired` reply those credentials
are withdrawn at once and fetched again, once for all the requests that the
same credentials failed. Each of those requests for which that fetch brings
usable credentials is sent one more time with them, within its own timeout
and attempt limit, and the others end as the fetch did. Credentials that
the endpoint merely repeats stay withdrawn, whatever expiry it states for
them: renewal is then attempted about once a second, as after an expiry,
and waiting requests end with a retryable failure. A request that S3
rejects a second time ends with a configuration error. If S3 also rejects
the replacement, the next fetch is held back, with 1, 2, 4 and so on up to
60 s ceilings with half-to-full jitter, until a request has succeeded
again. A wait that a failing endpoint already imposed is never shortened. An
`InvalidToken` reply fetches nothing: the request is sent again only if the
credentials have changed since it was signed. No other reply does any of
this: an access denial, a signature or clock error, a reply that is not one
complete error document, and a refused `HEAD`, whose reply has no body to
name a reason, end the request as before, and so does any of them with the
fixed credentials of `s3.credentials=env`. The log reports each withdrawal.
A renewal that was already under way can replace the rejected credentials
before there is anything to withdraw: the requests are sent again all the
same, and nothing is logged.

The role name from IMDS, the role and account in the STS assumed-role ARN
and, when supplied, the container endpoint's role ARN and `AccountId` stay
fixed for as long as the store is open. A new session of the same role is
a renewal. A change of identity stops renewal. The current credentials serve
until their signing cutoff or S3 withdrawal. Requests then fail with a
configuration error until the store is reopened.

The log names the source when a store opens and reports when renewal starts
failing, when the credentials have run out, when renewal has recovered, and
when the source changed whose credentials it hands out.

The transport options are `s3.active-transfers`,
`s3.max-attempts`, `s3.timeout-ms`, `s3.stall-timeout-s` and
`s3.connect-timeout-ms`. `s3.active-transfers` (64 by default) bounds the
reads in flight, and one file can use all of them. The 60-second default request timeout includes queueing
and retry delays. The default stall timeout is five seconds below one byte per second.
Full verification and scrub are unavailable for this backend.

A throttling reply does not count against `s3.max-attempts`. These are
throttling replies: `SlowDown`, HTTP 429, `ServiceUnavailable` with a 503 or
inside the 200 reply to a multipart completion, any 503 answering a HEAD
(which has no body to carry a code), and any 503 that names a wait. A 503
with neither a code nor a wait on another request is an outage, and counts
against `s3.max-attempts`. A throttled request waits and tries again, with
randomized delays that grow from at most 0.5 seconds to at most 10 seconds.
If the reply names a wait, in `Retry-After` as whole seconds or in
`x-amz-retry-after` as whole milliseconds, the request waits at least that
long. It gives up when the next attempt could not start before its timeout
(`s3.timeout-ms`, or `s3.upload-timeout-ms` for a write). Aborting a
multipart upload gets at most 2 seconds whatever the timeout, and the
lifecycle rule below removes an upload that this leaves open. A throttled
search read can wait up to the read timeout, 60 seconds by default, before
it fails.

### Bucket requirements on AWS

These apply to S3 readers, the direct writer and bucket sync on Amazon S3.
They follow the AWS documentation linked below.

- **Bucket and endpoint.** Use a dedicated general purpose bucket, not a
  directory bucket, and a prefix that only Luxir writes. Set `s3.region`
  (bucket sync `region`) to the bucket's region: it defaults to `us-east-1`
  and `AWS_REGION` is not read. Leave `s3.endpoint` (bucket sync `endpoint`)
  unset for the regional HTTPS endpoint, or set the matching regional
  origin. Luxir does not follow redirects: one ends the request with a
  configuration error that names the bucket's region when S3 reports it. If
  the settings already match a newly created bucket, retry once its DNS name
  has propagated.
  [Amazon S3 request routing](https://docs.aws.amazon.com/AmazonS3/latest/developerguide/UsingRouting.html)
- **Key length.** There are two limits. The configured prefix (`s3.prefix`)
  can be at most 496 bytes, which leaves room for the longest collection
  name and a 255-byte file name. The complete key including the prefix can
  be at most 1,024 UTF-8 bytes, the AWS limit, and a request for a longer
  key fails as a configuration error before it is sent.
- **Lifecycle.** Do not put an expiration or archival (storage class
  transition) rule on the live prefix. S3 applies such a rule on its own
  schedule, so it can delete or archive a file that the current commit still
  names. Keep the `AbortIncompleteMultipartUpload` rule described below.
- **Permissions.** Readers need `s3:ListBucket` on the bucket and
  `s3:GetObject` on its objects. The direct writer and bucket sync also need
  `s3:PutObject`, `s3:AbortMultipartUpload` and `s3:DeleteObject`. Without
  `s3:ListBucket`, S3 answers 403 instead of 404 for an object that does not
  exist. Luxir never reads a 403 as absence, so opening a prefix or
  confirming a write then fails with a permission error.
- **Versioning.** On a versioned bucket a delete only adds a delete marker,
  and the deleted bytes stay billed as a noncurrent version. Prefer an
  unversioned bucket, or expire noncurrent versions and delete markers with
  a separate lifecycle rule. Cleanup reports the bytes it removed logically.
- **Object Lock.** A bucket with default Object Lock retention is not
  supported.
- **Encryption.** Default SSE-S3 needs nothing more. With default SSE-KMS the
  role also needs permission on the key, in IAM and in the key policy:
  `kms:Decrypt` for a reader, and both `kms:GenerateDataKey` and
  `kms:Decrypt` for a writer, bucket sync included. A writer needs
  `kms:Decrypt` even if it never reads an index back: multipart uploads use
  it, and so does the checksum HEAD that confirms an upload (see HeadObject
  permissions below).

[AWS object keys](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-keys.html),
[lifecycle rules](https://docs.aws.amazon.com/AmazonS3/latest/userguide/intro-lifecycle-rules.html),
[HeadObject permissions](https://docs.aws.amazon.com/AmazonS3/latest/API/API_HeadObject.html),
[deleting from a versioned bucket](https://docs.aws.amazon.com/AmazonS3/latest/API/API_DeleteObject.html),
[Object Lock](https://docs.aws.amazon.com/AmazonS3/latest/userguide/object-lock-managing.html) and
[SSE-KMS](https://docs.aws.amazon.com/AmazonS3/latest/userguide/UsingKMSEncryption.html).

### Direct S3 writer (experimental)

Use `--store.backend=s3 --store.layer=cache --store.option cache.bytes=10G`
with `--store.option s3.write=true` and a stable `--node.id`. Use a fresh bucket
prefix and the same node id when reopening it. Keep bucket sync and followers
on separate storage. `--store.data-dir` holds disposable node-private scratch.
The index and its authoritative metadata live in the bucket.

The writer can exit after a commit, and the next one with the same node id
continues from there. Starting one while another still runs is safe: the new
one takes over, and the old one's commits fail from then on. Updates that the
old one had accepted but not committed are lost, so count an update as stored
only when its commit succeeds.

An ordinary commit returns after the conditional STATE update. Search the
prefix from an independent read-only node after it refreshes. Set
`store.retention-ms` on the writer at least as high as the readers' retention.
Segment files can grow to 5 TiB. Up to 8 MiB, each file takes one conditional
PUT. Above that, each file takes one Begin request, one PUT per part, and one
conditional Complete request. Through 8,000 MiB, a multipart file takes its
size divided by 8 MiB rounded up, plus two requests. A 16 MiB file takes four
requests and a 24 MiB file takes five. Larger parts step up to 32, 128, 512
and 768 MiB. A 5 TiB file takes 9,944 requests. Retries and readback after
an uncertain reply can add requests. Manifest and STATE writes are separate.

`s3.upload-max-age-ms` defaults to 900000 (15 minutes). The oldest multipart
Begin on an indexing buffer sets its flush deadline. An idle buffer flushes
when due, and a busy one checks at batch release. Subsequent writes keep the
original deadline. The age starts a flush and leaves publication to the
commit path.

Set `s3.merge-tail-bytes` to adjust the per-merge stream limit (default 128 MiB).
The option controls parallelism. Node stats and Prometheus gauges report
current and peak retained tail bytes and upload flight bytes.

Set `--store.option s3.merge-stage-bytes=4GiB` on a direct writer to let
merges copy all numbered input files to local scratch and read them through
mmap. The default of zero uses the range cache. The allowance is shared by
the node. Leave disk space for sort and postings spills and other scratch
users. Use a disk-backed scratch path. On tmpfs, staged files can consume RAM
outside the indexing budget, so leave this option at zero there.

An automatic merge defers when another merge holds the allowance and retries
selection after a short delay. A forced merge uses the cache in that case.
Inputs larger than the allowance and insufficient scratch or copy RAM also
use the cache. Node stats and Prometheus report reservations, copy work,
fallbacks, and deferrals. A restart clears abandoned private staging files.
Merge selection can still read through the range cache before staging begins.

With a full copy grant, each numbered input uses one HEAD and an 8 MiB GET
per range, with up to four ranges in flight. Set `s3.timeout-ms` for the
slowest expected transfer including queueing and retries. At 0.5 MiB/s
aggregate, four 8 MiB ranges need 64 seconds before queueing. The default
60-second timeout can expire and a later merge retry can download bytes again.

When an automatic merge fails because the bucket did not answer within the
retry budget, on its output files or on the reads that feed it, the writer
keeps the inputs and holds all of its automatic merges for 30 seconds before
it selects again. Each further failure doubles the hold, up to 300 seconds,
and a successful automatic merge ends it. The merge failure log line carries
`automatic_store_retry=true`. A forced merge does not wait and reports its
own error. A clean 403 on an automatic merge's upload initiation parks those
inputs until they change or the writer reopens.

The same hold applies when the reply to a multipart completion is lost and
the repeated completion is told `NoSuchUpload`. If the checksum read then
finds no object under that name, or is not answered within the retry budget,
the merge writes its output again under a new name after the hold, and the
log line ends with `proof=absent` or `proof=retry_exhausted`. The first name
is never written again. If the first completion still reaches the bucket
later, its object belongs to no commit: readers ignore it, and a later writer
can reclaim it if its opening sweep lists it. If the checksum read is refused, or the
store reports no full checksum for an object that is there, the inputs park
as before.

Give the writer `s3:AbortMultipartUpload` as well as the permissions for
conditional writes, reads, listing and deletion. Configure an S3
`AbortIncompleteMultipartUpload` lifecycle rule for the writer's prefix.
Set it to at least one day and longer than the slowest expected full write
from Begin to Complete, plus margin. A crash can leave uncompleted parts
that consume storage until the rule aborts the upload. If Begin succeeds but
the client gets no upload ID, the AbortIncompleteMultipartUpload rule also
cleans up that empty upload. A file completed before
the crash is a normal object. A later writer claim can sweep unreferenced
files from older epochs. [AWS multipart permissions](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpuoverview.html) and [AWS incomplete-upload lifecycle rules](https://docs.aws.amazon.com/AmazonS3/latest/userguide/mpu-abort-incomplete-mpu-lifecycle-config.html).

Segment backlog can grow when indexing outpaces the bucket. Direct writing
does not support takeover by a different node ID or periodic orphan collection.

### Bucket sync (experimental)

An exclusive FS writer can publish its collections to a fresh bucket prefix.
Configure the target separately with repeated
`--bucket-sync.option bucket=BUCKET`, `--bucket-sync.option prefix=PREFIX`, and
the same endpoint, region, path-style, ca-file and credentials options as the
S3 reader.
Open the published prefix using the read-only S3 backend above.

Local commits return without waiting for the bucket by default. Set
`commit.wait_for_bucket: true` or pass `?wait_for_bucket=true` on HTTP to wait
for a bucket publication. Collection creation and gRPC schema updates put
`wait_for_bucket` directly on the request. HTTP schema updates use the URL
flag. The writer skips the snapshot interval for the requested generation,
then verifies that CATALOG binds its incarnation. Use the returned
commit token as `min_commit` on a reader under the collection's current name.
The wait has its own deadline, `wait_for_bucket_timeout_ms` (30000 by default).
Timeout or cancellation leaves the local commit intact and reports an outcome
in `bucket`. A later rename or removal can change what the reader finds.

The default minimum interval
between published snapshots is 10 seconds (`--bucket-sync.interval-ms`). Node
and collection stats include `bucket_sync`. Keep the journals beside the
writer's local CATALOG and STATE for restart. Renames, swaps, and removals
publish through CATALOG. Once the authorizing STATE or CATALOG swap confirms,
bucket sync waits `--bucket-sync.retention-ms` (300000 by default) before
deleting retired index files and collection trees. Set it at least as high as
the largest `store.retention-ms` of any reader. A pull through a bucket reader
must finish within this window, or pause bucket syncing on the writer until
the pull finishes. The sync credentials need list and delete permissions.
The node's `bucket_cleanup` stats show removed keys, bytes, and the last error.
Cleanup retries independently and leaves unknown keys alone.

If the local writer recovers an older snapshot into a new incarnation, the
bucket keeps serving the last published incarnation under the collection's
current name. That binding follows renames and swaps. The replica reports the
recovered generation and the path to its `BUCKET_SYNC_HOLD` file. Remove that
file to accept the rollback. The predecessor stays bound until the replacement
has a confirmed bucket tip.

To rebuild a lost writer, start a read-only node over the bucket, copy it with
`luxir pull`, then promote the copy:

```sh
luxir pull http://reader:9402 /data/restored
luxir promote /data/restored
```

The restored writer holds the last commit that reached the bucket. Later commits
on the lost writer are gone. Give it a new, empty bucket prefix: syncing stops on
a prefix that another writer has used.

Set an S3 lifecycle rule with `AbortIncompleteMultipartUpload` for the sync
prefix, for example after seven days. A process crash can leave incomplete parts
that consume storage until the rule aborts the upload. If Begin succeeds but
the client gets no upload ID, the AbortIncompleteMultipartUpload rule also
cleans up that empty upload. Set the age longer than
a normal upload of the largest expected file.

### Opt-in range cache

`--store.layer=cache --store.option cache.bytes=10G` enables one node-wide
range cache over the backend's positional sources. `cache.bytes` is required,
positive, and accepts bytes or binary size suffixes (`MiB`, `G`, etc.). Without
the layer, `shared_fs` and `fs` keep mmap reads and `ram` keeps direct reads.
There is no automatic cache selection. The layer cannot be repeated.

FS sources use a bounded pool of blocking preads on the opened file descriptor;
RAM sources retain and copy from their immutable allocation. Readers pin cached
bytes until their request, operation or persistent resource releases them.
Concurrent reads share fills and resident chunks.

`--store.option cache.headroom=true` is the default. Until pressure requires
reclamation, request reads check residency without recording or charging pins.
Operations and persistent resources still record their pins. A request chooses
its mode on its first cached use of each engine and keeps that choice. When
pressure switches the cache to recording, newer requests record normally; no
resident data is evicted until all older headroom requests finish. The switch
is one-way for the engine's lifetime. `cache.headroom=false` always records.

`--store.option cache.headroom-reserve-bytes=0` selects a gap of one eighth of
`cache.bytes`. A positive byte size overrides that gap and must be below the
cap. Switching starts at the larger of this gap and the background reclaim
reserve. This gap stays available to fills during the drain; it is not an
additional reservation or an allowance to exceed the cap. Long requests can
delay the drain, and a cold ask that cannot fit during it is read past the
cache (below).
A smaller tenant or node allocation cap can trigger switching before the
cache's own threshold. Closed files also wait for existing headroom readers,
without making every new request delay their eventual teardown. File identity,
including its incarnation and immutable version, prevents a replacement name from reusing old
bytes. This is a memory cache, not a local disk cache or a write buffer.

The cap includes data, per-file state and engine bookkeeping. Incarnation file
allocations are charged once through incarnation, tenant and node accounts; shared
engine bookkeeping belongs to the node. Over RAM, the existing storage account
also contains the original RAM files and enforces `--store.ram-limit-mb` when
set. Opening a source does not copy or charge the original file again. On FS,
`memory.storage_ram` now reports cache allocations, and collection
`storage_ram_bytes` includes its file data and metadata. This cap is separate
from indexing RAM and request heap budgets; size their sum for the node.

Leave room outside `cache.bytes` for page tables, allocator overhead, the
buffered filesystem page cache and other node work. Many readers still pin
whole parts, and persistent readers retain catalogs, dictionaries and overlays.
Choose a cap large enough for those owners plus simultaneous requests and fill
bookkeeping. Unpinned chunks can be evicted; pinned chunks cannot.

A full cache makes a search slower, not fail. A required read that finds no room
evicts. If that does not help, because other requests or the request itself hold
the room, the read does not wait but goes past the cache: into an unlinked
scratch file in the node's private directory (`node/tmp` under the data directory, or a remote store's
local directory; the system's temporary directory, `TMPDIR`, where the backend
has none, as for a read-only node on an object store), mapped for as long as the request holds it. Its pages are
ordinary page cache, which the kernel writes back and reclaims, so they are
outside `cache.bytes` and cost disk space instead of memory. They count toward
`cache.request-pin-bytes`. They are not shared
between requests or kept for the next one: a search that reads past the cache
reads the source again every time. Bookkeeping may exceed `cache.bytes` by a
64th (at least 256 KiB) while that happens; data never does.

Rising `overflow_reads` means the cap is too small for what single requests pin.
Raise `cache.bytes`, and keep free disk space for `overflow_live_bytes`.

`--store.option cache.overflow-bytes=20GiB` limits the disk space those reads
hold at once, merges included (default: twice `cache.bytes`, at least `4GiB`);
`0` turns them off. Files that reads are done with are reused or freed within
seconds; on a busy disk they can take up to as much again. Overflow reads also leave `indexing.min-free-disk-mb` plus 512 MiB
free on the disk. On tmpfs, where the pages are memory, they are off unless the
option is set. When the limit, the disk or a directory that cannot be written
leaves no scratch space, a read waits up to two seconds for room in the cache. A required read
still fails with `cache_memory_limit` when that did not help either, when
bookkeeping exceeds its allowance, when an allocation limit of the tenant or the
node refuses the bookkeeping, or on the `ram` backend, which uses no disk.

Each open cached file reserves address space the size of the file. Only the
chunks that reads fill use memory, and cgroup memory limits count only those.
Two host settings count the reservation itself: strict overcommit
(`vm.overcommit_memory=2`) charges it to the commit limit, and an address space
limit (`RLIMIT_AS`: `ulimit -v`, or `LimitAS=` under systemd) caps the sum of
the open files' sizes. With either, opening an index file larger than they
allow fails with ENOMEM, and the error names the setting. Run a node with the
cache layer under `vm.overcommit_memory` 0 (the default) or 1 and with no
address space limit. The layer logs a warning at startup when either is set.

`--store.option cache.chunk-bytes=16KiB` sets the unit the cache fetches and
holds (default `64KiB`; a power of two from `4KiB`, or the page size if larger,
to `64KiB`). Smaller chunks waste less on scattered point reads, such as vector
rescoring, and take more requests to the backend and more bookkeeping for the
same bytes.

These options shape how the cache reads its sources:

- `cache.max-read-bytes` (default `4MiB`, at most `1GiB`): the largest single
  source read, merged runs included. A source's own preference can lower it
  (S3 prefers 1 MiB).
- `cache.merge-amplification` (default `1.25`, 1 to 64): how far one read may
  stretch across chunks nobody asked for, as bytes read over bytes asked.
- `cache.merge-gap-bytes` (default `0`, at most `1GiB`): a gap of chunks nobody
  asked for that one read always stretches across to reach the next missing
  run, whatever it amplifies, within the largest read. `0` uses the gap the
  source declares: zero for the built-in sources. Over a remote backend, such
  as S3, set it to roughly the per-request latency times the throughput,
  trading bytes for requests.
- `cache.io-threads` (default `4`, 1 to 1024): threads of the `fs` and
  `shared_fs` backends' pread pool, which is also how many reads each cached
  file keeps in flight. Other backends ignore it.

`--store.option cache.request-pin-bytes=256MiB` optionally caps each request's
union of retained physical chunks, including readable slack. The default is
`0` (unlimited). It applies to recording requests only; a headroom request is
not charged retroactively when the cache switches. It is separate from the
request heap breaker, and bytes shared
by several requests count toward each request's entitlement but only once in
physical storage accounting. Profiles report `pinned_bytes` and
`pinned_peak_bytes` separately from heap memory. Operation and persistent scopes
are not subject to this request ceiling. A profile's `pin_protection` is `none`,
`headroom`, `recorded` or `mixed` across the engines it used. Pin bytes mean
charged eviction entitlement, not bytes accessed: a headroom-only request
reports zero current and peak pin bytes while physical cache memory remains
charged to storage.

Profiles also count the cached reads a request waited for: `read_rounds` is
the number of cache rounds it submitted with at least one range its scopes did
not already protect, `read_ranges` those ranges and `read_bytes` their lengths.
They cover every thread and streamed batch of the request. A range counts
whether the cache then finds it resident, joins another request's fill or reads
it from the source, so on a warm cache they show how often a request left its
fast path rather than source traffic. Reads into shared reader state, such as a
segment's catalog, do not count, nor do the reads that fetch stored fields
for hits or that load cached IVF lists for a vector search, which use their own
read scopes; and RAM and mmap storage, whose views cost
nothing, count zero. Node stats sum them over finished searches as
`service.search_read_rounds`, `search_read_ranges` and `search_read_bytes`.

`source_requests` and `source_bytes` count the physical side of the same reads:
the preads or object GETs the store sent for fills the request started, retries
included, and the bytes they returned, as of the reply. A warm search sends
none, and a fill another request started counts there. The same stored field and
IVF list reads are left out. Node stats sum them as
`service.search_source_requests` and `search_source_bytes`.

Node stats expose `memory.range_cache`: `mode`, `draining`,
`headroom_requests`, `headroom_reserve_bytes` (the effective switch gap),
`switch_time_ns` (steady-clock timestamp, not Unix time), `switch_reason`
(`none`, `reserve`, `required_admission`, `explicit_reclaim`), `drain_ns`
(elapsed during a drain, final afterwards), `drain_admission_failures` and
`closed_grace_bytes`. Counts are independently sampled. Drain failures and
long drain durations indicate that the gap or available memory is too small
for the requests in flight. Prometheus exports these as `luxir_range_cache_*`
series, with drain duration in seconds; the steady-clock switch timestamp is
JSON-only. Mode and switch reason are labels on `luxir_range_cache_info`.

The same object reports what the cache holds and what it has done since the
node started. `capacity_bytes` and `chunk_bytes` are the configured cap and the
unit the cache loads and evicts. `charged_bytes` (with `peak_charged_bytes`),
`engine_bytes` (the engine's own bookkeeping within it), `resident_bytes`,
`loading_bytes`, `stale_chunks` and `files` are point-in-time. The rest are
monotonic totals, so a benchmark can diff them around a run: `fetches` and
`fetch_bytes` (source reads and the chunk bytes they loaded; their ratio to the
bytes a query asked for is the chunk read amplification), `fetch_failures`,
`fetch_retries`, `joins` (required asks that waited on another ask's fetch),
`gap_bytes`, `advisory_dropped`, `admission_attempts`, `admission_waits` and
`admission_failures` (required asks that found the cap reached, those that
waited for room, and those the cache refused), `overflow_reads`,
`overflow_bytes` and `overflow_live_bytes` (required reads served past the
cache, their source bytes, and the disk space they hold now), `passes` and
`discarded_chunks` (evictions). A warm query raises none of the fetch totals.
Prometheus exports them as `luxir_range_cache_*` gauges and `_total` counters
under the same names.

Ordinary `openFile`/`readAll` reads, including immutable control files, use the
cache. Atomic publication reads (`STATE` and catalog observations through
`readPublished`) and streaming checksum verification use the source directly;
verification's later mapped image uses the cache over the same verified handle.
Writes, publication, sync and deletion keep the backend's behavior. The core
read-only and checked wrappers remain outside the configured layers.

- `RESOURCE_EXHAUSTED` / `cache_memory_limit`: required work could not fit after
  bounded reclaim and could not be read past the cache either: no scratch space,
  bookkeeping used up its allowance, or the backend is `ram`. Diagnostics name
  needed, budget, charged, loading and observed pinned bytes. Advisory work that
  cannot fit is dropped. During the headroom drain the message explicitly says
  `headroom drain`, no reclaim scan is reported, and `drain_admission_failures`
  increments, also for a read then served past the cache. Required work never
  waits for capacity it might itself retain.
- `RESOURCE_EXHAUSTED` / `request_pin_limit_exceeded`: the request's optional
  pin ceiling was exceeded, independently of its heap limit.
- `UNAVAILABLE` / `storage_read_expired`: an already opened source lost missing
  bytes, for example NFS `ESTALE`. The error includes immutable file identity and
  the original error. Retry the request after freshness catches up; the failed
  request never substitutes a newer snapshot. This is distinct from replication's
  `NOT_FOUND` / `snapshot_expired`.
- `UNAVAILABLE` / `deadline_exceeded`: the gRPC call deadline passed before the
  search finished. A cancelled call, a connection the server has closed or a
  stopping server ends the search as `request_cancelled`. With the range cache
  layer, the storage source also gives up reads it has not started for such a
  search; a transfer already under way finishes. Another search that shares an
  abandoned fill reads the range again.

### Retention and freshness

At startup the node opens its collections `--store.open-threads` at a time
(default `8`; `1` opens them one after another), each on its own thread. On a
remote store an open is a series of round trips, so this keeps a restart from
growing with the number of collections times the store's latency. With
`--store.verify-on-open=full` they open one at a time.

On cached storage (the `cache` storage layer), an exact (flat) kNN scan never
pins a vector column whole. A scan that reads most of the vectors pins windows
of `--knn.scan-window-bytes` (default `8MB`, rounded down to whole vectors) in
turn and advises the windows of the next `--knn.scan-ahead-bytes` (default
`64MB`) while it scores, so their fills run together. A window is released when
the next one loads, so a scanning thread pins one window per segment. A filtered
scan that reads fewer than half of the vectors advises and pins only the vectors
it reads. This bounds what a request pins and what a selective search fills.
When the cache needs room it first takes windows a scan is done with, so a scan
of a column larger than the cache displaces little of what other searches use. A
column that fits stays resident while nothing else needs the room. Mapped and RAM files
are scanned in place.

The exact rescoring of approximate (IVF) candidates on cached storage reads its
candidates' vectors of every segment together: each of its two stages waits on
one read round whatever the number of segments, and the first stage also asks
for the vectors the second most likely needs, so that the second usually finds
them resident. A stage whose vectors span more than
`--knn.rescore-round-bytes` of cache chunks (default `64MB`), or than the
request's pin limit, reads them in consecutive rounds of at most that much,
releasing each before the next, which bounds what the rescore pins. Where a
segment's candidates cover at least half of its column's chunks, the rescore
reads them window by window, as a scan does, instead of vector by vector.
These settings never change results.

Returning a vector field (or another fixed-size binary column) in a search
response on cached storage reads only the returned documents' values: each
segment's hits pin their rows in one read round, so a top-10 fills ten rows,
not the column. A round the request's pin limit refuses is split into smaller
ones.

IVF vector overlays on cached storage are never pinned whole and hold no pins
between queries, so the cache can be smaller than the overlays. A kNN query
reads the FAISS headers and list sizes of all the overlays it searches in one
read round, then each search round reads the inverted lists it probes, of every
segment, in one read round, released once they are scanned. A round whose lists
span more than `--knn.list-round-bytes` (default `64MB`, counted in whole 64 KiB
cache chunks, at least one scan unit) reads them in consecutive rounds of at
most that much, releasing each before the next. The setting never changes
results. The FAISS header (centroids and codebooks) of each searched overlay is
still decoded onto the heap and kept with the segment.

`--store.retention-ms` keeps superseded commits and their files for that many
milliseconds after their successor is published. After a restart, every older
commit gets a full window. It defaults to 0 on exclusive stores and 300000
(5 minutes) on shared stores; an explicit value overrides either default. Readers
on other nodes must refresh more often than this window. The same window covers
retired incarnation trees on delete or replacement; their catalog timestamps
survive restart. Allow a margin for clock skew between nodes for these wall-time
deadlines. Follower pins keep their existing limits.

Shared stores poll catalog selection and the selected `STATE` on the control
executor. `--store.refresh-poll-ms` defaults to `min(1000, retention/4)`;
`--store.refresh-margin-ms` defaults to `retention/2`. Values must satisfy
`0 < poll < margin < retention`; shared storage cannot disable retention.
A search with a `min_commit` that the node has not observed brings the next poll
forward, to at most one every 100 ms.
Use the same retention setting on all nodes sharing a store; readers do not
negotiate the writer's retention window.
A successful unchanged observation renews freshness. Observations are dated
from their start, including time spent opening a reader; commits published
during that open are followed on a later poll. Requests older than the
admission margin are refused with `UNAVAILABLE` / `storage_refresh_stale` until
a poll succeeds. Existing requests keep their bound snapshot. A missing source
file during a read remains `UNAVAILABLE` / `storage_read_expired`, including its
file identity; this is separate from replication pin expiry.

Index stats expose effective values and observation age under `freshness`.
`refresh_lag_ms` is observation age beyond the poll interval, not commit age;
an idle index can remain fresh indefinitely. Prometheus exposes the matching
`luxir_storage_*` gauges and observation, failure and rejection counters.
Local `ram` and `fs` stores have no polling or freshness policy. Shared-store
read-only nodes follow new commits and catalog selections; writers still need
explicit assignment and attach for a new collection.

## Shared filesystem

Use `shared_fs` when several nodes share one filesystem. Set the same data root
and a distinct, stable node id on each node:

```bash
./luxir --store.backend=shared_fs --store.data-dir=/srv/luxir/shared --node.id=search-a
```

Each node writes only its assigned collections and owns `node/<id>/` for private
state and write temps. `write.lock`, `tmp`, `replication.json` and
`.luxir-publish.lock` are reserved node ids. The backend refuses followers and
private roots containing `replication.json`. It excludes `fs` writers on the same
root and refuses a second writer with the same node id. Run one `shared_fs` node
per process: NFS locks are process-scoped.

A writer can exit after a commit, and the next one with the same node id
continues from there, on any machine that mounts the root.

NFS requires NFSv4 with working server-side locks: no `nolock` or
`local_lock=flock|all`. A node stalled past its NFSv4 lease between compare and
rename can lose its lock and overwrite a newer STATE. Files stay intact, but
acknowledged commits can drop out of STATE. Reads use mmap by default; the
opt-in cache layer uses positional reads. Set retention X
larger than any query, with a margin for reader refreshes and clock skew.
Deletion and replacement keep retired incarnation trees for the same window.

## Read-only nodes

An `fs` writer holds `node/write.lock` exclusively until exit. A `shared_fs`
writer holds it shared plus an exclusive `node/<id>/write.lock`. These are
admission locks. Publication and deletion serialize through a process-local
mutex and `flock` on `.luxir-publish.lock` in the publication directory. The
check and install hold the lock; file and directory fsyncs run outside it.

`--read-only` opens an existing data directory without that lock:

```bash
./luxir --read-only --store.backend=fs --store.data-dir=/srv/luxir/data
```

A read-only node requires an existing data directory and writes no files.
It serves searches, schema reads, and `_stats`.

Use it to query a directory another instance is writing, or to inspect one
offline without risking a stray write. Current limitations:

- **The view does not advance.** A read-only node opens its index view at
  startup and never reopens, so later commits are invisible until it restarts.
- **`_stats` describes the same snapshot as searches.** Directory byte totals
  (`files=true`) still reflect the files present when stats are requested.
- **Pinned files are not reclaimed.** Segment files are held open by `mmap`, so
  files the writer deletes stay on disk until the read-only node exits. A
  long-lived read-only node against a busy writer holds disk space that `du`
  attributes to no visible file.

Restart the read-only node to pick up newer commits and release pinned files.
For a continuously refreshed copy with its own storage, use
[`--replicate-from http://writer:9402`](replication.md).
Followers own their local data directory and install verified snapshots without
constructing an index writer.

## Running out of disk

A flush that runs out of disk can lose updates that were already acknowledged,
so a writer on local disk stops taking documents before the disk fills. While
the data disk has less than `indexing.min-free-disk-mb` free (default 512, 0
disables the floor), requests that add documents answer `unavailable` with code
`disk_full` and index nothing; retry them once space is freed. Deletes, commits
and searches still run. A write that does hit a full disk or quota reports the
same code. The floor is a margin, not a guarantee: keep it above what the
flushes and merges in progress can write.

## Moving a collection

Placement code moves a writer between nodes sharing one store with
`source.detachCollection(id, targetNodeId)` followed by
`target.attachCollection(id)`. Detach writes a final commit, closes the writer,
and changes the catalog assignment. It does not delete the collection or change
its incarnation. Concurrent updates are either in the final commit or refused
with `read_only`; none is acknowledged and then lost. A failed final
commit refuses the detach: the collection stays loaded and assigned here and
takes updates again, so the detach can be retried. `detachCollection(id,
targetNodeId, true)` hands off anyway and discards what was not published. A commit
failure that leaves the writer unable to commit again does not refuse the detach:
it hands off and then reports the failure. A writer
that had already failed (its collection answers "unavailable") skips the final
commit and detaches successfully, dropping its unpublished updates unless an
unresolved STATE swap publishes them before the target claims the writer.

The source then answers "served by <target>"; the target serves the collection
after attach succeeds. Followers keep their copies, and the source keeps its
session cache policy for a later re-attach. If the old owner is dead, use
`target.attachCollection(id, true)` to take over its assignment and fence its
writer. Without force, attach requires the assignment to name this node.
These are writer-node engine hooks; read-only nodes and followers refuse them.
Nodes with bucket sync configured refuse attach, detach, demote, close and reopen.
`demoteCollection(id)` instead stops only the writer: it commits, closes, and keeps
serving reads. `closeCollection(id)` commits, closes and unloads the collection
on this node and keeps its assignment. A failed commit refuses the close as it
does a detach, and `closeCollection(id, true)` discards instead. A writer that had already failed (its
collection answers "unavailable") skips that commit: close drops its
unpublished updates and succeeds. Afterwards the collection answers
"unavailable" (closed on this node) here until it is attached again, and a
second close fails with "not found", as there is nothing loaded to close.
`attachCollection(id, Collections::Role::READ_ONLY)` serves a
collection without a writer or an assignment. A read-only node loads its collections
itself, so it normally has the collection already, and a collection closed there is
loaded again at its next refresh.
Such a view serves the snapshot it opened until a publisher advances it. On
shared storage the shared-store refresh does that, as on a read-only node;
otherwise the engine does not fetch newer commits for it.

## Collection lifecycle

Create and delete collections with `POST /collections/_create` and
`POST /collections/_delete` (or unary `luxir.Admin/CreateCollection` /
`DeleteCollection`). Deleting a collection also deletes its stored data; there
is no undo. `GET /collections` (canonically `/collections/_list`) returns the
sorted collection names, including any that failed to load;
`/_stats?collections=true` has the per-collection detail.

Rename with `POST /collections/_rename` and `{"from":"old","to":"new"}`.
Swap with `POST /collections/_swap` and `{"a":"live","b":"staging"}`.
Both operate within one tenant; use `/tenants/TENANT/collections/...` to select
it. The gRPC calls are `RenameCollection` and `SwapCollections`. Rename requires
a free destination and swap requires two active collections. Read-only nodes
and followers reject both operations.

Swap checks that the two collections have the same search settings and
synonym sets. The order of map keys does not affect the comparison.
If entries differ, the error names them and has code `settings_differ`
(HTTP 409 or gRPC `FAILED_PRECONDITION`). Write the entries you want to keep
into both collections, or pass
`"allow_different_settings":true` in the swap request. A schema write admitted
during a swap can reach either collection, like any other request.

Each operation changes the catalog once, then changes each name's lookup binding.
No files move and commit ids remain unchanged. A request keeps the collection
it resolved at admission. During a swap, each lookup may see the old or new
binding for that name; both names may briefly resolve to the same collection.
Indexing into a name during a swap is undefined.
Collection metrics, storage charges and cached data follow the incarnation.
Session cache-size overrides follow names and apply to their new selections.
Followers apply ready bindings independently, reusing incarnations they already
have. A stuck download does not delay unrelated names. A lagging name keeps its
old data only if the source has not assigned that data to another name;
otherwise it is unavailable until its replacement is ready.

Deletion is synchronous and wins over concurrent use. When the call returns,
the name resolves to nothing, the on-disk data is gone, and the name can be
recreated as a fresh empty collection. New requests receive
`collection_unavailable` while deletion is in progress. Searches already
executing keep their index view and complete normally.
Deletion waits for indexing work already accepted, including a running merge,
so deleting a collection mid-merge can take as long as that merge. Running
merges are not aborted. A delete dispatched by HTTP or gRPC holds a control
thread and the tenant's lifecycle lock until the drain finishes. Detach
commits and drains the writer under the same lock on the caller's thread.
See [Threads and streaming backpressure](#threads-and-streaming-backpressure)
for the effect on queued work.

On the filesystem backend, incarnations live at `t/<tenant>/i/<id>/`.
A tenant's `CATALOG` maps collection names to active incarnations and records
reservations and retirements. Single-tenant deployments use tenant `t0`.
Incarnation ids are millisecond timestamps in 11 lowercase hex digits, allocated
monotonically by the catalog. The root `LAYOUT` marker identifies this format.
A refused directory reports `data directory <storage description>: ...`, naming
the storage and the unsupported marker or first few root entries. Startup,
`luxir promote` and `luxir pull` exit with status 1, reporting `Startup failed:`,
`Promote failed:` and `Pull failed:` respectively. For another layout marker,
reindex into an empty directory or `luxir pull` from a node running this build.
For a non-empty directory without a marker, check the path or finish an
interrupted copy; an empty read-only directory needs a writer started once to
create the marker. Node-private state,
including `write.lock` and `replication.json`, lives under `node/`.
Each commit records its index format version. A collection written with another
version is listed as failed to load, with both versions in the error, and must
be deleted and reindexed.

Deletion removes the name from the active catalog and marks the incarnation
retiring. A previously active incarnation keeps STATE and its tree for the
retention window, timed in the catalog after retirement becomes visible. Once
due, its assigned node deletes STATE, then the tree, then the catalog entry.
Handoff transfers pending retirements with the live incarnation. The name can
be re-created immediately with a new incarnation id. Never-active reservations
are discarded immediately; followers preserve reserved downloads.

Startup and the HTTP periodic expiry tick finish due retirements. Without HTTP,
trees wait for the next startup. If deletion fails partway (for example an I/O
error), the name stays unavailable
with the recorded error and the delete can simply be retried. Deleting a
collection that failed to load at startup is also the supported way to clear
its broken on-disk state.

### Splitting a collection

`POST /collections/_split` (gRPC `luxir.Admin/SplitCollection`) divides a
collection's documents among new collections of the same tenant, so a
collection that keeps growing can be served, merged and retired in parts, or
handed to other nodes:

```sh
curl -s localhost:9402/collections/_split -d '{"from":"logs","parts":2}'
```

```json
{"from":"logs","parts":[{"name":"logs_0","docs":5120344,"segments":7},{"name":"logs_1","docs":5098771,"segments":8}]}
```

`parts` names the new collections `<from>_0`, `<from>_1`, and so on; `to`
names them explicitly instead. Every name must be free. Either all parts are
created or none is.

- The source commits first, and the parts hold exactly that commit. The source
  is not changed: delete it, or keep it, when the parts are in place. Updates
  it accepts after the split began are in no part, so stop writing to it first.
- Without a `key`, each part receives whole segments, largest first, each to
  the part with the fewest documents so far. The collection needs at least as many segments with
  documents as there are parts. Segment files are linked, not copied, on
  backends that support hard links, so a split takes about as long as a commit
  and needs no extra space until the parts merge.
- A part keeps the source's schema and continues its update versions; it is
  an ordinary collection and accepts updates, schema changes and merges of its
  own.
- Which part holds a document depends on the segment it landed in, not on its
  ID. Use a segment split for data that is no longer updated (logs, events,
  closed periods), or send each later update or delete to every part.
- A follower downloads each part in full, since it is a new collection.

With a `key`, each document goes to the part its key value selects, so later
updates and deletes can be routed to the one part that holds the document:

```sh
curl -s localhost:9402/collections/_split -d '{"from":"users","parts":4,"key":"id"}'
```

- The part of a value is `xxh3_64(value) % parts`, with seed 1 over the value's
  UTF-8 bytes as indexed. Numeric IDs use their canonical string form. Send each
  later update to `<from>_<part>` (or the `to` name at that position).
- The key is `id` or an indexed string field, not a flattened one. A document
  with several values goes with its least one; a document without the key goes
  to the first part. A segment that holds the key without indexing it (written
  before the field was indexed) refuses the split: reindex those documents
  first.
- Every segment holding documents of several parts is linked into each of
  them, with a live-documents file that hides the documents of the other parts.
  The split itself writes only those files, but until a part rewrites its
  segments it searches and stores the hidden rows too, and term statistics
  still count them. Merges skip the largest segments, so reclaim that space
  with a forced merge of each part once it is in place: an update request with
  `"commit": {"max_segments": 1}` (see [Visibility and commits](indexing.md#visibility-and-commits)).

## Visibility policy

Updates become visible to searches at commit. An
immediate `"commit": {}` waits until a
new index view is published. `commit_within_ms` can coalesce publication and
return before the update is visible while still bounding staleness.

Search `freshness_ms` expresses how stale a reader may be; `0` requires the
latest commit. The commit (or schema update) opens the new reader on the
indexing side before it publishes the view, so searches start on it without
reopening anything and the first search after a commit costs no more than
the others. A collection with no search in the last minute skips that open,
and if it fails (logged as a warning) the same applies: the first search that
needs the view reopens it; meanwhile searches the previous reader still
satisfies keep using it, and those that require the new view (by freshness, or
after a schema change) wait, counted in `service.reader_wait`. Decide these together:

- Interactive writes that must be read immediately should use an immediate
  commit.
- Sustained feeds should use a positive commit interval rather than publishing
  a new view for every small update.
- Forced merges are a maintenance action, not part of a routine commit.

`max_segments` and `wait_for_merges` are explicit maintenance controls. A
normal commit lets background merging choose the layout while ingest and search
continue.

## Network ports and security

By default Luxir listens on four ports, with a data and an admin listener per
protocol. Search-only listeners are opt-in.

| Surface | Port | Binds | Control |
|---|---:|---|---|
| HTTP/JSON data | 9400 | `--server.host` | `--server.http.port` or `-p` |
| gRPC data | 9401 | `--server.host` | `--server.grpc.port` (HTTP port plus one) |
| HTTP/JSON admin | 9402 | `--server.admin.host` | `--server.admin.http.port` (HTTP port plus two) |
| gRPC admin | 9403 | `--server.admin.host` | `--server.admin.grpc.port` (gRPC port plus two) |
| HTTP/JSON search | disabled | `--server.search.host` | `--server.search.http.port` |
| gRPC search | disabled | `--server.search.host` | `--server.search.grpc.port` |

The gRPC data listener can listen on a
[Unix domain socket](#unix-domain-socket) instead of its port.

All bind addresses default to `127.0.0.1`. The data listeners serve search, update,
and the read-only views clients need (collection lists, schema reads, health).
The admin listeners serve collection lifecycle, schema changes, cache control,
`_stats` and `/metrics`, and the replication and snapshot routes followers
use; the data listeners answer those with 404 `wrong_listener` (gRPC:
`UNIMPLEMENTED`). Disable HTTP with `--no-http`. `--server.admin.combined`
serves both halves on the data listeners, for single-host development only.

Set a search port to enable that transport. A port of `0` requests an
OS-assigned port, which Luxir logs at startup. `--no-http` disables the HTTP
search listener along with the other HTTP listeners. Enabled search listeners
use the same TLS settings and transport thread settings as the data listeners.
Each gRPC listener has its own transport memory quota.

Point your proxy or gateway at the search-only ports. They allow searches and
health probes. Clients that reach them can run any search on any collection.
See [Security](security.md). With the gRPC data listener on a
[Unix domain socket](#unix-domain-socket), a client on the same host can write
while the network can only search.

### gRPC only

`--grpc-only` (the same as `--no-http`) starts no HTTP/JSON listener. gRPC
serves indexing, search, schema and collection administration, statistics,
cache control and the standard health service, on the same data and admin
listeners as before. A gRPC-only node does without the things only HTTP offers:

- Prometheus `/metrics`, collection listing and tenant administration.
- Serving as a replication source or peer. A follower can still run with
  `--grpc-only`, since it connects out to its source over HTTP. With a Unix
  socket and no gRPC port, set `--replication.follower-id` so that a restarted
  follower keeps its name.

### Unix domain socket

For a client on the same host, or a sidecar container sharing a volume with
Luxir (for example a Kubernetes `emptyDir`):

```bash
./luxir --grpc-only --server.admin.combined \
  --server.grpc.unix-socket=/run/luxir/luxir.sock
```

The option takes a path or a `unix:///path` address, and clients connect to
`unix:///run/luxir/luxir.sock`. The socket belongs to the gRPC data listener:
it serves what that listener serves, with TLS when `--tls.cert` is set. A
socket path is not a certificate name, so a TLS client must say which name to
verify (in gRPC C++, `ChannelArguments::SetSslTargetNameOverride`). With a
socket configured, the data listener opens no TCP port unless
`--server.grpc.port` is also given, in which case it listens on both.

The socket does not affect the other listeners. The command above has no
network listener at all: `--grpc-only` drops HTTP, and
`--server.admin.combined` serves administration on the data listener, so anyone
who can open the socket can also create and delete collections. Without
`--server.admin.combined`, the admin gRPC listener stays on TCP (port 9403 by
default).

- The parent directory must already exist and be writable.
- A socket file left by a process that did not shut down cleanly is removed at
  startup. Startup fails if the path holds anything else, or a socket that
  still accepts connections. A graceful shutdown removes the socket.
- The socket's mode is `0660`; change it with
  `--server.grpc.unix-socket-mode`. A client needs write permission on the
  socket, so it must run as the same user or group. In a Kubernetes Pod, set
  `securityContext.fsGroup` so that containers running as different users
  share the group of the files on the volume.
- Linux limits socket paths to 107 bytes.

### HTTP connection limits

The HTTP server bounds what slow, idle or numerous clients can hold:

```bash
./luxir \
  --server.http.header-timeout-ms=10000 \
  --server.http.body-timeout-ms=30000 \
  --server.http.idle-timeout-ms=60000 \
  --server.http.max-connections=0 \
  --server.http.max-buffered-body-bytes=0
```

| Option | Default | Effect |
|---|---|---|
| `header-timeout-ms` | 10000 | A new connection must send its first bytes, and a request its complete headers from their first byte, within this time. |
| `body-timeout-ms` | 30000 | The longest a request body (buffered JSON or streaming NDJSON) may go without delivering bytes. It times inactivity, not duration: an NDJSON stream that keeps sending runs as long as it likes. |
| `idle-timeout-ms` | 60000 | How long a keep-alive connection may wait for its next request. |
| `max-connections` | `0` | Open HTTP connections. Past it, a new connection is closed as soon as it is accepted. `0` is half the process's soft `RLIMIT_NOFILE` (logged at startup); `-1` is unlimited. |
| `max-buffered-body-bytes` | `0` | Node-wide bytes of buffered (non-streaming) request bodies being read or served. `0` is 8 x `--indexing.max-request-body` (256 MiB by default). |

A timeout closes the connection; `0` disables one. A request whose headers
have begun but not finished is first answered `408` (`request_timeout`); the
other timeouts close without a response. The
timeouts only count time the server spends waiting on the client: a request
the server is executing, a commit or replica wait, and an NDJSON stream whose
reads are paused for backpressure (`--indexing.max-inflight-batches`, a
checkpoint, a commit) are never timed out, however long they take. Response
delivery to a slow reader is bounded separately by flow control (see
[Threads and streaming backpressure](#threads-and-streaming-backpressure)).

A buffered body with a `Content-Length` reserves its whole length before any of
it is read; a chunked body reserves as it arrives. A request that would take
the node past `max-buffered-body-bytes` is answered `503` with error code
`buffered_body_limit` and `Retry-After: 1` without reading its body, and the
connection closes. A request is always admitted while no other request holds
buffered bytes, so a cap below `--indexing.max-request-body` limits concurrency,
not size. Reservations are held until the response completes. NDJSON streams
do not reserve: their memory is bounded per connection by
`--indexing.max-inflight-batches` and the stream batch sizes.

A failed accept (for example `EMFILE`, out of descriptors) is retried after an
exponential backoff from 10 ms to 1 s instead of immediately. Refused
connections and accept failures log at most one warning per 10 s.

Luxir runs behind your application, which decides who may do what. Whoever
reaches a data listener can read and write every collection, and whoever
reaches an admin listener can delete collections and download index files.
Tenants keep names apart; they are not permissions or quotas. Keep the admin listeners on loopback
or a management network, firewall both, and enable TLS on any listener that
leaves the host. [Security](security.md) covers TLS, mutual TLS, FIPS mode, and
how errors are reported without internal detail.

## Health and logging

HTTP liveness:

```bash
curl http://localhost:9400/health
```

```json
{"status":"ok"}
```

gRPC registers the standard health service. `/health` is process liveness, not
a deep read/write check of every collection or storage device.

### Readiness and load balancers

`GET /ready` returns 200 when a load balancer can send this node traffic and
503 otherwise. The data and admin listeners include a `reason` with the 503.
Point load balancers and Kubernetes readiness probes at `/ready` and send
liveness probes to `/health`. Restarting a follower that is catching up only
delays it.

A writer opens its collections before it listens, so it is ready as soon as it
answers. A [follower](replication.md) is ready once it has read its source's
catalog and installed, for every collection listed there, at least the commit
the catalog announced. It does not wait for a collection the source reports
unavailable or one whose sync failed three times. A follower restarted while
its source is unreachable is ready on its installed copies. Once ready, a node
stays ready until it is stopped: replication lag and failed collections are visible
in [replication status](replication.md#diagnose-status) and statistics, and do
not take the node out of rotation. A shutdown signal does: `/ready` answers 503
for the whole drain.

```yaml
livenessProbe:
  httpGet: {path: /health, port: 9400}
readinessProbe:
  httpGet: {path: /ready, port: 9400}
```

Operational statistics and Prometheus metrics are described in
[Stats and monitoring](#stats-and-monitoring).

Filesystem publication syncs data files and their directory entries, then writes
an immutable `commit_<index_gen>.<epoch>` candidate with a length and xxh3
checksum footer. It acknowledges the commit only after a durable conditional
update of the incarnation's `STATE` tip. Each writer open claims a new epoch;
a superseded writer cannot advance that tip. Segment files carry their creator
epoch, and later live-doc and overlay files also carry their writer's epoch.

Startup follows `STATE`, not the highest candidate filename. If its manifest is
invalid, recovery scans older candidates whose referenced files are present
with matching sizes, and copies the recovered snapshot into a new incarnation.
By default startup does not hash data files (see
[file integrity checks](#file-integrity-checks)).

Once the new tip is durable, obsolete manifests and unreferenced data become
eligible for removal after their retention window and any follower pins expire.
The first sweep after startup (a writer's at open, a follower's after its first
advance) holds older manifests and their files for one full retention window;
later sweeps do not extend it. Writer startup sweeps unreferenced index files
from fenced, older epochs; it leaves files of newer epochs alone. On a bucket
that sweep runs after the writer accepts updates, since listing a large index
takes many requests; closing the collection waits for it. While older
manifests exist it holds all of these files for that window, including output
a crash left before any commit referenced it. Each restart begins a new window,
so a writer that keeps restarting sooner than that frees none of them.
A removal that fails is retried by later retirements, up to 64 files each,
least recently tried first, until it succeeds; up to 4096 failed files are
remembered. A direct bucket writer hands removals to a background queue, which
retries a failed delete once after one second, then every five minutes.
Configuration errors such as HTTP 403 go straight to the five-minute delay.
The worker warns when a key enters that delay. Whatever is still left goes
with the next writer startup's sweep.
Exclusive startup adopts the catalog and cleans up abandoned trees. Shared
startup cleans up only this node's entries and logs uncataloged trees.
Once retention is due, removal durably deletes `STATE` first, fencing existing
writers, then removes the incarnation directory and its catalog entry. Only
catalog reservation can
create STATE; claiming a writer or installing a snapshot requires it to exist.
Writer incarnation ids are never reused. A follower can reserve a deleted source id again;
its fresh STATE owner distinguishes that lifetime from earlier publications.

Replication pin counters are described in the
[replication reference](replication.md#reference). Replication file transfers have
a fixed 60 s idle deadline per socket write, reset as writes complete. Ordinary
HTTP responses have no write deadline.

Publication and data-file temps live in the node-private `tmp/` directory. A
write that fails removes its own temp. A writable factory empties only that
directory after taking its admission locks; read-only opens leave it alone.
Publication lock files are reserved and hidden from listings.

Retirement removals are not directory-synced: a crash may restore obsolete
names, but the durable tip does not reference them. If the first conditional
write for a writer's commit is certified to have installed nothing and cannot
apply later, the commit returns an error and the writer can commit its
buffered changes with a fresh generation. The writer resolves an unknown
outcome by reading `STATE` and, within the backend's retry budget, replaying
the same conditional write. The built-in backends allow one immediate extra
round. Once the condition is refused, recovery only reads. The writer can
acknowledge an observed candidate after syncing it, including when a new
owner retained that tip. A durability barrier failure after possible
installation, or during confirmation, fails the writer and retains the
candidate and its files, as does a lost writer fence. The collection then
answers "unavailable" until it is reopened, detached and attached, or the node restarts;
the log names the cause. An outcome still unknown after the retry budget does
not fail the writer: the commit returns the storage error, the candidate and
every file are kept, searches keep the last published snapshot and updates
are still accepted, but each later commit first replays the same swap and
fails without publishing until `STATE` shows the candidate (it then becomes
the published state and the commit goes ahead).

Catalog updates and `STATE` creation, claims, and follower installs can
reconcile a failed durability barrier by reading back matching bytes and
syncing them successfully.

Clients continue to use `incarnation:index_gen` tokens. Candidate generations
are decimal and epochs are lowercase base36; tools resolve the candidate from
`STATE` rather than sorting the directory listing.

Set log verbosity with:

```bash
./luxir --log-level=info
```

Valid spdlog levels include `trace`, `debug`, `info`, `warn`, `error`, and
`critical` (release builds compile `trace` out). Any other value fails
startup instead of disabling diagnostics. Startup logs include the loaded
time-zone database version and the logging settings.

### Log format

Each line starts with a UTC timestamp in ISO 8601 with microseconds, the
level, the thread id and the source location:

```text
2026-11-12T18:04:31.120488Z warning T4182 SearchRequest.cpp:180 slow search: tenant='t0' collection='logs' ...
```

Newlines, other control characters and backslashes in the message are escaped
(`\n`, `\x1b`, `\\`), so every record, including a stack trace or a value a
client sent, is one physical line.

`--log.format=json` writes one JSON object per line instead, for log
collectors:

```json
{"ts":"2026-11-12T18:04:31.120488Z","level":"warning","thread":4182,"src":"SearchRequest.cpp:180","msg":"slow search: ..."}
```

`--log.level` is an alias of `--log-level`.

### Request failures

A failed request logs one line with its `operation` (the HTTP target or gRPC
method), `tenant`, `collection`, `request_id` and error `code`, where known.
Over gRPC, a call's `x-request-id` metadata header supplies the `request_id`
when the message has none (see [gRPC request ids](grpc.md#request-ids)).
Internal failures are errors; rejected requests and resource limits are
warnings, rate-limited like the lines below. An internal error's client-facing
message carries a reference (`internal error (ref ...)`); the line with the
full text logs the same reference. A server that cannot bind its port, or
start its workers, exits with a nonzero status.

### Operational logs

These lines are meant for diagnosing a slow or struggling node. Thresholds are
in milliseconds; a negative value disables a line and `0` logs every
occurrence.

| Option | Default | Lines |
|---|---|---|
| `--log.slow-search-ms` | 1000 | `slow search` (WARN): tenant, collection, `request_id`, total and queued time, outcome, segments, op names, warnings, and the request JSON |
| `--log.slow-search-source-chars` | 1024 | Request JSON kept in a slow-search line; `0` omits it (requests can carry user data) |
| `--log.slow-index-ms` | 5000 | `slow index batch`, `slow flush`, `slow commit` and `slow commit phases` (see [Writer stalls](#writer-stalls)), `slow delete pass`, `slow merge`, `slow vector build`, `slow reader refresh` / `prepare` (INFO), with collection, sizes and duration |
| `--log.slow-storage-ms` | 1000 | Threshold for storage plugins (a remote directory implementation) to log slow requests; the core engine does not log against it |
| `--log.summary-interval-s` | 60 | `node summary` (INFO): search rate, mean and p50/p99 bucket, errors; ingest rate and rejections; update batches held for the indexing budget and their total wait; background stage counts and mean times; indexing RAM, RSS, PSI `some avg10` for CPU, I/O and memory, and cgroup CPU throttling over the interval. `0` disables it |
| `--log.rate-limit-ms` | 10000 | Minimum gap between two lines of one repeating warning. The next line reports how many were held back (`(+N similar held back)`) |

Rate-limited lines: search rejections, update rejections, per-document engine
faults, index batches with rejected documents (with the first error), indexing
RAM pressure flushes, and HTTP/gRPC response stream pauses (a slow client).
Plugins can rate-limit their own lines with `LOG_LIMITED` and read the
thresholds from `logs::settings()` (`src/luxir/util/log.h`).

Read `node summary` with the host's metrics: rising `psi_some_avg10 io` with
flat search volume points at the disk's throughput or IOPS limits, and
`cpu_throttled` and `psi cpu` at the container's CPU limit or CPU credits.

## Stats and monitoring

`_stats` returns one typed response, rendered as JSON by default or as
Prometheus text format 0.0.4 with `format=prometheus`. `GET /metrics` is the
node's Prometheus scrape: the same response and rendering, with
`collections=true` and `system=true` unless the URL says otherwise (it takes
the same parameters, so `format=json` returns that response as JSON). Both
renderings come from the same response. Prometheus carries every monitoring
value; generations, segment and aux index layout, and the pre-summed totals
are JSON-only (Prometheus sums the per-index series itself). A test fails when
a new field is in neither list. The same response is available through
unary `luxir.Admin/Stats` (structured protobuf; there is no text rendering on
gRPC). The endpoint shares the administration API's network access boundary
and includes host information and tenant/collection names.

| Route | Scope |
| --- | --- |
| `GET /_stats` | The node. |
| `GET /metrics` | The node, as Prometheus text with collections and system statistics. |
| `GET /tenants/{tenant}/_stats` | Every collection of one tenant. |
| `GET /collections/{collection}/_stats`, `GET /tenants/{tenant}/collections/{collection}/_stats` | One collection. |

The node scope returns the cheap counters by default; anything that walks
collections, lists directories, or reads the operating system is opt-in. A
tenant or collection scope always walks its collections and returns no node
blocks.

Bare node stats, such as `GET /_stats` without parameters, are built on the
receiving HTTP shard or gRPC completion-queue thread. All tenant- and
collection-scoped requests and node requests with `collections`, `system`,
`host`, `files`, `segments`, `field_bytes` or `columns` enabled run on the
control executor. This
includes the default `/metrics` scrape, which enables collections and system
sampling.

| Parameter | Adds | Cost |
| --- | --- | --- |
| (default, node scope) | `service`: request, search, ingest and background activity and latency; `memory`: indexing RAM budget, draining, pending-merge and retained delete bytes, RAM storage, field metadata, jemalloc and its arenas, configured budgets, memory pressure state and rejections, node-wide tracked search memory. | Atomic loads and one allocator statistics read. |
| `collections=true` | `totals` and per-collection `collections`: documents, segments, committed bytes, commit time, generations, merges, inverters, retained delete bytes, snapshot pins and drops, query cache, availability. Implied on tenant and collection routes. | Briefly takes each writer's index lock and decodes each reader-only manifest. No file I/O. |
| `files=true` | `bytes` from an index directory listing; aux index and segment bytes. Implies `collections`. | Lists every index directory. |
| `segments=true` | Per-segment records. Implies `files`. | Iterates segments. |
| `columns=true` | Per-segment column zone statistics for INT and DATE columns, see [Column zone statistics](#column-zone-statistics). Implies `segments`. | Reads each column's index (block descriptors and zones), O(blocks) per column; no values. |
| `field_bytes=true` | Per-field storage accounting; see [Per-field storage](#per-field-storage). Implies `files`. | Reads every segment's field records; no data. |
| `system=true` | `system`: this process, the data filesystem and the process's cgroup v2. Node scope only. | About 15 procfs/cgroupfs reads and a scan of `/proc/self/fd`. |
| `host=true` | `host`: host-wide CPU, memory, network, TCP, disk and pressure statistics, which node_exporter also reports. Node scope only. | About 10 procfs reads. |
| `format=prometheus` | Text exposition instead of JSON (`text/plain; version=0.0.4`). | Rendering only. |

Flags accept exactly `true` or `false`; `format` accepts `json` or
`prometheus`. Any other value is a 400.

```bash
curl 'http://localhost:9402/_stats'                                  # cheap counters (admin listener)
curl 'http://localhost:9402/_stats?collections=true&system=true'     # everything without directory listings
curl 'http://localhost:9402/collections/docs/_stats?segments=true'   # one collection's layout
```

### JSON response

Counts follow the JSON dialect: a zero-valued field is omitted rather than
emitted, so a reader must treat an absent field as zero. Totals appear at the
node, collection, and index levels, and each level sets only the counts that
mean something there: `collections` only on the node total, `shards` only on
node and collection totals. A node-wide walk includes load-failure tombstones
with their `error` and excludes them from totals. A collection deleted during
the walk is reported the same way, as unavailable; one whose statistics cannot
be read for another reason carries that failure in its `error`, and the
failure is logged. Each collection index is sampled coherently, but a
node-wide response is not one transaction across collections.

Node `/_stats` reports `s3` while the storage or bucket sync client is open.
`luxir_s3_*` carries its role (`storage` or `bucket_sync`). Counters reset when
the client opens. Compare attempts, retries, and throttles to spot extra
traffic. Unknown writes may later be verified by the caller. The
`credential_seconds` gauge measures remaining signing time and is absent for
fixed keys. These stats carry no bucket, endpoint, key or credential.

Each serving collection also reports its `activity` since it was opened:
searches and index batches by outcome with their summed `seconds`, whole
commits by outcome with their summed `seconds`, and the
documents and delete IDs its writer accepted or rejected. These count only
work that reached the collection. `service` has the node totals, which also
count requests that never resolved a collection and keep their counts after
a collection is deleted.

Two byte counts measure different things and will disagree:

- `committed_bytes` sums the file sizes recorded in the current published
  snapshot. It needs no filesystem access, so it is always reported. It
  excludes in-flight files and files kept only by snapshot pins.
- `bytes` (present only with `files=true`) is a directory listing of the
  whole index directory: manifests, finished flush and merge output that is
  not yet published, and pin-retained files. A file still being written is in
  the node-private temp directory and is not counted. It is normally larger than `committed_bytes`, and can exceed the sum
  of segment bytes. With `segments=true` each segment reports its own `bytes`
  (data + deletes + overlays) and each aux entry reports the bytes of its
  listed files.

`service` counters are process-wide and reset on restart. Each activity
(`operations` per transport, `search`, `index_batches`, `flush`, `commit`,
`merge_publish`, `delete_pass`, `merge`, `vector_build`, `fuzzy_table_build`, `reader_refresh`, `reader_wait`) reports `in_flight`, completions by outcome
(`ok`, `error`, `cancelled`) and a `duration` histogram. `search_execution`,
`search_queue_wait` and `update_wait` are histograms alone. Histogram `counts` are
cumulative, aligned with `service.request_duration_bounds` (requests, search
execution, index batches and queue waits, from 10 microseconds) or
`service.background_duration_bounds` (the background stages, up to an hour),
in seconds, plus a final `+Inf` entry, and are omitted while `count` is zero.
A request or call fails when its response carries a whole-request error (a
failed search, an update that applied nothing), when a stream ends in
failure, or when the server fails it; a client that goes away first cancels
it. `errors` counts failed requests and calls by the kind of their first
error. An update that applies some of its documents succeeds; its rejected
documents are counted in `documents_rejected`, and those with an error of
their own in `document_errors` by kind. An NDJSON stream fails as a whole:
when it ends in failure, when its URL commit fails, or when it applied none of
its input. Messages on a gRPC `Search` or `UpdateStream` call count as
searches or index batches; the call fails only when it ends in failure.
`_stats`
requests themselves are counted under the `stats` operation; replication routes
are not counted.

In `memory`, `jemalloc` is present only when Luxir runs on jemalloc.
`jemalloc.allocated_bytes` counts live bytes allocated through jemalloc;
`resident_bytes` is jemalloc's upper bound including fragmentation and freed
pages awaiting decay; the process RssAnon also counts memory jemalloc does not
manage.

`memory.indexing_budget.admission_held` is true while document updates are held for
the budget: the node is busy, not stuck, and `/health` stays ok.
`memory.indexing_budget.retained_delete_bytes` reports resident delete packets
across all collections and owners, including commit and merge catch-up
references. It is included in `reserved_bytes`, not an additional allocation.
Each `collections[].shards[].index.retained_delete_bytes` reports that writer's
pending and merge catch-up packets, counted once per packet. Packets remain
charged until their last owner releases them; flushing an inverter transfers
their reservation rather than freeing it.

Ids and generations that appear in filenames use their filesystem spelling so
the response correlates directly with a directory listing: each segment's
`seg` is its data-file prefix (e.g. `s0a`), while `live_gen` and aux `gen`
are the sortable strings embedded in filenames (segment `s0a` with `live_gen`
`01` has its deletes in `s0a__L01`). These strings sort in generation order,
and an absent field means none. `schema_gen`, `index_gen`, `core_gen`, and
`update_version` are numeric. On a reader `update_version` is a high-water
mark: the highest update version the snapshot reflects, which does not imply
that every lower-versioned update is in it. On a writer it is the highest
version accepted, also reported as `accepted_update_version`;
`durable_update_version` the version through which commits published every
update,
`pending_update_version` the difference, and `writer_epoch` the epoch the
versions belong to (see
[Reconciling an uncertain write](indexing.md#reconciling-an-uncertain-write)). The `commit_<index_gen>.<epoch>` manifest selected
by `STATE` references an immutable `schema_0.0.<local>.<epoch>` file in the
incarnation. Schema files contain the authored definition and field introduction
history, with the same length/xxh3 footer as manifests. They participate in the
ordinary file inventory, transfers, verification and snapshot retention. Copy
them with the data files before copying manifests.

Each node shares parsed schema versions across its snapshots and readers.
`memory.schema_cache_bytes` reports an estimated owned payload, charged once per
cached version to its schema tenant and released with its last user. This is
separate from RAM backing-file bytes and allocator RSS; it excludes allocator
overhead and analysis factories' private resources.

`memory.live_docs_heaps` and `memory.live_docs_heap_bytes` count the live docs
generations loaded from sparse files and the heap they hold (segments with few
deletes store the deleted doc ids, which are expanded to a bitmap of one bit per
document when loaded). Generations with more deletes borrow bitmap bytes from
their file image: mmap page cache on direct FS, or pinned range-cache bytes when
the cache layer is enabled.

### Writer stalls

A writer's commits, flushes, batch releases and merge selection share one
index lock, so a long hold anywhere stalls ingest acknowledgments. Each
writer's `index` reports, counted since the writer opened:

- `index_lock`: `hold` and `wait` histograms (bounds in
  `service.background_duration_bounds`; `wait` counts contended acquisitions
  only), the longest hold and wait (`max_hold_us`, `max_wait_us`), holds and
  waits of 100 ms or more (`long_holds`, `long_waits`), and `max_hold_site`,
  what the longest hold was doing (`commit`, `delete_pass`, `merge_publish`,
  `merge_selection`, `merge`, `flush`, `update`, `update_finish` or `other`).
  `segment_opens` counts segment readers the writer opened rather than
  reused; `locked_segment_opens` and `locked_segment_open_us` count those it
  opened while holding the lock. On a remote store such an open is a cold
  read every waiter pays for; merge selection currently opens readers there.
- `commit_phases`: published commits and merge publications with the time
  summed per phase, in microseconds: `queued` (admission to the commit body,
  behind flushes, merge waits and earlier commits), `deletes` (delete
  application), `prepare` (segment composition and sync dependencies),
  `overlays` (aux indexes and segment overlays), `sync`, `publish` (the
  manifest) and `cleanup`, plus the longest commit (`max_us`) and
  `synced_files`.
- `delete_lookups`: delete ids that commits and delete passes offered to
  segments, once per target segment. `offered` = `clipped` (outside the
  segment's id range) + `unindexed` (no id field) + `filtered` (proved absent
  by the id filter) + `probed` (looked up in the id dictionary); `found` counts
  probed ids that were present.

The difference between two stats calls gives the split for the commits in
between. A commit slower than `--log.slow-index-ms` also logs `slow commit
phases` with the same phases in milliseconds, its delete lookup counts, and,
writer-wide while it ran, the segment readers opened (`segment_opens`), long
lock holds (`long_lock_holds`) and time waited for the lock (`lock_wait_ms`).

### Per-field storage

`?field_bytes=true` (`StatsRequest.field_bytes`) adds `field_bytes` to each
index: one entry per physical field, summed over the segments of the current
search snapshot and sorted largest first, so storage work can be ranked by
what it would actually save. Segments the writer has not published yet are not
counted. Each entry has the field's `type`, the number of `segments` that hold
it, its total `bytes`, and the bytes of each structure:

| Field | Structure |
| --- | --- |
| `terms_bytes` | Term blocks, with per-term metadata and impact frontiers |
| `term_index_bytes` | Term trie, block offset table, lookup guide, and id filter |
| `postings_bytes` | Doc ids, freqs, and block skip/impact headers |
| `positions_bytes` | Positions |
| `norms_bytes` | Text norms |
| `docs_with_field_bytes` | Presence bitset of a field some docs lack |
| `column_bytes` | Int, ord, or str column values and their metadata |
| `column_index_bytes` | Rank, offset, and value-to-doc side columns |
| `points_bytes` | 1-D points leaves and inner nodes |
| `stored_bytes` | A stored-fields resource (the entry's field is the resource), including the position checkpoints of its text values |
| `vector_bytes` | Vector column rows |
| `vector_index_bytes` | ANN overlay files for the field |

Header counts come with it: `docs` with a value, column `values`, `terms`,
`postings` (sum of doc freqs), and `positions` (sum of term freqs). They are
summed per segment and include deleted docs, so `terms` is not a distinct
count. The generated field for common word pairs, such as `title__cgram_`,
has its own entry. `common_gram_pairs` and `common_gram_words` sum stored pairs
and covered words per segment. `common_gram_segments` counts segments with
at least one stored pair. The parent field owns the shared presence bytes.
The index's `unattributed_bytes` holds what no field owns: file
headers, the segment catalog, version runs, ownership columns, and padding. With
no deletes or overlays, field `bytes` plus `unattributed_bytes` equals the sum
of the segments' `bytes`.

The split comes from each segment's field records, which locate every
structure and give its length. Freqs and skip data are interleaved with doc
ids, so they are reported together under `postings_bytes`. The request reads
every segment's field records but no postings or column data.

### Prometheus scraping

Prometheus scrapes `/metrics` by default, so a job needs only its targets.
Parameters choose the cost: `collections=false` on nodes with very many
collections, and `host=true` only where node_exporter does not cover the host.

```yaml
scrape_configs:
  - job_name: luxir
    scrape_interval: 15s
    static_configs:
      - targets: ["localhost:9402"]  # the admin listener
```

Prometheus supplies `up`, `job`, and `instance`. Aggregate service traffic over
instances; retain `instance` when diagnosing a specific node. Scrapes are
counted as `operation="stats"` traffic, so exclude that label when charting
client load.

### Service and engine metrics

Response `took_us` measures one complete request message through readiness to
serialize its final response; `luxir_request_duration_seconds` also covers
HTTP body reception and response delivery, and counts an entire gRPC stream
as one call. `luxir_search_duration_seconds` starts later, at engine submission,
and shares the search's final-response endpoint with `took_us`.

| Metric or family | Meaning |
| --- | --- |
| `luxir_requests_total`, `luxir_requests_in_flight`, `luxir_request_duration_seconds` | HTTP requests or gRPC calls, by `transport`, bounded `operation`, and completion `outcome`. Duration includes body reception after HTTP headers, execution, waits, and response delivery. A gRPC stream is one call, regardless of its message count. |
| `luxir_request_errors_total` | Failed requests/calls, by transport and the fixed `kind` of their first error. An update that applies some documents is not a failed request. |
| `luxir_request_body_bytes_total`, `luxir_response_body_bytes_total` | Application payload throughput; excludes transport framing. Response bytes are counted when submitted for sending, even if delivery subsequently fails. |
| `luxir_searches_total`, `luxir_searches_in_flight`, `luxir_search_duration_seconds` | Searches the engine accepted, by `outcome`, from submission to the final response. A gRPC `Search` call can carry many searches, so this is its per-search view; `cancelled` means the search ended without a final response. |
| `luxir_search_execution_duration_seconds` | Search-body execution, excluding scheduler/visibility waits and later streaming drains. |
| `luxir_search_queue_wait_seconds` | Searches waiting to execute: from submission, or the end of a `min_commit` wait, to the start of execution. Near zero for searches that run on the receiving thread; grows when all workers are busy. |
| `luxir_search_placed_total`, `luxir_search_waiting`, `luxir_search_place_wait_seconds` | HTTP and gRPC searches by `place`: `receiver` (the HTTP connection thread), `light` (a light thread) or `queue` (a worker, in turn). How many wait now, and how long they waited. See [Threads and streaming backpressure](#threads-and-streaming-backpressure). |
| `luxir_search_receiver_held_seconds` | How long searches kept the HTTP connection thread that received them, while its other connections waited. |
| `luxir_search_queue_running`, `luxir_search_light_threads` | Searches from the queue running on workers, and light threads started. Both are at most `--server.workers`. |
| `luxir_search_resource_exhausted_total`, `luxir_search_warnings_total` | Resource-limit failures (including the request memory breaker), and searches that reported at least one warning. |
| `luxir_search_read_rounds_total`, `luxir_search_read_ranges_total`, `luxir_search_read_bytes_total` | Cache rounds finished searches waited for, and the ranges and bytes those rounds required; see the profile's `read_*` fields above. Zero on RAM and mmap storage. |
| `luxir_search_source_requests_total`, `luxir_search_source_bytes_total` | Preads and object GETs sent for reads finished searches started, and the bytes they returned. |
| `luxir_range_cache_*` | The range cache layer, when it is on: capacity, chunk size, charged, resident and loading bytes, and `_total` counters of source fetches, joins, admission attempts, waits and failures, reads past the cache, and evictions. See `memory.range_cache` above. |
| `luxir_s3_*_total` | S3 client submissions, transfer attempts, retries, backoffs, ambiguous multipart initiations, throttles, credential renewal and replays, request errors, and unknown writes, by `role`. |
| `luxir_s3_credential_waiters`, `luxir_s3_credential_seconds` | Requests waiting for credentials and whole seconds until the signing cutoff, by `role`. Seconds are only reported for renewable credentials. |
| `luxir_object_retirement_pending`, `luxir_object_retirement_retrying` | Direct writer file retirements that are queued, held by a lease, or in flight, and the subset on the retry lists. |
| `luxir_search_fanout_parallel_searches_total`, `luxir_search_fanout_decisions_total`, `luxir_search_fanout_shares_total` | What the adaptive fan-out (`max_parallel: 0`) decided; see [Threads and streaming backpressure](#threads-and-streaming-backpressure). |
| `luxir_index_batches_total`, `luxir_index_batches_in_flight`, `luxir_index_batch_duration_seconds` | Index-batch processing inside the engine, excluding queueing and commit work. HTTP NDJSON can produce many batches per request. A batch fails only when none of it applied. |
| `luxir_index_update_wait_seconds` | Update messages waiting in a collection's writer, from submission to the start of processing: the writer's serial admission plus waiting for an indexing worker. Commit requests and internal commits are messages too. |
| `luxir_ingest_documents_total`, `luxir_ingest_delete_ids_total` | Documents accepted into indexing or rejected/rolled back, and accepted delete IDs. Acceptance does not mean durability; commits can still fail. Deletes count submitted IDs, not matched documents. |
| `luxir_ingest_document_errors_total` | Documents rejected with an error of their own, by `kind`: `invalid_request` is bad input, `internal` an engine fault on that document. Documents rolled back with a failed batch have no error of their own. |
| `luxir_common_grams_omitted_total` | Segment fields whose common word pairs were omitted during flush or merge, by `reason` (`indexing_ram`, `cache_pins`, `representation_limit`, `allocation_failure`, `scratch_space`). The node's JSON `service.common_grams_omitted` reports the same counts. |
| `luxir_stream_pauses_total` | Response backpressure events by transport. |
| `luxir_update_admission_in_flight`, `luxir_update_admission_in_flight_bytes`, `luxir_update_admission_max_in_flight`, `luxir_update_admission_max_bytes` | Updates admitted node-wide and not yet complete, their raw request bytes, and the two limits (`0` is unlimited). See [Update admission](#update-admission). |
| `luxir_update_admission_rejected_total`, `luxir_update_admission_paused_total` | Unary gRPC and buffered HTTP updates refused by update admission, and times an update stream (gRPC `UpdateStream`, NDJSON) stopped reading for want of room. |
| `luxir_http_connections`, `luxir_http_io_threads` | Live HTTP sessions and running connection-shard threads; the thread gauge excludes the accept thread. gRPC active calls are in `luxir_requests_in_flight`. |
| `luxir_http_rejected_connections_total`, `luxir_http_accept_errors_total` | HTTP connections closed on accept past `--server.http.max-connections`, and failed accepts (each followed by a backoff). See [HTTP connection limits](#http-connection-limits). |
| `luxir_http_timeouts_total` | HTTP connections closed waiting on the client, by `kind`: `header` (a new connection's first bytes or a request's headers), `body`, `idle` (between keep-alive requests). |
| `luxir_http_buffered_body_bytes`, `luxir_http_buffered_body_rejections_total` | Bytes reserved by buffered HTTP request bodies, and requests refused with 503 at `--server.http.max-buffered-body-bytes`. |
| `luxir_control_threads`, `luxir_control_busy`, `luxir_control_queued`, `luxir_control_tasks_total` | Control executor thread count, tasks running, tasks queued, and tasks completed. |
| `luxir_background_total`, `luxir_background_in_flight`, `luxir_background_duration_seconds` | Flush, commit, merge-publish, delete-pass, merge, vector-build, fuzzy-table-build ([tables for fuzzy queries](#tables-for-fuzzy-queries); refused ones count as cancelled), reader-refresh (reader opens, normally on the publishing thread) and reader-wait (searches waiting for another thread's reader open) stages by `kind`. `commit` counts whole commits (client, deferred, and merge-triggered) once each; publishing a merged layout, including a forced merge's, counts as `merge_publish`. Commit, merge-publish and delete-pass share one serial stage per collection. |
| `luxir_node_memory_budget_bytes`, `luxir_search_request_memory_limit_bytes` | Configured managed-memory budget and tracked per-search ceiling. Neither is a process RSS limit. |
| `luxir_search_node_request_memory_bytes`, `luxir_search_node_request_memory_limit_bytes` | Query memory tracked across all running searches, and its node-wide ceiling (zero is unlimited). |
| `luxir_memory_pressure_state`, `luxir_memory_pressure_used_bytes`, `luxir_memory_pressure_limit_bytes`, `luxir_memory_pressure_threshold_ratio`, `luxir_memory_pressure_transitions_total` | Memory pressure admission: the current `state` (1 for normal, soft or hard), the measure and its limit, the thresholds by `level`, and state changes. See [Memory pressure admission](#memory-pressure-admission). |
| `luxir_admission_rejections_total` | Work refused at admission, by `work` (`search`, `update`, `update_batch`) and `cause` (`memory_pressure_soft`, `memory_pressure_hard`, `node_request_memory`). |
| `luxir_index_ram_*_bytes` | Indexing reservations, budget, draining reservations, pending merge demand, and retained delete packets (part of the reservations, never freed by a flush). The budget is soft; pending demand is capped at that budget when limited. |
| `luxir_storage_ram_bytes`, `luxir_storage_ram_limit_bytes` | RAM storage consumption and its cap, separate from filesystem usage. |
| `luxir_field_metadata_objects`, `luxir_field_metadata_bytes` | Cached field metadata by `part` (directory, page, entry, opened_page, opened_entry, name, live_view). The `live_view` count includes materialized child live-doc views and cached vector rank-liveness views. A dense single-valued rank view borrows the live-doc words and contributes only its metadata to the byte count. |
| `luxir_fuzzy_tables`, `luxir_fuzzy_tables_bytes`, `luxir_fuzzy_tables_max_bytes` | [Tables for fuzzy queries](#tables-for-fuzzy-queries): how many, their memory including builds under way, and its limit (absent when unlimited). |
| `luxir_fuzzy_tables_refusals_total`, `luxir_fuzzy_tables_evictions_total` | Builds refused for want of room, and tables evicted for others. `luxir_background_*` has the builds, as `fuzzy_table_build`. |
| `luxir_fuzzy_tables_lookups_total` | Searches of one segment's terms for similar ones, by whether a `table` was there (`yes`, `no`). |
| `luxir_word_rows`, `luxir_word_rows_bytes`, `luxir_word_rows_max_bytes` | Positional row tables, charged memory including builds, and the budget. |
| `luxir_word_rows_ready_bytes`, `luxir_word_rows_peak_bytes` | Memory in completed row tables and peak charged memory. |
| `luxir_word_rows_refusals_total`, `luxir_word_rows_evictions_total`, `luxir_word_rows_lookups_total` | Build refusals, evictions, and lookups by table availability. |
| `luxir_column_codes`, `luxir_column_codes_*` | The same for the codes of numeric columns that rank typed text by popularity or recency. `luxir_background_*` has the builds, as `column_codes_build`. |
| `luxir_allocator_bytes`, `luxir_allocator_arena_*_bytes` | Jemalloc allocated, active, resident, mapped, retained, dirty, and metadata memory, plus indexing/big-buffer arenas. Resident is an allocator estimate, not process RSS. Absent without jemalloc; check `luxir_allocator_stats_available`. |
| `luxir_scrub_*_total`, `luxir_scrub_last_pass_end_timestamp_seconds` | Checksum scrub passes, files, read bytes, mismatches, and other check errors, and when the last pass ended. Present only while scrubbing is enabled; the timestamp is absent before the first pass. |
| `luxir_multiterm_expansion_refills_total` | Process-wide multi-term expansion refills. |
| `luxir_uncorrected_words_total` | Process-wide times that the corrections or completions of a typed word were given up because the search reached one of the [expansion limits](query-reference.md#expansion-limits). Without completions, the word at the caret is searched as finished. `simple_query` also reports it as a warning; `instant_query` does not. |
| `luxir_build_info`, `luxir_node_read_only` | Build version, CPU target, source commit, and the FAISS SIMD level and BLAS core selected at startup; read-only configuration. |
| `luxir_stats_duration_seconds` | Time gathering the response, excluding serialization. |

With `collections=true`:

| Metric or family | Meaning |
| --- | --- |
| `luxir_collections`, `luxir_collection_available` | Collection availability, including collections deleted or unreadable during the walk. An available HTTP endpoint does not imply every collection is usable. |
| `luxir_collection_storage_ram_bytes` | RAM storage owned by the collection. |
| `luxir_index_documents`, `luxir_index_segments`, `luxir_index_uncommitted_segments` | Flushed segment document/segment state; excludes documents still buffered in inverters. |
| `luxir_index_committed_bytes`, `luxir_index_last_commit_timestamp_seconds` | Current snapshot descriptor bytes and publication timestamp. An old timestamp alone does not indicate a problem on an idle collection. |
| `luxir_index_directory_bytes` | Directory-listing bytes; only with `files=true`. See the two byte counts above. |
| `luxir_merge_reclaims_total` | Merges started to reclaim deletes of segments the merge policy no longer merges. |
| `luxir_index_pending_update_versions` | Writer only: update versions accepted but not yet reflected by a durable commit (`pending_update_version` in stats). Stays above zero while commits fail. |
| `luxir_index_held_update_batches`, `_total` | Writer only: updates and commits held back while the indexing RAM budget is over its cap, now and since the writer opened (`held_update_batches`, `held_update_batches_total` in stats). |
| `luxir_index_held_update_longest_wait_seconds` | Writer only: longest such wait since the writer opened, counting messages still held (`held_update_longest_wait_us` in stats). |
| `luxir_index_retained_delete_bytes` | Delete packets the writer retains for its pending set and merge catch-up, counted once per packet; part of `luxir_index_ram_reserved_bytes`. |
| `luxir_index_lock_hold_seconds`, `luxir_index_lock_wait_seconds`, `luxir_index_lock_max_hold_seconds`, `luxir_index_lock_max_wait_seconds`, `luxir_index_lock_long_holds_total`, `luxir_index_lock_long_waits_total` | How long the writer's index lock was held and how long contended acquisitions waited (background duration buckets), the longest of each, and those of 100 ms or more. See [Writer stalls](#writer-stalls). |
| `luxir_writer_segment_opens_total`, `luxir_writer_locked_segment_opens_total`, `luxir_writer_locked_segment_open_seconds_total` | Segment readers the writer opened rather than reused, those opened while it held its index lock, and the time those took. |
| `luxir_commit_phase_commits_total`, `luxir_commit_phase_seconds_total`, `luxir_commit_max_seconds`, `luxir_commit_synced_files_total` | Published commits and merge publications, the time they spent in each `phase` (queued, deletes, prepare, overlays, sync, publish, cleanup), the longest commit, and the files they made durable. |
| `luxir_delete_lookup_segments_total`, `luxir_delete_lookup_ids_total` | Segments that commits and delete passes offered delete ids, and those ids by `outcome`: offered, then clipped by the segment's id range, unindexed (no id field), filtered by the id filter, or probed in the dictionary; found counts the probed ids present. |
| `luxir_collection_searches_total`, `luxir_collection_search_seconds_total` | Searches that reached the collection, by `outcome`, and their summed duration from submission to the final response. The mean is the ratio of the two rates. |
| `luxir_collection_index_batches_total`, `luxir_collection_index_batch_seconds_total` | The collection's index batches by `outcome`, and their summed processing time. |
| `luxir_collection_commits_total`, `luxir_collection_commit_seconds_total` | The collection's whole commits by `outcome`, and their summed duration. Kept across writer reopens; reset when the collection is recreated or the node restarts. |
| `luxir_collection_documents_total`, `luxir_collection_delete_ids_total` | Documents the collection accepted or rejected, and its accepted delete IDs. |
| `luxir_inverters`, `luxir_merge_tasks` | Busy, idle, and flushing inverters; outstanding merge work includes queued tasks. |
| `luxir_vector_overlay_builds` | Writer only: 1 while a commit that was asked to build vector overlays runs, through its publication, else 0 (`vector_overlay_builds_running` in stats). |
| `luxir_filter_cache_*` | Resident/ordinary uses, build attempts, builds, estimated savings, unrepaid evictions and time, ledger deferrals and outstanding debt, assumed/quoted ledger events, admissions, rejections, evictions, purges, bypasses, reader-stable counters, payload/metadata memory, and payload budget. |
| `luxir_snapshot_pins`, `luxir_snapshot_retained_bytes`, `luxir_snapshot_pin_drops_total` | Current pins, retired files held only by pins, and pins dropped by `reason` (idle, budget). A stats request never expires pins or removes files. |

Counters reset when their owner restarts. Collection cache counters also reset
on recreation or explicit cache-control `reset_counters`; use `rate()` or
`increase()` rather than subtracting raw samples. Histograms use seconds and
cumulative buckets, including `+Inf`; compute fleet percentiles from aggregated
buckets, not averages of node percentiles.

Collection metrics use `tenant` and `collection` labels. There are no labels
for raw URLs, query text, field names, document IDs, commit IDs, or segment IDs.
Each collection adds about 50 series; on a node with very many collections,
scrape `/metrics?collections=false` and read per-collection detail from
`_stats` on demand.
Generations, aux indexes, and per-segment layout are JSON only.

### Write and read pressure

These expressions show whether load is queueing rather than being served:

- Update queueing. The mean update wait,
  `rate(luxir_index_update_wait_seconds_sum[1m]) / rate(luxir_index_update_wait_seconds_count[1m])`,
  measures queueing directly. As a cross-check, compare the mean update request,
  `rate(luxir_request_duration_seconds_sum{operation="update"}[1m]) / rate(luxir_request_duration_seconds_count{operation="update"}[1m])`,
  with the mean commit,
  `rate(luxir_background_duration_seconds_sum{kind="commit"}[1m]) / rate(luxir_background_duration_seconds_count{kind="commit"}[1m])`.
  When the ratio of the request mean to the commit mean grows, requests are
  waiting on more than their own commit.
- Commit busy.
  `sum(rate(luxir_background_duration_seconds_sum{kind=~"commit|merge_publish|delete_pass"}[1m]))`
  is the average number of collections on their serial commit stage. Compare it
  with `count(sum by (collection) (rate(luxir_collection_index_batches_total[1m])) > 0)`, the
  collections being written. Per collection,
  `rate(luxir_collection_commit_seconds_total[1m])` approaching 1 means the
  commit stage is saturated and further commits queue behind it.
- Throughput against concurrency. Plot
  `sum(rate(luxir_background_total{kind="commit",outcome="ok"}[1m]))` against
  `sum(luxir_requests_in_flight{operation="update"})`. When in-flight updates
  rise but the commit rate stays flat, more load no longer adds commits.
- Search queueing. The mean and p99 of `luxir_search_queue_wait_seconds`,
  against `luxir_searches_in_flight`. The difference between
  `luxir_search_duration_seconds` and
  `luxir_search_execution_duration_seconds` also covers visibility waits and
  streaming drains.

### Process, system and host metrics

With `system=true` (Linux only), the response describes this process, its
data filesystem and its cgroup:

| Family | Coverage |
| --- | --- |
| `process_*` | CPU time, thread count, resident/virtual/anonymous/file/shared/swap/peak memory, open descriptors and soft descriptor limit, start time, voluntary/involuntary context switches, minor/major page faults, storage bytes, and I/O syscall bytes/counts. Context switches and CPU cover all process threads. |
| `luxir_data_filesystem_*` | The configured filesystem data directory's capacity, free/available bytes, total/free inodes, and read-only state. Only for filesystem storage. Arbitrary remote mounts are not probed. |
| `luxir_cgroup_*` | Current cgroup v2 memory usage/high/max, task count/limit, memory pressure/OOM events, CPU time/quota, and CPU throttling time/periods. Memory includes page cache and descendants. |

Cgroup statistics locate this process's membership using procfs and the
cgroup mount. They report **local** limits; ancestor cgroups can impose
stricter limits. A cgroup limit of `-1` means unlimited. Cgroup v1 is not
supported.

With `host=true` (Linux only), the response adds host-wide statistics, the
ones node_exporter reports. They are named `luxir_host_*` after their JSON
fields, so they never collide with node_exporter's series:

| Family | Coverage |
| --- | --- |
| `luxir_host_cpu_seconds_total`, `luxir_host_load*`, `luxir_host_procs_*`, `luxir_host_forks_total`, `luxir_host_context_switches_total`, `luxir_host_boot_time_seconds` | CPU modes per logical CPU, load averages, runnable/blocked tasks, task creation, context switches, and boot time. |
| `luxir_host_memory_*` | Total/available/free memory, page cache, swap, dirty/writeback pages, kernel/slab memory, faults, swap events, and OOM kills where supported. |
| `luxir_host_filefd_*` | Host-wide allocated file handles and their limit. |
| `luxir_host_network_*_total`, `luxir_host_tcp_*` | Per-interface bytes/packets/errors/drops and TCP established connections, retransmissions, resets, input errors, and failed attempts. These describe the network namespace, not just Luxir traffic. |
| `luxir_host_disk_*` | Every visible block device's read/write bytes, operations, merges, cumulative latency, I/O in progress, busy time, and weighted I/O time. Device and partition counters overlap; do not sum them indiscriminately. |
| `luxir_host_pressure_stall_seconds_total` | CPU, memory, and I/O pressure stall time, with `some`/`full` labels where supported. |

Inside a container, the host CPU, memory and disk figures describe the host,
not the container; network counters follow the container's network
namespace. The cgroup statistics under `system` are the container's own view.

Each section lists the collectors that read their sources in `available` and
the others in `unavailable` (JSON), reported as
`luxir_stats_collector_success{collector="..."}` 1 or 0. An unavailable
collector's measurements are omitted, not reported as zero. Restricted procfs,
disabled PSI, and absent cgroup controllers are common reasons.

Useful initial alerts are: scrape failures, unavailable collections, rising
internal/unavailable errors, p99 latency above the service target, sustained
indexing-memory pressure, filesystem byte/inode exhaustion, descriptor usage
near its limit, cgroup OOM events/throttling, and failed background stages.
For example, aggregate HTTP search p99 across nodes with:

```promql
histogram_quantile(0.99,
  sum by (le) (rate(luxir_request_duration_seconds_bucket{
    transport="http", operation="search"
  }[5m]))
)
```

Replication has its own [status](replication.md#diagnose-status) and no metrics
in `_stats`.

### Column zone statistics

`?columns=true` (`StatsRequest.columns`, implies `segments`) adds a `columns`
list to each segment of the current search snapshot: one entry per INT or
DATE column with values. Numeric columns are stored in blocks of 4096 values,
each with a min/max zone. Range filters skip a block whose zone misses the
range and take one whole when the zone is inside it, so how tightly the zones
cluster decides how much of a column a range query reads. For timestamps that
depends on arrival order: late shippers and backfills mix old and new values
in one segment and widen every zone. The statistics come from each column's
index (block descriptors and zones), cost O(blocks) per column, and read no
values, so a segment whose files are not local fetches only those indexes.

| Field | Meaning |
| --- | --- |
| `field`, `values`, `blocks`, `min`, `max` | Column identity and size in this segment. |
| `zone_overlap` | Sum of block span / column span: the expected number of block zones that hold a value in [min, max]. About 1 when values arrive in order, whatever the block count; about `blocks` when they arrive in random order; under 1 when they cluster with gaps between them. |
| `mean_block_span` | Mean block span / column span. About 1 / `blocks` when ordered, close to 1 when random. |
| `tight_blocks` | Fraction of blocks spanning at most 1% of the column span. Needs about 100 blocks (409,600 values) to reach 1 even for perfectly ordered data, so read it on large segments. |
| `offset_blocks`, `linear_blocks`, `raw_blocks` | Frame-of-reference blocks: offsets from the block minimum, offsets from a fitted line (how ordered timestamps encode), and raw 64-bit values. |
| `dict_blocks` | A per-block dictionary of distinct values and packed codes, for low-cardinality columns such as status codes. |
| `runs_blocks` | Runs of equal values, each stored once, for columns whose values repeat in long stretches. |
| `patched_blocks` | Frame of reference over all but a few outliers, which are stored apart. |
| `bits_per_value` | Encoded payload bits per value over all blocks: packed values plus dictionaries, run layouts and outliers. Raw blocks count 64. |

`zone_overlap` is the number to watch. Near 1, a range query reads about the
blocks its range covers plus one at each edge; near `blocks`, the zones prune
nothing and a 1-hour range over a segment holding a day of shuffled logs
reads every block. A column holding a
single distinct value reports a `zone_overlap` of 0 and `tight_blocks` of 1.
Values are in the stored representation, epoch units of the field (milliseconds or nanoseconds) for DATE.

## Threads and streaming backpressure

HTTP defaults to one connection-I/O shard per available logical CPU, with a
minimum of one, plus one dedicated accept thread. gRPC defaults to half the
available logical CPUs, also with a minimum of one; its completion-queue
threads only move bytes and hand requests off, so they need not match the
query concurrency. Automatic sizing respects
the process's CPU affinity, so a server restricted to 28 logical CPUs defaults
to 28 HTTP shards and 14 gRPC threads. Set explicit counts with:

```bash
./luxir --server.http.threads=8 --server.grpc.threads=8
```

`--server.http.threads` sets the number of shards, not the total HTTP thread
count; each shard owns one `io_context` and one runner. Connections are
assigned round-robin at accept and remain pinned to their shard.

Indexing, merges, and search work moved off a transport thread run on a shared
pool of worker threads. `--server.workers` sets its size. The default (`0`) is
one worker per available logical CPU less one, which leaves a CPU for the
transport threads; on machines with 4 or fewer logical CPUs it is one worker per
CPU, because holding one back would idle a large share of a small node (half of
a 2-vCPU one). Transport threads are not counted: they share the CPUs with the
workers.

```bash
./luxir --server.workers=2
```

Searches run ahead of indexing for idle workers, but a vector index build
(IVF training and encoding) or a merge spreads over every worker, and its tasks
keep their threads until they finish. While searches are running,
`--indexing.background-threads` caps the threads such a job uses, its own
included; helpers past the cap leave at their next unit of work (a slice of
rows, a merge batch) and hand their workers back to the searches. Once no
search has run for 250 ms the job widens to every worker again, so an
ingest-only node builds and merges at full speed. The default (`0`) is half of
`--server.workers`, at least one; `-1` never narrows. Every job always keeps
its own thread, so concurrent jobs in several collections can together exceed
the cap by one thread each. A narrowed build or merge takes longer: it trades
build time for search latency.

```bash
./luxir --indexing.background-threads=2
```

Slow searches do not hold up fast ones. The node remembers how long searches
recently kept a thread, for each combination of collection, operations,
queries, fields and options; the values searched for do not count. Searches that
took at most `--search.cheap-max-us` (default 2000) run at once: over HTTP on the
connection thread that received them, else on a light thread (up to
`--server.workers` of these, named `luxir_lite_*`). All others, and those of a
kind not seen before, wait for a worker, and collections take turns, so one
collection with many expensive searches does not make another one wait for all
of them. A search blocked on cold storage counts as keeping its thread. A higher
value lets more searches skip the queue, but each can hold up the other
connections of its thread for that long. `0` turns this off: HTTP searches then
all run on their connection's thread, and the rest on workers in order of
arrival.

HTTP searches with `max_parallel: 0` (the default) start on the receiving
connection thread if they are cheap, else on a worker, and adaptively use idle
cores after earning work credit. `1` runs serially and never on the connection
thread. `-1` publishes every sibling regardless of credit and load. `-2` runs
serially inline on the receiving thread. Other values are rejected. Requests
with `-1` or `-2` always occupy the receiving thread for their duration.

`service.search_scheduling` in `/_stats` shows where searches ran. If fast
searches are slow, compare these Prometheus series:

- `luxir_search_place_wait_seconds{place="queue"}`: waits for a worker. Long
  ones are normal for expensive searches on a busy node.
- `luxir_search_place_wait_seconds{place="light"}`: should stay near zero.
- `luxir_search_receiver_held_seconds`: how long searches kept a connection
  thread. High values mean that clients send `max_parallel` `-1` or `-2`, or
  that searches of one kind differ much in cost.

`--search.fanout-grain-us` sets adaptive work credit and the minimum share in
microseconds (default 50). It accepts `-1` or values from 1 through 60000000.
`-1` is the server-wide serial pin for `max_parallel: 0`.
`--search.fanout-sibling-grain-us` sets the minimum share when only SMT siblings
are idle (default 1000 us, the same accepted range); `-1` disables publication
in that load tier. An evaluation that finds the node saturated does not
publish, though earlier evaluations of the same search may have. Neither grain
option changes `max_parallel: -1`.

`service.search_fanout` in `/_stats` (and the matching Prometheus series)
reports what the adaptive fan-out (`max_parallel: 0`) decided. Searches with
`max_parallel` `1`, `-1` or `-2` are not counted, except that the counters of
streams include `-1`. The counters are process-wide.

| Field | Prometheus series | Meaning |
| --- | --- | --- |
| `parallel_searches` | `luxir_search_fanout_parallel_searches_total` | Adaptive searches that published at least one share and completed without error. |
| `published` | `luxir_search_fanout_decisions_total{outcome="published"}` | Evaluations that submitted shares. |
| `shares` | `luxir_search_fanout_shares_total` | Shares those evaluations submitted, excluding the part each caller kept. |
| `no_split` | `luxir_search_fanout_decisions_total{outcome="no_split"}` | The planner found no split of the measured remaining work into shares that each cover the grain plus their steal cost while leaving the caller enough. Load was not read. |
| `capped` | `luxir_search_fanout_decisions_total{outcome="capped"}` | The planner found a split at the grain and physical cores were idle, but it found none within the number of shares those cores allow. |
| `siblings_only` | `luxir_search_fanout_decisions_total{outcome="siblings_only"}` | The planner found a split at the grain, but only SMT siblings were idle: the sibling grain is `-1`, or it found none under the sibling grain and the number of idle siblings. |
| `saturated` | `luxir_search_fanout_decisions_total{outcome="saturated"}` | The planner found a split at the grain, but no logical CPU was idle. |
| `vetoed` | `luxir_search_fanout_decisions_total{outcome="vetoed"}` | A split of a large segment was admitted, but the query could not share what it had read of the segment so far. The rest stayed on one thread. |
| `streams` | `luxir_search_fanout_streams_total` | Streams submitted to rank or count parts of one large segment, excluding the caller's. |
| `ranking_streams_opened`, `count_streams_opened` | `luxir_search_fanout_streams_opened_total{operation="ranking"}`, `{operation="count"}` | Streams that still found a part to take and opened a scorer for it. |
| `ranking_vetoes` | `luxir_search_fanout_ranking_vetoes_total` | Rankings of a large segment that had to stay on one thread because of the query or of what the request asks for. Load was not read. |

A large segment is divided into parts of 131,072 documents. The thread that
ranks or counts it goes through them from the start. Once it has earned its
grain and idle cores are found, streams on other threads take the next parts
from the same list until none is left. Ranking needs at least 150 us of work
for that, or the grain if it is larger. Words still being typed, prefixes,
wildcards and fuzzy words are divided too; phrases and field sorts are not.

An evaluation is one point where a fan-out had earned a grain of inline time
and priced the children still to run. A search can evaluate several times, and
can publish at one evaluation and be refused at a later one, so decisions are
not per search; each evaluation that returns normally records one outcome.
`no_split` means the planner found no split at the grain, before load was
read; `capped`, `siblings_only` and `saturated` mean it found one, and the load
at that moment refused it.
Load here is Luxir's own recent search and indexing work, not host CPU usage.

To estimate the fraction of all searches (every `max_parallel` mode, including
cancelled ones) that published adaptively and completed their body without
error, divide the two rates over the same window:

```promql
rate(luxir_search_fanout_parallel_searches_total[5m])
  / sum without (outcome) (rate(luxir_searches_total[5m]))
```

It is an estimate: the numerator is counted when a search body finishes and
the denominator at its final response.

A request with `min_commit` leaves the receiving thread once its commit wait
ends, whatever the setting, and gRPC searches always do. For these `1` and `-2`
are serial, `0` is adaptive, and `-1` publishes every sibling.
gRPC keeps searches off completion-queue threads so calls multiplexed on one
HTTP/2 connection can execute concurrently.

The node's control executor is a dedicated thread pool for collection create,
delete, rename and swap requests, schema changes, detailed stats, cache
control, replication snapshot and file setup, periodic pin expiry, and admin
replica-wait replies. The attach and detach node hooks run on their caller's
thread. Buffered HTTP update bodies and NDJSON batches are decoded on indexing
workers.

`--server.control-threads` sets the pool size (default `2`, minimum `1`). A
delete or a detach running on the pool can occupy one thread while a merge
finishes. A second lifecycle operation in the same tenant can occupy the other
thread waiting for the tenant lock. Full scrapes, replication transfer opens,
and admin replica-wait replies then queue. Bare node `/_stats` bypasses the
pool. Adding threads gives other work more slots. Waiters for the same tenant
lock still wait for the drain.

```bash
./luxir --server.control-threads=4
```

Plugin HTTP routes that wait on storage or locks (registered as control
routes) run on a separate pool, `--server.plugin-control-threads` (default `4`,
minimum `1`), so a plugin route blocked on slow storage never holds a thread
the engine's control work needs. Raise it when a plugin's control routes queue
behind each other, for instance many concurrent detaches during a storage stall.

`--server.stream_buffer_bytes` sets the per-HTTP-connection and per-gRPC-call
high-water mark for serialized responses (default 1 MiB). Producers pause above
it and resume after the buffer drains below half. Increase it only when more
per-connection buffering is a measured win; total memory scales with the number
of simultaneously slow streams.

## Memory budgets

`--max-ram-mb` is the node-wide budget (MiB) for memory Luxir manages
explicitly. It defaults to 25% of system RAM - or of the cgroup memory limit
when the process runs under one, so a container is sized by what the kernel
actually enforces rather than by the host's RAM. Subsystem budgets are derived
from it, so raising or lowering this one value moves them together. `0` leaves
the node unlimited. The resolved values are logged at startup.

```bash
./luxir --max-ram-mb=16384          # node budget; indexing gets 8192
./luxir --indexing.max-ram-mb=4096  # override just the indexing share
```

## Memory pressure admission

Budgets bound what Luxir manages; everything else (allocator overhead,
transport buffers, caches not yet on a budget, other processes in the same
container) can still push a node to its limit. Rather than accept work until
the kernel OOM-kills it, the node watches its memory and refuses new work with
a retryable error:

```bash
./luxir \
  --server.memory-limit-mb=0 \
  --server.memory-pressure-soft-percent=85 \
  --server.memory-pressure-hard-percent=92 \
  --server.memory-pressure-hysteresis-percent=5 \
  --server.memory-pressure-sample-ms=250
```

| Option | Default | Meaning |
| --- | --- | --- |
| `server.memory-limit-mb` | `0` | The limit thresholds are a share of. `0` uses the tightest cgroup v2 `memory.max` on the path from this process's cgroup to the root, else system RAM; a value caps the cgroup limit. |
| `server.memory-pressure-soft-percent` | `85` | At or above it, new update requests are refused and indexing is asked to flush. |
| `server.memory-pressure-hard-percent` | `92` | At or above it, new searches and further batches of running update streams are refused too. |
| `server.memory-pressure-hysteresis-percent` | `5` | A level is left only once use drops this many points below its threshold (hard ends below 87%, soft below 80% by default). |
| `server.memory-pressure-sample-ms` | `250` | Sampling period; `0` turns the monitor off. |

What counts as used excludes reclaimable page cache, so mapped segment files
and the OS file cache never count as pressure:

- Under a cgroup v2 memory limit (containers), it is that cgroup's
  `memory.current` less its `active_file` and `inactive_file` pages: anonymous
  memory, shared memory and kernel memory, which is what the cgroup's OOM
  killer acts on. Every process in the cgroup counts, as it does for the OOM
  killer.
- Otherwise it is this process's anonymous resident memory (`RssAnon`) against
  `server.memory-limit-mb`, or system RAM when that is unset. Host-wide memory
  used by other processes is not counted; set `server.memory-limit-mb` to the
  share of the host this node should stay within.

Allocator statistics are not used: they miss memory allocated outside
jemalloc, and freed pages awaiting decay are cheap to return. Sampling is a
timer on the node: admission reads the current state with one atomic load and
never issues a system call. A state change is logged at warning level.

| Work | Soft | Hard |
| --- | --- | --- |
| New update requests: HTTP buffered and NDJSON `_update`, gRPC `Update`, the first message of an `UpdateStream` | refused | refused |
| Further batches of an accepted NDJSON stream or `UpdateStream` | accepted | refused; the stream ends after its earlier acknowledgements |
| New searches (HTTP and gRPC) | accepted | refused |
| Running searches, paused streaming responses and their resumes, commits | continue | continue |
| Stats, health, metrics, schema reads, collection administration | served | served |

A refusal is `resource_exhausted` with code `memory_pressure`: HTTP `429` with
`Retry-After: 1` (gRPC `RESOURCE_EXHAUSTED`; a search reports it in-band). See
[Errors](http-api.md#errors). Soft pressure also lowers the shared indexing
RAM cap to half of what inverters hold (never below an eighth of the
configured cap, and only when that frees something), which flushes idle
inverters through the normal pressure-flush path without waiting for them, and
slows new indexing reservations; the configured cap returns when pressure ends.
`memory.pressure` in `_stats` reports the state, the measure, its source,
the thresholds, transitions and rejection counts.

Sizing: leave the hard threshold enough below the limit for the work already
accepted when it trips, roughly the indexing budget plus the node-wide search
memory ceiling plus in-flight request bodies. Lower the thresholds on small
containers, where one sampling period of growth is a larger share. If the node
sits at soft pressure while idle, the cause is not request load: look at
`luxir_allocator_bytes` and the caches.

## Indexing memory and request limits

```bash
./luxir \
  --indexing.max-ram-mb=8192 \
  --indexing.max-inverter-ram-mb=2048
```

- `indexing.max-ram-mb` is the shared MiB budget for all of a node's indexing
  work: merges reserve against it before they start, and inverters count their
  RAM against it, so a release that finds the budget over its cap flushes the
  idle inverter offering the most relief above the pressure flush floor.
  Retained delete packets count against the budget and are not flush relief.
  Inverters still flushing count too: while the budget is over its cap and a
  flush is in flight, new update batches that add documents wait for flushes
  to finish before they are indexed (requests see a slower reply, not an
  error), so indexing RAM stays near the cap when flushes fall behind ingest.
  It defaults to half of `--max-ram-mb`, and to none at all on a `--read-only`
  node, which never indexes. `0` leaves it unlimited.
- `indexing.max-inverter-ram-mb` flushes one inverter to a segment when it grows
  past that size, checked at the end of an update batch. Total indexing RAM
  is bounded by `indexing.max-ram-mb`, so this cap defaults to it:
  one inverter may hold the whole indexing budget (with a single stream there is
  nothing else holding it) but no more. It is clamped to 3814 MiB - an inverter's
  memory pool can address at most 4 GiB, and the clamp leaves headroom for one
  batch's overshoot - so an explicit larger value is clamped with a startup
  warning.
- Lower `indexing.max-inverter-ram-mb` to trade merge work for flush latency and
  peak RSS: smaller flushes land sooner and cost less at once, at the price of
  more segments to merge.
- `indexing.parallel-update-chunk-docs` (default 250) and
  `indexing.parallel-update-max-chunks` (default 8) let one large update
  request use several cores: a request that is not `all_or_none` and has at
  least twice the chunk size is split into up to that many chunks, each indexed
  into its own inverter in parallel. Every copy of an id stays in one chunk, so
  results are the same as indexing the request whole. Each chunk flushes to its
  own segment, so splitting adds merge work. Set the chunk size to `0` to turn
  splitting off. The server already processes batches of streamed NDJSON
  records in parallel and keeps each batch in one inverter. An inline
  `_update_` with its own `docs` array remains eligible for splitting.
  A storage failure in one chunk while indexing rolls the other chunks back,
  so the failed request leaves nothing behind. One while flushing the
  request's own commit fails the writer instead, as when a flush loses
  acknowledged updates, since the other chunks may already be installed.
- A merge that cannot reserve its memory waits and asks indexing to give some
  back, but never more than half of `indexing.max-ram-mb`: idle inverters are
  flushed for it only while indexing holds more than that half, and only an
  inverter holding at least its share of the half (and at least
  `indexing.pressure-flush-floor-mb`, default 4). Without a waiting merge,
  inverters are flushed only once the whole budget is in use.
- `indexing.max-merge-working-set-mb` (default `0`, meaning `indexing.max-ram-mb`)
  bounds the estimated working set of a background merge's most expensive
  field (ord column uninversion, term ord maps, geo and range point
  rebuilds, numeric points or postings built from a column); sources that
  would push it past the limit wait for a later merge. After a change
  of a numeric or geographic field's `index`, a merge that cannot build the
  new index within the limit leaves it out and logs that, as long as merging
  only what the sources have needs less. A
  force merge over the limit still runs, with a warning, and leaves such an
  index out only if it does not fit `indexing.max-ram-mb`. The size of
  the segments merges build is set per collection, in the schema's
  `merge_policy` (see [Merge policy](schema.md#merge-policy)).
- `indexing.merge-max-bytes` and `indexing.merge-max-docs` set this node's
  default caps on merged segments; the `-vector` forms (for example
  `indexing.merge-max-bytes-vector`) apply to schemas with a vector field and
  the `-remote` forms to remote storage, which takes precedence. `0` is
  unlimited. The defaults are those in [Merge policy](schema.md#merge-policy),
  and a collection's `merge_policy` fields override them. The default schema
  declares vector suffixes (`_v`, `_vs`), so its collections take the
  `-vector` caps.

`--indexing.source-default` (default off) keeps every document as submitted
(the `_source_` stored resource) in each new collection whose schema does not
declare `_source_`, including collections created on first use. A create request
opts out with `"stored_resources": {"_source_": {"enabled": false}}`. Existing
collections are never changed by it.

### Id filters

Applying a delete or an update by id looks up the id in every segment whose
id range could hold it. An id filter on each segment rules most of those
segments out without reading their id dictionaries, which matters most when
those segments are on remote storage. New segments get a `fuse16` filter by
default.

```bash
./luxir --indexing.id-filter=bloom
```

- `indexing.id-filter` picks what new segments get: `none`, `bloom`, `fuse8`
  or `fuse16` (default). Each segment records its own filter, so a change
  needs no reindex; merged segments move to the current choice.
- `fuse16` costs about 18-20 bits per id and lets 0.0015% of absent ids through,
  so even a batch of thousands of ids usually skips a segment. Building it
  holds about 34 bytes per id while a segment's id dictionary is written.
- Key cap: a `fuse8` or `fuse16` builder whose segment can hold more than
  min(2^24, `indexing.max-ram-mb` / 4 / 34 bytes) ids (16.8M ids, about
  570 MB, once the indexing budget is 2.2 GB or more or unlimited) builds a
  `bloom` filter instead, at max(32, `indexing.id-filter-bits-per-key`) bits
  per id. That skips segments nearly as well (about 0.003% of absent ids pass)
  at 4 bytes per document and needs no builder memory. Each such fallback is
  logged at info level.
- `indexing.id-filter-bits-per-key` (default 16) and `indexing.id-filter-min-kb`
  (default 16) size a `bloom` filter only: one chosen explicitly, the fallback
  above the key cap (which uses at least 32 bits per id), and the rare fallback
  when a fuse filter cannot be built. More bits per id lower its false
  positive rate (about 1.3% at 10, 0.13% at 16, 0.004% at 32) at that many
  bits of RAM and disk per document.
- With `none`, deletes look up every segment whose id range overlaps the
  batch.

`--indexing.huge-pages` is enabled by default in jemalloc builds. It advises
transparent huge pages for whole-huge-page indexing allocations; disable it
with `--no-indexing.huge-pages` (or `--indexing.huge-pages=false`). This is a
best-effort hint: a host with THP set to `never` still works using ordinary pages.

The HTTP request limits distinguish bounded material from streams:

```bash
./luxir \
  --indexing.max-request-body=32MB \
  --indexing.max-record=32MB \
  --indexing.stream-batch-size=1MB \
  --indexing.stream-batch-docs=10000 \
  --indexing.max-inflight-batches=0
```

- `max-request-body` caps buffered JSON requests and atomic NDJSON groups.
- `max-record` caps one streamed NDJSON record so a missing newline cannot grow
  memory without bound. It inherits `max-request-body` when unset.
- `stream-batch-size` and `stream-batch-docs` are internal handoff thresholds,
  not limits on the number of documents in one HTTP stream.
- `max-inflight-batches` bounds the number of internal batches one connection
  has decoding or indexing at once. `0` (the default) uses the worker count
  (`--server.workers`) plus two; `1` indexes one batch at a time. Reads pause
  when the limit is reached and resume as batches are indexed, without waiting
  for earlier batches to complete. A larger limit uses more staging memory.
  The same window bounds the updates one gRPC `UpdateStream` call has
  admitted and not yet answered.

### Update admission

Every update request, on either transport and for every collection, is
admitted node-wide before it reaches a writer, and holds its slot until it
completes. Indexing runs at lower priority than search, so without a bound a
client could queue updates faster than a busy node indexes them until memory
ran out.

```bash
./luxir \
  --indexing.max-inflight-updates=1024 \
  --indexing.max-inflight-update-bytes=512MB
```

| Option | Default | Meaning |
| --- | --- | --- |
| `indexing.max-inflight-updates` | 32 per `--server.workers`, at least 256 | Updates admitted and not yet complete. `0` is unlimited. |
| `indexing.max-inflight-update-bytes` | 25% of `--indexing.max-ram-mb` (12.5% of `--max-ram-mb` when that is unlimited), at least twice `--indexing.max-request-body` | Raw request bytes those updates hold. `0` is unlimited, as is the default when every RAM budget is. |

An update counts its raw body: a buffered HTTP request, one gRPC message, or
one internal NDJSON batch. A single update larger than the whole byte limit is
admitted when nothing else is in flight, so the limit never makes a valid
request impossible. The slot is released when the writer finishes with the
update, whatever its outcome, before any replica wait.

Past either limit:

- a unary gRPC `Update` fails with `RESOURCE_EXHAUSTED` (code
  `too_many_updates`);
- a buffered HTTP `_update` gets `429 Too Many Requests` with `Retry-After: 1`
  and the same code, before its body is decoded;
- a gRPC `UpdateStream` call and an NDJSON stream stop reading and resume when
  updates complete. Nothing is refused mid-stream: the client's writes back up
  through TCP or HTTP/2 flow control. A message a stream has already read, and
  an NDJSON group close or commit, still go ahead, so each stream can overshoot
  by one update.

No thread waits for room; a paused stream is resumed by the release that makes
it. Refusing or pausing happens before the writer sees the update, so it never
fails a writer or a shared inverter. Admitted bytes are also charged to the
indexing RAM budget as draining reservations (`luxir_index_ram_draining_bytes`):
merges wait for that RAM, but inverters are not flushed for it, since flushing
would not free it.

`_stats` reports the current state under `service.update_admission`.

gRPC also bounds its transport:

```bash
./luxir --server.grpc.max-concurrent-streams=1024 --server.grpc.resource-quota-mb=4096
```

- `server.grpc.max-concurrent-streams` (default 1024) caps the calls one client
  connection may have open at once (HTTP/2 `SETTINGS_MAX_CONCURRENT_STREAMS`);
  `0` uses gRPC's own default, unlimited.
- `server.grpc.resource-quota-mb` caps the memory gRPC's own buffers may use
  across connections; under it gRPC shrinks flow-control windows and refuses
  new calls. It defaults to 25% of `--max-ram-mb`, at least 64, and is
  unlimited when `--max-ram-mb` is. `0` is unlimited.

gRPC has one request limit, on the size of each received message (a unary
request or one message of a stream):

```bash
./luxir --server.grpc.max-receive-message-size=64MB
```

It defaults to `--indexing.max-request-body`, so the buffered HTTP and gRPC
ceilings move together. A larger message fails with `RESOURCE_EXHAUSTED`
before it is decoded; see [gRPC API](grpc.md#message-size). Replies have no
size limit; search results are streamed in bounded batches.

Search has its own limits:

```bash
./luxir \
  --search.request-memory-max-bytes=0 \
  --search.max-op-depth=8 \
  --search.read-ahead-max-bytes=256MiB \
  --query-cache-bytes=64MB
```

- `search.request-memory-max-bytes` is a per-request breaker for query memory
  such as facet aggregate state, prefix top-term selection and the set of docs
  a prefix, pattern or string range matches; `0` (the default) is unlimited.
- `search.read-ahead-max-bytes` caps the bytes one request may declare for
  read-ahead (advisory reads) across all its rounds; the default is 256 MiB and
  `0` is unlimited. Once the cap is reached the request stops declaring and
  reads on demand: results are identical and required reads are never refused.
  It is a per-request total on top of `cache.request-pin-bytes`, which bounds
  retained chunks.
- `search.node-request-memory-max-bytes` bounds the same tracked memory across
  every running search together. A charge that would pass it fails its search
  with the retryable `node_request_memory_exceeded` (HTTP `429` with
  `Retry-After`). It defaults to half of `--max-ram-mb`, the share indexing
  leaves, and is unlimited when that is; `0` is unlimited.
- `search.fuzzy-tables-max-bytes` bounds the memory of the tables that make
  fuzzy queries fast. It defaults to a sixteenth of `--max-ram-mb`, and is
  unlimited when that is; `0` builds no tables. See
  [Tables for fuzzy queries](#tables-for-fuzzy-queries).
- `search.word-rows-max-bytes` bounds memory for positional word rows, including
  builds and tables pinned by older readers. It defaults to an eighth of
  `--max-ram-mb`, but at least 256 MiB, or half of `--max-ram-mb` if that is
  less. It is 256 MiB when the node has no RAM limit. Set it to `0`
  to disable builds. Without a table, scoring reads the positions of an
  unfinished word from the stored text of the few documents that need them, or
  from postings: if the text has no copy of its own (`"stored": false` or
  `"stored_copy": false`), is not in a local file, or was indexed before the
  field got its present analysis, or if many documents need them.
- `search.column-codes-max-bytes` bounds memory for the codes of numeric
  columns: a byte for each document of a segment that says which values its
  column can have. An `instant_query` or `simple_query` whose score is
  multiplied by `popularity`, `recency` or another factor over a column passes
  over most matches with them. Codes are built in the background once searches
  ask for a column. The limit defaults to a sixteenth of `--max-ram-mb`, and is
  unlimited when that is; `0` builds none. A segment whose codes do not fit is
  searched without them, which gives the same hits but takes many times as long
  for the first letters of a word. The log names a segment that needs more than
  the whole limit, and `luxir_column_codes_refusals_total` counts every refusal.
  The codes of a column that searches no longer ask for stay until others need
  their room or a merge replaces the segment.
- `search.max-op-depth` bounds how deeply operations may nest in one request.
- Multi-term expansion limits are operator opt-ins, all off by default (`0`).
  With limits off, broad patterns on high-cardinality fields simply run. Operators
  exposing public endpoints can bound this work using the following options.
  A request cannot raise or disable an operator limit. Exceeding one fails with
  `RESOURCE_EXHAUSTED` naming the query and limit, never a truncated match set.
  See [Expansion limits](query-reference.md#expansion-limits).
  - `search.multiterm-max-expansions`: terms one query may expand per segment,
    counting selected terms for a capped prefix. A merge can change whether a
    query passes.
  - `search.multiterm-max-terms-examined`: dictionary terms visited across all
    multi-term and fuzzy scans, including refills, whether matching or not.
  - `search.multiterm-max-postings`: request-wide estimate, the summed docFreq of
    selected terms, not postings decoded. Fuzzy's scored rewrite is excluded.
  - `search.multiterm-min-prefix-length`: pattern-only minimum literal prefix in
    bytes for unbounded prefix, wildcard, and regex queries, and for a
    `match_phrase_prefix` whose `max_expansions` exceeds the default `50`.
    Finite languages are exempt. It never consults the index or cache. Default `0`
    disables the rule.

  For a search box, use the minimum prefix length: `simple_query` and
  `instant_query` search a shorter prefix as a word, and the request does not fail. The other three also
  hold for what a user types, and fail the request: a typed prefix such as `r*`
  can exceed any of them, and a fuzzy word such as `roc~` the one on examined terms.
  A `typed_facet` does not use up the list's allowance. It has the same limits again, counted from zero once
  for its query and once for its values. A beginning that they refuse, for the menu or for its list, closes the
  menu. Another filter in its domain that exceeds them fails the request.
- `multi_match` field lists containing patterns may resolve to at most `64`
  distinct physical targets after resolving search bindings and deduplicating,
  including explicit fields. See [Multi-match](query-reference.md#field-patterns).
- `query-cache-bytes` caps each collection's filter cache. It defaults to a 32nd
  of `--max-ram-mb`, but at least 64 MiB and at most 256 MiB, and is 256 MiB when
  the node has no RAM limit; `0` disables it. With many busy collections the
  caches add up, so set it lower there. A set larger than a fifth of the limit is
  not kept. Eviction ranks filters by recent charged and credited work per
  effective residency byte, lowest first; ties evict older publications.
  A lazy refresh under capacity pressure covers at least 4,096 cache activity
  epochs, including ordinary uses and shared serves over the same interval.
  Payload sweeps stop when values fit the budget; only metadata retains a low
  watermark. Activity excludes idle wall time.
  A funded build that needs eviction must rank above its victims and earn more
  than they do by its production cost over one activity window; equality keeps
  the resident.
  A key with a smaller advantage is not built while the cache is full.
  First builds with unknown production or size remain measurement experiments.
  Cache counters appear in `_stats?collections=true` (and on the collection
  and tenant `_stats` routes). Date ranges with an unrounded `NOW` bound are
  never cached; see [Dates](dates.md#date-math).
  `hits` counts shared serves and `misses` counts ordinary uses, each once per
  request, key and segment (or whole-reader value); a look counts neither.
  A request that builds counts as an ordinary use. Prometheus exposes these as
  `luxir_filter_cache_uses_total{route="resident"}` and `{route="ordinary"}`.
  Tracked keys accumulate ordinary work and unpaid investment in nanoseconds.
  Population requires owed work to cover production time plus debt; completion
  spends owed work and adds its measured production time to debt. Serves repay
  debt. An unpriced miss is charged the slot's last measured production and an
  unpriced serve is credited the production time of the value it used.
  Boolean filter-list joins instead settle from TopDocs segment execution time;
  their first purchase requires an ordinary observation. Before a measured
  production, clause uses estimate from decayed clause-build time per document
  when available. Untimed and ambiguous settlements remain assumed.
  Absent and served times are decayed segment-time means (gain 1/8); their
  difference estimates savings over the request mix, not any one request.
  Row views share the request's segment observations. A segment containing a
  claimed cache production teaches no observed times or payments; known
  payments are unchanged, and byproducts do not exclude observations.
  Ordinary segment/core-stable whole-query field-sort uses pay by observation.
  Before their first production, canonical whole-query demand uses its own absent
  mean as the price; a selective parent domain keeps the prior estimate. Whole-query
  productions do not train the clause prior. Measured prices replace both estimates.
  A funded canonical whole-query use priced from its absent mean, with neither
  a measured footprint nor a known raw count, builds once to measure its size.
  Eviction ranks that value by its actual bytes. Later purchases use its
  measured size, price and debt.
  Prepared and reader-stable field-sort sources retain their preparation reuse,
  provenance and reader-version checks.
  Join children and restricted exact-domain sources require timed observations
  to fund population. Outside a timed scope they serve resident values with
  assumed credit and otherwise execute without charging or claiming a build.
  A required Boolean clause whose score is the same for every match shares
  the set its filter spelling would use, under the same timed rule; a term or
  phrase that is constant only because the request asked for no scores does
  not.
  A prefix, wildcard, regexp or string range clause uses the set of its filter
  spelling whatever part it plays: scored, optional, or the whole query. When a
  request gathers all the lists of such a clause, the set is offered to the
  cache as a byproduct. A clause that reads some lists through cursors charges
  the time before that, for the dictionary and the short lists, and gathers the
  rest once the charges cover its price. These clauses are remembered apart from
  filters, so typed prefixes do not make the cache forget a filter it saw once.
  `build_us` counts claimed production, including rejected publications and
  excluding byproducts. `estimated_saved_us` sums credits; assumed and observed
  credits are estimates of savings. `unrepaid_evictions` counts capacity
  evictions credited less than their investment, and `unpaid_build_us` sums the
  unpaid time. `population_deferred` counts tracked population uses below the
  ledger threshold, once per request and value unit. `assumed_charges`,
  `observed_charges`, `assumed_credits` and `observed_credits` count ledger events
  by source. `capacity_deferred` counts funded uses refused by the capacity
  comparison, once per request and value unit, separately from funding
  deferrals. `outstanding_debt_us` sums unpaid investment and survives counter
  resets. Prometheus time counters use seconds and corresponding
  `luxir_filter_cache_*_seconds_total` names; outstanding debt uses
  `luxir_filter_cache_outstanding_debt_seconds`.
  Cache-control dumps report `owed_us`, `debt_us`, `credited_us`,
  `production_us`, its `production_source` (measured, absent, prior or unknown),
  `absent_mean_us`/`absent_count`, `served_mean_us`/`served_count`, and reference
  bytes, plus `recent_us` and its `recent_epochs` interval. The shard reports
  `recent_work_epochs`, `last_refresh_epoch` and `current_epoch`. Values also
  report `work_us`, `residency_bytes`, `ranked_rate_us_per_epoch` and `spoken_for`
  to inspect pending work and frozen victim prices. `include_ghosts` includes
  retained ledgers without a payload. `raw_cardinality`, when known, is the
  exact raw count from a completed segment production or a complete canonical count,
  including after eviction. On segments without deletes, COUNT and exact-count
  TOP_K consumers that need only the count read it before population, avoiding
  count execution and materialization. Count-only consumers never populate or
  credit membership on canonical segments without deletes. Unknown COUNT and
  bounded counts keep ordinary execution; exact-count top-k counts first on
  tracked unknown keys. Complete count facts can omit the membership weight,
  just as resident sources do. Reader-stable, restricted-domain
  and deleted-segment counts retain their membership credit.
  Constant first-K membership and consumers that read the set retain their demand.
  A flush drops values and metadata, including ledgers, while keeping sightings,
  so a known query is readmitted immediately; unpriced membership uses rebuild immediately. Flush with
  `reset_admission` also forgets sightings and restarts admission tracking.
  Metadata retirement and disabling the cache discard ledgers.
  The gRPC `Admin/CacheControl` call's `max_bytes` (administration only)
  changes the budget at runtime: a shrink evicts down to the new budget, a
  grow evicts nothing, and `0` disables the cache and drops its entries.
  Without a tenant or collection it sets every collection, including ones
  created later; with a tenant or collection it sets the existing ones
  selected. The setting is kept when a collection is replaced (for example by
  a follower's re-download), dropped when the collection is deleted, and not
  persisted: a restart returns to `query-cache-bytes`.

## Tables for fuzzy queries

To find the terms within some edits of a word, a fuzzy query or a `match` with
`fuzziness` walks the field's term dictionary in each segment, or the part of it
whose terms begin with the same `prefix_length` characters. The server keeps
tables of how a field's terms begin, and with one it goes to the few places
where similar terms can be. That is many times faster with `prefix_length` 0,
where they can begin with any character, and several times with the default
of 1. The gain gets smaller with each character more, and above 3 tables are not
used. They change how long a search takes, and not what it finds or its scores,
except that one near a limit on the
[terms examined](query-reference.md#expansion-limits) may pass or fail with a
table where it would not without.

There is nothing to turn on. Tables are only in memory. The server builds those
of a field in the background once enough requests searched it within some
minutes: two with two edits and `prefix_length` 0, or about 15 with one edit, and
more behind a prefix. From then on new segments get theirs after a refresh or a
merge. A collection that is idle keeps its tables. Those of a field go with
the first commit after an hour in which it was not searched. No search waits for
a build. Fewer than 256 terms, in a dictionary or behind a prefix, need no table.
Other requests are not affected.

A table of words takes one to two bytes for each distinct term of a dictionary
with many millions of them, and three to four for one with some ten or hundred
thousand. For small dictionaries, and for short words in scripts with many
characters, it can be ten. Terms that begin alike take much less. A build needs
no more memory than its table. `search.fuzzy-tables-max-bytes` bounds both
together. When a new table finds no room, others are evicted for it if all of
them together lately saved clearly less time than it would have. If not, it is
refused and searches go on walking until it fits or the field is searched more
than others.

`memory.fuzzy_tables` in `GET /_stats` has the tables, their bytes, refusals and
evictions, and how many lookups had a table. `service.fuzzy_table_build` has the
builds. Many lookups without a table, together with refusals or evictions, mean
that the limit is too low.

## Time-zone data

IANA time-zone names require the system zoneinfo database (`tzdata`), read
from `$TZDIR` or `/usr/share/zoneinfo` at startup. Without it, date queries
retain UTC and fixed-offset support but named zones are unavailable. Keep the
zoneinfo data identical across machines if requests must produce identical
civil-time boundaries.

## Shutdown and recovery

On `SIGTERM` or `SIGINT` the server starts answering `GET /ready` with 503,
stops accepting gRPC calls, waits for in-flight gRPC and HTTP requests to
finish, stops background work (scrubbing, replication), releases the data
directory and exits with status `0`. gRPC calls still open after
`--server.drain-timeout-ms` (default 20000; 0 waits for every call) are
cancelled: a stream a client keeps open between requests would otherwise hold
the drain until the process is killed. Updates
that were not yet committed are not committed by shutdown: only acknowledged
commits are durable, so before a planned stop quiesce producers and publish an
immediate commit. A second signal during the drain exits immediately with
status `128 + signal`. After an unplanned stop, the filesystem backend
reopens the last durable commit. If recovery selects an older valid root, a writer
publishes it under a new incarnation so followers cannot confuse it with an
older generation of their current source. File retirement does not fsync removals:
reappearing obsolete files are harmless and a later sweep reclaims them.

### Running under systemd

On Linux, the server speaks systemd's notification protocol without needing
libsystemd, so a unit can use `Type=notify`. Luxir sends `READY=1` once the
HTTP and gRPC servers accept connections, and `STOPPING=1` when a shutdown
signal starts the drain. With `WatchdogSec=` set, Luxir sends `WATCHDOG=1`
every quarter of the timeout. During startup it pings unconditionally;
`TimeoutStartSec=` bounds startup. Once the server is ready, a ping first
requires `GET /health` on the HTTP port to answer over loopback, with each
probe given a quarter of the timeout. A server that accepts no connections or
routes no requests for the whole timeout is therefore aborted (`SIGABRT` by
default, which leaves a core that shows where it hung) and restarted under
`Restart=`. Without HTTP, the pings only show that the process is alive.
Outside systemd, none of this does anything.

```ini
[Service]
Type=notify
NotifyAccess=main
TimeoutStartSec=300
WatchdogSec=60
Restart=always
```

At startup, a collection whose top-level index metadata cannot be parsed is
kept as a tombstone rather than preventing healthy collections from loading.
Queries and updates to that collection return the recorded load error as an
`unavailable` error (HTTP `503`, code `collection_unavailable`) and the server
will not silently recreate storage over it. Other segment corruption is
detected when the affected reader is opened, or earlier with the
[file integrity checks](#file-integrity-checks) below.

## Crash reports

On a fatal signal (`SIGSEGV`, `SIGBUS`, `SIGILL`, `SIGFPE`, `SIGABRT`) the
server writes a report to stderr and then dies by the same signal, so a core
dump is still produced when the core limit allows one. The report starts with
the signal, the fault address, the thread name, the version and commit, the
executable's build ID and load base, and the raw frame addresses, written with
async-signal-safe calls only:

```
Luxir crashed: SIGSEGV (code 1, addr 0x10) in thread luxir_tbb_3 (tid 4242)
Luxir 0.5.0 (armv8-a) commit 0123abcd...
build-id 5f2c... load base 0xaaaab2c40000
#0 0xaaaab3a1c7e4 (luxir+0xddc7e4)
Running requests: 2, recorded in /data/node/inflight
  search grpc running tenant=t0 collection=products request_id=r-17 max_parallel=0 age_ms=1532 tid=4242 op=q:top_docs [crashing thread]
  update http queued tenant=t0 collection=logs age_ms=40 tid=4198 op=docs=500 deletes=0
  memory 2210 ms ago: resident 1934622720 bytes, peak 2013265920 bytes, cgroup 2041577472 of 2147483648 bytes
```

The running requests follow the frames (see [Post-mortem](#post-mortem)
below); `[crashing thread]` marks those last advanced by the thread that
crashed. With a filesystem data directory, the same report is also written to
`node/crash.txt` in it, replacing the previous one, so it survives a lost
stderr.

On Linux a symbolized stack trace follows: function names from the
executable's symbol table, and source lines when it carries DWARF. It is
abandoned after a few seconds (for example when the crash corrupted the
allocator); the raw frames remain usable with the debug file whose build ID
matches: `addr2line -f -C -e luxir.debug 0xddc7e4`. An uncaught exception is
reported with its type and message before the abort. Threads the server names
(request, search, accept and background threads) get an alternate signal
stack, so a stack overflow on them is reported too. `--no-crash-handler`
leaves fatal signals to their default action, for example under a debugger.
AddressSanitizer builds keep ASan's own report.

### Post-mortem

Every node keeps a fixed table of its running requests: searches from
dispatch to their final reply (`queued` while waiting for `min_commit`,
`running`, then `replying`), update batches from admission until indexed
(`queued` behind the writer, then `running`), and administration requests
(collection create, delete, rename and swap, schema, stats, cache control and
plugin routes) while their handler runs. Each entry records the kind,
transport, tenant and collection, `request_id`, start time, thread, a short
operation summary (a search's `name:kind` ops and its `max_parallel`, an
update's document and delete counts) and its phase. Fields longer than the
table's fixed width are truncated. The table has 256 entries; requests past a
full table run normally and are counted as untracked.

With a filesystem data directory the table lives in `node/inflight` (about
64 KiB, mapped shared), so the kernel keeps its last state even when the
process cannot report anything itself: `SIGKILL`, the kernel or cgroup OOM
killer. The file also records whether the node shut down cleanly, the fatal
signal or uncaught exception the crash handler saw, and a memory sample taken
every 5 seconds: resident and peak resident bytes, and the cgroup's
`memory.current`, `memory.max` and `memory.events` `oom_kill` count.

When a node starts on a directory whose previous process did not shut down
cleanly, it logs a warning naming the likeliest cause, the memory at the last
sample, and every request and collection that was running:

```
The previous run on this data directory did not shut down cleanly: oom_kill (cgroup memory.events oom_kill rose from 0 to 1)
  pid 812, Luxir 0.5.0 commit 0123abcd5678, started 2026-11-18T09:12:03Z; at the last memory sample (2026-11-18T10:40:51Z): resident 1953 MiB, peak 1990 MiB, cgroup 2040 MiB of 2048 MiB
  2 requests were running; collections: t0/logs (1) t0/products (1)
    search grpc running t0/products request_id=r-17 op=q:top_docs,f:field_facet started 2026-11-18T10:40:50Z
    update http queued t0/logs op=docs=500 deletes=0 started 2026-11-18T10:40:52Z
```

The cause is the strongest evidence available:

| `cause` | Evidence |
|---|---|
| `uncaught_exception` | `std::terminate` ran; `detail` has the exception's type and message |
| `signal` | The crash handler saw a fatal signal; `detail` names it, and `node/crash.txt` has the report |
| `oom_kill` | The cgroup's `oom_kill` count rose since the last sample (only where the cgroup and its counter survive the restart; a new unit or container cgroup starts at zero) |
| `forced_exit` | The process was killed, or signalled a second time, while shutting down |
| `memory_limit` | At the last sample, cgroup memory or resident memory was within 10% of the cgroup limit or of host memory |
| `unknown` | Killed without a report: `SIGKILL`, an OOM kill in a cgroup this process cannot see (a container that was recreated), or power loss |

The same record is in `/_stats` as `unclean_exit` (cause, detail, pid,
version, start and last sample times, memory, and the `requests` that were
running) and in Prometheus as `luxir_unclean_exit_info{cause,version}`,
`luxir_unclean_exit_timestamp_seconds`, `luxir_unclean_exit_resident_bytes`,
`luxir_unclean_exit_cgroup_memory_bytes`, `luxir_unclean_exit_cgroup_memory_max_bytes`,
`luxir_unclean_exit_requests` and
`luxir_unclean_exit_collection_requests{tenant,collection}`. They stay until
the node restarts after a clean shutdown, so an alert on
`luxir_unclean_exit_info` fires for the whole life of the process that
followed a crash. The file is versioned and checked field by field: a record
that does not validate is ignored with a warning, and the node starts
normally. A RAM data directory and a read-only node keep the table in memory
only: a crash report still lists the running requests, but nothing survives
the process.

## File integrity checks

Every committed manifest records each file it references with its size and
xxh3-64 digest, computed while the file is written. Checks read a file with
its own descriptor (never through the mapping queries use), so a bad sector
fails the check instead of the process, and a check never touches the request
threads' address space.

- **Transfers** always verify: a replicated file is hashed while it streams in
  and is installed only if it matches, and a follower hashes a leftover local
  candidate before reusing it. Reuse by hard link (a repointed follower,
  `luxir promote`, writer recovery from an older root) compares manifest
  descriptors only; whether the linked bytes still match is the at-rest
  question the checks below answer.
- **`--store.verify-on-open=full`** reads every file of every collection's
  committed snapshot at startup, one collection at a time on the node's
  indexing threads. Within a collection, files hash in parallel, largest first;
  checksum descriptors are held for at most one collection at a time. Checked
  files are verified before any reader maps or parses them. Readers map those
  same descriptors, so a file retired during hashing remains readable. The
  default, `none`, trusts the manifest footer and file sizes. A mismatching, missing or unreadable file fails only that
  collection: it loads as unavailable (HTTP `503`, code `collection_unavailable`)
  with an error naming the file (`checksum mismatch: <file>: expected size=..
  xxh3=.., actual ..`, `missing file: <file>` or `unreadable file: <file>: ..` for EIO),
  and its data is kept. Other verification errors also fail the load, with
  `could not verify file: <file>: ..`; verification never creates corruption
  markers. A follower then fetches the damaged files from its source. `luxir promote --store.verify-on-open=full` checks the files it links
  the same way. Startup reads the whole index, so expect it to take as long as
  reading the data directory once.
- **`--store.scrub-interval-s=N`** (default `0`, off) re-reads the files of
  every published snapshot every `N` seconds on one thread, with `O_DIRECT`
  where the filesystem allows so the pass reads the media and leaves the page
  cache to queries, paced to `--store.scrub-max-bytes-per-sec` (default
  `64MB`, `0` for unthrottled; the rate is the throttle, the thread's low CPU
  priority only yields the CPU). A size/digest mismatch, EIO, or a held file
  missing on a writer or follower is logged at error level and fails
  the collection: it is unavailable with the same error, a writer publishes
  nothing more over the damaged bytes (no further update, commit or merge), and
  the suspect file is recorded in a `corrupted_<id>` marker in the incarnation
  directory. `GET /_stats` reports node-wide `scrub` counters (`passes`,
  `files`, `bytes`, `mismatches`, `errors`, `last_pass_end` in Unix milliseconds)
  while scrubbing is enabled. `mismatches` includes EIO and unexpectedly missing
  files. Other errors (such as descriptor exhaustion, allocation failures or
  permission errors) are warnings counted in `errors`; they leave the collection
  available and the next pass retries. On a read-only node a live writer can
  retire files still served through mappings: the scrub skips missing files.

On a writable node a marker survives restarts: at startup the files it names
are re-verified with `O_DIRECT` where supported, whatever
`--store.verify-on-open` says. Under `full` other files use buffered reads.
The collection stays unavailable while a suspect file still fails; the marker
is removed once its files pass or are replaced. Read-only nodes honor existing
markers but cannot persist new ones or clear them, so their scrub failures do
not survive a restart unless another process recorded a marker.

Markers travel with `luxir promote` and writer recovery into a new incarnation,
restricted to files in the copied manifest. A promoted or recovered writer
therefore re-checks known suspects even under the default policy. A follower
repairs a scrub hit by itself: the next sync re-downloads every marker-named
file even if its buffered hash matches, checks other local candidates as usual,
and installs the copy again. Suspect files are never linked from the serving
copy, and a failed serving collection supplies no hard-link reuse. An advance
cannot replace a suspect serving file in place; repair first unloads the failed
collection and re-stages it. Repair a writer by restoring from a follower
(`luxir pull` and `luxir promote`) or by replacing the damaged file from a
backup and then reopening the collection or restarting.

`LuxirNode::reopenCollection(id)` (an engine hook for plugins) opens a failed
collection again in place, without a restart, detach or attach. It applies to
a loaded collection that failed (a scrub hit, a damaged or missing object, a
failed writer) and to a collection that failed to load, for example on a
transient storage error at startup. The reopen re-verifies the files its
markers name, as a startup does; while one still fails, the collection stays
unavailable with the new error and the call can be repeated. It never commits:
the failed writer is closed as it is, so updates it accepted but had not
published are dropped, and the collection serves its last published commit. A
read-only view reopens read-only. Reopen refuses a collection that has not
failed, one assigned to another node (also when the assignment moves while it
opens), followers, and nodes with bucket sync; a detach, close or second
reopen of the same collection meanwhile fails with "changing".

## What a deployment supplies

Some parts of a production service stay with your application and platform:

- **Users and permissions.** Your application decides who may search and change
  what. Luxir provides TLS, mutual TLS and separate ports for administration and
  for [searches only](security.md#listeners).
- **Starting a new writer when one dies.** Luxir does not elect one. On a
  [shared filesystem](#shared-filesystem) or [S3](#direct-s3-writer-experimental),
  have your platform start another with the same node id, and it continues from the
  last commit. With followers, [promote one](replication.md#copy-restore-or-promote).
- **A schedule for backups.** `luxir pull` copies every collection from a running
  server, and `luxir promote` turns a copy into a writer.
  [Bucket sync](#bucket-sync-experimental) keeps a bucket up to date in the
  background, but follows deletes too, so it is not a backup by itself.

Luxir is pre-1.0, and its wire and schema interfaces can change.
