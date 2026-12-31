# Indexing

Send documents in a JSON request, or stream them as NDJSON. A JSON request is
useful for a batch of documents, including a batch that must be atomic. An
NDJSON stream can carry a feed or a file of any size: documents are indexed
as the bytes arrive, with no bulk size to choose and no stream-size limit.
Either way, a write to a collection that does not exist yet creates it.

Both forms use:

```
POST /collections/{collection}/_update
```

## JSON updates

Send a bounded update as `application/json`:

```http
POST /collections/books/_update
Content-Type: application/json

{
  "request_id": "load-42",
  "docs": [
    {"id": "b1", "title_t": "Dune", "year_i": 1965},
    {"id": "b2", "title_t": "Dune Messiah", "year_i": 1969}
  ],
  "delete_ids": ["retired-book"],
  "return_ids": true,
  "commit": {}
}
```

```json
{
  "request_id": "load-42",
  "update_version": 1,
  "status": "ok",
  "ids": ["b1", "b2"],
  "took_us": 2140,
  "writer_epoch": 1
}
```

`took_us` is the server-side wall time, in microseconds, from receipt of the
complete request message until its response is ready to serialize, including
parsing and any commit and replica wait. It excludes serializing, queueing,
and sending the response.

One request can add documents, delete by id, and commit. The request fields
are:

| Field | Meaning |
|---|---|
| `request_id` | Opaque correlation value echoed in the response. |
| `docs` | Row-oriented JSON documents. |
| `delete_ids` | IDs to delete; an absent ID is a successful no-op. |
| `patches` | Partial updates of existing documents; see [Partial updates](#partial-updates). |
| `all_or_none` | Roll back the whole request if one document fails. Default `false`. |
| `return_ids` | Include successfully indexed IDs in request order, including generated ones (see [IDs](#ids-overwrites-and-deletes)). |
| `commit` | Make changes visible, with optional commit controls. |
| `field_map` | Rename input document keys onto schema fields for this request. |
| `drop_unmapped` | Drop doc keys not present in `field_map` instead of indexing them. |
| `source_includes` / `source_excludes` | Keep only (or all but) these paths in the stored source of this request's docs, replacing the collection's lists; see [Documents](documents.md#keeping-only-part-of-the-source). |
| `writer_precondition` | A value a storage plugin checks before the request is admitted (for example the writer generation the caller expects); a request whose precondition does not hold, or that no plugin checks, is refused and applies nothing. See [Plugins](../dev/plugins.md#writer-preconditions). |

Built-in field templates give `title_t` its text type and `year_i` its integer
type. You can also define fields explicitly or add templates for new groups
of fields; see [Documents and values](documents.md#field-templates-types-from-field-names).
Over gRPC the same request is `Indexer.Update` with row maps in `docs`; see
the [gRPC API](grpc.md).

## Unbounded NDJSON ingest

Set `Content-Type: application/x-ndjson` and put one document on each line:

```http
POST /collections/books/_update
Content-Type: application/x-ndjson

{"id":"b1","title_t":"Dune","year_i":1965}
{"id":"b2","title_t":"Dune Messiah","year_i":1969}
{"_end_":{"commit":{}}}
```

```json
{"update_version":2,"status":"ok"}
```

There is no stream-size limit. Luxir frames records as bytes arrive and
splits ordinary input into internal batches, so a client does not choose a
bulk size or hold a batch in memory. Size limits apply to a single record and
to an `all_or_none` group, not to the stream.

A single connection can have several internal batches indexing concurrently.
The server pauses reading when the limit on batches in flight is reached and
resumes as batches complete, keeping buffering bounded as the stream grows.

To send a file you already have, let `curl` stream it without reinterpreting
newlines:

```bash
curl -X POST 'http://localhost:9400/collections/books/_update?commit=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary @books.ndjson
```

### Stream grammar

Three record forms make up a stream:

- A normal JSON object is a document.
- `{"_update_": {...}}` opens a group. The inner object is the HTTP JSON form
  of the protobuf [`UpdateRequest`](../reference/protobuf.md#message-luxir.updaterequest) message,
  with options such as `request_id`, `all_or_none`, `return_ids`,
  `field_map`, `drop_unmapped`, `source_includes` / `source_excludes`,
  `writer_precondition` (checked before each batch of the group, or when a
  group that submits nothing closes; with `?commit=true` also before the final
  commit), or a collection override.
- `{"_end_": {...}}` closes the group and may commit. An empty object is a
  checkpoint that closes and reports the current group without ending the
  HTTP stream.

Options do not leak from one group into the next. For example, two
independently reported groups followed by one commit:

```http
POST /collections/books/_update
Content-Type: application/x-ndjson

{"_update_":{"request_id":"fiction","return_ids":true}}
{"id":"b1","kind_s":"fiction","title_t":"Dune"}
{}
{"_update_":{"request_id":"nonfiction"}}
{"id":"b2","kind_s":"nonfiction","title_t":"The Making of the Atomic Bomb"}
{"_end_":{"commit":{}}}
```

```jsonl
{"request_id":"fiction","update_version":3,"status":"ok","ids":["b1"]}
{"request_id":"nonfiction","update_version":4,"status":"ok"}
```

The response is NDJSON too, one update response per completed group. NDJSON
stream acknowledgments do not carry `took_us`. The URL collection is the
default; a control object can set
`"collection":"archive"` for the following group, so one connection can feed
several collections.

A stream may retain only the first 100 returned IDs and errors for a group;
indexing and `total_errors` are not capped by that reporting bound. A
request-level failure ends the stream: its response line carries
`status: "error"` and the `error` object alongside whatever the group had
already reported, and no later records from that connection are accepted.

A malformed document record also ends the stream, with error code
`invalid_json`. Document records are decoded by the indexing workers, not as
they are read, so the failure is reported when the internal batch carrying the
record is processed: earlier batches stay indexed, the batch holding the bad
record indexes nothing and runs no commit it carried (an `_end_` commit, for
example), and batches the connection had already submitted behind it are
still processed, so they are normally indexed. The error line's `docs_indexed_so_far` counts what was. Inside an
`all_or_none` group the whole group fails. Control records are decoded in stream order as
they arrive, so a malformed control record fails before anything after it is
submitted.

The document-per-line [search export](searching.md#stream-every-match) uses
this same framing, and its `_header_` records are recognized and skipped, so
an export can pipe straight back into `_update`.

## Visibility and commits

An accepted update is searchable once a commit publishes a new index view.
Commit whichever way fits:

- In a JSON update body: `"commit": {}`.
- On the request URL, JSON or NDJSON: `POST /collections/main/_update?commit=true`.
- At the end of a stream: `{"_end_": {"commit": {}}}`.
- With no documents at all: `{"commit": {}}` as the whole body.

An empty commit object commits immediately and the response waits for
publication. A request that fails as a whole (`status: "error"`) runs no
immediate commit, though a positive `commit_within_ms` it set may still
publish other updates. The response's optional `commit` field identifies the resulting
snapshot as the token `"19a38a9f000:42"` (`incarnation:index_gen`, where the
incarnation is an 11-digit hexadecimal millisecond timestamp). The
incarnation is part of the identity: deleting and recreating a collection changes its incarnation. Updates acknowledged before publication
(including deferred commits) omit it. A forced merge returns the final merged
snapshot's id. An NDJSON URL EOF commit always returns
`commits: {name: {commit?, replicas?, bucket?, error?}}`, including for one collection.
The wait results appear only when requested. They report their outcomes independently
of local commit success and preserve the commit token on timeout or cancellation.
Unary updates and explicit group commits return the same fields at the top level.
All admitted outcomes are collected. A local collection commit failure sets
`status: "error"` and a top-level `error`, with HTTP 200.

The request's `commit` object may contain:

| Field | Meaning |
|---|---|
| `commit_within_ms` | Publish within this many milliseconds. `0` is immediate; a positive value lets the update response return before publication. |
| `build_aux_indexes` | Missing vector overlays to build, such as `["*"]` or `["vec.embedding_v"]`. Existing overlays are retained; empty requests no builds. |
| `wait_for_merges` | Wait for in-flight merges before publishing. |
| `wait_for_replicas` | Typed requirement: `{"count": N}` or `{"all": {}}`. Forces an immediate commit; see [Replication](replication.md#2-commit-and-wait-for-followers). |
| `wait_for_replicas_timeout_ms` | Visibility wait deadline; absent = 30000, zero checks immediately. Does not undo the local commit. |
| `wait_for_bucket` | Forces an immediate commit and waits for the bucket to serve it. Requires [bucket sync](operations.md#bucket-sync-experimental). |
| `wait_for_bucket_timeout_ms` | Absent defaults to 30000. Zero checks existing proof without requesting publication. |
| `max_segments` | Force the committed data down to at most this many segments before returning. `0` means no forced merge. |
| `respect_merge_caps` | With `max_segments`: merge only within the collection's [merge caps](schema.md#merge-policy) and working-set limit, packing adjacent segments into cap-sized ones. Stops at `max_segments` or when nothing more fits, so more segments may remain; `max_segments: 1` asks for as few as the caps allow. |

On the HTTP path, `?commit=true` guarantees the request is published before
it completes: a JSON body commits immediately (`commit_within_ms` is forced
to `0`; its other commit options still apply), and an NDJSON stream commits
at the end of the stream. `?wait_for_bucket=true` also implies this commit.
When both waits are requested, the response contains both results after each has ended.

Commits are crash-safe: segments are immutable and a commit point is
published atomically, so a crash reopens the previous commit rather than a
half-published view. Frequent forced merges are expensive; `max_segments` is
an explicit maintenance action, not a normal ingest setting. See
[Operating Luxir](operations.md#visibility-policy) for choosing a commit
interval.

### Reconciling an uncertain write

An update is applied before its commit runs. When the commit fails or times
out, the update is not undone: the next successful commit publishes it, or it
is lost if the writer fails or the node stops first. To tell which, keep the
response's `writer_epoch` and `update_version` as a token `(e, v)` and read the
collection's writer stats (`collections[].shards[].index`):

| Field | Meaning |
|---|---|
| `writer_epoch` | Epoch of the current writer. A writer that opens claims a new one. |
| `accepted_update_version` | Highest update version the writer assigned. |
| `durable_update_version` | Every update at or below this version that succeeded is in a published commit. Commits run in update order, so a commit covers all earlier updates. |
| `pending_update_version` | How many versions this writer assigned above `durable_update_version`; above zero while accepted updates wait for a commit. |

While `writer_epoch == e`, the update is durable once
`durable_update_version >= v` and pending before; commit again to publish it.
Once the epoch changed, compare nothing: a new writer starts its versions
well past the durable one, so once it commits, `durable_update_version` also
passes the versions of updates that were dropped. The update is then durable if and only if its documents read back
(by id, or by a search after the reopen). Updates dropped by a writer failure
or reopen are not reported.

With a directory that publishes in the background, "durable" means committed
through the directory, which may still be uploading it.

## IDs, overwrites, and deletes

Indexing a document whose `id` already exists replaces the old document.
Replacement is whole-document replacement, not a field patch: a field omitted
by the new version is absent from the new document. An ID is used as given;
a numeric ID is stored and returned as its canonical string, so `123` and
`"123"` are the same document. To change some
fields of a document, see [partial updates](#partial-updates).

What a document without an ID (absent, `null`, or `""`) does is the collection's
[`id_mode`](schema.md#document-ids):

| `id_mode` | A document without an ID |
|---|---|
| `allow_missing` (default) | Is indexed without one: searchable, but not fetchable, replaceable or deletable by ID. |
| `generate` | Gets a unique ID from the engine, returned by `return_ids`. |
| `require` | Is rejected with a `missing_id` document error. |

Generated IDs are 13-character strings (Crockford base32 of a 64-bit
snowflake: milliseconds since 2026-01-01, the writer lifetime, a sequence).
They sort in creation order within one writer lifetime and are unique per
collection without any coordination service. Each writer open claims the
collection's writer state, which numbers the lifetime, and each commit
records the generator's clock so a reopened writer never goes back in time.
Because a generated ID is new by construction, those documents skip the
overwrite bookkeeping, which makes `generate` the fastest way to bulk-load
documents that have no natural key.

```http
POST /collections/events/_schema

{"id_mode":"generate"}
```

```http
POST /collections/events/_update

{"docs":[{"msg":"started"},{"msg":"stopped"}],"return_ids":true,"commit":{}}
```

```json
{"update_version":3,"status":"ok","ids":["0E4M2Z9K8C000","0E4M2Z9K8C001"]}
```

### Get by ID

Fetch documents by ID. A get runs as a search for those IDs, so it sees what
searches see: documents become visible when committed. The response has the
search response shape, with the documents in op `docs` in index order; an ID
with no live document is simply absent.

```http
GET /collections/books/_doc/b1
GET /collections/books/_doc/b1?fields=title_t,year_i
POST /collections/books/_mget

{"ids":["b1","b2"],"fields":["title_t"]}
```

`_mget` also takes `min_commit` (with `min_commit_timeout_ms`), like a search,
to wait for a commit token returned by an update. `?format=docs` returns bare
document lines, as for `_search`. In a path, percent-encode an ID containing
`/` or `%` (`/_doc/a%2Fb`).

### Delete by ID

```http
DELETE /collections/books/_doc/b1?commit=true
POST /collections/books/_delete?commit=true

{"ids":["b1","b2"]}
```

```json
{"update_version":2,"status":"ok"}
```

A delete is an update with only `delete_ids`; deleting an absent ID is a
successful no-op. It takes the same URL options as `_update` (`commit`,
`wait_for_replicas`), and the body may carry `commit` options instead. The
same deletes can be sent in any update request:

```http
POST /collections/books/_update

{"delete_ids":["b1","b2"],"commit":{}}
```

Over gRPC, `Searcher.Get` and `Indexer.Delete` take
[`GetRequest`](../reference/protobuf.md#message-luxir.getrequest) and
[`DeleteRequest`](../reference/protobuf.md#message-luxir.deleterequest).

## Partial updates

A collection that stores its source (`_source_`, see
[keeping documents as submitted](documents.md#keeping-documents-as-submitted-_source)) can patch documents in place:
the engine reads the newest version of the document, applies the
operations to its source, and indexes the result instead, so indexed fields
can change too. In a source kept as JSON, values the patch does not touch keep
their submitted bytes; a source received as a protobuf `Map` is kept as JSON
once patched.

```http
POST /collections/books/_update

{"patches":[
  {"id":"b1","ops":[
    {"op":"set","path":"price","value":12},
    {"op":"increment","path":"stock","value":-1},
    {"op":"append_unique","path":"tags","value":["sale"]},
    {"op":"unset","path":"promo"}]},
  {"id":"b2","upsert":true,"ops":[{"op":"increment","path":"views","value":1}]}]}
```

```json
{"update_version":7,"status":"ok","commit":"...","patch_results":[
  {"id":"b1","status":"updated","version":7},
  {"id":"b2","index":1,"status":"created","version":7}]}
```

Operations apply in order. A path names a value by dotted object keys
(`meta.color`); it never descends into arrays, and it cannot name `id` or a
reserved `_name_` field. A path splits at every dot and has no escape, so it
cannot name a key that itself contains a dot: `set` of `meta.size` writes
`{"meta":{"size":...}}` beside an existing `"meta.size"` key. Change such a
key with `merge` (`{"op":"merge","value":{"meta.size":3}}`) or `replace`.

| Op | Effect |
| --- | --- |
| `set` | Sets the value, creating missing objects on the way. `null` is refused: use `unset`. |
| `unset` | Removes the field (every duplicate key). |
| `merge` | RFC 7396 merge patch of the object at `path` (the document when `path` is empty); `null` removes a key. |
| `replace` | Replaces the whole document with `value` (no `path`); the id stays. |
| `increment` | Adds a number (negative to decrement). A missing field counts as 0. |
| `multiply` | Multiplies by a number. A missing field counts as 0. |
| `min`, `max` | Keeps the smaller or larger of the field and `value`; a missing field takes `value`. |
| `append` | Adds `value`, or each element of a list `value`, to the field's list; a single value becomes a list. |
| `append_unique` | `append`, skipping values already present. |
| `remove_values` | Removes every element equal to `value` (or to an element of a list `value`). |

Arithmetic works on single-valued integers and doubles; integers stay
integers, and an overflow or an integer outside 64 bits fails the patch.

Preconditions decide whether a patch applies:

- `when`: conditions on the current document, `{"path", "op", "value"}` with
  `op` one of `eq`, `ne`, `lt`, `lte`, `gt`, `gte`, `exists`, `missing`. A
  missing field fails every comparison except `ne`, unless the condition gives
  a `missing` value to compare instead. A false condition makes the patch
  `skipped`.
- `exists`: `must` (a missing document is `not_found`) or `must_not` (an
  existing document is a `conflict`; a missing one is created).
- `if_version`: optimistic concurrency. The document's `_version_` must equal
  it, or the patch is a `conflict`. Reopening a collection never reuses a
  version, but promoting a follower or recovering from an older snapshot can:
  the new primary may assign versions that the lost one had already assigned.
  Read a document again before patching it with `if_version` after either.
- `upsert: true` starts a missing document from `{"id": ...}`;
  `upsert_doc` creates it as that body instead, without applying the ops.
- `delete_doc: true` deletes the document when the preconditions hold.

Each patch reports `updated`, `created`, `deleted`, `noop` (the result equals
the current document, so nothing is written), `skipped`, `not_found`,
`conflict`, `superseded` (a newer write of the id already replaced the
document) or `error`. `version` is the document's `_version_` after the patch:
the request's update version when it wrote, else the current document's (0
when there is none, and for `deleted`, `superseded` and `error`). A later
delete of the id can make a patch report `not_found` or `created` although
the delete still wins.

Some recipes:

```json
{"id":"p","when":[{"path":"stock","op":"eq","value":0,"missing":0}],
 "ops":[{"op":"increment","path":"stock","value":1}]}
```

increments only from a known value (the `IncrementFrom` of some APIs), and

```json
{"id":"p","when":[{"path":"src_version","op":"lt","value":42,"missing":0}],
 "ops":[{"op":"merge","value":{"price":10,"src_version":42}}]}
```

applies an external system's change only if it is newer than the one indexed.

Ordering: patches take the update version of their request, like every other
update, and apply once, in version order. A patch sees every earlier write of
its id, a later overwrite or delete wins over it, and several patches of one
id in one request apply in turn. A request with patches always commits
before it responds, because a patch's outcome is known only once the commit
that resolves it has applied every earlier update; batch many patches per
request rather than sending one at a time.

A request with patches cannot also index or delete the same id, and cannot
use `all_or_none`, `field_map`, `drop_unmapped`, or request
source includes/excludes. A document
whose source was narrowed by includes/excludes or renamed by a `field_map`,
that holds `bytes` values (possible over gRPC; JSON cannot carry them), or
that was indexed before the store was enabled, cannot be patched (its
patch is an `error`). An [append-only](schema.md) collection takes no patches. A patched document is indexed under the schema current
when it is patched, and date math such as `now` in its source is evaluated
again. So a document whose stored values no longer fit the schema (a field's
type changed since it was indexed, say) cannot be patched until it is
overwritten: each patch of it is an `error` naming the value, and the
document stays as it was. Patches are not accepted in an NDJSON stream; send them in a JSON
update. Like any update, if the commit that publishes the patched documents
fails, the request reports an error but those documents may still be
published by a later commit. Sending an overwrite again is harmless then, but
an `increment`, `multiply` or `append` sent again can apply twice. To retry
safely, give the patch an `if_version`, or a `when` condition that no longer
holds once it applied.

### Source-only fields

A field that is not indexed, has no column and keeps no stored copy lives
only in the document's source:

```json
{"fields":{"note":{"type":"string","index":"none","column":false}}}
```

It takes any JSON value (with `multi` set, any number of them) and is
returned when a request names it in `fields` (read from the source, so a
document without a stored source has none), but not by `*`. It cannot be
searched, sorted, faceted or used in an expression; those requests fail and
name the field. Use one for data that only rides along with a document:
notes, display payloads, values another system reads back.

A patch that changes only source-only fields does not reindex the document:
the engine writes its new source to a new file and points the document at it,
so the postings, columns and segment statistics stay as they were, no new
segment is written and no merge follows. Its `_version_` becomes the
request's update version, as for any patch, so `if_version` keeps working. A
patch that also changes an indexed field reindexes the document as above.
Some patches reindex although they change only source-only fields: the
document's segment is being merged at that moment, or the document's newest
version is itself a patch result not yet indexed. They give the same result,
at the cost of reindexing.

## Field mapping

`field_map` renames input keys at ingest, so an existing NDJSON dump can be
indexed without rewriting the file or changing the schema. Put the mapping on
the URL:

```bash
curl -X POST 'http://localhost:9400/collections/books/_update?field_map=bookId:id,headline:title_t&drop_unmapped=true&commit=true' \
  -H 'Content-Type: application/x-ndjson' \
  --data-binary @books.ndjson
```

Each `from:to` entry indexes input key `from` under schema field `to`. The
last `:` in an entry splits it, so input keys may contain colons; an empty
target (`internal_notes:`) drops that key. The parameter repeats
(`?field_map=a:b&field_map=c:d`) if one value gets long; input keys
containing commas need the body form below. `drop_unmapped=true` drops every
key not in the map, so only the mapped keys index. That includes `id`, so map
your id key explicitly (`id:id` if the input already uses that name).

Keys not in the map index under their own name by default. After mapping, a
name appearing more than once in a document keeps the last occurrence, the
same last-wins rule as a duplicated key. Mapping applies to top-level keys of
each document; it does not flatten nested objects.

The same two knobs are fields of the update request itself (and of a
streaming `_update_` control object, where they apply to that group's
documents):

```http
POST /collections/books/_update

{
  "docs": [{"bookId": "b1", "headline": "Dune"}],
  "field_map": {"bookId": "id", "headline": "title_t"},
  "drop_unmapped": true,
  "commit": {}
}
```

If a request or group sets either `field_map` or `drop_unmapped`, the URL
values for both are ignored for it; otherwise the URL values apply. The
mapping is per request and is not stored with the collection, so the same
dump can be mapped differently on each load.

Targets are logical field names, such as `author_name`, rather than variant
selectors or template names. External keys containing `__` can be renamed or
dropped before indexing. Each surviving key fans out once through its schema
[variants](schema.md#field-variants). Using the `authors` collection from
[Documents and values](documents.md#field-variants):

```http
POST /collections/authors/_update

{
  "docs": [
    {
      "bookId": "mapped",
      "external__author": "Octavia Butler",
      "discard__key": "ignored"
    }
  ],
  "field_map": {
    "bookId": "id",
    "external__author": "author_name",
    "discard__key": ""
  },
  "commit": {}
}
```

This supplies `author_name` once and populates both `author_name` and
`author_name__s`.

## Per-document failures

Unless `all_or_none` is set, valid documents are indexed even if others fail.
A failed document leaves any older version with the same ID intact:

```json
{
  "update_version": 9,
  "status": "partial",
  "errors": [
    {
      "id": "b2",
      "index": 1,
      "error": {
        "kind": "invalid_request",
        "code": "unknown_field",
        "message": "Field not found: nosuffix"
      }
    }
  ],
  "total_errors": 1
}
```

Each entry names the document by `id` and by `index` in the request and
carries the standard [error object](http-api.md#errors).
`total_errors` counts every failed document; it exceeds the length of
`errors` only when a transport retained a prefix of them.

A value rejected by any [variant](schema.md#field-variants) fails the entire
document.

The response status is:

- `ok`: every attempted change succeeded.
- `partial`: some documents succeeded and some failed.
- `error`: no document took effect, or a request-level failure occurred. Only
  request-level failures set the top-level `error` object.

With `all_or_none: true`, processing stops at the first bad document and rolls
back documents and deletes already applied by that request. Atomicity covers
one update request or one explicit NDJSON group; it never spans independent
requests.

Always inspect the response body. Per-document failures are a valid HTTP
exchange, so the HTTP status code does not express the update result.

## Atomic groups are bounded

Rollback requires retaining the whole atomic unit, so an atomic group cannot
be unbounded. An NDJSON group with
`all_or_none: true` is therefore accumulated as one bounded request and is
subject to `--indexing.max-request-body`. Ordinary streaming groups remain
unbounded.

The relevant server controls are:

- `--indexing.max-request-body` for buffered JSON bodies and atomic groups
  (default `32MB`).
- `--indexing.max-record` for one NDJSON record (defaults to the buffered-body
  limit).
- `--indexing.stream-batch-size` and `--indexing.stream-batch-docs` for
  internal non-atomic handoff granularity.
- `--indexing.max-inflight-batches` for the number of internal batches a
  connection can have decoding or indexing at once (`0` selects the worker
  count plus two; `1` indexes one batch at a time).

## Limits

- Delete-by-query is not implemented.
- Each admitted update message pins the schema in force at admission, and a
  schema change never rewrites or backfills existing documents; see
  [changes to a live collection](schema.md#changes-to-a-live-collection).
