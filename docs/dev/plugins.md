# Plugins

Luxir extends through compiled-in plugins. There is no dynamic loading, no shared
objects and no C ABI: a plugin is a CMake target that the engine executables link,
and it registers its components through a generated translation unit.

## Model

- `luxir_lib` never depends on plugins. Plugins depend on `luxir_lib` and use its
  headers directly.
- The `luxir` executable links the library `luxir_plugins`, which holds the
  generated `addConfiguredPlugins()` plus every non-test-only plugin library.
  `luxir_test` links `luxir_test_plugins`, which adds the test-only plugins.
- Each area owns its function-local static registry.
  `luxir::Registries::global()` binds references to them for registration.
  Each constructor seeds its built-ins. `luxir::initPlugins()` adds plugins and
  freezes the registries: later registration throws, and lookups read immutable
  tables without locking. Reads before the freeze are safe while nothing registers.
- One `Plugin` instance per process supplies metadata and registers types once.
  Mutable node-level work belongs in a separate `PluginNodeState` per node;
  registered makers get the current node from their context.
- Registering a name that already exists throws `std::invalid_argument` during
  startup, so a misconfigured binary fails loudly instead of overriding silently.

## Startup order

`initPlugins(addPlugins)` runs after configuration is applied and before any `LuxirNode` or
`Schema` exists (`luxir_main` and the test `main` both call it).
Passing `nullptr` means no plugins. Repeating the same adder, including `nullptr`,
is a no-op after success; calling with a different adder is an error. A failed
initialization is terminal: every later call rethrows the original exception,
even with a different adder. The registries may be partially populated or frozen;
nothing about their state may be relied on afterwards, and the process must exit.

1. Each area constructs its registry on first access and seeds its built-ins,
   so built-in names are taken before any plugin can claim them. Construction
   does not initialize or freeze plugins.
2. The `addPlugins` callback (executables pass `addConfiguredPlugins`, so the reference
   comes from the executable and the generated object is linked in) adds every
   configured plugin, in link-list order.
3. Each plugin's `registerComponents(Registries&)` runs. A throw aborts startup.
4. The list is logged at info level (`plugins: name version, ...`).
5. The registries are frozen.

## Writing a plugin

A plugin directory holds a `CMakeLists.txt` and sources:

```cmake
luxir_add_plugin(NAME my_plugin
                 SOURCES MyPlugin.cpp
                 [LIBRARIES some::target]
                 [INCLUDE_DIRS include]
                 [TEST_SOURCES MyPluginTest.cpp]   # gtest files compiled into luxir_test
                 [TEST_ONLY])                      # link into luxir_test only
```

```cpp
#include "luxir/plugin/Registries.h"

class MyPlugin : public luxir::Plugin {
public:
  luxir::PluginInfo info() const override { return {"my_plugin", "1.0", "what it does"}; }
  void registerComponents(luxir::Registries& r) override { /* register into r */ }
};

LUXIR_PLUGIN(my_plugin, MyPlugin)
```

The `NAME` must match `[a-z0-9_]+` and the first argument of `LUXIR_PLUGIN`. The
macro defines `luxir_plugin_create_<name>()` in the global namespace, which the
generated translation unit calls.

## Building with plugins

Point `LUXIR_PLUGIN_DIRS` at one or more plugin directories (semicolon separated):

```bash
cmake --preset gcc-debug -DLUXIR_PLUGIN_DIRS="/path/to/a;/path/to/b"
cmake --build --preset gcc-debug
```

Each directory is added with `add_subdirectory`, under `build/<preset>/plugins/<basename>`.
The configure step prints the configured plugin names, and the server logs them at
startup. The generated sources live in `build/<preset>/generated/`.

A listed directory that does not call `luxir_add_plugin` (for example a plugin that
skips itself when a dependency is missing) fails the configure. Every compiled-in
runtime plugin also embeds the string `luxir-plugin-compiled:<name>`, so
`grep -a` on a binary shows which plugins it contains.

A plugin's third-party dependencies come from optional features of `deps/vcpkg.json`
(for example `icu` for plugins that link ICU). Name them in `LUXIR_VCPKG_FEATURES`
(comma-separated) when running `deps/make_deps.sh`, which installs them for the normal
and ASan builds, or `tools/build-arm64`. Set the variable on every run: an install
without it removes those packages again, and the native installs are shared by all
checkouts. The container image does not install extra features.

`tools/build-arm64` configures from scratch each time, so it takes the plugin
directories from the `LUXIR_PLUGIN_DIRS` environment variable.

Plugin targets see the include directories `luxir_lib` keeps private (generated
protos, hash maps) and link TBB, so a plugin can build on engine internals such as
search ops, readers and `QueryPrep`.

## Node lifecycle

`Plugin::createNodeState(LuxirNode&)` runs at the end of each node's construction,
after its collections are open, in registration order. The default returns null
for a plugin with no node state. Otherwise return a `std::unique_ptr` to a
`PluginNodeState` subclass (defined in `luxir/server/PluginNodeState.h`): its
construction starts the work, and its `noexcept` destructor stops it. The node
owns these states, independently of every other node in the process. Factories
may run concurrently for different nodes; keep their mutable work in the states.

If creation throws, the node destroys completed states in reverse order and
rethrows. The throwing factory must use RAII to clean up its own partial work;
factories after it are not called. Node shutdown explicitly destroys the states
in reverse order first, before stopping the scrubber, follower and commit waits.

`node.pluginState<T>("my_plugin")` looks up the state by plugin name, using a
checked cast. It returns null if the plugin is absent, returned no state, or the
state has a different type. Registered makers must look up their node's state
per call rather than capturing one node's state in a process-wide registration.

Both SERVE and PULL nodes create states. `node.getMode()` returns
`LuxirNode::Mode::SERVE` or `PULL`, so a state can decide which resources to start.
The example plugin records its node's mode in its state.

### Writer preconditions

An update request may carry `writer_precondition` (`UpdateRequest`, gRPC and
HTTP alike, and an NDJSON stream's group header): a value opaque to the engine
that names what the caller expects of the collection's writer on this node,
such as the writer generation (epoch) a storage plugin that coordinates
writers between nodes assigned. Before the request is admitted (before its
collection is even resolved, and again once its writer is held),
`LuxirNode::checkWriterPrecondition` offers it to
each node state's `PluginNodeState::checkWriterPrecondition(id, precondition)`
in registration order. A state returns false for a value that is not its own,
true for one of its own that holds, and throws an `ApiError` (usually
`FAILED_PRECONDITION` with a code of its own) for one that does not: the
request is refused with that error and nothing of it (documents, deletes,
commit) is applied. A value that no state claims is refused too
(`FAILED_PRECONDITION writer_precondition_unchecked`): a precondition is never
ignored. Several plugins can check preconditions on one node, so prefix the
values a plugin claims with its name (`<plugin>:...`) and return false for
any other prefix. The update gate (`PluginNodeState::checkUpdate`, below) is checked first,
then the precondition.

The engine reserves two codes for these refusals, `kNotWriter` (`not_writer`)
and `kEpochStale` (`epoch_stale`) in `luxir/util/ApiError.h`, and answers
both with HTTP 409 (gRPC `FAILED_PRECONDITION`): `not_writer` when this node
is not the collection's writer, and `epoch_stale` when it is, under another
generation. What goes into the error's fields is up to the plugin; the
example plugin puts the generation this node holds in a field it names
`epoch`:

    {"error": {"kind": "failed_precondition", "code": "epoch_stale",
               "message": "...", "fields": {"epoch": "2"}}}

The point is a commit that must cover updates the caller sent earlier: when
the node restarted (or otherwise opened the collection again under a new
writer generation) after those updates, the new writer never saw them, and a
commit it makes would confirm writes that are in no commit. With the
generation in the commit request, the plugin refuses it instead. A plugin must
report a writer's new generation before that writer can be resolved, so that
the second check sees it; a writer the plugin lets go of after admission is
closed, so a request admitted to it fails rather than commits on a successor.
An NDJSON group is checked before each batch, a group that submits nothing
when it closes, and the `?commit=true` commit at the end of the stream against
every precondition its groups set for that collection. The check runs on
transport threads, so it must not wait on storage. The
example plugin checks `example:<generation>` against a counter in its node
state and refuses another generation with `epoch_stale`.

## Query types

`Registries::query` (`src/luxir/query/QueryRegistry.h`) adds query types next to the
built-in `Query` arms. On the wire a plugin query is the `plugin` arm,
`{name, params}` with `params` a map of typed JSON values. The JSON dialect also
reads a registered name as the arm key, so these are the same request:

```json
{"plugin": {"name": "doc_ids", "params": {"values": ["a", "b"]}}}
{"doc_ids": {"values": ["a", "b"]}}
```

An unregistered key stays an `unknown_key` JSON error; an unregistered `plugin`
name is a request error listing the registered types. Writes are canonical (the
`plugin` object), so `?explain=request` echoes that form.

```cpp
r.query.add("doc_ids", luxir::PluginQueryDef{
    [](luxir::PluginQueryContext& ctx) -> luxir::Query* {
      auto values = ctx.params.getStringList("values");
      const luxir::api::Val* within = ctx.params.get("within");
      ctx.params.rejectUnknown();
      // ... build an engine Query in ctx.parse.pool; nested queries go
      // through ctx.parseQuery(*within) ...
    },
    {{"values", luxir::PluginQueryArg::Kind::STRING_LIST},
     {"within", luxir::PluginQueryArg::Kind::QUERY}},
    "values"});
```

- The maker returns an engine `Query` allocated in `ctx.parse.pool` (queries are
  trivially destructible). It may return a built-in query (lower to `any_of`,
  boolean, ...) or a `PluginQueryBase` subclass (include
  `luxir/query/PluginQueryBase.h`), constructed with the maker's `ctx`.
  The base sets `QueryKind::PLUGIN`, which every planner shape question answers
  conservatively. It borrows the registry's stable name and final-overrides
  equality, hashing and filter keys to include both that name and the concrete
  C++ type. Filter keys use an interned, collision-free process-local type token;
  they are only used by the in-memory cache. Implement `equalsPayload`,
  `hashPayload` and `appendPayloadFilterKey`; the equality payload hook sees
  only the same concrete type and registered name. Keep payload members
  trivially destructible too. A PLUGIN-kind result without this base is rejected
  at the maker boundary for both structured and expression queries. A subclass
  that depends on documents across segments returns a reader-wide filter key
  scope (`READER_STABLE`) from `appendPayloadFilterKey`.
- `ctx.parse.fields.note(text)` adds a line to `?explain=resolved`, for
  example what the query resolved its parameters to.
- `ctx.parse` is the request's `ParseContext`: pool, schema, the searched reader
  (`ctx.parse.reader`, null outside a search), coercion context, warnings and field
  resolver, which is everything `QueryBuilder` needs.
- `ctx.node()` returns the request's node, including for expression and nested
  queries. It returns null for offline parsing without a node (`ParseContext::node`
  defaults to null); makers using node state must handle that case.
- `ctx.parseQuery(...)` lowers a nested `api::Query`, or a Query-shaped param (an
  object or an expression string), through the ordinary parser with the shared
  nesting budget.
- `ctx.params` (`ParamReader`) reads typed params and `rejectUnknown()` refuses the
  rest; every error names the type and the parameter. The neutral reader throws
  `ParamError`, derived from `std::invalid_argument`. Query and op maker boundaries
  translate `ParamError` to `RequestError` with the same message.
- The expression arguments make the type callable in the expression language,
  `doc_ids([a, b], within=cat_s:x)`. Each argument parses by its kind (`STRING`,
  `NUMBER`, `BOOL`, `STRING_LIST`, `QUERY`); a `QUERY` argument is a sub-expression
  and reaches the maker as Query JSON. The positional argument, when named, takes
  the one positional value. Without expression arguments the type is JSON only.
- Names are `[a-z0-9_]+` and may not be a built-in arm name.

## Search ops

`Registries::searchOps` (`src/luxir/search/SearchOpRegistry.h`) adds operations next
to `top_docs`, `fusion` and the facets. On the wire a plugin op is the `plugin` arm,
`{name, params, ops}`; the dialect reads `{"<name>": {...}}` with the object's
`ops` member as the nested ops and every other member as a param.

The maker receives a `PluginOpContext` while the request is parsed and returns a
`SearchOp` subclass allocated with `luxir::arenaCreate` in `ctx.req.arena`:

- `view` is the operation's scoped reader pin. Pass it to `SearchOp(req, view, name)`
  and to document emission; the request's primary reader can be in another space.
- `node()` returns the request's node by reference. Its `pluginState<T>(name)`
  accesses the same state that query makers and HTTP handlers see.
- `parseQuery(...)` lowers and validates a query against the op's `planning()`
  context. Keep the returned query and the `Query::PlanningContext&` on the op.
  The `PluginOpContext` and its `ParseContext` expire when the maker returns.
- `parseSource(name, val)` parses a TopDocs-shaped param as a source the op runs
  itself, as `FusionOp` runs its sources: set its `rankingSink` and `parent`,
  create its calculator under the op's own, dispatch it per segment and receive
  the merged collector. The returned source is logical. Inspect its execution
  state in the plugin op's `materialize()`, after the source's step has run.
- `addSubs(op)` parses the nested ops into `op.subOps`. They run over whatever
  domain the op hands their calculators (`acceptAll` with one `DomainHandle` per
  segment; an empty set, never null, for a segment with no documents), and may not
  declare their own `domain`.

A maker constructs the op from parsed, validated inputs. Override
`SearchOp::materialize()` to create execution contexts, weights, and filter
uses. The engine finishes logical parsing for the request before running
materialization in recorded order. The hook runs once, serially, before
`init()` and after the sources the maker parsed.
The debug phase check covers contexts built from the request's planning state.
A maker still violates the lifecycle by constructing a private standalone
`Query::Context` during parsing, which the debug check cannot detect.

`releaseSegmentState()` can be called if the op's `materialize()` never ran or
threw partway through. It must tolerate unset execution state.

For example, `query_count` stores the parsed query and planning context in its
maker and builds the unscored weight in its materialization hook.

```cpp
void materialize() override {
  auto* context = luxir::Query::Context::create(&req.arena, planning);
  weight = context->createRootWeight(query, 0);
  if (weight->needsPrepare()) throw luxir::RequestError("query_count requires a segment-local query");
}
```

The op's calculator follows the `SearchOp::Calculator` contract (see
`src/luxir/search/ops/SearchOp.h` and `FusionOp.h`). Results are a `Val` in the
response: `emitDocsResponse` (`EmitDocs.h`) writes a `DocList` with returned
fields, and its `extraColumns` add computed per-document values beside them
(`ExtraColumn{name, value(i, out, mr)}`). Extra columns are always returned; a
`fields` selection may name them. An explicit selector naming an extra selects
that extra even if a physical field has the same name, and takes the normal
explicit-selector precedence over matching wildcards. Other selectors are
resolved normally. A selection made only of extras does not project default
fields; an empty selection still does. If default or wildcard discovery finds
a field whose output name matches an extra, the request fails: use an explicit
field list to omit that physical field or select the extra by name. `_score_`
and `_version_` are reserved output names and cannot be extras. Duplicate extra
names are a plugin error (`std::logic_error`); field clashes are `RequestError`s.
All checks run during resolution, before any column or loader is created.
A plugin can also return a scalar or a `Map`. Nested op
results go in the `DocList`'s `ops` (route them in `getTargetForSub`). `format=docs`
accepts only `top_docs` and `fusion` ops.

## HTTP routes

`Registries::http` (`src/luxir/server/HttpRouteRegistry.h`) adds routes to the HTTP
server. A pattern lives under `/_plugins/<plugin>/...` (node level) or
`/collections/{collection}/<_endpoint>/...` (collection level); `{name}` segments
capture. Built-in routes always win, so collection patterns may not end in a
built-in endpoint name or use `_snapshot`. Patterns may not overlap: two patterns
with the same segment count must differ at some position where both are literals
(`add` throws otherwise). Plugin routes are not reachable under `/tenants/{t}/`;
they always act in the default tenant, which is what `HttpPluginRequest::tenant`
holds.

```cpp
r.http.add("POST", "/collections/{collection}/_sample",
           [](luxir::HttpPluginRequest& request, luxir::HttpPluginResponse& response) {
  response.searchCollection = *request.pathParam("collection");
  response.searchBody = R"({"ops":{"sample":{"sample_docs":)" + std::string(request.body) + "}}}";
});
```

- `add`'s trailing arguments are `mutating`, `admin` and `executor`, in that
  order. The `executor`, a `HttpRouteExecutor`, says where the handler runs:
  - `ARENA` (the default): a worker of the node's search arena, for work that
    computes, as a search does. It shares the workers with searches, update
    submission and (through the worker pool) indexing and commits, so it can
    queue behind them, and while it blocks it holds a worker they need.
  - `CONTROL`: a plugin control thread (`--server.plugin-control-threads`,
    default 4). For a handler that waits on storage, a writer's close or a
    lock: the wait takes no worker from searches or indexing, and no thread
    from the engine's own control executor, so collection administration and
    replication timers never queue behind a blocked plugin route. Plugin
    control routes can queue behind each other.
  - `IO`: the connection's I/O thread, without a hop. For a cheap handler that
    only reads in-memory state (a status) and must answer while every worker is
    busy, for instance while commits wait on slow storage. It must not block:
    while it runs, the other connections on that thread wait.
- The handler reaches the engine through `request.node`, which also supplies
  `pluginState<T>(name)`. It answers with
  `status`, `contentType` and `body`, or sets
  `searchBody` to have the server run that body as a search with default URL
  options and answer as `_search` would (streaming, errors). The request's URL
  parameters are not applied to that search; they reach the handler as
  `queryParams`, so a route that wants `count_limit` or the like folds it into
  the body itself.
- `admin = false` (the default) serves the route on the data listener (HTTP
  9400), `admin = true` on the admin listener (HTTP 9402); the other listener
  answers it with 404 `wrong_listener`. With `--server.admin.combined` one
  listener serves both.
- A thrown `ApiError` answers with its classification; anything else thrown is
  500 with a log reference in place of its text (`internal error (ref ...)`).
  An `ApiError` marked `redact` keeps its kind and code but not its text.
- A path with routes but not for the request's method answers 405 with `Allow`.
  Routes added with `mutating = true` are refused on a read-only node.

## Writing documents

Code in process - a plugin route, a node state's background job - writes to a
collection with `luxir::submitUpdate` (`luxir/server/UpdateSubmission.h`). It takes
the path a client `/update` takes: node-wide `UpdateAdmission`, the read-only and
unavailable-collection checks, tenant and collection resolution (auto-creating as
configured), and the collection's writer, whose handling counts the batch in the
node and collection metrics. Do not subclass `ProtoUpdateMessage` and call
`IndexWriter::submitUpdate` yourself: that skips all of the above.

```cpp
auto submission = std::make_unique<luxir::UpdateSubmission>();
submission->parseJson(R"({"collection":"books","delete_ids":["b1"],"commit":{}})");
// or build submission->request field by field, its strings and arrays in
// submission->arena, and set submission->bytes to an estimate of its size
luxir::submitUpdate(node, std::move(submission), [jobs](std::shared_ptr<luxir::UpdateResult> result) {
  jobs->finished(result->response);  // status OK / PARTIAL / ERROR, errors, ids, commit
});
```

- The submission owns the request until completion: `arena` backs what the request
  views, `borrowed` keeps anything else alive, `tenant` names its tenant (empty is
  the default). `parseJson` decodes an `/update` body into the arena and charges
  its size to admission.
- `done` runs exactly once for every outcome, with the `UpdateResponse` a client
  would get. A refusal before indexing (over the admission limit with `REFUSE`, a
  read-only node, a missing or unavailable collection, the node shutting down with
  code `node_closing`) has status `ERROR` and `error` set; a closed writer, document
  errors and success come from the writer. A commit with `wait_for_replicas`
  completes after that wait.
- `UpdateAdmissionPolicy::WAIT` (the default) parks an update over the admission
  limit without holding a thread and submits it once a slot frees; use it for
  background work. `REFUSE` completes at once with `too_many_updates`; use it where
  the caller waits, such as an HTTP route handler.
- `done` runs on whichever thread finished the update (often an indexing worker,
  or the node's destructor at shutdown): keep it short, hand longer work to a task
  arena, and capture shared ownership rather than the plugin's node state, which may
  be gone by then.
- Separate submissions are not ordered against each other (a parked one may reach
  the writer after a later one), and interleave with client updates. When order
  matters, submit the next one from the previous one's `done`.

## The example plugin

`test/plugins/example` is a test-only plugin (always configured, linked into
`luxir_test` only). It registers `doc_ids` (lowering to built-ins), `field_value`
(two concrete PLUGIN query classes), an alias to test registered-name identity,
and `unscoped_value` to test rejection of a PLUGIN query without the base.
It also registers a `sample_docs` search op
(rank columns named by `rank_names`, defaulting to `_rank`, and nested ops over
its documents), and a `query_count` leaf op that counts a segment-local query
within its input domain. The plugin has three HTTP routes (one, `_example_index`,
writes an `/update` body through `submitUpdate`) and a per-node state
with query, op and route counters. The makers and handlers reach that state
through their contexts.
Its `example_bounds_overlap` merge policy is covered by `MergePolicyPluginTest`,
its `example_field_list` segment overlay kinds by `SegmentOverlayPluginTest`, and its
`abs_diff` and `label_len` value functions by `PluginValueFunctionTest`.
`PluginExtensionTest` and `PluginQueryTest` exercise the plugin end to end,
including independent live nodes; `PluginTest` covers registry validation and
state creation/destruction order.

## Merge policies

`Registries::mergePolicies` (`src/luxir/index/MergePolicyRegistry.h`) maps names to
merge policy makers. `log` (`LogMergePolicy`) is built in and is the default.
A schema request that supplies `merge_policy` builds it once with the built-in
default merge factor. An unknown name or a param the maker refuses is an
`invalid_schema` error. A `mode=set` update that omits `merge_policy` keeps it
without re-checking it. Stored schemas with invalid policies load with a warning
and use the default policy. Each writer caches its policy instance by the
schema's policy spec, whether the schema has a vector field (which sets the
default limits) and the node merge factor.

The maker receives a `MergePolicyContext` with `params` (a `ParamReader`),
`nodeMergeFactor` (the node's `--indexing.merge-factor` at runtime) and
`limits`, the collection's resolved `MergeLimits` (merged-segment byte and doc
caps, `deletesPctAllowed`, `idleMergeAfterMs`). It returns a `std::unique_ptr<MergePolicy>`. The
registry rejects any unread params.

A policy (`src/luxir/index/MergePolicy.h`) implements one call:

```cpp
std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const;
```

The first call receives the collection's live segments in segId order. Each
segment has `maxDoc`, `liveDocs`, `rows` (the largest physical row space: `maxDoc`,
or more for nested child rows), `bytes` (data files without the live docs file;
`liveBytes()` and `liveRows()`
prorate by live docs), the update version range (`minVersion`/`maxVersion`, which follows
ingest order), `firstCommitTime`, `terminal` (over half of a cap, see
`MergeLimits::terminal`) and a `summary`. `summary->field(name)` reads a
root-level physical field's `FieldRecordHeader` from the catalog. It returns
`nullopt` for an unavailable field, including fields of nested child rows.
The header has the persisted type, flags, counts and typed bounds. Its counts
and bounds include deleted documents. The bounds are conservative for live
documents and are `std::monostate` when the field has no values to bound or its
type keeps no bounds. Copy the `PackedTerm` name and dictionary endpoint bytes
if you need them after the policy call. The first lookup can open the segment
core, which the writer caches.

Each `MergeSpec` lists segment ids to merge into one, most urgent first. The
optional `level(segment)` is reported as the segment's `merge_level` in stats.

The optional `findIdleMerges(segments)` (empty by default) has the same
contract. The writer asks it when `findMerges` has nothing to run and no
segment has been flushed for `MergeLimits::idleMergeAfterMs` (the schema's
`idle_merge_after_ms`, 0 = never), and admits at most one of its merges per
such quiet period. `log` packs its non-terminal segments, in segId order,
into specs that fit the caps, leaving out a segment that holds over half of
its spec's live rows. An idle policy should stop proposing a set once
it is merged, or quiet collections keep rewriting the same data.

The writer asks after a flush, a merge, force-merge resume, or a change to the
published policy selection or node merge factor. It asks again when a scheduled
merge starts. It runs one merge at a time, trying specs in policy order. It
trims unknown, empty, merging and duplicate sources and skips sets left with
fewer than two segments. Admission compares the persisted type, type
parameters, and layout of live field values. When sources disagree, or limits
leave fewer than two sources, the writer tries later starting points in spec
order. Each attempt takes compatible sources from that point onward, applies
hard segment and working-set limits, and stops at the first compatible source
that would exceed the collection's `MergeLimits` (so give specs in segId
order). The first runnable set wins. An execution failure stalls its admitted
set until a member leaves the live set or its deletes change. If every
returned spec is unusable and a stalled set blocked one, the writer removes
the first blocking set's members from the policy view and, if at least two
segments remain, asks again in segId order. Each replan can exclude another
blocked set. Later specs from each call get their turn before the view
changes. When no policy merge can run, the writer may reclaim deletes from
terminal segments past `deletesPctAllowed`, whatever the policy.

Calls hold the writer's index lock, so keep them to in-memory work beyond the
summary reads. A policy that throws is logged and treated as choosing nothing.
Names are `[a-z0-9_]+`. The registry rejects duplicates and built-in names.
To extend the built-in, build it inside your maker with
`MergePolicyRegistry::global().make("log", params, ...)` or construct
`LogMergePolicy` and delegate to it.

The example plugin registers `example_bounds_overlap`. The `field` param names
a root-level numeric or indexed string field. The policy groups segments whose
bounds overlap and merges groups of at least `min_segments`. It compares
numeric bounds in encoded order and string dictionary endpoints bytewise,
including rounded, exclusive and unbounded endpoints.

```cpp
r.mergePolicies.add("example_bounds_overlap", [](const luxir::MergePolicyContext& ctx) {
  std::string field(ctx.params.requireString("field"));
  int64_t minSegments = ctx.params.getInt("min_segments", 2);
  if (minSegments < 2) ctx.params.fail("min_segments", "must be at least 2");
  return std::make_unique<BoundsOverlapPolicy>(std::move(field), minSegments);
});
```

`MergePolicyPluginTest` selects it per collection, checks which segments it merges,
switches the collection to `log` and checks the error for an unknown name.

## Segment overlays

`Registries::segmentOverlays` (`src/luxir/index/SegmentOverlayRegistry.h`) maps kind
names to per-segment overlays: extra immutable files a plugin writes for a segment,
which the manifest then tracks with the segment (replication, snapshots, retirement).
A collection selects them in its schema (`SchemaDef.segment_overlays`, see the
schema guide):

    "segment_overlays": [{"name": "ids", "kind": "my_kind", "fields": ["trace_id"],
                          "params": {...}, "min_docs": 10000}]

`fields` are physical field names or globs with one `*`, resolved against each
segment; a segment with none of them gets no overlay. The schema request builds the
kind once, so an unknown kind or a param the maker refuses is an `invalid_schema`
error. A stored schema whose kind the binary lacks loads with a warning, like an
unknown merge policy.

Each kind is also a row of the overlay kind table (`src/luxir/reader/OverlayKinds.h`),
appended when the plugin registers it, after the built-in rows (`vector_faiss` and
the test kinds). Readers open a manifest entry through its kind's row and skip
entries no row names. A kind (`SegmentOverlayKindInfo`) has:

- `maker`: reads `SegmentOverlayContext::params` and returns a `SegmentOverlayKind`.
  Its `build(const SegmentOverlayBuild&)` writes the overlay's files, each named by
  `request.fileName(fnum)` and created in `request.dir`, and returns their
  descriptors and a small `meta` blob. `meta` goes in the manifest and is available
  when the overlay opens, with no I/O. Returning `nullopt` means the segment needs
  no overlay. A read scope is bound around `build()`, so it reads the segment
  through `request.segment` like any reader.
- `open`: returns the `AuxReader` from the overlay's files, which the snapshot
  already opened (in manifest order). It runs on first use, with a `ReadRound` over
  a staging scope: `require` the parts it reads (`ReadPart::wholeFile(*file,
  PartKind::OVERLAY).whole()`, or slices), `submit()`, `wait()`, then `view` them
  after checking `ok(slot)` (rethrow `error(slot)`). The staging pins are released
  when the open returns, so a reader copies what it keeps, or pins it in its own
  `ResourceReadScope(ReadRole::PERSISTENT)` as `TestOverlayAuxReader` does. Throw
  `SegmentCorruptError` for invalid bytes; it is rethrown naming the segment and
  overlay. Returning null counts as invalid bytes. Let everything else propagate: a
  failed read is not corruption, and the next use opens the overlay again.
- `policy`: an `OverlayPolicy`. `ADVISORY` (the default) overlays with invalid
  bytes read as absent for the life of the snapshot instead of taking the segment
  out of service; `REQUIRED` ones fail every use.
- `termMembership`: the opened reader implements `TermMembership`
  (`src/luxir/reader/TermMembership.h`) and can prove a term absent from its segment's
  dictionary. The kind must be `ADVISORY`; `add()` rejects anything else.

### Term membership

A term membership overlay joins the catalog's term bounds in pruning. Term, phrase,
terms-in-set, combined-field, dis-max and Boolean queries get it through their existing
composition: a segment proven to lack a term is pruned, contributes no statistics (BM25
scoring is unchanged) and is never opened for it, and a phrase with a term absent from every
segment stops before the statistics lookups of its other terms. `provesAbsent(field, term)`
takes the physical field and the term in dictionary form, may read only the overlay's own
bytes, and answers true only when certain: it must cover every dictionary term of the
field, deleted documents included. Fields of nested paths are not asked about: overlays are
built from the root documents' fields. A wrong "absent" silently loses hits, so an uncovered
field, a failed read or a checksum mismatch must answer false. An overlay that fails to open,
or whose bytes are invalid, proves nothing and the segment is searched as without it.

Probes are synchronous: `provesAbsent` runs on the thread planning the query and reads the
overlay's own bytes there, outside the request's staged read rounds. Where a store stages a
field's term reads, the probe runs before a segment's lookup is declared, so a proven-absent
segment declares no dictionary, block or postings reads; the overlay's bytes themselves are
not prefetched with a round. Keep what a probe reads small, or held after its first read.

Opening the overlay is part of its first probe: it runs the kind's `open` on the requesting
thread, a synchronous read of whatever `open` reads (keep it to a small header). An open that
fails is remembered for the request, so a failing overlay costs an attempt in pruning and one in the
term facts, not one per term; the next request opens it again. Running out of
memory is not remembered. In a request, pruning and the term facts each remember their answers
per term and segment.

The kind's `version()` and `canonicalParams()` (both optional) go into the
definition hash with the kind name and the sorted fields; `canonicalParams()`
defaults to the authored params with their keys sorted. Return the params with
defaults filled in from `canonicalParams()` if spelling a default out should not
rebuild, and bump `version()` when `build()` writes something an older reader
cannot use. The hash is stored with each built overlay
(`AuxIndexInfo.definition_hash`).

Overlays are built at merge time only: when a merge has written its output and
before the output is published, the writer builds every overlay of the current
schema for it. A build that throws is logged and the output goes without that
overlay; nothing remembers the failure, so the next merge of that segment tries
again. A read of the private output that expires fails the merge as a retryable
read failure, as for vector overlays; overlay files of a merge that fails or is
retried are abandoned with the rest of its output. Flushed segments and segments
written before an overlay was defined get it only when a merge rewrites them:
the commit never builds overlays over existing segments, which would read them
on the commit thread. Building those belongs with a background build lane off
the commit thread, charged to the indexing budget, which this does not add.

At each commit the writer drops the plugin overlays whose definition the schema
no longer names, or names with another hash. The manifest diff after publication
retires their files; files of an overlay that was never published are retired
directly. Overlays of a definition whose kind the binary lacks are kept. Read a
built overlay with `Segment::getAuxReader("<kind>.<name>")`. Register kinds during
startup only: `add()` throws once the registry is frozen, and a name a built-in or
another plugin's kind has is a duplicate. So is the name space of a built-in
kind's overlay names (`vec` for `vec.<field>`, the row's `nameSpace`), since
`<kind>.<name>` would equal one of them. Only the global registry's kinds become
rows of the kind table.

The example plugin registers `example_field_list`, which writes a file listing
the fields it covers, and `example_field_list_required`, the same under the
required policy. `SegmentOverlayPluginTest` covers registration, the canonical
hash, the merge-time build and its retry, schema errors and the stored-schema
warning, dropping stale definitions and the open failures under each policy.

## Field types

`Registries::fieldTypes` (`src/luxir/schema/FieldTypeRegistry.h`) maps type names to
plugin field types. A field type splits each value a document gives a field into
outputs: representations of the field, each named `<field>__<label>` and compiled
from an ordinary built-in `FieldDef`, the way a field's variants are. The engine
indexes, merges, queries and retrieves an output like any variant; only the split
is the plugin's. A schema names the type on the field:

    "fields": {"pos": {"type": "my_pair", "params": {"scale": 10}},
               "name": {"type": "string", "plugin_type": {"name": "my_len"},
                        "defaults": {"sort": "len"}}}

`{"type": "<name>", "params": {...}}` is JSON sugar for `"plugin_type": {"name":
..., "params": ...}`: a type name the `FieldClass` enum does not hold is read as a
plugin type, so a built-in name (`sparse_vector`, `flattened`, ...) can never
reach a plugin, and a plugin cannot register one. Writes produce the canonical
`plugin_type` form.

There are two kinds of fields:

- A *plugin-typed* field (`plugin_type` without `type`) has no physical structure
  of its own. It takes only `parent`, `multi`, `ignore_malformed` and `defaults`;
  its outputs are all it has, and the type's `bindings` say which output a bare
  name means per operation class (search, value, sort, exists, primary). Its
  values reach the type whole, objects included. Retrieving it by name returns
  what the type's `project()` builds from the outputs in `projects`; it is not in
  the default (no `fields`) retrieval list.
- A *built-in field with a plugin type* (`type` and `plugin_type`) keeps its own
  value, settings and variants. The type adds outputs beside them; its bindings
  are ignored, and the field's `defaults` may name its public or explicit outputs.

### Writing a field type

A maker reads `FieldTypeContext::params` (a `ParamReader`; unread params are
refused) and returns a `PluginFieldType` that declares, in its constructor:

- `outputs`: `PluginOutput{label, def, access, retrievable}`. `def` is the
  output's `FieldDef` as JSON, any built-in leaf type with its physical settings;
  `parent`, `stored*`, `variants`, `defaults`, `plugin_type`, `ignore_malformed`
  and the types `id`, `nested`, `flattened` and `sparse_vector` are refused, as is
  an output with neither an index nor a column. Labels share the field's variant
  label space, so a collision with an authored variant is a schema error.
- `access`: `PUBLIC` outputs are reachable by name, patterns and catalogs;
  `EXPLICIT` ones by exact name only; `PRIVATE` ones (the default) are not
  user-addressable at all: a request naming one gets the unknown-variant error,
  and user `defaults` cannot bind one. A type's own bindings can. Code of the
  plugin (its queries, search ops, decorators) reaches every output through
  `Schema::resolveOutput(handle, label)`.
- `bindings`, `projects`: see above. `project()` reads integer outputs with a
  column and column-only string outputs.

`index(const api::Val&, OutputSink&)` splits one value. The sink takes values per
output slot (`slot(label)`): `add()` for any value the output's type accepts,
`point()` for geo points, and `tokens()` for pre-analyzed terms with positions of a
text output with positions, which bypass its analyzer. Nothing reaches the index
until `index()` returns, so a rejected value leaves no partial outputs. Throw
`std::invalid_argument` (or `DocumentError`) for a value the type cannot read: the
document is rejected with `invalid_value`, or with `ignore_malformed` the field's
outputs are skipped. Any other exception is a fault of the type, rejects the
document with `field_type_error`, and is not hidden by `ignore_malformed`.

Plugin code gets its own class back from a resolved handle with
`pluginType<MyType>(handle)` (a `dynamic_cast` once per weight or op, never per
document).

### Identity and compatibility

A definition's identity is the type name, `canonicalParams()` (default: the
authored params with sorted keys) and `version()` (default 1). It is part of
each output's signature, and the schema persists, per plugin field, the identities
whose data its segments may hold (`SchemaInfo.plugin_fields`). When a definition
changes (new params, a new binary with a bumped version), the type's
`readsDataOf(stored)` hook decides whether the new definition reads what the old
one wrote:

- yes: the outputs keep their introduction generation and both identities are
  remembered, since merges combine values written under each without calling the
  type;
- no: a schema request is refused while published segments hold the field's
  outputs ("reindex into a new field"), and a reopen leaves the field unavailable
  with a warning, as a missing type does.

### Missing types

A schema request naming an unknown type, or params the maker refuses, fails with
`invalid_schema`. A stored schema whose type the binary lacks (or refuses the
data it holds) loads with a warning: the field has no outputs, its bare name
supports nothing, and a document giving it a value is rejected with
`unavailable_field_type`. Its stored identities and outputs' introductions stay,
so restoring the type brings the field back.

### Cost for schemas without plugin types

The field's `LogicalField::plugin` pointer is null and nothing else changes:
resolution reads the binding it always read (`LogicalField::binding(op)`), the
visibility checks run only after a variant lookup found a flagged output, and
only an input handler of a field with a plugin type gets the split branch. The
catalogs test a flag bit already loaded.

### Contract points open for review

These follow from the field variant design but were not settled upstream:

- Outputs are variants with schema-role flags (`PLUGIN_OUTPUT`, access, not
  retrievable) rather than a separate output table.
- `OpClass::SORT` with `defaults.sort` resolves sort expressions; without it a
  sort uses the value binding, as before.
- A missing type on load warns and leaves the field unavailable instead of
  failing the collection.
- Earlier identities are never dropped, even once no segment holds their data.
- Retrieval of a plugin-typed field is by explicit name only.

The example plugin registers `example_pair` (a plugin-typed object field with a
public, an explicit and two private outputs, one of them tokens) and
`example_length` (an explicit `len` output for a string field).
`FieldTypePluginTest` covers registration, JSON names, schema errors, indexing,
search, sort and retrieval through bindings and outputs, private outputs,
malformed values, missing types and the identity checks on reload and change.

## Value functions and sort keys

`Registries::valueFunctions` (`src/luxir/value/PluginValueFunction.h`) adds named
functions to the value expression language. A call is a value like a built-in one:
it sorts (`"sort": "abs_diff(x_i, 17)"`, or `{"expr": "abs_diff(x_i, $c)", "vars":
{"c": 17}}`), returns as a `fields` expression, feeds an aggregate's per-document
input and reports its key through `_sort_`. There is no plugin sort type: a sort on
a fixed per-document key is a field sort (or a field output with a sort binding),
and a key that depends on the request (a distance from an origin) is a value
function call. `missing`, `mode` and the direction stay the sort's options.

Lookups try the built-in functions first; a plugin name must be lowercase
`[a-z0-9_]`, not start with a digit, and not name a built-in function, an
aggregate or a reserved word (`col`, `let`, `ln`, `score`, `_score`, `_score_`,
`_docid_`). Registration closes when the registries freeze.

- `PluginValueFunction::make(ValueCallContext&)` runs once per call when the request
  parses. The context checks the arity (`arity`) and reads arguments: `field(i)`
  resolves a field name through the request's field resolver, as a bare name in the
  same expression resolves (the field's sort variant in a sort, its value variant
  elsewhere; relative names within the current nested view, descendant fields
  refused), and returns the resolved field; `number(i)`, `integer(i)` and
  `string(i)` read a literal, a quoted string (`'a'` or `"a"`) or a `$variable`.
  Strings are arguments of plugin calls only. `fail(msg)` makes a request error at
  the call; `note(text)` adds to the request's explain notes. `mode` is `SINGLE`,
  `MIN` or `MAX`: a call wrapped in `min(...)` or `max(...)`, or the whole
  expression of a sort with mode `min` or `max` (the bare call, not parenthesized),
  picks the nearest or farthest value of a multi-valued field. A sort with mode
  `sum`, `avg` or `median` on a call is a request error. Allocate the call with
  `ctx.create<T>(...)`: it lives in the request's arena.
- `PluginValueCall::resolve()` gives the value type (`INT64` or `DOUBLE`);
  `bind(segment, pool)` returns the per-segment `PluginValueBinding`, allocated in
  `pool` (so trivially destructible: no owning members). `evalPoint(doc)` reads one
  doc and must accept docs in any order (a seeded sort visits windows first and
  then sweeps from the start); `evalBatch` defaults to a loop; `bounds()` may
  bound the segment's values for the expression's range analysis.
- `createPruner(reader, {descending, mode})` is optional. A `SortKeyPruner` makes
  the sort skip docs when the call is the whole primary sort expression, with
  `missing: "_last"` (the default) and no literal. `setSegment` precedes each
  segment. `competitiveDocs(bottom, from, sourceDocs)` answers with the next run
  of docs at or after `from` that may beat or tie `bottom` (the heap's worst key), under
  the contract of `FieldComparator::competitiveBlocks`: `nullopt` means no answer
  for this segment (the collector stops asking until the next segment), a run
  starting at `PostingsReader::END` ends the segment, and the run's `end` is
  where to ask again. Answers are clamped (`begin >= from`, `end > begin`), so
  a wrong run cannot repeat or stall docs. `seedWindows` (with
  `offersSeedWindows()`) may offer, before the sweep, doc windows holding the
  best keys; the collector runs them, asks for more rounds (at most 4) while the
  heap is short, then sweeps the segment, skipping the docs it already visited.
  The windows are clamped, sorted, merged and stripped of visited docs. Seeding
  changes only the visit order, never the results.

The example plugin registers `abs_diff(field, center)`, the distance of an INT
field from an integer, whose pruner reads the field's points index, and
`label_len(field, "text")` for string arguments. `PluginValueFunctionTest` checks
both directions against brute force, the modes, request errors, missing options,
pruned and seeded results against the unpruned ones (including misbehaving
answers), `_sort_` and facet use.

## Analysis components

`Registries::analysis` (`src/luxir/analysis/AnalysisRegistry.h`) maps names to makers
for four kinds of component. A maker receives the authored `api::AnalyzerComponent` (its
`name` and typed `params`), validates the params, and returns an immutable factory that
creates one stage per chain. Makers throw `std::invalid_argument` with a message that
teaches (what was wrong, what is valid); the registry adds "unknown filter 'x'; valid
filters: ..." for unknown names.

| Registration | Maker returns | Stage |
|---|---|---|
| `addTokenizer(name, maker)` | `TokenizerFactory` | splits the value into tokens |
| `addFilter(name, maker)` | `TokenFilterFactory` | wraps the previous stage (`TokenFilter`); `prepare` may analyze params through the preceding stages |
| `addCharFilter(name, maker)` | `CharFilterFactory` | rewrites the value before tokenization (`CharFilter`) |
| `addAnalyzer(name, def)` | (a complete `api::AnalyzerDef`) | a named analyzer |

Rules:

- Names are `[a-z0-9_]+`, unique per kind. A duplicate, or any add after the freeze,
  throws. Built-ins cannot be replaced.
- Put expensive shared state (a word set, a dictionary) in the factory, which is shared by
  every field using the definition; stages are per chain and not thread-safe.
- Follow the token borrow contract in `Analyzer.h`: a filter never writes the bytes it was
  given, it copies into its own buffer and repoints `token.text`. Set `normalizing = true`
  and override `normalizeTerm` only if the transformation is safe to apply to a multiterm
  (prefix, fuzzy) literal; stemmers are not. Set `stateful = true` if the stage buffers
  across tokens and needs `reset()` per value.
- A char filter (`src/luxir/analysis/CharFilter.h`) overrides `filter()`, reading `input`
  and calling `replace(start, end, text)` for each rewrite in increasing input order;
  unchanged input is borrowed and the base class records the edits, so
  `TokenChain::sourceOffset` maps token offsets back to the original text. A
  `normalizing` char filter also runs on multiterm literals.
- Set `tokenLocal = true` on a tokenizer or token filter factory only if the stage
  emits at most one token per position, with nonempty, ordered, disjoint spans on
  character boundaries. A filter may drop a token or rewrite its text, and
  preserves the span of every token it keeps. Analyzing a value from its start,
  or from the start of any token it yields, up to the start of any later token or
  the end of the value, must give the same tokens as analyzing all of it. Only a
  slice that starts at a token may change that token's position increment. Every
  stage must opt in, including stateless filters. Char filters require
  whole-value analysis.
- `addAnalyzer` deep-copies the definition into registry-owned storage, so the
  `AnalyzerDef` and its arena views may die right after the call. A definition may not
  itself be a named analyzer. Its components are checked when the registries freeze, so
  they may be registered after the analyzer; one that does not resolve fails startup.
  `Analyzer::compile` stores the expanded definition, never the name, in the canonical
  JSON that field signatures and the resolved view use. The stored schema keeps the name and expands it
  again at every load, so changing a registered analyzer takes effect for a collection
  when it next loads, for queries and new documents alike.
- The fused `unicode_word` + `nfkc_cf` fast path applies only to exactly those built-in
  components; plugin stages always run as written.
- `Token` carries more than its text, offsets and `positionIncrement`. The whole chain shares
  one `Token`, so a filter that rewrites or drops tokens in place forwards every attribute;
  one that buffers tokens past the current pull saves and restores what it needs. See
  [Token attributes](#token-attributes).
- A collection whose persisted schema names a component this binary does not have fails to
  load with the "unknown ..." message; the node keeps serving its other collections.

The example plugin registers an `example_reverse` filter (reverses token bytes, `normalizing`), a
`strip_x` char filter (removes every `x` through `replace`) and the analyzer `example` =
`whitespace` + char filter `strip_x` + filters `lowercase`, `example_reverse`:

```cpp
void registerComponents(luxir::Registries& r) override {
  r.analysis.addFilter("example_reverse", [](const luxir::api::AnalyzerComponent& def) {
    struct Factory : luxir::TokenFilterFactory {
      std::unique_ptr<luxir::TokenStream> create(std::unique_ptr<luxir::TokenStream> source) const override {
        return std::make_unique<ReverseFilter>(std::move(source));
      }
    };
    auto factory = std::make_unique<Factory>();
    factory->name = "example_reverse";
    factory->normalizing = true;
    return std::unique_ptr<luxir::TokenFilterFactory>(std::move(factory));
  });
  // addCharFilter("strip_x", ...) is the same shape with a CharFilterFactory.

  luxir::api::AnalyzerComponent whitespace, stripX, lowercase, reverse;
  whitespace.name = "whitespace";
  // ... set the other names ...
  luxir::api::AnalyzerDef example;
  example.tokenizer = whitespace;
  const luxir::api::AnalyzerComponent charFilters[] = {stripX};
  const luxir::api::AnalyzerComponent filters[] = {lowercase, reverse};
  example.char_filters = charFilters;
  example.filters = filters;
  r.analysis.addAnalyzer("example", example);
}
```

A schema then uses the plugin by name (`"analyzer": "example"`) or composes its components
(`"analyzer": {"tokenizer": "whitespace", "filters": ["example_reverse"]}`).
Text is fed to a chain with `TokenChain::setValue`, never `head.setValue`, so char filters
always run.

### Filters that derive terms

A filter that indexes word prefixes or word pairs can say so on its factory.
A text variant that ends in the filter then answers prefix or phrase queries
on the field it belongs to (see [Variants that speed up prefixes and
phrases](../guide/schema.md#variants-that-speed-up-prefixes-and-phrases)):

```cpp
factory->derived.kind = luxir::DerivedTerms::Kind::PREFIXES;
factory->derived.minGram = 2;   // in code points
factory->derived.maxGram = 3;
```

For `PAIRS`, set `separator` and, if the filter writes a placeholder for a
position without a word, `filler`. `DerivedTerms` in `Analyzer.h` states what
each kind promises. The declaration must hold for every input under the given
params, because queries rely on it without checking: a filter that also emits
the single words must not declare `PAIRS`.

It must also hold for data an earlier version of the plugin indexed. Segments
do not record what a filter declared, so changing a default gram length, the
separator, the filler or the emitted terms makes queries on the field silently
miss documents in older segments. Make such a change under a new filter name,
or reindex.

Pairs replace a phrase only when no stage of the field's analyzer puts two
tokens at one position, which `tokenLocal = true` promises (see above).

### Token attributes

Besides `text`, `positionIncrement` and the offsets, a `Token` carries `positionLength` and
the class and script of its input word:

| Attribute | Default | Meaning |
|---|---|---|
| `positionLength` | 1 | Positions the token spans: its arc length in the token graph (Lucene's `PositionLengthAttribute`), 2 for a synonym covering two source words. `uint16_t`, reset by `Token::clear()` when a tokenizer starts a token. |
| `wordClass()` | | `WordClass`: `ALPHA` (letters, ideographs included), `NUMERIC` (digits), `ALNUM` (both), `OTHER` (neither, such as emoji). |
| `script()` | | `Script` of the first letter that has one: `LATIN`, `HAN`, `HIRAGANA`, `KATAKANA`, `HANGUL`, `THAI`, `ARABIC`, `CYRILLIC`, `GREEK`, `OTHER`; `COMMON` when there is no letter (digits) or no letter belongs to a script. |

Letters are the code points of general category L*, numbers those of N* (so U+2163 ROMAN
NUMERAL FOUR is numeric); marks, symbols and punctuation inside a word are neither.
`scriptOf(char32_t)` is the per-code-point script lookup.

`wordClass()` and `script()` describe the token's input word: the tokenizer input bytes in
`[startOffset, endOffset)`, which `Token::inputText()` returns (after char filters, before any
token filter). A filter that rewrites `text` does not change them: U+2163 folded to `iv` by
`nfkc_cf` is still `NUMERIC`. A filter that wants the class of some other bytes, such as the
text it produced, calls `classifyWord(std::string_view)`, which returns both. A CJK bigram
filter can branch on `token.script() == Script::HAN` instead of guessing from the first byte.

Both are computed on the first read and cached in `knownClass` and `knownScript` (`UNKNOWN`
until then), so a chain whose filters never ask pays nothing. `unicode_word` stores them for the
words its ASCII scan already classified; every other word, and every token of `whitespace`,
`keyword` or a plugin tokenizer, is classified from its input bytes when a filter first asks.
A plugin tokenizer that knows a token's class can store both fields itself, after
`setOffset`.

`Token::setOffset` resets the cache: a new span is a new input word. A filter that splits or
merges tokens gives each its span with `setOffset` (never by assigning the offsets), and
readers then see the class of the new span. A buffering filter that restores a saved token restores its
offsets with `setOffset` and gets the class recomputed on read, unless it also saved and
restores `knownClass` and `knownScript` after the call.

`positionLength`, `knownClass` and `knownScript` sit next to `positionIncrement`, so `clear()`
resets all four with one 8-byte store (`Analyzer.h` has a `static_assert`).

`positionLength` is carried and nothing reads it yet. Postings store only each term's start
position (as Lucene's do), and phrase queries are built from position increments, so a
token spanning several positions indexes and matches exactly like a one-position token.
Honouring it needs a query-side graph (a phrase over alternative paths); a filter that
produces graph tokens can set it today and a later query builder can consume it.

`TokenAttributesExampleTest` shows a plugin filter (`describe`) reading all three, through
`wordClass()` and `script()`, on fused and unfused chains, and the example `span2` filter
setting `positionLength`.

## Storage backends and layers

`Registries::storage` (`src/luxir/store/StorageRegistry.h`) holds named storage
backends and layers. The `ram`, `fs` and `shared_fs` backends and the `cache`
layer are built in and registered before plugins. A source backend can use
`--store.layer=cache --store.option cache.bytes=SIZE`; do not register that name
again in a plugin.

- A **backend** builds the root `DirectoryFactory` from the node configuration. It
  is selected by `--store.backend NAME`.
- A **layer** wraps the factory built so far. Layers are selected by
  `--store.layer NAME` (repeatable, innermost first) and sit between the backend and
  the core wrappers: `checked_dir` and `read_only` stay outermost, so a mutation is
  refused before any layer sees it.

Both makers receive a `StorageContext`: the whole `LuxirConfig`, `params` (a
`ParamReader` over only that component's options), and `reclaim`, the callback RAM
backends call under memory pressure. The context's references are valid only for
the maker call; copy any values the factory needs to retain.

Pass options as `--store.option COMPONENT.KEY=VALUE`, where `COMPONENT` is the
backend or layer name (`[a-z0-9_]+`) and `KEY` is non-empty. Missing components,
keys, dots or equals signs fail parsing. Values that parse as JSON integers,
doubles, booleans or quoted strings retain that type; everything else is a bare
string. For example, `s3.bucket=logs` and `cache.bytes=10G` are strings,
`cache.bytes=1048576` is an integer, and `--store.option 's3.bucket="123"'`
preserves a numeric string (the shell quotes keep the JSON quotes intact).
`getBytes()` accepts non-negative integers or strings using the same size syntax
as CLI size options, with binary units (`KB` is 1024 bytes).

After the makers return, `Collections` calls `rejectUnknown()` on their readers.
An unknown key names its component and lists the keys the maker read; the
built-in backends take no component parameters. Options for an unconfigured
component fail startup and list the configured components. Repeated layers receive the same component's
options, and each maker call validates them independently; the built-in cache
rejects repeated placement. Repeated assignments to a component key use the last
value. Unknown backend or layer names list the
registered names.

```cpp
void registerComponents(luxir::Registries& r) override {
  r.storage.addBackend("s3", [](const luxir::StorageContext& ctx) {
    return std::make_unique<S3DirFactory>(std::string(ctx.params.getString("bucket")), ctx.config.read_only);
  });
  r.storage.addLayer("counting", [](std::unique_ptr<luxir::DirectoryFactory> inner, const luxir::StorageContext&) {
    return std::make_unique<CountingLayer>(std::move(inner));
  });
}
```

A backend implements `DirectoryFactory` over two roots: `AUTHORITATIVE` for the
portable `LAYOUT` and `t/` tree, and `NODE_PRIVATE` for local files such as
`write.lock` and `replication.json`. `directory(root, path, options)` opens a
relative path view without creating namespace entries; `children(root, path)`
lists children, and `removeTree(root, path)` removes a subtree durably. Paths
cannot escape their root. Collection names, catalogs and incarnations are engine
logic over these views, not backend primitives.

`memory()` exposes the backend's `StorageMemory` account when it has one. A view
receives its opaque accounting scope in `ViewOptions::account`, and reopening
must not charge the same bytes twice. `describe()` supplies one line for the
startup log; `diskPath()` supplies a local path for disk statistics, or empty.
FS reserves `node/` from authoritative views. The private root is `node/` for
`fs` and `node/<id>/` for `shared_fs`.
A backend must either honor `ctx.config.read_only` by opening without a lock,
namespace creation or cleanup, or reject it. The read-only wrapper cannot undo
side effects inside the maker; the built-in RAM maker rejects read-only.

`exclusive()` defaults to false. Return true only while this process owns the
whole authoritative store (private RAM, or FS with its store write lock). An
exclusive startup adopts every catalog entry and cleans up abandoned trees.
`DelegatingDirFactory` does not forward this method: a layer must explicitly
forward it only if it preserves that guarantee. Incorrectly returning true can
delete another node's data; returning false only costs availability. The core
wrappers and the example `counting` layer forward it; `counting_ram` is exclusive.

### Reading files

Implement `Directory::openSource(name, OpenOptions)` to return a positional
`ReadSource`. Return null for a missing name. Preserve `expectSynced` checks
and the manifest's nonzero size hint through wrappers; `size()` after opening
must not issue a request. `openFile` remains the image entry point: direct
backends supply RAM or mmap images, while a cache-backed `InputFile` is built
from a cache engine, source and allocation account.

A source implements:

- `size()`: the immutable file's byte length.
- `identity()`: its immutable `ReadIdentity` (backend, namespace, incarnation
  and file version). A replacement under the same name needs a new identity;
  wrappers preserve the original identity and size.
- `shape()`: preferred bytes (zero means no preference), maximum bytes (zero
  means no limit), and concurrency of at least one per file. Bound active work
  across files too. The cache snapshots `queuedBytes` at open as the upper
  bound on extra retained bytes for one op, including wrapper storage and
  separately allocated callback targets. Use zero for inline work or storage
  budgeted by the source. `gapBytes` (default zero) is the widest run of
  unasked bytes the source would rather read through than pay a second request
  for, roughly its per-request latency times its throughput: at 25 ms and
  40 MB/s, about 1 MiB. The cache then merges a round's missing runs across
  such gaps, within the maximum read size, so a scattered set of asks costs one
  request instead of one each.
- `read(span<ReadOp>, ReadDone) noexcept`: each operation names an offset,
  length and destination. Fill the entire destination or report an error.
  Complete every supplied operation exactly once, including invalid ranges,
  zero-length operations and enqueue failures, with its submission index and
  an exception pointer (null on success). Completions may run inline, in any
  order and concurrently; the callback must not throw. Copy descriptors needed
  after return. The caller keeps the destinations and source alive through
  completion. An empty submission has no callbacks.
- Each operation also says why it is read. `advisory` means no required read
  waited on the bytes when the operation was issued (cache advice or
  readahead). `metadata` means the bytes include structures that readers navigate
  before data, as `isMetadata(PartKind)` classifies them. Use them to order
  or throttle work, for example to send metadata ahead of data and to queue
  advice behind demand; `ReadServiceQueue` is the order the built-in pread
  pool uses. They never change what must be delivered. A required
  read can join advice already in flight, so complete advisory operations like
  any other rather than dropping or parking them.
- `promote(ReadOp) noexcept` (optional): a required read joined an operation
  issued as advisory and not yet completed, named by its `dest`; the argument
  carries the new class. A source that may still hold it queued behind other
  advice should serve it as required from here on. It is called under cache
  locks: do not block or call back. The built-in pread pool and the S3
  transport move the queued operation to its new class.
- `context`, when not null, is the `ReadContext` of the scope whose read
  started the fill (or of the first required read that joined advice before
  its first operation). It stays valid until the operation's callback is
  called. Past its `deadline`, or once `stop` is requested, nobody is waiting
  for the bytes on its behalf: do not start or keep waiting to start work for
  the operation (connection or admission waits, retries) and complete it with
  the `ReadAbandonedError` that `ReadContext::check()` throws, though a
  transfer already under way may finish. Other reads that joined the fill read
  the range again under their own context. Count the requests
  and bytes the source sends or receives into `requests` and `bytes`.

The caller budgets pending work. Never wait for a worker slot in `read` or
report ordinary queue depth as EAGAIN. Before invoking `done` on any outcome,
stop accessing the destination, free the storage counted in `queuedBytes`
and release locks needed for resubmission. The cache may reuse the reservation,
reissue the range or destroy the fetch inside `done`.

Retain the same opened immutable object; never reopen its pathname to satisfy
a read. `ChecksumReader::source()` hands off that same verified object.
Handle short reads, EINTR and premature EOF; bound transient retries. Report
proved loss after opening as `ReadExpiredError` (for example ESTALE), distinct
from a name missing at open. Retention and reader freshness bound remote
snapshot lifetime; opening a source does not create a remote lease.

Readers use typed `ReadPart` ranges, `ReadScope` pins and `ReadRound` batches.
A scope's owner can pass a `ReadContext` when it creates the scope
(`ReadScope`, `ResourceReadScope` or `OperationReadScope`), and the cache hands
it to the sources of the fills the scope starts.
The cache supplies contiguous, stable `ReadView` addresses, preserves file
offsets modulo 16 and protects 16 bytes of readable slack up to EOF. A source
only fills the requested destination bytes; it does not implement pinning or
reader lifetimes. Direct images provide the same view guarantees from their
retained allocation or mapping. Advisory reads use `ReadRound::advise`; mmap
images retain their kernel advice path. `Directory::readAll` returns optional
owned bytes for copying callers, with missing distinct from empty.

### Warming a snapshot

`IndexReader::listParts(fields, allData)` lists the parts of every segment of
a snapshot without reading anything from storage; it walks the decoded
catalogs. Each entry gives the file name, offset and length, the `PartKind`
the readers read it with, the row space and the field. `isMetadata(kind)`
separates navigation from data. Navigation is every file header, the catalog,
version runs, ownership columns, and each field's term routing data, column
and block indexes, points directory, stored indexes and id filter. Data is
the dictionary, postings, norms, columns, points leaves and stored chunks of
the fields named in `fields` (physical names, in any row space), or of every
field with `allData`. These are the ranges reads ask for, and they may
overlap (a run's postings lie within the field's data). A part at file 0
offset 0, such as that file's header, is listed like any other; only a part
with no bytes is left out.

`IndexReader::warm(fields, allData)` advises exactly those parts through one
`ReadRound::advise` on an operation scope and returns the number advised. It
is best effort and does not wait: the cache fills in the background under its
normal budget, and a search that follows finds the parts resident or loading.

```cpp
auto reader = collection.getReaderManager().getReader();
std::string_view fields[] = {"title", "body"};
reader->warm(fields);        // all navigation, plus the data of two fields
for (const auto& part : reader->listParts(fields)) {
  // part.file, part.offset, part.length, part.kind, part.space, part.field
}
```

### Storage layers

A layer derives from `DelegatingDirFactory` and overrides what it changes, usually
`directory()` to hand out `DelegatingDirectory` subclasses. Both
bases forward their other virtuals, including `createFile` with options, `expectSynced`,
`publishFile`, `readPublished`, `deleteDurably`, `deletePrefix`, `sync`,
`underlying`, `linkFile`, `openFile`, `openSource`, `openChecksum` and `capabilities`.
Core wrappers that refuse or track mutations implement the bare interface;
layers derive from the delegating bases. `ReadOnlyDirectory`, `ReadOnlyDirFactory`
and `CheckedDirectory` therefore implement their interfaces explicitly. New pure
virtuals require an implementation there; default methods call their own virtuals.
`CheckedDirFactory` still delegates because it wraps views rather than policing
namespace operations.

Layers must be **byte-transparent**: the bytes at rest must be those the engine
wrote, in a complete, durable namespace readable by the backend. RAM and FS
resolve the `linkFile` source through `underlying()`. Offline promotion opens
`FSDirFactory` directly, and replication compares file digests. Observation,
counting and caching fit this contract; encryption or compression at rest must
be a backend, not a layer.

Storage makers run before `PluginNodeState` is created. Keep storage state on the
factory instance, shared with its views as needed. Once the node exists, its plugin
state or routes can use `node.collections().storage().find<MyFactory>()` to reach
that state through the core wrappers. `find<T>()` checks each factory with
`dynamic_cast` and follows `inner()` to its delegate, returning null if absent.
Repeated layers return the outermost matching type. The pointer is borrowed for
the factory's lifetime; process-wide plugin objects must not retain it.

Placement plugins call the engine hooks `LuxirNode::detachCollection(id, target)`
and `LuxirNode::attachCollection(id, force)` to hand off writers or force a takeover.
`LuxirNode::demoteCollection(id)` commits and closes a collection's writer while it
keeps serving its last snapshot (updates get `ReadOnlyError`), the first half of a
handoff. `attachCollection(id, Collections::Role::READ_ONLY)` opens the selected
snapshot without a writer and without touching the assignment, also on a read-only
node. Updates to it get `ReadOnlyError`. On shared storage the shared-store
refresh advances it (and a demoted writer) as on a read-only node, also after
another node took the assignment; otherwise it does not advance on
its own: a publisher such as a replica refresher resolves the newest commit of
the same incarnation and publishes it into the shard's snapshot registry
(`Shard::getSnapshots()`). `Collections::stage`, `prepare` and `install` are for the
node that owns the collection and refuse another node's incarnation, so a view
of a new incarnation is closed and attached again. `LuxirNode::closeCollection(id)`
closes a loaded collection on this node without a handoff: a writer commits
(unless demoted) and closes, a read-only view just closes, and the catalog
entry and its assignment stay as they are. When the final commit fails,
`closeCollection` and `detachCollection` throw and leave the collection loaded
and taking updates, unless called with `discard` set. A plugin that coordinates ownership
itself closes on one node and opens on another with `attachCollection(id,
Collections::Role::WRITER, true)`, which takes the assignment.
`LuxirNode::reopenCollection(id)` opens a failed collection (or one that failed
to load) again in place, in one transition, once its objects are repaired: the
failed writer is closed without a commit, so the updates it accepted but did
not publish are dropped, and the marker-named files are verified again. It
refuses a healthy collection and another node's assignment; deciding when to
call it is the plugin's (see [operations](../guide/operations.md)).
`CommitWaits::setFloorParkedHook(hook)` runs `hook(id)` whenever a request parks
waiting for a commit of collection `id` that this node has not observed yet (a
search's `min_commit`), so such a publisher can fetch at once instead of on its
next interval. Waits for replicas or a bucket do not call it. It runs on the
thread that parks the wait, possibly on several at once, so it must only
dispatch: never block or wait on I/O. Replacing or clearing it returns once
in-flight calls of the old hook finish.

`demoteCollection`, `closeCollection` and `detachCollection` refuse update requests
before their final commit, at the writer's admission (`IndexWriter::stopAdmission`):
each update, streamed batches and client schema changes included, is either in
that commit or refused whole with `read_only`. None is acknowledged and then
dropped by the close.

#### The update gate

A plugin that coordinates which node writes a collection (one that hands a
collection off, or knows its node may no longer write) overrides
`PluginNodeState::checkUpdate(id)`: it throws to refuse an update to collection
`id`, or returns to let it through. The engine asks every node state in
registration order; the first refusal is the answer.

```cpp
void checkUpdate(const luxir::CollectionId& id) override {
  if (auto next = writerOf(id)) {
    throw luxir::ApiError(luxir::ErrorKind::FAILED_PRECONDITION, luxir::kNotWriter,
                          "collection '" + id.label() + "' is written by another node",
                          {{"successor", *next}});
  }
}
```

- It covers update requests (HTTP buffered and NDJSON, gRPC, in-process) and
  schema changes. It does not cover split, create, rename or delete, nor the
  commits, merges and maintenance the engine runs itself.
- The transports ask it before the collection is resolved, with the requested
  id. For gRPC and buffered HTTP that is also before the request takes a place
  in the node's update admission, so a refused update is never answered with
  `too_many_updates` nor waits for room; an NDJSON stream is admitted for its
  headers and each batch first, then asked. A demoted, read-only or failed collection,
  or one not loaded (or not yet created) here, answers with the gate's error
  rather than `read_only` or `unavailable`. Buffered HTTP updates are asked
  when their headers arrive, before the body is read; an NDJSON stream is
  asked before each batch, as its groups may name other collections.
- Each writer asks it again when it admits a request (`UpdateMessage::fromRequest`),
  before any of it is sequenced, and a schema change under the writer's
  publication mutex, so a gate that closes between the two still refuses the
  update whole: nothing of it is indexed or published. An update admitted
  before the gate closed is applied as usual. To have every admitted update in
  a final commit, close the gate first, then demote or close.
- It is called concurrently from any thread: transport threads, the task
  arena (a writer's serial admission) and the control executor (a schema
  change, under the writer's publication mutex). It must be cheap (an atomic
  load, a short lock) and must never block on I/O or call back into writers.
  The node's list of states is held shared during the call, so it must not
  call `LuxirNode::pluginState` either.
- It is asked only while the state is fully constructed: the node unlists a
  state (waiting for calls in flight) before destroying it, and stops asking
  the writers' gate before any state goes.

`IndexWriter::wasSuperseded()` tells whether a writer failed because another
writer took over its incarnation: its own commit found itself superseded, or
the shared store's refresh found the collection bound to another writer. The
gate must not look up writers, so a plugin reads it outside the gate (for
example from its own background work, or when one of its updates fails) and
records the result in state of its own that the gate then reads, to refuse
updates once this node's writer lost its claim.

The error's fields (`ApiError::fields`, `ErrorInfo::fields`: names and string
values) are part of its contract, like the code. HTTP renders them as the error's
`fields` object, gRPC carries them in `luxir.Error.fields` (in the status details,
and in an `UpdateResponse.error` reported in-band). Their names are the
plugin's own; for example:

    {"error": {"kind": "failed_precondition", "code": "not_writer",
               "message": "...", "fields": {"successor": "node-2"}}}

The reserved codes `not_writer` and `epoch_stale` (`kNotWriter`, `kEpochStale`;
see [Writer preconditions](#writer-preconditions)) answer HTTP 409; other codes
take their kind's status. The example plugin's `NodeState::handOff(name,
successor)` refuses updates to a collection it handed off with `not_writer`
and a `successor` field.

### Capabilities

`Directory::capabilities()` reports what a backend can do: `HARD_LINK` (`linkFile`
shares bytes), `ATOMIC_RENAME` (the backing store supports atomic name
replacement), `DURABLE_SYNC` (`sync` persists bytes and names), `MEMORY_MAPPED`
(the backing storage provides mapped bytes) and `REMOTE`. The default is none, which
selects conservative paths: `reuseFiles` copies with `Directory::copyFile` instead of
linking when `HARD_LINK` is absent. A wrapper that changes a property (for instance
masks `HARD_LINK`) overrides `capabilities()`.

### The example plugin

`test/plugins/example` registers a `counting_ram` backend (RAM storage counting
directory view opens by path) and a `counting` layer (counting file
opens and creates). Each factory owns its counters; directory views share the
layer's counters. `StorageExampleTest` reaches `CountingRamBackend` and
`CountingLayer` through `find<T>()` and verifies that two nodes count independently.

Run `luxir_test --store.layer=strict` to check readers through real source
fills on the reference cache engine; add `--strict-production-cache` to select
the production engine. Views have stable addresses, including overlapping
ranges and slack. Strict storage reports logical checks, physical source reads,
unique parts (including metadata), whole-file reads and size requests. A part
read as both metadata and data is an error; that classification comes from its
`PartKind`. The default
`strict.whole_segment_files=count` allows whole-file reads for tests that copy
or replicate files. Use
`--store.option strict.whole_segment_files=deny` in focused reader tests to
reject whole-file reads of base segment data files. In those files a read no
part makes also counts as whole-file: one from offset 0 past the header, or
one to EOF outside file 0, since the writer pads every other file after its
last part.

## Result decorators

`Registries::hitDecorators` registers a logical maker receiving a
`DecoratorContext` and a `ParamReader`. The context provides the request, the
query parse context, and original ranking queries with their planning contexts.
Validate parameters and return a shared `HitDecorator` with a fixed, unique
`columnName()` so parsing can check name collisions. The maker context and
source span expire when the maker returns. Register during startup before the
registries freeze.

`HitDecorator::bind(sources)` is called once, serially, before execution and
after both request-wide logical validation and source materialization. Each
source supplies its original ranking query and execution context. A cache-resident
source that omitted its weight gets an execution context on demand. Binding can inspect
the existing queries and copy borrowed data. Query parsing belongs in the
maker. The default binding does nothing, which is sufficient for `label`.

TopDocs and Fusion accept `decorate: {"registered_name": {params...}}` on the
wire. JSON also accepts a registered name directly as a list key. Unknown names,
non-object params, duplicate decorators and unknown params are request errors.
Candidate Fusion sources cannot decorate; configure decoration on the Fusion.

Immediately after binding, `storedInputs()` declares any stored fields the
decorator needs, including on an empty result page. Names are relative to the
list's view. Each must resolve to a stored TEXT, STRING or ID in that row space.
A decorator can read fields omitted from the response. The default input list
is empty.

`HitDecorator::decorate(docs, rows, stored, out, mr)` runs only over emitted
rows, after paging. Each call receives sorted rows from one segment, with
`rows` indexing the emission-order `docs` and `out` arrays. When there are
stored inputs, calls receive consecutive slices. The byte target is the larger
of 64 KiB and one 128th of the batch's total decorator input bytes. Several
slices from the same segment may run concurrently.

`stored(input, row)` returns a span of string views in the same value order as
field retrieval, after source projection and fitted-value repair. Inputs use
the order declared by `storedInputs()`. A missing field gives an empty span.
A present empty string gives a span of one empty string. The views are valid
during the call. Copy any returned strings and arrays into `mr` and leave
`out[row]` null when there is no output value. The whole batch's input text is
loaded before slicing, so the request memory limit bounds hidden inputs to
final-response pages. The output follows ordinary ROWS, COLUMNS and ADAPTIVE
placement and streaming.

Keep mutable readers and forward-only iterators call-local: sorting is per batch,
and a later ranked batch can contain lower document IDs. Immutable per-request
plans may be shared by concurrent calls after binding. Decorators cannot
change membership, order or scores. The output name must not collide with another
extra column. Decorators are also invoked for nested top-doc lists, collapsed
heads, and diversified lists.

### Position checkpoints

A stored TEXT field or physical variant indexed with positions can have one
`_checkpoints_<physical field>` entry per document, next to the original text
in the same stored chunk. Get the name from `PositionCheckpoints::storedName`.
`PositionCheckpoints::isEntry` recognizes these entries when walking a document.
The entry stores each value's position span, including trailing holes, the
position gap between values, and byte anchors on a 128-position grid. Indexing
writes it for token-local chains when the stored values total at least 16 KiB,
the average value is at least 128 bytes, and the number of anchors fits the cap
of one per 64 source bytes. A field with `offsets: false` records none.

With `values` holding the original stored string views and `entry` the optional
binary entry, use the physical field's analyzer.

```cpp
auto chain = analyzer.createChain();
FieldTokenStream stream(*chain, values);
std::optional<PositionCheckpoints> checkpoints;
if (chain->tokenLocal && !entry.empty()) checkpoints = PositionCheckpoints::open(entry, values);
if (checkpoints) stream.seek(checkpoints->bucketAt(position).value());  // up to 128 positions
else stream.start();                                                    // everything
while (stream.next()) {
  // stream.value, stream.position, stream.startOffset, stream.endOffset, stream.token()
}
```

`open` borrows the entry and the value views. It returns nothing if the entry
was written for a different number of values, as when a field changed between
multi-valued and single-valued. `valueAt(position)` returns the value ordinal
for positions in its span, including holes, and no value for positions in the
gaps between values. `bucketAt(position)` returns the grid interval around the
position, as a range of positions and the byte range that holds its tokens.

A bucket holds exactly the tokens at its positions. To find the bytes of a
posting, compare token text: the first token of a term in the bucket is the
term's first posting in it, the second is the second, and so on. After `seek`,
`stream.position` is too low if the bucket starts with positions that have no
token, such as removed stop words, because the entry does not say how many there
are. It is exact after `start`. Offsets are relative to the original value.
Buckets require the analyzer that produced the entry. Reindex after changing
that analysis.

### Inspecting the ranking queries

In `bind()`, call `source.query->visit(visitor, source.context)` for each
source with a query. A null query means browse. `QueryVisitor`
(`luxir/query/QueryVisitor.h`) reports indexed bytes through `term(field, text,
boost)`. `phrase(field, slots, positions, slop, boost)` reports the alternatives
at each query position together, including the expansions of a phrase prefix.
The slot array is valid during the callback. The default calls `term()` for
each alternative. Override `phrase()` to process the whole phrase.

`pattern(field, predicate, boost, query)` reports a prefix, wildcard, regex,
or case-insensitive match. Call `predicate.accepts(term)` on indexed bytes,
after fitting long terms as the indexer does. The predicate is thread-safe,
borrows the query's lifetime, and tests the query language independently of
the expansion cap. A case-insensitive match with a scored rewrite reports
that rewrite's terms. The default `pattern()` calls `leaf(query)`.

`sub(occur, parent)` chooses the visitor for a composite's children or
returns null to skip them; the default skips MUST_NOT. Inspectors interested only
in ranking terms should also skip FILTER. `leaf(query)` means the term picture
is incomplete. Plugin queries can override the protected `Query::visitImpl`
to participate without exposing their concrete tree.

Inspection runs during serial binding. It may expand fuzzy
terms, cache the expansion shared with execution, and throw the request's
multi-term budget errors. Never call visit from concurrent `decorate()` calls.
Term views borrow query/context storage; copy what decorate needs into the
decorator. The example `ranking_terms` decorator lists the terms of the request's
ranking queries.

Traversal preserves raw Boolean occurrences and authored dis_max disjuncts.
Boosts mirror logical validation and execution: filter children reset the
multiplier; rescore and min_score inspect their matching child at multiplier 1.
Rescore value expressions are not term queries and are not inspected. Combined
field weights multiply term frequency before BM25 saturation; the reported
path/field/term product is not a linear final-score contribution. A phrase
carries one boost for all of its terms. Explicit TermInSet terms are enumerable
in query-size time.
ALL and NONE report no terms and no leaf. Other opaque queries report leaf.
Case-insensitive MATCH shows execution's representation: leaf until a scored
weight has populated the shared case-variant rewrite, then its variant terms.
Inspection never forces that rewrite or changes later unscored execution.
