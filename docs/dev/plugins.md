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

## Sort kinds

`Registries::sortKinds` (`src/luxir/search/SortKindRegistry.h`) lets a plugin
sort with its own comparator. A plugin claims a function name; a sort clause
whose whole expression is a call to that name, `name(args...)`, or that call
under `min(...)` or `max(...)`, is the plugin's:

```json
{"sort": ["min(abs_diff(sizes_is, 42))", "id"]}
{"sort": {"expr": "abs_diff(size_i, $target)", "vars": {"target": 42}, "dir": "desc"}}
```

- The claim decides only that root form. Anywhere else, including a larger
  expression such as `abs_diff(size_i, 42) + 1`, the name is read by the value
  language, so a plugin can claim the name of a value function and sort its
  root form faster while the function keeps working inside expressions. Unclaimed
  expressions sort as before.
- Arguments are literals: a bare name (usually a field), a number, a quoted
  string, or a `$variable` from the clause's `vars` holding a number or a
  string. Anything else (a nested expression) is a request error naming the
  argument.
- `min` and `max` reach the maker as `ctx.mode` (`SortKindMode::MIN`, `MAX`;
  `SINGLE` without one). What they mean is the kind's; for a multi-valued
  field they usually pick the nearest or farthest value, and a kind can
  require one there.
- Names are `[a-z0-9_]+`, do not start with a digit, and may not be `min`,
  `max` or `col`. A duplicate, a null maker, or an add after the freeze
  throws.

The maker receives a `SortKindContext`: the claimed `name`, the whole `expr`,
`mode`, `descending` and the parsed `args`, with accessors that check and
convert them (`arity`, `field(i)`, which resolves a field as value expressions
do, `number`, `integer`, `string`), `fail(message)` for a request error naming
the expression, `note(text)` for `?explain=resolved`, and the request's
`schema` (read-only) and field resolver. Whitespace may separate a name from
its `(`: `min (abs_diff (x, 1))` is claimed too. It returns a `SortKindSource`, shared by every
collector the request makes (threads, collapse member folds, `head_sort`), so
it is immutable:

```cpp
class AbsDiffSource : public luxir::SortKindSource {
public:
  std::unique_ptr<luxir::FieldComparator> createComparator(luxir::IndexReader& reader) const override;
  void value(luxir::IndexReader& reader, const luxir::IndexReader::Segment& segment, int32_t doc,
             luxir::api::Val& out, std::pmr::memory_resource& mr) const override;
};

r.sortKinds.add("abs_diff", [](luxir::SortKindContext& ctx) -> std::shared_ptr<const luxir::SortKindSource> {
  ctx.arity(2, 2);
  const auto& field = ctx.field(0);
  // ... check the field type, refuse SINGLE on a multi-valued field ...
  return std::make_shared<AbsDiffSource>(field.physicalName, ctx.integer(1), ctx.mode, ctx.descending);
});
```

- `createComparator` makes a `FieldComparator` (`src/luxir/search/FieldComparator.h`)
  over the reader, in the clause's direction. The collector calls
  `setSegment`, then `copy`, `compare`, `compareBottom` and `setBottom` with
  slots it grows through `growSlots`, and merges per-thread collectors through
  the two-comparator `compare` and `copy`. Docs without a value rank last in
  both directions, tied among themselves; ties fall to later clauses, then to
  document order. `ValueSortComparator<T>` implements all of it for one
  `int64_t` or `double` key per doc: the subclass sets up its readers in
  `setSegment` and reads a doc's key in `read(doc, out)`, called in any doc
  order.
- `value` gives a doc's sort value (the key the comparator ranks by) for the
  `_sort_` return field and collapse ranks (`_group_.rank`). Leave `out` unset
  for a doc without one. It must agree with the comparator: the same key, and
  no value exactly for the docs the comparator ranks as missing.
- A plugin clause works as any other: as a primary or secondary clause, under
  collapse, `head_sort` and diversify, and with `offset` paging. The routes
  that read a sort column's leaf bounds and value envelope apply to column
  clauses only; a plugin prunes through `competitiveDocs`.

A comparator that knows where its competitive docs are can let the collector
jump over the rest: it returns true from `offersCompetitiveDocs()` and answers
`competitiveDocs(bottomSlot, from, sourceDocs, begin, end)`. When the plugin
clause is the primary one, the heap is full and the query permits pruning, the
collector asks it for the first run `[begin, end)` at or after `from` that may
still enter the heap (`begin == END`: none in this segment), and advances the
query to `begin`. Set both ends, with `from <= begin < end`; the collector
clamps a run that starts before `from` or holds no doc, so a malformed answer
cannot stall the query or repeat docs. The bottom comes as a slot, without its
doc, so docs tied with it must stay in the run. `sourceDocs`
estimates the docs the query would still produce, the work a lookup has to
undercut. `PENDING` means not yet (no bound, or one too wide to pay off; an
`end` past `from` names the doc to ask again at), and `UNSUPPORTED` means
never in this segment.

`competitiveDocs` is consulted only once the heap is full, and the bottom is
only as good as the docs the scan has met. When doc order is unrelated to the
key (or opposed to it, as in a spatially sorted segment whose nearest docs come
last), the bottom matures late and the prune fires late. The comparator cannot
seed a bound itself: it does not see the query, and the k-th best key over all
docs is no bound over the matches. Instead it can offer seed windows: it
returns true from `offersSeedWindows()` (asked after `setSegment`, so per
segment) and answers `seedWindows(request, out)` with a few doc runs
`[begin, end)` likely to hold the segment's best keys (a geo distance sort: the
docs of the BKD leaves nearest the origin). Before a plain sweep of the segment
the collector runs the query over those runs, so the heap fills with real
matches only, then rewinds the same query to the segment start and sweeps it
through `competitiveDocs`, jumping the runs it already collected. Only the visit
order changes, so the results are the unseeded ones for any query, ties and
document order included.

- `request.matches` is the heap's depth and `request.sourceDocs` estimates the
  docs the query produces in the segment: about
  `matches * maxDoc / sourceDocs` docs hold the matches the heap needs.
  `request.bottomSlot` is the heap bottom when earlier segments filled it,
  else -1. Leave `out` empty to sweep unseeded.
- Seeding runs in rounds. `sourceDocs` is an estimate (a range over a tenth of
  the values may be estimated at half the docs), and a filter can be much
  sparser near the best keys than overall, so a round's runs may leave the
  heap short; then the sweep could not prune until it filled, and on a
  segment ordered by the key it scans most of the segment. So while the heap
  is not full, the collector asks again, up to four more rounds:
  `request.round` counts from 0 and `request.collected` is the docs the heap
  holds. A later round should offer the next ring beyond what the comparator
  offered before, growing geometrically (at least doubling, or scaled by
  `matches / collected`), rather than re-offering or over-seeding up front.
  Runs an earlier round visited are dropped from the answer, and an empty
  answer, or one with nothing new, ends the seeding. Between rounds the
  collector rewinds the query and binds the later clauses again, and the
  sweep jumps the runs of every round.
- Any answer is safe: the collector clamps the runs to the segment, drops
  empty ones, sorts and merges overlapping ones, and drops what earlier
  rounds visited, so a doc is collected once.
- The comparator reads docs out of order (the runs, then the sweep from doc 0);
  `ValueSortComparator::read` must already allow that. The collector binds the
  later clauses' comparators to the segment again before the sweep, and
  collapse and diversify identities reset on a backward read, so a seeded
  primary clause works under both.
- The collector seeds a query-driven sweep it can rewind, with no score or
  value-expression clause and no exact count or domain to produce. That is
  the windowed sweep whose product can reposition (match-all, terms, Booleans,
  ranges, cached filters), and the pull-scorer sweep a segment takes when the
  query has no match-window product, such as an uncached filter over a
  column-only field: the scorer advances through the runs, is reset to the
  segment start (its plan must support reset) and sweeps through
  `competitiveDocs`, jumping the runs. The column routes that seed from a column's
  leaf bounds, and plans that cannot reposition or reset, stay unseeded. There
  is no separate hook for a known exact domain (match-all, filter-only):
  running the windows through the query already holds the heap to real
  matches, and `sourceDocs` sizes the runs for the domain's density.
  `SkipStats::fieldSortSeedWindowActivations` counts seeded segments,
  `fieldSortSeedWindowPullActivations` those seeded on the pull path and
  `fieldSortSeedWindowRounds` the rounds after the first.
- `LUXIR_DISABLE_FIELD_SORT_SEEDING` (`disableFieldSortSeeding`) turns it off
  along with the column seeding, for A/B runs.

The example plugin registers `abs_diff(field, center)`, which sorts an INT
field by `|x - center|` (`min()` and `max()` for a multi-valued field, which
requires one). Ascending on the nearest value, its competitive docs lie within
the bottom's distance of the center: it counts them from the field's points
index (`"index": "range"`), reads them once they are under an eighth of
`sourceDocs` and again each time the bottom distance halves, and counts the
docs it ruled out in `example::AbsDiffStats` (`test/plugins/example/ExampleSort.h`).
It seeds from the points index leaves holding the points nearest the center,
enough for the heap at the query's density; each later round widens the
leaves offered so far by `matches / collected`, at least doubling them, and
offers the new ring. It counts the seeded segments, later rounds and windows
there too.
`PluginSortTest` checks it against brute force, against the value
expression `abs(x - center)`, which sorts the same docs without pruning, and
seeded against unseeded, including a corpus whose nearest docs come last,
on both the windowed and the pull-scorer path, and one whose filter is
sparse near the center, where round 0 leaves the heap short.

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

- The handler runs on a task-arena worker, so it may block on engine work through
  `request.node`, which also supplies `pluginState<T>(name)`. It answers with
  `status`, `contentType` and `body`, or sets
  `searchBody` to have the server run that body as a search with default URL
  options and answer as `_search` would (streaming, errors). The request's URL
  parameters are not applied to that search; they reach the handler as
  `queryParams`, so a route that wants `count_limit` or the like folds it into
  the body itself.
- A thrown `ApiError` answers with its classification; other exceptions are 500.
- A path with routes but not for the request's method answers 405 with `Allow`.
  Routes added with `mutating = true` are refused on a read-only node.

## The example plugin

`test/plugins/example` is a test-only plugin (always configured, linked into
`luxir_test` only). It registers `doc_ids` (lowering to built-ins), `field_value`
(two concrete PLUGIN query classes), an alias to test registered-name identity,
and `unscoped_value` to test rejection of a PLUGIN query without the base.
It also registers field types (see [Field types](#field-types)) and a `sample_docs` search op
(rank columns named by `rank_names`, defaulting to `_rank`, and nested ops over
its documents), and a `query_count` leaf op that counts a segment-local query
within its input domain. The plugin has two HTTP routes and a per-node state
with query, op and route counters. The makers and handlers reach that state
through their contexts.
Its `example_bounds_overlap` merge policy is covered by `MergePolicyPluginTest`.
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
schema's policy spec and the node merge factor.

The maker receives a `MergePolicyContext` with `params` (a `ParamReader`) and
`nodeMergeFactor` (the node's `--indexing.merge-factor` at runtime). It returns
a `std::unique_ptr<MergePolicy>`. The registry rejects any unread params.

A policy (`src/luxir/index/MergePolicy.h`) implements one call:

```cpp
std::vector<MergeSpec> findMerges(std::span<const MergeSegment> segments) const;
```

`segments` are the collection's live segments in segId order, each with `maxDoc`,
`liveDocs`, `rows` (the largest physical row space: `maxDoc`, or more for nested child
rows), `bytes`, the update version range (`minVersion`/`maxVersion`, which follows
ingest order), `firstCommitTime` and a `summary`. `summary->field(name)` reads a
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

The writer asks after a flush, a merge, force-merge resume, or a change to the
published policy selection or node merge factor. It asks again when a scheduled
merge starts. It runs one merge at a time, trying specs in policy order. It
trims unknown, empty, merging and duplicate sources and skips sets left with
fewer than two segments. If admission leaves fewer than two sources or the
merge fails, the writer skips that source set until a member leaves the live
set or its deletes change.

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

`Registries::segmentOverlays` (`src/luxir/index/SegmentOverlayRegistry.h`) maps kind names
to per-segment overlays: extra immutable files a plugin writes for each segment, which the
manifest then tracks with the segment (replication, snapshots, retirement). A collection
selects them in its schema:

    "segment_overlays": [{"name": "ids", "kind": "my_kind", "fields": ["trace_id"],
                          "params": {...}, "min_docs": 10000}]

`fields` are physical field names or globs with one `*`, resolved against each segment; a
segment with none of them gets no overlay. The schema request builds the kind once, so an
unknown kind or a param the maker refuses is an `invalid_schema` error.

A kind (`SegmentOverlayKindInfo`) has:

- `maker`: reads `SegmentOverlayContext::params` and returns a `SegmentOverlayKind`, whose
  `build(const SegmentOverlayBuild&)` writes the overlay's files, each named by
  `request.fileName(fnum)`, and returns their descriptors and a small `meta` blob. `meta`
  goes in the manifest and is available when the overlay opens, with no I/O. Returning
  `nullopt` means the segment needs no overlay. A build that throws leaves the segment
  without the overlay; indexing is not affected.
- `open`: returns the `AuxReader` from the overlay's files, which the snapshot already
  opened (in manifest order). It runs on first use. Read bytes by pinning them in a
  `ResourceReadScope(ReadRole::PERSISTENT)`, as `TestOverlayAuxReader` does:
  `reads.scope.pin(ReadPart::wholeFile(*file, PartKind::OVERLAY).whole())`. A reader that
  serves the bytes in place keeps the scope and the pinned `ReadView` as members; one that
  copies them can drop both once it returns. Throw `SegmentCorruptError` for invalid bytes;
  it is rethrown naming the segment and overlay. Let everything else propagate: a failed
  read is not corruption, and the next use opens the overlay again.
- `policy`: an `OverlayPolicy`. `ADVISORY` (the default) overlays with invalid bytes read
  as absent instead of taking the segment out of service; `REQUIRED` ones fail every use.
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
field, deleted documents included. A wrong "absent" silently loses hits, so an uncovered
field, a failed read or a checksum mismatch must answer false. An overlay that fails to open,
or whose bytes are invalid, proves nothing and the segment is searched as without it.

Probes are synchronous: `provesAbsent` runs on the thread planning the query and reads the
overlay's own bytes there, outside the request's staged read rounds. Where a store stages a
field's term reads, the probe runs before a segment's lookup is declared, so a proven-absent
segment declares no dictionary, block or postings reads; the overlay's bytes themselves are
not prefetched with a round. Keep what a probe reads small, or held after its first read.

Opening the overlay is part of its first probe: it runs the kind's `open` on the requesting
thread, a synchronous read of whatever `open` reads (keep it to a small header). An open that
fails is remembered for the life of the snapshot, so a failing overlay costs one attempt, not
one per term and segment; running out of memory is not remembered. Each answer is asked for
once per term and segment in a request.

Overlays are built when a merge finishes and, at commits, for segments that lack one: at
most 8 builds per commit, newest segments first, skipping segments that are inputs of a
running merge. Covered segments (an overlay built from the same kind, fields and params, which
`AuxInfo.definition_hash` records as a hash) cost nothing, including after a restart; a segment whose
overlay was built from another definition is rebuilt and the stale files are deleted with the
segment. A build that fails or returns `nullopt` is not retried by this writer lifetime. Merge
outputs get their overlays built from the merge's schema; overlay files of a merge that fails
are deleted with the rest of its output.

A manifest entry whose kind no plugin registers is skipped when a snapshot opens (a warning,
once per kind) and its files stay. The writer keeps the entry across commits; a merge does not
carry it to the output, so the entry goes when its segment merges away. Read a built overlay
with `Segment::getAuxReader("<kind>.<name>")`. Register kinds during startup only: `add()`
throws once the registry is frozen.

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

## Field types

`Registries::fieldTypes` (`src/luxir/schema/FieldTypeRegistry.h`) maps names to makers of
field types. A plugin field type maps one authored field to a set of *derived* built-in
fields, so it needs no on-disk format of its own: indexing, merges, deletes, codecs and
replication of the derived fields are those of ordinary fields.

```cpp
class PairType : public luxir::PluginFieldType {
public:
  PairType() {
    fields = {{.suffix = "a", .kind = luxir::DerivedField::Kind::INT},
              {.suffix = "b", .kind = luxir::DerivedField::Kind::INT},
              {.suffix = "key", .kind = luxir::DerivedField::Kind::STRING},
              {.suffix = "packed", .kind = luxir::DerivedField::Kind::STRING, .index = false,
               .opaque = true}};
  }
  void index(const luxir::api::Val& value, luxir::DerivedSink& sink) const override {
    // value is the raw document value: an object here. Throw
    // std::invalid_argument for one the type cannot read.
    sink.integer(0, a);
    sink.integer(1, b);
    sink.string(2, key);
    sink.string(3, packedBytes);
  }
  bool projects() const override { return true; }
  void project(const luxir::DerivedValues& values, luxir::api::Val& out,
               std::pmr::memory_resource& mr) const override {
    // rebuild {"a": ..., "b": ...} from values.get(3), allocating in mr
  }
};

void registerComponents(luxir::Registries& r) override {
  r.fieldTypes.add("pair", [](const luxir::ParamReader& params) -> std::unique_ptr<const luxir::PluginFieldType> {
    auto separator = params.getString("separator", ":");  // unread params are refused afterwards
    return std::make_unique<PairType>(/* ... */);
  });
}
```

A schema names the type in place of a built-in one, with its settings in `params`:

```json
{"fields": {"pt": {"type": "pair", "params": {"separator": "/"}, "ignore_malformed": true}}}
```

A type name that is not built in reads as `plugin_type` (`FieldDef.plugin_type`, a name
and params), which is the canonical form the schema echoes:
`{"plugin_type": {"name": "pair", "params": {"separator": "/"}}}`. Only `parent` and
`ignore_malformed` combine with it, authored or inherited (a parent with built-in settings
is refused); the type declares everything else. Templates work
(`"templates": {"_pair": "pair"}` makes `x_pair$a` for a document key `x_pair`); variants
and defaults do not.

- **Registration.** Names are `[a-z0-9_]+`, not a built-in type name and not `plugin`; a
  duplicate or an add after the freeze throws. The maker reads its params through
  `ParamReader` (errors name the type and the parameter), and any param it did not read is
  refused after it returns. Makers throw `std::invalid_argument` or `RequestError` with a
  message that teaches; the schema adds the field name.
- **Derived fields.** `PluginFieldType::fields` declares each `DerivedField`: a `suffix`
  (`[a-z0-9_]+`, at most 32 bytes), a `kind` (`INT`, `DATE` with a `unit`, `STRING`, `TEXT`
  with an optional registered `analyzer`, `GEO_POINT`), `multi`, `index` (the term index
  for STRING and TEXT, the points index for the others), `column` and `opaque`. They are
  compiled as built-in fields named `<field>$<suffix>`: hidden from catalogs, default
  retrieval and field patterns, never document keys (a field name cannot contain `$`), but
  queried, sorted, faceted, used in expressions (`pt$a:>=2`, `sort: "pt$b asc"`) and
  retrieved by that name. Opaque bytes go in a column-only STRING (`index = false`), like a
  binary key; mark it `opaque` and retrieving it by name fails, pointing at the field.
  The authored field itself only retrieves: searching, sorting or faceting it fails with a
  message naming its derived fields.
- **Multi-valued derived fields are independent sets.** Each multi INT, DATE or STRING
  field keeps a sorted set of its document's values (repeats dropped), TEXT and GEO_POINT
  keep theirs in order, and nothing ties the i-th value of one derived field to the i-th
  of another. A query on `ps$a` and `ps$b` matches a document whose pairs have those
  values in any combination, and `project()` sees each field's set, not the order or
  repeats `index()` emitted. Keep whatever must stay together in one value (the example's
  `key` and `packed`).
- **Ingest.** `index(value, sink)` receives the raw value of the document's field, whatever
  arm it is (object, array, string, number; null is no value and skips the call). It emits
  per derived field, addressed by its index in `fields`: `string()` (a term and/or column
  value), `text()` (analyzed by the field's analyzer), `token(term, position)` (an analyzed
  token, positions non-decreasing), `integer()` (INT, or DATE in its unit) and `point()`.
  A single-valued derived field takes one value per document. The values reach the index
  only after `index` returns, so a throw leaves nothing behind: `std::invalid_argument`
  (or `DocumentError`, whose code the error keeps) rejects the document with "Field 'pt':
  cannot read pair value: ...", or with `ignore_malformed` skips the field and indexes the
  rest. Any other exception (a misuse of the sink, a bug) fails the document with "field
  type 'x' failed to index the value", whatever `ignore_malformed` says. The sink applies
  the built-in limits as values arrive (one value for a single-valued field, a point's
  range), so they are malformed values too. A STRING or TEXT term over 255 bytes is not
  an error: it is fitted (a prefix plus a hash, `long_terms: hash128`), as a built-in
  string field's is, and a query for the same value fits it the same way.
- **Retrieval.** When `projects()` is true, retrieving the field (explicitly, by an empty
  field list, or by a pattern) loads the derived fields' columns and calls `project` with
  a document's values (`DerivedValues::get(i)`: an int64, a string, or an `ArrInt` /
  `ArrStr` when multi; TEXT and GEO_POINT fields and fields without a column are absent).
  It is called only when some value is present and builds `out` in `mr`. An indexed
  STRING's column holds the indexed term, so a value over 255 bytes comes back fitted;
  `DerivedValues::exact(i)` is false when it may be. Decode from column-only fields, which
  hold their bytes exactly, and treat bytes as untrusted (check their length). A type that
  does not project is not retrievable as a whole; its non-opaque derived fields still are.
- **Persistence.** The authored definition is in the persisted schema, and its canonical
  form (the name, the params, sorted, and `version()` when not 0) is part of every derived
  field's signature (`plugin_type`). A changed definition is reported as a new
  representation of the derived fields in the resolved schema; segments written before
  keep their derived data, which is still read under the new definition, so a type must
  keep reading what older params wrote or the collection must be reindexed. Two hooks keep
  the signature honest: `canonicalParams()` returns the effective params as a JSON object
  (defaults filled in), so `{}` and `{"separator": ":"}` are one definition, and
  `version()` (default 0) marks a change in what `index()` writes for the same params. A
  collection whose schema names a type this binary lacks fails to load with "unknown field
  type 'x'; valid types: ...; plugin types: ..."; the node keeps serving the rest.

The example plugin registers `pair` (above, with `separator` and `multi` params and their
`canonicalParams()`; `project` decodes the opaque packed column) and `spot` (a GEO_POINT,
an analyzed TEXT and a pre-analyzed TEXT; not retrievable). `FieldTypeExampleTest` covers validation, HTTP and gRPC ingest,
queries, sorts and facets on derived fields, projection, templates, malformed values,
merges with deletes, persistence and the missing-type failure.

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
  budgeted by the source.
- `read(span<ReadOp>, ReadDone) noexcept`: each operation names an offset,
  length and destination. Fill the entire destination or report an error.
  Complete every supplied operation exactly once, including invalid ranges,
  zero-length operations and enqueue failures, with its submission index and
  an exception pointer (null on success). Completions may run inline, in any
  order and concurrently; the callback must not throw. Copy descriptors needed
  after return. The caller keeps the destinations and source alive through
  completion. An empty submission has no callbacks.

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

`HitDecorator::decorate(docs, rows, out, mr)` runs only over emitted rows, after
paging. Each call receives a sorted segment run within a response batch, with
`rows` mapping into the emission-order `docs` and `out` arrays. Calls for different
runs may execute concurrently. Leave `out[row]` null when there is no value.
Allocate response-owned strings and arrays using `mr`; do not retain stored-reader
views past their callbacks. Columns flow through the ordinary ROWS, COLUMNS and
ADAPTIVE placement and streaming paths.

Keep mutable readers and forward-only iterators call-local: sorting is per batch,
and a later ranked batch can contain lower document IDs. Immutable per-request
plans may be shared by concurrent calls after binding. Decorators cannot
change membership, order or scores. The output name must not collide with another
extra column. Decorators are also invoked for nested top-doc lists, collapsed
heads, and diversified lists.

### Inspecting the ranking queries

In `bind()`, call `source.query->visit(visitor, source.context)` for each
source with a query. A null query means browse. `QueryVisitor`
(`luxir/query/QueryVisitor.h`) reports indexed bytes through `term(field, text,
boost)`. A phrase arrives whole through `phrase(field, terms, positions, slop,
boost)`: its terms with their query positions, and the slop. The default
reports each of its terms through `term()`, so a visitor that only collects
terms overrides nothing; one that needs the terms together (a highlighter)
overrides `phrase()` and is then not called through `term()` for them.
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
