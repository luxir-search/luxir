# Searching

A search request describes the data you want back: the ranked documents and,
when you ask for them, the facets and metrics that go with them, all computed
in one request over one consistent view of the index.

The simple form consists of a handful of keys at the top level.
The full form allows any number of independent search operations.

```
GET  /collections/{collection}/_search
POST /collections/{collection}/_search
```

## Queries and search operations

A **query** ([`Query`](../reference/protobuf.md#message-luxir.query)) defines which
documents match and how they score.
`match`, `range`, `boolean`, and `knn` are query kinds. Queries compose with
other queries, and a filter uses a query without contributing to the score.

A **search operation** ([`SearchOp`](../reference/protobuf.md#message-luxir.searchop))
defines what to compute or return:
`top_docs` returns ranked documents for a query, facets return buckets, `expr_op` computes
metrics, and `fusion` combines ranked lists. A request
([`SearchRequest`](../reference/protobuf.md#message-luxir.searchrequest))
contains a map of named operations in `ops`.

`top_docs` ([`TopDocs`](../reference/protobuf.md#message-luxir.topdocs)) connects the
two: its `query` and `filter` select the documents, while `sort`, `limit`, and
`fields` control the returned list. Its child `ops` can compute facets and
metrics over the complete match set,
regardless of that list's `limit`. Operations can nest further: a facet can
contain another facet or a `top_docs` list for each bucket.

The [Protobuf API reference](../reference/protobuf.md) lists each message and
its fields. The definitions live in
[`protos/luxir_types.proto`](../../protos/luxir_types.proto), the shared model
for the JSON and gRPC APIs. [`protos/luxir.proto`](../../protos/luxir.proto)
defines the services, including `Searcher.Search`. Generated gRPC clients use
the messages directly; HTTP adds conveniences such as query strings and the
root `top_docs` shorthand used below. See the [full request form](#full-request-form)
to see the operation tree explicitly, and the
[gRPC guide](grpc.md#http-json-versus-protobuf-values) for the JSON mappings.

## One result list

The common request is deliberately shallow: a query, optional filters, how
many documents, which fields.

```http
POST /collections/books/_search

{
  "query": "title_t:(dune OR messiah) AND year_i:>=1965",
  "filter": ["stock_i:>0"],
  "limit": 10,
  "count_limit": -2,
  "get_scores": true,
  "fields": ["id", "title_t", "year_i", "price_f"]
}
```

```json
{
  "found": 2,
  "docs": [
    {
      "id": "b2",
      "title_t": "Dune Messiah",
      "year_i": 1969,
      "price_f": 8.99,
      "_score_": 0.6702168
    },
    {
      "id": "b1",
      "title_t": "Dune",
      "year_i": 1965,
      "price_f": 9.99,
      "_score_": 0.19659248
    }
  ]
}
```

Anywhere a request takes a query, it takes either form: a bare string is the
[Luxir query language](query-language.md), and a JSON object is a
[structured query](query-reference.md). `filter` clauses constrain the match set without contributing
to the score, and an expression string is usually the clearest way to write
one.

| Field | Meaning |
|---|---|
| `query` | One structured query object or an expression string. Omitted: match all. |
| `filter` | Non-scoring queries ANDed with the main query: expression strings, query objects, or `{"query": ...}` with `"except_ops": [...]`, which hides a filter from named sub-operations, or `"selection": true`, which marks [a choice within the results](query-reference.md#selections). |
| `limit` | Maximum documents returned. Default `10`; `0` for count/analytics only; `-1` for all matches. |
| `offset` | Zero-based rank of the first returned document. Default `0`. |
| `count_limit` | Match count: unset or `0` omits `found`; `-1` counts exactly; `-2` permits an estimate; positive `N` permits a lower bound at `N`. |
| `get_scores` | Add `_score_` to every returned document. |
| `min_score` | Minimum relevance score. Documents scoring below it do not match; see [Minimum score](#minimum-score). |
| `matched_queries` | Add `_matched_queries_`, the names of the `_name`d clauses each document matches: every name of the list, or those in `names`; with `scores`, a map from name to that clause's score. See [Named queries](query-reference.md#named-queries). |
| `fields` | Fields to retrieve. Omitted: every retrievable field. |
| `sort` | One sort clause or a list of them. Absent means relevance order. |
| `batch_size` | Maximum documents in one streaming response batch. |
| `document_format` | `rows`, `columns`, or `adaptive`; HTTP defaults to rows, gRPC to columns. |
| `ops` | Facets or metrics over this query's complete match set. |

### Counts are opt-in: exact, estimated or bounded

`found` is opt-in. Unset or `count_limit: 0` omits the count and permits
competitive-score skipping. `count_limit: -1` requests an exact count, even
when only a few documents are returned. An exact count visits every match,
which costs far more than finding the top documents for common terms.

`count_limit: -2` asks for a count that may be estimated, and costs little at
any scale. `found` is still exact when that is cheap: from index statistics,
when ranking visited every match, or when the matches are few enough to count.
For unfiltered prefix, wildcard, regex, term range and terms-in-set queries,
each segment without deletions also supplies an exact count when its indexed
`string` or `id` field has at most one distinct term per document. The count
reuses the accepted terms' document frequencies computed during ranking.
Otherwise each segment that ranking pruned counts a sample spread across its
documents and scales it up, within the bounds index statistics prove, and
`found_estimated: true` marks the result, which can be above or below the exact
count. When a sample is too thin to scale, a small filter lets the segment count
its matches exactly. Otherwise the segment reports the lower bound it knows.
`found_gte: true` marks a lower bound.

```http
POST /collections/books/_search

{"query": "title_t:the", "count_limit": -2}
```

```json
{"found": 1830000, "found_estimated": true, "docs": [...]}
```

The packed `estimate_count` [request flag](http-api.md#packed-request-flags)
asks the same of every list in its scope that leaves `count_limit` unset. On a
positive `count_limit: N` it permits an estimate of at least N where the count
would otherwise stop at N. An explicit `0` or `-1` overrides it, and `-2`
applies only to its own list.

A positive `count_limit: N` permits counting to stop at N. A relevance-ranked
list with varying scores may count apart from ranking: when metadata permits
more than N matches and counting has a bulk membership plan, an unscored pass
counts until more than N are found, and ranking skips competitively from its
first page. Otherwise one ranking pass holds competitive-score skipping until
N matches have been counted. A list with uniform scores holds competitive-score
skipping until N matches have been counted, or index statistics already prove
at least N matches. If counting stops before the end, `found` is N and
`found_gte: true` marks it as a lower bound. Otherwise the count is exact and `found_gte` is
omitted. An exact total is a valid answer even when it equals or exceeds N.
Metadata and already-resident membership can supply an exact count without a
counting pass.

```http
POST /collections/books/_search

{"query": "title_t:the", "count_limit": 10000}
```

```json
{"found": 10000, "found_gte": true, "docs": [...]}
```

Lists with `ops`, `collapse`, or `diversify`, field sorts, nested lists, and
`limit: 0` count-only requests retain exact counting for any nonzero
`count_limit`, except that a list with only facets can stop early for an
[open quote](query-reference.md#instant-query). Fusion also always supplies an exact count when requested.
Values below -2 are rejected.

For a count plus analytics with no documents at all, set `limit: 0`. No
document fields are loaded:

```http
POST /collections/books/_search

{
  "query": "title_t:dune",
  "limit": 0,
  "count_limit": -1,
  "ops": {
    "categories": {
      "field_facet": {
        "field": "category_s"
      }
    }
  }
}
```

```json
{
  "found": 3,
  "docs": [],
  "ops": {
    "categories": {
      "buckets": [
        {
          "val": "science-fiction",
          "count": 2
        },
        {
          "val": "classic",
          "count": 1
        }
      ]
    }
  }
}
```

### Minimum score

`min_score` drops documents whose query score is below the given value, the
same contract as Elasticsearch's top-level `min_score`. A dropped document is
not a match at all: it is absent from `docs`, from `found`, and from the
domain of every entry in `ops`, so facet counts and metrics describe only the
documents that passed. The score compared is the query's own score (filters
do not score), and it is computed even when the request sorts by fields or
does not return scores:

```http
POST /collections/books/_search

{
  "query": "title_t:dune",
  "min_score": 0.5,
  "count_limit": -1,
  "ops": {"categories": {"field_facet": {"field": "category_s"}}}
}
```

The value must be finite. A boundary score equal to `min_score` matches.
Scores depend on the corpus, so calibrate thresholds per collection. A
`min_score` on a fusion source applies to that source's ranked list before
fusion. Any query can carry its own cut-off through
[`rescore`](query-reference.md#rescore) `min_score`, and `knn` has a
similarity threshold of its own ([Vector search](vector-search.md#similarity-threshold)).

## Pinned results

Use `pins` on a `top_docs` list to promote documents by `id`. Pins belong to
the request. The index stores no pin settings. This example pins `42` in the
first available position and reserves position 2 for `7`.

```json
{
  "ops": {
    "q": {
      "domain": {"filter": ["tenant_s:shop", "stock_i:>0"]},
      "top_docs": {
        "query": "title_t:headphones",
        "pins": ["42", {"id": "7", "at": 2, "ignore": "selections"}],
        "count_limit": -1
      }
    }
  }
}
```

`at` starts at 1 and refers to the whole list. IDs can be strings or numbers.
Pins keep their places under any `sort`. Pins without `at` take the first
free positions in request order. A pin positioned past the end goes at the end.
The same ID or explicit position may appear only once in the request's list of
pins. Missing, deleted, and ineligible IDs leave their places free.

- By default a pin must pass the list's filters and facet selections.
- `ignore: "selections"` bypasses [selections](query-reference.md#selections):
  the `selected` values of facets, and list filters with `"selection": true`.
- `ignore: "filters"` bypasses all of the list's filters and selections.

The incoming `domain` and deletion state apply at every level. Put tenant and
stock constraints in `domain` so every returned pin satisfies them. Each facet
applies its own domain rules, including any `domain.query` that replaces the
inherited matches.

The list promotes each eligible document once, then applies `offset` and
`limit`. Pins can qualify even when they fall below `min_score`. A promoted
row has `_pinned_: true` and has score, sort, and match
values only if it matches the query. Pinning leaves query relaxation thresholds
based on organic matches. Counts and facets include eligible pins once. When
you request `found`, `found_pinned` counts only what the pins add to `found`,
including when `limit` is zero. Three pins that already match add zero.
Pins work with [field collapse](#collapsing-results).
Diversify, fusion sources, per-row lists, and lists inside buckets reject pins.

Set `explain_pins` to include a `pins` array in the first batch of the list,
including an empty page. With NDJSON it appears in the list's header.

```json
{"query":"title_t:jacket","filter":["color_s:blue"],"pins":[{"id":"42","at":17},7],"explain_pins":true}
```

If `42` is blue and `7` fails the filter, a response might include
`"pins":[{"id":"42","reserved":17},{"id":"7","dropped":"filter"}]`.
Results follow the order in which the pins were written. `at` gives the
actual one-based place before paging. `reserved` gives the planned place
for qualifying pins beyond the page or with `limit: 0`. A short list may
move the pin up.
Dropped pins report one of four reasons.

- `unavailable` means the ID is missing, deleted, or outside the incoming domain.
- `filter` means a list filter excluded the pin.
- `selection` means a selected facet value or a filter with `"selection": true` excluded it.
- `group` means another pin leads its group or collapse drops its missing key.

## Diversifying a document list

Use `diversify` to keep at most a fixed number of documents per key:

```json
{
  "query": "title_t:jacket",
  "sort": "price_i asc",
  "diversify": {"field": "product_id_s", "max_per_key": 2, "missing": "expand"},
  "limit": 10,
  "count_limit": -1,
  "fields": ["id", "price_i"]
}
```

This returns documents in the ordinary list order (sort values, then document
order), keeping each key's best `max_per_key` documents. The cap applies before
`offset`, so concatenating pages gives the same result as one large page.
`limit: -1` returns the entire capped list; `limit: 0` returns only requested
counts and operations. With `count_limit: -1`, `found` counts capped documents and
`found_groups` counts distinct eligible keys. Exact totals read every matching
key and retain per-key counts in request memory. Without totals, competitive
pruning remains available.

`field` accepts a field name or an exact tuple, for example
`["product_id_s", "shop_s"]`. It uses the same single-valued key types and
`missing` policies as collapse: `expand` gives each keyless document its own key,
`group` preserves each missing tuple component as null, and `drop` excludes that
row from the capped list and its counts. `max_per_key` must be positive.

Diversify produces ordinary document rows, without `_group_` metadata. It works
in facet buckets, in streaming responses and with `format=docs`. Ordinary `ops`
see the full query/filter match set, including rows excluded by the cap or by
`missing: drop`. Diversify does not change inherited facet count units; without
an enclosing collapse they default to documents. A child domain reset keeps
its enclosing bucket identities, as usual.

A fusion source can diversify its own ranked document window. Its capped heads
enter document fusion normally, and source windows never refill implicitly. With
document-unit kNN the cap applies to its selected document window, without
increasing `k`. Diversify does not establish a collapse scope for group-unit kNN;
that unit still requires an enclosing collapse. Where one exists, it selects its
group witnesses first and diversify independently caps those documents.

`collapse` and `diversify` cannot appear on the same list. Use collapse for one
row per group with group metadata and operations; use diversify for a capped
document list. MMR, windowed caps and soft caps are not implemented.

## Collapsing results

Use `collapse` to return one document per distinct key, such as one result
per product when several matching documents describe the same product.
Groups rank by their best matching document according to `sort`, or by
score when no sort is specified. That member is displayed unless `head_sort`
selects another member. For example:

```json
{
  "query": "title_t:jacket",
  "collapse": "product_id_s",
  "sort": "price_i asc",
  "limit": 2,
  "count_limit": -1,
  "fields": ["id", "title_t", "price_i"]
}
```

If five matching documents describe three products, a response might be:

```json
{
  "found": 3,
  "found_docs": 5,
  "docs": [
    {"id": "a", "title_t": "Rain jacket", "price_i": 49, "_group_": {"val": "P17"}},
    {"id": "c", "title_t": "Winter jacket", "price_i": 89, "_group_": {"val": "P23"}}
  ]
}
```

`limit` and `offset` count groups. With `count_limit: -1`, `found` is the
exact number of groups and `found_docs` is the number of eligible matching
documents, both before paging. `limit: 0` returns totals without documents;
`limit: -1` returns every group. Exact totals require examining all matching
keys. Returning all groups or paging deeply also requires keeping more group
heads in memory. Without totals, Luxir can skip documents whose ranking
cannot reach the requested page.

With `pins`, the first eligible pin in request order leads its group and takes
one position in the collapsed list. The group's organic head gives up that
position, and later pins for the same key are dropped. A missing key follows
the collapse policy. `expand` gives the pin a singleton group, `group` uses the
shared missing-key group, and `drop` omits the pin. With `explain_pins`, a pin
dropped by collapse reports `"dropped":"group"`.

Counts are over the union of organic matches and the leading pinned documents,
before paging and after applying the missing policy. `found` counts distinct
groups. `found_docs` counts distinct documents. `found_pinned` counts only
groups the pins add to `found`. A pin can add a document to `found_docs`
while leaving `found` unchanged if its group already has a match. List facets
include these pinned documents on their inherited routes and use their usual
count unit. Pinned collapse supports the list sort and ordinary facet ops.
`collapse.head_sort`, `collapse.sort`, `collapse.get_count`, and `collapse.ops`
are rejected on a pinned list.

To order groups by their metrics, use `collapse.sort`. Its clauses name
metric operations in `collapse.ops`, in priority order:

```json
{
  "query": "title_t:jacket",
  "sort": "score desc",
  "get_scores": true,
  "collapse": {
    "field": "product_s",
    "sort": ["from_price asc", "average_rating desc"],
    "ops": {
      "from_price": "min(price_f)",
      "average_rating": "avg(rating_i)"
    }
  },
  "limit": 10
}
```

Each metric folds the group's eligible matching documents. Missing or failed
metric values sort last in either direction; equal values continue to the
next clause. Groups still tied follow their best member under the list's
`sort`, then that member's document order. The displayed member is unchanged:
it follows `head_sort`, defaulting to the list sort. With `get_scores: true`,
`_group_.rank` contains the typed metric values in clause order, including
nulls; the row's `_score_` remains its own relevance score.

Metric order is exhaustive: every eligible group is accumulated before
paging, even for a small `limit`. `offset`, `limit`, and `found` count groups;
`limit: 0` returns requested totals without rows. Memory grows with all
matching groups and metric states, and exceeding the request budget fails
the request. Page member counts, display heads, operations and domain resets
then run on the selected page as usual.

Sort clauses must name metrics in `collapse.ops`. Sort metrics with their
own `domain` override are currently unsupported; other page operations may
reset their domains normally. Metric-ordered lists also work beneath facet
and group buckets and in `Fusion.ops`; Fusion itself has no collapse order.
With group-unit kNN, kNN first selects its candidate groups and their scored
witnesses, then the metrics order those witnesses' groups. Metric ordering
does not enlarge the kNN window.

To display a different member while keeping the group's rank, set
`collapse.head_sort`. It accepts the same clauses and expressions as `sort`,
with document order resolving ties. For example, rank products by relevance
and show their cheapest matching variant:

```json
{
  "query": "title_t:jacket",
  "get_scores": true,
  "collapse": {
    "field": "product_id_s",
    "head_sort": ["price_i asc", "id asc"],
    "get_count": true
  },
  "fields": ["id", "price_i"],
  "limit": 10
}
```

`collapse.get_count` adds `_group_.count`, the number of members in each
returned group. This differs from the list's `count_limit: -1`, which returns
totals before paging. When `head_sort` picks another member and `get_scores`
is true, `_group_.rank` contains the group's original sort values as a typed
array in clause order. The row's `_score_` is the displayed member's own score.
Omitting `head_sort` displays the ranking member and omits `_group_.rank`.

Use `collapse.ops` for operations on each returned group's matching members.
The results appear by name inside `_group_`, alongside `val`, `count` and
`rank`. For example:

```json
"collapse": {
  "field": "product_id_s",
  "ops": {
    "from_price": "min(price_i)",
    "variants": {"top_docs": {"sort": "price_i asc", "limit": 3}},
    "swatches": {"field_facet": {"field": "color_s", "limit": -1}}
  }
}
```

Group operations support the same metrics, facets, nested operations and
`top_docs` as [facet bucket operations](faceting.md). Facets inside a group
count documents by default, including nested facets; `count_distinct` can
request another measure explicitly. An omitted child `top_docs.query` selects
all members without relevance scores. Repeat the query in that child to rank
members by relevance; the owning list's scores are not inherited. A child
`knn.unit: "groups"` and explicit `count_unit: "groups"` resolve to the
nearest enclosing collapse, including within one of its group buckets.
Within one group these yield its best member and a count of one where it
has members; the default facet unit inside a group remains documents.

The names `val`, `count`, `rank`, `singleton` and `missing` are reserved in
both group and facet bucket operations.

A child `domain` can search beyond the members that matched the list. For
example, this returns every in-stock color of each page product, even when
the list query matched only one color:

```json
"collapse": {
  "field": "product_s",
  "ops": {
    "swatches": {
      "field_facet": {"field": "color_s", "limit": -1},
      "domain": {"query": {"all": true}, "filter": ["stock_i:>0"]}
    }
  }
}
```

The reset keeps the group's key, including tuple null components or an
expanded singleton's document identity, and every enclosing facet bucket.
It drops the matching queries above it. Set `apply_parent_filters: true` to
also keep the owning list's routed filters; this requires `domain.query`.
Without `domain.query`, extra `domain.filter` clauses only narrow the
ordinary member domain. See [bucket domain resets](faceting.md#bucket-domain-resets)
for nesting. A reset below a kNN query-facet bucket re-evaluates its window
in the reset scope, so child membership may differ from the parent's count;
nested selections run outer to inner.

Without a reset, members come from this list's matching documents, including
its filters and deletes. For kNN, only documents admitted into that query's candidate window
are members; enrichment does not run another neighbor search or find the
other indexed documents with the same key. In group-unit kNN the window
contains one witness per group, so every returned member count is one.

Counts and head selection run only for groups on the returned page. Indexed
keys can look up those groups directly; other keys or selective matches may
require walking the matching documents. Cost grows with the page and its
members. A request using only `collapse` performs no enrichment pass. Each
streaming batch includes complete group metadata and operation results for its rows.

A key field uses value binding and must be single-valued. Supported types
are STRING or ID with an index and column, INT (signed 64-bit), DECIMAL, IP,
BOOLEAN, and DATE with a column. Use an object to group by a tuple of fields:

```json
"collapse": {"field": ["shop_s", "product_i"], "missing": "group"}
```

`missing` controls documents with any missing key component:

- `expand` (the default) gives each such document its own group.
- `group` treats each missing component as null and keeps present components,
  so `["shop-A", null]` and `["shop-B", null]` are different groups.
- `drop` excludes such documents, including from `found_docs`.

Each returned document has `_group_`: `{"val":"P17"}` for one field,
`{"val":["shop-A",null]}` for a tuple, or
`{"val":null,"singleton":true}` for a document grouped separately by
`expand`. String keys use indexed values; date keys use epoch values in the field's unit (`ms` or `ns`).
Groups tied on all sort values follow their best member's document order,
including documents grouped separately by `expand`. The best member within a
group uses the same sort and document tiebreak. With the default
`head_sort`, a collapsed list is the ordinary sorted list with later
documents of the same key removed, before
applying offset and limit. To order tied groups by key, add an explicit sort
clause on the key field, for example `"sort": ["score desc", "product_s asc"]`.

For hybrid retrieval, `fusion.collapse` applies this same best-member rule
after document fusion. Its counts, display heads and group operations use the
source-window union. Sources may also collapse independently for diversity;
only their head documents enter fusion. For example:

```json
{"ops":{"hybrid":{"fusion":{
  "rrf":{},
  "sources":{"text":{"query":"title_t:jacket","collapse":"product_s","limit":100}},
  "collapse":{"field":"product_s","get_count":true},
  "limit":10,"count_limit":-1
}}}}
```

Fusion heads retain their own fused document scores, while `_group_.rank`
holds the best member's fused score. Group metric sort on fusion is currently
rejected. See [hybrid search](vector-search.md#hybrid-search) for source
options, evidence domains and resets.

For vector retrieval, set `knn.unit: "groups"` to select `k` nearest groups
before list paging. The default `docs` unit selects `k` documents and can
underfill after collapse. `refine_candidates` counts candidate documents in
both units; group search limits each group's share before rescoring several
members and selecting its best. Each selected group contributes one scored witness
to the query's match set; child operations see those witnesses. See
[Nearest groups](vector-search.md#nearest-groups) for exact/ANN behavior and
underfill diagnostics. Wrapping the kNN node in boolean or rescore queries
does not change its unit, and list offset/limit do not enlarge its window.

Streaming batches preserve the association between each document and its
group. The protobuf `DocList.groups` table contains typed keys aligned with
the returned rows. With `format=docs`, every document includes `_group_` and
the `_header_` includes requested totals.

The URL parameter `collapse=<field>` replaces the `q` operation's collapse
specification with that field. `explain=request` shows the canonical object
form. See [Limits](#limits) for unsupported combinations.

Facets under the list count distinct groups in their own routed
document domains by default. `count_unit: "docs"` restores document counts;
expression metrics remain document-weighted. See
[Counting groups and distinct keys](faceting.md#counting-groups-and-distinct-keys)
for nested facets, selections, independent distinct keys, and memory costs.

A `fusion` in the list's ordinary `ops` ranks matching documents, including
members omitted from the collapsed page. Fusion's sources and result remain
document lists; the enclosing collapse does not group Fusion's ranking:

```json
{
  "query": "title_t:jacket",
  "collapse": "product_s",
  "limit": 10,
  "ops": {
    "recent": {
      "fusion": {
        "rrf": {},
        "sources": {"newest": {"sort": "created_dt desc", "limit": 50}},
        "limit": 5
      }
    }
  }
}
```

Collapsed child lists also work [inside facet buckets](faceting.md#top-documents-per-bucket)
and [in Fusion's operations](vector-search.md#hybrid-search). Each
child uses its own key and sort over the documents its parent supplies.

## Named settings

After storing [search settings](schema.md#search-settings) called `shop`, send
their name with the visitor's text and choices. A list inside a named list can
name settings too. Luxir resolves the inner list first, then uses its result
when merging the outer list. A fusion source can also name settings.

```http
POST /collections/products/_search

{
  "settings": "shop",
  "query": {"instant_query": {"q": "red cou"}},
  "filter": [{"query": "price_f:<1000", "selection": true}]
}
```

The price is the visitor's choice, so it is marked as a
[selection](query-reference.md#selections).

Values you send override stored values. Objects merge member by member, and
maps merge by key. New keys follow the stored keys in request order. A nonempty
array replaces the stored array. `flags` is the one list whose individual
settings merge. The filters of a list or fusion add up, with the stored filters
first. Explicit `false`, zero, and `document_format: "default"` override stored
values. An empty box `q` clears its text, an empty `analyzer` uses the
field's analyzer, and an empty `pre_tag` or `post_tag` of a highlight removes
that tag. Other empty strings leave stored values in place.

A `qualifiers` array is shorthand for a map whose entries have no settings of
their own. The array adds names and keeps the settings of any names already
there. Plugin parameter maps merge by key. Each supplied parameter
replaces the entire value of that key.

| Stored | Sent | Result |
|---|---|---|
| `"filter": ["in_stock_b:true"]` | `"filter": ["price_f:<1000"]` | Both filters, in that order. This also applies to fusion filters. |
| An `instant_query` with fields | An `instant_query` with text | One box with the stored fields and the new text. Two `simple_query` boxes merge the same way. |
| A box | A different query kind, or a box with a sibling `boost` | The sent query replaces the whole stored query. A sibling `boost` wraps the box in a boost query. Queries outside a list's own `query` also replace the stored value whole. |
| `"typos": [3, 6]` | `"typos": false` | Typos are off. An on setting sent over off starts with fresh tuning. This also applies to `relax`, `prefix`, and `proximity`. |
| `"synonyms": ["products"]` | `"synonyms": []` | No synonyms. |
| Query facet buckets `sale`, `new` | Buckets `sale`, `used` | `sale` takes the sent query, `new` keeps its query, and `used` comes last. |
| An operation with date and count flags | The same kind of operation with a date flag | The date flag changes and the count flag carries over. A different operation kind or plugin name replaces the operation. |

Of two members that exclude each other, the one you send takes the place of
the stored one: `collapse` and `diversify`, the highlight format `parts` and
the tags, `count_unit` and `count_distinct`, and `replay` and the other members
of a domain. If the merged list is invalid for any other reason, the search
returns the usual error, and the message names the settings. For example,
`pins` cannot be used with a stored `diversify`, so send
`"unset": ["/diversify"]` with them.

`unset` removes stored members before the merge:

| Path | Removes |
|---|---|
| `/filter` | A member of the list. `/query` removes any query. |
| `/query/instant_query/relax` | A member of the search box. |
| `/ops/related` | One operation. In a box, `/query/instant_query/qualifiers/brand` removes one qualifier. |

**To replace something instead of merging it, remove it and send it:**

```json
{
  "settings": "shop",
  "unset": ["/ops/related"],
  "ops": {"related": {"top_docs": {"query": "brand_s:acme", "limit": 3}}}
}
```

Paths go no deeper than that, and they refer to the entry that `settings` names
on the same list. In a key, write `~1` for a slash and `~0` for a tilde.

The search runs as if you had sent the merged request. Use
[`?explain=resolved`](http-api.md#explain-modes) to see that request. Use
`?explain=request` to see the request with its settings name and unset paths.

## One request, several results

Add `ops` beside the query when the response should include analytics as well
as documents. Each operation sees every document the query and its filters
match, regardless of `limit`, and every operation runs over the same
consistent view of the index:

```http
POST /collections/books/_search

{
  "query": "title_t:dune",
  "filter": ["stock_i:>0"],
  "limit": 10,
  "count_limit": -1,
  "fields": ["id","title_t","price_f"],
  "ops": {
    "categories": {
      "field_facet": {"field":"category_s","limit":10}
    },
    "average_price": "avg(price_f)"
  }
}
```

```json
{
  "found": 42,
  "docs": [
    {
      "id": "b1",
      "title_t": "Dune",
      "price_f": 9.99
    }
  ],
  "ops": {
    "categories": {
      "buckets": [
        {
          "val": "science-fiction",
          "count": 31
        },
        {
          "val": "classic",
          "count": 11
        }
      ]
    },
    "average_price": 11.72
  }
}
```

With root query shorthand, `found` and `docs` appear in the HTTP envelope;
the query's sub-operation results appear under `ops` by name. Expression metrics fold `avg`,
`sum`, `min`, or `max` over value expressions and ignore missing document
values. Integer results stay integers; averages and floating-point results are
doubles. These four aggregates render as `null` in JSON for an empty domain.

One request returned the documents, the facet counts for a sidebar, and the
total for a header. See [Faceting](faceting.md) for
terms, range, date, nested, and per-bucket operations, and
[Vector Search](vector-search.md#hybrid-search) for a fusion operation
that ranks several sources and carries facets of its own.

For an interactive sidebar, put the user's choices in each facet's
[`selected`](faceting.md#easy-multi-select-with-selected) array. Luxir builds
the selection filters and keeps alternatives visible for multi-select
automatically.

## Query forms

Every query type, `knn` included, is a node that can appear under boolean
clauses, filters, fusion sources, or another query wrapper.

| Query | Example | Notes |
|---|---|---|
| Match all | `{"all":true}` | Constant-scoring all-documents query. |
| Match | `{"match":{"title_t":"kings"}}` | Analyzes text; the object shown is sugar for explicit `field` and `val`. |
| Exact membership | `{"any_of":{"field":"category_s","values":["classic","fiction"]}}` | Whole values; expression form `category_s:=(classic, fiction)`. |
| Exists | `{"exists":{"field":"year_i"}}` | Supplied value exists; expression shorthand is `year_i:*`. |
| Phrase | `{"phrase":{"field":"title_t","text":"way of kings","slop":0}}` | Position-aware; see the [query language](query-language.md#terms-and-phrases) for slop semantics. |
| Range | `{"range":{"field":"year_i","gte":1960,"lt":1970}}` | Numeric, date, string, ID, or text term ranges. |
| Prefix | `{"prefix":{"field":"title_t","prefix":"king"}}` | Term prefix, not a general wildcard. |
| Fuzzy | `{"fuzzy":{"field":"author_s","term":"Sandersen","fuzziness":"AUTO"}}` | Closest-term rewrite in code points with transpositions; `max_expansions` defaults to `50`. |
| Boolean | `{"boolean":{"required":[...],"filter":[...],"optional":[...],"prohibited":[...],"min_match":1}}` | Uniform composition of scoring and non-scoring clauses. |
| Constant score | `{"constant_score":{"query":...,"score":1.0}}` | Replaces child scores without changing its match set. |
| Boost | `{"boost":{"query":...,"boost":2.0}}` | Multiplies child scores. A numeric `boost` sibling is input sugar. |
| Simple query | `{"simple_query":{"q":"dune | messiah","fields":["title_t"]}}` | Never-failing syntax for raw search-box input. |
| Instant query | `{"instant_query":{"q":"blaed runer","fields":["title_t","cast_t"]}}` | The same syntax for results while someone types: needs every word, and tolerates typos. See [Instant query](query-reference.md#instant-query). |
| Multi-match | `{"multi_match":{"text":"dune","fields":["title_t^2","description_t"]}}` | `combined` (default) uses BM25F within TEXT analyzer groups; non-TEXT matches form singleton groups. `per_field` weights each match or phrase score. `tie` defaults to `1` (sum); field patterns expand to at most `64` physical targets. |
| Disjunction max | `{"dis_max":{"queries":[{"match":{"title_t":"dune"}},{"match":{"description_t":"dune"}}],"tie":0.3}}` | Best matching query score plus `tie` times the other scores. Default `tie: 0` keeps the best; `tie: 1` is a boolean disjunction. Duplicates contribute separately. |
| Expression | `"title_t:dune AND year_i:>=1965"` | Strict developer syntax with exact parse errors and safe `$vars`. |
| kNN | `{"knn":{"field":"embedding_v","query":[...],"k":20}}` | Exact or ANN vector search; see [Vector Search](vector-search.md). |
| Sparse | `{"sparse":{"field":"splade","query":{"apple":1.42}}}` | Dot-product search over a `sparse_vector` field (`query` map or `indices`/`values` arrays); see [Sparse vector](query-reference.md#sparse-vector). |
| Rank feature | `{"rank_feature":{"field":"signals","dimension":"pagerank"}}` | A saturation, log, or sigmoid function of one `sparse_vector` dimension's weight; see [Rank feature](query-reference.md#rank-feature). |
| Geo box | `{"geo_box":{"field":"location","min_lat":40,"max_lat":42,"min_lon":-75,"max_lon":-72}}` | Inclusive box, including dateline-crossing boxes. |
| Geo distance | `{"geo_distance":{"field":"location","lat":40.71,"lon":-74.01,"radius_meters":5000}}` | Inclusive great-circle radius. |
| Geo polygon | `{"geo_polygon":{"field":"location","polygons":[{"points":[{"lat":40,"lon":-75},{"lat":42,"lon":-75},{"lat":42,"lon":-72}]}]}}` | Union of polygons, each with optional `holes`; no dateline crossing. |

`match` accepts `operator: "and"` or a numeric `min_match` when analysis
produces several terms. Boolean `optional` clauses rank but do not constrain a
query that already has `required` or `filter` clauses unless `min_match` is set.

There are two syntaxes for text queries. Text a person typed goes through
[`simple_query`](query-reference.md#simple-query) or
[`instant_query`](query-reference.md#instant-query), which never fail to
parse. Text your application authored uses the strict
[query language](query-language.md), which reports parse errors with a byte
offset; its `$vars` are substituted as values rather than syntax, so user
input cannot inject operators. The
[structured query reference](query-reference.md) documents every field and
default.

### Field bindings

A bare field name selects a representation by operation: text operations
(match, multi-match, phrase, prefix, fuzzy, simple query, expression terms) use the
field's `search` binding, and value operations (`any_of`, ranges, facets,
sorts, metrics) use its `value` binding. `f__label` selects a variant
exactly and `f__self` forces the primary. The rules live in
[Schema: default bindings for variants](schema.md#default-bindings-for-variants).

The [author example](documents.md#field-variants) shows word search and
whole-name facets using `author_name`. To retrieve specific representations,
name their selectors in `fields`. This request returns the first Asher book:

```http
POST /collections/authors/_search

{
  "query": "author_name:Asher",
  "fields": ["title_t", "author_name", "author_name__s", "author_name__self"],
  "count_limit": -1,
  "sort": ["author_name", "id"],
  "limit": 1
}
```

```json
{
  "found": 3,
  "docs": [
    {
      "title_t": "Gridlinked",
      "author_name": "Neal Asher",
      "author_name__s": "Neal Asher",
      "author_name__self": "Neal Asher"
    }
  ]
}
```

For an exact whole-author filter, use `any_of`:

```http
POST /collections/authors/_search

{
  "query": {
    "all": true
  },
  "fields": ["id"],
  "count_limit": -1,
  "filter": [
    {
      "any_of": {
        "field": "author_name",
        "values": ["Neal Asher"]
      }
    }
  ],
  "sort": "id"
}
```

This returns Asher's three books (`b1`, `b2`, and `b4`). A `match` filter for
`Neal` analyzes text and returns all six books. `any_of` on a TEXT
representation is exact token membership: `author_name__self` with `"Neal!"`
looks up the single analyzed term `neal`. See
[`any_of`](query-reference.md#exact-membership-any_of) for the full rules.

## Sorting

Sort by a column field, the query score, or an expression over both:

```http
POST /collections/books/_search

{"query": {"all":true}, "sort": "year_i desc", "fields": ["id","title_t","year_i"]}
```

```json
{
  "docs": [
    {
      "id": "b4",
      "title_t": "Neuromancer",
      "year_i": 1984
    },
    {
      "id": "b3",
      "title_t": "Children of Dune",
      "year_i": 1976
    },
    {
      "id": "b2",
      "title_t": "Dune Messiah",
      "year_i": 1969
    },
    {
      "id": "b1",
      "title_t": "Dune",
      "year_i": 1965
    }
  ]
}
```

`sort` takes one clause or a list of clauses, so `["category_s", "year_i desc"]`
sorts by category and then by year within it. A clause is a string, `expr`,
`expr asc`, or `expr desc`, or an object with the same `expr` and `dir` plus
the `missing` and `mode` options below. The expression is a bare field name or a
numeric value expression, which can read the request's
[variables](query-language.md#variables):

```json
{
  "sort": "popularity_i + score * $weight desc",
  "vars": {"weight": 0.25}
}
```

An omitted direction is descending for `score` (also spelled `_score_`) and
ascending for everything else. `_docid_` sorts by reader-local
`(segment, docid)` order, and after all explicit keys tie, that order is the
final deterministic tiebreak. `_missing_`, `_typos_` and `_spacing_` say
[how closely](#match-keys) a document has the text of an `instant_query` or
`simple_query`. An `instant_query` puts the first two in front of
[most sorts](#match-keys) that name none.
Documents missing the sort value sort last under
both directions unless the clause sets `missing`. Responses and
`?explain=request` show the canonical list-of-objects form.

### Missing values and multi-valued fields

Sort clause objects accept the Elasticsearch `missing` and `mode` options:

```json
{
  "sort": [
    {"field": "price_i", "dir": "asc", "missing": "_first"},
    {"field": "sizes_is", "dir": "desc", "mode": "avg", "missing": 0}
  ]
}
```

| Option | Values |
|---|---|
| `missing` | `"_last"` (default) or `"_first"` places documents without a sort value at that end under either direction. Any other value is a literal those documents sort as, coerced like a query literal: a number for numeric fields and expressions, an ISO-8601 string or epoch millis for DATE fields, an address for IP fields, and a string for STRING and ID fields. A literal ties with documents holding the same value; index order breaks the tie. |
| `mode` | Which value of a multi-valued field keys the document: `min`, `max`, `sum`, `avg`, or `median`. Unset is `min` ascending and `max` descending. |

`sum`, `avg`, and `median` require a numeric or DATE value (`sum` rejects
DATE); on a STRING or ID field they are a request error. `median` of an even
count is the mean of the two middle values, and `avg` and `median` sort as
doubles. A missing or empty array is missing for every mode. A mode applies to
a single-valued field as a no-op, and an array-valued expression such as
`sizes_is * 2` takes a mode the way a bare field does; a scalar expression
ignores it. `score`, `_docid_` and the [match keys](#match-keys) have one value
per document and reject both options. A `min` or `max` mode keeps the direct column sort; `sum`, `avg`, and
`median` over a multi-valued field sort through the expression path, exactly
as `sum(sizes_is)` would. A STRING literal is compared as written, without the
field's normalizer. Facet bucket sorts and `collapse.sort` metric orders reject
both options. A `missing` literal on an expression whose value is a DATE or
DECIMAL (for example `when_dt + 1` or `max(price, price)` on a DECIMAL `price`)
is a request error; use
`"_first"` or `"_last"` there, or sort the bare field. A request that sets
`collapse.sort` rejects a STRING or ID `missing` literal in its document sort,
because each group's best member would retain a copy of the term; numeric
literals and `"_first"`/`"_last"` work there. A collapse group's `_group_.rank` value
and a document's `_sort_` value for a sort key are null when the document has
no value for it, even when the clause sets a `missing` literal.

### Sort expressions in detail

Value expressions support numeric constants, `$name` values from the request's
`vars`, the reserved `score` leaf, parentheses, and normal arithmetic
precedence: `*` and `/` bind more tightly than `+` and `-`, and unary `-` binds
to its following value. The function spellings remain available:

- Arithmetic: `add`, `sub`, `mul`, and `div`.
- Defaults: `def(value, fallback)` substitutes only when `value` is missing.
- Unary math: `neg`, `abs`, `sqrt`, `log`, `log1p`, `floor`, and `exp`.
  `pow(base, exponent)` always returns a double.
- Comparisons: `<`, `<=`, `>`, `>=`, `==`, and `!=` (function spellings `lt`,
  `lte`, `gt`, `gte`, `eq`, `ne`) return 1 or 0 and do not chain. Logical
  `&&`, `||`, and `!` (`and`, `or`, `not`) treat any nonzero value as true and
  return 1 or 0; `&&` and `||` evaluate their right side only when the left
  side does not decide the result. Operands must be scalars.
- Conditionals: `cond ? then : else`, or `if(cond, then, else)`, evaluates
  only the selected branch, so `x_i > 0 ? log(x_i) : 0` is safe for
  non-positive values. Both branches must be numbers or both DATE values.
  Bucket expressions also support comparisons, logical operators, and `if`/`?:`:
  `sum(x_i) > 0 ? log(sum(x_i)) : 0` returns zero for a negative sum.
  Failures in an unselected branch do not affect the result. Bucket scalar
  evaluation is eager, so this selection does not skip aggregate collection;
  collection-level failures still fail the expression.
- `random()` returns a per-document number in `[0, 1)` from a fresh seed for
  each request. `random(seed, key)` is deterministic, like Elasticsearch
  `random_score` with `seed` and `field`: the seed is an integer constant and
  the key a single-valued numeric column such as `id_i`, so a document keeps
  its value across merges. A document without the key is missing. Equal keys
  get equal values, with float keys compared as exact queries compare them
  (`-0.0` and `0.0` differ), and distinct keys can tie (the value has 24
  random bits).
  `random(seed)` alone is rejected, because document positions change when
  segments merge.
- `geo_distance(field, lat, lon)` is the haversine distance in meters from a
  point to each value of a GEO_POINT field, the same distance `geo_distance`
  queries use.
- Decay functions `gauss_decay`, `exp_decay`, and `linear_decay` (see
  [Decay functions](#decay-functions)).
- Multi-valued reducers: `min`, `max`, `avg`, `sum`, `median`, and `count`. Missing or
  empty arrays reduce to missing except for `count`, which returns zero (and
  one or zero for a present or missing scalar). `count` also takes STRING, ID
  and GEO_POINT fields; for STRING and ID, indexed or column-only, it counts a
  document's stored values without reading them. It is the only function that
  takes a STRING or ID field inside an expression. The aggregate
  `value_count(tags_ss)` counts the values in a bucket like Elasticsearch
  `value_count`, without evaluating `count` per document; it equals
  `sum(count(tags_ss))`, which runs on the same native path (see
  [expression metrics](faceting.md#expression-metrics)). Integers
  add exactly. A `sum` that overflows makes that document's value missing,
  and a floating `avg` that overflows double is an evaluation error; `sum`
  rejects DATE arrays. A composed array-valued root must use an explicit
  reducer. The two-argument
  `min` and `max` compare scalars, which is useful for clamping.

Field names use the value binding. Numeric, date, string, and ID fields of
the current view keep the direct column-sort path. Use `col("name")` when a
field name is reserved or is not an identifier. To sort analyzed text, use a
string variant.

A dotted name below the current view, such as `answers.date`, reads an array
of values from all its owned descendant rows. Multi-valued child fields are
flattened into that array. Use a reducer in scalar positions, for example
`max(answers.date)` as a sort key or `sum(max(items.price))` as a bucket metric.
No descendant values means missing (`count` returns zero). Names stay relative
to the view, and upward names are not accepted in expressions. See
[Reducers over child values](nested.md#reducers-over-child-values).

A bare multi-valued field sorts by its smallest value ascending and its
largest value descending unless the clause sets `mode`. Multi-valued field
sorting and per-document reducers follow the field's
[multi-valued mode](schema.md#multi-valued-modes): a set reads either edge
directly, while an array scans each document's values.

Integer-only addition, subtraction, and multiplication stay int64; a double
operand promotes that operation to double, and division always returns double.
A zero denominator makes that value missing rather than failing the request;
`def(value, fallback)` opts it back in. For an array division only the
zero-denominator elements are absent, and reducers use the quotients that are
present. Array arithmetic permits scalar broadcasting but does not implicitly
zip two arrays. A NaN read from a stored column is missing; stored infinities
remain values, including for `min` and `max`; a non-finite result produced by
arithmetic, an invalid math domain, or int64 overflow is an evaluation error.

DATE values keep their unit (`ms` or `ns`) through `def`, `min`, `max`, `avg`,
and DATE plus or minus a number. Numeric offsets and `def` fallbacks use that
unit. DATE minus DATE produces a number in the operands' common unit. Combining
ms/ns DATE operands converts the ms operand to ns before the operation; any
DATE result then uses ns. See [date expressions](dates.md#value-expressions-and-aggregates)
for conversion overflow behavior.
Multiplication, division, unary minus, and unary math such as `floor` demote a
DATE to a number (`floor(when_dt / 86400000)` is an epoch-day number); adding
two DATE values or subtracting a DATE from a number is rejected.

A missing operand makes a comparison, logical operator, or condition
missing; `def()` chooses a fallback.

A rescore expression must produce a finite value for every matched document.
Handle missing values with `def()` or exclude them with an `exists()` child
query.

More operators and functions are in [Value expressions](value-expressions.md):
the bitwise operators and `%`, trigonometry and rounding, calendar parts of dates
(`year(d)`, `day_of_week(d)`), coordinates and distances between places,
hashing for consistent sampling, `let` variables, `$name` request variables,
`_score` as an alias of `score`, and typed field components such as `loc.lat`
and `ts.year`.

### Decay functions

`gauss_decay`, `exp_decay`, and `linear_decay` follow Elasticsearch's
`function_score` decay functions. Each takes a value, an `origin`, a `scale`,
and optionally an `offset` (default 0), a `decay` (default 0.5), and the score of
a `missing` value (default 1):

```
gauss_decay(value, origin, scale, offset, decay, missing)
exp_decay(value, origin, scale, offset, decay, missing)
linear_decay(value, origin, scale, offset, decay, missing)
```

With `d = max(0, |value - origin| - offset)`, the score is `decay` at
distance `scale` beyond the offset and 1 within it:

| Function | Score |
|---|---|
| `gauss_decay` | `exp(ln(decay) * (d / scale)^2)` |
| `exp_decay` | `exp(ln(decay) * d / scale)` |
| `linear_decay` | `max(0, 1 - d * (1 - decay) / scale)` |

The value is a numeric or DATE scalar or array, or a `geo_distance(...)`
result. DATE parameters use the value's native unit: epoch units for origin,
and the same unit for scale and offset. A value combining ms and ns DATE
operands uses ns. Geo distances use meters.

Only closest-value reduction is supported (Elasticsearch's default
`multi_value_mode` of `min`). Missing inputs, empty arrays, and arrays with
only missing values score `missing`: 1 as in Elasticsearch, or 0 where a document
without a value should get no boost. NaN is missing; an infinite distance scores 0.
The parameters must be finite constant expressions, including literals and `$name`
values. Scale is positive, offset non-negative, decay strictly between 0 and 1, and
`missing` from 0 to 1. `exp(x)` is the mathematical exponential function.

Combine decays with the query score in a [rescore](query-reference.md#rescore)
expression. This is the Elasticsearch request
`{"function_score": {"query": ..., "functions": [{"gauss": {"published_dt":
{"origin": "now", "scale": "7d"}}}, {"gauss": {"location": {"origin":
"40.7,-74.0", "scale": "2km"}}}], "boost_mode": "multiply"}}`:

```json
{
  "rescore": {
    "query": {"match": {"title_t": "pizza"}},
    "expr": "score * gauss_decay(published_dt, 1767225600000, 604800000) * gauss_decay(geo_distance(location, 40.7, -74.0), 0, 2000)"
  }
}
```

Elasticsearch's `function_score` maps onto value expressions as follows:

| Elasticsearch | Value expression |
|---|---|
| `gauss`, `exp`, `linear` decay | `gauss_decay(...)`, `exp_decay(...)`, `linear_decay(...)`; `geo_distance(...)` for geo fields |
| `field_value_factor` | `def(field, missing) * factor` inside the modifier: `sqrt(...)`, `pow(..., 2)`, or `log(...) / log(10)` for the base-10 `log` |
| `rank_feature` query | the [`rank_feature`](query-reference.md#rank-feature) query on a `sparse_vector` dimension, or the same function of a numeric column in an expression |
| `random_score` with `seed` and `field` | `random(seed, key)` with a scalar numeric column key |
| `script_score` | the expression itself, with `?:`, comparisons, `exp`, and `pow` |
| `weight`, `boost_mode`, `score_mode` | arithmetic over `score` and the function terms, `min`, `max` |
| `filter` on a function | `cond ? f : 1` when the filter is expressible as a column predicate |

## Field retrieval and result shape

`fields` projects stored or column-backed values into each hit. HTTP defaults
to row documents: a document without a requested field omits the key rather
than returning `null`. Set `document_format: "columns"`
when consumers prefer every requested key in every row, with missing cells
rendered as `null`. That holds for named fields; a field returned by an empty
or wildcard `fields` selector is left out of a batch in which no document has
a value. `document_format: "adaptive"` picks per batch and field
whichever placement encodes the batch more compactly: sparse fields as row
keys, dense ones as columns (see [column placement](grpc.md#column-placement)).
`columns` and `adaptive` are rejected with `format=docs`.

With no `fields`, every retrievable logical field comes back: stored text,
string, numeric, date, geo point, and `id` values, discovered from the index itself (so
dynamic suffix fields appear under their concrete names), `id` first and the
rest in name order. Vector fields and engine fields such as `_version_` are
returned only when named. A `fields` entry containing `*` is a wildcard
pattern (`"attr_*"`, `"*_s"`, `"t*s"`) that expands through the same
discovery. Discovered fields follow `document_format` like named ones, except
that under `columns` a discovered field with no value in a batch is left out
of that batch, while a named column is always present. A field both named
and matched by a pattern is returned once, so `"fields": ["id", "*"]` returns
`id` and everything else. `_score_` is requested explicitly (`get_scores`)
and is a column except under `rows`. `_sort_`, returned only when named in
`fields`, is each document's values under the list's `sort`: an array with
one value per clause (the score alone for a list ranked by score, a fused
list included) and per [match key](#match-keys) that was put in front, so a client can inspect or page by the keys. A document
without a value for a clause has `null` there, even when the clause sets a
`missing` literal (the literal only places the document in the order). A
multi-valued field gives the value the document ranked by: the clause's
`mode` (`min`, `max`, or the `sum`, `avg`, or `median` it reduced to), by
default the smallest ascending and the largest descending. Dates and other
typed values render as in `_group_.rank`.
Under collapse it is the returned head's values under the list sort, so with
a `head_sort` it can differ from the group's `_group_.rank`. A row
operation's documents report their own list's sort. Ancestor and child
selectors (`../_sort_`, `items._sort_`) are rejected.
`_matched_queries_` ([named queries](query-reference.md#named-queries)) is
requested with `matched_queries`: a list of clause names (with
`"scores": true`, a name-to-score map), placed like any other
field and without a value for a document matching no named clause.
`_missing_`, `_typos_` and `_spacing_`, returned only when named, say how the
document has the [text that was typed](#match-keys).

With [field variants](schema.md#field-variants): bare names return the
primary's stored source or its own column, independently of the search and
value bindings. `author_name__s` returns that representation's value under
the key `author_name__s`; `author_name__self` returns the primary under that
key. Output keys deduplicate, not physical sources, so `author_name` and
`author_name__self` can both appear. Patterns without `__` discover logical
names only (`author_name*`). A pattern containing `__` expands over variants
that have a column, under their physical names: `author_name__*` returns
`author_name__s`, and `*__s` returns every `s` variant in the index.
TEXT variants are skipped; retrieve their logical primary for source text.
Name `__self` explicitly to retrieve it. Variant columns follow their resolved
[multi-valued mode](schema.md#multi-valued-modes).

Geo points come back in their ingest shape, `[lon, lat]` or `[[lon, lat], ...]`
by the field's cardinality; see [Geo search](geo-search.md#return-points).

Over gRPC the response is a typed `DocList`: dense columns and row maps can
coexist, `row_count` is authoritative, and `_score_` is a synthetic float
column when requested. A field type with no typed column arm, such as a boolean
or geo point, is a `col_val` column. BOOLEAN collapse components carry a boolean
value in the `b` arm of `GroupComponent`. DECIMAL components use the `d`
arm for doubles, or the `i` arm under `decimal_scaled`. IP components carry
canonical address text in the `s` arm.

### Match keys

The box that supplies the match keys also supplies the list's `typed_values`.
This array appears in the first batch when a filter value was read differently
or a greedy qualifier joined its words, even on an empty list. Each entry
gives the qualifier `name`, the `reading`
(such as `beginning`, `open_end` or `left_out` in JSON), and `start` and `end`
in Unicode code points of the original `q`. The span includes escapes and quotes.
An open end marks just the upper end. A missing value has an empty span.
For `other_case`, `values` lists the indexed spellings that the query searches.
For `nearest`, `values` lists the closest indexed values. A correction that
joins words reports the span of all the joined words.
For `not_found`, no reading found a value in the index. A value read `as_typed`
appears here when a greedy qualifier joined its words.
An `instant_query` infers a beginning only while the caret is in or directly
after the filter value. If the list tries the value as a beginning after an
empty result, `typed_values` describes the reading used for the returned list.
If a space finishes a value and it is `not_found`, the page can offer an
explicit beginning such as `ni*` or show `typed_facet`.

Three numbers say how a result has the text of an
[`instant_query`](query-reference.md#instant-query) or a
[`simple_query`](query-reference.md#simple-query):

| Name | What it counts |
|---|---|
| `_missing_` | Words that the document lacks, where a list with [few results](query-reference.md#few-results) went on to documents without them. A `simple_query` leaves out none, so it has the number only where a document need not match it, as under `optional`. |
| `_typos_` | Letters that were changed, also in words that no document has as they were typed. |
| `_spacing_` | Words with other spaces or marks, as in `bladerunner` for *Blade Runner* or `wi-fi` for *wifi*. A word counts once, also if several differ, as in `jrr` for *J. R. R.* So does a word that is [optional between its neighbors](query-reference.md#optional-between-its-neighbors) and not there. |

Name them in `fields` to return them:

```json
{
  "query": {"instant_query": {"q": "martian chronicels", "fields": ["title_t"]}},
  "fields": ["title_t", "_missing_", "_typos_", "_spacing_"]
}
```

```json
{
  "docs": [
    {"title_t": "The Martian Chronicles", "_missing_": 0, "_typos_": 1, "_spacing_": 0}
  ]
}
```

They are whole numbers, and fewer is closer. All three describe one way to find the
text in the document: the one with the fewest missing words, then with the fewest
changed letters, then with the fewest changes of spacing. The score can come from another
way, for example in a field with more weight.

- The rest of an unfinished word counts nothing. Neither do parts that match exactly
  or not at all, such as quotes, `mess*` and qualifiers.
- Where the text leaves a choice, only the closest way to satisfy it counts. With
  `"operator": "or"`, `the martian` gives *The Martin Chronicles* 0 letters, as `the`
  satisfies it. The words after that are not missing either: with `or` and `min_match` a
  document only lacks words if it has fewer than are required.
- The query can stand anywhere in the `query` of the list except in filters, exclusions and
  [nested paths](nested.md). If there are several, the numbers are about the one that
  [relaxes](query-reference.md#few-results), or else the only `instant_query`,
  or else the only `simple_query`. Without such a query they are an error.
- A document that only another clause of the query matches lacks all the words.
- They are not available in a fusion and in `row_ops`, and `*` does not match them.

`sort` takes them too, alone or in a [value expression](value-expressions.md):

```json
"sort": ["_missing_", "_typos_", "price_i"]
```

This puts the closest results first, and the cheapest first among those that are equally
close.

- With an `instant_query` a sort that names none of the three gets `_missing_` and
  `_typos_` in front, or [`_missing_` alone](query-reference.md#few-results) if its first
  clause reads the score. `score desc` stays as it is, by itself or before `_docid_`. Nothing
  is put in front if the list has several `instant_query`, unless exactly one of them relaxes.
- An `instant_query` under `optional` puts them in front too: in a list by price the documents
  without its words come last. If you do not want that, name a key behind the price, as in
  `["price_i", "_missing_"]`.
- So a key at the end takes the ones in front away. To break ties, do not write
  `["price_i", "_typos_"]`, where a cheap result that lacks a word comes first, but
  `["_missing_", "price_i", "_typos_"]`.
- With `collapse.sort` nothing is put in front. The metrics order the groups, and
  `"sort": "price_i"` picks the cheapest document of each, even if it lacks a word. To have
  the closest one, name the key: `["_missing_", "price_i"]`.
- A sort by `_typos_` or `_spacing_` that does not name `_missing_` gets it directly before
  them, if a document can lack words. Otherwise such a document could come first
  because its other words are as typed.
- What is still equal after a last match key is sorted by score, and `_sort_` returns that
  score too.
- A number that is the same for all results is not compared. If this leaves only a field,
  the list is sorted as fast as by that field alone.
- [`?explain=resolved`](http-api.md#explain-modes) shows the sort that the list gets and what
  was not compared, and [`_sort_`](#field-retrieval-and-result-shape) returns the values of all its keys.

## Highlighting matches

Set `highlight` on a TopDocs or Fusion list to return snippets from the
stored text of each emitted document. For example, this request returns IDs
and highlights even though it omits the body from the returned fields.

```json
{
  "query": "body_t:ponies",
  "fields": ["id"],
  "highlight": {"fields": ["body_t"], "max_fragments": 2}
}
```

A returned row can contain `"_highlight_": {"body_t": ["The <em>pony</em> ran."]}`.
Fields with no marks are omitted from that map. A row with no marks omits
`_highlight_` in ROWS and has a null slot in COLUMNS. Collapse highlights
the emitted group head, including a head chosen by `head_sort`.

| Option | Behavior |
| --- | --- |
| `fields` | Omitted or empty selects every highlightable field searched by the query. Explicit names must identify distinct logical fields in the list's view. A variant name selects its logical field and is used as the output key. Patterns are rejected. |
| `query` | Replaces the query used for highlighting. It uses the list's view and does not change which documents match or how they rank. |
| `max_fragments` | Maximum per field, default 3 and at most 100. Zero returns every matching value whole. |
| `fragment_size` | Target size in Unicode code points, default 150 and range 1 to 65536. An individual token or phrase and the core of a fragment can exceed the target. |
| `format` | `tagged` (default) emits strings with tags. `parts` emits the matched and plain text separately. |
| `pre_tag`, `post_tag` | Default `<em>` and `</em>`. Tagged output only. |
| `escape_html` | Defaults to true. Tagged output escapes `& < > " '` in source text and inserts tags verbatim. Set false to keep source text verbatim. Parts reject this option and both tag options. |

A highlightable field has a TEXT representation and a stored TEXT or STRING
primary. Matches from each searched TEXT representation highlight that same
stored text. Highlights cover terms, any-of and combined-field
queries, participating phrase tokens (including phrase prefix and sloppy
matches), rewritten fuzzy terms, and tokens accepted by prefix, wildcard
and regex patterns. Boolean filter clauses inside the ranking query also
contribute. Prohibited clauses, separate list filters, range, geo and vector
queries, and child clauses matched on behalf of a parent contribute no marks.

Fusion highlights the union of enabled source queries unless its own
`highlight.query` is set. Specify highlighting on the Fusion list itself.
Lists inside `row_ops` reject highlighting. A browse list can highlight
using an explicit `highlight.query`.

Fragments stay within one field value. Selection favors coverage of distinct
query units, weighting rarer matches in the document more highly, and returns
fragments in text order. In `parts` format, for example:

```json
{"_highlight_":{"body_t":[{"value":0,"start":0,"parts":["The ","pony"," ran."]}]}}
```

`value` is the zero-based value ordinal and `start` counts Unicode code points
before the fragment in that value as retrieved (in JavaScript, use `[...text]`
to index by code point). Pieces alternate plain, match, plain, and always
start and end with a plain piece, which may be empty. They preserve the
source text byte for byte. A phrase can span multiple values when slop
permits it. Values rejected by analysis supply no marks.

When query planning binds term positions for an eligible stored TEXT
representation, Luxir selects fragments from those positions. Stored
[offsets](schema.md#offsets-for-highlighting) let it analyze just the windows
needed to place and verify the matches and highlights. Whole-value requests,
patterns, multiple searched representations, and fields without suitable
postings or offsets use whole analysis. A mismatch in a checked window also
triggers whole analysis.
After an analyzer change without reindexing, highlights of older documents
can miss matches.

The request estimates analysis memory at twice the size of the analyzed
window, or twice the largest value per searched representation for whole
analysis. An individual analyzer call can delay a deadline check. Rewriting
an explicit highlight query can read dictionaries and uses the request's
multi-term budget.

## Full request form

The shorthand above is one `top_docs` operation named `q`, and its `ops` are
that operation's sub-operations. The full form spells this out, naming every
operation in a request-level `ops` map:

```json
{
  "ops": {
    "q": {
      "top_docs": {
        "query": "title_t:dune",
        "filter": ["stock_i:>0"],
        "limit": 10,
        "count_limit": -1,
        "fields": ["id","title_t","price_f"],
        "ops": {
          "categories": {"field_facet": {"field":"category_s","limit":10}},
          "average_price": "avg(price_f)"
        }
      }
    }
  }
}
```

The full form preserves every operation's name and nesting in the response.
Here the documents are at `ops.q.docs`, the count at `ops.q.found`, and the
facet and metric at `ops.q.ops.categories` and `ops.q.ops.average_price`.
Even a single named operation stays under `ops`, including one named `q`.
Each streaming batch preserves these same result paths.

Use the full form when a request needs several independent operations, such
as a `fusion` beside a `top_docs`, two result lists, or a facet over the whole
collection with no query. Any top-document key at the root selects the
shorthand, and `ops` then holds that query's sub-operations rather than
request operations. Only shorthand unwraps its implicit `q` result into
top-level `found`, `docs`, and `ops`.

`?explain=request` echoes the full form of any request. Posting that echo
back executes the same query; an expanded shorthand request now returns
its results under `ops.q`.

## URL request-field overlay

A search can be expressed entirely in a URL, so it can be bookmarked or
shared as a link:

```http
GET /collections/books/_search?query=title_t:dune&limit=10&fields=id,title_t
```

```json
{
  "docs": [
    {
      "id": "b1",
      "title_t": "Dune"
    },
    {
      "id": "b2",
      "title_t": "Dune Messiah"
    },
    {
      "id": "b3",
      "title_t": "Children of Dune"
    }
  ]
}
```

GET has no request body. POST accepts the usual JSON body and the same URL
parameters as an overlay; a recognized URL field wins over the corresponding
body field, which makes a saved POST request easy to adjust from a link.

The recognized request-level parameters are:

| Parameter | Value |
|---|---|
| `request_id` | String. |
| `freshness_ms` | Unsigned 64-bit decimal integer. |
| `time_zone` | String; validated by the search engine like the body field. |
| `profile` | Exactly `true` or `false`. |
| `max_parallel` | Signed 32-bit decimal integer; supported modes are validated by the search engine. |
| `vars.NAME` | The value of the [variable](query-language.md#variables) `$NAME`, always a string. It replaces a value of the body, and the last one of a name counts. |
| `q` | Short for `vars.q`. It only sets the variable. What reads `$q` does the search, such as `query=instant_query($q, fields=[title_name])`. Without a query the list has all documents. |

The recognized top-document parameters are:

| Parameter | Value |
|---|---|
| `settings` | Name of a stored list for `ops.q`. |
| `query` | Expression query string, exactly like a JSON string in the body `query` position. With `settings`, it replaces the stored query, also a search box. |
| `collapse` | One key field, replacing the body collapse specification. |
| `limit`, `offset` | Signed 64-bit decimal integer. |
| `fields` | Comma-separated field names. An empty value clears the body list. |
| `sort` | One sort clause per parameter, in the body's string form: `expr`, `expr asc`, or `expr desc`. Repeat to form an ordered sort list. |
| `batch_size` | Signed 32-bit decimal integer. |
| `document_format` | Exactly `default`, `rows`, `columns`, or `adaptive`. |
| `get_scores` | Exactly `true` or `false`. |
| `count_limit` | Signed 64-bit decimal integer: `0` omits counts, `-1` is exact, `-2` permits an estimate, positive values permit a lower bound. |

URL form decoding happens before these grammars are applied, so `+` in a
`sort` value is a space. `sort=` clears the body sort list; empty and non-empty
`sort` occurrences cannot be mixed. Scalar parameters and `fields` use their
last occurrence; repeated `sort` parameters accumulate in URL order.

Top-document URL parameters target the `top_docs` operation named `q`, creating
it if the body has no operations. Request-level URL parameters apply to every
operation shape.

Unknown URL parameters are ignored, allowing middleware metadata.
`format=docs` controls response framing and is not a request-field overlay.
URL overlays preserve the body's response shape: updating an explicit
`ops.q` keeps its result under `ops.q`. A query created entirely from URL
parameters uses the shorthand response shape.

`explain=request` returns the effective request, overlay included, as a body
that can be posted back for identical results; `explain=resolved` also shows
field bindings and the merged request. See [HTTP explain modes](http-api.md#explain-modes).

## Request-level controls

Request-wide settings mix directly with query keys in the shorthand, and sit
beside `ops` in the full form:

```json
{
  "request_id": "search-42",
  "freshness_ms": 50,
  "time_zone": "America/Denver",
  "profile": true,
  "max_parallel": 1,
  "query": "published_dt:>=NOW/DAY",
  "limit": 10
}
```

- `request_id` is an opaque correlation value, echoed in the response envelope
  over HTTP and on every gRPC response within a bidirectional stream.
- `freshness_ms` bounds how stale an index view may be; `0` requires the
  latest commit.
- `time_zone` sets the default time zone for date queries and facets in the
  request. See [Dates and time zones](dates.md).
- `vars` holds values that every expression of the request can read as `$name`.
  See [Variables](query-language.md#variables).
- `flags` is an array of lowercase packed option names, for example
  `["date_ms"]`. An operation wrapper can override inherited flags, and its
  subops inherit the result. Naming `date_native` restores field-native
  literal units and numeric output; `[]` overrides nothing. Duplicate/conflicting
  names, unknown names, and reserved flags are rejected. See [request flags](http-api.md#packed-request-flags)
  and [date literal units and output](dates.md#request-flags-and-literal-units).
  Date modes apply to fields, sort values, facet bounds, group keys/ranks and
  DATE metrics emitted by that operation; internal order and identities stay
  native. `date_iso` emits UTC strings, and `date_ms`/`date_ns` normalize numeric
  output. Numeric constants in value expressions retain the operand's unit.
- `max_parallel` chooses where and how the request runs. `0`, the default,
  adaptively uses idle cores after earning work credit. It starts on the
  receiving HTTP thread if searches like it were cheap recently, else on a
  worker once it has its turn. `1` runs serially and never on the receiving
  thread. `-1` publishes every sibling regardless of work credit and load. `-2`
  runs serially inline. Values `-1` and `-2` occupy the receiving HTTP thread for
  the request's duration. gRPC and requests continuing after a `min_commit` wait
  leave the receiving thread for every value. The server-wide serial pin is `--search.fanout-grain-us=-1`;
  it disables adaptive publication for `0`. The default grain is 50 us, and
  `--search.fanout-sibling-grain-us` defaults to 1000 us when only SMT siblings
  are idle. See [execution settings](operations.md#threads-and-streaming-backpressure).
  The path collection overrides any collection target in the HTTP body.
- `profile: true` returns an execution profile on the final response.

Every final response carries `took_us`: the server-side wall time, in
microseconds, from receipt of the complete request message until its final
response is ready to serialize. It includes parsing, any `min_commit` wait,
execution, and earlier streamed batches, including any pause while the client
reads them. It excludes serializing, queueing, and sending the final response.
Responses with `more: true` omit it, as does the `format=docs` document stream,
which has no envelope to carry it; a pre-output JSON error still carries it.

Profiling is opt-in and request-wide, and operations adopt instrumentation
independently; string field facets and `knn` queries are the currently
instrumented operations. A facet's profile contains one entry per executed
segment:

```json
{
  "profile": {
    "ops": [
      {
        "name": "categories",
        "pieces": [
          {
            "kind": "segment",
            "segment": 0,
            "max_doc": 100000,
            "strategy": "skinny",
            "cardinality": 12000,
            "domain_size": 84000,
            "thread_id": 123,
            "elapsed_us": 714,
            "details": [
              "seg maxOrd=12000 ords=identity",
              "bitset domain, adaptive point/bulk ord loads"
            ]
          }
        ]
      }
    ]
  }
}
```

`strategy` names the counter representation the counts land in; `details`
says how the segment was counted. Treat `strategy` and the typed numeric
fields as diagnostics, not a stable performance promise, and treat `details`
as prose for humans: its wording, ordering, and entry count change with the
engine, so do not build tooling on it. Serial execution (`max_parallel: -2` or
`max_parallel: 1`) keeps parallel scheduling out of segment-timing
comparisons.

A `knn(<field>)` op has one piece per segment with eligible docs and live
vectors. `strategy` is the initial routing, `ivf` or `exact`; an `ivf` piece
may later complete exactly. `details` reports the planner's reason, predicted
and actual coverage, rounds, terminal (full-precision) reads, and IVF budgets
and list counts:

```json
{
  "kind": "knn",
  "segment": 0,
  "strategy": "ivf",
  "details": [
    "reason=lowest modeled configuration; eligible_vectors=20000; exact_cost=...; ivf_scan_cost_at_predicted_coverage=...; ivf_linear=...; ivf_fixed=...",
    "predicted_coverage=0.238; predicted_total=...; predicted_ivf_rounds=1; predicted_terminal_dims=...; predicted_terminal_reads=...; rounds=1; coverage=0.241; entries=4830; selector_passes=1; terminal_reads=212",
    "reference_nlist=141; initial_nprobe=33.6",
    "segment_nlist=141; lists_probed=34"
  ]
}
```

For IVF pieces, `coverage` is the fraction of the segment's live vectors in
the probed lists. It remains IVF list coverage when a piece completes exactly;
the exact scan does not raise it to 1.

`reference_nlist` and `initial_nprobe` appear once, on the first piece that
executed IVF, including one that later completes exactly. `initial_nprobe`
is the round-one budget in units of the reference index (`reference_nlist`),
before whole-list allocation, widening, and completion. `ivf.min_scan_fraction`
can raise a pinned `ivf.nprobe`; budgets are also capped at `reference_nlist`.

Every piece that executed IVF reports `segment_nlist` and `lists_probed`, the
number of distinct lists scanned in that segment. Rescans do not increase
`lists_probed`. These are per-segment counts, in different units from
`initial_nprobe`, so they are not directly comparable to it. Pieces that never
ran IVF carry none of these fields.

## Streaming HTTP responses

The normal HTTP response is chunked NDJSON. Each line is a complete response
envelope for one batch, and `more: true` says that at least one more line is
coming. For small default-limit requests there is normally one line, which is
why it also looks like an ordinary JSON response to simple tools.

`batch_size` places an upper bound on documents in one engine batch; the
server may choose a smaller batch to protect memory. Producers pause when the
connection's buffered output crosses its configured high-water mark, so a slow
reader applies backpressure instead of accumulating the result in RAM.

### Stream every match

Add `?format=docs` and set `limit: -1` when the consumer wants documents
rather than response envelopes. Every match streams over one connection;
there is no cursor, scroll state, or page size to manage:

```http
POST /collections/books/_search?format=docs

{"query": {"all": true}, "limit": -1, "fields": ["id", "title_t"], "count_limit": -1}
```

```jsonl
{"_header_":{"found":4}}
{"id":"b1","title_t":"Dune"}
{"id":"b2","title_t":"Dune Messiah"}
{"id":"b3","title_t":"Children of Dune"}
{"id":"b4","title_t":"Neuromancer"}
```

Each document has its own line. A leading `_header_` record carries any requested
count, warnings or `typed_values`. Multi-operation document streams use
header markers to name the following operation. The first header for an operation
carries its list metadata. The output pipes directly into
the [NDJSON update endpoint](indexing.md#unbounded-ndjson-ingest), which
recognizes and skips header lines.

For re-import, omit `_version_` from the projection or remove it from the
exported documents. It is returned only when explicitly named and is rejected
as document input; the engine assigns it and does not support optimistic
concurrency.

A clean HTTP chunk terminator means the result set completed; a failure after
output began aborts the chunked body so a conforming client sees truncation
rather than a plausible partial success.

Docs format uses row documents and accepts only `top_docs` and fusion
operations without list-level operations. Per-group `collapse.ops` results
stay inside each row's `_group_` object.

## Warnings and errors

Warnings report adjustments or recoverable problems in a successful request.
For example, simple-query fuzzy syntax clamps an edit distance above the
supported maximum:

```json
{
  "warnings": [
    {
      "code": "fuzzy_clamped",
      "message": "fuzzy edit distance 5 clamped to the supported maximum of 2"
    }
  ]
}
```

Treat warning `code` as the machine key and `message` as human detail. Fuzzy
terms dropped past `max_expansions` do not produce response warnings.

See [HTTP API conventions](http-api.md#errors) for error responses and how to
handle a search that fails after streaming has begun.

Before execution, `?explain=request` returns the canonical request that the
server parsed; posting that body back executes the same request. This expands
JSON shorthand, but it is not a post-analysis query plan. `?explain=resolved`
returns `{"request": ..., "resolved_fields": [...]}` and runs ordinary
preparation without collecting results. See
[HTTP explain modes](http-api.md#explain-modes).

## Limits

- `multi_match` field lists containing patterns may resolve to at most `64`
  distinct physical targets, including explicit fields. See
  [Multi-match](query-reference.md#multi-match) for field types and phrase options.
- Collapse keys cannot be FLOAT/DOUBLE, TEXT, vector, or multi-valued fields.
  Per-group `collapse.ops` uses the page's matching member domains.
  Distinct facet counts support STRING/ID and INT/DECIMAL/BOOLEAN/IP/DATE field facets, numeric/date
  ranges, and query facets. TEXT distinct facets and metric facet sorts with
  distinct counts are unsupported.
- Document-unit kNN selects `k` documents before collapse, so repeated keys
  can produce fewer than `k` groups. Group-unit kNN selects groups, with ANN
  recall and underfill subject to candidate and IVF effort limits.
- Ordered page-after pagination is not implemented. `offset` skips the first
  matching documents (or collapsed groups) in ranked order, and collection
  retains up to `offset + limit` documents or group heads, so deep pages cost more. An offset past the
  matches returns one empty final batch. Use document-per-line export when the
  goal is to consume every match.
- The `(segment, docid)` tiebreak is reader-local and can change after segment
  merges, so it is not a durable pagination token.
- `max_parallel` supports `-2`, `-1`, `0`, and `1`; other values are rejected.
- Only string field facets and `knn` queries emit profile entries; other
  operations run unprofiled under `profile: true`.


## Queries over nested rows

Documents can contain lists of structured children, queried with forms such as
`items:(color:red AND size:L)` and reached by operations through `domain.to`.
See [Nested documents](nested.md).

## Per-row operations

`top_docs.row_ops` maps output names to ordinary operations. Each runs over
one returned row, after ranking, offset and limit, and its result sits beside
that row's fields. HTTP root shorthand accepts `row_ops` too. In `columns` or
`adaptive` format these results are row-aligned value columns. A collapsed
list runs them for each returned group's head, a diversified list for each
returned row, and `fusion.row_ops` for each fused row (or group head).

```json
{
  "query": "status_s:active", "fields": ["id"], "limit": 10,
  "row_ops": {
    "children": {
      "domain": {"to": "items", "filter": ["color:red"]},
      "top_docs": {"fields": ["color", "size"], "limit": 3, "count_limit": -1}
    },
    "self": {"top_docs": {"fields": ["id"]}}
  }
}
```

A row operation without a domain sees the row itself. `domain.to` uses the
same relative paths, `..` and `/` as other operations. Without a query it
returns rows in row order, unscored. With a query it matches and scores within
its domain; `filter`, sort, fields, limit, offset and count controls apply
normally. Output names must not collide with returned fields (including
fields expanded by `*`), decorators or reserved keys such as `_score_`.

A structured query may carry a `name`, unique within its result list. In a
row operation, `domain.replay` references a named descendant clause of the
list's query or filters, or under `fusion.row_ops` of any enabled source's
query or filters or of the fusion filters. It replays that clause over the
row's descendants: its matching rows in the clause's own view, and for a kNN
clause an exact ranking (below). Replay does not report which documents the
search selected; `matched_queries` does. Names do not
change query equality, scores, plans or filter-cache identity.
See [Matched children per hit](nested.md#matched-children-per-hit).

With `replay` and no query, the named clause supplies the score and
ranking. With an explicit `top_docs.query`, the named clause only restricts
the domain; the explicit query supplies the score and ranking. In both cases
`domain.filter` may narrow the eligible rows further. `replay` cannot be
combined with `to`. Unknown names, non-descendant clauses and prohibited
clauses are rejected.

A named kNN clause selects rows across the whole index, which one row's
operation cannot repeat. Its replay instead scores every row of the family
exactly against the clause's query vector: the rows with a vector, above the
clause's `similarity` threshold, ranked by the score the kNN gives a row it
selects (times any boost on the named clause). `k`, candidate budgets and
approximate search do not apply, so the family's best row always leads, and
the row operation's `limit` alone sets how many rows return. A hit the kNN
did not select (one another fusion source found) is ranked the same way. Name
the kNN clause itself: a kNN inside a compound clause (a Boolean, for
example) is rejected, and the clause's siblings do not restrict its replay;
restate them in `domain.filter`.

A row operation is a `top_docs`, which includes count-only lists (`limit` 0
with a count). Not supported yet: per-row facets and metrics, row operations
inside a row operation, decorators, domain resets (`domain.query`), row
queries that need a prepare pass (a kNN in `top_docs.query`; replaying a named
kNN is supported), and `row_ops` on individual fusion sources (use
`fusion.row_ops`). Group operations on collapsed lists are unaffected. Row results count against the request's memory limit; their size
grows with page size times the inner limit.
