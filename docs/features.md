# Luxir Features

Luxir is a native-code search engine with full-text relevance, typo-tolerant
instant search, vector similarity, faceting, analytics, and geo search in one index. Queries,
filters, facets, statistics, and rank fusion go in one request, over a
JSON/HTTP API that is easy to write by hand and a gRPC API for programs. It
is native code written for modern hardware.

The simplest search is a URL:

```http
GET /collections/main/_search?query=title_t:kings
```

```json
{
  "docs": [
    {
      "id": "1",
      "author_name": "Brandon Sanderson",
      "price_f": 12.5,
      "series_s": "Stormlight",
      "title_t": "The Way of Kings",
      "year_i": 2010
    }
  ]
}
```

A JSON body takes the same fields and adds `ops`. This one returns documents,
counts by series, and the average price of all matches in one request:

```http
POST /collections/main/_search

{
  "query": {
    "match": {
      "author_name": "sanderson"
    }
  },
  "fields": ["id", "title_t", "price_f"],
  "limit": 2,
  "count_limit": -1,
  "ops": {
    "series": {
      "field_facet": {
        "field": "series_s"
      }
    },
    "average_price": "avg(price_f)"
  }
}
```

```json
{
  "found": 3,
  "docs": [
    {
      "id": "1",
      "title_t": "The Way of Kings",
      "price_f": 12.5
    },
    {
      "id": "2",
      "title_t": "Words of Radiance",
      "price_f": 15.0
    }
  ],
  "ops": {
    "average_price": 12.0,
    "series": {
      "buckets": [
        {
          "val": "Stormlight",
          "count": 2
        },
        {
          "val": "Mistborn",
          "count": 1
        }
      ]
    }
  }
}
```

That works with no schema or collection created ahead of time and no client
library. The [Quickstart](guide/quickstart.md) gets you here in a few
commands with these same documents, and the
[architecture](design/architecture.md) page explains why the engine is built
the way it is. This page lists what ships today.

## Performance

Native code with no garbage collector and no heap ceiling, built to use a
whole machine. Designed from the start for parallelism on modern hardware.

- **Work-stealing parallelism:** A shared scheduler balances indexing,
  merging, and search across cores. Idle workers steal tasks from busy workers.
- **Pipelined indexing:** A pipeline of independent stages, so ingest never
  waits behind a merge and a commit does not stop the world.
- **Automatic parallel indexing:** Send one NDJSON stream (or one gRPC
  stream); Luxir spreads the indexing work across available cores.
- **Multicore merges:** Even a single merge runs across multiple cores,
  with concurrency governed by the indexing RAM budget.
- **Zero-copy reads:** The on-disk format is the in-memory format. Queries
  consume postings, columns, and vector indexes directly from memory-mapped
  files, with no deserialization or extra copy from the OS page cache.
- **Asynchronous IO:** HTTP/JSON and gRPC handle many connections without
  requiring a thread per connection. Cheap queries execute inline with no
  scheduler handoff; requests can opt onto the shared worker pool for
  parallel execution or to keep long computations off the IO threads.
- **SIMD codecs** for postings and numeric data (FastPFOR-based bit-packing,
  StreamVByte), roaring-style two-level bitsets for document sets, and BM25
  hot loops written to auto-vectorize.
- **Numeric column compression:** Each 4096-value block of a numeric
  column picks the smallest of frame-of-reference with a linear fit,
  frame-of-reference with patched outliers, a per-block dictionary (status codes), run lengths (sorted
  or clustered columns) and, for float and double fields, ALP decimal
  scaling (prices stored as doubles pack like the integers they came from).
  Every encoding is lossless. Range filters compare packed values without
  decoding them in constant FOR, dictionary and ALP blocks of up to 32
  bits and settle run-length blocks per run; metrics, range
  facets, date histograms and int term facets take constant blocks and
  runs whole and count dictionary codes instead of decoding values.
- **Segment pruning.** Field presence and bounds let root weights skip segments
  where their query cannot match. When every segment excludes a root and its
  context needs no whole-index preparation, planning skips construction of
  its scoring weight. Filters and kNN retain their input domains, and term
  statistics include every segment where the term could occur.
- **Block-max pruning:** Skips whole blocks of documents that cannot enter
  the top k. Pareto frontiers provide score bounds that eliminate scoring
  work while preserving exact top-k results.
- **Sort pruning:** Field-sorted top-k queries skip whole blocks of values
  that cannot be competitive. Per-block min/max zone maps enable pruning
  even without a points (BKD) index, also when some documents have no value.
- **Range pruning:** Numeric ranges and value sets skip irrelevant column
  blocks, accept fully covered blocks, and inspect only the values that
  need it: crossing blocks are split by their 512-value leaf zones, and
  linear-fit blocks (sorted ramps such as time-ordered timestamps) by the
  rank intervals their fit bounds, leaving a narrow band at each range edge
  to decode. The same zone maps enable this without a points (BKD) index.
- **Adaptive facet execution:** Dynamically selects counting strategies and
  counter representations to suit the matching documents and field
  cardinality, balancing speed and memory use.
- **Cost-aware filter cache:** Ranks filters by recent charged and credited
  work per effective residency byte.
- **Arena allocation:** Indexing runs on rollback-capable memory pools, and
  requests decode into arena-backed message objects with no per-field heap
  allocation on the way in.

## Schema and fields

- Field templates: built-in suffix rules (`title_t`, `year_i`, `tags_ss`, ...)
  let you start without defining your own schema. Templates also handle
  fields you cannot enumerate ahead of time, such as new product attributes
  in an ecommerce catalog. Define the rule once; new matching fields work
  automatically. [Templates](guide/schema.md#field-templates-for-dynamic-fields)
  can be customized and combined with explicit field definitions, which take
  precedence.
- Field types: analyzed text, string, int, float, double,
  [decimal](guide/schema.md#decimals) for exact prices, boolean, date (ISO-8601 in,
  epoch-millis storage), [calendar date](guide/dates.md#calendar-dates-local_date) for
  birthdays and due dates, [IP address](guide/schema.md#ip-addresses) (IPv4 and IPv6,
  matched by address or CIDR), id, vector, sparse vector, geo point, and
  [ranges](guide/schema.md#range-types) of numbers or dates, such as the days an offer
  is valid.
- [Flattened objects](guide/schema.md#flattened-objects): a JSON object with open-ended
  keys, such as Kubernetes labels or OpenTelemetry attributes, indexed as one field.
- Explicit schema API over HTTP/JSON and gRPC. `GET` returns the authored
  schema, and the output is itself a valid write body; `POST` sets the named
  definitions (`mode=set`) or replaces the whole schema (`mode=replace_all`;
  the destructive form has to be spelled out rather than implied by an HTTP
  verb).
- Fields and templates can inherit settings with `parent`. The built-in
  `_name` and `_names` templates support people and titles:
  word search plus a whole-value variant for facets and sorting.
- [Nested documents](guide/nested.md): lists of structured children (items,
  variants, chunks) kept as their own rows, to any depth.
  `items:(color:red AND size:L)` requires one item with both, a document
  scores by its best child, and facets and other operations can run over the
  child rows of the matching documents.
- Field variants: one input value indexed under several representations
  (`author` for word search, `author__s` for exact facets and sorts), with
  per-operation default bindings so a bare field name does the right thing.
- Per-field choices: index mode (match, or range acceleration),
  [multi-valued modes](guide/schema.md#multi-valued-modes),
  column-stored (sorting, faceting, analytics), stored source (retrieval, in
  LZ4- or ZSTD-compressed chunks, configurable per stored resource).
- Numeric, date, and geo fields with `index: "range"` build a points index;
  without it the same queries run off the column with the same results.
- [Index sort](guide/schema.md#index-sort): segments sorted by up to four keys, such as
  tenant and time, so filters and sorts on those keys read fewer blocks and the index is
  smaller.
- [Append-only collections](guide/schema.md#append-only-collections) for logs and events:
  a write never looks up older documents.
- [Original documents](guide/schema.md#the-_source_-resource-experimental)
  (experimental): `_source_` keeps each document exactly as it was submitted.
- Floats and doubles are stored order-preserving, so numeric sorting and
  ranges over columns need no decode step.

## Text analysis

- Ordered character filters before tokenization: `html_strip` for HTML text
  extraction, `mapping` for character replacements/removal, and `nfkc_cf` for
  Unicode NFKC case folding.
- Tokenizers: Unicode word segmentation (UAX#29), whitespace, keyword.
- Token filters: NFKC case folding, Unicode lowercase, accent and diacritic
  folding, stop-word removal, English possessive removal, and KStem English
  stemming (the dictionary-based Krovetz stemmer).
- The default `_t` field applies Unicode words, case folding, accent folding,
  possessive removal, and KStem. `_un` is Unicode text without stemming, `_u`
  keeps case and accents, and `_w`/`_wl` split on whitespace.
- Analyzer components carry typed parameters
  (`{"name": "kstem", "params": {"possessive": false}}`); string fields take a
  normalizer (filters only, applied to the whole value).
- Query-time analysis matches index-time analysis, so `match` finds what was
  indexed. `match`, `phrase`, and `simple_query` can name a different
  registered analyzer (`standard`, `english`, `whitespace`, `keyword`, or one
  a plugin provides) to analyze the query text.
- [Synonym sets](guide/schema.md#synonym-sets): named sets in the schema for instant
  search. Changing one needs no reindex.
- Per field [BM25 settings](guide/schema.md#bm25-parameters) (`k1` and `b`), and
  [common word pairs](guide/schema.md#common-word-pairs) that speed up exact phrases made
  of everyday words.

## Indexing and ingest

- Streaming ingest on both surfaces: HTTP NDJSON with no stream-size limit,
  and a gRPC bidirectional update stream. Individual records and explicit
  atomic groups are bounded; the stream is not.
- Stream grammar: `_update_` opens a group with options (`all_or_none`,
  `return_ids`, a different `collection`), `_end_` closes it
  and can commit. One connection can feed several collections.
- Field mapping at ingest (`field_map`, `drop_unmapped`): index a foreign dump
  as-is, renaming or dropping keys per request, with no file editing and no
  schema change.
- Update and overwrite by id, get and delete by id (single and batched), and
  optional per-request atomicity (all-or-none with rollback).
- Per-collection id policy (`id_mode`): allow documents without an id,
  generate one (coordination-free 64-bit snowflakes), or require one.
- Per-document failures are reported by id and index with the same error
  object used everywhere else; the other documents in the request are still
  indexed.
- Collections auto-create on first write (can be disabled).
- Commits publish a new view: immediate, `commit_within_ms`, `?commit=true` on
  the URL, or at the end of a stream. Indexing memory is budgeted and flushes
  automatically; merges run in the background and never stall ingest or
  search.

## Queries

Every query type is a node in one tree and composes freely under boolean
clauses, as non-scoring filters, as facet domains, and as fusion sources.
Anywhere a query goes, it can be a structured object or an expression string.

- `match` (analyzed, AND/OR operator, minimum-match; numeric and date
  equality through columns), `phrase` (positional, with slop),
  `match_phrase_prefix` (a phrase whose last word is a prefix), `boolean`
  (required, optional, prohibited, and filter clauses with minimum-match),
  `any_of` (exact value-set membership), `exists`, and match-all.
- `range` over numeric, date, string, ID, and text fields, either side open.
  Date bounds accept ISO-8601, epoch millis, partial dates that mean the
  window they name (`2024-06` is all of June), and date math
  (`NOW/DAY-30DAYS`, `2024-06-25||+2d/d`) with a request-stable `NOW`,
  evaluated in a request time zone (IANA name or fixed offset).
- `prefix`, `wildcard` (`*` and `?`), `regex` (anchored whole-term), and
  `fuzzy` (edit distance up to 2 in Unicode code points, an adjacent
  transposition counting as one edit; Elasticsearch-style `fuzziness`
  (`AUTO`, `AUTO:low,high`); blended scoring by default so a rare misspelling
  never outranks the exact term, with `top_terms`, `top_terms_boost`, and
  `constant_score` rewrites; fuzzy clauses take part in block-max pruning
  like any other clause). `match` takes `fuzziness` too, making each analyzed
  term fuzzy. Prefix also matches the decimal beginning of INT, FLOAT,
  DOUBLE, and DECIMAL column values. Term prefix, wildcard, regex, and TEXT/STRING/ID `match`
  take an opt-in `case_insensitive` flag. Match scores case variants as one word,
  with the exact case of the query preferred slightly, weighted term frequency
  summed before BM25 saturation, and shared statistics. The others keep constant
  scores. Expansion follows query-time analysis, so case-preserving stemmers
  can be lopsided (KStem stems lowercase words only). For frequent case-blind
  TEXT matching, prefer a folding variant (`_t`, `_un`, `_wl`); it is faster.
- `constant_score`, `boost`, and `rescore`: keep a query's matches and replace
  each score with a value expression over columns and the original score
  (`score * def(popularity_i, 1)`). Expressions cover arithmetic, `exp`,
  `pow`, comparisons, `?:` conditionals, seeded `random`, `geo_distance`,
  and Elasticsearch-style `gauss_decay`, `exp_decay`, and `linear_decay`
  decay functions over numeric, date, and geo values. The same language has
  bitwise operators and `%`, trigonometry and rounding, calendar parts of
  dates, coordinates and distances between places, geohash and geotile keys,
  hash functions for consistent sampling, `let` bindings, `$name` request
  variables, `_score` as an alias of `score`, and typed field components such
  as `loc.lat` and `ts.year` ([value expressions](guide/value-expressions.md)).
  `rescore` takes an
  optional `min_score` cut-off (the `function_score` / `script_score`
  counterpart).
- Request `min_score` (Elasticsearch-style): documents scoring below it are
  dropped from the returned list, the exact count, and facet and metric
  domains alike.
- `knn` dense vector search, `sparse` dot-product search, `rank_feature`, `geo_box`,
  `geo_distance`, and `geo_polygon`.
- `multi_match`: search one text across weighted fields. `combined`
  (default) scores TEXT fields sharing an analyzer and long-term policy as
  one field with BM25F; weights scale term frequency and length at every
  group size. STRING/ID/numeric/date fields form singleton groups with
  score multipliers. `per_field` multiplies each field's match score, with
  optional `phrase` matching on TEXT fields. `tie` combines field/group
  scores (default `1`, sum); `0` keeps the best. Fields whose text cannot
  coerce are skipped. `*` patterns select indexed TEXT/STRING/ID targets,
  limited to `64` physical targets after resolving bindings and deduplicating.
  See [Multi-match](guide/query-reference.md#multi-match).
- `dis_max`: the best matching query score plus `tie` times the other
  matching scores. Default `tie: 0` keeps the best; `tie: 1` adds scores like
  a boolean disjunction. Duplicate queries contribute separately.
- `simple_query`: a syntax for end-user input that never fails to parse (`+`/`-`, `|`,
  quoted phrases with `~N` slop, groups that can stay open to the end,
  trailing-`*` prefix, `~N` fuzzy terms). Fields take weights.
  [Qualifiers](guide/query-reference.md#qualifiers)
  allow `name:value` terms: listed fields, patterns such as `*_attr`, or names of
  your own such as `year:1965`. Numbers and dates filter automatically and take
  ranges such as `year:1980..1989`. String and integer filters take a typed `*`
  to match beginnings. A string filter can opt into typos on its name and find
  the nearest values.
- [Typo tolerance](guide/typo-tolerance.md) in `simple_query`: misspelled words
  (`blaed runer`), and words that are split or joined differently (`wifi`, `wi-fi`,
  `wi fi`), ranked behind what was typed. Word lengths, digits that must not
  change and words to leave alone are configurable, for each field too.
- [Instant search](guide/instant-search.md) with `instant_query`: the same syntax for
  results while someone types. Completes the word at the caret and unfinished
  string values, numbers, dates and booleans in filters. It tolerates typos, needs all words, each
  in its best field, boosts by popularity and recency, and
  goes on with documents that lack a word if a list has few results.
- [Value suggestions](guide/instant-search.md#show-matching-values-in-a-drop-down) with
  `typed_facet`: a drop-down of indexed string values for the name at the caret,
  with contextual document counts and exact quoted replacements.
- [Typo-tolerant instant search for power users](guide/instant-search.md#typo-tolerant-instant-search-for-power-users):
  an expressive query language and typo tolerance in one search box. Both queries correct
  words inside groups, alternatives and named fields, and `instant_query` completes them
  there too, as in `(blaed | fugitve) -genre:drama actor:"harrison fo`.
- `expr`, the [query language](guide/query-language.md) for developers: a
  bare string anywhere the JSON API takes a query. Fielded terms and phrases,
  AND/OR/NOT with real precedence, `+`/`-`, ranges (`year_i:[1960 TO 1970}`)
  and comparisons (`year_i:>=1960`), exact values
  (`category_s:=(classic, fiction)`), field groups (`title_t:(a OR b)`),
  per-clause boosts, and function forms for most structured query types
  (`fuzzy(smith, field=name_s, max_edits=2)`; vector, sparse, and geo queries
  stay structured). Special characters act only
  where they mean something, so most values need no escaping. Strict grammar
  with byte-offset errors; `$vars` substitute values without re-parsing them,
  so user input cannot inject operators.
- Both forms build the same query tree, so `?explain=request` returns the
  structured form of any request, expression strings included.
- Non-scoring filters on top-docs and fusion sources, routable past named
  sub-operations (`except_ops`). Expression strings are convenient as
  filters: `"filter": ["status_s:active AND year_i:>=1960"]`.

## Search and ranking

- BM25 relevance with block-max pruning (per-block score bounds plus MaxScore
  skipping) whenever the request does not consume an exact count; exhaustive
  counting when it does.
- [Counts](guide/searching.md#counts-are-opt-in-exact-estimated-or-bounded) on request:
  exact, bounded, or estimated at little cost at any scale.
- [Highlighting](guide/searching.md#highlighting-matches): snippets of stored text with
  the matches marked.
- [Pinned results](guide/searching.md#pinned-results): chosen documents at chosen places
  of a list.
- [Match keys](guide/searching.md#match-keys): return or sort by how each hit differs from
  what was typed, in missing words, changed letters, and spacing.
- [Named queries](guide/query-reference.md#named-queries): name any part of a query, and
  each hit lists the named parts that it matched.
- Sorting by column values, query score, value expressions
  (`popularity_i + score * $weight`), and reader order; ascending or
  descending; lexicographic over several keys; `offset` and `limit` paging.
  Elasticsearch-style `missing` (`_first`, `_last`, or a literal value) and
  multi-value `mode` (`min`, `max`, `sum`, `avg`, `median`) per sort clause.
- [Grouping](guide/searching.md#collapsing-results): `collapse` returns one
  document per distinct key (one result per product, for example), with exact
  group and document totals on request. The displayed member can differ from
  the ranking one (`head_sort`), and groups can be ordered by their own metrics,
  such as lowest price. Each returned group can carry a member count, metrics,
  facets, and its top documents.
- [Diversified lists](guide/searching.md#diversifying-a-document-list):
  `diversify` keeps at most `max_per_key` documents per key in an ordinary
  document list.
- Field projection: named fields, `*` wildcard patterns, or every retrievable
  field when `fields` is omitted. Row- or column-oriented documents per
  request (`document_format`): HTTP defaults to rows (a missing field is an
  absent key), gRPC to dense columns; `adaptive` picks per batch and field
  whichever encodes more compactly.
- Any number of named operations in one request over the same index view:
  ranked lists, facets, metrics, and fusion, nested to any depth and executed
  in parallel. HTTP responses preserve their names and nesting under `ops`.
  Root query shorthand returns `found` and `docs` directly in the HTTP envelope.
- Count-only and analytics-only requests: `limit: 0` with `count_limit: -1`
  loads no document fields.
- Stream every match: `limit: -1` with `?format=docs` returns one document
  per line over one connection, with no cursor, scroll state, or page size.
  The output pipes straight back into NDJSON ingest.
- Hybrid fusion: weighted reciprocal rank fusion, or weighted linear fusion
  of normalized scores (min-max, L1, L2, max, z-score, DBSF, fixed bounds,
  sigmoid, or raw, set per source) combined by sum, CombMNZ, CombANZ, max,
  min, median, or the arithmetic, geometric or harmonic mean, with a choice
  of what a source that missed a document contributes, over named sources
  with shared and per-source filters, `limit` and `offset` over the fused
  list, per-hit per-source scores and ranks on request, and facets and
  metrics over the fused candidate set.
- A warnings channel: adjustments such as a clamped fuzzy distance or a skipped
  calendar bucket carry a code and a message in the response.
- Opt-in execution profiles (`profile: true`) with per-segment strategy,
  inputs, and timing for instrumented operations (string facets today), and
  `max_parallel` to force serial execution when isolating scheduler effects.

## Facets and analytics

- Field facets over string, ID, int, date, and text fields; range facets over
  int, float, double, and date fields with fixed or calendar gaps; query
  facets with arbitrary named query buckets.
- Date histograms: calendar gaps (day, week, month, quarter, year) stepped in
  a request or per-facet time zone, date-math bounds, every bucket returned in
  order with zero counts included, daylight-saving changes handled.
- Nesting: sub-facets under buckets, metrics per bucket, and a ranked
  `top_docs` (or `fusion`) list per bucket, all in one request.
- Expression metrics: `avg`, `sum`, `min`, `max`, value counts
  (`value_count`), distinct counts (`cardinality`), `percentile`, and exact `percentile_rank` over value
  expressions (`sum(price_f * qty_i) / sum(qty_i)`), at query level or per
  bucket; facets can sort by a named metric.
- [Mergeable sketch states](guide/faceting.md#mergeable-sketch-states):
  `percentile_state` and `cardinality_state` export versioned t-digest and
  distinct-count states, and `percentile_merge` / `cardinality_merge` merge
  states from other collections or shards server-side.
- Easy [multi-select navigation](guide/faceting.md#easy-multi-select-with-selected):
  put choices in each facet's `selected` array. Luxir builds the filters and
  automatically counts alternatives with the other facets' selections applied.
  `domain` overrides and `except_ops` routing allow custom filtering behavior.
- [Group counts](guide/faceting.md#counting-groups-and-distinct-keys): under a
  collapsed list, facets count distinct groups by default (products rather than
  variants), including multi-select counts; `count_unit` selects documents
  instead.
- Facet controls: limit, mincount, and a missing bucket. Counts are exact by
  default.
- [Bucket order and paging](guide/faceting.md#bucket-order-and-paging): sort
  field facets by count, value, or metrics, page through values in value
  order with `after`, and page through key tuples of several fields with
  [composite buckets](guide/faceting.md#composite-buckets).

## Vector search

- Dense vector fields, single- or multi-valued; the column store is
  the source of truth, so there is no separate vector store to keep in sync
  and deletes, updates, and merges apply to vectors as they do to text.
  Metrics: L2, inner product, cosine (normalize-on-write by default), and
  Hamming for binary vectors.
- [Column encodings](guide/vector-search.md#column-encoding) per field: `f32`
  (default), `f16`, `bf16`, or `sq8` (per-vector scalar quantization, one byte
  per dimension plus 8 bytes). At 768 dimensions, `sq8` takes about a quarter
  of the space of `f32`. Changing the encoding needs no reindex: merges
  re-encode existing segments.
- [Binary vectors](guide/vector-search.md#binary-vectors): one bit per
  dimension, compared by Hamming distance with an exact scan. Float embeddings
  are binarized by sign.
- [Matryoshka truncation](guide/vector-search.md#truncate-matryoshka-embeddings):
  `truncate_dims` stores and searches only the leading dimensions, and accepts
  full or already truncated vectors.
- Exact kNN (a scan of the stored column) and approximate search through
  per-segment IVF indexes (RaBitQ codes by default, or PQ, configured per
  field), mixed per segment by a size gate. Approximate
  candidates are rescored against the stored column, so the recall recovery
  costs no extra storage.
- Filtered kNN applies filters inside the vector search and adaptively deepens
  ANN breadth instead of post-filtering. Each segment chooses between its index
  and an exact scan of the filtered vectors by modeled cost, and switches to
  exact mid-query when the index turns out more expensive. `exact: true` gives
  the exact filtered top-k, which also serves as the ground truth for
  measuring recall.
- Multi-valued vector fields collapse to one hit per document at its best
  similarity, with adaptive over-fetch so `k` documents still come back.
- [Nearest groups](guide/vector-search.md#nearest-groups): with
  `unit: "groups"`, `k` counts distinct collapse keys, so many close neighbors
  from one product or document take only one place.
- [Passage search for RAG](guide/rag.md): split a document into chunks, each with its own
  vector. Return the best chunks with their document's title, or documents with their
  [nearest chunks](guide/nested.md#matched-chunks), filtered by who may read them.
- ANN indexes are segment overlays: built at commit from the vector column and
  carried through merges automatically, without reindexing documents.
- Effort knobs: `k`, `refine_candidates`, `exact`, and per-engine knobs under
  `ivf` (`nprobe`, `min_scan_fraction`).
- `similarity` threshold in the metric's own space (maximum L2 distance,
  minimum dot product or cosine), with Elasticsearch `knn.similarity`
  semantics: below-threshold neighbors leave results, counts, and facets.
- Exact vector search returns the same results in parallel and serial runs.
  Approximate RaBitQ search can, rarely, differ between parallel runs because
  its confidence pruning shares a bound across scan tasks; `max_parallel: 1`
  makes it repeatable.
- Sparse vector fields (`sparse_vector`) accept string keys and uint32 ids
  in one vocabulary. Document weights use binary16 precision. The `sparse`
  query scores by dot product, and `rank_feature` by a saturation, log or
  sigmoid function of one dimension. See [Sparse vector](guide/query-reference.md#sparse-vector).

## Geo

- Geo point fields, quantized to about a centimeter, single- or
  multi-valued, with an optional two-dimensional points index. Points are
  `[lon, lat]` arrays (GeoJSON order), `{"lat", "lon"}` objects, GeoJSON
  `Point` objects, `"lat,lon"` strings, WKT `POINT` strings, or geohashes.
  `_p` and `_ps` suffix templates; per-field `ignore_malformed` and
  `ignore_z_value`.
- Bounding-box queries (dateline-aware), great-circle distance queries, and
  polygon queries over a union of polygons with holes, usable as the main
  query, as a non-scoring filter, or as a boolean clause.
- Requested geo fields come back in their ingest shape, `[lon, lat]`, or
  `[[lon, lat], ...]` for a multi-valued field, so results index back
  unchanged.

## API surfaces

- HTTP/JSON: search (GET with URL parameters for a bookmarkable search, or
  POST), update (JSON and NDJSON), schema, collection create, delete, and
  list, stats, and health. `?pretty` for humans; every body ends with a
  newline.
- gRPC: streaming search, unary and streaming update, schema and collection
  admin, stats, the standard health service, and known-symbol reflection.
  Search results are natively columnar.
- One vocabulary: both surfaces share the protobuf message model, so a shape
  learned over HTTP is the message a generated client sends.
- Strict validation everywhere: unknown keys are errors, nesting depth and
  sizes are bounded, and the public port is treated as hostile input.
- One error shape everywhere: `{kind, code, message}`, in-band and in HTTP
  error bodies and gRPC status details alike. `kind` fixes the transport
  status; `code` is the stable key.
- Request and response correlation ids, and a per-request freshness bound
  (`freshness_ms`) on reads.

## Operations

- Storage: filesystem (memory-mapped reads) or in-memory. Collections are
  independent indexes below one data directory.
- Crash-safe commits: after a crash, Luxir reopens the last durable commit.
- One writer per data directory, enforced by a lock; `--read-only` nodes serve
  a directory that another process is writing.
- Index on a [shared filesystem](guide/operations.md#shared-filesystem) or on
  [S3](guide/operations.md#direct-s3-writer-experimental) (experimental): a
  writer can start, index, commit, and exit, and the next one with the same node
  id continues from its last commit, on any machine. Only one writer at a time
  can commit. While one is still running, a second one is refused on a shared
  filesystem, and takes over on S3.
- [Replication](guide/replication.md): followers keep a verified, continuously
  updated copy of a writer's collections and serve searches from it. Writes can
  wait until followers serve them, and reads can wait for a given commit.
  `luxir promote` turns a follower's copy into a writer.
- Background merging that parallelizes inside a single merge, admitted
  against a node-wide indexing-RAM budget. `--max-ram-mb` sizes the whole node
  from one number (25% of system or cgroup RAM by default).
- [Swap, rename and split](guide/operations.md#collection-lifecycle) collections: build a
  new version of an index beside the live one, then swap their names in one request. No
  files move.
- [Memory pressure](guide/operations.md#memory-pressure-admission): a node close to its
  memory limit refuses new work with a retryable error instead of running out. It
  also stops taking documents [before its disk fills](guide/operations.md#running-out-of-disk).
- [Crash reports](guide/operations.md#crash-reports) name the requests that were running,
  and [slow-operation logs](guide/operations.md#operational-logs) include the search itself.
- [File integrity](guide/operations.md#file-integrity-checks): every committed file has a
  recorded digest, and each copy to another node is verified against it.
- [Readiness](guide/operations.md#readiness-and-load-balancers) for load balancers and
  Kubernetes (`/ready`), and systemd notification and watchdog support.
- A [search-only listener](guide/security.md#listeners), and gRPC over a
  [Unix domain socket](guide/operations.md#unix-domain-socket) for clients on the same host.
- [Copies in a bucket](guide/operations.md#bucket-sync-experimental) (experimental): a
  writer with local storage publishes its commits to S3, and read-only nodes serve
  searches from there through a local cache.
- Operational statistics per node and per collection (`/_stats`, scraped as
  `/metrics`), as JSON or Prometheus text from one response: request, search,
  ingest and background rates and latencies, memory budgets and allocator
  state, and opt-in collection state (documents, segments, bytes, merges,
  inverters, cache counters, per-collection search and ingest activity) and
  process, host and cgroup statistics.
- TLS and mutual TLS on every listener and between replication nodes, an
  optional FIPS mode on the validated OpenSSL FIPS provider, loopback-only
  listeners by default, and administration on its own ports. Luxir runs behind
  your application, like a database, inside your own network boundary, and does
  not manage users, roles, or API keys. See [Security](guide/security.md).

## Plugins

[Compiled-in plugins](dev/plugins.md) add query types, search operations, field types,
analysis components, value functions, merge policies, storage backends, and HTTP routes.

## Status

Luxir is pre-1.0 and moving fast; interfaces can change without
back-compat. This page lists shipped capabilities; the
[operations guide](guide/operations.md#what-a-deployment-supplies) lists what a
deployment supplies itself.
