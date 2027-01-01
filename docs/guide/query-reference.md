# Structured query reference

Every structured query is a JSON object with exactly one query arm, and every
arm is a node that composes anywhere: under boolean clauses, in filters, inside
wrappers, as a kNN filter domain, or as a fusion source. The
[query language](query-language.md) is a string syntax for the same tree.
This page is the field-level reference for the arms. It doubles as the
function reference for
the [query language](query-language.md): a function's name is the arm's JSON
name and its arguments are the arm's fields, so `fuzzy(smith, field=name_s,
max_edits=2)` and the JSON below mean the same thing.
[Queries and search operations](searching.md#queries-and-search-operations)
explains how a query selects and scores documents while operations collect
results, and links the protobuf definitions shared by JSON and gRPC.

```http
POST /collections/books/_search

{"query": {"match": {"title_t": "dune"}}, "fields": ["id"], "count_limit": -2}
```

```json
{
  "found": 2,
  "docs": [
    {
      "id": "b1"
    },
    {
      "id": "b2"
    }
  ]
}
```

Add `?explain=request` to an HTTP query to see the canonical request after
shorthand expansion.

A bare field name picks a representation by operation: text operations use
the field's `search` binding, value operations (`any_of`, ranges, facets,
sorts, metrics) use its `value` binding, and `f__label` or `f__self` selects
one representation directly. See [default bindings for variants](schema.md#default-bindings-for-variants)
and the [worked example](searching.md#field-bindings).

## Clause names

Any structured query object accepts an optional sibling `name`, unique within
its result list: `{"name":"recent","range":{"field":"answers.date","lte":"2012-04-08"}}`.
A name references the subtree; it does not wrap it or change scores, equality,
planning or cache keys. Expression strings have no name syntax, but the
structured `expr` arm may be named. `matched_queries` reports names per hit
(see [Named queries](#named-queries)), and row operations use `domain.replay`
to select a named clause's matching descendant rows. See
[Per-row operations](searching.md#per-row-operations) for eligibility and errors.

## Match all and exists

```json
{"all":true}
```

`all` matches every live document with a constant score.

```json
{"exists":{"field":"year_i"}}
```

`exists` matches documents that supplied at least one accepted value for the
field. The expression shorthand is `year_i:*`.
Bare exists uses primary presence; an explicit selector tests that physical
representation's presence.

## Match

`match` applies the field's query-time conversion and analyzer (or a
[query-time analyzer](#query-time-analyzer)):

```json
{
  "match": {
    "field": "title_t",
    "val": "Dune Messiah",
    "operator": "and"
  }
}
```

The HTTP dialect also accepts the field-name form:

```json
{"match":{"title_t":"dune messiah","operator":"and"}}
```

| Field | Meaning |
|---|---|
| `field` | Field to query. Required. |
| `val` | Value to analyze or coerce. Required. |
| `operator` | `or` (default) or `and` for several analyzed terms. |
| `min_match` | Minimum analyzed terms that must match; overrides `operator` and is clamped to the term count. |
| `case_insensitive` | Ignore simple Unicode case on indexed TEXT/STRING/ID; numeric/date ignore it. Default `false`. |
| `analyzer` | Optional [registered analyzer name](#query-time-analyzer) for the value. Text fields only. |
| `fuzziness` | Match each analyzed term fuzzily: `AUTO`, `AUTO:low,high`, `0`, `1`, or `2`, as in [Fuzzy](#fuzzy). Unset means exact terms. |
| `prefix_length`, `max_expansions`, `transpositions` | The [Fuzzy](#fuzzy) options of the same names, per term. Only with `fuzziness`. |
| `fuzzy_rewrite` | The fuzzy `rewrite` for each term. Only with `fuzziness`. |

Text values are analyzed with the resolved field analyzer. String values use
their normalizer, if configured, and match as exact terms. Both need an
indexed field; `match` on a column-only string is an error. Numeric and date
values are coerced through the same rules as indexing and matched through
their columns.

With `fuzziness`, each analyzed term (or the single STRING/ID term) becomes a
fuzzy query on that term, and `operator` and `min_match` combine those fuzzy
clauses exactly as they combine exact terms:

```json
{"match":{"title_t":"quikc brwon","operator":"and","fuzziness":"AUTO"}}
```

AUTO picks each term's edit distance from its own length. Numeric and date
fields reject `fuzziness`. The expression form is
`match(quikc brwon, field=title_t, operator=AND, fuzziness=AUTO)`.

IP `match` literals accept an address or CIDR. Host bits are masked, so
`10.1.2.3/8` matches `10.0.0.0/8`; `2001:db8::/32` matches that IPv6 network.
IP `any_of` members and range bounds require single addresses. Strict and
inclusive range bounds follow address byte order. IP fields reject
`case_insensitive`, prefix, wildcard/regexp, and fuzzy matching. See
[IP addresses](schema.md#ip-addresses).

With `case_insensitive`, each analyzed TEXT token or normalized STRING/ID
value matches indexed terms that differ only in simple Unicode case: `FOO`
matches `foo` and `Foo`, and `k` matches the Kelvin sign. All indexed variants
of one token score as one word, with the exact case of the query preferred
slightly. The analyzed/normalized query token has frequency weight 1.0;
other case variants have weight 0.9. Weighted frequencies are summed per
document before BM25 saturation, with shared statistics (maximum document
frequency and summed total term frequency). A rare spelling gets no extra
IDF. These term weights do not affect field lengths. `operator`, `min_match`, and
boosts still apply over the analyzed query tokens. Filters match the same
variants without computing scores.

If analysis already erases the token's case, ordinary term lookup and scoring
are retained. Case expansion is slower than using a folding TEXT variant such
as `_t`, `_un`, or `_wl`; prefer those for frequent case-blind matching.
Alternates come from the token **after query-time analysis**, without analyzing
them again. Case-preserving stemmed fields can therefore be lopsided: KStem
stems only lowercase words, so `ponies` can become `pony` while `PONIES` stays
`PONIES`; case expansion cannot bridge the different stems.

Numeric and date fields ignore the flag. Simple case folding is one-to-one,
so sharp s (U+00DF) does not match `SS`. For frequent case-blind STRING matching,
prefer a [STRING normalizer](schema.md#string-normalization-and-length) with
`lowercase` or `nfkc_cf`, so ordinary `match` uses an exact term lookup.

## Exact membership (`any_of`)

`any_of` matches any listed value in the value representation. With the
`authors` collection from [Documents and values](documents.md#field-variants):

```http
POST /collections/authors/_search

{
  "query": {
    "any_of": {
      "field": "author_name",
      "values": ["Neal Asher"]
    }
  },
  "fields": ["id"],
  "count_limit": -1,
  "sort": "id"
}
```

```json
{
  "found": 3,
  "docs": [
    {
      "id": "b1"
    },
    {
      "id": "b2"
    },
    {
      "id": "b4"
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `field` | Field to query through its value binding, or an explicit selector. Required. |
| `values` | Exact values; any matching value admits the document. |

STRING, TEXT, and ID exact membership requires indexed terms. Numeric, boolean, and date
representations can use their columns. DATE members are exact instants in
the field's unit: an ISO member uses its floored start, even for a partial
date. Members outside the stored date domain are dropped. Match/range date
literals retain their granularity windows.

STRING literals are whole values and use the same normalizer as ingest. TEXT
literals use exact token membership: each value must analyze to at most one
term. For example, `author_name__self` with `"Neal!"` looks up `neal` and
matches all six books. A value producing zero terms matches nothing. For
multiple terms, use match, phrase, or a whole-value string variant.

The expression forms are `field:=value` and `field:=(v1, v2)`; see
[exact values](query-language.md#exact-values).

## Boolean

```json
{
  "boolean": {
    "required": [
      {"match":{"title_t":"dune"}}
    ],
    "filter": [
      {"range":{"field":"year_i","gte":1960}}
    ],
    "optional": [
      {"match":{"author_s":"Herbert"}}
    ],
    "prohibited": [
      {"match":{"status_s":"withdrawn"}}
    ],
    "min_match": 0
  }
}
```

| Field | Meaning |
|---|---|
| `required` | Must match and contributes to score. |
| `filter` | Must match without contributing to score. |
| `optional` | Contributes to score; constrains only an optional-only boolean unless `min_match` says otherwise. |
| `prohibited` | Must not match. |
| `min_match` | Required number of optional clauses. `0` uses the contextual default. |

With any `required` or `filter` clause, optional clauses rank coincident hits
but do not constrain the match set by default. With only optional clauses, at
least one must match. Set `min_match` to make the optional group an explicit
constraint.

## Filters, routing, and domains

The `filter` list of a `top_docs` operation (and of the request shorthand)
holds non-scoring queries ANDed with the main query. Each entry is a bare
expression string, a structured query object, or a wrapper. The wrapper adds
`except_ops` when sibling operations should not see the filter, or
[`selection`](#selections) for a choice that a user makes within the results:

```json
"filter":[
  {"match":{"status_s":"active"}},
  {"query":"brand_s:acme","except_ops":["brands"]}
]
```

The filter still restricts the document results, but the named operations in
`TopDocs.ops` run without it: a `brands` facet keeps showing every brand while
the result list is narrowed to one. Names must be distinct, nonempty keys in
that map. Routing is supported by both JSON and protobuf; Fusion filters and
Fusion source filters do not accept `except_ops`.

An operation in `SearchRequest.ops`, `TopDocs.ops`, or a bucket's `ops` may
also set a `domain`:

```json
"brands": {
  "field_facet": {"field":"brand_s"},
  "domain": {"query":"stock_s:yes", "apply_parent_filters":true}
}
```

`domain.query` replaces the incoming document set with that query's matches
across the operation's view. Without it, the operation inherits its incoming set.
`domain.filter` adds local constraints in either case. Each filter sees the
same incoming set, and a replacement query runs over the documents that pass
all local filters. With a replacement query, `apply_parent_filters: true`
reapplies the owning list's filters, including facet selections, before the
local filters and respects `except_ops`. It defaults to
false and requires `domain.query`; it does not restore the parent's query or
ancestor matching query. Beneath buckets, a reset preserves every enclosing
bucket identity, including group key equality; see
[bucket domain resets](faceting.md#bucket-domain-resets). Domain overrides
are not supported directly in `Fusion.ops`. Selection queries in enclosing
query-facet buckets are re-evaluated in the reset scope, outer to inner.

### Selections

There are two kinds of filter, and both are strict: no document gets past either.
An ordinary filter says what the list is about, such as one shop, or things in stock. A
*selection* is a choice that a user makes within the results, such as a brand or a
price range. They differ when a list has [few results](#few-results) and accepts
corrections and documents that lack a word:

1. The words match documents.
2. The ordinary filters apply.
3. Luxir counts what is left. With too few, the words relax, and it goes back to 1.
4. The selections apply.

Someone looks for `waterproof hiking boots` in one shop that has three of them. The
shop is an ordinary filter, so the list goes on with other hiking boots of that shop. Then
someone with a list of 21 boots moves a slider to 150 and more. That is a selection, so
9 of the 21 stay. As an ordinary filter it would leave too few, and
bring in products that were not in the list before.

The values in [`selected`](faceting.md#easy-multi-select-with-selected) of a facet are
selections. Mark others, such as a slider, a switch or a category tree, with `selection`:

```json
"filter":[
  "shop_s:north",
  {"query":"price_i:[150 TO *]","selection":true},
  {"query":"brand_s:acme","except_ops":["brands"],"selection":true}
]
```

`except_ops` alone does not make a selection. If the selections leave no document at
all, the words relax all the same, so that the page is not empty.
[Pins](searching.md#pinned-results) can be told to ignore selections.

## Phrase

The common form analyzes one text value:

```json
{"phrase":{"field":"title_t","text":"way of kings","slop":0}}
```

Set exactly one input form:

| Field | Meaning |
|---|---|
| `text` | One unanalyzed string; the field analyzer produces the phrase terms and positions. |
| `words` | Unanalyzed word strings, each passed through analysis. |
| `terms` | Already analyzed string terms. |
| `terms_bin` | Already analyzed byte terms for typed protobuf callers. |
| `positions` | Optional explicit positions aligned with `words`, `terms`, or `terms_bin`, including any marks. |
| `slop` | Maximum spread of query-adjusted positions. Default `0`; must be non-negative. |
| `analyzer` | Optional [registered analyzer name](#query-time-analyzer) for `text` or `words`. Incompatible with `terms` and `terms_bin`. |

On fields with `endpos: true`, [value marks](query-language.md#phrases-at-value-boundaries)
anchor a phrase to the beginning or end of one value.

Slop is not simply the number of intervening words. An adjacent transposition
costs `2`, and multi-valued text fields have a position gap of `100`. See
[Query language: terms and phrases](query-language.md#terms-and-phrases).

## Match phrase prefix

A phrase whose last word is a prefix, for search-as-you-type:

```json
{"match_phrase_prefix":{"field":"title_t","text":"way of ki","slop":0,"max_expansions":50}}
```

| Field | Meaning |
|---|---|
| `field` | Positional TEXT field. Required. |
| `text` | Unanalyzed text. The field analyzer produces the phrase terms; the last analyzed word is the prefix. |
| `slop` | Same as `phrase` slop. Default `0`; must be non-negative. |
| `max_expansions` | Maximum terms the prefix expands to. Unset or `0` uses the default `50`; negative values are rejected. Operator [expansion limits](#expansion-limits) apply; above `50` the prefix must also meet `search.multiterm-min-prefix-length`. |

The prefix expands to the first `max_expansions` indexed terms that start
with it, in term (byte) order across all segments, not the most frequent
ones. A short prefix on a large vocabulary can therefore miss the words a
user meant; type more of the word or raise the cap. The phrase then matches
with any expansion in the last position: `"quick bro"` matches
`quick brown` and `quick brother`. The phrase is matched once over the union
of the expansions' postings rather than once per expansion, and the last
position scores as one term whose document frequency is the expansions'
combined. Phrases with an expanded position do not use block-max pruning.

A single word with [value marks](query-language.md#phrases-at-value-boundaries)
expands and matches within those marks. Without marks, a single word matches
documents containing any expansion. A string made only of marks follows the
same rules as `phrase`. Other text that analyzes to no words, or a prefix with
no indexed expansion, matches nothing. The expression form is
`match_phrase_prefix('way of ki', field=title_t, slop=1)`.

## Prefix

```json
{"prefix":{"field":"title_t","prefix":"mess"}}
```

`prefix` matches a literal beginning on indexed terms or numeric columns.
TEXT fields apply multi-term normalization without tokenizing. STRING uses
its normalizer if present, and ID uses the bytes verbatim. An empty term
prefix matches documents with at least one indexed term for the field.

| Field | Meaning |
|---|---|
| `field` | Indexed TEXT, STRING, or ID field, or an INT, FLOAT, DOUBLE, or DECIMAL column. Required. |
| `prefix` | Literal prefix. On term fields, `*`, `?`, and backslashes are literal characters. Required. |
| `case_insensitive` | After normalization, also match other simple Unicode case forms. Default `false`. |
| `max_expansions` | Unset or `0`: every term with the prefix. Any positive `N` (no upper bound): in each segment, only the `N` terms with the highest document frequency (ties keep the lower term). |

A short prefix over a large dictionary can expand to hundreds of thousands of
terms, and an unscored or exactly counted request then reads every one of their
postings lists. `max_expansions` bounds the selected postings lists, while
selection still scans every matching term. The terms are chosen per segment,
so a term just outside the cut can match in one segment and not in another.
Both capped and complete expansions are subject to any operator-configured limits in
[Expansion limits](#expansion-limits). Selection memory counts toward the
request memory ceiling.

With `case_insensitive`, the entire prefix is normalized once, then matched
through a case-alternating automaton. TEXT, STRING, and ID are supported, and
queries are constant-scoring. `max_expansions` selects by document frequency
across the accepted case variants. The expression form is
`prefix(err, field=body_w, case_insensitive=true)`.

On a numeric column, `{"prefix":{"field":"year_i","prefix":"19"}}` finds
19, 190 through 199, 1900 through 1999, and so on. Any value in a
multi-valued field can match. An empty prefix matches documents with a value.

Type decimal digits with an optional sign. A decimal point fixes the size
of the number, so `19.` finds values from 19 up to but excluding 20.
`.5` is shorthand for `0.5`. INT accepts whole digits only. No number is
written with extra zeros in front, so `019` finds nothing.

FLOAT and DOUBLE use the shortest decimal that reads back as the stored
value, written without an exponent and padded with zeros as needed after
the point. For example, `19.50` finds 19.5 and 19.503. Negative zero
matches `-0`. Nonempty prefixes skip NaN and infinities. DECIMAL uses
the field's scale. Extra fractional digits can match only when they are zeros.

Numeric prefixes accept any `max_expansions` value and ignore it and
`case_insensitive`. Term expansion limits, including the minimum prefix
length, do not apply to numeric columns.

## Wildcard

```json
{"wildcard":{"field":"title_t","pattern":"du*"}}
```

| Field | Meaning |
|---|---|
| `field` | Indexed term field. Required. |
| `pattern` | `*` matches any bytes, `?` matches one codepoint, `\` escapes the next character. Required. |
| `case_insensitive` | Literal characters also match their other simple Unicode case forms. Default `false`. |

The pattern matches an entire indexed term. On TEXT fields, literal characters
fold the way the field folds text, while `*`, `?`, and escapes are syntax and
never fold; STRING fields also normalize literal characters; ID fields use
literals verbatim. With `case_insensitive`, each literal character, escaped or
not, also matches the lower, upper, and title forms of its folded form, so
`err*` matches `ERROR` and `Error` on a case-preserving field. Wildcard
queries are constant-scoring. The expression form is
`wildcard(du*, field=title_t)`, or
`wildcard(du*, field=title_t, case_insensitive=true)`.

## Regex

```json
{"regex":{"field":"title_t","pattern":"dune|kings"}}
```

| Field | Meaning |
|---|---|
| `field` | Indexed term field. Required. |
| `pattern` | Anchored whole-term regular expression: `\|`, concatenation, groups, repetition, `.`, and character classes. Required. |
| `case_insensitive` | Literals and character classes also match their other simple Unicode case forms. Default `false`. |

The match is anchored to the whole indexed term, so `mess` does not match
`messiah` but `mess.*` does; `^` and `$` are literal characters. On TEXT
fields, literal characters fold the way the field folds text; character
classes and ranges are codepoint-exact. STRING fields also normalize literal
characters; ID fields use literals verbatim. With `case_insensitive`, literals
also match their other simple Unicode case forms, and character classes and
ranges add the case forms of their members before negation: `[a-c]` matches
`B`, and `[^a]` rejects both `a` and `A`. Regex queries are constant-scoring.
The expression form is `regex(dune|kings, field=title_t)`. Case expansion counts
toward the pattern complexity budget.

## Fuzzy

```json
{
  "fuzzy": {
    "field": "author_s",
    "term": "herbet",
    "fuzziness": "AUTO",
    "prefix_length": 1,
    "max_expansions": 0
  }
}
```

| Field | Meaning |
|---|---|
| `field` | Indexed term field. Required. |
| `term` | Term to compare. TEXT normalizes/folds without tokenizing; STRING uses its normalizer if present; ID uses it verbatim. Required. |
| `max_edits` | Edit distance from `0` to `2`. Unset means `AUTO`. |
| `fuzziness` | Elasticsearch-style alternative to `max_edits` (set at most one): `AUTO` (the same as `AUTO:3,6`), `AUTO:low,high` (`0` edits for terms shorter than `low` code points, `1` for terms shorter than `high`, otherwise `2`), or `0`, `1`, `2`. `AUTO` is case-insensitive. |
| `transpositions` | Count swapping two adjacent characters as one edit (Damerau, optimal string alignment). Default `true`. |
| `prefix_length` | Leading code points that must match exactly. Unset defaults to `1`; explicit `0` disables it. |
| `max_expansions` | Maximum term expansions, closest first. Unset or `0` uses the default `50`; a positive value pins the requested cap. |
| `rewrite` | How the expanded terms run; see below. Default `top_terms_blended_freqs`. |
| `rewrite_size` | For the `top_terms*` rewrites, keep at most this many terms. Unset or `0` leaves it to `max_expansions`. |

Distance counts Unicode code points, not bytes: `cafe` is one edit from
caf&eacute;, and `AUTO` and `prefix_length` count code points too. Bytes that are
not well-formed UTF-8 count one each.

| `rewrite` | Expansion | Scoring |
|---|---|---|
| `top_terms_blended_freqs` | Closest terms, capped. | BM25 with one blended (maximum) document frequency across the kept terms, scaled by each term's similarity, so a rare misspelling never outranks the common spelling. |
| `top_terms` | Closest terms, capped. | BM25 with each term's own statistics, scaled by its similarity: a rare variant can outrank the exact term. |
| `top_terms_boost` | Closest terms, capped. | A constant per term: the boost times the term's similarity (`1 - edits / length`). |
| `constant_score` | Every term within the distance; `max_expansions` and `rewrite_size` do not apply. | One constant score. |

Terms past the cap are dropped without a response warning, and no other cap
applies to a fuzzy query's own expansion. `constant_score` keeps every term,
so the operator's [expansion limits](#expansion-limits) apply to it. Filter
context is constant-scoring, but uses the same expansion set and match set as
scoring. Simple-query syntax still warns when it clamps an unsupported edit
distance before constructing the fuzzy query.

## Range

```json
{"range":{"field":"year_i","gte":1960,"lt":1970}}
```

Use at most one lower bound (`gte` or `gt`) and one upper bound (`lte` or
`lt`). Omit one side for an open range. With no bounds, the range becomes an
exists query.

Numeric and date fields compare column values. A NaN in a float or double
field is outside every range that has a bound. Date bounds accept epoch
numbers in the field's unit (`ms` or `ns`), ISO-8601, partial dates, and date math; see
[Dates and time zones](dates.md). String, ID, and text fields range over indexed
terms in byte order with constant scores. Text bounds receive the field's
normalization/folding but are not tokenized; STRING bounds use its normalizer.
The bare field uses the value binding, including a range with no bounds.
A term range with a bound needs an indexed field.
Term ranges are subject to any operator-configured [Expansion limits](#expansion-limits).

## Expansion limits

Prefix, wildcard, regex, term-range, fuzzy, and `case_insensitive` match queries
expand against the field's term dictionary, so their cost grows with its cardinality. Every
expansion limit is an operator opt-in, off by default. With limits off, a broad
pattern on a high-cardinality field simply runs. Operators exposing a public
endpoint can set these options to bound dictionary work and postings estimates.

When a configured limit is exceeded, the request fails with
`RESOURCE_EXHAUSTED`, naming the query and limit, never a truncated match set.
A request cannot raise or disable an operator limit. The outcome depends only
on the request's total, not timing, though work can run slightly past a limit
before the request stops. A clause whose set is already in the query cache,
filter or not, scans nothing and counts nothing: a request that exceeded a limit
can pass once the set is there. In a segment that has a
[table](operations.md#tables-for-fuzzy-queries) for the field, a fuzzy query is
charged for its time, as the number of terms it would examine in that time
without one. As a rule that is far fewer, but it can be a few times as many where
terms often begin alike. So the outcome of a query near the terms-examined limit
can also change when a table is built.

| Error code | Cause |
|---|---|
| `too_many_expansions` | A query expands more terms in one segment than the configured cap. A merge can change whether the query passes. |
| `too_many_terms_examined` | Dictionary scans, matching or not, exceed the request-wide configured visit limit, including fuzzy scans and refills. |
| `too_many_expansion_postings` | The summed docFreq of selected terms exceeds the configured request-wide estimate limit. This counts estimated postings, not postings decoded; fuzzy's scored rewrite does not count toward it. |
| `pattern_prefix_too_short` | An unbounded prefix, wildcard, or regex query has fewer literal leading bytes than the configured minimum. This rule looks only at the normalized pattern, never the index or cache. `simple_query` searches a shorter prefix as a word instead. |

A term prefix query with `max_expansions` keeps at most that many terms per segment.
The selected count is subject to any configured `too_many_expansions` cap, and
its scan counts toward any configured terms-examined budget. The sampling pass
behind an estimated `found` reuses the search's expansions, so it adds nothing
to the budget. `any_of` term
lists are not capped by term count because the request already lists every
term. Finite patterns such as `(dune|kings)` are exempt from the minimum literal
prefix rule. Case-insensitive matching does not shorten the measured literal.
Match, fuzzy, term ranges, and facet term filters are also exempt from that rule.
See [Operations](operations.md) for the server settings.

### Range fields

On a `long_range`, `double_range`, or `date_range` field, the query compares
each stored interval with the query interval. `relation` picks the test:

| `relation` | A document matches when its interval |
|---|---|
| `intersects` (default) | overlaps the query interval |
| `contains` | covers the whole query interval |
| `within` | lies inside the query interval |

```json
{"range":{"field":"open_hours","gte":9,"lte":17,"relation":"contains"}}
```

Bounds follow the matching scalar type's range-query rules. For example,
fractional long bounds round inward to integer endpoints; ingest requires
integral long endpoints. Malformed bounds are errors even when another bound
already makes the query empty. See [Range types](schema.md#range-types) for
strict ingest validation and supported endpoint domains.

A partial date names its whole granule: `gte: "2024-06"` includes June from
its first millisecond and `lte: "2024-06"` through its last; `gt` and `lt`
exclude the named granule. Luxir uses this rule at ingest too. Elasticsearch
and OpenSearch differ: when they ingest a range field, a partial-date `lte`
such as `"2024-06"` does not extend to the end of the month. Ingest uses UTC for dates without an explicit
offset; query dates use the request's time zone and `now` follows the scalar
`date` rules.

An open query side and an open stored end are unbounded within the endpoint
domain: `{"gte":50}` contains every value from 50 up. For doubles, open ends
are `-Infinity` and `Infinity`, and explicit infinities at those ends are
equivalent. NaN is an error. `gt: "Infinity"` and `lt: "-Infinity"` match
nothing. Negative zero sorts below positive zero. Long and date open ends
extend to the int64 limits.

A `match` on a range field, and `field:[a TO b]` in the
[query language](query-language.md), are `intersects` queries; `match` with
one value finds intervals containing it. Field literals also work in
`simple_query`, for the names in its [`qualifiers`](#qualifiers). `multi_match`
accepts explicitly named range fields in both modes, applies field weights, and
skips literals that cannot coerce to an endpoint, as for numeric fields.
Wildcard field selectors do not select range fields. `relation` is rejected on
other field types unless it is `intersects`.

Returned intervals omit open ends. Date endpoints follow the request's
`date_iso`, `date_ms`, or `date_ns` output mode in ROWS and COLUMNS responses,
with epoch milliseconds as the default. Multi-valued range fields, sort,
facets, collapse, value expressions, and `any_of` on range fields are not
supported.

## Constant score and boost

Replace every child score while retaining its match set:

```json
{
  "constant_score": {
    "query": {"match":{"status_s":"active"}},
    "score": 1.0
  }
}
```

`score` defaults to `1.0`; explicit `0` is legal.

Multiply child scores without changing matches:

```json
{
  "boost": {
    "query": {"match":{"title_t":"dune"}},
    "boost": 2.0
  }
}
```

`boost` defaults to `1.0` and must be finite and non-negative. HTTP also
accepts a numeric sibling as input sugar:
`{"match":{"title_t":"dune"},"boost":2}`. Canonical output uses the wrapper.

## Rescore

Keep the child query's matches and replace each hit's score with a value
expression:

```json
{
  "rescore": {
    "query": {"match":{"title_t":"dune"}},
    "expr": "score * $weight + log1p(popularity_i)",
    "vars": {"weight": 10}
  }
}
```

| Field | Meaning |
|---|---|
| `query` | The child query. Its matches are the rescored set. Required. |
| `expr` | A numeric value expression; `score` is the child's score and column names read the document's values. Required. |
| `vars` | Scalar values for `$name` references in `expr`. |
| `min_score` | Optional. Documents whose rescored value is below it do not match. |

The expression uses the same value-expression language as sorting (arithmetic,
`def`, math such as `exp` and `pow`, comparisons and `?:` conditionals,
`random`, reducers, and the Elasticsearch-style `gauss_decay`, `exp_decay`,
and `linear_decay` decay functions; see
[Searching](searching.md#sort-expressions-in-detail),
[Decay functions](searching.md#decay-functions), and
[Value expressions](value-expressions.md) for the bitwise operators, trigonometry,
date parts, geo functions, hashing, and `let`) and
must produce a finite value for every matched document. Handle missing values
with `def()` or exclude them with an `exists()` clause in the child query.
The expression form is
`rescore(title_t:dune, expr=score * log1p(popularity_i))`, whose `$vars`
bind from the surrounding expression's `vars` map.

Top-k requests ranked by the expression skip blocks of documents when the
column statistics prove that none of them can reach the current top-k, even
when the child query matches every document. Per-block statistics apply to
numeric and DATE columns in each segment where no document has more than one
value, also when the field is multi-valued. Other segments use segment-wide
bounds, and an expression whose bounds cannot be proven scores every matching
document.

`min_score` is the counterpart of Elasticsearch's `function_score` and
`script_score` `min_score`: it compares the expression output, before any
enclosing `boost`, and removes the document from the match set, so it also
applies when the rescore is a non-scoring filter. In the expression form:
`rescore(title_t:dune, expr=log1p(popularity_i), min_score=2)`. Use
`rescore(q, score, min_score=...)` for a cut-off on any query's own score.

## Simple query

`simple_query` is for raw search-box input and never fails to parse:

```json
{
  "simple_query": {
    "q": "dune | messiah -movie",
    "fields": ["title_t^2","description_t"],
    "operator": "or",
    "min_match": 1,
    "qualifiers": ["title_t","author_s"]
  }
}
```

| Field | Meaning |
|---|---|
| `q` | Raw user input. |
| `fields` | Required non-empty fields for unfielded terms, each with an optional weight as in [Multi-match](#fields-and-weights); weights multiply a field's score, and scores add across fields. Names only, without `*` patterns. |
| `operator` | Default adjacency: `or` (default) or `and`. |
| `min_match` | Minimum top-level optional clauses when the parsed shape can apply it. |
| `qualifiers` | The [names that can be typed as `name:value`](#qualifiers). None by default, so `title_t:dune` is text; `["*"]` allows every queryable field. |
| `analyzer` | Optional [registered analyzer name](#query-time-analyzer) for term and phrase clauses on text fields. Other fields and prefix and fuzzy clauses are unaffected. |
| `typos` | `true` also finds [other spellings](#typos) of plain words. Off by default. |
| `spacing` | Allows splits, joins and changes to marks. Unset follows the letter corrections enabled in each field. |
| `optional_between` | [Words that may be missing between their neighbors](#optional-between-its-neighbors), as a list. Unset is `["and"]` for words searched in text fields with letter corrections enabled, and otherwise none. |

What can be typed:

| Input | Finds |
|---|---|
| `dune messiah` | either word, or with `"operator": "and"` both |
| `+dune` | only documents with it |
| `-dune` | only documents without it |
| `dune \| messiah` | either one, whatever the `operator` |
| `"dune messiah"`, `"dune messiah"~2` | the phrase, exactly or with up to two positions of slop |
| `( ... )` | a group. An opening `(` without a closing `)` groups everything to the end. |
| `mess*` | words that begin so |
| `mesiah~`, `mesiah~1` | similar words, by default with edits for the length of the word, `2` at most |
| `title_t:dune`, `title_t:"dune messiah"`, `title_t:( ... )` | a value, a phrase or a group in one field, if `qualifiers` has the name |
| `year:>=2010`, `year:1980..1989` | years at least 2010, or from 1980 through 1989 |
| `genre:thr*`, `year:19*` | filter values beginning with `thr` or with the digits `19` |
| `title_t:*` | documents with any value in such a field |
| `*`, `*:*` | every document |

`+`, `-` and `|` mean something only at the beginning of the input, after a space
or after `(`, so `rock-n-roll`, `c++` and `dune|messiah` are words, and `|` needs
a space before it. One sign can touch the `|`, as in `dune |-messiah`. A quote
opens a phrase at those same boundaries, or after a `|`, a sign, or a name.
`*` and `~` count at the end of a word. A `\` makes the next character text;
the characters that can need one are `+ - | ( ) * ~ : < > .`, the quote delimiters and
`\` itself. Input with every one of them escaped is searched as words: `\*:\*`
is not every document.

`U+201C`, `U+201D`, `U+201E`, `U+201F`, `U+00AB`, `U+00BB` and `U+FF02` act
just like `"` and can open or close a phrase in any combination.

What has no word in any of the text fields it searches, such as `&`, is no clause
beside others: with `"operator": "and"`, `rock & roll` needs two words. Nor is a
stop word that all of them drop. One that only some drop stays a clause, and has
to be in one of the others.

`|` makes alternatives of the two clauses beside it, and it binds tighter than
the space. With `"operator": "and"`, `dune | messiah herbert` therefore means
(`dune` or `messiah`) and `herbert`. Use parentheses for the other reading:

```text
dune | (messiah herbert)
```

A `-` clause beside a `|` still excludes, and the `|` reaches through it:
`dune | -messiah | herbert` needs `dune` or `herbert`, and excludes `messiah`.

With `"operator": "and"`, an unsigned group without a name or an adjacent `|`
counts the same as its members. `(dune messiah) herbert` needs all three words,
and `dune (| herbert)` needs both words. `min_match` has no effect under `and`,
including on `dune | messiah` by itself. With `"operator": "or"`, a group counts
as one clause even before its closing `)` is typed.

Such a name right before parentheses searches the group in that field. A name
inside wins, and a sign before the name is for the whole group:

```text
title_t:(dune "god emperor") -title_t:(movie | game)
title_t:(dune author_s:Herbert)
```

A value that the field cannot read, such as `dune` in `year_i:(dune 1965)`, is
searched as if it stood outside the group, with a warning: in the field of the
group around it, or in `fields`.

A name that `qualifiers` does not have is literal text, and what follows it is
searched on its own: `site:(a b)` is the text `site:` and the group, and `site:"a b"` is the
text and the phrase. A sign before the name is for both, so `-site:(a b)` reads
as `-(site: (a b))`, and with `"operator": "and"` they are together one
alternative beside a `|`.

Unsupported syntax in `q` degrades to literal terms or produces a search
warning. Text that a field cannot be asked for does not fail the request
either. In a text field with neither positions nor `stored_phrases`, a phrase
finds the documents with all of its words. A prefix shorter than the server's
minimum is searched as a word. A field that rejects long terms has no match for
a longer value. What can still fail a request for what was typed are the other
[expansion limits](#expansion-limits), which are off by default: a prefix such as
`r*` can exceed any of them, and a fuzzy word the one on examined terms. The
[Quickstart](quickstart.md#forgiving-end-user-search)
shows the intended search-box use.

Expansion fields are resolved through `search` and deduplicated by physical
identity: `author_name` and `author_name__self` from the
[author example](documents.md#field-variants) produce one expansion, with the
larger of their weights. A weight applies to unfielded terms only: a typed
`title_t:dune` has weight `1`.

### Qualifiers

By default no name has a meaning: `title_t:dune` is searched as text.
`qualifiers` lists the names that do. For fields of the schema a list is enough,
and `*` in a name matches any characters:

```json
{"simple_query": {"q": "dune color_attr:red", "fields": ["title_t"], "qualifiers": ["title_t","*_attr"]}}
```

The value must touch the colon. With `title_t` declared, `title_t: dune` searches
for `dune` in the usual fields. The name is left out, and `simple_query`
warns. An empty phrase or group, such as `title_t:""` or `title_t:()`, also
leaves the name out.

`["*"]` allows every queryable field, for a tool whose users know the schema. The
long form says what each name does, and can define names of your own:

```json
{
  "simple_query": {
    "q": "t:dune herbert year:1965",
    "fields": ["title_t^2","description_t"],
    "qualifiers": {
      "t": {"fields": ["title_t^2","alt_title_t"]},
      "year": {"fields": ["year_i"], "filter": true},
      "person": {"fields": ["author_s","editor_s"], "filter": true},
      "*_attr": {"filter": true},
      "author_s": {}
    }
  }
}
```

- `fields` is what a name of your own searches, and `t:*` finds documents with a
  value in any of these fields. A name for fields that can search words follows
  the same rules as the top-level `fields`, including weights. A name for fields
  that can only match values, such as numbers and dates, filters automatically.
  Without `fields` the entry stands for the schema's field with the typed name.
- `"filter": true` matches a whole value in any of the fields, which
  can also be numbers, dates or strings but have no weights. In a text field it
  matches all the terms of the value, or their phrase if the value is quoted and
  the field can match phrases. It restricts the results without scoring them,
  whatever the `operator`: the query above needs `t:dune` or `herbert`, and the
  year. Several filters all apply. For a choice, use `year:(1965 | 1966)`, or
  `year:1965 | year:1966`, which is one filter. A value that no document can
  have, such as one that is too long for the field, finds nothing. Only a value
  without a word in a text field, such as a stop word, is left out as everywhere.
- `"typos": true` on a string filter lets `brand:IBM` find `ibm` when the exact
  value is absent, even below the edit length or with edits disabled for that
  word. If earlier readings find nothing, `brand:NKIE` can find `Nike` and every
  value tied for closest. A filter with
  `typos` needs a string field and cannot have a text field beside it. Under a
  pattern such as `*_attr` it means something for the string fields only. On a name
  that searches text, the name's settings take precedence over the field's settings,
  then the query's. Settings that do not fit are an error of every request, also
  while nobody types the name.
- `"greedy": true` lets a string filter take following plain words as part of
  a value. Every field must be an indexed, unflattened STRING field. This is
  the default for eligible `instant_query` qualifiers. `simple_query` requires
  explicit opt-in. With `"typos": true`, the filter can also correct joined
  values. See [Filter values](#filter-values) for how the run is chosen.

Beside any other clause, `|` makes a filter an ordinary alternative that adds no
score: `dune | year:1965` finds either. `-year:1965` excludes the documents that
have the value in any of the fields. So does `year:(-1965)`: a group of only
filters and exclusions restricts as a filter does. A `+` before a filter matters
only beside a `|`. With `"operator": "or"` it requires what it stands before, and
the filters beside that say nothing: `+dune | year:1965` needs `dune`.

A filter has no vote of its own in `min_match`, but it can give the vote of the
alternatives that it is one of. They are together one clause, whatever the
`operator`. With the default `"operator": "or"` and `"min_match": 2`:

| Input | Needs |
|---|---|
| `dune \| messiah` | both words |
| `dune \| year:1965 \| messiah` | any one of the three |
| `dune \| year:1965 herbert` | `herbert`, and `dune` or the year |
| `dune \| year:1965 messiah \| kind:book` | one from each pair, so the two filters alone are enough |

Names whose fields are all integers, floating point numbers, decimals or dates
take `>`, `>=`, `<`, `<=` and `..` ranges. `price:-5..5` includes both ends. `price:10..*` and
`price:10..` have only a lower bound. `price:..10` and `price:*..10` have only
an upper bound. One value must satisfy both ends, even on a field with several
values. A reversed range finds nothing. Quotes keep the text together as one
literal value.

A date covers all that it leaves open: `released:2012` is the whole year,
`released:2012-04` is April, `released:<=2012` includes December, and
`released:>2012-04` starts in May. See [Dates](dates.md#request-flags-and-literal-units).

A trailing `*` on a string or ID filter matches values beginning with those
letters, using the field's normalization. String filters ignore letter case
in the beginning. ID filters use the letters as typed. On INT, FLOAT, DOUBLE,
and DECIMAL filters, the star uses the [numeric prefix](#prefix) rules.
`year:19*` includes `19`, `190` through `199`, and `1900` through `1999`.
`price:19.5*` finds values such as `19.5` and `19.55`. The minimum prefix
length applies to term fields only.

A value that the fields cannot read, such as `year:dune`, becomes literal text.
`simple_query` warns. The same rule applies to `year:1965~1` and to a trailing
`*` on a filter that cannot search a beginning. `year:1965~0` matches `1965`.
[Instant query](#instant-query) can read a number or date as a beginning, or
leave out a value that is still being typed.

If several entries fit a typed name, one of your own comes first, then the name
itself, then the longest pattern, and of equally long ones the first in byte
order. So `{"*": {}, "*_s": {"filter": true}}` allows every field, and makes
filters of those that end in `_s`.

- A name of a field is typed as the schema writes it. The typed name is what is
  looked up, so the field can come later, through a template too; a name that the
  schema cannot query is text and no error.
- Patterns follow the rules of [Field patterns](#field-patterns) for names, but
  cover fields of every type: names that begin with `_` and the `__self` alias
  have to be listed as they are, and variants need a pattern with `__`.
- A [flattened](schema.md#flattened-objects) field includes its key paths, while
  a key path is only itself. `attrs.*` is every key path.
- A name of your own is typed in capital or small letters: `Year:1965` works too,
  and two of them must not differ only in that. It must not be empty, start with
  `+`, `-` or `|`, or contain whitespace, `*`, `:`, `(`, `)`, `\` or a phrase
  delimiter such as `"` or a curly double quote. Its fields are checked with
  the request, whether the input uses it or not.

### Typos

With `"typos": true`, plain words also find words that are spelled a little
differently in the index. [Typo tolerance](typo-tolerance.md) shows it with examples,
and which fields to use.

On a string qualifier filter, `typos` uses the lengths for a word that is nowhere
(one edit from 4 characters, two from 7). The same lengths and protections can be
set on the name. A hyphen can count as one edit, so `genre:scifi` can find `sci-fi`.
The filter keeps only the nearest values and lists them in `typed_values`.

| Typed | Also finds | Share of the score |
|---|---|---|
| `wi-fi` | `wifi`, `wi fi` | 1 |
| `c.e. brock` | `c. e. brock`, `c-e brock`, `ce brock` | 1 |
| `wifi`, `wi fi` | each other, and `wi-fi` | 1/2 |
| `20000`, `20 000`, `20,000` | each other | 1/2 |
| `blade` | `blaze` | 1/5 |

Commas group thousands when the first group has one to three digits and each
later group has exactly three. This also recognizes multiple commas in
`1,000,000`. Forms such as `3,5`, `1,2,3`, and `1234,567` keep their commas.

Where every word is needed, the most different one decides the share for all of
them.

The table is for words that some document has as they are typed. The corrections of
a word that is in no document count in full: if `blaed` is nowhere, `blade` has the
full score. Each edit more than the nearest correction has leaves a quarter. If such
a word is split in two, the pair counts a half, or in full

- if it is in more documents than every word one edit away. It is then the nearest
  spelling, with no edit at all, unless the two words are together clearly less
  often than chance would have it. Then the words one edit away count in full, too.
- if the two words are together at least ten times as often as chance would have
  it.

The parts of a number, as in `20 000` for `20000`, always count a half.

Up to 64 corrections of a word are used, the closest and most frequent ones.
[`?explain=resolved`](http-api.md#explain-modes) says when there were more.

A word of 5 letters or more may have one edit, and one of 9 letters or more two:
a letter added, left out or changed, or two neighbors swapped. From 4 and 7
letters on, that also holds for a word that is at least 10 times as frequent as
the typed one. Set your own lengths as `[4,8]` or `"4,8"`, short for
`{"lengths":[4,8]}`; `[4]` never allows two edits.

Both `simple_query` and `instant_query` accept these protections in the
`typos` object, alongside `lengths`. Set `no_edits` to a list such as
`["digits", "first_letter"]`. A single string is short for a one-entry list.

- By default, digits can change like letters. With `"no_edits":"digits"`,
  a correction can add or remove letters, but every digit must survive
  unchanged. An edit cannot add or remove a digit, replace one, or swap one
  with its neighbor. With two edits available, moving a letter by deleting
  and reinserting it is allowed if the digits themselves stay untouched.
  For example, `rxt3080` can still find `rtx3080`.
- With `"no_edits":"digit_words"`, a typed word containing any digit gets
  no corrected spellings. Use this for product codes whose letters matter
  too. Use `digits` to prevent adding a digit to a word typed with only letters.
- With `"no_edits":["first_letter"]`, the first code point after analysis
  stays first and unchanged. A correction cannot insert before it, remove it,
  replace it, or swap it with the next character. For example, `lbade` cannot
  match *Blade* by swapping its first two letters.
- With `"no_edit_words":["Nike"]`, each word produced by the field's query
  analyzer is protected. In a field that lowercases text, this protects
  `nike`. The match is on the analyzed word, so a shorter typed beginning
  such as `nik` does not yet match that list entry.

Digits include all Unicode decimal digits that the analyzer leaves, including
ASCII and Arabic-Indic digits. An analyzer that folds a digit uses the
resulting indexed form. The same protections apply
to the unfinished word at the caret. The suffix of a completion can include
digits, even when the beginning needed an allowed edit. Splits, joins, and changes to
spacing marks remain available.

An absent word gets a free correction only if an allowed spelling exists.
A protected word with no exact, spacing, or completion match still has its
place in the query. If every word is required there is no hit. A step that
allows that place to be missing treats it like any other missing word.

Quoted text, excluded words, filters, words with `*` or `~`, and values of string
and id fields are matched as typed. Other spellings are looked up among the
indexed terms, so this works best in text fields without stemming. A list of
fields with a text field in it cannot mix [nested paths](nested.md) then.

If a [plugin](../dev/plugins.md) analyzes a field into overlapping tokens, such as
n-grams or synonyms, a word with such tokens is matched as typed in all of
`fields`. Search that field with a query of its own where typos matter.

A field entry in either query can set its own `typos`. When omitted, the
field uses the query's settings. The field replaces only the members it supplies.
A list replaces the whole list, and an empty list clears it. `false` turns letter
corrections off in the field. `true` or an object turns them on, even if the
query has `"typos": false`. Exact completions follow the prefix setting. The same
settings on every field and on the query give the same results and scores.

`spacing` controls splits, joins and changes to marks. A field's value takes
precedence over the query's. If neither is set, `instant_query` enables spacing
and `simple_query` follows whether the field has letter corrections enabled.
With `"typos": false`, `bladerunner` still finds *Blade Runner* in
`instant_query`. Set `"spacing": false` to turn off that split. The switch
also turns off generated joins across typed hyphens and alternate readings of
points. The field's ordinary analysis still applies.

Initials follow this setting too, in fields that index positions:

- A typed word of two or three letters also stands for those letters one by one:
  `cs lewis` finds *C. S. Lewis* and `jrr tolkien` finds *J. R. R. Tolkien*. The letters
  have to stand directly beside a word that stands beside them in the query, in the same
  order. That word can be a corrected one, as in `jrr tolkein`. As long as the word behind
  them is unfinished, as in `cs lew`, they can be anywhere. That also holds if nothing
  else was typed, but then they count as no rarer than the word itself.
- Three or more letters typed one by one also stand for one word: `h m s pinafore` finds
  *HMS Pinafore*, and *H.M.S. Pinafore*.
- A word of three letters or more is also looked up with points between all of them:
  `ymca` finds *Y.M.C.A.*

Two limits keep this fast. A word in more than 10,000 documents, or one in 80 of a larger
collection, is not read as initials. That leaves out words like `of` and `the`. And of the
letters and the word beside them, one has to be in no more than 25,000 documents, or one in
32. Where all letters are as frequent as the `a` in `aa`, they are found in `aa milne`, but
not alone or beside a word that is frequent as well.
[`?explain=resolved`](http-api.md#explain-modes) names what a limit left out.

A word gets a free correction only when it has no as-typed match in any searched
field, including fields that offer no corrections.

### Optional between its neighbors

Most analyzers make no word of a `&` that stands alone, so *Procter & Gamble* is indexed
as two words side by side. `procter and gamble` finds it all the same: with
`"optional_between": ["and"]`, the default of `instant_query`, a typed `and` is also met
where both neighbors match side by side in that order, in one field that indexes positions.
No word is missing, and the two count as standing together. If all words are asked for, the
score is 4 percent lower for each word that is only met like this. So a title with the word
normally comes before one without it if they are equal otherwise, and `popularity` can turn
it round.

- The neighbors can have other letters and marks where the query allows it: `proctor and
  gamble`. Neighbors that would have to be split or joined do not count: `bladerunner and
  gosling` needs the `and`.
- The word behind may be unfinished, from its second letter on, if the word before is
  as typed. A single letter is a whole word there: `q and a` finds *Q&A*, but `procter and g`
  does not find *Procter & Gamble* yet.
- Of the two neighbors, one has to be in no more than 80,000 documents, or one in 10 of a
  larger collection. Where both are more frequent in a field, as in `the and of`, the word
  is needed there. If that is so only because of their corrections, just the neighbors as
  typed count. [`?explain=resolved`](http-api.md#explain-modes) says so.
- A word stays needed if it is typed in quotes, with `+`, or under a name, and beside
  another word of the list. If the text begins or ends with it, it is a word as any other.
- The list can have other words, such as `["and", "und"]`. Each entry is one word and
  is analyzed for each field. It has no effect in a field that has no such word, as it
  drops `and` as a stop word, or that has several for it. Explain names these as well. An
  empty list turns all of this off.

A typed `&` does not stand for `and`: `law & order` finds *Law and Order* because that
has both words, but no closer than any other text with a word between them.

### Words close together

`proximity` gives extra credit when the words a hit matches in a run occur
close together in one field and one value. For example, `star wars` can
rank a title with those words together ahead of one with the same words far
apart. It never changes which documents are found. Quotes and alternatives
separated by `|` are separate clauses. In a simple query without typos, the
bonus uses words as typed after analysis.
An exact join across a space or an exact split counts as one piece for proximity,
including the start and whole-value bonuses.

When a list allows [missing words](#few-results), proximity can also reward the
words a hit has. For example, `blade runner movie` can reward *Blade Runner*
as a whole title, and `toy r us` can reward *Toy Us* as a whole title. The
remaining words close up across each missing word. At least two words must
remain after analysis. A final beginning that is one letter after analysis can
contribute to the bonus when two other words remain. And a field gives such a hit
a bonus only if one of the words the hit has there is in no more than 10,000
documents of the field, or one in 20 of a larger collection. So on a large
collection, a hit for `the madwoman of` that lacks *madwoman* earns nothing for
having *the* and *of* close together.

It is on in `instant_query` and off in `simple_query`. Set `true` or `false`, or
options in an object:

- `weight` multiplies the bonus. It defaults to 1 and must be finite and
  nonnegative. A weight of 0 turns the bonus off.
- `start` and `whole` reward matching from the start of a value and matching
  the whole value. Each defaults to 0.25 where the field has value ends.
  Use `"start": 0` for person names if the start of the value should get no
  extra credit. The whole-value bonus can still apply.
- `missing` defaults to `true`. With `"proximity": {"missing": false}`, only
  hits that have every typed word earn proximity credit.
- In a `fields` entry, use `"proximity": false` to give that field no bonus.
  A field object can override `start` and `whole`, set `factor` to change how
  much the field counts, or set `completions` to control credit for a begun word.
  The factor normally favors shorter fields. Completion credit normally
  follows the field's `endpos` setting. This setting leaves ordinary
  completion matches available.

Proximity needs indexed word positions. The start and whole-value shares need
value ends (`endpos`). Setting a share on the query applies it wherever ends
are available. Setting one on a particular field requires that field to have
complete ends. Shares and the field factor must be between 0 and 1.

## Instant query

`instant_query` is for a search box that shows results while someone types. It
reads the syntax of [`simple_query`](#simple-query), with defaults that suit most
boxes as they are. [Instant search](instant-search.md) builds a page with it, and
shows [searches that combine the syntax with typos](instant-search.md#typo-tolerant-instant-search-for-power-users).

```json
{
  "instant_query": {
    "q": "blaed runer",
    "fields": ["title_t","cast_t","description_t"],
    "popularity": {"field": "votes_i","reference": 100000}
  }
}
```

| | `simple_query` | `instant_query` |
|---|---|---|
| Words needed | any | all, each in any of the fields; fewer if a list has [few results](#few-results) |
| [Typos](#typos) | off | on |
| Score of a word | the sum over the fields | its best field |
| Credit for [words close together](#words-close-together) | off | on |
| Fields without weights | count the same | count 1, 1/3, 1/5 and so on, in their order |
| `"` that is not closed | is ignored | begins a phrase that goes to the end |
| `-` before a digit, before `.` and a digit, or at the very beginning | excludes | is part of the word, as in `-10an fitting` or `price:(-.1)` |
| Nothing to search for, such as `""` or `&` | finds nothing | finds every document, with score `1` |
| Only filters and exclusions | score `0` | score `1`, so `popularity` and `recency` order them |
| A name in `qualifiers` without a value, such as `shoes brand:` | is left out with a warning | is left out |
| Syntax that cannot apply | is text, with a warning | is text |

At the very beginning, `-` still excludes what only a syntax can mean: a quote, a
group, a word with `*` or `~`, or `name:` with a name that `qualifiers` has.

| Field | Meaning |
|---|---|
| `q` | Raw user input. |
| `fields` | As in `simple_query`, but without weights the order says which field counts more: `["title_t","cast_t","description_t"]` is `title_t^1`, `cast_t^0.33`, `description_t^0.2`. Put the most important field first, usually the title. As soon as one field has a weight, those without one count `1`: `["title_t","cast_t^2"]` is `title_t^1`, `cast_t^2`. [`?explain=resolved`](http-api.md#explain-modes) shows the weights. |
| `qualifiers`, `analyzer` | As in `simple_query`. The weights of a qualifier's `fields` follow the rule for `fields` here. |
| `operator` | `and` (default) or `or`. |
| `prefix` | `true` by default. With `false` every word is finished and the query reads numbers, dates and booleans as typed. A field entry such as `{"field":"sku_t","prefix":false}` makes the word at the caret finished in that field. If several entries name the same field, an explicit `false` wins. On the query, `{"typos": true}` allows both whole-word and beginning corrections at the caret, `{"typos": "whole"}` only allows whole-word corrections, and `{"typos": false}` keeps the letters as typed in every field. |
| Field `prefix.length_weight` | TEXT fields only. A number from `0` to `1` scales BM25 `b` for every completion. `0` ignores length, `0.5` gives it half its usual weight, and `1` gives it the same weight as for a finished word. `"adaptive"` needs `popularity`. While the input is one unfinished word, such as `har`, it uses the number of documents that have the typed letters as a word, divided by the estimated number that have a word beginning with them, but at most `0.5`. For anything else it uses `0.5`: several words, `year:1999 har`, an open quote, and input that the field's analyzer splits, such as `spider-m`. Conflicting entries for the same field are an error. |
| `caret` | An offset in Unicode code points from the start of `q`. Unset or past the end uses the end. Negative offsets are an error. With `prefix:false` the caret has no effect. |
| `typos` | Letter corrections. `true` (default), `false`, or [length and protection settings](#typos). |
| `spacing` | Splits, joins and changes to marks. `true` by default. Accepts a boolean on the query or in a field entry. |
| `optional_between` | [Words that may be missing between their neighbors](#optional-between-its-neighbors), as a list. `["and"]` by default, `[]` for none. |
| `relax` | What a list with [few results](#few-results) does: `true`, `false`, or `{"typos_below": 20, "missing_below": 20, "max_missing": 2, "drop": "any"}`. |
| `factors` | [Score factors](#score-factors) for letter corrections, spacing, missing words, and whole words at the caret. |
| `tie` | Adds this share of the scores of the other fields to the best one. In `[0, 1]`, default `0`. |
| `proximity` | `true` (default), `false`, or [settings](#words-close-together) of the credit for words that stand together. |
| `popularity` | Raises popular documents: `field` is a number with a column, `reference` a value that counts as popular, and `strength` (default `2`) how much that raises a score: a document with the reference value has `1 + strength` times the score of one with none. The effect grows with the logarithm of the value. It multiplies the score of this query only, not of what stands beside it. A list is accepted as well, but with only one entry for now. |
| `recency` | Raises documents with a date close to the request's current time. Each entry multiplies this query's score by one plus `strength` (default `0.5`) times a decay that starts at one and halves for every `half_life` of distance. A future date counts the same as one equally far in the past. `field` must be a date with a column. The closest date counts if there are several, and without a date the score stays the same. `half_life` is a positive whole number followed by `s`, `m`, `h`, `d` (24 hours), `w` (7 days) or `y` (365 days). `strength` must be finite and at least zero. Accepts one object or a list, and all entries multiply together. |

What is typed never adds a warning, and fails the request only where it does so
in `simple_query`, by the operator's [expansion limits](#expansion-limits). Wrong
settings fail it.

Inside or directly after a word, the caret makes that whole word unfinished, so
`ultra` and `(ultra` find `ultrasonic`. Behind a space or a closing quote or parenthesis there
is no unfinished word. A word after the caret is finished. Given
`typos.lengths` apply as written to the word at the caret too. With default
lengths a corrected beginning needs one more letter
than a whole-word correction. The word at the caret also gets the usual
whole-word corrections, splits and marks. The query's `prefix.typos` only
changes letter corrections at the caret. For `bladr`, `true` can find
*Blade* and *Bladerunner*, `"whole"` can find *Blade*, and `false` leaves
both out. It holds for the word at the caret in every field, also in one with
`"prefix": false`. Exact completions, splits and marks follow their usual settings.
Marks are matched exactly, as in
`dont` finding `Don't`. If a single word is all that was typed so far, such a form
counts as no rarer than the beginning itself: `th` does not put *T.H. Kelly* before
*The Hobbit* because initials are rare. A split can complete its second half when that half
has at least two typed letters, as in `bladeru` finding `Blade Runner`. When the
unfinished word already matches, `relax.typos_below` decides whether to offer
such a split, even with letter corrections off. It is not offered if
words that begin with what was typed so far are in more than 10 documents that are
also more than 1 in 20,000: `hasan` is not the beginning of *has an*. Once the word is
finished, only the limit for [every split](typo-tolerance.md#what-is-found) counts.

A split must match at least as many documents as the word or its completions.
If nothing starts the way someone typed, corrected whole words and corrected
beginnings count in full alike, under the rules for [words in no document](#typos).
The rule for splits there also holds while the second half is unfinished.
Typing a space finishes the word, which can change what is found.
At the caret, whatever stands for the whole word gets a tenth extra, or what
[`factors.whole_word`](#score-factors) says: the word itself,
a corrected word, `Don't` for `dont`, `wifi` for `wi fi`, or a finished split. For
completions, including the exact word, `prefix.length_weight` controls how much
field length counts. The default is `0.5`, half its usual effect.

If a quote is still open and the caret is at the end of its last word,
the phrase completes that word. `"blade run` requires the adjacent words
in order in one field and ranks the matches as `blade run` with both words
required exactly as typed, including exact completions of `run`. The other
words in the search keep their usual correction and relaxation settings.
Any searched field can contribute to the score, even when another field
holds the phrase. If a field lacks positions, its analysis cannot provide
the typed places, or the server limits multi-term expansions, the quote uses
phrase scores.

For a small score-ranked page, the search can check the phrase in its
top word-ranked candidates first. It can make one wider pass before
searching the full phrase. Stored common word pairs can narrow the candidates
using the finished portion of the quote.

Facets beside the hits of an open quote can also count documents that have the
quoted words but not the phrase. With `count_limit: -1` the list and its facets
count the phrase alone.

`"blade ` is the phrase of the finished words typed so far. A closed quote
always matches as a regular phrase.
`U+201C`, `U+201D`, `U+201E`, `U+201F`, `U+00AB`, `U+00BB` and `U+FF02` can
also open or close a phrase in any combination with each other or `"`.

### Filter values

Filter qualifiers take exact values, ranges and explicit beginnings as in
`simple_query`. An implicit beginning is available only while the caret is in
or directly after the value and uses the whole token. An explicit `*` works
anywhere. For a string filter, the query tries the exact value across the
name's fields, then the same value in other letter case, then, where a
beginning is available, any value starting with those letters in any case.

Greedy string filters take the longest run of plain words that forms a
value in any of the qualifier's fields. `brand:Calvin klein` can take
Calvin Klein even when Calvin is also a brand. Quotes, signs, ranges,
operators, and group boundaries stop the run. Joined words belong to
the filter and the list reports their full span in `typed_values`.

While the caret is in or directly after the last word, or in the space after
it, the run can also match a beginning. A beginning can extend a shorter
whole value only when its summed dictionary document frequency is higher.
Counts include case variants and retained deleted documents, and sum across
the qualifier's fields. A tie or a server limit keeps the whole value.
An empty-list retry keeps the chosen span.

With `"typos": true`, `brand:calven klein jeans` can correct to Calvin Klein
and leave `jeans` as a search word. The filter prefers fewer edits, then
more words. An admitted beginning keeps its span. A shorter whole value can
be extended by a correction only if the closest corrected values start with
that value and a space and have a higher summed document frequency.

The edit lengths count the entire run, spaces included. Before the second
length, the editable part can spend at most one edit, unless its first word
alone meets that length. Digit and first-letter protections still apply, and
`no_edit_words` can protect any word in the editable part or the whole run.
Corrections match whole values, including at the caret.

The choice asks the whole index, including terms outside the request's filters.
ID fields take the typed letters for both the exact and beginning readings.
A closed quote can use other letter case, but allows neither an inferred
beginning nor edits. An exclusion or `"prefix": false` also turns off inferred
beginnings. Qualifier typo correction can still apply to finished bare values. If an
implicit expansion reaches a server limit, the query uses the exact value
and the list reports `limited`.
The automatic string readings apply when the fields that can read the value
are all indexed string or ID fields. Flattened keys use literal values.

At the caret with `prefix` on, numeric filters read an INT, FLOAT, DOUBLE, or DECIMAL
as typed when it falls within the field's bounds. If the bounds are unknown,
a readable number also stays exact. Outside the bounds, it is a
[numeric prefix](#prefix). A spelling accepted only as a prefix uses that
reading too. A finished number outside the bounds is reported as `not_found`.
A lone `-` or `.` at the caret leaves the value out.
An unfinished upper end below the least value can extend to the highest
point of the prefix within the bounds, keeping its comparison.
`price:100..5` searches from 100 up while the upper end is below 100.

If a root list has no matches with a plain string or numeric value at the
caret, it tries once with the value as a beginning, before relaxing words.
The list uses the new reading in any later rounds, even if that try is empty.
Filters, selected facets, `min_score` and collapse count toward this decision.
It works with `"relax": false`. Range ends, dates, booleans, quoted values and
exclusions keep their usual readings. Filters, optional clauses, nested
lists, fusion sources and lists with more than one box use the index-wide
reading at the caret.

`released:2012-04-1` covers April 10 through 19. An unfinished date in a range
supplies the widest end of its window. `active:F` matches false. A closed
quote, an exclusion, or `"prefix": false` keeps these values as typed.
While the caret is in or just after an unreadable value such as `year:>`, the
query leaves that clause and its adjoining pipes out. A name that searches any
text field keeps the value. The list reports changes in
[`typed_values`](searching.md#match-keys).

Prefer `simple_query` where nothing should be corrected, completed or left out
unless asked for, where a page shows warnings about the syntax, where any of the words is
enough and `min_match` sets how many, or where the fields are stemmed and other
spellings would not help.

### Suggestions for a filter value

Put `{"typed_facet":{"limit":5}}` in the `ops` of a root `top_docs` whose
query is a direct `instant_query`. Use one menu per list, without a list
`domain` or `min_score`. The limit defaults to 5. Use 0 for no buckets or a
negative limit for all matching values, which can be very many.

The caret, in code points, must be in or at the end of a value for a name
that searches one local indexed STRING field with a column. An empty value
after the colon or an opening group counts. The menu also works with
`"prefix": false`. Patterns and ranges close it.

The suggestion domain uses the other parts of the box with corrections
allowed and all required words present. The value at the caret is treated
as true. If it is in an exclusion, the enclosing exclusion is left out.
List filters and routed selections still apply. A menu `domain.filter`
narrows this context, and a `domain.query` replaces it.
Counts describe documents with each value in that context. They can differ
from the total hit count after selecting a value, for example beside `|`.

The result has a `typed` span when the menu is open, even if no value starts
with the prefix. Each bucket has `text` for the exact replacement. See the
[drop-down example](instant-search.md#show-matching-values-in-a-drop-down).

### Score factors

`factors` accepts any of the following members. Omitted members use the defaults.

| Member | Default | Effect |
|---|---:|---|
| `typos` | 0.2 | Factor for a letter correction of a word that already matches, unless it is [likely](#few-results) and free. Further edits keep a quarter of the score per additional edit beyond the nearest correction. |
| `spacing` | 0.5 | Factor for a paid split, join, or change to a mark. |
| `missing` | 0.1 | Factor for each missing word. Two missing words multiply the factor twice. |
| `whole_word` | 1.1 | Factor on the text score of a whole word at the caret. A corrected whole word gets it too. A value of 1 gives no extra credit. |

The first three factors must be positive and at most 1. To disable those matches,
use `"typos": false`, `"spacing": false`, or `"max_missing": 0` inside
`relax`. If letter corrections and spacing are both on, for the query or for any
of its `fields`, the typo factor must be at most the spacing factor. This check
includes the defaults: with `"spacing": 0.1`, set `typos` too. The whole-word
factor must be finite and at least 1. These settings do not change which
corrections or omissions are allowed.

A document that lacks a word gets no score for that word either, so it usually comes
behind one that has the word with one letter corrected. It can come first if the other
one needs more letters corrected, if its remaining words score more, or if it is more
popular. A larger `missing`, such as 0.2, makes that more frequent: it helps queries
with a wrong word in them, and hurts misspelled ones.

### Few results

The first results of a list are the documents with all the words, allowing
enabled spacing changes and correcting letters only for words that are nowhere.
If these are few, the list goes on and adds more. Two thresholds decide on that,
each on its own, by the number of first results:

| Setting | Effect |
|---|---|
| `typos_below` | With fewer first results, words that already match are corrected too, and an unfinished word that already matches can be split. |
| `missing_below` | With fewer first results, a document may lack one word. If the list still has fewer results then, a document may lack two. |
| `max_missing` | How many words a document may lack at most: 0, 1, or 2 (the default). |
| `drop` | Which words may be missing. `"any"` is the default. With `"last"` it is only the last word, or the last two once two may be missing. `"first"` is the same for the first words. Words that syntax requires, such as `+blade`, are passed over. The word at the caret can be among those missing. |

The parts of a word that its analysis divides count one by one, so `wi-fi` is two
words for `max_missing` and `drop`. With `"drop": "last"` and `"max_missing": 1`,
`blade wi-fi` can only leave out `fi`.

Each threshold is 20 by default and accepts a nonnegative count or `"always"`.
With 0 the list never goes on for that reason. A word that is nowhere is still
corrected when `typos_below` is 0. `"always"` does not wait for a count:

- With `"typos_below": "always"` the first results already have every correction.
  `missing_below` counts them all, and documents that lack a word stand behind
  them all.
- With `"missing_below": "always"` the list goes on after the first results
  whatever their number, and a document may then lack up to `max_missing` words
  at once.

If the first results fill the page, documents that lack a word are not looked for,
whatever `missing_below` says: they would all stand behind. This holds for a list by
score that asks for no more than the page. With a count, facets, facet selections,
`collapse`, `diversify` or a sort by a field, the thresholds alone decide, and so they
do if the text and what is around it have more than two scores to add up, such as two
other scoring clauses in a `boolean`.

If there are no first results at all, although every word is somewhere, one of the
words is often wrong. `harry poter` finds nothing where *Poter* is only in other
documents. A correction of a finished word is then free, not reduced by
`factors.typos`, if it is likely: next to a word typed beside it, it is in at least
ten times as many documents as the typed word, and in at least ten times as many as
chance would explain. Here that is *Potter*, right behind *Harry*. One document that
has the corrected word there can be enough if none has the typed one there. If both words
are in more than 2,048 documents, a sample of that many comes first. What that speaks for
is counted in up to 32,768 documents, and at least ten of them must have it if there are more.
Counting ends earlier if far too few of the documents so far have it, which is soon clear
beside a word like *the*. All other corrections keep their price. With `"typos_below": "always"` or 0 this never applies.

Such a correction is only free as long as the list has nothing with the words as they
were typed. So a filter, or a new document, can move a result with it up or down.
In a long pasted text, likely corrections are looked for from its beginning, until about
a million documents were read for that. Those of the words behind keep their price.

The thresholds count what is left after the filters of the list, but before its
[selections](#selections). If those leave the list empty, it goes on for each
threshold that is not 0. Documents that lack a word
rank by score behind the last of the first results. Their score adds any
[proximity bonus](#words-close-together) for the words left, discounted by
the reading that matches them, then applies the missing-word factor to the
sum. When returned,
`found_complete` counts the results that have all the words.

A list with a `sort` compares [missing words and changed letters](searching.md#match-keys)
before it, so that the cheapest result is not one with a wrong word: `"sort": "price_i"`
gives the order of `["_missing_", "_typos_", "price_i"]`. If the sort begins with the score
or an expression of it, as in `["score desc", "id"]`, only `_missing_` comes in front.
Nothing does if it is `score desc` alone or before `_docid_`, or if the list has a
[`collapse.sort`](searching.md#match-keys). To have another order, name one of the match
keys. `["price_i", "_missing_"]` is sorted by the price first.

At least one scoring match stays. A required phrase, group, `+` word, scoring
qualifier or alternative can supply it, even with `"typos": false`. A filter,
exclusion, match-all, field existence check or optional clause cannot. Plain
words, including the unfinished one, can be missing, while words required by
syntax stay required. With `"operator": "or"` only corrections are added.

With `"relax": false` the list stays with its first results.

`relax` is for the query of a list at the root of the request, or one in the
`required` clauses of that query. Everywhere else, as in a filter, leave it out:
an `instant_query` there allows every correction at once and needs all the words.
With `"relax": false` it corrects only words that are nowhere, and other values
are refused. The same holds for both if a list requires two of them, unless one
has `"relax": false`. [`?explain=resolved`](http-api.md#explain-modes) says so.

## Multi-match

`multi_match` searches one text across several weighted fields. Choose
`combined` (the default) to combine term frequencies within analyzer groups,
or `per_field` to score a match in each field separately:

```json
{
  "multi_match": {
    "text": "dune messiah",
    "fields": [{"field": "title_t", "weight": 2}, {"field": "description_t"}],
    "operator": "and"
  }
}
```

| Field | Meaning |
|---|---|
| `text` | Text to analyze or coerce for each field. |
| `fields` | Required non-empty list of fields with optional weights. Unset weight is `1`; weights must be finite and greater than `0`. |
| `mode` | `combined` (default) or `per_field`. |
| `operator` | `or` (default) or `and`; combines terms within each group in `combined`, or within each field in `per_field`. Must be unset with `phrase`. |
| `min_match` | Non-negative minimum analyzed terms within each group or field. Zero uses `operator`; a positive value overrides it and is clamped to the analyzed term count. Must be zero with `phrase`. |
| `tie` | Combines field or group scores as described below. Finite and in `[0, 1]`; default `1` in both modes, including with `phrase`. |
| `phrase` | Optional object, `per_field` only. `{}` requests an exact phrase; `{"slop":2}` allows phrase slop. |

### Fields and weights

JSON accepts field objects as shown above, or `"title_t"` and `"title_t^2"`
as shorthand. Writes use the canonical object form. Weights below `1` are
allowed. Fields resolve through their `search` bindings, like `match`.
Duplicate physical targets keep the larger weight, and field order does not
affect the query.

In `combined` mode, TEXT fields with the same expanded analyzer definition,
`long_terms` policy, `k1` and `b` form a group scored as one field with BM25F, whether
the analyzer is inherited from a common parent or declared inline on each
field.
Group membership is determined by the schema, independently of the query text.
Each group analyzes the text once; a term found in several fields saturates
once within that group. A weight scales its field's term frequency and
document length, including in a group with just one field. For a term,
frequency is the weighted sum of per-field frequencies, and length is the
weighted sum of per-field lengths, rounded and encoded as a norm. Every
field contributes length even when the term is absent from that field.
Average length is the weighted sum of total term counts divided by the
largest per-field document count; document frequency is the largest
per-field document frequency. This is a BM25F weight, not a score multiplier;
the scoring follows Lucene's `CombinedFieldQuery`.

STRING, ID, numeric, and date fields each form their own group with `match`
semantics and a weight that multiplies the field's score. STRING/ID fields
match the whole text as one value. Numeric/date fields coerce it to a value
and match through their columns.

In `per_field` mode, each field runs its own `match` query and its weight
multiplies that field's score. This mode accepts the same field types as
[`match`](#match). Use `per_field` to multiply individual field scores, or
wrap the whole query in [`boost`](#constant-score-and-boost) to multiply its
final score.

A document matches when any group (`combined`) or field (`per_field`)
matches. Within a TEXT group, different terms may occur in different fields.
`operator: "and"` requires every term somewhere within one matching group;
it does not require every group to match. In `per_field`, AND requires every
term in the same field. `min_match` also applies within each group or field.
A group producing no terms contributes nothing.

In both modes, including with `phrase`, a field whose text cannot be coerced
to its value type is silently skipped. For example, `"dune"` over `title_t`
and `year_i` searches only the title; `"1965"` can also match the year.
Unknown fields, unsupported field types, and other errors still fail the
request. Single-field `match` remains strict about coercion errors. If no
field contributes a clause, the query matches nothing. Changing `tie` or
using the query as an unscored filter does not change its match set.

### Combining scores

`tie` combines the scores of matching groups in `combined` mode, or matching
fields in `per_field` mode. With `best` the largest matching score and `sum`
the sum of matching scores:

```text
score = best + tie * (sum - best)
```

The default, `tie: 1`, adds all scores. `tie: 0` keeps only the best score;
values between them retain a fraction of the other scores. For example, to
score the best field, with a weight of `2` on the title:

```json
{
  "multi_match": {
    "text": "dune",
    "fields": ["title_t^2", "description_t"],
    "mode": "per_field",
    "tie": 0
  }
}
```

For applications using Elasticsearch's `multi_match` vocabulary:

| Elasticsearch name | Luxir options |
|---|---|
| `best_fields` | `mode: per_field`, `tie: 0` |
| `most_fields` | `mode: per_field` (default `tie: 1`) |
| `cross_fields` (approximate) | `mode: combined`, `tie: 0` |
| `phrase` | `mode: per_field`, with a `phrase` object |

These are combinations of options, not mode names. Luxir defaults to
`tie: 1` for both modes, including with `phrase`; set `tie: 0` for the best
phrase field.

The expression form accepts field weights and enum arguments:

```text
multi_match(dune messiah, fields=[title_t^2, description_t], operator=and)
multi_match(dune, fields=[title_t^2, description_t], mode=per_field, tie=0)
```

### Phrase options

Set `phrase` in `per_field` mode to run a phrase per TEXT field. An empty
object requests an exact phrase; `slop` defaults to `0` and must be
non-negative. Slop measures the spread of query-adjusted positions, as for
[`phrase`](#phrase):

```json
{
  "multi_match": {
    "text": "dune messiah",
    "fields": ["title_t^2", "description_t"],
    "mode": "per_field",
    "phrase": {"slop": 2}
  }
}
```

Every selected TEXT field must have indexed positions; selecting one
without positions is an error. STRING/ID fields still match the whole text
as one value, and numeric/date fields still use match coercion. Field weights
multiply these scores, and `tie` combines them.

With `phrase` present, `combined` mode, any explicit `operator` (including
`or`), or a positive `min_match` is an error. The expression forms are:

```text
multi_match(dune messiah, fields=[title_t^2, description_t], mode=per_field, phrase={})
multi_match(dune messiah, fields=[title_t^2, description_t], mode=per_field, phrase={slop: 2})
```

### Field patterns

A field name containing `*` expands to indexed TEXT, STRING, and ID search
targets. `*` matches zero or more characters; numeric/date fields must be
listed explicitly. A pattern's weight applies to every field it selects:

```json
{"multi_match":{"text":"dune","fields":["*_t^0.5","title_t^2"]}}
```

Patterns without `__` select logical roots through their search bindings;
patterns containing `__` select variants. The catalog includes concrete
schema declarations even when absent from the index. Dynamic roots come
from reader metadata, along with their schema-defined variants even when
a variant is absent. Templates do not invent unknown dynamic roots.
Patterns exclude engine names and the `__self` alias. A pattern matching
nothing adds no field.

A field list containing a pattern may resolve to at most `64` distinct
physical targets, including explicitly listed fields. Overlapping patterns
and aliases count once and keep the larger weight. Exceeding the limit is
an error. The same selectors work in the expression form:

```text
multi_match(dune, fields=["*_t^0.5", title_t^2])
```

## Disjunction max

`dis_max` matches a document when any of its queries matches. It combines
matching query scores with the same formula as `multi_match`:
`best + tie * (sum - best)`. Its default `tie` is `0`, keeping only the
best query's score:

```json
{
  "dis_max": {
    "queries": [
      {"match":{"title_t":"dune"}},
      {"match":{"description_t":"dune"}}
    ],
    "tie": 0.3
  }
}
```

| Field | Meaning |
|---|---|
| `queries` | Required non-empty list of queries. |
| `tie` | Finite and in `[0, 1]`, default `0`. `0` keeps the best score; `1` adds all scores like a boolean disjunction. |

Only matching queries contribute. Duplicate queries are kept as separate
scoring contributions: repeating a query leaves the best score unchanged at
`tie: 0`, but contributes again to the sum at positive `tie`. A single query
scores as itself. `tie: 1` is equivalent to a boolean disjunction.

In a filter, `dis_max` matches the same documents as a boolean disjunction of
its queries and shares that disjunction's filter cache entry. The expression
form takes a list of query sub-expressions:

```text
dis_max(queries=[title_t:dune, description_t:dune], tie=0.3)
```

## Query-time analyzer

By default, query text is analyzed with the analyzer of the field it
searches, so it matches what indexing produced. `match`, `phrase`, and
`simple_query` take an optional `analyzer` that analyzes the query text with
a different analyzer instead:

```json
{"match":{"title_t":"Dune Messiah","analyzer":"whitespace"}}
```

The name is a [named analyzer](schema.md#named-analyzers): `standard`,
`english`, `whitespace` (split on whitespace, no folding), `keyword` (the
whole value as one term), or one a plugin registers. Field, variant, and
template names are not analyzer names, so another field's analyzer cannot be
borrowed this way.

An unknown name returns HTTP `400` with code `unknown_analyzer` and lists the
registered names. Setting `analyzer` on a `match` against a non-text field,
or on a `phrase` with already analyzed `terms` or `terms_bin`, returns
HTTP `400` with code `invalid_analyzer`.

The override changes only how the query text is tokenized and folded; terms
must still exist in the field's index to match. Use it to search with less
or different folding than the field applies, for example `whitespace` on a
stemmed field to require the exact indexed token, or `keyword` to match a
single-token value as a whole. In the expression language it is a named
argument: `match(Dune, field=title_t, analyzer=whitespace)`.

On `match`, `case_insensitive` matches simple Unicode case variants of the
tokens produced by the override, without further analysis. For example,
`whitespace` emits `PONIES` as-is. Case expansion can match the indexed term
`ponies`. Matching an indexed stem such as `pony` requires an analyzer that
produces that stem.

## Expression

The `expr` arm holds a query-language string and its variables:

```json
{
  "expr": {
    "q": "title_t:$title AND year_i:>=$year",
    "vars": {"title":"Dune","year":1965}
  }
}
```

A bare JSON string is sugar for `expr.q`. Variables are substituted as values,
not parsed as query syntax. See [Query language](query-language.md) for the full
grammar and the function-call subset.

## Sparse vector

The `sparse` arm ([`SparseQuery`](../reference/protobuf.md#message-luxir.sparsequery))
computes a dot product over a `sparse_vector` field. It can search learned sparse
representations such as SPLADE, BGE-M3, and BM42.

### Schema and document values

Declare the field with `{"fields":{"splade":"sparse_vector"}}` or use the field
definition object `{"type":"sparse_vector"}`. The field uses `index: "match"`.
The schema rejects other index modes, `stored: true`, `multi`, `column: true`,
`norms`, `index_options`, `long_terms`, analyzers, normalizers, and variants
on or of a sparse field.

Each document supplies an object mapping dimension names to weights, or an
object with exactly two arrays, `indices` and `values`:

```json
{"id":"1", "splade":{"104":1.42, "2050":0.85}}
{"id":"2", "splade":{"indices":[104,2050], "values":[1.42,0.85]}}
```

Documents and queries must use the same vocabulary. A string key is used
verbatim. An integer id uses its shortest decimal text, so id `104` and
token `"104"` are the same dimension. Token `"0104"` is a distinct dimension.
Ids must fit `uint32` (0 through 4294967295). Scalar weights named `"indices"`
or `"values"` are ordinary map entries.

Document weights must be finite, nonnegative and at most 65504, the largest
binary16 value; scale larger signals before indexing. Empty keys, keys longer than 255
bytes, out-of-range indices, and unequal array lengths are errors even when an
associated weight is zero. Valid zero weights are omitted, and a dimension
with more than one nonzero weight is an error. An empty object, empty parallel arrays, and an all-zero vector
are present for `exists`. A `null` value is absent.

Positive document weights round to IEEE 754 binary16 (nearest, ties to even).
Values that would round to zero clamp to the smallest positive binary16 value
(`2^-24`), so a nonzero weight never makes its dimension absent.

### Query syntax and scoring

Supply a nonempty `query` map or parallel `indices` and `values` arrays:

```json
{"sparse":{"field":"splade", "query":{"104":1.5,"2050":0.5}}}
```

```json
{"sparse":{"field":"splade", "indices":[104,2050], "values":[1.5,0.5]}}
```

The same dimension and weight validation applies to queries, except that a
repeated dimension is an error whatever its weights. Protobuf represents
explicitly empty maps and arrays the same way as omitted ones. A request without
either form containing entries is an error. A valid query with all weights zero
matches no documents. The target field must have type `sparse_vector`.

The score sums query weight times document weight over shared dimensions.
Query weights are float32, and document weights use the binary16 precision
described above. Block and group maxima give exact per-dimension score bounds,
which the MaxScore and WAND routes use to prune.

A `match` query searches one exact dimension and scores it the same as a
`sparse` query with weight 1. `any_of` tests dimension membership with a constant
score. Both take keys verbatim and render JSON integer values as decimal text.
`exists` tests whether the document supplied a vector. Explicit `multi_match`
fields and field-qualified exact values in `simple_query` use the same
one-dimension match. When `simple_query` sees prefix or fuzzy syntax on a
sparse field, it treats the input as text over the default fields and warns.

Sparse fields support these queries in boolean clauses and filters. `sparse`
also composes with `boost`, nested child fields, and fusion. Sparse fields do
not support prefix, pattern, fuzzy, phrase, free-text, or range queries,
sorting, faceting, collapse, or value expressions.

### Rank feature

The `rank_feature` arm ([`RankFeatureQuery`](../reference/protobuf.md#message-luxir.rankfeaturequery))
scores the documents that have one dimension of a `sparse_vector` field by a
function of their weight in it, as Elasticsearch's `rank_feature` query. Use
it for static signals such as popularity or link rank, combined with a text
query as an `optional` clause:

```json
{"boolean":{
  "required":[{"match":{"field":"title","val":"dune"}}],
  "optional":[{"rank_feature":{"field":"signals","dimension":"pagerank",
                               "saturation":{"pivot":8}},"boost":2}]}}
```

`dimension` is the key, with integer ids as their decimal text. Set at most
one function; with none, `rank_feature` uses `saturation` with the default
pivot. For a weight `x`:

| Function | Score | Parameters |
|---|---|---|
| `saturation` | `x / (x + pivot)` | `pivot` finite and > 0; unset selects the default pivot |
| `log` | `ln(scaling_factor + x)` | `scaling_factor` finite and >= 1 |
| `sigmoid` | `x^exponent / (x^exponent + pivot^exponent)` | `pivot` and `exponent` finite and > 0 |

The default pivot is the weight at the mean binary16 code of the dimension
over the searched segments (Lucene's `computePivotFeatureValue`), roughly the
geometric mean of its weights. Like BM25 statistics, it counts deleted
documents and is computed per shard, so it can change as documents are
indexed, deleted, and merged. Set an explicit pivot for stable scores.

`x` is the stored binary16 weight. `saturation` and `sigmoid` scores lie in
[0, 1), and all functions are nonnegative and nondecreasing in `x`. Wrap the
query in `boost` to scale it. Block and group maxima give exact bounds, so a
`rank_feature` clause takes part in MaxScore and WAND pruning; that helps most
when large weights cluster in few blocks. A linear function is a `match` on
the dimension, or a one-entry `sparse` query.

For a few scalar signals, a numeric column with a `rescore` expression
(`score + 2 * def(pagerank, 0) / (def(pagerank, 0) + 8)`) gives the same
scores without a sparse field; `rank_feature` suits signals stored as many
keys of one map, such as per-topic scores.

## Vector and geo

Vector and geographic queries use the same `Query` node and are documented
in their own guides:

- A child-field `knn` counts rows of the view where it is written; see
  [Chunks and vectors](nested.md#chunks-and-vectors).
- [`knn`](vector-search.md) covers `field`, `query`, `k`, `refine_candidates`,
  `exact`, `similarity`, and the per-engine `ivf` object (`nprobe`,
  `min_scan_fraction`).
- [`geo_box`, `geo_distance`, and `geo_polygon`](geo-search.md) cover
  coordinate order, inclusive boundaries, dateline crossing, distance units,
  and unions of polygons with holes.

## Named queries

Any query object can carry a `_name` (`name` in the canonical request and
over gRPC: `Query.name`). Set `matched_queries` on the result list
(`top_docs` or `fusion`) and each returned document gets a
`_matched_queries_` field listing the named clauses it matches, ordered by
name, the same feature as Elasticsearch's named queries. A name belongs to its
result list: it must be unique among the list's query and filters, and other
lists may reuse it.

```http
POST /collections/books/_search

{
  "query": {
    "boolean": {
      "required": [{"match": {"title_t": "dune"}, "_name": "title"}],
      "optional": [{"match": {"author_s": "Frank Herbert"}, "_name": "author"}]
    }
  },
  "filter": [{"range": {"field": "year_i", "gte": 1960}, "_name": "modern"}],
  "fields": ["id"],
  "matched_queries": {}
}
```

```json
{
  "docs": [
    {"id": "b1", "_matched_queries_": ["title", "author", "modern"]},
    {"id": "b2", "_matched_queries_": ["title", "modern"]}
  ]
}
```

- `matched_queries: {}` reports every name of the list. `"names": [...]`
  reports exactly those, so a clause named only for a
  [row operation](searching.md#per-row-operations) stays out of the labels.
  A name the list does not have is an error, as is one that selects rows of
  another view (a descendant clause).
- A name may sit on any clause at any depth, including filters, wrapper
  arms and the root query. Names in facet or domain queries are not the
  list's.
- A named clause is evaluated by itself, for the returned documents only:
  a document lists every named clause it satisfies, whether or not that
  clause decided the match (a named `prohibited` clause therefore never
  appears).
- A named `knn` clause matches the documents it selected in the search: its
  top `k` within the list's filters (and the enclosing clauses that restrict
  it), or the documents an approximate search actually found. A clause that
  holds a `knn` (a Boolean, for example) is tested within the list's filters.
  A `knn` filter selects within the list's input, beside the other filters.
- `"scores": true` turns the field into a map from name to that clause's own
  score (the score it would get as the whole query, before any enclosing
  boost; for a `knn`, its similarity times the clause's own boosts). A
  `_name` beside a numeric `boost` sugar names the boosted clause.
- A document matching no named clause omits the field. Naming a clause does
  not change matching or scoring.
- Under `fusion`, the names are those of every enabled source's query and
  filters plus the fusion filters, unique among all of them; a fused document
  lists the names it matches in any source. A `knn` clause's selection is its
  full `k`, even where the source passed on fewer documents. Per-source
  `matched_queries` is ignored.

`_matched_queries_` is returned like any other field: in the row document or
in a column, as `document_format` says, with no value for a document matching
no named clause.

## Limits

- `knn`, `sparse`, `geo_box`, `geo_distance`, and `geo_polygon` are structured-only:
  expression functions cannot currently represent vector, sparse-map, or
  coordinate-list arguments, so use the structured query objects.
- New structured arms are not automatically callable from the query language
  until their expression behavior is declared.
- `except_ops` routing is not accepted on Fusion filters or Fusion source
  filters, and `domain` overrides are not supported directly in `Fusion.ops`
  or beneath facet buckets.
- `multi_match` lists containing field patterns are limited to `64` distinct
  physical targets after resolving search bindings and deduplicating, including
  explicitly listed fields. Patterns select indexed TEXT/STRING/ID targets.
- `multi_match.phrase` requires `per_field` mode and indexed positions on
  TEXT fields; it cannot be combined with an explicit `operator` or a
  positive `min_match`.
- Fuzzy expansion truncation at `max_expansions` is not reported in the response.
- Operators can opt in to request-wide limits on multi-term and fuzzy dictionary work; see
  [Expansion limits](#expansion-limits).


## Nested row queries and domains

A single-field leaf naming a descendant field implicitly uses to_parent with
score max; each leaf joins independently. Wrap a Boolean child in
`{"to_parent":{"path":"items","query":{...}}}` for a same-item query.
Its optional `score` is `max` (default), `min`, `sum`, `avg` or `none`
(contributes zero), and optional `min_children` (default 1) and
`max_children` (default unbounded) bound the number of matching children;
see [Scoring](nested.md#scoring). An exists query on a nested
path joins all rows of that path. Query strings additionally support nested
field groups, such as `items:(color:red AND size:L)`.

Operations move between views through `domain.to`: relative dotted descent,
`..` or `../..` ascent, and `/` for root documents. Mixed upward/downward
paths are reserved. Non-query field consumers must run in their field's own
view. See [Nested documents](nested.md) for examples and the precise
query/consumer distinction.
