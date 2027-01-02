# Schema

The schema defines field types, text analysis, storage, and indexes. You can
define fields individually, use field templates for names that share a suffix,
or combine both. Built-in templates let you start without writing your own
schema. Templates also handle new fields as your data grows.

## Field types

Choose a type based on how you want to search and use the values:

| Type | Description and typical uses |
|---|---|
| `nested` | Structural object path; see [Nested documents](nested.md). Accepts an object, an array of objects, null or an empty array. |
| `text` | Analyzed text for full-text search: titles, descriptions, and article bodies. An analyzer splits each value into searchable tokens for word and phrase queries. |
| `string` | A whole value for exact matching, filtering, sorting, and faceting: categories, tags, and product codes. Values are not split into words. |
| `int` | Signed 64-bit integer: counts, quantities, and years. |
| `float` | 32-bit floating-point number: measurements and other numeric values where single precision is sufficient. |
| `double` | 64-bit floating-point number for greater precision than `float`. |
| `decimal` | Fixed-point number with a required `scale` (0 to 18 digits after the point). See [Decimals](#decimals). |
| `ip` | IPv4 or IPv6 address, stored as a 16-byte term. See [IP addresses](#ip-addresses). |
| `boolean` | `true` or `false`: flags and on/off attributes. |
| `date` | Timestamp with `ms` (default) or `ns` storage precision. Ingest accepts ISO-8601 text or numeric epoch values in the field's unit. See [Dates](dates.md). |
| `local_date` | Calendar date with no time of day (birthday, invoice date), supplied as `2024-06-25` or epoch milliseconds at UTC midnight. Queries and calendar facets ignore `time_zone`. See [Calendar dates](dates.md#calendar-dates-local_date). |
| `vector` | Dense vector of floating-point values, such as an embedding. Set a similarity metric to enable nearest-neighbor search. See [Vector search](vector-search.md). |
| `sparse_vector` | Learned sparse weights with binary16 precision for dot-product `sparse` queries. String keys and uint32 ids share one vocabulary. See [Sparse vector](query-reference.md#sparse-vector). |
| `geo_point` | Geographic location supplied as `[longitude, latitude]`, an object, a string, or a geohash, for distance and bounding-box queries. See [Geo search](geo-search.md). |
| `flattened` | A JSON object with open-ended keys, indexed as one field: labels, tags, and log or OpenTelemetry attributes. Query and facet a leaf by its key path. See [Flattened objects](#flattened-objects). |
| `long_range`, `double_range`, `date_range` | An interval of `int`, `double`, or `date` endpoints, such as a validity window, a price band, or an event's duration. See [Range types](#range-types). |
| `id` | Unique document identifier, reserved for the built-in `id` field. Used to identify documents for replacement and deletion. |

### Decimals

`decimal` stores `value * 10^scale` as a signed 64-bit integer. Set the
required `scale` from 0 to 18; it is inherited from `parent` like other
properties. A direct `scale` is invalid on other types; an inherited scale
is ignored when a child changes type. There is no default decimal
suffix. For example:

```json
{"fields":{"price":{"type":"decimal","scale":2,"index":"range"}}}
```

JSON integers, floating-point numbers and numeric strings are accepted.
Excess fractional digits round half away from zero: `1.005` and `"1.005"`
become 1.01 at scale 2, and -1.005 becomes -1.01. JSON floating-point inputs
use their shortest round-trip text, rather than their binary expansion.
Exponents and long fractions are accepted; overflow after rounding rejects
an ingest value. Out-of-domain exact-match literals match nothing, and
range bounds saturate to the field's value domain. Scale is persisted with the
field type; reading or merging data under a different type or scale is rejected.

Match and `any_of` literals round like ingest. Range bounds round in the
requested direction: `gte: 10.005` starts at 10.01, while `lt: 10.005`
includes values through 10.00. Integer field bounds also round directionally
(`gte: 9.5` starts at 10); integer ingest and exact-match literals still
reject non-integral values.

Results are doubles by default, computed as raw divided by `10^scale`.
This applies to documents, facet buckets and range bounds, sort values,
collapse keys, and decimal statistics. The int64 storage is exact; doubles
can lose distinctions at large magnitudes.

The request or operation flag `decimal_scaled` instead returns raw integers
and interprets decimal field literals as raw integers. Integral numeric
strings, including `"1250.0"`, mean raw 1250 at every scale; non-integral
match literals are rejected. Bounds still round directionally in raw units.
Ingest always uses decimal values and is unaffected by the flag. Combine
`decimal_scaled` with `int64_str` to round-trip large raw integers through
JSON strings. Averages and percentiles remain doubles (in raw units under the flag).

Range facet gaps and origins must be exact multiples of `10^-scale`; gaps
must be positive. With `decimal_scaled` they use raw units. Selection,
`min`, `max`, `sum`, and `avg` retain the scale when possible, aggregating
raw values exactly (INT128 sums). Arithmetic and mixed-scale expressions
decode to numeric values. Expression constants always mean values, independent
of `decimal_scaled`. Same-scale comparisons use raw values; per-document
comparisons against numeric constants use raw integer bounds when representable.
A decimal sum wider than int64 renders as a double by default; scaled
output emits null with an aggregate overflow warning, as integer sums do.

### IP addresses

`ip` accepts IPv4 and IPv6 text. IPv4 uses the IPv6 v4-mapped encoding, so
`10.0.0.1` and `::ffff:10.0.0.1` are equal. Results use dotted IPv4 for mapped
addresses and compressed lowercase IPv6 otherwise. Sorting follows address
byte order. The default suffix templates are `_ip` and multi-valued `_ips`.

IP fields require `index: "match"` (the default), and reject `stored: true`.
There is no original source text to retain. Columns support retrieval, field
facets, sorting, collapse, and column-only value expressions such as `count`.
Facet selection and collapse identity use the encoded address.

`match` accepts an address or CIDR: `10.1.2.3/8` matches the entire `10.0.0.0/8`
network because host bits are ignored. IPv4 `/0` covers all mapped IPv4
addresses; IPv6 `::/0` covers all addresses. `/32` for IPv4 and `/128` for
IPv6 match one address. Range bounds and `any_of` members must be addresses;
CIDR is rejected there. Numbers, zone ids, and text containing NUL reject.
Prefix, wildcard/regexp, case-insensitive match, fuzzy matching, and facet
`term_filter` are unsupported. IP fields cannot be bare-word fields in
`simple_query`, but as one of its [qualifiers](query-reference.md#qualifiers)
`addr:10.0.0.1` is an exact match. Wildcard `multi_match`
field expansion probes each IP field and skips text it cannot parse.

### Booleans

`boolean` accepts JSON `true`/`false` and the strings `"true"`/`"false"`;
other values, including numbers 0 and 1, reject the document. Query literals
use the same rules: `flag:true`, `{"match": {"flag": false}}`.

Values are stored as 0/1 in the integer column. Sorting puts `false` before
`true`; field facet bucket values and collapse keys are JSON booleans.
Range queries accept boolean bounds, but range facets are not supported.
The default is `index: "none"`, as for `int`; `index: "range"` and
`index: "match"` add the corresponding numeric indexes. For filtering on a
boolean, `range` is the faster of the two, and the `_b`/`_bs` templates use it.
If every document has the flag, filtering on it alone without an index is about
as fast, and a few times slower if some have no value; an index still helps when
few documents match, or when another clause is selective.

Retrieved values are JSON booleans. Document columns have no boolean kind,
so gRPC returns a `col_val` column holding one boolean value (or array) per
document. Value expressions preserve booleans through selection (`min`,
`max`, and choices between booleans); arithmetic, `sum`, and `avg` produce
numbers. Summing a boolean counts true values.

### Range types

A range value is an object with an optional lower bound (`gte` or `gt`) and an
optional upper bound (`lte` or `lt`); a missing side is an open end:

```json
{"id": "promo-7", "valid": {"gte": "2024-06-01", "lt": "2024-07-01"}, "price": {"gte": 10.5, "lte": 20}}
```

Ingest is strict about the endpoint type: `long_range` rejects fractional
endpoints, and long or date endpoints outside the supported scalar domain
fail the document. An exclusive bound moves one value inward (`{"gt": 5}` on
`long_range` starts at 6). A lower bound above the upper bound, including an
empty interval after exclusive bounds, fails the document.

Luxir treats a partial date as its whole granule at ingest: `{"gte": "2024-06"}`
starts at the first millisecond of June and `{"lte": "2024-06"}` ends at its
last millisecond. `gt` excludes the whole named granule, as does `lt`.
Elasticsearch and OpenSearch differ: when they ingest a range field, a
partial-date `lte` such as `"2024-06"` does not extend to the end of the month. Dates without an explicit
offset are evaluated in UTC at ingest. `date_range` uses millisecond precision;
ISO strings, epoch milliseconds, `now`, and date math follow the scalar
`date` rules. Query bounds follow the scalar range-query coercion rules.

For `double_range`, an open lower end is `-Infinity` and an open upper end is
`Infinity`; explicit infinities at those ends have the same meaning. NaN is
rejected at ingest and in queries. `gt: "Infinity"` or `lt: "-Infinity"` makes
an empty interval. Negative and positive zero remain distinct, with `-0.0`
below `+0.0`. Long and date open ends extend to the int64 limits.

Search results return `{"gte": lower, "lte": upper}`, omitting open ends.
Date endpoints follow the request's date output mode: epoch milliseconds by
default, ISO strings with `date_iso`, milliseconds with `date_ms`, or
nanoseconds with `date_ns`. This applies to both ROWS and COLUMNS responses.

Range fields require `column` (the default) and support `index: "none"`
(the default) or `index: "range"` for an optional query index. They do not
support `stored` or `index: "match"`. Multi-valued range fields are not
supported yet.

The [range query](query-reference.md#range-fields) supports `intersects`,
`contains`, and `within`. `match` finds intervals containing a point value;
a partial date matches intervals overlapping its granule. `multi_match`
accepts explicitly named range fields and field weights;
wildcard field selectors do not select range fields. Sort, facets, collapse,
value expressions, and `any_of` are not supported on range fields.

### `text` versus `string`

Both accept text values, but they make different things searchable. Suppose
you index `"Red Bicycle"` using the built-in templates:

- **`title_t` (`text`)** indexes the words `red` and `bicycle`.
  `title_t:bicycle` matches, as does `title_t:"red bicycle"`.
- **`title_s` (`string`)** indexes the whole value `Red Bicycle`.
  `title_s:"Red Bicycle"` matches; `title_s:bicycle` does not.

Sorting text values requires a whole-value column, which `string` provides.
Faceting can use analyzed terms from a `text` field, but whole values are
often more appropriate, such as complete author names or categories.

The analyzer controls how `text` is split and normalized. Bare `"type": "text"`
defaults to splitting on whitespace with no filters; the `_t` template adds
Unicode word segmentation, case and accent folding, and English stemming.
See [Text analysis](#text-analysis) for the available components.

`string` keeps values verbatim by default. You can configure a
[normalizer](#string-normalization-and-length) to transform them, for example
by folding case or accents, without splitting them into words.
When one value needs both full-text search and whole-value
sorting or faceting, use a `text` field with a `string`
[variant](#field-variants). The built-in `_name` template provides this
combination for names.

### Flattened objects

A `flattened` field takes a JSON object (or an array of objects) and indexes
every leaf into one string field, however many distinct keys appear. Use it
when key sets are open-ended, such as Kubernetes labels or OpenTelemetry
attributes, so that they do not create one field per key:

```json
{"fields": {"labels": "flattened"}}
```

```json
{"id": "pod-1", "labels": {"app": "web", "env": "prod", "tier": {"zone": "a"}, "port": 8080}}
```

Name a leaf by its key path: the field name, a `.`, and the object keys
joined with `.`. Everything after the field name is the key path, so keys may
hold any character, dots included (`labels.app.kubernetes.io/name`). A
flattened field inside a [nested path](#nested-paths-and-qualified-field-names)
works the same way: `items.tags.color`.

| Query | Matches |
|---|---|
| `labels.app:web` | the leaf `app` equals `web` |
| `labels.tier.zone:a` | a nested leaf |
| `labels.app:=(web, db)` | any of the values (`any_of`) |
| `labels.app:we*` | prefix |
| `labels.app:[a TO m]`, `labels.port:>=8000` | ranges compare as strings |
| `labels.port:*` | the leaf exists |
| `labels:prod` | any leaf equals `prod` |
| `labels:*` | the field has any value |

A [field facet](faceting.md) on `labels.app` counts the values of that key,
with bucket labels that leave out the key path; a facet on `labels` counts
leaf values across all keys. `selected`, `mincount: 0`, `after` paging and
`term_filter` `prefix`, `include`, `exclude` and partitions work on both.

Leaves are strings: numbers and booleans index their text, as in a `string`
field, so `8080` matches `labels.port:8080` and ranges compare text (`"10"`
sorts before `"9"`). An array contributes each element under the same key
path. A key path names leaves: `labels.tier:*` does not match `tier.zone`.
A key that contains `.` is indistinguishable from nesting.

Retrieving the field returns an object: in rows as the field's value, in
column format as a `col_val` column with one object per document. With
`"stored": true` it is the object as indexed. Without it, the object is
rebuilt from the index: leaves come back as strings, keys in sorted order,
several values under one key path as a sorted, deduplicated array, and a leaf
whose key path and value exceed the 255-byte term limit in its fitted form
(see [Long terms](#long-terms)). Key paths cannot be retrieved on their own.

Flattened fields are always multi-valued (`set`), `index: match` and
`column: true`; they cannot have variants or a normalizer. `depth_limit`
(default 20) rejects a document whose objects nest deeper. `ignore_above`
(default 0, no limit) skips leaves longer than that many bytes; a stored copy
keeps them. Neither changes existing segments.

The supported operations are those of the term dictionary. Sorting,
collapse, value expressions, range facets, distinct counts, wildcard, regex
and fuzzy queries, `case_insensitive`, `term_filter` regexes, `missing` on a
key path facet, and free-text `simple_query` fields are rejected with an
error. A flattened field is a set of terms, not a nested document, so a
query cannot require two leaves to come from the same array element; use a
[nested path](nested.md) for that.

## Read the schema

The schema API uses the same JSON in both directions: what `GET` returns is
a valid `POST` body, and posting it back keeps the same definitions.

```http
GET /collections/main/_schema
```

```json
{
  "fields": {
    "id": {
      "type": "id"
    },
    "_version_": {
      "type": "int"
    }
  },
  "templates": {
    "_i": {
      "type": "int"
    },
    "_s": {
      "type": "string"
    },
    "_t": {
      "type": "text",
      "analyzer": {
        "tokenizer": "unicode_word",
        "filters": ["nfkc_cf", "fold", "kstem"]
      }
    },
    "_name": {
      "type": "text",
      "analyzer": {
        "tokenizer": "unicode_word",
        "filters": ["nfkc_cf", "fold"]
      },
      "variants": {
        "s": {
          "parent": "_s"
        }
      },
      "defaults": {
        "value": "s"
      }
    }
  }
}
```

(Abbreviated: the default schema defines a template for every suffix.)

Two sections:

- **`fields`** define individual fields. A document field named `title` uses
  `fields.title`. Explicit definitions take precedence over templates.
- **`templates`** define shared settings for fields whose names end in a
  matching suffix. A field named `anything_t` with no explicit definition uses
  the `_t` template. Matching uses the suffix from the final underscore.
  Templates are never usable as document fields themselves, and any definition
  can name one as `parent` to inherit its properties.

The built-in templates are:

| Suffix | Type and default behavior |
|---|---|
| `_nested` | Nested object path; structural, with no scalar value. |
| `_s` | Indexed exact string with a column. |
| `_sc` | Column-only exact string. |
| `_ss`, `_ssc` | Multi-valued forms of `_s` and `_sc`. |
| `_i`, `_is` | Integer column, single- or multi-valued. |
| `_b`, `_bs` | Boolean column with a points index (`index: "range"`), single- or multi-valued. |
| `_ip`, `_ips` | IP address terms, single- or multi-valued. |
| `_f`, `_fs` | Float column, single- or multi-valued. |
| `_d`, `_ds` | Double column, single- or multi-valued. |
| `_dt`, `_dts` | Date column with a points index (`index: "range"`), single- or multi-valued. |
| `_ld`, `_lds` | Calendar-date (`local_date`) column with a points index (`index: "range"`), single- or multi-valued. |
| `_p`, `_ps` | Geo point column with a points index (`index: "range"`), single- or multi-valued. |
| `_t` | Unicode-word text with NFKC case folding, accent folding, English possessive removal, and KStem English stemming. The general-purpose text field. |
| `_u` | Unicode-word text, case- and accent-sensitive. |
| `_un` | Unicode-word text with NFKC case folding; accents preserved, no stemming. |
| `_w` | Text split on whitespace, case- and accent-sensitive. |
| `_wl` | Text split on whitespace, Unicode-lowercased; no normalization or accent folding. |
| `_name` | Unicode-word text with case and accent folding and no stemming, plus a whole-value string variant for facets and sorting. |
| `_names` | Multi-valued form of `_name`. |
| `_v`, `_vs` | Single- or multi-valued vector column; storage-only until a metric is set on a concrete field. |

Text fields are **stored** in the default compressed **stored_resource**.
Numeric suffixes are column-backed but do not build a points index by default;
range and exact-match queries still work by quickly scanning the column. Define a
concrete field with `index: "range"` when those operations need a points index,
or `index: "match"` for a term dictionary that serves exact matches and lets
field facets on low- and medium-cardinality values count without scanning the
column (see [Faceting](faceting.md)). For timestamps, see
[Range index for timestamps](dates.md#range-index-for-timestamps).
The geo suffixes `_p` and `_ps` build one by default, because geo queries are
their only use.

## Field templates for dynamic fields

Templates are useful when you do not know every field name ahead of time. An
ecommerce catalog can gain new product classes, each with its own attributes.
Define their shared settings once, and new matching fields work automatically.

This schema combines an explicit `productname` field with a custom `_attr` template
for string attributes. The built-in templates remain available:

```http
POST /collections/catalog/_schema

{
  "fields": {"productname": {"parent": "_t"}},
  "templates": {"_attr": "string"}
}
```

Index a product with a `shoe_width_attr` field:

```http
POST /collections/catalog/_update

{"docs": [{"id": "shoe1", "productname": "Trail shoes", "shoe_width_attr": "wide"}], "commit": {}}
```

Later, a new product class introduces `socket_attr`. No schema update is
needed:

```http
POST /collections/catalog/_update

{"docs": [{"id": "cpu1", "productname": "Desktop processor", "socket_attr": "AM5"}], "commit": {}}
```

Both attribute fields use `_attr`'s string settings, so you can filter, sort,
and facet on them immediately after the commit:

```http
POST /collections/catalog/_search

{"query": "socket_attr:AM5", "fields": ["id", "productname", "socket_attr"]}
```

```json
{
  "docs": [
    {
      "id": "cpu1",
      "productname": "Desktop processor",
      "socket_attr": "AM5"
    }
  ]
}
```

An explicit definition overrides a template for that field. You can also
define every field individually if the field names are known in advance.

## Synonym sets

Store named sets in the collection schema to reuse them in
[instant searches](typo-tolerance.md#synonyms). A set does nothing until a
search names it. Each set holds the same entries you can write inline.

```http
POST /collections/furniture/_schema?mode=set

{
  "synonyms": {
    "products": [
      ["couch","sofa"],
      {"from":"ceiling lamp","to":"ceiling light","weight":0.7}
    ]
  }
}
```

If you indexed the furniture in the [synonyms example](typo-tolerance.md#synonyms),
try the stored set alongside an inline entry.

```http
POST /collections/furniture/_search

{
  "query": {"instant_query": {
    "q":"couch",
    "fields":["title_t"],
    "synonyms":["products",["desk","writing table"]]
  }},
  "fields":["id"]
}
```

The search uses the set from its schema snapshot. Use `"synonyms":"products"`
when the search needs just one set. Unknown names are errors. Write the entries
of a set directly in its array. Set names use letters, digits, underscores,
and hyphens. A set cannot name another set.

`mode=set` replaces each named set in the body and keeps the others. An empty
array keeps the name with no entries. To remove a name, fetch the authored
schema, omit the name, and write it back with `mode=replace_all`. The authored
and resolved views both show the entries.

Use `expected_generation` on a schema write to protect against concurrent
changes. Get the `generation` from the last schema write or from
`GET /collections/furniture/_schema?view=resolved`. If it is `42`, pass
`?expected_generation=42`. A write against a different generation returns
HTTP 409. In gRPC, both GetSchema and SetSchema return `generation`.

## Search settings

Store named result-list defaults under `search_settings`. Each value uses the
same fields as a result list in a search request.

```http
POST /collections/products/_schema?mode=set

{
  "search_settings": {
    "shop": {
      "query": {"instant_query": {"fields": ["title_name", "brand_name"]}},
      "filter": ["in_stock_b:true"],
      "fields": ["id", "title_name", "price_f"],
      "limit": 20
    }
  }
}
```

Names use letters, digits, underscores, and hyphens. With `mode=set`, each
entry in the body replaces the entire stored entry of that name. Other names
stay in place. To remove a name, fetch the authored schema, omit the name,
and write the schema back with `mode=replace_all`. The authored and resolved
schema views both show search settings.

Send `settings` and `unset` with the search request, including for nested
lists. Send the list's `offset`, `pins`, and `explain_pins` with the request
as well. Send the text `q` and the `caret` for a box at the top of the stored
entry's query. A box wrapped inside another query needs its own text. A nested
list can store text in its own direct box.

On every schema write, Luxir prepares each stored list against the proposed
schema and checks its explicit return fields. It uses sample text for boxes
that take text from the request. If a list has no query and fails to prepare,
Luxir also checks whether it can run with an instant search box supplied by
the request. An unknown field, a field that cannot be returned, or a missing
synonym set can block the write, and so does a [variable](query-language.md#variables):
stored expressions cannot read the `vars` of a request. A setting left untouched
by the write that also fails against the current schema produces a warning.
See [Named settings](searching.md#named-settings) for how searches use these lists.

## Define fields

Use `POST` to define fields. The default, `mode=set`, sets each named
definition and leaves everything else alone:

```http
POST /collections/main/_schema

{
  "fields": {
    "title": {
      "type": "text",
      "stored": true,
      "analyzer": {
        "tokenizer": "unicode_word",
        "filters": ["nfkc_cf", "fold"]
      }
    },
    "year": {
      "type": "int",
      "index": "range"
    },
    "vec": {
      "type": "vector",
      "dims": 768,
      "metric": "cosine"
    }
  }
}
```

The response is the full resulting schema, the same shape `GET` returns.

When a definition only needs a type, a bare string works:

```http
POST /collections/main/_schema

{"fields": {"year": "int", "author": "string"}}
```

Setting an existing field replaces its entire definition.

Each tokenizer or filter is `{"name": ..., "params": {...}}`. Components
without parameters can use a bare name, as in the `title` example above.
Parameters are typed JSON values (a string, number, bool, or list).

`mode=replace_all` replaces the whole schema:

```http
POST /collections/main/_schema?mode=replace_all

{"fields": {"title": "text", "year": "int"}}
```

The reserved `id` and `_version_` fields are added automatically if omitted.
`_version_` is a fixed, retrieval-only reserved field with no index, column or
stored capability. It returns the update version of the request that indexed
the document. Its capabilities cannot be configured. Setting it in document
input is rejected. Optimistic concurrency is not supported. The resolved schema
view reports null search and value bindings for this field.
Omitting templates removes them, leaving a schema with only explicit fields.
To edit the existing schema, start from `GET` output. Each successful
publication advances the schema generation.

## Field properties

| Key | Meaning |
|---|---|
| `type` | The [field type](#field-types): `text`, `string`, `int`, `float`, `double`, `decimal`, `boolean`, `ip`, `date`, `local_date`, `vector`, `sparse_vector`, `geo_point`, `flattened`, `long_range`, `double_range`, `date_range`, `id` |
| `scale` | `decimal` only, required from 0 to 18; inherited from `parent`. |
| `index` | `match`, `range`, or `none`; absent = the type's default (`text`/`string`/`sparse_vector` index for match, numerics don't) |
| `column` | store values in a per-field column (sorting, faceting, analytics); supported and default-on for types other than `text` and `sparse_vector` |
| `multi` | `false`, `true`, `"set"`, or `"array"`; see [Multi-valued modes](#multi-valued-modes) |
| `stored` | keep canonical source text for TEXT/STRING/ID retrieval, before analysis/normalization; default on for `text` only; ignored for numerics |
| `stored_copy` | with `_source_` enabled, `false` permits a stored root TEXT/STRING field to be served from its document source. Inherits from a parent when set there, then from the selected stored resource |
| `stored_resource` | stored-field group for TEXT/STRING/ID; empty or absent inherits, falling back to `_stored_`; see [Stored resources](#stored-resources) |
| `analyzer` | `text` only: `{"char_filters": [...], "tokenizer": <component>, "filters": [...]}`, or the name of a registered analyzer such as `"english"`; see [Text analysis](#text-analysis) |
| `normalizer` | `string` only: a list of filter components applied to each whole value, with no tokenizer; see [STRING normalization and length](#string-normalization-and-length) |
| `long_terms` | `string`, `text` (per token), and `id`: `hash128` (default), `truncate`, or `reject` for terms over 255 bytes after normalization/analysis; see [Long terms](#long-terms) |
| `index_options` | `text` only: `positions` (default), `freqs`, or `docs`, what the postings record per term; see [Postings detail and norms](#postings-detail-and-norms) |
| `common_grams` | Positive inverse frequency cutoff for storing [common word pairs](#common-word-pairs) on text fields with indexed positions |
| `norms` | `text` only: keep per-document length norms for scoring; default `true`, always off at `docs`; see [Postings detail and norms](#postings-detail-and-norms) |
| `offsets` | `text` only: store a sample of source offsets, one per 128 positions, beside long stored text; default `true`; see [Offsets for highlighting](#offsets-for-highlighting) |
| `k1` | `text`, `string`, and `id`: BM25 term frequency saturation, finite and at least `0`, default `1.2`; see [BM25 parameters](#bm25-parameters) |
| `b` | `text` only: BM25 length normalization, `0` to `1`, default `0.75`; see [BM25 parameters](#bm25-parameters) |
| `stored_phrases` | `text` only: verify phrases against the logical field's stored source in segments without positions. Inherits from the parent, defaulting to `false` |
| `unit` | `date` only: `ms` (default) or `ns`. Inherits from the parent and is part of the field signature. An existing date definition cannot change its resolved unit. |
| `variants` | Map from label to another field definition receiving the same input value; bare type strings work here too; see [Field variants](#field-variants) |
| `defaults` | For fields with variants, choose `self` or a variant label to override the inferred `search` and `value` bindings, and `sort` for sorts (default: the value binding); see [Default bindings for variants](#default-bindings-for-variants) |
| `plugin_type` | A field type a plugin registers (`{"name": ..., "params": {...}}`); its values split into outputs, which are variants of the field. See [Plugins: field types](../dev/plugins.md#field-types) |
| `parent` | inherit any unset properties from a field or template |
| `dims`, `truncate_dims`, `metric`, `normalized`, `normalize_on_write`, `encoding` | `vector` only; `metric`: `l2`, `ip`, `cosine`, `hamming`, `none`; `encoding`: `f32`, `f16`, `bf16`, `sq8`, `bit` (`hamming` defaults to and requires `bit`); see [Vector search](vector-search.md) |
| `ignore_malformed`, `ignore_z_value` | `geo_point` only; skip malformed points instead of failing the document, and accept and drop a third (altitude) coordinate. `ignore_malformed` defaults to `false`; `ignore_z_value` defaults to `true`. See [Malformed points and altitude](geo-search.md#malformed-points-and-altitude). |
| `depth_limit`, `ignore_above` | `flattened` only: the deepest object nesting accepted (default 20), and the longest leaf indexed, in bytes (default 0, no limit). See [Flattened objects](#flattened-objects). |
| `reverse_map` | `nested` only; defaults to `true`. Store each child row's owner in segments written from now on; see [Declaring nested paths](nested.md#declaring-nested-paths). |
| `coerce` | `int`, `float`, `double`, `decimal` only; default `true`. A zero-length string is treated as no value, like a null or an absent field, and an empty array element is dropped. A whitespace-only or otherwise unparsable string still fails the document. Set `false` to reject empty strings too. Applies to ingest; a query value must still parse. A numeric variant of a field follows the option of the field it indexes, not its own. |
| `ann` | `vector` only; approximate index codec and parameters. RaBitQ is the default; PQ requires explicit `codec:"pq"`. See [Index settings](vector-search.md#index-settings). |

Every property is optional. Absent means "inherit from `parent`, else the
type's default", and the schema you read back stays as sparse as the one you
wrote.

An empty `analyzer: {}` inherits the parent's analyzer. Naming a tokenizer,
listing any token filter, or naming a registered analyzer replaces the whole
chain, including character filters (token filters alone get the `whitespace`
tokenizer). Setting only `char_filters` keeps the parent's tokenizer and token
filters, replacing its character filters. Without a parent analyzer, the base
is `whitespace` with no token filters.

`column` and `stored` solve different problems. A column is a typed,
per-field structure used by sorting, faceting, analytics, numeric/geo queries,
and vector search. Stored fields keep canonical source text for retrieval in
compressed chunks. Analyzed text has postings and stored retrieval but no
per-document value column; use a `string` variant when the same source value
must also sort or facet. Scalar types return their values from columns without
a second stored copy.

For PQ, positive `ann.pq.m` requires positive effective (inherited) `dims`
and must divide the stored dimension: `truncate_dims` when set, else `dims`.
Omitted or zero `m` selects automatically and permits inferred dimensions.
Validation includes inherited ANN settings and variants.

### Multi-valued modes

`multi` is inherited when omitted and defaults to `false` (one value).
`true` selects the type's default: set for INT, FLOAT, DOUBLE, DECIMAL, BOOLEAN, IP, DATE, and
STRING; array for TEXT, VECTOR, and GEO_POINT. Explicit `"set"` and `"array"`
select a mode. Array-only primary types reject `"set"`; ID is reserved for
the single-valued `id` field.

- **Set:** each document's column values are sorted and deduplicated after
  coercion and normalization. Numbers and dates use ascending numeric order;
  strings use byte order after normalization and any
  [long-term fitting](#long-terms), whether indexed or column-only.
- **Array:** columns preserve source order and repeats after coercion and
  normalization. Stored source, when enabled, keeps source order and repeats
  independently of the column mode. Numeric fields have no stored-source copy.

Bare multi-valued numeric, date, and STRING fields sort by their minimum
ascending and maximum descending in both modes. Per-document numeric reducers
such as `min(f)`, `max(f)`, `count(f)`, `sum(f)`, and `avg(f)` consume the stored
values; `count(f)` also counts STRING, ID and GEO_POINT values, so a set
counts a repeated value once and an array counts each repeat. Default facets
count each document once per bucket in either
mode, even when several values fall in that bucket. Indexed STRING postings
also contain each document once per term in both modes.

The declaration resolves against each representation's own type. With `true`,
a TEXT primary uses an array and its STRING variant uses a set. With `"set"`,
set-capable representations use sets and array-only variants use arrays.
Explicit `"array"` applies to every representation.

The authored schema view echoes `true`, `false`, `"set"`, or `"array"`,
preserving inheritance through type-changing templates. The resolved view
reports the effective mode: `true` for the type's default, `"array"` for an
array on a set-capable type, and `false` for a single-valued representation.
Changing the effective mode starts a new introduction generation and affects
newly indexed data; reindex original values to convert existing documents.

### Stored resources

Stored values are grouped by `stored_resource`, and each group is compressed
in chunks of whole documents. The top-level `stored_resources` map declares
the groups; the default `_stored_` always exists, and without an entry it uses
LZ4 with 16KB chunks of at most 128 documents. A field may name only `_stored_`
or a declared group, and a group name starts and ends with `_` (for example
`_stored_logs_`), so it never collides with a field or template name.

```http
POST /collections/logs/_schema

{
  "fields": {"message": {"type": "text", "stored_resource": "_stored_logs_"}},
  "stored_resources": {
    "_stored_logs_": {"codec": "zstd"}
  }
}
```

| Key | Meaning |
|---|---|
| `codec` | `lz4` (default): fast to write and read. `zstd`: much smaller for repetitive text such as logs, at more CPU per chunk |
| `zstd_level` | `zstd` only: 1 (fastest) to 22 (smallest); default 3 |
| `chunk_size_bytes` | target uncompressed bytes per chunk, 1024 to 4194304; default 16384, or 65536 with `zstd` |
| `max_docs_per_chunk` | most documents per chunk, 1 to 65536; default 128, or 1024 with `zstd` |
| `zstd_dictionary` | `zstd` only: enable one dictionary per resource, shared by its segments; trained by a merge |
| `zstd_dictionary_bytes` | dictionary capacity upper bound, 1024 to 262144; default 65536. Requires `zstd_dictionary` |
| `stored_copy` | default for fields assigned to this resource, including `_stored_`. Defaults to `true` |

Larger chunks compress better, but returning one stored document decompresses
its whole chunk. Chunks are compressed as documents are indexed, so the codec
and level also set indexing cost; levels above the default compress much more
slowly for little further gain. Each segment records its codec and chunk
limits, so a change applies to segments written afterwards. A merge copies
compressed chunks from inputs that already match its output codec, chunk
limits and dictionary and recompresses the others; the level alone does not trigger
recompression. Inputs where more than 1% of chunks were sealed before filling
(each small flush ends in one) are also recompressed, so documents indexed a
few at a time still end up in full-size chunks. `mode=set` replaces the named
entries and keeps the others.

A dictionary holds text shared by documents of a resource, such as common
values and log templates, so chunks can refer to it. That matters most for
small chunks, which compress poorly on their own.
For retrieval-heavy workloads (many single-document fetches), prefer small
chunks plus a dictionary over large chunks:

```json
"stored_resources": {
  "_stored_": {"codec": "zstd", "zstd_dictionary": true,
               "chunk_size_bytes": 4096, "max_docs_per_chunk": 32}
}
```

The first merge with at least 100 times the configured capacity (at most
8 MiB) of live stored data trains the resource's dictionary. Earlier segments
have none; later segments share the dictionary and each stores its bytes once.
Capacity is an upper bound: training can produce a smaller dictionary. The
benefit is greatest with small chunks; with large chunks, decoding can be slower.

There is no automatic retraining. Changing `zstd_dictionary`,
`zstd_dictionary_bytes` or the codec clears the current dictionary so a later
merge can train another. After a restart, the dictionary from the largest
live segment carrying one is used.

### The `_source_` resource (experimental)

The reserved stored resource `_source_` keeps every document exactly as
submitted, in files apart from the index (the `separated` layout); see
[Documents](documents.md#keeping-documents-as-submitted-_source_). Declaring it
turns the store on for documents indexed from then on. No field may name it as
its `stored_resource`, and only `_source_` may use the separated layout in this
release. Every key is optional.

```json
"stored_resources": {
  "_source_": {"codec": "zstd", "excludes": ["password_s"]}
}
```

| Key | Meaning |
|---|---|
| `enabled` | `false` keeps the entry but stops storing sources for new documents. **It also deletes existing sources: the next merge of a segment drops that segment's sources and their files for good, and switching the store on again does not bring them back.** Absent means `true` |
| `layout` | `separated`, the only layout `_source_` takes (absent selects it) |
| `codec` | `zstd` (default) or `lz4` |
| `zstd_level` | `zstd` only: 1 to 22, for flushes and merges alike; by default flushes compress at 3 and a merge that rewrites a flushed block at 7 |
| `chunk_size_bytes` | target uncompressed bytes per block, 1024 to 4194304; default 16384. One document larger than this gets a block of its own |
| `max_docs_per_chunk` | most documents per block, 1 to 65536; absent lets the bytes alone close a block |
| `min_live_ratio` | a merge keeps referencing a source file while at least this fraction of its documents is live, and rewrites the live ones otherwise; above 0 up to 1, default 0.5 |
| `min_file_bytes` | a merge also rewrites a source file smaller than this so small files fold together; default 4194304 |
| `max_files` | a merged segment references at most this many source files plus the one it writes (more only when a file it would rewrite cannot be read and is kept as it is); files holding less than `1/max_files` of its live source bytes are rewritten together; default 32 |
| `includes` | keep only these paths of each document's source; see [Documents](documents.md#keeping-only-part-of-the-source) |
| `excludes` | keep all but these paths; at most one of `includes` and `excludes` |
| `zstd_dictionary` | `zstd` only: one dictionary for the store, trained by the first merge holding 512 KiB of source, trained again as the store grows, and used by files large enough to gain from it; default `true` |
| `zstd_dictionary_bytes` | dictionary capacity upper bound, 1024 to 262144; default 65536 |

Inline stored resources keep physical copies by default. Set `"stored_copy": false`
on an inline resource or field to let a stored root TEXT or STRING field use
the original document when it contains the indexed value. Filtered and mapped
documents keep their physical copies. Dedicated resources can group fields
that are frequently fetched together. For example, put the title and author
in `_summary_` with its default policy, and let the article body use the source
via `"stored_copy": false` in `_stored_`. Turning `_source_` off moves
source-backed values into stored fields as merges drop the sources.

`mode=set` adds or
replaces the entry like any other resource. `mode=replace_all` keeps the current
`_source_` entry unless the replacement names it, because dropping it would make
the next merges discard every stored source; turn the store off explicitly with
`"_source_": {"enabled": false}`. The store is experimental: the file format is
meant to freeze, but carries no compatibility promise yet.

### Merge policy

Segments written by flushes are merged in the background. The top-level
`merge_policy` chooses how: `name` selects a registered policy (empty or
absent selects `log`) and `params` configures it. Without one, the
collection uses `log` with the node's `--indexing.merge-factor`
(default 10). Three more fields bound the segments any policy's background
merges build, and a fourth sets when a quiet collection merges what is left:

| Field | Default | Meaning |
|---|---|---|
| `max_merged_segment_bytes` | 5 GiB; 32 GiB with a vector field; 1 GiB on remote storage | Live bytes a merge may produce. `0` is unlimited |
| `max_merged_segment_docs` | 50,000,000; 8,000,000 with a vector field; 10,000,000 on remote storage | Live docs a merge may produce, at most 2147483647. `0` is unlimited |
| `deletes_pct_allowed` | 20 | Deleted share (percent, 1 to 100) past which a segment that no longer merges is rewritten; `100` never rewrites |
| `idle_merge_after_ms` | 60000 | Time without a flush after which the policy merges the small segments it left behind; `0` never does, at most 2592000000 (30 days) |

The two size defaults can be changed per node with the
[`--indexing.merge-max-*` flags](operations.md).

A segment's bytes are its data files without its live docs file, prorated by
its live docs. A merge takes compatible sources in segment order and stops
before the first that would carry it past a cap. A segment over half of either
cap is terminal: `log` no longer selects it, and stats report it as `terminal`.
Once more than `deletes_pct_allowed` of a terminal segment is deleted, the
writer rewrites it when no other merge can run. It picks adjacent candidates
that fit the caps before checking compatibility, so an incompatible neighbor
can use room a compatible one could have had. Other segments drop their
deletes as they merge. These rewrites are not done on remote storage yet. A
force merge (`max_segments`) ignores the caps and logs a warning when it passes one.
With `respect_merge_caps` it instead runs a sequence of merges that pack
adjacent non-terminal segments first-fit within the caps and the merge
working-set limit, leaving terminal segments as they are, until it reaches
`max_segments` or no further merge fits. Use it with `"max_segments": 1` to
compact a collection on a small node without building one oversized segment.

`log` merges a level only once it has `merge_factor` segments, so a
collection that stops being written keeps the segments its last flushes left
on each level. Once no segment has been flushed for `idle_merge_after_ms`,
`log` packs its non-terminal segments, in segment order, into merges that fit
the caps, and the writer runs the first that is admitted. An idle merge
grows its largest source at least four times: a segment holding over a quarter
of a merge's live rows is left out of it, so a collection written a little at
a time does not rewrite its large segments in every quiet period. After ten
quiet periods without a flush, growing it twice is enough. Each later idle
merge waits for another quiet period, so a quiet collection rewrites at most
one cap's worth of bytes per period. A failed idle merge is
not retried until one of its segments changes. The wait also starts when a
collection opens, so a collection that opens with such a tail merges it
without new writes.

The defaults suit collections up to a few hundred GB. A multi-TB collection
would otherwise hold thousands of 5 GiB segments, and every segment adds
per-query cost: raise `max_merged_segment_bytes` to about the collection's
live bytes / 128, rounded to a power of two, between 5 and 64 GiB (16 GiB at
2 TB, 64 GiB at 10 TB). Larger segments make each terminal merge longer, and
a collection runs one merge at a time.

```http
POST /collections/logs/_schema

{
  "merge_policy": {"name": "log", "params": {"merge_factor": 4},
                   "max_merged_segment_bytes": 17179869184}
}
```

| Policy | Params | Behavior |
|---|---|---|
| `log` | `merge_factor` (integer, at least 2; default the node's `--indexing.merge-factor`) | A segment's level is how many times `merge_factor` divides into its live row count (its documents, or a nested field's child rows when there are more, prorated by its live documents). Once `merge_factor` segments share a level, the policy proposes that level for merging, lowest level first. It also proposes a level with fewer segments once their live size reaches a cap. Compatibility can split a proposal, so a level can produce several merges and a cap-triggered merge can produce a nonterminal segment. Terminal segments take no part. |

Plugins can register other policies, for example one that merges only
segments with overlapping ranges on a timestamp or tenant field, so each
segment covers a narrow range. A request that supplies an unknown name or an
invalid param fails and lists what is valid, as does a limit out of range. A
`mode=set` update that omits `merge_policy` keeps the collection's policy
without re-checking it. Changes apply to subsequent merge decisions. If the
binary no longer has a policy named in the stored schema, the collection loads
with a warning and merges with the default policy.

### Segment overlays

Plugins can attach extra per-segment structures to a collection, for example
filters that let a search skip segments. The top-level `segment_overlays`
lists them: `name` is unique in the schema, `kind` is registered by a plugin,
`fields` names the physical fields covered (exact names or globs with one
`*`), `params` configures the kind, and segments with fewer than `min_docs`
documents get no overlay.

```json
{
  "segment_overlays": [{"name": "ids", "kind": "my_kind", "fields": ["trace_id"],
                        "min_docs": 10000}]
}
```

Overlays are built at merge time only, for the segments a merge writes. A
freshly flushed segment, and a segment written before the overlay was defined,
has none until a merge rewrites it, so a plugin that reads an overlay treats a
missing one as "no help here", never as "no match". Nothing rebuilds the
overlays of existing segments in the background: a force merge is the only
way to give them a new or changed overlay today.

A failed build never affects indexing: the segment goes without the overlay,
and the next merge of that segment tries again. What a failed read does
depends on the kind's policy. For an advisory kind, an overlay whose bytes are
invalid reads as absent; for a required kind, it fails every search that uses
it. A read that fails for another reason (a storage error) is not treated as
invalid bytes under either policy: the search that hit it fails, and the next
use tries again.

The overlay's content depends on its kind, the kind's version, `fields` and
`params`. Changing any of them makes the existing overlays stale, and so does
removing the overlay: the next commit drops stale overlays from their
segments, and later merges build the new definition. Reordering `fields` or
`params` and changing `min_docs` drop nothing. Renaming defines a new overlay
and drops the old one.

Overlays are keyed by `name`. `mode=set` sets the named overlays and keeps the
others; an entry with only a `name` (no `kind`) removes that overlay.
`mode=replace_all` replaces the whole list. A request with an unknown kind or
an invalid param fails and lists what is valid. If the binary no longer has
the kind of a stored overlay, the collection loads with a warning: nothing
builds that overlay, and the overlays already built are kept.

### Append-only collections

The top-level `append_only` makes a collection take only new documents:
documents bring no `id`, and update requests carry no `delete_ids` (the
request fails). Nothing is ever overwritten, so a write never looks up older
documents. A document that has an `id` is rejected with a document error,
or, with `"ids": "drop_ids"`, indexed without it. With `"id_mode": "generate"`
the engine still assigns ids; `"id_mode": "require"` cannot be combined with
`append_only`.

```http
POST /collections/logs/_schema

{
  "append_only": {"enabled": true, "ids": "drop_ids"}
}
```

| Key | Meaning |
|---|---|
| `enabled` | `true` makes the collection append-only; `false` clears the setting |
| `ids` | `reject_ids` (default): a document with an id is rejected. `drop_ids`: its id is dropped |

`mode=set` replaces `append_only` only when the request names it. Documents
indexed before it was enabled keep their ids. Documents indexed without an
id cannot be fetched, overwritten or deleted by id later, also after the
setting is cleared.

Without the setting, a request whose documents all lack an id and that has
no `delete_ids` looks nothing up either; the option enforces that shape.
A source stored with `_source_` keeps the document as sent, including a
dropped `id`.


## Text analysis

A text analyzer applies an ordered list of `char_filters` to the whole value,
then one tokenizer, then an ordered list of token `filters`. Both lists are
optional.

### Cleanup before tokenization

```json
{
  "fields": {
    "body": {
      "type": "text",
      "analyzer": {
        "char_filters": [
          "html_strip",
          "nfkc_cf",
          {"name": "mapping", "params": {"mappings": ["- =>", "\u2014 =>"]}}
        ],
        "tokenizer": "unicode_word",
        "filters": ["fold", "kstem"]
      }
    }
  }
}
```

Character filters run in the written order, separately for each field value.
For example, HTML stripping followed by character removal can decode `&#45;`
and then delete the resulting hyphen. Reversing those filters leaves that
hyphen in the tokenizer's input. Removing `-` from `foo-bar` produces one
`foobar` token, instead of two words separated by punctuation.

| Character filter | Behavior |
|---|---|
| `nfkc_cf` | Unicode NFKC case folding, including default-ignorable removal, before segmentation. |
| `mapping` | Apply case-sensitive, leftmost-longest rules from `params.mappings`. Map to an empty replacement to delete text. |
| `html_strip` | Extract text, remove tags/comments/declarations and script/style contents, and decode named and numeric HTML character references once. |

All except `mapping` take no parameters. Lowercase, accent folding, stemming,
and possessive removal are token filters only. `nfkc_cf` is also available as a
char filter because compatibility normalization before segmentation can change
word boundaries.

`mapping` takes a list such as `["ph => f", "\u2014 => "]`. The longest
source at each input position wins; rule order does not break ties, and duplicate
decoded sources are rejected. Replacements are not rescanned by the same filter.
Use multiple mapping filters to apply successive rewrites. An empty list is a
no-op; empty sources are invalid.

Each rule has exactly one unescaped `=>`; ASCII whitespace at either edge of
each side is trimmed. Use ordinary JSON escapes for characters, as in
`"\u2014 =>"` to delete an em dash. Mapping-level escapes are needed only to
preserve edge whitespace or include a literal `=>`: `"x => \\u0020"` maps
`x` to a space, and `"\\u003d> => arrow"` maps `=>` to `arrow`. Double the
backslash in JSON for these mapping-level escapes. Mapping escapes accept
`\\`, `\n`, `\r`, `\t`, `\b`, `\f`, and `\uXXXX`, including surrogate pairs.
Invalid UTF-8, malformed escapes, unknown parameters, and non-string rules are
rejected. For folded matching, put `nfkc_cf` before mapping and write folded
sources in the rules.

`html_strip` removes inline tags without separating text: `H<sub>2</sub>O`
becomes `H2O`. Its inline list follows Lucene, including `img`, `input`,
`select`, and `textarea`; other tags, including `br` and unknown names, emit
newlines. Comments/declarations disappear; script/style regions become separators.
Quotes protect attribute values only immediately after `=` and optional
whitespace, so `title=O'Reilly` works. Unterminated ordinary tags preserve `<`;
unterminated comments and script/style regions consume the remainder. CDATA
delimiters disappear but contents stay literal, including `<` and `&`.
Named/numeric references decode once, including legacy semicolonless names;
unknown references stay literal and invalid numeric scalars become U+FFFD.
Decoded `&lt;b&gt;` stays text. It never executes scripts, fetches resources,
or expands document-defined entities. This extracts indexing text; it is neither
a browser rendering model nor an HTML sanitizer for safe display.

Cleanup runs for analyzed queries. Prefix/fuzzy terms and TEXT range bounds
use normalizing character filters before token normalization; `html_strip` is
excluded. Wildcard/regex literals retain per-codepoint normalization, while
character classes remain exact. Multi-character mapping sources do not span
adjacent pattern literals, so `ph => f` applies to a prefix term but not the
`ph` in `ph*`. Literal normalization currently rejects expansions beyond 32
codepoints per input codepoint. HTML markup and entities are not decoded inside
patterns. Already-analyzed phrase `terms` remain verbatim.
Stored source values retain the submitted text.

An analyzer specifying only `char_filters` keeps the inherited tokenizer and
token filters. Schema changes affect future indexing; reindex existing documents
to apply new cleanup rules to them.

### Tokenizers and token filters

A tokenizer is followed by the configured token filters:

| Component | Meaning |
|---|---|
| `unicode_word` | Tokenizer: Unicode word segmentation (UAX#29). |
| `whitespace` | Tokenizer: split on whitespace. The default when an analyzer lists filters but no tokenizer. |
| `keyword` | Tokenizer: the whole value as one token. |
| `nfkc_cf` | Filter: Unicode NFKC_Casefold, including default-ignorable removal. |
| `lowercase` | Filter: Unicode lowercasing only. |
| `fold` | Filter: accent and diacritic folding. |
| `english_possessive` | Filter: remove a trailing `'s`. |
| `kstem` | Filter: KStem English stemming; optional `possessive` parameter. |
| `stop` | Filter: remove tokens in the required non-empty `params.words` list. |

`unicode_word` writes U+2018 and U+2019 as ASCII apostrophes (U+0027) in
the words that retain them under UAX#29. Word boundaries, offsets, and positions
follow the original text. Bare query literals, such as prefixes, get the same
character mapping without word segmentation.

A field's analyzer runs at both index and query time. A query can analyze its
text with a [named analyzer](#named-analyzers) instead through the
[query-time analyzer](query-reference.md#query-time-analyzer) option.

Prefer `nfkc_cf` to `lowercase` on Unicode-segmented text: bare lowercasing
leaves equal-looking strings unequal (composed versus decomposed forms, final
sigma), while NFKC case folding makes them compare equal. It also removes
invisible default-ignorable characters such as soft hyphens, ZWJ/ZWNJ, and
variation selectors: `co<U+00AD>operate` matches `cooperate`. Tokens that become
empty are dropped without a position gap. Normalization follows Unicode 15.1.0
and stream-safe NFC; runs exceeding 30 non-starters in
NFKD receive U+034F (CGJ), so those adversarial inputs can differ from ICU.

`stop` takes authored words, for example
`{"name":"stop","params":{"words":["THE","Cafe\u0301"]}}`. Stop words are
analyzed like field text up to the stop filter, including character filters,
tokenization, and preceding token filters. Each must produce exactly one token;
analyzed duplicates collapse. A schema set rejects words producing zero or
several tokens. Loading a stored schema logs a warning and drops those words,
so schemas saved under an older analysis version still load. There is no
`ignore_case` parameter: preceding filters determine how words and tokens meet.
For example, stop after `kstem` analyzes `ponies` to `pony`. Later filters do not
affect the stop set.

Removed tokens leave position holes before the next emitted token, preserving
phrase distances. Trailing holes are preserved between indexed values, in
addition to the fixed 100-position gap, and between `phrase.words` entries.
Stop does not remove prefix/fuzzy/range terms or wildcard/regex literals during
normalization, and cannot appear in STRING normalizers.

`kstem` implements Bob Krovetz's dictionary-based English stemming algorithm:
`ponies` becomes `pony`, while recognized dictionary words are preserved or
replaced by their dictionary mapping. It runs at both index and query time
for `_t` fields. In custom analyzers, put it after `lowercase` or `nfkc_cf`,
and after `fold` if used. Tokens containing anything outside lowercase ASCII
letters, or with lengths outside 3-49 letters, pass through unstemmed.

`english_possessive` removes one trailing apostrophe followed by `s` or `S`,
matching Lucene's EnglishPossessiveFilter. It accepts ASCII apostrophes, right
single quotation marks (U+2019), and fullwidth apostrophes (U+FF07). Other
apostrophes and a bare trailing apostrophe are unchanged: `Winter's` becomes
`Winter`; `don't` and `dogs'` are left alone. The tokenizer may already discard
a trailing apostrophe before filtering.

Bare `"kstem"` includes equivalent possessive removal by default, stripping
the suffix before stemming within one filter stage. `_t` uses this default, so
`title_t:winter` matches `Winter's Tale`. To request stemming alone, disable
possessive removal explicitly:

```json
{"name": "kstem", "params": {"possessive": false}}
```

The standalone filter is useful without stemming. When placing it before
`kstem`, set `possessive: false` on KStem so removal happens only once.
Possessive removal applies even when the remaining word is non-ASCII or outside
KStem's length range. Source spelling, offsets, and positions are preserved.

Prefix, wildcard, regex, and fuzzy query terms receive the field's case and
accent folding without possessive removal or stemming. Neither
`english_possessive` nor `kstem` is available in STRING normalizers.

For Unicode text without English stemming, use `_un`, or configure
`unicode_word` with `["nfkc_cf", "fold"]` to retain accent folding as well.

### Named analyzers

An analyzer can be a registered name instead of a definition. A bare string is
shorthand for the object form:

```json
{"fields": {"body": {"type": "text", "analyzer": "english"}}}
{"fields": {"body": {"type": "text", "analyzer": {"name": "english"}}}}
```

A named analyzer takes no tokenizer or filters alongside the name.
`char_filters` next to the name replace the analyzer's own character filters,
just as setting only `char_filters` does under an inherited analyzer. Built in:

| Name | Expands to |
|---|---|
| `standard` | `unicode_word` + `["nfkc_cf"]` |
| `english` | `unicode_word` + `["nfkc_cf", "fold", "kstem"]`, the same chain as `_t`, with kstem's default `possessive=true` |
| `whitespace` | `whitespace` tokenizer with no filters |
| `keyword` | `keyword` tokenizer with no filters |

Plugins can register more (a language bundle, for example). The schema stores
the name, and expands it through the registry each time the collection loads,
so a changed registration applies at the next load, to queries and new
documents alike. Reindex after such a change so existing segments match. The
[resolved view](#resolved-view) reports the current expansion in `analyzer` and
the name in `analyzer_preset`. A schema naming an analyzer or component that this build
does not have is rejected on write; a collection already holding such a schema
fails to load with that message while the node keeps serving its other
collections.

## Postings detail and norms

`index_options` chooses what a `text` field records for each term:

| Value | Records | Phrase queries | Term scoring |
|---|---|---|---|
| `positions` (default) | documents, term frequencies, positions | yes | BM25 |
| `freqs` | documents, term frequencies | verified when `stored_phrases` is on | BM25 |
| `docs` | documents only | verified when `stored_phrases` is on | every match counts one occurrence, with no norms |

`norms: false` drops the per-document length norm. BM25 then scores every
document as if it had the average field length, so a short and a long value
with the same term frequency score alike. `norms: true` is unsupported at
the `docs` level.

Term, match, prefix, wildcard, regex, fuzzy, and exists queries work at every
level. Positions are usually the largest part of a text field's postings, so
dropping them saves the most space and indexing time.

A phrase uses indexed positions wherever the segment has them. A segment
without positions can match only when `stored_phrases: true` is set. The
option requires the logical field to have a stored source (`stored` is on by
default for `text`) and takes effect at query time, with no reindex. Segments
without usable stored values for the field contribute no verified matches.

If the current definition has no positions and `stored_phrases` is off, a
phrase with two or more analyzed slots returns a capability error. A phrase
that analyzes to zero slots matches nothing, and one slot becomes a term
query. These rules apply to `phrase` queries and phrases in `expr`. In
`simple_query` a phrase does not fail: on such a field it finds the documents
with all of its words.

Documents containing every phrase term are candidates for stored verification.
The verifier uses the field's current analyzer and applies the same slop
and multi-valued position rules as the indexed matcher. Verified hits score as
the conjunction of their distinct terms. Indexed hits use phrase frequency,
so scores can differ across segments. Verification reads and re-analyzes
candidates, so selective filters can reduce its cost.

### Value ends

Set `"endpos": true` on a text field with indexed positions to search from the
[start or end of a value](query-language.md#phrases-at-value-boundaries). Each text
variant can record the ends of its own analysis. New collections enable this
for `_name` and `_names`; set it explicitly for a field based on `_t`.
Set `"endpos": false` to turn it off. Omitting it keeps the inherited setting.

The read-only integer field `title__endpos_` exposes the ends recorded for
`title`. For a single value it gives the number of analyzed positions,
including holes left by removed words. Retrieve it with
`"fields":["id","title__endpos_"]`, or filter with `title__endpos_:[0 TO 3]`
for titles with at most three positions. The end for variant `title__en` is
`title__en__endpos_`.

For several values, the ends are absolute positions. For `["a b","c d"]` the
ends are `[2,104]`. Subtract the preceding end and 100 to get each later
value's width. A range on the integer view matches any of its ends.

After enabling the switch on a populated field, rewrite every live document
that supplies it, or delete the documents you no longer need. Queries using
marks or the end field (including `"fields":["title__*"]`) fail with `value_ends_incomplete`, naming the segment
and asking you to reindex, until every live value is covered. If old segments
lack indexed positions, build a new collection with positions and reindex
into it.

### Common word pairs

Set `"common_grams": 1500` on a text field with indexed positions to speed up
exact phrases made of everyday words, such as `"of the"`, and the finished
words in an open quote while someone is typing. `1500` targets words that
occur roughly once per 1,500 indexed words in the segment. A larger number
covers more words. The setting must be a positive integer, inherits from the
parent when omitted, and defaults to off.

On articles, `1500` added about 6% to index size and 10 to 15% to indexing
CPU. At `3000` those costs were about 10% and 17 to 22%. On millions of titles,
`1500` added about 0.5% to the index and `3000` about 1%, with no measurable
change in load time.

New segments get pairs at flush. Existing segments pick them up as ordinary
merges rewrite them with the option enabled. Searches use regular word
positions where pairs are unavailable. Matches, exact counts, and phrase and
open quote scores stay the same. A count requested as an estimate may become
exact. Adding three or more clause scores can round differently in the last
bit, which can affect hits right at a `min_score` cutoff.

Inspect the stored pairs by naming `title__cgram_` explicitly, or
`title__en__cgram_` for `title__en`. Each pair is one term, such as `of the`,
and the field uses keyword analysis. Its contents can change when segments
merge. Use a phrase on `title` to find all occurrences. The pair field shares
its parent's document presence in segments that have a pair record.

Check `_stats?field_bytes=true` for the pair field's storage and coverage. See
[Per-field storage](operations.md#per-field-storage) for the counters. Set
`"profile": true` on a search to see the selected word and pair slots under
`common_grams` for each segment. An `absent` note gives the pair that proved
there were no phrase matches. Use the search flag `no_common_grams` to
compare timings on the same index.

### BM25 parameters

A larger `k1` lets repeated terms keep adding score; `0` scores presence only.
`b` scales how strongly a value's length counts against it: `0` ignores length,
`1` normalizes fully by length relative to the field average. `b` has no effect
where there are no length norms (`norms: false` or `index_options: "docs"`).

```json
{"fields": {"body": {"type": "text", "k1": 0.9, "b": 0.4}}}
```

Both are inherited like other properties and are read at query time, so a
change applies to existing segments without reindexing.

### Offsets for highlighting

A stored `text` field indexed with positions also keeps the byte offset of
about every 128th position when a document has at least 16 KiB of text in it.
Highlighting then analyzes only the parts of the text it returns. The offsets
take about 0.2% of the size of the text.

`offsets: false` leaves them out. [Highlighting](searching.md#highlighting-matches)
returns the same fragments and analyzes the whole text to find them. Each variant
has its own offsets, so they can be kept only for the variant that is searched.
A change applies to newly indexed documents, and merges keep what each document has.

### Choosing a level

- **Text that never gets phrase or proximity queries:** set
  `index_options: "freqs"`. It drops positions, usually the largest part of a
  text field's index, and keeps BM25 scoring unchanged: term frequencies and
  length norms stay, so term and match scores are identical to `positions`.
- **Text that is matched but not ranked** (log messages, labels, tags kept as
  text): use the match-only recipe, which also drops term frequencies and
  norms.

```json
{"fields": {
  "description": {"type": "text", "index_options": "freqs"},
  "message": {"type": "text", "index_options": "docs", "norms": false}
}}
```

Measured on 2000 synthetic documents with one unstored text field, merged to
one segment (whole-segment bytes, `IndexOptionsTest.lowerIndexOptionsAreSmaller`):

| Corpus | `positions` | `freqs` | `docs`, `norms: false` |
|---|---|---|---|
| short log lines (about 10 tokens) | 87,432 | 73,114 (-16%) | 50,798 (-42%) |
| 30-word lines from a 20-word vocabulary | 66,564 | 33,701 (-49%) | 24,847 (-63%) |

Positions cost more the longer the field and the more often a term repeats
within a document. Both corpora are synthetic, so check the effect on your own
data.

See [Changes to a live collection](#changes-to-a-live-collection) for what
happens to existing segments when these settings change.

## Field variants

A document supplies one value per logical field, and the schema can index that
value several ways. The primary keeps the field's name; each variant indexes
the same submitted value under `<field>__<label>`.

See [Documents and values](documents.md#field-variants) for the worked example:
searching author names by word and faceting on their whole values with the
built-in `_name` template. Its [schema definition](#templates-and-inheritance)
is shown below, followed by the rules for inheritance and customization.

### Variant names and constraints

Labels are ASCII: a letter first, then letters, digits, or single underscores.
Labels ending in `_` are reserved for generated fields. A generated name is
the name of the text it comes from plus `__endpos_` or `__cgram_`: `title__endpos_`
for `title`, and `title__en__endpos_` for its variant `title__en`.
`self` is reserved case-insensitively, and labels differing only by case
collide. Label lookup otherwise uses the authored case. `__` is reserved in
authored field names, template names, labels, and final document keys after
field mapping. It is only used in requests to select a representation.
`author_name__self` selects the primary; it does not create another physical
field.

Physical names are limited to 127 bytes. With variants, a template's maximum
instance name length is `127 - 2 - longest label length`, counting generated
labels too. The `__self` selector does not consume that budget.

`multi`, `stored`, `stored_copy`, and `stored_resource` belong to the logical field. A variant
may not set them or declare nested `variants` or `defaults`. There is one stored
source on the primary when storage is enabled. Neither `id` nor `_version_`
may have variants, including inherited ones, and a variant cannot have type `id`.

The primary and every variant must use types from the same group:

| Group | Allowed types |
|---|---|
| Scalar | `text`, `string`, `int`, `float`, `double`, `decimal`, `boolean`, `ip`, `date`, `local_date`. |
| Vector | `vector`; every branch must resolve to the same positive `dims`. |
| Geo | `geo_point`. |
| Range | `long_range`, `double_range`, `date_range`. |

### Default bindings for variants

For a field with variants, default bindings choose which representation to
use when a request names the field without a variant selector, such as
`author_name`. Fields without variants use the field itself; there is nothing
to configure.

With variants, `defaults.search` selects the representation for text search,
and `defaults.value` selects it for operations such as sorting and faceting.
Explicit bindings, including inherited ones, take precedence. An omitted
binding is inferred from the resolved field types:

| Primary type | Search binding | Value binding |
|---|---|---|
| `text` | `self` | Its sole `string` variant, or `self` if none exists. |
| `string` | Its sole `text` variant, or `self` if none exists. | `self` |
| Other types | `self` | `self` |

A text field with one string variant therefore searches words but sorts and
facets on whole values without a `defaults` block. A string field with one
text variant searches words through that variant and uses the primary for
whole-value operations.

If a text primary has multiple string variants, set `defaults.value`; if a
string primary has multiple text variants, set `defaults.search`. Otherwise,
the schema is rejected as ambiguous. Use `"self"` to keep an operation class
on the primary, or a variant label to select a particular representation.
The `_name` template explicitly sets `defaults.value` to `s`, preserving that
choice even if another string variant is added.

Inference uses types after inheritance. Each operation still checks the
chosen representation's index and column capabilities; it does not look for
an alternative if those checks fail.

| Operation | Bare field name uses |
|---|---|
| Match, phrase, simple query, expression terms and phrases, prefix, fuzzy, wildcard, regex | `defaults.search`, including a match inside a filter. |
| `any_of` / `:=`, ranges, field and range facets, column expressions, metrics | `defaults.value`, then the operation's normal type and capability checks. |
| Sort expressions | `defaults.sort` when set, else `defaults.value`. |
| Exists (`f:*`), kNN, geo | The primary physical field. |
| Retrieval | The primary's source store, else its own typed column; never the value default. |

An explicit selector bypasses both bindings: `author_name__s` selects that
variant and `author_name__self` selects the primary. Exists on a bare name
tests primary presence; an explicit selector tests that representation, which
can differ for documents indexed before it was added.

A binding names `self` or a label in the field's effective variant map. A
field type from a plugin (`"type": "<plugin type>"` or `plugin_type`) adds
its outputs to that map as variants; outputs the type keeps private cannot be
named or bound, and some it exposes are reachable by exact name only. See
[Plugins: field types](../dev/plugins.md#field-types). See
[Searching](searching.md#field-bindings) for query and projection examples,
and use [`?explain=resolved`](http-api.md#explain-modes) to see which physical
field a request used.

### Templates and inheritance

Templates can carry variants and defaults. The default schema includes
`_name` and its multi-valued form `_names`:

```json
{
  "templates": {
    "_name": {
      "type": "text",
      "analyzer": {"tokenizer": "unicode_word", "filters": ["nfkc_cf", "fold"]},
      "endpos": true,
      "variants": {"s": {"parent": "_s"}},
      "defaults": {"value": "s"}
    },
    "_names": {"parent": "_name", "multi": true}
  }
}
```

`author_name` uses `_name`; `author_name__s` selects its original whole-name
string variant. The root is resolved before the label, so the tail `_s` never
picks the default string template independently.

`_name` uses word search with case and accent folding, without English
stemming or possessive removal. Its string variant preserves the supplied
spelling for facets and sorting, so normalize names before indexing if you
need to.
A bare `type: text` would use the whitespace analyzer.

`variants` and `defaults` each inherit atomically: absent inherits, present
replaces the whole object, and `{}` clears it. There is no per-label merge.
For example, add fields to the
[`authors` collection](documents.md#field-variants) using the default `_name`
template:

```http
POST /collections/authors/_schema

{
  "fields": {
    "inherited": {
      "parent": "_name"
    },
    "replaced": {
      "parent": "_name",
      "variants": {
        "raw": "string"
      },
      "defaults": {}
    },
    "cleared": {
      "parent": "_name",
      "variants": {},
      "defaults": {}
    }
  }
}
```

`inherited` keeps `s` and the value binding. `replaced` has only `raw`; clearing
the inherited defaults lets its value binding infer `raw`.
`cleared` clears both the variants and their inherited defaults, leaving only
the primary. Within a present `defaults`, an omitted binding follows the
inference rules above. An empty `defaults: {}` restores inference; use an
explicit `"self"` binding to pin the primary.

A variant's own `parent` borrows physical settings only: type, index, column,
analyzer, normalizer, `long_terms`, and vector settings. It does not inherit
that parent's shape, storage, variants, or defaults. Parents name authored
fields or templates, never derived selectors.

A new suffix can inherit `_t`'s word analysis and add a whole-value variant.
Templates can be supplied when the collection is created:

```http
POST /collections/_create

{
  "name": "templates",
  "schema": {
    "templates": {
      "_title": {
        "parent": "_t",
        "variants": {
          "s": "string"
        }
      }
    }
  }
}
```

A field named `book_title` now indexes both `book_title` and `book_title__s`.
The `_title` template inherits `_t`'s case folding, accent folding, and English
stemming; its string variant keeps the whole value for sorting, faceting,
and exact lookup through the inferred value binding. See
[field retrieval](searching.md#field-retrieval-and-result-shape)
for retrieving a particular variant.

## STRING normalization and length

`normalizer` takes filters only: `lowercase`, `nfkc_cf`, and `fold`, using the
same component syntax as analyzer filters. Each input element stays one whole
value. Normalization applies at ingest and to query literals, facet `selected`
values, and range bounds, so a literal accepted at ingest finds its document
later. Absent `normalizer` inherits; `[]` clears it.

### Long terms

IDs, indexed STRING values after normalization, and analyzed TEXT tokens share
a 255-byte term space. Terms of 255 bytes or less stay unchanged. The
`long_terms` policy says what happens to longer ones; the default, `hash128`,
keeps long values distinct with no limit on value length:

| Policy | Over-limit term becomes |
|---|---|
| `hash128` (default) | The first 230 bytes, backed off to a UTF-8 boundary, followed immediately by 25 base36 characters hashing the whole term. |
| `truncate` | The first 255 bytes, backed off to a UTF-8 boundary. Values sharing that prefix merge, including IDs for overwrite and delete. |
| `reject` | Reject documents and requests containing over-limit terms. |

The `hash128` suffix is unseeded XXH3_128 of the whole term, taken as one
128-bit number from its canonical 16 bytes (high 64 bits then low 64 bits,
both big-endian) and written in `0-9` and `a-z`, most significant digit first,
zero padded to 25 digits.  A
300-byte value in a `_s` field therefore facets as its first 230 bytes plus a
25-character tail such as `...131pru8lxm5t1cohchv0tgjtg`.

What the policy means at query time:

- Exact queries (`any_of`, `:=`), range bounds, facet `selected` values,
  overwrite, and delete apply the same transform as ingest, so full values
  round-trip. TEXT exact membership applies it to the single analyzed term;
  match and phrase apply it per analyzed token.
- Different long values keep distinct IDs, exact matches, and facet buckets
  except for hash collisions.
- A prefix query longer than the kept prefix falls back to that prefix and
  returns a superset. Wildcard and regex queries do the same when their common
  leading literal prefix exceeds the limit; other patterns operate on the
  stored term bytes, hash suffix included, so they can miss a long value or
  match its hash characters. Fuzzy distance also compares transformed bytes,
  so similarity between discarded tails is not measured. When a wildcard,
  regex, or fuzzy query can reach a term of 252 bytes or more and a segment
  holds one for that field, the response carries a `fitted_terms` warning.
- The stored source, when enabled, keeps the full bytes before normalization
  or hashing and is used to return the exact value if its column representation
  was truncated.
- Column-only strings (`index: "none"`) have no term-space limit,
  but cannot serve field facets or exact queries.

Absent `long_terms` inherits through the parent chain, otherwise defaults to
`hash128`; an explicit policy overrides inheritance. Variants may set the policy
or borrow it through their own `parent`; they do not inherit it from their
logical primary. The policy applies only to ID, TEXT, and indexed STRING
representations.

## Index sort

`index_sort` keeps the documents of a segment sorted by up to four keys,
first key most significant. Each key names a column field, either concrete or
a template instance, with an optional `order` and `missing`:

```json
{"index_sort": {"keys": [
  {"field": "tenant_s"},
  {"field": "timestamp_dt", "order": "desc"}
]}}
```

| Key setting | Values | Default |
|---|---|---|
| `field` | an `int`, `date`, `float`, `double`, `decimal` or `boolean` column, or an indexed `string` column (ordered by term), for `asc` and `desc`; a `geo_point` column for `hilbert` | required |
| `order` | `asc`, `desc`, `hilbert` | `asc` |
| `missing` | `last`, `first`: where documents without a value go | `last` |

- `hilbert` orders a `geo_point` field along a Hilbert curve, so documents
  that are close on the map are close in the segment. It is only allowed on
  the last key. See [geo search](geo-search.md#index-sort).
- A multi-valued field sorts a document by its minimum value ascending, its
  maximum descending, and its minimum Hilbert key under `hilbert`.
- Each merge keeps equal-key documents in its inputs' concatenation order:
  increasing source segment ID, then document ID within that source. A later
  merge uses the IDs of its own input segments.
- The keys must belong to the root row space. A concrete nested field
  declaration precludes index sorting. A nested template can coexist with
  the setting. A merge keeps the existing family order while child rows
  survive.

### When segments are sorted

- A merge orders the attainable leading keys. Postings, columns, stored
  fields, norms and points all follow the new document ids. The merge can concatenate
  ordered runs with disjoint key ranges. Overlapping sorted runs interleave.
- A flushed segment keeps arrival order. It is recorded as sorted when that
  order satisfies a leading prefix of the keys. Checking reads the finished
  key columns.
- Ordinary merges take priority. After five seconds without a flush, an idle
  writer sorts eligible segments one at a time, largest first. Opening the
  collection, changing its sort keys or deleting the last obstructing value
  can start this work without another write. The writer publishes the new
  layout by replacing committed source generations in the durable manifest.
  Uncommitted additions and deletes become visible with a data commit.
  If the replacement contains a newer delete, it waits for that commit.
  Continuous ingest can keep a flushed segment in arrival order until an
  ordinary merge takes it. There is no maximum time to convergence.
- A force merge to one segment sorts a singleton up to its attainable
  prefix. A force that cannot afford an eligible rewrite returns
  `RESOURCE_EXHAUSTED` once. Its error identifies the resource and reports
  whether the initiating data commit succeeded. The source segments remain
  available. A feasible automatic merge waits for capacity. A minimum over
  the configured cap parks the attempt until its inputs, order or relevant
  limit change. A RAM-only collection needs enough resident workspace for
  the selected strategy. Filesystem collections can spill sorted runs to
  node-private temporary storage. A full temporary device gets one slow
  automatic recheck. A truncated private run gets one automatic attempt
  with fresh scratch. An explicit force retries immediately.
- A budget diagnostic reports the serial minimum and configured limit when
  the plan exceeds that limit. Codes include `index_sort_order_budget` for
  placement, `merge_posting_workspace_limit` for a field lane or resident
  posting workspace and `merge_vector_overlay_budget` for an active vector
  overlay. The sources keep their overlays on refusal. `merge_run_fan_in`
  reports the consumer and run counts. `merge_scratch_full` identifies a
  full temporary device.
- Each segment records the longest verified prefix it achieved. A historical
  populated field without a readable key cuts that prefix. Compaction can
  sort more keys once the last obstructing value or child family is deleted.
  `GET /collections/{name}/_stats`
  shows it per segment as `index_sort` (for example `tenant_s,timestamp_dt:desc`),
  empty when the reader has no verified prefix.

### What it buys

Results do not change, except for the order of hits with equal sort keys.
On a sorted segment:

- Documents with close keys sit together, so range filters and sorts on the
  keys read fewer blocks.
- Column zones, postings and points leaves are tighter, so other filters and
  sorts on the keys prune more and the index is smaller.

### What it costs

- For each term, postings from ordered sources stream in destination document
  order. A source whose documents change relative order needs a temporary sort
  of that term's postings. On filesystem collections, large terms can spill
  document records and position data to node-private temporary files.
- Columns replay in the new document order. Stored fields can copy compatible
  compressed chunks from a source that occupies one contiguous run. An
  interleaved ordered source reads its chunks forward. An inverted source
  stages stored documents in destination-sorted runs.
- Interleaving sources splits their request-version runs, so a sorted
  segment's `_version_` bookkeeping takes more space: when the sort scatters
  arrival order, about log2(indexing requests) bits per document.
- Placement memory depends on how the sources overlap. For example, reordering
  one inverted source takes two 4-byte document mappings per survivor, plus
  the workspace for sorting keys and writing fields. Key runs can spill to
  node-private temporary storage on filesystem collections.
- Flush preserves arrival order. Certifying a prefix reads the finished
  columns and can add flush I/O.
- Size the node indexing budget for the largest simultaneous phase. During
  field emission this includes retained row placement and live bitmaps, the
  largest complete field lane, and its output buffers. Compare this sum with
  placement, overlay construction and the final delete diff. The largest is
  the serial minimum. Concurrent writers and extra lanes need additional RAM.
  An ordinal column built by transposing postings (including dense IDs)
  needs four bytes per output row for that field's collector alone, or
  400,000,000 bytes at 100M rows, even for plain compaction.
- The first key decides what sits together. Sorting by a tenant and then by
  time makes one tenant's documents a single run, but the segment as a whole
  is no longer in time order, so a time range that is not combined with the
  tenant prunes less than it would on documents left in arrival order.

### Changing it

- A `mode=set` request without `index_sort` keeps the current setting;
  `{"index_sort": {}}` clears it, and `mode=replace_all` without it clears it
  (the response then carries an `index_sort_cleared` warning).
- A change applies to future merges and sort passes. Existing segments keep
  the order they record until they are rewritten.
- Changing a key field to a type that cannot be a key is rejected while it
  is part of the index sort.

## Document IDs

`id_mode` is a top-level schema setting: what a document without an `id`
(absent, `null`, or `""`) does. A `set` that does not name it keeps the current
value; `replace_all` without it resets it to the default.

| `id_mode` | A document without an ID |
|---|---|
| `allow_missing` (default) | Is indexed without one: searchable, but not fetchable, replaceable or deletable by ID. |
| `generate` | Gets a unique 13-character ID from the engine, returned by `return_ids`. |
| `require` | Is rejected with a `missing_id` document error. |

```json
{"id_mode":"generate"}
```

Changing the mode affects only later writes. See
[IDs, overwrites, and deletes](indexing.md#ids-overwrites-and-deletes).

## The operations

| Request | Meaning |
|---|---|
| `GET /collections/{c}/_schema` | the authored schema (valid write body) |
| `GET /collections/{c}/_schema?view=resolved` | effective representations, bindings, and schema coverage (HTTP only) |
| `POST /collections/{c}/_schema` | `mode=set` (default): set the named definitions, keep the rest |
| `POST /collections/{c}/_schema?mode=replace_all` | replace the whole schema |
| `POST /collections/_create` | create a collection, optionally with a `schema` installed before it becomes visible |

The same operations are available over gRPC as `luxir.Admin/GetSchema`,
`SetSchema`, and `CreateCollection`; see the [gRPC API](grpc.md).

With auto-create enabled (the default), a schema write to a missing collection
validates the schema before creating the collection. A validation error leaves
the name free. On success the first commit already contains the requested
schema. `set` keeps the built-in templates and `replace_all` omits them unless
you supply them. Both honor `--indexing.source-default` when you omit `_source_`.

### Resolved view

The default `GET`, also available as `?view=authored`, stays sparse: explicit
parents, variants, and defaults are returned without inheritance expansion.
The resolved view expands everything, per physical representation. After
adding the fields in [Templates and inheritance](#templates-and-inheritance),
inspect the `authors` collection:

```http
GET /collections/authors/_schema?view=resolved
```

```json
{
  "generation": 1,
  "fields": {
    "inherited": {
      "bindings": {
        "search": "inherited",
        "value": "inherited__s"
      },
      "representations": {
        "s": {
          "analyzer": null,
          "column": true,
          "coverage_complete": false,
          "index": "match",
          "introduced_generation": 1,
          "k1": 1.2,
          "long_terms": "hash128",
          "multi": false,
          "name": "inherited__s",
          "normalizer": [],
          "oldest_generation": 0,
          "stored": false,
          "type": "string"
        },
        "self": {
          "analysis_coverage": {
            "other": {"segments": 0, "documents": 0},
            "same": {"segments": 1, "documents": 2},
            "status": "same",
            "unknown": {"segments": 0, "documents": 0}
          },
          "analyzer": {
            "filters": ["nfkc_cf", "fold"],
            "tokenizer": "unicode_word"
          },
          "b": 0.75,
          "column": false,
          "coverage_complete": false,
          "index": "match",
          "index_options": "positions",
          "introduced_generation": 1,
          "k1": 1.2,
          "long_terms": "hash128",
          "multi": false,
          "name": "inherited",
          "normalizer": null,
          "norms": true,
          "oldest_generation": 0,
          "stored": true,
          "stored_resource": "_stored_",
          "type": "text"
        }
      }
    }
  }
}
```

(Abbreviated to the `inherited` field; the real response lists every declared
field.) The resolved view is diagnostic, not a schema write body. It contains:

| Property | Meaning |
|---|---|
| `generation` | Current schema generation; the initial persisted schema is generation `1`. |
| `fields` | Declared concrete fields and their variants; suffix-template instances are not listed. |
| `fields.<f>.bindings` | `search` and `value`, each naming the effective physical field. |
| `fields.<f>.representations` | Definitions keyed by `self` or variant label. |
| Representation settings | `name`, `type`, `multi`, `index`, `column`, `stored`, `analyzer` (always the expanded definition; `analyzer_preset` adds the registered name when one was used), `normalizer`, effective `long_terms` for term-backed representations, `k1` for `text`, `string`, and `id`, `b` for `text`, plus `stored_resource` and vector settings when applicable. These describe the structures available to operations. |
| `ann` (vector representations) | Effective ANN settings in the authored vocabulary, including defaults and inherited values. Contains `codec`, `nlist`, and only the selected codec's `pq` or `rabitq` object. Zero `nlist`, `pq.m` and `rabitq.bits` retain their automatic policies. ANN-only changes preserve introduction and coverage generations. |
| `introduced_generation` | Start of this representation's current continuous availability. Redefining a representation or removing and re-adding its label starts a new introduction. |
| `oldest_generation` | Minimum schema generation across all committed live segments, even those lacking this field; `null` for an empty index. |
| `coverage_complete` | True for an empty index or when that minimum reaches the introduction generation. |
| `analysis_coverage` (indexed TEXT) | Compares each segment's analysis fingerprint with the current representation. Each of `same`, `other`, and `unknown` gives a count of contributing `segments` and live `documents` with the field. `status` is the nonempty bucket's name, `mixed` when more than one bucket is populated, or `empty` when none is populated. |

Coverage is derived from segment schema generations, not from counting
documents that contain the field. Merges keep the minimum input generation and cannot establish
backfill. Deleting some documents from an old segment does not refine its
generation.

Analysis coverage includes the effective analyzer, component versions, and
`long_terms`. It ignores segments with no live documents for this indexed
representation. A different fingerprint goes in `other`. A merge of different
fingerprints or an analyzer component without a version goes in `unknown`.
The documents counted for a merged unknown segment share that classification
because the segment has one fingerprint for the entire field. Reindexing
re-establishes analysis coverage. For nested fields, the document counts are
live rows in the field's nested space.

### Changes to a live collection

Schema changes apply to new requests and do not rewrite existing documents.

Adding a field or variant leaves older documents without its values. Adding
a variant can also change an inferred binding immediately. For a staged
rollout, explicitly pin the affected binding to its current representation
(for example, `"defaults": {"value": "self"}`) when adding the variant.
Reindex from your source data, then select the new variant explicitly or set
`defaults: {}` to restore inference for both bindings. To keep one binding
pinned, retain it in the `defaults` object and omit only the other. Older
documents without a new `author__s` variant will not match its exact queries
or appear in its facet buckets.

Changing `index_options` or `norms` applies to newly indexed documents.
Each segment retains the postings and norms it was written with. Segments
without norms score without length normalization. Segments written at `docs`
count each match as one occurrence in the field's length statistics, which
lowers the average length used by segments with norms.

A merge keeps positions or norms only when the current definition and
every indexed input segment have them. During an upgrade to `positions`,
a merge that includes a positionless input drops the positions from newer
documents too. An in-place reindex can therefore need repeating until all
segments have positions. With `stored_phrases: true` and stored source
values, phrases keep matching throughout an upgrade or downgrade.

Changing `index` between `none`, `match` and `range` on a field stored as a
numeric or geographic column (numbers, dates, booleans, `geo_point` and the
range types) needs no reindex. Each segment keeps the index it was written
with, and queries read whichever is there or scan the column, so results do not
change. A merge builds the index the current definition asks for from the
column, or drops it. A segment that does not merge keeps its old index.
Building a missing index sorts its live values in memory: about 16 bytes each
for numbers, somewhat more for geographic and range types. When that does not
fit the merge's memory limits (see
[`indexing.max-merge-working-set-mb`](operations.md)), the merge runs without
the new index and logs it. It then keeps `match` postings only if every source
has them, and keeps a `range` index if any source has one, which still means
building the missing part. A later merge that can afford the new index builds
it.

Changing a `string` field between indexed and column-only (`index: "none"`)
storage leaves existing segments in their original layout. Background
merges combine compatible segments of either layout. Segments with no live
values for the field can join either group.

Sorting reads each segment in its own layout, so documents in both layouts
sort by their values. An indexed segment sorts by the term, which
[`long_terms`](#long-terms) fits to 255 bytes, and a column-only segment by
the whole value. Values up to 255 bytes therefore order exactly across the two
layouts; longer values order by the bytes each layout keeps.

A force merge refuses selected sources with live values that disagree on a
field's persisted type or type parameters. This check takes precedence over
`mixed_string_storage`, which is the error for selected live values in both
string layouts. The data commit still succeeds.

Schema edits can leave segments with different persisted types or analysis.
Some vector encoding changes are checked against existing segment data. Date
unit changes are checked against the previous schema. Removing a field and
then declaring it again bypasses the date unit check and leaves old indexed
values in place. To change a field's type or analysis, use a new field or
variant label and reindex.

## Limits

- Schema edits do not rewrite existing documents; see
  [Changes to a live collection](#changes-to-a-live-collection).
- Analyzed text has no value column; use a string variant to sort text values
  or facet on whole values.
- `english_possessive` and `kstem` are analyzer filters only; STRING
  normalizers accept `lowercase`, `nfkc_cf`, and `fold`.

## Nested paths and qualified field names

Declare nested paths and their fields by flat qualified names, for example
`"items": "nested"` and `"items.color": "string"` in `fields`.
Each intermediate component must be a nested path. Global suffix templates
also work under paths: `lines_nested.color_s` needs no explicit declaration
in the default schema. A nested path cannot declare scalar value settings,
variants, indexing, columns or storage. Objects may contain nested paths
recursively, up to 32 levels.

A nested path's one setting is `reverse_map` (default `true`), described in
[Declaring nested paths](nested.md#declaring-nested-paths). It can be changed
on a live collection without reindexing.

Dots separate path components. Each component starts with an ASCII letter
and contains letters, digits or underscores. A physical name, including
a generated `__variant` suffix, must fit in 127 bytes.

Vector ANN overlays can be built on child fields using their qualified
physical names, for example `vec.lines_nested.embedding_v`.

Request field names are relative to their view: in the `items` view, `color`
resolves to `items.color`. See [Nested documents](nested.md) for indexing,
queries, operations on child rows, and limits.
