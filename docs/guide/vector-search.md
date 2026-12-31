# Vector Search

A kNN query is a query like any other. It goes wherever a text query goes:
at the root of a request, under a boolean clause, inside a facet bucket, or
as one source of a hybrid ranking. It takes the same filters, and they apply
*inside* the vector search rather than as a pass over an unfiltered top-k.
Vectors are stored in the index beside the documents, so there is no
separate vector store to run or keep in sync.

## Search by vector

```http
POST /collections/books/_search

{
  "query": {
    "knn": {
      "field":"embedding_v",
      "query":[0.75,0.15,0.10],
      "k":20
    }
  },
  "limit":10,
  "get_scores":true,
  "fields":["id","title_t"]
}
```

```json
{
  "docs": [
    {
      "id": "b1",
      "title_t": "Dune",
      "_score_": 0.99735457
    },
    {
      "id": "b2",
      "title_t": "Dune Messiah",
      "_score_": 0.9652815
    },
    {
      "id": "b3",
      "title_t": "The Making of the Atomic Bomb",
      "_score_": 0.30873275
    }
  ]
}
```

`k` is how many nearest documents the query node produces; `limit` is how
many the request returns. The score is the similarity under the field's
metric. Until you build an approximate index, every search scans the
stored vector column, so a collection is searchable as soon as its
vectors are indexed and the results are exact over the stored vectors
(see [Column encoding](#column-encoding)). [Approximate search](#approximate-search)
is a commit-time option for large collections; the query does not change.

A list's [diversify cap](searching.md#diversifying-a-document-list) applies
after the kNN window is selected. It does not enlarge `k` or refill the window:
several neighbors with the same key can therefore leave fewer returned rows.
A fusion source can use the same cap before its documents enter fusion.

The `books` collection behind every response on this page is defined in
[Define a vector field](#define-a-vector-field) and loaded in
[Index vectors](#index-vectors) below.

## Nearest groups

Use `knn.unit: "groups"` with [collapse](searching.md#collapsing-results)
to retrieve the nearest products, documents or other entities when each has
several vector-bearing rows:

```json
{
  "query": {
    "knn": {
      "field": "embedding_v",
      "query": [0.75, 0.15, 0.10],
      "k": 20,
      "unit": "groups"
    }
  },
  "collapse": "product_id_s",
  "limit": 10,
  "get_scores": true
}
```

Here `k` selects up to 20 groups and the list returns the first 10. Repeated
near neighbors from one product do not consume other products' places. A
group's similarity is its best eligible member's similarity; equal scores
follow that member's document order. Filters and deletes apply before group
selection. The collapse key can be a tuple, and its `missing` policy also
applies inside vector search.

The query's match set contains one scored witness per selected group. Facets,
metrics and child operations see those witnesses, rather than every member
of their groups. Multi-valued vectors first use the document's maximum
similarity, then documents compete within their groups.

The unit belongs to the kNN node. Boolean and rescore wrappers preserve it.
`offset` and `limit` never enlarge `k`; a page beyond that candidate window
is empty. With the default `unit: "docs"`, `k` still selects documents before
list collapse, so repeated keys can leave fewer than `k` groups. `groups`
without an enclosing collapse is a request error.

In a nested child view, `collapse: {"owner": "/"}` makes each chunk's
document its group, so `k` counts documents while the list returns their best
chunks; see [chunks capped per document](nested.md#chunks-capped-per-document).

`exact: true` finds the exact nearest groups and their best members. ANN
uses group-aware admission while scanning and refining candidates, but
both group recall and the choice of representative can be approximate.
Explicit `refine_candidates` counts candidate documents in both units and
selects the bounded policy. That policy limits members per group while keeping
several when the budget permits, allowing rescore to recover the best member.
Default RaBitQ instead retains competitive value intervals and prunes within
each group, without a member-count cap. Exact segment results bypass the
approximate quota and compete after rescoring.

When too few groups are found, search widens IVF effort, within the bounded
policy's candidate limits. If it still
returns fewer than `k` groups, the final response includes a warning with
code `knn_group_underfill`. Its message reports the requested and returned
counts and `candidates_exhausted`: `true` means no more eligible candidates
remain; `false` means a cap or search-effort limit stopped the search.
Finding `k` groups does not certify ANN recall.

## Define a vector field

The `_v` suffix stores a vector, but a searchable field needs a similarity
metric, so define it:

```http
POST /collections/books/_schema

{
  "fields": {
    "embedding_v": {
      "type": "vector",
      "dims": 3,
      "metric": "cosine"
    },
    "passages_vs": {
      "type": "vector",
      "dims": 3,
      "metric": "cosine",
      "multi": true
    }
  }
}
```

Metrics are `l2`, `ip` (inner product), `cosine`, and `hamming` for
[binary vectors](#binary-vectors). Set a positive `dims`
to fix the dimension for indexed and query vectors across the collection.
When omitted, the first vector in each segment establishes the dimension.

A multi-valued vector field (`multi: true`, or the `_vs` suffix) holds many
vectors per document, such as one per passage or chunk. Search collapses them
to one hit per document, scored by that document's best vector.

An optional `ann` object chooses how [approximate indexes](#index-settings)
for the field are built; the defaults suit most embedding models.

### Column encoding

The vector column is the largest part of a vector field on disk and in the
page cache, and every exact search and every approximate-search rescore reads
it. `encoding` chooses how each vector is stored:

| `encoding` | Bytes per vector | Stored value |
|---|---|---|
| `f32` (default) | `4 * dims` | the float32 values |
| `f16` | `2 * dims` | IEEE half precision per element: 11 significant bits, magnitudes up to 65504 |
| `bf16` | `2 * dims` | bfloat16 per element: 8 significant bits, the float32 range |
| `sq8` | `8 + dims` | per-vector scalar quantization: a float offset and scale, plus one byte per dimension |
| `bit` | `dims / 8` | one bit per dimension, set when the element is positive; for `metric: hamming` only (see [Binary vectors](#binary-vectors)) |

At 768 dimensions that is 3072, 1536, 1536, 776, and 96 bytes per vector.

```json
{
  "fields": {
    "embedding_v": {
      "type": "vector",
      "dims": 768,
      "metric": "cosine",
      "encoding": "sq8"
    }
  }
}
```

`sq8` quantizes each vector on its own, between its minimum and maximum
element, so a stored vector never depends on other vectors, segments, or
statistics, and a constant vector is stored exactly. Cosine vectors are
normalized before they are encoded, unless `normalize_on_write` is `false`.

`f16` rejects a vector with an element whose magnitude exceeds 65504; `bf16`
and `sq8` accept every valid vector. A cosine field with
`normalize_on_write: false` skips a vector that has no direction once encoded,
as it skips a zero vector: under `f16`, elements below about 3e-8 are stored
as zero.

Search scores the query, which stays float32, against the stored values:
`exact: true`, the scan of segments without an overlay, and the rescore of
approximate candidates are all exact over the stored vectors, not over the
vectors you submitted, and a `similarity` threshold compares those scores.
Cosine is the cosine of the stored vector: the score divides by its length
where rounding changed that (`f16` and `bf16`) or `normalize_on_write` was
`false`. Vectors read back in `fields` are the stored values decoded to
float32.

`encoding` applies to segments written after the change. A merge writes the
field's current encoding: it copies the vectors of inputs already in it and
re-encodes the others, so the field converges to its declared encoding as its
segments merge. A segment that is never merged keeps the encoding it was
written with; a forced merge (`max_segments` on a
[commit](indexing.md#visibility-and-commits)) re-encodes the segments it
merges. Moving to a narrower encoding is lossy. Re-encoding to `f16` clamps
elements beyond 65504 and logs a warning with their count; `bf16` and `sq8`
never clamp.

To keep two precisions of one input, such as `sq8` for search beside an
`f32` copy, declare a [variant](schema.md#field-variants). A variant may set
its own `encoding` and `truncate_dims`, and must share the primary's input
`dims`. Query the copy by its variant name, `embedding_v__full` here:

```json
"embedding_v": {
  "type": "vector", "dims": 768, "metric": "cosine", "encoding": "sq8",
  "variants": {
    "full": { "type": "vector", "dims": 768, "metric": "cosine" }
  }
}
```

With
[`truncate_dims`](#truncate-matryoshka-embeddings), `dims` in the table
above is the truncated dimension.

### Binary vectors

Binary embeddings (models with a binary or "ubinary" output, or float
embeddings quantized to their signs) and bit fingerprints such as SimHash
compare by Hamming distance, the number of bits that differ. `metric:
hamming` stores one bit per dimension and defaults `encoding` to `bit`:

```json
{
  "fields": {
    "fingerprint_v": {
      "type": "vector",
      "dims": 1024,
      "metric": "hamming"
    }
  }
}
```

Vectors are sent as numbers, like any other vector: a dimension's bit is set
when its value is greater than zero, so the float output of a model is
binarized by its signs, and a 0/1 bit array is stored as is. Reading the
field back returns 0s and 1s. The score is `1 - hamming distance / dims`:
1 for identical bits, 0 for complementary ones, and `similarity` is a minimum
score on that scale.

- `dims` (or `truncate_dims`, when set) must be a multiple of 8. Without
  `dims`, a vector whose length is not is rejected.
- `hamming` requires `encoding: bit`, and `bit` requires `hamming` or `none`
  (storage only).
- Search scans the column exactly, with or without `exact: true`; no
  approximate index is built for a `hamming` field. At 96 bytes per
  768-dimension vector the column is a thirty-second of `f32`, and comparing a
  row costs a few popcount instructions.
- `truncate_dims` keeps the signs of the leading components, for binary
  quantization of Matryoshka embeddings.
- An empty field can change between `bit` and the float encodings. A schema
  update is rejected if it makes a field's definition incompatible with
  values in a published segment. This includes removing a declaration that
  exposes an incompatible template. To switch a field with existing values,
  reindex into a new field.
- Buffered writes can still land on the old side after a schema change.
  Merges keep the two sides apart. kNN fails while it has old-side vectors
  to score and can query the new vectors once the old documents are deleted.

### Truncate Matryoshka embeddings

Some embedding models are trained with
[Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) (MRL):
the leading components of their output are themselves a usable, lower
dimensional embedding. `truncate_dims` keeps only that prefix:

```http
POST /collections/books/_schema

{
  "fields": {
    "summary_v": {
      "type": "vector",
      "dims": 1024,
      "truncate_dims": 256,
      "metric": "cosine"
    }
  }
}
```

Clients send either the full model output or a vector already truncated to
`truncate_dims` (for example with the provider's `dimensions` option), for
documents and for kNN queries. Luxir cuts every vector to its first
`truncate_dims` components before it is stored or searched, so index and
query vectors are always truncated the same way. The column, approximate
indexes and scoring all work on the shorter vector: 256 dimensions here store
and scan a quarter of the bytes of 1024.

- `dims` is the full input dimension and is required. `truncate_dims` is the
  stored and searched dimension, and must be less than `dims`.
- Every indexed and query vector must have exactly `dims` or exactly
  `truncate_dims` components (`expected dims=1024 or truncate_dims=256, got
  768`). Once truncated, vectors from different models have the same length,
  so this check is what keeps most other models' output out of the field. It
  cannot catch a model whose native size equals `truncate_dims`: with
  `dims: 3072, truncate_dims: 1536`, vectors from a 1536-dimension model are
  accepted as already truncated.
- A vector whose truncated prefix is all zeros has no cosine direction, even
  when its tail does: it is skipped at index time and rejected as a query.
- `truncate_dims` requires `metric: cosine` (or `hamming`, which keeps the
  prefix's signs). The prefix of a unit vector is
  shorter than 1, and MRL models compare renormalized prefixes, so Luxir
  renormalizes it. Cosine ignores length, so a full vector cut by Luxir and a
  prefix renormalized by the provider score the same. `normalized: true` is
  rejected, because the stored vectors are no longer the vectors the assertion
  was about. `normalize_on_write: false` keeps the raw prefix and normalizes
  at query time, as for any cosine field.
- Reading the field back returns the stored truncated vector (normalized
  unless `normalize_on_write: false`), which can be sent back as input.
- `truncate_dims: 0` turns off truncation inherited from a parent.
- Approximate indexes are built over the truncated vector, so a positive
  `ann.pq.m` must divide `truncate_dims`.
- Changing `truncate_dims` changes the stored dimension. Like a `dims`
  change, it is [refused](schema.md#changes-to-a-live-collection) while
  committed segments hold vectors of another stored dimension; use a new field
  or variant and reindex.

To compare several sizes from one indexing pass, declare truncated
[variants](schema.md#field-variants) beside the full vector before indexing.
Each one indexes the same input, and a query selects one by name, such as
`summary_v__d256`. A variant added later covers only documents indexed after
it, like any new variant:

```json
"summary_v": {
  "type": "vector", "dims": 1024, "metric": "cosine",
  "variants": {
    "d256": { "type": "vector", "dims": 1024, "truncate_dims": 256, "metric": "cosine" }
  }
}
```

Use it only with models trained for it. Models that document MRL truncation
include OpenAI `text-embedding-3-small` and `-large` (the `dimensions`
parameter), Google `gemini-embedding-001`, Jina `jina-embeddings-v3`, Nomic
`nomic-embed-text-v1.5`, and mixedbread `mxbai-embed-large-v1`. Check the
model card for the dimensions it was trained to support. Truncating an
embedding from a model *not* trained with MRL discards information the model
spread across all of its dimensions, and recall drops sharply; this option
does nothing to compensate.

Some models prescribe extra steps around truncation. Nomic's reference code
applies a layer norm to the full embedding before cutting it; Luxir does not
do that, so send full vectors that already have any such pre-truncation step
applied. Otherwise they will not match vectors the provider truncated.

## Index vectors

A vector is a bare number array. A multi-valued field takes an array of
arrays, and also accepts a bare array as a one-vector list:

```http
POST /collections/books/_update

{
  "docs": [
    {
      "id": "b1",
      "title_t": "Dune",
      "author_s": "Herbert",
      "kind_s": "fiction",
      "embedding_v": [0.8, 0.1, 0.1],
      "passages_vs": [
        [0.7, 0.2, 0.1],
        [0.1, 0.8, 0.1]
      ]
    },
    {
      "id": "b2",
      "title_t": "Dune Messiah",
      "author_s": "Herbert",
      "kind_s": "fiction",
      "embedding_v": [0.6, 0.3, 0.1]
    },
    {
      "id": "b3",
      "title_t": "The Making of the Atomic Bomb",
      "author_s": "Rhodes",
      "kind_s": "nonfiction",
      "embedding_v": [0.1, 0.2, 0.7]
    }
  ],
  "commit": {}
}
```

Integer elements are accepted. Every element must be a finite float32 with
magnitude at most 2^40 (about 1.1e12): a double past float32 range, a NaN or
infinity in any arm (typed gRPC vectors included), or a larger element fails the
document. The limit keeps every distance computed while indexing and searching
finite; embeddings sit many orders of magnitude below it. Query vectors follow
the same rule.

Over gRPC, use the typed `Val.vec` and `Val.arr_vec` arms. In protobuf text,
a single-valued vector field is:

```proto
fields {
  key: "embedding_v"
  value { vec { f32 { v: 0.8 v: 0.1 v: 0.1 } } }
}
```

Populate `Val.arr_vec` with several `Vector.f32` values for a multi-valued
field, and send the request through `Indexer.Update` or `Indexer.UpdateStream`.

## Filter inside kNN

Put ordinary filters beside the query:

```http
POST /collections/books/_search

{
  "query": {
    "knn": {
      "field":"embedding_v",
      "query":[0.75,0.15,0.10],
      "k":20
    }
  },
  "filter":["kind_s:fiction"],
  "limit":20,
  "fields":["id","title_t"]
}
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
    }
  ]
}
```

The filter is applied during the candidate search, so `k: 20`
means twenty filtered neighbors, not twenty minus whatever a
later filter would have discarded. With an approximate index, the search
deepens its breadth automatically when a filter or multi-value collapse leaves
too few documents.

Each segment with an index chooses between its index and an exact scan of the
filtered vectors from the filter's size and an estimated cost of each. A
selective filter is usually cheaper to score exactly, and then returns exact
results for that segment. If a segment on its index ends up costing more than
an exact scan would, for example because the filter excludes the vectors
nearest the query, or because a query far from the data leaves too many
candidates to rescore, it switches to an exact scan partway through the query.

Each boolean evaluates every `filter` and `prohibited` clause independently
against its incoming domain. Documents that pass all filters and match no
exclusion form the domain for every `required` and `optional` clause.
A kNN selects its neighbors within the domain it receives.

| Boolean spelling | Selection |
| --- | --- |
| `required: [knn], filter: [range]` | Pre-filter. Select the nearest `k` within the range. |
| `required: [knn, range]` | Post-filter. Select the nearest `k`, then intersect with the range. This can return fewer than `k`. |

When a required membership-only predicate sits beside a required or optional
clause with a positive path to a kNN, the response includes
`knn_required_post_filter` once per request. The predicate applies after
nearest neighbor selection, even when all `k` neighbors pass. To apply it
before selection, move the whole predicate to `filter` in the boolean where
it sits beside the clause containing the kNN. For a pure negation,
`filter: [NOT x]` and `prohibited: [x]` both exclude `x` at that level.

The same rule applies inside a filter, a fusion source, a query facet, or a
nested row view. For example, in `filter: [knnA, knnB]` both searches select
from the incoming domain and their results intersect. A filter inside a
required subquery applies only within that subquery.

Each `domain.filter` clause selects independently from the child's incoming
domain. For an inheriting child, it contains the routed parent matches. For a
reset, it contains the structural scope and any reapplied parent filters.
The reset's `domain.query` runs after the local filters are combined.

## Hybrid search

A `fusion` operation ranks several sources independently and merges them into
one list. It takes exactly one fusion method: `rrf` (reciprocal rank fusion,
below) or `linear` (see [Linear fusion](#linear-fusion)). With reciprocal rank
fusion each document scores `sum(weight / (k + rank))` over the sources that
returned it, ranks starting at one. Rank fusion combines BM25 and
vector similarity without converting them to a common score scale,
and facets can be computed over the fused list:

```http
POST /collections/books/_search

{
  "ops": {
    "hybrid": {
      "fusion": {
        "sources": {
          "lexical": {
            "query": {
              "match": {
                "title_t": "dune"
              }
            },
            "limit": 100
          },
          "semantic": {
            "query": {
              "knn": {
                "field": "embedding_v",
                "query": [0.75, 0.15, 0.10],
                "k": 100
              }
            },
            "limit": 100
          }
        },
        "filter": ["kind_s:fiction"],
        "rrf": {
          "k": 60
        },
        "limit": 10,
        "get_scores": true,
        "fields": ["id", "title_t"],
        "ops": {
          "authors": {
            "field_facet": {
              "field": "author_s"
            }
          }
        }
      }
    }
  }
}
```

```json
{
  "ops": {
    "hybrid": {
      "docs": [
        {
          "id": "b1",
          "title_t": "Dune",
          "_score_": 0.032786883
        },
        {
          "id": "b2",
          "title_t": "Dune Messiah",
          "_score_": 0.032258064
        }
      ],
      "ops": {
        "authors": {
          "buckets": [
            {
              "val": "Herbert",
              "count": 2
            }
          ]
        }
      }
    }
  }
}
```

Both documents came first and second in both sources, so their fused scores
are `1/61 + 1/61` and `1/62 + 1/62`. The fusion result stays under its name,
`ops.hybrid`, with the authors facet at `ops.hybrid.ops.authors`. `fusion`
has no root shorthand, so both request and response use named `ops`.

| Field | Meaning |
|---|---|
| `sources` | Named ranked inputs. Each takes its own `query`, `filter`, `sort`, and `limit`. |
| `filter` | Shared by every source, computed once per segment; ANDed with each source's own filter. |
| `weights` | Per-source weights keyed by source name; a source without an entry has weight `1`. |
| `rrf.k` | The rank-smoothing constant, `>= 0`. Omitted selects `60`, the conventional choice. |
| `linear.normalization` | Score normalization for [linear fusion](#linear-fusion): `min_max` (the default), `none`, `l2`, `l1`, `max`, `z_score`, `dbsf`, `fixed`, or `sigmoid`. |
| `linear.min`, `linear.max` | Bounds for `fixed` normalization. |
| `linear.scale`, `linear.midpoint` | Parameters for `sigmoid` normalization. |
| `linear.per_source` | Per-source normalization keyed by source name, replacing the defaults above for that source. |
| `limit`, `offset`, `fields`, `get_scores`, `count_limit`, `document_format` | Response shape, on the fusion, not on a source. |
| `ops` | Operations over the fused candidate set, including collapsed `top_docs`. |

A source's `limit` bounds its candidate pool: a document outside a source's
`limit` cannot contribute from that source, so size the pools for the recall
the final fused `limit` needs. `ops` under the fusion see every document in
any source's ranked list after filters, the fused candidate set; the
fusion's `limit` and `offset` do not change facet counts. Fusion `offset` pages
within the union of the source windows and does not enlarge them, so deep
fusion paging needs larger source limits; per-source `offset` is ignored.
Place `ops` on the fusion itself. For facets over a full text match set, put a
sibling `top_docs` operation at the request root.

A collapsed `top_docs` in `Fusion.ops` is a separate list over that entire
candidate set, before Fusion paging. It ranks by its own query or sort and
collapses by its own key; it does not change the fused ranking. For example:

```json
{
  "ops": {
    "hybrid": {
      "fusion": {
        "rrf": {},
        "sources": {"text": {"query": "title_t:jacket", "limit": 100}},
        "limit": 10,
        "ops": {
          "products": {
            "top_docs": {"collapse": "product_s", "sort": "price_i asc", "limit": 10}
          }
        }
      }
    }
  }
}
```

A source can use `collapse` for diversity: its `limit` then counts groups,
and its best member documents enter ordinary document fusion; under
`linear`, the source normalizes its head scores over its group list. Sources
may use independent keys and missing policies. Source collapse accepts only
`field` and `missing`; `head_sort`, metric `sort`, `get_count` and `ops` are
errors. A source's `knn.unit: "groups"` uses that source's collapse key.

`fusion.collapse` groups the fused document list before paging. Groups rank
by their best member's fused score, then that document's order. `offset`,
`limit` and `found` count groups; `found_docs` counts eligible fused
documents. `missing: "drop"` removes keyless candidates after fusion without
refilling source windows. Each head's `_score_` is its own fused document
score; `_group_.rank` contains the best member's fused score when scores are
requested.
As under a collapsed `top_docs`, facets in the fusion's `ops` then count
groups by default (`count_unit: "docs"` counts documents), and a source's
`knn.unit: "groups"` without its own collapse uses the fusion's key.

```json
{
  "ops": {
    "hybrid": {
      "fusion": {
        "rrf": {},
        "sources": {
          "text": {"query": "title_t:jacket", "collapse": "product_s", "limit": 100},
          "vector": {
            "query": {"knn": {"field": "embedding_v", "query": [0.2, 0.8], "k": 100}},
            "limit": 100
          }
        },
        "collapse": {
          "field": "product_s", "head_sort": "price_i asc", "get_count": true,
          "ops": {"colors": {"field_facet": {"field": "color_s"}}}
        },
        "limit": 10, "get_scores": true, "count_limit": -1
      }
    }
  }
}
```

Fused-group counts, display heads and per-group operations use only documents
in the union of the source windows, with each document counted once. A `domain`
reset beneath a group can recover all members, just as under a collapsed
`top_docs`. Fusion's ordinary `ops` keep the full evidence union, including
candidates excluded by the outer collapse's missing policy. Metric group order
(`fusion.collapse.sort`) is currently an error.

A Fusion operation can itself appear in a collapsed list's ordinary `ops`; its source
domain is that list's matching documents, and Fusion still ranks documents.

### Source weights

`weights` scales each source's contribution to `weight / (k + rank)`, so a
source can count for more or less than the others without changing the
candidate pools:

```json
{
  "fusion": {
    "sources": {
      "lexical": {"query": {"match": {"title_t": "dune"}}, "limit": 100},
      "semantic": {"query": {"knn": {"field": "embedding_v", "query": [0.75, 0.15, 0.10], "k": 100}}, "limit": 100}
    },
    "weights": {"lexical": 1, "semantic": 2},
    "rrf": {}
  }
}
```

A document ranked first by both sources here scores `1/61 + 2/61`. Weights
must be finite, `>= 0`, and within float range, every key must name a source,
and at least one source needs a weight above zero; anything else rejects the
request. A weight of `0` disables its source: the source is not run, and its
documents do not reach the fused list, `found`, or the fusion's `ops`. That
lets a client turn a source off by configuration without rewriting the
request.

### Linear fusion

`linear` combines the sources' scores instead of their ranks. Each source's
scores are normalized over its ranked list, then, by default, summed with the
source weights (see [Combinations](#combinations) for the alternatives):

```text
fused(d) = sum over sources s of weight_s * normalized_s(d)
```

A source's ranked list is its top `limit` documents after filters, merged
across every segment, so results do not depend on how documents fall into
segments. The default normalization, `min_max`, rescales each list to
`[0, 1]`:

```text
normalized_s(d) = (score_s(d) - min_s) / (max_s - min_s)
```

`min_s` and `max_s` are the lowest and highest scores in source `s`'s ranked
list. A source's best document gets `1` and its worst gets `0`, whatever the
score scale: BM25, a dot product that can be negative, or a rescore
expression. With two sources, weights `alpha` and `1 - alpha` give the
familiar convex combination.

```json
{
  "fusion": {
    "sources": {
      "lexical": {"query": {"match": {"title_t": "dune"}}, "limit": 100},
      "semantic": {"query": {"knn": {"field": "embedding_v", "query": [0.75, 0.15, 0.10], "k": 100}}, "limit": 100}
    },
    "weights": {"lexical": 0.3, "semantic": 0.7},
    "linear": {"normalization": "min_max"}
  }
}
```

`"linear": {}` selects the same `min_max` normalization.

#### Normalizations

`linear.normalization` applies to every source. `linear.per_source` replaces
the normalization and all of its parameters for the sources it names, so
sources on different scales can each get a fitting one:

```json
"linear": {
  "normalization": "sigmoid", "midpoint": 12, "scale": 4,
  "per_source": {"semantic": {"normalization": "fixed", "min": -1, "max": 1}}
}
```

Here the lexical source's BM25 scores pass through a sigmoid centered on 12,
and the semantic source's cosine similarities map linearly from `[-1, 1]` to
`[0, 1]`. Every `per_source` key must name a source. Parameters belong to
their normalization: `min` and `max` only to `fixed`, `scale` and `midpoint`
only to `sigmoid`; any other combination rejects the request.

| Normalization | `normalized_s(d)` | Degenerate list | `+inf`, `-inf` |
|---|---|---|---|
| `min_max` | `(score - min) / (max - min)` | all equal, or a single document: `1` | `1`, `0` |
| `none` | `score` | - | largest finite float of each sign |
| `l2` | `score / sqrt(sum of score^2)` | zero norm: `0` | `1`, `-1` |
| `l1` | `score / sum of abs(score)` | zero sum: `0` | `1`, `-1` |
| `max` | `score / max of abs(score)` | zero maximum: `0` | `1`, `-1` |
| `z_score` | `max(0, (score - mean) / stddev + 2)` | fewer than two scores, or zero stddev: `2` | the list's highest result, `0` |
| `dbsf` | `(score - (mean - 3 stddev)) / (6 stddev)`, clamped to `[0, 1]` | fewer than two scores, or zero stddev: `0.5` | `1`, `0` |
| `fixed` | `(score - min) / (max - min)` with the request's bounds, clamped to `[0, 1]` | - | `1`, `0` |
| `sigmoid` | `1 / (1 + exp(-(score - midpoint) / scale))` | - | `1`, `0` |

`stddev` is the sample standard deviation (divided by `n - 1`), as in
OpenSearch's `z_score` and Qdrant's distribution-based score fusion (DBSF).

- `none` passes scores through. Use it when a source's scores are already on
  the scale you want, or to apply your own transform with a `rescore`
  expression on the source (saturation such as `score / (score + 10)`, a log,
  a calibrated sigmoid) without linear fusion rescaling it again.
- `l2`, `l1`, and `max` divide by a norm of the list and keep signs, so a
  negative score stays negative: a list of negative dot products maps into
  `[-1, 0)`, and a document absent from the source (which contributes `0`)
  then outranks one the source scored. `max` puts the score of largest
  magnitude at `1` or `-1`; `l2` and `l1` shrink every score as the list
  grows.
- `z_score` measures each score in standard deviations from its list's
  mean, which suits sources whose score spreads differ, and adds `2`. A
  document a source did not return contributes `0`; with a plain z-score
  that is the source's mean, so every document the source returned below
  its mean would rank under one it missed, although a source's list is its
  best matches and a missed document scored lower than all of them. The
  shift instead places missing documents two standard deviations below the
  mean, the estimate Montague and Aslam use for unretrieved documents in
  "Relevance Score Normalization for Metasearch" (CIKM 2001); under a
  weighted sum this ranks as giving them `-2` would. Results are floored
  at `0`, so they are never negative and a returned document never ranks
  under a missing one. The floor reaches only scores more than two standard
  deviations below the mean; those tie at `0`, which is where the ranking
  departs from a plain z-score. OpenSearch's `z_score` differs: it floors
  every score below the mean to `0.001`, which discards the order of the
  lower half of each list.
- `dbsf` is min-max between `mean - 3 stddev` and `mean + 3 stddev`. One
  extreme score sets the whole range of `min_max`; here it only widens the
  stddev, which compresses the rest of the list less once the list has a few
  dozen scores, and leaves the rest near `0.5` rather than near `0`. Scores
  beyond three standard deviations clamp to `0` or `1`; Qdrant leaves them
  outside `[0, 1]`.
- `fixed` and `sigmoid` look at no other document, so a document's
  normalized score does not change with the source's `limit`, its other
  matches, or the page. Use `fixed` when the score range is known (cosine
  similarity in `[-1, 1]`, a bounded rescore expression) and `sigmoid` for
  unbounded scores such as BM25, with `midpoint` near a typical good score and
  `scale` setting how quickly the curve saturates. `fixed` requires finite
  `min` and `max` within float range with `max > min`; `sigmoid` takes a
  finite `scale > 0` (default `1`) and a finite `midpoint` (default `0`).

Edge cases common to every normalization:

- A source that did not return a document contributes `0` to it, unless
  `missing` says otherwise (see [Combinations](#combinations)).
- A source with no documents contributes nothing.
- List statistics (min, max, norms, mean, standard deviation) cover only
  finite scores; a `NaN` score contributes `0` and the document stays a
  candidate.
- Fused sums saturate at the largest finite float of each sign.
- A list whose scores are all equal normalizes under `min_max` to `1`: each
  document is the source's top match. A filter-like source (say a
  `constant_score` query) therefore adds its full weight to every document it
  returns.

The candidate set is the same as with `rrf`: `found` and the fusion's `ops`
see every document in any enabled source's list, including documents whose
fused score is `0`. Ties in the fused score fall back to index order.

Every source must rank by relevance score: a `sort` other than `score`
descending (optionally followed by `_docid_` ascending) rejects the request,
since a field-sorted list has no score to normalize. Use `rrf` to fuse sorted
sources.

Prefer `rrf` when the score distributions are unknown or unstable, when a
source is field-sorted, or as a robust default that needs no tuning. Prefer
`linear` when score magnitudes carry information that ranks discard (a clear
winner in one source should beat a near tie in another) and you can tune the
weights against relevance judgments. List-based normalizations (`min_max`,
`l1`, `l2`, `max`, `z_score`, `dbsf`) depend on the pool: a larger source
`limit` usually lowers `min_s` and shifts the mean, so retune weights after
changing source limits. `min_max` is also sensitive to outliers: one extreme
score compresses the rest of its list; `dbsf` or `z_score` soften that. For
scores that stay stable across pool sizes and pages, use `fixed`, `sigmoid`,
or `none` with a per-source `rescore`.

#### Combinations

`linear.combination` sets how a document's per-source values merge into its
fused score. With `x_s` the normalized score from source `s` (or the missing
value, below), `w_s` the source weight, and `v_s = w_s * x_s`:

| Combination | Fused score |
|---|---|
| `sum` (default) | `sum of v_s` (CombSUM) |
| `mnz` | `sum of v_s` times the number of sources that returned the document (CombMNZ) |
| `anz` | `sum of v_s` divided by the number of sources that returned the document (CombANZ) |
| `maximum` | the largest `v_s` (CombMAX) |
| `minimum` | the smallest `v_s` (CombMIN) |
| `median` | the median `v_s`; the mean of the middle two for an even count (CombMED) |
| `arithmetic_mean` | `sum of v_s / sum of w_s` |
| `geometric_mean` | `exp(sum of w_s * ln(x_s) / sum of w_s)`; `0` when any `x_s <= 0` |
| `harmonic_mean` | `sum of w_s / sum of (w_s / x_s)`; `0` when any `x_s <= 0` |

`linear.missing` sets what a source that did not return the document
contributes before combination:

- `zero` (default): `x_s = 0`, and the source counts in every sum, minimum,
  median and mean.
- `skip`: the source is left out of the document's combination, so the means,
  the minimum and the median cover only the sources that returned it.
- `value`: `x_s = missing_value`, which is then required (finite, within float
  range); it is rejected with the other policies.

```json
"weights": {"lexical": 0.3, "semantic": 0.7},
"linear": {"combination": "geometric_mean", "missing": "skip"}
```

Choosing one:

- `sum` is the weighted convex combination above, and `mnz` its classic
  stronger variant from Fox and Shaw (TREC-2): it multiplies the sum by the
  number of sources that found the document, rewarding agreement.
- `maximum` suits "either source is enough", such as an identifier lookup
  next to semantic search: a perfect match in one source is not diluted by a
  miss in the other.
- `minimum` and the geometric and harmonic means reward documents that every
  source scores well. Under `missing: zero` a document one source did not
  return gets `0` from `minimum`, `geometric_mean` and `harmonic_mean`, so
  they act as an intersection; under `skip` they combine whatever sources
  found the document. A normalized score of exactly `0` (the worst document
  of a `min_max` list) also zeroes the geometric and harmonic means; `fixed`
  or `sigmoid` normalization, or `missing: value` with a small positive
  value, avoids that.
- `arithmetic_mean`, `geometric_mean` and `harmonic_mean` are OpenSearch's
  normalization-processor combination techniques with the same weighted
  formulas. They differ in how a missing or zero score is treated. OpenSearch
  gives a source that did not return the document a score of `0`: its
  arithmetic mean counts that `0` with the source's weight, which is
  `missing: zero` here, while its geometric and harmonic means leave out every
  score `<= 0`, which is `missing: skip` here. OpenSearch's `min_max` also
  floors a returned document's normalized score at `0.001`, so its geometric
  and harmonic means never see a `0` from a returned document; Luxir's
  `min_max` gives the worst document of a list `0`, which zeroes both means.

#### Per-source evidence

`explain_sources: true` on the fusion adds a `_fusion_sources_` value to every
returned row, keyed by source name. A source that did not return the
document maps to `null`; otherwise to its raw `score` (`null` for a
field-sorted source), its `normalized` score (under `rrf`, `1 / (k + rank)`
before the weight), and its 1-based `rank` in that source's list:

```json
"_fusion_sources_": {
  "lexical": {"score": 12.7, "normalized": 1.0, "rank": 1},
  "semantic": null
}
```

It is off by default. A `row_ops` entry named `_fusion_sources_` conflicts
with it and rejects the request.

## Approximate search

Exact search costs one pass over the column per query. For large collections,
a commit can build approximate nearest-neighbor indexes as segment overlays:
an inverted-file (IVF) index whose lists hold RaBitQ codes by default, or
explicit product-quantization (PQ) codes, built with FAISS. An overlay is built
from the vector column (decoded from its encoding), follows its segment
through later commits and merges, and its candidates are always rescored from
the stored column before they are returned. Building an overlay does not
reindex documents.

### Build at commit

Build every eligible missing vector overlay while committing:

```json
{"commit":{"build_aux_indexes":["*"]}}
```

Or select one field by its `vec.` name:

```json
{"commit":{"build_aux_indexes":["vec.embedding_v"]}}
```

Plain commits do not build overlays. A failed build leaves the commit
unpublished and can be retried. Once a segment has an overlay, later commits
carry it forward and delete-only commits keep it (deleted documents are
filtered out at query time).

Whether a segment gets an overlay is size based. An overlay is built only
when the segment has enough vectors to train it (1024 for RaBitQ, about
10,000 for PQ, which must train its codebooks); smaller segments stay on the
exact column scan. A field with fewer than 8192 live vectors in total is
always scanned exactly, so small collections keep exact results. In a larger
collection the planner chooses per segment, and a single query routinely
uses the index for some segments and exact scan for others, with the same
results contract either way. At default effort a segment under 8192 vectors
probes a minimum number of its lists, because its few coarse lists would
otherwise lose recall. A merged segment gets fresh
overlays for the fields being built, when it passes the same
thresholds. If a merge-time build fails, the merged segment is published
without the overlay and that field is served by exact scan until a later
explicit build succeeds.

Builds run as indexing tasks, so their parallelism is bounded by the indexing
arena, sized by `--server.workers`. While searches are running a build narrows
to `--indexing.background-threads` threads (default half the workers) and
widens again once they stop (see [Threads and streaming backpressure](operations.md#threads-and-streaming-backpressure)).

### Index settings

A vector field's `ann` object selects the overlay codec and its parameters:

```http
POST /collections/books/_schema

{
  "fields": {
    "embedding_v": {
      "type": "vector",
      "dims": 768,
      "metric": "cosine",
      "ann": {"codec": "pq"}
    }
  }
}
```

| Field | Meaning |
|---|---|
| `codec` | `rabitq` (default) or explicit `pq`. |
| `nlist` | IVF lists per segment overlay. Absent or `0`: `sqrt(segment vectors)`, capped at 4096. |
| `rabitq.bits` | Bits per dimension, `0` to `9`. Absent or `0` (default): automatic from the stored dimension, 2 below 384 dims and 1 at or above. |
| `rabitq.query_bits` | Bits the query is quantized to while scanning, `0` to `8`; `0` scans with the float query. Default `4`. |
| `pq.m` | PQ sub-quantizers. Positive values require positive effective (inherited) `dims` and must divide the stored dimension (`truncate_dims` when set). Absent or `0`: automatic from the stored dimension, including inferred dims; the largest divisor leaving at least 4 dimensions each, capped at `max(32, stored dims / 8)` for every metric. If none does, use the largest divisor under the same cap. |
| `pq.bits` | Bits per PQ code, `1` to `8`. Default `8`. |

`pq` settings require an explicit `"codec":"pq"`, for example
`"ann":{"codec":"pq","pq":{"m":96}}`.
Omitting the codec selects RaBitQ, including for `ann:{}`, `nlist` alone, or
`rabitq` settings alone; a `pq` object does not infer the codec. A field
without `ann` inherits its parent's, and an `ann` object replaces the
parent's whole definition rather than merging with it.

These rules also apply to inherited ANN settings and vector variants. Use
automatic `m` when dimensions are inferred from indexed values; an explicit
positive `m` requires dimensions pinned in the schema.

**RaBitQ** (default) stores sign bits of randomly rotated residuals from IVF
centroids, plus correction factors. A 768-dimension 1-bit vector uses 104 code
bytes plus a 4-byte error amplitude (108 bytes). On x86-64 machines with AVX2
but not the AVX-512 extensions the scan uses, 1-bit overlays also store their
lists a second time in 32-row blocks for the SIMD scan, another `D/8 + 10`
bytes per vector (106 at 768 dimensions). Other CPUs, ARM included, never read
the blocks, so an overlay built there leaves them out. When the machines that
serve an index are not the kind that builds it, set `--indexing.rabitq-blocks`
to `always` or `never`: both layouts are readable everywhere and return the
same results. Multi-bit codes use
`ceil(D/8) + 12 + ceil(D*(bits-1)/8) + 8` bytes, plus one float32 amplitude
(4 bytes), stored in list order. Every overlay vector, for either codec, also
stores a 4-byte list id. Only the IVF centroids are trained.

The default candidate selection uses empirical confidence intervals. It keeps
values whose optimistic score can still beat the k-th distinct-unit witness,
then reads exact seed witnesses and narrows the set before the remaining exact
reads. Multi-bit scans first use a 1-bit interval to decide whether to evaluate
the extra bits. Gate and selection confidence constants are both 1.9; these
are empirical choices, not recall guarantees. `query_bits: 4` is the default;
query quantization also affects estimation error and should be checked on the
intended corpus when changed.

**PQ** (explicit) splits each vector into `m` sub-vectors and stores one learned
codebook entry per sub-vector. PQ's automatic `m` scales with stored
dimensions above 256: for example, 768 dimensions selects `m=96`, or 96 code
bytes at 8 bits, close to 1-bit RaBitQ's 108 including its amplitude (before its block copy). This improves high-dimensional recall
over `m=32` at the cost of larger codes and more scan work; see the
[codec measurements](../design/vector-search.md#codec-measurements).
For L2, the reader retains the `nlist * m * 2^bits`-float precomputed table
only if it fits within the overlay's raw vector bytes (`ntotal * dims * 4`);
otherwise FAISS computes tables per list. IP/cosine has no resident L2 table.
PQ codebooks are retrained for every segment build and merge; automatic `m`
depends only on stored dimensions.

Scan and rescore costs depend on codec, dimension, candidate policy and query.
Higher RaBitQ bit counts generally narrow the intervals and reduce exact reads,
while increasing code size. At low dimensions or for difficult queries, 1-bit
selection can retain many more values. Compare end-to-end latency and recall on
your corpus; neither codec has a universal scan-speed advantage. Raising
`ivf.nprobe` addresses missed lists; it does not correct code-ranking error in
a bounded candidate pool.

Overlays record the settings they were built with, so a change applies to
segments built afterwards: new flushes, merges, and segments without an
overlay that a later commit selects. A query serves every segment with its own
overlay's codec, so segments built under different settings mix freely.
`query_bits` is applied at search time to both document and group searches
and takes effect for existing RaBitQ overlays immediately, including when the
current schema selects PQ for future builds. Changing `ann` does not change
the field's identity: existing values stay searchable.

The [resolved schema view](schema.md#resolved-view) exposes each vector
representation's effective `ann` settings, including defaults and inherited
values. It includes only the selected codec's settings. `nlist:0`, `pq.m:0`
and `rabitq.bits:0` remain automatic policies, rather than sizes chosen for
any one segment.

### Query knobs

Knobs whose units belong to one index type live in a sub-object named after
it; `ivf` is the only one today. Knobs at the top level of `knn` apply to
every index type.

```json
{
  "query": {
    "knn": {
      "field":"embedding_v",
      "query":[0.75,0.15,0.10],
      "k":20,
      "refine_candidates":400,
      "ivf": {"nprobe":32}
    }
  }
}
```

| Field | Meaning |
|---|---|
| `field` | Vector field. Required. |
| `query` | Query vector with `dims` components, or `truncate_dims` when set. Required. |
| `k` | Nearest rows or groups of the view where the query is written. Required, positive; see [child vectors](nested.md#chunks-and-vectors). |
| `unit` | `docs` (default) or `groups`; groups requires an enclosing collapse. |
| `exact` | Require the true top-k over the stored vectors (exact over the field's `encoding`). Scans the column and ignores overlays and the knobs below. |
| `similarity` | Minimum similarity of a hit, in the metric's own space; see [Similarity threshold](#similarity-threshold). |
| `refine_candidates` | Select the bounded candidate policy for every approximate codec, with this document budget clamped up to `k`. Unset: RaBitQ uses intervals; PQ uses the count formula below. |
| `ivf.nprobe` | IVF effort, merge-stable (see below). `0` or absent: adaptive, may deepen automatically. |
| `ivf.min_scan_fraction` | A floor on the fraction of live vector values scanned in the searched IVF segments, in `[0,1]`; `0.001` means 0.1%. |

An explicit `refine_candidates` selects bounded collection for every approximate
segment, including RaBitQ. Without it, PQ uses
`k + 24 + ceil(15 * k^0.8)`: 40 at `k=1`, 129 at `k=10`, 722 at `k=100`,
and 4792 at `k=1000`. Multi-valued fields inflate bounded vector counts to reach
the document budget; bounded group selection also limits members per group.
Available candidates and bounded execution limits can reduce that pool.

Default RaBitQ selection has no fixed count, average-multiplicity inflation or
member cap. A document or group contributes only one witness, but multiple
values can remain competitive for its best exact score. Values are also pruned
against their own unit's best lower endpoint and, during terminal scoring,
best known exact score. Mixed queries retain PQ bounded candidates independently
of RaBitQ interval candidates; exact column results bypass both approximate
quotas. The terminal pass first reads k distinct-unit seeds and all mandatory
bounded candidates, then reads the remaining competitive interval values,
reusing seed scores. Final scores and unit representatives are exact within
this selected set.

Interval state, witnesses and seed storage are charged to the uniform request
memory budget. There is no interval candidate-count cap. The opt-in request
byte ceiling fails the request with `request_memory_exceeded`; it never silently
truncates the interval set. IVF list selection and empirical confidence pruning
still make the search approximate.

`ivf.nprobe` is interpreted as the number of lists
Luxir would probe if the field were a single IVF index built with
`nlist = sqrt(live_vector_count)`, capped the same way as the builder's
`nlist`. That total effort is spread across the current per-segment indexes,
so a merge does not change the effort a request asks for. An explicit `nprobe`
pins the effort cap; an adaptive one may deepen when filters or collapse
underfill the result. The adaptive default starts at `sqrt(nlist)` of that
reference index for fields of up to 128 stored dimensions and scales by
`sqrt(dims / 128)` above that (capped at 4x), where `dims` is the stored
dimension (`truncate_dims` when set). This effort policy applies to
both codecs. The multiplier is about 2.5x at 768 to 960 dimensions; RaBitQ
measurements on GIST and Cohere embeddings showed recall@10 rising from
0.82-0.87 to about 0.95. Selected lists are always traversed in full. Within
them, multi-bit RaBitQ skips the extra-bit evaluation for vectors that cannot
compete, and candidate selection decides which vectors are read exactly.

The reference size includes all live vectors; the scan fraction is charged
only against segments searched through IVF. With default probes, a filter
expands that fraction by `s^(-1/4)`, capped at one, where `s` is the eligible
fraction of vectors in those IVF segments. The default fraction itself scales
as `N^(-1/4)` with index size, so this treats the eligible vectors like an
index of their own and keeps filtered recall near unfiltered recall. Explicit
`nprobe` keeps its pin and receives no filter expansion. Default-probe queries
also keep widening until newly scanned lists have yielded the number of
filter-passing vectors expected at that initial fraction, or all lists are
exhausted. Widening projects from observed yield instead of adding one list at
a time. These are effort heuristics; approximate candidate selection can still
miss neighbors even when every list is scanned.

When a document-mode kNN returns fewer than `k` documents although more
eligible documents exist, the response includes a warning with code
`knn_underfill`. Its message reports the field, the returned count, `k`, the
eligible document count, and `nprobe_pinned`: `true` means an explicit `nprobe`
capped the breadth and disabled exact completion. Bounded search can still
rescan covered lists for more candidates. Raise `nprobe` or leave it adaptive
to search more lists. Hits removed by `similarity` do not trigger the warning.
When a kNN filter underfills, requests that reuse its cached membership receive
the same warning.

### Scoring

L2 scores are `1 / (1 + squared_distance)`. Inner product scores are the dot
product. Cosine is inner product over normalized vectors. The score
distribution depends on the embedding model and corpus, so calibrate
thresholds per deployment.

### Similarity threshold

`similarity` drops the nearest neighbors that are not similar enough, with the
semantics of Elasticsearch's `knn.similarity`. The value is in the metric's
space, not the score's (for `hamming` the two are the same):

| Metric | `similarity` means | Hit kept when |
|---|---|---|
| `l2` | Maximum L2 distance (not squared); must be `>= 0` | `distance <= similarity` |
| `ip` | Minimum dot product | `dot >= similarity` |
| `cosine` | Minimum cosine similarity | `cosine >= similarity` |
| `hamming` | Minimum score, `1 - hamming distance / dims` | `score >= similarity` |

```json
{"query": {"knn": {"field": "embedding_v", "query": [0.75, 0.15, 0.10], "k": 20, "similarity": 0.8}}}
```

The threshold trims the `k` nearest documents after the exact rescore from
the stored column; it does not search past them, so a request can match fewer
than `k` documents. The comparison uses each document's best vector, before
any enclosing `boost`. Trimmed documents are not matches: they leave `found`,
facets, and metrics as well as the returned list, on exact and approximate
segments and in parallel execution alike.

On RaBitQ fields the threshold also prunes during the scan: candidates whose
best possible score is below it are neither kept nor reread, and a scan round
that finds nothing able to reach it stops widening, so lists further out are
not searched for the rare value that would. Pruning uses the same confidence
bounds as the rest of the RaBitQ scan, and a threshold near or above the
`k`-th score makes the search much cheaper.

Cosine fields normalize on write by default (`normalize_on_write: true`), so
reading the vector column back returns the unit vector rather than the bytes
you submitted. Vector fields are returned only when named in `fields`:

```http
POST /collections/books/_search

{"query": "id:b2", "fields": ["id", "embedding_v"]}
```

```json
{
  "docs": [
    {
      "id": "b2",
      "embedding_v": [0.8846517, 0.44232586, 0.14744195]
    }
  ]
}
```

That is `[0.6, 0.3, 0.1]` at unit length. Set `normalize_on_write: false` to
keep the raw vectors in the column; scoring then normalizes at query time.
Each segment records which kind of vectors it holds, so existing vectors keep
scoring correctly when you change the setting or the metric. They also keep
their length: only vectors indexed after the change are normalized, and merges
do not normalize the others. Zero and near-zero cosine vectors have no
direction: they are skipped at index time, and a kNN query with one is
rejected.

### Measure recall

Higher `ivf.nprobe` spends more work on list coverage. Under bounded selection,
higher `refine_candidates` spends more work on ranking uncertainty. Compare
that bounded override with default RaBitQ intervals on your workload. Setting `nprobe` to at least the
reference `sqrt(live_vector_count)`, or `ivf.min_scan_fraction` to `1`, makes
the search exhaustive over IVF lists, but bounded estimates or empirical
intervals still decide which values are rescored.

To see a query's initial budget and actual work, send `profile: true` and read the
`knn(<field>)` op: `coverage` (fraction of live vectors in probed lists),
`initial_nprobe` against `reference_nlist`, per-segment `lists_probed` against
`segment_nlist`, and `terminal_reads`. See
[profiling](searching.md#request-level-controls). Recall itself needs ground truth from an
`exact: true` run of the same queries; the engine does not report it.

Measure recall with queries drawn from the application's real query
distribution. Synthetic query vectors far from the data, for example with
uniform random components, sit at nearly equal distance from every list and
every code, so IVF coverage and 1-bit interval selection both lose their
discrimination.

`exact: true` uses a path that guarantees the true top-k over the stored
vectors and does not consult overlays. Everything else about
the query is identical (filters, multi-valued collapse, score scale), which
makes it the built-in ground truth for measuring your ANN settings. Run the
same query twice, once with `exact: true`, and compare the two lists. With
an `f16`, `bf16` or `sq8` encoding this measures the approximate index against the
encoding; to measure the encoding itself, compare against the same vectors
in an `f32` field.

Exact results (`exact: true`) are deterministic: a parallel run returns the
same ids and scores as a serial run. Approximate results with the default
RaBitQ codec are not guaranteed to be. Its confidence pruning checks
candidates against a bound that parallel scan tasks share, so which tasks have
published results by the time a list is scanned changes the work done and can,
rarely, change which near-tie candidates survive. A serial run
(`max_parallel: 1`) scans in a fixed order and is repeatable.

## Limits

- IVF (with RaBitQ or PQ codes) is the only approximate index type. There is
  no HNSW yet.
- An `ann` change does not rebuild existing overlays; only segments built
  afterwards use it (see [Index settings](#index-settings)).
- The choice between index and exact scan is made on cost, not recall. When
  a filter excludes most vectors near the query but the index stays cheaper,
  results keep the index's approximate recall, which can be poor for such
  filters. Use `exact: true` when exact filtered top-k is the required contract.
- There is no public command to remove or rebuild an overlay that a segment
  already has. New and merged segments build from their columns, and a segment
  without an overlay can receive one through a later selected commit.
- Skipped zero-norm cosine vectors are reported only as a server-log warning,
  not in the update response.
- Vector fields are returned only when named in `fields`; they are excluded
  from default projection.
- Changing `encoding` re-encodes a segment only when it merges; a segment
  that never merges keeps its old encoding. A field cannot change between
  `bit` and the other encodings.
- `hamming` has no approximate index; it is always an exact scan.
