# Passage search for AI

Luxir finds the passages that answer a question, by their words and by their meaning, and
returns each one with its document in the same request. Your filters, such as who may read a
document, apply inside the search.

Your application makes the vectors with the embedding model you choose, and hands the
passages to a language model or an agent. This is the retrieval in retrieval-augmented
generation (RAG).

## Index documents with their passages

Split each document into passages, and send them as [nested rows](nested.md) with a vector
each. Title, permissions and everything else about the document stay in one place. Only the
vector field needs a definition. This example uses three dimensions to stay readable:

```http
POST /collections/help/_schema

{
  "fields": {
    "chunks_nested.embedding_v": {"type": "vector", "dims": 3, "metric": "cosine"}
  }
}
```

```http
POST /collections/help/_update

{
  "docs": [
    {
      "id": "returns", "title_name": "Returns and refunds", "groups_ss": ["everyone"],
      "chunks_nested": [
        {"text_t": "You can return an item within 30 days of delivery.",
         "embedding_v": [0.9, 0.1, 0.1]},
        {"text_t": "Refunds go back to the original payment method within five days.",
         "embedding_v": [0.8, 0.5, 0.1]}
      ]
    },
    {
      "id": "shipping", "title_name": "Shipping", "groups_ss": ["everyone"],
      "chunks_nested": [
        {"text_t": "Orders ship within two days.",
         "embedding_v": [0.1, 0.9, 0.2]},
        {"text_t": "We pay for return shipping if an item arrives damaged.",
         "embedding_v": [0.7, 0.6, 0.2]}
      ]
    },
    {
      "id": "exceptions", "title_name": "Refund exceptions", "groups_ss": ["support"],
      "chunks_nested": [
        {"text_t": "Support can approve a refund after 30 days once per customer.",
         "embedding_v": [0.85, 0.35, 0.1]}
      ]
    }
  ],
  "commit": {}
}
```

## Find the best passages

A customer asks "how long does a refund take". Send the question and its vector:

```http
POST /collections/help/_search

{
  "filter": ["groups_ss:everyone"],
  "limit": 0,
  "ops": {
    "passages": {
      "domain": {"to": "chunks_nested"},
      "fusion": {
        "sources": {
          "words": {
            "query": {"match": {"text_t": "how long does a refund take"}},
            "limit": 50
          },
          "meaning": {
            "query": {"knn": {"field": "embedding_v", "query": [0.8, 0.45, 0.1], "k": 50}},
            "limit": 50
          }
        },
        "rrf": {},
        "limit": 3,
        "fields": ["text_t", "/id", "/title_name"]
      }
    }
  }
}
```

```json
{
  "docs": [],
  "ops": {
    "passages": {
      "docs": [
        {
          "text_t": "Refunds go back to the original payment method within five days.",
          "/id": "returns",
          "/title_name": "Returns and refunds"
        },
        {
          "text_t": "We pay for return shipping if an item arrives damaged.",
          "/id": "shipping",
          "/title_name": "Shipping"
        },
        {
          "text_t": "You can return an item within 30 days of delivery.",
          "/id": "returns",
          "/title_name": "Returns and refunds"
        }
      ]
    }
  }
}
```

- **`filter`** selects the documents that this customer may read, and `domain.to` moves on to
  their passages. Both searches see only those, so *Refund exceptions* cannot take a place in
  the list or reach the language model. Your application decides which groups to send.
- **`words`** finds names, product codes and rare terms that a vector can miss. **`meaning`**
  finds passages that say the same thing in other words. [Rank fusion](vector-search.md#hybrid-search)
  puts those that both found first.
- **`/id` and `/title_name`** come from the document that owns the passage, for links and
  citations.

To filter the passages themselves, for example by language, put a `filter` beside `to` in
`domain`.

## One passage per document

A long document can fill the list with similar passages. To keep only the best one of each
document, add this to `fusion`:

```json
"collapse": {"owner": "/"}
```

To allow a few, cap each source instead. Here `words` and `meaning` each keep at most two
passages per document:

```json
"diversify": {"owner": "/", "max_per_key": 2}
```

## Documents with their passages

A results page for people lists documents, with the passages that fit best below each.
Name the vector query and replay it for each document:

```http
POST /collections/help/_search

{
  "query": {
    "name": "near",
    "knn": {"field": "chunks_nested.embedding_v", "query": [0.8, 0.45, 0.1], "k": 10}
  },
  "filter": ["groups_ss:everyone"],
  "fields": ["id", "title_name"],
  "row_ops": {
    "passages": {
      "domain": {"replay": "near"},
      "top_docs": {"limit": 1, "fields": ["text_t"]}
    }
  }
}
```

```json
{
  "docs": [
    {
      "id": "returns",
      "title_name": "Returns and refunds",
      "passages": {
        "docs": [
          {"text_t": "Refunds go back to the original payment method within five days."}
        ]
      }
    },
    {
      "id": "shipping",
      "title_name": "Shipping",
      "passages": {
        "docs": [
          {"text_t": "We pay for return shipping if an item arrives damaged."}
        ]
      }
    }
  ]
}
```

The same works for a hybrid list. See [Matched chunks](nested.md#matched-chunks).

## Call it from your application

Luxir needs no client library. In this Python function, `embed` is your embedding model, and
`groups` comes from the user's session, never from the browser:

```python
import json
import urllib.request

def find_passages(question, groups, limit=8):
    request = {
        "filter": [{"any_of": {"field": "groups_ss", "values": groups}}],
        "limit": 0,
        "ops": {"passages": {
            "domain": {"to": "chunks_nested"},
            "fusion": {
                "sources": {
                    "words": {"query": {"match": {"text_t": question}}, "limit": 50},
                    "meaning": {"query": {"knn": {
                        "field": "embedding_v", "query": embed(question), "k": 50}}, "limit": 50},
                },
                "rrf": {},
                "limit": limit,
                "fields": ["text_t", "/id", "/title_name"],
            },
        }},
    }
    http = urllib.request.Request(
        "http://localhost:9400/collections/help/_search",
        json.dumps(request).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(http) as response:
        return json.load(response)["ops"]["passages"]["docs"]
```

Number the passages in the prompt, ask the model to cite the numbers, and turn each number
into a link with `/id`.

## Keep passages current

Send a document again when it changes. Its new passages replace all of the old ones in the
same commit, so a search never mixes two versions. Deleting a document removes its passages.

## Larger collections

Vector search is exact until you build an
[approximate index](vector-search.md#approximate-search). A commit builds it, and no request
changes:

```json
{"commit": {"build_aux_indexes": ["vec.chunks_nested.embedding_v"]}}
```

A smaller [encoding](vector-search.md#column-encoding) saves space, and
[Measure recall](vector-search.md#measure-recall) shows how to compare the results with an
exact search.

## Limits

- Luxir stores and searches vectors. It does not create them or call a language model.
- To change one passage, send its whole document.
- `diversify` works within each source, so a fused list can hold more passages of a document
  than one source may.
