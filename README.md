# Luxir

Luxir is an open source search engine for full-text, typo-tolerant instant, vector, and
faceted search, with analytics, in one native-code engine. One request can return a whole
results page: documents, facets, and statistics, over HTTP/JSON or streaming gRPC.

```http
POST /collections/books/_search
Content-Type: application/json

{
  "query": "author_name:sanderson AND year_i:>=2000",
  "fields": ["title_name", "year_i"],
  "ops": {
    "series": {"field_facet": {"field": "series_s"}},
    "average_price": "avg(price_f)"
  }
}
```

```json
{
  "docs": [
    {"title_name": "The Way of Kings", "year_i": 2010},
    {"title_name": "Words of Radiance", "year_i": 2014},
    {"title_name": "Mistborn: The Final Empire", "year_i": 2006}
  ],
  "ops": {
    "average_price": 12.0,
    "series": {
      "buckets": [
        {"val": "Stormlight", "count": 2},
        {"val": "Mistborn", "count": 1}
      ]
    }
  }
}
```

There is no schema to write or collection to create first. Built-in field templates take a
field's type from the end of its name, such as `_i` for an integer, and you can add your own
templates and field definitions. [Try it](#try-it) indexes the books used here.

## Why Luxir

Luxir is a new search engine from Yonik Seeley, the original author of Apache Solr and a
longtime Lucene/Solr committer.

- **[Typo-tolerant instant search](docs/guide/instant-search.md) with the power of a query
  language.** Results appear from the first letter on, and people can type groups,
  alternatives, phrases, exclusions, ranges, and named filters into the same box.
  `(blaed | fugitve) -genre:drama actor:"harrison fo` corrects both misspelled words and
  completes the open quote. [Synonyms](docs/guide/typo-tolerance.md#synonyms) and
  [pinned results](docs/guide/searching.md#pinned-results) are built in.
- **[Vector and hybrid search](docs/guide/vector-search.md).** A vector search is a query
  like any other, with the same filters, facets, and statistics. Rank fusion combines text
  and vector results in one request. For AI agents and RAG, it
  returns the [best passages](docs/guide/rag.md) of the documents a user may read.
- **[Faceting and analytics](docs/guide/faceting.md).** Send the chosen values in
  `selected`, and multi-select facets get the right filters and counts. Facets can contain
  metrics, more facets, and their top documents. Counts are exact by default.
- **Results shaped for the page.** [Group variants](docs/guide/searching.md#collapsing-results)
  into one hit per product, [highlight](docs/guide/searching.md#highlighting-matches)
  matches, search [nested documents](docs/guide/nested.md), and filter or sort by
  [location](docs/guide/geo-search.md).
- **Several searches in one request.** Result lists, facets, and statistics are named
  operations that run in parallel over the same view of the index.
- **Queries for programs and for people.** Write a query as structured JSON or protobuf, or
  as an [expression](docs/guide/query-language.md) such as `title_t:dune AND year_i:>=1965`.
  Variables put user input into an expression without any escaping.
- **Streams of any size.** Load a dataset in one request, retrieve every match, or pipe
  results into another collection or server.
- **Native code that uses the whole machine.** Indexing, merging, and search run in parallel
  across all cores, with no garbage collector and no heap ceiling.

[Luxir Features](docs/features.md) has the complete list, and
[Architecture](docs/design/architecture.md) explains the design.

## Try it

Luxir is a single executable. Get the nightly build for Linux or macOS from
<https://luxir.org/download/>. On Linux x86-64:

```bash
curl -fL https://github.com/luxir-search/luxir/releases/download/nightly/luxir-nightly-linux-x86_64-v2 -o luxir
chmod +x luxir
./luxir --store.backend=fs --store.data-dir=./data
```

Index a few books:

```bash
curl -X POST http://localhost:9400/collections/books/_update \
  -H 'Content-Type: application/json' \
  -d '{
    "docs": [
      {"id": "1", "title_name": "The Way of Kings", "author_name": "Brandon Sanderson",
       "series_s": "Stormlight", "year_i": 2010, "price_f": 12.5},
      {"id": "2", "title_name": "Words of Radiance", "author_name": "Brandon Sanderson",
       "series_s": "Stormlight", "year_i": 2014, "price_f": 15.0},
      {"id": "3", "title_name": "Mistborn: The Final Empire", "author_name": "Brandon Sanderson",
       "series_s": "Mistborn", "year_i": 2006, "price_f": 8.5}
    ],
    "commit": {}
  }'
```

Search them with a URL:

```bash
curl 'http://localhost:9400/collections/books/_search?pretty&query=title_name:kings'
```

Or the way a search box does while somebody is still typing. This finds
*Words of Radiance*:

```bash
curl -X POST 'http://localhost:9400/collections/books/_search?pretty' \
  -H 'Content-Type: application/json' \
  -d '{
    "query": {"instant_query": {"q": "sandersen radi", "fields": ["title_name", "author_name"]}},
    "fields": ["title_name", "author_name"],
    "limit": 1
  }'
```

Continue with the [Quickstart](docs/guide/quickstart.md), then use the
[documentation map](docs/README.md) to go deeper.

## Running in production

Luxir runs behind your application, like a database. By default it accepts only local
connections, and administration has its own ports. Every listener supports
[TLS](docs/guide/security.md), and mutual TLS can limit access to clients with your
certificate. Luxir doesn't manage users, roles, or API keys.

- **Overload.** Close to its memory limit, a server
  [refuses new work](docs/guide/operations.md#memory-pressure-admission) with an error that
  clients can retry. It stops taking documents
  [before the disk is full](docs/guide/operations.md#running-out-of-disk).
- **Finding problems.** [Slow searches](docs/guide/operations.md#operational-logs) are logged
  with their request, [crash reports](docs/guide/operations.md#crash-reports) name the requests
  that were running, and [metrics](docs/guide/operations.md#prometheus-scraping) are ready for
  Prometheus.
- **Load balancers and restarts.** `/ready` says when a server can take
  [traffic](docs/guide/operations.md#readiness-and-load-balancers), also on Kubernetes. systemd
  gets start, stop, and watchdog notifications.
- **More servers.** [Replication](docs/guide/replication.md) keeps copies of collections on
  other servers, which answer searches.
- **Storage.** An index lives on a local disk, on a
  [shared filesystem](docs/guide/operations.md#shared-filesystem), or on
  [S3](docs/guide/operations.md#direct-s3-writer-experimental) (experimental), where a writer
  can start, index, commit, and exit.
- **Rebuilds and copies.** Build a new version of an index beside the live one, then
  [swap their names](docs/guide/operations.md#collection-lifecycle) in one request. `luxir pull`
  [copies](docs/guide/replication.md#copy-restore-or-promote) every collection from a running
  server into a directory.

## Project status

Luxir is pre-1.0. The APIs, the configuration, and the index format can still change between
versions, so expect to reindex when you upgrade.

Nightly builds cover Linux on x86-64 and ARM64, and macOS on Apple silicon. Numbered releases
are for Linux on x86-64.

## Build from source

Build with the [development container](docs/dev/container-build.md) or a
[native toolchain](docs/dev/build-setup.md). The container supplies Ubuntu 22.04, GCC 16.2,
CMake, and the pinned normal and ASan dependencies. After building or importing the image as
described in the container guide:

```bash
./tools/dev-container cmake --preset container-release
./tools/dev-container cmake --build --preset container-release
./build/container-release/bin/luxir
```

The resulting executable can run directly on a supported Linux host.

## Contributing and license

[CONTRIBUTING.md](CONTRIBUTING.md) says how to report problems and contribute, and
[SECURITY.md](SECURITY.md) how to report vulnerabilities. Questions and ideas are welcome in
[GitHub Discussions](https://github.com/luxir-search/luxir/discussions).

Luxir is licensed under the [Apache License 2.0](LICENSE). Third-party components and their
licenses are listed in [NOTICE](NOTICE).
