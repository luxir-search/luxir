// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Keyword columns of five shapes (sorted, clustered in runs of 16-64,
// low-cardinality unsorted, high-cardinality random, clustered in runs of
// 128-384), each read by the string
// consumers of an ord column: terms facets over all docs, a 30% filter and a
// 0.1% filter, terms with a metric, a nested facet, cardinality, sort, a term
// filter, and value retrieval. BM_OrdRunsWrite times indexing and a merge of
// one such column and reports its ord column bytes.

#include <array>
#include <chrono>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>

#include "bench/luxir_bench.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// blocky_s is clustered in longer runs, 128-384.
constexpr std::array<std::string_view, 5> FIELDS = {"sorted_s", "clustered_s", "lowcard_s", "random_s",
                                                    "blocky_s"};

char* term(char* buf, int64_t value) {
  snprintf(buf, 16, "v%07lld", (long long)value);
  return buf;
}

// The value of each shape for `count` docs, generated in doc order.
struct ShapeValues {
  std::mt19937_64 random{29};
  int64_t clusterValue = 0;
  int64_t clusterLeft = 0;
  std::mt19937_64 blockRandom{31};
  int64_t blockValue = 0;
  int64_t blockLeft = 0;

  int64_t value(int32_t shape, int64_t doc, int64_t count) {
    switch (shape) {
      case 0: return doc * 1000 / count;
      case 1:
        if (clusterLeft == 0) {
          clusterLeft = 16 + (int64_t)(random() % 49);
          clusterValue = (int64_t)(random() % 5000);
        }
        clusterLeft--;
        return clusterValue;
      case 2: return (int64_t)(random() % 20);
      case 3: return (int64_t)(random() % 1000000);
      default:
        if (blockLeft == 0) {
          blockLeft = 128 + (int64_t)(blockRandom() % 257);
          blockValue = (int64_t)(blockRandom() % 5000);
        }
        blockLeft--;
        return blockValue;
    }
  }
};

// Four segments; per doc every shape, a metric, a 30% gate and a 0.1% gate.
struct OrdRunsFixture {
  static constexpr int32_t numSegments = 4;
  std::string_view collectionName = "ord_runs_bm";
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(4000) : 2000000;
  std::shared_ptr<IndexReader> reader;

  OrdRunsFixture() {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs / numSegments);
    }
    if (helper.indexMatchesShape(shape)) {
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      return;
    }
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    std::mt19937_64 random(17);
    char buf[16];
    for (int32_t segment = 0; segment < numSegments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& n = inv.getIndexHandler("n_i");
      auto& gate = inv.getIndexHandler("gate_s");
      auto& rare = inv.getIndexHandler("rare_s");
      std::array<Inverter::InputHandler*, FIELDS.size()> handlers;
      for (size_t f = 0; f < FIELDS.size(); f++) handlers[f] = &inv.getIndexHandler(FIELDS[f]);
      ShapeValues values;
      int64_t count = shape[segment];
      for (int64_t doc = 0; doc < count; doc++) {
        inv.startDoc();
        id.index(inv, std::to_string(segment * count + doc));
        n.index(inv, (int64_t)(random() % 1000));
        if (random() % 10 < 3) gate.index(inv, "a");
        if (random() % 1000 == 0) rare.index(inv, "yes");
        for (size_t f = 0; f < FIELDS.size(); f++) {
          handlers[f]->index(inv, std::string(term(buf, values.value((int32_t)f, doc, count))));
        }
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    reader = writer->snapshots.readers.getReader();
  }
};

std::string request(int32_t kind, std::string_view field) {
  std::string f(field);
  auto top = [](std::string_view query, const std::string& rest) {
    return "{\"ops\":{\"q\":{\"top_docs\":{\"query\":\"" + std::string(query) + "\"," + rest + "}}}}";
  };
  auto facet = [&](const std::string& extra) {
    return "\"limit\":0,\"ops\":{\"f\":{\"field_facet\":{\"field\":\"" + f + "\",\"limit\":10" + extra + "}}}";
  };
  switch (kind) {
    case 0: return top("*:*", facet(""));
    case 1: return top("gate_s:a", facet(""));
    case 2: return top("rare_s:yes", facet(""));
    case 3: return top("gate_s:a", facet(",\"ops\":{\"s\":\"sum(n_i)\"}"));
    case 4: return top("gate_s:a", facet(",\"ops\":{\"sub\":{\"field_facet\":{\"field\":\"lowcard_s\",\"limit\":5}}}"));
    case 5: return top("gate_s:a", "\"limit\":0,\"ops\":{\"c\":\"cardinality(" + f + ")\"}");
    case 6: return top("gate_s:a", "\"limit\":10,\"sort\":\"" + f + " asc\"");
    case 7: return top(f + ":v0000007", "\"limit\":0");
    default: return top("rare_s:yes", "\"limit\":1000,\"sort\":\"n_i asc\",\"fields\":[\"" + f + "\"]");
  }
}

void BM_OrdRunsQuery(benchmark::State& state, int32_t kind) {
  OrdRunsFixture fixture;
  std::string_view field = FIELDS.at((size_t)state.range(0));
  state.SetLabel(std::string(field));
  const std::string json = request(kind, field);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.collectionName);
    req->execute(false);
    return req;
  };
  for (auto _ : state) {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["docs"] = (double)fixture.numDocs;
}

#define ORD_RUNS_QUERY(name, kind) \
  LUXIR_BENCHMARK_CAPTURE(BM_OrdRunsQuery, name, kind)->DenseRange(0, (int)FIELDS.size() - 1)

ORD_RUNS_QUERY(terms_all, 0);
ORD_RUNS_QUERY(terms_30pct, 1);
ORD_RUNS_QUERY(terms_0_1pct, 2);
ORD_RUNS_QUERY(terms_metric, 3);
ORD_RUNS_QUERY(nested, 4);
ORD_RUNS_QUERY(cardinality, 5);
ORD_RUNS_QUERY(sort, 6);
ORD_RUNS_QUERY(term_filter, 7);
ORD_RUNS_QUERY(retrieve, 8);

// Indexes one column of a shape in four segments, then merges them to one:
// index_ms and merge_ms per iteration, and the ord column bytes after each.
void BM_OrdRunsWrite(benchmark::State& state) {
  int32_t shape = (int32_t)state.range(0);
  state.SetLabel(std::string(FIELDS.at((size_t)shape)));
  std::string_view name = "ord_runs_write_bm";
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(4000) : 2000000;
  CollectionHelper helper(name);
  double indexMs = 0, mergeMs = 0;
  auto columnBytes = [&]() {
    uint64_t bytes = 0;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    for (auto& segment : reader->segments()) {
      auto* info = segment.postingsReader().fieldInfo(FIELDS[(size_t)shape]);
      if (info == nullptr || info->ordColumn() == nullptr) continue;
      bytes += info->ordColumn()->values().bytes + info->ordBlockMetadata(segment.maxDoc()).bytes;
    }
    return bytes;
  };
  uint64_t flushedBytes = 0, mergedBytes = 0;
  char buf[16];
  for (auto _ : state) {
    state.PauseTiming();
    auto& node = helper.getNode();
    node.deleteCollection(name);
    helper = CollectionHelper(node, name);
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    state.ResumeTiming();
    auto start = std::chrono::steady_clock::now();
    for (int32_t segment = 0; segment < 4; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& column = inv.getIndexHandler(FIELDS[(size_t)shape]);
      ShapeValues values;
      int64_t count = numDocs / 4;
      for (int64_t doc = 0; doc < count; doc++) {
        inv.startDoc();
        id.index(inv, std::to_string(segment * count + doc));
        column.index(inv, std::string(term(buf, values.value(shape, doc, count))));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    auto indexed = std::chrono::steady_clock::now();
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    EXPECT_TRUE(helper.submit(merge).success);
    auto merged = std::chrono::steady_clock::now();
    indexMs += std::chrono::duration<double, std::milli>(indexed - start).count();
    mergeMs += std::chrono::duration<double, std::milli>(merged - indexed).count();
    state.PauseTiming();
    mergedBytes = columnBytes();
    state.ResumeTiming();
  }
  // The flushed size, measured once outside the timed loop.
  {
    auto& node = helper.getNode();
    node.deleteCollection(name);
    helper = CollectionHelper(node, name);
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    for (int32_t segment = 0; segment < 4; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& column = inv.getIndexHandler(FIELDS[(size_t)shape]);
      ShapeValues values;
      int64_t count = numDocs / 4;
      for (int64_t doc = 0; doc < count; doc++) {
        inv.startDoc();
        id.index(inv, std::to_string(segment * count + doc));
        column.index(inv, std::string(term(buf, values.value(shape, doc, count))));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    flushedBytes = columnBytes();
    node.deleteCollection(name);
  }
  double iterations = (double)state.iterations();
  state.counters["index_ms"] = indexMs / iterations;
  state.counters["merge_ms"] = mergeMs / iterations;
  state.counters["flushed_ord_bytes"] = (double)flushedBytes;
  state.counters["merged_ord_bytes"] = (double)mergedBytes;
}

LUXIR_BENCHMARK(BM_OrdRunsWrite)->DenseRange(0, (int)FIELDS.size() - 1)->Iterations(2);

// Events of 64 tenants arriving at random, in one merged segment, with and
// without an index sort by tenant. The other fields correlate with the sort
// key as they would in such an index: plan_s is the tenant's, region_s is the
// tenant's home region for 98% of its events, status_s is mostly one value,
// and user_s is one of the tenant's 2000 users, in no order.
constexpr std::array<std::string_view, 5> EVENT_FIELDS = {"tenant_s", "plan_s", "region_s", "status_s", "user_s"};

struct EventsFixture {
  std::string name;
  CollectionHelper helper;
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(4000) : 2000000;
  std::shared_ptr<IndexReader> reader;

  explicit EventsFixture(bool sorted) : name(sorted ? "ord_runs_events_sorted" : "ord_runs_events"), helper(name) {
    std::array<int32_t, 1> shape{(int32_t)numDocs};
    if (!helper.indexMatchesShape(shape)) build(sorted);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
  }

  void build(bool sorted) {
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    if (sorted) {
      std::pmr::monotonic_buffer_resource arena;
      api::SchemaDef def;
      std::string error;
      ASSERT_TRUE(api::read_json(def, R"j({"index_sort":{"keys":[{"field":"tenant_s"}]}})j", arena, &error)) << error;
      helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
    }
    SplitMix64 rng(42);
    char buf[16];
    constexpr int32_t segments = 4;
    for (int32_t segment = 0; segment < segments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& n = inv.getIndexHandler("n_i");
      auto& gate = inv.getIndexHandler("gate_s");
      auto& hit = inv.getIndexHandler("hit_s");
      std::array<Inverter::InputHandler*, EVENT_FIELDS.size()> handlers;
      for (size_t f = 0; f < EVENT_FIELDS.size(); f++) handlers[f] = &inv.getIndexHandler(EVENT_FIELDS[f]);
      for (int64_t doc = segment * numDocs / segments; doc < (segment + 1) * numDocs / segments; doc++) {
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        n.index(inv, (int64_t)rng.rint(1000));
        if (rng.rint(10) < 3) gate.index(inv, "a");
        if (rng.rint(1000) == 0) hit.index(inv, "h1000");
        else if (rng.rint(100000) == 0) hit.index(inv, "h10");
        int64_t tenant = rng.rint(64);
        std::array<int64_t, EVENT_FIELDS.size()> values{
            tenant, tenant * 7919 % 5, rng.rint(50) == 0 ? rng.rint(30) : tenant * 104729 % 30,
            rng.rint(20) == 0 ? 1 + rng.rint(8) : 0, tenant * 2000 + rng.rint(2000)};
        for (size_t f = 0; f < values.size(); f++) handlers[f]->index(inv, std::string(term(buf, values[f])));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(helper.submit(merge).success);
  }

  // The field's column size and the average length of its runs.
  void describe(benchmark::State& state, std::string_view field) {
    TestReadScope read;
    auto& postings = reader->segments().front().postingsReader();
    auto* info = postings.fieldInfo(field);
    state.counters["ord_bytes"] = (double)(info->ordColumn()->values().bytes
                                           + info->ordBlockMetadata(postings.maxDoc()).bytes);
    OrdColReader column(postings, *info);
    int64_t runs = 1;
    for (int32_t doc = 1; doc < postings.maxDoc(); doc++) runs += column.ordAt(doc) != column.ordAt(doc - 1);
    state.counters["avg_run"] = (double)postings.maxDoc() / (double)runs;
  }
};

void runEvents(benchmark::State& state, EventsFixture& fixture, const std::string& json) {
  for (auto _ : state) {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.name);
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
}

void BM_OrdRunsEvents(benchmark::State& state, bool sorted, int32_t kind) {
  EventsFixture fixture(sorted);
  std::string_view field = EVENT_FIELDS.at((size_t)state.range(0));
  state.SetLabel(std::string(field));
  fixture.describe(state, field);
  runEvents(state, fixture, request(kind, field));
}

#define ORD_RUNS_EVENTS(name, kind) \
  LUXIR_BENCHMARK_CAPTURE(BM_OrdRunsEvents, name/sorted, true, kind)->DenseRange(0, (int)EVENT_FIELDS.size() - 1); \
  LUXIR_BENCHMARK_CAPTURE(BM_OrdRunsEvents, name/unsorted, false, kind)->DenseRange(0, (int)EVENT_FIELDS.size() - 1)

ORD_RUNS_EVENTS(terms_all, 0);
ORD_RUNS_EVENTS(terms_30pct, 1);
ORD_RUNS_EVENTS(terms_metric, 3);
ORD_RUNS_EVENTS(cardinality, 5);
ORD_RUNS_EVENTS(sort, 6);

enum class Fetch { MAPPED, WARM, COLD };

// Projects one field of 10 or 1000 scattered hits (of about 20 and 2000): from the mapped index, from a cache that holds what the request
// reads, and from an empty cache, which also reports the source reads.
void BM_OrdRunsFetch(benchmark::State& state, Fetch fetch) {
  EventsFixture fixture(true);
  std::string_view field = EVENT_FIELDS.at((size_t)state.range(0));
  bool many = state.range(1) == 1000;
  state.SetLabel(std::string(field));
  auto writer = fixture.helper.getIndexWriter();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto open = [&](std::shared_ptr<StrictStorageCounters>& counts, std::unique_ptr<StrictDirectory>& directory) {
    auto old = std::exchange(StrictStorageCounters::productionEngine, true);
    counts = std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0, false);
    StrictStorageCounters::productionEngine = old;
    directory = std::make_unique<StrictDirectory>(source, counts, StrictWholeFiles::DENY);
    return std::make_shared<IndexReader>(*directory, snapshot);
  };
  auto run = [&](const std::shared_ptr<IndexReader>& reader, bool project) {
    auto req = localReq(fixture.helper.getSearchEngine());
    req->collection(fixture.name);
    req->reader = reader;
    req->topDocs().matchQuery("hit_s", many ? "h1000" : "h10").fields({project ? std::string(field) : std::string("_score_")}).limit(state.range(1));
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses.data());
  };
  std::shared_ptr<StrictStorageCounters> counts;
  std::unique_ptr<StrictDirectory> directory;
  auto reader = fetch == Fetch::MAPPED ? fixture.reader : open(counts, directory);
  run(reader, true);
  uint64_t reads = 0, bytes = 0;
  for (auto _ : state) {
    if (fetch == Fetch::COLD) {
      state.PauseTiming();
      reader.reset();
      reader = open(counts, directory);
      run(reader, false);  // The query's own reads.
      uint64_t readsBefore = counts->sourceReads(), bytesBefore = counts->sourceBytes();
      state.ResumeTiming();
      run(reader, true);
      state.PauseTiming();
      reads += counts->sourceReads() - readsBefore;
      bytes += counts->sourceBytes() - bytesBefore;
      state.ResumeTiming();
    } else {
      run(reader, true);
    }
  }
  if (fetch == Fetch::COLD) {
    state.counters["source_reads"] = (double)reads / (double)state.iterations();
    state.counters["source_bytes"] = (double)bytes / (double)state.iterations();
  }
}

#define ORD_RUNS_FETCH(name, ...) \
  LUXIR_BENCHMARK_CAPTURE(BM_OrdRunsFetch, name, __VA_ARGS__)->ArgsProduct({{0, 1, 2, 4}, {10, 1000}})

ORD_RUNS_FETCH(mapped, Fetch::MAPPED);
ORD_RUNS_FETCH(warm, Fetch::WARM);
ORD_RUNS_FETCH(cold, Fetch::COLD);

} // namespace
