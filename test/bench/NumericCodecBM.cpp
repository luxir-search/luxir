// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Numeric column block kinds end to end: size per field, indexing and merge
// throughput, and the column consumers (range filters, range facets, date
// histograms, int term facets, root and filtered metrics, sort) over one
// field per data shape:
//   code_i   8 HTTP status codes at random        (low cardinality)
//   run_i    runs of 64 to 512 of 1000 values      (clustered)
//   day_dt   day timestamps, ascending             (sorted)
//   const_i  one value                             (constant)
//   rand_i   uniform over a billion                (high entropy)
// sel_i (uniform over 1000) only filters: sel_i:[0 TO 299] is a bitset
// domain of 30% and sel_i:[0 TO 0] an array domain of 0.1%.

#include <random>
#include <string>
#include <string_view>

#include "bench/luxir_bench.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int64_t DAY = 86'400'000;
constexpr int64_t FIRST_DAY = 1'700'006'400'000;  // 2023-11-15T00:00:00Z
constexpr std::string_view FIELDS[] = {"code_i", "run_i", "day_dt", "const_i", "rand_i"};

struct DocValues {
  std::mt19937_64 random{77};
  int64_t runLeft = 0;
  int64_t runValue = 0;
  int64_t perDay;

  explicit DocValues(int64_t numDocs) : perDay(std::max<int64_t>(1, numDocs / 400)) {}

  void index(Inverter& inv, Inverter::InputHandler& id, std::span<Inverter::InputHandler*> handlers, int64_t doc) {
    constexpr int64_t CODES[] = {200, 201, 204, 301, 304, 404, 500, 503};
    if (runLeft == 0) {
      runLeft = 64 + (int64_t)(random() % 449);
      runValue = (int64_t)(random() % 1000);
    }
    runLeft--;
    inv.startDoc();
    id.index(inv, std::to_string(doc));
    handlers[0]->index(inv, CODES[random() % 8]);
    handlers[1]->index(inv, runValue);
    handlers[2]->index(inv, FIRST_DAY + doc / perDay * DAY);
    handlers[3]->index(inv, (int64_t)42);
    handlers[4]->index(inv, (int64_t)(random() % 1'000'000'000));
    handlers[5]->index(inv, (int64_t)(random() % 1000));
    inv.finishDoc();
  }
};

// Indexes docs [begin, end) of numDocs as one segment.
void indexSegment(CollectionHelper& helper, DocValues& values, int64_t begin, int64_t end) {
  auto writer = helper.getIndexWriter();
  auto& inv = writer->obtainInverter();
  Inverter::InputHandler* handlers[] = {&inv.getIndexHandler("code_i"), &inv.getIndexHandler("run_i"),
                              &inv.getIndexHandler("day_dt"), &inv.getIndexHandler("const_i"),
                              &inv.getIndexHandler("rand_i"), &inv.getIndexHandler("sel_i")};
  auto& id = inv.getIndexHandler("id");
  for (int64_t doc = begin; doc < end; doc++) values.index(inv, id, handlers, doc);
  writer->releaseInverter(inv, true);
  helper.commit();
}

struct NumericCodecFixture {
  static constexpr int32_t numSegments = 4;
  static constexpr std::string_view collectionName = "numeric_codec_bm";
  CollectionHelper helper{collectionName};
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(20000) : 4'000'000;
  std::shared_ptr<IndexReader> reader;

  NumericCodecFixture() {
    std::array<int32_t, numSegments> shape;
    for (int32_t s = 0; s < numSegments; s++) shape[s] = (int32_t)(numDocs / numSegments);
    if (helper.indexMatchesShape(shape)) {
      reader = helper.getIndexWriter()->snapshots.readers.getReader();
      return;
    }
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    helper.getIndexWriter()->setMergeFactor(1000);
    DocValues values(numDocs);
    for (int32_t s = 0; s < numSegments; s++) {
      indexSegment(helper, values, s * (numDocs / numSegments), (s + 1) * (numDocs / numSegments));
    }
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
  }

  // Built once and never destroyed: the node it lives on shuts down first.
  static NumericCodecFixture& get() {
    static NumericCodecFixture* fixture = new NumericCodecFixture();
    return *fixture;
  }
};

std::string stats(std::string_view f) {
  std::string s(f);
  // sum() and avg() reject dates.
  if (f.ends_with("_dt")) {
    return "{\"n\":\"sum(count(" + s + "))\",\"lo\":\"min(" + s + ")\",\"hi\":\"max(" + s + ")\"}";
  }
  return "{\"n\":\"sum(count(" + s + "))\",\"lo\":\"min(" + s + ")\",\"hi\":\"max(" + s
      + ")\",\"mean\":\"avg(" + s + ")\",\"total\":\"sum(" + s + ")\"}";
}

std::string topDocs(std::string_view query, const std::string& ops, std::string_view extra = "") {
  return "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":0,\"query\":\"" + std::string(query) + "\""
      + std::string(extra) + ",\"ops\":" + ops + "}}}}";
}

// [lo, hi] over about a quarter of the field's values, and range facet
// bounds over all of them.
struct FieldRange {
  int64_t lo, hi, start, end, gap;
};

FieldRange fieldRange(std::string_view field) {
  int64_t lastDay = FIRST_DAY + 400 * DAY;
  if (field == "code_i") return {300, 404, 200, 600, 50};
  if (field == "run_i") return {250, 499, 0, 1000, 100};
  if (field == "day_dt") return {FIRST_DAY + 100 * DAY, FIRST_DAY + 200 * DAY - 1, FIRST_DAY, lastDay, 40 * DAY};
  if (field == "const_i") return {0, 100, 0, 1000, 100};
  return {250'000'000, 499'999'999, 0, 1'000'000'000, 100'000'000};
}

std::string rangeQuery(std::string_view field) {
  auto r = fieldRange(field);
  return std::string(field) + ":[" + std::to_string(r.lo) + " TO " + std::to_string(r.hi) + "]";
}

std::string rangeFacet(std::string_view field) {
  auto r = fieldRange(field);
  return "{\"r\":{\"range_facet\":{\"field\":\"" + std::string(field) + "\",\"start\":"
      + std::to_string(r.start) + ",\"end\":" + std::to_string(r.end) + ",\"gap\":"
      + std::to_string(r.gap) + "}}}";
}

std::string termFacet(std::string_view field) {
  return "{\"t\":{\"field_facet\":{\"field\":\"" + std::string(field) + "\",\"limit\":10}}}";
}

constexpr std::string_view WIDE = "sel_i:[0 TO 299]";
constexpr std::string_view NARROW = "sel_i:[0 TO 0]";

enum Case : int {
  RANGE_COUNT, RANGE_FACET, RANGE_FACET_FILTERED, TERMS, TERMS_FILTERED,
  ROOT_STATS, FILTERED_STATS, SPARSE_STATS, SORT, DATE_HISTOGRAM
};

std::string request(Case c, std::string_view field) {
  switch (c) {
  case RANGE_COUNT: return topDocs(rangeQuery(field), "{}");
  case RANGE_FACET: return "{\"ops\":" + rangeFacet(field) + "}";
  case RANGE_FACET_FILTERED: return topDocs(WIDE, rangeFacet(field));
  case TERMS: return "{\"ops\":" + termFacet(field) + "}";
  case TERMS_FILTERED: return topDocs(WIDE, termFacet(field));
  case ROOT_STATS: return "{\"ops\":" + stats(field) + "}";
  case FILTERED_STATS: return topDocs(WIDE, stats(field));
  case SPARSE_STATS: return topDocs(NARROW, stats(field));
  case SORT:
    return "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":10,\"query\":\"" + std::string(WIDE)
        + "\",\"sort\":\"" + std::string(field) + " desc\",\"fields\":[\"id\"]}}}}";
  case DATE_HISTOGRAM:
    return "{\"ops\":{\"h\":{\"range_facet\":{\"field\":\"" + std::string(field)
        + "\",\"start\":\"2023-11-01\",\"end\":\"2025-01-01\",\"calendar_gap\":{\"n\":1,\"unit\":\"day\"}}}}}";
  }
  return {};
}

void BM_NumericCodec(benchmark::State& state, Case c, std::string_view field) {
  auto& fixture = NumericCodecFixture::get();
  const std::string json = request(c, field);
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.collectionName);
    req->execute(false);
    return req;
  };
  ASSERT_EQ(NumericCodecFixture::numSegments, fixture.reader->segments().size());
  for (auto _ : state) {
    auto req = run();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.SetItemsProcessed((int64_t)state.iterations() * fixture.numDocs);
}

// Column bytes (payload, descriptors, zones and leaf metadata) per value.
void BM_NumericCodecSize(benchmark::State& state, std::string_view field) {
  auto& fixture = NumericCodecFixture::get();
  uint64_t bytes = 0;
  int64_t values = 0;
  for (auto& segment : fixture.reader->segments()) {
    const auto* info = segment.postingsReader().fieldInfo(field);
    ASSERT_NE(nullptr, info);
    bytes += info->numberColumn()->blocksBytes + info->numberColumn()->indexBytes;
    values += info->numValues;
  }
  for (auto _ : state) benchmark::DoNotOptimize(bytes);
  state.counters["bits_per_value"] = 8.0 * (double)bytes / (double)values;
  state.counters["payload_bits_per_value"] = 0;
  uint64_t payload = 0;
  for (auto& segment : fixture.reader->segments()) {
    payload += segment.postingsReader().fieldInfo(field)->numberColumn()->blocksBytes;
  }
  state.counters["payload_bits_per_value"] = 8.0 * (double)payload / (double)values;
}

// Indexing, flush included, and the merge of four such segments, per doc.
void BM_NumericCodecWrite(benchmark::State& state, bool merge) {
  int64_t perSegment = unit_tests ? LuxirTest::scaleTestWork(5000) : 500'000;
  for (auto _ : state) {
    state.PauseTiming();
    CollectionHelper helper("numeric_codec_write_bm");
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(1000);
    DocValues values(4 * perSegment);
    if (merge) {
      for (int64_t s = 0; s < 4; s++) indexSegment(helper, values, s * perSegment, (s + 1) * perSegment);
      state.ResumeTiming();
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    } else {
      state.ResumeTiming();
      indexSegment(helper, values, 0, perSegment);
    }
  }
  state.SetItemsProcessed((int64_t)state.iterations() * (merge ? 4 : 1) * perSegment);
}

#define NUMERIC_CODEC_FIELD(field)                                                           \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodecSize, field, #field)->Iterations(1);                \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_range_count, RANGE_COUNT, #field);        \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_range_facet, RANGE_FACET, #field);        \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_range_facet_filtered, RANGE_FACET_FILTERED, #field); \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_terms, TERMS, #field);                    \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_terms_filtered, TERMS_FILTERED, #field);  \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_root_stats, ROOT_STATS, #field);          \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_filtered_stats, FILTERED_STATS, #field);  \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_sparse_stats, SPARSE_STATS, #field);      \
  LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, field##_sort, SORT, #field);

NUMERIC_CODEC_FIELD(code_i)
NUMERIC_CODEC_FIELD(run_i)
NUMERIC_CODEC_FIELD(day_dt)
NUMERIC_CODEC_FIELD(const_i)
NUMERIC_CODEC_FIELD(rand_i)
LUXIR_BENCHMARK_CAPTURE(BM_NumericCodec, day_dt_date_histogram, DATE_HISTOGRAM, "day_dt");
LUXIR_BENCHMARK_CAPTURE(BM_NumericCodecWrite, index, false)->Unit(benchmark::kMillisecond);
LUXIR_BENCHMARK_CAPTURE(BM_NumericCodecWrite, merge, true)->Unit(benchmark::kMillisecond);

} // namespace
