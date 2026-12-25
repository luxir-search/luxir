// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/ThreadPerf.h"
#include "bench/luxir_bench.h"
#include "test/BenchmarkReadIndex.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

static void BM_NumericShapeLoad(benchmark::State& state, bool scatter, bool mixed, api::DocFormat format,
                                std::string_view name = "numbers") {
  constexpr int32_t numDocs = 32768;
  bool array = name == "numbers";
  CollectionHelper helper("bench_numeric_shapes");
  if (!helper.indexMatchesShape(std::array{numDocs})) {
    helper.clear();
    SchemaBuilder schema;
    auto& field = schema.field("numbers");
    field.type = api::FieldDef::FieldClass::INT;
    field.column = true;
    field.multi = api::FieldDef::MultiMode::ARRAY;
    auto& sparse = schema.field("sparse_i");
    sparse.type = api::FieldDef::FieldClass::INT;
    sparse.column = true;
    schema.set(helper.collection());
    std::vector<Doc> docs;
    docs.reserve(numDocs);
    for (int32_t doc = 0; doc < numDocs; ++doc) {
      auto id = std::format("{:05}", doc);
      auto row = flatdoc("id", id, "cluster_s", doc < 100 ? "yes" : "no",
                         "scatter_s", ((doc * 15739) % numDocs) < 100 ? "yes" : "no",
                         "u10k_i", (int64_t)(doc % 10000), "short_s", id.substr(0, 2), "medium_s", "medium-" + id);
      if (doc % 10 != 9) {
        row.emplace_back("numbers", vec_i(doc, -doc, doc));
        row.emplace_back("sparse_i", (int64_t)doc * 3);
      }
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex index(*writer);
  std::vector<std::string> fields = {std::string(name)};
  if (mixed) fields.insert(fields.end(), {"id", "u10k_i", "short_s", "medium_s"});
  auto request = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery(scatter ? "scatter_s" : "cluster_s", "yes")
        .fields(fields).limit(100).documentFormat(format);
    req->execute(false);
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  auto sample = request(index.reader());
  ASSERT_OK(direct);
  ASSERT_OK(sample);
  auto arrays = [&](const api::DocList& list) {
    std::vector<std::vector<int64_t>> result;
    if (format == api::DocFormat::COLUMNS) {
      for (const auto& row : std::get<api::ArrArrInt>(list.columns.at(std::string(name)).kind).v) {
        result.emplace_back(row.v.begin(), row.v.end());
      }
    } else {
      for (const auto& row : list.docs) {
        auto* entry = row.fields.find(name);
        auto* value = entry ? std::get_if<api::ArrInt>(&(*entry)->kind) : nullptr;
        auto values = value ? value->v : std::span<const int64_t>();
        result.emplace_back(values.begin(), values.end());
      }
    }
    return result;
  };
  ASSERT_EQ(100, direct->docList()->row_count);
  ASSERT_EQ(100, sample->docList()->row_count);
  if (array) {
    auto expected = arrays(*direct->docList());
    ASSERT_EQ(100u, expected.size());
    ASSERT_TRUE(std::ranges::any_of(expected, [](const auto& row) { return row.size() == 3 && row.front() == row.back(); }));
    ASSERT_EQ(expected, arrays(*sample->docList()));
  } else {
    ASSERT_EQ(api::DocFormat::COLUMNS, format);
    auto scalars = [&](const api::DocList& list) {
      const auto& col = std::get<api::ColInt>(list.columns.at(std::string(name)).kind);
      std::vector<std::optional<int64_t>> result;
      result.reserve(col.v.size());
      for (auto value : col.v) result.push_back(value == col.missing_val ? std::nullopt : std::optional(value));
      return result;
    };
    auto expected = scalars(*direct->docList());
    ASSERT_EQ(100u, expected.size());
    ASSERT_TRUE(std::ranges::any_of(expected, [](auto value) { return value.has_value(); }));
    ASSERT_TRUE(std::ranges::any_of(expected, [](auto value) { return !value; }));
    ASSERT_EQ(expected, scalars(*sample->docList()));
  }
#ifdef __linux__
  PerfCounts counts;
  bool active = counts.start();
#endif
  for (auto _ : state) {
    auto req = request(index.reader());
    ASSERT_OK(req);
    ASSERT_EQ(100, req->docList()->row_count);
    benchmark::DoNotOptimize(req->docList());
  }
#ifdef __linux__
  if (active) {
    auto sample = counts.stop();
    if (sample.running) state.counters["instructions/request"] = sample.instructions * sample.scale() / state.iterations();
  }
#endif
  ASSERT_TRUE(index.stayedWarm());
}

using api::DocFormat;
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_clustered_bare_rows, false, false, DocFormat::ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_clustered_bare_cols, false, false, DocFormat::COLUMNS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_scattered_bare_rows, true, false, DocFormat::ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_scattered_bare_cols, true, false, DocFormat::COLUMNS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_clustered_mixed_rows, false, true, DocFormat::ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_clustered_mixed_cols, false, true, DocFormat::COLUMNS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_scattered_mixed_rows, true, true, DocFormat::ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, array_scattered_mixed_cols, true, true, DocFormat::COLUMNS);
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, sparse_clustered_bare_cols, false, false, DocFormat::COLUMNS, "sparse_i");
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, sparse_scattered_bare_cols, true, false, DocFormat::COLUMNS, "sparse_i");
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, sparse_clustered_mixed_cols, false, true, DocFormat::COLUMNS, "sparse_i");
LUXIR_BENCHMARK_CAPTURE(BM_NumericShapeLoad, sparse_scattered_mixed_cols, true, true, DocFormat::COLUMNS, "sparse_i");
