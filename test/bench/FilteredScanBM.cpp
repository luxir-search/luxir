// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <memory>

#include "bench/luxir_bench.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
namespace build = luxir::api::build;

namespace {

std::vector<float> randomVector(uint64_t seed, int32_t dims) {
  SplitMix64 random(seed * 0x9e3779b97f4a7c15ULL + 1);
  std::vector<float> vector((size_t)dims);
  for (auto& value : vector) value = (float)((int32_t)random.rint((uint64_t)2001) - 1000) / 1000.0f;
  return vector;
}

// One flat segment in files, opened directly (mapped) and as cached images.
// part_s has a doc in p<permille> with that probability, independent of the
// vectors.
struct Corpus {
  static constexpr int32_t DIMS = 128;
  int32_t size = unit_tests ? 2000 : 1'000'000;
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-filtered-scan-" + newUuid());
  std::unique_ptr<LuxirNode> nodes[2];

  LuxirConfig config(bool cached) const {
    LuxirConfig config;
    config.store.backend = "fs";
    config.store.data_dir = path.string();
    if (cached) {
      config.store.layers = {"cache"};
      config.store.options = {{"cache", {{"bytes", "2GiB"}, {"headroom", "false"}}}};
    }
    return config;
  }

  Corpus() {
    SearchOverridesGuard saved(VectorIndexBuilder::ivfBuildThresholdScanCost);
    VectorIndexBuilder::ivfBuildThresholdScanCost = std::numeric_limits<int64_t>::max();
    LuxirNode writer(config(false));
    CollectionHelper helper(writer, "main");
    SchemaBuilder schema;
    auto& field = schema.templ("_v");
    field.type = api::FieldDef::FieldClass::VECTOR;
    field.column = true;
    field.dims = DIMS;
    field.metric = api::VectorMetric::IP;
    schema.set(helper.collection());
    std::vector<Doc> docs;
    for (int32_t i = 0; i < size; i++) {
      uint64_t draw = SplitMix64((uint64_t)i).rint((uint64_t)1000);
      docs.push_back(flatdoc("id", std::to_string(i), "a_v", randomVector((uint64_t)i, DIMS),
                             "p120_s", draw < 120 ? "y" : "n", "p20_s", draw < 20 ? "y" : "n",
                             "p400_s", draw < 400 ? "y" : "n", "p2_s", draw < 2 ? "y" : "n"));
      if (docs.size() == 1000 || i + 1 == size) {
        helper.indexAll(docs);
        docs.clear();
      }
    }
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    EXPECT_TRUE(helper.submit(merge).success);
  }
  ~Corpus() {
    for (auto& node : nodes) node.reset();
    std::filesystem::remove_all(path);
  }

  LuxirNode& node(bool cached) {
    auto& node = nodes[cached];
    if (!node) {
      nodes[!cached].reset();
      node = std::make_unique<LuxirNode>(config(cached));
    }
    return *node;
  }
};

} // namespace

// Exact kNN over the docs a filter keeps, on resident data, one thread.
static void BM_FilteredScan(benchmark::State& state) {
  TestReadScope reads;
  static std::unique_ptr<Corpus> corpus;
  if (!corpus) corpus = std::make_unique<Corpus>();
  bool cached = state.range(0) != 0;
  auto& node = corpus->node(cached);
  std::string field = std::format("p{}_s", state.range(1));
  uint64_t queries = 0;
  auto run = [&] {
    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.countLimit().fields({"id"});
    cur.rawQuery() = qb::knn(cur.mr(), "a_v", randomVector(1'000'000'000 + queries++ % 16, Corpus::DIMS), 10, 0, true, 0, 0.0f);
    auto& topDocs = std::get<api::TopDocs>(cur.rawOp().kind);
    api::Filter* filter = build::allocArray(topDocs.filter, 1, cur.mr());
    auto* query = (api::Query*)cur.mr().allocate(sizeof(api::Query), alignof(api::Query));
    new (query) api::Query(qb::match(cur.mr(), field, "y"));
    filter[0].query = query;
    req->execute(1);
    if (!req->ok()) throw std::runtime_error(req->errorMsg());
    return req->docList("q")->found.value_or(-1);
  };
  KnnQuery::Stats stats;
  KnnQuery::statsForTests = &stats;
  run();
  KnnQuery::statsForTests = nullptr;
  for (int i = 0; i < 3; i++) run();
  for (auto _ : state) benchmark::DoNotOptimize(run());
  state.counters["scored"] = (double)stats.vectorsScored.load();
}

LUXIR_BENCHMARK(BM_FilteredScan)->ArgNames({"cached", "permille"})
    ->ArgsProduct({{0, 1}, {2, 20, 120, 400}})->UseRealTime()->Unit(benchmark::kMillisecond);
