// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// What a rerank stage adds to a cheap search. "none" and "fusion" have no
// stage, for comparing builds with and without the hook.

#include "bench/luxir_bench.h"
#include "luxir/server/LuxirNode.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int32_t DIMS = 768;

struct Fixture {
  std::unique_ptr<LuxirNode> node;
  std::string vector = "[";  // a query vector

  Fixture() {
    LuxirConfig config;
    config.store.backend = "ram";
    node = std::make_unique<LuxirNode>(config);
    CollectionHelper helper(*node, "main");
    SchemaBuilder b;
    auto& f = b.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = DIMS;
    f.metric = api::VectorMetric::COSINE;
    b.set(helper.collection());
    SplitMix64 rng(42);
    int64_t docs = luxir::unit_tests ? 200 : 20'000;
    std::vector<Doc> batch;
    for (int64_t id = 0; id < docs; id++) {
      std::vector<float> v(DIMS);
      for (auto& x : v) x = (float)(rng() % 2001) / 1000.0f - 1.0f;
      batch.push_back(flatdoc("id", std::to_string(id), "body_w", rng() % 4 ? "common" : "common rare",
                              "rank_i", (int64_t)(rng() % 1000), "emb_v", v));
      if (batch.size() == 500) { helper.indexAll(batch); batch.clear(); }
    }
    helper.indexAll(batch, UpdateMessage::COMMIT);
    for (int i = 0; i < DIMS; i++) vector += (i ? "," : "") + std::to_string((double)(rng() % 2001) / 1000.0 - 1.0);
    vector += "]";
  }

  static Fixture& get() { static Fixture fixture; return fixture; }
};

void BM_Rerank(benchmark::State& state, std::string_view kind) {
  auto& fixture = Fixture::get();
  std::string stage, json = R"({"query":"body_w:rare","limit":10,"fields":["id"])";
  if (kind == "vector") stage = R"("vector":{"field":"emb_v","query":)" + fixture.vector + "}";
  if (kind == "query") stage = R"J("query":"body_w:(common rare)","combine":"score + def(_rerank, 0)")J";
  if (kind == "phrase") stage = R"J("phrase":{"text":"common rare","fields":["body_w"]},"combine":"score + def(_rerank, 0)")J";
  if (kind == "expr") stage = R"J("expr":"normalize(score) + 0.1 * normalize(rank_i)")J";
  if (kind == "mmr") stage = R"("example_mmr":{"field":"emb_v","lambda":0.5,"k":20})";
  if (!stage.empty()) json += R"(,"rerank":[{)" + stage + R"(,"window":)" + std::to_string(state.range(0)) + "}]";
  json += "}";
  if (kind == "fusion") {
    json = R"({"ops":{"q":{"fusion":{"rrf":{},"limit":10,"fields":["id"],"sources":{
        "a":{"query":"body_w:rare","limit":50},"b":{"query":"body_w:common","limit":50}}}}}})";
  }
  for (auto _ : state) {
    auto req = localReq(fixture.node->getSearchEngine());
    api::read_json(req->rawRequest(), api::build::arenaStr(req->mr, json), req->mr);
    req->execute(-2);
    if (!req->ok()) { state.SkipWithError(req->errorMsg()); return; }
  }
}
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, none, "none")->Arg(0);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, fusion, "fusion")->Arg(0);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, vector, "vector")->Arg(100)->Arg(1000);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, query, "query")->Arg(100)->Arg(1000);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, phrase, "phrase")->Arg(100)->Arg(1000);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, expr, "expr")->Arg(100)->Arg(1000);
LUXIR_BENCHMARK_CAPTURE(BM_Rerank, mmr, "mmr")->Arg(100)->Arg(1000);

} // namespace
