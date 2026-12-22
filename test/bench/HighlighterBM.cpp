// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/search/HighlightFragments.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

static void BM_Highlighter(benchmark::State& state, int kib, int phraseLength) {
  CollectionHelper helper("highlight_bm");
  helper.clear();
  std::string body;
  std::string phrase = "red";
  for (int i = 1; i < phraseLength; ++i) phrase += " red";
  while (body.size() < (size_t)kib * 1024) {
    if (phraseLength > 2 || body.empty() || body.size() % 257 < 7) body += "red ";
    else body += "filler ";
  }
  if (phraseLength == 2) body += "red red";
  std::vector<Doc> docs;
  for (int i = 0; i < 10; ++i) docs.push_back(flatdoc("id", std::to_string(i), "body_w", body));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);

  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    auto& op = req->collection("highlight_bm").topDocs("q").fields({"id"})
        .documentFormat(api::DocFormat::ROWS).limit(10);
    if (phraseLength == 1) op.matchQuery("body_w", "red");
    else op.phraseText("body_w", phrase);
    auto* spec = api::build::allocMessage<api::Highlight>(req->mr);
    if (phraseLength > 2) {
      spec->max_fragments = 100;
      spec->fragment_size = 65536;
    }
    std::get<api::TopDocs>(op.rawOp().kind).highlight = spec;
    req->execute(false);
    ASSERT_OK(req);
    ASSERT_EQ(10, req->docList()->row_count);
    ASSERT_NE(nullptr, req->docList()->docs[0].fields.find("_highlight_"));
  };
  run();
  for (auto _ : state) run();
  state.SetBytesProcessed(state.iterations() * (int64_t)(10 * body.size()));
  state.SetItemsProcessed(state.iterations() * 10);
}

LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_1k, 1, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_10k, 10, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, term_100k, 100, 1);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_1k, 1, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_10k, 10, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, phrase_100k, 100, 2);
LUXIR_BENCHMARK_CAPTURE(BM_Highlighter, dense_long_phrase, 100, 24);

// Dense terms interleaved with phrases longer than the scoring window.
static void BM_HighlighterSelect100(benchmark::State& state) {
  using namespace luxir::highlight;
  std::string text(6000, 'a');
  std::string_view values[] = {text};
  std::vector<Match> matches;
  size_t tf[2] = {};
  for (uint32_t i = 0; i < 3000; ++i) {
    uint32_t unit = i % 13 == 0;
    uint32_t last = std::min(2999u, i + 12 * unit);
    matches.push_back({0, unit, i, last, {2 * i, 2 * last + 1}});
    ++tf[unit];
  }
  RequestControl control;
  std::pmr::unsynchronized_pool_resource scratch;
  Options options{.maxFragments = 100, .size = 30};
  ASSERT_EQ(100u, select(values, matches, tf, 5, options, control, scratch).size());
  for (auto _ : state) {
    auto fragments = select(values, matches, tf, 5, options, control, scratch);
    benchmark::DoNotOptimize(fragments.data());
  }
  state.SetItemsProcessed(state.iterations() * 100);
}

LUXIR_BENCHMARK(BM_HighlighterSelect100);
