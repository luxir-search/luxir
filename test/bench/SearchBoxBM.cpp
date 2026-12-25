// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include <cmath>
#include <format>
#include <memory>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// The requests of one search box: two weighted text fields, top 10, and what a
// page shows beside the hits. A cell is BM_SearchBox/<words>/<operator>/<page>;
// hits against facets is the time the hits of one response wait for the rest.

// Word frequencies follow the rank, from a word in most documents to words in
// a handful. The words the requests use sit at chosen ranks.
class Vocabulary {
  std::vector<std::string> words;
public:
  static constexpr size_t size = 20000;

  Vocabulary() {
    static constexpr std::string_view syllables[] = {
      "ba", "ce", "di", "fo", "gu", "ha", "je", "ki", "lo", "mu", "na", "pe", "ri", "so", "tu", "va",
    };
    static constexpr struct { size_t rank; std::string_view word; } placed[] = {
      {50, "during"}, {60, "world"}, {90, "war"}, {400, "dutch"}, {900, "duke"}, {2000, "dust"}, {5000, "dune"},
    };
    words.resize(size);
    for (size_t i = 0; i < size; ++i) {
      for (size_t rest = i + std::size(syllables); rest > 0; rest /= std::size(syllables)) {
        words[i] += syllables[rest % std::size(syllables)];
      }
    }
    for (auto [rank, word] : placed) words[rank] = word;
  }

  const std::string& draw(SplitMix64& rng) const {
    double u = (double)rng.rint(1 << 30) / (double)(1 << 30);
    return words[(size_t)std::pow((double)size, u) - 1];
  }
};

void addDocs(CollectionHelper& helper, int segments, int docsPerSegment) {
  Vocabulary vocabulary;
  SplitMix64 rng(0x5ea4c4);
  auto text = [&](int64_t count) {
    std::string result;
    for (int64_t i = 0; i < count; ++i) {
      if (i > 0) result += ' ';
      result += vocabulary.draw(rng);
    }
    return result;
  };
  for (int segment = 0; segment < segments; ++segment) {
    CollectionHelper::UpdateBuilder update;
    for (int doc = 0; doc < docsPerSegment; ++doc) {
      // The first document matches every request.
      bool first = segment == 0 && doc == 0;
      auto title = text(2 + rng.rint(5));
      auto body = first ? "world war dune" : text(20 + rng.rint(60));
      auto pick = [&](int64_t value, int64_t count) { return first ? value : rng.rint(count); };
      std::string json = std::format(
          R"({{"id":"{}","title_un":"{}","body_un":"{}","color_s":"color{}","brand_s":"brand{}","size_s":"size{}",)"
          R"("store_s":"store{}","stars_s":"stars{}","year_i":{},"price_f":{}}})",
          segment * docsPerSegment + doc, title, body, pick(3, 12), pick(7, 300), pick(2, 6), rng.rint(40),
          rng.rint(5), 1960 + pick(5, 20), (double)rng.rint(100000) / 100.0);
      bool parsed = false;
      update.addRaw([&](auto& map, auto& arena) { parsed = api::read_json(map, json, arena); });
      ASSERT_TRUE(parsed) << json;
    }
    auto result = helper.submit(update.commit());
    ASSERT_TRUE(result.success) << result.error_message;
    ASSERT_EQ(0, result.total_errors);
  }
}

enum class Page { HITS, COUNT, FACETS, SELECT_1, SELECT_3 };

constexpr std::string_view WEIGHTED = R"("fields":["title_un^3","body_un"],"qualifiers":{"year":{"fields":["year_i"],"filter":true}})";
constexpr std::string_view PLAIN = R"("fields":["title_un","body_un"])";

std::string pageJson(std::string_view collection, std::string_view words, std::string_view settings,
                     std::string_view op, Page page) {
  auto facet = [&](std::string_view field, std::string_view selected = {}) {
    std::string filter = selected.empty() ? "" : std::format(R"(,"selected":["{}"])", selected);
    return std::format(R"("{0}":{{"field_facet":{{"field":"{0}","limit":10{1}}}}})", field, filter);
  };
  std::string rest;
  if (page == Page::COUNT) rest = R"(,"count_limit":-1)";
  if (page >= Page::FACETS) {
    bool one = page >= Page::SELECT_1, three = page == Page::SELECT_3;
    rest = R"json(,"ops":{"low":"min(price_f)","high":"max(price_f)",)json"
        + facet("color_s", one ? "color3" : "") + ',' + facet("brand_s", three ? "brand7" : "") + ','
        + facet("size_s", three ? "size2" : "") + ',' + facet("store_s") + ',' + facet("stars_s") + '}';
  }
  return std::format(
      R"({{"collection":"{}","ops":{{"q":{{"top_docs":{{"limit":10,"get_scores":true,"fields":["id"],"query":)"
      R"({{"simple_query":{{"q":"{}",{},"operator":"{}"}}}}{}}}}}}}}})",
      collection, words, settings, op, rest);
}

void BM_SearchBox(benchmark::State& state, std::string_view words, std::string_view settings,
                  std::string_view op, Page page) {
  TestReadScope reads;
  int segments = 2;
  int docsPerSegment = unit_tests ? 500 : 100000;
  auto collection = std::format("bench_search_box_s{}_d{}", segments, docsPerSegment);
  CollectionHelper helper(collection);
  // Every keystroke asks for something new, so no request may find its own matches or count.
  helper.getIndexWriter()->snapshots.readers.filterCache =
      std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
  if (!helper.indexMatchesShape(std::vector<int32_t>((size_t)segments, docsPerSegment))) {
    ASSERT_NO_FATAL_FAILURE(addDocs(helper, segments, docsPerSegment));
  }
  std::string json = pageJson(collection, words, settings, op, page);
  auto run = [&] {
    auto request = localReq(helper.getSearchEngine());
    bool parsed = api::read_json(request->rawRequest(), json, request->mr);
    if (parsed) request->execute(-2);
    if (!parsed || !request->ok()) state.SkipWithError(parsed ? request->errorMsg() : json);
    return request;
  };
  {
    SkipStatsScope stats;
    auto request = run();
    if (state.skipped()) return;
    state.counters["doc_blocks"] = (double)SkipStats::docBlocksDecoded;
    state.counters["hits"] = (double)request->docList()->row_count;
    ASSERT_GT(request->docList()->row_count, 0) << json;
  }
  for (auto _ : state) benchmark::DoNotOptimize(run()->docList());
}

int registerSearchBox() {
  static constexpr struct { std::string_view name, words, settings = WEIGHTED; } inputs[] = {
    {"common", "world"},
    {"rare", "dune"},
    {"two_common", "world war"},
    {"common_and_prefix", "world du*"},
    {"common_and_filter", "world year:1965"},
    {"two_common_plain", "world war", PLAIN},
  };
  static constexpr struct { std::string_view name; Page page; } pages[] = {
    {"hits", Page::HITS}, {"count", Page::COUNT}, {"facets", Page::FACETS},
    {"select_1", Page::SELECT_1}, {"select_3", Page::SELECT_3},
  };
  for (auto [name, words, settings] : inputs) {
    for (std::string_view op : {"or", "and"}) {
      if (op == "and" && !words.contains(' ')) continue;  // One word is the same query under both.
      for (auto [pageName, page] : pages) {
        benchmark::RegisterBenchmark(std::format("BM_SearchBox/{}/{}/{}", name, op, pageName),
                                     BM_SearchBox, words, settings, op, page)->UseRealTime();
      }
    }
  }
  return 0;
}

[[maybe_unused]] int registered = registerSearchBox();

} // namespace
