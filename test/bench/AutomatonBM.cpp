// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include <benchmark/benchmark.h>

#include <random>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/reader/BruteDfaTermsEnum.h"
#include "luxir/query/QueryBuilder.h"
#include "luxir/reader/DfaIntersectEnum.h"
#include "luxir/search/FilterCache.h"
#include "luxir/util/automaton/RegExpParser.h"
#include "luxir/util/automaton/RequiredLiteral.h"
#include "luxir/util/automaton/WildcardCompiler.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::automaton;
using namespace luxir::test;

namespace {

class AutomatonBenchIndex {
  TestIndex index;
  TestField field{index, "value_s"};

public:
  AutomatonBenchIndex() {
    field.startIndexing();
    int32_t count = unit_tests ? 2'000 : 200'000;
    for (int32_t i = 0; i < count; i++) {
      std::string term = i % 19 == 0 ? "match_" : "noise_";
      term += (char)('a' + i % 26);
      term += std::to_string(i);
      term += i % 7 == 0 ? "_end" : "_tail";
      field.add(i, term);
    }
    index.flush();
    field.startReading();
  }

  TestIndex& getIndex() { return index; }
  TestField& getField() { return field; }
};

AutomatonBenchIndex& benchIndex() {
  static AutomatonBenchIndex fixture;
  return fixture;
}

template <typename Enum>
int32_t count(Enum& terms) {
  int32_t result = 0;
  while (terms.next()) result++;
  return result;
}

void BM_AutomatonEnum(benchmark::State& state, std::string_view pattern, bool regex, bool brute) {
  luxir::test::TestReadScope reads;
  Budget budget(10'000'000);
  ByteDfa dfa = regex ? compileRegex(pattern, budget) : compileWildcard(pattern, budget);
  auto& fixture = benchIndex();
  auto* segment = fixture.getField().currentSegment();
  int32_t matched = 0;
  for (auto _ : state) {
    auto guard = fixture.getIndex().pool.rewindScopeGuard();
    TermsEnum source(guard.pool(), segment->postingsReader(), fixture.getField().fieldInfo());
    if (brute) {
      BruteDfaTermsEnum terms(source, dfa.view());
      matched = count(terms);
    } else {
      auto view = dfa.view();
      auto [prefix, initialState] = view.commonPrefixAndState();
      std::string commonSuffix = dfa.commonSuffix();
      DfaScanPlan plan{prefix, commonSuffix, initialState};
      DfaIntersectEnum terms(guard.pool(), source, view, plan);
      matched = count(terms);
    }
    benchmark::DoNotOptimize(matched);
  }
  state.counters["matches"] = matched;
}

// Worst cases for the literal test, on terms of over 200 bytes. Args: case,
// whether to test for the literal.
void BM_LiteralStress(benchmark::State& state) {
  struct Case {
    TestIndex index;
    TestField field{index, "value_s"};
    ByteDfa dfa;

    Case(bool regex, const char* pattern, std::string (*term)(int32_t)) {
      Budget budget(10'000'000);
      dfa = regex ? compileRegex(pattern, budget) : compileWildcard(pattern, budget);
      field.startIndexing();
      int32_t count = unit_tests ? 1'000 : 50'000;
      for (int32_t i = 0; i < count; i++) field.add(i, term(i));
      index.flush();
      field.startReading();
    }
  };
  // No term gets past the class before the slash, so none is in a linear range.
  static Case sparse(true, "[0-9a-z]+/.*abc.*",
                     [](int32_t i) { return std::string(200, 'a') + std::to_string(i); });
  // Almost every offset passes the first and last byte test.
  static Case zeros(false, "*000000000000000010000000*",
                    [](int32_t i) { return std::to_string(100'000 + i) + std::string(200, '0'); });
  luxir::test::TestReadScope reads;
  Case& test = state.range(0) == 0 ? sparse : zeros;
  auto* segment = test.field.currentSegment();
  auto view = test.dfa.view();
  auto [prefix, initialState] = view.commonPrefixAndState();
  std::string commonSuffix = test.dfa.commonSuffix();
  DfaScanPlan plan{prefix, commonSuffix, initialState};
  RequiredLiteral literal;
  if (state.range(1)) {
    literal = requiredLiteral(view, initialState, commonSuffix);
    plan.literal = literal.bytes;
    plan.literalDecides = literal.decides;
    plan.denseStates = literal.dense;
  }
  int32_t matched = 0;
  for (auto _ : state) {
    auto guard = test.index.pool.rewindScopeGuard();
    TermsEnum source(guard.pool(), segment->postingsReader(), test.field.fieldInfo());
    DfaIntersectEnum terms(guard.pool(), source, view, plan);
    matched = count(terms);
    benchmark::DoNotOptimize(matched);
  }
  state.SetLabel(state.range(0) == 0 ? "sparse shared prefix" : "zeros");
  state.counters["matches"] = matched;
}

// Patterns over two dictionaries of unique terms: URLs, which share long
// prefixes with the term before them, and random hex ids, which do not.
struct PatternCase {
  const char* field;
  bool regex;
  const char* pattern;
  bool caseInsensitive = false;
};

constexpr PatternCase PATTERN_CASES[] = {
  {"url_s", false, "*timeout*"},      // rare literal
  {"url_s", false, "*zzzyx*"},        // absent
  {"url_s", false, "*checkout*"},     // common
  {"url_s", false, "*e*"},            // in every term
  {"url_s", false, "*q*"},            // one byte, absent
  {"url_s", false, "*42*"},
  {"url_s", false, "*404*"},
  {"url_s", true, ".*timeout.*"},
  {"url_s", true, ".*zzzyx.*"},
  {"url_s", true, ".*checkout.*"},
  {"url_s", true, ".*checkout/[0-9]*77[0-9]*"},
  {"url_s", true, ".*order[a-z]*/[0-9]+"},
  {"url_s", true, ".*(payment|orders)/9.*"},
  {"url_s", true, ".*(payment|search).*"},  // only one byte is required
  {"url_s", true, ".*(api|order).*"},       // no required literal
  {"url_s", false, "*TimeOut*", true},      // none that folds
  {"url_s", false, "*Checkout/77*", true},  // the part without case
  {"url_s", true, "[a-h].*/timeout.*"},
  {"url_s", false, "https:*timeout*"},
  {"url_s", false, "*checkout*7*"},
  {"url_s", false, "*timeout"},       // suffix
  {"url_s", false, "*checkout*7"},
  {"url_s", false, "https://shop.example.com/api/*"},
  {"hex_s", false, "*deadbeef*"},
  {"hex_s", false, "*abc*"},
  {"hex_s", false, "*ab*"},
  {"hex_s", false, "*a*"},
  {"hex_s", false, "*z*"},
  {"hex_s", true, ".*deadbeef.*"},
  {"hex_s", true, ".*abc.*"},
  {"hex_s", true, ".*(abc|def).*"},   // no required literal
  {"hex_s", true, ".*a.*b.*c.*"},
  {"hex_s", true, "[0-9]+abc.*"},     // jumps over most of the dictionary
  {"hex_s", true, "[0-4]+a[0-9]*b.*"},
  {"hex_s", true, "[0-9a-f]{8}dead.*"},
  {"hex_s", false, "????dead*"},
  {"hex_s", false, "ab*cd*"},
  {"hex_s", false, "*abc"},
  {"hex_s", false, "abc*"},
};

std::vector<Doc> patternDocs(int32_t count) {
  constexpr std::string_view parts[] = {"checkout", "payment", "orders", "search", "assets", "images",
                                        "static", "api", "v2", "users", "session", "report"};
  std::mt19937 rng(7);
  std::vector<Doc> docs;
  for (int32_t i = 0; i < count; i++) {
    std::string url = "https://shop.example.com/";
    for (int32_t k = 0; k < 3; k++) {
      url += parts[rng() % std::size(parts)];
      url += '/';
    }
    url += std::to_string(rng() % 100'000'000);
    if (rng() % 5000 == 0) url += "/timeout";
    std::string hex;
    for (int32_t k = 0; k < 32; k++) hex += "0123456789abcdef"[rng() % 16];
    docs.push_back(flatdoc("id", std::to_string(i), "url_s", url, "hex_s", hex));
  }
  return docs;
}

class PatternBenchIndex {
  CollectionHelper helper;

public:
  PatternBenchIndex(const std::string& name, int32_t count) : helper(name) {
    helper.clear();
    helper.indexAll(patternDocs(count), UpdateMessage::COMMIT);
  }

  CollectionHelper& collection() { return helper; }
};

// Args: pattern, dictionary size (0 small, 1 large).
CollectionHelper& patternCollection(bool large) {
  if (large) {
    static PatternBenchIndex index("pattern_bm_large", unit_tests ? 2'000 : 500'000);
    return index.collection();
  }
  static PatternBenchIndex index("pattern_bm_small", unit_tests ? 500 : 5'000);
  return index.collection();
}

// The dictionary walk alone: the terms the query expands to.
void BM_PatternTerms(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  const PatternCase& test = PATTERN_CASES[state.range(0)];
  auto& helper = patternCollection(state.range(1));
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto schema = helper.collection().getSchema();
  MemPool pool;
  Query::Context context(pool, *reader);
  auto* fields = context.getCachedFieldInfo(test.field);
  QueryBuilder builder(pool, *schema, CoerceContext{});
  Query* query = test.regex ? builder.createRegexQuery(test.field, test.pattern, test.caseInsensitive)
                            : builder.createWildcardQuery(test.field, test.pattern, test.caseInsensitive);
  auto* multiTerm = dynamic_cast<MultiTermQuery*>(query);
  int64_t matched = 0;
  for (auto _ : state) {
    matched = 0;
    for (auto& segment : reader->segments()) {
      auto guard = pool.rewindScopeGuard();
      TermsEnum source(pool, segment.postingsReader(), *fields->segInfos.at(segment));
      auto* terms = multiTerm->createFilteredEnum(pool, source);
      while (terms->next()) matched++;
    }
    benchmark::DoNotOptimize(matched);
  }
  state.SetLabel(std::string(test.field) + " " + test.pattern + (test.caseInsensitive ? " (any case)" : ""));
  state.counters["matches"] = (double)matched;
}

// A whole exact-count request.
void BM_PatternQuery(benchmark::State& state) {
  const PatternCase& test = PATTERN_CASES[state.range(0)];
  auto& helper = patternCollection(state.range(1));
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::string expr = std::string(test.regex ? "regex('" : "wildcard('") + test.pattern
      + "', field=" + test.field + (test.caseInsensitive ? ", case_insensitive=true)" : ")");
  int64_t matched = 0;
  for (auto _ : state) {
    if (auto* cache = reader->filterCache()) {
      cache->clear();
      cache->resetAdmission();
    }
    auto req = localReq(helper.getSearchEngine());
    req->collection(state.range(1) ? "pattern_bm_large" : "pattern_bm_small").topDocs("q").exprQuery(expr).limit(10).countLimit(-1);
    req->execute(false);
    if (!req->ok()) {
      state.SkipWithError("request failed: " + std::string(req->errorCode()));
      return;
    }
    matched = req->docList("q")->found.value_or(-1);
  }
  state.SetLabel(expr);
  state.counters["matches"] = (double)matched;
}

} // namespace

LUXIR_BENCHMARK(BM_LiteralStress)->ArgsProduct({{0, 1}, {0, 1}})->Unit(benchmark::kMicrosecond);
LUXIR_BENCHMARK(BM_PatternTerms)
    ->ArgsProduct({benchmark::CreateDenseRange(0, (int64_t)std::size(PATTERN_CASES) - 1, 1), {0, 1}})
    ->Unit(benchmark::kMicrosecond);
LUXIR_BENCHMARK(BM_PatternQuery)
    ->ArgsProduct({benchmark::CreateDenseRange(0, (int64_t)std::size(PATTERN_CASES) - 1, 1), {0, 1}})
    ->Unit(benchmark::kMicrosecond);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_trailing_smart, "match_*", false, false);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_trailing_brute, "match_*", false, true);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_mid_smart, "match_*_end", false, false);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_mid_brute, "match_*_end", false, true);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_leading_smart, "*_end", false, false);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, wildcard_leading_brute, "*_end", false, true);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, regex_alternation_smart, "(match|noise)_[a-m].*", true, false);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, regex_alternation_brute, "(match|noise)_[a-m].*", true, true);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, regex_repeat_smart, "match_[a-z][0-9]{1,4}_end", true, false);
LUXIR_BENCHMARK_CAPTURE(BM_AutomatonEnum, regex_repeat_brute, "match_[a-z][0-9]{1,4}_end", true, true);
