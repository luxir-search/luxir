// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <deque>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "luxir/query/BooleanWeight.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/Collector.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"
#include "test/TopKAssert.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Hits = std::vector<TopDocsCollector::DocScore>;

constexpr int kVocab = 200;

struct TopK {
  Hits hits;
  int64_t visited = 0;
};

class DisMaxFloorForwardingTest : public LuxirTest {
public:
  CollectionHelper helper;
  decltype(helper.getIndexWriter()->snapshots.readers.getReader()) reader;
  std::mt19937 rng{20261109};
  std::deque<std::string> strings;

  std::string token() {
    double u = std::uniform_real_distribution<double>(0.0, 1.0)(rng);
    return "t" + std::to_string((int)std::pow((double)kVocab, u) - 1);
  }

  std::string text(int minTokens, int maxTokens) {
    int n = std::uniform_int_distribution<int>(minTokens, maxTokens)(rng);
    std::string out;
    for (int i = 0; i < n; i++) out += (i ? " " : "") + token();
    return out;
  }

  // Short title, long body, and a field many docs leave out.
  void indexSegment(int docs, int base) {
    std::vector<Doc> batch;
    for (int i = 0; i < docs; i++) {
      std::string id = std::to_string(base + i);
      std::string title = text(1, 4);
      std::string body = text(5, 300);
      bool hasTitle = rng() % 4 != 0;
      bool hasExtra = rng() % 3 == 0;
      if (hasTitle && hasExtra) {
        batch.push_back(flatdoc("id", id, "title_w", title, "body_w", body,
                                "extra_w", text(1, 20)));
      } else if (hasTitle) {
        batch.push_back(flatdoc("id", id, "title_w", title, "body_w", body));
      } else if (hasExtra) {
        batch.push_back(flatdoc("id", id, "body_w", body, "extra_w", text(1, 20)));
      } else {
        batch.push_back(flatdoc("id", id, "body_w", body));
      }
    }
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  }

  void SetUp() override {
    LuxirTest::SetUp();
    int scale = (int)LuxirTest::scaleTestWork(1);
    indexSegment(8000 * scale, 0);
    indexSegment(3000 * scale, 100000);
    indexSegment(500 * scale, 200000);
    reader = helper.getIndexWriter()->snapshots.readers.getReader();
  }

  Query* termQuery(MemPool& pool, const char* field) {
    return pool.make<TermQuery>(field, strings.emplace_back(token()));
  }

  // A random per-field clause: single term, OR of terms, minimum_should_match,
  // conjunction, or required plus optional.
  Query* fieldClause(MemPool& pool, const char* field) {
    auto clause = [&](int n) {
      auto clauses = pool.make_span<Query*>(n);
      for (auto& c : clauses) c = termQuery(pool, field);
      return clauses;
    };
    switch (rng() % 8) {
      case 0: return termQuery(pool, field);
      case 1: return pool.make<BooleanQuery>(std::span<Query*>{}, clause(2),
                                             std::span<Query*>{}, std::span<Query*>{});
      case 2: return pool.make<BooleanQuery>(std::span<Query*>{}, clause(3),
                                             std::span<Query*>{}, std::span<Query*>{});
      case 3: return pool.make<BooleanQuery>(std::span<Query*>{}, clause(4),
                                             std::span<Query*>{}, std::span<Query*>{}, 2);
      case 4: return pool.make<BooleanQuery>(clause(2), std::span<Query*>{},
                                             std::span<Query*>{}, std::span<Query*>{});
      case 5: return pool.make<BooleanQuery>(clause(1), clause(2),
                                             std::span<Query*>{}, std::span<Query*>{});
      case 6: {
        auto terms = pool.make_span<std::string_view>(2);
        auto positions = pool.make_span<int32_t>(2);
        for (int i = 0; i < 2; i++) {
          terms[(size_t)i] = strings.emplace_back(token());
          positions[(size_t)i] = i;
        }
        return pool.make<PhraseQuery>(field, terms, positions);
      }
      default: return pool.make<BooleanQuery>(clause(1), clause(1),
                                              std::span<Query*>{}, std::span<Query*>{});
    }
  }

  Query* randomDisMax(MemPool& pool, float tie) {
    static const char* fields[] = {"title_w", "body_w", "extra_w", "missing_w"};
    int disjuncts = 1 + (int)(rng() % 4);
    auto parts = pool.make_span<Query*>(disjuncts);
    for (int i = 0; i < disjuncts; i++) {
      parts[i] = fieldClause(pool, fields[rng() % 4]);
    }
    return DisMaxQuery::make(pool, parts, tie);
  }

  TopK run(Query& query, int32_t k, bool pruning, bool forward = true) {
    MemPool pool;
    Query::Context context(pool, *reader);
    auto* weight = query.createWeight(context,
        Query::NEED_SCORES | (pruning ? Query::ALLOW_PRUNING : 0));
    TopDocsCollector collector(k);
    TopK out;
    auto segments = context.topReader.segments();
    for (int32_t segnum = 0; segnum < (int32_t)segments.size(); segnum++) {
      auto& segment = segments[segnum];
      auto* supplier = weight->scorerSupplier(pool, segment);
      if (supplier == nullptr) continue;
      auto planContext = supplier->makePlanContext(Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max()));
      planContext.disableClauseFloorForwardingForTests = !forward;
      auto* scorer = supplier->resolve(pool, planContext)->build(pool);
      if (scorer == nullptr) continue;
      DocSet* live = segment.liveDocs() ? &segment.liveDocs()->docset() : nullptr;
      collectTopK(segnum, scorer, live, nullptr, collector, pruning);
      if (auto* dismax = dynamic_cast<BooleanQuery::MaxScoreDisjunctionScorerT<true>*>(scorer)) {
        out.visited += dismax->visited();
      }
    }
    auto sorted = collector.sort();
    out.hits = Hits(sorted.begin(), sorted.end());
    return out;
  }
};

TEST_F(DisMaxFloorForwardingTest, prunedTopKMatchesExhaustive) {
  int iterations = (int)std::min<int64_t>(600, LuxirTest::scaleTestWork(600));
  for (int it = 0; it < iterations; it++) {
    MemPool pool;
    float tie = std::array{0.0f, 0.0f, 0.1f, 0.3f, 0.5f, 0.9f}[rng() % 6];
    Query* query = randomDisMax(pool, tie);
    Query* required[] = {termQuery(pool, "body_w")};
    Query* optional[] = {query};
    switch (rng() % 6) {
      case 0: query = pool.make<BooleanQuery>(required, optional,
                         std::span<Query*>{}, std::span<Query*>{}); break;
      case 1: {
        Query* pair[] = {query, required[0]};
        auto copied = pool.make_span<Query*>(2);
        std::copy(std::begin(pair), std::end(pair), copied.begin());
        query = pool.make<BooleanQuery>(std::span<Query*>{}, copied,
                    std::span<Query*>{}, std::span<Query*>{});
        break;
      }
      case 2: query = pool.make<BooleanQuery>(std::span<Query*>{}, optional,
                         std::span<Query*>{}, required, 1); break;
      case 3: query = pool.make<BooleanQuery>(optional, required,
                         std::span<Query*>{}, std::span<Query*>{}); break;
      case 4: {
        auto* filtered = pool.make<BooleanQuery>(optional, std::span<Query*>{},
                            std::span<Query*>{}, required);
        auto wrapped = pool.make_span<Query*>(1);
        wrapped[0] = filtered;
        query = pool.make<BooleanQuery>(required, wrapped,
                    std::span<Query*>{}, std::span<Query*>{});
        break;
      }
      default: break;
    }
    int32_t k = std::array{1, 3, 10, 50}[rng() % 4];
    TopK exhaustive = run(*query, k, false);
    TopK pruned = run(*query, k, true);
    SCOPED_TRACE(::testing::Message() << "iteration " << it << " tie " << tie);
    assertTopKEquivalent(exhaustive.hits, pruned.hits);
  }
}

// The floor has to reach the per-field disjunctions, whose own MaxScore split
// removes docs that a dis_max split over whole fields cannot.
TEST_F(DisMaxFloorForwardingTest, floorReachesPerFieldDisjuncts) {
  MemPool pool;
  auto fieldQuery = [&](const char* field) -> Query* {
    auto terms = pool.make_span<Query*>(2);
    terms[0] = pool.make<TermQuery>(field, "t0");
    terms[1] = pool.make<TermQuery>(field, "t1");
    return pool.make<BooleanQuery>(std::span<Query*>{}, terms,
                                   std::span<Query*>{}, std::span<Query*>{});
  };
  Query* parts[] = {fieldQuery("title_w"), fieldQuery("body_w")};
  auto* dismax = DisMaxQuery::make(pool, parts, 0.0f);
  TopK off = run(*dismax, 1, true, false);
  TopK on = run(*dismax, 1, true);
  ASSERT_EQ(off.hits.size(), on.hits.size());
  EXPECT_EQ(off.hits[0].doc, on.hits[0].doc);
  EXPECT_LT(on.visited, off.visited);
}

// At positive tie the per-field disjunctions are flattened into one grouped
// MaxScore: the same docs with the same score bits as the unflattened dis_max
// scored exhaustively, while a demoted term no longer has to be visited.
TEST_F(DisMaxFloorForwardingTest, flattenedPositiveTieKeepsScoreBits) {
  struct Unflattened {
    Unflattened() { BooleanQuery::DisjunctionTestFlags::disableDisMaxFlatteningForTests = true; }
    ~Unflattened() { BooleanQuery::DisjunctionTestFlags::disableDisMaxFlatteningForTests = false; }
  };
  int iterations = (int)std::min<int64_t>(300, LuxirTest::scaleTestWork(300));
  for (int it = 0; it < iterations; it++) {
    MemPool pool;
    float tie = std::array{0.1f, 0.3f, 0.7f}[rng() % 3];
    Query* query = randomDisMax(pool, tie);
    int32_t k = std::array{1, 10, 50}[rng() % 3];
    TopK expected;
    {
      Unflattened guard;
      expected = run(*query, k, false);
    }
    SCOPED_TRACE(::testing::Message() << "iteration " << it << " tie " << tie);
    for (bool pruning : {false, true}) {
      TopK actual = run(*query, k, pruning);
      ASSERT_EQ(expected.hits.size(), actual.hits.size());
      for (size_t i = 0; i < expected.hits.size(); i++) {
        EXPECT_EQ(expected.hits[i].doc, actual.hits[i].doc);
        EXPECT_EQ(std::bit_cast<uint32_t>(expected.hits[i].score),
                  std::bit_cast<uint32_t>(actual.hits[i].score));
      }
    }
  }

  MemPool pool;
  auto fieldQuery = [&](const char* field) -> Query* {
    auto terms = pool.make_span<Query*>(3);
    terms[0] = pool.make<TermQuery>(field, "t0");
    terms[1] = pool.make<TermQuery>(field, "t1");
    terms[2] = pool.make<TermQuery>(field, "t60");
    return pool.make<BooleanQuery>(std::span<Query*>{}, terms,
                                   std::span<Query*>{}, std::span<Query*>{});
  };
  Query* parts[] = {fieldQuery("title_w"), fieldQuery("body_w")};
  auto* dismax = DisMaxQuery::make(pool, parts, 0.3f);
  TopK flat = run(*dismax, 1, true);
  TopK nested;
  {
    Unflattened guard;
    nested = run(*dismax, 1, true);
  }
  ASSERT_EQ(1u, flat.hits.size());
  EXPECT_EQ(nested.hits[0].doc, flat.hits[0].doc);
  EXPECT_LT(flat.visited, nested.visited);
}

}  // namespace
