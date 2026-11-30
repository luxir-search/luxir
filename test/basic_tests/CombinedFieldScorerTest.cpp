// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// CombinedFieldQuery batch scoring: block fills, candidate scoring and scored
// windows must reproduce per-doc next()/score() exactly, and pruned top-k
// must match exhaustive scoring.

#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"

using namespace luxir;
using namespace luxir::test;

using Mode = api::MultiMatchQuery_::Mode;
using MatchOp = api::Match_::Operator;

namespace {

constexpr int32_t END = PostingsReader::END;

struct Hit {
  int64_t id;
  float score;

  bool operator==(const Hit& rhs) const {
    return id == rhs.id && std::bit_cast<uint32_t>(score) == std::bit_cast<uint32_t>(rhs.score);
  }
};

struct Scored {
  std::vector<int32_t> docs;
  std::vector<float> scores;

  void add(int32_t doc, float score) {
    docs.push_back(doc);
    scores.push_back(score);
  }
};

void expectSame(const Scored& expected, const Scored& actual) {
  ASSERT_EQ(expected.docs, actual.docs);
  for (size_t i = 0; i < expected.docs.size(); i++) {
    ASSERT_EQ(std::bit_cast<uint32_t>(expected.scores[i]), std::bit_cast<uint32_t>(actual.scores[i]))
        << "doc " << expected.docs[i];
  }
}

std::vector<Hit> hits(const api::DocList* docs) {
  std::vector<Hit> out;
  if (docs == nullptr || docs->row_count == 0) return out;
  const auto& ids = std::get<api::ColStr>(docs->columns.at("id").kind).v;
  const auto& scores = std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
  for (size_t i = 0; i < ids.size(); i++) {
    int64_t id = 0;
    std::from_chars(ids[i].data(), ids[i].data() + ids[i].size(), id);
    out.push_back({id, scores[i]});
  }
  return out;
}

class CombinedFieldScorerTest : public LuxirTest {
public:
  CollectionHelper helper{"combined_scorer"};

  // Docs 0..199 of each segment hold "hot" often in short fields, so they
  // fill the top-k early; later docs hold it once in long bodies. Other terms
  // are skewed draws from a small vocab. A quarter of docs have a tag, so
  // tag_w norms are sparse.
  void SetUp() override {
    helper.clear();
    auto iw = helper.getIndexWriter();
    for (int seg = 0; seg < 2; seg++) {
      Inverter& inverter = iw->obtainInverter();
      auto& id = inverter.getIndexHandler("id");
      auto& title = inverter.getIndexHandler("title_w");
      auto& body = inverter.getIndexHandler("body_w");
      auto& tag = inverter.getIndexHandler("tag_w");
      std::string text;
      auto words = [&](SplitMix64& r, int n) {
        for (int t = 0; t < n; t++) {
          text += " w";
          int64_t a = r.rint(300), b = r.rint(300);
          text += std::to_string(std::min(a, b));
        }
      };
      for (int64_t doc = seg * 20000; doc < (seg + 1) * 20000; doc++) {
        SplitMix64 r((uint64_t)doc * 7919);
        bool early = doc % 20000 < 200;
        inverter.startDoc();
        id.index(inverter, std::to_string(doc));
        text = early ? "hot hot" : "";
        words(r, 1 + (int)r.rint(6));
        title.index(inverter, text);
        text = early ? "hot hot hot" : (r.rint(2) == 0 ? "hot" : "");
        words(r, early ? 3 : 40 + (int)r.rint(40));
        body.index(inverter, text);
        if (r.rint(4) == 0) {
          text = "";
          words(r, 1 + (int)r.rint(3));
          tag.index(inverter, text);
        }
        inverter.finishDoc();
      }
      iw->releaseInverter(inverter, true);
    }
    helper.commit();
  }

  std::vector<Hit> run(std::string_view text, bool threeFields, MatchOp op, bool exhaustive) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("combined_scorer").topDocs("q");
    if (threeFields) {
      cur.rawQuery() = qb::multiMatch(cur.mr(), text,
          {{"title_w", 2.0f}, {"body_w", {}}, {"tag_w", 1.5f}}, Mode::COMBINED, op);
    } else {
      cur.rawQuery() = qb::multiMatch(cur.mr(), text, {{"title_w", 2.0f}, {"body_w", {}}},
                                      Mode::COMBINED, op);
    }
    cur.fields({"id"}).limit(20).getScores();
    if (exhaustive) cur.countLimit();
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    return hits(req->docList());
  }

  // Equal scores per rank, and equal ids except within tie groups.
  void expectSameTopK(std::string_view text, bool threeFields, MatchOp op) {
    auto expected = run(text, threeFields, op, true);
    auto actual = run(text, threeFields, op, false);
    ASSERT_EQ(expected.size(), actual.size()) << text;
    ASSERT_FALSE(expected.empty()) << text;
    for (size_t i = 0; i < expected.size(); i++) {
      EXPECT_NEAR(expected[i].score, actual[i].score, 1e-5f * expected[i].score) << text << " rank " << i;
      bool tied = (i > 0 && expected[i - 1].score == expected[i].score)
          || (i + 1 < expected.size() && expected[i + 1].score == expected[i].score);
      if (!tied) {
        EXPECT_EQ(expected[i].id, actual[i].id) << text << " rank " << i;
      }
    }
  }

  // Exact count and top 20 of "hot" restricted to body_w:domainTerm, ranked
  // either under a parent's domain or with a request filter.
  std::pair<int64_t, std::vector<Hit>> runRestricted(std::string_view domainTerm, bool nested) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("combined_scorer");
    OpCursor* cur = nullptr;
    if (nested) {
      auto& parent = req->topDocs("p");
      parent.matchQuery("body_w", domainTerm).limit(0);
      cur = &parent.topDocs("q");
    } else {
      cur = &req->topDocs("q");
    }
    cur->rawQuery() = qb::multiMatch(cur->mr(), "hot", {{"title_w", 2.0f}, {"body_w", {}}},
                                     Mode::COMBINED, MatchOp::OPERATOR_UNSPECIFIED);
    if (!nested) cur->matchFilter("body_w", domainTerm);
    cur->fields({"id"}).limit(20).getScores().countLimit();
    req->execute(false);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    const auto* docs = nested ? req->docList("p")->ops.at("q")->docList() : req->docList();
    return {docs != nullptr && docs->found ? *docs->found : -1, hits(docs)};
  }
};

TEST_F(CombinedFieldScorerTest, prunedTopKMatchesExhaustive) {
  for (bool threeFields : {false, true}) {
    expectSameTopK("hot", threeFields, MatchOp::OPERATOR_UNSPECIFIED);
    expectSameTopK("w3", threeFields, MatchOp::OPERATOR_UNSPECIFIED);
    expectSameTopK("hot w5", threeFields, MatchOp::OPERATOR_UNSPECIFIED);
    expectSameTopK("w1 w40", threeFields, MatchOp::OPERATOR_UNSPECIFIED);
    expectSameTopK("w2 w9 w150", threeFields, MatchOp::OPERATOR_UNSPECIFIED);
    expectSameTopK("hot w2", threeFields, MatchOp::AND);
  }
}

// Pair, single-field and summed norms, flat and sparse. Fills of varying
// count and bound, candidate batches across the 128-doc boundary with misses
// and seeded scores, and scored windows under each filter kind all reproduce
// per-doc scoring bit for bit.
TEST_F(CombinedFieldScorerTest, batchScoringMatchesPerDocScoring) {
  using Term = CombinedFieldQuery::Term;
  std::string_view fields[] = {"title_w", "body_w", "tag_w"};
  float weights[] = {2.0f, 1.0f, 1.5f};
  Term pair[] = {{0, "hot"}, {1, "hot"}};
  Term three[] = {{0, "w3"}, {1, "w3"}, {2, "w3"}};
  Term synonyms[] = {{0, "w3"}, {0, "w4", 0.5f}};
  CombinedFieldQuery queries[] = {
    {std::span(fields, 2), std::span(weights, 2), pair},
    {fields, weights, three},
    {std::span(fields, 1), std::span(weights, 1), synonyms},
  };
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto& threshold = CombinedFieldQuery::pairTableMinEvaluationsForTests;
  auto restore = scope_guard([&threshold, saved = threshold] { threshold = saved; });
  for (int64_t pairThreshold : {std::numeric_limits<int64_t>::max(), int64_t{0}}) {
    threshold = pairThreshold;
    for (auto& query : queries) {
      MemPool pool;
      Query::Context context(pool, *reader);
      auto* weight = query.createWeight(context, Query::NEED_SCORES);
      for (auto& segment : context.topReader.segments()) {
        SCOPED_TRACE(::testing::Message() << query.getTerms()[1].text << " threshold "
                                          << pairThreshold << " segment " << segment.ord);
        Scored oracle;
        auto* scorer = weight->createScorer(pool, segment);
        for (int32_t doc = scorer->next(); doc != END; doc = scorer->next()) oracle.add(doc, scorer->score());
        ASSERT_GT(oracle.docs.size(), 400u);

        // Fills alternate count- and bound-limited calls; each leaves the
        // cursor on the first unfilled match.
        Scored filled;
        scorer = weight->createScorer(pool, segment);
        int32_t blockDocs[300];
        float blockScores[300];
        for (int32_t call = 0; filled.docs.size() < oracle.docs.size(); call++) {
          int32_t count = std::array{1, 7, 128, 300}[call % 4];
          size_t boundAt = std::min(filled.docs.size() + 50, oracle.docs.size() - 1);
          int32_t upTo = call % 3 == 0 ? oracle.docs[boundAt] : END;
          int32_t n = scorer->fillScoreBlock(blockDocs, blockScores, count, upTo);
          for (int32_t i = 0; i < n; i++) filled.add(blockDocs[i], blockScores[i]);
          size_t at = filled.docs.size();
          ASSERT_LE(at, oracle.docs.size());
          ASSERT_EQ(at < oracle.docs.size() ? oracle.docs[at] : END, scorer->docId());
        }
        expectSame(oracle, filled);

        // Candidates: the first 400 matches with a miss after every third,
        // in two calls split past the first 128-doc batch.
        std::vector<int32_t> candidates;
        std::vector<float> seeds;
        for (size_t i = 0; i < 400; i++) {
          candidates.push_back(oracle.docs[i]);
          if (i % 3 == 0 && oracle.docs[i] + 1 < oracle.docs[i + 1]) candidates.push_back(oracle.docs[i] + 1);
        }
        for (size_t i = 0; i < candidates.size(); i++) seeds.push_back(0.25f * (float)(i % 5 + 1));
        for (bool required : {true, false}) {
          Scored expected;
          for (size_t i = 0; i < candidates.size(); i++) {
            auto it = std::ranges::lower_bound(oracle.docs, candidates[i]);
            bool match = it != oracle.docs.end() && *it == candidates[i];
            float score = match ? seeds[i] + oracle.scores[(size_t)(it - oracle.docs.begin())] : seeds[i];
            if (match || !required) expected.add(candidates[i], score);
          }
          scorer = weight->createScorer(pool, segment);
          auto docs = candidates;
          auto scores = seeds;
          int32_t split = 130;
          int32_t size = (int32_t)docs.size();
          int32_t first = scorer->applyToCandidates(docs.data(), scores.data(), split, required);
          int32_t second = scorer->applyToCandidates(docs.data() + split, scores.data() + split,
                                                     size - split, required);
          Scored actual;
          for (int32_t i = 0; i < first; i++) actual.add(docs[i], scores[i]);
          for (int32_t i = 0; i < second; i++) actual.add(docs[split + i], scores[split + i]);
          SCOPED_TRACE(required ? "required" : "optional");
          expectSame(expected, actual);
        }

        // Scored windows over two bounded ranges: the first ends in END and
        // the second resumes at its bound.
        using Supplier = Query::ScorerSupplier;
        auto* supplier = weight->scorerSupplier(pool, segment);
        EXPECT_EQ(Supplier::BulkAnswer::YES, supplier->planBulk(Supplier::BulkUse::SCORED_WINDOWS, {}).available);
        EXPECT_EQ(Supplier::BulkAnswer::NO, supplier->planBulk(Supplier::BulkUse::COUNT_WINDOWS, {}).available);
        int32_t maxDoc = segment.maxDoc();
        std::vector<int32_t> everyThird;
        for (int32_t doc = 0; doc < maxDoc; doc += 3) everyThird.push_back(doc);
        ArrDocSet array(std::move(everyThird));
        RAMBitDocSet bitset(maxDoc);
        for (int32_t doc = 0; doc < maxDoc; doc += 2) bitset.mutableBits().set(doc);
        auto sorted = oracle.scores;
        std::ranges::sort(sorted);
        float median = sorted[sorted.size() / 2];
        for (DocSet* filter : {(DocSet*)nullptr, (DocSet*)&array, (DocSet*)&bitset}) {
          for (float floor : {std::numeric_limits<float>::lowest(), median}) {
            Scored expected;
            for (size_t i = 0; i < oracle.docs.size(); i++) {
              if ((filter == nullptr || filter->get(oracle.docs[i])) && oracle.scores[i] >= floor) {
                expected.add(oracle.docs[i], oracle.scores[i]);
              }
            }
            Scored actual;
            ScoreBlockBulkScorer bulk(pool, weight->createScorer(pool, segment), maxDoc);
            for (auto [min, max] : {std::pair(0, maxDoc / 3), std::pair(maxDoc / 3, END)}) {
              for (int32_t at = min; at != END;) {
                ScoreWindow window;
                at = bulk.scoreNextWindow(window, filter, at, max, floor);
                for (int32_t i = 0; i < window.size; i++) actual.add(window.docs[(size_t)i], window.scores[(size_t)i]);
              }
            }
            SCOPED_TRACE(::testing::Message() << "filter " << (filter ? (int)filter->type : -1)
                                              << " floor " << floor);
            expectSame(expected, actual);
          }
        }

        // The probed fill, and the protocol default it overrides.
        for (bool overridden : {true, false}) {
          Scored expected;
          for (size_t i = 0; i < oracle.docs.size(); i++) {
            if (bitset.get(oracle.docs[i])) expected.add(oracle.docs[i], oracle.scores[i]);
          }
          Scored actual;
          scorer = weight->createScorer(pool, segment);
          DocSetProbe accepted(&bitset);
          auto fill = [&] {
            return overridden
                ? scorer->fillAcceptedScoreBlock(blockDocs, blockScores, 300, END, accepted)
                : scorer->Query::Scorer::fillAcceptedScoreBlock(blockDocs, blockScores, 300, END, accepted);
          };
          for (int32_t n; (n = fill()) > 0;) {
            for (int32_t i = 0; i < n; i++) actual.add(blockDocs[i], blockScores[i]);
          }
          SCOPED_TRACE(overridden ? "probed fill" : "default probed fill");
          expectSame(expected, actual);
        }
      }
    }
  }
}

// A parent's domain reaches the scored windows as the collector filter: a
// rare term's as an array, a common term's as a bitset. A request filter
// becomes a Boolean filter clause, which ranks by pull. Both give the same
// exact count, ids and scores, without the deleted docs.
TEST_F(CombinedFieldScorerTest, domainFilteredWindowsMatchPullRanking) {
  for (std::string_view domainTerm : {"w295", "w10"}) {
    SkipStatsScope stats;
    auto [found, top] = runRestricted(domainTerm, true);
    ASSERT_GE(top.size(), 3u) << domainTerm;
    bool array = domainTerm == "w295";
    EXPECT_GT(array ? SkipStats::scoreBlockArrayWindows : SkipStats::scoreBlockProbeWindows, 0) << domainTerm;
    EXPECT_EQ(0, array ? SkipStats::scoreBlockProbeWindows : SkipStats::scoreBlockArrayWindows) << domainTerm;
    std::vector<std::string> deleted = {std::to_string(top[0].id), std::to_string(top[2].id)};
    helper.deleteByIds(deleted, UpdateMessage::COMMIT);
    auto nested = runRestricted(domainTerm, true);
    auto filtered = runRestricted(domainTerm, false);
    EXPECT_EQ(found - 2, nested.first) << domainTerm;
    EXPECT_EQ(filtered, nested) << domainTerm;
    for (const auto& hit : nested.second) {
      EXPECT_TRUE(hit.id != top[0].id && hit.id != top[2].id) << domainTerm;
    }
  }
}

}  // namespace
