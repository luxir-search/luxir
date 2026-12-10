// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Every top-k route ranks by the same score bits, so exactly tied scores break
// by (seg, docid) alike: exact count, bounded count, no count, any fan-out.

#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class TieOrderTest : public LuxirTest {
public:
  CollectionHelper helper{"ties"};

  // Four segments of docs drawn from 1500 contents, so each content (and its
  // score) repeats across segments. Skewed term draws make pruned and
  // exhaustive sums round differently for many docs.
  void SetUp() override {
    helper.clear();
    auto iw = helper.getIndexWriter();
    for (int seg = 0; seg < 4; seg++) {
      Inverter& inverter = iw->obtainInverter();
      auto& id = inverter.getIndexHandler("id");
      auto& title = inverter.getIndexHandler("title_w");
      auto& body = inverter.getIndexHandler("body_w");
      for (int doc = seg * 5000; doc < (seg + 1) * 5000; doc++) {
        SplitMix64 r((uint64_t) (doc % 1500) * 7919 + 1);
        auto words = [&](int n) {
          std::string text;
          for (int t = 0; t < n; t++) {
            text += " w" + std::to_string(std::min(r.rint(60), r.rint(60)));
          }
          return text;
        };
        inverter.startDoc();
        id.index(inverter, std::to_string(doc));
        title.index(inverter, words(2 + (int) r.rint(6)));
        body.index(inverter, words(10 + (int) r.rint(60)));
        inverter.finishDoc();
      }
      iw->releaseInverter(inverter, true);
    }
    helper.commit();
  }

  std::vector<std::pair<std::string, float>> run(std::string_view q,
                                                 std::optional<int64_t> countLimit,
                                                 int32_t maxParallel) {
    auto req = localReq(helper.getSearchEngine());
    auto& cur = req->collection("ties").topDocs("q");
    cur.exprQuery(q).fields({"id"}).limit(100).getScores();
    if (countLimit) cur.countLimit(*countLimit);
    req->execute(maxParallel);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::pair<std::string, float>> hits;
    const auto* docs = req->docList();
    if (docs == nullptr) return hits;
    const auto& ids = std::get<api::ColStr>(docs->columns.at("id").kind).v;
    const auto& scores = std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); i++) hits.emplace_back(std::string(ids[i]), scores[i]);
    return hits;
  }
};

TEST_F(TieOrderTest, everyRouteRanksTiesAlike) {
  for (std::string_view q : {"match(w1 w5 w9 w20 w33 w47, field=body_w)",
                             "multi_match(w2 w7 w30 w44, fields=[title_w, body_w], mode=per_field, tie=0)",
                             "dis_max(queries=[match(w3 w11 w25, field=title_w), match(w3 w11 w25 w40, field=body_w)])",
                             // A repeated term is one boosted clause.
                             "match(w1 w1 w1 w4 w8 w15 w27 w39, field=body_w)",
                             // Enough clauses for the shared-row window fill.
                             "match(w0 w2 w4 w6 w8 w10 w12 w14 w16 w18 w20 w22 w24 w26 w28 w30 w32, field=body_w)"}) {
    // The first, cold run takes the exact-count composition.
    auto expected = run(q, -1, 1);
    ASSERT_EQ(100u, expected.size());
    for (std::optional<int64_t> countLimit : {std::optional<int64_t>(-1), std::optional<int64_t>(10000),
                                              std::optional<int64_t>(0), std::optional<int64_t>()}) {
      for (int32_t maxParallel : {0, -1, 1}) {
        EXPECT_EQ(expected, run(q, countLimit, maxParallel))
            << q << " count_limit " << (countLimit ? std::to_string(*countLimit) : "absent")
            << " max_parallel " << maxParallel;
      }
    }
  }
}

}  // namespace
