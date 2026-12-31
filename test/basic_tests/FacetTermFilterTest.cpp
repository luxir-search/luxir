// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/DistinctFacetCounts.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/search/ops/FacetTermFilter.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Buckets = std::vector<std::pair<std::string, int64_t>>;

std::string join(const Buckets& buckets) {
  std::string out;
  for (const auto& [key, count] : buckets) out += key + "=" + std::to_string(count) + " ";
  return out;
}

Buckets bucketsOf(const api::FacetResult& result) {
  Buckets buckets;
  if (!result.bucket_ids.has_value()) return buckets;
  const auto& ids = std::get<api::ColStr>(result.bucket_ids->kind).v;
  for (size_t i = 0; i < ids.size(); i++) buckets.emplace_back(std::string(ids[i]), result.counts[i]);
  return buckets;
}

}  // namespace

// FieldFacet.term_filter picks which terms become buckets; counts stay those
// of the facet's domain.
class FacetTermFilterTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // Two segments. The first holds every term, so global ords are identity.
  void SetUp() override {
    LuxirTest::SetUp();
    struct Row { const char* cat; int count; const char* other; };
    const std::vector<Row> rows{
        {"apple", 5, "x"}, {"apricot", 4, "x"}, {"banana", 3, "y"},
        {"blueberry", 2, "x"}, {"cherry", 1, "y"}, {nullptr, 2, "x"}};
    int n = 0;
    for (int segment = 0; segment < 2; segment++) {
      std::vector<Doc> docs;
      for (const auto& row : rows) {
        for (int i = 0; i < row.count; i++) {
          if ((i % 2) != segment) continue;
          std::string id = "d" + std::to_string(n++);
          if (row.cat != nullptr) {
            docs.push_back(flatdoc("id", id, "cat_s", row.cat, "other_s", row.other,
                                   "n_i", (int64_t)n));
          } else {
            docs.push_back(flatdoc("id", id, "other_s", row.other, "n_i", (int64_t)n));
          }
        }
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  struct Result {
    Buckets buckets;
    std::optional<int64_t> missing;
    std::optional<int64_t> other;
    std::string error;
    bool ok = false;
  };

  // `facet` is the field_facet body; `domain` an optional domain query.
  Result run(const std::string& facet, const std::string& domain = "",
             CollectionHelper* on = nullptr) {
    auto req = localReq((on ? *on : helper).getSearchEngine());
    std::string json = R"json({"ops":{"f":{"field_facet":)json" + facet
        + (domain.empty() ? "" : R"json(,"domain":{"query":")json" + domain + "\"}")
        + "}}}";
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    Result result;
    result.ok = req->ok();
    if (!result.ok) {
      result.error = req->errorMsg();
      return result;
    }
    const auto& facetResult = *req->responses[0]->proto.ops.at("f")->facetResult();
    result.buckets = bucketsOf(facetResult);
    result.missing = facetResult.missing;
    return result;
  }

  Buckets ok(const std::string& facet, const std::string& domain = "",
             CollectionHelper* on = nullptr) {
    auto result = run(facet, domain, on);
    EXPECT_TRUE(result.ok) << result.error;
    return result.buckets;
  }

  // Facet "f" under top_docs "q" with the given top_docs body.
  Buckets underTopDocs(const std::string& topDocs) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"json({"ops":{"q":{"top_docs":)json" + topDocs + "}}}",
                      req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    if (!req->ok()) return {};
    return bucketsOf(*req->docList("q")->ops.at("f")->facetResult());
  }
};

TEST_F(FacetTermFilterTest, prefixAcrossCounterReps) {
  SearchOverridesGuard guard(forcedFacetCounterMode);
  for (auto mode : {FacetCounterMode::AUTO, FacetCounterMode::FORCE_VECTOR,
                    FacetCounterMode::FORCE_SKINNY, FacetCounterMode::FORCE_HASH,
                    FacetCounterMode::SPAN_GLOBAL}) {
    forcedFacetCounterMode = mode;
    SCOPED_TRACE((int)mode);
    EXPECT_EQ((Buckets{{"apple", 5}, {"apricot", 4}}),
              ok(R"json({"field":"cat_s","limit":10,"term_filter":{"prefix":"ap"}})json"));
    EXPECT_EQ((Buckets{{"banana", 3}, {"cherry", 1}}),
              ok(R"json({"field":"cat_s","limit":10,
                     "term_filter":{"include":["cherry","banana","missing"]}})json"));
    EXPECT_EQ((Buckets{{"blueberry", 2}}),
              ok(R"json({"field":"cat_s","limit":10,"term_filter":{"regex":"b.*y"}})json"));
    // Wide filters: hash and span counters iterate their entries.
    EXPECT_EQ((Buckets{{"apricot", 4}, {"banana", 3}}),
              ok(R"json({"field":"cat_s","limit":2,"term_filter":{"exclude":["apple"]}})json"));
    // A full page with the term tier tested behind its floor.
    EXPECT_EQ((Buckets{{"apricot", 4}, {"blueberry", 2}}),
              ok(R"json({"field":"cat_s","limit":2,"term_filter":{"regex":".*r.*"}})json"));
  }
}

TEST_F(FacetTermFilterTest, branchingRegexMatchesTheDocumentCounts) {
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  std::map<std::string, int64_t> counts;
  int id = 0;
  for (auto labels : {std::vector{"red1", "reddish", "blue7", "Sci-Fi", "science", "mint"},
                      std::vector{"blue", "red1", "blue7", "sCI-mark", "SCI", "SCI-Fi", "banana"}}) {
    std::vector<Doc> docs;
    for (auto label : labels) {
      docs.push_back(flatdoc("id", std::to_string(id++), "cat_s", std::string(label)));
      counts[label]++;
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (auto pattern : {"(red|blue)[0-9]+|SCI", "[sS][cC][iI].*"}) {
    SCOPED_TRACE(pattern);
    std::regex regex(pattern);
    std::map<std::string, int64_t> wanted;
    for (const auto& [key, count] : counts) {
      if (std::regex_match(key, regex)) wanted.emplace(key, count);
    }
    auto req = localReq(helper.getSearchEngine());
    auto json = std::format(R"json({{"ops":{{"f":{{"field_facet":{{"field":"cat_s","limit":-1,
        "term_filter":{{"regex":"{}"}}}}}}}}}})json", pattern);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(1);
    ASSERT_OK(req);
    auto buckets = bucketsOf(*req->responses.back()->proto.ops.at("f")->facetResult());
    EXPECT_EQ(wanted, (std::map<std::string, int64_t>(buckets.begin(), buckets.end())));
    auto* root = static_cast<RootOp::Calc*>(req->rootCalc.get());
    const auto& facet = static_cast<const FieldFacetReq&>(*root->getOp().subOps.at("f"));
    ASSERT_NE(nullptr, facet.termFilter);
    int64_t covered = 0;
    for (auto range : facet.termFilter->ranges()) covered += range.hi - range.lo;
    EXPECT_LT(covered, (int64_t)counts.size());
  }
}

// Counters cover only the filter's span of terms. Every way of counting must
// give the counts taken from the documents.
TEST_F(FacetTermFilterTest, filteredCountsMatchDocuments) {
  struct Row { std::set<std::string> many, one; int64_t group; };
  std::map<std::string, Row> rows;
  CollectionHelper keyed;
  keyed.clear();
  keyed.getIndexWriter()->setMergeFactor(1000);
  int64_t id = 0;
  // The second segment has no env term, and no segment has every term. "one"
  // holds one clustered value per doc, which its column stores as runs.
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1000; i++, id++) {
      SplitMix64 random((uint64_t)id);
      Row row{{}, {}, (int64_t)random.rint(1000)};
      if (segment != 1 && random.rint(10) != 0) row.many.insert("env/" + std::to_string(random.rint(segment + 2)));
      if (segment != 1 && random.rint(20) == 0) row.many.insert("env/" + std::to_string(3 + random.rint(40)));
      if (random.rint(8) != 0) row.many.insert("trace/" + std::to_string(random.rint(50000)));
      if (random.rint(8) == 0) row.many.insert("app/" + std::to_string(random.rint(5) + segment));
      const char* keys[] = {"app/", segment == 1 ? "trace/" : "env/", "trace/"};
      row.one.insert(keys[i / 50 % 3] + std::to_string(i / 150 + segment));
      auto key = std::to_string(id);
      docs.push_back(flatdoc("id", key, "many_ss", std::vector<std::string>(row.many.begin(), row.many.end()),
                             "one_s", *row.one.begin(), "g_i", row.group));
      rows.emplace(key, std::move(row));
    }
    ASSERT_TRUE(keyed.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  using Counts = std::map<std::string, int64_t>;
  struct Domain { std::string query; int64_t below; };
  struct Filter { std::string json; std::function<bool(const std::string&)> keeps; };
  auto under = [](std::string prefix) {
    return Filter{"\"prefix\":\"" + prefix + "\"", [=](const std::string& term) { return term.starts_with(prefix); }};
  };
  const std::vector<Filter> filters{
      under("env/"), under("app/"), under("trace/"), under("none/"),
      {R"json("prefix":"env/","exclude":["env/1","env/12"])json", [](const std::string& term) {
         return term.starts_with("env/") && term != "env/1" && term != "env/12"; }},
      {R"json("include":["app/2","env/2","env/30"])json", [](const std::string& term) {
         return term == "app/2" || term == "env/2" || term == "env/30"; }}};
  auto check = [&](const std::string& field, const Filter& filter, const Domain& domain) {
    SCOPED_TRACE(field + " " + filter.json + " in " + domain.query);
    Counts counts;
    int64_t missing = 0;
    for (const auto& [key, row] : rows) {
      const auto& values = field == "one_s" ? row.one : row.many;
      for (const auto& value : values) counts[value] += row.group < domain.below;
      missing += values.empty() && row.group < domain.below;
    }
    Buckets kept;
    for (const auto& bucket : counts) {
      if (filter.keeps(bucket.first)) kept.push_back(bucket);
    }
    auto facet = [&](const std::string& options) {
      auto req = localReq(keyed.getSearchEngine());
      std::string json = "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":0,\"query\":\"" + domain.query
          + "\",\"ops\":{\"f\":{\"field_facet\":{\"field\":\"" + field + "\",\"term_filter\":{" + filter.json
          + "}," + options + "}}}}}}}";
      parseQueryRequest(json, req->rawRequest(), req->mr);
      req->collection("main");
      req->execute();
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      Result result;
      if (!req->ok()) return result;
      const auto& body = *req->docList("q")->ops.at("f")->facetResult();
      result.buckets = bucketsOf(body);
      result.missing = body.missing;
      result.other = body.sum_other_counts;
      return result;
    };
    auto page = [](Buckets buckets, size_t limit, int64_t min) {
      std::erase_if(buckets, [&](const auto& bucket) { return bucket.second < min; });
      if (buckets.size() > limit) buckets.resize(limit);
      return buckets;
    };
    auto byCount = kept;
    std::ranges::stable_sort(byCount, std::greater{}, &Buckets::value_type::second);
    auto top = facet(R"json("limit":3,"sum_other_counts":true)json");
    EXPECT_EQ(page(byCount, 3, 1), top.buckets);
    int64_t other = 0;
    for (const auto& bucket : kept) other += bucket.second;
    for (const auto& bucket : top.buckets) other -= bucket.second;
    EXPECT_EQ(other, top.other);

    // Without the sum, the index's own list of top terms can answer for all docs.
    EXPECT_EQ(page(byCount, 3, 1), facet(R"json("limit":3)json").buckets);
    EXPECT_EQ(page(byCount, 3, 40), facet(R"json("limit":3,"mincount":40)json").buckets);

    auto ascending = facet(R"json("limit":5,"sort":["val"],"missing":true)json");
    EXPECT_EQ(page(kept, 5, 1), ascending.buckets);
    EXPECT_EQ(missing, ascending.missing);
    Buckets reversed(kept.rbegin(), kept.rend());
    EXPECT_EQ(page(reversed, 5, 1), facet(R"json("limit":5,"sort":["val desc"])json").buckets);
    EXPECT_EQ(page(byCount, kept.size(), 0), facet(R"json("limit":-1,"mincount":0)json").buckets);

    // Selected values on both sides of env, one that no document has.
    auto selected = facet(R"json("limit":2,"missing":true,"selected":["app/2","trace/7","trace/x"])json");
    EXPECT_EQ(missing, selected.missing);
    auto countOf = [&](const char* term) { return counts.contains(term) ? counts.at(term) : 0; };
    Counts expected{{"app/2", countOf("app/2")}, {"trace/7", countOf("trace/7")}, {"trace/x", 0}};
    for (const auto& bucket : page(byCount, 2, 1)) expected.insert(bucket);
    EXPECT_EQ(expected, Counts(selected.buckets.begin(), selected.buckets.end()));
  };
  std::atomic<int64_t> runWalks{0};
  SearchOverridesGuard guard(forcedFacetCounterMode, forcedFieldFacetStrategy, ordRunWalksForTests);
  ordRunWalksForTests = &runWalks;
  auto everyWay = [&] {
    for (auto mode : {FacetCounterMode::AUTO, FacetCounterMode::SPAN_GLOBAL, FacetCounterMode::SPAN_LOCAL,
                      FacetCounterMode::FORCE_VECTOR, FacetCounterMode::FORCE_HASH,
                      FacetCounterMode::SKINNY_GLOBAL, FacetCounterMode::SKINNY_LOCAL}) {
      for (auto strategy : {FieldFacetStrategy::AUTO, FieldFacetStrategy::COLUMN_DOMAIN,
                            FieldFacetStrategy::COLUMN_COMPLEMENT, FieldFacetStrategy::TERM_DRIVEN}) {
        SCOPED_TRACE(std::format("mode={} strategy={}", (int)mode, (int)strategy));
        forcedFacetCounterMode = mode;
        forcedFieldFacetStrategy = strategy;
        for (const char* field : {"many_ss", "one_s"}) {
          for (const auto& filter : filters) {
            // All docs, all but a few, most, and few.
            for (const Domain& domain : {Domain{"*:*", 1000}, Domain{"g_i:[0 TO 989]", 990},
                                         Domain{"g_i:[0 TO 799]", 800}, Domain{"g_i:[0 TO 39]", 40}}) {
              check(field, filter, domain);
            }
          }
        }
      }
    }
  };
  everyWay();
  EXPECT_GT(runWalks.load(), 0);
  std::vector<std::string> gone;
  for (int64_t i = 0; i < id; i += 9) gone.push_back(std::to_string(i));
  ASSERT_TRUE(keyed.deleteByIds(gone, UpdateMessage::COMMIT).success);
  // Deleted docs leave their terms in the dictionary, at a count of zero.
  for (const auto& key : gone) rows.at(key).group = 1000;
  everyWay();
}

TEST_F(FacetTermFilterTest, topTermsAnswerForWhatTheFilterKeeps) {
  // 640 terms, so the index lists its ten strongest: v0 on 60 docs, v1 on 59, ...
  CollectionHelper listed;
  std::vector<Doc> docs;
  int id = 0;
  for (int term = 0; term < 640; term++) {
    for (int i = 0; i < std::max(1, 60 - term); i++) {
      docs.push_back(flatdoc("id", std::to_string(id++), "v_s", (term % 2 ? "odd" : "even") + std::to_string(term)));
    }
  }
  std::span<Doc> all(docs);
  ASSERT_TRUE(listed.indexAll({all.begin(), all.begin() + 700}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(listed.indexAll({all.begin() + 700, all.end()}, UpdateMessage::COMMIT).success);
  auto facet = [&](std::string_view options, std::string_view domain = "") {
    auto req = localReq(listed.getSearchEngine());
    auto json = std::format(R"({{"profile":true,"query":"v_s:even0","limit":0,"count_limit":0,"ops":{{"f":{{
        "field_facet":{{"field":"v_s",{}}},"domain":{{"query":{{"all":true}}{}}}}}}}}})", options, domain);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::pair<Buckets, std::set<std::string>> result;
    if (!req->ok()) return result;
    const auto& proto = req->responses.back()->proto;
    for (const auto& op : proto.profile->ops) {
      if (op.name != "f") continue;
      for (const auto& piece : op.pieces) {
        // The collection has segments without the field, which have nothing to count.
        if (piece.strategy != "none") result.second.emplace(piece.strategy);
      }
    }
    const auto* list = req->docList();
    result.first = bucketsOf(*list->ops.at("f")->facetResult());
    return result;
  };
  using Strategies = std::set<std::string>;
  auto [top, how] = facet(R"("limit":2,"term_filter":{"prefix":"odd"})");
  EXPECT_EQ((Buckets{{"odd1", 59}, {"odd3", 57}}), top);
  EXPECT_EQ(Strategies{"toplist"}, how);
  std::tie(top, how) = facet(R"("limit":2,"term_filter":{"regex":".*[24]"})");
  EXPECT_EQ((Buckets{{"even2", 58}, {"even4", 56}}), top);
  EXPECT_EQ(Strategies{"toplist"}, how);
  // Only five odd terms are listed, and a part of the documents has other counts.
  std::tie(top, how) = facet(R"("limit":6,"term_filter":{"prefix":"odd"})");
  EXPECT_EQ((Buckets{{"odd1", 59}, {"odd3", 57}, {"odd5", 55}, {"odd7", 53}, {"odd9", 51}, {"odd11", 49}}), top);
  EXPECT_FALSE(how.contains("toplist"));
  std::tie(top, how) = facet(R"("limit":1,"term_filter":{"prefix":"odd"})", R"(,"filter":["-v_s:odd1"])");
  EXPECT_EQ((Buckets{{"odd3", 57}}), top);
  EXPECT_NE(Strategies{"toplist"}, how);  // the segment without odd1 is whole, and counted after all
}

TEST_F(FacetTermFilterTest, skinnyOverflowRejected) {
  // 300 counts overflow the skinny byte counter. Rejecting the overflowed
  // term must not end selection before the in-range terms are read.
  CollectionHelper big;
  std::vector<Doc> docs;
  for (int i = 0; i < 300; i++) docs.push_back(flatdoc("id", "b" + std::to_string(i), "c_s", "big"));
  docs.push_back(flatdoc("id", "s1", "c_s", "small"));
  docs.push_back(flatdoc("id", "s2", "c_s", "small"));
  docs.push_back(flatdoc("id", "t1", "c_s", "tiny"));
  ASSERT_TRUE(big.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedFacetCounterMode);
  forcedFacetCounterMode = FacetCounterMode::FORCE_SKINNY;
  EXPECT_EQ((Buckets{{"small", 2}}),
            ok(R"json({"field":"c_s","limit":1,"term_filter":{"exclude":["big"]}})json", "", &big));
  EXPECT_EQ((Buckets{{"big", 300}, {"small", 2}}),
            ok(R"json({"field":"c_s","limit":2,"term_filter":{"regex":"[bs].*"}})json", "", &big));
}

TEST_F(FacetTermFilterTest, filterAppliesBeforeLimit) {
  // apple outranks banana overall, so a post-limit filter would return nothing.
  EXPECT_EQ((Buckets{{"banana", 3}}),
            ok(R"json({"field":"cat_s","limit":1,"term_filter":{"prefix":"b"}})json"));
  EXPECT_EQ((Buckets{{"apricot", 4}, {"banana", 3}}),
            ok(R"json({"field":"cat_s","limit":2,"term_filter":{"exclude":["apple"]}})json"));
}

TEST_F(FacetTermFilterTest, regexShapes) {
  auto all = [&](const std::string& filter) {
    return ok(R"json({"field":"cat_s","limit":-1,"term_filter":)json" + filter + "}");
  };
  EXPECT_EQ((Buckets{{"apricot", 4}, {"blueberry", 2}, {"cherry", 1}}), all(R"({"regex":".*r.*"})"));
  EXPECT_TRUE(all(R"({"regex":"ap"})").empty());                      // whole term
  EXPECT_EQ((Buckets{{"apple", 5}}), all(R"({"regex":"apple"})"));      // single term
  EXPECT_EQ(5u, all(R"({"regex":".*"})").size());                       // every term
  EXPECT_EQ((Buckets{{"banana", 3}, {"blueberry", 2}, {"cherry", 1}}),
            all(R"({"exclude_regex":"a.*"})"));                        // prefix hole
  EXPECT_EQ((Buckets{{"apple", 5}, {"apricot", 4}, {"banana", 3}}),
            all(R"({"exclude_regex":".*rr.*"})"));                     // general exclude
  EXPECT_TRUE(all(R"({"exclude_regex":".*"})").empty());
  EXPECT_TRUE(all(R"({"include":["nope"]})").empty());                 // nothing resolves
  EXPECT_EQ((Buckets{{"blueberry", 2}}),
            all(R"({"prefix":"b","regex":".*e.*","exclude":["banana"]})"));
  EXPECT_EQ(5u, all("{}").size());
}

TEST_F(FacetTermFilterTest, partitionsCoverEveryTermOnce) {
  // Plain and with an inline sub-op (no page floor, so the term tier is
  // resolved up front).
  for (std::string ops : {"", R"json(,"ops":{"total":{"expr_op":"sum(n_i)"}})json"}) {
    const uint32_t parts = 3;
    Buckets all;
    for (uint32_t part = 0; part < parts; part++) {
      auto got = ok(R"json({"field":"cat_s","limit":-1,"term_filter":{"partition":)json"
                    + std::to_string(part) + R"json(,"num_partitions":3})json" + ops + "}");
      for (const auto& [key, count] : got) {
        EXPECT_EQ(part, FacetOrdFilter::partitionHash(key) % parts) << key;
        all.emplace_back(key, count);
      }
    }
    std::sort(all.begin(), all.end());
    EXPECT_EQ((Buckets{{"apple", 5}, {"apricot", 4}, {"banana", 3},
                       {"blueberry", 2}, {"cherry", 1}}), all) << join(all) << ops;
  }
}

TEST_F(FacetTermFilterTest, countsStayExactInTheDomain) {
  EXPECT_EQ((Buckets{{"apricot", 4}, {"blueberry", 2}}),
            ok(R"json({"field":"cat_s","limit":-1,"term_filter":{"exclude":["apple"]}})json",
               "other_s:x"));
}

TEST_F(FacetTermFilterTest, missingIgnoresFilter) {
  auto result = run(R"json({"field":"cat_s","limit":10,"missing":true,
                        "term_filter":{"prefix":"ap"}})json");
  ASSERT_TRUE(result.ok) << result.error;
  EXPECT_EQ(2, result.missing.value_or(-1));
  EXPECT_EQ(2u, result.buckets.size());
}

TEST_F(FacetTermFilterTest, mincountZeroPadsOnlyAllowedTerms) {
  // The domain matches apple only.
  EXPECT_EQ((Buckets{{"banana", 0}, {"blueberry", 0}}),
            ok(R"json({"field":"cat_s","limit":10,"mincount":0,
                   "term_filter":{"prefix":"b"}})json", "cat_s:apple"));
  EXPECT_EQ((Buckets{{"apple", 5}, {"apricot", 0}}),
            ok(R"json({"field":"cat_s","limit":10,"mincount":0,
                   "term_filter":{"prefix":"ap"}})json", "cat_s:apple"));
  EXPECT_EQ((Buckets{{"blueberry", 0}, {"cherry", 0}}),
            ok(R"json({"field":"cat_s","limit":10,"mincount":0,
                   "term_filter":{"regex":".*rr.*"}})json", "cat_s:apple"));
}

TEST_F(FacetTermFilterTest, inlineSubOpsHonorFilter) {
  // limit -1 aggregates sub-ops inline, through a dense or a sparse table.
  SearchOverridesGuard guard(forcedInlineFacetEntryMode);
  for (auto mode : {InlineFacetEntryMode::FORCE_DENSE, InlineFacetEntryMode::FORCE_SPARSE}) {
    forcedInlineFacetEntryMode = mode;
    for (std::string filter : {R"({"prefix":"b"})", R"({"regex":"b.*"})", R"({"exclude_regex":"[^b].*"})"}) {
      EXPECT_EQ((Buckets{{"banana", 3}, {"blueberry", 2}}),
                ok(R"json({"field":"cat_s","limit":-1,"term_filter":)json" + filter
                   + R"json(,"ops":{"total":{"expr_op":"sum(n_i)"}}})json")) << filter;
    }
  }
}

TEST_F(FacetTermFilterTest, sortBySubOp) {
  // n_i grows with the doc number, so blueberry's docs outweigh banana's.
  EXPECT_EQ((Buckets{{"blueberry", 2}, {"banana", 3}}),
            ok(R"json({"field":"cat_s","limit":2,"term_filter":{"prefix":"b"},
                   "sort":[{"expr":"top","dir":"desc"}],
                   "ops":{"top":{"expr_op":"max(n_i)"}}})json"));
}

TEST_F(FacetTermFilterTest, nestedFacet) {
  SearchOverridesGuard guard(forcedFacetFeedStrategy);
  for (auto strategy : {FacetFeedStrategy::BUCKET_DOMAINS, FacetFeedStrategy::STRING_COLUMN_REPLAY}) {
    forcedFacetFeedStrategy = strategy;
    for (std::string filter : {R"({"exclude":["y"]})", R"({"regex":"[^y]"})"}) {
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(R"json({"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,
          "ops":{"o":{"field_facet":{"field":"other_s","limit":-1,"mincount":0,
                      "term_filter":)json" + filter + "}}}}}}}",
          req->rawRequest(), req->mr);
      req->collection("main");
      req->execute();
      ASSERT_OK(req);
      const auto& parent = *req->responses[0]->proto.ops.at("f")->facetResult();
      const auto& cats = std::get<api::ColStr>(parent.bucket_ids->kind).v;
      const auto* arr = std::get_if<api::ArrVal>(&(**parent.ops.find("o")).kind);
      ASSERT_NE(nullptr, arr);
      ASSERT_EQ(cats.size(), arr->v.size());
      for (size_t i = 0; i < cats.size(); i++) {
        const auto* child = arr->v[i].facetResult();
        ASSERT_NE(nullptr, child);
        bool yOnly = cats[i] == "banana" || cats[i] == "cherry";
        // mincount 0 pads x where the parent has none; y never appears.
        EXPECT_EQ((Buckets{{"x", yOnly ? 0 : (cats[i] == "apple" ? 5 : cats[i] == "apricot" ? 4 : 2)}}),
                  bucketsOf(*child)) << cats[i] << " " << filter << " " << (int)strategy;
      }
    }
  }
}

TEST_F(FacetTermFilterTest, selectedBucketsBypassFilter) {
  EXPECT_EQ((Buckets{{"apple", 5}, {"apricot", 4}, {"cherry", 1}}),
            underTopDocs(R"json({"limit":0,"ops":{
                "f":{"field_facet":{"field":"cat_s","limit":10,"selected":["cherry"],
                     "term_filter":{"prefix":"ap"}}}}})json"));
  EXPECT_EQ((Buckets{{"cherry", 1}}),
            underTopDocs(R"json({"limit":0,"ops":{
                "f":{"field_facet":{"field":"cat_s","limit":0,"selected":["cherry"],
                     "term_filter":{"regex":".*p.*"}}}}})json"));
}

TEST_F(FacetTermFilterTest, distinctCounts) {
  SearchOverridesGuard guard(forcedDistinctFacetMode);
  for (auto mode : {DistinctFacetMode::PAGED, DistinctFacetMode::HASH}) {
    forcedDistinctFacetMode = mode;
    EXPECT_EQ((Buckets{{"banana", 1}, {"blueberry", 1}}),
              ok(R"json({"field":"cat_s","count_distinct":"other_s",
                     "term_filter":{"prefix":"b"}})json"));
    EXPECT_EQ((Buckets{{"blueberry", 1}, {"cherry", 0}}),
              ok(R"json({"field":"cat_s","count_distinct":"other_s","mincount":0,
                     "term_filter":{"regex":".*rr.*"}})json", "other_s:x"));
    // Facets under a collapsed list count groups, through the same path.
    EXPECT_EQ((Buckets{{"apple", 1}, {"apricot", 1}}),
              underTopDocs(R"json({"limit":0,"collapse":"other_s","ops":{
                  "f":{"field_facet":{"field":"cat_s","term_filter":{"prefix":"ap"}}}}})json"));
  }
}

TEST_F(FacetTermFilterTest, multiValuedField) {
  CollectionHelper multi;
  multi.indexAll(std::array{
      flatdoc("id", "1", "tags_ss", std::vector<std::string>{"red", "round"}),
      flatdoc("id", "2", "tags_ss", std::vector<std::string>{"red", "square"}),
      flatdoc("id", "3", "tags_ss", std::vector<std::string>{"round"}),
  }, UpdateMessage::COMMIT);
  EXPECT_EQ((Buckets{{"red", 2}, {"round", 2}}),
            ok(R"json({"field":"tags_ss","limit":-1,"term_filter":{"regex":"r.*"}})json", "", &multi));
}

// No segment holds every term, so global ords are delta-mapped and a ceiling
// is the smallest segment ceiling.
TEST_F(FacetTermFilterTest, noSegmentHoldsEveryTerm) {
  CollectionHelper split;
  ASSERT_TRUE(split.indexAll(std::array{
      flatdoc("id", "1", "c_s", "apple"), flatdoc("id", "2", "c_s", "banana"),
      flatdoc("id", "3", "c_s", "banana")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(split.indexAll(std::array{
      flatdoc("id", "4", "c_s", "apricot"), flatdoc("id", "5", "c_s", "blueberry"),
      flatdoc("id", "6", "c_s", "cherry")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ((Buckets{{"banana", 2}, {"blueberry", 1}}),
            ok(R"json({"field":"c_s","limit":-1,"term_filter":{"prefix":"b"}})json", "", &split));
  EXPECT_EQ((Buckets{{"apricot", 1}, {"cherry", 1}}),
            ok(R"json({"field":"c_s","limit":-1,"term_filter":{"include":["cherry","apricot"]}})json",
               "", &split));
  // The first segment's ceiling for "apr" is banana; the global one is apricot.
  EXPECT_EQ((Buckets{{"apricot", 1}}),
            ok(R"json({"field":"c_s","limit":-1,"term_filter":{"prefix":"apr"}})json", "", &split));
  EXPECT_EQ((Buckets{{"apricot", 0}, {"banana", 0}, {"blueberry", 0}}),
            ok(R"json({"field":"c_s","limit":3,"mincount":0,
                   "term_filter":{"exclude":["apple"]}})json", "c_s:nope", &split));
}

TEST_F(FacetTermFilterTest, literalsNormalizeAsQueries) {
  CollectionHelper folded;
  SchemaBuilder schema;
  auto& field = schema.field("lc");
  field.type = api::FieldDef_::FieldClass::STRING;
  field.column = true;
  schema.normalizer(field, {"lowercase"});
  schema.set(folded.collection());
  ASSERT_TRUE(folded.indexAll(std::array{
      flatdoc("id", "1", "lc", "Apple"), flatdoc("id", "2", "lc", "APRICOT"),
      flatdoc("id", "3", "lc", "Banana")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ((Buckets{{"apple", 1}, {"apricot", 1}}),
            ok(R"json({"field":"lc","term_filter":{"prefix":"AP"}})json", "", &folded));
  EXPECT_EQ((Buckets{{"banana", 1}}),
            ok(R"json({"field":"lc","term_filter":{"include":["BANANA"],"regex":"B.*"}})json",
               "", &folded));
  // ID fields match verbatim.
  EXPECT_EQ((Buckets{{"d1", 1}}),
            ok(R"json({"field":"id","term_filter":{"include":["d1","D1"]}})json"));
}

// Values over the indexed term length are fitted to a prefix plus hash.
TEST_F(FacetTermFilterTest, fittedLongTerms) {
  CollectionHelper fitted;
  std::string longValue = std::string(300, 'x') + "tail";
  ASSERT_TRUE(fitted.indexAll(std::array{
      flatdoc("id", "1", "v_s", longValue), flatdoc("id", "2", "v_s", "xshort")},
      UpdateMessage::COMMIT).success);
  auto run = [&](const std::string& filter) {
    auto req = localReq(fitted.getSearchEngine());
    parseQueryRequest(R"json({"ops":{"f":{"field_facet":{"field":"v_s","limit":-1,"term_filter":)json"
                      + filter + "}}}}", req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    auto warned = std::ranges::count(req->respWarnings(), std::string_view("fitted_terms"),
                                     &api::Warning::code);
    return std::pair<size_t, long>(
        bucketsOf(*req->responses[0]->proto.ops.at("f")->facetResult()).size(), warned);
  };
  std::string literal(240, 'x');
  // The regex keeps every term with the kept prefix, as the query does.
  EXPECT_EQ((std::pair<size_t, long>(1, 0)), run(R"({"regex":")" + literal + R"(.*"})"));
  // exclude_regex never widens: it tests the fitted bytes, so the fitted term
  // is not excluded, and it warns.
  EXPECT_EQ((std::pair<size_t, long>(2, 1)), run(R"({"exclude_regex":")" + literal + R"(.*"})"));
  // A general pattern can reach fitted bytes and says so.
  EXPECT_EQ((std::pair<size_t, long>(0, 1)), run(R"({"regex":".*tail"})"));
}

TEST_F(FacetTermFilterTest, fieldWithoutTerms) {
  EXPECT_TRUE(ok(R"json({"field":"absent_s","mincount":0,"term_filter":{"regex":".*a.*"}})json")
                  .empty());
}

TEST_F(FacetTermFilterTest, invalidFilters) {
  auto expectError = [&](const std::string& facet, const std::string& needle) {
    SCOPED_TRACE(facet);
    auto result = run(facet);
    EXPECT_FALSE(result.ok);
    EXPECT_NE(std::string::npos, result.error.find("facet 'f': term_filter")) << result.error;
    EXPECT_NE(std::string::npos, result.error.find(needle)) << result.error;
  };
  expectError(R"json({"field":"n_i","term_filter":{"prefix":"1"}})json",
              "numeric fields accept only include and exclude");
  expectError(R"json({"field":"cat_s","term_filter":{"regex":"(unclosed"}})json",
              "term_filter regex: Regex query for field 'cat_s' pattern '(unclosed'");
  expectError(R"json({"field":"cat_s","term_filter":{"partition":3,"num_partitions":3}})json",
              "partition 3 must be less than num_partitions 3");
  expectError(R"json({"field":"cat_s","term_filter":{"partition":1}})json",
              "partition requires num_partitions");
}
