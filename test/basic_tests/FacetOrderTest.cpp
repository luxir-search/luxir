// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <format>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Buckets = std::vector<std::pair<std::string, int64_t>>;

std::string text(const api::Val& value) {
  if (auto* str = std::get_if<std::string_view>(&value.kind)) return std::string(*str);
  if (auto* integer = std::get_if<int64_t>(&value.kind)) return std::to_string(*integer);
  if (auto* number = std::get_if<double>(&value.kind)) return std::format("{}", *number);
  if (std::holds_alternative<google::protobuf::NullValue>(value.kind)) return "null";
  return "?";
}

// A composite tuple renders as its keys joined by '|'.
std::string label(const api::Column& ids, size_t i) {
  if (auto* strs = std::get_if<api::ColStr>(&ids.kind)) return std::string(strs->v[i]);
  if (auto* ints = std::get_if<api::ColInt>(&ids.kind)) return std::to_string(ints->v[i]);
  if (auto* vals = std::get_if<api::ColVal>(&ids.kind)) {
    const auto* tuple = std::get_if<api::ArrVal>(&vals->v[i].kind);
    if (tuple == nullptr) return text(vals->v[i]);
    std::string out;
    for (const auto& key : tuple->v) out += (out.empty() ? "" : "|") + text(key);
    return out;
  }
  return "?";
}

}  // namespace

// FieldFacet.sort by `count` and `val`, `after` paging, sum_other_counts, and
// numeric term_filter lists, over string, integer, and text fields.
class FacetOrderTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // cat_s: a=5 b=3 c=3 d=1 e=2; n_i mirrors it as 1..5; body_t one word each.
  // Two segments, and one document per row has no value.
  void SetUp() override {
    LuxirTest::SetUp();
    // nm_i mirrors n_i with a term dictionary (index: match).
    SchemaBuilder schema;
    auto& nm = schema.field("nm_i");
    nm.type = api::FieldDef::FieldClass::INT;
    nm.index = api::FieldDef::IndexMode::MATCH;
    nm.multi = api::FieldDef::MultiMode::SINGLE;
    // mapped_t indexes a as b and b as c: analyzing its own terms again moves them.
    ASSERT_TRUE(api::read_json(schema.field("mapped_t"), R"({"type":"text","analyzer":{"tokenizer":"whitespace",
        "char_filters":[{"name":"mapping","params":{"mappings":["a => b","b => c"]}}]}})", schema.mr()));
    schema.set(helper.collection());
    struct Row { const char* cat; int64_t n; int count; };
    const std::vector<Row> rows{{"a", 1, 5}, {"b", 2, 3}, {"c", 3, 3}, {"d", 4, 1}, {"e", 5, 2}};
    int id = 0;
    for (int segment = 0; segment < 2; segment++) {
      std::vector<Doc> docs;
      for (const auto& row : rows) {
        for (int i = 0; i < row.count; i++) {
          if (i % 2 != segment) continue;
          docs.push_back(flatdoc("id", "d" + std::to_string(id++), "cat_s", row.cat,
                                 "n_i", row.n, "nm_i", row.n, "body_t", row.cat, "mapped_t", row.cat,
                                 "v_i", (int64_t)i));
        }
      }
      docs.push_back(flatdoc("id", "m" + std::to_string(segment), "v_i", (int64_t)7));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  struct Result {
    Buckets buckets;
    std::optional<int64_t> other;
    std::optional<int64_t> missing;
    std::string error;
    std::vector<std::string> strategies;  // the facet's profile pieces
    std::vector<std::string> details;     // and their details
    std::vector<std::string> top;  // the "top" metric per bucket, if any
    std::optional<std::string> next;  // next_after
  };

  Result run(const std::string& facet, const std::string& query = "",
             const std::string& arm = "field_facet") {
    auto req = localReq(helper.getSearchEngine());
    // selected is only taken by a facet directly inside a document list.
    bool listed = facet.find("\"selected\"") != std::string::npos;
    std::string json = listed
        ? R"({"profile":true,"ops":{"q":{"top_docs":{"limit":0)"
              + (query.empty() ? "" : R"(,"query":")" + query + "\"")
              + R"(,"ops":{"f":{")" + arm + R"(":)" + facet + "}}}}}}"
        : R"({"profile":true,"ops":{"f":{")" + arm + R"(":)" + facet
              + (query.empty() ? "" : R"(,"domain":{"query":")" + query + "\"}") + "}}}";
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute();
    Result result;
    if (!req->ok()) {
      result.error = req->errorMsg();
      return result;
    }
    const auto& ops = listed ? req->responses[0]->proto.ops.at("q")->docList()->ops
                             : req->responses[0]->proto.ops;
    const auto& facetResult = *ops.at("f")->facetResult();
    for (size_t i = 0; i < facetResult.counts.size(); i++) {
      result.buckets.emplace_back(label(*facetResult.bucket_ids, i), facetResult.counts[i]);
    }
    result.other = facetResult.sum_other_counts;
    if (facetResult.next_after) result.next = text(*facetResult.next_after);
    for (const auto& [name, values] : facetResult.ops) {
      if (name != "top") continue;
      for (const auto& value : std::get<api::ArrVal>(values->kind).v) result.top.push_back(text(value));
    }
    result.missing = facetResult.missing;
    const auto& profile = req->responses.back()->proto.profile;
    if (profile) {
      for (const auto& op : profile->ops) {
        for (const auto& piece : op.pieces) {
          result.strategies.emplace_back(piece.strategy);
          result.details.insert(result.details.end(), piece.details.begin(), piece.details.end());
        }
      }
    }
    return result;
  }

  Buckets ok(const std::string& facet, const std::string& query = "",
             const std::string& arm = "field_facet") {
    auto result = run(facet, query, arm);
    EXPECT_TRUE(result.error.empty()) << result.error;
    return result.buckets;
  }

  Buckets composite(const std::string& facet, const std::string& query = "") {
    return ok(facet, query, "composite_facet");
  }

  // The same body on the string, integer, and text fields, as string labels.
  void expectAll(const std::string& body, const Buckets& strings) {
    Buckets ints;
    for (const auto& [key, count] : strings) ints.emplace_back(std::to_string(key[0] - 'a' + 1), count);
    SCOPED_TRACE(body);
    EXPECT_EQ(strings, ok(R"({"field":"cat_s",)" + body + "}"));
    EXPECT_EQ(ints, ok(R"({"field":"n_i",)" + body + "}"));
    EXPECT_EQ(strings, ok(R"({"field":"body_t",)" + body + "}"));
  }
};

TEST_F(FacetOrderTest, countAndKeyOrders) {
  SearchOverridesGuard guard(forcedFacetCounterMode);
  for (auto mode : {FacetCounterMode::AUTO, FacetCounterMode::FORCE_VECTOR,
                    FacetCounterMode::FORCE_SKINNY, FacetCounterMode::FORCE_HASH,
                    FacetCounterMode::SPAN_GLOBAL}) {
    forcedFacetCounterMode = mode;
    SCOPED_TRACE((int)mode);
    expectAll(R"("limit":3,"sort":["count asc"])", {{"d", 1}, {"e", 2}, {"b", 3}});
    expectAll(R"("limit":2,"sort":["count asc","val desc"])", {{"d", 1}, {"e", 2}});
    expectAll(R"("limit":3,"sort":["count desc","val desc"])", {{"a", 5}, {"c", 3}, {"b", 3}});
    expectAll(R"("limit":2,"sort":["val asc"])", {{"a", 5}, {"b", 3}});
    expectAll(R"("limit":2,"sort":["val desc","count asc"])", {{"e", 2}, {"d", 1}});
    expectAll(R"("limit":2,"sort":["count desc"])", {{"a", 5}, {"b", 3}});
  }
}

TEST_F(FacetOrderTest, afterPagesInKeyOrder) {
  for (std::string field : {"cat_s", "body_t"}) {
    auto base = R"({"field":")" + field + R"(",)";
    EXPECT_EQ((Buckets{{"c", 3}, {"d", 1}}), ok(base + R"("limit":2,"sort":["val asc"],"after":"b"})"));
    EXPECT_EQ((Buckets{{"c", 3}, {"b", 3}}), ok(base + R"("limit":2,"sort":["val desc"],"after":"d"})"));
    // A start that is not a value: the page resumes after it.
    EXPECT_EQ((Buckets{{"c", 3}}), ok(base + R"("limit":1,"sort":["val"],"after":"bb"})"));
    EXPECT_TRUE(ok(base + R"("sort":["val"],"after":"e"})").empty());
  }
  EXPECT_EQ((Buckets{{"4", 1}}), ok(R"({"field":"n_i","limit":1,"sort":["val"],"after":3})"));
  EXPECT_EQ((Buckets{{"2", 3}}), ok(R"({"field":"n_i","limit":1,"sort":["val desc"],"after":3})"));
  EXPECT_NE(std::string::npos, run(R"({"field":"cat_s","after":"b"})").error.find("requires sort to begin with val"));
}

// Following next_after visits every ordinary bucket once and ends, even with
// a selected bucket appended after each page.
TEST_F(FacetOrderTest, nextAfterWalksEveryBucket) {
  auto walk = [&](const std::string& facet, bool quote) {
    std::map<std::string, int> seen;
    std::string after;
    for (int page = 0; page < 10; page++) {
      auto result = run(facet + after + "}");
      EXPECT_TRUE(result.error.empty()) << result.error;
      for (const auto& bucket : result.buckets) seen[bucket.first]++;
      if (!result.next) return seen;
      after = R"(,"after":)" + (quote ? "\"" + *result.next + "\"" : *result.next);
    }
    ADD_FAILURE() << "the walk did not end: " << facet;
    return seen;
  };
  for (std::string dir : {"asc", "desc"}) {
    SCOPED_TRACE(dir);
    // d / 4 is appended to the pages that do not hold it: 4 pages of 2.
    auto strings = walk(R"({"field":"cat_s","limit":2,"selected":"d","sort":["val )" + dir + "\"]", true);
    EXPECT_EQ((std::map<std::string, int>{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 4}, {"e", 1}}), strings);
    auto ints = walk(R"({"field":"n_i","limit":2,"selected":4,"sort":["val )" + dir + "\"]", false);
    EXPECT_EQ((std::map<std::string, int>{{"1", 1}, {"2", 1}, {"3", 1}, {"4", 4}, {"5", 1}}), ints);
  }
  // A text after is not analyzed again: b, sent back, is not read as c.
  EXPECT_EQ((std::map<std::string, int>{{"b", 1}, {"c", 1}, {"d", 1}, {"e", 1}}),
            walk(R"({"field":"mapped_t","limit":1,"sort":["val"])", true));
  // Only a sort that begins with the value pages.
  EXPECT_FALSE(run(R"({"field":"cat_s","limit":2})").next.has_value());
  EXPECT_EQ(std::optional<std::string>("b"), run(R"({"field":"cat_s","limit":2,"sort":["val","count"]})").next);
}

TEST_F(FacetOrderTest, zeroCountsInOtherOrders) {
  // v_i:2 matches one document each of a, b, and c.
  auto page = [&](const std::string& body) { return ok(R"({"field":"cat_s","mincount":0,)" + body + "}", "v_i:2"); };
  EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}), page(R"("limit":2,"sort":["count asc"])"));
  EXPECT_EQ((Buckets{{"e", 0}, {"d", 0}}), page(R"("limit":2,"sort":["count asc","val desc"])"));
  EXPECT_EQ((Buckets{{"e", 0}, {"d", 0}}), page(R"("limit":2,"sort":["val desc"])"));
  EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}}), page(R"("limit":2,"sort":["val"])"));
  EXPECT_EQ((Buckets{{"d", 0}, {"c", 1}}),
            page(R"("limit":2,"sort":["val desc"],"term_filter":{"exclude":["e"]})"));
  EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}), page(R"("limit":2,"sort":["val"],"after":"c")"));
}

// Zero-count buckets join a page whose sub-ops are collected inline (a
// metric sort key, or limit -1). Their metrics are those of no documents: a
// missing max sorts last either way, an empty value_count of 0 sorts as 0.
TEST_F(FacetOrderTest, zeroCountsWithInlineMetrics) {
  for (std::string field : {"cat_s", "body_t"}) {
    SCOPED_TRACE(field);
    // v_i:2 matches one document each of a, b, and c, each with v_i 2.
    auto page = [&](const std::string& body) {
      return run(R"({"field":")" + field + R"(","mincount":0,)" + body + "}", "v_i:2");
    };
    auto top = R"j("ops":{"top":"max(v_i)"})j";
    auto result = page(R"("limit":2,"sort":["count asc","top desc"],)" + std::string(top));
    EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}), result.buckets);
    EXPECT_EQ((std::vector<std::string>{"null", "null"}), result.top);
    result = page(R"("limit":10,"sort":["top desc"],)" + std::string(top));
    EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}, {"e", 0}}), result.buckets);
    EXPECT_EQ((std::vector<std::string>{"2", "2", "2", "null", "null"}), result.top);
    EXPECT_EQ((Buckets{{"c", 1}, {"b", 1}, {"a", 1}, {"e", 0}, {"d", 0}}),
              page(R"("limit":10,"sort":["top asc","val desc"],)" + std::string(top)).buckets);
    EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}, {"e", 0}}),
              page(R"("limit":-1,)" + std::string(top)).buckets);
    EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}, {"e", 0}}),
              page(R"("limit":10,)" + std::string(top)).buckets);
    EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}, {"e", 0}}), page(R"("limit":-1)").buckets);
    // A selected value with no match is one zero-count bucket, not two.
    EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}, {"e", 0}}),
              page(R"("limit":10,"selected":"d","sort":["top desc"],)" + std::string(top)).buckets);
    // An empty value_count is 0, not missing: it sorts first ascending.
    result = page(R"j("limit":2,"sort":["top asc"],"ops":{"top":"value_count(v_i)"})j");
    EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}), result.buckets);
    EXPECT_EQ((std::vector<std::string>{"0", "0"}), result.top);
  }
  EXPECT_EQ((Buckets{{"a", 1}, {"b", 1}, {"c", 1}, {"d", 0}}),
            ok(R"j({"field":"cat_s","mincount":0,"limit":10,"sort":["top desc"],"ops":{"top":"max(v_i)"},
                   "term_filter":{"exclude":["e"]}})j", "v_i:2"));
  EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}),
            ok(R"j({"field":"body_t","mincount":0,"limit":-1,"sort":["val"],"after":"c",
                   "ops":{"top":"max(v_i)"}})j", "v_i:2"));
}

// A mincount 0 page in key order lists the keys of segments the domain
// misses, whether it counts or walks the term dictionaries.
TEST_F(FacetOrderTest, zeroCountsOfSegmentsOutsideTheDomain) {
  // "f" lives only in a third segment, which v_i:4 (one "a") misses.
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "x", "cat_s", "f", "v_i", (int64_t)9)},
                              UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(forcedFacetKeyWalk);
  auto page = [&](const std::string& body, const std::string& query) {
    return ok(R"({"field":"cat_s","mincount":0,)" + body + "}", query);
  };
  for (auto mode : {FacetKeyWalkMode::NEVER, FacetKeyWalkMode::ALWAYS}) {
    SCOPED_TRACE((int)mode);
    forcedFacetKeyWalk = mode;
    EXPECT_EQ((Buckets{{"e", 0}, {"f", 0}}), page(R"("limit":2,"sort":["val"],"after":"d")", "v_i:4"));
    EXPECT_EQ((Buckets{{"f", 0}, {"e", 0}}), page(R"("limit":2,"sort":["val desc"])", "v_i:4"));
  }
  // A domain that misses every segment.
  forcedFacetKeyWalk = FacetKeyWalkMode::NEVER;
  auto counted = page(R"("limit":3,"sort":["val"])", "v_i:99");
  forcedFacetKeyWalk = FacetKeyWalkMode::ALWAYS;
  EXPECT_EQ(counted, page(R"("limit":3,"sort":["val"])", "v_i:99"));
}

TEST_F(FacetOrderTest, otherCount) {
  // 14 values in all, minus the page.
  for (std::string field : {"cat_s", "n_i", "body_t"}) {
    SCOPED_TRACE(field);
    auto base = R"({"field":")" + field + R"(","sum_other_counts":true)";
    EXPECT_EQ(std::optional<int64_t>(6), run(base + R"(,"limit":2})").other);
    EXPECT_EQ(std::optional<int64_t>(13), run(base + R"(,"limit":1,"sort":["count asc"]})").other);
    EXPECT_EQ(std::optional<int64_t>(0), run(base + R"(,"limit":-1})").other);
    // Values below mincount are not on the page, so they count as other.
    EXPECT_EQ(std::optional<int64_t>(3), run(base + R"(,"limit":5,"mincount":3})").other);
    // after: only d=1 and e=2 can be buckets.
    std::string after = field == "n_i" ? "3" : "\"c\"";
    EXPECT_EQ(std::optional<int64_t>(2),
              run(base + R"(,"limit":1,"sort":["val"],"after":)" + after + "}").other);
  }
  EXPECT_FALSE(run(R"({"field":"cat_s","limit":2})").other.has_value());
  // v_i:0 matches one document of each value.
  EXPECT_EQ(std::optional<int64_t>(4), run(R"({"field":"cat_s","limit":1,"sum_other_counts":true})", "v_i:0").other);
  // term_filter: only kept terms count.
  EXPECT_EQ(std::optional<int64_t>(3),
            run(R"({"field":"cat_s","limit":1,"sum_other_counts":true,"term_filter":{"exclude":["a","b"]}})").other);
  EXPECT_EQ(std::optional<int64_t>(5),
            run(R"({"field":"cat_s","limit":0,"sum_other_counts":true,"term_filter":{"prefix":"a"}})").other);
  EXPECT_EQ(std::optional<int64_t>(3),
            run(R"({"field":"n_i","limit":1,"sum_other_counts":true,"term_filter":{"include":["2","3"]}})").other);
}

TEST_F(FacetOrderTest, otherCountAcrossStrategies) {
  SearchOverridesGuard guard(forcedFieldFacetStrategy);
  for (auto strategy : {FieldFacetStrategy::AUTO, FieldFacetStrategy::TOP_TERMS,
                        FieldFacetStrategy::COLUMN_DOMAIN}) {
    forcedFieldFacetStrategy = strategy;
    SCOPED_TRACE((int)strategy);
    auto result = run(R"({"field":"cat_s","limit":2,"sum_other_counts":true})");
    EXPECT_EQ((Buckets{{"a", 5}, {"b", 3}}), result.buckets);
    EXPECT_EQ(std::optional<int64_t>(6), result.other);
  }
}

TEST_F(FacetOrderTest, metricSortWithCountTieBreak) {
  // max(v_i): a=4, b=2, c=2, d=0, e=1. b and c tie on it and on count.
  auto body = R"j("limit":3,"sort":["top desc","count asc"],"sum_other_counts":true,
                 "ops":{"top":"max(v_i)"})j";
  EXPECT_EQ((Buckets{{"a", 5}, {"b", 3}, {"c", 3}}), ok(R"({"field":"cat_s",)" + std::string(body) + "}"));
  EXPECT_EQ(std::optional<int64_t>(3), run(R"({"field":"n_i",)" + std::string(body) + "}").other);
  EXPECT_NE(std::string::npos,
            run(R"({"field":"cat_s","sort":["count","count desc"]})").error.find("duplicate sort key"));
  // The old spellings are not metric names.
  for (std::string key : {"_count", "_key"}) {
    auto error = run(R"({"field":"cat_s","sort":[")" + key + R"j("],"ops":{"top":"max(v_i)"}})j").error;
    EXPECT_NE(std::string::npos, error.find("unknown sort key '" + key + "'")) << error;
  }
}

TEST_F(FacetOrderTest, numericTermFilter) {
  EXPECT_EQ((Buckets{{"3", 3}, {"5", 2}}),
            ok(R"({"field":"n_i","term_filter":{"include":[3,5,9]}})"));
  EXPECT_EQ((Buckets{{"3", 3}, {"5", 2}}),
            ok(R"({"field":"n_i","term_filter":{"include":["3","5","9"]}})"));
  EXPECT_EQ((Buckets{{"2", 3}, {"3", 3}}),
            ok(R"({"field":"n_i","limit":2,"term_filter":{"exclude":1}})"));
  // An empty include is unset; one that coerces to no indexed value keeps nothing.
  EXPECT_EQ((Buckets{{"1", 5}}), ok(R"({"field":"n_i","limit":1,"term_filter":{"include":[]}})"));
  EXPECT_TRUE(ok(R"({"field":"n_i","term_filter":{"include":[9]}})").empty());
  // With an inline metric sort the filter still picks the buckets.
  EXPECT_EQ((Buckets{{"2", 3}}),
            ok(R"j({"field":"n_i","limit":1,"sort":["top desc"],"ops":{"top":"max(v_i)"},
                   "term_filter":{"include":[2,4]}})j"));
  EXPECT_NE(std::string::npos,
            run(R"({"field":"n_i","term_filter":{"prefix":"1"}})").error.find("only include and exclude"));
  EXPECT_FALSE(run(R"({"field":"n_i","term_filter":{"include":["x"]}})").error.empty());
  auto error = run(R"({"field":"n_i","term_filter":{"exclude":[1,null]}})").error;
  EXPECT_NE(std::string::npos, error.find("must not be null")) << error;
  // A string field takes one value as well as a list.
  EXPECT_EQ((Buckets{{"b", 3}}), ok(R"({"field":"cat_s","limit":1,"term_filter":{"exclude":"a"}})"));
}

TEST_F(FacetOrderTest, afterOutsideTheField) {
  // A text field takes an indexed term as given, so it must be a string.
  auto error = run(R"({"field":"body_t","sort":["val"],"after":3})").error;
  EXPECT_NE(std::string::npos, error.find("must be a string")) << error;
  EXPECT_EQ((Buckets{{"a", 5}}), ok(R"({"field":"body_t","limit":1,"sort":["val"],"after":"!!"})"));
  EXPECT_FALSE(run(R"({"field":"n_i","sort":["val"],"after":"x"})").error.empty());
  // A start past the last value pages to an empty page.
  EXPECT_TRUE(ok(R"({"field":"cat_s","sort":["val"],"after":"zz"})").empty());
  EXPECT_TRUE(ok(R"({"field":"cat_s","sort":["val desc"],"after":"a"})").empty());
  EXPECT_TRUE(ok(R"({"field":"n_i","sort":["val"],"after":5})").empty());
  EXPECT_TRUE(ok(R"({"field":"n_i","sort":["val desc"],"after":1})").empty());
}

TEST_F(FacetOrderTest, keyWalkMatchesCounting) {
  SearchOverridesGuard guard(forcedFacetKeyWalk);
  // walks: whether ALWAYS takes the key walk (fused column metrics keep a
  // low-cardinality facet on the inline route).
  struct Case { std::string body; std::string query; bool walks = true; };
  const std::vector<Case> cases{
      {R"("limit":2,"sort":["val"])", ""},
      {R"("limit":2,"sort":["val desc"],"missing":true)", ""},
      {R"("limit":3,"sort":["val"],"mincount":3)", ""},
      {R"("limit":2,"sort":["val desc"],"mincount":2,"after":"e")", ""},
      {R"("limit":2,"sort":["val"],"after":"b")", "v_i:[1 TO 3]"},
      {R"("limit":2,"sort":["val desc"],"after":"e","missing":true)", "v_i:0"},
      {R"("limit":2,"sort":["val"],"term_filter":{"exclude":["b"]})", ""},
      {R"j("limit":2,"sort":["val"],"ops":{"top":"max(v_i)"})j", "v_i:[1 TO 3]", false},
      {R"j("limit":2,"sort":["val"],"ops":{"inner":{"field_facet":{"field":"v_i"}}})j", "v_i:[1 TO 3]"},
  };
  const std::vector<Case> numeric{
      {R"("limit":2,"sort":["val"],"after":1)", ""},
      {R"("limit":2,"sort":["val desc"],"after":5,"missing":true)", "v_i:[0 TO 1]"},
      {R"("limit":2,"sort":["val"],"mincount":3,"term_filter":{"exclude":["2"]})", ""},
  };
  auto page = [&](const std::string& field, const Case& c, FacetKeyWalkMode mode) {
    forcedFacetKeyWalk = mode;
    auto result = run(R"({"field":")" + field + R"(",)" + c.body + "}", c.query);
    EXPECT_TRUE(result.error.empty()) << result.error;
    bool walked = std::ranges::find(result.strategies, std::string("key-walk")) != result.strategies.end();
    EXPECT_EQ(mode == FacetKeyWalkMode::ALWAYS && c.walks, walked);
    return std::pair(result.buckets, result.missing);
  };
  for (const auto& [field, list] : {std::pair{std::string("cat_s"), cases}, std::pair{std::string("nm_i"), numeric}}) {
    for (const auto& c : list) {
      SCOPED_TRACE(field + " " + c.body + " " + c.query);
      EXPECT_EQ(page(field, c, FacetKeyWalkMode::NEVER), page(field, c, FacetKeyWalkMode::ALWAYS));
    }
  }
  // Counts sum across the two segments before mincount applies.
  forcedFacetKeyWalk = FacetKeyWalkMode::ALWAYS;
  EXPECT_EQ((Buckets{{"a", 5}, {"b", 3}, {"c", 3}}), ok(R"({"field":"cat_s","limit":5,"sort":["val"],"mincount":3})"));
}

// Keys that follow index order give each segment its own key range. A page
// in key order then reads about a chunk of terms per segment, wherever the
// largest segment's keys lie, and the terms it holds are request memory.
TEST_F(FacetOrderTest, keyWalkOverDisjointSegments) {
  // Segments of 1000, 2000 and 1000 keys, in that key order.
  int key = 0;
  for (int size : {1000, 2000, 1000}) {
    std::vector<Doc> docs;
    for (int i = 0; i < size; i++, key++) {
      docs.push_back(flatdoc("id", "k" + std::to_string(key), "seq_s", std::format("k{:04}", key)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  SearchOverridesGuard guard(forcedFacetKeyWalk, forcedRequestMemoryMaxBytes);
  forcedFacetKeyWalk = FacetKeyWalkMode::ALWAYS;
  auto walkCost = [](const Result& result) {
    for (const auto& detail : result.details) {
      if (detail.starts_with("walk cost ")) return std::stod(detail.substr(10));
    }
    return -1.0;
  };
  for (auto [sort, first] : {std::pair{"val", "k0000"}, std::pair{"val desc", "k3999"}}) {
    SCOPED_TRACE(sort);
    auto result = run(std::format(R"({{"field":"seq_s","limit":1,"sort":["{}"]}})", sort));
    ASSERT_TRUE(result.error.empty()) << result.error;
    EXPECT_EQ((Buckets{{first, 1}}), result.buckets);
    // One chunk of 64 terms and its seeks (64 units a segment), not the
    // 1000 terms of a segment outside the largest one's range.
    double cost = walkCost(result);
    EXPECT_GT(cost, 0);
    EXPECT_LT(cost, 600);
  }
  // A later descending page in a smaller segment reads a chunk of it, not the
  // rest of the segment down to the largest one.
  auto result = run(R"({"field":"seq_s","limit":1,"sort":["val desc"],"after":"k3500"})");
  EXPECT_EQ((Buckets{{"k3499", 1}}), result.buckets);
  EXPECT_LT(walkCost(result), 600);
  // The terms of a chunk are charged: some ceiling stops the walk.
  for (size_t ceiling = 64; ceiling < 65536; ceiling += 64) {
    forcedRequestMemoryMaxBytes = ceiling;
    auto error = run(R"({"field":"seq_s","limit":1,"sort":["val desc"]})").error;
    if (error.find("facet key walk") != std::string::npos) return;
  }
  ADD_FAILURE() << "no ceiling stopped the key walk";
}

TEST_F(FacetOrderTest, zeroCountPaddingIsCharged) {
  // Padding in count-ascending order remembers every counted value, as
  // request memory: a ceiling just under what it needs stops the request.
  SearchOverridesGuard guard(forcedRequestMemoryMaxBytes);
  std::string facet = R"({"field":"cat_s","limit":2,"mincount":0,"sort":["count asc"]})";
  EXPECT_EQ((Buckets{{"d", 0}, {"e", 0}}), ok(facet, "v_i:2"));
  for (size_t ceiling = 64; ceiling < 4096; ceiling += 8) {
    forcedRequestMemoryMaxBytes = ceiling;
    auto error = run(facet, "v_i:2").error;
    if (error.find("zero-count padding") != std::string::npos) return;
  }
  ADD_FAILURE() << "no ceiling stopped the zero-count padding";
}

TEST_F(FacetOrderTest, compositeTuplesInSourceOrder) {
  auto all = [&](const std::string& sources, const std::string& rest = "") {
    return composite(R"({"limit":-1,"sources":)" + sources + rest + "}");
  };
  EXPECT_EQ((Buckets{{"a|0", 2}, {"a|2", 2}, {"a|4", 1}, {"b|0", 2}, {"b|2", 1},
                     {"c|0", 2}, {"c|2", 1}, {"d|0", 1}, {"e|0", 2}}),
            all(R"([{"field":"cat_s"},{"field":"v_i","interval":2}])"));
  EXPECT_EQ((Buckets{{"e|1", 1}, {"e|0", 1}, {"d|0", 1}, {"c|2", 1}}),
            composite(R"({"limit":4,"sources":[{"field":"cat_s","order":"desc"},{"field":"v_i","order":"desc"}]})"));
  // Missing keys: left out, or a null key first ascending.
  EXPECT_EQ((Buckets{{"null|7", 2}, {"a|0", 1}}),
            composite(R"({"limit":2,"sources":[{"field":"cat_s","missing_bucket":true},{"field":"v_i"}]})"));
  EXPECT_EQ((Buckets{{"1|4", 1}, {"null|7", 2}}),
            composite(R"({"limit":2,"after":[1,3],"sources":[{"field":"n_i","missing_bucket":true,"order":"desc"},{"field":"v_i"}]})"));
  // mincount applies to the tuple counts.
  EXPECT_EQ((Buckets{{"a|0", 2}, {"a|2", 2}, {"b|0", 2}, {"c|0", 2}, {"e|0", 2}}),
            all(R"([{"field":"cat_s"},{"field":"v_i","interval":2}])", R"(,"mincount":2)"));
  // next_after holds the page's last tuple, and is unset once the walk ends.
  EXPECT_TRUE(run(R"({"limit":1,"sources":[{"field":"cat_s"}]})", "", "composite_facet").next.has_value());
  EXPECT_FALSE(run(R"({"limit":1,"after":["e"],"sources":[{"field":"cat_s"}]})", "", "composite_facet")
                   .next.has_value());
  // A string after-key that is not indexed resumes at the next value.
  EXPECT_EQ((Buckets{{"c|0", 1}}), composite(R"({"limit":1,"after":["bb",9],"sources":[{"field":"cat_s"},{"field":"v_i"}]})"));
}

TEST_F(FacetOrderTest, compositePagesCoverEveryTuple) {
  for (std::string sources : {R"([{"field":"cat_s","missing_bucket":true},{"field":"v_i"}])",
                              R"([{"field":"v_i","order":"desc"},{"field":"cat_s"}])",
                              R"([{"field":"n_i","interval":2,"offset":1},{"field":"cat_s","order":"desc"}])"}) {
    SCOPED_TRACE(sources);
    auto everything = composite(R"({"limit":-1,"sources":)" + sources + "}");
    Buckets paged;
    std::string after;
    for (int round = 0; round < 20; round++) {
      auto page = composite(R"({"limit":3,"sources":)" + sources + after + "}");
      if (page.empty()) break;
      paged.insert(paged.end(), page.begin(), page.end());
      // The last tuple, rendered back as a JSON array.
      std::string last = page.back().first, json = "[";
      for (size_t start = 0; start <= last.size();) {
        size_t end = std::min(last.find('|', start), last.size());
        std::string key = last.substr(start, end - start);
        bool number = key == "null" || key.find_first_not_of("-0123456789") == std::string::npos;
        json += (json.size() > 1 ? "," : "") + (number ? key : "\"" + key + "\"");
        start = end + 1;
      }
      after = R"(,"after":)" + json + "]";
    }
    EXPECT_EQ(everything, paged);
  }
}

// A FLOAT histogram keys by the double lower bound: 0.75 lands in
// 7 * 0.1 = 0.7000000000000001, which rounds below itself as a float. Sent
// back as `after`, it must still resume past that bucket.
TEST_F(FacetOrderTest, compositeFloatHistogramPagesPastEachBucket) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "f1", "p_f", 0.75), flatdoc("id", "f2", "p_f", 0.85),
                               flatdoc("id", "f3", "p_f", 0.35)}, UpdateMessage::COMMIT).success);
  const std::string sources = R"("sources":[{"field":"p_f","interval":0.1}])";
  auto everything = composite(R"({"limit":-1,)" + sources + "}");
  ASSERT_EQ(3u, everything.size());
  Buckets paged;
  std::string after;
  for (int round = 0; round < 6; round++) {
    auto page = composite(R"({"limit":1,)" + sources + after + "}");
    if (page.empty()) break;
    paged.insert(paged.end(), page.begin(), page.end());
    after = R"(,"after":[)" + page.back().first + "]";
  }
  EXPECT_EQ(everything, paged);
}

TEST_F(FacetOrderTest, compositeSubOpsAndErrors) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"j({"ops":{"f":{"composite_facet":{"limit":2,"sources":[{"field":"cat_s"},{"field":"n_i"}],
      "ops":{"top":"max(v_i)","inner":{"field_facet":{"field":"v_i","limit":1}}}}}}})j", req->rawRequest(), req->mr);
  req->collection("main");
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  const auto& result = *req->responses[0]->proto.ops.at("f")->facetResult();
  ASSERT_EQ(2u, result.counts.size());
  EXPECT_EQ("a|1", label(*result.bucket_ids, 0));
  const auto& tops = std::get<api::ArrVal>(result.ops.at("top")->kind);
  EXPECT_EQ("4", text(tops.v[0]));
  EXPECT_EQ("2", text(tops.v[1]));
  const auto& inner = std::get<api::ArrVal>(result.ops.at("inner")->kind);
  EXPECT_EQ(1u, inner.v[1].facetResult()->counts.size());

  for (auto [body, message] : {
           std::pair{R"({"sources":[{"field":"cat_s"}],"after":["a","b"]})", "one value per source"},
           std::pair{R"({"sources":[{"field":"cat_s","interval":2}]})", "interval needs"},
           std::pair{R"({"sources":[{"field":"n_i","interval":0.5}]})", "whole field units"},
           std::pair{R"({"sources":[{"field":"cat_s"}],"mincount":0})", "mincount must be positive"},
           std::pair{R"({"sources":[]})", "sources must not be empty"},
           std::pair{R"({"sources":[{"field":"cat_s"}],"count_unit":"docs"})", "count_unit is not supported"}}) {
    auto error = run(body, "", "composite_facet").error;
    EXPECT_NE(std::string::npos, error.find(message)) << body << ": " << error;
  }
  // Field facet options are not part of a composite facet, and a field facet
  // has no sources.
  EXPECT_ANY_THROW(run(R"({"sources":[{"field":"cat_s"}],"sort":["val"]})", "", "composite_facet"));
  EXPECT_ANY_THROW(run(R"({"field":"cat_s","sources":[{"field":"cat_s"}]})"));
}
