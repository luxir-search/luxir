// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// An expr filter whose text is fixed and whose values arrive in vars (one
// restricted user's owner list, another's) must never share a filter-cache
// entry with a different binding: the key comes from the compiled query after
// substitution, never from the expression text.

#include <algorithm>
#include <format>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"
#include "luxir/api/build.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/Query.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/FilterKey.h"
#include "luxir/server/JsonRequest.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class FilterCacheVarsTest : public LuxirTest {
protected:
  CollectionHelper helper{"main"};
  std::shared_ptr<FilterCache> cache;
  using Ids = std::vector<std::string>;

  void SetUp() override {
    cache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
    helper.getIndexWriter()->snapshots.readers.testSetFilterCache(cache);
    // Two segments, so every binding is served per segment.
    ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a1", "owner_s", "alice", "level_i", "1"),
      flatdoc("id", "b1", "owner_s", "bob", "level_i", "2"),
      flatdoc("id", "c1", "owner_s", "carol", "level_i", "3"),
    }, UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "a2", "owner_s", "alice", "level_i", "4"),
      flatdoc("id", "b2", "owner_s", "bob", "level_i", "5"),
    }, UpdateMessage::COMMIT).success);
  }

  // {"expr":{"q":<expr>,"vars":{"v":<value>}}}; value is raw JSON.
  static std::string exprJson(std::string_view expr, std::string_view value) {
    return std::format(R"({{"expr":{{"q":"{}","vars":{{"v":{}}}}}}})", expr, value);
  }

  FilterKey key(LocalReq& req, std::string_view expr, std::string_view value) {
    auto* wire = api::build::allocMessage<api::Query>(req.mr);
    EXPECT_TRUE(api::read_json(*wire, api::build::arenaStr(req.mr, exprJson(expr, value)), req.mr));
    req.reader = helper.getIndexWriter()->snapshots.readers.getReader();
    req.schema = req.reader->schema();
    ParseView view(*req.schema, nullptr, &req.reader, &req);
    ParseContext context(req.requestPool, *req.schema, req.arena, CoerceContext{}, "q", nullptr, &view);
    Query* query = ProtobufQueryParser(context).parse(*wire);
    EXPECT_NE(nullptr, query);
    FilterKeyContext keyContext;
    FilterKeyBuilder out;
    auto scope = query->appendFilterKey(out, keyContext);
    EXPECT_NE(FilterKeyScope::UNCACHEABLE, scope) << expr << " " << value;
    return std::move(out).finishStructural(scope, keyContext);
  }

  Ids filtered(std::string_view expr, std::string_view value) {
    auto req = localReq(helper.getSearchEngine());
    auto json = std::format(R"({{"query":{{"all":true}},"filter":[{}],"fields":["id"],"limit":-1}})",
                            exprJson(expr, value));
    parseQueryRequest(api::build::arenaStr(req->mr, json), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    EXPECT_OK(req);
    Ids out;
    for (const auto& doc : req->getDocs()) out.push_back(std::get<std::string>(*find(doc, "id")));
    std::sort(out.begin(), out.end());
    return out;
  }
};

TEST_F(FilterCacheVarsTest, keysFollowBoundValues) {
  struct Binding {
    std::string_view expr, first, second;
  };
  const Binding bindings[] = {
    {"owner_s:$v", R"("alice")", R"("bob")"},
    {"owner_s:$v", R"("alice")", R"("alicf")"},
    {"owner_s:=$v", R"(["alice","bob"])", R"(["alice","carol"])"},
    {"owner_s:=$v", R"(["alice"])", R"(["alice","bob"])"},
    {"owner_s:=$v", R"(["alice","bob"])", R"(["alicebob"])"},
    {"any_of($v, field=owner_s)", R"(["alice","bob"])", R"(["bob","carol"])"},
    {"level_i:[$v TO 10]", "1", "2"},
    {"level_i:>=$v", "3", "4"},
  };
  for (const auto& binding : bindings) {
    auto req = localReq(helper.getSearchEngine());
    FilterKey first = key(*req, binding.expr, binding.first);
    EXPECT_EQ(first, key(*req, binding.expr, binding.first)) << binding.expr;
    EXPECT_NE(first, key(*req, binding.expr, binding.second))
        << binding.expr << " bound to " << binding.first << " and " << binding.second;
  }
}

TEST_F(FilterCacheVarsTest, cachedFiltersServeEachBindingItsOwnDocs) {
  struct Binding {
    std::string_view expr, value;
    Ids expected;
  };
  const Binding bindings[] = {
    {"owner_s:$v", R"("alice")", {"a1", "a2"}},
    {"owner_s:$v", R"("bob")", {"b1", "b2"}},
    {"owner_s:=$v", R"(["alice","carol"])", {"a1", "a2", "c1"}},
    {"owner_s:=$v", R"(["bob","carol"])", {"b1", "b2", "c1"}},
    {"owner_s:=$v", R"(["carol"])", {"c1"}},
    {"owner_s:=$v", R"(["dave"])", {}},
    {"any_of($v, field=owner_s)", R"(["alice","bob"])", {"a1", "a2", "b1", "b2"}},
    {"any_of($v, field=owner_s)", R"(["bob"])", {"b1", "b2"}},
    {"level_i:>=$v", "4", {"a2", "b2"}},
    {"level_i:>=$v", "2", {"a2", "b1", "b2", "c1"}},
  };
  // Later passes run against entries the earlier bindings populated.
  for (int pass = 0; pass < 3; pass++) {
    for (const auto& binding : bindings) {
      EXPECT_EQ(binding.expected, filtered(binding.expr, binding.value))
          << "pass " << pass << ": " << binding.expr << " bound to " << binding.value;
    }
  }
  auto counters = cache->counters();
  EXPECT_GT(counters.hits + counters.readerStableHits, 0u);
}

} // namespace
