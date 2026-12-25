// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The column consumers that read a block kind's structure (runs, constant
// blocks, dictionaries) agree with the walks that decode every value.

#include <random>
#include <set>
#include <string>
#include <vector>

#include "gtest/gtest.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class NumericCodecTest : public LuxirTest {};

// The response of `json`, encoded, with the zone walks on or off.
std::vector<std::byte> respond(CollectionHelper& helper, const std::string& json, bool zones) {
  SearchOverridesGuard guard(disableColumnSummaryAggregatesForTests,
                             IntFacetRangeReq::disableZoneRangeFacetForTests,
                             IntFacetReq::disableZoneTermFacetForTests);
  disableColumnSummaryAggregatesForTests = !zones;
  IntFacetRangeReq::disableZoneRangeFacetForTests = !zones;
  IntFacetReq::disableZoneTermFacetForTests = !zones;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(json, req->rawRequest(), req->mr);
  req->collection("main");
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg() << " " << json;
  std::vector<std::byte> bytes;
  if (req->ok()) {
    EXPECT_TRUE(api::encode(req->responses.back()->proto, bytes));
  }
  return bytes;
}

// A count, null when nothing matched.
int64_t asInt(const api::Val& value) {
  if (value.isNull()) return 0;
  return std::visit([](const auto& v) -> int64_t {
    if constexpr (std::is_arithmetic_v<std::decay_t<decltype(v)>>) return (int64_t)v;
    else return -1;
  }, value.kind);
}

// The block kinds field `name` took in every segment.
std::set<NumBlockKind> kinds(CollectionHelper& helper, std::string_view name) {
  std::set<NumBlockKind> result;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (auto& segment : reader->segments()) {
    const auto* info = segment.postingsReader().fieldInfo(name);
    if (info == nullptr) continue;
    IntColReader column(segment.postingsReader(), *info);
    for (int64_t b = 0; b < column.numBlocks(); b++) result.insert(column.blockInfo(b).kind());
  }
  return result;
}

} // namespace

// Fields of every shape a kind targets, through flush, deletes and a merge,
// under no filter, a bitset filter and an array filter: range filters, range
// facets (with a sub-op, whose bucket domains need the docs of each run),
// date histograms, int term facets and metrics match their decode walks.
TEST_F(NumericCodecTest, structureReadersMatchDecodeWalks) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  std::mt19937_64 gen(13);
  constexpr int32_t PER_SEGMENT = 2 * 4096 + 700;
  int64_t runLeft = 0, runValue = 0;
  int32_t doc = 0;
  std::vector<std::string> deleted;
  for (int32_t segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < PER_SEGMENT; i++, doc++) {
      constexpr int64_t CODES[] = {200, 301, 404, 500, 503};
      if (runLeft == 0) {
        runLeft = 40 + (int64_t)(gen() % 160);
        runValue = (int64_t)(gen() % 50) - 20;
      }
      runLeft--;
      Doc d = flatdoc("id", std::to_string(doc), "code_i", CODES[gen() % 5], "run_i", runValue,
                      "run_d", (double)runValue / 4, "const_i", (int64_t)-3,
                      "flag_b", gen() % 10 == 0, "two_i", gen() % 2 ? -3 * (int64_t)86'400'000 : (int64_t)200,
                      "rand_i", (int64_t)(gen() % 100'000), "sel_i", (int64_t)(gen() % 100),
                      "day_dt", (int64_t)1'700'006'400'000 + doc / 300 * 86'400'000LL);
      // A sparse run column, and a multi-valued one.
      if (doc % 5 != 0) appendFlat(d, "sparse_run_i", runValue * 3);
      if (doc % 7 != 0) appendFlat(d, "sparse_flag_i", (int64_t)(gen() % 2));
      if (doc % 20 == 0) appendFlat(d, "runs_is", vec_i(runValue, runValue + 100));
      else appendFlat(d, "runs_is", vec_i(runValue));
      docs.push_back(std::move(d));
      if (doc % 37 == 5) deleted.push_back(std::to_string(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto oneBit = [&](std::string_view field) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    auto& postings = reader->segments()[0].postingsReader();
    IntColReader column(postings, *postings.fieldInfo(field));
    return column.blockInfo(0).residualComparable() && column.blockInfo(0).bits() == 1;
  };
  for (auto field : {"flag_b", "two_i", "sparse_flag_i"}) EXPECT_TRUE(oneBit(field)) << field;
  EXPECT_TRUE(kinds(helper, "code_i").contains(NumBlockKind::DICT));
  EXPECT_TRUE(kinds(helper, "run_i").contains(NumBlockKind::RUNS));
  EXPECT_TRUE(kinds(helper, "run_d").contains(NumBlockKind::RUNS));
  EXPECT_TRUE(kinds(helper, "day_dt").contains(NumBlockKind::RUNS));
  EXPECT_TRUE(kinds(helper, "sparse_run_i").contains(NumBlockKind::RUNS));
  EXPECT_TRUE(kinds(helper, "runs_is").contains(NumBlockKind::RUNS));

  auto filtered = [](std::string_view query, const std::string& ops) {
    return "{\"ops\":{\"q\":{\"top_docs\":{\"limit\":0,\"query\":\"" + std::string(query)
        + "\",\"ops\":" + ops + "}}}}";
  };
  std::vector<std::string> ops;
  for (std::string field : {"code_i", "run_i", "run_d", "const_i", "rand_i", "sparse_run_i",
                            "two_i", "sparse_flag_i", "runs_is"}) {
    ops.push_back("{\"t\":{\"field_facet\":{\"field\":\"" + field + "\",\"limit\":-1,\"missing\":true}}}");
    if (field.ends_with("_is")) continue;  // metrics take one value per doc
    ops.push_back("{\"n\":\"sum(count(" + field + "))\",\"lo\":\"min(" + field + ")\",\"hi\":\"max("
        + field + ")\",\"mean\":\"avg(" + field + ")\",\"total\":\"sum(" + field + ")\"}");
  }
  // Booleans fold only through sum here, alone so that it reads the column by itself.
  ops.push_back("{\"t\":{\"field_facet\":{\"field\":\"flag_b\",\"limit\":-1,\"missing\":true}}}");
  ops.push_back("{\"total\":\"sum(flag_b)\"}");
  ops.push_back("{\"total\":\"sum(two_i)\"}");
  for (std::string field : {"code_i", "run_i", "const_i", "sparse_run_i", "sparse_flag_i", "two_i",
                            "runs_is"}) {
    ops.push_back("{\"r\":{\"range_facet\":{\"field\":\"" + field
        + "\",\"start\":-25,\"end\":510,\"gap\":15,\"missing\":true}}}");
    ops.push_back("{\"r\":{\"range_facet\":{\"field\":\"" + field
        + "\",\"start\":-25,\"end\":510,\"gap\":45,\"ops\":{\"a\":\"avg(rand_i)\"}}}}");
  }
  ops.push_back("{\"r\":{\"range_facet\":{\"field\":\"run_d\",\"start\":-6.0,\"end\":8.0,\"gap\":0.75}}}");
  ops.push_back("{\"h\":{\"range_facet\":{\"field\":\"day_dt\",\"start\":\"2023-11-01\",\"end\":\"2024-03-01\","
      "\"calendar_gap\":{\"n\":1,\"unit\":\"week\"},\"ops\":{\"a\":\"avg(rand_i)\"}}}}");
  ops.push_back("{\"h\":{\"range_facet\":{\"field\":\"day_dt\",\"bounds\":\"data\","
      "\"calendar_gap\":{\"n\":1,\"unit\":\"day\"}}}}");
  std::vector<std::string> ranges;
  for (std::string range : {"code_i:[300 TO 404]", "code_i:[0 TO 199]", "run_i:[-5 TO 10]",
                            "run_i:[7 TO 7]", "run_d:[-1.5 TO 2.25]", "sparse_run_i:[0 TO 30]", "const_i:[-3 TO -3]",
                            "const_i:[0 TO 9]", "day_dt:[1700100000000 TO 1700900000000]"}) {
    ranges.push_back(range);
  }

  auto check = [&] {
    // No filter, a bitset filter (30%) and an array filter (2%).
    for (std::string_view query : {"", "sel_i:[0 TO 29]", "sel_i:[0 TO 1]"}) {
      SCOPED_TRACE(query);
      for (const std::string& op : ops) {
        std::string json = query.empty() ? "{\"ops\":" + op + "}" : filtered(query, op);
        EXPECT_EQ(respond(helper, json, false), respond(helper, json, true)) << json;
      }
    }
    // Range filters against the same range as a term-free walk: a function
    // filter over the column value decodes every doc.
    for (const std::string& range : ranges) {
      std::string field = range.substr(0, range.find(':'));
      std::string bounds = range.substr(range.find('[') + 1, range.size() - range.find('[') - 2);
      std::string lo = bounds.substr(0, bounds.find(" TO "));
      std::string hi = bounds.substr(bounds.find(" TO ") + 4);
      auto count = [&](const std::string& query) {
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(filtered(query, "{\"n\":\"sum(count(id))\"}"), req->rawRequest(), req->mr);
        req->collection("main");
        req->execute(false);
        EXPECT_TRUE(req->ok()) << req->errorMsg() << " " << query;
        return req->ok() ? asInt(*req->responses.back()->proto.ops.at("q")->docList()->ops.at("n"))
                         : -1;
      };
      SCOPED_TRACE(range);
      int64_t expected = 0;
      // Every live doc's value, through sum of a 0/1 expression.
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest("{\"ops\":{\"n\":\"sum(if(" + field + " >= " + lo + " && " + field
          + " <= " + hi + ", 1, 0))\"}}", req->rawRequest(), req->mr);
      req->collection("main");
      req->execute(false);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      expected = asInt(*req->responses.back()->proto.ops.at("n"));
      EXPECT_EQ(expected, count(range));
    }
  };
  check();
  ASSERT_TRUE(helper.deleteByIds(std::span<const std::string>(deleted), UpdateMessage::COMMIT).success);
  check();
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  EXPECT_TRUE(kinds(helper, "run_i").contains(NumBlockKind::RUNS));
  check();
}
