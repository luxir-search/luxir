// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cmath>
#include <limits>
#include <string>

#include "luxir/api/padded_input.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

namespace luxir::test {

class JsonResponseTest : public LuxirTest {};

namespace {

// Check the root token independently of the operation-shape goldens below.
std::string renderOperations(const api::SearchResponse& response, bool shorthand = false) {
  EXPECT_FALSE(response.commit.empty());
  auto operations = response;
  operations.commit = {};
  auto body = renderSearchResponseBody(operations, shorthand);
  EXPECT_EQ("{\"commit\":\"" + std::string(response.commit) + "\"," + body.substr(1),
            renderSearchResponseBody(response, shorthand));
  return body;
}

// Reference JSON string escaper: the exact semantics appendJsonString's
// scalar path implements (two-char escapes, \u00xx lowercase for other
// control chars, raw UTF-8 passthrough).  The SIMD bulk path must render
// byte-identically.
std::string refEscape(std::string_view s) {
  std::string out = "\"";
  for (char c : s) {
    switch (c) {
      case '"':  out += R"(\")"; break;
      case '\\': out += R"(\\)"; break;
      case '\n': out += R"(\n)"; break;
      case '\r': out += R"(\r)"; break;
      case '\t': out += R"(\t)"; break;
      case '\b': out += R"(\b)"; break;
      case '\f': out += R"(\f)"; break;
      default:
        if ((unsigned char)c < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), R"(\u%04x)", (unsigned)(unsigned char)c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  out += '"';
  return out;
}

} // namespace

// String escaping renders byte-identically across the short-string scalar
// path, the SIMD bulk path, and the exotic-control-char restart, at block
// boundaries and for every byte value.
TEST_F(JsonResponseTest, stringEscapingSimdPathMatchesScalar) {
  std::vector<std::string> vals;
  vals.push_back(std::string(200, 'a'));  // clean, several AVX2 blocks
  vals.push_back("short\"q");             // < 32 bytes: scalar path
  {
    std::string v(100, 'x');  // escapes at and around the 32-byte block edge
    v[0] = '"'; v[31] = '\\'; v[32] = '\n'; v[33] = '\t'; v[98] = '"';
    vals.push_back(v);
  }
  vals.push_back(std::string(40, 'y') + "\r\b\f" + std::string(40, 'z'));
  {
    std::string v(64, 'w');  // exotic control mid-string: bulk aborts, restarts scalar
    v[40] = '\x01';
    vals.push_back(v);
  }
  {
    std::string v(47, 'v');  // exotic control in the scalar tail (< one SSE2 block)
    v[46] = '\x1f';
    vals.push_back(v);
  }
  {
    std::string v;  // every byte value, including NUL and all control chars
    for (int b = 0; b < 256; b++) v += (char)b;
    vals.push_back(v);
  }
  vals.push_back("caf\xC3\xA9 \xE2\x98\x95 utf8 passthrough padded past the block size");

  std::vector<std::string_view> views(vals.begin(), vals.end());
  luxir::api::Column col;
  auto& strCol = col.kind.emplace<luxir::api::ColStr>();
  strCol.v = std::span<const std::string_view>(views);
  std::pair<std::string_view, luxir::api::Column> colPair{"s", col};

  luxir::api::DocList dl;
  dl.columns = luxir::api::map_view<std::string_view, luxir::api::Column>(
      std::span<const std::pair<std::string_view, luxir::api::Column>>(&colPair, 1));
  dl.row_count = (int32_t)views.size();

  luxir::api::Val val;
  val.kind = dl;
  std::pair<std::string_view, ::hpp_proto::indirect_view<luxir::api::Val>> opPair{
      "q", ::hpp_proto::indirect_view<luxir::api::Val>{&val}};
  luxir::api::SearchResponse resp;
  resp.ops = luxir::api::map_view<std::string_view, ::hpp_proto::indirect_view<luxir::api::Val>>(
      std::span<const std::pair<std::string_view, ::hpp_proto::indirect_view<luxir::api::Val>>>(&opPair, 1));

  std::string expected = R"({"docs":[)";
  for (size_t i = 0; i < vals.size(); i++) {
    if (i) expected += ',';
    expected += R"({"s":)";
    expected += refEscape(vals[i]);
    expected += '}';
  }
  expected += "]}";
  EXPECT_EQ(expected, renderSearchResponseBody(resp, true));
}

TEST_F(JsonResponseTest, stringFacetRowsAndOptionalMetadata) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x"),
    flatdoc("id", "2", "cat_s", "x"),
    flatdoc("id", "3", "cat_s", "y"),
    flatdoc("id", "4", "other_s", "z"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& facet = req->facet("cats", "cat_s");
  facet.limit(-1);
  std::get<api::FieldFacet>(facet.rawOp().kind).missing = true;
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}],"missing":1}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, typedFacetTextAndSpan) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "cat_s", "Sci-Fi")}, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  auto& list = req->collection("main").topDocs("q");
  ASSERT_TRUE(api::read_json(list.rawOp(), R"({"top_docs":{"limit":0,"count_limit":0,
      "query":{"instant_query":{"q":"cat:SC","fields":["title_un"],"prefix":false,
      "qualifiers":{"cat":{"fields":["cat_s"],"filter":true}}}},
      "ops":{"menu":{"typed_facet":{}}}}})", list.mr()));
  req->execute(false);
  ASSERT_OK(req);
  auto json = renderOperations(req->responses.back()->proto);
  EXPECT_TRUE(json.contains(R"("menu":{"buckets":[{"val":"Sci-Fi","count":1,"text":"\"Sci-Fi\""}],"typed":{"start":4,"end":6,"name":"cat"}})"))
      << json;
  std::vector<std::byte> wire;
  ASSERT_TRUE(api::encode(req->responses.back()->proto, wire));
  api::SearchResponse decoded;
  ASSERT_TRUE(api::decode(decoded, api::copyToPaddedInput(wire, req->mr), req->mr));
  EXPECT_EQ(json, renderOperations(decoded));
}

TEST_F(JsonResponseTest, executionProfileShape) {
  luxir::api::ExecutionProfilePiece piece;
  piece.kind = "segment";
  piece.segment = 2;
  piece.max_doc = 11;
  piece.strategy = "hash";
  std::array<std::string_view, 2> details = {"all-docs domain, bulk column scan",
                                             "want=hash, found=skinny"};
  piece.details = details;
  piece.cardinality = 64;
  piece.domain_size = 1;
  piece.thread_id = 123;
  piece.elapsed_us = 7;
  luxir::api::ExecutionProfileOp op;
  op.name = "cats";
  op.pieces = {&piece, 1};
  luxir::api::SearchResponse resp;
  auto& profile = resp.profile.emplace();
  profile.ops = {&op, 1};
  profile.heap_bytes = 11;
  profile.heap_peak_bytes = 29;
  profile.pinned_bytes = 65536;
  profile.pinned_peak_bytes = 131072;
  profile.read_rounds = 2;
  profile.read_ranges = 3;
  profile.read_bytes = 4096;

  EXPECT_EQ(
      R"({"profile":{"ops":[{"name":"cats","pieces":[{"kind":"segment","segment":2,"max_doc":11,"strategy":"hash","cardinality":64,"domain_size":1,"thread_id":123,"elapsed_us":7,"details":["all-docs domain, bulk column scan","want=hash, found=skinny"]}]}],"heap_bytes":11,"heap_peak_bytes":29,"pinned_bytes":65536,"pinned_peak_bytes":131072,"read_rounds":2,"read_ranges":3,"read_bytes":4096}})",
      renderSearchResponseBody(resp));
}

TEST_F(JsonResponseTest, integerFacetPreservesZeroBucketId) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "price_i", (int64_t)0),
    flatdoc("id", "2", "price_i", (int64_t)0),
    flatdoc("id", "3", "price_i", (int64_t)7),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->facet("prices", "price_i").limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"prices":{"buckets":[{"val":0,"count":2},{"val":7,"count":1}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, floatingFacetIdsPreserveSignedZeroAndSelection) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
    flatdoc("id", "negative", "price_f", -0.0f, "price_d", -0.0),
    flatdoc("id", "positive", "price_f", 0.0f, "price_d", 0.0),
    flatdoc("id", "infinite", "price_f", std::numeric_limits<float>::infinity(),
            "price_d", std::numeric_limits<double>::infinity()),
  }, UpdateMessage::COMMIT).success);

  for (const char* field : {"price_f", "price_d"}) {
    SCOPED_TRACE(field);
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").facet("f", field).limit(-1);
    req->execute(false);
    ASSERT_OK(req);
    auto body = renderOperations(req->responses[0]->proto);
    EXPECT_EQ(
        R"({"ops":{"f":{"buckets":[{"val":-0.0,"count":1},{"val":0.0,"count":1},{"val":null,"count":1}]}}})",
        body);

    auto start = body.find("-0.0");
    ASSERT_NE(std::string::npos, start);
    auto selected = localReq(helper.getSearchEngine());
    parseQueryRequest(std::string(R"({"query":"*:*","limit":10,"count_limit":-1,"fields":["id"],"ops":{
        "f":{"field_facet":{"field":")") + field + R"(","selected":)"
        + body.substr(start, 4) + "}}}}", selected->rawRequest(), selected->mr);
    selected->collection("main");
    selected->execute(false);
    ASSERT_OK(selected);
    EXPECT_EQ(1, selected->getMatchCount());
    EXPECT_CONTAINS_DOC(selected->getDocs(), flatdoc("id", "negative"));
    const auto& facet = *selected->docList()->ops.at("f")->facetResult();
    std::visit([](const auto& ids) {
      using T = std::decay_t<decltype(ids)>;
      if constexpr (std::is_same_v<T, api::ColFloat> || std::is_same_v<T, api::ColDouble>) {
        ASSERT_EQ(3u, ids.v.size());
        EXPECT_TRUE(std::signbit(ids.v[0]));
        EXPECT_FALSE(std::signbit(ids.v[1]));
      } else FAIL() << "expected floating bucket IDs";
    }, facet.bucket_ids->kind);
  }
}

TEST_F(JsonResponseTest, rangeFacetRowsUseIntegerBounds) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "price_i", (int64_t)5),
    flatdoc("id", "2", "price_i", (int64_t)15),
    flatdoc("id", "3", "price_i", (int64_t)15),
    flatdoc("id", "4", "price_i", (int64_t)25),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->rangeFacet("prices", "price_i").range(0, 30, 10);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"prices":{"buckets":[{"val":[0,10],"count":1},{"val":[10,20],"count":2},{"val":[20,30],"count":1}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, rangeFacetRowsUseFloatingBounds) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::array{
    flatdoc("id", "1", "price_f", -0.25f, "price_d", -0.25),
    flatdoc("id", "2", "price_f", 0.0f, "price_d", 0.0),
    flatdoc("id", "3", "price_f", 0.25f, "price_d", 0.25),
    flatdoc("id", "4", "price_f", 0.75f, "price_d", 0.75),
  }, UpdateMessage::COMMIT).success);

  for (const char* field : {"price_f", "price_d"}) {
    SCOPED_TRACE(field);
    auto req = localReq(helper.getSearchEngine());
    req->collection("main");
    req->rangeFacet("prices", field).rangeFp(-0.5, 0.75, 0.5);
    req->execute(false);
    ASSERT_OK(req);

    EXPECT_EQ(
        R"({"ops":{"prices":{"buckets":[{"val":[-0.5,0.0],"count":1},{"val":[0.0,0.5],"count":2},{"val":[0.5,0.75],"count":0}]}}})",
        renderOperations(req->responses[0]->proto));
  }
}

TEST_F(JsonResponseTest, facetMetricsRenderPerBucketAndEmptyAsNull) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "a", "price_i", (int64_t)10),
    flatdoc("id", "2", "cat_s", "a", "price_i", (int64_t)30),
    flatdoc("id", "3", "cat_s", "b"),
    flatdoc("id", "4", "cat_s", "b"),
    flatdoc("id", "5", "cat_s", "c", "price_i", (int64_t)5),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& facet = req->facet("cats", "cat_s");
  facet.limit(-1);
  facet.min("minimum", "price_i");
  facet.sum("total", "price_i");
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"cats":{"buckets":[{"val":"a","count":2,"total":40,"minimum":10},{"val":"b","count":2,"total":null,"minimum":null},{"val":"c","count":1,"total":5,"minimum":5}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, nestedFacetRowsRecurse) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x", "sub_s", "p"),
    flatdoc("id", "2", "cat_s", "x", "sub_s", "q"),
    flatdoc("id", "3", "cat_s", "y", "sub_s", "p"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& outer = req->facet("outer", "cat_s");
  outer.limit(-1);
  outer.facet("inner", "sub_s").limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"outer":{"buckets":[{"val":"x","count":2,"inner":{"buckets":[{"val":"p","count":1},{"val":"q","count":1}]}},{"val":"y","count":1,"inner":{"buckets":[{"val":"p","count":1}]}}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, wholeDomainStatsStayUnderOpsWithoutDocs) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "price_i", (int64_t)10),
    flatdoc("id", "2", "price_i", (int64_t)30),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->avg("average", "price_i");
  req->min("empty", "other_i");
  req->sum("empty_sum", "other_i");
  req->sum("total", "price_i");
  req->execute(false);
  ASSERT_OK(req);

  // average and total read one column, so they run as one op and are emitted
  // together.
  EXPECT_EQ(R"({"ops":{"average":20.0,"total":40,"empty":null,"empty_sum":null}})",
            renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, rowsFormatRendersDocObjects) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x", "n_i", (int64_t)5),
    flatdoc("id", "2"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("q").allQuery().fields({"id", "cat_s", "n_i"})
      .documentFormat(api::DocFormat::ROWS).limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  // Row maps signal missing structurally: doc 2 has no cat_s/n_i keys.
  EXPECT_EQ(
      R"({"ops":{"q":{"docs":[{"id":"1","cat_s":"x","n_i":5},{"id":"2"}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, namedDocListAndFacetRemainUnderOps) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x"),
    flatdoc("id", "2", "cat_s", "x"),
    flatdoc("id", "3", "cat_s", "y"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("hits").allQuery().fields({"id"}).limit(2).countLimit();
  req->facet("cats", "cat_s").limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"hits":{"found":3,"docs":[{"id":"1"},{"id":"2"}]},"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, shorthandUnwrapsImplicitQ) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x"),
    flatdoc("id", "2", "cat_s", "x"),
    flatdoc("id", "3", "cat_s", "y"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  auto& td = req->topDocs("q");
  td.allQuery().fields({"id"}).limit(1).countLimit();
  td.facet("cats", "cat_s").limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"found":3,"docs":[{"id":"1"}],"ops":{"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}]}}})",
      renderOperations(req->responses[0]->proto, true));
  EXPECT_EQ(
      R"({"ops":{"q":{"found":3,"docs":[{"id":"1"}],"ops":{"cats":{"buckets":[{"val":"x","count":2},{"val":"y","count":1}]}}}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, secondDocListRendersItsNestedOps) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1", "cat_s", "x"),
    flatdoc("id", "2", "cat_s", "y"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("first").allQuery().fields({"id"}).limit(1).countLimit();
  auto& second = req->topDocs("second");
  second.allQuery().fields({"id"}).limit(1);
  second.facet("cats", "cat_s").limit(-1);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"first":{"found":2,"docs":[{"id":"1"}]},"second":{"docs":[{"id":"1"}],"ops":{"cats":{"buckets":[{"val":"x","count":1},{"val":"y","count":1}]}}}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, everyDocListRendersUnderOps) {
  CollectionHelper helper;
  helper.indexAll(std::array{
    flatdoc("id", "1"),
    flatdoc("id", "2"),
    flatdoc("id", "3"),
  }, UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main");
  req->topDocs("first").allQuery().fields({"id"}).limit(1).countLimit();
  req->topDocs("second").allQuery().fields({"id"}).limit(2);
  req->execute(false);
  ASSERT_OK(req);

  EXPECT_EQ(
      R"({"ops":{"first":{"found":3,"docs":[{"id":"1"}]},"second":{"docs":[{"id":"1"},{"id":"2"}]}}})",
      renderOperations(req->responses[0]->proto));
}

TEST_F(JsonResponseTest, integerStringOptionUsesSafeBoundariesAndPreservesUnsignedValues) {
  std::pmr::monotonic_buffer_resource mr;
  constexpr int64_t safe = (int64_t{1} << 53) - 1;
  const std::array<int64_t, 6> values{safe, safe + 1, -safe, -safe - 1, INT64_MIN, INT64_MAX};
  api::SearchResponse response;
  api::build::opsSlot(response.ops, 1, "values", mr)->kind = api::ArrInt{.v = values};
  const std::string numbers = R"({"ops":{"values":[9007199254740991,9007199254740992,-9007199254740991,-9007199254740992,-9223372036854775808,9223372036854775807]}})";
  EXPECT_EQ(numbers, renderSearchResponseBody(response));
  EXPECT_EQ(numbers, renderSearchResponseBody(response, false, {}));
  EXPECT_EQ(R"({"ops":{"values":[9007199254740991,"9007199254740992",-9007199254740991,"-9007199254740992","-9223372036854775808","9223372036854775807"]}})",
      renderSearchResponseBody(response, false, {.int64Str = true}));

  api::ExecutionProfilePiece piece;
  piece.elapsed_us = UINT64_MAX;
  api::ExecutionProfileOp profile;
  profile.name = "timing";
  profile.pieces = {&piece, 1};
  response.profile.emplace().ops = {&profile, 1};
  EXPECT_NE(std::string::npos, renderSearchResponseBody(response).find(R"("elapsed_us":18446744073709551615)"));
  EXPECT_NE(std::string::npos, renderSearchResponseBody(response, false, {.int64Str = true}).find(
      R"("elapsed_us":"18446744073709551615")"));
}

TEST_F(JsonResponseTest, integerStringOptionRecursesThroughMapsAndArrays) {
  std::pmr::monotonic_buffer_resource mr;
  api::SearchResponse response;
  api::Map map;
  api::build::opsSlot(map.fields, 1, "x", mr)->kind = INT64_MAX;
  const std::array<api::Val, 2> values{api::Val{.kind = map}, api::Val{.kind = INT64_MIN}};
  api::build::opsSlot(response.ops, 1, "nested", mr)->kind = api::ArrVal{.v = values};
  EXPECT_EQ(R"({"ops":{"nested":[{"x":9223372036854775807},-9223372036854775808]}})",
      renderSearchResponseBody(response));
  EXPECT_EQ(R"({"ops":{"nested":[{"x":"9223372036854775807"},"-9223372036854775808"]}})",
      renderSearchResponseBody(response, false, {.int64Str = true}));
}

TEST_F(JsonResponseTest, integerStringOptionCoversDocsHeadersAndScalarCounts) {
  std::pmr::monotonic_buffer_resource mr;
  api::SearchResponse response;
  auto& docs = api::build::opsSlot(response.ops, 1, "q", mr)->kind.emplace<api::DocList>();
  docs.found = INT64_MAX;
  docs.found_docs = 1;
  auto runs = renderDocRuns(response, false, {.int64Str = true});
  ASSERT_EQ(1u, runs.size());
  DocLinesState state;
  std::string marker;
  ASSERT_TRUE(frameDocRun(runs[0], state, {}, marker, {.int64Str = true}));
  EXPECT_EQ(R"({"_header_":{"found":"9223372036854775807","found_docs":1}})" "\n", marker);
}

TEST_F(JsonResponseTest, integerStringOptionCoversFacetBoundsGroupKeysAndRanks) {
  CollectionHelper helper;
  constexpr int64_t big = int64_t{1} << 53;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "key_i", big),
      flatdoc("id", "b", "key_i", big)}, UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"json({"query":"*:*","fields":["id"],"get_scores":true,"sort":"key_i asc",
    "collapse":{"field":["key_i"],"head_sort":"id desc"},"ops":{
      "values":{"field_facet":{"field":"key_i"}},
      "bounds":{"range_facet":{"field":"key_i","start":9007199254740992,"end":9007199254740994,"gap":1}},
      "metric":"min(key_i)"}})json", req->rawRequest(), req->mr);
  req->execute(false);
  ASSERT_OK(req);
  const auto& response = req->responses[0]->proto;
  auto text = renderSearchResponseBody(response, true, {.int64Str = true});
  for (auto part : {R"("_group_":{"val":"9007199254740992","rank":["9007199254740992"]})",
                    R"("val":"9007199254740992","count":1)",
                    R"("val":["9007199254740992","9007199254740993"],"count":1)",
                    R"("metric":"9007199254740992")"}) {
    EXPECT_NE(std::string::npos, text.find(part)) << text;
  }
  auto runs = renderDocRuns(response, false, {.int64Str = true});
  ASSERT_EQ(1u, runs.size());
  EXPECT_NE(std::string::npos, runs[0].body.find(R"("rank":["9007199254740992"])"));
}

} // namespace luxir::test
