// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Golden-wire tests for the Luxir JSON dialect (src/luxir/api/json_dialect.h): literal
// JSON text in/out, pinning the surface as a contract rather than a self-round-trip.
// Val is untagged (a raw JSON value): reads dispatch on the token, writes render the arm
// bare. Map is a plain object; Vector is a bare number array.
#include <gtest/gtest.h>

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <memory_resource>
#include <random>
#include <string>
#include <variant>
#include <vector>

#include <fmt/format.h>

#include "luxir/api/luxir_types.hpp"
#include "luxir/api/build.h"
#include "luxir/api/padded_input.h"
#include "luxir/schema/Schema.h"

namespace {
using namespace std::string_view_literals;
namespace P = luxir::api;
namespace B = luxir::api::build;

P::Val readVal(std::string_view json, std::pmr::memory_resource& mr) {
  P::Val v;
  EXPECT_TRUE(P::read_json(v, json, mr)) << json;
  return v;
}

std::string writeVal(const P::Val& v) {
  std::string out;
  EXPECT_TRUE(P::write_json(v, out));
  return out;
}

TEST(JsonDialect, ValReadsUntagged) {
  std::pmr::monotonic_buffer_resource mr;

  EXPECT_EQ(std::get<std::string_view>(readVal(R"("x")", mr).kind), "x");
  EXPECT_EQ(std::get<std::int64_t>(readVal("3", mr).kind), 3);
  EXPECT_EQ(std::get<std::int64_t>(readVal("9223372036854775807", mr).kind), INT64_MAX);
  EXPECT_EQ(std::get<double>(readVal("3.5", mr).kind), 3.5);
  EXPECT_EQ(std::get<double>(readVal("-1e3", mr).kind), -1000.0);
  EXPECT_EQ(std::get<bool>(readVal("true", mr).kind), true);
  EXPECT_TRUE(readVal("null", mr).isNull());

  // homogeneous arrays collapse to the typed arm; ints promote among doubles
  { auto v = readVal("[1,2]", mr);   ASSERT_TRUE(std::holds_alternative<P::ArrInt>(v.kind));
    EXPECT_EQ(std::get<P::ArrInt>(v.kind).v[1], 2); }
  { auto v = readVal("[1,2.5]", mr); ASSERT_TRUE(std::holds_alternative<P::ArrDouble>(v.kind));
    EXPECT_EQ(std::get<P::ArrDouble>(v.kind).v[0], 1.0); }
  { auto v = readVal(R"(["a","b"])", mr); ASSERT_TRUE(std::holds_alternative<P::ArrStr>(v.kind));
    EXPECT_EQ(std::get<P::ArrStr>(v.kind).v[1], "b"sv); }
  // mixed, empty, and nested arrays stay generic
  EXPECT_TRUE(std::holds_alternative<P::ArrVal>(readVal(R"([1,"a"])", mr).kind));
  EXPECT_TRUE(std::holds_alternative<P::ArrVal>(readVal("[]", mr).kind));
  { auto v = readVal("[[1],[2,3]]", mr);
    const auto& a = std::get<P::ArrVal>(v.kind);
    ASSERT_EQ(a.v.size(), 2u);
    EXPECT_EQ(std::get<P::ArrInt>(a.v[1].kind).v[1], 3); }

  // objects are Map (no "fields" wrapper level)
  { auto v = readVal(R"({"a":1,"b":"x"})", mr);
    const auto& m = std::get<P::Map>(v.kind);
    ASSERT_EQ(m.fields.size(), 2u);
    EXPECT_EQ(std::get<std::int64_t>((**m.fields.find("a")).kind), 1);
    EXPECT_EQ(std::get<std::string_view>((**m.fields.find("b")).kind), "x"); }
}

// Number arrays: typed arm, exact int64, promotion, and shortest-repr double round-trip.
TEST(JsonDialect, ValNumberArrays) {
  std::pmr::monotonic_buffer_resource mr;
  auto ints = [&](std::string_view json) { return std::get<P::ArrInt>(readVal(json, mr).kind).v; };
  auto dbls = [&](std::string_view json) { return std::get<P::ArrDouble>(readVal(json, mr).kind).v; };

  { auto v = ints("[9223372036854775807,-9223372036854775808,9007199254740993,-0,0]");
    ASSERT_EQ(v.size(), 5u);
    EXPECT_EQ(v[0], INT64_MAX);
    EXPECT_EQ(v[1], INT64_MIN);
    EXPECT_EQ(v[2], 9007199254740993);  // 2^53 + 1 stays exact
    EXPECT_EQ(v[3], 0); }
  { auto v = dbls(" [ 1 ,\n2.5\t, -0.0 , 1e2, 1E-2, -2.5e+3, 0.12345 ] ");
    ASSERT_EQ(v.size(), 7u);
    EXPECT_EQ(v[0], 1.0);
    EXPECT_EQ(v[1], 2.5);
    EXPECT_TRUE(std::signbit(v[2]));
    EXPECT_EQ(v[3], 100.0);
    EXPECT_EQ(v[4], 0.01);
    EXPECT_EQ(v[5], -2500.0);
    EXPECT_EQ(v[6], 0.12345); }
  // ints before and after the first double promote exactly like (double)int64
  { auto v = dbls("[9007199254740993,0.5,9007199254740993]");
    EXPECT_EQ(v[0], (double)9007199254740993);
    EXPECT_EQ(v[2], (double)9007199254740993); }

  // non-number elements keep the generic arm, whatever position they take
  { auto v = readVal(R"([1,2.5,"a",null])", mr);
    const auto& a = std::get<P::ArrVal>(v.kind).v;
    ASSERT_EQ(a.size(), 4u);
    EXPECT_EQ(std::get<std::int64_t>(a[0].kind), 1);
    EXPECT_EQ(std::get<double>(a[1].kind), 2.5);
    EXPECT_EQ(std::get<std::string_view>(a[2].kind), "a"); }
  { auto v = readVal("[1.5,[2]]", mr);
    const auto& a = std::get<P::ArrVal>(v.kind).v;
    EXPECT_EQ(std::get<double>(a[0].kind), 1.5);
    EXPECT_EQ(std::get<P::ArrInt>(a[1].kind).v[0], 2); }
  { auto v = readVal("[[1,2.5],[3]]", mr);
    const auto& a = std::get<P::ArrVal>(v.kind).v;
    EXPECT_EQ(std::get<P::ArrDouble>(a[0].kind).v[0], 1.0);
    EXPECT_EQ(std::get<P::ArrInt>(a[1].kind).v[0], 3); }
  EXPECT_TRUE(std::holds_alternative<P::ArrVal>(readVal("[ ]", mr).kind));

  // inside an object, and longer than any fixed-size buffer
  { P::Map m;
    std::string json = R"({"v":[)";
    for (int i = 0; i < 3000; i++) json += (i ? "," : "") + std::to_string(i);
    json += R"(],"x":1})";
    ASSERT_TRUE(P::read_json(m, json, mr));
    auto v = std::get<P::ArrInt>((**m.fields.find("v")).kind).v;
    ASSERT_EQ(v.size(), 3000u);
    EXPECT_EQ(v[2999], 2999);
    EXPECT_EQ(std::get<std::int64_t>((**m.fields.find("x")).kind), 1); }

  // shortest-repr doubles (random bits and short decimals) round-trip bit-exactly
  std::mt19937_64 rng(7);
  std::string json = "[";
  std::vector<double> expected;
  while (expected.size() < 3000) {
    double d = expected.size() % 2 ? (double)(int64_t)(rng() % 200001) / 1e5 - 1.0
                                   : std::bit_cast<double>(rng());
    if (!std::isfinite(d)) continue;
    std::string s = fmt::format("{}", d);
    if (s.find_first_of(".e") == std::string::npos) s += ".0";
    json += (expected.empty() ? "" : ",") + s;
    expected.push_back(d);
  }
  json += "]";
  auto v = dbls(json);
  ASSERT_EQ(v.size(), expected.size());
  for (size_t i = 0; i < v.size(); i++) {
    EXPECT_EQ(std::bit_cast<uint64_t>(v[i]), std::bit_cast<uint64_t>(expected[i])) << expected[i];
  }
}

// Composite cursor components have independent types, even for an all-number array.
TEST(JsonDialect, CompositeCursor) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchOp op, decoded;
  ASSERT_TRUE(P::read_json(op, R"({"composite_facet":{"after":[9007199254740993,0.5]}})", mr));
  std::vector<std::byte> wire;
  ASSERT_TRUE(P::encode(op, wire));
  ASSERT_TRUE(P::decode(decoded, P::copyToPaddedInput(wire, mr), mr));
  auto keys = std::get<P::CompositeFacet>(decoded.kind).after;
  ASSERT_EQ(2u, keys.size());
  EXPECT_EQ(std::get<int64_t>(keys[0].kind), 9007199254740993);
  EXPECT_EQ(std::get<double>(keys[1].kind), 0.5);
}

// Malformed numbers stay JSON errors, as scalars and in any array position.
TEST(JsonDialect, ValNumberRejects) {
  std::pmr::monotonic_buffer_resource mr;
  for (std::string bad : {"01", "-01", "1.", ".5", "+1", "-", "NaN", "Infinity", "1e", "1e+",
                          "9223372036854775808", "-9223372036854775809",
                          "123456789012345678901", "0x10", "1.5.2"}) {
    for (const std::string& json : {bad, "[" + bad + "]", "[1," + bad + "]", "[1.5," + bad + ",2]"}) {
      P::Val v;
      EXPECT_FALSE(P::read_json(v, json, mr)) << json;
    }
  }
  for (std::string_view bad : {"[1,]", "[1 2]", "[1,,2]", "[1,2", "[1", "[1.5}", "[,1]"}) {
    P::Val v;
    EXPECT_FALSE(P::read_json(v, bad, mr)) << bad;
  }
}

TEST(JsonDialect, SearchRequestUnifiedRoot) {
  std::pmr::monotonic_buffer_resource mr;

  // full form: ops binds to the request
  { P::SearchRequest r;
    ASSERT_TRUE(P::read_json(r, R"({"ops":{"a":{"top_docs":{"limit":3}}},"time_zone":"UTC"})", mr));
    EXPECT_FALSE(r.json_shorthand);
    ASSERT_EQ(1u, r.ops.size());
    EXPECT_EQ(3, *std::get<P::TopDocs>((**r.ops.find("a")).kind).limit);
    EXPECT_EQ("UTC", r.time_zone); }

  // shorthand: root TopDocs keys register as ops["q"]; request-level keys mix in
  { P::SearchRequest r;
    ASSERT_TRUE(P::read_json(r,
        R"({"query":"title_w:dune","limit":5,"max_parallel":-1,"time_zone":"UTC","count_limit":-1})", mr));
    EXPECT_TRUE(r.json_shorthand);
    EXPECT_EQ(-1, r.max_parallel);
    EXPECT_EQ("UTC", r.time_zone);
    ASSERT_EQ(1u, r.ops.size());
    const auto& td = std::get<P::TopDocs>((**r.ops.find("q")).kind);
    EXPECT_EQ(5, *td.limit);
    EXPECT_EQ(-1, td.count_limit);
    ASSERT_TRUE(td.query.has_value());
    EXPECT_EQ("title_w:dune", std::get<P::ExprQuery>(td.query->kind).q); }

  // shorthand + "ops": ops are the shorthand op's SUB-ops (facets under the query)
  { P::SearchRequest r;
    ASSERT_TRUE(P::read_json(r,
        R"({"ops":{"cats":{"field_facet":{"field":"cat_s"}}},"query":"title_w:dune"})", mr));
    EXPECT_TRUE(r.json_shorthand);
    ASSERT_EQ(1u, r.ops.size());
    const auto& td = std::get<P::TopDocs>((**r.ops.find("q")).kind);
    ASSERT_EQ(1u, td.ops.size());
    EXPECT_EQ("cat_s", std::get<P::FieldFacet>((**td.ops.find("cats")).kind).field); }

  // unknown root key stays a strict error in every form
  { P::SearchRequest r;
    EXPECT_FALSE(P::read_json(r, R"({"query":"title_w:dune","limt":10})", mr)); }
  { P::SearchRequest r;
    EXPECT_FALSE(P::read_json(r, R"({"ops":{},"bogus":1})", mr)); }
}

TEST(JsonDialect, SearchRequestSecondPassOverlay) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchRequest r;
  ASSERT_TRUE(P::read_json(r, R"({
    "request_id":"body",
    "ops":{
      "q":{"top_docs":{
        "query":"title_w:body",
        "limit":20,
        "fields":["body_a","body_b"],
        "sort":[{"field":"old_i","dir":"asc"}]
      }},
      "cats":{"field_facet":{"field":"cat_s"}}
    }
  })", mr));

  ASSERT_TRUE(P::merge_json(r, R"({
    "request_id":"url",
    "limit":3,
    "fields":["url_a"],
    "sort":[{"field":"new_i","dir":"desc"}]
  })", mr));

  EXPECT_EQ("url", r.request_id);
  EXPECT_FALSE(r.json_shorthand);
  ASSERT_EQ(2u, r.ops.size());
  EXPECT_EQ("cat_s", std::get<P::FieldFacet>((**r.ops.find("cats")).kind).field);
  const auto& td = std::get<P::TopDocs>((**r.ops.find("q")).kind);
  EXPECT_EQ(3, *td.limit);
  ASSERT_TRUE(td.query.has_value());
  EXPECT_EQ("title_w:body", std::get<P::ExprQuery>(td.query->kind).q);
  ASSERT_EQ(1u, td.fields.size());
  EXPECT_EQ("url_a", td.fields[0]);
  ASSERT_EQ(1u, td.sort.size());
  EXPECT_EQ("new_i", td.sort[0].expr);
  EXPECT_EQ(P::SortSpec::SortDir::DESC, td.sort[0].dir);
}

TEST(JsonDialect, SortClauseStringForm) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchRequest r;
  ASSERT_TRUE(P::read_json(r, R"({
    "query":"title_w:dune",
    "sort":["year_i desc", "  score  ", " add(price_i, 1) asc ", {"field":"id"}]
  })", mr));
  const auto& td = std::get<P::TopDocs>((**r.ops.find("q")).kind);
  ASSERT_EQ(4u, td.sort.size());
  EXPECT_EQ("year_i", td.sort[0].expr);
  EXPECT_EQ(P::SortSpec::SortDir::DESC, td.sort[0].dir);
  EXPECT_EQ("score", td.sort[1].expr);
  EXPECT_EQ(P::SortSpec::SortDir::UNKNOWN, td.sort[1].dir);
  EXPECT_EQ("add(price_i, 1)", td.sort[2].expr);
  EXPECT_EQ(P::SortSpec::SortDir::ASC, td.sort[2].dir);
  EXPECT_EQ("id", td.sort[3].expr);

  P::SearchRequest one;
  ASSERT_TRUE(P::read_json(one, R"({"query":"title_w:dune","sort":"year_i desc"})", mr));
  const auto& td1 = std::get<P::TopDocs>((**one.ops.find("q")).kind);
  ASSERT_EQ(1u, td1.sort.size());
  EXPECT_EQ("year_i", td1.sort[0].expr);
  EXPECT_EQ(P::SortSpec::SortDir::DESC, td1.sort[0].dir);

  P::SearchRequest obj;
  ASSERT_TRUE(P::read_json(obj, R"({"ops":{"q":{"top_docs":{"sort":{"field":"id","dir":"asc"}}}}})", mr));
  const auto& td2 = std::get<P::TopDocs>((**obj.ops.find("q")).kind);
  ASSERT_EQ(1u, td2.sort.size());
  EXPECT_EQ("id", td2.sort[0].expr);
  EXPECT_EQ(P::SortSpec::SortDir::ASC, td2.sort[0].dir);

  for (const char* bad : {R"({"sort":[""]})", R"({"sort":["  "]})", R"({"sort":["desc"]})",
                          R"({"sort":[" asc "]})", R"({"sort":""})", R"({"sort":"desc"})"}) {
    P::SearchRequest r2;
    EXPECT_FALSE(P::read_json(r2, bad, mr)) << bad;
  }
}

TEST(JsonDialect, SearchRequestShorthandOpsNamedQStaysSubOp) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchRequest r;
  ASSERT_TRUE(P::read_json(r, R"({
    "ops":{"q":{"field_facet":{"field":"cat_s"}}},
    "query":"title_w:dune"
  })", mr));

  ASSERT_EQ(1u, r.ops.size());
  const auto& td = std::get<P::TopDocs>((**r.ops.find("q")).kind);
  ASSERT_EQ(1u, td.ops.size());
  EXPECT_EQ("cat_s", std::get<P::FieldFacet>((**td.ops.find("q")).kind).field);
}

TEST(JsonDialect, FacetSelectionsUseLowercaseEnumNames) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchOp field;
  ASSERT_TRUE(P::read_json(field, R"({"field_facet":{"field":"tag_ss",
    "selected":["x","y"],"selection_mode":"all"}})", mr));
  const auto& fieldFacet = std::get<P::FieldFacet>(field.kind);
  ASSERT_TRUE(fieldFacet.selected.has_value());
  const auto& fieldSelected = std::get<P::ArrStr>(fieldFacet.selected->kind).v;
  ASSERT_EQ(2u, fieldSelected.size());
  EXPECT_EQ("x", fieldSelected[0]);
  EXPECT_EQ(P::SelectionMode::ALL, fieldFacet.selection_mode);
  std::string encoded;
  ASSERT_TRUE(P::write_json(field, encoded));
  EXPECT_TRUE(encoded.contains("\"selected\":[\"x\",\"y\"]"));
  EXPECT_NE(std::string::npos, encoded.find(R"("selection_mode":"all")"));

  P::SearchOp range;
  ASSERT_TRUE(P::read_json(range, R"({"range_facet":{"field":"price_i",
    "start":0,"end":20,"gap":10,"selected":[10]}})", mr));
  const auto& rangeFacet = std::get<P::RangeFacet>(range.kind);
  ASSERT_TRUE(rangeFacet.selected.has_value());
  const auto& rangeSelected = std::get<P::ArrInt>(rangeFacet.selected->kind).v;
  ASSERT_EQ(1u, rangeSelected.size());
  EXPECT_EQ(10, rangeSelected[0]);
  EXPECT_EQ(P::SelectionMode::ANY, rangeFacet.selection_mode);
}

TEST(JsonDialect, ValWritesUntagged) {
  std::pmr::monotonic_buffer_resource mr;
  P::Val v;

  v.kind.emplace<float>(1.5f);
  EXPECT_EQ(writeVal(v), "1.5");

  static constexpr std::byte bin[] = {std::byte{1}, std::byte{2}};
  v.kind.emplace<::hpp_proto::bytes_view>(B::arenaBytes(mr, bin));
  EXPECT_EQ(writeVal(v), R"("AQI=")");  // bytes render as base64 strings

  v.kind.emplace<std::monostate>();
  EXPECT_EQ(writeVal(v), "null");

  auto& vec = v.kind.emplace<P::Vector>();
  EXPECT_EQ(writeVal(v), "null");  // no encoding set
  float* f = B::allocArray(vec.f32.emplace().v, 2, mr);
  f[0] = 0.5f; f[1] = 1.5f;
  EXPECT_EQ(writeVal(v), "[0.5,1.5]");  // Vector is a bare number array
}

TEST(JsonDialect, VectorReadsBareArray) {
  std::pmr::monotonic_buffer_resource mr;
  P::Vector v;
  ASSERT_TRUE(P::read_json(v, "[0.5,1.5]", mr));
  ASSERT_TRUE(v.f32.has_value());
  ASSERT_EQ(v.f32->v.size(), 2u);
  EXPECT_EQ(v.f32->v[1], 1.5f);
  ASSERT_TRUE(P::read_json(v, "null", mr));
  EXPECT_FALSE(v.f32.has_value());
}

TEST(JsonDialect, ValInMessageContext) {
  std::pmr::monotonic_buffer_resource mr;
  P::Match m;
  ASSERT_TRUE(P::read_json(m, R"({"field":"title","val":"dune"})", mr));
  EXPECT_EQ(m.field, "title");
  ASSERT_TRUE(m.val.has_value());
  EXPECT_EQ(std::get<std::string_view>(m.val->kind), "dune");
}

TEST(JsonDialect, MatchSugar) {
  std::pmr::monotonic_buffer_resource mr;
  P::Match m;
  ASSERT_TRUE(P::read_json(m, R"({"title_w":"dune"})", mr));
  EXPECT_EQ(m.field, "title_w");
  EXPECT_EQ(std::get<std::string_view>(m.val->kind), "dune");

  m = {};
  ASSERT_TRUE(P::read_json(m, R"({"long_price_field_i":42,"operator":"and","min_match":1})", mr));
  EXPECT_EQ(m.field, "long_price_field_i");
  EXPECT_EQ(std::get<std::int64_t>(m.val->kind), 42);
  EXPECT_EQ(m.operator_, P::Match::Operator::AND);
  EXPECT_EQ(m.min_match, 1);

  m = {};
  ASSERT_TRUE(P::read_json(m, R"({"analyzer":"english","keyword":"dune"})", mr));
  EXPECT_EQ(m.field, "keyword");
  EXPECT_EQ(m.analyzer, "english");
  EXPECT_EQ(std::get<std::string_view>(m.val->kind), "dune");

  m = {};
  ASSERT_TRUE(P::read_json(m, R"({"title_w":"dune","fuzziness":"AUTO:3,6","prefix_length":0,)"
                              R"("max_expansions":9,"transpositions":false,)"
                              R"("fuzzy_rewrite":"top_terms"})", mr));
  EXPECT_EQ(m.field, "title_w");
  EXPECT_EQ(*m.fuzziness, "AUTO:3,6");
  EXPECT_EQ(*m.prefix_length, 0);
  EXPECT_EQ(*m.max_expansions, 9);
  EXPECT_FALSE(*m.transpositions);
  EXPECT_EQ(*m.fuzzy_rewrite, P::FuzzyRewrite::TOP_TERMS);

  // two unknown keys / sugar mixed with explicit field or val are rejected
  EXPECT_FALSE(P::read_json(m, R"({"a":"x","b":"y"})", mr));
  EXPECT_FALSE(P::read_json(m, R"({"field":"a","b":"y"})", mr));
  std::string err;
  EXPECT_FALSE(P::read_json(m, R"({"title_w":"x","val":"y"})", mr, &err));
  EXPECT_FALSE(err.empty());
}

TEST(JsonDialect, FuzzyOptions) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(q, R"({"fuzzy":{"field":"name_s","term":"smith",)"
                              R"("fuzziness":"AUTO:4,8","transpositions":false,)"
                              R"("rewrite":"constant_score","rewrite_size":3}})", mr));
  const auto& f = std::get<P::FuzzyQuery>(q.kind);
  EXPECT_EQ(*f.fuzziness, "AUTO:4,8");
  EXPECT_FALSE(*f.transpositions);
  EXPECT_EQ(f.rewrite, P::FuzzyRewrite::CONSTANT_SCORE);
  EXPECT_EQ(f.rewrite_size, 3);
}

TEST(JsonDialect, RangeQuery) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(q, R"({"range":{"field":"year_i","gte":1960,"lt":1970}})", mr));
  const auto& r = std::get<P::RangeQuery>(q.kind);
  EXPECT_EQ(r.field, "year_i");
  ASSERT_TRUE(r.gte.has_value());
  EXPECT_EQ(std::get<std::int64_t>(r.gte->kind), 1960);
  EXPECT_FALSE(r.gt.has_value());
  ASSERT_TRUE(r.lt.has_value());
  EXPECT_EQ(std::get<std::int64_t>(r.lt->kind), 1970);
  EXPECT_FALSE(r.lte.has_value());
}

TEST(JsonDialect, KnnQueryEngineKnobsNest) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(q,
      R"({"knn":{"field":"embedding_v","query":[0.5,1.5],"k":3,"refine_candidates":40,)"
      R"("ivf":{"nprobe":2,"min_scan_fraction":0.25}}})", mr));
  const auto& k = std::get<P::KnnQuery>(q.kind);
  EXPECT_EQ(k.field, "embedding_v");
  EXPECT_EQ(k.k, 3);
  EXPECT_EQ(k.refine_candidates, 40);
  ASSERT_TRUE(k.ivf.has_value());
  EXPECT_EQ(k.ivf->nprobe, 2);
  EXPECT_EQ(k.ivf->min_scan_fraction, 0.25f);

  // engine knobs are only accepted inside their engine object
  q = {};
  EXPECT_FALSE(P::read_json(q,
      R"({"knn":{"field":"embedding_v","query":[0.5],"k":1,"nprobe":2}})", mr));
  ASSERT_TRUE(P::read_json(q, R"({"knn":{"field":"embedding_v","query":[0.5],"k":1}})", mr));
  EXPECT_FALSE(std::get<P::KnnQuery>(q.kind).ivf.has_value());
}

TEST(JsonDialect, AnyOfQueryCanonicalForm) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(
      q, R"({"any_of":{"field":"brand_s","values":["acme","globex"]}})", mr));
  const auto& anyOf = std::get<P::AnyOfQuery>(q.kind);
  EXPECT_EQ("brand_s", anyOf.field);
  ASSERT_TRUE(anyOf.values.has_value());
  const auto& values = std::get<P::ArrStr>(anyOf.values->kind).v;
  ASSERT_EQ(2u, values.size());
  EXPECT_EQ("globex", values[1]);

  std::string canonical;
  ASSERT_TRUE(P::write_json(q, canonical));
  EXPECT_EQ(
      R"({"any_of":{"field":"brand_s","values":["acme","globex"]}})",
      canonical);
}

TEST(JsonDialect, ExistsQuery) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(q, R"({"exists":{"field":"body_w"}})", mr));
  EXPECT_EQ("body_w", std::get<P::ExistsQuery>(q.kind).field);

  std::string canonical;
  ASSERT_TRUE(P::write_json(q, canonical));
  EXPECT_EQ(R"({"exists":{"field":"body_w"}})", canonical);

  // Tag 4 used to be a bare field arm. The old object spelling is not an arm.
  P::Query old;
  EXPECT_FALSE(P::read_json(old, R"({"field":"body_w"})", mr));
}

TEST(JsonDialect, QueryBareStringIsExprSugar) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  ASSERT_TRUE(P::read_json(q, R"("status:active AND year_i:>=1960")", mr));
  const auto& e = std::get<P::ExprQuery>(q.kind);
  EXPECT_EQ(e.q, "status:active AND year_i:>=1960");

  // the sugar composes anywhere a query object goes, e.g. TopDocs.query
  P::TopDocs td;
  ASSERT_TRUE(P::read_json(td, R"({"query":"tag_s:scifi","limit":5})", mr));
  ASSERT_TRUE(td.query.has_value());
  EXPECT_EQ(std::get<P::ExprQuery>(td.query->kind).q, "tag_s:scifi");

  // canonical object arms still read through the same dispatch
  P::Query m;
  ASSERT_TRUE(P::read_json(m, R"({"match":{"title_w":"dune"}})", mr));
  EXPECT_EQ(std::get<P::Match>(m.kind).field, "title_w");
  P::Query bad;
  EXPECT_FALSE(P::read_json(bad, R"({"not_an_arm":1})", mr));

  // a Query object IS the oneof: a second arm is an error, not last-wins
  P::Query two;
  EXPECT_FALSE(P::read_json(two, R"({"match":{"title_w":"dune"},"all":true})", mr));
}

TEST(JsonDialect, FilterBareAndRoutedForms) {
  std::pmr::monotonic_buffer_resource mr;

  P::TopDocs td;
  ASSERT_TRUE(P::read_json(
      td,
      R"({"filter":["brand_s:acme",{"match":{"status_s":"active"}},{"query":"price_i:<1000","except_ops":["brands"]}]})",
      mr));
  ASSERT_EQ(3u, td.filter.size());
  ASSERT_TRUE(td.filter[0].query.has_value());
  EXPECT_EQ("brand_s:acme",
            std::get<P::ExprQuery>(td.filter[0].query->kind).q);
  EXPECT_TRUE(td.filter[0].except_ops.empty());
  ASSERT_TRUE(td.filter[1].query.has_value());
  EXPECT_EQ("status_s",
            std::get<P::Match>(td.filter[1].query->kind).field);
  EXPECT_TRUE(td.filter[1].except_ops.empty());
  ASSERT_TRUE(td.filter[2].query.has_value());
  ASSERT_EQ(1u, td.filter[2].except_ops.size());
  EXPECT_EQ("brands", td.filter[2].except_ops[0]);
}

TEST(JsonDialect, FilterSelectionReadsAndWrites) {
  std::pmr::monotonic_buffer_resource mr;
  for (auto [text, selection, options] : {
           std::tuple(R"({"filter":[{"query":"price_i:<10","selection":true}]})", true, R"(,"selection":true})"),
           {R"({"filter":[{"selection":true,"except_ops":["brands"],"query":"price_i:<10"}]})", true, R"(,"except_ops":["brands"],"selection":true})"},
           {R"({"filter":[{"query":"price_i:<10","selection":false}]})", false, ""}}) {
    P::TopDocs td;
    ASSERT_TRUE(P::read_json(td, text, mr)) << text;
    EXPECT_EQ(selection, td.filter[0].selection);
    std::string written;
    ASSERT_TRUE(P::write_json(td, written));
    EXPECT_TRUE(written.contains(options)) << written;
    EXPECT_EQ(selection, written.contains("selection")) << written;
  }
  for (const char* text : {R"({"filter":[{"query":"a_s:b"}]})", R"({"filter":[{"selection":true}]})",
                           R"({"filter":[{"query":"a_s:b","selection":1}]})", R"({"filter":[{"query":"a_s:b","selection":null}]})",
                           R"({"filter":[{"query":"a_s:b","selection":true,"selection":true}]})"}) {
    P::TopDocs td;
    EXPECT_FALSE(P::read_json(td, text, mr)) << text;
  }
}

TEST(JsonDialect, FilterRoutingWrapperIsStrict) {
  std::pmr::monotonic_buffer_resource mr;
  std::string err;

  P::TopDocs extra;
  EXPECT_FALSE(P::read_json(
      extra,
      R"({"filter":[{"query":"brand_s:acme","except_ops":["brands"],"extra":true}]})",
      mr, &err));
  EXPECT_NE(std::string::npos, err.find("filter[0]")) << err;
  EXPECT_NE(std::string::npos, err.find("extra")) << err;

  P::TopDocs empty;
  EXPECT_FALSE(P::read_json(
      empty,
      R"({"filter":[{"query":"brand_s:acme","except_ops":[]}]})",
      mr, &err));
  EXPECT_NE(std::string::npos, err.find("filter[0]")) << err;
  EXPECT_NE(std::string::npos, err.find("bare filter form")) << err;
}

TEST(JsonDialect, OpDomainUsesStrictKeysAndBareFilterQueries) {
  std::pmr::monotonic_buffer_resource mr;
  P::SearchOp op;
  ASSERT_TRUE(P::read_json(op, R"({"field_facet":{"field":"brand_s"},
    "domain":{"query":"stock_s:yes","apply_parent_filters":true,
      "filter":["color_s:red",{"match":{"size_s":"large"}}]}})", mr));
  ASSERT_TRUE(op.domain.has_value());
  ASSERT_TRUE(op.domain->query.has_value());
  EXPECT_EQ("stock_s:yes",
            std::get<P::ExprQuery>(op.domain->query->kind).q);
  EXPECT_EQ(true, op.domain->apply_parent_filters);
  ASSERT_EQ(2u, op.domain->filter.size());
  EXPECT_EQ("color_s:red",
            std::get<P::ExprQuery>(op.domain->filter[0].kind).q);
  EXPECT_EQ("size_s",
            std::get<P::Match>(op.domain->filter[1].kind).field);

  std::string encoded;
  ASSERT_TRUE(P::write_json(op, encoded));
  EXPECT_NE(std::string::npos, encoded.find("\"domain\""));
  EXPECT_NE(std::string::npos, encoded.find("\"apply_parent_filters\":true"));

  P::SearchOp unknown;
  std::string error;
  EXPECT_FALSE(P::read_json(unknown, R"json({"expr_op":"sum(price_i)",
    "domain":{"query":{"all":true},"unknown":1}})json", mr, &error));
  EXPECT_NE(std::string::npos, error.find("unknown")) << error;
}

TEST(JsonDialect, OptionalStringsOutliveJsonInput) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  std::string json = R"({"name":"red","fuzzy":{"field":"color","term":"red","fuzziness":"\u0041UTO"}})";
  ASSERT_TRUE(P::read_json(q, json, mr));
  // The HTTP body can be reused before the search runs. Cover both the
  // hand-written Query reader and the generated FuzzyQuery reader.
  std::memset(json.data(), 'Z', json.size());
  EXPECT_EQ("red", q.name);
  EXPECT_EQ("AUTO", std::get<P::FuzzyQuery>(q.kind).fuzziness);

  P::Query unnamed;
  ASSERT_TRUE(P::read_json(unnamed, R"({"all":true,"name":null})", mr));
  EXPECT_FALSE(unnamed.name);
}

TEST(JsonDialect, QueryBoostSiblingSugarAndArm) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query flat;
  ASSERT_TRUE(P::read_json(
      flat, R"({"match":{"title_w":"dune"},"boost":2})", mr));
  ASSERT_TRUE(std::holds_alternative<P::BoostQuery>(flat.kind));
  const auto& lifted = std::get<P::BoostQuery>(flat.kind);
  ASSERT_TRUE(lifted.query.has_value());
  ASSERT_TRUE(lifted.boost.has_value());
  EXPECT_FLOAT_EQ(2.0f, *lifted.boost);
  EXPECT_EQ("title_w", std::get<P::Match>(lifted.query->kind).field);

  std::string canonical;
  ASSERT_TRUE(P::write_json(flat, canonical));
  EXPECT_EQ(canonical,
            R"({"boost":{"query":{"match":{"field":"title_w","val":"dune"}},"boost":2}})");

  P::Query siblingFirst;
  ASSERT_TRUE(P::read_json(
      siblingFirst, R"({"boost":2,"match":{"title_w":"dune"}})", mr));
  EXPECT_TRUE(std::holds_alternative<P::BoostQuery>(siblingFirst.kind));

  P::Query arm;
  ASSERT_TRUE(P::read_json(
      arm,
      R"({"boost":{"query":{"match":{"title_w":"dune"}},"boost":2}})",
      mr));
  ASSERT_TRUE(std::holds_alternative<P::BoostQuery>(arm.kind));
  const auto& explicitArm = std::get<P::BoostQuery>(arm.kind);
  ASSERT_TRUE(explicitArm.query.has_value());
  EXPECT_FLOAT_EQ(2.0f, *explicitArm.boost);

  P::Query bad;
  EXPECT_FALSE(P::read_json(bad, R"({"boost":2})", mr));
  EXPECT_FALSE(P::read_json(
      bad, R"({"matc":{"title_w":"dune"},"boost":2})", mr));
}

TEST(JsonDialect, ExprQueryStringAndObjectForms) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query q;
  // bare string = q-only sugar on the arm itself
  ASSERT_TRUE(P::read_json(q, R"({"expr":"status:active"})", mr));
  EXPECT_EQ(std::get<P::ExprQuery>(q.kind).q, "status:active");

  // object form carries vars; values are untagged Vals
  P::Query qv;
  ASSERT_TRUE(P::read_json(qv, R"({"expr":{"q":"count_i:$n","vars":{"n":42}}})", mr));
  const auto& e = std::get<P::ExprQuery>(qv.kind);
  EXPECT_EQ(e.q, "count_i:$n");
  const auto* n = e.vars.find("n");
  ASSERT_NE(nullptr, n);
  EXPECT_EQ(std::get<std::int64_t>((*n)->kind), 42);

  // writes stay canonical: the structured object, not the string sugar
  std::string out;
  ASSERT_TRUE(P::write_json(q, out));
  EXPECT_EQ(out, R"({"expr":{"q":"status:active"}})");
}

TEST(JsonDialect, ExprOpStringAndObjectForms) {
  std::pmr::monotonic_buffer_resource mr;

  P::SearchOp bare;
  ASSERT_TRUE(P::read_json(bare, R"json("avg(price_i)")json", mr));
  ASSERT_TRUE(std::holds_alternative<P::ExprOp>(bare.kind));
  EXPECT_EQ("avg(price_i)", std::get<P::ExprOp>(bare.kind).expr);

  P::SearchOp arm;
  ASSERT_TRUE(P::read_json(
      arm, R"json({"expr_op":"sum(price_i) / $scale"})json", mr));
  ASSERT_TRUE(std::holds_alternative<P::ExprOp>(arm.kind));
  EXPECT_EQ("sum(price_i) / $scale", std::get<P::ExprOp>(arm.kind).expr);

  P::SearchOp object;
  ASSERT_TRUE(P::read_json(
      object,
      R"json({"expr_op":{"expr":"sum(price_i) * $scale","vars":{"scale":2}}})json",
      mr));
  const auto& expr = std::get<P::ExprOp>(object.kind);
  const auto* scale = expr.vars.find("scale");
  ASSERT_NE(nullptr, scale);
  EXPECT_EQ(2, (**scale).asInt());

  P::SearchRequest request;
  ASSERT_TRUE(P::read_json(
      request, R"json({"ops":{"metric":"avg(price_i)"}})json", mr));
  ASSERT_NE(nullptr, request.ops.find("metric"));
  EXPECT_EQ("avg(price_i)",
            std::get<P::ExprOp>((**request.ops.find("metric")).kind).expr);

  std::string out;
  ASSERT_TRUE(P::write_json(bare, out));
  EXPECT_EQ(R"json({"expr_op":{"expr":"avg(price_i)"}})json", out);
}

TEST(JsonDialect, SortSpecFieldAlias) {
  std::pmr::monotonic_buffer_resource mr;
  P::SortSpec sort;
  ASSERT_TRUE(P::read_json(sort, R"({"field":"price_i","dir":"asc"})", mr));
  EXPECT_EQ("price_i", sort.expr);
  EXPECT_EQ(P::SortSpec::SortDir::ASC, sort.dir);

  // The public output remains the expression-based canonical form.
  std::string out;
  ASSERT_TRUE(P::write_json(sort, out));
  EXPECT_EQ(R"({"expr":"price_i","dir":"asc"})", out);

  P::SortSpec longAsc, longDesc;
  EXPECT_FALSE(P::read_json(longAsc, R"({"expr":"price_i","dir":"ascending"})", mr));
  EXPECT_FALSE(P::read_json(longDesc, R"({"expr":"price_i","dir":"descending"})", mr));
}

TEST(JsonDialect, DepthLimitErrorsCleanly) {
  std::pmr::monotonic_buffer_resource mr;
  std::string deep(300, '[');
  deep += "1";
  deep.append(300, ']');
  P::Val v;
  EXPECT_FALSE(P::read_json(v, deep, mr));
}

// ---- schema (SchemaDef / FieldDef) golden wire text ----

TEST(JsonDialect, SchemaDefGoldenWire) {
  // The full friendly shape: name-keyed maps, lowercase enums, flattened
  // vector params, sparse presence. Literal text pins the public contract.
  constexpr std::string_view wire =
      R"({"fields":{"title":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf","fold"]},"stored":true},"year":{"type":"int","index":"range"},"vec":{"type":"vector","dims":4,"metric":"cosine","encoding":"sq8"},"bits":{"type":"vector","dims":64,"metric":"hamming","encoding":"bit"}},"templates":{"_x":{"type":"string","multi":true}}})";

  std::pmr::monotonic_buffer_resource mr;
  P::SchemaDef def;
  std::string err;
  ASSERT_TRUE(P::read_json(def, wire, mr, &err)) << err;

  const P::FieldDef* title = def.fields.at("title").operator->();
  ASSERT_NE(nullptr, title);
  EXPECT_EQ(P::FieldDef::FieldClass::TEXT, *title->type);
  EXPECT_EQ("unicode_word", title->analyzer->tokenizer->name);
  EXPECT_TRUE(*title->stored);
  const P::FieldDef* vec = def.fields.at("vec").operator->();
  ASSERT_NE(nullptr, vec);
  EXPECT_EQ(4, *vec->dims);
  EXPECT_EQ(P::VectorMetric::COSINE, *vec->metric);
  EXPECT_EQ(P::VectorEncoding::SQ8, *vec->encoding);
  EXPECT_FALSE(vec->stored.has_value()) << "sparse presence preserved";
  EXPECT_EQ(P::VectorMetric::HAMMING, *def.fields.at("bits")->metric);
  EXPECT_EQ(P::VectorEncoding::BIT, *def.fields.at("bits")->encoding);
  const P::FieldDef* tmpl = def.templates.at("_x").operator->();
  ASSERT_NE(nullptr, tmpl);
  EXPECT_EQ(P::FieldDef::MultiMode::DEFAULT, *tmpl->multi);

  // write(read(x)) is text-identity: the canonical form round-trips exactly.
  std::string out;
  ASSERT_TRUE(P::write_json(def, out));
  EXPECT_EQ(wire, out);
}

TEST(JsonDialect, FieldDefStringShorthand) {
  // {"year": "int"} == {"year": {"type": "int"}}; writes stay canonical.
  std::pmr::monotonic_buffer_resource mr;
  P::SchemaDef def;
  ASSERT_TRUE(P::read_json(def, R"({"fields":{"year":"int","tag":"string"}})", mr));
  const P::FieldDef* year = def.fields.at("year").operator->();
  ASSERT_NE(nullptr, year);
  EXPECT_EQ(P::FieldDef::FieldClass::INT, *year->type);
  EXPECT_EQ(P::FieldDef::FieldClass::STRING, *def.fields.at("tag")->type);

  std::string out;
  ASSERT_TRUE(P::write_json(def, out));
  EXPECT_EQ(R"({"fields":{"year":{"type":"int"},"tag":{"type":"string"}}})", out);
}

TEST(JsonDialect, MultiModeGoldenWireAndBinaryPresence) {
  for (auto [json, expected] : {
      std::pair{"false", P::FieldDef::MultiMode::SINGLE},
      {"true", P::FieldDef::MultiMode::DEFAULT},
      {R"("set")", P::FieldDef::MultiMode::SET},
      {R"("array")", P::FieldDef::MultiMode::ARRAY}}) {
    std::pmr::monotonic_buffer_resource mr;
    P::FieldDef def, decoded;
    std::string input = std::string(R"({"multi":)") + json + "}";
    ASSERT_TRUE(P::read_json(def, input, mr));
    EXPECT_EQ(expected, def.multi);
    std::string output;
    std::vector<std::byte> wire;
    ASSERT_TRUE(P::write_json(def, output));
    EXPECT_EQ(input, output);
    ASSERT_TRUE(P::encode(def, wire));
    ASSERT_TRUE(P::decode(decoded, P::copyToPaddedInput(wire, mr), mr));
    EXPECT_EQ(expected, decoded.multi);
  }
}

TEST(JsonDialect, AnalyzerComponentStringShorthand) {
  // "lowercase" == {"name": "lowercase"} for the tokenizer and each filter;
  // params read as typed Vals. A parameterless component writes back as its
  // bare name; only one with params writes the object form.
  std::pmr::monotonic_buffer_resource mr;
  P::FieldDef def;
  std::string err;
  ASSERT_TRUE(P::read_json(def,
      R"({"type":"text","analyzer":{"tokenizer":"whitespace","filters":["lowercase",{"name":"stop","params":{"words":["a","the"],"ignore_case":true}}]}})",
      mr, &err)) << err;
  ASSERT_TRUE(def.analyzer.has_value());
  EXPECT_EQ("whitespace", def.analyzer->tokenizer->name);
  ASSERT_EQ(2u, def.analyzer->filters.size());
  EXPECT_EQ("lowercase", def.analyzer->filters[0].name);
  EXPECT_TRUE(def.analyzer->filters[0].params.empty());
  const P::AnalyzerComponent& stop = def.analyzer->filters[1];
  EXPECT_EQ("stop", stop.name);
  const auto* words = stop.params.find("words");
  ASSERT_NE(nullptr, words);
  ASSERT_TRUE(std::holds_alternative<P::ArrStr>((**words).kind));
  EXPECT_EQ(2u, std::get<P::ArrStr>((**words).kind).v.size());
  const auto* ignoreCase = stop.params.find("ignore_case");
  ASSERT_NE(nullptr, ignoreCase);
  EXPECT_TRUE(std::get<bool>((**ignoreCase).kind));

  std::string out;
  ASSERT_TRUE(P::write_json(def, out));
  EXPECT_EQ(
      R"({"type":"text","analyzer":{"tokenizer":"whitespace","filters":["lowercase",{"name":"stop","params":{"words":["a","the"],"ignore_case":true}}]}})",
      out);

  // strict object reads: an unknown component key is an error
  P::FieldDef bad;
  EXPECT_FALSE(P::read_json(bad, R"({"type":"text","analyzer":{"filters":[{"nam":"lowercase"}]}})", mr));
  // params must be an object
  EXPECT_FALSE(P::read_json(bad, R"({"type":"text","analyzer":{"filters":[{"name":"stop","params":5}]}})", mr));
  EXPECT_FALSE(P::read_json(bad, R"({"type":"text","analyzer":{"filters":[{"name":"stop","params":[1]}]}})", mr));
  // an absent tokenizer stays absent (sparse presence); an explicit "" is a
  // present, nameless component (the schema rejects it, the codec does not)
  P::FieldDef sparse;
  ASSERT_TRUE(P::read_json(sparse, R"({"type":"text","analyzer":{"filters":["fold"]}})", mr));
  EXPECT_FALSE(sparse.analyzer->tokenizer.has_value());
  P::FieldDef nameless;
  ASSERT_TRUE(P::read_json(nameless, R"({"type":"text","analyzer":{"tokenizer":""}})", mr));
  ASSERT_TRUE(nameless.analyzer->tokenizer.has_value());
  EXPECT_TRUE(nameless.analyzer->tokenizer->name.empty());
}

TEST(JsonDialect, AnalyzerDefNamedForms) {
  // "english" == {"name": "english"} in analyzer position; char_filters read
  // like filters; the generated writer stays canonical (object form).
  std::pmr::monotonic_buffer_resource mr;
  std::string err;
  P::FieldDef bare;
  ASSERT_TRUE(P::read_json(bare, R"({"type":"text","analyzer":"english"})", mr, &err)) << err;
  ASSERT_TRUE(bare.analyzer.has_value());
  EXPECT_EQ("english", bare.analyzer->name);
  EXPECT_FALSE(bare.analyzer->tokenizer.has_value());
  EXPECT_TRUE(bare.analyzer->filters.empty());
  P::FieldDef object;
  ASSERT_TRUE(P::read_json(object, R"({"type":"text","analyzer":{"name":"english"}})", mr, &err)) << err;
  EXPECT_EQ("english", object.analyzer->name);
  std::string out;
  ASSERT_TRUE(P::write_json(bare, out));
  EXPECT_EQ(R"({"type":"text","analyzer":{"name":"english"}})", out);

  P::AnalyzerDef top;
  ASSERT_TRUE(P::read_json(top, R"("standard")", mr, &err)) << err;
  EXPECT_EQ("standard", top.name);

  P::AnalyzerDef full;
  ASSERT_TRUE(P::read_json(full,
      R"({"char_filters":["a",{"name":"b","params":{"k":true}}],"tokenizer":"whitespace","filters":["lowercase"]})", mr, &err)) << err;
  ASSERT_EQ(2u, full.char_filters.size());
  EXPECT_EQ("a", full.char_filters[0].name);
  EXPECT_EQ("b", full.char_filters[1].name);
  EXPECT_TRUE(full.name.empty());
  ASSERT_TRUE(P::write_json(full, out));
  EXPECT_EQ(R"({"tokenizer":"whitespace","filters":["lowercase"],"char_filters":["a",{"name":"b","params":{"k":true}}]})", out);

  P::AnalyzerDef bad;
  EXPECT_FALSE(P::read_json(bad, R"({"nam":"english"})", mr));
  EXPECT_FALSE(P::read_json(bad, R"({"name":5})", mr));
}

TEST(JsonDialect, AnalyzerEmptyNames) {
  std::pmr::monotonic_buffer_resource mr;
  for (auto json : {R"({"type":"text","analyzer":""})", R"({"type":"text","analyzer":{"name":""}})"}) {
    P::FieldDef def;
    std::string error;
    EXPECT_FALSE(P::read_json(def, json, mr, &error)) << json;
    EXPECT_NE(std::string::npos, error.find("analyzer name must not be empty; use {} to inherit or name an analyzer"))
        << error;
  }
}

TEST(JsonDialect, AnalyzerEmptyObjectInherits) {
  std::pmr::monotonic_buffer_resource mr;
  P::SchemaDef def;
  std::string error;
  ASSERT_TRUE(P::read_json(def, R"({
    "templates":{"_body":{"type":"text","analyzer":{"tokenizer":"keyword","filters":["lowercase"]}}},
    "fields":{"body":{"parent":"_body","analyzer":{}}}
  })", mr, &error)) << error;
  auto schema = luxir::Schema::fromProto(def);
  auto* analyzer = ((luxir::TextFieldType*)schema->getFieldTypePtr("body"))->analyzer_.get();
  EXPECT_EQ(R"({"char_filters":[],"filters":["lowercase"],"tokenizer":"keyword"})", analyzer->canonical);
}

TEST(JsonDialect, FieldDefStrictReads) {
  std::pmr::monotonic_buffer_resource mr;
  {  // unknown key -> error, not silent ignore
    P::SchemaDef def;
    EXPECT_FALSE(P::read_json(def, R"({"fields":{"x":{"typ":"int"}}})", mr));
  }
  {  // enum names are lowercase-exact; the old uppercase spelling is rejected
    P::SchemaDef def;
    EXPECT_FALSE(P::read_json(def, R"({"fields":{"x":{"type":"INT"}}})", mr));
  }
  {  // parent + inherited type reads fine with no type at all
    P::SchemaDef def;
    ASSERT_TRUE(P::read_json(def, R"({"fields":{"t":{"parent":"_un"}}})", mr));
    EXPECT_FALSE(def.fields.at("t")->type.has_value());
    EXPECT_EQ("_un", def.fields.at("t")->parent);
  }
}

TEST(JsonDialect, UnknownKeyIsNamed) {
  std::pmr::monotonic_buffer_resource mr;
  std::string err;
  {  // dialect reader: the error names the key and points at it, not at its value
    P::SearchRequest r;
    EXPECT_FALSE(P::read_json(r, R"({"query": {"match": {"title_w": "x"}}, "feilds": ["id"]})", mr, &err));
    EXPECT_EQ(0u, err.find(R"(1:40: unknown_key "feilds")")) << err;
  }
  {  // generated reader: same shape
    P::SearchRequest r;
    EXPECT_FALSE(P::read_json(r, R"({"ops":{"a":{"top_docs":{"quary":{}}}}})", mr, &err));
    EXPECT_EQ(0u, err.find(R"(1:26: unknown_key "quary")")) << err;
  }
  {  // a key refused by a dialect rule (val after sugar) is named too
    P::Match m;
    EXPECT_FALSE(P::read_json(m, R"({"title_w":"x","val":"y"})", mr, &err));
    EXPECT_EQ(0u, err.find(R"(1:16: unknown_key "val")")) << err;
  }
}

}  // namespace

TEST(JsonDialect, TyposForms) {
  std::pmr::monotonic_buffer_resource mr;
  auto query = [](std::string_view typos) { return std::format(R"({{"simple_query":{{"typos":{}}}}})", typos); };
  for (auto [typos, written] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {"true", "true"}, {"false", "false"}, {"[4,8]", "[4,8]"}, {R"("4, 8")", "[4,8]"}, {R"("4")", "[4]"},
           {"[4,8,15]", "[4,8,15]"}, {"{}", "true"}, {R"({"off":true})", "false"}, {R"({"lengths":[4,8]})", "[4,8]"},
           {R"( { "off" : false , "lengths" : [ 4 ] } )", "[4]"}}) {
    P::Query q;
    std::string out;
    ASSERT_TRUE(P::read_json(q, query(typos), mr)) << typos;
    ASSERT_TRUE(P::write_json(q, out));
    EXPECT_EQ(query(written), out);
  }
  for (auto typos : {"[]", R"("")", R"("4,")", R"("4 8")", R"("true")", "4", "[4.5]", "[4", R"({"lengths":4})",
                     R"({"length":[4]})", R"({"lengths":[4])", R"({"no_edits":true})", R"({"no_edit_words":true})"}) {
    P::Query q;
    EXPECT_FALSE(P::read_json(q, query(typos), mr)) << typos;
  }
  for (auto typos : {R"({"lengths":[4],"no_edits":"digits","no_edit_words":["Nike"]})",
                     R"({"no_edit_words":["Nike"]})", R"({"no_edits":"digit_words"})",
                     R"({"lengths":[],"no_edits":[],"no_edit_words":[]})",
                     R"({"no_edits":["first_letter","digits"]})"}) {
    P::Query q, roundTrip;
    std::string out;
    ASSERT_TRUE(P::read_json(q, query(typos), mr));
    ASSERT_TRUE(P::write_json(q, out));
    ASSERT_TRUE(P::read_json(roundTrip, out, mr)) << out;
    const auto& want = *std::get<P::SimpleQuery>(q.kind).typos;
    const auto& got = *std::get<P::SimpleQuery>(roundTrip.kind).typos;
    ASSERT_EQ(want.no_edits.has_value(), got.no_edits.has_value());
    if (want.no_edits) {
      EXPECT_TRUE(std::ranges::equal(want.no_edits->v, got.no_edits->v));
    }
    ASSERT_EQ(want.no_edit_words.has_value(), got.no_edit_words.has_value());
    if (want.no_edit_words) {
      EXPECT_TRUE(std::ranges::equal(want.no_edit_words->v, got.no_edit_words->v));
    }
    ASSERT_EQ(want.lengths.has_value(), got.lengths.has_value());
    if (want.lengths) {
      EXPECT_TRUE(std::ranges::equal(want.lengths->v, got.lengths->v));
    }

    std::vector<std::byte> wire;
    P::Query decoded;
    ASSERT_TRUE(P::encode(q, wire));
    ASSERT_TRUE(P::decode(decoded, P::copyToPaddedInput(wire, mr), mr));
    std::string binary;
    ASSERT_TRUE(P::write_json(decoded, binary));
    EXPECT_EQ(out, binary);
  }
}

TEST(JsonDialect, InstantQueryForms) {
  std::pmr::monotonic_buffer_resource mr;
  auto written = [&](std::string_view json) {
    P::Query q;
    std::string out;
    EXPECT_TRUE(P::read_json(q, std::format(R"({{"instant_query":{}}})", json), mr)) << json;
    EXPECT_TRUE(P::write_json(q, out));
    return out;
  };
  EXPECT_EQ(R"({"instant_query":{"fields":[{"field":"title_t"},{"field":"body_t","weight":0.5}],"popularity":[{"field":"views_i","reference":9}]}})",
            written(R"({"fields":["title_t","body_t^0.5"],"popularity":{"field":"views_i","reference":9}})"));
  EXPECT_EQ(R"({"instant_query":{"recency":[{"field":"released_dt","half_life":"365d"}]}})",
            written(R"({"recency":{"field":"released_dt","half_life":"365d"}})"));
  for (auto json : {R"({"fields":[{"field":"title_t","weight":2}],"popularity":[{"field":"a_i","reference":9},{"field":"b_i","reference":5}]})",
                    R"({"recency":[{"field":"released_dt","half_life":"365d"},{"field":"released_dt","half_life":"7d","strength":1}]})",
                    R"({"q":"dune","typos":[4,8]})", R"({"optional_between":["and","und"]})", R"({"optional_between":[]})"}) {
    EXPECT_EQ(std::format(R"({{"instant_query":{}}})", json), written(json));
  }
  EXPECT_EQ(R"({"instant_query":{"q":"dune"}})", written(R"({"q":"dune","popularity":[],"recency":[]})"));
  for (auto [relax, as] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
           {"true", "true"}, {"false", "false"}, {"{}", "true"}, {R"({"off":true})", "false"}, {R"({"typos_below":5})", R"({"typos_below":5})"},
           {R"({"max_missing":0})", R"({"max_missing":0})"},
           {R"({"max_missing":1,"missing_below":"always","typos_below":0,"drop":"last"})",
            R"({"typos_below":0,"missing_below":"always","max_missing":1,"drop":"last"})"}}) {
    EXPECT_EQ(std::format(R"({{"instant_query":{{"relax":{}}}}})", as), written(std::format(R"({{"relax":{}}})", relax)));
  }
  P::Query q;
  for (auto relax : {"20", R"("true")", "[]", R"({"above":2})", R"({"typos_below":2.5})", R"({"drop":"middle"})"}) {
    EXPECT_FALSE(P::read_json(q, std::format(R"({{"instant_query":{{"relax":{}}}}})", relax), mr)) << relax;
  }
  EXPECT_EQ(R"({"instant_query":{"fields":[{"field":"sku_t","prefix":false}],"prefix":true,"caret":4}})",
            written(R"({"fields":[{"field":"sku_t","prefix":{"off":true}}],"prefix":{},"caret":4})"));
  EXPECT_EQ(R"({"instant_query":{"fields":[{"field":"title_t","typos":false}]}})",
            written(R"({"fields":[{"field":"title_t","typos":false}]})"));
  EXPECT_EQ(R"({"instant_query":{"fields":[{"field":"title_t","typos":[4,8]}]}})",
            written(R"({"fields":[{"field":"title_t","typos":"4,8"}]})"));
  for (auto prefix : {R"({"typos":true})", R"({"typos":"whole"})", R"({"typos":false})"}) {
    auto json = std::format(R"({{"prefix":{}}})", prefix);
    EXPECT_EQ(std::format(R"({{"instant_query":{}}})", json), written(json));
  }
  for (auto weight : {R"("adaptive")", "0", "0.3", "1"}) {
    auto json = std::format(R"({{"fields":[{{"field":"title_t","prefix":{{"length_weight":{}}}}}]}})", weight);
    auto full = std::format(R"({{"instant_query":{}}})", json);
    EXPECT_EQ(full, written(json));
    ASSERT_TRUE(P::read_json(q, full, mr));
    const auto& prefix = std::get<P::InstantQuery>(q.kind).fields.front().prefix;
    ASSERT_TRUE(prefix && prefix->length_weight);
    const auto& kind = prefix->length_weight->kind;
    if (weight[0] == '"') {
      EXPECT_TRUE(std::get<bool>(kind));
    } else {
      EXPECT_EQ(std::stod(weight), std::get<double>(kind));
    }
  }
  std::string error;
  EXPECT_FALSE(P::read_json(q, R"({"instant_query":{"prefix":{"typos":"some"}}})", mr, &error));
  EXPECT_TRUE(error.contains("Write prefix.typos"));
  EXPECT_FALSE(P::read_json(q, R"({"instant_query":{"fields":[{"field":"title_t","prefix":{"length_weight":"full"}}]}})", mr, &error));
  EXPECT_TRUE(error.contains("Write prefix.length_weight"));
  EXPECT_EQ(R"({"instant_query":{"factors":{"typos":0.1,"spacing":0.25,"missing":0.2,"whole_word":32}}})",
            written(R"({"factors":{"typos":0.1,"spacing":0.25,"missing":0.2,"whole_word":32}})"));
  EXPECT_FALSE(P::read_json(q, R"({"instant_query":{"factors":{"typo":0.4}}})", mr, &error));
  EXPECT_TRUE(error.contains("Use typos, spacing, missing, whole_word, or synonyms"));
  EXPECT_FALSE(P::read_json(q, R"({"simple_query":{"prefix":true}})", mr));
  EXPECT_FALSE(P::read_json(q, R"({"simple_query":{"caret":4}})", mr));
}

TEST(JsonDialect, ProximitySwitchAndFields) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query query;
  ASSERT_TRUE(P::read_json(query,
      R"({"simple_query":{"q":"star wars","fields":["title^3",{"field":"body","proximity":false}],
                         "proximity":{"weight":2,"start":0,"whole":0.5,"missing":false}}})", mr));
  auto simple = std::get<P::SimpleQuery>(query.kind);
  EXPECT_EQ(simple.fields[0].weight, 3.0f);
  ASSERT_TRUE(simple.fields[1].proximity);
  EXPECT_TRUE(simple.fields[1].proximity->off);
  std::string json;
  ASSERT_TRUE(P::write_json(query, json));
  P::Query copy;
  ASSERT_TRUE(P::read_json(copy, json, mr));
  EXPECT_EQ(std::get<P::SimpleQuery>(copy.kind).proximity->whole, 0.5f);
  EXPECT_EQ(std::get<P::SimpleQuery>(copy.kind).proximity->missing, false);
  EXPECT_TRUE(std::get<P::SimpleQuery>(copy.kind).fields[1].proximity->off);
  ASSERT_TRUE(P::read_json(query,
      R"({"instant_query":{"proximity":true,"fields":[{"field":"title","prefix":false,
                             "proximity":{"factor":0.5,"completions":false}}]}})", mr));
  auto box = std::get<P::InstantQuery>(query.kind);
  ASSERT_TRUE(box.proximity);
  EXPECT_FALSE(box.proximity->off);
  EXPECT_FALSE(box.proximity->missing.has_value());
  EXPECT_EQ(box.fields[0].proximity->completions, false);
  EXPECT_FALSE(P::read_json(query, R"({"instant_query":{"proximity":{"factor":0.5}}})", mr));
  EXPECT_FALSE(P::read_json(query, R"({"simple_query":{"fields":[{"field":"title","proximity":{"weight":0}}]}})", mr));
  EXPECT_FALSE(P::read_json(query, R"({"simple_query":{"fields":[{"field":"title","proximity":{"missing":false}}]}})", mr));
}

TEST(JsonDialect, MultiMatchWeightedFields) {
  std::pmr::monotonic_buffer_resource mr;
  P::Query sugar, object;
  ASSERT_TRUE(P::read_json(sugar,
      R"({"multi_match":{"text":"dune","fields":["title_t^2","body_t"],"mode":"per_field"}})", mr));
  ASSERT_TRUE(P::read_json(object,
      R"({"multi_match":{"text":"dune","fields":[{"field":"title_t","weight":2},{"field":"body_t"}],"mode":"per_field"}})", mr));
  std::string sugarJson, objectJson;
  ASSERT_TRUE(P::write_json(sugar, sugarJson));
  ASSERT_TRUE(P::write_json(object, objectJson));
  EXPECT_EQ(objectJson, sugarJson);
  EXPECT_NE(std::string::npos, sugarJson.find(R"("fields":[{"field":"title_t","weight":2},{"field":"body_t"}])"));
  const auto& match = std::get<P::MultiMatchQuery>(sugar.kind);
  EXPECT_EQ(P::MultiMatchQuery::Mode::PER_FIELD, match.mode);
  ASSERT_EQ(2u, match.fields.size());
  ASSERT_TRUE(match.fields[0].weight);
  EXPECT_FLOAT_EQ(2.0f, *match.fields[0].weight);
  EXPECT_FALSE(match.fields[1].weight);

  P::Query simple;
  ASSERT_TRUE(P::read_json(simple, R"({"simple_query":{"q":"dune","fields":["title_t^2","body_t"]}})", mr));
  EXPECT_EQ(2.0f, std::get<P::SimpleQuery>(simple.kind).fields[0].weight);
  EXPECT_EQ("body_t", std::get<P::SimpleQuery>(simple.kind).fields[1].field);
  ASSERT_TRUE(P::read_json(simple,
      R"({"simple_query":{"qualifiers":{"t":{"fields":["title_t^2","body_t"]},"year":{"fields":["year_i"],"filter":true}}}})", mr));
  std::string simpleJson;
  ASSERT_TRUE(P::write_json(simple, simpleJson));
  EXPECT_EQ(R"({"simple_query":{"qualifiers":{"t":{"fields":[{"field":"title_t","weight":2},{"field":"body_t"}]},"year":{"fields":[{"field":"year_i"}],"filter":true}}}})",
            simpleJson);
  // A list of names is an entry without settings for each.
  ASSERT_TRUE(P::read_json(simple, R"({"simple_query":{"qualifiers":[ "title_t", "*_attr" ],"q":"dune"}})", mr));
  ASSERT_TRUE(P::write_json(simple, simpleJson));
  EXPECT_EQ(R"({"simple_query":{"q":"dune","qualifiers":{"title_t":{},"*_attr":{}}}})", simpleJson);
  ASSERT_TRUE(P::read_json(simple, R"({"simple_query":{"qualifiers":[]}})", mr));
  EXPECT_TRUE(std::get<P::SimpleQuery>(simple.kind).qualifiers.empty());
  for (auto list : {R"([1])", R"(["a")", R"(["a",])", R"("a")", R"([{"a":{}}])", "[\"\xff\"]"}) {
    EXPECT_FALSE(P::read_json(simple, std::format(R"({{"simple_query":{{"qualifiers":{}}}}})", list), mr)) << list;
  }

  P::WeightedField root;
  ASSERT_TRUE(P::read_json(root, R"("title_t^2")", mr));
  EXPECT_EQ("title_t", root.field);
  ASSERT_TRUE(root.weight);
  EXPECT_FLOAT_EQ(2.0f, *root.weight);
  for (auto shorthand : {"a^", "a^x", "a^1^2", "^2"}) {
    P::WeightedField field;
    EXPECT_FALSE(P::read_json(field, std::string("\"") + shorthand + "\"", mr)) << shorthand;
  }
  std::string error;
  EXPECT_FALSE(P::read_json(object, R"({"combined_fields":{}})", mr, &error));
  EXPECT_NE(std::string::npos, error.find("unknown_key")) << error;
  EXPECT_NE(std::string::npos, error.find("combined_fields")) << error;
  EXPECT_FALSE(P::read_json(object, R"({"multi_match":{"query":"dune"}})", mr));
  EXPECT_FALSE(P::read_json(object, R"({"multi_match":{"type":"cross_fields"}})", mr));
  EXPECT_FALSE(P::read_json(object, R"({"multi_match":{"mode":"best_fields"}})", mr));
}

TEST(JsonDialect, MultiFieldTieName) {
  std::pmr::monotonic_buffer_resource mr;
  for (std::string json : {
           R"({"multi_match":{"text":"dune","fields":["title_t"],"tie":0.25}})",
           R"({"dis_max":{"queries":[{"all":true}],"tie":0.25}})"}) {
    P::Query query;
    ASSERT_TRUE(P::read_json(query, json, mr));
    std::string out;
    ASSERT_TRUE(P::write_json(query, out));
    EXPECT_NE(std::string::npos, out.find(R"("tie":0.25)")) << out;

    json.replace(json.find(R"("tie")"), 5, R"("tie_breaker")");
    std::string error;
    EXPECT_FALSE(P::read_json(query, json, mr, &error));
    EXPECT_NE(std::string::npos, error.find("unknown_key")) << error;
    EXPECT_NE(std::string::npos, error.find("tie_breaker")) << error;
  }
}

TEST(JsonDialect, MultiMatchPhraseOptions) {
  std::pmr::monotonic_buffer_resource mr;
  P::MultiMatchQuery absent;
  ASSERT_TRUE(P::read_json(absent, R"({"text":"dune","fields":["title_t"],"mode":"per_field"})", mr));
  EXPECT_FALSE(absent.phrase);
  for (auto value : {"{}", "{\"slop\":2}"}) {
    P::MultiMatchQuery query;
    std::string json = std::string(R"({"text":"dune","fields":["title_t"],"mode":"per_field","phrase":)") + value + "}";
    ASSERT_TRUE(P::read_json(query, json, mr));
    ASSERT_TRUE(query.phrase);
    EXPECT_EQ(value == std::string_view("{}") ? 0 : 2, query.phrase->slop);
    std::string out;
    ASSERT_TRUE(P::write_json(query, out));
    EXPECT_NE(std::string::npos, out.find(R"("phrase":{)")) << out;
    P::MultiMatchQuery roundTrip;
    ASSERT_TRUE(P::read_json(roundTrip, out, mr));
    ASSERT_TRUE(roundTrip.phrase);
    EXPECT_EQ(query.phrase->slop, roundTrip.phrase->slop);
  }
  for (auto json : {R"({"slop":2})", R"({"max_expansions":50})", R"({"mode":"phrase"})",
                    R"({"mode":"phrase_prefix"})", R"({"mode":"bool_prefix"})",
                    R"({"phrase":2})", R"({"phrase":{"bogus":1}})"}) {
    P::MultiMatchQuery query;
    EXPECT_FALSE(P::read_json(query, json, mr)) << json;
  }
}

TEST(JsonDialect, PackedRequestFlagsNamesAndCanonicalOverrides) {
  for (auto mode : {"date_native", "date_iso", "date_ms", "date_ns"}) {
    std::pmr::monotonic_buffer_resource mr;
    P::SearchRequest request;
    std::string json = fmt::format(R"json({{"flags":["{}"],"query":"when_dt:2","ops":{{
      "child":{{"flags":["date_native"],"domain":{{"query":"when_dt:2"}},"expr_op":"min(when_dt)"}},
      "bare":"avg(when_dt)"}}}})json", mode);
    ASSERT_TRUE(P::read_json(request, json, mr)) << json;
    EXPECT_EQ(3u, request.flags_set);
    const auto& children = std::get<P::TopDocs>(request.ops.at("q")->kind).ops;
    EXPECT_EQ(3u, children.at("child")->flags_set);
    EXPECT_EQ(0u, children.at("child")->flags);
    EXPECT_EQ(0u, children.at("bare")->flags_set);
    std::string echo;
    ASSERT_TRUE(P::write_json(request, echo));
    EXPECT_NE(std::string::npos, echo.find(fmt::format(R"("flags":["{}"])", mode)));
    EXPECT_NE(std::string::npos, echo.find(R"("flags":["date_native"])"));
    EXPECT_EQ(std::string::npos, echo.find("flags_set"));
    P::SearchRequest replay;
    ASSERT_TRUE(P::read_json(replay, echo, mr));
    EXPECT_EQ(request.flags, replay.flags);
    EXPECT_EQ(request.flags_set, replay.flags_set);
  }
  std::pmr::monotonic_buffer_resource mr;
  P::SearchRequest empty;
  ASSERT_TRUE(P::read_json(empty, R"({"flags":[]})", mr));
  EXPECT_EQ(0u, empty.flags_set);
  empty.flags = 3; // unset bits do not override anything
  std::string echo;
  ASSERT_TRUE(P::write_json(empty, echo));
  EXPECT_EQ("{}", echo);
}

TEST(JsonDialect, PackedRequestFlagsRejectAmbiguousAndUnsupportedNames) {
  for (auto flags : {R"(["date_ms","date_ms"])", R"(["date_iso","date_ns"])",
                     R"(["int64_str","int64_str"])", R"(["DATE_MS"])", R"(["unknown"])",
                     R"("date_ms")", "null", "[1]"}) {
    std::pmr::monotonic_buffer_resource mr;
    P::SearchRequest request;
    P::SearchOp op;
    std::string error;
    EXPECT_FALSE(P::read_json(request, std::string(R"({"flags":)") + flags + "}", mr, &error)) << flags;
    EXPECT_FALSE(P::read_json(op, std::string(R"json({"expr_op":"min(when_dt)","flags":)json") + flags + "}", mr, &error)) << flags;
  }
  std::pmr::monotonic_buffer_resource mr;
  P::SearchRequest request;
  P::SearchOp op;
  EXPECT_FALSE(P::read_json(request, R"({"flags":[],"flags":["date_ms"]})", mr));
  EXPECT_FALSE(P::read_json(op, R"({"flags":[],"top_docs":{},"flags":["date_ns"]})", mr));
  EXPECT_FALSE(P::read_json(request, R"({"flags":2,"flags_set":3})", mr));
}

TEST(JsonDialect, Int64StringsAreRequestOnlyAndKeepOtherFlagGroups) {
  for (auto names : {R"(["int64_str","date_ns"])", R"(["date_ns","int64_str"])"}) {
    std::pmr::monotonic_buffer_resource mr;
    P::SearchRequest request;
    ASSERT_TRUE(P::read_json(request, std::string(R"({"flags":)") + names + "}", mr));
    EXPECT_EQ(7u, request.flags);
    EXPECT_EQ(7u, request.flags_set);
    std::string echo;
    ASSERT_TRUE(P::write_json(request, echo));
    EXPECT_EQ(R"({"flags":["date_ns","int64_str"]})", echo);
  }
  std::pmr::monotonic_buffer_resource mr;
  P::SearchOp op;
  std::string error;
  EXPECT_FALSE(P::read_json(op, R"json({"flags":["int64_str"],"expr_op":"min(when_dt)"})json", mr, &error));
  EXPECT_NE(std::string::npos, error.find("request-level only"));
  op.flags_set = 4; // attempting to clear is also an op-level override
  std::string echo;
  EXPECT_FALSE(P::write_json(op, echo));
}
