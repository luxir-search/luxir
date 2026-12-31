// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <limits>
#include <numeric>
#include <random>
#include <utility>

#include "luxir/query/ParseContext.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/Similarity.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::string_view_literals;

namespace {

using Batch = CollectionHelper::UpdateBuilder;
using FC = api::FieldDef::FieldClass;
using Hit = std::pair<std::string, float>;

void addDoc(Batch& batch, std::string_view json) {
  batch.addRaw([&](api::Map& doc, auto& mr) {
    std::string error;
    ASSERT_TRUE(api::read_json(doc, json, mr, &error)) << error;
  });
}

void expectHits(LocalReq& req, std::span<const Hit> expected, std::string_view op = "q",
                size_t limit = SIZE_MAX) {
  req.execute(1);
  ASSERT_TRUE(req.ok()) << req.errorMsg();
  const auto* docs = req.docList(op);
  ASSERT_NE(nullptr, docs);
  size_t count = std::min(expected.size(), limit);
  ASSERT_EQ(count, (size_t)docs->row_count);
  if (count == 0) return;
  const auto* idColumn = docs->columns.find("id");
  const auto* scoreColumn = docs->columns.find("_score_");
  ASSERT_NE(nullptr, idColumn);
  ASSERT_NE(nullptr, scoreColumn);
  auto ids = std::get<api::ColStr>(idColumn->kind).v;
  auto scores = std::get<api::ColFloat>(scoreColumn->kind).v;
  ASSERT_EQ(count, ids.size());
  ASSERT_EQ(count, scores.size());
  EXPECT_TRUE(std::ranges::is_sorted(scores, std::greater{}));
  if (limit != SIZE_MAX) {
    for (size_t i = 0; i < count; ++i) {
      float score = expected[i].second;
      EXPECT_EQ(score, scores[i]) << i;
      if ((i == 0 || expected[i - 1].second != score)
          && (i + 1 == expected.size() || expected[i + 1].second != score)) {
        EXPECT_EQ(expected[i].first, ids[i]) << i;
      }
    }
    return;
  }
  std::vector<Hit> actual;
  for (size_t i = 0; i < count; ++i) actual.emplace_back(ids[i], scores[i]);
  std::ranges::sort(actual);
  auto sorted = std::vector<Hit>(expected.begin(), expected.end());
  std::ranges::sort(sorted);
  EXPECT_EQ(sorted, actual);
}

class SparseVectorTest : public LuxirTest {
protected:
  void SetUp() override {
    LuxirTest::SetUp();
    CollectionHelper ch;
    SchemaBuilder schema;
    schema.field("sv").type = FC::SPARSE_VECTOR;
    schema.field("items").type = FC::NESTED;
    schema.field("items.sv").type = FC::SPARSE_VECTOR;
    schema.set(ch.collection());
  }

  void search(CollectionHelper& ch, std::string_view json, std::initializer_list<Hit> expected) {
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs().fields({"id"}).getScores();
    std::string error;
    ASSERT_TRUE(api::read_json(cur.rawQuery(), json, cur.mr(), &error)) << error;
    expectHits(*req, expected);
  }
};

TEST_F(SparseVectorTest, exhaustiveTopKAndPartitionedMerge) {
  CollectionHelper ch;
  auto writer = ch.getIndexWriter();
  writer->setMergeFactor(1000);
  writer->termPartitionMinBytes = writer->termPartitionMinRangeBytes = 1;
  writer->termPartitionMaxRanges = 4;

  constexpr int dims = 300;
  constexpr int perSegment = 4096;
  std::mt19937 docRng(418);
  std::vector<std::vector<std::pair<uint32_t, int>>> vectors;
  Batch deletes;
  size_t live = 0;
  for (int seg = 0; seg < 3; ++seg) {
    Batch batch;
    for (int row = 0; row < perSegment; ++row) {
      int i = seg * perSegment + row;
      auto id = std::to_string(i);
      int peak = i == 1 ? 100 : i == 3 * perSegment - 1 ? 101 : 1;
      std::string json = std::format(R"({{"id":"{}","tag_s":"{}","sv":{{"peak":{},"base":1)",
                                     id, i % 3 != 0 ? "keep" : "other", peak);
      auto& dimsAndWeights = vectors.emplace_back();
      std::array<bool, dims> seen{};
      size_t features = 3 + docRng() % 36;
      while (dimsAndWeights.size() < features) {
        uint32_t vocabulary = docRng() % 4 == 0 ? dims : 16;
        uint32_t dim = (uint32_t)(docRng() % vocabulary);
        if (std::exchange(seen[dim], true)) continue;
        int weight = 1 + (int)(docRng() % 1024);
        dimsAndWeights.emplace_back(dim, weight);
        json += std::format(R"(,"{}":{})", dim, weight);
      }
      addDoc(batch, json + "}}");
      if (i % 103 == 0) deletes.remove(id);
      else ++live;
    }
    ASSERT_TRUE(ch.submit(batch.commit()).success);
  }
  addDoc(deletes, R"({"id":"present","sv":{}})");
  ASSERT_TRUE(ch.submit(deletes.commit()).success);
  ASSERT_EQ(4u, ch.durableSegmentCount());

  auto check = [&] {
    std::mt19937 queryRng(2026);
    std::array<uint32_t, dims> ids;
    std::iota(ids.begin(), ids.end(), 0u);
    for (size_t queryOrd = 0; queryOrd <= 36; ++queryOrd) {
      size_t width = queryOrd == 36 ? dims : 1 + queryOrd % 30;
      std::ranges::shuffle(ids, queryRng);
      auto indices = std::span(ids).first(width);
      std::array<float, dims> weights;
      std::array<float, dims> byDimension{};
      for (size_t i = 0; i < width; ++i) {
        byDimension[indices[i]] = weights[i] = (float)(1 + queryRng() % 31);
      }
      // Each product and every sum, including the boost, is exactly representable.
      std::array<std::vector<Hit>, 2> expected;
      for (size_t doc = 0; doc < vectors.size(); ++doc) {
        if (doc % 103 == 0) continue;
        float dot = 0;
        for (auto [dim, weight] : vectors[doc]) dot += byDimension[dim] * weight;
        if (dot == 0) continue;
        expected[0].emplace_back(std::to_string(doc), 2 * dot);
        if (doc % 3 != 0) expected[1].push_back(expected[0].back());
      }
      for (int filtered : {0, 1}) {
        auto& hits = expected[filtered];
        std::ranges::sort(hits, std::greater{}, &Hit::second);
        for (int k : {1, 10, 100}) {
          SCOPED_TRACE(std::format("query={} filter={} k={}", queryOrd, filtered, k));
          auto req = localReq(ch.getSearchEngine());
          auto& cur = req->topDocs().fields({"id"}).getScores().limit(k).countLimit(1);
          auto query = qb::sparseArrays(cur.mr(), "sv", indices, std::span(weights).first(width));
          cur.rawQuery() = qb::boost(cur.mr(), query, 2.0f);
          if (filtered) cur.filter(qb::match(cur.mr(), "tag_s", "keep"));
          expectHits(*req, hits, "q", (size_t)k);
        }
      }
    }
  };
  check();

  Batch merge;
  ASSERT_TRUE(ch.submit(merge.commit(true, 1)).success);
  ASSERT_EQ(1u, ch.durableSegmentCount());
  auto reader = writer->snapshots.readers.getReader();
  const auto* field = reader->field("sv").at(0);
  ASSERT_NE(nullptr, field);
  ASSERT_NE(nullptr, field->terms());
  ASSERT_GT(field->terms()->runs.size(), 1u);
  EXPECT_EQ(FieldType::SPARSE_VECTOR, field->type);
  EXPECT_EQ(FieldType::INDEX_DOCS_FREQS | FieldType::OMIT_NORMS, field->flags);
  check();
  // Competitive hits on either side of the cold middle group.
  {
    SkipStatsScope stats;
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs().fields({"id"}).getScores().limit(1).countLimit(1);
    cur.rawQuery() = qb::sparse(cur.mr(), "sv", {{"peak", 1}, {"base", 1}});
    expectHits(*req, std::array<Hit, 1>{{{std::to_string(3 * perSegment - 1), 102}}});
    EXPECT_GT(SkipStats::maxScoreDeadOuterJumps, 0);
  }
  auto req = localReq(ch.getSearchEngine());
  req->topDocs().existsQuery("sv").countLimit().limit(0);
  req->execute(1);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(live + 1, (size_t)req->getMatchCount());
}

TEST_F(SparseVectorTest, sharedDimensionsAndLongKeys) {
  CollectionHelper ch;
  ch.getIndexWriter()->termPartitionMinBytes = INT64_MAX;
  ch.getIndexWriter()->setMergeFactor(1000);
  Batch map, arrays, empty, zeros;
  std::string longKeys;
  for (int len = 250; len <= 255; ++len) {
    longKeys += std::format(R"(,"{}":{})", std::string(len, 'x'), len);
  }
  addDoc(map, R"({"id":"map","sv":{"104":2,"0104":7,"0":4,"4294967295":8,"indices":3,"values":1)" + longKeys + "}}");
  addDoc(arrays, R"({"id":"ids","sv":{"indices":[104,0,4294967295],"values":[1,2,4]}})");
  addDoc(empty, R"({"id":"empty","sv":{}})");
  addDoc(empty, R"({"id":"arrays","sv":{"indices":[],"values":[]}})");
  addDoc(zeros, R"({"id":"zeros","sv":{"x":0}})");
  addDoc(zeros, R"({"id":"null","sv":null})");
  ASSERT_TRUE(ch.submit(empty.commit()).success);
  search(ch, R"({"exists":{"field":"sv"}})", {{"empty", 1}, {"arrays", 1}});
  search(ch, R"({"match":{"sv":"x"}})", {});
  ASSERT_TRUE(ch.submit(zeros.commit(true, 1)).success);
  ASSERT_EQ(1u, ch.durableSegmentCount());
  search(ch, R"({"exists":{"field":"sv"}})", {{"empty", 1}, {"arrays", 1}, {"zeros", 1}});
  search(ch, R"({"match":{"sv":"x"}})", {});
  for (auto* batch : {&map, &arrays}) ASSERT_TRUE(ch.submit(batch->commit()).success);

  for (bool merged : {false, true}) {
    if (merged) {
      Batch merge;
      ASSERT_TRUE(ch.submit(merge.commit(true, 1)).success);
      ASSERT_EQ(1u, ch.durableSegmentCount());
    }
    search(ch, R"({"sparse":{"field":"sv","indices":[104,0,4294967295],"values":[1,1,1]}})",
           {{"map", 14}, {"ids", 7}});
    search(ch, R"({"sparse":{"field":"sv","query":{"104":1,"0":1,"4294967295":1,"0104":1,"indices":1,"values":1}}})",
           {{"map", 25}, {"ids", 7}});
    search(ch, R"({"sparse":{"field":"sv","query":{"104":1}}})", {{"map", 2}, {"ids", 1}});
    search(ch, R"({"match":{"sv":104}})", {{"map", 2}, {"ids", 1}});
    search(ch, R"({"multi_match":{"fields":["sv^2"],"text":"104","mode":"combined"}})",
           {{"map", 4}, {"ids", 2}});
    search(ch, R"({"boolean":{"optional":[{"sparse":{"field":"sv","query":{"104":2,"0104":1}}},
                                          {"match":{"sv":104}}]}})", {{"map", 13}, {"ids", 3}});
    search(ch, R"({"any_of":{"field":"sv","values":[104,"0104"]}})", {{"map", 1}, {"ids", 1}});
    search(ch, R"({"exists":{"field":"sv"}})",
           {{"map", 1}, {"ids", 1}, {"empty", 1}, {"arrays", 1}, {"zeros", 1}});
    search(ch, R"({"sparse":{"field":"sv","query":{"104":0}}})", {});
    for (int len = 250; len <= 255; ++len) {
      search(ch, std::format(R"({{"sparse":{{"field":"sv","query":{{"{}":1}}}}}})", std::string(len, 'x')),
             {{"map", (float)len}});
    }
  }
}

TEST_F(SparseVectorTest, simpleQueryUsesExactDimensionsAndWarnsOnUnsupportedSyntax) {
  CollectionHelper ch;
  Batch batch;
  addDoc(batch, R"({"id":"a","sv":{"x":2,"two words":3},"body_w":"unrelated"})");
  ASSERT_TRUE(ch.submit(batch.commit()).success);
  search(ch, R"({"simple_query":{"q":"sv:x","fields":["body_w"],"qualifiers":["sv"]}})", {{"a", 2}});
  search(ch, R"({"simple_query":{"q":"sv:\"two words\"","fields":["body_w"],"qualifiers":["sv"]}})", {{"a", 3}});
  for (auto q : {"sv:x*", "sv:x~"}) {
    auto req = localReq(ch.getSearchEngine());
    req->topDocs().simpleQuery(q, {"body_w"}).fields({"id"}).getScores();
    expectHits(*req, {});
    EXPECT_TRUE(req->hasWarning("numeric_field_syntax")) << q;
  }
}

TEST_F(SparseVectorTest, mapAndArrayQueriesHaveTheSameIdentity) {
  CollectionHelper ch;
  auto schema = ch.collection().getSchema();
  MemPool pool;
  google::protobuf::Arena arena;
  ParseContext context{pool, *schema, arena, CoerceContext{}, "q"};
  ProtobufQueryParser parser(context);
  std::pmr::monotonic_buffer_resource mr;
  uint32_t indices[] = {2, 10};
  float weights[] = {2.0f, 3.0f};
  auto* map = parser.parse(qb::sparse(mr, "sv", {{"2", 2}, {"10", 3}}));
  auto* arrays = parser.parse(qb::sparseArrays(mr, "sv", indices, weights));
  EXPECT_TRUE(map->equals(*arrays));
  EXPECT_EQ(map->hash(), arrays->hash());
}

TEST_F(SparseVectorTest, genericArraysRequireNumericElements) {
  CollectionHelper ch;
  for (auto invalid : {std::string_view{}, "index_string"sv, "index_float"sv, "weight_bool"sv,
                       "weight_string"sv}) {
    SCOPED_TRACE(invalid);
    api::Val ids[] = {coerce::scalarVal((int64_t) 2), coerce::scalarVal((int64_t) 10)};
    api::Val weights[] = {coerce::scalarVal((int64_t) 3), coerce::scalarVal(1.5f)};
    if (invalid == "index_string") ids[1].kind = "10"sv;
    if (invalid == "index_float") ids[1].kind = 10.0;
    if (invalid == "weight_bool") weights[1].kind = true;
    if (invalid == "weight_string") weights[1].kind = "1.5"sv;
    Batch batch;
    batch.addRaw([&](api::Map& doc, auto& mr) {
      auto& sv = api::build::mapSlot<api::Val>(doc.fields, 2, "sv", mr)->kind.template emplace<api::Map>();
      api::build::mapSlot<api::Val>(doc.fields, 2, "id", mr)->kind = "a"sv;
      api::build::mapSlot<api::Val>(sv.fields, 2, "indices", mr)->kind = api::ArrVal{.v = ids};
      api::build::mapSlot<api::Val>(sv.fields, 2, "values", mr)->kind = api::ArrVal{.v = weights};
    });
    auto result = ch.submit(batch.commit());
    EXPECT_EQ(invalid.empty() ? 0u : 1u, result.errors.size()) << result.error_message;
  }
  search(ch, R"({"sparse":{"field":"sv","indices":[2,10],"values":[1,2]}})", {{"a", 6}});
}

TEST_F(SparseVectorTest, documentErrorsAndBinary16Rounding) {
  CollectionHelper ch;
  int i = 0;
  for (auto value : {R"({"indices":[-2],"values":[0]})", R"({"indices":[4294967296],"values":[0]})",
                     R"({"indices":[4,4],"values":[1,1]})", R"({"":0})", R"({"x":1,"x":1})",
                     R"({"indices":[],"values":[1]})", R"({"indices":[2.5],"values":[0]})",
                     R"({"indices":[1],"values":["a"]})", R"({"x":"NaN"})", R"({"x":-1e-100})", "[]", R"({"x":65504.01})",
                     R"({"indices":[1],"values":[1e9]})"}) {
    Batch batch;
    addDoc(batch, std::format(R"({{"id":"bad{}","sv":{}}})", i++, value));
    auto result = ch.submit(batch.commit());
    ASSERT_EQ(1u, result.errors.size()) << value << " " << result.error_message;
  }
  for (int mb : {4, 16}) {
    Batch batch;
    addDoc(batch, R"({"id":"prior","sv":{"shared":3}})");
    addDoc(batch, std::format(R"({{"id":"bad","sv":{{"shared":5,"{}":0}}}})", std::string(mb << 20, 'x')));
    addDoc(batch, R"({"id":"good","sv":{"zero":0,"zero":1,"shared":2,"tiny":1e-40,"large":65504,"verbatim Key":2}})");
    auto result = ch.submit(batch.commit());
    ASSERT_EQ(1u, result.errors.size()) << result.error_message;
    EXPECT_EQ("bad", result.errors[0].id);
    EXPECT_NE(std::string::npos, result.errors[0].error_message.find("maximum is 255"));
    search(ch, R"({"match":{"sv":"shared"}})", {{"prior", 3}, {"good", 2}});
    search(ch, R"({"sparse":{"field":"sv","query":{"tiny":1}}})", {{"good", 0x1p-24f}});
    search(ch, R"({"sparse":{"field":"sv","query":{"large":1}}})", {{"good", 65504}});
    search(ch, R"({"match":{"sv":"verbatim Key"}})", {{"good", 2}});
    search(ch, R"({"match":{"sv":"verbatim key"}})", {});
  }
}

TEST_F(SparseVectorTest, queryErrors) {
  CollectionHelper ch;
  Batch batch;
  addDoc(batch, R"({"id":"a","sv":{"x":1},"body_w":"x"})");
  ASSERT_TRUE(ch.submit(batch.commit()).success);
  for (auto json : {
      R"({"sparse":{"field":"sv","query":{"x":0,"x":1}}})",
      R"({"sparse":{"field":"sv","indices":[4,4],"values":[0,1]}})",
      R"({"sparse":{"field":"sv","indices":[4],"values":[]}})",
      R"({"sparse":{"field":"sv","query":{"":0}}})",
      R"({"sparse":{"field":"sv","query":{"x":-2}}})",
      R"({"sparse":{"field":"sv"}})", R"({"sparse":{"field":"sv","query":{}}})",
      R"({"sparse":{"field":"sv","query":{"x":1},"indices":[4],"values":[1]}})",
      R"({"sparse":{"field":"body_w","query":{"x":1}}})",
      R"({"prefix":{"field":"sv","prefix":"x"}})", R"({"regex":{"field":"sv","pattern":"x"}})",
      R"({"wildcard":{"field":"sv","pattern":"x*"}})", R"({"fuzzy":{"field":"sv","term":"x"}})",
      R"({"phrase":{"field":"sv","words":["x"]}})", R"({"phrase":{"field":"sv"}})",
      R"({"range":{"field":"sv","gte":"x"}})",
      R"({"match":{"field":"sv","val":"x","case_insensitive":true}})",
      R"({"simple_query":{"q":"x","fields":["sv"]}})",
      R"({"boost":{"query":{"sparse":{"field":"sv","query":{"x":1}}},"boost":-1}})"}) {
    SCOPED_TRACE(json);
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs();
    std::string error;
    ASSERT_TRUE(api::read_json(cur.rawQuery(), json, cur.mr(), &error)) << error;
    req->execute(1);
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind()) << req->errorMsg();
  }
  for (auto json : {R"({"query":{"all":true},"sort":"sv asc"})",
                    R"({"query":{"all":true},"collapse":{"field":"sv"}})",
                    R"({"query":{"all":true},"fields":["sv"]})",
                    R"({"ops":{"f":{"field_facet":{"field":"sv"}}}})",
                    R"JSON({"ops":{"f":"min(sv)"}})JSON"}) {
    auto req = localReq(ch.getSearchEngine());
    std::string error;
    ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr, &error)) << error;
    req->execute(1);
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind()) << json << " " << req->errorMsg();
  }
  for (auto json : {R"({"sparse":{"field":"sv","indices":[-2],"values":[0]}})",
                    R"({"sparse":{"field":"sv","indices":[4294967296],"values":[0]}})"}) {
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs();
    EXPECT_FALSE(api::read_json(cur.rawQuery(), json, cur.mr())) << json;
  }
  for (float weight : {std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()}) {
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs();
    cur.rawQuery() = qb::sparse(cur.mr(), "sv", {{"x", weight}});
    req->execute(1);
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind());
  }
}

TEST_F(SparseVectorTest, multiMatchSkipsInvalidSparseDimension) {
  CollectionHelper ch;
  ASSERT_TRUE(ch.index(flatdoc("id", "a", "body_w", "match"), UpdateMessage::COMMIT).success);
  std::string query = "match " + std::string(250, 'x');
  for (auto mode : {"per_field", "combined"}) {
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs().fields({"id"});
    auto json = std::format(R"({{"multi_match":{{"fields":["body_w","sv"],"text":"{}","mode":"{}"}}}})",
                            query, mode);
    ASSERT_TRUE(api::read_json(cur.rawQuery(), json, cur.mr()));
    req->execute(1);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_NE(nullptr, req->docList("q"));
    EXPECT_EQ(1, req->docList("q")->row_count);
  }
}

TEST_F(SparseVectorTest, schemaErrors) {
  for (auto option : {R"("stored":true)", R"("multi":false)", R"("column":true)",
                      R"("index":"none")", R"("index":"range")", R"("norms":false)",
                      R"("index_options":"freqs")", R"("long_terms":"reject")",
                      R"("analyzer":{"tokenizer":"keyword"})", R"("variants":{"text":"text"})"}) {
    SCOPED_TRACE(option);
    std::pmr::monotonic_buffer_resource mr;
    api::SchemaDef def;
    auto json = std::format(R"({{"fields":{{"sv":{{"type":"sparse_vector",{}}}}}}})", option);
    std::string error;
    ASSERT_TRUE(api::read_json(def, json, mr, &error)) << error;
    EXPECT_THROW(Schema::fromProto(def), SchemaError);
  }
  SchemaBuilder schema;
  auto& text = schema.field("body_w");
  text.type = FC::TEXT;
  schema.variant(text, "sv").type = FC::SPARSE_VECTOR;
  EXPECT_THROW(schema.build(), SchemaError);
}

TEST_F(SparseVectorTest, nestedBooleanAndFusion) {
  CollectionHelper ch;
  Batch batch;
  addDoc(batch, R"({"id":"a","tag_s":"yes","items":[{"sv":{"x":2}},{"sv":{"x":4,"y":1}}]})");
  addDoc(batch, R"({"id":"b","tag_s":"no","items":[{"sv":{"x":1}}]})");
  ASSERT_TRUE(ch.submit(batch.commit()).success);
  search(ch, R"({"boolean":{"required":[{"sparse":{"field":"items.sv","query":{"x":2,"y":3}},"boost":2}],
                           "filter":[{"match":{"tag_s":"yes"}}]}})", {{"a", 22}});
  for (int first : {2, 3}) {
    search(ch, std::format(R"({{"boolean":{{"optional":[
      {{"sparse":{{"field":"items.sv","query":{{"x":{}}}}}}},
      {{"sparse":{{"field":"items.sv","query":{{"x":{}}}}}}}]}}}})", first, 5 - first),
      {{"a", 20}, {"b", 5}});
  }

  auto req = localReq(ch.getSearchEngine());
  std::string error;
  ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"ops":{"f":{"fusion":{
    "rrf":{"k":0},"get_scores":true,"fields":["id"],"sources":{
    "s":{"query":{"sparse":{"field":"items.sv","query":{"x":1}}},"limit":2},
    "t":{"query":{"match":{"tag_s":"yes"}},"limit":2}}}}}})", req->mr, &error)) << error;
  expectHits(*req, std::array<Hit, 2>{{{"a", 2}, {"b", 0.5f}}}, "f");
}

} // namespace

namespace {

using Fn = Similarity::FeatureFunction::Kind;

std::vector<Hit> topHits(CollectionHelper& ch, std::string_view json, int64_t k) {
  auto req = localReq(ch.getSearchEngine());
  auto& cur = req->topDocs().fields({"id"}).getScores().limit(k);
  std::string error;
  EXPECT_TRUE(api::read_json(cur.rawQuery(), json, cur.mr(), &error)) << error;
  req->execute(1);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<Hit> hits;
  const auto* docs = req->docList("q");
  if (docs == nullptr || docs->row_count == 0) return hits;
  auto ids = std::get<api::ColStr>(docs->columns.find("id")->kind).v;
  auto scores = std::get<api::ColFloat>(docs->columns.find("_score_")->kind).v;
  for (size_t i = 0; i < ids.size(); ++i) hits.emplace_back(ids[i], scores[i]);
  return hits;
}

} // namespace

// Bounds take the largest code in a span, so scores must not decrease with the
// code, and block scores must equal scalar scores bit for bit.
TEST(FeatureScorerTest, scoresAreMonotoneAndBlockMatchesScalar) {
  for (Similarity::FeatureFunction fn : std::initializer_list<Similarity::FeatureFunction>{
           {}, {.kind = Fn::SATURATION, .pivot = 3}, {.kind = Fn::SATURATION, .pivot = 1e-7f},
           {.kind = Fn::LOG, .scaling = 1}, {.kind = Fn::LOG, .scaling = 1e6f},
           {.kind = Fn::SIGMOID, .pivot = 2, .exponent = 0.6f},
           {.kind = Fn::SIGMOID, .pivot = 1000, .exponent = 3}}) {
    Similarity::FeatureScorer scorer(fn);
    SCOPED_TRACE((int)fn.kind);
    float previous = 0.0f;
    std::array<int32_t, Postings::DOCS_BLOCK_SIZE> tfs;
    std::array<float, Postings::DOCS_BLOCK_SIZE> block;
    for (int32_t code = 1; code <= 0x7bff; code += Postings::DOCS_BLOCK_SIZE) {
      int32_t count = std::min<int32_t>(Postings::DOCS_BLOCK_SIZE, 0x7c00 - code);
      std::iota(tfs.begin(), tfs.begin() + count, code);
      scorer.scoreBlock(tfs.data(), 1.5f, block.data(), count);
      for (int32_t i = 0; i < count; ++i) {
        float score = scorer.score(tfs[i], 1.5f);
        ASSERT_GE(score, previous) << tfs[i];
        ASSERT_EQ(std::bit_cast<uint32_t>(score), std::bit_cast<uint32_t>(block[i])) << tfs[i];
        uint16_t le = (uint16_t)tfs[i];
        ASSERT_EQ(score, scorer.scoreFrontier({(const char*)&le, 2}, 2, 1.5f));
        previous = score;
      }
    }
  }
}

TEST_F(SparseVectorTest, rankFeatureFunctions) {
  CollectionHelper ch;
  Batch batch;
  addDoc(batch, R"({"id":"a","sv":{"pr":1,"x":1}})");
  addDoc(batch, R"({"id":"b","sv":{"pr":4}})");
  addDoc(batch, R"({"id":"c","sv":{"7":2,"pr":16}})");
  addDoc(batch, R"({"id":"d","sv":{"x":1}})");
  ASSERT_TRUE(ch.submit(batch.commit()).success);
  auto sat = [](double x, double pivot) { return (float)(1 - pivot / (x + pivot)); };
  // The default pivot decodes the mean code of 1, 4 and 16, which is the code of 4.
  search(ch, R"({"rank_feature":{"field":"sv","dimension":"pr"}})",
         {{"a", sat(1, 4)}, {"b", 0.5f}, {"c", sat(16, 4)}});
  search(ch, R"({"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":8}},"boost":3})",
         {{"a", (float)(3 * (1 - 8 / 9.0))}, {"b", 1}, {"c", 2}});
  search(ch, R"({"rank_feature":{"field":"sv","dimension":"pr","log":{"scaling_factor":2}}})",
         {{"a", (float)std::log(3.0)}, {"b", (float)std::log(6.0)}, {"c", (float)std::log(18.0)}});
  search(ch, R"({"rank_feature":{"field":"sv","dimension":"pr","sigmoid":{"pivot":4,"exponent":2}}})",
         {{"a", (float)(1 - 16 / 17.0)}, {"b", 0.5f}, {"c", (float)(1 - 16 / 272.0)}});
  search(ch, R"({"rank_feature":{"field":"sv","dimension":"7","saturation":{"pivot":2}}})", {{"c", 0.5f}});
  // Clauses on one dimension merge only when their functions are equal.
  search(ch, R"({"boolean":{"optional":[
      {"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":4}}},
      {"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":4}}}]}})",
         {{"a", 2 * sat(1, 4)}, {"b", 1}, {"c", 2 * sat(16, 4)}});
  search(ch, R"({"boolean":{"optional":[
      {"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":4}}},
      {"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":12}}},
      {"match":{"sv":"pr"}}], "filter":[{"match":{"id":"b"}}]}})", {{"b", 0.5f + 0.25f + 4}});

  for (auto json : {
      R"({"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":0}}})",
      R"({"rank_feature":{"field":"sv","dimension":"pr","saturation":{"pivot":-1}}})",
      R"({"rank_feature":{"field":"sv","dimension":"pr","log":{"scaling_factor":0.5}}})",
      R"({"rank_feature":{"field":"sv","dimension":"pr","sigmoid":{"pivot":4,"exponent":0}}})",
      R"({"rank_feature":{"field":"sv","dimension":"pr","sigmoid":{"pivot":1e30,"exponent":100}}})",
      R"({"rank_feature":{"field":"sv","dimension":""}})",
      R"({"rank_feature":{"field":"id","dimension":"pr"}})"}) {
    auto req = localReq(ch.getSearchEngine());
    auto& cur = req->topDocs().fields({"id"});
    std::string error;
    ASSERT_TRUE(api::read_json(cur.rawQuery(), json, cur.mr(), &error)) << error;
    req->execute(1);
    EXPECT_FALSE(req->ok()) << json;
  }
}

// A rank_feature clause prunes with block bounds; top-k must equal the
// exhaustive ranking.
TEST_F(SparseVectorTest, rankFeatureTopKMatchesExhaustive) {
  CollectionHelper ch;
  std::mt19937 rng(30);
  std::vector<std::pair<int, int>> docs; // pr weight, x weight (0 if absent)
  for (int seg = 0; seg < 2; ++seg) {
    Batch batch;
    for (int i = 0; i < 3000; ++i) {
      // Integer weights stay exact in binary16; a few large ones per segment.
      int pr = i % 997 == 0 ? 2000 + i % 7 : 1 + (int)(rng() % 200);
      int x = rng() % 4 == 0 ? 1 + (int)(rng() % 8) : 0;
      docs.emplace_back(pr, x);
      addDoc(batch, std::format(R"({{"id":"{}","sv":{{"pr":{}{}}}}})", docs.size() - 1, pr,
                                x ? std::format(R"(,"x":{})", x) : ""));
    }
    ASSERT_TRUE(ch.submit(batch.commit()).success);
  }
  struct Case { Similarity::FeatureFunction fn; const char* json; };
  for (auto [fn, function] : {Case{{.kind = Fn::SATURATION, .pivot = 50}, R"("saturation":{"pivot":50})"},
                              Case{{.kind = Fn::LOG, .scaling = 1}, R"("log":{"scaling_factor":1})"},
                              Case{{.kind = Fn::SIGMOID, .pivot = 100, .exponent = 1.5f},
                                   R"("sigmoid":{"pivot":100,"exponent":1.5})"}}) {
    Similarity::FeatureScorer scorer(fn);
    for (bool withText : {false, true}) {
      auto json = withText
          ? std::format(R"({{"boolean":{{"optional":[{{"sparse":{{"field":"sv","query":{{"x":0.25}}}}}},
                {{"rank_feature":{{"field":"sv","dimension":"pr",{}}}}}]}}}})", function)
          : std::format(R"({{"rank_feature":{{"field":"sv","dimension":"pr",{}}}}})", function);
      SCOPED_TRACE(json);
      std::vector<float> expected;
      for (auto [pr, x] : docs) {
        expected.push_back(scorer.score(encodePositiveBinary16(pr), 1.0f) + (withText ? 0.25f * (float)x : 0.0f));
      }
      std::ranges::sort(expected, std::greater{});
      for (int k : {1, 10, 100}) {
        auto top = topHits(ch, json, k);
        ASSERT_EQ((size_t)k, top.size());
        for (int i = 0; i < k; ++i) EXPECT_EQ(expected[(size_t)i], top[(size_t)i].second) << i;
      }
    }
  }
}
