// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <future>
#include "luxir/query/QueryPrep.h"
#include "luxir/search/FilterCache.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

namespace luxir::test {
namespace {

void setSchema(CollectionHelper& helper, std::string_view json) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error;
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
}

constexpr std::string_view fields = R"({
  "fields":{
    "title":{"type":"text","analyzer":"whitespace","stored":false,"endpos":true,
             "variants":{"en":{"type":"text","analyzer":"keyword","endpos":true}}},
    "lines":{"type":"text","analyzer":"whitespace","stored":false,"multi":"array","endpos":true}
  }
})";

void replaceAll(std::string& string, std::string_view from, std::string_view to) {
  for (size_t at = 0; (at = string.find(from, at)) != std::string::npos; at += to.size())
    string.replace(at, from.size(), to);
}

std::string search(CollectionHelper& helper, std::string_view json, std::string_view error = {}) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(json, req->rawRequest(), req->mr);
  req->collection(helper.collection().getId().name).execute(1);
  if (!error.empty()) {
    EXPECT_EQ(error, req->errorCode()) << req->errorMsg() << " in " << json;
    return req->errorMsg();
  }
  EXPECT_TRUE(req->ok()) << req->errorMsg() << " in " << json;
  std::string result;
  for (auto* response : req->responses) result += renderSearchResponseBody(response->proto);
  return result;
}

class TextValueEndsReadTest : public testing::TestWithParam<bool> {};

TEST_P(TextValueEndsReadTest, numericOperationsMatchIndexedTwin) {
  std::unique_ptr<LuxirNode> managed;
  if (GetParam()) {
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = {"cache"};
    config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
    config.node.id = "ends-managed";
    config.server.http.port = 0;
    managed = std::make_unique<LuxirNode>(config, LuxirNode::Mode::PULL);
  }
  auto& node = managed ? *managed : *LuxirTest::luxirNode;
  CollectionHelper helper(node, "ends_projection");
  setSchema(helper, fields);
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1});
  for (int batch = 0; batch < 3; ++batch) {
    std::vector<Doc> docs;
    for (int i = 1; i <= 3; ++i) {
      int end = batch * 3 + i;
      std::string title = "x";
      for (int j = 1; j < end; ++j) title += " x";
      docs.push_back(flatdoc("id", std::to_string(end), "title", title, "end_i", end, "en_i", 1, "tag_s", "row",
          "lines", std::vector<std::string>{title, "y z"}, "ends_is", std::vector<int64_t>{end, end + 102}));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteById("5", UpdateMessage::COMMIT).success);
  auto reader = writer->snapshots.readers.getReader();
  auto projected = reader->field("title__endpos_");
  ASSERT_EQ(3u, projected.size());
  ASSERT_TRUE(projected.at(0));
  EXPECT_LT(projected.at(0)->ordinal, 0);
  EXPECT_EQ(nullptr, reader->segments().front().postingsReader().openNumericLeafMeta(*projected.at(0)));
  EXPECT_FALSE(projected.at(0)->terms());
  EXPECT_EQ(FieldType::INT, projected.at(0)->type);

  for (auto original : {
      R"({"query":{"all":true},"sort":"title__endpos_ desc","limit":3,"fields":["id","title__endpos_","lines__endpos_"]})",
      R"({"query":"title__endpos_:[3 TO 6]","sort":"title__endpos_","limit":9,"fields":["id","title__endpos_"]})",
      R"({"query":"lines__endpos_:104","fields":["id","lines__endpos_"],"limit":9})",
      R"({"query":{"all":true},"sort":"add(title__endpos_,2) desc","limit":3,"fields":["id"]})",
      R"({"query":{"all":true},"limit":0,"ops":{"end":{"field_facet":{"field":"lines__endpos_","limit":-1,"missing":true}}}})",
      R"({"query":{"all":true},"limit":0,"ops":{"end":{"range_facet":{"field":"title__endpos_","start":0,"end":12,"gap":3}}}})",
  }) {
    std::string twin(original), actual = search(helper, original);
    replaceAll(twin, "title__endpos_", "end_i");
    replaceAll(twin, "lines__endpos_", "ends_is");
    replaceAll(actual, "title__endpos_", "end_i");
    replaceAll(actual, "lines__endpos_", "ends_is");
    const auto expected = search(helper, twin);
    EXPECT_EQ(expected, actual) << original;
    auto again = search(helper, original);
    replaceAll(again, "title__endpos_", "end_i");
    replaceAll(again, "lines__endpos_", "ends_is");
    EXPECT_EQ(expected, again) << original;
  }

  {
    SearchOverridesGuard guard(QueryPrep::disableCanonicalCountFactsForTests);
    QueryPrep::disableCanonicalCountFactsForTests = true;
    constexpr auto cached = R"({"ops":{"q":{"top_docs":{
        "query":"tag_s:row AND title__endpos_:[3 TO 6]","count_limit":-1,"limit":0}}}})";
    auto expected = search(helper, cached);
    EXPECT_EQ(expected, search(helper, cached));
    auto hits = reader->filterCache()->counters().hits;
    EXPECT_EQ(expected, search(helper, cached));
    EXPECT_GT(reader->filterCache()->counters().hits, hits);
    std::string cachedTwin(cached);
    replaceAll(cachedTwin, "title__endpos_", "end_i");
    EXPECT_EQ(expected, search(helper, cachedTwin));
  }

  auto variant = search(helper, R"({"query":"title__en__endpos_:1","fields":["title__en__endpos_"],"limit":9})");
  auto expectedVariant = search(helper, R"({"query":"en_i:1","fields":["en_i"],"limit":9})");
  replaceAll(variant, "title__en__endpos_", "en_i");
  EXPECT_EQ(expectedVariant, variant);
  auto wildcard = search(helper, R"({"fields":["title__*"],"limit":1})");
  EXPECT_TRUE(wildcard.contains("title__en__endpos_"));
  EXPECT_FALSE(search(helper, R"({"fields":["*"],"limit":1})").contains("__endpos"));
  EXPECT_FALSE(search(helper, R"({"limit":1})").contains("__endpos"));
  for (auto name : {"title__endpos", "title__endpos_en_"}) {
    auto range = std::format(R"({{"query":{{"range":{{"field":"{}","gte":1}}}}}})", name);
    EXPECT_TRUE(search(helper, range, "unknown_field").contains("Unknown variant label"));
  }
}

INSTANTIATE_TEST_SUITE_P(DirectAndManaged, TextValueEndsReadTest, testing::Bool());

TEST(TextValueEndsProjectionTest, emptyReturnPlanOnlyChecksEnds) {
  CollectionHelper helper("ends_return_plan");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace",
      "variants":{"s":"string"},"endpos":true}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "x y"), UpdateMessage::COMMIT).success);
  auto decorated = search(helper, R"({"query":{"name":"q","match":{"field":"title","val":"x"}},
      "matched_queries":{},"fields":["id","_matched_queries_","title__s"]})");
  EXPECT_TRUE(decorated.contains("_matched_queries_"));
  EXPECT_TRUE(decorated.contains("title__s"));
  EXPECT_TRUE(search(helper, R"({"query":"id:none","fields":["title__nosuch"],"limit":0})",
      "unknown_field").contains("nosuch"));
}

TEST(TextValueEndsProjectionTest, scalarProjectionIgnoresDeadArrays) {
  CollectionHelper helper("ends_scalar_after_array");
  helper.getIndexWriter()->setMergeFactor(1000);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace",
      "endpos":true,"multi":"array"}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title", std::vector<std::string>{"x", "y"}),
      flatdoc("id", "b", "title", "x y"), flatdoc("id", "c", "title", "x y z")},
      UpdateMessage::COMMIT).success);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace",
      "endpos":true,"multi":false}}})");
  constexpr auto sorted = R"({"sort":"title__endpos_","fields":["id","title__endpos_"],"limit":5,
                              "document_format":"columns"})";
  EXPECT_TRUE(search(helper, sorted, "field_type_mismatch").contains("multiple ends"));
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "x"), UpdateMessage::COMMIT).success);
  auto out = search(helper, sorted);
  EXPECT_TRUE(out.contains(R"([{"id":"a","title__endpos_":1},{"id":"b","title__endpos_":2},{"id":"c","title__endpos_":3}])")) << out;
  EXPECT_TRUE(search(helper, R"({"query":"title__endpos_:2","fields":["id"],"limit":5})").contains("\"b\""));
  auto metrics = search(helper, R"j({"limit":0,"ops":{
      "m":"max(title__endpos_)","s":"sum(add(title__endpos_,10))"}})j");
  EXPECT_TRUE(metrics.contains("\"m\":3")) << metrics;
  EXPECT_TRUE(metrics.contains("\"s\":36")) << metrics;
  auto exprSort = search(helper, R"j({"sort":"mul(title__endpos_,-1)","fields":["id"],
                                      "document_format":"columns","limit":5})j");
  EXPECT_TRUE(exprSort.contains(R"([{"id":"c"},{"id":"b"},{"id":"a"}])")) << exprSort;
}

TEST(TextValueEndsProjectionTest, existingLongTemplateRootCanBeReindexedWithEnds) {
  CollectionHelper helper("ends_long_root");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  setSchema(helper, R"({"templates":{"_tt":{"type":"text","analyzer":"whitespace"}}})");
  auto name = std::string(122, 'x') + "_tt";
  for (auto id : {"a", "b"}) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, name, "one two"), UpdateMessage::COMMIT).success);
  }
  setSchema(helper, R"({"templates":{"_tt":{"type":"text","analyzer":"whitespace","endpos":true}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "c", "short_tt", "one two"), UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  EXPECT_EQ(1u, writer->snapshots.readers.getReader()->segments().size());
  auto alias = name + "__endpos_";
  auto get = "{\"fields\":[\"id\",\"" + alias + "\"],\"limit\":10}";
  EXPECT_TRUE(search(helper, get, "value_ends_incomplete").contains("reindex"));
  ASSERT_TRUE(helper.index(flatdoc("id", "a", name, "one two"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", name, "one two"), UpdateMessage::COMMIT).success);
  EXPECT_TRUE(search(helper, get).contains("\"" + alias + "\":2"));
  auto phrase = "{\"query\":{\"phrase\":{\"field\":\"" + name
      + "\",\"text\":\"\\u0002one two\\u0003\"}},\"fields\":[\"id\"]}";
  EXPECT_TRUE(search(helper, phrase).contains("\"b\""));
  auto newName = std::string(122, 'y') + "_tt";
  auto rejected = helper.index(flatdoc("id", "new", newName, "one two"), UpdateMessage::COMMIT);
  ASSERT_EQ(1u, rejected.errors.size());
  EXPECT_EQ("invalid_field_name", rejected.errors.front().code);
}

TEST(TextValueEndsProjectionTest, incompleteIsAnErrorBeforeQueryRewrites) {
  CollectionHelper helper("ends_projection_missing");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace",
      "variants":{"endpos":"int"}}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "old", "title", "99")}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  auto beforeSwitch = writer->snapshots.readers.getReader();
  setSchema(helper, fields);
  EXPECT_TRUE(search(helper, R"({"query":"title__endpos:99"})", "invalid_request")
      .contains("unknown field 'title__endpos'"));
  EXPECT_TRUE(search(helper, R"({"query":"id:absent","fields":["title__*"],"limit":0})",
      "value_ends_incomplete").contains("reindex"));
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "new", "title", "b")}, UpdateMessage::COMMIT).success);
  auto incomplete = writer->snapshots.readers.getReader();
  auto stale = beforeSwitch->field("title__endpos");
  ASSERT_TRUE(stale.exists());
  ASSERT_TRUE(stale.at(0));
  EXPECT_GE(stale.at(0)->ordinal, 0);

  for (auto request : {
      R"({"query":"id:absent","fields":["title__endpos_"],"limit":0})",
      R"({"query":"id:absent","fields":["title__*"],"limit":0})",
      R"({"query":"id:absent AND title__endpos_:100000","limit":0})",
      R"({"query":"id:absent","filter":["title__endpos_:[1 TO 200]"],"limit":0})",
      R"({"query":"id:absent","sort":"title__endpos_","limit":1})",
      R"j({"query":"id:absent","sort":"add(title__endpos_,2)","limit":1})j",
      R"({"query":"title__endpos_:2","sort":"title__endpos_ desc","fields":["id"],"limit":5})",
      R"({"sort":{"field":"title__endpos_","dir":"desc","missing":"_first"},"fields":["id"],"limit":5})",
      R"j({"limit":0,"ops":{"m":"max(title__endpos_)"}})j",
      R"j({"limit":0,"ops":{"x":{"field_facet":{"field":"id","ops":{"m":"max(title__endpos_)"}}}}})j",
      R"({"query":"id:absent","limit":0,"ops":{"end":{"field_facet":{"field":"title__endpos_"}}}})",
  }) {
    EXPECT_TRUE(search(helper, request, "value_ends_incomplete").contains("reindex"));
  }
  ASSERT_TRUE(helper.deleteById("old", UpdateMessage::COMMIT).success);
  auto complete = writer->snapshots.readers.getReader();
  auto lookup = [&] { return complete->field("title__endpos_").at(complete->segments().back()); };
  auto parallel = std::async(std::launch::async, lookup);
  auto* column = lookup();
  EXPECT_EQ(column, parallel.get());
  ASSERT_NE(nullptr, column);
  EXPECT_THROW(incomplete->field("title__endpos_"), ApiError);
  EXPECT_TRUE(search(helper, R"({"fields":["title__endpos_"],"limit":1})").contains("title__endpos_"));
}

TEST(TextValueEndsProjectionTest, missingCoverageSurvivesNestedResolution) {
  CollectionHelper helper("ends_nested_missing");
  setSchema(helper, R"({"fields":{"items":{"type":"nested"},
      "items.title":{"type":"text","analyzer":"whitespace"}}})");
  CollectionHelper::UpdateBuilder batch;
  batch.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"old","items":[{"title":"old words"}]})", mr));
  }).commit();
  ASSERT_TRUE(helper.submit(batch).success);
  setSchema(helper, R"({"fields":{"items":{"type":"nested"},
      "items.title":{"type":"text","analyzer":"whitespace","endpos":true}}})");
  for (auto request : {
      R"j({"query":"items:(title__endpos_:[1 TO 3])","limit":0})j",
      R"j({"sort":"min(items.title__endpos_)","limit":1})j",
      R"({"query":"id:absent","fields":["items.title__endpos_"],"limit":0})",
      R"j({"limit":0,"ops":{"m":"min(min(items.title__endpos_))"}})j",
  }) {
    EXPECT_TRUE(search(helper, request, "value_ends_incomplete").contains("reindex"));
  }
}

TEST(TextValueEndsProjectionTest, collectionDefaultsEnableEndsOnlyForNames) {
  CollectionHelper helper("ends_default_names");
  auto schema = helper.collection().getSchema();
  for (auto field : {"author_name", "authors_names"}) {
    auto* type = dynamic_cast<TextFieldType*>(schema->getFieldTypePtr(field));
    ASSERT_TRUE(type);
    EXPECT_TRUE(type->endpos);
  }
  EXPECT_FALSE(static_cast<TextFieldType*>(schema->getFieldTypePtr("body_t"))->endpos);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "author_name", "Ursula Le Guin",
      "authors_names", std::vector<std::string>{"Le Guin", "Butler"}), UpdateMessage::COMMIT).success);
  EXPECT_TRUE(search(helper, R"({"query":"author_name__endpos_:3","fields":["id"]})").contains("\"a\""));
  EXPECT_TRUE(search(helper, R"({"query":"authors_names__endpos_:103","fields":["id"]})").contains("\"a\""));
  auto old = Schema::createDefaultSchema();
  EXPECT_FALSE(static_cast<TextFieldType*>(old->getFieldTypePtr("author_name"))->endpos);
}

TEST(TextValueEndsProjectionTest, schemaValidationAndInheritedDynamicFields) {
  CollectionHelper helper("ends_schema");
  EXPECT_THROW(setSchema(helper, R"({"fields":{"n":{"type":"int","endpos":false}}})"), SchemaError);
  EXPECT_THROW(setSchema(helper, R"({"fields":{"title":{"type":"text","index_options":"freqs","endpos":true}}})"), SchemaError);
  EXPECT_THROW(setSchema(helper, R"({"fields":{"title":{"type":"text","endpos":true}},
      "index_sort":{"keys":[{"field":"title__endpos_"}]}})"), SchemaError);
  setSchema(helper, R"({"fields":{
      "title":{"parent":"_marked","variants":{"endpos":"string"}},"plain_":{"type":"int"},
      "note_":{"parent":"_marked","variants":{"endpos":{"parent":"_marked"}}},
      "disabled":{"parent":"_marked","endpos":false}},
      "templates":{"_marked":{"type":"text","analyzer":"whitespace","endpos":true}}})");
  auto schema = helper.collection().getSchema();
  EXPECT_TRUE(dynamic_cast<ValueEndsFieldType*>(schema->getFieldTypePtr("title__endpos_")));
  EXPECT_EQ(FieldType::STRING, schema->physical("title__endpos")->type());
  EXPECT_FALSE(schema->getFieldTypePtr("disabled__endpos_"));
  EXPECT_THROW(schema->resolveInput("title__endpos_"), RequestError);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "one", "story_marked", "a b", "title", "c", "plain_", 17,
                                      "note_", "a b c")},
                             UpdateMessage::COMMIT).success);
  auto snapshot = helper.getIndexWriter()->snapshots.readers.getReader();
  EXPECT_TRUE(snapshot->field("plain_").exists());
  EXPECT_TRUE(snapshot->field("title__endpos").exists());
  EXPECT_TRUE(snapshot->field("story_marked__endpos_").exists());
  EXPECT_TRUE(search(helper, R"({"query":"story_marked__endpos_:2","fields":["story_marked__*"],"limit":1})")
      .contains("story_marked__endpos_"));
  // Where the name ends in an underscore and the user has a variant called endpos.
  for (auto ends : {"note___endpos_", "note___endpos__endpos_"}) {
    auto found = search(helper, std::format(R"({{"query":"{}:3","fields":["note___*"],"limit":1}})", ends));
    EXPECT_TRUE(found.contains(std::format(R"("{}":3)", ends))) << found;
  }
  EXPECT_NO_THROW(schema->resolveInput(std::string(111, 'x') + "_marked"));
  EXPECT_THROW(schema->resolveInput(std::string(112, 'x') + "_marked"), RequestError);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace"}},
      "templates":{"_marked":{"type":"text","analyzer":"whitespace","endpos":false}}})");
  EXPECT_FALSE(helper.getIndexWriter()->snapshots.readers.getReader()->field("story_marked__endpos_").exists());
  EXPECT_TRUE(snapshot->field("story_marked__endpos_").exists());
  setSchema(helper, R"({"fields":{"title":{"type":"text","endpos":true}}})");
  setSchema(helper, R"({"fields":{"title":{"type":"text","variants":{"s":"string"}}}})");
  EXPECT_TRUE(helper.collection().getSchema()->getFieldTypePtr("title__endpos_"));
  EXPECT_THROW(setSchema(helper, R"({"fields":{"title":{"type":"text","index_options":"freqs"}}})"), SchemaError);
  setSchema(helper, R"({"fields":{"title":{"type":"text","index_options":"freqs","endpos":false}}})");
  EXPECT_FALSE(helper.collection().getSchema()->getFieldTypePtr("title__endpos_"));
}

} // namespace
} // namespace luxir::test
