// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <format>

#include "luxir/query/Synonyms.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"

namespace luxir::test {
namespace {

using Mode = api::SchemaRequest_::Mode;
class SynonymSetsTest : public LuxirTest {
protected:
  static void set(Collection& collection, std::string_view json, Mode mode = Mode::SET) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef schema;
    std::string error;
    if (!api::read_json(schema, json, arena, &error)) throw std::runtime_error(error);
    collection.updateSchema(schema, mode);
  }

  LocalReqHandle query(std::string_view rules, std::string_view words = "couch",
                       std::shared_ptr<IndexReader> reader = {}) {
    auto req = localReq(luxirNode->getSearchEngine());
    req->reader = std::move(reader);
    parseQueryRequest(std::format(R"({{"query":"*:*","filter":[{{"instant_query":{{"q":"{}","fields":["title_w"],
        "prefix":false,"typos":false,"spacing":false,"relax":false,"synonyms":{}}}}}],"fields":["id"],"count_limit":-1,"limit":-1,
        "document_format":"columns"}})",
        words, rules), req->rawRequest(), req->mr);
    req->collection("main").execute(false);
    return req;
  }

  void expectHit(std::string_view rules, std::string_view id, std::string_view words = "couch",
                 std::shared_ptr<IndexReader> reader = {}) {
    auto req = query(rules, words, std::move(reader));
    ASSERT_OK(req);
    ASSERT_EQ(1, req->getMatchCount());
    auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
    ASSERT_EQ(1u, ids.size());
    EXPECT_EQ(id, ids.front());
  }
};

TEST_F(SynonymSetsTest, alternatesAcrossSchemaVersions) {
  CollectionHelper helper;
  auto& collection = helper.collection();
  set(collection, R"({"synonyms":{"products":[["couch","sofa"]],"other":[["couch","bench"]],
    "alias":[["couch","sofa"]],"empty":[]}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "1", "title_w", "sofa"), flatdoc("id", "2", "title_w", "bench"),
      flatdoc("id", "3", "title_w", "chair"), flatdoc("id", "4", "title_w", "sausage"),
      flatdoc("id", "5", "title_w", "puppy")}, UpdateMessage::COMMIT).success);
  helper.getIndexWriter()->snapshots.readers.testSetFilterCache(std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0, .admissionThreshold = 1}));
  auto before = collection.getSchema();
  EXPECT_EQ(before->synonymSets.at("products"), before->synonymSets.at("alias"));
  auto oldReader = collection.getReaderManager().getReader();
  auto* cache = oldReader->filterCache();
  for (int i = 0; i < 3; ++i) {
    expectHit(R"(["products"])", "1");
    expectHit(R"(["other"])", "2");
  }
  set(collection, R"({"synonyms":{"products":[["couch","chair"],["hot dog","sausage"]]}})");
  auto after = collection.getSchema();
  EXPECT_NE(before->synonymSets.at("products"), after->synonymSets.at("products"));
  EXPECT_EQ(before->synonymSets.at("other"), after->synonymSets.at("other"));
  EXPECT_EQ(cache, collection.getReaderManager().getReader()->filterCache());
  for (int i = 0; i < 3; ++i) {
    expectHit(R"(["products"])", "3");
    expectHit(R"(["other"])", "2");
    expectHit(R"(["products",["dog","puppy"]])", "4", "hot dog");
  }
  expectHit(R"(["products"])", "1", "couch", oldReader);
  auto empty = query(R"(["empty"])");
  ASSERT_OK(empty);
  EXPECT_EQ(0, empty->getMatchCount());
  set(collection, R"({"synonyms":{"other":[]}})", Mode::REPLACE_ALL);
  EXPECT_EQ(1u, collection.getSchema()->synonymSets.size());
  EXPECT_FALSE(collection.getSchema()->synonymSets.contains("products"));
}

TEST_F(SynonymSetsTest, rejectsInvalidStoredEntriesBySetAndOrdinal) {
  CollectionHelper helper;
  auto& collection = helper.collection();
  auto before = collection.getSchema();
  for (auto json : {R"("another")", R"({})", R"(["single"])", R"(["", "sofa"])",
                    R"([" \u200b ", "sofa"])", R"({"from":"couch","to":"sofa","weight":0})"}) {
    SCOPED_TRACE(json);
    try {
      set(collection, std::format(R"({{"synonyms":{{"products":[["a","b"],{}]}}}})", json));
      ADD_FAILURE() << "accepted invalid synonym entry";
    } catch (const SchemaError& error) {
      EXPECT_TRUE(std::string_view(error.what()).contains("products"));
      EXPECT_TRUE(std::string_view(error.what()).contains("entry 2"));
    }
    EXPECT_EQ(before, collection.getSchema());
  }
}

TEST_F(SynonymSetsTest, validatesInlineOrdinalsAndResolvesABareSetName) {
  CollectionHelper helper;
  set(helper.collection(), R"({"synonyms":{"products":[["couch","sofa"]]}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "1", "title_w", "sofa"), UpdateMessage::COMMIT).success);
  expectHit(R"("products")", "1");
  auto bad = query(R"(["products",["couch"]])");
  EXPECT_FALSE(bad->ok());
  EXPECT_TRUE(bad->errorMsg().contains("instant_query: Synonym entry 2"));
}

TEST_F(SynonymSetsTest, schemaJsonAllocatesSetSlotsOnce) {
  std::string json = R"({"synonyms":{)";
  constexpr size_t count = 640;
  for (size_t i = 0; i < count; ++i) {
    if (i) json += ',';
    json += std::format(R"("set{}":[])", i);
  }
  json += "}}";
  RequestMemTracker tracker(0);
  RequestMemResource storage(tracker, "schema JSON");
  std::pmr::monotonic_buffer_resource arena(&storage);
  api::SchemaDef schema;
  ASSERT_TRUE(api::read_json(schema, json, arena));
  ASSERT_EQ(count, schema.synonyms.size());
  EXPECT_TRUE(schema.synonyms.contains("set639"));
  EXPECT_LT(storage.bytes(), 512u * 1024);
}

TEST_F(SynonymSetsTest, largeSetSurvivesCloseAndAttach) {
  {
    CollectionHelper helper;
    std::string json = R"({"synonyms":{"products":[)";
    for (int i = 0; i < 10000; ++i) {
      if (i > 0) json += ',';
      json += std::format(R"(["source{}","target{}"])", i, i);
    }
    set(helper.collection(), json + "]}}");
    ASSERT_TRUE(helper.index(flatdoc("id", "1", "title_w", "target9999"), UpdateMessage::COMMIT).success);
  }
  luxirNode->closeCollection("main");
  auto reopened = luxirNode->attachCollection("main");
  ASSERT_TRUE(reopened->getSchema()->synonymSets.contains("products"));
  EXPECT_EQ(10000u, reopened->getSchema()->synonymSets.at("products")->getEntries().size());
  expectHit(R"(["products"])", "1", "source9999");
}

} // namespace
} // namespace luxir::test
