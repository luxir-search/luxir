// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <filesystem>
#include <format>
#include <thread>

#include "luxir/api/padded_input.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/util/Uuid.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

using Mode = api::SchemaRequest_::Mode;

class SearchSettingsTest : public LuxirTest {
protected:
  api::SchemaDef definition(std::string_view json, std::pmr::memory_resource& arena) {
    api::SchemaDef def;
    std::string error;
    if (!api::read_json(def, json, arena, &error)) throw std::runtime_error(error);
    return def;
  }

  LuxirNode::SchemaPublication set(std::string_view json, Mode mode = Mode::SET) {
    std::pmr::monotonic_buffer_resource arena;
    return luxirNode->updateSchema(CollectionId::of("main"), definition(json, arena), mode);
  }

  LocalReqHandle search(std::string_view json) {
    auto req = localReq(luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(-2);
    return req;
  }

  void refused(std::string_view json, std::string_view reason, Mode mode = Mode::SET) {
    try {
      set(json, mode);
      ADD_FAILURE() << "accepted invalid settings";
    } catch (const SchemaError& e) {
      auto message = std::string_view(e.what());
      EXPECT_TRUE(message.contains("Search settings 'shop':")) << message;
      EXPECT_TRUE(message.contains(reason)) << message;
    }
  }
};

TEST_F(SearchSettingsTest, mergedListMatchesAnExplicitRequestIncludingRelaxation) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_w", "red chair", "brand_s", "one", "stock_b", true),
      flatdoc("id", "b", "title_w", "red couch", "brand_s", "two", "stock_b", false),
      flatdoc("id", "c", "title_w", "blue couch", "brand_s", "two", "stock_b", true)}, UpdateMessage::COMMIT).success);

  set(R"({"search_settings":{"shop":{"query":{"instant_query":{"fields":["title_w"],"prefix":false,
        "typos":false,"relax":{"missing_below":10,"max_missing":1}}},
        "filter":["stock_b:true"],"fields":["id","_missing_"],"limit":10,"get_scores":true,
        "ops":{"brand":{"field_facet":{"field":"brand_s","limit":5}}}}}})");
  auto named = search(R"({"settings":"shop","query":{"instant_query":{"q":"red furniture"}},
       "filter":["brand_s:one"],"ops":{"brand":{"field_facet":{"limit":1}}}})");
  auto explicitList = search(R"({"query":{"instant_query":{"q":"red furniture","fields":["title_w"],"prefix":false,
       "typos":false,"relax":{"missing_below":10,"max_missing":1}}},
       "filter":["stock_b:true","brand_s:one"],"fields":["id","_missing_"],"limit":10,"get_scores":true,
       "ops":{"brand":{"field_facet":{"field":"brand_s","limit":1}}}})");
  ASSERT_OK(named);
  ASSERT_OK(explicitList);
  ASSERT_EQ(1u, named->getAllDocs().size());
  ASSERT_EQ(explicitList->responses.size(), named->responses.size());
  for (size_t i = 0; i < named->responses.size(); ++i) {
    std::string a, b;
    ASSERT_TRUE(api::write_json(*named->responses[i]->proto.ops.at("q"), a));
    ASSERT_TRUE(api::write_json(*explicitList->responses[i]->proto.ops.at("q"), b));
    EXPECT_EQ(b, a);
  }
}

TEST_F(SearchSettingsTest, storedTypedFacetReadsTheSentText) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "brand_s", "nike"), flatdoc("id", "b", "brand_s", "nikon"),
      flatdoc("id", "c", "brand_s", "puma")}, UpdateMessage::COMMIT).success);
  set(R"({"search_settings":{"shop":{"query":{"instant_query":{"fields":["title_w"],
        "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}},
        "ops":{"values":{"typed_facet":{"limit":5}}}}}})");
  for (auto [menu, count] : {std::pair<std::string_view, size_t>{"", 2}, {R"(,"ops":{"values":{"typed_facet":{"limit":1}}})", 1}}) {
    auto req = search(std::format(R"({{"settings":"shop","query":{{"instant_query":{{"q":"brand:nik"}}}}{}}})", menu));
    ASSERT_OK(req);
    auto* values = req->docList()->ops.at("values")->facetResult();
    ASSERT_TRUE(values && values->typed);
    EXPECT_EQ(count, values->counts.size());
  }
  refused(R"({"search_settings":{"shop":{"query":"id:a","ops":{"values":{"typed_facet":{}}}}}})", "typed_facet");
}

TEST_F(SearchSettingsTest, resolvesListsInsideTheMergedTreeAndInFusionSources) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  set(R"({"search_settings":{"outer":{"limit":0,"ops":{"inner":{"top_docs":{"limit":0}}}},
                            "inner":{"query":"id:a","fields":["id"],"count_limit":-1},
                            "source":{"query":"id:b","limit":1}}})");
  auto request = search(R"({"ops":{"q":{"top_docs":{"settings":"outer","unset":["/ops/inner"],
          "ops":{"inner":{"top_docs":{"settings":"inner"}}}}},
      "f":{"fusion":{"rrf":{},"fields":["id"],"count_limit":-1,"sources":{"a":{"settings":"source"}}}}}})");
  ASSERT_OK(request);
  auto* inner = request->docList()->ops.at("inner")->docList();
  ASSERT_TRUE(inner);
  EXPECT_EQ(1, inner->found.value_or(-1));
  auto ids = std::get<api::ColStr>(inner->columns.at("id").kind).v;
  ASSERT_EQ(1u, ids.size());
  EXPECT_EQ("a", ids.front());
  auto fused = std::get<api::ColStr>(request->docList("f")->columns.at("id").kind).v;
  ASSERT_EQ(1u, fused.size());
  EXPECT_EQ("b", fused.front());
}

TEST_F(SearchSettingsTest, unsetsApplyToTheirOwnEntryBeforeAnEnclosingMerge) {
  CollectionHelper helper;
  set(R"({"search_settings":{"shop":{"ops":{"related":{"top_docs":{"limit":3,"filter":["tag_s:a"]}}}},
                            "compact":{"limit":5,"filter":["tag_s:b"]}}})");
  auto& engine = luxirNode->getSearchEngine();
  for (const auto& [body, filter] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
       {R"({"settings":"shop","ops":{"related":{"top_docs":{"settings":"compact","unset":["/filter"]}}}})", "tag_s:a"},
       {R"({"settings":"shop","unset":["/ops/related"],
             "ops":{"related":{"top_docs":{"settings":"compact"}}}})", "tag_s:b"}}) {
    std::pmr::monotonic_buffer_resource arena;
    api::SearchRequest request, merged;
    parseQueryRequest(body, request, arena);
    auto explanation = engine.explain(request, "");
    ASSERT_TRUE(api::read_json(merged, explanation.request, arena));
    const auto& outer = std::get<api::TopDocs>(merged.ops.at("q")->kind);
    const auto& related = std::get<api::TopDocs>(outer.ops.at("related")->kind);
    EXPECT_EQ(5, related.limit.value_or(-1));
    ASSERT_EQ(1u, related.filter.size());
    ASSERT_TRUE(related.filter[0].query);
    EXPECT_EQ(filter, std::get<api::ExprQuery>(related.filter[0].query->kind).q);
  }
}

TEST_F(SearchSettingsTest, siblingsRelaxIndependentlyAndResolvedRequestsReplay) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "r1", "title_w", "red chair", "brand_s", "cheap"),
      flatdoc("id", "r2", "title_w", "red couch", "brand_s", "other"),
      flatdoc("id", "b1", "title_w", "blue chair", "brand_s", "cheap"),
      flatdoc("id", "b2", "title_w", "blue couch", "brand_s", "other")}, UpdateMessage::COMMIT).success);
  set(R"({"synonyms":{"products":[["chair","seat"]]},"search_settings":{"shop":{
    "query":{"instant_query":{"fields":["title_w"],"synonyms":["products"],"prefix":false,
      "relax":{"typos_below":0,"missing_below":"always","max_missing":1}}},
    "fields":["id","_missing_"],"get_scores":true,"count_limit":-1,
    "ops":{"price":{"query_facet":{"buckets":{"cheap":"brand_s:cheap"},"selection_mode":"all"}}}
  }}})");
  constexpr auto named = R"({"ops":{
    "red":{"top_docs":{"settings":"shop","query":{"instant_query":{"q":"red furniture","typos":false,"synonyms":[]}},
                       "ops":{"price":{"query_facet":{"selected":"cheap"}}}}},
    "blue":{"top_docs":{"settings":"shop","query":{"instant_query":{"q":"blue furniture"}}}}
  }})";
  auto explicitLists = search(R"({"ops":{
    "red":{"top_docs":{"query":{"instant_query":{"q":"red furniture","typos":false,"synonyms":[],"fields":["title_w"],
      "prefix":false,"relax":{"typos_below":0,"missing_below":"always","max_missing":1}}},
      "fields":["id","_missing_"],"get_scores":true,"count_limit":-1,
      "ops":{"price":{"query_facet":{"buckets":{"cheap":"brand_s:cheap"},"selection_mode":"all","selected":"cheap"}}}}},
    "blue":{"top_docs":{"query":{"instant_query":{"q":"blue furniture","synonyms":["products"],"fields":["title_w"],
      "prefix":false,"relax":{"typos_below":0,"missing_below":"always","max_missing":1}}},
      "fields":["id","_missing_"],"get_scores":true,"count_limit":-1,
      "ops":{"price":{"query_facet":{"buckets":{"cheap":"brand_s:cheap"},"selection_mode":"all"}}}}}
  }})");
  ASSERT_OK(explicitLists);
  ASSERT_EQ(1u, explicitLists->getAllDocs("red").size());
  ASSERT_EQ(2u, explicitLists->getAllDocs("blue").size());
  auto results = [](const auto& request, const char* name) {
    std::vector<std::string> out;
    for (auto* response : request->responses) {
      if (const auto* op = response->proto.ops.find(name)) {
        if (!api::write_json(**op, out.emplace_back())) throw std::runtime_error("cannot render list");
      }
    }
    return out;
  };
  auto equal = [&](const auto& request) {
    ASSERT_OK(request);
    for (auto name : {"red", "blue"}) EXPECT_EQ(results(explicitLists, name), results(request, name));
  };
  equal(search(named));

  auto& engine = luxirNode->getSearchEngine();
  auto binary = localReq(engine);
  api::SearchRequest wire;
  parseQueryRequest(named, wire, binary->mr);
  auto explanation = engine.explain(wire, "");
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(wire, bytes));
  ASSERT_TRUE(api::decode(binary->rawRequest(), api::copyToPaddedInput(bytes, binary->mr), binary->mr));
  binary->collection("main").execute(-2);
  equal(binary);
  equal(search(explanation.request));
}

TEST_F(SearchSettingsTest, validatesReturnFieldsAndBoxesInStoredLists) {
  CollectionHelper helper;
  set(R"({"fields":{"body":{"type":"text","stored":false}}})");
  refused(R"({"search_settings":{"shop":{"fields":["body"]}}})", "has no retrievable value");
  refused(R"({"search_settings":{"shop":{"ops":{"related":{"top_docs":{"fields":["body"]}}}}}})",
      "has no retrievable value");
  refused(R"({"search_settings":{"shop":{"query":{"instant_query":{"fields":["title_w"]},"boost":2}}}})",
      "needs its own q");
  refused(R"json({"search_settings":{"shop":{"query":"instant_query(fields=[title_w])"}}})json",
      "needs its own q");
  refused(R"({"search_settings":{"shop":{"filter":[{"simple_query":{"fields":["title_w"]}}]}}})", "needs its own q");
  refused(R"json({"search_settings":{"shop":{"filter":["simple_query(fields=[title_w])"]}}})json", "needs its own q");
  refused(R"({"search_settings":{"shop":{"filter":["brand_s:$brand"]}}})", "undefined variable $brand");
  refused(R"({"search_settings":{"shop":{"ops":{"brand":{"field_facet":{"field":"brand_s","sort":["_count"]}}}}}})",
      "unknown sort key '_count'");
  refused(R"({"search_settings":{"shop":{"ops":{"related":{"top_docs":{"query":{
    "boolean":{"required":[{"simple_query":{"fields":["title_w"]}}]}
  }}}}}}})", "needs its own q");
  set(R"({"search_settings":{"shop":{"query":{"instant_query":{"q":"red","fields":["title_w"]},"boost":2},
    "ops":{"one":{"top_docs":{"query":{"instant_query":{"fields":["title_w"],"q":"green"}}}},
           "two":{"top_docs":{"query":{"simple_query":{"fields":["title_w"]}}}}}}}})");
  // A change to a field can break an entry that the write does not name.
  set(R"({"fields":{"note":"text"},"search_settings":{"notes":{"fields":["note"]}}})");
  try {
    set(R"({"fields":{"note":{"type":"text","stored":false}}})");
    ADD_FAILURE() << "accepted a field change that breaks an entry";
  } catch (const SchemaError& e) {
    EXPECT_TRUE(std::string_view(e.what()).contains("Search settings 'notes':")) << e.what();
  }
  set(R"({"search_settings":{"sort_only":{"sort":"_missing_ asc"}}})");
  auto request = search(R"({"settings":"sort_only","query":{"instant_query":{"fields":["title_w"],"q":"red"}}})");
  ASSERT_OK(request);
}

TEST_F(SearchSettingsTest, rejectsUnknownNameAndOrphanUnset) {
  CollectionHelper helper;
  set(R"({"search_settings":{"private":{"limit":0}}})");
  auto unknown = search(R"({"ops":{"results":{"top_docs":{"settings":"none"}}}})");
  EXPECT_FALSE(unknown->ok());
  EXPECT_TRUE(unknown->errorMsg().contains("List 'results': unknown search settings 'none'"));
  EXPECT_FALSE(unknown->errorMsg().contains("private"));
  auto unset = search(R"({"unset":["/limit"]})");
  EXPECT_FALSE(unset->ok());
  EXPECT_TRUE(unset->errorMsg().contains("unset requires settings"));
}

TEST_F(SearchSettingsTest, expressionIsPrivateToEachRequest) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  set(R"({"search_settings":{"shop":{"query":"id:a","fields":["id"],"count_limit":-1}}})");
  std::vector<std::jthread> workers;
  for (int i = 0; i < 4; ++i) {
    workers.emplace_back([&] {
      for (int j = 0; j < 12; ++j) {
        auto request = search(R"({"settings":"shop"})");
        ASSERT_OK(request);
        EXPECT_EQ(1, request->getMatchCount());
        EXPECT_EQ(1u, request->getAllDocs().size());
      }
    });
  }
}

TEST_F(SearchSettingsTest, reloadsFromDiskAndReplaceAllRemovesOmittedNames) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-settings-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  auto id = CollectionId::of("main");
  std::pmr::monotonic_buffer_resource arena;
  {
    LuxirNode node(config);
    CollectionHelper helper(node, "main");
    ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
    node.updateSchema(id, definition(R"({"search_settings":{"shop":{"query":"id:a","count_limit":-1}}})", arena), Mode::SET);
    node.updateSchema(id, definition(R"({"search_settings":{"other":{"limit":0}}})", arena), Mode::SET);
  }
  LuxirNode node(config);
  ASSERT_TRUE(node.getCollection(id)->getSchema()->searchSettings.contains("shop"));
  auto req = localReq(node.getSearchEngine());
  parseQueryRequest(R"({"settings":"shop"})", req->rawRequest(), req->mr);
  req->collection("main").execute(-2);
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
  auto published = node.updateSchema(id, definition(R"({"search_settings":{"other":{"limit":1}}})", arena), Mode::REPLACE_ALL);
  EXPECT_FALSE(published.snapshot->schema->searchSettings.contains("shop"));
  EXPECT_TRUE(published.snapshot->schema->searchSettings.contains("other"));
}

TEST_F(SearchSettingsTest, checksSchemaWritesAgainstTheCandidate) {
  CollectionHelper helper;
  for (const auto& [list, reason] : std::initializer_list<std::pair<std::string_view, std::string_view>>{
       {R"({"settings":"old"})", "settings belongs"},
       {R"({"ops":{"nested":{"top_docs":{"unset":["/limit"]}}}})", "unset belongs"},
       {R"({"offset":0})", "offset belongs"},
       {R"({"pins":["p"]})", "pins belong"},
       {R"({"explain_pins":false})", "explain_pins belongs"},
       {R"({"query":{"simple_query":{"q":"x","fields":["title_w"]}}})", "q belongs"},
       {R"({"query":{"instant_query":{"caret":0,"fields":["title_w"]}}})", "caret belongs"},
       {R"({"query":{"instant_query":{"fields":["absent"]}}})", "absent"},
       {R"({"query":{"instant_query":{"fields":["title_w"],"synonyms":["no-set"]}}})", "no-set"}}) {
    refused(std::format(R"({{"search_settings":{{"shop":{}}}}})", list), reason);
  }
  const auto box = R"({"query":{"instant_query":{"fields":["title_w"],"synonyms":["products"]}}})";
  set(std::format(R"({{"synonyms":{{"products":[["sofa","couch"]]}}, "search_settings":{{"shop":{}}}}})", box));
  refused(std::format(R"({{"fields":{{"title_w":"text"}},"search_settings":{{"shop":{}}}}})", box),
      "products", Mode::REPLACE_ALL);

  std::pmr::monotonic_buffer_resource arena;
  auto bad = definition(R"({"search_settings":{"shop":{"query":{"simple_query":{"fields":["absent"]}}}}})", arena);
  EXPECT_THROW(luxirNode->createCollection("invalid_settings", &bad), SchemaError);
}

TEST_F(SearchSettingsTest, warnsAboutAnUntouchedSettingThatAlreadyFails) {
  CollectionHelper helper;
  std::pmr::monotonic_buffer_resource arena;
  auto def = definition(R"({"search_settings":{"shop":{"query":{"simple_query":{"fields":["absent"]}}}}})", arena);
  helper.collection().setSchema(Schema::fromProto(def, helper.collection().getSchema().get()));
  auto published = set(R"({"synonyms":{"products":[["sofa","couch"]]}})");
  const auto& warnings = published.snapshot->schema->updateWarnings;
  ASSERT_EQ(1u, warnings.size());
  EXPECT_EQ("invalid_search_settings", warnings.front().first);
  EXPECT_TRUE(warnings.front().second.contains("Search settings 'shop':"));
  // Also when the entry is written back unchanged, as with replace_all.
  published = set(R"({"search_settings":{"shop":{"query":{"simple_query":{"fields":["absent"]}}},"other":{"limit":3}}})",
      Mode::REPLACE_ALL);
  EXPECT_EQ(1u, published.snapshot->schema->updateWarnings.size());
  refused(R"({"search_settings":{"shop":{"limit":3,"query":{"simple_query":{"fields":["absent"]}}}}})", "absent");
}

} // namespace
} // namespace luxir::test
