// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// End-to-end tests of the plugin extension points through the example plugin:
// query types, search ops, extra result columns, HTTP routes, node lifecycle.

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <format>
#include <future>
#include <mutex>
#include <thread>

#include "ExampleQuery.h"
#include "ExampleNodeState.h"
#include "ExampleSearch.h"
#include "luxir/plugin/Registries.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/HttpServer.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

void exampleThrowOnNodeStateCreation(bool value);

using namespace luxir;
using namespace luxir::test;

namespace {

class PluginExtensionTest : public LuxirTest {
protected:
  CollectionHelper helper;
  std::unique_ptr<HttpServer> server;

  void SetUp() override {
    initPlugins(addConfiguredPlugins);
    helper.clear();
    helper.indexAll({flatdoc("id", "d1", "cat_s", "x"), flatdoc("id", "d2", "cat_s", "y")}, UpdateMessage::COMMIT);
    helper.indexAll({flatdoc("id", "d3", "cat_s", "x"), flatdoc("id", "d4", "cat_s", "x")}, UpdateMessage::COMMIT);
    helper.deleteById("d4", UpdateMessage::COMMIT);
    server = std::make_unique<HttpServer>(*LuxirTest::luxirNode, 1, 0);
    server->start();
  }
  void TearDown() override { server->shutdown(); }

  http::response<http::string_body> post(std::string_view target, std::string body) {
    return httpRequest(server->getPort(), http::verb::post, target, std::move(body));
  }
  // Bounded, so a route that never answers fails the test instead of hanging it.
  http::response<http::string_body> get(std::string_view target) {
    return httpRequest(server->getPort(), http::verb::get, target, {}, "application/json", std::chrono::seconds(5));
  }
  http::response<http::string_body> search(std::string body) {
    return post("/collections/main/_search", std::move(body));
  }
  LocalReqHandle sampleDocs(std::string_view params, api::DocFormat format) {
    auto req = localReq(helper.getSearchEngine());
    req->docFormatDefault = format;
    std::string json = R"({"ops":{"s":{"sample_docs":)" + std::string(params) + "}}}";
    auto text = api::build::arenaStr(req->mr, json);
    EXPECT_TRUE(api::read_json(req->rawRequest(), text, req->mr));
    req->execute();
    return req;
  }
  // found for a filter-only search over `query` (a JSON query value).
  std::string found(const std::string& query) {
    auto res = search(R"({"query":)" + query + R"(,"fields":["id"],"count_limit":-1})");
    EXPECT_EQ(200, res.result_int()) << query << "\n" << res.body();
    auto at = res.body().find(R"("found":)");
    if (at == std::string::npos) return "none";
    return res.body().substr(at + 8, res.body().find_first_of(",}", at + 8) - at - 8);
  }
};

void noop(HttpPluginRequest&, HttpPluginResponse&) {}

// Holds n threads of an executor (each runs a task that waits) until
// release() or destruction.
class HeldThreads {
  std::shared_ptr<std::atomic<int>> held = std::make_shared<std::atomic<int>>(0);
  std::promise<void> released;
  std::shared_future<void> wait = released.get_future().share();
  std::once_flag once;
  int n;

public:
  template <class Enqueue>
  HeldThreads(int n, Enqueue enqueue) : n(n) {
    for (int i = 0; i < n; i++) {
      enqueue([held = held, wait = wait] {
        (*held)++;
        wait.wait();
      });
    }
    auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
    while (!all() && std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
  }
  ~HeldThreads() { release(); }
  bool all() const { return held->load() == n; }
  void release() { std::call_once(once, [this] { released.set_value(); }); }
};

}  // namespace

TEST(PluginRegistryTest, queryTypesValidateNames) {
  QueryRegistry r;
  auto maker = [](PluginQueryContext&) -> Query* { return nullptr; };
  r.add("my_query", maker);
  EXPECT_THROW(r.add("my_query", maker), std::invalid_argument);
  EXPECT_THROW(r.add("match", maker), std::invalid_argument);   // a built-in arm
  EXPECT_THROW(r.add("plugin", maker), std::invalid_argument);
  EXPECT_THROW(r.add("Bad-Name", maker), std::invalid_argument);
  EXPECT_THROW(r.add("no_maker", QueryMaker{}), std::invalid_argument);
  EXPECT_THROW(r.add("bad_positional", PluginQueryDef{maker, {}, "x"}), std::invalid_argument);
  EXPECT_NE(nullptr, r.find("my_query"));
  try {
    r.require("nope");
    FAIL();
  } catch (const RequestError& e) {
    EXPECT_NE(std::string::npos, std::string(e.what()).find("registered plugin query types: my_query")) << e.what();
  }
  r.freeze();
  EXPECT_THROW(r.add("later", maker), std::logic_error);
}

TEST(PluginRegistryTest, searchOpsValidateNames) {
  SearchOpRegistry r;
  auto maker = [](PluginOpContext&) -> SearchOp* { return nullptr; };
  r.add("my_op", maker);
  EXPECT_THROW(r.add("my_op", maker), std::invalid_argument);
  EXPECT_THROW(r.add("top_docs", maker), std::invalid_argument);
  EXPECT_THROW(r.add("domain", maker), std::invalid_argument);
  EXPECT_THROW(r.add("", maker), std::invalid_argument);
  EXPECT_THROW(r.add("no_maker", SearchOpMaker{}), std::invalid_argument);
  EXPECT_THROW(r.require("nope"), RequestError);
  r.freeze();
  EXPECT_THROW(r.add("later", maker), std::logic_error);
}

TEST(PluginRegistryTest, httpRoutesValidatePatternsAndMatch) {
  HttpRouteRegistry r;
  r.add("GET", "/_plugins/p/items/{item}", noop);
  r.add("POST", "/_plugins/p/items/{item}", noop, true);
  r.add("POST", "/collections/{collection}/_graph/paths", noop);
  EXPECT_THROW(r.add("GET", "/_plugins/p/items/{item}", noop), std::invalid_argument);   // duplicate
  EXPECT_THROW(r.add("PATCH", "/_plugins/p/x", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/elsewhere/x", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/collections/{collection}/x/_search", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/collections/{collection}/_snapshot/x", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/collections/{c}/_x", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/_plugins/{p}/x", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/_plugins/p/x", HttpHandler{}), std::invalid_argument);
  // Overlapping patterns: a capture against another capture or a literal.
  EXPECT_THROW(r.add("GET", "/_plugins/p/items/{other}", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/_plugins/p/items/all", noop), std::invalid_argument);
  EXPECT_THROW(r.add("GET", "/collections/{collection}/_graph/{what}", noop), std::invalid_argument);
  r.add("GET", "/_plugins/p/items/{item}/tags", noop);  // a different segment count is fine
  r.add("GET", "/_plugins/p/other/{item}", noop);       // literals differ at one position

  auto m = r.match("/_plugins/p/items/42");
  ASSERT_TRUE(m);
  EXPECT_EQ(2u, m->routes.size());
  EXPECT_EQ("GET, POST", m->allow);
  ASSERT_EQ(1u, m->params.size());
  EXPECT_EQ("item", m->params[0].first);
  EXPECT_EQ("42", m->params[0].second);
  auto c = r.match("/collections/books/_graph/paths");
  ASSERT_TRUE(c);
  EXPECT_EQ("books", c->params[0].second);
  EXPECT_FALSE(r.match("/_plugins/p/items"));
  EXPECT_FALSE(r.match("/_plugins/p/items/42/more"));
}

TEST_F(PluginExtensionTest, queryTypeInJsonAndExpr) {
  EXPECT_EQ("2", found(R"({"doc_ids":{"values":["d1","d2","d4"]}})"));  // d4 is deleted
  EXPECT_EQ("1", found(R"({"doc_ids":{"values":["d1","d2"],"within":{"match":{"cat_s":"x"}}}})"));
  EXPECT_EQ("2", found(R"({"doc_ids":{"values":["d1","d2","d3"],"within":"cat_s:x"}})"));
  EXPECT_EQ("1", found(R"({"plugin":{"name":"doc_ids","params":{"values":"d3"}}})"));
  EXPECT_EQ("1", found(R"({"boolean":{"required":[{"doc_ids":{"values":["d1","d3"]}}],"prohibited":[{"match":{"id":"d3"}}]}})"));
  EXPECT_EQ("2", found(R"x("doc_ids([d1, d2])")x"));
  EXPECT_EQ("2", found(R"x("doc_ids([d1, d2, d3], within=cat_s:x)")x"));
  EXPECT_EQ("1", found(R"x("doc_ids(values=[d1, d2, d3], within=(cat_s:x AND id:d3))")x"));
  EXPECT_EQ("2", found(R"x("doc_ids([d2]) OR id:d1")x"));
}

TEST_F(PluginExtensionTest, queryTypeErrors) {
  auto expectError = [&](const std::string& query, std::string_view text) {
    auto res = search(R"({"query":)" + query + "}");
    EXPECT_EQ(400, res.result_int()) << query << "\n" << res.body();
    EXPECT_NE(std::string::npos, res.body().find(text)) << query << "\n" << res.body();
  };
  expectError(R"({"plugin":{"name":"nope"}})", "unknown query type 'nope'");
  expectError(R"({"doc_ids":{"vals":["d1"]}})", "doc_ids: unknown parameter 'vals'; valid: values, within");
  expectError(R"({"doc_ids":{"values":[1,2]}})", "doc_ids: 'values' must be a string or an array of strings");
  expectError(R"({"doc_ids":"d1"})", "a plugin arm takes an object of parameters");
  expectError(R"({"doc_ids":{"values":["d1"],"values":["d2"]}})", "duplicate plugin parameter");
  expectError(R"({"not_registered":{}})", "unknown_key");
  expectError(R"x("doc_ids(vals=[d1])")x", "unknown argument 'vals' for doc_ids()");
  expectError(R"({"unscoped_value":{"value":"d1"}})",
              "query type 'unscoped_value' returned a PLUGIN query that must derive from PluginQueryBase");
  expectError(R"x("unscoped_value(d1)")x",
              "query type 'unscoped_value' returned a PLUGIN query that must derive from PluginQueryBase");
}

TEST(PluginQueryTest, identityAndSharedFilterCache) {
  LuxirNode node;
  CollectionHelper helper(node, "plugin_identity");
  FilterCacheConfig config;
  config.minSegmentDocs = 0;
  config.admissionThreshold = 1;
  auto cache = std::make_shared<FilterCache>(config);
  helper.getIndexWriter()->snapshots.readers.filterCache = cache;
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "x", "cat_s", "y"), flatdoc("id", "y", "cat_s", "x")},
                              UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  MemPool pool;
  google::protobuf::Arena arena;
  ParseContext parseContext(pool, *reader->schema(), arena, CoerceContext{}, "");
  ProtobufQueryParser parser(parseContext);
  auto parse = [&](std::string_view json) {
    api::Query wire;
    EXPECT_TRUE(api::read_json(wire, json, pool));
    return parser.parse(wire);
  };
  auto* category = parse(R"({"field_value":{"value":"x"}})");
  auto* same = parse(R"x("field_value(x)")x");
  auto* byId = parse(R"({"field_value":{"value":"x","by_id":true}})");
  auto* alias = parse(R"({"field_value_alias":{"value":"x"}})");
  auto* different = parse(R"({"field_value":{"value":"y"}})");
  ASSERT_EQ(QueryKind::PLUGIN, category->getKind());
  EXPECT_FALSE(logicalConsumesDomain(*category));
  EXPECT_FALSE(logicalConsumesDomain(*byId));
  EXPECT_NE(nullptr, dynamic_cast<example::CategoryValueQuery*>(category));
  EXPECT_NE(nullptr, dynamic_cast<example::IdValueQuery*>(byId));
  EXPECT_TRUE(category->equals(*same));
  EXPECT_EQ(category->hash(), same->hash());
  for (auto* other : {byId, alias, different}) {
    EXPECT_FALSE(category->equals(*other));
    EXPECT_FALSE(other->equals(*category));
    EXPECT_NE(category->hash(), other->hash());
  }
  const auto& [name, def] = QueryRegistry::global().require("field_value");
  EXPECT_EQ(name.data(), static_cast<PluginQueryBase*>(category)->registeredName().data());
  EXPECT_EQ(name.data(), static_cast<PluginQueryBase*>(same)->registeredName().data());

  const void* categoryEntry = nullptr;
  // Each Context is a separate request: the second query must hit the shared
  // cache, and the other class must materialize its own distinct document.
  Query* queries[] = {category, same, byId, alias};
  for (int i = 0; i < 4; i++) {
    MemPool executionPool;
    Query::Context context(executionPool, *reader);
    queries[i]->validateLogical(context.planningContext());
    auto* use = context.getFilterUse(*queries[i]);
    ASSERT_NE(nullptr, use);
    ASSERT_NE(nullptr, use->entryIdentityForTest());
    if (i == 0) categoryEntry = use->entryIdentityForTest();
    if (i == 1) {
      EXPECT_EQ(categoryEntry, use->entryIdentityForTest());
    }
    if (i >= 2) {
      EXPECT_NE(categoryEntry, use->entryIdentityForTest());
    }
    auto docs = QueryPrep::materializeEffectiveFilter(
        *queries[i]->createWeight(context, 0), use, *reader, reader->segments()[0], nullptr);
    ASSERT_NE(nullptr, docs.get());
    EXPECT_EQ(1, docs.get()->card());
    EXPECT_TRUE(docs.get()->get(i == 2 ? 0 : 1));
    EXPECT_FALSE(docs.get()->get(i == 2 ? 1 : 0));
    EXPECT_EQ((uint64_t)(i == 0 ? 1 : i), cache->counters().builds);
  }
  EXPECT_EQ(3u, cache->entryCountForTest());
  EXPECT_GT(cache->counters().hits, 0u);

  auto req = localReq(helper.getSearchEngine());
  auto& op = req->collection("plugin_identity").topDocs("q").allQuery().countLimit();
  api::Query filter;
  ASSERT_TRUE(api::read_json(filter, R"({"field_value":{"value":"x","by_id":true}})", req->mr));
  op.filter(filter).fields({"id"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  const auto* id = find(docs[0], "id");
  ASSERT_NE(nullptr, id);
  EXPECT_EQ("x", std::get<std::string>(*id));
}

TEST_F(PluginExtensionTest, explainRoundTripsPluginArms) {
  auto res = post("/collections/main/_search?explain=request",
                  R"({"query":{"doc_ids":{"values":["d1"]}},"ops":{"s":{"sample_docs":{"ids":["d1"]}}}})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find(R"("plugin":{"name":"doc_ids","params":{"values":["d1"]}})")) << res.body();
  EXPECT_NE(std::string::npos, res.body().find(R"("plugin":{"name":"sample_docs","params":{"ids":["d1"]}})")) << res.body();
}

TEST_F(PluginExtensionTest, searchOpWithExtraColumnAndNestedOps) {
  auto res = search(R"({"ops":{"s":{"sample_docs":{"ids":["d3","d4","d1"],"fields":["id","_rank"],)"
                    R"("ops":{"cats":{"field_facet":{"field":"cat_s"}}}}}}})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  const std::string& body = res.body();
  auto d3 = body.find(R"({"id":"d3","_rank":1})");
  auto d1 = body.find(R"({"id":"d1","_rank":2})");
  EXPECT_NE(std::string::npos, d3) << body;
  EXPECT_NE(std::string::npos, d1) << body;
  EXPECT_LT(d3, d1) << body;
  EXPECT_EQ(std::string::npos, body.find(R"("d4")")) << body;
  EXPECT_NE(std::string::npos, body.find(R"("found":2)")) << body;
  // Both sampled docs have cat_s x; the facet ran over exactly them.
  EXPECT_NE(std::string::npos, body.find(R"("cats":{"buckets":[{"val":"x","count":2}]})")) << body;

  auto bad = search(R"({"ops":{"s":{"sample_docs":{"ids":["d1"],"ops":{"c":{"field_facet":{"field":"cat_s"},)"
                    R"("domain":{"query":{"all":true}}}}}}}})");
  EXPECT_EQ(400, bad.result_int()) << bad.body();
  EXPECT_NE(std::string::npos, bad.body().find("domain is not supported under a plugin operation's ops")) << bad.body();
  auto unknown = search(R"({"ops":{"s":{"plugin":{"name":"nope"}}}})");
  EXPECT_EQ(400, unknown.result_int()) << unknown.body();
  // Out-of-tree plugins may register more operations beside the example's.
  EXPECT_NE(std::string::npos, unknown.body().find("unknown search op 'nope'; registered plugin operations: ")) << unknown.body();
  EXPECT_NE(std::string::npos, unknown.body().find("sample_docs")) << unknown.body();
}

TEST_F(PluginExtensionTest, queryCountUsesMaterializedWeightAndInputDomain) {
  auto req = localReq(helper.getSearchEngine());
  ASSERT_TRUE(api::read_json(req->rawRequest(), R"({"ops":{
    "n":{"query_count":{"query":"cat_s:x"}},
    "q":{"top_docs":{"query":"id:d1","limit":0,
      "ops":{"n":{"query_count":{"query":"cat_s:x"}}}}}
  }})", req->mr));
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(2, req->responses.back()->proto.ops.at("n")->asInt());
  ASSERT_NE(nullptr, req->docList("q"));
  EXPECT_EQ(1, req->docList("q")->ops.at("n")->asInt());
}

// A numeric field facet's result child that binds to the facet's value
// column counts what it counts over bucket domains: single- and
// multi-valued fields (a repeated value counts a document once), deletes,
// fewer buckets returned than values, and a filtered domain.
TEST_F(PluginExtensionTest, numericFacetChildReplaysTheColumn) {
  helper.indexAll({flatdoc("id", "n1", "v_i", 1, "vs_is", std::vector<int64_t>{1, 2, 2}),
                   flatdoc("id", "n2", "v_i", 2, "vs_is", std::vector<int64_t>{3}),
                   flatdoc("id", "n3", "v_i", 1, "vs_is", std::vector<int64_t>{1, 3}),
                   flatdoc("id", "n4", "cat_s", "x")}, UpdateMessage::COMMIT);
  helper.indexAll({flatdoc("id", "n5", "v_i", 3, "vs_is", std::vector<int64_t>{2, 1}),
                   flatdoc("id", "n6", "v_i", 1, "vs_is", std::vector<int64_t>{4})}, UpdateMessage::COMMIT);
  helper.deleteById("n3", UpdateMessage::COMMIT);
  for (std::string_view field : {"v_i", "vs_is"}) {
    for (std::string_view query : {R"({"all":true})", R"("-id:n6")"}) {
      std::string body = std::format(R"({{"query":{},"limit":0,"ops":{{"f":{{"field_facet":{{"field":"{}","limit":2,)"
                                     R"("ops":{{"n":{{"domain_count":{{}}}}}}}}}}}}}})",
                                     query, field);
      SearchOverridesGuard guard(forcedFacetFeedStrategy);
      forcedFacetFeedStrategy = FacetFeedStrategy::BUCKET_DOMAINS;
      auto domains = search(body);
      ASSERT_EQ(200, domains.result_int()) << domains.body();
      int64_t before = example::DomainCountOp::replays.load();
      forcedFacetFeedStrategy = FacetFeedStrategy::AUTO;
      auto replayed = search(body);
      ASSERT_EQ(200, replayed.result_int()) << replayed.body();
      EXPECT_EQ(before + 1, example::DomainCountOp::replays.load()) << body;
      auto facet = [](const std::string& text) { return text.substr(std::min(text.size(), text.find(R"("f":)"))); };
      EXPECT_EQ(facet(domains.body()), facet(replayed.body())) << body;
      EXPECT_NE(std::string::npos, replayed.body().find(R"("n":)")) << replayed.body();
    }
  }
}

TEST_F(PluginExtensionTest, hitDecoratorAddsColumnToEmittedHits) {
  for (std::string_view decorate : {R"("decorate":{"label":{"text":"hi"}})", R"("label":{"text":"hi"})"}) {
    SCOPED_TRACE(decorate);
    auto res = search(R"({"ops":{"q":{"top_docs":{"query":"id:d1","fields":["id"],)" + std::string(decorate) + "}}}}");
    ASSERT_EQ(200, res.result_int()) << res.body();
    EXPECT_NE(std::string::npos, res.body().find(R"({"id":"d1","label":"hi"})")) << res.body();
  }
  auto unknownParam = search(R"({"ops":{"q":{"top_docs":{"decorate":{"label":{"text":"hi","x":1}}}}}})");
  EXPECT_EQ(400, unknownParam.result_int()) << unknownParam.body();
  auto unknownName = search(R"({"ops":{"q":{"top_docs":{"decorate":{"nope":{}}}}}})");
  EXPECT_EQ(400, unknownName.result_int()) << unknownName.body();
  EXPECT_NE(std::string::npos, unknownName.body().find("unknown hit decorator 'nope'")) << unknownName.body();
  auto collision = search(R"({"ops":{"q":{"top_docs":{"decorate":{"label":{"text":"hi"}},
    "row_ops":{"label":{"top_docs":{"limit":0}}}}}}})");
  EXPECT_EQ(400, collision.result_int()) << collision.body();
  EXPECT_NE(std::string::npos, collision.body().find("row operation 'label' conflicts with a decorator"))
      << collision.body();
}

TEST_F(PluginExtensionTest, extraColumnRejectsDiscoveredFieldCollisions) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "d1", "cat_s", "x", "price_i", 17)},
                              UpdateMessage::COMMIT).success);
  for (auto format : {api::DocFormat::COLUMNS, api::DocFormat::ROWS}) {
    SCOPED_TRACE((int)format);
    for (std::string_view fields : {"", R"(,"fields":["*"])", R"(,"fields":["price*"])"}) {
      SCOPED_TRACE(fields);
      auto req = sampleDocs(R"({"ids":["d1"],"rank_names":["price_i"])" + std::string(fields) + "}", format);
      EXPECT_FALSE(req->ok());
      EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind());
      EXPECT_EQ("Extra column 'price_i' conflicts with a returned field; use an explicit field list"
                " to omit the physical field or select the extra by name", req->errorMsg());
      ASSERT_EQ(1u, req->responses.size());
      EXPECT_TRUE(req->responses[0]->proto.ops.empty());
    }
  }
}

TEST_F(PluginExtensionTest, extraColumnNamesMustBeUniqueAndNotReserved) {
  for (auto format : {api::DocFormat::COLUMNS, api::DocFormat::ROWS}) {
    SCOPED_TRACE((int)format);
    auto duplicate = sampleDocs(R"({"ids":["d1"],"fields":["id"],"rank_names":["_rank","_rank"]})", format);
    EXPECT_FALSE(duplicate->ok());
    EXPECT_EQ(ErrorKind::INTERNAL, duplicate->errorKind());
    EXPECT_EQ("Duplicate extra column '_rank'; extra column names must be unique", duplicate->errorMsg());
    for (std::string_view name : {"_score_", "_version_"}) {
      auto req = sampleDocs(R"({"ids":["d1"],"fields":["id"],"rank_names":[")" + std::string(name) + R"("]})", format);
      EXPECT_FALSE(req->ok());
      EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind());
      EXPECT_EQ("Extra column '" + std::string(name)
                + "' conflicts with a reserved output name; choose a different extra column name", req->errorMsg());
    }
  }
}

TEST_F(PluginExtensionTest, explicitSelectorKeepsExtraAndOtherFields) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "d1", "cat_s", "x", "price_i", 17)},
                              UpdateMessage::COMMIT).success);
  for (auto format : {api::DocFormat::COLUMNS, api::DocFormat::ROWS}) {
    SCOPED_TRACE((int)format);
    for (auto [fields, size] : {std::pair{R"(["price_i"])", 1u}, {R"(["price_i","cat_s"])", 2u},
                                {R"(["id"])", 2u}, {R"(["*","price_i"])", 3u}, {R"(["price_i","*"])", 3u}}) {
      SCOPED_TRACE(fields);
      auto req = sampleDocs(R"({"ids":["d1"],"rank_names":["price_i"],"fields":)" + std::string(fields) + "}", format);
      ASSERT_OK(req);
      ASSERT_NE(nullptr, req->docList("s"));
      EXPECT_EQ(format == api::DocFormat::COLUMNS, !req->docList("s")->columns.empty());
      EXPECT_EQ(format == api::DocFormat::ROWS, !req->docList("s")->docs.empty());
      auto docs = req->getDocs("s");
      ASSERT_EQ(1u, docs.size());
      EXPECT_EQ(size, docs[0].size());
      const auto* price = find(docs[0], "price_i");
      ASSERT_NE(nullptr, price);
      EXPECT_EQ(1, std::get<int64_t>(*price));  // the rank, rather than the physical value 17
      if (size == 3 || std::string_view(fields).contains("cat_s")) {
        const auto* category = find(docs[0], "cat_s");
        ASSERT_NE(nullptr, category);
        EXPECT_EQ("x", std::get<std::string>(*category));
      }
    }
  }
}

TEST_F(PluginExtensionTest, httpRoutes) {
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  int routes = state->routes.load();
  auto ping = httpRequest(server->getPort(), http::verb::get, "/_plugins/example/ping?echo=hi");
  EXPECT_EQ(200, ping.result_int()) << ping.body();
  EXPECT_EQ(R"({"pong":"hi"})", ping.body());
  EXPECT_EQ(routes + 1, state->routes.load());
  auto wrongMethod = post("/_plugins/example/ping", "");
  EXPECT_EQ(405, wrongMethod.result_int()) << wrongMethod.body();
  EXPECT_EQ("GET", std::string(wrongMethod[http::field::allow]));
  auto missing = httpRequest(server->getPort(), http::verb::get, "/_plugins/example/nope");
  EXPECT_EQ(404, missing.result_int()) << missing.body();

  auto sample = post("/collections/main/_sample", R"({"ids":["d2"],"fields":["id"]})");
  EXPECT_EQ(200, sample.result_int()) << sample.body();
  EXPECT_NE(std::string::npos, sample.body().find(R"({"id":"d2","_rank":1})")) << sample.body();
  auto badSample = post("/collections/main/_sample", R"({"idz":["d2"]})");
  EXPECT_EQ(400, badSample.result_int()) << badSample.body();
  EXPECT_NE(std::string::npos, badSample.body().find("unknown parameter 'idz'")) << badSample.body();
}

// A node state's update gate refuses an update to a collection it handed
// off, before admission, with its code, fields and HTTP 409.
TEST_F(PluginExtensionTest, updateGateRefusesHandedOffCollections) {
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  auto reset = scope_guard([state]() { state->takeBackAll(); });
  state->handOff("main", "node-2");
  auto refused = post("/collections/main/_update", R"({"docs":[{"id":"gated"}],"commit":{}})");
  EXPECT_EQ(409, refused.result_int()) << refused.body();
  EXPECT_NE(std::string::npos, refused.body().find(R"("code":"not_writer")")) << refused.body();
  EXPECT_NE(std::string::npos, refused.body().find(R"("fields":{"successor":"node-2"})")) << refused.body();
  state->takeBackAll();
  auto admitted = post("/collections/main/_update", R"({"docs":[{"id":"gated"}],"commit":{}})");
  EXPECT_EQ(200, admitted.result_int()) << admitted.body();
}

// A writer precondition is checked by the plugin that recognizes it before
// the update is admitted: a refused one applies nothing, commit included.
TEST_F(PluginExtensionTest, writerPreconditionGatesUpdates) {
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  auto reset = scope_guard([state]() { state->writerGeneration.store(1); });
  auto found = [&](std::string_view id) {
    auto res = search(std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":"id:{}","fields":["id"]}}}}}}}})", id));
    EXPECT_EQ(200, res.result_int()) << res.body();
    return res.body().find(std::format(R"("id":"{}")", id)) != std::string::npos;
  };
  auto held = post("/collections/main/_update",
                   R"({"docs":[{"id":"wp1"}],"commit":{},"writer_precondition":"example:1"})");
  EXPECT_EQ(200, held.result_int()) << held.body();
  EXPECT_TRUE(found("wp1"));

  // The node holds the collection at a later generation (it restarted): an
  // update and a commit sent for the earlier one are refused.
  state->writerGeneration.store(2);
  auto stale = post("/collections/main/_update",
                    R"({"docs":[{"id":"wp2"}],"commit":{},"writer_precondition":"example:1"})");
  EXPECT_EQ(409, stale.result_int()) << stale.body();
  EXPECT_NE(std::string::npos, stale.body().find(R"("code":"epoch_stale")")) << stale.body();
  EXPECT_NE(std::string::npos, stale.body().find(R"("fields":{"epoch":"2"})")) << stale.body();
  auto unchecked = post("/collections/main/_update", R"({"commit":{},"writer_precondition":"other:2"})");
  EXPECT_EQ(403, unchecked.result_int()) << unchecked.body();
  EXPECT_NE(std::string::npos, unchecked.body().find("writer_precondition_unchecked")) << unchecked.body();
  auto commit = post("/collections/main/_update", R"({"commit":{}})");
  EXPECT_EQ(200, commit.result_int()) << commit.body();
  EXPECT_FALSE(found("wp2"));
  auto current = post("/collections/main/_update",
                      R"({"docs":[{"id":"wp2"}],"commit":{},"writer_precondition":"example:2"})");
  EXPECT_EQ(200, current.result_int()) << current.body();
  EXPECT_TRUE(found("wp2"));

  // An NDJSON stream refused on its first batch creates no collection either.
  auto streamed = httpRequest(server->getPort(), http::verb::post, "/collections/wp_stream/_update",
                              "{\"_update_\":{\"writer_precondition\":\"example:1\"}}\n{\"id\":\"wp3\"}\n",
                              "application/x-ndjson");
  EXPECT_EQ(409, streamed.result_int()) << streamed.body();
  EXPECT_NE(std::string::npos, streamed.body().find(R"("code":"epoch_stale")")) << streamed.body();
  EXPECT_THROW(luxirNode->getCollection("wp_stream"), CollectionNotFoundError);

  // The group header's precondition covers the commit its _end_ makes.
  auto stream = [&](std::string body) {
    return httpRequest(server->getPort(), http::verb::post, "/collections/main/_update", std::move(body),
                       "application/x-ndjson");
  };
  auto staleCommit = stream("{\"_update_\":{\"writer_precondition\":\"example:1\"}}\n{\"_end_\":{\"commit\":{}}}\n");
  EXPECT_EQ(409, staleCommit.result_int()) << staleCommit.body();
  EXPECT_NE(std::string::npos, staleCommit.body().find(R"("code":"epoch_stale")")) << staleCommit.body();
  auto heldStream = stream(
      "{\"_update_\":{\"writer_precondition\":\"example:2\"}}\n{\"id\":\"wp3\"}\n{\"_end_\":{\"commit\":{}}}\n");
  EXPECT_EQ(200, heldStream.result_int()) << heldStream.body();
  EXPECT_TRUE(found("wp3"));
}

// A group that submits nothing still has its precondition checked, and under
// ?commit=true it is that group's collection the stream commits, conditioned.
TEST_F(PluginExtensionTest, writerPreconditionOfAnEmptyStreamGroup) {
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  auto reset = scope_guard([state]() { state->writerGeneration.store(1); });
  auto stream = [&](std::string_view target, std::string body) {
    return httpRequest(server->getPort(), http::verb::post, target, std::move(body), "application/x-ndjson");
  };
  auto pending = post("/collections/main/_update", R"({"docs":[{"id":"uncommitted"}]})");
  ASSERT_EQ(200, pending.result_int()) << pending.body();
  auto mainCommit = [&] { return luxirNode->getCollection("main")->getShard()->getSnapshots().snapshot()->id.token(); };
  std::string before = mainCommit();

  for (std::string_view target : {"/collections/main/_update?commit=true", "/collections/main/_update"}) {
    for (std::string end : {"", "{\"_end_\":{}}\n", "{\"_update_\":{}}\n"}) {
      auto stale = stream(target, "{\"_update_\":{\"writer_precondition\":\"example:2\"}}\n" + end);
      EXPECT_EQ(409, stale.result_int()) << target << " " << end << ": " << stale.body();
      EXPECT_NE(std::string::npos, stale.body().find(R"("code":"epoch_stale")")) << stale.body();
    }
  }
  EXPECT_EQ(before, mainCommit()) << "a refused stream committed";

  auto held = stream("/collections/main/_update?commit=true",
                     "{\"_update_\":{\"collection\":\"wp_other\",\"writer_precondition\":\"example:1\"}}\n");
  EXPECT_EQ(200, held.result_int()) << held.body();
  EXPECT_NE(std::string::npos, held.body().find("wp_other")) << held.body();
  EXPECT_EQ(before, mainCommit()) << "the default collection was committed instead of the group's";
}

// A writer replaced between the first check and the capture of the writer, or
// between a stream's batches and its EOF commit, refuses what was meant for
// its predecessor.
TEST_F(PluginExtensionTest, writerPreconditionIsCheckedAgainOnceTheWriterIsHeld) {
  auto* state = luxirNode->pluginState<example::NodeState>("example");
  auto reset = scope_guard([state]() {
    state->checksUntilMove.store(0);
    state->writerGeneration.store(1);
  });
  state->checksUntilMove.store(1);
  auto buffered = post("/collections/main/_update",
                       R"({"docs":[{"id":"late"}],"commit":{},"writer_precondition":"example:1"})");
  EXPECT_EQ(409, buffered.result_int()) << buffered.body();
  EXPECT_NE(std::string::npos, buffered.body().find(R"("code":"epoch_stale")")) << buffered.body();

  // The stream's one batch is checked twice (before and after its writer is
  // resolved); the writer moves before the EOF commit.
  state->writerGeneration.store(1);
  state->checksUntilMove.store(2);
  auto mainCommit = [&] { return luxirNode->getCollection("main")->getShard()->getSnapshots().snapshot()->id.token(); };
  std::string before = mainCommit();
  auto streamed = httpRequest(server->getPort(), http::verb::post, "/collections/main/_update?commit=true",
                              "{\"_update_\":{\"writer_precondition\":\"example:1\"}}\n{\"id\":\"streamed\"}\n",
                              "application/x-ndjson");
  EXPECT_NE(std::string::npos, streamed.body().find(R"("code":"epoch_stale")")) << streamed.body();
  EXPECT_EQ(before, mainCommit()) << "the EOF commit ran for a writer the stream did not mean";
}

// The example's write route submits through the in-process update path,
// which refuses it over the node's admission limit.
TEST_F(PluginExtensionTest, writeRouteSubmitsThroughUpdatePath) {
  auto written = post("/collections/main/_example_index", R"({"docs":[{"id":"w1","cat_s":"w"}],"commit":{}})");
  EXPECT_EQ(200, written.result_int()) << written.body();
  EXPECT_NE(std::string::npos, written.body().find(R"("status":"ok")")) << written.body();
  EXPECT_EQ("1", found(R"({"match":{"cat_s":"w"}})"));

  auto rejected = post("/collections/main/_example_index", R"({"docs":[{"id":"w2","_version_":1}]})");
  EXPECT_EQ(200, rejected.result_int()) << rejected.body();
  EXPECT_NE(std::string::npos, rejected.body().find(R"("status":"error")")) << rejected.body();
  EXPECT_NE(std::string::npos, rejected.body().find(R"("total_errors":1)")) << rejected.body();

  auto& admission = luxirNode->getUpdateAdmission();
  admission.setLimits(1, 0);
  auto restore = scope_guard([&]() {
    admission.setLimits(luxirNode->getConfig().ingest.max_inflight_updates,
                        luxirNode->getConfig().ingest.max_inflight_update_bytes);
  });
  auto held = admission.tryAdmit(1);
  auto refused = post("/collections/main/_example_index", R"({"docs":[{"id":"w3"}]})");
  EXPECT_EQ(429, refused.result_int()) << refused.body();
  EXPECT_NE(std::string::npos, refused.body().find("too_many_updates")) << refused.body();
}

TEST_F(PluginExtensionTest, httpRoutesOffTheArenaAnswerWhileItsWorkersAreHeld) {
  HeldThreads held(luxirNode->getWorkers(), [&](auto task) { luxirNode->getTaskArena().enqueue(std::move(task)); });
  ASSERT_TRUE(held.all());
  auto onArena = std::async(std::launch::async, [port = server->getPort()] {
    // Bounded, so an early return (which releases the workers after this
    // future is destroyed) cannot hang the test.
    return httpRequest(port, http::verb::get, "/_plugins/example/ping", {}, "application/json",
                       std::chrono::seconds(20));
  });
  EXPECT_EQ(std::future_status::timeout, onArena.wait_for(std::chrono::milliseconds(300)));
  for (std::string_view path : {"/_plugins/example/io_ping", "/_plugins/example/control_ping"}) {
    auto res = get(path);
    EXPECT_EQ(200, res.result_int()) << path << ": " << res.body();
    EXPECT_EQ(R"({"pong":""})", res.body()) << path;
  }
  held.release();
  ASSERT_EQ(std::future_status::ready, onArena.wait_for(std::chrono::seconds(10)));
  EXPECT_EQ(200, onArena.get().result_int());
}

// Plugin control routes and the engine's own control work have separate
// threads: either answers while every thread of the other is held.
TEST_F(PluginExtensionTest, pluginControlRoutesDoNotShareTheEngineControlThreads) {
  {
    auto& control = luxirNode->getControlExecutor();
    HeldThreads held((int)control.stats().threads, [&](auto task) { control.enqueue(std::move(task)); });
    ASSERT_TRUE(held.all());
    auto res = get("/_plugins/example/control_ping");
    EXPECT_EQ(200, res.result_int()) << res.body();
  }
  auto& pluginControl = luxirNode->getPluginControlExecutor();
  HeldThreads held((int)pluginControl.stats().threads, [&](auto task) { pluginControl.enqueue(std::move(task)); });
  ASSERT_TRUE(held.all());
  auto created = httpRequest(server->getPort(), http::verb::post, "/collections/_create", R"({"name":"plugin_ctl"})",
                             "application/json", std::chrono::seconds(5));
  EXPECT_EQ(200, created.result_int()) << created.body();
  auto deleted = httpRequest(server->getPort(), http::verb::post, "/collections/_delete", R"({"name":"plugin_ctl"})",
                             "application/json", std::chrono::seconds(5));
  EXPECT_EQ(200, deleted.result_int()) << deleted.body();
}

// Whatever a handler throws, on any executor, the request gets an answer.
TEST_F(PluginExtensionTest, httpRouteHandlerThrowingANonStdExceptionAnswers500) {
  for (std::string_view path : {"/_plugins/example/ping", "/_plugins/example/control_ping", "/_plugins/example/io_ping"}) {
    auto res = get(std::string(path) + "?throw=1");
    EXPECT_EQ(500, res.result_int()) << path << ": " << res.body();
    EXPECT_NE(std::string::npos, res.body().find("unknown exception")) << path << ": " << res.body();
  }
}

TEST(PluginQueryTest, makersReachTheirOwnNodeState) {
  LuxirNode first, second;
  auto* a = first.pluginState<example::NodeState>("example");
  auto* b = second.pluginState<example::NodeState>("example");
  ASSERT_NE(nullptr, a);
  ASSERT_NE(nullptr, b);
  EXPECT_NE(a, b);
  EXPECT_EQ(nullptr, first.pluginState<example::NodeState>("missing"));
  struct OtherState : PluginNodeState {};
  EXPECT_EQ(nullptr, first.pluginState<OtherState>("example"));
  auto run = [&](LuxirNode& node) {
    CollectionHelper docs(node);
    ASSERT_TRUE(docs.index(flatdoc("id", "d1"), UpdateMessage::COMMIT).success);
    auto req = localReq(node.getSearchEngine());
    ASSERT_TRUE(api::read_json(req->rawRequest(), R"x({"ops":{
      "q":{"top_docs":{"query":"doc_ids([d1], within=doc_ids([d1]))","fields":["id"]}},
      "s":{"sample_docs":{"ids":["d1"],"fields":["id"]}}
    }})x", req->mr));
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(1u, req->getDocs("q").size());
    EXPECT_EQ(1u, req->getDocs("s").size());
  };
  run(first);
  EXPECT_EQ(2, a->queries.load());
  EXPECT_EQ(1, a->ops.load());
  EXPECT_EQ(0, b->queries.load());
  EXPECT_EQ(0, b->ops.load());
  run(second);
  EXPECT_EQ(2, a->queries.load());
  EXPECT_EQ(1, a->ops.load());
  EXPECT_EQ(2, b->queries.load());
  EXPECT_EQ(1, b->ops.load());
}

TEST(PluginQueryTest, offlineQueryContextHasNoNode) {
  auto schema = Schema::createDefaultSchema();
  MemPool pool;
  google::protobuf::Arena arena;
  ParseContext parse(pool, *schema, arena, CoerceContext{}, "offline");
  ProtobufQueryParser parser(parse);
  PluginQueryContext context(parse, "doc_ids", ParamReader("doc_ids", ParamReader::Entries{}),
                             [&](const api::Query& query) { return parser.parse(query); });
  EXPECT_EQ(nullptr, context.node());
  api::Query query;
  ASSERT_TRUE(api::read_json(query, R"({"doc_ids":{"values":["d1"]}})", pool));
  EXPECT_NE(nullptr, parser.parse(query));
}

TEST(PluginQueryTest, nodeStateLifecycle) {
  for (auto mode : {LuxirNode::Mode::SERVE, LuxirNode::Mode::PULL}) {
    std::shared_ptr<std::atomic<bool>> stopped;
    {
      LuxirNode node(LuxirConfig{}, mode);
      auto* state = node.pluginState<example::NodeState>("example");
      ASSERT_NE(nullptr, state);
      EXPECT_EQ(mode, state->mode);
      stopped = state->stopped;
      EXPECT_FALSE(stopped->load());
    }
    EXPECT_TRUE(stopped->load());
  }
}

TEST(PluginQueryTest, nodeConstructorRethrowsStateCreationFailure) {
  {
    exampleThrowOnNodeStateCreation(true);
    auto reset = scope_guard([]() { exampleThrowOnNodeStateCreation(false); });
    try {
      LuxirNode node;
      FAIL();
    } catch (const std::runtime_error& e) {
      EXPECT_STREQ("example node state creation failed", e.what());
    }
  }
  LuxirNode node;
  EXPECT_NE(nullptr, node.pluginState<example::NodeState>("example"));
}

TEST_F(PluginExtensionTest, decoratorInspectsFuzzyRankingTerms) {
  auto res = search(R"({"ops":{"q":{"top_docs":{"query":{"fuzzy":{"field":"id","term":"d1","max_edits":1,"prefix_length":1}},"sort":"score desc","fields":["id"],"decorate":{"ranking_terms":{}}}}}})");
  ASSERT_EQ(200, res.result_int()) << res.body();
  EXPECT_NE(std::string::npos, res.body().find(R"("ranking_terms":"id:d1,id:d2,id:d3,id:d4")")) << res.body();
}

TEST_F(PluginExtensionTest, decoratorInspectsBrowseNestedAndFusionSources) {
  const std::pair<std::string_view, std::string_view> cases[] = {
      {R"({"ops":{"q":{"top_docs":{"fields":["id"],"decorate":{"ranking_terms":{}}}}}})", ""},
      {R"({"ops":{"q":{"top_docs":{"query":{"boolean":{"required":["id:d1"],"optional":["cat_s:x","id:d1"],"filter":["cat_s:x"],"prohibited":["id:d2"]}},"fields":["id"],"decorate":{"ranking_terms":{}}}}}})", "id:d1,cat_s:x,id:d1"},
      {R"({"ops":{"cats":{"field_facet":{"field":"cat_s","ops":{"q":{"top_docs":{"query":"id:d1","fields":["id"],"decorate":{"ranking_terms":{}}}}}}}}})", "id:d1"},
      {R"({"ops":{"f":{"fusion":{"rrf":{},"sources":{"a":{"query":"id:d1"},"b":{"query":"id:d2"}},"filter":["*:*"],"fields":["id"],"decorate":{"ranking_terms":{}}}}}})", "id:d1,id:d2"}};
  for (const auto& [request, terms] : cases) {
    auto res = search(std::string(request));
    ASSERT_EQ(200, res.result_int()) << res.body();
    EXPECT_NE(std::string::npos, res.body().find("\"ranking_terms\":\"" + std::string(terms) + "\"")) << res.body();
  }
}

TEST_F(PluginExtensionTest, decoratorBindsWithAContextForAResidentSource) {
  CollectionHelper resident("decorator_resident");
  resident.clear();  // the collection outlives the test, as under --gtest_repeat
  auto writer = resident.getIndexWriter();
  writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(
      FilterCacheConfig{.minSegmentDocs = 0});
  ASSERT_TRUE(resident.indexAll({
      flatdoc("id", "a", "cat_s", "x", "rank_i", 3),
      flatdoc("id", "b", "cat_s", "y", "rank_i", 1),
      flatdoc("id", "c", "cat_s", "y", "rank_i", 2)}, UpdateMessage::COMMIT).success);
  TermQuery query("cat_s", "x");
  publishWholeMembershipForTests(*writer->snapshots.readers.getReader(), query);

  for (bool valid : {true, false}) {
    auto req = localReq(resident.getSearchEngine());
    auto json = std::string(R"({"ops":{"q":{"top_docs":{
      "query":"cat_s:x","sort":"rank_i asc","fields":["id"],"decorate":{"ranking_terms":{)")
        + (valid ? "" : R"("unused":1)") + "}}}}}}";
    ASSERT_TRUE(api::read_json(req->rawRequest(), api::build::arenaStr(req->mr, json), req->mr));
    req->collection("decorator_resident");
    SkipStatsScope stats;
    req->execute(false);
    EXPECT_EQ(valid ? 1 : 0, SkipStats::cacheFirstQueryContextsOmitted);
    EXPECT_EQ(valid ? 1 : 0, SkipStats::queryContextsCreated);
    if (!valid) {
      EXPECT_FALSE(req->ok());
      EXPECT_TRUE(req->errorMsg().contains("unused")) << req->errorMsg();
      continue;
    }
    ASSERT_OK(req);
    auto docs = req->getDocs("q");
    ASSERT_EQ(1u, docs.size());
    EXPECT_CONTAINS_DOC(docs, flatdoc("id", "a", "ranking_terms", "cat_s:x"));
  }
}
