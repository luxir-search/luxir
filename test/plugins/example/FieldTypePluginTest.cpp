// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Plugin field types (FieldDef.plugin_type) through the registry, with the
// example plugin's example_pair and example_length types.

#include <gtest/gtest.h>

#include "luxir/index/IndexWriter.h"
#include "luxir/plugin/Registries.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"
#include "test/TextValueEndsTest.h"

using namespace luxir;
using namespace luxir::test;

void exampleSetPairVersion(uint32_t version);
void exampleSetPairReadsOlder(bool reads);

namespace {

constexpr std::string_view PAIR = R"({"fields":{"p":{"type":"example_pair","params":{"scale":10}}}})";

class FieldTypePluginTest : public LuxirTest {
protected:
  void SetUp() override { initPlugins(addConfiguredPlugins); }

  static api::SchemaDef parse(std::string_view json, std::pmr::memory_resource& arena) {
    api::SchemaDef def;
    EXPECT_TRUE(api::read_json(def, json, arena)) << json;
    return def;
  }

  static void setSchema(CollectionHelper& helper, std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    helper.collection().updateSchema(parse(json, arena), api::SchemaRequest_::Mode::SET);
  }

  static std::string schemaError(CollectionHelper& helper, std::string_view json) {
    try {
      setSchema(helper, json);
    } catch (const SchemaError& e) {
      return e.what();
    }
    return "(accepted)";
  }

  static IndexResult add(CollectionHelper& helper, std::initializer_list<std::string_view> docs) {
    CollectionHelper::UpdateBuilder input;
    for (auto json : docs) {
      input.addRaw([&](auto& doc, auto& arena) { EXPECT_TRUE(api::read_json(doc, json, arena)) << json; });
    }
    input.commit();
    return helper.submit(input);
  }

  static LocalReqHandle search(CollectionHelper& helper, std::string_view topDocs) {
    auto req = localReq(helper.getSearchEngine());
    auto body = std::format(R"({{"ops":{{"q":{{"top_docs":{}}}}}}})", topDocs);
    EXPECT_TRUE(api::read_json(req->rawRequest(), body, req->mr)) << body;
    req->collection(helper.collection().getId().name);
    req->execute(1);
    return req;
  }

  static std::vector<std::string> ids(const LocalReq& req) {
    std::vector<std::string> out;
    for (const auto& doc : req.getAllDocs()) out.push_back(std::get<std::string>(*find(doc, "id")));
    return out;
  }
};

}  // namespace

TEST_F(FieldTypePluginTest, valueEndsRecoverFromFilterExceptions) {
  for (bool multi : {false, true}) {
    SCOPED_TRACE(multi);
    CollectionHelper helper(*LuxirTest::luxirNode, multi ? "ends_multi" : "ends_single");
    std::pmr::monotonic_buffer_resource arena;
    auto schema = Schema::fromProto(parse(std::format(R"({{"fields":{{"title":{{"type":"text","multi":{},
      "analyzer":{{"tokenizer":"whitespace","filters":["example_reject_bad"]}}}}}}}})", multi), arena));
    enableValueEnds(*schema, "title");
    helper.collection().setSchema(schema);
    auto result = add(helper, {R"({"id":"first","title":"one two"})",
        multi ? R"({"id":"failed","title":["ok","bad"]})" : R"({"id":"failed","title":"ok bad"})",
        multi ? R"({"id":"last","title":["one two three","four"]})" : R"({"id":"last","title":"one two three"})"});
    ASSERT_EQ(1, result.total_errors);
    ASSERT_EQ(1u, result.errors.size());
    EXPECT_TRUE(result.errors.front().error_message.starts_with("internal error"));
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    EXPECT_EQ(2, reader->liveDocs());
    auto& segment = reader->segments().front();
    ASSERT_NE(nullptr, segment.liveDocs());
    EXPECT_FALSE(segment.liveDocs()->bitset().get(1));
    auto& postings = segment.postingsReader();
    auto* title = postings.fieldInfo("title");
    ASSERT_TRUE(title && title->valueEnds());
    const std::vector<std::vector<int64_t>> expected = multi
        ? std::vector<std::vector<int64_t>>{{2}, {1}, {3, 104}}
        : std::vector<std::vector<int64_t>>{{2}, {0}, {3}};
    ASSERT_EQ(expected, readValueEnds(postings, *title));
    NormsReader norms(postings, *title);
    EXPECT_EQ(2, norms.value(0));
    EXPECT_EQ(1, norms.value(1));
    EXPECT_EQ(multi ? 4 : 3, norms.value(2));
  }
}

TEST_F(FieldTypePluginTest, valueEndsExcludePluginTokenOutputs) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ends_plugin_output");
  std::pmr::monotonic_buffer_resource arena;
  auto schema = Schema::fromProto(parse(PAIR, arena));
  enableValueEnds(*schema, "p__words");
  helper.collection().setSchema(schema);
  ASSERT_TRUE(add(helper, {R"({"id":"1","p":{"a":1,"b":2,"key":"red-fox"}})"}).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  auto* field = reader->segments().front().postingsReader().fieldInfo("p__words");
  ASSERT_TRUE(field && field->terms());
  EXPECT_FALSE(field->valueEnds());
}

TEST_F(FieldTypePluginTest, registration) {
  EXPECT_TRUE(FieldTypeRegistry::global().frozen());
  EXPECT_TRUE(FieldTypeRegistry::global().contains("example_pair"));
  // Built-in names come from the enum, whatever it holds.
  for (auto name : {"string", "sparse_vector", "flattened", "local_date", "date_range"}) {
    EXPECT_TRUE(builtinFieldTypeName(name)) << name;
  }
  EXPECT_FALSE(builtinFieldTypeName("example_pair"));

  FieldTypeRegistry local;
  auto maker = [](const FieldTypeContext&) -> std::unique_ptr<const PluginFieldType> { return nullptr; };
  EXPECT_THROW(local.add("sparse_vector", maker), std::invalid_argument);
  EXPECT_THROW(local.add("Bad-Name", maker), std::invalid_argument);
  local.add("mine", maker);
  EXPECT_THROW(local.add("mine", maker), std::invalid_argument);
  class IntegerOutput final : public PluginFieldType {
  public:
    IntegerOutput() { outputs.push_back({"cgram_", R"({"type":"int"})"}); }
    void index(const api::Val& value, OutputSink& sink) const override { sink.add(0, value); }
  };
  local.add("integer_output", [](const FieldTypeContext&) { return std::make_unique<IntegerOutput>(); });
  try {
    local.make(api::AnalyzerComponent{.name = "integer_output", .params = {}});
    FAIL() << "declared a reserved output label";
  } catch (const std::invalid_argument& e) {
    EXPECT_TRUE(std::string_view(e.what()).contains("reserved for generated fields")) << e.what();
  }
  local.freeze();
  EXPECT_THROW(local.add("later", maker), std::logic_error);
}

// A built-in name stays built in over JSON; any other [a-z0-9_]+ name is a
// plugin type, with params beside it or in plugin_type.
TEST_F(FieldTypePluginTest, jsonTypeNames) {
  std::pmr::monotonic_buffer_resource arena;
  api::FieldDef def;
  ASSERT_TRUE(api::read_json(def, R"({"type": "sparse_vector"})", arena));
  EXPECT_EQ(api::FieldDef::FieldClass::SPARSE_VECTOR, def.type);
  EXPECT_FALSE(def.plugin_type);
  ASSERT_TRUE(api::read_json(def = {}, R"("sparse_vector")", arena));
  EXPECT_FALSE(def.plugin_type);

  ASSERT_TRUE(api::read_json(def = {}, R"({"params": {"scale": 2}, "type": "example_pair"})", arena));
  EXPECT_FALSE(def.type);
  ASSERT_TRUE(def.plugin_type);
  EXPECT_EQ("example_pair", def.plugin_type->name);
  EXPECT_EQ(1u, def.plugin_type->params.size());
  ASSERT_TRUE(api::read_json(def = {}, R"("example_pair")", arena));
  EXPECT_EQ("example_pair", def.plugin_type->name);
  ASSERT_TRUE(api::read_json(def = {}, R"({"type": "string", "plugin_type": {"name": "example_length"}})", arena));
  EXPECT_EQ(api::FieldDef::FieldClass::STRING, def.type);

  EXPECT_FALSE(api::read_json(def = {}, R"({"type": "Not-A-Type"})", arena));
  EXPECT_FALSE(api::read_json(def = {}, R"({"type": "string", "params": {}})", arena));
  EXPECT_FALSE(api::read_json(def = {}, R"({"type": "example_pair", "plugin_type": {"name": "x"}})", arena));
}

TEST_F(FieldTypePluginTest, invalidDefinitionsFailTheSchemaRequest) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_bad");
  auto expectError = [&](std::string_view json, std::string_view message) {
    auto error = schemaError(helper, json);
    EXPECT_NE(std::string::npos, error.find(message)) << json << ": " << error;
  };
  expectError(R"({"fields":{"p":{"type":"nope"}}})",
              "unknown field type 'nope'; registered plugin field types: example_length, example_pair");
  expectError(R"({"fields":{"p":{"type":"example_pair","params":{"scale":0}}}})", "must be at least 1");
  expectError(R"({"fields":{"p":{"type":"example_pair","params":{"x":1}}}})", "unknown parameter 'x'");
  expectError(R"({"fields":{"p":{"type":"example_pair","index":"none"}}})", "takes only parent, multi");
  expectError(R"({"fields":{"p":{"type":"example_pair","variants":{"v":"string"}}}})", "takes only parent, multi");
  expectError(R"({"fields":{"p":{"type":"example_pair","defaults":{"search":"packed"}}}})",
              "defaults.search names private output 'packed'");
  expectError(R"({"fields":{"s":{"type":"string","plugin_type":{"name":"example_length"},
      "variants":{"len":"int"}}}})", "output 'len': collides with variant 'len'");
  EXPECT_EQ(nullptr, helper.collection().getSchema()->pluginField("p"));
}

// Values split into outputs: a bare name searches, filters and sorts through
// the type's bindings, a public output is reachable by name and pattern, an
// explicit one by name only, a private one not at all, and the field itself
// retrieves what the type projects.
TEST_F(FieldTypePluginTest, indexSearchAndRetrieve) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_pair");
  setSchema(helper, PAIR);
  auto result = add(helper, {R"({"id":"1","p":{"a":3,"b":4,"key":"red-fox"}})",
                             R"({"id":"2","p":{"a":1,"b":2,"key":"blue-fox"}})",
                             R"({"id":"3"})"});
  ASSERT_TRUE(result.success) << result.error_message;
  ASSERT_EQ(0, result.total_errors);

  auto matched = search(helper, R"({"query":{"match":{"p":"fox"}},"sort":[{"expr":"p"}],"fields":["id"]})");
  ASSERT_TRUE(matched->ok()) << matched->errorMsg();
  EXPECT_EQ((std::vector<std::string>{"2", "1"}), ids(*matched));
  auto red = search(helper, R"({"query":{"match":{"p":"red"}},"fields":["id"]})");
  EXPECT_EQ((std::vector<std::string>{"1"}), ids(*red));
  auto ranged = search(helper, R"({"query":{"range":{"field":"p","gte":20}},"fields":["id"]})");
  EXPECT_EQ((std::vector<std::string>{"1"}), ids(*ranged));
  auto exists = search(helper, R"({"query":{"exists":{"field":"p"}},"fields":["id"],"sort":[{"expr":"id"}]})");
  EXPECT_EQ((std::vector<std::string>{"1", "2"}), ids(*exists));
  auto byKey = search(helper, R"({"query":{"match":{"p__key":"blue-fox"}},"fields":["id"]})");
  EXPECT_EQ((std::vector<std::string>{"2"}), ids(*byKey));
  for (auto [names, found] : {std::pair{R"("*","*__*")", 0u}, {R"("p__key")", 1u}}) {
    auto typed = search(helper, std::format(
        R"({{"query":{{"simple_query":{{"q":"p__key:blue-fox","fields":["id"],"qualifiers":[{}]}}}},"fields":["id"]}})", names));
    EXPECT_EQ(found, ids(*typed).size()) << names;
  }

  auto got = search(helper, R"({"query":{"match":{"id":"1"}},"fields":["p","p__a","p__key"]})");
  ASSERT_TRUE(got->ok()) << got->errorMsg();
  auto docs = got->getAllDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_EQ((std::vector<int64_t>{3, 4}), std::get<std::vector<int64_t>>(*find(docs[0], "p")));
  EXPECT_EQ(30, std::get<int64_t>(*find(docs[0], "p__a")));
  EXPECT_EQ("red-fox", std::get<std::string>(*find(docs[0], "p__key")));

  // Patterns list the public output only.
  auto pattern = search(helper, R"({"query":{"match":{"id":"1"}},"fields":["p__*"]})");
  ASSERT_TRUE(pattern->ok()) << pattern->errorMsg();
  auto patterned = pattern->getAllDocs();
  ASSERT_EQ(1u, patterned.size());
  EXPECT_NE(nullptr, find(patterned[0], "p__a"));
  EXPECT_EQ(nullptr, find(patterned[0], "p__key"));

  for (auto request : {R"({"query":{"match":{"p__words":"fox"}}})", R"({"fields":["p__packed"]})",
                       R"({"sort":[{"expr":"p__packed"}]})"}) {
    auto hidden = search(helper, request);
    EXPECT_FALSE(hidden->ok()) << request;
    EXPECT_NE(std::string::npos, hidden->errorMsg().find("Unknown variant label")) << hidden->errorMsg();
  }
}

// Retrieval over one segment where documents without the field sit between the
// ones with it: the column iterator is then already past some requested docs.
TEST_F(FieldTypePluginTest, retrieveAroundMissingValues) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_gaps");
  setSchema(helper, PAIR);
  auto result = add(helper, {R"({"id":"1"})", R"({"id":"2"})", R"({"id":"3","p":{"a":3,"b":4,"key":"red-fox"}})",
                             R"({"id":"4"})", R"({"id":"5","p":{"a":1,"b":2,"key":"blue-fox"}})"});
  ASSERT_TRUE(result.success) << result.error_message;

  auto got = search(helper, R"({"query":"*:*","sort":[{"expr":"id"}],"fields":["id","p"]})");
  ASSERT_TRUE(got->ok()) << got->errorMsg();
  auto docs = got->getAllDocs();
  ASSERT_EQ(5u, docs.size());
  for (size_t i : {0, 1, 3}) EXPECT_EQ(nullptr, find(docs[i], "p")) << i;
  EXPECT_EQ((std::vector<int64_t>{3, 4}), std::get<std::vector<int64_t>>(*find(docs[2], "p")));
  EXPECT_EQ((std::vector<int64_t>{1, 2}), std::get<std::vector<int64_t>>(*find(docs[4], "p")));
}

// A value the type cannot read rejects the document (or, with
// ignore_malformed, only its outputs); a fault of the type rejects it even then.
TEST_F(FieldTypePluginTest, malformedValues) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_malformed");
  setSchema(helper, R"({"fields":{"p":{"type":"example_pair"},
      "q":{"type":"example_pair","ignore_malformed":true}}})");
  auto result = add(helper, {R"({"id":"1","p":"text"})", R"({"id":"2","q":"text"})",
                             R"({"id":"3","q":{"a":666,"b":1}})"});
  ASSERT_EQ(2, result.total_errors);
  EXPECT_EQ("invalid_value", result.errors[0].code);
  EXPECT_NE(std::string::npos, result.errors[0].error_message.find("expected an object")) << result.errors[0].error_message;
  EXPECT_EQ("field_type_error", result.errors[1].code);
  auto all = search(helper, R"({"fields":["id"]})");
  EXPECT_EQ((std::vector<std::string>{"2"}), ids(*all));
}

// A built-in field with a plugin type keeps its own value and gains the
// type's outputs; defaults.sort can name one.
TEST_F(FieldTypePluginTest, builtinFieldWithPluginTypeAndDefaultSort) {
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_length");
  setSchema(helper, R"({"fields":{"name":{"type":"string","plugin_type":{"name":"example_length"},
      "defaults":{"sort":"len"}}}})");
  auto result = add(helper, {R"({"id":"1","name":"zz"})", R"({"id":"2","name":"aaa"})",
                             R"({"id":"3","name":"b"})"});
  ASSERT_EQ(0, result.total_errors);
  auto sorted = search(helper, R"({"sort":[{"expr":"name"}],"fields":["id","name","name__len"]})");
  ASSERT_TRUE(sorted->ok()) << sorted->errorMsg();
  EXPECT_EQ((std::vector<std::string>{"3", "1", "2"}), ids(*sorted));
  EXPECT_EQ("b", std::get<std::string>(*find(sorted->getAllDocs()[0], "name")));
  EXPECT_EQ(1, std::get<int64_t>(*find(sorted->getAllDocs()[0], "name__len")));
  auto matched = search(helper, R"({"query":{"match":{"name":"zz"}},"fields":["id"]})");
  EXPECT_EQ((std::vector<std::string>{"1"}), ids(*matched));
}

// A stored definition whose type is missing loads with a warning, and the
// field fails the documents that give it a value.
TEST_F(FieldTypePluginTest, missingTypeWarnsOnLoad) {
  std::pmr::monotonic_buffer_resource arena;
  auto def = parse(R"({"fields":{"p":{"type":"nope"},"title":{"type":"string"}}})", arena);
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(def, bytes));
  api::SchemaInfo info;
  info.source_def = bytes;
  ExpectLog warning("Field 'p' is unavailable until its plugin field type is");
  auto loaded = Schema::fromStored(info, SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 7, 1}}));
  EXPECT_EQ(1u, warning.suppressed());
  ASSERT_NE(nullptr, loaded->pluginField("p"));
  EXPECT_EQ(nullptr, loaded->pluginField("p")->registered);

  CollectionHelper helper(*LuxirTest::luxirNode, "ft_missing");
  helper.collection().setSchema(loaded);
  // An update that leaves the field alone keeps it as it is.
  setSchema(helper, R"({"fields":{"other":{"type":"string"}}})");
  auto result = add(helper, {R"({"id":"1","p":{"a":1,"b":2}})", R"({"id":"2","title":"t"})"});
  ASSERT_EQ(1, result.total_errors);
  EXPECT_EQ("unavailable_field_type", result.errors[0].code);
}

// The word pairs of a text field are not data of the plugin type beside it.
TEST_F(FieldTypePluginTest, commonGramsDoNotGuardChanges) {
  auto text = [](int scale) {
    return std::format(R"({{"fields":{{"p":{{"type":"text","common_grams":100,"ignore_malformed":true,
        "plugin_type":{{"name":"example_pair","params":{{"scale":{}}}}}}}}}}})", scale);
  };
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_grams");
  setSchema(helper, text(1));
  ASSERT_EQ(0, add(helper, {R"({"id":"1","p":"red fox"})"}).total_errors);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_TRUE(reader->hasPhysicalField("p__cgram_"));
  EXPECT_FALSE(reader->hasPhysicalField("p__a"));
  setSchema(helper, text(2));
}

// The definitions a field's data was written with persist with the schema.
// A reopen keeps a field whose type reads them all, and leaves one whose type
// refuses any unavailable; a schema change refuses while segments hold data
// the new definition does not read.
TEST_F(FieldTypePluginTest, identitiesSurviveReloadAndGuardChanges) {
  auto restore = scope_guard([] {
    exampleSetPairVersion(1);
    exampleSetPairReadsOlder(true);
  });
  CollectionHelper helper(*LuxirTest::luxirNode, "ft_reload");
  setSchema(helper, PAIR);
  ASSERT_EQ(0, add(helper, {R"({"id":"1","p":{"a":1,"b":2}})"}).total_errors);
  auto reload = [&](const Schema& schema) {
    std::pmr::monotonic_buffer_resource arena;
    return Schema::fromStored(schema.storedInfo(arena), SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 7, 1}}));
  };
  auto v1 = reload(*helper.collection().getSchema());
  ASSERT_NE(nullptr, v1->pluginField("p")->registered);
  EXPECT_EQ(1u, v1->pluginIdentities.at("p").size());

  // Version 2 reads version 1: the field stays, and remembers both.
  exampleSetPairVersion(2);
  auto v2 = reload(*v1);
  ASSERT_NE(nullptr, v2->pluginField("p")->registered);
  EXPECT_EQ(2u, v2->pluginIdentities.at("p").size());
  EXPECT_EQ(2u, v2->pluginIdentities.at("p")[0].version);
  setSchema(helper, PAIR);  // as a restart on the new binary would
  EXPECT_EQ(2u, helper.collection().getSchema()->pluginIdentities.at("p").size());
  EXPECT_EQ(v1->introduction("p__a"), helper.collection().getSchema()->introduction("p__a"));

  // Version 3 does not read the earlier ones.
  exampleSetPairVersion(3);
  exampleSetPairReadsOlder(false);
  {
    ExpectLog warning("does not read data written by");
    auto v3 = reload(*v2);
    EXPECT_EQ(1u, warning.suppressed());
    EXPECT_EQ(nullptr, v3->pluginField("p")->registered);
    EXPECT_EQ(2u, v3->pluginIdentities.at("p").size());
    EXPECT_TRUE(v3->pluginField("p")->outputs.empty());
  }
  EXPECT_NE(std::string::npos, schemaError(helper, PAIR).find("Cannot change field type definition of field 'p'"));
  // A new scale is a new definition too.
  exampleSetPairVersion(2);
  EXPECT_NE(std::string::npos, schemaError(helper, R"({"fields":{"p":{"type":"example_pair","params":{"scale":2}}}})")
      .find("does not read the data existing segments hold"));
}
