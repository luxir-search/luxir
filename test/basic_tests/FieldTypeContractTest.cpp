// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/reader/SegmentCore.h"
#include <gtest/gtest.h>

#include "luxir/query/QueryBuilder.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/search/SortField.h"
#include "luxir/value/ValueExprParser.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/FieldCursor.h"
#include "luxir/search/IndexReader.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

void setValueType(CollectionHelper& helper, api::FieldDef::FieldClass type) {
  SchemaBuilder schema;
  schema.field("value").type = type;
  schema.set(helper.collection());
}

void expectMergeQueueDrained(IndexWriter& writer) {
  // Force completion and first-commit publication can each queue a policy check.
  writer.testDrain();
  EXPECT_FALSE(writer.testMergeRunning());
}

IndexResult forceMerge(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder request;
  request.commit(true, 1);
  return helper.submit(request);
}

} // namespace

class FieldTypeContractTest : public LuxirTest {};

TEST_F(FieldTypeContractTest, operationCapabilities) {
  using F = FieldType;
  const uint32_t terms = F::MATCH | F::ANY_OF | F::PREFIX | F::PATTERN | F::FUZZY | F::FREE_TEXT
      | F::TERM_FILTER | F::RANGE | F::SORT | F::FIELD_FACET | F::COLLAPSE | F::VALUE_EXPR;
  const uint32_t text = F::MATCH | F::ANY_OF | F::PREFIX | F::PATTERN | F::FUZZY | F::FREE_TEXT | F::RANGE | F::FIELD_FACET;
  const uint32_t numeric = F::MATCH | F::ANY_OF | F::RANGE | F::SORT | F::FIELD_FACET | F::RANGE_FACET | F::VALUE_EXPR;
  struct Case { std::shared_ptr<FieldType> type; uint32_t expected; std::string_view literal = "7"; };
  const Case cases[] = {
      {std::make_shared<FieldType>("none", F::NONE, 0), 0},
      {std::make_shared<StrFieldType>("string"), terms},
      {std::make_shared<IpFieldType>("ip"), terms & ~(F::PREFIX | F::PATTERN | F::FUZZY | F::FREE_TEXT | F::TERM_FILTER), "10.0.0.1"},
      {std::make_shared<TextFieldType>("text"), text},
      {std::make_shared<StoredFieldType>("bin"), 0},
      {std::make_shared<IntFieldType>("int"), numeric | F::COLLAPSE | F::PREFIX},
      {std::make_shared<FloatFieldType>("float"), numeric | F::PREFIX},
      {std::make_shared<DoubleFieldType>("double"), numeric | F::PREFIX},
      {std::make_shared<IdFieldType>("id"), terms},
      {std::make_shared<VectorFieldType>("vector", 3), 0},
      {std::make_shared<DateFieldType>("date"), numeric | F::COLLAPSE},
      {std::make_shared<DecimalFieldType>("decimal", 2), numeric | F::COLLAPSE | F::PREFIX},
      {std::make_shared<GeoPointFieldType>("geo"), F::VALUE_EXPR}};
  CollectionHelper helper;
  auto schema = Schema::createDefaultSchema();
  for (const auto& c : cases) schema->fieldTypeMap[c.type->name_] = c.type;
  helper.collection().setSchema(schema);
  for (const auto& c : cases) {
    SCOPED_TRACE(c.type->name_);
    EXPECT_EQ(c.expected, c.type->capabilities());
    auto flags = c.type->flags_;
    c.type->flags_ ^= F::INDEX_DOCS | F::COLUMN_STORED;
    EXPECT_EQ(c.expected, c.type->capabilities());
    c.type->flags_ = flags;
    auto catalog = schema->searchableFields();
    auto storage = FieldType::storage(c.type->type());
    EXPECT_EQ((c.expected & F::MATCH) != 0 && (storage == FieldType::Storage::TERMS || storage == FieldType::Storage::TEXT),
              std::ranges::contains(catalog, c.type->name_));
    for (auto capability : {F::MATCH, F::ANY_OF, F::PREFIX, F::PATTERN, F::FUZZY, F::RANGE,
                           F::SORT, F::FIELD_FACET, F::RANGE_FACET, F::COLLAPSE, F::VALUE_EXPR, F::TERM_FILTER}) {
      SCOPED_TRACE(capability);
      bool expected = (c.expected & capability) != 0;
      EXPECT_EQ(expected, c.type->supports(capability));
      try {
        MemPool pool;
        QueryBuilder builder(pool, *schema, CoerceContext{});
        auto name = c.type->name_;
        api::Val value = coerce::scalarVal(c.literal);
        std::string op;
        switch (capability) {
          case F::MATCH: builder.createMatchQuery(name, value); break;
          case F::ANY_OF: {
            api::Val values;
            values.kind.emplace<api::ArrVal>().v = {&value, 1};
            builder.createAnyOfQuery(builder.canonicalizeFieldValues(name, ValueSequence(values, "values")));
            break;
          }
          case F::PREFIX: builder.createPrefixQuery(name, "7"); break;
          case F::PATTERN:
            builder.createWildcardQuery(name, "7*");
            builder.createRegexQuery(name, "7.*");
            break;
          case F::FUZZY: builder.createFuzzyQuery(name, "7"); break;
          case F::RANGE: builder.createRangeQuery(name, &value, nullptr, nullptr, nullptr); break;
          case F::SORT: { SortField field(name, *c.type); break; }
          case F::VALUE_EXPR: {
            google::protobuf::Arena arena;
            ValueExprParser(ValueExprOptions{schema.get(), {}}, arena).parse("count(" + name + ")");
            break;
          }
          case F::FIELD_FACET: op = R"({"field_facet":{"field":")" + name + R"("}})"; break;
          case F::RANGE_FACET: op = R"({"range_facet":{"field":")" + name + R"(","start":0,"end":10,"gap":1}})"; break;
          case F::TERM_FILTER: op = R"({"field_facet":{"field":")" + name + R"(","term_filter":{"prefix":"7"}}})"; break;
          case F::COLLAPSE: op = R"({"top_docs":{"query":"*:*","limit":0,"collapse":{"field":[")" + name + R"("]}}})"; break;
          default: FAIL() << "unhandled capability";
        }
        if (!op.empty()) {
          auto req = localReq(helper.getSearchEngine());
          parseQueryRequest(R"({"ops":{"q":)" + op + "}}", req->rawRequest(), req->mr);
          req->execute(false);
          EXPECT_EQ(expected, req->ok()) << req->errorMsg();
        } else EXPECT_TRUE(expected);
      } catch (const std::exception& error) {
        EXPECT_FALSE(expected) << error.what();
      }
    }
  }
}

TEST_F(FieldTypeContractTest, textCapabilityRemedies) {
  TextFieldType text("text");
  for (auto capability : {FieldType::SORT, FieldType::VALUE_EXPR, FieldType::COLLAPSE, FieldType::RANGE_FACET}) {
    SCOPED_TRACE(capability);
    try {
      text.requireCapability(capability, "operation", "title");
      FAIL() << "expected unsupported operation";
    } catch (const RequestError& error) {
      EXPECT_EQ("operation is not supported on text field 'title'; use a string variant", std::string(error.what()));
    }
  }
  EXPECT_TRUE(text.capabilityRemedy(FieldType::TERM_FILTER).empty());
  EXPECT_TRUE(IntFieldType("int").capabilityRemedy(FieldType::PREFIX).empty());
}

TEST_F(FieldTypeContractTest, typeParametersSurviveFlushMergeAndReopen) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"nano", "nanos"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::DATE;
    field.unit = api::FieldDef::DateUnit::NS;
    field.multi = name == std::string_view("nanos") ? api::FieldDef::MultiMode::DEFAULT : api::FieldDef::MultiMode::SINGLE;
  }
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  for (auto id : {"one", "two"}) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "n_i", 7, "when_dt", (int64_t)123,
        "nano", 7, "nanos", vec_i(1, 2), "text_w", "words", "many_is", vec_i(1, 2)), UpdateMessage::COMMIT).success);
  }
  auto check = [&] {
    auto reopened = readDurableIndexInfo(writer->dir);
    for (const auto& segment : reopened->segments) {
      SegmentCore postingsCore(writer->dir, segment.seg_id, segment.creator_epoch);
      auto& postings = postingsCore.rootReader();
      FieldCursor fields(postings);
      while (fields.next()) {
        auto record = fields.decode();
        const auto& info = *record;
        auto name = std::string_view(info.name);
        uint32_t expected = name == "nano" || name == "nanos" ? 1 : 0;
        EXPECT_EQ(expected, info.typeParameters) << name;
        EXPECT_EQ(expected, FieldType::typeParameters(info.type, info.typeParameters));
      }
      EXPECT_EQ(FieldType::ID, postings.fieldInfo("id")->type);
      EXPECT_EQ(FieldType::DATE, postings.fieldInfo("when_dt")->type);
      EXPECT_EQ(0u, postings.fieldInfo("when_dt")->typeParameters);
    }
  };
  check();
  ASSERT_TRUE(forceMerge(helper).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());
  check();
}

TEST_F(FieldTypeContractTest, unknownTypeParametersAreRejectedWithoutSchema) {
  for (int type = FieldType::NONE; type <= FieldType::IP; type++) {
    SCOPED_TRACE(FieldType::typeName((FieldType::Type)type));
    RAMDir dir;
    PostingsWriter writer(dir, 1, 1, 1);
    auto& info = writer.addField(SpaceOrdinal::ROOT, "value");
    info.header.type = (FieldType::Type)type;
    info.header.typeParameters = type == FieldType::DECIMAL ? 19 : type == FieldType::DATE ? 2 : 1; // deliberately invalid persisted metadata
    info.setPresence({1, {}});
    test::writeUnversionedRuns(writer);
    EXPECT_THROW(writer.finish(), std::logic_error);
    if (FieldType::hasTypeParameters((FieldType::Type)type)) {
      std::array bytes{(char)1, 'v', (char)type, (char)0, (char)info.header.typeParameters, (char)0, (char)0, (char)1};
      EXPECT_THROW(FieldRecordCodec::fieldHeader(bytes, 1), std::runtime_error);
    }
  }
}

TEST_F(FieldTypeContractTest, changedDateUnitFailsOnlyFieldUsers) {
  CollectionHelper helper;
  SchemaBuilder first;
  auto& ns = first.field("value");
  ns.type = api::FieldDef::FieldClass::DATE;
  ns.unit = api::FieldDef::DateUnit::NS;
  first.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "value", 7), UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto before = writer->snapshots.readers.getReader();
  EXPECT_EQ(1u, before->field("value").at(0)->typeParameters);

  SchemaBuilder removed;
  removed.replaceAll(helper.collection());
  setValueType(helper, api::FieldDef::FieldClass::DATE);
  IndexReader reopened(writer->dir);
  EXPECT_EQ((std::vector<std::string>{"one"}), allIds(helper));
  EXPECT_EQ(1u, before->field("value").at(0)->typeParameters);
  EXPECT_THROW(reopened.field("value"), RequestError);
  for (bool retrieve : {true, false}) {
    auto request = localReq(helper.getSearchEngine());
    auto& op = request->collection("main").topDocs("q");
    if (retrieve) op.allQuery().fields({"value"});
    else op.matchQuery("value", "7").fields({"id"});
    request->execute();
    ASSERT_FALSE(request->ok());
    EXPECT_NE(std::string::npos, request->errorMsg().find("schema type 'date' unit 'ms'"));
    EXPECT_NE(std::string::npos, request->errorMsg().find("persisted type 'date' unit 'ns'"));
  }
  EXPECT_EQ((std::vector<std::string>{"one"}), allIds(helper));
}

TEST_F(FieldTypeContractTest, mixedDateUnitsRefuseMerge) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  setValueType(helper, api::FieldDef::FieldClass::DATE);
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "value", 1), UpdateMessage::COMMIT).success);
  SchemaBuilder removed;
  removed.replaceAll(helper.collection());
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::DATE;
  field.unit = api::FieldDef::DateUnit::NS;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "value", 2), UpdateMessage::COMMIT).success);
  ExpectLog quiet("Incompatible persisted types for field 'value'");
  auto result = forceMerge(helper);
  EXPECT_FALSE(result.success);
  EXPECT_NE(std::string::npos, result.error_message.find("type 'date' unit 'ms'"));
  EXPECT_NE(std::string::npos, result.error_message.find("type 'date' unit 'ns'"));
  EXPECT_EQ(2u, helper.durableSegmentCount());
  EXPECT_EQ(2u, allIds(helper).size());
  expectMergeQueueDrained(*writer);
}

TEST_F(FieldTypeContractTest, backgroundMergeSeparatesDateUnits) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  setValueType(helper, api::FieldDef::FieldClass::DATE);
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "value", 1), UpdateMessage::COMMIT).success);
  SchemaBuilder{}.replaceAll(helper.collection());
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::DATE;
  field.unit = api::FieldDef::DateUnit::NS;
  schema.set(helper.collection());
  for (std::string id : {"new", "peer"}) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "value", 2), UpdateMessage::COMMIT).success);
  }
  writer->setMergeFactor(3);
  expectMergeQueueDrained(*writer);

  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  const auto* old = reader->segments()[0].postingsReader().fieldInfo("value");
  const auto* merged = reader->segments()[1].postingsReader().fieldInfo("value");
  ASSERT_NE(nullptr, old);
  ASSERT_NE(nullptr, merged);
  EXPECT_EQ(old->type, merged->type);
  EXPECT_NE(old->typeParameters, merged->typeParameters);
  EXPECT_EQ(2, merged->docsWithField);
  EXPECT_FALSE(writer->testLastMergeFailure());
}

TEST_F(FieldTypeContractTest, schemaMismatchFailsOnlyFieldUsers) {
  CollectionHelper helper;
  setValueType(helper, api::FieldDef::FieldClass::INT);
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "value", 7), UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto before = writer->snapshots.readers.getReader();
  EXPECT_EQ(FieldType::INT, before->field("value").at(0)->type);

  setValueType(helper, api::FieldDef::FieldClass::DATE);
  auto after = writer->snapshots.readers.getReader();
  EXPECT_EQ(before->coreGen(), after->coreGen());
  EXPECT_EQ(FieldType::INT, before->field("value").at(0)->type);
  EXPECT_THROW(after->field("value"), RequestError);
  EXPECT_EQ((std::vector<std::string>{"one"}), allIds(helper));

  for (bool retrieve : {true, false}) {
    auto request = localReq(helper.getSearchEngine());
    auto& op = request->collection("main").topDocs("q");
    if (retrieve) op.allQuery().fields({"value"});
    else op.matchQuery("value", "7").fields({"id"});
    request->execute();
    ASSERT_FALSE(request->ok());
    EXPECT_NE(std::string::npos, request->errorMsg().find("schema type 'date'"));
    EXPECT_NE(std::string::npos, request->errorMsg().find("persisted type 'int'"));
  }
  EXPECT_EQ((std::vector<std::string>{"one"}), allIds(helper));
}

TEST_F(FieldTypeContractTest, refusedMergeReleasesPolicyAndOtherMergesProceed) {
  using Class = api::FieldDef::FieldClass;
  for (bool historicalVector : {false, true}) {
    SCOPED_TRACE(historicalVector);
    CollectionHelper helper;
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(100);
    SchemaBuilder schema;
    auto& value = schema.field("value");
    auto& layout = schema.field("layout");
    layout.type = Class::STRING;
    layout.column = true;
    layout.index = api::FieldDef::IndexMode::NONE;
    value.type = historicalVector ? Class::VECTOR : Class::INT;
    schema.set(helper.collection());
    auto old = historicalVector ? flatdoc("id", "old", "layout", "s", "value", std::vector<float>{1, 2, 3})
                                : flatdoc("id", "old", "layout", "s", "value", 1);
    ASSERT_TRUE(helper.indexAll({old, flatdoc("id", "keep")}, UpdateMessage::COMMIT).success);
    layout.index = api::FieldDef::IndexMode::MATCH;
    value.type = historicalVector ? Class::INT : Class::DATE;
    schema.set(helper.collection());
    ASSERT_TRUE(helper.index(flatdoc("id", "new", "layout", "s", "value", 2), UpdateMessage::COMMIT).success);

    // The persisted type error wins even though 'layout' also conflicts.
    ExpectLog quiet("Incompatible persisted types for field 'value'");
    auto refused = forceMerge(helper);
    EXPECT_FALSE(refused.success);
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, refused.error_kind);
    EXPECT_EQ("invalid_request", refused.error_code);
    EXPECT_TRUE(refused.error_message.contains("Incompatible persisted types for field 'value'")) << refused.error_message;
    EXPECT_TRUE(refused.error_message.contains("'int'")) << refused.error_message;
    EXPECT_TRUE(refused.error_message.contains(historicalVector ? "'vector'" : "'date'")) << refused.error_message;
    auto before = readDurableIndexInfo(writer->dir);
    ASSERT_EQ(2u, before->segments.size());
    expectMergeQueueDrained(*writer);
    auto failure = writer->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_EQ("select_sources", failure->phase);
    EXPECT_FALSE(failure->outputPublished);
    EXPECT_EQ((std::vector{before->segments[1].seg_id, before->segments[0].seg_id}), failure->sourceSegIds);

    // Each source has fewer than three rows, so the same proposal starts
    // with the historical type followed by both compatible peers.
    ASSERT_TRUE(helper.index(flatdoc("id", "peer", "value", 3), UpdateMessage::COMMIT).success);
    writer->setMergeFactor(3);
    expectMergeQueueDrained(*writer);
    auto after = readDurableIndexInfo(writer->dir);
    ASSERT_EQ(2u, after->segments.size());
    EXPECT_EQ(before->segments[0].seg_id, after->segments[0].seg_id);
    EXPECT_EQ(2, after->segments[1].max_doc);
    EXPECT_EQ(vecs("keep", "new", "old", "peer"), allIds(helper));

    ASSERT_TRUE(helper.deleteById("old", UpdateMessage::COMMIT).success);
    ASSERT_TRUE(forceMerge(helper).success);
    expectMergeQueueDrained(*writer);
    ASSERT_EQ(1u, helper.durableSegmentCount());
    auto reader = writer->snapshots.readers.getReader();
    EXPECT_EQ(historicalVector ? FieldType::INT : FieldType::DATE, reader->field("value").at(0)->type);
    EXPECT_EQ(vecs("keep", "new", "peer"), allIds(helper));
  }
}

} // namespace luxir::test
