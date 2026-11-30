// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Per-collection merge policies (SchemaDef.merge_policy) through the
// registry, with the example plugin's example_bounds_overlap policy.

#include <gtest/gtest.h>

#include <algorithm>
#include <format>

#include "luxir/index/MergePolicyRegistry.h"
#include "luxir/index/TieredMergePolicy.h"
#include "luxir/plugin/Plugin.h"
#include "test/CollectionHelper.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class MergePolicyPluginTest : public LuxirTest {
protected:
  void SetUp() override { initPlugins(addConfiguredPlugins); }

  // Sets the collection's merge_policy (a MergePolicyDef in JSON).
  static void setMergePolicy(CollectionHelper& helper, std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string text = R"({"merge_policy":)" + std::string(json) + "}";
    ASSERT_TRUE(api::read_json(def, text, arena)) << text;
    helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }

  // One segment with a document per ts_i value; waits for the merges it starts.
  static void addSegment(CollectionHelper& helper, std::string_view prefix, std::initializer_list<int64_t> values) {
    CollectionHelper::UpdateBuilder request;
    int i = 0;
    for (int64_t value : values) request.add(flatdoc("id", std::format("{}{}", prefix, i++), "ts_i", value));
    request.commit(true);
    ASSERT_TRUE(helper.submit(request).success);
  }

  static void waitForMerges(CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder request;
    ASSERT_TRUE(helper.submit(request.commit(true)).success);
  }

  // maxDoc of each live segment, ascending.
  static std::vector<int32_t> segmentSizes(CollectionHelper& helper) {
    std::vector<int32_t> sizes;
    for (const auto& segment : helper.getIndexWriter()->stats(true).segmentStats) sizes.push_back(segment.maxDoc);
    std::ranges::sort(sizes);
    return sizes;
  }
};

}  // namespace

TEST_F(MergePolicyPluginTest, pluginPolicyChoosesMergesAndCanBeChanged) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_overlap");
  setMergePolicy(helper, R"({"name":"example_bounds_overlap","params":{"field":"ts_i"}})");
  addSegment(helper, "a", {100, 110});
  addSegment(helper, "b", {500, 510, 520});
  EXPECT_EQ((std::vector<int32_t>{2, 3}), segmentSizes(helper));
  // Overlaps a only: a and c merge, b stays.
  addSegment(helper, "c", {105, 120, 130, 140});
  EXPECT_EQ((std::vector<int32_t>{3, 6}), segmentSizes(helper));
  // d overlaps nothing, so it stays alone under the plugin policy, but the
  // tiered policy now in force merges it with b (level 1), and their output
  // with a+c (level 2).
  setMergePolicy(helper, R"({"name":"tiered","params":{"merge_factor":2}})");
  addSegment(helper, "d", {600, 610});
  EXPECT_EQ((std::vector<int32_t>{11}), segmentSizes(helper));
}

TEST_F(MergePolicyPluginTest, pluginPolicyGroupsKeywordBounds) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_tenants");
  setMergePolicy(helper, R"({"name":"example_bounds_overlap","params":{"field":"tenant_s"}})");
  auto addTenants = [&](std::string_view idPrefix, std::initializer_list<std::string> tenants) {
    CollectionHelper::UpdateBuilder request;
    int i = 0;
    for (const auto& tenant : tenants) {
      request.add(flatdoc("id", std::format("{}{}", idPrefix, i++), "tenant_s", tenant));
    }
    ASSERT_TRUE(helper.submit(request.commit(true)).success);
  };

  std::string prefix(FieldType::dictionaryBoundsCap(FieldType::STRING), 'a');
  auto successor = prefix;
  successor.back() = 'b';
  addTenants("exact", {prefix});
  addTenants("long", {prefix + "1", prefix + "3"});
  addTenants("later", {successor, "m1", "m2"});
  EXPECT_EQ((std::vector<int32_t>{1, 2, 3}), segmentSizes(helper));
  addTenants("overlap", {prefix + "2"});
  EXPECT_EQ((std::vector<int32_t>{1, 3, 3}), segmentSizes(helper));
}

TEST_F(MergePolicyPluginTest, tieredParamOverridesNodeMergeFactor) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_tiered");
  helper.getIndexWriter()->setMergeFactor(1000);
  addSegment(helper, "a", {1});
  addSegment(helper, "b", {2});
  EXPECT_EQ((std::vector<int32_t>{1, 1}), segmentSizes(helper));
  setMergePolicy(helper, R"({"name":"tiered","params":{"merge_factor":3}})");
  addSegment(helper, "c", {3});
  EXPECT_EQ((std::vector<int32_t>{3}), segmentSizes(helper));

  api::SchemaDef def;
  std::pmr::monotonic_buffer_resource arena;
  helper.collection().getSchema()->toProto(&def, arena);
  ASSERT_TRUE(def.merge_policy);
  EXPECT_EQ("tiered", def.merge_policy->name);
}

TEST_F(MergePolicyPluginTest, dueMergeCanExcludeNewestSegment) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_due");
  setMergePolicy(helper, R"({"name":"tiered","params":{"merge_factor":1000}})");
  addSegment(helper, "a", {100, 110});
  addSegment(helper, "c", {105, 120});
  setMergePolicy(helper, R"({"name":"example_bounds_overlap","params":{"field":"ts_i"}})");
  addSegment(helper, "d", {600});
  addSegment(helper, "e", {700});
  EXPECT_EQ((std::vector<int32_t>{1, 1, 4}), segmentSizes(helper));
}

TEST_F(MergePolicyPluginTest, policyChangeStartsMergeWithoutFlush) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_change");
  setMergePolicy(helper, R"({"name":"tiered","params":{"merge_factor":1000}})");
  addSegment(helper, "a", {100, 110});
  addSegment(helper, "b", {105, 120});
  ASSERT_EQ((std::vector<int32_t>{2, 2}), segmentSizes(helper));

  setMergePolicy(helper, R"({"name":"example_bounds_overlap","params":{"field":"ts_i"}})");
  waitForMerges(helper);
  EXPECT_EQ((std::vector<int32_t>{4}), segmentSizes(helper));
  EXPECT_EQ(1u, helper.durableSegmentCount());
}

TEST_F(MergePolicyPluginTest, nodeMergeFactorChangeStartsMergeWithoutFlush) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_factor_change");
  helper.getIndexWriter()->setMergeFactor(1000);
  addSegment(helper, "a", {100});
  addSegment(helper, "b", {500});

  helper.getIndexWriter()->setMergeFactor(2);
  waitForMerges(helper);
  EXPECT_EQ((std::vector<int32_t>{2}), segmentSizes(helper));
}

TEST_F(MergePolicyPluginTest, stalledEncodingGroupLetsNextSpecRun) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_stalled");
  setMergePolicy(helper, R"({"name":"tiered","params":{"merge_factor":1000}})");
  SchemaBuilder schema;
  auto& field = schema.field("emb");
  field.type = api::FieldDef::FieldClass::VECTOR;
  field.dims = 16;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", std::string("float"), "ts_i", int64_t{100},
                                   "emb", std::vector<float>(16, 0.5f))).success);
  // The inverter keeps its F32 schema when it flushes under the new schema.
  field.metric = api::VectorMetric::HAMMING;
  schema.set(helper.collection());
  waitForMerges(helper);

  auto addVectorSegment = [&](std::string id, int64_t ts) {
    CollectionHelper::UpdateBuilder request;
    request.add(flatdoc("id", id, "ts_i", ts, "emb", std::vector<float>(16, 0.5f)));
    ASSERT_TRUE(helper.submit(request.commit(true)).success);
  };
  addVectorSegment("bit", 100);
  addVectorSegment("c", 500);
  addVectorSegment("d", 500);

  setMergePolicy(helper, R"({"name":"example_bounds_overlap","params":{"field":"ts_i"}})");
  waitForMerges(helper);
  EXPECT_EQ((std::vector<int32_t>{1, 1, 2}), segmentSizes(helper));
  EXPECT_EQ(3u, helper.durableSegmentCount());
}

TEST_F(MergePolicyPluginTest, badMergePolicyFailsTheSchemaRequest) {
  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_errors");
  auto expectError = [&](std::string_view json, std::string_view message) {
    try {
      setMergePolicy(helper, json);
      ADD_FAILURE() << "accepted " << json;
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string(e.what()).find(message), std::string::npos) << e.what();
    }
  };
  expectError(R"({"name":"nope"})", "unknown merge policy 'nope'; valid policies: example_bounds_overlap, tiered");
  expectError(R"({"name":"tiered","params":{"merge_factor":1}})", "'merge_factor' must be an integer from 2");
  expectError(R"({"name":"tiered","params":{"factor":3}})", "unknown parameter 'factor'; valid: merge_factor");
  expectError(R"({"name":"example_bounds_overlap"})", "'field'");
  EXPECT_EQ(nullptr, helper.collection().getSchema()->mergePolicy);

  // Creation compiles the same way.
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"merge_policy":{"name":"nope"}})", arena));
  EXPECT_THROW(Schema::fromProto(def), SchemaError);
}

TEST_F(MergePolicyPluginTest, updateKeepsInheritedPolicyWithoutRecheck) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"merge_policy":{"name":"nope"}})", arena));
  std::vector<std::byte> bytes;
  ASSERT_TRUE(api::encode(def, bytes));
  api::SchemaInfo info;
  info.source_def = bytes;
  ExpectLog warning("Stored merge_policy is invalid");
  auto loaded = Schema::fromStored(info, SchemaBinding(api::SchemaReference{"t0", "", {0, 0, 7, 1}}));
  EXPECT_EQ(1u, warning.suppressed());
  ASSERT_NE(nullptr, loaded->mergePolicy);
  EXPECT_EQ("nope", loaded->mergePolicy->def.name);

  CollectionHelper helper(*LuxirTest::luxirNode, "merge_policy_inherited");
  helper.collection().setSchema(loaded);
  api::SchemaDef update;
  ASSERT_TRUE(api::read_json(update, R"({"fields":{"title":{"type":"string"}}})", arena));
  auto next = helper.collection().updateSchema(update, api::SchemaRequest_::Mode::SET)->schema;
  EXPECT_NE(nullptr, next->physical("title"));
  EXPECT_EQ(loaded->mergePolicy, next->mergePolicy);

  api::SchemaDef source;
  next->toProto(&source, arena);
  ASSERT_TRUE(source.merge_policy);
  EXPECT_EQ("nope", source.merge_policy->name);
}

TEST(MergePolicyRegistryTest, validatesNamesAndFreezes) {
  MergePolicyRegistry r;
  auto maker = [](const MergePolicyContext&) { return std::make_unique<TieredMergePolicy>(); };
  r.add("mine", maker);
  EXPECT_THROW(r.add("mine", maker), std::invalid_argument);
  EXPECT_THROW(r.add("Bad-Name", maker), std::invalid_argument);
  EXPECT_THROW(r.make("other", {}, 10), std::invalid_argument);
  r.freeze();
  EXPECT_THROW(r.add("later", maker), std::logic_error);
  EXPECT_TRUE(MergePolicyRegistry::global().contains("tiered"));
}
