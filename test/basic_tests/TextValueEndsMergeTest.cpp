// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/SegmentMerger.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/TextValueEndsTest.h"

namespace luxir::test {
namespace {

void finishMerge(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder batch;
  batch.commit(true, 1);
  auto result = helper.submit(batch);
  ASSERT_TRUE(result.success) << result.error_message;
}

void addRows(CollectionHelper& helper, std::initializer_list<std::string_view> rows) {
  CollectionHelper::UpdateBuilder batch;
  for (auto row : rows) {
    batch.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, row, mr)); });
  }
  batch.commit();
  ASSERT_TRUE(helper.submit(batch).success);
}

std::shared_ptr<Schema> textSchema(bool nested, bool marked, bool sorted = false) {
  SchemaBuilder builder;
  builder.field("sort_i").type = api::FieldDef::FieldClass::INT;
  if (sorted) builder.indexSort("sort_i");
  std::string prefix = nested ? "items_nested." : "";
  if (nested) builder.field("items_nested").type = api::FieldDef::FieldClass::NESTED;
  for (auto name : {"body", "plain"}) {
    auto& field = builder.field(prefix + name);
    field.type = api::FieldDef::FieldClass::TEXT;
    builder.analyzer(field, "whitespace");
    field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  auto schema = builder.build();
  if (marked) enableValueEnds(*schema, prefix + "body");
  return schema;
}

std::vector<uint32_t> scoreBits(CollectionHelper& helper, std::string_view phrase) {
  auto req = localReq(helper.getSearchEngine());
  req->collection(helper.collection().getId().name).topDocs().getScores().limit(-1).fields({"id"}).exprQuery(phrase);
  req->execute(1);
  EXPECT_OK(req);
  std::vector<uint32_t> bits;
  if (auto* column = req->docList()->columns.find("_score_")) {
    for (float score : std::get<api::ColFloat>(column->kind).v) bits.push_back(std::bit_cast<uint32_t>(score));
  }
  return bits;
}

TEST(TextValueEndsMergeTest, sortedAdmissionChargesAllEndCursors) {
  CollectionHelper helper("ends_admission");
  helper.collection().setSchema(textSchema(false, true, true));
  helper.getIndexWriter()->setMergeFactor(1000);
  constexpr int32_t sources = 20;  // Enough pins to exceed the dictionary routing workspace.
  for (int32_t i = 0; i < sources; ++i) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i), "sort_i", sources - i, "body", "one two"),
                             UpdateMessage::COMMIT).success);
  }
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<SegmentMerger::FieldCostSource> fields;
  for (const auto& segment : reader->segments()) {
    auto& postings = segment.postingsReader();
    auto header = postings.fieldHeader(postings.findOrdinal("body"));
    fields.push_back({nullptr, header.numValues, segment.maxDoc(), false, header});
  }
  ASSERT_EQ(sources, fields.size());
  SegmentMerger::FieldCostContext context;
  context.currentType = helper.collection().getSchema()->getFieldTypePtr("body");
  context.keepValueEnds = true;
  auto append = SegmentMerger::estimateFieldCost(fields, context);
  context.reorder = true;
  auto sorted = SegmentMerger::estimateFieldCost(fields, context);
  EXPECT_GE(sorted - append, (int64_t)ColumnRange::PAGE_BYTES);
  EXPECT_EQ(sorted, SegmentMerger::estimateFieldCostWithin(fields, context, append));
}

TEST(TextValueEndsMergeTest, denseSingletonEndsFollowFrameMasks) {
  CollectionHelper helper("ends_dense_deletes");
  helper.collection().setSchema(textSchema(false, true));
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  CollectionHelper::UpdateBuilder deletes;
  std::vector<std::vector<int64_t>> expected;
  for (int base : {0, 449}) {
    std::vector<Doc> batch;
    for (int i = base; i < base + 449; ++i) {
      int width = i % 7 + 1;
      std::string text;
      for (int word = 0; word < width; ++word) text += " x";
      auto id = std::to_string(i);
      batch.push_back(flatdoc("id", id, "body", text, "plain", text));
      if (i % 3 == 1) deletes.remove(id);
      else expected.push_back({width});
    }
    ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  }
  deletes.commit();
  ASSERT_TRUE(helper.submit(deletes).success);
  finishMerge(helper);
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments().front().postingsReader();
  auto* body = postings.fieldInfo("body");
  ASSERT_TRUE(body && body->valueEnds());
  EXPECT_EQ(expected, readValueEnds(postings, *body));
  NormsReader norms(postings, *body);
  ASSERT_TRUE(norms.docsReader().allRows());
  for (int32_t doc = 0; doc < postings.maxDoc(); ++doc)
    EXPECT_EQ(expected[(size_t)doc][0], norms.value(doc));
  auto* plain = postings.fieldInfo("plain");
  ASSERT_TRUE(plain);
  expectTextParity(postings, *body, postings, *plain);
}

TEST(TextValueEndsMergeTest, sortedReplayMatchesFreshAndPreservesText) {
  CollectionHelper merged("ends_sorted"), fresh("ends_fresh");
  for (auto* h : {&merged, &fresh}) {
    h->collection().setSchema(textSchema(false, true, true));
    h->getIndexWriter()->setMergeFactor(1000);
  }
  constexpr std::string_view first = R"({"id":"a","sort_i":1,"body":["red blue",""],"plain":["red blue",""]})";
  constexpr std::string_view missing = R"({"id":"b","sort_i":2})";
  constexpr std::string_view last = R"({"id":"c","sort_i":3,"body":["red blue red"],"plain":["red blue red"]})";
  constexpr std::string_view empty = R"({"id":"d","sort_i":4,"body":"","plain":""})";
  addRows(merged, {last, missing, first, R"({"id":"dead","sort_i":9,"body":["other","gone"],"plain":["other","gone"]})"});
  addRows(merged, {empty});
  ASSERT_TRUE(merged.deleteById("dead", UpdateMessage::COMMIT).success);
  addRows(fresh, {first, missing, last, empty});

  auto expectTwin = [&] {
    auto reader = merged.getIndexWriter()->snapshots.readers.getReader();
    for (const auto& segment : reader->segments()) {
      auto& p = segment.postingsReader();
      auto* body = p.fieldInfo("body");
      auto* plain = p.fieldInfo("plain");
      ASSERT_TRUE(body && plain && body->valueEnds());
      EXPECT_FALSE(plain->valueEnds());
      expectTextParity(p, *body, p, *plain);
    }
    auto scores = scoreBits(merged, R"(body:"red blue")");
    ASSERT_EQ(2u, scores.size());
    EXPECT_EQ(scores, scoreBits(merged, R"(plain:"red blue")"));
  };
  expectTwin();
  finishMerge(merged);
  expectTwin();
  auto actual = merged.getIndexWriter()->snapshots.readers.getReader();
  auto expected = fresh.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, actual->segments().size());
  auto& a = actual->segments().front().postingsReader();
  auto& e = expected->segments().front().postingsReader();
  auto* body = a.fieldInfo("body");
  auto* reference = e.fieldInfo("body");
  ASSERT_TRUE(body && reference && body->valueEnds());
  EXPECT_EQ((std::vector<std::vector<int64_t>>{{2, 102}, {}, {3}, {0}}), readValueEnds(a, *body));
  EXPECT_EQ(readValueEnds(e, *reference), readValueEnds(a, *body));
  EXPECT_EQ(reference->valueEnds()->bounds, body->valueEnds()->bounds);
  expectTextParity(a, *body, e, *reference);
}

} // namespace
} // namespace luxir::test
