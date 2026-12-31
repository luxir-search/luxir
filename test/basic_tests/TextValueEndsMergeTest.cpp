// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/index/SegmentMerger.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/util/Signal.h"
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

TEST(TextValueEndsMergeTest, coverageAndMergeUseLiveChildContributions) {
  for (bool deleteOld : {false, true}) {
    SCOPED_TRACE(deleteOld);
    CollectionHelper helper(deleteOld ? "ends_dead" : "ends_mixed");
    helper.getIndexWriter()->setMergeFactor(1000);
    helper.collection().setSchema(textSchema(true, false));
    addRows(helper, {R"({"id":"old","items_nested":[{"body":"old words"}]})",
        R"({"id":"absent","items_nested":[{}]})"});
    helper.collection().setSchema(textSchema(true, true));
    addRows(helper, {R"({"id":"marked","items_nested":[{},{"body":["",""]}]})"});
    auto child = [&] { return helper.getIndexWriter()->snapshots.readers.getReader()->view("items_nested"); };
    auto before = child();
    EXPECT_THROW(before->requireValueEnds("items_nested.body"), ApiError);
    if (deleteOld) {
      ASSERT_TRUE(helper.deleteById("old", UpdateMessage::COMMIT).success);
      EXPECT_NO_THROW(child()->requireValueEnds("items_nested.body"));
      EXPECT_THROW(before->requireValueEnds("items_nested.body"), ApiError);
    }
    finishMerge(helper);
    auto after = child();
    ASSERT_EQ(1u, after->segments().size());
    auto& p = after->segments().front().postingsReader();
    auto* field = p.fieldInfo("items_nested.body");
    ASSERT_NE(nullptr, field);
    if (deleteOld) {
      EXPECT_NO_THROW(after->requireValueEnds("items_nested.body"));
      ASSERT_NE(nullptr, field->valueEnds());
      EXPECT_FALSE(field->terms());
      EXPECT_EQ((std::vector<std::vector<int64_t>>{{}, {}, {0, 100}}), readValueEnds(p, *field));
    } else {
      ASSERT_NE(nullptr, field->valueEnds());
      EXPECT_EQ((std::vector<std::vector<int64_t>>{{-1}, {}, {}, {0, 100}}), readValueEnds(p, *field));
      EXPECT_THROW(after->requireValueEnds("items_nested.body"), ApiError);
      ASSERT_TRUE(helper.deleteById("old", UpdateMessage::COMMIT).success);
      EXPECT_NO_THROW(child()->requireValueEnds("items_nested.body"));
      EXPECT_THROW(after->requireValueEnds("items_nested.body"), ApiError);
    }
  }
}

TEST(TextValueEndsMergeTest, interleavedSourcesKeepUnknownRowsInSortOrder) {
  CollectionHelper helper("ends_interleave");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  helper.collection().setSchema(textSchema(false, false, true));
  addRows(helper, {R"({"id":"a","sort_i":1,"body":"old"})", R"({"id":"c","sort_i":3,"body":["old","row"]})"});
  helper.collection().setSchema(textSchema(false, true, true));
  addRows(helper, {R"({"id":"b","sort_i":2,"body":"red blue"})", R"({"id":"d","sort_i":4,"body":"red"})"});
  finishMerge(helper);
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments().front().postingsReader();
  auto* field = postings.fieldInfo("body");
  ASSERT_TRUE(field && field->valueEnds());
  EXPECT_EQ((std::vector<std::vector<int64_t>>{{-1}, {2}, {-1}, {1}}), readValueEnds(postings, *field));
  EXPECT_THROW(reader->requireValueEnds("body"), ApiError);
}

TEST(TextValueEndsMergeTest, oneUpdatePassCompletesCoverage) {
  for (bool sorted : {false, true}) {
    SCOPED_TRACE(sorted);
    CollectionHelper helper(sorted ? "ends_backfill_sort" : "ends_backfill");
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(4);
    helper.collection().setSchema(textSchema(false, false, sorted));
    auto update = [&](int first, int end) {
      for (int start = first; start < end; start += 10) {
        std::vector<Doc> rows;
        for (int i = start; i < start + 10; ++i) {
          rows.push_back(flatdoc("id", std::to_string(i), "sort_i", 199 - i,
                                 "body", std::vector<std::string>{"red blue", ""}));
        }
        ASSERT_TRUE(helper.indexAll(rows, UpdateMessage::COMMIT).success);
      }
    };
    update(0, 200);
    helper.collection().setSchema(textSchema(false, true, sorted));
    update(0, 50);
    // Force a mixed output during the pass, while some old rows still live.
    finishMerge(helper);
    auto old = writer->snapshots.readers.getReader();
    auto& p = old->segments().front().postingsReader();
    auto* body = p.fieldInfo("body");
    ASSERT_TRUE(body && body->valueEnds());
    EXPECT_EQ(-1, body->valueEnds()->bounds.min);
    EXPECT_THROW(old->requireValueEnds("body"), ApiError);

    update(50, 200);
    auto current = writer->snapshots.readers.getReader();
    EXPECT_NO_THROW(current->requireValueEnds("body"));
    EXPECT_THROW(old->requireValueEnds("body"), ApiError);
    finishMerge(helper);
    EXPECT_NO_THROW(writer->snapshots.readers.getReader()->requireValueEnds("body"));
  }
}

TEST(TextValueEndsMergeTest, sparseUnknownZonesRespectDeletesAndCancellation) {
  CollectionHelper helper("ends_sparse_unknown");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  helper.collection().setSchema(textSchema(false, false));
  std::vector<Doc> docs;
  for (int i = 0; i < 513; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "body", ""));
    docs.push_back(flatdoc("id", "missing" + std::to_string(i)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  helper.collection().setSchema(textSchema(false, true));
  addRows(helper, {R"({"id":"marked","body":["red","blue"]})"});
  finishMerge(helper);
  CollectionHelper::UpdateBuilder deletes;
  for (int i = 0; i < 512; ++i) deletes.remove(std::to_string(i));
  deletes.commit();
  ASSERT_TRUE(helper.submit(deletes).success);
  auto partial = writer->snapshots.readers.getReader();
  int scans = 0;
  Signal::listen("inspectValueEndsCoverage", [&](void*, void*, void*) -> void* {
    ++scans;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("inspectValueEndsCoverage"); });
  std::stop_source stop;
  RequestControl control;
  control.setStopToken(stop.get_token());
  stop.request_stop();
  withReadFrame({nullptr, &control}, [&] {
    EXPECT_THROW(partial->requireValueEnds("body"), RequestInterrupted);
  });
  EXPECT_THROW(partial->requireValueEnds("body"), ApiError);
  EXPECT_EQ(1, scans);
  addRows(helper, {R"({"id":"elsewhere"})"});
  auto refreshed = writer->snapshots.readers.getReader();
  ASSERT_NE(partial, refreshed);
  EXPECT_THROW(refreshed->requireValueEnds("body"), ApiError);
  EXPECT_EQ(1, scans);
  ASSERT_TRUE(helper.deleteById("512", UpdateMessage::COMMIT).success);
  EXPECT_NO_THROW(writer->snapshots.readers.getReader()->requireValueEnds("body"));
  EXPECT_THROW(partial->requireValueEnds("body"), ApiError);
  EXPECT_EQ(2, scans);
}

TEST(TextValueEndsMergeTest, deadMarkedRowsStillEnableUnknownColumn) {
  CollectionHelper helper("ends_only_unknown");
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(1000);
  helper.collection().setSchema(textSchema(false, false));
  addRows(helper, {R"({"id":"old","body":["red","blue"]})"});
  helper.collection().setSchema(textSchema(false, true));
  addRows(helper, {R"({"id":"marked","body":"red"})", R"({"id":"missing"})"});
  ASSERT_TRUE(helper.deleteById("marked", UpdateMessage::COMMIT).success);
  finishMerge(helper);
  auto reader = writer->snapshots.readers.getReader();
  auto& postings = reader->segments().front().postingsReader();
  auto* body = postings.fieldInfo("body");
  ASSERT_TRUE(body && body->valueEnds());
  EXPECT_EQ((field_parts::ScalarBounds{-1, -1}), body->valueEnds()->bounds);
  EXPECT_EQ((std::vector<std::vector<int64_t>>{{-1}, {}}), readValueEnds(postings, *body));
  EXPECT_THROW(reader->requireValueEnds("body"), ApiError);
}

TEST(TextValueEndsMergeTest, legacyPositionlessSourceRequiresNewCollection) {
  CollectionHelper helper("ends_positionless");
  helper.getIndexWriter()->setMergeFactor(1000);
  auto legacy = textSchema(false, false);
  legacy->getFieldTypePtr("body")->flags_ &= ~FieldType::INDEX_DOCS_FREQS_POSITIONS;
  legacy->getFieldTypePtr("body")->flags_ |= FieldType::INDEX_DOCS;
  helper.collection().setSchema(legacy);
  addRows(helper, {R"({"id":"legacy","body":"word"})"});
  helper.collection().setSchema(textSchema(false, true));
  addRows(helper, {R"({"id":"marked","body":"empty"})"});
  finishMerge(helper);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto* field = reader->segments().front().postingsReader().fieldInfo("body");
  ASSERT_TRUE(field);
  EXPECT_FALSE(field->valueEnds());
  try {
    reader->requireValueEnds("body");
    ADD_FAILURE() << "expected incomplete coverage";
  } catch (const ApiError& error) {
    EXPECT_EQ("value_ends_incomplete", error.code);
    EXPECT_TRUE(std::string_view(error.what()).contains("new collection"));
  }
}

TEST(TextValueEndsMergeTest, disabledColumnsDropAndDeletedArraysLeaveSingletons) {
  for (bool disable : {false, true}) {
    SCOPED_TRACE(disable);
    CollectionHelper helper(disable ? "ends_disabled" : "ends_single_survivors");
    helper.getIndexWriter()->setMergeFactor(1000);
    helper.collection().setSchema(textSchema(false, true));
    addRows(helper, {R"({"id":"array","body":["red","blue"]})", R"({"id":"single","body":"green"})"});
    addRows(helper, {R"({"id":"absent"})"});
    ASSERT_TRUE(helper.deleteById("array", UpdateMessage::COMMIT).success);
    if (disable) {
      helper.collection().setSchema(textSchema(false, false));
      EXPECT_THROW(helper.getIndexWriter()->snapshots.readers.getReader()->requireValueEnds("body"), ApiError);
    }
    finishMerge(helper);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    auto& p = reader->segments().front().postingsReader();
    auto* field = p.fieldInfo("body");
    ASSERT_NE(nullptr, field);
    EXPECT_EQ(!disable, bool(field->valueEnds()));
    EXPECT_FALSE(field->endValueRanks());
    if (!disable) {
      EXPECT_EQ((std::vector<std::vector<int64_t>>{{1}, {}}), readValueEnds(p, *field));
    }
  }
}

} // namespace
} // namespace luxir::test
