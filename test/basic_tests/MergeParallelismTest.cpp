// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <gtest/gtest.h>

#include "luxir/index/MergeCostModel.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/reader/Postings.h"
#include "luxir/server/LuxirNode.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class BudgetTotalGuard {
  IndexRamBudget& budget;
  int64_t oldTotal;

public:
  explicit BudgetTotalGuard(IndexRamBudget& budget)
    : budget(budget), oldTotal(budget.totalBytes()) {}

  ~BudgetTotalGuard() {
    budget.setTotalBytes(oldTotal);
  }
};

std::vector<Doc> mergeCorpus() {
  std::vector<Doc> docs;
  docs.reserve(24);
  for (int i = 0; i < 24; i++) {
    std::string id = std::to_string(i);
    std::string title = std::string("alpha beta ") + (i % 2 == 0 ? "even" : "odd");
    std::string cat = std::string("cat") + std::to_string(i % 3);
    std::string raw = std::string("raw-") + std::to_string(i % 5);
    std::string tag = std::string("tag") + std::to_string(i % 4);
    docs.push_back(flatdoc("id", id,
                           "title_t", title,
                           "cat_s", cat,
                           "tags_ss", vecs(tag, "common"),
                           "price_i", (int64_t)(i * 7),
                           "nums_is", vec_i(i, i + 10),
                           "raw_sc", raw));
  }
  return docs;
}

std::string docId(const Doc& doc) {
  auto* id = find(doc, "id");
  assert(id != nullptr);
  return std::get<std::string>(*id);
}

void sortById(std::vector<Doc>& docs) {
  std::sort(docs.begin(), docs.end(), [](const Doc& a, const Doc& b) {
    return docId(a) < docId(b);
  });
}

void buildMergedIndex(CollectionHelper& helper) {
  helper.clear();
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(1000);
  auto docs = mergeCorpus();
  for (const auto& doc : docs) {
    auto result = helper.index(doc, UpdateMessage::COMMIT, true);
    ASSERT_TRUE(result.success);
  }
  iw->mergeSegments();
}

std::vector<Doc> allMergedDocs(CollectionHelper& helper) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main")
      .topDocs("q")
      .allQuery()
      .fields({"id", "title_t", "cat_s", "tags_ss", "price_i", "nums_is", "raw_sc"})
      .limit(-1)
      .countLimit();
  req->execute();
  EXPECT_TRUE(req->ok()) << req->toString();
  auto docs = req->getDocs();
  sortById(docs);
  return docs;
}

int64_t countTitleMatches(CollectionHelper& helper, std::string_view term) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("title_t", term).countLimit();
  req->execute();
  EXPECT_TRUE(req->ok()) << req->toString();
  return req->getMatchCount();
}

void expectSameDocs(const std::vector<Doc>& expected, const std::vector<Doc>& actual) {
  ASSERT_EQ(expected.size(), actual.size());
  for (size_t i = 0; i < expected.size(); i++) {
    EXPECT_TRUE(docEquals(expected[i], actual[i]))
      << "expected: " << docToString(expected[i]) << "\nactual: " << docToString(actual[i]);
  }
}

int mergedSegmentFileCount(CollectionHelper& helper) {
  auto iw = helper.getIndexWriter();
  auto reader = iw->snapshots.readers.getReader();
  assert(reader->segments().size() == 1);
  auto& segment = reader->segments()[0];
  std::string prefix = Postings::getIndexFileNamePrefix(segment.segInfo.seg_id,
                                                       segment.segmentCore().epoch());
  std::string sidecarPrefix = prefix + '_';

  std::vector<Directory::FileInfo> files;
  iw->dir.listFiles(files);
  int count = 0;
  for (const auto& file : files) {
    if (file.name.starts_with(prefix) && !file.name.starts_with(sidecarPrefix)) {
      count++;
    }
  }
  return count;
}

} // namespace

TEST(MergeParallelismTest, SerialAndParallelMergedContentEquivalent) {
  auto& budget = LuxirTest::luxirNode->getIndexRamBudget();
  BudgetTotalGuard guard(budget);
  CollectionHelper helper("main");

  budget.setTotalBytes(4 << 20);
  buildMergedIndex(helper);
  auto serialDocs = allMergedDocs(helper);
  int64_t serialOdd = countTitleMatches(helper, "odd");
  int64_t serialEven = countTitleMatches(helper, "even");

  budget.setTotalBytes(0);
  buildMergedIndex(helper);
  auto parallelDocs = allMergedDocs(helper);
  int64_t parallelOdd = countTitleMatches(helper, "odd");
  int64_t parallelEven = countTitleMatches(helper, "even");

  expectSameDocs(serialDocs, parallelDocs);
  EXPECT_EQ(serialOdd, parallelOdd);
  EXPECT_EQ(serialEven, parallelEven);
}

TEST(MergeParallelismTest, SmallNestedMergeUsesOneDataFile) {
  auto& budget = LuxirTest::luxirNode->getIndexRamBudget();
  BudgetTotalGuard guard(budget);
  budget.setTotalBytes(0);

  CollectionHelper helper("main");
  buildMergedIndex(helper);
  CollectionHelper::UpdateBuilder nested;
  nested.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"nested","items_nested":[{"text_w":"alpha beta","parts_nested":{"n_i":2}},{}]})", arena));
  });
  nested.commit(); ASSERT_TRUE(helper.submit(nested).success);
  helper.getIndexWriter()->mergeSegments();

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1, reader->segments().size());
  EXPECT_EQ(1, mergedSegmentFileCount(helper));
}

TEST(MergeParallelismTest, RowMapsShareOneReservationUntilMergerDestruction) {
  for (bool nested : {false, true}) {
    CollectionHelper helper(nested ? "maps_nested" : "maps_root");
    helper.getIndexWriter()->setMergeFactor(1000);
    CollectionHelper::UpdateBuilder input;
    for (auto id : {"a", "b", "c"}) {
      std::string json = "{\"id\":\"" + std::string(id) + "\"";
      if (nested && *id != 'c') json += *id == 'a' ? R"(,"items_nested":[{},{}])" : R"(,"items_nested":[{},{},{}])";
      json += '}';
      input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
    }
    input.commit(); ASSERT_TRUE(helper.submit(input).success);
    for (bool deleted : {false, true}) {
      if (deleted) {
        ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
      }
      auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
      const auto& segment = reader->segments()[0];
      std::array inputs{MergeInput{segment.segmentCoreShared(), segment.liveDocsShared(), segment.segInfo.sort}};
      for (bool fail : {false, true}) {
        if (fail && !deleted) continue;
        SCOPED_TRACE(::testing::Message() << nested << '/' << deleted << '/' << fail);
        RAMDir output;
        IndexRamBudget budget;
        StoredDictionaryRegistry dictionaries;
        bool seen = false;
        size_t bytes = deleted ? (size_t)(1 + (nested ? 5 : 0)) * sizeof(int32_t) : 0;
        Signal::listen("mergeRowMaps", [&](void* value, void*, void*) -> void* {
          seen = true;
          EXPECT_EQ(bytes, ((SegmentMerger*)value)->rowMapBytes());
          EXPECT_EQ((int64_t)bytes + ((SegmentMerger*)value)->outputReservation(), budget.reservedBytes());
          if (fail) throw std::runtime_error("row map failure");
          return nullptr;
        });
        auto unlisten = scope_guard([] { Signal::unlisten("mergeRowMaps"); });
        {
          PostingsWriter writer(output, 100, 1);
          MergeReservations reserves(budget);
          SegmentMerger merger(inputs, writer, reserves, INT64_MAX, 1, 4, *reader->schema(), dictionaries);
          if (fail) {
            EXPECT_THROW(merger.merge(), std::runtime_error);
          } else {
            merger.merge();
            EXPECT_TRUE(writer.finish());
          }
          EXPECT_TRUE(seen);
          EXPECT_EQ((int64_t)bytes + merger.outputReservation(), budget.reservedBytes());
        }
        EXPECT_EQ(0, budget.reservedBytes());
      }
    }
  }
}

TEST(MergeCostModelTest, NumericIndexBuffersScaleWithBlocksAndLeaves) {
  constexpr int64_t values = 1'000'000'000;
  int64_t blocks = NumColumnFormat::blockCount(values);
  int64_t leaves = NumColumnFormat::LeafMeta::leafCount(values);
  int64_t sidecar = NumColumnWriter::indexBufferBytes(values, false, false);
  int64_t zones = NumColumnWriter::indexBufferBytes(values, true, false);
  int64_t sums = NumColumnWriter::indexBufferBytes(values, true, true);
  EXPECT_GE(sidecar, blocks * (int64_t)(sizeof(NumBlockInfo) + sizeof(NumBlockZone)));
  EXPECT_GE(zones, sidecar + leaves * (int64_t)(sizeof(NumBlockZone) + sizeof(uint32_t)));
  EXPECT_GE(sums, zones + leaves * (int64_t)sizeof(NumColumnFormat::LeafSum));
}

TEST(MergeCostModelTest, StreamBudgetAndRangeLimitScaleWithOutputBytes) {
  constexpr uint64_t target = MergeCostModel::TARGET_FILE_BYTES;
  EXPECT_EQ(32, MergeCostModel::streamBudgetForBytes(0));
  EXPECT_EQ(32, MergeCostModel::streamBudgetForBytes(target * 31));
  EXPECT_EQ(32, MergeCostModel::streamBudgetForBytes(target * 32));
  EXPECT_EQ(33, MergeCostModel::streamBudgetForBytes(target * 33));
  EXPECT_EQ(127, MergeCostModel::streamBudgetForBytes(target * 127));
  EXPECT_EQ(128, MergeCostModel::streamBudgetForBytes(target * 128));
  EXPECT_EQ(128, MergeCostModel::streamBudgetForBytes(UINT64_MAX));

  int32_t previous = 0;
  for (uint64_t files = 0; files <= 160; files++) {
    int32_t current = MergeCostModel::streamBudgetForBytes(target * files);
    EXPECT_GE(current, previous);
    previous = current;
  }

  // Twice the ranges that can hold streams at once: the rest queue.
  EXPECT_EQ(32, MergeCostModel::maxTermRangesForStreams(32));
  EXPECT_EQ(33, MergeCostModel::maxTermRangesForStreams(33));
  EXPECT_EQ(34, MergeCostModel::maxTermRangesForStreams(34));
  EXPECT_EQ(64, MergeCostModel::maxTermRangesForStreams(64));
  EXPECT_EQ(64, MergeCostModel::maxTermRangesForStreams(256));
}
