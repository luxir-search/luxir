// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <format>
#include <map>
#include <mutex>
#include <set>
#include <string>
#include <vector>
#include "luxir/index/IndexWriter.h"
#include "luxir/reader/FieldParts.h"
#include "luxir/reader/Postings.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

constexpr int SEGMENTS = 3;
constexpr int DOCS = 40000;
constexpr int64_t VALUES = 1000000;

// What a cold request read of the field its facet counts.
struct Reads {
  int columnRounds = 0;  // rounds that asked for a column
  int pointRounds = 0;   // rounds that asked for point leaves
  uint64_t pointBytes = 0;
  bool number = false;   // the values of number_i were asked for
};

// One node over RAM, read in place or through a strict cache.
struct Index {
  LuxirNode node;
  CollectionHelper helper;

  static LuxirConfig config(bool cached) {
    LuxirConfig config;
    config.store.backend = "ram";
    if (cached) config.store.layers = {"strict"};
    return config;
  }

  explicit Index(bool cached) : node(config(cached)), helper(node, "main") {
    SchemaBuilder schema;
    auto& numeric = schema.field("number_i");
    numeric.type = api::FieldDef::FieldClass::INT;
    numeric.index = api::FieldDef::IndexMode::RANGE;
    numeric.column = true;
    schema.set(helper.collection());
    helper.getIndexWriter()->setMergeFactor(1000);
    SplitMix64 random(7);
    for (int segment = 0; segment < SEGMENTS; segment++) {
      std::vector<Doc> docs;
      for (int i = 0; i < DOCS; i++) {
        docs.push_back(flatdoc("id", std::format("d{}_{}", segment, i), "group_i", (int64_t)(random() % 5),
                               "size_i", (int64_t)(random() % 5000), "number_i", (int64_t)(random() % VALUES)));
      }
      EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  std::shared_ptr<IndexReader> reader() { return helper.getIndexWriter()->snapshots.readers.getReader(); }

  uint64_t leavesBytes() {
    uint64_t bytes = 0;
    for (auto& segment : reader()->segments()) bytes += reader()->field("number_i").at(segment)->points()->leavesBytes;
    return bytes;
  }

  std::map<std::string, std::string> run(auto&& build, Reads* reads = nullptr) {
    auto req = localReq(node.getSearchEngine());
    build(*req);
    std::shared_ptr<StrictStorageCounters> counts;
    std::mutex mutex;
    if (reads) {
      counts = node.collections().storage().find<StrictLayer>()->counters;
      counts->discardUnpinned();
      counts->observeRounds([&](auto asks) {
        std::lock_guard lock(mutex);
        bool column = false, points = false;
        for (const auto& ask : asks) {
          column |= ask.kind == PartKind::COLUMN;
          if (ask.kind != PartKind::POINTS) continue;
          points = true;
          reads->pointBytes += ask.extent.length();
        }
        reads->columnRounds += column;
        reads->pointRounds += points;
      });
      std::set<std::pair<std::string, uint64_t>> values;
      auto view = reader();
      for (auto& segment : view->segments()) {
        auto location = view->field("number_i").at(segment)->numberColumn()->blocks().location;
        values.emplace(Postings::getIndexFileName(segment.segmentCore().segmentName(), location.filenum()), location.offset());
      }
      counts->observeChecks([&, values](std::string_view file, ReadExtent extent, PartKind kind) {
        if (kind != PartKind::COLUMN || !values.contains({std::string(file), extent.offset()})) return;
        std::lock_guard lock(mutex);
        reads->number = true;
      });
    }
    req->execute(true);
    if (counts) {
      counts->observeRounds({});
      counts->observeChecks({});
    }
    EXPECT_OK(req);
    std::map<std::string, std::string> result;
    for (const auto* response : req->responses) {
      for (const auto& [name, value] : response->proto.ops) {
        std::string json;
        EXPECT_TRUE(api::write_json(*value, json));
        result[std::string(name)] += json;
      }
    }
    return result;
  }
};

} // namespace

// Counting a range facet from the points reads the directories in one round and
// the leaves its edges cut in another, whatever the number of segments, and
// never the column.
TEST(NumericReadAheadTest, RangeFacetReadsTheLeavesItsEdgesCut) {
  Index resident(false), cold(true);
  uint64_t whole = cold.leavesBytes();
  for (bool data : {false, true}) {
    // A filter with both ends within the values of a segment, and one with a single end there.
    for (int64_t end : {(int64_t)0, (int64_t)700001, 2 * VALUES}) {
      bool filtered = end != 0;
      for (int64_t gap : {VALUES / 2, VALUES / 1000}) {
        SCOPED_TRACE(std::format("data={} end={} gap={}", data, end, gap));
        auto build = [&](LocalReq& req) {
          auto& top = req.collection("main").topDocs("q");
          top.limit(0).countLimit();
          if (filtered) {
            auto& mr = top.mr();
            top.rawQuery() = qb::range(mr, "number_i", qb::valI64(mr, 200001), nullptr, nullptr, qb::valI64(mr, end));
          } else top.allQuery();
          auto& facet = top.rangeFacet("f", "number_i");
          if (data) facet.rangeData(gap);
          else facet.range(0, VALUES, gap);
        };
        Reads reads;
        auto want = resident.run(build);
        auto got = cold.run(build, &reads);
        ASSERT_FALSE(want.empty());
        EXPECT_EQ(want, got);
        EXPECT_FALSE(reads.number);
        EXPECT_EQ(0, reads.columnRounds);
        EXPECT_EQ(1, reads.pointRounds);
        // One cut in a segment; the ends of a filter cut more of these small ones.
        if (gap == VALUES / 2 && !filtered) {
          EXPECT_LT(reads.pointBytes, whole);
        }
      }
    }
  }
}

// The column of a facet counted from it is read in one round over the segments.
TEST(NumericReadAheadTest, FacetColumnIsReadInOneRound) {
  Index resident(false), cold(true);
  for (bool range : {false, true}) {
    SCOPED_TRACE(range);
    auto build = [&](LocalReq& req) {
      auto& root = req.collection("main");
      if (range) root.rangeFacet("f", "group_i").range(0, 5, 1);
      else root.facet("f", "group_i");
    };
    Reads reads;
    auto want = resident.run(build);
    ASSERT_FALSE(want.empty());
    EXPECT_EQ(want, cold.run(build, &reads));
    EXPECT_GE(1, reads.columnRounds);
  }
}

} // namespace luxir::test
