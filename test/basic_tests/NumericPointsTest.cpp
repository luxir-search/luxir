// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <set>

#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/NumericPoints.h"
#include "luxir/search/IndexReader.h"
#include "luxir/store/CacheCore.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

// Raw, packed, fitted, constant, sparse and floating-point columns.
const std::vector<std::string> fields = {"raw_i", "small_i", "ramp_i", "const_i", "sparse_i", "price_d"};
constexpr int docsPerSegment = 20000;
constexpr int segments = 3;
const std::vector<int> hits = {5, 4100, 9000, 9001, 18000, 19999};

using Interval = std::pair<uint64_t, uint64_t>;
using Intervals = std::map<std::string, std::vector<Interval>>; // File name to sorted disjoint intervals.
using Files = std::multiset<std::vector<Interval>>; // The same, without file identity.

auto rows(const std::vector<Doc>& docs) {
  std::vector<std::map<std::string, FieldVal>> result;
  for (const auto& doc : docs) {
    auto& row = result.emplace_back();
    for (const auto& field : doc) row.emplace(field.name, field.val);
  }
  return result;
}

void unite(Intervals& ranges) {
  for (auto& [file, parts] : ranges) {
    std::ranges::sort(parts);
    size_t out = 0;
    for (auto [start, end] : parts) {
      if (out && start <= parts[out - 1].second) parts[out - 1].second = std::max(parts[out - 1].second, end);
      else parts[out++] = {start, end};
    }
    parts.resize(out);
  }
}

Files files(const Intervals& ranges) {
  Files result;
  for (const auto& [file, parts] : ranges) result.insert(parts);
  return result;
}

// Each read lies inside a window of some file; a window made resident by an earlier read is skipped.
bool within(const Files& reads, const Intervals& windows) {
  std::vector<Interval> all;
  for (const auto& [file, parts] : windows) all.insert(all.end(), parts.begin(), parts.end());
  for (const auto& parts : reads) {
    for (auto [start, end] : parts) {
      if (!std::ranges::any_of(all, [&](Interval w) { return start >= w.first && end <= w.second; })) return false;
    }
  }
  return true;
}

// The column reads the cache's rounds submit: united value windows per file, and index extents.
struct RoundReads {
  std::mutex mutex;
  std::map<const void*, std::vector<Interval>> values;
  std::set<Interval> index;

  explicit RoundReads(StrictStorageCounters& counts) {
    counts.observeRounds([this](std::span<const cache::CacheRead> reads) {
      std::lock_guard lock(mutex);
      for (const auto& read : reads) {
        auto extent = read.extent;
        if (read.kind == PartKind::COLUMN) values[read.file.get()].emplace_back(extent.offset(), extent.end());
        if (read.kind == PartKind::COLUMN_INDEX) index.emplace(extent.offset(), extent.length());
      }
    });
  }
  Files columns() {
    std::lock_guard lock(mutex);
    Intervals named;
    for (const auto& [file, parts] : values) named[std::to_string((uintptr_t)file)] = parts;
    unite(named);
    return files(named);
  }
};

class NumericPointsTest : public ::testing::TestWithParam<bool> {
protected:
  static inline std::unique_ptr<CollectionHelper> helper;
  std::shared_ptr<Directory> source;
  CommitSnapshot snapshot;
  std::shared_ptr<IndexReader> direct;

  static void SetUpTestSuite() {
    helper = std::make_unique<CollectionHelper>("numeric_points");
    helper->clear();
    helper->getIndexWriter()->setMergeFactor(segments + 2);
    SplitMix64 rng(17);
    for (int segment = 0; segment < segments; ++segment) {
      std::vector<Doc> docs;
      for (int doc = 0; doc < docsPerSegment; ++doc) {
        bool hit = std::ranges::binary_search(hits, doc);
        auto row = flatdoc("id", std::format("{}-{}", segment, doc), "body_w", hit ? "needle" : "filler",
                           "raw_i", (int64_t)rng(), "small_i", (int64_t)(rng() % 1000),
                           "ramp_i", (int64_t)(3 * doc + rng() % 4), "const_i", (int64_t)42,
                           "price_d", 0.5 * doc + segment);
        if (doc % 3 != 1) row.emplace_back("sparse_i", (int64_t)(rng() % 100000));
        docs.push_back(std::move(row));
      }
      ASSERT_TRUE(helper->indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
  static void TearDownTestSuite() { helper.reset(); }

  void SetUp() override {
    auto writer = helper->getIndexWriter();
    snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    source = std::shared_ptr<Directory>(writer, &writer->dir);
    direct = std::make_shared<IndexReader>(*source, snapshot);
    ASSERT_EQ((size_t)segments, direct->segments().size());
  }

  std::shared_ptr<StrictStorageCounters> cache(bool headroom = false) {
    auto old = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = old; });
    return std::make_shared<StrictStorageCounters>(minCacheChunk(), 1.0, headroom);
  }

  LocalReqHandle query(const std::shared_ptr<IndexReader>& reader, const std::vector<std::string>& names = fields,
                       uint64_t pinLimit = 0, bool force = false) {
    auto req = localReq(helper->getSearchEngine());
    req->reader = reader;
    req->testForceNumericPoints = force;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    req->topDocs().matchQuery("body_w", "needle").fields(std::span<const std::string>(names)).limit(segments * (int)hits.size());
    req->execute(-2);
    EXPECT_OK(req);
    return req;
  }

  static std::string fileName(SegmentCore& core, field_parts::Slice slice) {
    return Postings::getIndexFileName(core.segmentName(), slice.location.filenum());
  }

  // The bytes holding each hit's value, from the direct reader's block descriptors.
  Intervals windows(const std::vector<std::string>& names, int onlyHit = -1) {
    Intervals result;
    TestReadScope scope;
    for (auto& segment : direct->segments()) {
      auto& postings = segment.postingsReader();
      for (const auto& name : names) {
        const auto& field = *postings.fieldInfo(name);
        IntColReader column(postings, field);
        auto location = field.numberColumn()->location.offset();
        for (int doc : hits) {
          if (onlyHit >= 0 && doc != onlyHit) continue;
          int32_t rank = column.docsReader().rankOf(doc);
          if (rank < 0) continue;
          auto info = column.blockInfo(rank / 4096);
          uint64_t within = rank % 4096, start, end;
          if (info.bits() > 57) {
            start = info.payloadOffset() + within * 8;
            end = start + 8;
          } else if (info.bits()) {
            start = info.payloadOffset() + within * info.bits() / 8;
            end = info.payloadOffset() + ((within + 1) * info.bits() + 7) / 8;
          } else {
            continue;
          }
          result[fileName(postings.core(), field.numberColumn()->blocks())].emplace_back(location + start,
                                                                                        location + end);
        }
      }
    }
    unite(result);
    return result;
  }

  std::set<Interval> directories(const std::vector<std::string>& names) {
    std::set<Interval> result;
    for (auto& segment : direct->segments()) {
      for (const auto& name : names) {
        const auto& field = *segment.postingsReader().fieldInfo(name);
        uint64_t descriptors = (field.numValues + 4095) / 4096 * sizeof(NumBlockInfo);
        result.emplace(field.numberColumn()->index().location.offset(), descriptors);
      }
    }
    return result;
  }
};

TEST_P(NumericPointsTest, ColdPageReadsHitValuesInTwoWaves) {
  auto expected = rows(query(direct)->getAllDocs());
  ASSERT_EQ((size_t)segments * hits.size(), expected.size());
  {
    TestReadScope scope;
    for (auto& segment : direct->segments()) {
      auto& postings = segment.postingsReader();
      ASSERT_LT(postings.fieldInfo("sparse_i")->docsWithField, postings.maxDoc());
      IntColReader raw(postings, *postings.fieldInfo("raw_i"));
      IntColReader fixed(postings, *postings.fieldInfo("const_i"));
      ASSERT_EQ(64, raw.blockInfo(0).bits());
      ASSERT_EQ(0, fixed.blockInfo(0).bits());
    }
  }
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    std::atomic<int> waves = 0;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    auto clear = scope_guard([&] {
      Signal::unlisten("retrievalReadWave");
      counts->observeRounds({});
    });
    RoundReads reads(*counts);
    EXPECT_EQ(expected, rows(query(cached)->getAllDocs()));
    // Directories and the sparse bitmap, then the values of every hit segment together.
    EXPECT_EQ(2, waves.load());
    auto columns = reads.columns();
    EXPECT_TRUE(within(columns, windows(fields)));
    EXPECT_EQ((size_t)segments, columns.size());
    auto expectedDirectories = directories(fields);
    EXPECT_FALSE(reads.index.empty());
    EXPECT_TRUE(std::ranges::includes(expectedDirectories, reads.index));
    auto before = counts->sourceReads();
    EXPECT_EQ(expected, rows(query(cached)->getAllDocs()));
    EXPECT_EQ(expected, rows(query(cached, fields, 0, true)->getAllDocs()));
    EXPECT_EQ(before, counts->sourceReads());
    EXPECT_EQ(2, waves.load());
  }
}

TEST_P(NumericPointsTest, PinLimitedRequestReadsExactWindows) {
  // Room for the ranking and a chunk per value window, below the whole value columns.
  uint64_t ranking;
  {
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    ranking = query(std::make_shared<IndexReader>(dir, snapshot), {"_score_"})->readPinnedPeak();
  }
  const uint64_t cap = ranking + 48 * minCacheChunk();
  ASSERT_GT(segments * direct->segments().front().postingsReader().fieldInfo("raw_i")->numberColumn()->blocksBytes,
            cap - ranking);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  std::vector<std::string> names = {"raw_i", "sparse_i"};
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  RoundReads reads(*counts);
  auto limited = query(cached, names, cap);
  EXPECT_LE(limited->readPinnedPeak(), cap);
  EXPECT_EQ(rows(query(direct, names)->getAllDocs()), rows(limited->getAllDocs()));
  EXPECT_EQ(files(windows(names)), reads.columns());
  EXPECT_EQ(directories(names), reads.index);
  // Warm, the limited request still takes its values through exact rounds.
  auto warm = query(cached, names, cap);
  EXPECT_LE(warm->readPinnedPeak(), cap);
  EXPECT_EQ(rows(limited->getAllDocs()), rows(warm->getAllDocs()));
}

TEST_P(NumericPointsTest, ResidentColumnsAndALateHole) {
  std::vector<std::string> names = {"raw_i"};
  auto expected = rows(query(direct, names)->getAllDocs());
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    query(cached, {"id"});
    uint64_t chunk = minCacheChunk();
    Intervals late = windows(names, hits[4]);
    {
      // Every value except the chunk that holds a late hit of each segment.
      TestReadScope warm;
      for (auto& segment : cached->segments()) {
        auto& core = segment.segmentCore();
        const auto& field = *segment.postingsReader().fieldInfo("raw_i");
        const auto& column = *field.numberColumn();
        auto blocks = column.blocks();
        auto [start, end] = late.at(fileName(core, blocks)).front();
        uint64_t hole = start / chunk * chunk;
        ASSERT_EQ(hole, (end - 1) / chunk * chunk);
        ASSERT_GT(hole, blocks.location.offset() + kReadViewSlack);
        auto before = hole - blocks.location.offset() - kReadViewSlack;
        core.slice(blocks.subSlice(0, before), PartKind::COLUMN);
        if (hole + chunk < blocks.end().offset()) {
          core.slice(blocks.subSlice(hole + chunk - blocks.location.offset(),
                                     blocks.end().offset() - hole - chunk), PartKind::COLUMN);
        }
        core.slice(column.index(), PartKind::COLUMN_INDEX);
      }
    }
    std::atomic<int> waves = 0;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    auto clear = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
    auto reads = counts->sourceReads();
    EXPECT_EQ(expected, rows(query(cached, names)->getAllDocs()));
    EXPECT_EQ(1, waves.load());
    EXPECT_EQ(reads + segments, counts->sourceReads());
    // Now the whole column is resident and binds once.
    reads = counts->sourceReads();
    EXPECT_EQ(expected, rows(query(cached, names)->getAllDocs()));
    EXPECT_EQ(expected, rows(query(cached, names, 0, true)->getAllDocs()));
    EXPECT_EQ(reads, counts->sourceReads());
    EXPECT_EQ(1, waves.load());
  }
}

INSTANTIATE_TEST_SUITE_P(Engines, NumericPointsTest, ::testing::Bool(),
    [](const auto& info) { return info.param ? "Production" : "Reference"; });

} // namespace
} // namespace luxir::test
