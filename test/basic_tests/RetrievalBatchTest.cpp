// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <set>

#include "luxir/index/OrdColWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/search/RetrievalBatch.h"
#include "luxir/store/CacheCore.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

constexpr uint64_t CHUNK = 4096;

class CountingDirectory : public DelegatingDirectory {
public:
  std::map<std::string, std::shared_ptr<CountingReadSource>> sources;

  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    auto& counted = sources[std::string(name)];
    if (!counted) counted = std::make_shared<CountingReadSource>(std::move(source));
    return counted;
  }

  uint64_t calls() const {
    uint64_t total = 0;
    for (const auto& [name, source] : sources) total += source->snapshot().calls;
    return total;
  }
};

class MixedDirectory : public StrictDirectory {
  std::string directPrefix;
public:
  MixedDirectory(std::shared_ptr<Directory> source, std::shared_ptr<StrictStorageCounters> counts,
                 std::string directPrefix)
      : StrictDirectory(std::move(source), std::move(counts), StrictWholeFiles::DENY),
        directPrefix(std::move(directPrefix)) {}

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
    if (!directPrefix.empty() && name.starts_with(directPrefix)) return delegate->openFile(name, options);
    return StrictDirectory::openFile(name, options);
  }
};

class RetrievalBatchTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> cache() {
    auto old = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = old; });
    return std::make_shared<StrictStorageCounters>(CHUNK, 1.0);
  }
};

auto rows(const std::vector<Doc>& docs) {
  std::vector<std::map<std::string, FieldVal>> result;
  for (const auto& doc : docs) {
    auto& row = result.emplace_back();
    for (const auto& field : doc) row.emplace(field.name, field.val);
  }
  return result;
}

CommitSnapshot reopenSnapshot(IndexWriter& writer) {
  auto snapshot = *writer.snapshots.snapshot();
  snapshot.openCores.clear();
  return snapshot;
}

std::shared_ptr<Directory> sourceDirectory(const std::shared_ptr<IndexWriter>& writer) {
  return std::shared_ptr<Directory>(writer, &writer->dir);
}

TEST_P(RetrievalBatchTest, SuppliedOffsetsAndOrdinalParity) {
  CollectionHelper helper;
  auto saved = TextWriter::setRunSplitBytesForTests(0);
  auto restore = scope_guard([&] { TextWriter::setRunSplitBytesForTests(saved); });
  std::string small, large;
  for (int i = 0; i < 112000; i++) {
    auto term = std::format("t{:06}abcdefghijkl ", i);
    if (i < 67) small += term;
    large += term;
  }
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "small_w", small, "large_w", large),
                               flatdoc("id", "b", "small_w", small, "large_w", large)},
                              UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  IndexReader direct(*source, snapshot);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  IndexReader cached(dir, snapshot);
  auto req = localReq(helper.getSearchEngine());
  MemPool pool;
  auto& directReader = direct.segments()[0].postingsReader();
  auto& cachedReader = cached.segments()[0].postingsReader();

  for (std::string_view name : {"id", "small_w", "large_w"}) {
    SCOPED_TRACE(name);
    const auto& field = *cachedReader.fieldInfo(name);
    const auto& oracle = *directReader.fieldInfo(name);
    auto total = (int32_t)field.indexedTotals().numTerms;
    auto table = field.termBlockOffsets();
    ASSERT_EQ(name == "id", table.bytes == 0);
    ASSERT_EQ(name == "large_w", table.bytes > 8192);
    if (name != "id") {
      ASSERT_GT(field.terms()->runs.size(), 1u);
    }
    TermsEnum whole(pool, directReader, oracle);
    TermsEnum exact(pool, cachedReader, field, TermsEnum::Exact());
    std::vector<int32_t> ords = {total - 1, 0, 1, 0, total - 1};
    if (total > 32) ords.insert(ords.end(), {31, 32, 33, 32, total / 2, total - 2});
    for (auto& run : field.terms()->runs.subspan(0, std::min<size_t>(3, field.terms()->runs.size()))) {
      if (run.firstTermOrd) ords.insert(ords.end(), {run.firstTermOrd - 1, run.firstTermOrd});
    }

    using Window = std::pair<uint64_t, uint64_t>;
    std::set<Window> windows;
    bool shifted = false;
    auto width = field_parts::Terms::blockOffsetWidth(field.terms()->dictionaryBytes, field.termBlockCount());
    if (name == "large_w") {
      for (int32_t ord : ords) {
        auto block = exact.blockForOrd(ord).ordinal;
        uint64_t begin = (uint64_t)block * width;
        uint64_t end = (uint64_t)std::min(block + 2, field.termBlockCount()) * width;
        shifted |= begin % 8 != 0;
        windows.emplace(table.location.offset() + begin / 8, (end + 7) / 8 - begin / 8);
      }
    }
    std::set<Window> askedOffsets;
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      for (const auto& read : reads) if (read.kind == PartKind::TERM_OFFSETS) {
        askedOffsets.emplace(read.extent.offset(), read.extent.length());
      }
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });

    RetrievalBatch batch(*req);
    RetrievalBatch::Dictionary dictionary(batch, pool, cachedReader, field);
    std::vector<std::string_view> values(ords.size());
    auto copy = +[](std::string_view value, std::pmr::memory_resource& mr) {
      return api::build::arenaStr(mr, value);
    };
    for (size_t i = 0; i < ords.size(); i++) {
      if (dictionary.seekOrd(ords[i])) values[i] = copy(dictionary.term(), req->mr);
      else batch.defer(dictionary, ords[i], {&values[i], &req->mr, copy});
    }
    batch.finish(dictionary);
    batch.resolve();
    for (size_t i = 0; i < ords.size(); i++) {
      whole.seekOrd(ords[i]);
      EXPECT_EQ(ords[i], whole.ord());
      EXPECT_EQ((std::string_view)whole.term(), values[i]);
    }

    if (name == "id") {
      EXPECT_TRUE(askedOffsets.empty());
    }
    if (name == "large_w") {
      EXPECT_TRUE(shifted);
      EXPECT_EQ(windows, askedOffsets);
      auto last = field.termBlockCount() - 1;
      uint64_t startBit = exact.offsetBit(last);
      auto [start, bytes] = exact.offsetWindow(last, startBit);
      EXPECT_EQ(startBit / 8, start);
      EXPECT_EQ((startBit % 8 + width + 7) / 8, bytes);
    }

    auto blocks = field.terms()->dictionaryBlocks();
    auto blockPart = cachedReader.core().part(blocks, PartKind::TERM_BLOCKS);
    auto offsetPart = cachedReader.core().part(table, PartKind::TERM_OFFSETS);
    auto allOffsets = directReader.core().slice(table, PartKind::TERM_OFFSETS);
    for (int32_t ord : ords) {
      auto block = exact.blockForOrd(ord);
      auto bit = exact.offsetBit(block.ordinal);
      auto [offsetStart, offsetBytes] = exact.offsetWindow(block.ordinal, bit);
      auto offsets = req->readScope.pin(offsetPart.subrange(offsetStart, offsetBytes));
      auto [start, bytes] = exact.blockExtent(block.ordinal, offsets.data(), bit % 8);
      EXPECT_EQ(whole.blockPart(block.ordinal).slice, blocks.subSlice(start, bytes));
      EXPECT_EQ(std::pair(start, bytes), exact.blockExtent(block.ordinal, allOffsets.data(), bit));
      exact.bindBlock(block, req->readScope.pin(blockPart.subrange(start, bytes)));
      ASSERT_TRUE(exact.seekOrdInBoundBlock(ord));
      whole.seekOrd(ord);
      EXPECT_EQ((std::string_view)whole.term(), (std::string_view)exact.term());
    }
    if (total > 32) {
      std::array<char, 32> corrupt{};
      EXPECT_THROW(exact.blockExtent(0, corrupt.data(), 0), SegmentCorruptError);
      auto invalid = [&](uint64_t first, uint64_t second) {
        std::vector<char> data;
        LinearPack::Writer writer(data, width);
        writer.append(first);
        writer.append(second);
        writer.finish();
        EXPECT_THROW(exact.blockExtent(0, data.data(), 0), SegmentCorruptError);
      };
      invalid(1, 2);
      if (field.terms()->dictionaryBytes > Postings::MAX_TERM_BLOCK_BYTES) {
        invalid(0, Postings::MAX_TERM_BLOCK_BYTES + 1);
      }
    }
  }
}

TEST_P(RetrievalBatchTest, ColdIdsAcrossSegments) {
  using Ask = std::tuple<PartKind, uint64_t, uint64_t>;
  using Wave = std::multiset<Ask>;
  auto ask = [](PartKind kind, field_parts::Slice slice) {
    return Ask(kind, slice.location.offset(), slice.bytes);
  };
  for (bool predicted : {false, true}) {
    SCOPED_TRACE(predicted);
    LuxirNode node;
    CollectionHelper helper(node);
    helper.getIndexWriter()->setMergeFactor(100);
    SplitMix64 rng(42);
    constexpr int hit = 1305;
    for (int segment = 0; segment < 10; segment++) {
      std::vector<std::string> ids;
      int numDocs = predicted ? 12288 : 4096;
      for (int i = 0; i < numDocs; i++) {
        ids.push_back(std::format("{:016x}{:016x}{:016x}{:016x}{:02x}{:04x}", rng(), rng(), rng(), rng(), segment, i));
      }
      if (predicted) std::ranges::sort(ids);
      std::vector<Doc> docs;
      // Keep the ID prediction metadata away from the catalog's final chunk.
      for (int i = 0; i < numDocs; i++) {
        docs.push_back(flatdoc("id", ids[i], "body_w", i == hit ? "needle" : "filler",
                              "tail_i", (int64_t)rng()));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      int n = segment + 1;
      if (n != 1 && n != 2 && n != 10) continue;
      SCOPED_TRACE(n);

      auto writer = helper.getIndexWriter();
      auto snapshot = reopenSnapshot(*writer);
      auto sources = std::make_shared<CountingDirectory>(sourceDirectory(writer));
      auto counts = cache();
      auto direct = std::make_shared<IndexReader>(*sources, snapshot);
      StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      ASSERT_EQ((size_t)n, cached->segments().size());

      std::atomic<int> batches = 0;
      std::atomic<int> waves = 0;
      std::vector<Wave> submitted;
      Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { ++batches; return nullptr; });
      Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        if (!batches.load() || reads.empty()) return;
        auto& round = submitted.emplace_back();
        for (const auto& read : reads) round.emplace(read.kind, read.extent.offset(), read.extent.length());
      });
      auto clear = scope_guard([&] {
        counts->observeRounds({});
        Signal::unlisten("retrievalBatch");
        Signal::unlisten("retrievalReadWave");
      });

      struct DictionaryParts {
        field_parts::Slice blocks, offsets, selected, trie;
        std::string file;
      };
      std::vector<DictionaryParts> dictionaries;
      std::multiset<Wave> expectedEager;
      Wave first, second;
      {
        TestReadScope reads;
        for (int i = 0; i < n; i++) {
          auto& postings = direct->segments()[i].postingsReader();
          const auto& field = *postings.fieldInfo("id");
          const auto* ordColumn = field.ordColumn();
          EXPECT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, ordColumn->mode);
          auto column = predicted ? field.ordBlockMetadata(postings.maxDoc()) : ordColumn->values();
          ASSERT_TRUE(column.bytes);
          if (predicted) {
            EXPECT_EQ(0u, ordColumn->values().bytes);
          }
          OrdColReader ords(postings, field);
          MemPool pool;
          TermsEnum terms(pool, postings, field);
          auto blocks = field.terms()->dictionaryBlocks();
          auto offsets = field.termBlockOffsets();
          auto selected = terms.blockPart(terms.blockForOrd(ords.ordAt(hit) - 1).ordinal).slice;
          auto name = Postings::getIndexFileName(postings.core().segmentName(), blocks.location.filenum());
          dictionaries.push_back({blocks, offsets, selected, field.termTrie(), name});

          // Seed one offset table at 2 segments and its block as well at 10.
          bool warmOffsets = n > 1 && i == 0;
          bool warmBlock = n == 10 && i == 0;
          auto& core = cached->segments()[i].segmentCore();
          if (warmOffsets) core.slice(offsets, PartKind::TERM_OFFSETS);
          if (warmBlock) core.slice(selected, PartKind::TERM_BLOCKS);
          Wave eager{ask(predicted ? PartKind::COLUMN_INDEX : PartKind::COLUMN, column)};
          if (predicted && !warmOffsets) eager.insert(ask(PartKind::TERM_OFFSETS, offsets));
          expectedEager.insert(std::move(eager));
          if (!predicted && !warmOffsets) {
            first.insert(ask(PartKind::TERM_OFFSETS, offsets));
            second.insert(ask(PartKind::TERM_BLOCKS, selected));
          } else if (!warmBlock) {
            first.insert(ask(PartKind::TERM_BLOCKS, selected));
          }
        }
      }

      auto query = [&](const std::shared_ptr<IndexReader>& reader, int parallel) {
        auto req = localReq(helper.getSearchEngine());
        req->reader = reader;
        req->topDocs().matchQuery("body_w", "needle").getScores().fields({"id"}).limit(10);
        req->execute(parallel);
        EXPECT_OK(req);
        return rows(req->getAllDocs());
      };
      auto expected = query(direct, -2);
      ASSERT_EQ((size_t)n, expected.size());
      EXPECT_EQ(0, batches.load());

      std::map<std::string, size_t> startReads;
      for (const auto& [name, file] : sources->sources) startReads[name] = file->snapshot().submissions.size();
      EXPECT_EQ(expected, query(cached, n == 10 ? -1 : -2));
      EXPECT_EQ(1, batches.load());
      ASSERT_EQ((size_t)n + !first.empty() + !second.empty(), submitted.size());
      EXPECT_EQ(expectedEager, (std::multiset<Wave>(submitted.begin(), submitted.begin() + n)));
      if (!first.empty()) {
        EXPECT_EQ(first, submitted[n]);
      }
      if (!second.empty()) {
        EXPECT_EQ(second, submitted.back());
      }
      int coldWaves = waves.load();
      auto coldCalls = sources->calls();
      auto coldSubmissions = submitted.size();
      EXPECT_EQ(expected, query(cached, -2));
      EXPECT_EQ(coldCalls, sources->calls());
      EXPECT_EQ(coldWaves, waves.load());
      EXPECT_EQ(coldSubmissions, submitted.size());

      for (const auto& [blocks, offsets, selected, trie, name] : dictionaries) {
        auto asks = counts->fileStats(name).parts;
        EXPECT_FALSE(asks.contains({trie.location.offset(), trie.bytes}));
        EXPECT_TRUE(asks.contains({selected.location.offset(), selected.bytes}));
        for (auto [offset, bytes] : asks) {
          if (bytes && offset >= blocks.location.offset() && offset + bytes <= blocks.end().offset()) {
            EXPECT_EQ(offset, selected.location.offset());
            EXPECT_EQ(bytes, selected.bytes);
          }
        }

        uint64_t dictionaryBytes = 0;
        auto file = sources->sources.at(name)->snapshot();
        for (const auto& op : std::span(file.submissions).subspan(startReads[name])) {
          uint64_t lo = std::max(op.offset, blocks.location.offset());
          uint64_t hi = std::min(op.offset + op.length, blocks.end().offset());
          if (lo < hi) dictionaryBytes += hi - lo;
        }
        EXPECT_LE(dictionaryBytes, selected.bytes + 4 * CHUNK + kReadViewSlack);
        EXPECT_LT(dictionaryBytes, blocks.bytes);
      }
    }
  }
}

TEST_P(RetrievalBatchTest, WholeDictionaryPageAcrossTermRuns) {
  CollectionHelper helper;
  std::vector<int> order = {66, 35, 33, 33, 0, 1, 0, 65, 66, 31, 32};
  std::vector<Doc> docs;
  auto add = [&](int ord, const char* body) {
    docs.push_back(flatdoc("id", std::to_string(docs.size()), "body_w", body,
                          "value_s", std::format("value-{:02}", ord)));
  };
  for (int ord : order) add(ord, "needle");
  for (int ord = 0; ord < 67; ++ord) add(ord, "filler");
  {
    auto saved = TextWriter::setRunSplitBytesForTests(0);
    auto restore = scope_guard([&] { TextWriter::setRunSplitBytesForTests(saved); });
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  const auto& field = *direct->segments().front().postingsReader().fieldInfo("value_s");
  ASSERT_GT(field.terms()->runs.size(), 1u);
  ASSERT_EQ(3, field.indexedTotals().numTerms - field.terms()->runs.back().firstTermOrd);
  ASSERT_LE(field.terms()->dictionaryBytes + field.termBlockOffsets().bytes, 64 * 1024u);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto query = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({"value_s"}).limit((int)order.size());
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(order.size(), expected.size());
  for (size_t i = 0; i < order.size(); ++i) {
    EXPECT_EQ(rows({flatdoc("value_s", std::format("value-{:02}", order[i]))}).front(), expected[i]);
  }
  EXPECT_EQ(expected, query(cached));
  auto reads = counts->sourceReads();
  EXPECT_EQ(expected, query(cached));
  EXPECT_EQ(reads, counts->sourceReads());
}

bool indexSmallIds(CollectionHelper& helper, bool predicted) {
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(predicted ? Format::PREDICTED : Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(42);
  std::vector<Doc> docs;
  for (int i = 0; i < 2048; ++i) {
    docs.push_back(flatdoc("id", std::format("{:04}-{:016x}{:x}", i, rng(), i % 16), "body_w",
                          i % 320 == 128 ? "needle" : "filler", "tail_i", (int64_t)rng()));
  }
  return helper.indexAll(docs, UpdateMessage::COMMIT).success;
}

TEST_P(RetrievalBatchTest, WholeDictionaryTypedWaves) {
  using Ask = std::tuple<PartKind, uint64_t, uint64_t>;
  using Wave = std::multiset<Ask>;
  auto ask = [](PartKind kind, field_parts::Slice slice) {
    return Ask(kind, slice.location.offset(), slice.bytes);
  };
  for (bool predicted : {false, true}) {
    SCOPED_TRACE(predicted);
    LuxirNode node;
    CollectionHelper helper(node);
    ASSERT_TRUE(indexSmallIds(helper, predicted));
    auto writer = helper.getIndexWriter();
    auto snapshot = reopenSnapshot(*writer);
    auto source = sourceDirectory(writer);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto& postings = direct->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo("id");
    const auto* ordColumn = field.ordColumn();
    ASSERT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, ordColumn->mode);
    ASSERT_EQ(postings.maxDoc(), field.docsWithField);
    if (predicted) { ASSERT_EQ(0u, ordColumn->values().bytes); }
    auto blocks = field.terms()->dictionaryBlocks();
    auto offsets = field.termBlockOffsets();
    ASSERT_GT(blocks.bytes, 4 * CHUNK);
    ASSERT_LE(blocks.bytes + offsets.bytes, 64 * 1024u);
    auto column = predicted ? field.ordBlockMetadata(postings.maxDoc()) : ordColumn->values();
    // Seeding offsets and reading the ordinal column must touch different chunks.
    ASSERT_LT((offsets.end().offset() + kReadViewSlack - 1) / CHUNK, column.location.offset() / CHUNK);
    auto columnKind = predicted ? PartKind::COLUMN_INDEX : PartKind::COLUMN;
    auto query = [&](const std::shared_ptr<IndexReader>& reader) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = reader;
      req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(10);
      req->execute(-2);
      EXPECT_OK(req);
      return rows(req->getAllDocs());
    };
    auto expected = query(direct);
    ASSERT_EQ(6u, expected.size());
    for (bool warmOffsets : {false, true}) {
      SCOPED_TRACE(warmOffsets);
      auto counts = cache();
      StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(dir, snapshot);
      if (warmOffsets) {
        TestReadScope reads;
        cached->segments().front().segmentCore().slice(offsets, PartKind::TERM_OFFSETS);
      }
      bool retrieving = false;
      int waves = 0;
      std::vector<Wave> submitted;
      Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { retrieving = true; return nullptr; });
      Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        if (!retrieving || reads.empty()) return;
        auto& round = submitted.emplace_back();
        for (const auto& read : reads) round.emplace(read.kind, read.extent.offset(), read.extent.length());
      });
      auto clear = scope_guard([&] {
        counts->observeRounds({});
        Signal::unlisten("retrievalBatch");
        Signal::unlisten("retrievalReadWave");
      });
      EXPECT_EQ(expected, query(cached));
      Wave dictionary{ask(PartKind::TERM_BLOCKS, blocks)};
      if (!warmOffsets) dictionary.insert(ask(PartKind::TERM_OFFSETS, offsets));
      Wave ordinals{ask(columnKind, column)};
      std::vector<Wave> expectedWaves;
      if (predicted) {
        dictionary.merge(ordinals);
      } else {
        expectedWaves.push_back(std::move(ordinals));
      }
      expectedWaves.push_back(std::move(dictionary));
      EXPECT_EQ(expectedWaves, submitted);
      EXPECT_EQ(1, waves);
      auto reads = counts->sourceReads();
      EXPECT_EQ(expected, query(cached));
      EXPECT_EQ(reads, counts->sourceReads());
      EXPECT_EQ(expectedWaves, submitted);
      EXPECT_EQ(1, waves);
    }
  }
}

TEST_P(RetrievalBatchTest, FinitePinLimitUsesExactBlocks) {
  CollectionHelper helper;
  ASSERT_TRUE(indexSmallIds(helper, false));
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  constexpr uint64_t cap = 24 * 1024;
  auto& postings = direct->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("id");
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsetTable = field.termBlockOffsets();
  ASSERT_GT(blocks.bytes, cap);
  ASSERT_LE(blocks.bytes + offsetTable.bytes, 64 * 1024u);
  auto file = Postings::getIndexFileName(postings.core().segmentName(), blocks.location.filenum());
  auto askedWhole = [&] {
    return counts->fileStats(file).parts.contains({blocks.location.offset(), blocks.bytes});
  };
  auto request = [&](const std::shared_ptr<IndexReader>& reader, uint64_t limit) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->setReadPinLimit(limit);
    req->topDocs().matchQuery("body_w", "needle").limit(2).fields({"id"});
    req->execute(-2);
    EXPECT_OK(req);
    if (limit) { EXPECT_LE(req->readPinnedPeak(), limit); }
    return rows(req->getAllDocs());
  };

  auto expected = request(direct, 0);
  ASSERT_EQ(2u, expected.size());
  int wholeReads = 0;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (const auto& read : reads) {
      if (read.kind == PartKind::TERM_BLOCKS && read.extent.offset() == blocks.location.offset()
          && read.extent.length() == blocks.bytes) ++wholeReads;
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  EXPECT_EQ(expected, request(cached, cap));
  EXPECT_FALSE(askedWhole());
  EXPECT_EQ(0, wholeReads);
  EXPECT_EQ(expected, request(cached, 0));
  EXPECT_TRUE(askedWhole());
  EXPECT_EQ(1, wholeReads);
  auto reads = counts->sourceReads();
  EXPECT_EQ(expected, request(cached, cap));
  EXPECT_EQ(reads, counts->sourceReads());
}

TEST_P(RetrievalBatchTest, MixedStreamedRepeatedOwnersWithArrayAndMissing) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  auto& tags = schema.field("tags");
  tags.type = api::FieldDef::FieldClass::STRING;
  tags.multi = api::FieldDef::MultiMode::ARRAY;
  tags.column = true;
  schema.set(helper.collection());
  for (auto json : {R"({"id":"a","code_s":"","tags":["z","a","z"],"items_nested":[{"child_i":1},{"child_i":2}]})",
                    R"({"id":"b","items_nested":[{"child_i":1},{"child_i":2}]})",
                    R"({"id":"c","code_s":"","tags":["m-b","m-a","m-b"],"items_nested":[{"child_i":1},{"child_i":2}]})"}) {
    CollectionHelper::UpdateBuilder input;
    input.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
    if (std::string_view(json).starts_with(R"({"id":"c")")) {
      for (int i = 0; i < 2048; ++i) {
        input.add(flatdoc("id", std::format("pad-{:04}", i),
                          "tags", vecs(std::format("{}{:016x}", i < 1024 ? 'a' : 'z', (uint64_t)i * 96446251))));
      }
    }
    input.commit();
    ASSERT_TRUE(helper.submit(input).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(3u, direct->segments().size());
  auto& first = direct->segments()[0].segmentCore();
  auto counts = cache();
  MixedDirectory dir(source, counts, Postings::getIndexFileNamePrefix(first.id(), first.epoch()));
  auto mixed = std::make_shared<IndexReader>(dir, snapshot);
  EXPECT_FALSE(mixed->segments()[0].segmentCore().hasCachedBaseImages());
  EXPECT_TRUE(mixed->segments()[1].segmentCore().hasCachedBaseImages());
  auto& last = mixed->segments().back().postingsReader();
  for (auto name : {"tags", "code_s"}) {
    auto* field = last.fieldInfo(name);
    ASSERT_TRUE(field && field->ordColumn()) << name;
  }
  auto query = [&](const std::shared_ptr<IndexReader>& reader, int parallel) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    auto& top = req->topDocs().allQuery().fields({"/id", "/tags", "/code_s"})
        .documentFormat(api::DocFormat::ROWS).limit(-1).batchSize(4);
    top.rawOp().domain.emplace().to = "items_nested";
    req->execute(parallel);
    EXPECT_OK(req);
    EXPECT_EQ(2u, req->responses.size());
    return rows(req->getAllDocs());
  };
  auto expected = query(direct, -2);
  ASSERT_EQ(6u, expected.size());
  EXPECT_EQ(rows({
      flatdoc("/id", "a", "/code_s", "", "/tags", vecs("z", "a", "z")),
      flatdoc("/id", "a", "/code_s", "", "/tags", vecs("z", "a", "z")),
      flatdoc("/id", "b"), flatdoc("/id", "b"),
      flatdoc("/id", "c", "/code_s", "", "/tags", vecs("m-b", "m-a", "m-b")),
      flatdoc("/id", "c", "/code_s", "", "/tags", vecs("m-b", "m-a", "m-b"))}), expected);
  auto& oracle = direct->segments().back().postingsReader();
  const auto& field = *oracle.fieldInfo("tags");
  MemPool pool;
  TermsEnum terms(pool, oracle, field);
  ASSERT_TRUE(terms.seek("m-a"));
  auto block = terms.blockForOrd((int32_t)terms.ord()).ordinal;
  ASSERT_TRUE(terms.seek("m-b"));
  ASSERT_EQ(block, terms.blockForOrd((int32_t)terms.ord()).ordinal);
  auto part = field.terms()->dictionaryBlocks();
  ASSERT_LE(part.bytes + field.termBlockOffsets().bytes, 64 * 1024u);
  bool sawColdBlock = false;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (const auto& read : reads) {
      if (read.kind == PartKind::TERM_BLOCKS && read.extent.offset() == part.location.offset()
          && read.extent.length() == part.bytes) sawColdBlock = true;
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  EXPECT_EQ(expected, query(mixed, -1));
  EXPECT_TRUE(sawColdBlock);
  auto warm = counts->sourceReads();
  EXPECT_EQ(expected, query(mixed, -2));
  EXPECT_EQ(warm, counts->sourceReads());
}

TEST_P(RetrievalBatchTest, StoredPagesReadAndReleaseOnlyHitChunks) {
  CollectionHelper helper;
  SchemaBuilder schema;
  schema.storedResource("_stored_").max_docs_per_chunk = 8;
  auto& notes = schema.field("notes");
  notes.type = api::FieldDef::FieldClass::TEXT;
  notes.multi = api::FieldDef::MultiMode::ARRAY;
  notes.stored = true;
  schema.set(helper.collection());
  SplitMix64 rng(23);
  std::vector<Doc> docs;
  for (int i = 0; i < 512; ++i) {
    std::string text;
    for (int j = 0; j < 64; ++j) std::format_to(std::back_inserter(text), "{:016x}", rng());
    auto row = flatdoc("id", std::to_string(i), "body_t", text);
    if (i >= 32 && i < 40) row.emplace_back("cluster_w", "hit");
    if (i >= 32 && i % 48 == 32) row.emplace_back("scatter_w", "hit");
    if (i % 8 == 0) row.emplace_back("notes", std::vector<std::string>{"second", "", "first", "second"});
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  for (bool scattered : {false, true}) {
    SCOPED_TRACE(scattered);
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto request = [&](const auto& reader) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = reader;
      req->topDocs().matchQuery(scattered ? "scatter_w" : "cluster_w", "hit").limit(10)
          .fields({"body_t", "notes"});
      return req;
    };
    auto expected = request(direct);
    expected->execute(-2);
    ASSERT_OK(expected);
    int waves = 0;
    std::multiset<int> decoded;
    SearchRequest* cancelAtWait = nullptr;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      ++waves;
      if (cancelAtWait) cancelAtWait->waitCancellation.request_stop();
      return nullptr;
    });
    Signal::listen("retrievalStoredChunkDecoded", [&](void*, void*, void* chunk) -> void* {
      decoded.insert(*(int32_t*)chunk);
      return nullptr;
    });
    auto clear = scope_guard([] {
      Signal::unlisten("retrievalReadWave");
      Signal::unlisten("retrievalStoredChunkDecoded");
    });
    auto cold = request(cached);
    cold->execute(-2);
    ASSERT_OK(cold);
    EXPECT_EQ(rows(expected->getAllDocs()), rows(cold->getAllDocs()));
    EXPECT_EQ(2, waves);
    EXPECT_EQ(scattered ? 10u : 1u, decoded.size());
    EXPECT_EQ(decoded.size(), std::set<int>(decoded.begin(), decoded.end()).size());
    auto coldDecodes = std::exchange(decoded, {});
    auto fetches = counts->sourceReads();

    auto warm = request(cached);
    warm->setReadPinLimit(cold->readPinnedPeak() + 2 * CHUNK);
    warm->execute(-2);
    ASSERT_OK(warm);
    EXPECT_EQ(rows(cold->getAllDocs()), rows(warm->getAllDocs()));
    EXPECT_EQ(coldDecodes, decoded);
    EXPECT_EQ(4, waves);
    EXPECT_EQ(fetches, counts->sourceReads());

    // Keep both responses live across an eviction pass. Body chunks should be fetchable again.
    EXPECT_GT(counts->discardUnpinned(), 0u);
    size_t bodiesRequested = 0;
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      for (const auto& read : reads) bodiesRequested += read.kind == PartKind::STORED;
    });
    auto resetRounds = scope_guard([&] { counts->observeRounds({}); });
    auto again = request(cached);
    again->execute(-2);
    ASSERT_OK(again);
    EXPECT_EQ(coldDecodes.size(), bodiesRequested);
    EXPECT_EQ(rows(cold->getAllDocs()), rows(again->getAllDocs()));
    EXPECT_GT(counts->sourceReads(), fetches);
    EXPECT_EQ(5, waves);

    decoded.clear();
    EXPECT_GT(counts->discardUnpinned(), 0u);
    auto cancelled = request(cached);
    cancelled->waitCancellation = std::stop_source();
    cancelAtWait = &*cancelled;
    cancelled->execute(-2);
    EXPECT_FALSE(cancelled->ok());
    EXPECT_TRUE(std::string_view(cancelled->errorMsg()).contains("cancelled"));
    EXPECT_TRUE(decoded.empty());
  }
}

TEST_P(RetrievalBatchTest, FiniteStoredLimitSkipsUnrelatedDirectories) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& label = schema.field("label");
  label.type = api::FieldDef::FieldClass::STRING;
  label.column = true;
  schema.storedResource("_stored_").max_docs_per_chunk = 1;
  // Define the stored fields in both schemas; the old segment only has "padding".
  auto& other = schema.field("padding");
  other.type = api::FieldDef::FieldClass::TEXT;
  other.stored = true;
  auto& body = schema.field("body_t");
  body.type = api::FieldDef::FieldClass::TEXT;
  body.stored = true;
  schema.set(helper.collection());

  SplitMix64 rng(17);
  std::string payload;
  for (int i = 0; i < 48; ++i) std::format_to(std::back_inserter(payload), "{:016x}", rng());
  std::vector<Doc> docs;
  for (int i = 0; i < 16384; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "padding", payload.substr(0, 32 + rng() % 736)));
  }
  docs.front().emplace_back("label", "from column");
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  label.stored = true;
  schema.set(helper.collection());

  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& postings = cached->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  const auto& part = *field.stored();
  constexpr uint64_t cap = 3 * CHUNK;
  ASSERT_GT(part.chunkOffsets.bytes, cap);
  auto names = part.names();
  const auto namesRange = postings.core().part(names, PartKind::STORED_INDEX).whole();
  {
    ResourceReadScope probe(ReadRole::PERSISTENT);
    ASSERT_FALSE(probe.scope.tryPin(namesRange));
  }
  bool askedNames = false;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (auto& read : reads) {
      if (read.kind != PartKind::STORED_INDEX) continue;
      EXPECT_EQ(names.location.offset(), read.extent.offset());
      EXPECT_EQ(names.bytes, read.extent.length());
      askedNames = true;
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  req->setReadPinLimit(cap);
  req->topDocs().allQuery().limit(1).fields({"label", "body_t"});
  req->execute(-2);
  ASSERT_OK(req);
  EXPECT_TRUE(askedNames);
  EXPECT_EQ(rows({flatdoc("label", "from column")}), rows(req->getAllDocs()));
}

TEST_P(RetrievalBatchTest, FiniteStoredLimitSeparatesRoutingAndBodies) {
  CollectionHelper helper;
  SchemaBuilder schema;
  schema.storedResource("_stored_").max_docs_per_chunk = 1;
  auto& body = schema.field("body");
  body.type = api::FieldDef::FieldClass::TEXT;
  body.stored = true;
  schema.set(helper.collection());
  SplitMix64 rng(53);
  std::vector<Doc> docs;
  constexpr int hit = 3000;
  std::string text;
  for (int j = 0; j < 384; ++j) std::format_to(std::back_inserter(text), "{:016x}", rng());
  // Make the offsets span more than the cache chunk that the names keep resident.
  for (int i = 0; i < 6144; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "body", i == hit ? text : text.substr(0, 32 + rng() % 736)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  StoredFieldsReader reader(oracle, *oracle.fieldInfo(Postings::STORED_DEFAULT_RESOURCE));
  std::vector<int64_t> firstDocs, offsets;
  reader.readChunkDirectory(firstDocs, offsets);
  ASSERT_EQ(hit, firstDocs.at(hit));
  auto request = [&](const auto& index, uint64_t cap) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->setReadPinLimit(cap);
    req->topDocs().allQuery().offset(hit).limit(1).fields({"body"});
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = request(direct, 0);
  ASSERT_EQ(1u, expected.size());

  for (unsigned resident = 0; resident < 4; ++resident) {
    SCOPED_TRACE(resident);
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& postings = cached->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
    const auto& part = *field.stored();
    auto firstRange = postings.core().part(part.firstDocs, PartKind::STORED_INDEX).whole();
    auto offsetRange = postings.core().part(part.chunkOffsets, PartKind::STORED_INDEX).whole();
    auto bodyRange = postings.core().part(part.chunks(), PartKind::STORED)
        .subrange(offsets[hit], offsets[hit + 1] - offsets[hit]);
    // Compute the entitlement from the cache's actual charge for each phase.
    auto account = localReq(helper.getSearchEngine());
    uint64_t cap;
    {
      auto both = account->makeReadScope();
      both.pin(firstRange);
      both.pin(offsetRange);
      auto routingCharge = account->readPinnedBytes();
      {
        auto bodies = account->makeReadScope();
        bodies.pin(bodyRange);
        auto unionCharge = account->readPinnedBytes();
        ASSERT_GT(unionCharge, routingCharge);
        ASSERT_GT(routingCharge, 0u);
      }
      EXPECT_EQ(routingCharge, account->readPinnedBytes());
      cap = routingCharge;
    }
    auto unionCharge = account->readPinnedPeak();
    {
      auto bodies = account->makeReadScope();
      bodies.pin(bodyRange);
      cap = std::max(cap, account->readPinnedBytes());
    }
    ASSERT_GT(unionCharge, cap);
    ASSERT_NE(nullptr, postings.openStoredMetadata(field));
    counts->discardUnpinned();
    {
      ResourceReadScope preload(ReadRole::PERSISTENT);
      if (resident & 1) {
        preload.scope.pin(firstRange);
        preload.scope.pin(offsetRange);
      }
      if (resident & 2) preload.scope.pin(bodyRange);
      bool routingReady = preload.scope.tryPin(firstRange) && preload.scope.tryPin(offsetRange);
      EXPECT_EQ(bool(resident & 1), routingReady);
      EXPECT_EQ(bool(resident & 2), bool(preload.scope.tryPin(bodyRange)));
    }
    EXPECT_EQ(expected, request(cached, cap));
  }
}

TEST_P(RetrievalBatchTest, StoredProjectionSkipsUnrequestedArrayWithColumnFallback) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& label = schema.field("label");
  label.type = api::FieldDef::FieldClass::STRING;
  label.column = true;
  auto& array = schema.field("unrelated");
  array.type = api::FieldDef::FieldClass::TEXT;
  array.multi = api::FieldDef::MultiMode::ARRAY;
  array.stored = true;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "hit", "body_t", "stored",
      "label", "column", "unrelated", std::vector<std::string>(2048, "ignored")),
      UpdateMessage::COMMIT).success);
  label.stored = true;
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  int decodes = 0;
  Signal::listen("retrievalStoredChunkDecoded", [&](void*, void* scratch, void*) -> void* {
    ++decodes;
    EXPECT_LE(((std::pmr::vector<std::string_view>*)scratch)->capacity(), 1u);
    return nullptr;
  });
  auto clear = scope_guard([] { Signal::unlisten("retrievalStoredChunkDecoded"); });
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  req->topDocs().allQuery().limit(1).fields({"body_t", "label"});
  req->execute(-2);
  ASSERT_OK(req);
  EXPECT_EQ(rows({flatdoc("body_t", "stored", "label", "column")}), rows(req->getAllDocs()));
  EXPECT_EQ(1, decodes);
}

TEST_P(RetrievalBatchTest, StoredFallbackAndFittedRepair) {
  CollectionHelper helper;
  for (bool stored : {false, true}) {
    SchemaBuilder schema;
    auto& label = schema.field("label");
    label.type = api::FieldDef::FieldClass::STRING;
    label.index = api::FieldDef::IndexMode::MATCH;
    label.column = true;
    label.stored = stored;
    label.long_terms = api::FieldDef::LongTerms::TRUNCATE;
    schema.set(helper.collection());
    ASSERT_TRUE(helper.indexAll({flatdoc("id", stored ? "new" : "old", "label",
        stored ? std::string(2048, 'x') : "column", stored ? "body_t" : "other_t", "text")},
        UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& old = direct->segments().front().postingsReader();
  auto part = old.fieldInfo(Postings::STORED_DEFAULT_RESOURCE)->stored()->chunks();
  auto oldFile = Postings::getIndexFileName(old.core().segmentName(), part.location.filenum());
  for (bool repair : {false, true}) {
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto query = [&](const auto& reader) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = reader;
      auto& op = req->topDocs().allQuery().limit(2);
      if (repair) op.fields({"label"});
      else op.fields({"label", "body_t"});
      req->execute(-2);
      EXPECT_OK(req);
      return rows(req->getAllDocs());
    };
    auto expected = query(direct);
    ASSERT_EQ(2u, expected.size());
    counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
      EXPECT_FALSE(file == oldFile && kind == PartKind::STORED
          && extent.offset() >= part.location.offset() && extent.end() <= part.end().offset());
    });
    auto clear = scope_guard([&] { counts->observeChecks({}); });
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ(expected, query(cached));
  }
}

TEST_P(RetrievalBatchTest, SourceProjectionFromMixedStoredSegments) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  SchemaBuilder schema;
  schema.storedResource(Postings::SOURCE_RESOURCE);
  auto& label = schema.field("label");
  label.type = api::FieldDef::FieldClass::STRING;
  label.column = true;
  label.stored = true;
  label.long_terms = api::FieldDef::LongTerms::TRUNCATE;
  schema.set(helper.collection());
  const std::string longLabel(300, 'x');
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "label", longLabel + "1"), UpdateMessage::COMMIT).success);
  SchemaBuilder copyPolicy;
  copyPolicy.storedResource(Postings::STORED_DEFAULT_RESOURCE).stored_copy = false;
  copyPolicy.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "label", longLabel + "2"), UpdateMessage::COMMIT).success);
  auto expected = rows({flatdoc("label", longLabel + "1"), flatdoc("label", longLabel + "2")});
  auto query = [&](std::shared_ptr<IndexReader> reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = std::move(reader);
    req->topDocs().allQuery().fields({"label"}).limit(2);
    req->execute(-2);
    EXPECT_OK(req);
    EXPECT_EQ(expected, rows(req->getAllDocs()));
  };
  auto check = [&] {
    auto directory = sourceDirectory(writer);
    auto snapshot = reopenSnapshot(*writer);
    query(std::make_shared<IndexReader>(*directory, snapshot));
    StrictDirectory cached(directory, cache(), StrictWholeFiles::COUNT);
    auto reader = std::make_shared<IndexReader>(cached, snapshot);
    ASSERT_TRUE(reader->hasCachedBaseImages());
    query(reader);
    query(reader);
  };
  check();
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());
  check();
}

TEST_P(RetrievalBatchTest, MixedFanoutRepairsTwoStoredGroupsWithPartialResidency) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  constexpr std::array resources{"_stored_", "_stored_second_"};
  constexpr std::array labels{"first", "second"};
  constexpr std::array pads{"first_padding", "second_padding"};
  for (int group = 0; group < 2; ++group) {
    schema.storedResource(resources[group]).max_docs_per_chunk = 1;
    auto& label = schema.field(labels[group]);
    label.type = api::FieldDef::FieldClass::STRING;
    label.index = api::FieldDef::IndexMode::MATCH;
    label.column = true;
    label.stored = true;
    label.long_terms = api::FieldDef::LongTerms::TRUNCATE;
    label.stored_resource = resources[group];
    auto& padding = schema.field(pads[group]);
    padding.type = api::FieldDef::FieldClass::TEXT;
    padding.stored = true;
    padding.stored_resource = resources[group];
  }
  schema.set(helper.collection());
  SplitMix64 rng(61);
  constexpr int firstHit = 7, secondHit = 19;
  for (int seg = 0; seg < 3; ++seg) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 32; ++doc) {
      auto id = std::format("{}-{}", seg, doc);
      auto row = flatdoc("id", id, "first", doc == firstHit ? std::string(768, 'a') + id : id,
                         "second", doc == secondHit ? std::string(768, 'b') + id : id);
      for (auto pad : pads) {
        std::string text;
        for (int j = 0; j < 256; ++j) std::format_to(std::back_inserter(text), "{:016x}", rng());
        row.emplace_back(pad, std::move(text));
      }
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(3u, direct->segments().size());
  auto& first = direct->segments().front().segmentCore();
  auto counts = cache();
  MixedDirectory dir(source, counts, Postings::getIndexFileNamePrefix(first.id(), first.epoch()));
  auto mixed = std::make_shared<IndexReader>(dir, snapshot);

  auto& oracle = direct->segments()[1].postingsReader();
  StoredFieldsReader reader(oracle, *oracle.fieldInfo(resources[0]));
  std::vector<int64_t> firstDocs, offsets;
  reader.readChunkDirectory(firstDocs, offsets);
  ASSERT_EQ(firstHit, firstDocs.at(firstHit));
  auto& warm = mixed->segments()[1].postingsReader();
  const auto& field = *warm.fieldInfo(resources[0]);
  const auto& part = *field.stored();
  auto warmBody = warm.core().part(part.chunks(), PartKind::STORED)
      .subrange(offsets[firstHit], offsets[firstHit + 1] - offsets[firstHit]);
  {
    ResourceReadScope preload(ReadRole::PERSISTENT);
    ASSERT_NE(nullptr, warm.openStoredMetadata(field));
    preload.scope.pin(warm.core().part(part.firstDocs, PartKind::STORED_INDEX).whole());
    preload.scope.pin(warm.core().part(part.chunkOffsets, PartKind::STORED_INDEX).whole());
    preload.scope.pin(warmBody);
  }

  auto query = [&](const auto& index, int parallel) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->topDocs().allQuery().limit(96).fields({"first", "second"});
    req->execute(parallel);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct, -2);
  ASSERT_EQ(96u, expected.size());
  int repairs = 0;
  Signal::listen("emitDocsStoredWait", [&](void*, void* scope, void*) -> void* {
    auto& fanout = *(FanoutScope*)scope;
    EXPECT_TRUE(fanout.publishesEvery());
    EXPECT_TRUE(fanout.published());
    ++repairs;
    return nullptr;
  });
  auto clear = scope_guard([] { Signal::unlisten("emitDocsStoredWait"); });
  int deferredBodies = 0;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (const auto& read : reads) deferredBodies += read.kind == PartKind::STORED;
  });
  auto resetRounds = scope_guard([&] { counts->observeRounds({}); });
  EXPECT_EQ(expected, query(mixed, -1));
  EXPECT_EQ(2, repairs);
  EXPECT_EQ(3, deferredBodies);
}

TEST_P(RetrievalBatchTest, StoredAncestorDuplicates) {
  CollectionHelper helper;
  CollectionHelper::UpdateBuilder update;
  update.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","body_t":"owner","items_nested":[{"n_i":1},{"n_i":2}]})", mr));
  });
  update.commit();
  ASSERT_TRUE(helper.submit(update).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto request = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().allQuery().limit(2).fields({"/body_t"}).rawOp().domain.emplace().to = "items_nested";
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  direct->execute(-2);
  ASSERT_OK(direct);
  ASSERT_EQ(2u, direct->getAllDocs().size());

  int decodes = 0;
  Signal::listen("retrievalStoredChunkDecoded", [&](void*, void*, void*) -> void* { ++decodes; return nullptr; });
  auto clear = scope_guard([] { Signal::unlisten("retrievalStoredChunkDecoded"); });
  auto actual = request(cached);
  actual->execute(-2);
  ASSERT_OK(actual);
  EXPECT_EQ(rows(direct->getAllDocs()), rows(actual->getAllDocs()));
  EXPECT_EQ(1, decodes);
}

INSTANTIATE_TEST_SUITE_P(Engines, RetrievalBatchTest, ::testing::Bool(),
    [](const auto& info) { return info.param ? "Production" : "Reference"; });

} // namespace
} // namespace luxir::test
