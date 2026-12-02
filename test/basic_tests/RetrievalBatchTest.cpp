// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <set>

#include "luxir/index/OrdColWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/OrdColReader.h"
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

// Tests that pin where the id dictionary and its column fall relative to 4 KiB
// chunks depend on the bytes before them: the stored stream leads the first
// file, and its size depends on the codec. Their offsets assume lz4.
void storeWithLz4(CollectionHelper& helper) {
  SchemaBuilder schema;
  schema.storedResource("_stored_").codec = api::StoredResourceDef::Codec::LZ4;
  schema.set(helper.collection());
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
    storeWithLz4(helper);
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
    storeWithLz4(helper);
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

INSTANTIATE_TEST_SUITE_P(Engines, RetrievalBatchTest, ::testing::Bool(),
    [](const auto& info) { return info.param ? "Production" : "Reference"; });

} // namespace
} // namespace luxir::test
