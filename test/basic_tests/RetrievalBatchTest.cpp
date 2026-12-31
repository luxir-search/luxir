// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <map>
#include <numeric>
#include <set>
#include <xxhash.h>

#include "luxir/index/OrdColWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/CatalogIO.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/MonotonicPoints.h"
#include "luxir/reader/OrdinalReadObserver.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/OrdMap.h"
#include "luxir/search/RetrievalBatch.h"
#include "luxir/search/RetrievalBatchParts.h"
#include "luxir/search/RetrievalOrdinal.h"
#include "luxir/store/CacheCore.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/cache/PinPath.h"
#include "luxir/util/Signal.h"
#include "luxir/util/random.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

const uint64_t CHUNK = minCacheChunk();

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

class SourceFailureDirectory : public DelegatingDirectory {
  class Source : public ReadSource {
    std::shared_ptr<ReadSource> inner;
    GatedReadSource gated;
    const bool& refuse;
  public:
    Source(std::shared_ptr<ReadSource> inner, const bool& refuse)
        : inner(std::move(inner)), gated(this->inner), refuse(refuse) { gated.setEnqueueLimit(0); }
    uint64_t size() const override { return inner->size(); }
    const ReadIdentity& identity() const override { return inner->identity(); }
    Shape shape() const override { return inner->shape(); }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
      (refuse ? static_cast<ReadSource&>(gated) : *inner).read(ops, std::move(done));
    }
  };
public:
  using DelegatingDirectory::DelegatingDirectory;
  bool refuse = false;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    return std::make_shared<Source>(std::move(source), refuse);
  }
};

class DelayedArrayDirectory : public DelegatingDirectory {
public:
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    return std::make_shared<DelayingReadSource>(std::move(source),
        ReadDelay{.latency = std::chrono::microseconds(75), .concurrency = 2});
  }
};

class MixedDirectory : public StrictDirectory {
  std::string directPrefix;
  std::string secondPrefix; // A second file routed through the same delegate.
public:
  MixedDirectory(std::shared_ptr<Directory> source, std::shared_ptr<StrictStorageCounters> counts,
                 std::string directPrefix, std::string secondPrefix = {})
      : StrictDirectory(std::move(source), std::move(counts), StrictWholeFiles::DENY),
        directPrefix(std::move(directPrefix)), secondPrefix(std::move(secondPrefix)) {}

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
    if ((!directPrefix.empty() && name.starts_with(directPrefix)) ||
        (!secondPrefix.empty() && name.starts_with(secondPrefix))) return delegate->openFile(name, options);
    return StrictDirectory::openFile(name, options);
  }
};

class RetrievalBatchTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> cache(bool headroom = false, uint64_t chunkBytes = CHUNK,
                                              std::shared_ptr<AllocationAccount> account = {},
                                              std::shared_ptr<AllocationAccount> metadata = {}) {
    auto old = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = old; });
    return std::make_shared<StrictStorageCounters>(chunkBytes, 1.0, headroom, std::move(account), std::move(metadata));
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

TEST_P(RetrievalBatchTest, ColdStoredCatalogIsIndependentOfItsCaller) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& body = schema.field("body");
  body.type = api::FieldDef::FieldClass::TEXT;
  body.stored = true;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "one", "body", "stored text")}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  OperationReadScope ambient;
  RequestControl caller;
  ReadFrameBinding binding({&ambient.scope, &caller});
  for (bool catalog : {true, false}) {
    auto counts = cache();
    StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, reopenSnapshot(*writer));
    int checks = 0;
    counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
      if (kind != PartKind::STORED_INDEX || !extent.length()) return;
      EXPECT_EQ(catalog ? nullptr : &ambient.scope, currentReadScope());
      EXPECT_EQ(catalog ? nullptr : &caller, currentReadFrame.caller);
      ++checks;
    });
    auto clear = scope_guard([&] { counts->observeChecks({}); });
    if (catalog) {
      auto fields = reader.projectableFields();
      EXPECT_TRUE(std::ranges::any_of(fields, [](const auto& field) { return field.name == "body"; }));
    } else {
      auto& postings = reader.segments().front().postingsReader();
      auto* field = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
      ASSERT_NE(nullptr, field);
      ASSERT_NE(nullptr, postings.openStoredMetadata(*field));
    }
    EXPECT_GT(checks, 0);
    EXPECT_EQ(&ambient.scope, currentReadScope());
    EXPECT_EQ(&caller, currentReadFrame.caller);
  }
}

TEST_P(RetrievalBatchTest, ColdOrdMapUsesOperationPinsUnderARequestLimit) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(100);
  for (int seg = 0; seg < 2; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 80; ++i) {
      auto term = std::format("{:03}", i * 2 + seg);
      docs.push_back(flatdoc("id", term, "name_s", term));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto counts = cache();
  StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
  ASSERT_EQ(2u, req->reader->segments().size());
  req->setReadPinLimit(1);
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto peak = req->readPinnedPeak();

  int builds = 0, dictionaryPins = 0;
  ReadScope* operation = nullptr;
  Signal::listen("ordMapBuild", [&](void*, void*, void*) -> void* {
    ++builds;
    operation = currentReadScope();
    EXPECT_NE(nullptr, operation);
    EXPECT_NE(&req->readScope, operation);
    EXPECT_EQ(nullptr, currentReadFrame.caller);
    return nullptr;
  });
  counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
    if (kind != PartKind::TERM_BLOCKS || !extent.length()) return;
    EXPECT_EQ(operation, currentReadScope());
    EXPECT_EQ(nullptr, currentReadFrame.caller);
    ASSERT_NE(nullptr, currentReadScope());
    // The bounded scan borrows individual blocks outside the ambient scope.
    EXPECT_STREQ("none", currentReadScope()->protection());
    ++dictionaryPins;
  });
  auto clear = scope_guard([&] {
    counts->observeChecks({});
    Signal::unlisten("ordMapBuild");
  });
  auto map = req->reader->getOrdMap("name_s");
  ASSERT_NE(nullptr, map);
  EXPECT_EQ(160, map->numOrds());
  EXPECT_EQ(0, map->getSegToGlobal(0).globalOrd(0));
  EXPECT_EQ(1, map->getSegToGlobal(1).globalOrd(0));
  EXPECT_EQ(158, map->getSegToGlobal(0).globalOrd(79));
  EXPECT_EQ(159, map->getSegToGlobal(1).globalOrd(79));
  EXPECT_EQ(map, req->reader->getOrdMap("name_s"));
  EXPECT_EQ(1, builds);
  EXPECT_GE(dictionaryPins, 2);
  EXPECT_EQ(peak, req->readPinnedPeak());
  EXPECT_EQ(&req->readScope, currentReadScope());
  EXPECT_EQ(&req->control, currentReadFrame.caller);
}

struct RelocatedPart {
  std::shared_ptr<RAMDir> dir = std::make_shared<RAMDir>();
  SegmentCore::Source manifest;
  uint32_t file;
  std::string name;
  std::string primaryName;

  RelocatedPart(Directory& source, const CommitSnapshot& snapshot, PostingsReader& reader,
                std::span<const ReadView> parts, uint64_t start)
      : manifest(SegmentCore::source(reader.core().id(), reader.core().epoch(), reader.core().catalogRange(),
                                    reader.maxDoc(), snapshot.files)),
        file(manifest.files.size()), name(Postings::getIndexFileName(reader.core().segmentName(), file)),
        primaryName(Postings::getIndexFileName(reader.core().segmentName(), Postings::PRIMARY_FILE)) {
    for (const auto& descriptor : snapshot.files) {
      if (descriptor.name != primaryName) dir->copyFile(source, descriptor.name);
    }
    // Extend the real catalog inventory with the additional test file.
    TestReadScope read;
    auto primary = currentReadScope()->pin(
        ReadPart::wholeFile(*reader.core().getFile(Postings::PRIMARY_FILE), PartKind::CONTROL).whole());
    size_t footer = primary.size() - sizeof(uint64_t);
    size_t directoryStart = footer - loadUnaligned<uint64_t>(primary.data() + footer);
    catalog_io::Reader input(primary.subspan(directoryStart, footer - directoryStart),
                             catalog_io::Errors("test segment catalog", {}));
    input.readVarUInt();
    input.readVarUInt();
    auto inventory = input.remaining();
    uint64_t count = input.readVarUInt();
    for (uint64_t i = 0; i < count; ++i) input.readVarUInt();
    auto suffix = input.remaining();
    auto main = dir->createFile(primaryName);
    OutputStream primaryOut(main.get());
    catalog_io::Writer catalog(&primaryOut, "test segment catalog");
    primaryOut.write(primary.data(), inventory.data() - primary.data());
    catalog.writeVarUInt(count + 1);
    for (uint32_t number = 0; number < manifest.files.size(); ++number) {
      if (manifest.files[number]) catalog.writeVarUInt(number);
    }
    catalog.writeVarUInt(file);
    primaryOut.write(suffix.data(), suffix.size());
    catalog.writeLittleEndian((uint64_t)(primaryOut.size() - directoryStart));
    manifest.files[Postings::PRIMARY_FILE] = primaryOut.size();
    manifest.range.length = primaryOut.size() - manifest.range.offset;
    primaryOut.close();
    dir->finishFile(*main);
    auto catalogFile = dir->openFile(primaryName, {.size = manifest.files[Postings::PRIMARY_FILE]});
    auto catalogBytes = currentReadScope()->pin(ReadPart(*catalogFile, manifest.range.offset, manifest.range.length,
                                                       PartKind::CATALOG).whole());
    manifest.range.xxh3 = XXH3_64bits(catalogBytes.data(), catalogBytes.size());

    auto target = dir->createFile(name);
    OutputStream stream(target.get());
    auto header = Postings::LUXIR_HEADER;
    stream.write(header.data(), header.size());
    std::vector<char> padding(start - header.size());
    stream.write(padding.data(), padding.size());
    for (auto part : parts) stream.write(part.data(), part.size());
    std::array<char, kReadViewSlack> slack{};
    stream.write(slack.data(), slack.size());
    manifest.files.push_back(stream.size());
    stream.close();
    dir->finishFile(*target);
  }

  std::shared_ptr<IndexReader> open(Directory& directory, const CommitSnapshot& snapshot,
                                    const std::shared_ptr<SegmentCore>& core) const {
    std::pmr::monotonic_buffer_resource arena;
    auto manifest = Manifest::decode(snapshot.bytes, arena);
    auto segment = manifest.segments[0];
    std::vector<api::FileDescriptor> files(segment.files.begin(), segment.files.end());
    for (auto& file : files) {
      if (file.name == primaryName) file.size = this->manifest.files[Postings::PRIMARY_FILE];
    }
    files.push_back({name, this->manifest.files[file], 0});
    segment.files = files;
    segment.catalog = catalogRangeToManifest(this->manifest.range);
    manifest.segments = std::span(&segment, 1);
    auto bytes = std::make_shared<std::vector<std::byte>>();
    if (!api::encode(manifest, *bytes)) throw std::logic_error("cannot encode relocated test manifest");
    auto changed = *CommitSnapshot::fromBytes(bytes, snapshot.schema);
    changed.openCores = {core};
    return std::make_shared<IndexReader>(directory, changed);
  }
};

TEST_P(RetrievalBatchTest, CachedOrdinalWithDirectDictionaryFitsPinLimit) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "needs a writer directory with direct reads";
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(29);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 40960; ++doc) {
    auto id = std::format("{:05}-", doc);
    for (int i = 0; i < 8; ++i) std::format_to(std::back_inserter(id), "{:016x}", rng());
    docs.push_back(flatdoc("id", std::move(id)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("id");
  auto dictionary = field.terms()->dictionaryBlocks();
  auto values = field.ordColumn()->values();
  const uint64_t cap = 4 * CHUNK;
  ASSERT_NE(dictionary.location.filenum(), values.location.filenum());
  ASSERT_GT(values.bytes, cap);

  auto counts = cache();
  auto directFile = Postings::getIndexFileName(postings.core().segmentName(), dictionary.location.filenum());
  MixedDirectory dir(source, counts, directFile);
  auto mixed = std::make_shared<IndexReader>(dir, snapshot);
  auto& core = mixed->segments().front().segmentCore();
  ASSERT_FALSE(core.isCached(dictionary));
  ASSERT_TRUE(core.isCached(values));
  auto query = [&](const auto& index, bool limited = true) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    if (limited) req->setReadPinLimit(cap);
    req->topDocs().allQuery().fields({"id"}).limit(1);
    req->execute(-2);
    return req;
  };
  auto expected = query(direct);
  ASSERT_OK(expected);
  ASSERT_EQ(1u, expected->getAllDocs().size());
  std::vector<uint64_t> columnReads;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (const auto& read : reads) if (read.kind == PartKind::COLUMN) columnReads.push_back(read.extent.length());
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  auto result = query(mixed);
  ASSERT_OK(result);
  EXPECT_EQ(rows(expected->getAllDocs()), rows(result->getAllDocs()));
  EXPECT_EQ((std::vector<uint64_t>{2}), columnReads);
  EXPECT_LE(result->readPinnedPeak(), cap);
  // Without a limit the cursor uses the direct dictionary's views beside the cached column.
  auto unlimited = query(mixed, false);
  ASSERT_OK(unlimited);
  EXPECT_EQ(rows(expected->getAllDocs()), rows(unlimited->getAllDocs()));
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
      auto fullExtent = exact.blockExtent(block.ordinal, allOffsets.data());
      EXPECT_EQ(start, fullExtent.start);
      EXPECT_EQ(bytes, fullExtent.bytes);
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
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
      Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
        ++waves;
        if (batches.load()) submitted.emplace_back();
        return nullptr;
      });
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        if (!batches.load() || reads.empty()) return;
        auto& round = submitted.back();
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
          if (predicted) {
            constexpr uint64_t record = sizeof(OrdColumnFormat::PredictedBlockInfo);
            column = column.subSlice(hit / OrdColumnFormat::BLOCK_SIZE * record, record);
          } else {
            uint64_t width = OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1);  // Every doc has an id.
            uint64_t start = hit * width / 8;
            column = column.subSlice(start, ((hit + 1) * width + 7) / 8 - start);
          }
          first.insert(ask(predicted ? PartKind::COLUMN_INDEX : PartKind::COLUMN, column));
          if (!warmOffsets) first.insert(ask(PartKind::TERM_OFFSETS, offsets));
          if (!warmBlock) second.insert(ask(PartKind::TERM_BLOCKS, selected));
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
      ASSERT_EQ(2u, submitted.size());
      EXPECT_EQ(first, submitted[0]);
      EXPECT_EQ(second, submitted[1]);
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

// A source that declares a read-through gap gets the offset table whole in the ordinals' wave, so a
// cold id takes two waves; a local source keeps the bounded window and its third wave.
TEST_P(RetrievalBatchTest, ColdIdTakesTheOffsetTableWithTheOrdinalsWhenTheSourceReadsThrough) {
  class GapDirectory : public DelegatingDirectory {
    class Source final : public ReadSource {
      std::shared_ptr<ReadSource> inner;
    public:
      explicit Source(std::shared_ptr<ReadSource> inner) : inner(std::move(inner)) {}
      uint64_t size() const override { return inner->size(); }
      const ReadIdentity& identity() const override { return inner->identity(); }
      Shape shape() const override { return {1 << 20, 0, 4, 0, 256 << 10}; }
      void read(std::span<const ReadOp> ops, ReadDone done) noexcept override { inner->read(ops, std::move(done)); }
    };
  public:
    using DelegatingDirectory::DelegatingDirectory;
    std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options) override {
      auto source = delegate->openSource(name, options);
      return source ? std::make_shared<Source>(std::move(source)) : nullptr;
    }
  };
  LuxirNode node;
  CollectionHelper helper(node);
  SplitMix64 rng(7);
  constexpr int hit = 100000;
  std::vector<Doc> docs;
  for (int i = 0; i < 131072; i++) {
    docs.push_back(flatdoc("id", std::format("{:016x}{:06}", rng(), i), "body_w", i == hit ? "needle" : "filler"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto query = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(10);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto direct = std::make_shared<IndexReader>(*sourceDirectory(writer), snapshot);
  auto expected = query(direct);
  ASSERT_EQ(1u, expected.size());
  auto& field = *direct->segments()[0].postingsReader().fieldInfo("id");
  auto offsets = field.termBlockOffsets();
  ASSERT_GT(offsets.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  ASSERT_LE(offsets.bytes, 256u << 10);
  ASSERT_FALSE(retrieval::demandWholeDictionary(field.terms()->dictionaryBlocks(), offsets));

  for (bool readsThrough : {false, true}) {
    SCOPED_TRACE(readsThrough);
    std::shared_ptr<Directory> sources = sourceDirectory(writer);
    if (readsThrough) sources = std::make_shared<GapDirectory>(sources);
    auto counts = cache();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& file = *cached->segments()[0].segmentCore().getFile(offsets.location.filenum());
    EXPECT_EQ(readsThrough ? 256u << 10 : 0u, file.readThroughBytes());
    EXPECT_EQ(readsThrough, retrieval::wholeOffsets(file, offsets));
    std::atomic<int> waves = 0;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    auto clear = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ(readsThrough ? 2 : 3, waves.load());
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ(readsThrough ? 2 : 3, waves.load());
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
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
      SearchRequest* request = nullptr;
      uint64_t pinsBeforeRetrieval = 0;
      int coverMisses = 0;
      int waves = 0;
      std::vector<Wave> submitted;
      Signal::listen("retrievalBatch", [&](void* active, void*, void*) -> void* {
        request = (SearchRequest*)active;
        pinsBeforeRetrieval = request->readPinnedBytes();
        retrieving = true;
        return nullptr;
      });
      Signal::listen("ordinalCoverMiss", [&](void*, void*, void*) -> void* { ++coverMisses; return nullptr; });
      Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
        ++waves;
        if (retrieving) submitted.emplace_back();
        return nullptr;
      });
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        if (!retrieving || reads.empty()) return;
        auto& round = submitted.back();
        for (const auto& read : reads) round.emplace(read.kind, read.extent.offset(), read.extent.length());
      });
      auto clear = scope_guard([&] {
        counts->observeRounds({});
        Signal::unlisten("retrievalBatch");
        Signal::unlisten("retrievalReadWave");
        Signal::unlisten("ordinalCoverMiss");
      });
      EXPECT_EQ(expected, query(cached));
      Wave dictionary{ask(PartKind::TERM_BLOCKS, blocks)};
      if (!warmOffsets) dictionary.insert(ask(PartKind::TERM_OFFSETS, offsets));
      if (predicted) {
        dictionary.insert(ask(columnKind, column));
      } else {
        uint64_t width = OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1);
        for (int hit = 128; hit < postings.maxDoc(); hit += 320) {
          uint64_t start = hit * width / 8;
          dictionary.insert(ask(columnKind, column.subSlice(start, ((hit + 1) * width + 7) / 8 - start)));
        }
      }
      std::vector<Wave> expectedWaves{std::move(dictionary)};
      EXPECT_EQ(expectedWaves, submitted);
      int expectedCoverProbes = GetParam();
      EXPECT_EQ(expectedCoverProbes, coverMisses);
      EXPECT_EQ(1, waves);
      retrieving = false;
      {
        TestReadScope preload;
        cached->segments().front().segmentCore().slice(column, columnKind);
      }
      int wholeChecks = 0;
      counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
        if (kind == columnKind && extent.offset() == column.location.offset() && extent.length() == column.bytes) {
          EXPECT_EQ(pinsBeforeRetrieval, request->readPinnedBytes());
          ++wholeChecks;
        }
      });
      auto clearChecks = scope_guard([&] { counts->observeChecks({}); });
      auto reads = counts->sourceReads();
      EXPECT_EQ(expected, query(cached));
      EXPECT_EQ(predicted || GetParam(), wholeChecks);
      EXPECT_EQ(reads, counts->sourceReads());
      EXPECT_EQ(expectedWaves, submitted);
      EXPECT_EQ(expectedCoverProbes, coverMisses);
      EXPECT_EQ(1, waves);
    }
  }
}

TEST_P(RetrievalBatchTest, OrdinalCoverGeometryAndLifetime) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  if (!GetParam()) GTEST_SKIP() << "checks native resident reads";
  constexpr int32_t count = 244'000;
  constexpr uint64_t productionChunk = 64 * 1024;
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  {
    auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
    auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
    std::vector<Doc> input;
    input.reserve(count);
    for (int32_t doc = 0; doc < count; ++doc) {
      input.push_back(flatdoc("id", std::to_string(doc), "below_s", std::to_string(doc % 100'000),
                              "above_s", std::to_string(doc), "row_s", std::to_string(doc % 17),
                              "eight_s", std::to_string(doc % 25'000)));
    }
    ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  }
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(1u, direct->segments().size());

  auto run = [&](const char* name, uint64_t chunk, bool headroom, bool below, bool useRowBound, bool hole,
                 bool scanCover = false) {
    SCOPED_TRACE(testing::Message() << name << ' ' << chunk << ' ' << headroom << ' ' << below << ' ' << hole
                                  << ' ' << scanCover);
    auto counts = cache(headroom, chunk);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& postings = cached->segments().front().postingsReader();
    auto& core = postings.core();
    const auto& field = *postings.fieldInfo(name);
    ASSERT_TRUE(OrdColReader::Points::addressableByDoc(field, postings.maxDoc()));
    auto values = field.ordColumn()->values();
    auto range = core.part(values, PartKind::COLUMN).whole();
    uint64_t first = values.location.offset() / chunk;
    uint64_t last = (range.extent().offset() + range.extent().protectedLength() - 1) / chunk;
    size_t chunks = last - first + 1;
    OrdColReader::Points points(field, postings.core(), postings.maxDoc());
    size_t hitCount = 64;
    if (useRowBound) {
      ASSERT_GT(chunks, 2u);
      hitCount = (chunks + 1) / 2 - !below;
      ASSERT_EQ(below, chunks <= 2 * hitCount);
    }
    uint64_t missing = last - 1;
    uint64_t touched = first + 1;
    int32_t target = 0;
    if (hole || !below || scanCover) {
      uint64_t targetChunk = hole || scanCover ? missing : touched;
      uint64_t relative = targetChunk * chunk - values.location.offset();
      uint64_t width = OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1);
      target = (int32_t)((relative + 32) * 8 / width);
      ASSERT_EQ(targetChunk, points.directWindow(target).slice.location.offset() / chunk);
    }
    std::shared_ptr<cache::FileState> file;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::COLUMN) file = read.file;
    });
    {
      TestReadScope warm;
      core.slice(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
      core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
      if (hole) {
        uint64_t relative = missing * chunk - values.location.offset();
        core.slice(values.subSlice(0, relative - kReadViewSlack), PartKind::COLUMN);
        core.slice(values.subSlice(relative + chunk, values.bytes - relative - chunk), PartKind::COLUMN);
      } else {
        core.slice(values, PartKind::COLUMN);
      }
    }
    ASSERT_TRUE(file);
    auto& image = *cache::pinFile(*file);
    uint64_t charge = image.chargeFor((uint32_t)first, (uint32_t)last + 1);
    if (useRowBound) {
      ASSERT_LE(charge, cache::kResidentReadBytes);
    } else {
      ASSERT_EQ(below, charge <= cache::kResidentReadBytes);
      if (chunk == productionChunk) {
        ASSERT_LE(chunks, 2 * hitCount);
        ASSERT_EQ(below ? 8u : 9u, chunks);
        if (below) { ASSERT_EQ(8 * chunk, charge); }
      } else if (below) {
        ASSERT_GE(chunks, 127u);
      }
    }
    auto lane = [&](uint64_t at) { return cache::stateAt(image.states, (uint32_t)at); };
    if (hole) { ASSERT_EQ(cache::ABSENT, lane(missing)); }

    if (scanCover) {
      counts->observeRounds({});
      auto req = localReq(helper.getSearchEngine());
      req->reader = cached;
      ReadFrameBinding binding({&req->readScope, &req->control});
      RetrievalBatch batch(*req);
      bool throwOnRead = false;
      int views = 0;
      OrdinalReadObserver observer = [&](const ReadRange& guarded) {
        EXPECT_EQ(PartKind::COLUMN, guarded.kind());
        EXPECT_EQ(values.location.offset(), guarded.extent().offset());
        EXPECT_EQ(values.bytes, guarded.extent().length());
        EXPECT_EQ(cache::RESIDENT, lane(missing));
        ++views;
        if (throwOnRead) throw SegmentCorruptError("test rejected the ordinal cover");
        EXPECT_GT(counts->discardUnpinned(), 0u);
        EXPECT_EQ(cache::RESIDENT, lane(missing));
      };
      ordinalReadObserver.store(&observer, std::memory_order_release);
      auto clear = scope_guard([&] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
      auto bound = batch.ordinalSource(postings, field, hitCount);
      ASSERT_TRUE(bound.whole);
      ASSERT_EQ(cache::RESIDENT, lane(missing));
      {
        auto& oracle = direct->segments().front().postingsReader();
        OrdColReader expected(oracle, *oracle.fieldInfo(name));
        auto reads = counts->sourceCalls();
        OrdColReader actual(postings, field, bound.whole);
        EXPECT_EQ(expected.ordAt(target), actual.ordAt(target));
        EXPECT_EQ(reads, counts->sourceCalls());
      }
      bound.releaseCover();
      EXPECT_EQ(nullptr, bound.whole);
      EXPECT_GT(counts->discardUnpinned(), 0u);
      EXPECT_EQ(cache::ABSENT, lane(missing));
      {
        TestReadScope warm;
        core.slice(values, PartKind::COLUMN);
      }
      throwOnRead = true;
      EXPECT_THROW(batch.ordinalSource(postings, field, hitCount), SegmentCorruptError);
      EXPECT_EQ(2, views);
      EXPECT_GT(counts->discardUnpinned(), 0u);
      EXPECT_EQ(cache::ABSENT, lane(missing));
      return;
    }

    int wholeChecks = 0, wholeViews = 0;
    bool touchedView = false;
    bool takesWhole = !hole && (below || headroom);
    auto isWhole = [&](ReadExtent extent) {
      return extent.offset() == range.extent().offset() && extent.length() == range.extent().length();
    };
    counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::COLUMN && isWhole(extent)) ++wholeChecks;
    });
    std::vector<ReadExtent> demands;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::COLUMN) demands.push_back(read.extent);
    });
    OrdinalReadObserver observer = [&](const ReadRange& guarded) {
      if (guarded.kind() != PartKind::COLUMN) return;
      if (isWhole(guarded.extent())) {
        ++wholeViews;
        EXPECT_EQ(cache::RESIDENT, lane(missing));
      } else if (guarded.extent().offset() / chunk == touched) {
        touchedView = true;
      }
    };
    ordinalReadObserver.store(&observer, std::memory_order_release);
    auto clear = scope_guard([&] { ordinalReadObserver.store(nullptr, std::memory_order_release); });

    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    req->schema = cached->schema();
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req.get());
    std::vector<segdoc> hits;
    std::vector<RowIndex> order;
    for (size_t i = 0; i < hitCount; ++i) {
      hits.emplace_back(0, (hole || !below) && i + 1 == hitCount ? target : (int32_t)i);
      order.push_back((RowIndex)i);
    }
    std::vector<std::string_view> actual(hitCount);
    std::pmr::monotonic_buffer_resource memory;
    auto before = counts->sourceReads();
    loadCachedStrColForSegment(*req.get(), *cached, &field, *req->schema->getFieldTypePtr(name), order, hits,
                              actual, {}, nullptr, memory, NativeValueOutput(), batch);
    if (!headroom && !hole) {
      uint64_t released = below ? missing : touched;
      if (!below) { EXPECT_TRUE(touchedView); }
      EXPECT_EQ(cache::RESIDENT, lane(released));
      EXPECT_GT(counts->discardUnpinned(), 0u);
      EXPECT_EQ(cache::ABSENT, lane(released));
    }
    batch.resolve();
    EXPECT_EQ((int)(headroom || below), wholeChecks);
    EXPECT_EQ((int)takesWhole, wholeViews);
    ASSERT_EQ((size_t)hole, demands.size());
    if (hole) {
      auto window = points.directWindow(target).slice;
      EXPECT_EQ(window.location.offset(), demands.front().offset());
      EXPECT_EQ(window.bytes, demands.front().length());
    }
    EXPECT_EQ(before + (uint64_t)hole, counts->sourceReads());
    auto& oracle = direct->segments().front().postingsReader();
    MemPool pool;
    OrdColReader ords(oracle, *oracle.fieldInfo(name));
    TermsEnum terms(pool, oracle, *oracle.fieldInfo(name));
    for (size_t i = 0; i < hitCount; ++i) {
      terms.seekOrd(ords.ordAt(hits[i].docId()) - 1);
      EXPECT_EQ((std::string_view)terms.term(), actual[i]);
    }
    if (headroom || hole) { EXPECT_EQ(cache::RESIDENT, lane(missing)); }
  };
  for (bool headroom : {false, true}) {
    run("below_s", CHUNK, headroom, true, false, false);
    run("above_s", CHUNK, headroom, false, false, false);
    run("below_s", CHUNK, headroom, true, false, true);
    run("eight_s", productionChunk, headroom, true, false, false);
    run("below_s", productionChunk, headroom, false, false, false);
    for (uint64_t chunk : std::array<uint64_t, 2>{CHUNK, productionChunk}) {
      for (bool below : {true, false}) run("row_s", chunk, headroom, below, true, false);
    }
  }
  run("eight_s", productionChunk, false, true, false, false, true);
}

TEST_P(RetrievalBatchTest, WarmDictionaryCoverAndHoles) {
  if (!GetParam()) GTEST_SKIP() << "resident reads require the production range cache";
  CollectionHelper helper;
  constexpr int first = 1024, hits = 100;
  SplitMix64 rng(42);
  std::vector<Doc> docs;
  std::vector<std::string> ids;
  for (int i = 0; i < 3200; ++i) {
    auto id = std::format("{:04}-{:016x}{:016x}{:016x}", i, rng(), rng(), rng());
    ids.push_back(id);
    // Many lengths keep one norm byte per doc, which the eviction pass below needs to have something to take.
    std::string body = i >= first && i < first + hits ? "needle" : "filler";
    for (int pad = 0; pad < i % 20; ++pad) body += " pad";
    docs.push_back(flatdoc("id", id, "body_w", body,
                          "tail_i", (int64_t)rng(), "wait_s", std::format("value-{:04}", i)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("id");
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
  ASSERT_EQ(0u, field.ordColumn()->values().bytes);
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  auto metadata = field.ordBlockMetadata(oracle.maxDoc());
  ASSERT_GT(blocks.bytes, 64 * 1024u);
  ASSERT_LE(blocks.bytes + offsets.bytes + 2 * CHUNK, 512 * 1024u);
  auto query = [&](const std::shared_ptr<IndexReader>& reader, bool project = true, int limit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({project ? "id" : "_score_"}).limit(limit ? limit : hits);
    req->execute(-2);
    EXPECT_OK(req);
    return req;
  };
  auto expected = rows(query(direct)->getAllDocs());
  ASSERT_EQ((size_t)hits, expected.size());
  MemPool termPool;
  TermsEnum terms(termPool, oracle, field);
  auto firstHit = terms.blockPart(terms.blockForOrd(first).ordinal).slice;
  uint64_t target = firstHit.location.offset() / CHUNK * CHUNK;
  uint64_t offsetHole = offsets.location.offset() / CHUNK * CHUNK;
  int next = first + 4 * Postings::TERMS_BLOCK_SIZE;
  uint64_t secondChunk = terms.blockPart(terms.blockForOrd(next).ordinal).slice.location.offset() / CHUNK * CHUNK;
  // The holes need a target chunk, an unrelated chunk and the table's chunk with resident chunks between;
  // the pressure cases keep a later block's chunk resident apart from the target's.
  if (target <= blocks.location.offset() || offsetHole < target + 4 * CHUNK || secondChunk == target) {
    GTEST_SKIP() << "the fixture's dictionary spans too few cache chunks at this page size";
  }
  uint64_t unrelated = offsetHole - 2 * CHUNK;
  ASSERT_GT(offsets.bytes, 0u);
  ASSERT_LE(offsets.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  constexpr uint64_t refusal = UINT64_MAX - 2;
  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto fileName = Postings::getIndexFileName(oracle.core().segmentName(), blocks.location.filenum());

  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    for (uint64_t hole : std::array<uint64_t, 8>{0, unrelated, target, offsetHole, refusal - 1, refusal, UINT64_MAX - 1, UINT64_MAX}) {
      bool precovered = hole == refusal - 1;
      bool pressure = precovered || hole == refusal;
      if (headroom && pressure) continue;
      SCOPED_TRACE(hole);
      auto counted = std::make_shared<CountingDirectory>(source);
      auto memory = pressure ? std::make_shared<StorageMemory>(budget) : nullptr;
      auto counts = cache(headroom, CHUNK, memory ? std::make_shared<StorageAllocationAccount>(memory) : nullptr);
      StrictDirectory dir(counted, counts, StrictWholeFiles::DENY);
      auto reader = std::make_shared<IndexReader>(dir, snapshot);
      auto& postings = reader->segments().front().postingsReader();
      auto& core = postings.core();
      bool metadataWait = hole >= UINT64_MAX - 1;
      bool offsetsCold = hole == offsetHole;
      uint64_t firstHole = offsetsCold ? target : pressure ? 0 : hole;
      std::shared_ptr<cache::FileState> handle;
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        for (const auto& read : reads) if (read.kind == PartKind::TERM_BLOCKS) handle = read.file;
      });
      {
        TestReadScope warm;
        auto warmExcept = [&](field_parts::Slice slice, PartKind kind) {
          if (!firstHole || firstHole >= refusal) {
            core.slice(slice, kind);
            return;
          }
          // For the offset miss leave both the target block and the adjacent table cold.
          auto warmSpan = [&](uint64_t start, uint64_t end) {
            start = std::max(start, slice.location.offset());
            end = std::min(end, slice.end().offset());
            if (start < end) core.slice(slice.subSlice(start - slice.location.offset(), end - start), kind);
          };
          warmSpan(0, firstHole - kReadViewSlack);
          if (offsetsCold) {
            warmSpan(firstHole + CHUNK, offsetHole - kReadViewSlack);
            warmSpan(offsetHole + CHUNK, UINT64_MAX);
          } else {
            warmSpan(firstHole + CHUNK, UINT64_MAX);
          }
        };
        warmExcept(blocks, PartKind::TERM_BLOCKS);
        warmExcept(offsets, PartKind::TERM_OFFSETS);
        if (!metadataWait && !offsetsCold) core.slice(metadata, PartKind::COLUMN_INDEX);
      }
      counts->observeRounds({});
      ASSERT_TRUE(handle);
      auto& image = *cache::pinFile(*handle);
      auto stateAt = [&](uint64_t offset) { return cache::stateAt(image.states, (uint32_t)(offset / CHUNK)); };
      if (hole && !pressure && !metadataWait) { ASSERT_EQ(cache::ABSENT, stateAt(hole)); }

      if (offsetsCold || pressure) {
        auto req = localReq(helper.getSearchEngine());
        req->reader = reader;
        ReadScopeAccess pins(req->readScope);
        auto range = core.part(offsets, PartKind::TERM_OFFSETS).whole();
        for (int spare = 0; spare <= (precovered ? 1 : 0); ++spare) {
          SCOPED_TRACE(spare);
          std::optional<StorageCharge> charge;
          std::optional<ReadScopeAccess::ItemRead> lastSpare;
          std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
          if (memory) {
            req->readScope.pin(range);
            if (precovered) {
              req->readScope.pin(core.part(firstHit, PartKind::TERM_BLOCKS).whole());
              auto second = terms.blockPart(terms.blockForOrd(first + Postings::TERMS_BLOCK_SIZE).ordinal).slice;
              req->readScope.pin(core.part(second, PartKind::TERM_BLOCKS).whole());
            }
            if (spare) {
              ASSERT_TRUE(lastSpare.emplace(pins, range.file(), 1));
            }
            charge.emplace(memory, budget - memory->bytes());
            while (true) {
              auto loan = std::make_unique<ReadScopeAccess::ItemRead>(pins, range.file(), 1);
              if (!*loan) break;
              loans.push_back(std::move(loan));
            }
            lastSpare.reset();
          }
          uint64_t pinned = req->readPinnedBytes();
          auto fetches = counts->sourceReads();
          auto ledgers = counts->readCounts().ledgers;
          int checked = 0, guarded = 0;
          std::vector<std::tuple<PartKind, uint64_t, uint64_t>> asks;
          counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
            if (kind == PartKind::TERM_BLOCKS && extent.length() == blocks.bytes) ++checked;
          });
          counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
            for (const auto& read : reads) asks.emplace_back(read.kind, read.extent.offset(), read.extent.length());
          });
          Signal::listen("retrievalDictionaryGuarded", [&](void*, void*, void*) -> void* {
            ++guarded;
            return nullptr;
          });
          auto clear = scope_guard([&] {
            Signal::unlisten("retrievalDictionaryGuarded");
            counts->observeChecks({});
            counts->observeRounds({});
          });
          RetrievalBatch batch(*req);
          MemPool pool;
          RetrievalBatch::Dictionary dict(batch, pool, postings, *postings.fieldInfo("id"), precovered ? 1 : hits);
          std::string_view value;
          auto copy = +[](std::string_view term, std::pmr::memory_resource& mr) {
            return api::build::arenaStr(mr, term);
          };
          if (dict.seekOrd(first)) value = copy(dict.term(), req->mr);
          else batch.defer(dict, first, {&value, &req->mr, copy});
          if (pressure) {
            EXPECT_EQ(ids[first], value);
            ASSERT_TRUE(dict.seekOrd(first + Postings::TERMS_BLOCK_SIZE));
            EXPECT_EQ(ids[first + Postings::TERMS_BLOCK_SIZE], dict.term());
            if (!precovered) {
              ASSERT_TRUE(dict.seekOrd(next));
              ASSERT_GT(counts->discardUnpinned(), 0u);
              EXPECT_EQ(cache::ABSENT, stateAt(target));
              ASSERT_EQ(cache::RESIDENT, stateAt(secondChunk));
              EXPECT_EQ(ids[next], dict.term());
              counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
                if (kind == PartKind::TERM_BLOCKS && extent.offset() == firstHit.location.offset()) {
                  throw SegmentCorruptError("test rejected a replacement term block");
                }
              });
              EXPECT_THROW(dict.seekOrd(first), SegmentCorruptError);
              EXPECT_TRUE(dict.term().empty());
              EXPECT_GT(counts->discardUnpinned(), 0u);
              EXPECT_EQ(cache::ABSENT, stateAt(secondChunk));
            }
          }
          batch.finish(dict);
          batch.resolve();
          EXPECT_EQ(ids[first], value);
          EXPECT_EQ(0, guarded);
          EXPECT_EQ(offsetsCold ? 1 : 0, checked);
          if (offsetsCold) {
            auto table = std::tuple(PartKind::TERM_OFFSETS, offsets.location.offset(), offsets.bytes);
            auto block = std::tuple(PartKind::TERM_BLOCKS, firstHit.location.offset(), firstHit.bytes);
            EXPECT_EQ((std::vector{table, block}), asks);
          } else {
            EXPECT_TRUE(asks.empty());
            EXPECT_EQ(fetches, counts->sourceReads());
            EXPECT_EQ(req->readPinnedBytes(), pinned);
            EXPECT_EQ(ledgers, counts->readCounts().ledgers);
          }
        }
        continue;
      }

      if (metadataWait) {
        bool withCover = hole == UINT64_MAX;
        auto req = localReq(helper.getSearchEngine());
        req->reader = reader;
        ReadFrameBinding binding({&req->readScope, &req->control});
        RetrievalBatch batch(*req);
        MemPool pool;
        const auto& id = *postings.fieldInfo("id");
        RetrievalBatch::Dictionary dict(batch, pool, postings, id, withCover ? hits : 1);
        ASSERT_TRUE(dict.seekOrd(first));
        ASSERT_EQ(cache::RESIDENT, stateAt(target));
        batch.finish(dict);
        int waits = 0;
        counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
          for (const auto& read : reads) {
            if (read.kind != PartKind::COLUMN_INDEX) continue;
            ++waits;
            EXPECT_TRUE(dict.term().empty());
            if (!headroom) {
              EXPECT_GT(counts->discardUnpinned(), 0u);
              EXPECT_EQ(cache::ABSENT, stateAt(target));
            }
          }
        });
        auto clear = scope_guard([&] { counts->observeRounds({}); });
        std::array<std::string_view, 1> value;
        const std::array<RowIndex, 1> order{0};
        const std::array selected{segdoc(0, first)};
        batch.deferOrdinalRows(postings, id, order, selected, {value, {}, nullptr, &req->mr,
            [](std::string_view term, std::pmr::memory_resource& memory) { return api::build::arenaStr(memory, term); }, {}});
        batch.resolve();
        EXPECT_EQ(1, waits);
        EXPECT_EQ(ids[first], value.front());
        continue;
      }

      // Warm ranking separately so the operation and source assertions describe retrieval.
      query(reader, false);
      int covers = 0, attempts = 0;
      std::set<std::pair<uint64_t, uint64_t>> demands;
      uint64_t bytesBefore = 0;
      SearchRequest* active = nullptr;
      uint64_t chargeBefore = 0;
      auto countBytes = [&] { return counted->sources.at(fileName)->snapshot().bytes; };
      Signal::listen("retrievalBatch", [&](void* request, void*, void*) -> void* {
        active = (SearchRequest*)request;
        chargeBefore = active->readPinnedBytes();
        bytesBefore = countBytes();
        return nullptr;
      });
      Signal::listen("retrievalDictionaryGuarded", [&](void* guarded, void*, void*) -> void* {
        if (((std::span<ReadRange>*)guarded)->size() == 2) {
          ++covers;
          EXPECT_EQ(cache::RESIDENT, stateAt(target));
          EXPECT_LE(active->readPinnedBytes() - chargeBefore, 2 * CHUNK);
        }
        return nullptr;
      });
      counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
        if (active && kind == PartKind::TERM_BLOCKS && extent.length() == blocks.bytes) ++attempts;
      });
      counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
        if (!active) return;
        for (const auto& read : reads) {
          EXPECT_EQ(PartKind::TERM_BLOCKS, read.kind);
          demands.emplace(read.extent.offset(), read.extent.length());
        }
      });
      auto clear = scope_guard([&] {
        Signal::unlisten("retrievalBatch");
        Signal::unlisten("retrievalDictionaryGuarded");
        counts->observeChecks({});
        counts->observeRounds({});
      });
      {
        auto page = query(reader);
        EXPECT_EQ(expected, rows(page->getAllDocs()));
      }
      EXPECT_EQ(hole ? 0 : 1, covers);
      EXPECT_EQ(1, attempts);
      EXPECT_EQ(hole == target ? CHUNK : 0u, countBytes() - bytesBefore);
      std::set<std::pair<uint64_t, uint64_t>> exact;
      if (hole == target) {
        for (int ord = first; ord < first + hits; ++ord) {
          auto selected = terms.blockPart(terms.blockForOrd(ord).ordinal).slice;
          if (selected.location.offset() < hole + CHUNK && selected.end().offset() + kReadViewSlack > hole) {
            exact.emplace(selected.location.offset(), selected.bytes);
          }
        }
      }
      EXPECT_EQ(exact, demands);
      EXPECT_EQ(cache::RESIDENT, stateAt(target));
      if (hole) continue;
      Signal::unlisten("retrievalDictionaryGuarded");
      counts->observeRounds({});
      auto firstChunk = blocks.location.offset() / CHUNK;
      auto end = core.part(offsets, PartKind::TERM_OFFSETS).whole().extent();
      auto lastChunk = (end.offset() + end.protectedLength() - 1) / CHUNK;
      auto chunks = lastChunk - firstChunk + 1;
      auto enoughRows = (chunks + 1) / 2;
      if (!headroom) {
        int exactHits = (int)std::min<uint64_t>(10, enoughRows - 1);
        ASSERT_GT(chunks, 2 * exactHits);
        auto sourceBefore = counted->calls();
        auto roundsBefore = counts->readCounts().rounds;
        int exactViews = 0;
        OrdinalReadObserver observer = [&](const ReadRange& range) {
          if (range.kind() != PartKind::TERM_BLOCKS) return;
          EXPECT_LT(range.extent().length(), blocks.bytes);
          ++exactViews;
        };
        auto clearObserver = scope_guard([] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
        ordinalReadObserver.store(&observer, std::memory_order_release);
        auto page = query(reader, true, exactHits);
        EXPECT_EQ(rows(query(direct, true, exactHits)->getAllDocs()), rows(page->getAllDocs()));
        EXPECT_GT(exactViews, 0);
        EXPECT_EQ(sourceBefore, counted->calls());
        EXPECT_EQ(roundsBefore, counts->readCounts().rounds);
      }
      ASSERT_GT(enoughRows, 1u);
      for (bool accept : {false, true}) {
        auto req = localReq(helper.getSearchEngine());
        req->reader = reader;
        RetrievalBatch batch(*req);
        MemPool pool;
        RetrievalBatch::Dictionary dict(batch, pool, postings, *postings.fieldInfo("id"), enoughRows - !accept);
        bool firstCheck = true;
        int wholeChecks = 0;
        counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
          if (kind != PartKind::TERM_BLOCKS && kind != PartKind::TERM_OFFSETS) return;
          if (std::exchange(firstCheck, false) && !accept) {
            EXPECT_STREQ("none", req->readScope.protection());
          }
          if (kind == PartKind::TERM_BLOCKS && extent.length() == blocks.bytes) ++wholeChecks;
        });
        auto clearChecks = scope_guard([&] { counts->observeChecks({}); });
        ASSERT_TRUE(dict.seekOrd(first));
        EXPECT_FALSE(firstCheck);
        EXPECT_EQ(accept ? 1 : 0, wholeChecks);
        if (!accept) {
          batch.finish(dict);
          continue;
        }
        EXPECT_EQ(0u, req->readPinnedBytes());
        EXPECT_EQ(cache::RESIDENT, stateAt(target));
        auto fetches = counts->sourceReads();
        if (!headroom) {
          EXPECT_GT(counts->discardUnpinned(), 0u);
          EXPECT_EQ(cache::RESIDENT, stateAt(target));
          EXPECT_EQ(cache::RESIDENT, stateAt(offsetHole));
        }
        for (int ord : {first, first + Postings::TERMS_BLOCK_SIZE, first + hits - 1}) {
          ASSERT_TRUE(dict.seekOrd(ord));
          EXPECT_EQ(ids[ord], dict.term());
        }
        EXPECT_EQ(fetches, counts->sourceReads());
        batch.finish(dict);
        EXPECT_TRUE(dict.term().empty());
        EXPECT_EQ(cache::RESIDENT, stateAt(target));
        counts->discardUnpinned();
        EXPECT_EQ(headroom ? cache::RESIDENT : cache::ABSENT, stateAt(target));
      }
    }
  }
}

TEST_P(RetrievalBatchTest, WholeDictionarySpillReusesRequestPinsUnderPressure) {
  if (!GetParam()) GTEST_SKIP() << "checks native ledger checkout";
  CollectionHelper helper;
  constexpr int32_t key = 1024;
  SplitMix64 rng(42);
  std::string expected;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 2048; ++doc) {
    auto id = std::format("{:04}-{:016x}", doc, rng());
    if (doc == key) expected = id;
    docs.push_back(flatdoc("id", id));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto memory = std::make_shared<StorageMemory>(budget);
  auto counts = cache(false, CHUNK, std::make_shared<StorageAllocationAccount>(memory));
  StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
  auto& postings = req->reader->segments().front().postingsReader();
  auto& core = postings.core();
  const auto& field = *postings.fieldInfo("id");
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  ASSERT_TRUE(retrieval::demandWholeDictionary(blocks, offsets));
  ASSERT_GT(offsets.bytes, 0u);
  auto blockRange = core.part(blocks, PartKind::TERM_BLOCKS).whole();
  auto offsetRange = core.part(offsets, PartKind::TERM_OFFSETS).whole();
  counts->discardUnpinned();

  RetrievalBatch batch(*req);
  MemPool pool;
  RetrievalBatch::Dictionary dict(batch, pool, postings, field);
  std::string_view value;
  auto copy = +[](std::string_view term, std::pmr::memory_resource& mr) {
    return api::build::arenaStr(mr, term);
  };
  ASSERT_FALSE(dict.seekOrd(key));
  batch.defer(dict, key, {&value, &req->mr, copy});
  batch.finish(dict);

  req->readScope.pin(blockRange);
  req->readScope.pin(offsetRange);
  counts->discardUnpinned();
  ASSERT_LT(memory->bytes(), budget);
  StorageCharge charge(memory, budget - memory->bytes());
  ReadScopeAccess pins(req->readScope);
  std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
  for (;;) {
    auto loan = std::make_unique<ReadScopeAccess::ItemRead>(pins, blockRange.file(), 1);
    if (!*loan) break;
    loans.push_back(std::move(loan));
  }

  auto before = counts->readCounts();
  auto reads = counts->sourceReads();
  auto sourceBytes = counts->sourceBytes();
  auto pinned = req->readPinnedBytes();
  batch.resolve();
  EXPECT_EQ(expected, value);
  EXPECT_EQ(before.ledgers, counts->readCounts().ledgers);
  EXPECT_EQ(before.rounds, counts->readCounts().rounds);
  EXPECT_EQ(reads, counts->sourceReads());
  EXPECT_EQ(sourceBytes, counts->sourceBytes());
  EXPECT_EQ(pinned, req->readPinnedBytes());
  EXPECT_EQ(budget, memory->bytes());
}

TEST_P(RetrievalBatchTest, WarmIdPageReadsOversizedCacheChunks) {
  if (!GetParam()) GTEST_SKIP() << "checks native recording and headroom";
  CollectionHelper helper;
  SplitMix64 rng(42);
  std::vector<Doc> docs;
  constexpr int hits = 100;
  for (int i = 0; i < 4608; ++i) {
    auto id = std::format("{:06}-", i);
    for (int j = 0; j < 16; ++j) std::format_to(std::back_inserter(id), "{:016x}", rng());
    docs.push_back(flatdoc("id", id, "body_w", i < hits ? "needle" : "filler"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto counted = std::make_shared<CountingDirectory>(source);
  constexpr uint64_t chunkBytes = 1024 * 1024;
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom ? "headroom" : "recording");
    auto counts = cache(headroom, chunkBytes);
    StrictDirectory directory(counted, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    ASSERT_EQ(1u, cached->segments().size());
    auto& reader = cached->segments().front().postingsReader();
    const auto& field = *reader.fieldInfo("id");
    auto blocks = field.terms()->dictionaryBlocks();
    ASSERT_GT(blocks.bytes, chunkBytes);
    ASSERT_LT(blocks.location.offset(), chunkBytes);
    {
      TestReadScope warm;
      reader.core().slice(blocks, PartKind::TERM_BLOCKS);
      reader.core().slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
      reader.core().slice(field.ordBlockMetadata(reader.maxDoc()), PartKind::COLUMN_INDEX);
      reader.core().slice(field.ordColumn()->values(), PartKind::COLUMN);
    }
    auto query = [&](const std::shared_ptr<IndexReader>& index, bool project) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->topDocs().matchQuery("body_w", "needle").fields({project ? "id" : "_score_"}).limit(hits);
      req->execute(-2);
      EXPECT_OK(req);
      return req;
    };
    auto expected = rows(query(direct, true)->getAllDocs());
    ASSERT_EQ((size_t)hits, expected.size());
    query(cached, false);
    auto reads = counted->calls();
    auto rounds = counts->readCounts().rounds;
    auto page = query(cached, true);
    EXPECT_EQ(expected, rows(page->getAllDocs()));
    EXPECT_EQ(reads, counted->calls());
    EXPECT_EQ(rounds, counts->readCounts().rounds);
  }

  // Required prediction metadata can occupy a chunk too large for a speculative cover.
  auto counts = cache(false, 4 * 1024 * 1024);
  StrictDirectory directory(counted, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(directory, snapshot);
  auto& reader = cached->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo("id");
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
  ASSERT_EQ(0u, field.ordColumn()->valuesBytes);
  auto metadata = field.ordBlockMetadata(reader.maxDoc());
  auto extent = reader.core().part(metadata, PartKind::COLUMN_INDEX).whole().extent();
  ASSERT_LE(extent.fileSize(), 4 * 1024 * 1024u);
  ASSERT_GT(extent.fileSize(), cache::kResidentReadBytes);
  {
    TestReadScope warm;
    reader.core().slice(metadata, PartKind::COLUMN_INDEX);
  }
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  RetrievalBatch batch(*req.get());
  auto sourceView = batch.ordinalSource(reader, field, 1);
  EXPECT_EQ(nullptr, sourceView.whole);
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, ExactDictionaryKeepsTheBoundBlockAndCarriesMissExtents) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  if (!GetParam()) GTEST_SKIP() << "checks native recording and headroom";
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  constexpr int blockSize = Postings::TERMS_BLOCK_SIZE;
  for (int batch = 0; batch < 4; ++batch) {
    CollectionHelper::UpdateBuilder update;
    for (int i = batch * 16'384; i < (batch + 1) * 16'384; ++i) {
      update.add(flatdoc("id", std::format("{:06}", i)));
    }
    ASSERT_TRUE(helper.submit(update).success);
  }
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(helper.submit(merge).success);
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  IndexReader direct(*source, snapshot);
  ASSERT_EQ(1u, direct.segments().size());
  auto& oracle = direct.segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("id");
  auto table = field.termBlockOffsets();
  auto tableEnd = oracle.core().part(table, PartKind::TERM_OFFSETS).whole().extent();
  ASSERT_GT(field.terms()->dictionaryBytes, 64 * 1024u);
  ASSERT_LE(table.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  uint64_t firstOffsetChunk = table.location.offset() / CHUNK;
  ASSERT_EQ(firstOffsetChunk + 1, (tableEnd.offset() + tableEnd.protectedLength() - 1) / CHUNK);
  MemPool oraclePool;
  TermsEnum terms(oraclePool, oracle, field);
  auto payload = [&](int ord) { return terms.blockPart(terms.blockForOrd(ord).ordinal).slice; };
  auto pair = [&](int ord) {
    int block = terms.blockForOrd(ord).ordinal;
    auto [start, bytes] = terms.offsetWindow(block, terms.offsetBit(block));
    return table.subSlice(start, bytes);
  };
  auto offsetChunk = [&](int ord) {
    auto slice = pair(ord);
    auto first = slice.location.offset() / CHUNK;
    return (slice.end().offset() + kReadViewSlack - 1) / CHUNK == first ? first : UINT64_MAX;
  };
  int a = 64 * blockSize, same = -1, other = -1;
  ASSERT_EQ(firstOffsetChunk, offsetChunk(a));
  auto lastPayloadA = (payload(a).end().offset() + kReadViewSlack - 1) / CHUNK;
  for (int ord = a + 64 * blockSize; ord + blockSize < (int)field.indexedTotals().numTerms; ord += blockSize) {
    if (payload(ord).location.offset() / CHUNK <= lastPayloadA) continue;
    if (offsetChunk(ord) == firstOffsetChunk && same < 0) same = ord;
    if (offsetChunk(ord) == firstOffsetChunk + 1 && other < 0 &&
        payload(ord).location.offset() / CHUNK < firstOffsetChunk) {
      other = ord;
    }
  }
  ASSERT_GE(same, 0);
  ASSERT_GE(other, 0);
  auto fileName = Postings::getIndexFileName(oracle.core().segmentName(), table.location.filenum());
  auto termAt = [](int ord) { return std::format("{:06}", ord); };
  using Ask = std::tuple<PartKind, uint64_t, uint64_t>;
  enum class Case { REVISIT, PAIR_MISS, PAYLOAD_MISS, MIXED, BAD_BLOCK, PAIR_RECLAIM, PAYLOAD_RECLAIM };
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    for (auto cell : {Case::REVISIT, Case::PAIR_MISS, Case::PAYLOAD_MISS, Case::MIXED, Case::BAD_BLOCK,
                      Case::PAIR_RECLAIM, Case::PAYLOAD_RECLAIM}) {
      SCOPED_TRACE((int)cell);
      bool reclaim = cell == Case::PAIR_RECLAIM || cell == Case::PAYLOAD_RECLAIM;
      if (headroom && reclaim) continue;
      bool pairMiss = cell == Case::PAIR_MISS || cell == Case::PAIR_RECLAIM;
      bool unknown = pairMiss || cell == Case::MIXED;
      int b = unknown ? other : same;
      auto blocks = field.terms()->dictionaryBlocks();
      uint64_t firstA = payload(a).location.offset() / CHUNK;
      uint64_t firstB = payload(b).location.offset() / CHUNK;
      uint64_t lastB = (payload(b).end().offset() + kReadViewSlack - 1) / CHUNK;
      uint64_t unrelated = (blocks.location.offset() + CHUNK - 1) / CHUNK;
      if (unrelated >= firstA) unrelated = lastPayloadA + 1;
      if (unrelated >= firstB && unrelated <= lastB) unrelated = lastB + 1;
      auto sources = std::make_shared<CountingDirectory>(source);
      auto counts = cache(headroom);
      StrictDirectory directory(sources, counts, StrictWholeFiles::DENY);
      auto reader = std::make_shared<IndexReader>(directory, snapshot);
      auto& postings = reader->segments().front().postingsReader();
      auto& core = postings.core();
      std::shared_ptr<cache::FileState> handle;
      counts->observeRounds([&](auto reads) {
        for (const auto& read : reads) if (read.kind == PartKind::TERM_BLOCKS) handle = read.file;
      });
      {
        TestReadScope warm;
        core.slice(payload(a), PartKind::TERM_BLOCKS);
        core.slice(pair(a), PartKind::TERM_OFFSETS);
        if (cell == Case::REVISIT || pairMiss || cell == Case::BAD_BLOCK) {
          core.slice(payload(b), PartKind::TERM_BLOCKS);
        }
        if (reclaim) {
          ASSERT_LT(unrelated, firstOffsetChunk);
          core.slice(blocks.subSlice(unrelated * CHUNK - blocks.location.offset(), CHUNK - kReadViewSlack),
                     PartKind::TERM_BLOCKS);
        }
      }
      counts->observeRounds({});
      ASSERT_TRUE(handle);
      auto& image = *cache::pinFile(*handle);
      auto lane = [&](uint64_t chunk) { return cache::stateAt(image.states, (uint32_t)chunk); };
      ASSERT_EQ(cache::ABSENT, lane(firstOffsetChunk + 1));

      auto req = localReq(helper.getSearchEngine());
      req->reader = reader;
      RetrievalBatch batch(*req);
      MemPool pool;
      RetrievalBatch::Dictionary dictionary(batch, pool, postings, *postings.fieldInfo("id"), 1);
      int tableAttempts = 0;
      if (cell == Case::BAD_BLOCK) {
        counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
          if (kind == PartKind::TERM_OFFSETS && extent.length() == table.bytes && ++tableAttempts == 1) {
            throw SegmentCorruptError("test offset check failed");
          }
        });
        EXPECT_THROW(dictionary.seekOrd(a + 5), SegmentCorruptError);
      }
      auto clearSetup = scope_guard([&] { counts->observeChecks({}); });
      ASSERT_TRUE(dictionary.seekOrd(a + 5));
      if (cell == Case::BAD_BLOCK) { EXPECT_EQ(2, tableAttempts); }
      counts->observeChecks({});
      EXPECT_EQ(termAt(a + 5), dictionary.term());
      EXPECT_STREQ(headroom ? "headroom" : "recorded", req->readScope.protection());
      EXPECT_EQ(cache::RESIDENT, lane(payload(a).location.offset() / CHUNK));

      if (cell == Case::BAD_BLOCK) {
        auto slice = payload(b);
        auto* bytes = image.base + slice.location.offset();
        InputStream input(bytes, bytes + slice.bytes);
        auto term = (std::string_view)input.readPackedTerm();
        ASSERT_EQ(termAt(b), term);
        auto range = core.part(slice, PartKind::TERM_BLOCKS).whole();
        {
          auto* firstByte = const_cast<char*>(term.data());
          char saved = std::exchange(*firstByte, 'x');
          auto restore = scope_guard([&] { *firstByte = saved; });
          OrdinalReadObserver observer = [&](const ReadRange& view) {
            if (&view.file() != &range.file() || view.kind() != range.kind() ||
                view.extent().offset() != range.extent().offset()) return;
            EXPECT_EQ(term, dictionary.term());
            throw SegmentCorruptError("test rejected the corrupted bound term");
          };
          auto clear = scope_guard([] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
          ordinalReadObserver.store(&observer, std::memory_order_release);
          EXPECT_THROW(dictionary.seekOrd(b), SegmentCorruptError);
        }
        EXPECT_TRUE(dictionary.term().empty());
        ASSERT_TRUE(dictionary.seekOrd(b));
        EXPECT_EQ(termAt(b), dictionary.term());
        ASSERT_TRUE(dictionary.seekOrd(a + 1));
        EXPECT_EQ(termAt(a + 1), dictionary.term());
        batch.finish(dictionary);
        continue;
      }
      auto reads = sources->calls();
      if (cell == Case::REVISIT) {
        ASSERT_TRUE(dictionary.seekOrd(b + 4));
        EXPECT_EQ(termAt(b + 4), dictionary.term());
        ASSERT_TRUE(dictionary.seekOrd(a + 1));
        EXPECT_EQ(termAt(a + 1), dictionary.term());
        batch.finish(dictionary);
        EXPECT_TRUE(dictionary.term().empty());
        EXPECT_EQ(reads, sources->calls());
        if (!headroom) {
          EXPECT_GT(counts->discardUnpinned(), 0u);
          EXPECT_EQ(cache::ABSENT, lane(payload(a).location.offset() / CHUNK));
          EXPECT_EQ(cache::ABSENT, lane(payload(b).location.offset() / CHUNK));
        }
        continue;
      }

      ASSERT_FALSE(dictionary.seekOrd(b));
      if (reclaim) {
        ASSERT_EQ(cache::RESIDENT, lane(unrelated));
        EXPECT_GT(counts->discardUnpinned(), 0u);
        for (uint64_t chunk = firstA; chunk <= lastPayloadA; ++chunk) ASSERT_EQ(cache::RESIDENT, lane(chunk));
        EXPECT_EQ(cache::ABSENT, lane(unrelated));
        auto checks = counts->totalChecks();
        ASSERT_TRUE(dictionary.seekOrd(a + 1));
        EXPECT_EQ(termAt(a + 1), dictionary.term());
        EXPECT_EQ(checks, counts->totalChecks());
        EXPECT_EQ(reads, sources->calls());
        batch.finish(dictionary);
        continue;
      }
      std::string_view output, known;
      std::pmr::monotonic_buffer_resource memory;
      auto copy = +[](std::string_view value, std::pmr::memory_resource& dest) {
        auto* data = (char*)dest.allocate(value.size());
        memcpy(data, value.data(), value.size());
        return std::string_view(data, value.size());
      };
      batch.defer(dictionary, b, {&output, &memory, copy});
      auto checks = counts->totalChecks();
      ASSERT_TRUE(dictionary.seekOrd(a + 1));
      EXPECT_EQ(termAt(a + 1), dictionary.term());
      ASSERT_FALSE(dictionary.seekOrd(b));
      EXPECT_EQ(checks, counts->totalChecks());
      EXPECT_EQ(reads, sources->calls());
      batch.finish(dictionary);
      if (cell == Case::MIXED) {
        {
          TestReadScope warm;
          core.slice(pair(b), PartKind::TERM_OFFSETS);
        }
        RetrievalBatch::Dictionary retry(batch, pool, postings, *postings.fieldInfo("id"), 1);
        ASSERT_FALSE(retry.seekOrd(b + 1));
        batch.defer(retry, b + 1, {&known, &memory, copy});
        batch.finish(retry);
      }

      std::vector<std::vector<Ask>> rounds;
      int offsetChecks = 0;
      counts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
        if (kind == PartKind::TERM_OFFSETS) ++offsetChecks;
      });
      counts->observeRounds([&](std::span<const cache::CacheRead> pending) {
        auto& asks = rounds.emplace_back();
        for (const auto& read : pending) asks.emplace_back(read.kind, read.extent.offset(), read.extent.length());
      });
      auto clear = scope_guard([&] { counts->observeRounds({}); counts->observeChecks({}); });
      auto bytesBefore = sources->sources.at(fileName)->snapshot().bytes;
      batch.resolve();
      EXPECT_EQ(termAt(b), output);
      if (cell == Case::MIXED) { EXPECT_EQ(termAt(b + 1), known); }
      bool missingPair = cell == Case::PAIR_MISS;
      auto asked = missingPair ? table : payload(b);
      std::vector<std::vector<Ask>> expected{{{missingPair ? PartKind::TERM_OFFSETS : PartKind::TERM_BLOCKS,
                                              asked.location.offset(), asked.bytes}}};
      EXPECT_EQ(expected, rounds);
      if (!missingPair) { EXPECT_EQ(0, offsetChecks); }
      auto end = core.part(asked, PartKind::CONTROL).whole().extent();
      uint64_t chunks = (asked.location.offset() % CHUNK + end.protectedLength() + CHUNK - 1) / CHUNK;
      EXPECT_EQ((missingPair ? 1 : chunks) * CHUNK,
                sources->sources.at(fileName)->snapshot().bytes - bytesBefore);
      if (cell == Case::PAYLOAD_MISS) { EXPECT_EQ(cache::ABSENT, lane(firstOffsetChunk + 1)); }
      if (missingPair && !headroom) {
        ASSERT_LT(firstB, firstOffsetChunk);
        ASSERT_EQ(cache::RESIDENT, lane(firstB));
        EXPECT_GT(counts->discardUnpinned(), 0u);
        EXPECT_EQ(cache::ABSENT, lane(firstB));
      }
    }
  }
}

TEST_P(RetrievalBatchTest, FinitePinLimitUsesExactBlocks) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  ASSERT_TRUE(indexSmallIds(helper, false));
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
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
    int covers = 0;
    Signal::listen("retrievalDictionaryGuarded", [&](void* ranges, void*, void*) -> void* {
      if (((std::span<ReadRange>*)ranges)->size() == 2) ++covers;
      return nullptr;
    });
    auto clearCover = scope_guard([] { Signal::unlisten("retrievalDictionaryGuarded"); });
    auto request = [&](const std::shared_ptr<IndexReader>& reader, uint64_t limit) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = reader;
      req->setReadPinLimit(limit);
      req->topDocs().matchQuery("body_w", "needle").limit(2).fields({"id"});
      int before = covers;
      req->execute(-2);
      EXPECT_OK(req);
      if (limit) {
        EXPECT_LE(req->readPinnedPeak(), limit);
        EXPECT_EQ(before, covers);
      }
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
    // The finite page already warmed its exact dictionaries. Exercise cold demand separately.
    EXPECT_GT(counts->discardUnpinned(), 0u);
    EXPECT_EQ(expected, request(cached, 0));
    EXPECT_TRUE(askedWhole());
    EXPECT_EQ(1, wholeReads);
    auto reads = counts->sourceReads();
    EXPECT_EQ(expected, request(cached, cap));
    EXPECT_EQ(reads, counts->sourceReads());
  }
}

void labelsSchema(CollectionHelper& helper) {
  SchemaBuilder schema;
  auto& labels = schema.field("labels");
  labels.type = api::FieldDef::FieldClass::STRING;
  labels.multi = api::FieldDef::MultiMode::ARRAY;
  labels.column = true;
  schema.set(helper.collection());
}

struct OrdinalRoundCapture {
  using Ask = std::tuple<PartKind, uint64_t, uint64_t>;
  StrictStorageCounters& cache;
  bool retrieving = false;
  std::vector<std::vector<Ask>> rounds;
  std::vector<uint64_t> sourceReadsBeforeRound;

  OrdinalRoundCapture(StrictStorageCounters& cache, bool ordinalsOnly) : cache(cache) {
    Signal::listen("retrievalBatch", [this](void*, void*, void*) -> void* {
      retrieving = true;
      return nullptr;
    });
    cache.observeRounds([this, ordinalsOnly](std::span<const cache::CacheRead> reads) {
      if (!retrieving) return;
      std::vector<Ask> asks;
      for (const auto& read : reads) {
        if (!ordinalsOnly || isOrdinalRead(read.kind)) {
          asks.emplace_back(read.kind, read.extent.offset(), read.extent.length());
        }
      }
      if (!ordinalsOnly || !asks.empty()) {
        rounds.push_back(std::move(asks));
        sourceReadsBeforeRound.push_back(this->cache.sourceReads());
      }
    });
  }

  ~OrdinalRoundCapture() {
    cache.observeRounds({});
    Signal::unlisten("retrievalBatch");
  }
};

TEST_P(RetrievalBatchTest, FiniteSparseSingletonUsesTheExtentFromWarmOffsets) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(53);
  std::vector<Doc> docs;
  constexpr int hit = 2048;
  std::string hitTerm;
  for (int doc = 0; doc < 16000; ++doc) {
    auto row = flatdoc("id", std::to_string(doc), "body_w", doc == hit ? "needle" : "filler");
    if (doc % 4 == 0) {
      auto term = std::format("{:05}-{:016x}{:016x}", doc, rng(), rng());
      if (doc == hit) hitTerm = term;
      row.emplace_back("labels", vecs(std::move(term)));
    }
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("labels");
  ASSERT_FALSE(field.endValueRanks());
  ASSERT_FALSE(OrdColReader::Points::addressableByDoc(field, oracle.maxDoc()));
  auto point = OrdColReader::Points(field, oracle.core(), oracle.maxDoc()).directWindow(hit / 4).slice;
  auto table = field.termBlockOffsets();
  constexpr uint64_t cap = 48 * 1024;
  ASSERT_GT(field.terms()->dictionaryBytes, cap);
  ASSERT_LE(table.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  MemPool pool;
  TermsEnum terms(pool, oracle, field);
  ASSERT_TRUE(terms.seek(hitTerm));
  auto blockOrd = terms.blockForOrd((int32_t)terms.ord()).ordinal;
  auto block = terms.blockPart(blockOrd).slice;
  auto [offset, bytes] = terms.offsetWindow(blockOrd, terms.offsetBit(blockOrd));
  auto pair = table.subSlice(offset, bytes);

  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& core = cached->segments().front().segmentCore();
  {
    TestReadScope warm;
    core.slice(table, PartKind::TERM_OFFSETS);
  }
  auto query = [&](const auto& reader, bool project, uint64_t limit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->setReadPinLimit(limit);
    req->topDocs().matchQuery("body_w", "needle").fields({project ? "labels" : "_score_"}).limit(1);
    req->execute(-2);
    EXPECT_OK(req);
    if (limit) {
      EXPECT_GE(req->readPinnedPeak(), CHUNK);
      EXPECT_LE(req->readPinnedPeak(), limit);
    }
    return rows(req->getAllDocs());
  };
  query(cached, false);
  auto expected = query(direct, true);
  ASSERT_EQ(1u, expected.size());
  OrdinalRoundCapture capture(*counts, true);
  using Ask = OrdinalRoundCapture::Ask;
  EXPECT_EQ(expected, query(cached, true, cap));
  std::vector<std::vector<Ask>> expectedRounds{
      {{PartKind::COLUMN, point.location.offset(), point.bytes}},
      {{PartKind::TERM_OFFSETS, pair.location.offset(), pair.bytes}},
      {{PartKind::TERM_BLOCKS, block.location.offset(), block.bytes}}};
  EXPECT_EQ(expectedRounds, capture.rounds);

  ASSERT_GT(counts->discardUnpinned(), 0u);
  query(cached, false);
  {
    TestReadScope warm;
    core.slice(table, PartKind::TERM_OFFSETS);
    core.slice(field.docsBitmap(), PartKind::DOCS_BITMAP);
    core.slice(point, PartKind::COLUMN);
  }
  capture.rounds.clear();
  EXPECT_EQ(expected, query(cached, true));
  EXPECT_EQ((std::vector<std::vector<Ask>>{{{PartKind::TERM_BLOCKS, block.location.offset(), block.bytes}}}), capture.rounds);
}

TEST_P(RetrievalBatchTest, FiniteMultivalueSpillUsesTheExtentFromWarmOffsets) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(53);
  std::vector<Doc> docs;
  constexpr int hit = 512;
  std::string hitTerm;
  for (int doc = 0; doc < 3200; ++doc) {
    auto prefix = std::format("{:04}-{:016x}{:016x}", doc, rng(), rng());
    if (doc == hit) hitTerm = prefix + 'a';
    docs.push_back(flatdoc("id", std::to_string(doc), "labels", vecs(prefix + 'a', prefix + 'b'),
                          "body_w", doc == hit ? "needle" : "filler"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("labels");
  ASSERT_TRUE(field.endValueRanks());
  ASSERT_FALSE(OrdColReader::Points::addressableByDoc(field, oracle.maxDoc()));
  OrdColReader::Points points(field, oracle.core(), oracle.maxDoc());
  auto values = points.directWindow((uint64_t)hit * 2, (uint64_t)(hit + 1) * 2).slice;
  MonotonicPoints<uint32_t> ends(field.endValueRanks(), field.docsWithField, {});
  auto descriptors = ends.descriptors();
  ASSERT_EQ(sizeof(NumBlockInfo), descriptors.bytes);
  auto table = field.termBlockOffsets();
  constexpr uint64_t cap = 48 * 1024;
  ASSERT_GT(field.terms()->dictionaryBytes, cap);
  ASSERT_LE(table.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  MemPool pool;
  TermsEnum terms(pool, oracle, field);
  ASSERT_TRUE(terms.seek(hitTerm));
  auto firstOrd = terms.blockForOrd((int)terms.ord()).ordinal;
  auto block = terms.blockPart(firstOrd).slice;
  auto [offset, bytes] = terms.offsetWindow(firstOrd, terms.offsetBit(firstOrd));
  ASSERT_GT(bytes, 0u);
  ASSERT_LT(bytes, table.bytes);

  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& core = cached->segments().front().segmentCore();
  {
    TestReadScope warm;
    core.slice(table, PartKind::TERM_OFFSETS);
    core.slice(field.endValueRanks(), PartKind::COLUMN_INDEX);
  }
  auto query = [&](const auto& reader, bool project, uint64_t limit = 0) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->setReadPinLimit(limit);
    req->topDocs().matchQuery("body_w", "needle").fields({project ? "labels" : "_score_"}).limit(1);
    req->execute(-2);
    EXPECT_OK(req);
    if (limit) {
      EXPECT_GE(req->readPinnedPeak(), CHUNK);
      EXPECT_LE(req->readPinnedPeak(), limit);
    }
    return rows(req->getAllDocs());
  };
  query(cached, false);
  auto expected = query(direct, true);
  ASSERT_EQ(1u, expected.size());
  OrdinalRoundCapture capture(*counts, false);
  using Ask = OrdinalRoundCapture::Ask;
  EXPECT_EQ(expected, query(cached, true, cap));
  std::vector<std::vector<Ask>> expectedRounds{
      {{PartKind::COLUMN_INDEX, descriptors.location.offset(), sizeof(NumBlockInfo)}},
      {{PartKind::COLUMN, values.location.offset(), values.bytes}},
      {{PartKind::TERM_OFFSETS, table.location.offset() + offset, bytes}},
      {{PartKind::TERM_BLOCKS, block.location.offset(), block.bytes}}};
  EXPECT_EQ(expectedRounds, capture.rounds);
}

TEST_P(RetrievalBatchTest, FiniteDirectArrayHeldResidentAndCold) {
  if (!GetParam()) GTEST_SKIP() << "requires the native metadata account";
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"labels", "tags"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.multi = api::FieldDef::MultiMode::ARRAY;
    field.column = true;
  }
  schema.set(helper.collection());
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t selectedDoc = 18000;
  std::vector<Doc> input;
  SplitMix64 random(49);
  for (int32_t doc = 0; doc < selectedDoc; ++doc) {
    auto labels = std::vector<std::string>(2 + random() % 4, "a");
    auto tags = std::vector<std::string>(2 + random() % 4, "b");
    input.push_back(flatdoc("id", std::to_string(doc), "labels", std::move(labels), "tags", std::move(tags)));
  }
  input.push_back(flatdoc("id", "target", "labels", vecs("z", "a", "z"), "tags", vecs("y", "b", "y")));
  ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  constexpr uint64_t limit = 8ULL << 20;
  auto metadata = std::make_shared<StorageMemory>(limit);
  auto counts = cache(false, CHUNK, {}, std::make_shared<StorageAllocationAccount>(metadata));
  StrictDirectory directory(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  auto& reader = index->segments().front().postingsReader();
  auto& core = reader.core();
  std::array fields{reader.fieldInfo("labels"), reader.fieldInfo("tags")};
  std::vector<ReadRange> all, selected;
  for (const auto* field : fields) {
    ASSERT_EQ(field_parts::OrdMode::DIRECT, field->ordColumn()->mode);
    ASSERT_EQ(reader.maxDoc(), field->docsWithField);
    auto sidecar = field->endValueRanks();
    ASSERT_TRUE(core.isCached(sidecar));
    MonotonicPoints<uint32_t> ends(sidecar, field->docsWithField, {});
    selected.push_back(core.part(ends.descriptors(), PartKind::COLUMN_INDEX).subrange(ends.descriptorOffset(selectedDoc / NumColumnFormat::BLOCK_SIZE), sizeof(NumBlockInfo)));
    all.push_back(core.part(sidecar, PartKind::COLUMN_INDEX).whole());
    all.push_back(core.part(field->ordColumn()->values(), PartKind::COLUMN).whole());
    all.push_back(core.part(field->terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole());
    if (auto offsets = field->termBlockOffsets()) all.push_back(core.part(offsets, PartKind::TERM_OFFSETS).whole());
  }
  enum class State { HELD, RESIDENT, COLD };
  for (int width : {1, 2}) for (auto state : {State::HELD, State::RESIDENT, State::COLD}) for (bool full : {false, true}) {
    SCOPED_TRACE(std::format("fields {}, state {}, full {}", width, (int)state, full));
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->setReadPinLimit(64 * CHUNK);
    ReadFrameBinding binding({&req->readScope, &req->control});
    {
      ReadRound prime(req->readScope);
      for (int i = 0; i < width; ++i) prime.require(selected[i]);
      prime.submit();
      prime.wait();
      for (int i = 0; i < width; ++i) ASSERT_TRUE(prime.ok(i));
    }
    if (state == State::HELD) {
      // The held lookup indexes the first protected chunk of each record.
      for (const auto& range : all) {
        auto extent = range.extent();
        ReadPart part(range.file(), extent.offset(), extent.length(), range.kind());
        for (auto offset = extent.offset(); offset < extent.end(); offset = (offset / CHUNK + 1) * CHUNK) {
          req->readScope.pin(part.subrange(offset - extent.offset(), extent.end() - offset));
        }
      }
    } else if (state == State::RESIDENT) {
      OperationReadScope warm;
      for (const auto& part : all) warm.scope.pin(part);
    } else {
      counts->discardUnpinned();
    }
    {
      OperationReadScope check;
      for (int i = 0; i < width; ++i) {
        EXPECT_EQ(state == State::HELD, ReadScopeAccess(req->readScope).tryHeld(selected[i]).has_value());
        EXPECT_EQ(state != State::COLD, check.scope.tryPin(selected[i]).has_value());
      }
    }
    std::optional<StorageCharge> competing;
    if (full) competing.emplace(metadata, limit - metadata->bytes());
    auto entry = req->readPinnedBytes();
    auto calls = counts->sourceCalls();
    std::vector<size_t> slots;
    counts->observeRounds([&](auto reads) { slots.push_back(reads.size()); });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    const std::array docs{segdoc(0, selectedDoc), segdoc(0, selectedDoc)};
    std::array<RowIndex, 2> rows{0, 1};
    std::array<std::array<api::ArrStr, 2>, 2> outputs;
    auto project = [&] {
      RetrievalBatch batch(*req);
      for (int i = 0; i < width; ++i) {
        auto& type = *index->schema()->getFieldTypePtr(std::string_view(fields[i]->name));
        loadCachedStrColForSegment(*req, *index, fields[i], type, rows, docs, {}, outputs[i], nullptr,
                                   req->mr, NativeValueOutput(), batch);
      }
      batch.resolve();
    };
    if (full && state != State::HELD) {
      try {
        project();
        ADD_FAILURE() << "expected metadata refusal";
      } catch (const ResourceExhaustedError& error) {
        EXPECT_EQ("cache_memory_limit", error.code);
      }
      for (const auto& field : outputs) for (const auto& row : field) EXPECT_TRUE(row.v.empty());
    } else {
      ASSERT_NO_THROW(project());
      const std::array<std::string_view, 3> expected[2] = {{"z", "a", "z"}, {"y", "b", "y"}};
      for (int i = 0; i < width; ++i) {
        EXPECT_TRUE(std::ranges::equal(expected[i], outputs[i][0].v));
        EXPECT_EQ(outputs[i][0].v.data(), outputs[i][1].v.data());
      }
    }
    EXPECT_EQ(entry, req->readPinnedBytes());
    auto label = std::format("case_{}_{}_{}", width, (int)state, full);
    RecordProperty(label + "_entry", std::to_string(entry));
    RecordProperty(label + "_extra_peak", std::to_string(req->readPinnedPeak() - entry));
    RecordProperty(label + "_submits", std::to_string(slots.size()));
    RecordProperty(label + "_calls", std::to_string(counts->sourceCalls() - calls));
    if (state == State::HELD) {
      EXPECT_TRUE(slots.empty());
    } else if (!full) {
      ASSERT_FALSE(slots.empty());
      EXPECT_EQ((size_t)width, slots.front());
    }
    EXPECT_EQ(!full && state == State::COLD, counts->sourceCalls() != calls);
  }
}

TEST_P(RetrievalBatchTest, DirectArrayUsesResidentPairAfterOrdinalMiss) {
  if (!GetParam()) GTEST_SKIP() << "requires independent native data and metadata accounts";
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t termCount = 2234 * Postings::TERMS_BLOCK_SIZE;
  std::vector<Doc> docs;
  for (int32_t row = 0; row < termCount / 32; ++row) {
    std::vector<std::string> words;
    for (int32_t i = row * 32; i < (row + 1) * 32; ++i) {
      SplitMix64 random(i);
      words.push_back(std::format("{:06}-{:016x}{:016x}", i, random(), random()));
    }
    docs.push_back(flatdoc("id", std::to_string(row), "labels", std::move(words)));
  }
  auto expected = std::get<std::vector<std::string>>(docs.front().back().val);
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& postings = mapped.segments().front().postingsReader();
  auto& core = postings.core();
  const auto& field = *postings.fieldInfo("labels");
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  auto trie = field.termTrie();
  auto values = field.ordColumn()->values();
  ASSERT_FALSE(retrieval::demandWholeDictionary(blocks, offsets));
  ASSERT_EQ(6u * 1024, offsets.bytes);
  const auto offsetStart = ((blocks.bytes + CHUNK - 1) / CHUNK + 1) * CHUNK + 3 * CHUNK / 4;
  const auto blockStart = offsetStart - blocks.bytes;
  const auto afterTrie = offsetStart + offsets.bytes + trie.bytes;
  const auto ordinalStart = (afterTrie / CHUNK + 2) * CHUNK;
  const std::string gap(ordinalStart - afterTrie, '\0');
  const std::array parts{core.slice(blocks, PartKind::TERM_BLOCKS), core.slice(offsets, PartKind::TERM_OFFSETS),
      core.slice(trie, PartKind::TERM_TRIE), ReadView(gap.data(), gap.size()), core.slice(values, PartKind::COLUMN)};
  RelocatedPart relocated(*source, snapshot, postings, parts, blockStart);

  constexpr uint64_t limit = 32ULL << 20;
  auto data = std::make_shared<StorageMemory>(limit);
  auto metadata = std::make_shared<StorageMemory>(limit);
  auto counts = cache(false, CHUNK, std::make_shared<StorageAllocationAccount>(data),
                      std::make_shared<StorageAllocationAccount>(metadata));
  StrictDirectory dir(std::make_shared<DelayedArrayDirectory>(relocated.dir), counts, StrictWholeFiles::DENY);
  auto changed = SegmentCore::create(dir, core.id(), core.epoch(), relocated.manifest);
  auto& reader = changed->rootReader();
  const auto& record = *reader.fieldInfo("labels");
  const_cast<field_parts::Terms*>(record.terms())->location = seg_location(relocated.file, blockStart);
  const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(relocated.file, ordinalStart);
  auto index = relocated.open(dir, snapshot, changed);
  MemPool pool;
  TermsEnum terms(pool, postings, field, TermsEnum::Exact());
  auto extent = terms.blockExtent(0, core.slice(offsets, PartKind::TERM_OFFSETS).data());
  auto [start, bytes] = terms.offsetWindow(0, 0);
  auto block = changed->part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).subrange(extent.start, extent.bytes);
  auto table = changed->part(record.termBlockOffsets(), PartKind::TERM_OFFSETS);
  auto pair = table.subrange(start, bytes);
  auto ordinal = changed->part(record.ordColumn()->values(), PartKind::COLUMN);
  ASSERT_EQ(pair.extent().offset() / CHUNK, (pair.extent().end() + kReadViewSlack - 1) / CHUNK);
  OperationReadScope pins;
  pins.scope.pin(block);
  pins.scope.pin(pair);
  pins.scope.pin(ordinal.subrange(CHUNK, values.bytes - CHUNK));
  pins.scope.pin(changed->part(record.endValueRanks(), PartKind::COLUMN_INDEX).whole());
  counts->discardUnpinned();
  auto firstChunkBytes = CHUNK - offsetStart % CHUNK;
  ASSERT_FALSE(pins.scope.tryPin(table.subrange(firstChunkBytes, 1)));
  ASSERT_FALSE(pins.scope.tryPin(table.subrange(firstChunkBytes + CHUNK, 1)));
  ASSERT_FALSE(pins.scope.tryPin(ordinal.subrange(0, 32)));
  constexpr uint64_t room = 6 * 1024;
  StorageCharge competing(data, limit - data->bytes() - room);

  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto calls = counts->sourceCalls();
  OrdinalRoundCapture capture(*counts, true);
  std::array docsToRead{segdoc(0, 0)};
  std::array<RowIndex, 1> order{0};
  std::array<api::ArrStr, 1> output;
  auto& type = *index->schema()->getFieldTypePtr("labels");
  RetrievalBatch batch(*req);
  loadCachedStrColForSegment(*req, *index, &record, type, order, docsToRead, {}, output, nullptr,
                             req->mr, NativeValueOutput(), batch);
  ASSERT_NO_THROW(batch.resolve());
  ASSERT_EQ(1u, capture.rounds.size());
  ASSERT_EQ(1u, capture.rounds.front().size());
  EXPECT_EQ(PartKind::COLUMN, std::get<0>(capture.rounds.front().front()));
  EXPECT_EQ(1u, counts->sourceCalls() - calls);
  EXPECT_TRUE(std::ranges::equal(expected, output[0].v));
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, DirectArrayFreshOwnerRefusal) {
  if (!GetParam()) GTEST_SKIP() << "requires the native ledger pool";
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  ASSERT_TRUE(helper.indexAll(std::vector<Doc>{flatdoc("id", "x", "labels", vecs("b", "a"))}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  constexpr uint64_t limit = 8ULL << 20;
  auto metadata = std::make_shared<StorageMemory>(limit);
  auto counts = cache(false, CHUNK, {}, std::make_shared<StorageAllocationAccount>(metadata));
  StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
  auto& reader = index->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo("labels");
  auto& file = reader.core().part(field.endValueRanks(), PartKind::COLUMN_INDEX).whole().file();
  StorageCharge competing(metadata, limit - metadata->bytes());
  std::vector<std::unique_ptr<ReadScope>> owners;
  std::string detail;
  for (int i = 0; i < 1024; ++i) {
    auto scope = std::make_unique<ReadScope>(ReadRole::OPERATION, nullptr);
    try {
      ReadScopeAccess(*scope).owner(file);
    } catch (const cache::CacheFullError& failure) {
      detail = failure.what();
      break;
    }
    owners.push_back(std::move(scope));
  }
  ASSERT_FALSE(detail.empty());
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto& type = *index->schema()->getFieldTypePtr("labels");
  const std::array docs{segdoc(0, 0)};
  std::array<RowIndex, 1> order{0};
  std::array<api::ArrStr, 1> output;
  RetrievalBatch batch(*req);
  try {
    loadCachedStrColForSegment(*req, *index, &field, type, order, docs, {}, output, nullptr,
                               req->mr, NativeValueOutput(), batch);
    ADD_FAILURE() << "expected first-owner refusal";
  } catch (const CacheMemoryLimitError& error) {
    EXPECT_EQ("cache_memory_limit", error.code);
    EXPECT_TRUE(std::string_view(error.what()).contains(detail));
  }
  EXPECT_TRUE(output[0].v.empty());
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, DirectArrayWindowLimit) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "needs a writer directory with direct reads";
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t gap = 43;
  std::vector<Doc> input;
  std::vector<std::vector<std::string>> expected;
  std::vector<segdoc> docs;
  for (int32_t doc = 0; doc <= 128 * gap; ++doc) {
    std::vector<std::string> values{std::format("k{:05}", doc), "a"};
    if (doc % 3) values.push_back("a");
    if (doc % gap == 0) {
      expected.push_back(values);
      docs.emplace_back(0, doc);
    }
    input.push_back(flatdoc("id", std::to_string(doc), "labels", std::move(values)));
  }
  ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto counts = cache();
  StrictDirectory directory(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  req->setReadPinLimit(128 * CHUNK);
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto& postings = req->reader->segments().front().postingsReader();
  auto& type = *req->reader->schema()->getFieldTypePtr("labels");
  const auto& field = *postings.fieldInfo("labels");
  ASSERT_EQ(field_parts::OrdMode::DIRECT, field.ordColumn()->mode);
  ASSERT_EQ(129u, docs.size());
  std::vector<RowIndex> order(docs.size());
  std::iota(order.begin(), order.end(), 0);
  std::vector<api::ArrStr> output(docs.size());
  std::vector<size_t> windows;
  counts->observeRounds([&](auto reads) {
    size_t n = std::ranges::count(reads, PartKind::COLUMN, &cache::CacheRead::kind);
    if (n) windows.push_back(n);
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  RetrievalBatch batch(*req);
  loadCachedStrColForSegment(*req, *req->reader, &field, type, order, docs, {}, output, nullptr,
                             req->mr, NativeValueOutput(), batch);
  batch.resolve();
  EXPECT_EQ((std::vector<size_t>{128, 1}), windows);
  for (size_t i = 0; i < expected.size(); ++i) EXPECT_TRUE(std::ranges::equal(expected[i], output[i].v)) << i;
  EXPECT_EQ(0u, req->readPinnedBytes());
  EXPECT_LE(req->readPinnedPeak(), 128 * CHUNK);

  {
    auto small = localReq(helper.getSearchEngine());
    small->reader = req->reader;
    small->setReadPinLimit(2 * CHUNK);
    ReadFrameBinding smallBinding({&small->readScope, &small->control});
    std::vector<api::ArrStr> splitOutput(docs.size());
    windows.clear();
    RetrievalBatch tiled(*small);
    loadCachedStrColForSegment(*small, *small->reader, &field, type, order, docs, {}, splitOutput, nullptr,
                               small->mr, NativeValueOutput(), tiled);
    ASSERT_NO_THROW(tiled.resolve());
    ASSERT_FALSE(windows.empty());
    EXPECT_EQ(128u, windows.front());
    EXPECT_GT(windows.size(), 2u);
    for (size_t n = 0; n < expected.size(); ++n) {
      EXPECT_TRUE(std::ranges::equal(expected[n], splitOutput[n].v)) << n;
    }
    EXPECT_EQ(0u, small->readPinnedBytes());
    EXPECT_LE(small->readPinnedPeak(), 2 * CHUNK);
  }

  auto source = std::make_shared<SourceFailureDirectory>(sourceDirectory(writer));
  auto failures = cache();
  StrictDirectory failing(source, failures, StrictWholeFiles::DENY);
  auto failingReq = localReq(helper.getSearchEngine());
  failingReq->reader = std::make_shared<IndexReader>(failing, reopenSnapshot(*writer));
  ReadFrameBinding failureBinding({&failingReq->readScope, &failingReq->control});
  auto& reader = failingReq->reader->segments().front().postingsReader();
  const auto& info = *reader.fieldInfo("labels");
  auto& core = reader.core();
  auto endPart = core.part(info.endValueRanks(), PartKind::COLUMN_INDEX);
  auto endTable = endPart.whole().extent();
  auto mappedSource = sourceDirectory(writer);
  IndexReader mapped(*mappedSource, reopenSnapshot(*writer));
  auto& mappedPostings = mapped.segments().front().postingsReader();
  auto ends = MonoReader::openEndValueRanks(mappedPostings, *mappedPostings.fieldInfo("labels"));
  OrdColReader::Points points(info, core, reader.maxDoc());
  auto range = [&](int32_t doc) {
    uint64_t start = doc ? (uint64_t)ends.valueAt(doc - 1) : 0;
    return core.part(points.directWindow(start, ends.valueAt(doc)).slice, PartKind::COLUMN).whole();
  };
  constexpr int32_t residentDoc = 35 * gap;
  constexpr int32_t coldDoc = 72 * gap;
  auto resident = range(residentDoc);
  auto cold = range(coldDoc);
  auto pinEnds = [&](ReadScope& scope) {
    for (auto offset = endTable.offset(); offset < endTable.end(); offset = (offset / CHUNK + 1) * CHUNK) {
      scope.pin(endPart.subrange(offset - endTable.offset(), endTable.end() - offset));
    }
  };
  uint64_t entry = 0;
  {
    auto measure = failingReq->makeReadScope();
    pinEnds(measure);
    entry = failingReq->readPinnedBytes();
  }
  failingReq->setReadPinLimit(entry);
  pinEnds(failingReq->readScope);
  {
    TestReadScope warm;
    currentReadScope()->pin(resident);
    ASSERT_FALSE(currentReadScope()->tryPin(cold));
  }
  source->refuse = true;
  ReadRound proof(failingReq->readScope);
  auto residentSlot = proof.require(resident);
  auto coldSlot = proof.require(cold);
  proof.submit();
  proof.wait();
  ASSERT_FALSE(proof.ok(residentSlot));
  ASSERT_FALSE(proof.ok(coldSlot));
  try {
    std::rethrow_exception(proof.error(residentSlot));
  } catch (const ResourceExhaustedError& error) {
    EXPECT_EQ("request_pin_limit_exceeded", error.code);
  }
  EXPECT_THROW(std::rethrow_exception(proof.error(coldSlot)), std::system_error);
  std::array failureDocs{segdoc(0, residentDoc), segdoc(0, coldDoc)};
  std::array<RowIndex, 2> failureRows{0, 1};
  std::array<api::ArrStr, 2> untouched;
  auto& failureType = *failingReq->reader->schema()->getFieldTypePtr("labels");
  size_t ordinalWaves = 0;
  failures->observeRounds([&](auto reads) {
    auto slots = std::ranges::count(reads, PartKind::COLUMN, &cache::CacheRead::kind);
    if (slots) {
      EXPECT_EQ(2, slots);
      ++ordinalWaves;
    }
  });
  auto clearFailure = scope_guard([&] { failures->observeRounds({}); });
  RetrievalBatch failureBatch(*failingReq);
  EXPECT_THROW({
    loadCachedStrColForSegment(*failingReq, *failingReq->reader, &info, failureType, failureRows, failureDocs,
                               {}, untouched, nullptr, failingReq->mr, NativeValueOutput(), failureBatch);
    failureBatch.resolve();
  }, std::system_error);
  EXPECT_EQ(1u, ordinalWaves);
  for (const auto& row : untouched) EXPECT_TRUE(row.v.empty());
  EXPECT_EQ(entry, failingReq->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, DirectArrayDoesNotSplitTermBlock) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<std::string> words;
  SplitMix64 random(62);
  for (int i = 0; i < Postings::TERMS_BLOCK_SIZE; ++i) {
    auto term = std::format("{:02}-", i);
    for (int j = 0; j < 14; ++j) std::format_to(std::back_inserter(term), "{:016x}", random());
    words.push_back(std::move(term));
  }
  ASSERT_TRUE(helper.indexAll(std::vector<Doc>{flatdoc("id", "x", "labels", words)}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto counts = cache();
  StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
  req->setReadPinLimit(CHUNK);
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto& reader = req->reader->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo("labels");
  ASSERT_EQ(1, field.termBlockCount());
  ASSERT_GT(field.terms()->dictionaryBytes, CHUNK);
  size_t termSubmits = 0;
  counts->observeRounds([&](auto reads) {
    for (const auto& read : reads) {
      if (read.kind == PartKind::TERM_BLOCKS) {
        ++termSubmits;
        EXPECT_EQ(field.terms()->dictionaryBytes, read.extent.length());
      }
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  std::array docs{segdoc(0, 0)};
  std::array<RowIndex, 1> order{0};
  std::array<api::ArrStr, 1> output;
  auto& type = *req->reader->schema()->getFieldTypePtr("labels");
  RetrievalBatch batch(*req);
  try {
    loadCachedStrColForSegment(*req, *req->reader, &field, type, order, docs, {}, output, nullptr,
                               req->mr, NativeValueOutput(), batch);
    batch.resolve();
    ADD_FAILURE() << "expected indivisible dictionary block to exceed the pin limit";
  } catch (const ResourceExhaustedError& error) {
    EXPECT_EQ("request_pin_limit_exceeded", error.code);
  }
  EXPECT_EQ(1u, termSubmits);
  EXPECT_TRUE(output[0].v.empty());
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, DirectArrayDictionaryBlockLimit) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int blocks = 4096;
  std::vector<std::string> expected, fillers;
  std::vector<Doc> input;
  for (int block = 0; block < blocks; ++block) {
    expected.push_back(std::format("k{:06}", block * Postings::TERMS_BLOCK_SIZE));
    for (int i = 1; i < Postings::TERMS_BLOCK_SIZE; ++i) {
      fillers.push_back(std::format("k{:06}", block * Postings::TERMS_BLOCK_SIZE + i));
    }
    if (block % 16 == 15) {
      input.push_back(flatdoc("id", std::to_string(block), "labels", std::move(fillers)));
      fillers.clear();
    }
  }
  input.insert(input.begin(), flatdoc("id", "target", "labels", expected));
  ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto counts = cache();
  StrictDirectory directory(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  ASSERT_EQ(1u, req->reader->segments().size());
  req->setReadPinLimit(128 * CHUNK);
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto& postings = req->reader->segments().front().postingsReader();
  auto& type = *req->reader->schema()->getFieldTypePtr("labels");
  const auto& field = *postings.fieldInfo("labels");
  ASSERT_EQ(blocks, field.termBlockCount());
  ASSERT_EQ(field_parts::OrdMode::DIRECT, field.ordColumn()->mode);
  MemPool pool;
  TermsEnum terms(pool, postings, field, TermsEnum::Exact());
  for (int i = 0; i < blocks; ++i) ASSERT_EQ(i, terms.blockForOrd(i * Postings::TERMS_BLOCK_SIZE).ordinal);
  std::array docs{segdoc(0, 0), segdoc(0, 0)};
  std::array<RowIndex, 2> order{0, 1};
  std::array<api::ArrStr, 2> output;
  std::set<std::pair<uint64_t, uint64_t>> extents;
  size_t batchSize = 0, batches = 0;
  counts->observeRounds([&](auto reads) {
    size_t n = 0;
    for (const auto& read : reads) {
      if (read.kind != PartKind::TERM_BLOCKS) continue;
      EXPECT_TRUE(extents.emplace(read.extent.offset(), read.extent.length()).second);
      ++n;
    }
    if (n) {
      batchSize = std::max(n, batchSize);
      ++batches;
      EXPECT_TRUE(output[0].v.empty());
      EXPECT_TRUE(output[1].v.empty());
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  RetrievalBatch batch(*req);
  loadCachedStrColForSegment(*req, *req->reader, &field, type, order, docs, {}, output, nullptr,
                             req->mr, NativeValueOutput(), batch);
  batch.resolve();
  EXPECT_EQ((size_t)blocks, extents.size());
  EXPECT_EQ(128u, batchSize);
  EXPECT_EQ(32u, batches);
  EXPECT_TRUE(std::ranges::equal(expected, output[0].v));
  EXPECT_EQ(output[0].v.data(), output[1].v.data());
  EXPECT_EQ(0u, req->readPinnedBytes());
  EXPECT_LE(req->readPinnedPeak(), 128 * CHUNK);
}

static std::shared_ptr<RAMDir> replaceArrayBytes(Directory& source, const CommitSnapshot& snapshot,
    SegmentCore& core, field_parts::Slice part, std::span<const char> damage) {
  auto name = Postings::getIndexFileName(core.segmentName(), part.location.filenum());
  auto damaged = std::make_shared<RAMDir>();
  for (const auto& file : snapshot.files) {
    if (file.name != name) {
      damaged->copyFile(source, file.name);
      continue;
    }
    auto input = source.openFile(name, {.size = file.size});
    TestReadScope read;
    auto bytes = currentReadScope()->pin(ReadPart::wholeFile(*input, PartKind::CONTROL).whole());
    auto copy = damaged->createFile(name);
    OutputStream out(copy.get());
    auto start = part.location.offset();
    out.write(bytes.data(), start);
    out.write(damage.data(), damage.size());
    out.write(bytes.data() + start + damage.size(), bytes.size() - start - damage.size());
    out.close();
    damaged->finishFile(*copy);
  }
  return damaged;
}

TEST_P(RetrievalBatchTest, DirectArrayMalformedInput) {
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t target = 228;
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < (int32_t)screaming::BitSet::BUCKET_SIZE + 64; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc % 4 == 0) {
      std::vector<std::string> values{std::format("k{:05}", doc), "a"};
      if (doc % 3) values.push_back("a");
      // Leave the first block and return to a later term in it.
      if (doc == target) values = {"a", "k30000", "k00100"};
      row.emplace_back("labels", std::move(values));
    }
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader oracle(*source, snapshot);
  auto& postings = oracle.segments().front().postingsReader();
  auto& core = postings.core();
  const auto& field = *postings.fieldInfo("labels");
  ASSERT_TRUE(field.docsBitmap());
  ASSERT_GT(field.termBlockCount(), 1);
  MonoReader ends = MonoReader::openEndValueRanks(postings, field);
  auto rank = target / 4;
  auto value = ends.valueAt(rank - 1);
  auto packed = OrdColReader::Points(field, core, postings.maxDoc()).directWindow(value);
  auto ordinal = packed.slice;
  MonotonicPoints<uint32_t> endpoint(field.endValueRanks(), field.docsWithField, {});
  auto descriptor = endpoint.descriptors();
  auto info = loadUnaligned<NumBlockInfo>(core.slice(descriptor, PartKind::COLUMN_INDEX).data() + descriptor.bytes - sizeof(NumBlockInfo));
  ASSERT_TRUE(info.forPacked());
  ++info.baseBits;
  auto offsets = field.termBlockOffsets();
  auto bitmap = field.docsBitmap();
  auto bitmapBytes = core.slice(bitmap, PartKind::DOCS_BITMAP);
  using BitSet = screaming::BitSet;
  using Bucket = BitSet::BucketDescriptor;
  auto bucketCount = loadUnaligned<uint16_t>(bitmapBytes.data() + bitmap.bytes - sizeof(uint16_t));
  ASSERT_EQ(2u, bucketCount);
  auto directoryStart = bitmap.bytes - sizeof(uint16_t) - bucketCount * sizeof(Bucket);
  auto first = loadUnaligned<Bucket>(bitmapBytes.data() + directoryStart);
  ASSERT_EQ(0u, first.offset);
  ASSERT_GT(first.size + 1, BitSet::BUCKET_SPARSE_MAX);
  constexpr auto groupBits = (1 << BitSet::RANK_INDEX_SHIFT) * 64;
  auto checkpoint = bitmap.subSlice(BitSet::RANK_INDEX_OFFSET + target / groupBits * sizeof(uint16_t), sizeof(uint16_t));
  auto badBucket = bitmap.subSlice(directoryStart + offsetof(Bucket, offset), sizeof(first.offset));
  enum class InvalidPart { BUCKET, NO_BUCKETS, CHECKPOINT, RANK, TERMINAL, HIGH, PAIR, TERM_HEADER, TERM_LENGTHS };
  const std::pair<InvalidPart, field_parts::Slice> edits[] = {
      {InvalidPart::BUCKET, badBucket},
      {InvalidPart::NO_BUCKETS, bitmap.subSlice(bitmap.bytes - sizeof(uint16_t), sizeof(uint16_t))},
      {InvalidPart::CHECKPOINT, checkpoint}, {InvalidPart::RANK, checkpoint},
      {InvalidPart::TERMINAL, descriptor.subSlice(descriptor.bytes - sizeof(info), sizeof(info))},
      {InvalidPart::HIGH, ordinal}, {InvalidPart::PAIR, offsets},
      {InvalidPart::TERM_HEADER, field.terms()->dictionaryBlocks().subSlice(0, 16)},
      // Suffix lengths in the middle of the first block. Its first terms still decode.
      {InvalidPart::TERM_LENGTHS, field.terms()->dictionaryBlocks().subSlice(80, 16)},
  };
  for (auto [edit, part] : edits) {
    SCOPED_TRACE((int)edit);
    std::vector<char> damage(part.bytes, (char)0xff);
    if (edit == InvalidPart::BUCKET) {
      constexpr uint32_t beyondBitmap = UINT32_MAX & ~(BitSet::BLOCK_ALIGN - 1);
      memcpy(damage.data(), &beyondBitmap, sizeof(beyondBitmap));
    }
    if (edit == InvalidPart::NO_BUCKETS) std::ranges::fill(damage, (char)0);
    if (edit == InvalidPart::RANK) {
      constexpr uint16_t beyondPresent = 50000;
      ASSERT_GT(beyondPresent, field.docsWithField);
      memcpy(damage.data(), &beyondPresent, sizeof(beyondPresent));
    }
    if (edit == InvalidPart::TERMINAL) memcpy(damage.data(), &info, sizeof(info));
    if (edit == InvalidPart::HIGH) {
      // A RANK column stores each ordinal less one: all ones decode past the dictionary.
      auto original = core.slice(ordinal, PartKind::COLUMN);
      damage.assign(original.data(), original.data() + original.size());
      auto width = OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1);
      ASSERT_GT(LinearPack::mask32(width), (uint64_t)field.indexedTotals().numTerms - 1);
      auto at = (uint64_t)value * width - 8 * packed.window.offset;
      for (auto bit = at; bit < at + width; ++bit) damage[bit / 8] |= (char)(1u << (bit & 7));
    }
    if (edit == InvalidPart::PAIR) {
      auto original = core.slice(offsets, PartKind::TERM_OFFSETS);
      damage.assign(original.data(), original.data() + original.size());
      // Block zero's end becomes zero while the later offsets remain intact.
      MemPool pool;
      TermsEnum terms(pool, postings, field, TermsEnum::Exact());
      auto bit = terms.offsetBit(1);
      for (auto n = bit; n < 2 * bit; ++n) damage[n / 8] &= (char)~(1u << (n % 8));
    }
    auto damaged = replaceArrayBytes(*source, snapshot, core, part, damage);
    enum class Path { MAPPED, FULL_TICKET, TICKET_PROBE_MISS, EXACT, FINITE };
    for (auto path : {Path::MAPPED, Path::FULL_TICKET, Path::TICKET_PROBE_MISS, Path::EXACT, Path::FINITE}) {
      SCOPED_TRACE((int)path);
      bool ticket = path == Path::FULL_TICKET || path == Path::TICKET_PROBE_MISS;
      if (ticket && !GetParam()) continue;
      // Readers of one dictionary block trust the bytes inside it.
      if ((edit == InvalidPart::TERM_HEADER || edit == InvalidPart::TERM_LENGTHS) && path != Path::MAPPED && path != Path::FULL_TICKET) continue;
      if (path == Path::TICKET_PROBE_MISS && edit != InvalidPart::BUCKET && edit != InvalidPart::CHECKPOINT) continue;
      auto counts = cache(ticket);
      StrictDirectory directory(damaged, counts, StrictWholeFiles::DENY);
      auto req = localReq(helper.getSearchEngine());
      Directory& open = path == Path::MAPPED ? static_cast<Directory&>(*damaged) : directory;
      req->reader = std::make_shared<IndexReader>(open, snapshot);
      if (path == Path::FINITE) req->setReadPinLimit(16 * CHUNK);
      ReadFrameBinding binding({&req->readScope, &req->control});
      auto& reader = req->reader->segments().front().postingsReader();
      const auto& record = *reader.fieldInfo("labels");
      if (ticket) {
        OperationReadScope warm;
        warm.scope.pin(reader.core().part(record.docsBitmap(), PartKind::DOCS_BITMAP).whole());
        auto dictionary = reader.core().part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole();
        if (path == Path::FULL_TICKET) {
          warm.scope.pin(dictionary);
          warm.scope.pin(reader.core().part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
          warm.scope.pin(reader.core().part(record.endValueRanks(), PartKind::COLUMN_INDEX).whole());
          warm.scope.pin(reader.core().part(record.ordColumn()->values(), PartKind::COLUMN).whole());
        } else {
          ASSERT_FALSE(warm.scope.tryPin(dictionary));
        }
      }
      auto& type = *req->reader->schema()->getFieldTypePtr("labels");
      std::array<RowIndex, 2> order{0, 1};
      std::array hits{segdoc(0, target), segdoc(0, target)};
      std::array<api::ArrStr, 2> output;
      RetrievalBatch batch(*req);
      auto project = [&] {
        if (path == Path::MAPPED) {
          loadStrColForSegment(*req, *req->reader, &record, type, order, hits, {}, output, nullptr,
                               req->mr, NativeValueOutput());
        } else {
          loadCachedStrColForSegment(*req, *req->reader, &record, type, order, hits, {}, output,
                                     nullptr, req->mr, NativeValueOutput(), batch);
          batch.resolve();
        }
      };
      bool whole = path == Path::MAPPED || path == Path::FULL_TICKET;
      if (whole && edit == InvalidPart::CHECKPOINT) {
        EXPECT_NO_THROW(project());
        EXPECT_FALSE(output[0].v.empty());
        EXPECT_EQ(output[0].v.data(), output[1].v.data());
      } else {
        EXPECT_THROW(project(), SegmentCorruptError);
        EXPECT_TRUE(output[0].v.empty());
        EXPECT_TRUE(output[1].v.empty());
      }
      EXPECT_EQ(0u, req->readPinnedBytes());
    }
  }
}

// Any prediction record gives values of the field or a corrupt segment error, on every array path.
// Any dictionary block gives two values a row or that error where the array projection checks it.
TEST_P(RetrievalBatchTest, PredictedArrayDamagedBytes) {
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> docs;
  std::set<std::string, std::less<>> vocabulary;
  constexpr int32_t count = 3000; // Two values each, so the second block is a tail.
  for (int32_t doc = 0; doc < count; ++doc) {
    std::vector<std::string> values{std::format("k{:04}", doc * 7919 % 1500), std::format("m{:04}", doc % 1200)};
    vocabulary.insert(values.begin(), values.end());
    docs.push_back(flatdoc("id", std::to_string(doc), "labels", std::move(values)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader oracle(*source, snapshot);
  auto& postings = oracle.segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("labels");
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
  using Record = OrdColumnFormat::PredictedBlockInfo;
  auto metadata = field.ordBlockMetadata(postings.maxDoc());
  ASSERT_EQ(2 * sizeof(Record), metadata.bytes);
  auto view = postings.core().slice(metadata, PartKind::COLUMN_INDEX);
  const std::vector<char> original(view.begin(), view.end());
  ASSERT_GT(loadUnaligned<Record>(original.data()).bits, 0);

  // Both ends of the column, the rows on either side of the block join, and two terms of the first
  // dictionary block, the later one first.
  std::vector hits{segdoc(0, 5), segdoc(0, 2047), segdoc(0, 2048), segdoc(0, count - 1)};
  for (int32_t term : {20, 9}) {
    int32_t doc = 0;
    while (doc * 7919 % 1500 != term) ++doc;
    hits.push_back(segdoc(0, doc));
  }
  std::ranges::sort(hits);
  std::vector<RowIndex> order(hits.size());
  std::iota(order.begin(), order.end(), 0);

  enum class Path { MAPPED, FULL_TICKET, EXACT, FINITE };
  auto run = [&](field_parts::Slice part, const std::vector<char>& bytes, bool mustThrow) {
    bool dictionary = !(part == metadata);
    auto damaged = replaceArrayBytes(*source, snapshot, postings.core(), part, bytes);
    for (auto path : {Path::MAPPED, Path::FULL_TICKET, Path::EXACT, Path::FINITE}) {
      // Readers of one dictionary block trust the bytes inside it.
      if (dictionary && path != Path::MAPPED && path != Path::FULL_TICKET) continue;
      SCOPED_TRACE((int)path);
      bool ticket = path == Path::FULL_TICKET;
      if (ticket && !GetParam()) continue;
      auto counts = cache(ticket);
      StrictDirectory directory(damaged, counts, StrictWholeFiles::DENY);
      auto req = localReq(helper.getSearchEngine());
      Directory& open = path == Path::MAPPED ? static_cast<Directory&>(*damaged) : directory;
      req->reader = std::make_shared<IndexReader>(open, snapshot);
      if (path == Path::FINITE) req->setReadPinLimit(16 * CHUNK);
      ReadFrameBinding binding({&req->readScope, &req->control});
      auto& reader = req->reader->segments().front().postingsReader();
      const auto& record = *reader.fieldInfo("labels");
      if (ticket) {
        OperationReadScope warm;
        auto pin = [&](field_parts::Slice slice, PartKind kind) { warm.scope.pin(reader.core().part(slice, kind).whole()); };
        pin(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
        if (auto offsets = record.termBlockOffsets()) pin(offsets, PartKind::TERM_OFFSETS);
        pin(record.endValueRanks(), PartKind::COLUMN_INDEX);
        pin(record.ordColumn()->values(), PartKind::COLUMN);
        pin(record.ordBlockMetadata(reader.maxDoc()), PartKind::COLUMN_INDEX);
      }
      auto& type = *req->reader->schema()->getFieldTypePtr("labels");
      std::vector<api::ArrStr> output(hits.size());
      RetrievalBatch batch(*req);
      bool threw = false;
      try {
        if (path == Path::MAPPED) {
          loadStrColForSegment(*req, *req->reader, &record, type, order, hits, {}, output, nullptr,
                               req->mr, NativeValueOutput());
        } else {
          loadCachedStrColForSegment(*req, *req->reader, &record, type, order, hits, {}, output,
                                     nullptr, req->mr, NativeValueOutput(), batch);
          batch.resolve();
        }
        for (const auto& row : output) {
          EXPECT_EQ(2u, row.v.size());
          for (auto value : row.v) EXPECT_TRUE(dictionary || vocabulary.contains(value)) << value;
        }
      } catch (const SegmentCorruptError&) { threw = true; }
      if (mustThrow) { EXPECT_TRUE(threw); }
      EXPECT_EQ(0u, req->readPinnedBytes());
    }
  };
  run(metadata, original, false);
  for (size_t block = 0; block < 2; ++block) {
    SCOPED_TRACE(block);
    auto edit = [&](auto&& change) {
      auto bytes = original;
      auto record = loadUnaligned<Record>(bytes.data() + block * sizeof(Record));
      change(record);
      memcpy(bytes.data() + block * sizeof(Record), &record, sizeof(record));
      run(metadata, bytes, true);
    };
    edit([](Record& record) { record.bits = 33; });
    edit([](Record& record) { record.bits = 255; });
    edit([&](Record& record) { record.payloadOffset = field.ordColumn()->valuesBytes; });
    edit([](Record& record) { record.payloadOffset = UINT64_MAX - 7; });
    edit([](Record& record) { record.intercept = INT64_MIN; });
    edit([](Record& record) { record.intercept = INT64_MAX; });
  }
  for (size_t at = 0; at < original.size(); ++at) {
    SCOPED_TRACE(at);
    for (int value : {0x00, 0x7f, 0x80, 0xff, (uint8_t)original[at] ^ 1}) {
      if ((char)value == original[at]) continue;
      auto bytes = original;
      bytes[at] = (char)value;
      run(metadata, bytes, false);
    }
  }
  auto terms = field.terms()->dictionaryBlocks().subSlice(0, 256);
  auto blocks = postings.core().slice(terms, PartKind::TERM_BLOCKS);
  const std::vector<char> block(blocks.begin(), blocks.end());
  for (size_t at = 0; at < block.size(); ++at) {
    SCOPED_TRACE(at);
    for (int value : {0x00, 0x7f, 0xff, (uint8_t)block[at] + 1}) {
      if ((char)value == block[at]) continue;
      auto bytes = block;
      bytes[at] = (char)value;
      run(terms, bytes, false);
    }
  }
}

TEST_P(RetrievalBatchTest, DirectArrayMalformedEndGap) {
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  const std::vector input{flatdoc("id", "x", "labels", vecs("a")),
                          flatdoc("id", "absent"),
                          flatdoc("id", "y", "labels", vecs("b", "c")),
                          flatdoc("id", "z", "labels", vecs("a", "b"))};
  ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& oracle = mapped.segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("labels");
  ASSERT_EQ(3, field.docsWithField);
  ASSERT_EQ(5, field.numValues);
  ASSERT_TRUE(field.docsBitmap());
  MonotonicPoints<uint32_t> ends(field.endValueRanks(), field.docsWithField, {});
  NumBlockInfo descriptor;
  descriptor.baseBits = 4;
  descriptor.scaledSlope = 1LL << (NumColumnFormat::SLOPE_SHIFT - 1);
  auto damaged = replaceArrayBytes(*source, snapshot, oracle.core(), ends.descriptors(),
                                  std::span((const char*)&descriptor, sizeof(descriptor)));
  IndexReader check(*damaged, snapshot);
  auto& checkReader = check.segments().front().postingsReader();
  auto altered = MonoReader::openEndValueRanks(checkReader, *checkReader.fieldInfo("labels"));
  ASSERT_EQ(4, altered.valueAt(0));
  ASSERT_EQ(5, altered.valueAt(2));

  enum class Mode { MAPPED, FULL_TICKET, FINITE };
  for (auto mode : {Mode::MAPPED, Mode::FULL_TICKET, Mode::FINITE}) {
    if (mode == Mode::FULL_TICKET && !GetParam()) continue;
    SCOPED_TRACE((int)mode);
    auto counts = cache(mode == Mode::FULL_TICKET);
    StrictDirectory directory(damaged, counts, StrictWholeFiles::DENY);
    auto req = localReq(helper.getSearchEngine());
    Directory& open = mode == Mode::MAPPED ? static_cast<Directory&>(*damaged) : directory;
    req->reader = std::make_shared<IndexReader>(open, snapshot);
    if (mode == Mode::FINITE) req->setReadPinLimit(16 * CHUNK);
    ReadFrameBinding binding({&req->readScope, &req->control});
    auto& reader = req->reader->segments().front().postingsReader();
    const auto& record = *reader.fieldInfo("labels");
    if (mode == Mode::FULL_TICKET) {
      TestReadScope warm;
      for (auto [part, kind] : {std::pair(record.docsBitmap(), PartKind::DOCS_BITMAP),
                               std::pair(record.endValueRanks(), PartKind::COLUMN_INDEX),
                               std::pair(record.ordColumn()->values(), PartKind::COLUMN),
                               std::pair(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS),
                               std::pair(record.termBlockOffsets(), PartKind::TERM_OFFSETS)}) {
        currentReadScope()->pin(reader.core().part(part, kind).whole());
      }
    }
    const std::array docs{segdoc(0, 0)};
    std::array<RowIndex, 1> order{0};
    std::array<api::ArrStr, 1> output;
    auto& type = *req->reader->schema()->getFieldTypePtr("labels");
    RetrievalBatch batch(*req);
    auto project = [&] {
      if (mode == Mode::MAPPED) {
        loadStrColForSegment(*req, *req->reader, &record, type, order, docs, {}, output, nullptr,
                             req->mr, NativeValueOutput());
      } else {
        loadCachedStrColForSegment(*req, *req->reader, &record, type, order, docs, {}, output,
                                   nullptr, req->mr, NativeValueOutput(), batch);
        batch.resolve();
      }
    };
    if (mode == Mode::FINITE) {
      EXPECT_THROW(project(), SegmentCorruptError);
      EXPECT_TRUE(output[0].v.empty());
    } else {
      EXPECT_NO_THROW(project());
      EXPECT_EQ(4u, output[0].v.size());
    }
  }
}

TEST_P(RetrievalBatchTest, DirectArrayCutsDescriptorCoverageBeforeProbing) {
  if (!GetParam()) GTEST_SKIP() << "requires native physical geometry";
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t block = NumColumnFormat::BLOCK_SIZE;
  std::vector<Doc> docs;
  for (int32_t d = 0; d <= 2 * block; ++d) {
    docs.push_back(flatdoc("id", std::to_string(d), "labels", d % 3 ? vecs("a", "b") : vecs("c", "a", "c")));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& oracle = mapped.segments().front().postingsReader();
  auto& core = oracle.core();
  const auto& field = *oracle.fieldInfo("labels");
  auto ends = field.endValueRanks();
  MonotonicPoints<uint32_t> points(ends, field.docsWithField, {});
  ASSERT_EQ(3 * sizeof(NumBlockInfo), points.descriptors().bytes);
  constexpr uint64_t chunk = 8ULL << 20;
  auto suffix = 2 * chunk - sizeof(NumBlockInfo) - kReadViewSlack;
  auto start = suffix - points.payload().bytes;
  auto tail = std::string(chunk, '\0');
  const std::array parts{core.slice(ends, PartKind::COLUMN_INDEX), ReadView(tail.data(), tail.size())};
  RelocatedPart relocated(*source, snapshot, oracle, parts, start);
  auto counts = cache(false, chunk);
  StrictDirectory dir(relocated.dir, counts, StrictWholeFiles::DENY);
  auto changed = SegmentCore::create(dir, core.id(), core.epoch(), relocated.manifest);
  auto& reader = changed->rootReader();
  const auto& record = *reader.fieldInfo("labels");
  // Relocate the decoded sidecar slice without rewriting the rest of the catalog.
  auto mask = record.partSet().mask() & ((1u << (unsigned)FieldPart::VALUE_RANKS) - 1);
  auto* bytes = (char*)const_cast<DecodedFieldRecord*>(&record);
  auto offset = loadUnaligned<PartOffset>(bytes + sizeof(record) + std::popcount((unsigned)mask) * sizeof(PartOffset));
  auto* slot = (field_parts::Slice*)(bytes + offset);
  ASSERT_EQ(ends.location, slot->location);
  ASSERT_EQ(ends.bytes, slot->bytes);
  slot->location = seg_location(relocated.file, start);
  auto index = relocated.open(dir, snapshot, changed);
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadFrameBinding binding({&req->readScope, &req->control});
  size_t probes = 0;
  counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
    if (file != relocated.name || kind != PartKind::COLUMN_INDEX || extent.offset() < suffix) return;
    EXPECT_EQ(sizeof(NumBlockInfo), extent.length());
    ++probes;
  });
  auto clear = scope_guard([&] { counts->observeChecks({}); });
  const std::array selected{segdoc(0, 0), segdoc(0, block + 1)};
  std::array<RowIndex, 2> order{0, 1};
  std::array<api::ArrStr, 2> output;
  auto& type = *index->schema()->getFieldTypePtr("labels");
  RetrievalBatch batch(*req);
  loadCachedStrColForSegment(*req, *index, &record, type, order, selected, {}, output, nullptr,
                             req->mr, NativeValueOutput(), batch);
  batch.resolve();
  EXPECT_GE(probes, 3u);
  EXPECT_TRUE(std::ranges::equal(output[0].v, vecs("c", "a", "c")));
  EXPECT_TRUE(std::ranges::equal(output[1].v, vecs("a", "b")));
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, DirectArrayCancellationAndPublication) {
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t target = 228;
  std::vector<std::string> terms;
  for (int i = 0; i < 401; ++i) terms.push_back(std::format("key{:04}", i));
  std::vector<Doc> docs;
  for (int32_t doc = 0; doc < 704; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc == target) row.emplace_back("labels", terms);
    else if (doc % 4 == 0) row.emplace_back("labels", doc % 3 ? vecs("a", "b") : vecs("a", "b", "c"));
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(dir, snapshot);
  auto& reader = index->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo("labels");
  {
    TestReadScope warm;
    for (auto [slice, kind] : {std::pair(field.endValueRanks(), PartKind::COLUMN_INDEX),
                              std::pair(field.docsBitmap(), PartKind::DOCS_BITMAP),
                              std::pair(field.ordColumn()->values(), PartKind::COLUMN),
                              std::pair(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                              std::pair(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS)}) {
      currentReadScope()->pin(reader.core().part(slice, kind).whole());
    }
  }

  enum class Mode { FINISH, PLANNING, MID_ROW, FANOUT };
  for (auto mode : {Mode::FINISH, Mode::PLANNING, Mode::MID_ROW, Mode::FANOUT}) {
    SCOPED_TRACE((int)mode);
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    std::stop_source stop;
    req->control.setStopToken(stop.get_token());
    ReadFrameBinding binding({&req->readScope, &req->control});
    std::vector<segdoc> hits(257, segdoc(0, target));
    std::vector<RowIndex> order(hits.size());
    std::iota(order.begin(), order.end(), 0);
    std::vector<api::ArrStr> output(hits.size());
    static thread_local std::set<std::string_view>* writes;
    static thread_local std::stop_source* midRow;
    std::set<std::string_view> copies;
    writes = &copies;
    midRow = mode == Mode::MID_ROW ? &stop : nullptr;
    auto convert = +[](std::string_view term, std::pmr::memory_resource& memory) {
      auto copy = api::build::arenaStr(memory, term);
      EXPECT_TRUE(writes->insert(copy).second);
      if (midRow && writes->size() == 130) midRow->request_stop();
      return copy;
    };
    if (mode == Mode::PLANNING) {
      Signal::listen("retrievalArrayIntervalPoll", [&](void* offset, void*, void*) -> void* {
        if (*(const size_t*)offset == 128) stop.request_stop();
        return nullptr;
      });
    }
    if (mode == Mode::FANOUT) {
      Signal::listen("retrievalArrayPublicationPoll", [&](void* offset, void*, void*) -> void* {
        if (*(const uint64_t*)offset == 128) stop.request_stop();
        return nullptr;
      });
    }
    auto clear = scope_guard([] {
      Signal::unlisten("retrievalArrayIntervalPoll");
      Signal::unlisten("retrievalArrayPublicationPoll");
    });
    auto before = counts->sourceCalls();
    RetrievalBatch batch(*req);
    auto project = [&] {
      batch.loadOrdinalArrays(reader, field, order, hits, {{}, output, nullptr, &req->mr, convert, {}});
      batch.resolve();
    };
    switch (mode) {
      case Mode::FINISH:
        project();
        EXPECT_EQ(terms.size(), copies.size());
        EXPECT_TRUE(std::ranges::all_of(output, [&](const auto& row) {
          return row.v.data() == output.front().v.data() && std::ranges::equal(terms, row.v);
        }));
        break;
      case Mode::PLANNING:
        EXPECT_THROW(project(), RequestInterrupted);
        EXPECT_TRUE(copies.empty());
        EXPECT_TRUE(std::ranges::all_of(output, [](const auto& row) { return row.v.empty(); }));
        break;
      case Mode::MID_ROW:
        EXPECT_THROW(project(), RequestInterrupted);
        EXPECT_GT(copies.size(), 128u);
        EXPECT_LE(copies.size(), 256u);
        EXPECT_TRUE(std::ranges::all_of(output, [](const auto& row) { return row.v.empty(); }));
        break;
      case Mode::FANOUT:
        EXPECT_THROW(project(), RequestInterrupted);
        EXPECT_EQ(terms.size(), copies.size());
        EXPECT_TRUE(std::ranges::all_of(std::span(output).first(128), [&](const auto& row) {
          return row.v.data() == output.front().v.data() && std::ranges::equal(terms, row.v);
        }));
        EXPECT_TRUE(std::ranges::all_of(std::span(output).subspan(128), [](const auto& row) { return row.v.empty(); }));
        break;
    }
    EXPECT_EQ(before, counts->sourceCalls());
    EXPECT_EQ(0u, req->readPinnedBytes());
  }
}

TEST_P(RetrievalBatchTest, OrdinalArrayWriterAnswersAcrossStoredFallback) {
  CollectionHelper helper;
  helper.getIndexWriter()->setMergeFactor(32);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  for (bool stored : {false, true}) {
    OrdColWriterSettings::setFormatOverrideForTests(stored ? Format::PREDICTED : Format::DIRECT);
    SchemaBuilder schema;
    for (auto name : {"array_s", "sorted_s", "array_ip"}) {
      auto& field = schema.field(name);
      field.type = std::string_view(name) == "array_ip" ? api::FieldDef::FieldClass::IP : api::FieldDef::FieldClass::STRING;
      field.multi = std::string_view(name) == "sorted_s" ? api::FieldDef::MultiMode::SET : api::FieldDef::MultiMode::ARRAY;
      field.column = true;
      field.stored = stored && field.type == api::FieldDef::FieldClass::STRING;
    }
    schema.set(helper.collection());
    auto id = stored ? "new" : "old";
    auto set = stored ? vecs("", "a", "z") : vecs("z", "", "a", "z");
    ASSERT_TRUE(helper.indexAll({flatdoc("id", id, "order_i", (int64_t)stored, "body_t", id,
        "array_s", vecs("z", "", "a", "z"), "sorted_s", std::move(set),
        "array_ip", vecs("2001:0db8::1", "::ffff:10.0.0.1", "2001:db8::2"))}, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto expected = rows({flatdoc("body_t", "old", "array_s", vecs("z", "", "a", "z"),
      "sorted_s", vecs("", "a", "z"), "array_ip", vecs("2001:db8::1", "10.0.0.1", "2001:db8::2")),
      flatdoc("body_t", "new", "array_s", vecs("z", "", "a", "z"),
      "sorted_s", vecs("", "a", "z"), "array_ip", vecs("2001:db8::1", "10.0.0.1", "2001:db8::2"))});
  enum class Mode { RECORDING, HEADROOM, FINITE };
  for (auto mode : {Mode::RECORDING, Mode::HEADROOM, Mode::FINITE}) {
    SCOPED_TRACE((int)mode);
    bool ticket = mode == Mode::HEADROOM;
    if (ticket && !GetParam()) continue;
    auto counts = cache(ticket);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(dir, snapshot);
    ASSERT_EQ(2u, index->segments().size());
    for (auto name : {"array_s", "sorted_s", "array_ip"}) {
      const auto& field = *index->segments().front().postingsReader().fieldInfo(name);
      ASSERT_TRUE(field.endValueRanks());
      ASSERT_EQ(field_parts::OrdMode::DIRECT, field.ordColumn()->mode);
      const auto& predicted = *index->segments().back().postingsReader().fieldInfo(name);
      ASSERT_EQ(field_parts::OrdMode::PREDICTED, predicted.ordColumn()->mode);
    }
    auto query = [&] {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      if (mode == Mode::FINITE) req->setReadPinLimit(32 * CHUNK);
      auto& op = req->topDocs().allQuery().fields({"body_t", "array_s", "sorted_s", "array_ip"}).limit(2);
      qb::sort(op, "order_i", qb::ASC);
      req->execute(-2);
      EXPECT_OK(req);
      return rows(req->getAllDocs());
    };
    EXPECT_EQ(expected, query());
    auto reads = counts->sourceCalls();
    EXPECT_EQ(expected, query());
    EXPECT_EQ(reads, counts->sourceCalls());
  }
}

TEST_P(RetrievalBatchTest, OrdinalArrayWindowsAcrossEncodings) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "needs a writer directory with direct reads";
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  helper.getIndexWriter()->setMergeFactor(32);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr size_t block = OrdColReader::BLOCK_SIZE;
  std::vector<std::string> large(2 * block + 1, "a");
  for (size_t i = block; i < 2 * block; i += 2) large[i] = "z";
  large.back().clear();
  auto small = vecs("z", "", "a", "z");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "direct", "labels", large)}, UpdateMessage::COMMIT).success);
  OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  std::vector<Doc> docs{flatdoc("id", "predicted", "labels", large), flatdoc("id", "tail", "labels", small)};
  // Widen the second predictor's residuals with terms between a and z.
  for (size_t row = 0; row <= 16; ++row) {
    std::vector<std::string> padding;
    for (size_t at = row * block; at < (row + 1) * block; ++at) padding.push_back("m" + std::to_string(at));
    docs.push_back(flatdoc("id", "padding" + std::to_string(row), "labels", std::move(padding)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto mapped = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(2u, mapped->segments().size());
  auto& predicted = mapped->segments().back().postingsReader();
  const auto& field = *predicted.fieldInfo("labels");
  OrdColReader::Points points(field, predicted.core(), predicted.maxDoc());
  auto records = points.bindMetadata(predicted.core().slice(points.metadataSlice(), PartKind::COLUMN_INDEX));
  EXPECT_EQ(0u, records.blockAt(0).record().bits);
  auto residual = points.residualWindow(block, 2 * block - 1, records.blockAt(1));
  ASSERT_GT(residual.slice.bytes, 2 * CHUNK);

  auto project = [&](const std::shared_ptr<IndexReader>& index, bool cached, uint64_t pinLimit) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    if (pinLimit) req->setReadPinLimit(pinLimit);
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    std::array<RowIndex, 4> order{0, 1, 2, 3};
    const std::array hits{segdoc(0, 0), segdoc(1, 0), segdoc(1, 0), segdoc(1, 1)};
    std::array<api::ArrStr, 4> out;
    auto& type = *index->schema()->getFieldTypePtr("labels");
    for (size_t seg = 0; seg < 2; ++seg) {
      auto rows = seg ? std::span(order).subspan(1) : std::span(order).first(1);
      auto* record = index->segments()[seg].postingsReader().fieldInfo("labels");
      if (cached) {
        loadCachedStrColForSegment(*req, *index, record, type, rows, hits, {}, out, nullptr,
                                   req->mr, NativeValueOutput(), batch);
      } else {
        loadStrColForSegment(*req, *index, record, type, rows, hits, {}, out, nullptr,
                             req->mr, NativeValueOutput());
      }
    }
    batch.resolve();
    for (size_t i = 0; i < 3; ++i) EXPECT_TRUE(std::ranges::equal(large, out[i].v));
    EXPECT_EQ(out[1].v.data(), out[2].v.data());
    EXPECT_TRUE(std::ranges::equal(small, out[3].v));
    EXPECT_EQ(0u, req->readPinnedBytes());
    if (pinLimit) {
      EXPECT_LE(req->readPinnedPeak(), pinLimit);
    }
  };
  project(mapped, false, 0);
  for (bool ticket : {false, true}) {
    if (ticket && !GetParam()) continue;
    auto counts = cache(ticket);
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    project(cached, true, 0);
    auto reads = counts->sourceCalls();
    project(cached, true, 0);
    EXPECT_EQ(reads, counts->sourceCalls());
    if (!ticket) {
      ASSERT_GT(counts->discardUnpinned(), 0u);
      project(cached, true, 2 * CHUNK);
      EXPECT_GT(counts->sourceCalls(), reads);
    }
  }
}

TEST_P(RetrievalBatchTest, FiniteScalarAndArrayShareFourOrdinalWaves) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> docs;
  constexpr int32_t selected = 17;
  for (int32_t doc = 0; doc < 4096; ++doc) {
    auto word = [](int32_t value) { return std::format("term-{:04}", value % 257); };
    docs.push_back(flatdoc("id", std::to_string(doc), "code_s", word(doc * 17),
                          "labels", vecs(word(doc * 37), word(doc * 37 + (doc == selected ? 0 : 31)))));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& reader = mapped.segments().front().postingsReader();
  auto& core = reader.core();
  const std::array fields{reader.fieldInfo("code_s"), reader.fieldInfo("labels")};
  const std::string padding(CHUNK, '\0');
  uint64_t cursor = CHUNK;
  std::array<uint64_t, 2> dictionaries, columns;
  std::vector<ReadView> parts;
  auto alignEnd = [&](uint64_t bytes) {
    size_t pad = (size_t)(luxir::alignUp(cursor + bytes, CHUNK) - cursor - bytes);
    parts.emplace_back(padding.data(), pad);
    cursor += pad;
    return cursor;
  };
  auto append = [&](field_parts::Slice slice, PartKind kind) {
    if (slice.bytes) parts.push_back(core.slice(slice, kind));
    cursor += slice.bytes;
  };
  for (size_t i = 0; i < fields.size(); ++i) {
    const auto& field = *fields[i];
    ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
    auto blocks = field.terms()->dictionaryBlocks();
    auto payload = field.ordColumn()->values();
    ASSERT_TRUE(field.termBlockOffsets());
    ASSERT_TRUE(payload);
    dictionaries[i] = alignEnd(blocks.bytes);
    append(blocks, PartKind::TERM_BLOCKS);
    append(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    append(field.termTrie(), PartKind::TERM_TRIE);
    alignEnd(0);
    columns[i] = alignEnd(payload.bytes);
    append(payload, PartKind::COLUMN);
    append(field.ordBlockMetadata(reader.maxDoc()), PartKind::COLUMN_INDEX);
    alignEnd(0);
  }
  RelocatedPart relocated(*source, snapshot, reader, parts, CHUNK);
  auto counts = cache();
  StrictDirectory directory(relocated.dir, counts, StrictWholeFiles::DENY);
  auto changed = SegmentCore::create(directory, core.id(), core.epoch(), relocated.manifest);
  auto& postings = changed->rootReader();
  for (size_t i = 0; i < fields.size(); ++i) {
    auto& field = *postings.fieldInfo((std::string_view)fields[i]->name);
    const_cast<field_parts::Terms*>(field.terms())->location = seg_location(relocated.file, dictionaries[i]);
    const_cast<field_parts::OrdColumn*>(field.ordColumn())->location = seg_location(relocated.file, columns[i]);
  }

  auto req = localReq(helper.getSearchEngine());
  req->reader = relocated.open(directory, snapshot, changed);
  req->setReadPinLimit(16 * CHUNK);
  ReadFrameBinding binding({&req->readScope, &req->control});
  auto& array = *postings.fieldInfo("labels");
  req->readScope.pin(changed->part(array.endValueRanks(), PartKind::COLUMN_INDEX).whole());
  uint64_t entry = req->readPinnedBytes();
  OrdinalRoundCapture trace(*counts, false);
  RetrievalBatch batch(*req);
  const std::array order{(RowIndex)0};
  const std::array hits{segdoc(0, selected)};
  std::array<std::string_view, 1> single;
  std::array<api::ArrStr, 1> multiple;
  auto copy = +[](std::string_view term, std::pmr::memory_resource& memory) { return api::build::arenaStr(memory, term); };
  batch.deferOrdinalRows(postings, *postings.fieldInfo("code_s"), order, hits, {single, {}, nullptr, &req->mr, copy, {}});
  batch.loadOrdinalArrays(postings, array, order, hits, {{}, multiple, nullptr, &req->mr, copy, {}}, true);
  batch.resolve();
  EXPECT_EQ(std::get<std::string>(docs[selected][1].val), single[0]);
  EXPECT_TRUE(std::ranges::equal(std::get<std::vector<std::string>>(docs[selected][2].val), multiple[0].v));
  const auto firstRecord = OrdinalRoundCapture::Ask(PartKind::COLUMN_INDEX,
      columns[0] + fields[0]->ordColumn()->valuesBytes, sizeof(OrdColReader::PredictedBlockInfo));
  auto first = std::ranges::find_if(trace.rounds, [&](const auto& wave) {
    return std::ranges::find(wave, firstRecord) != wave.end();
  });
  ASSERT_EQ(4, trace.rounds.end() - first);
  const std::array kinds{PartKind::COLUMN_INDEX, PartKind::COLUMN, PartKind::TERM_OFFSETS, PartKind::TERM_BLOCKS};
  for (size_t wave = 0; wave < kinds.size(); ++wave) {
    ASSERT_EQ(2u, first[wave].size());
    for (auto ask : first[wave]) EXPECT_EQ(kinds[wave], std::get<0>(ask));
  }
  EXPECT_EQ(entry, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, SeparatedArrayPairsShareOnePredictionAndDictionaryWave) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t block = OrdColReader::BLOCK_SIZE;
  auto word = [](int32_t ordinal) {
    SplitMix64 random(ordinal);
    return std::format("{:05}-{:016x}{:016x}", ordinal, random(), random());
  };
  for (bool residual : {false, true}) {
    SCOPED_TRACE(residual);
    helper.clear();
    labelsSchema(helper);
    std::vector<Doc> docs;
    for (int32_t i = 0; i < block; i += 2) {
      docs.push_back(flatdoc("id", std::to_string(i), "labels", vecs(word(i), word(i + 1 + (residual && i == 0)))));
    }
    std::vector<std::string> tail;
    if (residual) tail.push_back(word(1));
    for (int32_t i = block; i < block + 256; ++i) tail.push_back(word(i));
    docs.push_back(flatdoc("id", "tail", "labels", tail));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto writer = helper.getIndexWriter();
    auto source = sourceDirectory(writer);
    auto snapshot = reopenSnapshot(*writer);
    IndexReader mapped(*source, snapshot);
    auto& reader = mapped.segments().front().postingsReader();
    auto& core = reader.core();
    const auto& field = *reader.fieldInfo("labels");
    OrdColReader::Points points(field, core, reader.maxDoc());
    auto payload = field.ordColumn()->values();
    auto metadata = points.metadataSlice();
    auto records = core.slice(metadata, PartKind::COLUMN_INDEX);
    ASSERT_EQ(residual ? 1u : 0u, points.bindMetadata(records).blockAt(0).record().bits);
    ASSERT_LT(payload.bytes, CHUNK);
    ASSERT_FALSE(retrieval::demandWholeDictionary(field.terms()->dictionaryBlocks(), field.termBlockOffsets()));
    auto start = 2 * CHUNK - payload.bytes;
    const std::array parts{payload.bytes ? core.slice(payload, PartKind::COLUMN) : ReadView(), records};
    RelocatedPart relocated(*source, snapshot, reader, parts, start);

    for (bool finite : {false, true}) {
      SCOPED_TRACE(finite);
      auto counts = cache();
      StrictDirectory directory(relocated.dir, counts, StrictWholeFiles::DENY);
      auto changed = SegmentCore::create(directory, core.id(), core.epoch(), relocated.manifest);
      auto& postings = changed->rootReader();
      const auto& record = *postings.fieldInfo("labels");
      const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(relocated.file, start);
      auto req = localReq(helper.getSearchEngine());
      req->reader = relocated.open(directory, snapshot, changed);
      if (finite) req->setReadPinLimit(64 * CHUNK);
      ReadFrameBinding binding({&req->readScope, &req->control});
      {
        TestReadScope warm;
        changed->slice(record.termBlockOffsets(), PartKind::TERM_OFFSETS);
      }
      std::vector<segdoc> hits;
      for (int32_t i = 0; i < 256; i += 2) hits.emplace_back(0, i);
      hits.emplace_back(0, block / 2 - 1);
      std::vector<RowIndex> order(hits.size());
      std::iota(order.begin(), order.end(), 0);
      std::vector<api::ArrStr> result(hits.size());
      OrdinalRoundCapture trace(*counts, false);
      RetrievalBatch batch(*req);
      auto& type = *req->reader->schema()->getFieldTypePtr("labels");
      loadCachedStrColForSegment(*req, *req->reader, &record, type, order, hits, {}, result, nullptr,
                                 req->mr, NativeValueOutput(), batch);
      batch.resolve();
      for (size_t i = 0; i < hits.size(); ++i) {
        EXPECT_TRUE(std::ranges::equal(std::get<std::vector<std::string>>(docs[hits[i].docId()][1].val), result[i].v));
      }
      size_t recordAsks = 0, payloadWaves = 0, dictionaryWaves = 0, sourceWaits = 0;
      const std::array payloadAsks{OrdinalRoundCapture::Ask(PartKind::COLUMN, start, 64),
                                   OrdinalRoundCapture::Ask(PartKind::COLUMN, start + 511, 1)};
      trace.sourceReadsBeforeRound.push_back(counts->sourceReads());
      for (size_t i = 0; i < trace.rounds.size(); ++i) {
        const auto& wave = trace.rounds[i];
        recordAsks += std::ranges::count(wave, OrdinalRoundCapture::Ask(PartKind::COLUMN_INDEX, 2 * CHUNK,
                                                                      sizeof(OrdColReader::PredictedBlockInfo)));
        auto windows = wave | std::views::filter([](const auto& ask) { return std::get<0>(ask) == PartKind::COLUMN; });
        if (!windows.empty()) {
          ++payloadWaves;
          EXPECT_TRUE(std::ranges::equal(payloadAsks, windows));
        }
        dictionaryWaves += std::ranges::any_of(wave, [](const auto& ask) { return std::get<0>(ask) == PartKind::TERM_BLOCKS; });
        if (recordAsks) sourceWaits += trace.sourceReadsBeforeRound[i] != trace.sourceReadsBeforeRound[i + 1];
      }
      EXPECT_EQ(1u, recordAsks);
      EXPECT_EQ((size_t)residual, payloadWaves);
      EXPECT_EQ(1u, dictionaryWaves);
      EXPECT_EQ(2u + residual, sourceWaits);
      EXPECT_EQ(0u, req->readPinnedBytes());
    }
  }
}

TEST_P(RetrievalBatchTest, DirectArrayLateTermHoleKeepsBoundedProgress) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> docs;
  std::vector<std::string> expected(8193, "alpha");
  expected.back() = "m-late";
  docs.push_back(flatdoc("id", "target", "labels", expected));
  SplitMix64 random(73);
  for (int i = 0; i < 3500; ++i) {
    auto key = std::format("{}-{:016x}{:016x}", i < 1750 ? 'b' : 'x', random(), random());
    docs.push_back(flatdoc("id", std::to_string(i), "labels", vecs(key)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  IndexReader direct(*source, snapshot);
  auto& oracle = direct.segments().front().postingsReader();
  auto& field = *oracle.fieldInfo("labels");
  ASSERT_GT(field.terms()->dictionaryBytes, retrieval::COLD_WHOLE_DICTIONARY_BYTES);
  MemPool pool;
  TermsEnum terms(pool, oracle, field);
  ASSERT_TRUE(terms.seek("alpha"));
  auto first = terms.blockPart(terms.blockForOrd((int)terms.ord()).ordinal).slice;
  ASSERT_TRUE(terms.seek("m-late"));
  auto late = terms.blockPart(terms.blockForOrd((int)terms.ord()).ordinal).slice;
  ASSERT_NE(first.location, late.location);

  auto counts = cache();
  StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(directory, snapshot);
  auto& reader = index->segments().front().postingsReader();
  auto& core = reader.core();
  auto lateRange = core.part(late, PartKind::TERM_BLOCKS).whole();
  for (bool cancel : {false, true}) {
    if (cancel) counts->discardUnpinned();
    {
      OperationReadScope warm;
      warm.scope.pin(core.part(field.endValueRanks(), PartKind::COLUMN_INDEX).whole());
      warm.scope.pin(core.part(field.ordColumn()->values(), PartKind::COLUMN).whole());
      warm.scope.pin(core.part(first, PartKind::TERM_BLOCKS).whole());
      warm.scope.pin(core.part(field.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
      ASSERT_FALSE(warm.scope.tryPin(lateRange));
    }
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    std::stop_source stop;
    if (cancel) req->control.setStopToken(stop.get_token());
    ReadFrameBinding binding({&req->readScope, &req->control});
    auto& type = *index->schema()->getFieldTypePtr("labels");
    const std::array selected{segdoc(0, 0), segdoc(0, 0)};
    std::array<RowIndex, 2> rows{0, 1};
    std::array<api::ArrStr, 2> output;
    size_t submits = 0;
    counts->observeRounds([&](auto reads) {
      ++submits;
      EXPECT_TRUE(output[0].v.empty());
      EXPECT_TRUE(output[1].v.empty());
      ASSERT_EQ(1u, reads.size());
      EXPECT_EQ(PartKind::TERM_BLOCKS, reads.front().kind);
      EXPECT_EQ(lateRange.extent().offset(), reads.front().extent.offset());
      EXPECT_EQ(lateRange.extent().length(), reads.front().extent.length());
      if (cancel) stop.request_stop();
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    RetrievalBatch batch(*req);
    loadCachedStrColForSegment(*req, *index, reader.fieldInfo("labels"), type, rows, selected, {}, output, nullptr,
                               req->mr, NativeValueOutput(), batch);
    EXPECT_TRUE(output[0].v.empty());
    if (cancel) {
      EXPECT_THROW(batch.resolve(), RequestInterrupted);
      EXPECT_EQ(1u, submits);
      EXPECT_TRUE(output[0].v.empty());
      EXPECT_TRUE(output[1].v.empty());
      EXPECT_EQ(0u, req->readPinnedBytes());
      continue;
    }
    batch.resolve();
    EXPECT_EQ(1u, submits);
    EXPECT_TRUE(std::ranges::equal(expected, output[0].v));
    EXPECT_EQ(output[0].v.data(), output[1].v.data());
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_LT(req->memoryTracker.peak(), 64u << 10);
    RecordProperty("peak_tracked_bytes", std::to_string(req->memoryTracker.peak()));
  }
}

TEST_P(RetrievalBatchTest, DirectArrayEndPrefixSurvivesReclaim) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  labelsSchema(helper);
  auto previous = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(previous); });
  constexpr int32_t blockSize = NumColumnFormat::BLOCK_SIZE;
  constexpr int32_t docs = 10 * blockSize;
  const std::array ranks{2 * blockSize + 1025, 6 * blockSize + 1025};
  std::vector<Doc> input;
  std::array<std::vector<std::string>, 2> expected;
  SplitMix64 random(57);
  for (int32_t doc = 0; doc < docs; ++doc) {
    auto count = doc >= docs - blockSize ? 2 : 2 + random() % 7;
    std::vector<std::string> values(count, (doc & 1) ? "x" : "y");
    if (doc == ranks[0]) expected[0] = values;
    if (doc == ranks[1]) expected[1] = values;
    input.push_back(flatdoc("id", std::to_string(doc), "labels", std::move(values)));
  }
  ASSERT_TRUE(helper.indexAll(input, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader direct(*source, snapshot);
  auto& oracle = direct.segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("labels");
  MonotonicPoints<uint32_t> ends(field.endValueRanks(), field.docsWithField, {});
  auto descriptors = ends.table(oracle.core().slice(ends.descriptors(), PartKind::COLUMN_INDEX));
  auto run = [&](const std::shared_ptr<Directory>& files, bool malformed, bool declineLoan = false) {
    constexpr uint64_t metadataLimit = 8ULL << 20;
    auto metadata = std::make_shared<StorageMemory>(metadataLimit);
    auto counts = cache(false, CHUNK, {}, declineLoan ? std::make_shared<StorageAllocationAccount>(metadata) : nullptr);
    StrictDirectory directory(files, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto& reader = index->segments().front().postingsReader();
    auto& core = reader.core();
    auto payload = core.part(ends.payload(), PartKind::COLUMN_INDEX);
    auto range = [&](uint32_t doc) {
      uint32_t block = doc / NumColumnFormat::BLOCK_SIZE;
      uint32_t rank = doc % NumColumnFormat::BLOCK_SIZE;
      auto window = ends.block(block, descriptors[block]).window(rank - 1, rank + 1);
      return payload.subrange(descriptors[block].payloadOffset() + window.offset, window.bytes);
    };
    auto prefix = range(ranks[0]);
    auto suffix = range(ranks[1]);
    auto table = core.part(ends.descriptors(), PartKind::COLUMN_INDEX).whole();
    auto lastChunk = [](const ReadRange& read) {
      return (read.extent().offset() + read.extent().protectedLength() - 1) / CHUNK;
    };
    ASSERT_GT(prefix.extent().length(), 0u);
    ASSERT_GT(suffix.extent().length(), 0u);
    ASSERT_LT(lastChunk(prefix), suffix.extent().offset() / CHUNK);
    ASSERT_LT(lastChunk(suffix), table.extent().offset() / CHUNK);
    {
      OperationReadScope warm;
      warm.scope.pin(table);
      warm.scope.pin(prefix);
      ASSERT_FALSE(warm.scope.tryPin(suffix));
    }

    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    std::optional<StorageCharge> charge;
    std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
    bool releasedLoans = false;
    if (declineLoan) {
      ReadScopeAccess access(req->readScope);
      access.owner(table.file());
      auto reserve = std::make_unique<ReadScopeAccess::ItemRead>(access, table.file(), 1);
      ASSERT_TRUE(*reserve);
      loans.push_back(std::move(reserve));
      ASSERT_GT(metadataLimit - metadata->bytes(), sizeof(cache::Node));
      charge.emplace(metadata, metadataLimit - metadata->bytes() - (sizeof(cache::Node) - 1));
      while (true) {
        auto loan = std::make_unique<ReadScopeAccess::ItemRead>(access, table.file(), 1);
        if (!*loan) break;
        loans.push_back(std::move(loan));
      }
      ASSERT_FALSE(loans.empty());
      counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
        if (releasedLoans || kind != PartKind::COLUMN_INDEX || extent.offset() != table.extent().offset()) return;
        // The table probe follows checkout. Release the competition for the ordinary pin.
        releasedLoans = true;
        loans.clear();
        charge.reset();
      });
    }
    auto clearChecks = scope_guard([&] { counts->observeChecks({}); });
    auto& type = *index->schema()->getFieldTypePtr("labels");
    const std::array hits{segdoc(0, ranks[0]), segdoc(0, ranks[1])};
    std::array<RowIndex, 2> rows{0, 1};
    std::array<api::ArrStr, 2> output;
    size_t prefixReads = 0;
    Signal::listen("retrievalNumericView", [&](void*, void* arg, void*) -> void* {
      auto& viewed = *(const ReadRange*)arg;
      if (&viewed.file() == &prefix.file() && viewed.extent().offset() == prefix.extent().offset()) ++prefixReads;
      return nullptr;
    });
    auto clear = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
    RetrievalBatch batch(*req);
    loadCachedStrColForSegment(*req, *index, reader.fieldInfo("labels"), type, rows, hits, {}, output, nullptr,
                               req->mr, NativeValueOutput(), batch);
    EXPECT_EQ(declineLoan, releasedLoans);
    EXPECT_EQ(1u, prefixReads);
    EXPECT_TRUE(output[0].v.empty());
    ASSERT_GT(counts->discardUnpinned(), 0u);
    {
      OperationReadScope check;
      ASSERT_FALSE(check.scope.tryPin(prefix));
    }
    if (malformed) {
      EXPECT_THROW(batch.resolve(), SegmentCorruptError);
      for (const auto& row : output) EXPECT_TRUE(row.v.empty());
    } else {
      batch.resolve();
      for (size_t i = 0; i < expected.size(); ++i) EXPECT_TRUE(std::ranges::equal(expected[i], output[i].v));
    }
    EXPECT_EQ(1u, prefixReads);
    EXPECT_EQ(0u, req->readPinnedBytes());
  };
  run(source, false);
  if (GetParam()) run(source, false, true);

  auto original = MonoReader::openEndValueRanks(oracle, field);
  auto suffixRank = ranks[1] - 1;
  auto prefixEnd = original.valueAt(ranks[0]);
  auto damagedStart = prefixEnd + suffixRank - ranks[0] - 1;
  auto shift = original.valueAt(suffixRank) - damagedStart;
  ASSERT_GT(shift, 0);
  ASSERT_GT(damagedStart, suffixRank);
  ASSERT_GT(original.valueAt(ranks[1]), original.valueAt(suffixRank));
  uint32_t block = ranks[1] / blockSize;
  auto info = descriptors[block];
  ASSERT_TRUE(info.forPacked());
  info.baseBits -= (uint64_t)shift;

  auto descriptor = ends.descriptors().location;
  auto name = Postings::getIndexFileName(oracle.core().segmentName(), descriptor.filenum());
  auto damaged = std::make_shared<RAMDir>();
  for (const auto& file : snapshot.files) {
    if (file.name != name) {
      damaged->copyFile(*source, file.name);
      continue;
    }
    auto input = source->openFile(name, {.size = file.size});
    TestReadScope read;
    auto bytes = currentReadScope()->pin(ReadPart::wholeFile(*input, PartKind::CONTROL).whole());
    auto copy = damaged->createFile(name);
    OutputStream stream(copy.get());
    auto offset = descriptor.offset() + ends.descriptorOffset(block);
    stream.write(bytes.data(), offset);
    stream.write((const char*)&info, sizeof(info));
    stream.write(bytes.data() + offset + sizeof(info), bytes.size() - offset - sizeof(info));
    stream.close();
    damaged->finishFile(*copy);
  }
  run(damaged, true);
}

TEST_P(RetrievalBatchTest, DirectArrayWarmDictionaryUnderDataPressure) {
  if (!GetParam()) GTEST_SKIP() << "requires independent native data and metadata accounts";
  CollectionHelper helper;
  labelsSchema(helper);
  auto previous = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto reset = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(previous); });
  constexpr uint64_t chunk = 64 * 1024;
  constexpr uint64_t limit = 32ULL << 20;
  std::vector<std::string> words;
  SplitMix64 random(34);
  constexpr int32_t termsCount = 192;
  for (int i = 0; i < termsCount; ++i) {
    auto term = std::format("{:03}-", i);
    for (int j = 0; j < 15; ++j) std::format_to(std::back_inserter(term), "{:016x}", random());
    words.push_back(std::move(term));
  }
  std::vector<Doc> docs{flatdoc("id", "selected", "labels", vecs(words[termsCount - 2], words.back())),
                       flatdoc("id", "first", "labels", vecs(words.front()))};
  for (int i = 0; i < termsCount - 2; i += 2) docs.push_back(flatdoc("id", std::to_string(i), "labels", vecs(words[i], words[i + 1])));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader direct(*source, snapshot);
  auto& reader = direct.segments().front().postingsReader();
  auto& core = reader.core();
  const auto& field = *reader.fieldInfo("labels");
  auto blocks = field.terms()->dictionaryBlocks();
  auto offsets = field.termBlockOffsets();
  auto trie = field.termTrie();
  auto values = field.ordColumn()->values();
  ASSERT_TRUE(retrieval::demandWholeDictionary(blocks, offsets));
  ASSERT_EQ(field_parts::OrdMode::DIRECT, field.ordColumn()->mode);
  MemPool pool;
  TermsEnum terms(pool, reader, field);
  ASSERT_TRUE(terms.seek(words[termsCount - 2]));
  auto chosen = terms.blockPart(terms.blockForOrd((int)terms.ord()).ordinal).slice;
  auto relative = chosen.location.offset() - blocks.location.offset();
  ASSERT_GT(relative, 0u);
  ASSERT_EQ(chosen.end(), offsets.location);
  auto layout = [&](uint64_t chunk, bool singleChunk = false) {
    auto start = singleChunk ? 2 * chunk : 2 * chunk - relative;
    auto afterDict = start + blocks.bytes + offsets.bytes + trie.bytes;
    auto ordinalStart = 4 * chunk;
    EXPECT_LT(afterDict, ordinalStart);
    std::string gap(ordinalStart - afterDict, '\0'), tail(chunk, '\0');
    std::array parts{core.slice(blocks, PartKind::TERM_BLOCKS), core.slice(offsets, PartKind::TERM_OFFSETS),
        core.slice(trie, PartKind::TERM_TRIE), ReadView(gap.data(), gap.size()), core.slice(values, PartKind::COLUMN),
        ReadView(tail.data(), tail.size())};
    return RelocatedPart(*source, snapshot, reader, parts, start);
  };
  auto start = 2 * chunk - relative;
  auto ordinalStart = 4 * chunk;
  auto relocated = layout(chunk);
  struct Case { bool ticket; bool warmWhole; uint64_t room; };
  const Case cases[] = {{false, true, chunk / 4}, {false, true, 3 * chunk / 4}, {false, true, 2 * chunk},
                        {true, true, chunk / 4}, {true, true, 3 * chunk / 4}, {true, true, 2 * chunk},
                        {true, false, 3 * chunk / 2}};
  for (auto [ticket, warmWhole, room] : cases) {
    SCOPED_TRACE(std::format("headroom ticket {}, free data bytes {}", ticket, room));
    auto data = std::make_shared<StorageMemory>(limit);
    auto metadata = std::make_shared<StorageMemory>(limit);
    auto counts = cache(ticket, chunk, std::make_shared<StorageAllocationAccount>(data),
                        std::make_shared<StorageAllocationAccount>(metadata));
    StrictDirectory dir(relocated.dir, counts, StrictWholeFiles::DENY);
    auto changed = SegmentCore::create(dir, core.id(), core.epoch(), relocated.manifest);
    auto& postings = changed->rootReader();
    const auto& record = *postings.fieldInfo("labels");
    const_cast<field_parts::Terms*>(record.terms())->location = seg_location(relocated.file, start);
    const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(relocated.file, ordinalStart);
    auto index = relocated.open(dir, snapshot, changed);
    auto dictionary = changed->part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    auto offsetTable = changed->part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole();
    auto selectedBlock = dictionary.subrange(relative, chosen.bytes);
    auto ordinal = changed->part(record.ordColumn()->values(), PartKind::COLUMN).whole();
    auto end = changed->part(record.endValueRanks(), PartKind::COLUMN_INDEX).whole();
    auto lastChunk = [&](const ReadRange& part) {
      return (part.extent().offset() + part.extent().protectedLength() - 1) / chunk;
    };
    ASSERT_EQ(1u, dictionary.whole().extent().offset() / chunk);
    ASSERT_EQ(2u, selectedBlock.extent().offset() / chunk);
    ASSERT_EQ(2u, lastChunk(offsetTable));
    ASSERT_EQ(4u, ordinal.extent().offset() / chunk);
    ASSERT_GT(ordinal.extent().fileSize(), 5 * chunk);
    OperationReadScope keep;
    keep.scope.pin(selectedBlock);
    keep.scope.pin(offsetTable);
    keep.scope.pin(end);
    if (!ticket) counts->discardUnpinned();
    {
      OperationReadScope warm;
      if (warmWhole) warm.scope.pin(dictionary.whole());
      else ASSERT_FALSE(warm.scope.tryPin(dictionary.subrange(0, 1)));
      ASSERT_FALSE(warm.scope.tryPin(ordinal));
    }
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    auto& owner = ReadScopeAccess(req->readScope).owner(ordinal.file());
    ASSERT_EQ(ticket, owner.headroom());
    ASSERT_GT(limit - data->bytes(), room);
    StorageCharge competing(data, limit - data->bytes() - room);
    auto label = std::format("{}_{}", ticket ? "headroom" : "recording", room);
    const std::array hits{segdoc(0, 0)};
    std::array<RowIndex, 1> order{0};
    std::array<api::ArrStr, 1> output;
    auto& type = *index->schema()->getFieldTypePtr("labels");
    auto calls = counts->sourceCalls();
    bool refused = false;
    std::string errorCode;
    counts->observeRounds([&](auto reads) {
      EXPECT_EQ(1u, reads.size());
      if (reads.size() == 1) {
        EXPECT_EQ(PartKind::COLUMN, reads.front().kind);
        EXPECT_EQ(ordinalStart, reads.front().extent.offset());
      }
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    try {
      RetrievalBatch batch(*req);
      loadCachedStrColForSegment(*req, *index, &record, type, order, hits, {}, output, nullptr,
                                 req->mr, NativeValueOutput(), batch);
      batch.resolve();
    } catch (const ResourceExhaustedError& error) {
      refused = true;
      errorCode = error.code;
      RecordProperty(label + "_detail", error.what());
    }
    if (!refused) {
      EXPECT_TRUE(std::ranges::equal(output[0].v, std::span(words).last(2)));
    } else {
      EXPECT_EQ("cache_memory_limit", errorCode);
      EXPECT_TRUE(output[0].v.empty());
    }
    RecordProperty(label + "_result", refused ? "refused" : "success");
    RecordProperty(label + "_calls", std::to_string(counts->sourceCalls() - calls));
    RecordProperty(label + "_request_pin_bytes", std::to_string(req->readPinnedBytes()));
    RecordProperty(label + "_metadata_free", std::to_string(limit - metadata->bytes()));
    bool shouldRefuse = ticket && room < chunk;
    EXPECT_EQ(shouldRefuse, refused);
    EXPECT_EQ(shouldRefuse ? 0u : 1u, counts->sourceCalls() - calls);
    OperationReadScope check;
    auto unused = dictionary.subrange(0, 1);
    auto retained = check.scope.tryPin(unused);
    EXPECT_EQ(warmWhole && (ticket || room >= chunk), retained.has_value());
    RecordProperty(label + "_unused_resident", retained ? "yes" : "no");
  }

  auto oneChunk = layout(chunk, true);
  enum class Schedule { ORDERED, JOINED, STOP_AFTER_ORDINAL };
  for (auto schedule : {Schedule::ORDERED, Schedule::JOINED, Schedule::STOP_AFTER_ORDINAL}) {
    SCOPED_TRACE((int)schedule);
    bool ticket = schedule == Schedule::JOINED;
    bool cancel = schedule == Schedule::STOP_AFTER_ORDINAL;
    auto counts = cache(ticket, chunk);
    auto source = std::make_shared<DelayedArrayDirectory>(oneChunk.dir);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto changed = SegmentCore::create(dir, core.id(), core.epoch(), oneChunk.manifest);
    auto& postings = changed->rootReader();
    const auto& record = *postings.fieldInfo("labels");
    const_cast<field_parts::Terms*>(record.terms())->location = seg_location(oneChunk.file, 2 * chunk);
    const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(oneChunk.file, ordinalStart);
    auto index = oneChunk.open(dir, snapshot, changed);
    auto ordinal = changed->part(record.ordColumn()->values(), PartKind::COLUMN).whole();
    auto table = changed->part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole();
    auto dictionary = changed->part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole();
    ASSERT_EQ(2u, (table.extent().offset() + table.extent().protectedLength() - 1) / chunk);
    {
      TestReadScope warm;
      currentReadScope()->pin(changed->part(record.endValueRanks(), PartKind::COLUMN_INDEX).whole());
      ASSERT_FALSE(currentReadScope()->tryPin(ordinal));
      ASSERT_FALSE(currentReadScope()->tryPin(dictionary));
    }
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    std::stop_source stop;
    uint32_t iterations = 0;
    if (cancel) {
      req->control.setStopToken(stop.get_token());
      Signal::listen("retrievalArrayIteration", [&](void*, void*, void*) -> void* {
        if (++iterations == 2) stop.request_stop();
        return nullptr;
      });
    }
    ReadFrameBinding binding({&req->readScope, &req->control});
    std::vector<std::vector<OrdinalRoundCapture::Ask>> rounds;
    counts->observeRounds([&](auto reads) {
      if (!ticket && !rounds.empty()) {
        EXPECT_GT(counts->discardUnpinned(), 0u);
        OperationReadScope check;
        EXPECT_FALSE(check.scope.tryPin(ordinal));
      }
      auto& result = rounds.emplace_back();
      for (const auto& read : reads) result.emplace_back(read.kind, read.extent.offset(), read.extent.length());
      std::ranges::sort(result);
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      if (cancel) Signal::unlisten("retrievalArrayIteration");
    });
    const std::array docsToRead{segdoc(0, 0)};
    std::array<RowIndex, 1> order{0};
    std::array<api::ArrStr, 1> output;
    auto& type = *index->schema()->getFieldTypePtr("labels");
    RetrievalBatch batch(*req);
    loadCachedStrColForSegment(*req, *index, &record, type, order, docsToRead, {}, output, nullptr,
                               req->mr, NativeValueOutput(), batch);
    if (cancel) {
      EXPECT_THROW(batch.resolve(), RequestInterrupted);
      EXPECT_TRUE(output[0].v.empty());
      EXPECT_EQ(2u, iterations);
    } else {
      batch.resolve();
      EXPECT_TRUE(std::ranges::equal(output[0].v, std::span(words).last(2)));
    }
    EXPECT_EQ(0u, req->readPinnedBytes());
    auto ask = [](ReadRange range) {
      return OrdinalRoundCapture::Ask(range.kind(), range.extent().offset(), range.extent().length());
    };
    auto selected = OrdColReader::Points(record, *changed, postings.maxDoc()).directWindow(0, 2).slice;
    auto ordinalAsk = ask(changed->part(selected, PartKind::COLUMN).whole());
    std::vector<OrdinalRoundCapture::Ask> dictionaryAsk{ask(dictionary), ask(table)};
    std::ranges::sort(dictionaryAsk);
    if (cancel) {
      ASSERT_EQ(1u, rounds.size());
      EXPECT_EQ(std::vector(1, ordinalAsk), rounds.front());
    } else if (ticket) {
      dictionaryAsk.push_back(ordinalAsk);
      std::ranges::sort(dictionaryAsk);
      ASSERT_EQ(1u, rounds.size());
      EXPECT_EQ(dictionaryAsk, rounds.front());
    } else {
      EXPECT_EQ((std::vector<std::vector<OrdinalRoundCapture::Ask>>{{ordinalAsk}, dictionaryAsk}), rounds);
    }
  }

  // A located block and its offset pair occupy different 8 MiB chunks.
  constexpr uint64_t largeChunk = 8ULL << 20;
  auto largeStart = 2 * largeChunk - relative;
  auto largeOrdinal = 4 * largeChunk;
  auto large = layout(largeChunk);
  ASSERT_TRUE(terms.seek(words.front()));
  auto firstBlock = terms.blockPart(terms.blockForOrd((int)terms.ord()).ordinal).slice;
  for (bool warmOffsets : {true, false}) {
    SCOPED_TRACE(warmOffsets);
    auto counts = cache(false, largeChunk);
    auto endCounts = cache();
    auto source = std::make_shared<DelayedArrayDirectory>(large.dir);
    auto ordinalStore = std::make_shared<StrictDirectory>(source, counts, StrictWholeFiles::DENY);
    MixedDirectory dir(ordinalStore, endCounts, large.name);
    auto changed = SegmentCore::create(dir, core.id(), core.epoch(), large.manifest);
    auto& postings = changed->rootReader();
    const auto& record = *postings.fieldInfo("labels");
    const_cast<field_parts::Terms*>(record.terms())->location = seg_location(large.file, largeStart);
    const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(large.file, largeOrdinal);
    auto index = large.open(dir, snapshot, changed);
    auto dictionary = changed->part(record.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    auto block = dictionary.subrange(0, firstBlock.bytes);
    auto offsets = changed->part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole();
    ASSERT_EQ(1u, block.extent().offset() / largeChunk);
    ASSERT_EQ(1u, (block.extent().offset() + block.extent().protectedLength() - 1) / largeChunk);
    ASSERT_EQ(2u, offsets.extent().offset() / largeChunk);
    {
      TestReadScope warm;
      currentReadScope()->pin(changed->part(record.endValueRanks(), PartKind::COLUMN_INDEX).whole());
      currentReadScope()->pin(changed->part(record.ordColumn()->values(), PartKind::COLUMN).whole());
      if (warmOffsets) currentReadScope()->pin(offsets);
      ASSERT_FALSE(currentReadScope()->tryPin(block));
    }
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    std::stop_source stop;
    req->control.setStopToken(stop.get_token());
    uint32_t iterations = 0;
    Signal::listen("retrievalArrayIteration", [&](void*, void*, void*) -> void* {
      if (++iterations > (warmOffsets ? 3u : 4u)) stop.request_stop();
      return nullptr;
    });
    std::vector<PartKind> asks;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) {
        asks.push_back(read.kind);
        if (read.kind != PartKind::TERM_BLOCKS) continue;
        EXPECT_EQ(block.extent().offset(), read.extent.offset());
        EXPECT_EQ(block.extent().length(), read.extent.length());
        EXPECT_GT(counts->discardUnpinned(), 0u);
        OperationReadScope check;
        EXPECT_FALSE(check.scope.tryPin(offsets));
      }
    });
    auto clear = scope_guard([&] {
      Signal::unlisten("retrievalArrayIteration");
      counts->observeRounds({});
    });
    auto calls = counts->sourceCalls();
    const std::array hits{segdoc(0, 1)};
    std::array<RowIndex, 1> order{0};
    std::array<api::ArrStr, 1> output;
    auto& type = *index->schema()->getFieldTypePtr("labels");
    RetrievalBatch batch(*req);
    ASSERT_NO_THROW({
      loadCachedStrColForSegment(*req, *index, &record, type, order, hits, {}, output, nullptr,
                                 req->mr, NativeValueOutput(), batch);
      batch.resolve();
    });
    std::vector<PartKind> expected;
    if (!warmOffsets) expected.push_back(PartKind::TERM_OFFSETS);
    expected.push_back(PartKind::TERM_BLOCKS);
    EXPECT_EQ(expected, asks);
    EXPECT_LE(iterations, warmOffsets ? 3u : 4u);
    EXPECT_EQ(expected.size(), counts->sourceCalls() - calls);
    EXPECT_TRUE(std::ranges::equal(output[0].v, std::span(words).first(1)));
    EXPECT_EQ(0u, req->readPinnedBytes());
  }

  // One chunk over the wave's byte limit still supplies every selected window it holds.
  constexpr uint64_t hugeChunk = 16ULL << 20;
  auto huge = layout(hugeChunk);
  auto counts = cache(false, hugeChunk);
  auto endCounts = cache();
  auto ordinalStore = std::make_shared<StrictDirectory>(huge.dir, counts, StrictWholeFiles::DENY);
  MixedDirectory dir(ordinalStore, endCounts, huge.name);
  auto changed = SegmentCore::create(dir, core.id(), core.epoch(), huge.manifest);
  auto& postings = changed->rootReader();
  const auto& record = *postings.fieldInfo("labels");
  const_cast<field_parts::Terms*>(record.terms())->location = seg_location(huge.file, 2 * hugeChunk - relative);
  const_cast<field_parts::OrdColumn*>(record.ordColumn())->location = seg_location(huge.file, 4 * hugeChunk);
  auto index = huge.open(dir, snapshot, changed);
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadFrameBinding binding({&req->readScope, &req->control});
  std::vector<std::vector<uint64_t>> ordinalRounds;
  counts->observeRounds([&](auto reads) {
    std::vector<uint64_t> lengths;
    for (const auto& read : reads) if (read.kind == PartKind::COLUMN) lengths.push_back(read.extent.length());
    if (!lengths.empty()) ordinalRounds.push_back(std::move(lengths));
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  // The second document holds one value and the last holds two, with a gap between the selected windows.
  auto last = (int32_t)docs.size() - 1;
  const std::array hits{segdoc(0, 0), segdoc(0, last)};
  std::array<RowIndex, 2> order{0, 1};
  std::array<api::ArrStr, 2> output;
  auto& type = *index->schema()->getFieldTypePtr("labels");
  RetrievalBatch batch(*req);
  loadCachedStrColForSegment(*req, *index, &record, type, order, hits, {}, output, nullptr,
                             req->mr, NativeValueOutput(), batch);
  batch.resolve();
  OrdColReader::Points points(record, *changed, postings.maxDoc());
  std::vector lengths{points.directWindow(0, 2).slice.bytes,
                      points.directWindow(2 * last - 1, 2 * last + 1).slice.bytes};
  EXPECT_EQ((std::vector<std::vector<uint64_t>>{lengths}), ordinalRounds);
  EXPECT_TRUE(std::ranges::equal(output[0].v, std::span(words).last(2)));
  EXPECT_TRUE(std::ranges::equal(output[1].v, std::span(words).subspan(termsCount - 4, 2)));
}

constexpr std::array residualHits{201, 8201};

bool indexResidualIds(CollectionHelper& helper, bool storedFallback = false) {
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(42);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 12288; ++doc) {
    int key = doc < 4096 && doc % 4 < 2 ? 4095 - doc : doc;
    auto id = std::format("{:05}-{:016x}{:016x}", key, rng(), rng());
    auto row = flatdoc("id", id, "body_w", doc == residualHits[0] || doc == residualHits[1] ? "needle" : "filler",
                       "tail_i", (int64_t)rng());
    if (storedFallback) {
      // Keep scoring from bringing the stored names into the cache.
      row.emplace_back("aaa_i", (int64_t)rng());
      row.emplace_back("jumbo_i", (int64_t)rng());
      row.emplace_back("label", std::format("label-{:05}", doc));
      if (doc % 4 == 1) row.emplace_back("late", std::format("late-{:05}", key * 2399 % 12288));
      row.emplace_back("payload", std::format("{:016x}{:016x}", rng(), rng()));
    }
    docs.push_back(std::move(row));
  }
  return helper.indexAll(docs, UpdateMessage::COMMIT).success;
}

TEST_P(RetrievalBatchTest, OrdinalCoverReportsBothTypedParts) {
  if (!GetParam()) GTEST_SKIP() << "checks native recorded covers";
  CollectionHelper helper;
  ASSERT_TRUE(indexResidualIds(helper));
  auto writer = helper.getIndexWriter();
  auto counts = cache();
  StrictDirectory directory(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  auto& postings = cached->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("id");
  auto values = field.ordColumn()->values();
  auto metadata = field.ordBlockMetadata(postings.maxDoc());
  ASSERT_GT(values.bytes, 0u);
  ASSERT_GT(metadata.bytes, 0u);
  ASSERT_EQ(values.end(), metadata.location);
  using Ask = std::tuple<PartKind, uint64_t, uint64_t>;
  std::vector<Ask> misses, hits;
  std::vector<Ask> expected{{PartKind::COLUMN, values.location.offset(), values.bytes},
                            {PartKind::COLUMN_INDEX, metadata.location.offset(), metadata.bytes}};
  auto& core = postings.core();
  const auto* file = core.getFile(values.location.filenum());
  int missed = 0;
  Signal::listen("ordinalCoverMiss", [&](void* input, void* slices, void*) -> void* {
    EXPECT_EQ(file, input);
    ++missed;
    for (const auto& [slice, kind] : *(std::span<const SegmentCore::TypedSlice>*)slices) {
      misses.emplace_back(kind, slice.location.offset(), slice.bytes);
    }
    return nullptr;
  });
  OrdinalReadObserver observer = [&](const ReadRange& range) {
    EXPECT_EQ(file, &range.file());
    hits.emplace_back(range.kind(), range.extent().offset(), range.extent().length());
  };
  ordinalReadObserver.store(&observer, std::memory_order_release);
  auto clear = scope_guard([] {
    ordinalReadObserver.store(nullptr, std::memory_order_release);
    Signal::unlisten("ordinalCoverMiss");
  });
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  ReadFrameBinding binding({&req->readScope, &req->control});
  RetrievalBatch batch(*req);
  auto reads = counts->sourceReads();
  {
    auto bound = batch.ordinalSource(postings, field, 64);
    EXPECT_EQ(nullptr, bound.whole);
  }
  EXPECT_EQ(1, missed);
  EXPECT_EQ(expected, misses);
  EXPECT_TRUE(hits.empty());
  EXPECT_EQ(reads, counts->sourceReads());
  {
    TestReadScope warm;
    core.slice(values, PartKind::COLUMN);
    core.slice(metadata, PartKind::COLUMN_INDEX);
  }
  hits.clear();
  reads = counts->sourceReads();
  auto bound = batch.ordinalSource(postings, field, 64);
  EXPECT_NE(nullptr, bound.whole);
  EXPECT_EQ(1, missed);
  EXPECT_EQ(expected, hits);
  EXPECT_EQ(reads, counts->sourceReads());
}

TEST_P(RetrievalBatchTest, ColdResidualAndLocatedBlocksShareTheSecondWave) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  ASSERT_TRUE(indexResidualIds(helper));
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto query = [&](const auto& index) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->testForceOrdinalPoints = true;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(2);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(2u, expected.size());
  auto& postings = direct->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("id");
  ASSERT_GT(field.ordColumn()->valuesBytes, CHUNK);
  ASSERT_GT(field.terms()->dictionaryBytes, 65536u);
  {
    TestReadScope read;
    OrdColReader::Points points(field, postings.core(), postings.maxDoc());
    auto predictions = points.bindMetadata(postings.core().slice(points.metadataSlice(), PartKind::COLUMN_INDEX));
    EXPECT_EQ(0, predictions.blockAt(residualHits[1] / OrdColReader::BLOCK_SIZE).record().bits);
  }
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    bool retrieving = false;
    std::vector<std::set<PartKind>> waves;
    Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { retrieving = true; return nullptr; });
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      if (retrieving) waves.emplace_back();
      return nullptr;
    });
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      if (!retrieving || reads.empty()) return;
      auto& wave = waves.back();
      for (const auto& read : reads) wave.insert(read.kind);
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      Signal::unlisten("retrievalBatch");
      Signal::unlisten("retrievalReadWave");
    });
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ((std::vector<std::set<PartKind>>{{PartKind::COLUMN_INDEX, PartKind::TERM_OFFSETS},
                                            {PartKind::COLUMN, PartKind::TERM_BLOCKS},
                                            {PartKind::TERM_BLOCKS}}), waves);
  }
}

TEST_P(RetrievalBatchTest, CompletedOrdinalRunReleasesDictionaryBeforeSiblingResidual) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  if (!GetParam()) GTEST_SKIP() << "checks native recording reclamation";
  CollectionHelper helper;
  ASSERT_TRUE(indexResidualIds(helper));
  auto writer = helper.getIndexWriter();
  auto format = OrdColWriter::setFormatOverrideForTests(OrdColWriter::FormatOverride::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(format); });
  std::vector<Doc> quick;
  SplitMix64 random(73);
  std::string expected;
  for (int32_t doc = 0; doc < 1536; ++doc) {
    auto id = std::format("quick-{:04}-{:016x}", doc, random());
    if (doc == 1024) expected = id;
    quick.push_back(flatdoc("id", std::move(id)));
  }
  ASSERT_TRUE(helper.indexAll(quick, UpdateMessage::COMMIT).success);
  auto counts = cache();
  StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
  ASSERT_EQ(2u, cached->segments().size());
  int32_t quickSegment = cached->segments().front().postingsReader().maxDoc() == (int32_t)quick.size() ? 0 : 1;
  auto& completed = cached->segments()[quickSegment].postingsReader();
  const auto& field = *completed.fieldInfo("id");
  ASSERT_EQ(0u, field.ordColumn()->valuesBytes);
  ASSERT_TRUE(retrieval::demandWholeDictionary(field.terms()->dictionaryBlocks(), field.termBlockOffsets()));
  auto dictionary = completed.core().part(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole();
  std::array docs{segdoc(quickSegment, 1024), segdoc(1 - quickSegment, residualHits[0])};
  std::array<RowIndex, 2> order{0, 1};
  std::array<std::string_view, 2> output{};
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  req->testForceOrdinalPoints = true;
  ReadFrameBinding binding({&req->readScope, &req->control});
  RetrievalBatch batch(*req);
  auto& type = *cached->schema()->getFieldTypePtr("id");
  for (auto row : order) {
    auto& postings = cached->segments()[docs[row].segment()].postingsReader();
    loadCachedStrColForSegment(*req, *cached, postings.fieldInfo("id"), type, std::span(order).subspan(row, 1),
                               docs, output, {}, nullptr, req->mr, NativeValueOutput(), batch);
  }
  int32_t waves = 0;
  bool reclaimed = false;
  Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
    if (++waves != 2) return nullptr;
    EXPECT_EQ(expected, output[0]);
    EXPECT_TRUE(output[1].empty());
    EXPECT_GT(counts->discardUnpinned(), 0u);
    TestReadScope probe;
    reclaimed = !currentReadScope()->tryPin(dictionary);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
  batch.resolve();
  EXPECT_EQ(expected, output[0]);
  EXPECT_FALSE(output[1].empty());
  EXPECT_TRUE(reclaimed);
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, ColdStoredFallbackJoinsPendingResiduals) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(10);
  SchemaBuilder schema;
  auto& label = schema.field("label");
  label.type = api::FieldDef::FieldClass::STRING;
  label.index = api::FieldDef::IndexMode::MATCH;
  label.column = true;
  label.stored = false;
  auto& late = schema.field("late");
  late.type = api::FieldDef::FieldClass::STRING;
  late.index = api::FieldDef::IndexMode::MATCH;
  late.column = true;
  late.stored = false;
  auto& payload = schema.field("payload");
  payload.type = api::FieldDef::FieldClass::TEXT;
  payload.stored = true;
  schema.set(helper.collection());
  ASSERT_TRUE(indexResidualIds(helper, true));
  label.stored = true;
  late.stored = true;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "next", "label", "label-next", "payload", "next")},
                              UpdateMessage::COMMIT).success);

  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& old = direct->segments().front().postingsReader();
  const auto& id = *old.fieldInfo("id");
  ASSERT_EQ(field_parts::OrdIndexing::RANK, old.fieldInfo("late")->ordColumn()->indexing);
  auto labelRecords = old.fieldInfo("label")->ordBlockMetadata(old.maxDoc());
  auto idValues = id.ordColumn()->values();
  ASSERT_GT(idValues.bytes, CHUNK);
  ASSERT_NE(idValues.location, labelRecords.location);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto query = [&](const auto& index) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->topDocs().matchQuery("body_w", "needle").fields({"id", "label", "late", "payload"}).limit(2);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(2u, expected.size());
  ASSERT_TRUE(expected[0].contains("label"));
  ASSERT_TRUE(expected[0].contains("payload"));
  ASSERT_TRUE(expected[0].contains("late"));
  bool retrieving = false;
  bool sharedWave = false;
  std::vector<std::vector<std::tuple<int, uint64_t, uint64_t>>> submitted;
  Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { retrieving = true; return nullptr; });
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    if (!retrieving) return;
    bool idResidual = false, fallbackRecords = false;
    auto& wave = submitted.emplace_back();
    for (const auto& read : reads) {
      wave.emplace_back((int)read.kind, read.extent.offset(), read.extent.length());
      idResidual |= read.kind == PartKind::COLUMN && read.extent.offset() >= idValues.location.offset()
          && read.extent.end() <= idValues.end().offset();
      fallbackRecords |= read.kind == PartKind::COLUMN_INDEX &&
          read.extent.offset() >= labelRecords.location.offset() &&
          read.extent.end() <= labelRecords.end().offset();
    }
    sharedWave |= idResidual && fallbackRecords;
  });
  auto clear = scope_guard([&] {
    counts->observeRounds({});
    Signal::unlisten("retrievalBatch");
  });
  EXPECT_EQ(expected, query(cached));
  EXPECT_TRUE(sharedWave) << "id values " << idValues.location.offset() << " +" << idValues.bytes
      << ", label records " << labelRecords.location.offset() << " +" << labelRecords.bytes
      << ", submitted " << ::testing::PrintToString(submitted);
}

TEST_P(RetrievalBatchTest, SparseOrdinalPointsAndIpOutput) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& labels = schema.field("labels");
  labels.type = api::FieldDef::FieldClass::STRING;
  labels.multi = api::FieldDef::MultiMode::ARRAY;
  labels.column = true;
  schema.set(helper.collection());
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(43);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 4096; ++doc) {
    auto row = flatdoc("id", std::format("{:04}", doc), "order_i", (int64_t)doc,
                       "body_w", doc < 3 ? "needle" : "filler", "tail_i", (int64_t)rng());
    if (doc % 4 != 1) {
      auto val = doc == 0 ? "" : "z";
      row.emplace_back("code_s", val);
      row.emplace_back("labels", vecs(val));
      row.emplace_back("addr_ip", doc % 2 ? "2001:0db8::1" : "::ffff:10.0.0.1");
    }
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  for (auto name : {"code_s", "labels", "addr_ip"}) {
    const auto& field = *oracle.fieldInfo(name);
    ASSERT_EQ(field_parts::OrdIndexing::DOC_ID, field.ordColumn()->indexing);
    ASSERT_FALSE(field.endValueRanks());
    ASSERT_LT(field.docsWithField, oracle.maxDoc());
  }
  auto query = [&](const auto& index, bool force = true) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->testForceOrdinalPoints = force;
    auto& op = req->topDocs().matchQuery("body_w", "needle").fields({"code_s", "labels", "addr_ip"}).limit(3);
    qb::sort(op, "order_i", qb::DESC);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(rows({flatdoc("code_s", "z", "labels", vecs("z"), "addr_ip", "10.0.0.1"),
                  Doc{}, flatdoc("code_s", "", "labels", vecs(""), "addr_ip", "10.0.0.1")}), expected);
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    EXPECT_EQ(expected, query(cached));
    auto reads = counts->sourceReads();
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ(reads, counts->sourceReads());
    std::vector<std::pair<uint64_t, uint64_t>> expectedViews, observed;
    auto& postings = cached->segments().front().postingsReader();
    {
      TestReadScope warm;
      for (auto name : {"code_s", "labels", "addr_ip"}) {
        const auto& field = *postings.fieldInfo(name);
        auto values = field.ordColumn()->values();
        postings.core().slice(values, PartKind::COLUMN);
        auto inlineRead = GetParam() ? values : OrdColReader::Points(field, postings.core(), postings.maxDoc()).directWindow(0).slice;
        expectedViews.emplace_back(inlineRead.location.offset(), inlineRead.bytes);
      }
    }
    OrdinalReadObserver observer = [&](const ReadRange& range) {
      if (range.kind() == PartKind::COLUMN) observed.emplace_back(range.extent().offset(), range.extent().length());
    };
    ordinalReadObserver.store(&observer, std::memory_order_release);
    auto clear = scope_guard([] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
    reads = counts->sourceReads();
    EXPECT_EQ(expected, query(cached, false));
    EXPECT_EQ(reads, counts->sourceReads());
    std::ranges::sort(expectedViews);
    std::ranges::sort(observed);
    EXPECT_EQ(expectedViews, observed);
  }
}

TEST_P(RetrievalBatchTest, SparseRankOrdinalPointsAndIpOutput) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& labels = schema.field("labels");
  labels.type = api::FieldDef::FieldClass::STRING;
  labels.multi = api::FieldDef::MultiMode::ARRAY;
  labels.column = true;
  schema.set(helper.collection());
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(43);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 4096; ++doc) {
    auto row = flatdoc("id", std::format("{:04}", doc), "order_i", (int64_t)doc,
                       "body_w", doc == 1 ? "needle missing" : doc < 3 ? "needle" : "filler", "tail_i", (int64_t)rng());
    if (doc == 2 || doc % 4 == 0) {
      auto val = doc == 0 ? "" : "z";
      row.emplace_back("code_s", val);
      row.emplace_back("labels", vecs(val));
      row.emplace_back("addr_ip", doc == 2 ? "2001:0db8::1" : "::ffff:10.0.0.1");
    }
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  for (auto name : {"code_s", "labels", "addr_ip"}) {
    const auto& field = *oracle.fieldInfo(name);
    ASSERT_EQ(field_parts::OrdIndexing::RANK, field.ordColumn()->indexing);
    ASSERT_FALSE(field.endValueRanks());
    ASSERT_LT(field.docsWithField, oracle.maxDoc());
  }
  auto query = [&](const auto& index, bool force = true, bool missing = false) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->testForceOrdinalPoints = force;
    auto& op = req->topDocs().matchQuery("body_w", missing ? "missing" : "needle").fields({"code_s", "labels", "addr_ip"}).limit(3);
    qb::sort(op, "order_i", qb::DESC);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(rows({flatdoc("code_s", "z", "labels", vecs("z"), "addr_ip", "2001:db8::1"),
                  Doc{}, flatdoc("code_s", "", "labels", vecs(""), "addr_ip", "10.0.0.1")}), expected);
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    {
      bool retrieving = false;
      Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* { retrieving = true; return nullptr; });
      counts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
        if (retrieving) { EXPECT_EQ(PartKind::DOCS_BITMAP, kind); }
      });
      auto clear = scope_guard([&] {
        Signal::unlisten("retrievalBatch");
        counts->observeChecks({});
      });
      EXPECT_EQ(rows({Doc{}}), query(cached, true, true));
    }
    EXPECT_EQ(expected, query(cached));
    auto reads = counts->sourceReads();
    EXPECT_EQ(expected, query(cached));
    EXPECT_EQ(reads, counts->sourceReads());
    EXPECT_EQ(expected, query(cached, false));
    EXPECT_EQ(reads, counts->sourceReads());
  }
  if (GetParam()) {
    class SplitDirectory : public StrictDirectory {
      StrictDirectory second;
      std::string dictionary;
    public:
      SplitDirectory(std::shared_ptr<Directory> source, std::shared_ptr<StrictStorageCounters> first,
                     std::shared_ptr<StrictStorageCounters> other, std::string dictionary)
          : StrictDirectory(source, first, StrictWholeFiles::DENY),
            second(std::move(source), std::move(other), StrictWholeFiles::DENY), dictionary(std::move(dictionary)) {}
      std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
        return name == dictionary ? second.openFile(name, options) : StrictDirectory::openFile(name, options);
      }
    };
    auto first = cache(true);
    auto second = cache(true);
    const auto& field = *oracle.fieldInfo("code_s");
    auto& original = oracle.core();
    auto data = original.slice(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
    auto offsets = original.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    auto trie = original.slice(field.termTrie(), PartKind::TERM_TRIE);
    auto parts = std::array{data, offsets, trie};
    uint64_t start = Postings::LUXIR_HEADER.size();
    RelocatedPart relocated(*source, snapshot, oracle, parts, start);
    SplitDirectory dir(relocated.dir, first, second, relocated.name);
    auto core = SegmentCore::create(dir, original.id(), original.epoch(), relocated.manifest);
    auto& postings = core->rootReader();
    auto& terms = *const_cast<field_parts::Terms*>(postings.fieldInfo("code_s")->terms());
    terms.location = seg_location(relocated.file, start);
    auto cached = relocated.open(dir, snapshot, core);
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    auto& type = *cached->schema()->getFieldTypePtr("code_s");
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    std::array<RowIndex, 1> order{0};
    std::array docs{segdoc(0, 1)};
    std::array<std::string_view, 1> output;
    uint8_t present = 0;
    auto admissions = second->readCounts().ledgers;
    auto reads = second->sourceReads();
    loadCachedStrColForSegment(*req, *cached, postings.fieldInfo("code_s"), type, order, docs,
                               output, {}, &present, req->mr, NativeValueOutput(), batch);
    batch.resolve();
    EXPECT_EQ(0, present);
    EXPECT_EQ(admissions, second->readCounts().ledgers);
    EXPECT_EQ(reads, second->sourceReads());
  }

}

TEST_P(RetrievalBatchTest, ColdRankOrdinalPage) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  auto saved = OrdColWriter::setFormatOverrideForTests(OrdColWriter::FormatOverride::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriter::setFormatOverrideForTests(saved); });
  SplitMix64 random(53);
  std::vector<Doc> corpus;
  for (int32_t doc = 0; doc < 20000; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc % 4 == 0) {
      row.emplace_back("code_s", std::format("{:04}-{:016x}{:016x}", doc / 4 * 2399 % 5000, random(), random()));
    }
    corpus.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(corpus, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto rows = std::array<RowIndex, 5>{0, 1, 2, 3, 4};
  auto docs = std::array{segdoc(0, 12), segdoc(0, 20), segdoc(0, 20), segdoc(0, 21), segdoc(0, 16500)};
  constexpr uint64_t cap = 2 * 4096;
  auto project = [&](const auto& reader, uint64_t limit, bool refuse) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->setReadPinLimit(limit);
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    auto& postings = reader->segments().front().postingsReader();
    const auto* field = postings.fieldInfo("code_s");
    auto& type = *reader->schema()->getFieldTypePtr("code_s");
    std::array<std::string_view, 5> values{};
    std::array<uint8_t, 5> present{};
    auto entry = req->readPinnedBytes();
    auto load = [&] {
      loadCachedStrColForSegment(*req, *reader, field, type, rows, docs, values, {}, present.data(),
                                 req->mr, NativeValueOutput(), batch);
      batch.resolve();
    };
    if (refuse) {
      try {
        load();
        ADD_FAILURE() << "expected a pin limit error";
      } catch (const ResourceExhaustedError& error) {
        EXPECT_EQ("request_pin_limit_exceeded", error.code);
      }
    } else {
      load();
      EXPECT_EQ((std::array<uint8_t, 5>{1, 1, 1, 0, 1}), present);
      EXPECT_EQ(values[1], values[2]);
    }
    EXPECT_EQ(entry, req->readPinnedBytes());
    if (limit) { EXPECT_LE(req->readPinnedPeak(), limit); }
    return std::vector<std::string>(values.begin(), values.end());
  };
  auto expected = project(direct, 0, false);
  for (uint64_t limit : {0u, (unsigned)cap, 1u}) {
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    uint64_t reads = counts->sourceReads();
    if (limit == 1) {
      project(cached, limit, true);
      continue;
    }
    EXPECT_EQ(expected, project(cached, limit, false));
    EXPECT_GT(counts->sourceReads(), reads);
    reads = counts->sourceReads();
    EXPECT_EQ(expected, project(cached, limit, false));
    EXPECT_EQ(reads, counts->sourceReads());
  }
  auto& oracle = direct->segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("code_s");
  OrdColReader::Points points(field, oracle.core(), oracle.maxDoc());
  auto bitmap = field.docsBitmap();
  auto metadata = points.metadataSlice();
  auto offsets = field.termBlockOffsets();
  ASSERT_GT(field.terms()->dictionaryBytes, 64 * 1024u);
  ASSERT_LE(offsets.bytes, retrieval::WHOLE_OFFSETS_BYTES);
  for (PartKind hole : {PartKind::COLUMN_INDEX, PartKind::COLUMN, PartKind::TERM_BLOCKS}) {
    SCOPED_TRACE((int)hole);
    auto counts = cache();
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& core = cached->segments().front().segmentCore();
    {
      TestReadScope warm;
      core.slice(bitmap, PartKind::DOCS_BITMAP);
      core.slice(offsets, PartKind::TERM_OFFSETS);
      if (hole != PartKind::COLUMN_INDEX) {
        auto table = points.bindMetadata(core.slice(metadata, PartKind::COLUMN_INDEX));
        if (hole == PartKind::TERM_BLOCKS) {
          for (uint32_t index : {3u, 5u, 4125u}) {
            auto block = table.blockAt(index / OrdColReader::BLOCK_SIZE);
            auto slice = points.residualWindow(index % OrdColReader::BLOCK_SIZE, block).slice;
            if (slice.bytes) core.slice(slice, PartKind::COLUMN);
          }
        }
      }
    }
    std::vector<PartKind> asked;
    counts->observeRounds([&](std::span<const cache::CacheRead> ranges) {
      for (const auto& range : ranges) if (isOrdinalRead(range.kind)) asked.push_back(range.kind);
    });
    auto unlisten = scope_guard([&] { counts->observeRounds({}); });
    EXPECT_EQ(expected, project(cached, 0, false));
    EXPECT_TRUE(std::ranges::contains(asked, hole));
    EXPECT_FALSE(std::ranges::contains(asked, PartKind::TERM_OFFSETS));
    if (hole != PartKind::COLUMN_INDEX) { EXPECT_FALSE(std::ranges::contains(asked, PartKind::COLUMN_INDEX)); }
    if (hole == PartKind::TERM_BLOCKS) { EXPECT_FALSE(std::ranges::contains(asked, PartKind::COLUMN)); }
    EXPECT_GT(counts->discardUnpinned(), 0u);
  }

  if (GetParam()) {
    // Relocate the writer's real ordinal stream so record zero and its slack end at a chunk boundary.
    constexpr uint64_t chunk = cache::kResidentReadBytes;
    constexpr uint64_t recordBytes = sizeof(OrdColumnFormat::PredictedBlockInfo);
    auto& original = oracle.core();
    auto values = field.ordColumn()->values();
    uint64_t boundary = chunk;
    uint64_t start = boundary - recordBytes - kReadViewSlack - values.bytes;
    const std::array parts{original.slice(values, PartKind::COLUMN),
                           original.slice(metadata, PartKind::COLUMN_INDEX)};
    RelocatedPart relocated(*source, snapshot, oracle, parts, start);
    auto counts = cache(false, chunk);
    StrictDirectory dir(relocated.dir, counts, StrictWholeFiles::DENY);
    auto core = SegmentCore::create(dir, original.id(), original.epoch(), relocated.manifest);
    auto& postings = core->rootReader();
    const auto& relocatedField = *postings.fieldInfo("code_s");
    auto& column = *const_cast<field_parts::OrdColumn*>(relocatedField.ordColumn());
    column.location = seg_location(relocated.file, start);
    OrdColReader::Points relocatedPoints(relocatedField, *core, postings.maxDoc());
    auto table = core->part(relocatedPoints.metadataSlice(), PartKind::COLUMN_INDEX).whole();
    auto record = relocatedPoints.recordSlice(0);
    ASSERT_FALSE(ReadScopeAccess::ItemRead::fitsSlot(table));
    {
      TestReadScope warm;
      auto bytes = core->slice(record, PartKind::COLUMN_INDEX);
      auto predictor = relocatedPoints.decodeRecord(0, bytes);
      auto payload = relocatedPoints.residualWindow(3, predictor).slice;
      if (payload.bytes) core->slice(payload, PartKind::COLUMN);
      core->slice(relocatedField.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
      core->slice(relocatedField.termBlockOffsets(), PartKind::TERM_OFFSETS);
    }
    auto unselected = core->part(relocatedPoints.recordSlice(1), PartKind::COLUMN_INDEX).whole();
    auto stillCold = [&] {
      TestReadScope scope;
      return !currentReadScope()->tryPin(unselected);
    };
    ASSERT_TRUE(stillCold());
    auto req = localReq(helper.getSearchEngine());
    RetrievalBatch batch(*req);
    RetrievalBatch::RankedRows ranks(std::pmr::get_default_resource());
    ranks.push_back({0, 3});
    std::array<std::string_view, 1> output;
    auto& type = *snapshot.schema->getFieldTypePtr("code_s");
    auto reads = counts->sourceReads();
    auto rounds = counts->readCounts().rounds;
    retrieval::loadRankedPointOrdinals(*req, postings, relocatedField, type, std::move(ranks), output,
                                      {}, nullptr, req->mr, NativeValueOutput(), batch);
    batch.resolve();
    EXPECT_EQ(expected.front(), output.front());
    EXPECT_EQ(reads, counts->sourceReads());
    EXPECT_EQ(rounds, counts->readCounts().rounds);
    EXPECT_TRUE(stillCold());
    EXPECT_EQ(0u, req->readPinnedBytes());
  }

}

TEST_P(RetrievalBatchTest, SelectedPredictionCorruptionAndDenseRecordDemand) {
  if (!GetParam()) GTEST_SKIP() << "checks native headroom and recording";
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t block = OrdColumnFormat::BLOCK_SIZE;
  constexpr uint64_t chunk = cache::kResidentReadBytes;
  constexpr uint64_t bytes = sizeof(OrdColumnFormat::PredictedBlockInfo);
  std::vector<Doc> corpus;
  for (int32_t doc = 0; doc < 8 * block + 4; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc % 4 == 0) row.emplace_back("code_s", doc % 12 ? "blue" : "red");
    corpus.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(corpus, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& oracle = mapped.segments().front().postingsReader();
  auto& original = oracle.core();

  enum class Path { MAPPED, HEADROOM, SELECTED, COLD, FINITE, DENSE_COLD };
  for (auto path : {Path::MAPPED, Path::HEADROOM, Path::SELECTED, Path::COLD, Path::FINITE, Path::DENSE_COLD}) {
    SCOPED_TRACE((int)path);
    bool dense = path == Path::DENSE_COLD;
    const auto& field = *oracle.fieldInfo(dense ? "id" : "code_s");
    ASSERT_EQ(dense, OrdColReader::Points::addressableByDoc(field, oracle.maxDoc()));
    ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
    auto values = field.ordColumn()->values();
    auto metadata = original.slice(field.ordBlockMetadata(oracle.maxDoc()), PartKind::COLUMN_INDEX);
    std::vector<char> records(metadata.begin(), metadata.end());
    if (!dense) {
      ASSERT_GE(records.size(), 3 * bytes);
      OrdColumnFormat::PredictedBlockInfo record;
      memcpy(&record, records.data() + bytes, bytes);
      record.bits = 33;
      memcpy(records.data() + bytes, &record, bytes);
    }
    uint64_t start = 2 * chunk - values.bytes - bytes - (dense ? kReadViewSlack : 0);
    ASSERT_GT(start, chunk);
    const std::array parts{original.slice(values, PartKind::COLUMN), ReadView(records)};
    RelocatedPart relocated(*source, snapshot, oracle, parts, start);
    auto counts = cache(path == Path::HEADROOM, chunk);
    StrictDirectory directory(relocated.dir, counts, StrictWholeFiles::DENY);
    Directory& input = path == Path::MAPPED ? static_cast<Directory&>(*relocated.dir) : static_cast<Directory&>(directory);
    auto core = SegmentCore::create(input, original.id(), original.epoch(), relocated.manifest);
    auto& postings = core->rootReader();
    const auto& changed = *postings.fieldInfo(std::string_view(field.name));
    const_cast<field_parts::OrdColumn*>(changed.ordColumn())->location = seg_location(relocated.file, start);
    auto index = relocated.open(input, snapshot, core);
    OrdColReader::Points geometry(changed, *core, postings.maxDoc());
    auto recordRange = [&](uint64_t number) { return core->part(geometry.recordSlice(number), PartKind::COLUMN_INDEX).whole(); };
    {
      OperationReadScope warm;
      if (path == Path::HEADROOM || path == Path::SELECTED) {
        warm.scope.pin(core->part(changed.docsBitmap(), PartKind::DOCS_BITMAP).whole());
      }
      if (path == Path::HEADROOM) {
        warm.scope.pin(core->part(changed.ordColumn()->values(), PartKind::COLUMN).whole());
        warm.scope.pin(core->part(geometry.metadataSlice(), PartKind::COLUMN_INDEX).whole());
        warm.scope.pin(core->part(changed.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole());
        warm.scope.pin(core->part(changed.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
      } else if (path == Path::SELECTED) {
        ASSERT_FALSE(ReadScopeAccess::ItemRead::fitsSlot(core->part(geometry.metadataSlice(), PartKind::COLUMN_INDEX).whole()));
        warm.scope.pin(recordRange(1));
      } else if (dense) {
        ASSERT_FALSE(warm.scope.tryPin(recordRange(0)));
      }
    }
    std::vector<uint64_t> recordAsks;
    counts->observeRounds([&](std::span<const cache::CacheRead> asks) {
      for (const auto& ask : asks) if (ask.kind == PartKind::COLUMN_INDEX) recordAsks.push_back(ask.extent.length());
    });
    std::vector<uint64_t> residentRecords;
    OrdinalReadObserver observer = [&](const ReadRange& range) {
      if (range.kind() == PartKind::COLUMN_INDEX) residentRecords.push_back(range.extent().length());
    };
    ordinalReadObserver.store(&observer, std::memory_order_release);
    auto clear = scope_guard([&] {
      ordinalReadObserver.store(nullptr, std::memory_order_release);
      counts->observeRounds({});
    });
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    if (path == Path::FINITE) req->setReadPinLimit(4 * chunk);
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    std::array<RowIndex, 2> order{0, 1};
    std::array docs{segdoc(0, dense ? 12 : 4 * block), segdoc(0, 8 * block)};
    std::array<std::string_view, 2> output{};
    std::array<uint8_t, 2> present{};
    auto& type = *index->schema()->getFieldTypePtr(std::string_view(field.name));
    auto load = [&](std::span<RowIndex> rows) {
      loadCachedStrColForSegment(*req, *index, &changed, type, rows, docs, output, {}, present.data(),
                                 req->mr, NativeValueOutput(), batch);
      batch.resolve();
    };
    if (dense) {
      load(std::span(order).first(1));
      EXPECT_EQ("12", output[0]);
      EXPECT_EQ((std::vector<uint64_t>{bytes}), recordAsks);
      OperationReadScope probe;
      EXPECT_FALSE(probe.scope.tryPin(recordRange(1)));
    } else {
      try {
        load(order);
        ADD_FAILURE() << "expected selected record corruption";
      } catch (const SegmentCorruptError& error) {
        std::string_view message(error.what());
        for (const auto& part : {std::string("invalid prediction width"), std::string("field 'code_s'"),
                                 std::format("Segment '{}'", core->segmentName()), std::format("file '{}'", relocated.name)}) {
          EXPECT_NE(message.find(part), std::string_view::npos) << message;
        }
      }
      EXPECT_EQ((std::array<std::string_view, 2>{}), output);
      EXPECT_EQ((std::array<uint8_t, 2>{}), present);
      if (path == Path::HEADROOM) {
        EXPECT_EQ((std::vector<uint64_t>{metadata.size()}), residentRecords);
      } else if (path == Path::SELECTED) {
        EXPECT_EQ((std::vector<uint64_t>{bytes}), residentRecords);
      } else if (path == Path::COLD) {
        EXPECT_EQ((std::vector<uint64_t>{2 * bytes}), recordAsks);
      } else if (path == Path::FINITE) {
        EXPECT_EQ((std::vector<uint64_t>{bytes, bytes}), recordAsks);
      }
    }
  }
}

TEST_P(RetrievalBatchTest, RankPrefixSurvivesTheNextBitmapBucketHole) {
  if (!GetParam()) GTEST_SKIP() << "checks native local presence and reclaim";
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t next = 65536;
  constexpr int32_t count = next + 4 * 4160;
  auto term = [](int32_t doc) {
    constexpr std::array terms{"red", "blue", "green", "yellow", "black", "white", "orange"};
    return terms[(doc / 4) % terms.size()];
  };
  std::vector<Doc> corpus;
  for (int32_t doc = 0; doc < count; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc % 4 == 0) row.emplace_back("code_s", term(doc));
    corpus.push_back(std::move(row));
  }
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  ASSERT_TRUE(helper.indexAll(corpus, UpdateMessage::COMMIT).success);
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader oracle(*source, snapshot);
  auto& mapped = oracle.segments().front().postingsReader();
  const auto& original = *mapped.fieldInfo("code_s");
  auto view = mapped.core().slice(original.docsBitmap(), PartKind::DOCS_BITMAP);
  BitmapLocator locator(view.size(), mapped.maxDoc(), original.docsWithField, {});
  std::array docs{segdoc(0, next + 4), segdoc(0, 5), segdoc(0, 4), segdoc(0, next + 12),
                  segdoc(0, next + 5), segdoc(0, 4), segdoc(0, next + 4), segdoc(0, 40)};
  std::array<RowIndex, 8> sorted{2, 5, 1, 7, 0, 6, 4, 3};
  auto tail = locator.tail();
  std::vector<BitmapLocator::Bucket> buckets;
  locator.visitBuckets(tail.in(view), sorted.size(), [&](size_t i) { return docs[sorted[i]].docId(); },
                       [&](auto bucket, size_t, size_t) { buckets.push_back(bucket); });
  ASSERT_EQ(2u, buckets.size());
  ASSERT_FALSE(buckets[0].sparse());
  ASSERT_FALSE(buckets[1].sparse());

  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(dir, snapshot);
  auto& postings = index->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("code_s");
  ASSERT_FALSE(OrdColReader::Points::addressableByDoc(field, postings.maxDoc()));
  auto part = postings.core().part(field.docsBitmap(), PartKind::DOCS_BITMAP);
  auto prefix = part.subrange(buckets[0].extent.offset, buckets[0].extent.bytes);
  {
    OperationReadScope warm;
    warm.scope.pin(part.subrange(tail.offset, tail.bytes));
    warm.scope.pin(prefix);
    EXPECT_FALSE(warm.scope.tryPin(part.subrange(buckets[1].extent.offset, buckets[1].extent.bytes)));
  }

  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadFrameBinding binding({&req->readScope, &req->control});
  RetrievalBatch batch(*req);
  std::array<std::string_view, 8> output{};
  std::array<uint8_t, 8> present{};
  static thread_local unsigned writes;
  writes = 0;
  auto copy = +[](std::string_view term, std::pmr::memory_resource& memory) {
    ++writes;
    return api::build::arenaStr(memory, term);
  };
  auto entry = req->readPinnedBytes();
  {
    std::vector<RowIndex> order(sorted.begin(), sorted.end());
    auto local = batch.ordinalPresence(postings, field, order, docs);
    ASSERT_EQ(4u, local.consumed);
    ASSERT_EQ(3u, local.ranked.size());
    EXPECT_EQ(2u, local.ranked[0].row);
    EXPECT_EQ(5u, local.ranked[1].row);
    EXPECT_EQ(7u, local.ranked[2].row);
    EXPECT_EQ(1u, local.ranked[0].index);
    EXPECT_EQ(1u, local.ranked[1].index);
    EXPECT_EQ(10u, local.ranked[2].index);
    batch.deferOrdinalPresence(postings, field, std::span(order).subspan(local.consumed), docs,
                               {output, {}, present.data(), &req->mr, copy, {}}, std::move(local.ranked));
    std::ranges::fill(order, UINT32_MAX);
  }
  ASSERT_GT(counts->discardUnpinned(), 0u);
  size_t bitmapReads = 0;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    for (const auto& read : reads) {
      if (read.kind != PartKind::DOCS_BITMAP) continue;
      ++bitmapReads;
      EXPECT_TRUE(read.extent.end() <= prefix.extent().offset() || read.extent.offset() >= prefix.extent().end());
    }
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  batch.resolve();
  EXPECT_GT(bitmapReads, 0u);
  EXPECT_EQ(6u, writes);
  EXPECT_EQ((std::array<uint8_t, 8>{1, 0, 1, 1, 0, 1, 1, 1}), present);
  for (size_t i = 0; i < docs.size(); ++i) {
    auto doc = docs[i].docId();
    EXPECT_EQ(doc % 4 ? std::string_view() : std::string_view(term(doc)), output[i]);
  }
  EXPECT_EQ(entry, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, CoveredDirectKeysCheckRangeAndSparseZero) {
  if (!GetParam()) GTEST_SKIP() << "checks a native recorded cover";
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> corpus;
  for (int doc = 0; doc < 4; ++doc) {
    auto row = flatdoc("id", std::to_string(doc), "dense_s", doc % 3 == 0 ? "a" : doc % 3 == 1 ? "b" : "c");
    if (doc != 2) row.emplace_back("sparse_s", doc % 2 ? "a" : "b");
    corpus.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(corpus, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& oracle = mapped.segments().front().postingsReader();
  const auto& field = *oracle.fieldInfo("dense_s");
  auto values = oracle.core().slice(field.ordColumn()->values(), PartKind::COLUMN);
  ASSERT_EQ(1u, values.size());
  ASSERT_EQ(3, field.indexedTotals().numTerms);
  // Two bits store ordinals less one: docs zero and one take the unused code 3.
  char damaged = (char)((values[0] & 0xf0) | 0x0f);
  uint64_t start = Postings::LUXIR_HEADER.size();
  RelocatedPart relocated(*source, snapshot, oracle, std::array{ReadView(&damaged, 1)}, start);
  auto counts = cache();
  StrictDirectory dir(relocated.dir, counts, StrictWholeFiles::DENY);
  auto core = SegmentCore::create(dir, oracle.core().id(), oracle.core().epoch(), relocated.manifest);
  auto& postings = core->rootReader();
  const auto* dense = postings.fieldInfo("dense_s");
  const auto* sparse = postings.fieldInfo("sparse_s");
  const_cast<field_parts::OrdColumn*>(dense->ordColumn())->location = seg_location(relocated.file, start);
  ASSERT_EQ(field_parts::OrdIndexing::DOC_ID, sparse->ordColumn()->indexing);
  auto index = relocated.open(dir, snapshot, core);
  {
    OperationReadScope warm;
    for (auto* info : {dense, sparse}) warm.scope.pin(core->part(info->ordColumn()->values(), PartKind::COLUMN).whole());
  }
  auto reads = counts->sourceReads();
  for (int doc : {0, 1, 2}) {
    SCOPED_TRACE(doc);
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    ReadFrameBinding binding({&req->readScope, &req->control});
    RetrievalBatch batch(*req);
    auto* info = doc < 2 ? dense : sparse;
    auto& type = *index->schema()->getFieldTypePtr(doc < 2 ? "dense_s" : "sparse_s");
    std::array<RowIndex, 1> order{0};
    std::array docs{segdoc(0, doc)};
    std::array<std::string_view, 1> output{};
    uint8_t present = 0;
    auto load = [&] {
      loadCachedStrColForSegment(*req, *index, info, type, order, docs, output, {}, &present, req->mr, NativeValueOutput(), batch);
      batch.resolve();
    };
    if (doc < 2) {
      EXPECT_THROW(load(), SegmentCorruptError);
    } else {
      load();
    }
    EXPECT_TRUE(output[0].empty());
    EXPECT_EQ(0, present);
    EXPECT_EQ(reads, counts->sourceReads());
    EXPECT_EQ(0u, req->readPinnedBytes());
  }
}

TEST_P(RetrievalBatchTest, CancelDuringDictionaryGroupingOrFanout) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.indexAll(std::vector<Doc>{flatdoc("id", "term")}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  for (bool grouping : {true, false}) {
    SCOPED_TRACE(grouping);
    auto req = localReq(helper.getSearchEngine());
    auto counts = cache();
    StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
    req->reader = std::make_shared<IndexReader>(dir, reopenSnapshot(*writer));
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    ReadFrameBinding binding({&req->readScope, &req->control});
    auto& postings = req->reader->segments().front().postingsReader();
    RetrievalBatch batch(*req);
    MemPool pool;
    RetrievalBatch::Dictionary dictionary(batch, pool, postings, *postings.fieldInfo("id"));
    std::array<std::string_view, 257> slots{};
    static thread_local std::stop_source* stop;
    static thread_local uint64_t readsAtStop;
    static thread_local StrictStorageCounters* observed;
    stop = &stopSource;
    observed = counts.get();
    auto copy = +[](std::string_view term, std::pmr::memory_resource& memory) {
      readsAtStop = observed->sourceReads();
      stop->request_stop();
      return api::build::arenaStr(memory, term);
    };
    if (grouping) {
      Signal::listen("retrievalDictionaryGrouping", [&](void* request, void*, void*) -> void* {
        if (request == req.get()) {
          readsAtStop = observed->sourceReads();
          stop->request_stop();
        }
        return nullptr;
      });
    }
    auto clear = scope_guard([&] { if (grouping) Signal::unlisten("retrievalDictionaryGrouping"); });
    for (auto& slot : slots) batch.defer(dictionary, 0, {&slot, &req->mr, copy});
    batch.finish(dictionary);
    EXPECT_THROW(batch.resolve(), RequestInterrupted);
    EXPECT_TRUE(stopSource.stop_requested());
    EXPECT_EQ(readsAtStop, counts->sourceReads());
    auto written = std::ranges::count(slots, std::string_view("term"));
    if (grouping) {
      EXPECT_EQ(0, written);
    } else {
      EXPECT_GT(written, 0);
      EXPECT_LE(written, 128);
    }
    EXPECT_EQ(slots.size(), written + std::ranges::count(slots, std::string_view()));
  }
}

TEST_P(RetrievalBatchTest, CancelDuringResidualReplayAcrossZeroWidthBlocks) {
  if (!GetParam()) GTEST_SKIP() << "checks native recording";
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::PREDICTED);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int32_t block = OrdColumnFormat::BLOCK_SIZE;
  std::vector<Doc> corpus;
  for (int32_t doc = 0; doc < 4 * block; ++doc) {
    bool positiveWidth = (doc / block) % 2;
    corpus.push_back(flatdoc("id", std::to_string(doc), "code_s", positiveWidth && doc % 2 ? "b" : "a"));
  }
  ASSERT_TRUE(helper.indexAll(corpus, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  IndexReader mapped(*source, snapshot);
  auto& oracle = mapped.segments().front().postingsReader();
  auto& original = oracle.core();
  const auto& field = *oracle.fieldInfo("code_s");
  ASSERT_EQ(field_parts::OrdMode::PREDICTED, field.ordColumn()->mode);
  ASSERT_EQ(oracle.maxDoc(), field.docsWithField);
  auto values = field.ordColumn()->values();
  auto records = original.slice(field.ordBlockMetadata(oracle.maxDoc()), PartKind::COLUMN_INDEX);
  using Record = OrdColumnFormat::PredictedBlockInfo;
  ASSERT_EQ(4 * sizeof(Record), records.size());
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ((bool)(i & 1), loadUnaligned<Record>(records.data() + i * sizeof(Record)).bits > 0);
  }
  // Keep the residual bytes in a different chunk from the prediction records.
  ASSERT_LT(values.bytes, CHUNK);
  uint64_t start = 2 * CHUNK - values.bytes;
  const std::array parts{original.slice(values, PartKind::COLUMN), records};
  RelocatedPart relocated(*source, snapshot, oracle, parts, start);
  auto counts = cache();
  StrictDirectory dir(relocated.dir, counts, StrictWholeFiles::DENY);
  auto core = SegmentCore::create(dir, original.id(), original.epoch(), relocated.manifest);
  auto& postings = core->rootReader();
  const auto& changed = *postings.fieldInfo("code_s");
  const_cast<field_parts::OrdColumn*>(changed.ordColumn())->location = seg_location(relocated.file, start);

  auto req = localReq(helper.getSearchEngine());
  std::stop_source stopSource;
  req->control.setStopToken(stopSource.get_token());
  req->readScope.pin(core->part(changed.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole());
  req->readScope.pin(core->part(changed.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
  auto rounds = counts->readCounts().rounds;
  RetrievalBatch batch(*req);
  RetrievalBatch::RankedRows ranks(std::pmr::get_default_resource());
  std::array<std::string_view, 256> output{};
  for (uint32_t i = 0; i < 4; ++i) {
    uint32_t copies = i % 2 ? 127 : 1;
    uint32_t index = i * block + i % 2;
    for (uint32_t j = 0; j < copies; ++j) ranks.push_back({(uint32_t)ranks.size(), index});
  }
  static thread_local std::stop_source* stop;
  stop = &stopSource;
  auto copy = +[](std::string_view term, std::pmr::memory_resource& memory) {
    if (term == "b") stop->request_stop();
    return api::build::arenaStr(memory, term);
  };
  batch.deferOrdinalRows(postings, changed, std::move(ranks), {output, {}, nullptr, &req->mr, copy, {}});
  EXPECT_THROW(batch.resolve(), RequestInterrupted);
  EXPECT_TRUE(stopSource.stop_requested());
  EXPECT_EQ(rounds + 2, counts->readCounts().rounds);
  EXPECT_EQ("a", output[0]);
  EXPECT_EQ("a", output[128]);
  auto delayedWrites = std::ranges::count(output, std::string_view("b"));
  EXPECT_GT(delayedWrites, 0);
  EXPECT_LE(delayedWrites, 128);
}

TEST_P(RetrievalBatchTest, OrdinalPointsReuseLogicalByteButNotSlack) {
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> docs;
  for (int doc = 0; doc < 64; ++doc) {
    const char* code = doc == 4 ? "c" : doc % 2 ? "b" : "a";
    docs.push_back(flatdoc("id", std::to_string(doc), "code_s", code,
                          "body_w", doc < 2 || doc == 4 ? "needle" : "filler"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& postings = cached->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo("code_s");
    auto values = field.ordColumn()->values();
    ASSERT_EQ(2u, OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1));
    ASSERT_EQ(values.location.offset() / CHUNK, (values.location.offset() + 1 + kReadViewSlack) / CHUNK);
    auto query = [&] {
      auto req = localReq(helper.getSearchEngine());
      req->reader = cached;
      req->testForceOrdinalPoints = true;
      req->topDocs().matchQuery("body_w", "needle").fields({"code_s"}).limit(3);
      req->execute(-2);
      EXPECT_OK(req);
      return rows(req->getAllDocs());
    };
    query();
    std::vector<std::pair<uint64_t, uint64_t>> binds;
    OrdinalReadObserver observer = [&](const ReadRange& range) {
      if (range.kind() == PartKind::COLUMN) binds.emplace_back(range.extent().offset(), range.extent().length());
    };
    ordinalReadObserver.store(&observer, std::memory_order_release);
    auto clear = scope_guard([] { ordinalReadObserver.store(nullptr, std::memory_order_release); });
    auto reads = counts->sourceReads();
    EXPECT_EQ(rows({flatdoc("code_s", "a"), flatdoc("code_s", "b"), flatdoc("code_s", "c")}), query());
    EXPECT_EQ((std::vector<std::pair<uint64_t, uint64_t>>{{values.location.offset(), 1},
                                                        {values.location.offset() + 1, 1}}), binds);
    EXPECT_EQ(reads, counts->sourceReads());
  }
}

TEST_P(RetrievalBatchTest, ResidentSparseOrdinalsSkipBitmapAndDictionary) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& labels = schema.field("labels");
  labels.type = api::FieldDef::FieldClass::STRING;
  labels.multi = api::FieldDef::MultiMode::ARRAY;
  labels.column = true;
  schema.set(helper.collection());
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(OrdColWriterSettings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  SplitMix64 rng(43);
  std::vector<Doc> docs;
  for (int doc = 0; doc < 65536; ++doc) {
    auto row = flatdoc("id", std::to_string(doc));
    if (doc >= 3 && rng() % 4 != 0) {
      const char* value = doc % 2 ? "x" : "y";
      row.emplace_back("code_s", value);
      row.emplace_back("labels", vecs(value));
    }
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  ASSERT_EQ(1u, cached->segments().size());
  auto& reader = cached->segments().front().postingsReader();
  auto& core = reader.core();
  constexpr std::array names{"code_s", "labels"};
  {
    OperationReadScope warm;
    for (auto name : names) {
      const auto& field = *reader.fieldInfo(name);
      ASSERT_EQ(field_parts::OrdIndexing::DOC_ID, field.ordColumn()->indexing);
      ASSERT_FALSE(field.endValueRanks());
      warm.scope.pin(core.part(field.ordColumn()->values(), PartKind::COLUMN).whole());
    }
    for (auto name : names) {
      auto bitmap = reader.fieldInfo(name)->docsBitmap();
      ASSERT_FALSE(warm.scope.tryPin(core.part(bitmap, PartKind::DOCS_BITMAP).whole()));
    }
  }
  auto query = [&](const auto& index) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->topDocs().allQuery().fields({"code_s", "labels"}).limit(3);
    req->execute(-2);
    EXPECT_OK(req);
    return rows(req->getAllDocs());
  };
  auto expected = query(direct);
  ASSERT_EQ(rows({Doc{}, Doc{}, Doc{}}), expected);
  bool retrieving = false;
  size_t before = 0;
  int wholeChecks = 0;
  Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* {
    retrieving = true;
    before = counts->sourceReads();
    return nullptr;
  });
  counts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
    if (!retrieving) return;
    EXPECT_NE(PartKind::DOCS_BITMAP, kind);
    EXPECT_NE(PartKind::TERM_OFFSETS, kind);
    EXPECT_NE(PartKind::TERM_BLOCKS, kind);
    EXPECT_NE(PartKind::TERM_TRIE, kind);
    wholeChecks += kind == PartKind::COLUMN;
  });
  auto clear = scope_guard([&] {
    counts->observeChecks({});
    Signal::unlisten("retrievalBatch");
  });
  EXPECT_EQ(expected, query(cached));
  EXPECT_EQ(2, wholeChecks);
  EXPECT_EQ(before, counts->sourceReads());
}

// A RUNS column projects the same values through every read path: mapped,
// warm and cold cache, selected ordinal points and a pin limit.
TEST_P(RetrievalBatchTest, RunOrdinalsMatchDirectOnEveryPath) {
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  constexpr int count = 9001;
  std::vector<Doc> docs;
  for (int doc = 0; doc < count; ++doc) {
    int run = doc < 5000 ? doc / 37 : doc / 700;  // Blocks of many runs, of few and of one.
    auto row = flatdoc("id", std::to_string(doc), "body_w", doc % 9 == 4 ? "some" : doc % 900 == 5 ? "few" : "none");
    if (run % 5 != 3) row.emplace_back("label_s", std::format("v{:04}", run * 7 % 400));
    if (doc % 3 == 0) row.emplace_back("rank_s", std::format("r{:04}", run * 11 % 300));
    std::vector<std::string> labels{std::format("a{:04}", run % 90)};
    if (doc % 50 == 0) labels.push_back(std::format("b{:04}", run % 80));
    row.emplace_back("labels_ss", labels);
    docs.push_back(std::move(row));
  }
  std::map<std::string, std::vector<std::map<std::string, FieldVal>>> expected;
  for (auto format : {Format::DIRECT, Format::RUNS}) {
    OrdColWriterSettings::setFormatOverrideForTests(format);
    LuxirNode node;
    CollectionHelper helper(node);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto writer = helper.getIndexWriter();
    auto snapshot = reopenSnapshot(*writer);
    auto source = sourceDirectory(writer);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    ASSERT_EQ(1u, direct->segments().size());
    for (const char* name : {"label_s", "rank_s", "labels_ss"}) {
      ASSERT_EQ(format == Format::RUNS ? field_parts::OrdMode::RUNS : field_parts::OrdMode::DIRECT,
                direct->segments().front().postingsReader().fieldInfo(name)->ordColumn()->mode);
    }
    auto query = [&](const auto& index, const std::string& text, bool points, uint64_t pinLimit) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->testForceOrdinalPoints = points;
      if (pinLimit) req->setReadPinLimit(pinLimit);
      req->topDocs().matchQuery("body_w", text).fields({"id", "label_s", "rank_s", "labels_ss"}).limit(count);
      req->execute(-2);
      EXPECT_OK(req);
      return rows(req->getAllDocs());
    };
    for (std::string text : {"few", "some"}) {
      SCOPED_TRACE(text);
      auto mapped = query(direct, text, false, 0);
      if (format == Format::DIRECT) {
        ASSERT_EQ(text == "few" ? 10u : 1000u, mapped.size());
        expected[text] = mapped;
        continue;
      }
      EXPECT_EQ(expected[text], mapped);
      for (bool headroom : {false, true}) {
        for (bool points : {false, true}) {
          for (uint64_t pinLimit : {(uint64_t)0, 64 * CHUNK}) {
            SCOPED_TRACE(std::format("headroom {} points {} pins {}", headroom, points, pinLimit));
            auto counts = cache(headroom);
            StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
            auto cached = std::make_shared<IndexReader>(directory, snapshot);
            EXPECT_EQ(expected[text], query(cached, text, points, pinLimit));  // Cold.
            EXPECT_EQ(expected[text], query(cached, text, points, pinLimit));  // Warm.
          }
        }
      }
    }
  }
}

TEST_P(RetrievalBatchTest, OrdinalPointWindowsAreBorrowedAndRefetchedAfterEviction) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  if (!GetParam()) GTEST_SKIP() << "checks native item reads";
  constexpr std::array hits{200, 4600, 9100};
  for (bool predicted : {false, true}) {
    SCOPED_TRACE(predicted);
    LuxirNode node;
    CollectionHelper helper(node);
    using Format = OrdColWriterSettings::FormatOverride;
    auto saved = OrdColWriterSettings::setFormatOverrideForTests(predicted ? Format::PREDICTED : Format::DIRECT);
    auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
    std::vector<Doc> docs;
    for (int doc = 0; doc < 12288; ++doc) {
      auto value = std::to_string(doc * 331 % 12288);
      auto* body = std::ranges::find(hits, doc) == hits.end() ? "filler" : "needle";
      docs.push_back(flatdoc("id", std::to_string(doc), "label_s", value, "body_w", body));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    auto writer = helper.getIndexWriter();
    auto snapshot = reopenSnapshot(*writer);
    auto source = sourceDirectory(writer);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto& oracle = direct->segments().front().postingsReader();
    const auto& field = *oracle.fieldInfo("label_s");
    OrdColReader::Points points(field, oracle.core(), oracle.maxDoc());
    ASSERT_EQ(predicted, points.hasBlockRecords());
    auto metadata = points.metadataSlice();
    std::vector<field_parts::Slice> windows;
    {
      TestReadScope read;
      for (int doc : hits) {
        if (predicted) {
          auto records = points.bindMetadata(oracle.core().slice(metadata, PartKind::COLUMN_INDEX));
          windows.push_back(points.residualWindow(doc % OrdColReader::BLOCK_SIZE, records.blockAt(doc / OrdColReader::BLOCK_SIZE)).slice);
        } else {
          windows.push_back(points.directWindow(doc).slice);
        }
        ASSERT_GT(windows.back().bytes, 0u);
      }
    }
    auto chunkAt = [&](size_t i) { return windows[i].location.offset() / CHUNK; };
    ASSERT_LT(chunkAt(0), chunkAt(1));
    ASSERT_LT(chunkAt(1), chunkAt(2));
    auto query = [&](const auto& index, bool project) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->testForceOrdinalPoints = true;
      req->topDocs().matchQuery("body_w", "needle").fields({project ? "label_s" : "_score_"}).limit(hits.size());
      req->execute(-2);
      EXPECT_OK(req);
      return req;
    };
    auto expected = rows(query(direct, true)->getAllDocs());
    ASSERT_EQ(hits.size(), expected.size());

    for (bool headroom : {false, true}) {
      SCOPED_TRACE(headroom);
      auto counts = cache(headroom);
      auto directory = std::make_unique<StrictDirectory>(source, counts, StrictWholeFiles::DENY);
      auto cached = std::make_shared<IndexReader>(*directory, snapshot);
      std::shared_ptr<cache::FileState> column;
      auto warm = [&](bool hole) {
        auto& core = cached->segments().front().segmentCore();
        counts->observeRounds([&](auto reads) {
          for (const auto& read : reads) if (read.kind == PartKind::COLUMN) column = read.file;
        });
        {
          TestReadScope read;
          core.slice(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
          core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
          core.slice(metadata, PartKind::COLUMN_INDEX);
          for (size_t i = 0; i < windows.size(); ++i) {
            if (!hole || i != 1) core.slice(windows[i], PartKind::COLUMN);
          }
        }
        counts->observeRounds({});
        query(cached, false);
      };
      warm(false);
      ASSERT_TRUE(column);
      auto lane = [&](size_t i) { return cache::stateAt(cache::pinFile(*column)->states, chunkAt(i)); };
      SearchRequest* active = nullptr;
      std::vector<uint64_t> charges, inlineWindows, demands;
      OrdinalReadObserver observer = [&](const ReadRange& range) {
        if (!active || range.kind() != PartKind::COLUMN) return;
        charges.push_back(active->readPinnedBytes());
        inlineWindows.push_back(range.extent().offset());
      };
      Signal::listen("retrievalBatch", [&](void* request, void*, void*) -> void* {
        active = (SearchRequest*)request;
        return nullptr;
      });
      auto clear = scope_guard([&] {
        Signal::unlisten("retrievalBatch");
        counts->observeRounds({});
        ordinalReadObserver.store(nullptr, std::memory_order_release);
      });
      ordinalReadObserver.store(&observer, std::memory_order_release);
      {
        auto req = localReq(helper.getSearchEngine());
        req->reader = cached;
        req->schema = cached->schema();
        req->testForceOrdinalPoints = true;
        std::array<segdoc, 2 * hits.size()> docs;
        std::array<RowIndex, docs.size()> ordRows;
        std::array<std::string_view, docs.size()> values;
        for (size_t i = 0; i < docs.size(); ++i) {
          docs[i] = segdoc(0, hits[i / 2]);
          ordRows[i] = (RowIndex)i;
        }
        ReadFrameBinding binding({&req->readScope, &req->control});
        RetrievalBatch batch(*req.get());
        std::pmr::monotonic_buffer_resource memory;
        loadCachedStrColForSegment(*req.get(), *cached,
            cached->segments().front().postingsReader().fieldInfo("label_s"), *req->schema->getFieldTypePtr("label_s"),
            ordRows, docs, values, {}, nullptr, memory, NativeValueOutput(), batch);
        batch.resolve();
        for (size_t i = 0; i < values.size(); i += 2) EXPECT_EQ(values[i], values[i + 1]);
        EXPECT_EQ(hits.size(), inlineWindows.size());
      }
      active = nullptr;
      charges.clear();
      inlineWindows.clear();
      auto sources = counts->sourceReads();
      auto rounds = counts->readCounts().rounds;
      {
        auto page = query(cached, true);
        EXPECT_EQ(expected, rows(page->getAllDocs()));
        ASSERT_EQ(hits.size(), charges.size());
        // The first dictionary lookup can pin the offset table. Later windows add no charge.
        EXPECT_EQ(charges[1], charges[2]);
        EXPECT_EQ(sources, counts->sourceReads());
        EXPECT_EQ(rounds, counts->readCounts().rounds);
        if (!headroom) {
          ASSERT_EQ(cache::RESIDENT, lane(1));
          ASSERT_GT(counts->discardUnpinned(), 0u);
          ASSERT_EQ(cache::ABSENT, lane(1));
        }
      }
      active = nullptr;
      if (headroom) {
        // A forced discard switches the engine to recording. Open a fresh headroom image with the hole.
        cached.reset();
        column.reset();
        counts = cache(true);
        directory = std::make_unique<StrictDirectory>(source, counts, StrictWholeFiles::DENY);
        cached = std::make_shared<IndexReader>(*directory, snapshot);
      }
      warm(true);
      ASSERT_TRUE(column);
      ASSERT_EQ(cache::ABSENT, lane(1));
      inlineWindows.clear();
      OperationReadScope keepDictionary;
      if (!headroom) {
        // Keep the claim about the submit-time discard independent of dictionary residency.
        auto& core = cached->segments().front().segmentCore();
        ASSERT_TRUE(keepDictionary.scope.tryPin(core.part(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole()));
        ASSERT_TRUE(keepDictionary.scope.tryPin(core.part(field.termBlockOffsets(), PartKind::TERM_OFFSETS).whole()));
      }
      counts->observeRounds([&](auto reads) {
        if (!active) return;
        for (const auto& read : reads) {
          EXPECT_EQ(PartKind::COLUMN, read.kind);
          demands.push_back(read.extent.offset());
        }
      });
      int waves = 0;
      Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
        ++waves;
        if (waves == 1 && !headroom) {
          EXPECT_EQ(cache::RESIDENT, lane(2));
          EXPECT_GT(counts->discardUnpinned(), 0u);
          EXPECT_EQ(cache::ABSENT, lane(2));
        }
        return nullptr;
      });
      auto clearWave = scope_guard([] { Signal::unlisten("retrievalReadWave"); });
      sources = counts->sourceReads();
      auto page = query(cached, true);
      EXPECT_EQ(expected, rows(page->getAllDocs()));
      EXPECT_STREQ(headroom ? "headroom" : "recorded", page->readScope.protection());
      EXPECT_EQ((std::vector{windows[1].location.offset()}), demands);
      EXPECT_EQ((std::vector{windows[0].location.offset(), windows[2].location.offset()}), inlineWindows);
      EXPECT_EQ(sources + 1, counts->sourceReads());
      EXPECT_EQ(1, waves);
      EXPECT_EQ(cache::RESIDENT, lane(1));
    }
  }
}

TEST_P(RetrievalBatchTest, FiniteOrdinalReadsSeparatePointsOffsetsAndBlocks) {
  for (bool predicted : {false, true}) {
    SCOPED_TRACE(predicted);
    LuxirNode node;
    CollectionHelper helper(node);
    ASSERT_TRUE(predicted ? indexResidualIds(helper) : indexSmallIds(helper, false));
    auto writer = helper.getIndexWriter();
    auto source = sourceDirectory(writer);
    auto snapshot = reopenSnapshot(*writer);
    auto direct = std::make_shared<IndexReader>(*source, snapshot);
    auto& postings = direct->segments().front().postingsReader();
    auto& field = *postings.fieldInfo("id");
    auto table = field.termBlockOffsets();
    auto column = field.ordColumn()->values();
    using Phase = std::pair<PartKind, std::vector<field_parts::Slice>>;
    std::vector<Phase> phases;
    std::vector<int> docs;
    if (predicted) {
      phases.emplace_back(PartKind::COLUMN_INDEX, std::vector{field.ordBlockMetadata(postings.maxDoc())});
      docs.assign(residualHits.begin(), residualHits.end());
    } else {
      for (int doc = 128; doc < postings.maxDoc(); doc += 320) docs.push_back(doc);
    }
    auto* metadata = predicted ? postings.core().slice(phases.front().second.front(), PartKind::COLUMN_INDEX).data()
                               : nullptr;
    std::vector<field_parts::Slice> ordinals, offsets, blocks;
    MemPool pool;
    TermsEnum terms(pool, postings, field);
    OrdColReader ords(postings, field);
    for (int doc : docs) {
      uint64_t index = doc;
      uint64_t width = OrdColumnFormat::directWidth(field.indexedTotals().numTerms, 1);  // Every doc has an id.
      uint64_t base = 0;
      if (metadata) {
        OrdColumnFormat::PredictedBlockInfo info;
        memcpy(&info, metadata + doc / 4096 * sizeof(info), sizeof(info));
        width = info.bits;
        base = info.payloadOffset;
        index = doc % 4096;
      }
      if (width) {
        uint64_t start = index * width / 8;
        ordinals.push_back(column.subSlice(base + start, ((index + 1) * width + 7) / 8 - start));
      }
      auto block = terms.blockForOrd(ords.ordAt(doc) - 1).ordinal;
      auto [off, bytes] = terms.offsetWindow(block, terms.offsetBit(block));
      offsets.push_back(table.subSlice(off, bytes));
      blocks.push_back(terms.blockPart(block).slice);
    }
    ASSERT_FALSE(ordinals.empty());
    phases.emplace_back(PartKind::COLUMN, std::move(ordinals));
    phases.emplace_back(PartKind::TERM_OFFSETS, std::move(offsets));
    phases.emplace_back(PartKind::TERM_BLOCKS, std::move(blocks));
    std::vector<PartKind> expectedPhases;
    for (const auto& [kind, slices] : phases) expectedPhases.push_back(kind);
    auto query = [&](const auto& index, uint64_t cap) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->setReadPinLimit(cap);
      req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(10);
      req->execute(-2);
      return req;
    };
    auto expected = query(direct, 0);
    ASSERT_OK(expected);
    ASSERT_EQ(docs.size(), expected->getAllDocs().size());
    for (bool headroom : {false, true}) {
      if (headroom && !GetParam()) continue;
      SCOPED_TRACE(headroom);
      for (unsigned residency = 0; residency < (1u << phases.size()); ++residency) {
        SCOPED_TRACE(residency);
        auto counts = cache(headroom);
        StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
        auto cached = std::make_shared<IndexReader>(dir, snapshot);
        auto& core = cached->segments().front().segmentCore();
        {
          OperationReadScope prefetch;
          for (size_t phase = 0; phase < phases.size(); ++phase) {
            if (!(residency & (1u << phase))) continue;
            for (auto slice : phases[phase].second) prefetch.scope.pin(core.part(slice, phases[phase].first).whole());
          }
        }
        SearchRequest* active = nullptr;
        std::vector<PartKind> submitted;
        std::vector<uint64_t> retainedBeforeWave;
        Signal::listen("retrievalBatch", [&](void* request, void*, void*) -> void* {
          active = (SearchRequest*)request;
          return nullptr;
        });
        Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
          retainedBeforeWave.push_back(active->readPinnedBytes());
          return nullptr;
        });
        counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
          if (!active || reads.empty()) return;
          submitted.push_back(reads.front().kind);
          for (const auto& read : reads) EXPECT_EQ(reads.front().kind, read.kind);
        });
        auto clear = scope_guard([&] {
          counts->observeRounds({});
          Signal::unlisten("retrievalBatch");
          Signal::unlisten("retrievalReadWave");
        });
        const uint64_t cap = 10 * CHUNK;
        auto result = query(cached, cap);
        ASSERT_OK(result);
        EXPECT_EQ(rows(expected->getAllDocs()), rows(result->getAllDocs()));
        EXPECT_EQ(expectedPhases, submitted);
        ASSERT_EQ(phases.size(), retainedBeforeWave.size());
        for (auto bytes : retainedBeforeWave) EXPECT_EQ(retainedBeforeWave.front(), bytes);
        EXPECT_LE(result->readPinnedPeak(), cap);
      }
    }
  }
}

TEST_P(RetrievalBatchTest, CancelBetweenOrdinalAndDictionaryWaves) {
  CollectionHelper helper;
  ASSERT_TRUE(indexSmallIds(helper, false));
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
    auto req = localReq(helper.getSearchEngine());
    req->reader = std::make_shared<IndexReader>(dir, snapshot);
    if (!headroom) req->setReadPinLimit(24 * 1024);
    req->testForceOrdinalPoints = headroom;
    std::stop_source stop;
    req->control.setStopToken(stop.get_token());
    int waves = 0;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      if (waves == 1 && !reads.empty() && reads.front().kind == PartKind::COLUMN) stop.request_stop();
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      Signal::unlisten("retrievalReadWave");
    });
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(10);
    req->execute(-2);
    EXPECT_FALSE(req->ok());
    EXPECT_EQ(1, waves);
    EXPECT_EQ(nullptr, req->docList());
  }
}

TEST_P(RetrievalBatchTest, MixedStreamedRepeatedOwnersWithArrayAndMissing) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "needs a writer directory with direct reads";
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
  auto selectedBlock = terms.blockPart(block).slice;
  ASSERT_LE(part.bytes + field.termBlockOffsets().bytes, 64 * 1024u);
  // Opening the segment reads the offsets table after the dictionary, so a chunk it shares with the
  // selected block is resident before the first query.
  uint64_t blockChunk = (selectedBlock.location.offset() + selectedBlock.bytes - 1) / CHUNK;
  if (blockChunk >= field.termBlockOffsets().location.offset() / CHUNK) {
    GTEST_SKIP() << "the selected block shares a cache chunk with the offsets table at this page size";
  }
  for (bool headroom : {false, true}) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    MixedDirectory dir(source, counts, Postings::getIndexFileNamePrefix(first.id(), first.epoch()));
    auto mixed = std::make_shared<IndexReader>(dir, snapshot);
    EXPECT_FALSE(mixed->segments()[0].segmentCore().hasCachedBaseImages());
    EXPECT_TRUE(mixed->segments()[1].segmentCore().hasCachedBaseImages());
    auto& last = mixed->segments().back().postingsReader();
    for (auto name : {"tags", "code_s"}) {
      auto* field = last.fieldInfo(name);
      ASSERT_TRUE(field && field->ordColumn()) << name;
    }
    bool sawColdBlock = false;
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      for (const auto& read : reads) {
        if (read.kind != PartKind::TERM_BLOCKS) continue;
        auto names = [&](field_parts::Slice slice) {
          return read.extent.offset() == slice.location.offset() && read.extent.length() == slice.bytes;
        };
        sawColdBlock |= names(selectedBlock) || (headroom && names(part));
      }
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    EXPECT_EQ(expected, query(mixed, -1));
    EXPECT_TRUE(sawColdBlock);
    auto warm = counts->sourceReads();
    EXPECT_EQ(expected, query(mixed, -2));
    EXPECT_EQ(warm, counts->sourceReads());
  }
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
    std::stop_source* cancelAtWait = nullptr;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      ++waves;
      if (cancelAtWait) cancelAtWait->request_stop();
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
    std::stop_source stop;
    cancelled->control.setStopToken(stop.get_token());
    cancelAtWait = &stop;
    cancelled->execute(-2);
    EXPECT_FALSE(cancelled->ok());
    EXPECT_TRUE(std::string_view(cancelled->errorMsg()).contains("cancelled"));
    EXPECT_TRUE(decoded.empty());
  }
}

TEST_P(RetrievalBatchTest, StoredFramesCanBeReclaimedBeforeCopyOutAndBetweenFrames) {
  if (!GetParam()) GTEST_SKIP() << "item records require the production range cache";
  CollectionHelper helper;
  SchemaBuilder schema;
  schema.storedResource("_stored_").max_docs_per_chunk = 1;
  for (const char* name : {"payload", "label"}) {
    auto& body = schema.field(name);
    body.type = api::FieldDef::FieldClass::TEXT;
    body.index = api::FieldDef::IndexMode::NONE;
    body.stored = true;
  }
  schema.set(helper.collection());
  SplitMix64 rng(83);
  std::vector<Doc> docs;
  constexpr int firstDoc = 16, nextDoc = 48;
  std::vector<std::string> expected;
  for (int i = 0; i < 64; ++i) {
    std::string value;
    for (uint64_t j = 0; j < CHUNK / 4; ++j) std::format_to(std::back_inserter(value), "{:016x}", rng());
    bool hit = i == firstDoc || i == nextDoc;
    if (hit) expected.push_back(value);
    // Its postings separate the stored directory from the query's postings and the catalog.
    docs.push_back(flatdoc("id", std::to_string(i), "body_w", hit ? "needle" : "filler",
                           "payload", value, "label", std::to_string(i), "aaa_s", value.substr(0, CHUNK / 16)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  StoredFieldsReader stored(oracle, *oracle.fieldInfo(Postings::STORED_DEFAULT_RESOURCE));
  std::vector<int64_t> firstDocs, offsets;
  stored.readChunkDirectory(firstDocs, offsets);
  ASSERT_EQ(firstDoc, firstDocs.at(firstDoc));
  ASSERT_EQ(nextDoc, firstDocs.at(nextDoc));
  ASSERT_GT(offsets.at(firstDoc + 1) - offsets.at(firstDoc), 2 * CHUNK);

  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& reader = cached->segments().front().postingsReader();
  const auto& field = *reader.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  const auto& storedPart = *field.stored();
  auto frames = reader.core().part(storedPart.chunks(), PartKind::STORED);
  auto allFrames = frames.whole().extent();
  auto frame = frames.subrange(offsets[firstDoc], offsets[firstDoc + 1] - offsets[firstDoc]);
  auto next = frames.subrange(offsets[nextDoc], offsets[nextDoc + 1] - offsets[nextDoc]);
  auto run = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    req->topDocs().matchQuery("body_w", "needle").fields({"payload", "label"}).limit(2)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  std::shared_ptr<cache::FileState> state;
  {
    ReadScope preload(ReadRole::OPERATION, {});
    preload.pin(next);
  }
  {
    int waves = 0, binds = 0;
    std::vector<std::pair<uint64_t, uint64_t>> demanded;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    Signal::listen("retrievalStoredFrameBound", [&](void*, void*, void*) -> void* {
      ++binds;
      EXPECT_EQ(1, waves);
      return nullptr;
    });
    counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
      for (const auto& read : reads) {
        if (read.kind != PartKind::STORED || read.extent.offset() < allFrames.offset() ||
            read.extent.offset() >= allFrames.end()) continue;
        demanded.emplace_back(read.extent.offset(), read.extent.length());
        state = read.file;
      }
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      Signal::unlisten("retrievalReadWave");
      Signal::unlisten("retrievalStoredFrameBound");
    });
    auto cold = run();
    ASSERT_OK(cold);
    EXPECT_EQ(2, waves);
    EXPECT_EQ(1, binds);
    ASSERT_EQ(1u, demanded.size());
    EXPECT_EQ(std::pair(frame.extent().offset(), frame.extent().length()), demanded.front());
  }
  ASSERT_TRUE(state);
  auto& image = *cache::pinFile(*state);
  auto range = cache::chunksOf(image, frame.extent().offset(), frame.extent().protectedLength());
  for (bool beforeCopy : {true, false}) {
    SCOPED_TRACE(beforeCopy);
    auto warm = run();
    ASSERT_OK(warm);
    // Keep the next frame warm while the response pauses after releasing the first.
    ReadScope keepNext(ReadRole::OPERATION, {});
    ASSERT_TRUE(keepNext.tryPin(next));
    auto fetches = counts->sourceReads();
    int framesSeen = 0, binds = 0;
    Signal::listen("retrievalStoredFrameBound", [&](void*, void*, void*) -> void* {
      if (++binds == 1) {
        for (uint32_t at = range.first; at <= range.last; ++at) {
          EXPECT_EQ(cache::RESIDENT, cache::stateAt(image.states, at));
        }
        counts->discardUnpinned();
        for (uint32_t at = range.first; at <= range.last; ++at) {
          EXPECT_EQ(cache::RESIDENT, cache::stateAt(image.states, at));
        }
      }
      return nullptr;
    });
    const char* signal = beforeCopy ? "retrievalStoredFrameReleased" : "retrievalStoredChunkDecoded";
    Signal::listen(signal, [&](void*, void*, void*) -> void* {
      if (++framesSeen == 1) {
        for (uint32_t at = range.first; at <= range.last; ++at) {
          EXPECT_EQ(cache::RESIDENT, cache::stateAt(image.states, at));
        }
        EXPECT_GT(counts->discardUnpinned(), 0u);
        for (uint32_t at = range.first; at <= range.last; ++at) {
          EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, at));
        }
      }
      return nullptr;
    });
    auto clear = scope_guard([&] {
      Signal::unlisten(signal);
      Signal::unlisten("retrievalStoredFrameBound");
    });
    auto req = run();
    ASSERT_OK(req);
    EXPECT_EQ(2, framesSeen);
    EXPECT_EQ(2, binds);
    const auto& actual = std::get<api::ColStr>(req->docList()->columns.at("payload").kind).v;
    EXPECT_TRUE(std::ranges::equal(expected, actual));
    const auto& labels = std::get<api::ColStr>(req->docList()->columns.at("label").kind).v;
    EXPECT_TRUE(std::ranges::equal(std::array{std::to_string(firstDoc), std::to_string(nextDoc)}, labels));
    EXPECT_EQ(fetches, counts->sourceReads());
  }
  auto warm = run();
  ASSERT_OK(warm);
  Signal::listen("retrievalStoredFrameBound", [](void*, void*, void*) -> void* {
    throw RequestError("test stopped at the stored frame bind");
  });
  auto clear = scope_guard([] { Signal::unlisten("retrievalStoredFrameBound"); });
  auto failed = run();
  EXPECT_FALSE(failed->ok());
  EXPECT_TRUE(std::string_view(failed->errorMsg()).contains("test stopped at the stored frame bind"));
  EXPECT_GT(counts->discardUnpinned(), 0u);
  for (uint32_t at = range.first; at <= range.last; ++at) {
    EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, at));
  }
}

TEST_P(RetrievalBatchTest, LargeStoredFrameUsesHeadroomAndDefersAnExactHole) {
  if (!GetParam()) GTEST_SKIP() << "checks native cached bodies";
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("payload");
  field.type = api::FieldDef::FieldClass::TEXT;
  field.index = api::FieldDef::IndexMode::NONE;
  field.stored = true;
  schema.set(helper.collection());
  SplitMix64 rng(83);
  std::string value;
  for (int i = 0; i < 96 * 1024; ++i) std::format_to(std::back_inserter(value), "{:016x}", rng());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "payload", value), UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    bool headroom = mode != 0;
    bool hole = mode == 2;
    auto counts = cache(headroom);
    StrictDirectory dir(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    auto& reader = cached->segments().front().postingsReader();
    const auto& info = *reader.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
    const auto& stored = *info.stored();
    ASSERT_EQ(1, stored.numChunks);
    ASSERT_EQ(0u, stored.dictionaryBytes);
    ASSERT_NE(nullptr, reader.openStoredMetadata(info));
    auto& core = reader.core();
    auto part = core.part(stored.chunks(), PartKind::STORED);
    auto frame = part.whole();
    ASSERT_GT(frame.extent().length(), cache::kResidentReadBytes);
    {
      ReadScope preload(ReadRole::OPERATION, {});
      preload.pin(core.part(stored.firstDocs, PartKind::STORED_INDEX).whole());
      preload.pin(core.part(stored.chunkOffsets, PartKind::STORED_INDEX).whole());
      if (hole) {
        // Leave an interior cache chunk absent, including the decoder slack of the first fill.
        uint64_t missing = (frame.extent().offset() / CHUNK + 2) * CHUNK - frame.extent().offset();
        preload.pin(part.subrange(0, missing - kReadViewSlack));
        preload.pin(part.subrange(missing + CHUNK, frame.extent().length() - missing - CHUNK));
        ASSERT_FALSE(preload.tryPin(frame));
      } else {
        preload.pin(frame);
      }
    }
    int binds = 0;
    std::vector<std::pair<uint64_t, uint64_t>> demand;
    Signal::listen("retrievalStoredFrameBound", [&](void*, void*, void*) -> void* { ++binds; return nullptr; });
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) {
        if (read.kind == PartKind::STORED) demand.emplace_back(read.extent.offset(), read.extent.length());
      }
    });
    auto clear = scope_guard([&] {
      Signal::unlisten("retrievalStoredFrameBound");
      counts->observeRounds({});
    });
    auto fetches = counts->sourceReads();
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    req->topDocs().allQuery().fields({"payload"}).limit(1).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    ASSERT_OK(req);
    auto result = std::get<api::ColStr>(req->docList()->columns.at("payload").kind).v;
    ASSERT_EQ(1u, result.size());
    EXPECT_TRUE(value == result.front());
    bool bound = headroom && !hole;
    EXPECT_EQ(bound ? 1 : 0, binds);
    ASSERT_EQ(bound ? 0u : 1u, demand.size());
    if (!bound) {
      EXPECT_EQ(std::pair(frame.extent().offset(), frame.extent().length()), demand.front());
    }
    EXPECT_EQ(hole, counts->sourceReads() > fetches);
  }
}

TEST_P(RetrievalBatchTest, RefusedStoredItemLoanDefersEachFrame) {
  if (!GetParam()) GTEST_SKIP() << "checks native item node checkout";
  CollectionHelper helper;
  SchemaBuilder schema;
  schema.storedResource("_stored_").max_docs_per_chunk = 1;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "body_t", "first"),
                               flatdoc("id", "b", "body_t", "second")}, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  auto& oracle = direct->segments().front().postingsReader();
  StoredFieldsReader stored(oracle, *oracle.fieldInfo(Postings::STORED_DEFAULT_RESOURCE));
  std::vector<int64_t> firstDocs, offsets;
  stored.readChunkDirectory(firstDocs, offsets);
  ASSERT_EQ(2u, offsets.size());
  offsets.push_back(stored.chunkRegionBytes());

  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto memory = std::make_shared<StorageMemory>(budget);
  auto counts = cache(false, CHUNK, std::make_shared<StorageAllocationAccount>(memory));
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& reader = cached->segments().front().postingsReader();
  const auto& info = *reader.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
  ASSERT_NE(nullptr, reader.openStoredMetadata(info));
  const auto& part = *info.stored();
  auto& core = reader.core();
  auto frames = core.part(part.chunks(), PartKind::STORED);
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  req->readScope.pin(core.part(part.firstDocs, PartKind::STORED_INDEX).whole());
  req->readScope.pin(core.part(part.chunkOffsets, PartKind::STORED_INDEX).whole());
  req->readScope.pin(frames.whole());
  {
    // Leave a pooled child ledger block for the exact round.
    ReadRound spare(req->readScope);
    spare.require(frames.whole());
  }
  // Leave enough metadata for the existing exact round's plan, below the charge for a new node.
  auto charge = StorageCharge(memory, budget - memory->bytes() - (sizeof(cache::Node) - 1));
  ReadScopeAccess pins(req->readScope);
  auto& input = frames.whole().file();
  std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
  while (true) {
    auto loan = std::make_unique<ReadScopeAccess::ItemRead>(pins, input, 1);
    if (!*loan) break;
    loans.push_back(std::move(loan));
  }
  int binds = 0;
  std::vector<std::pair<uint64_t, uint64_t>> demand;
  Signal::listen("retrievalStoredFrameBound", [&](void*, void*, void*) -> void* { ++binds; return nullptr; });
  counts->observeRounds([&](auto reads) {
    for (const auto& read : reads) {
      if (read.kind == PartKind::STORED) demand.emplace_back(read.extent.offset(), read.extent.length());
    }
  });
  auto clear = scope_guard([&] {
    Signal::unlisten("retrievalStoredFrameBound");
    counts->observeRounds({});
  });
  auto fetches = counts->sourceReads();
  req->topDocs().allQuery().fields({"body_t"}).limit(2).documentFormat(api::DocFormat::COLUMNS);
  req->execute(-2);
  ASSERT_OK(req);
  auto result = std::get<api::ColStr>(req->docList()->columns.at("body_t").kind).v;
  EXPECT_TRUE(std::ranges::equal(std::array<std::string_view, 2>{"first", "second"}, result));
  EXPECT_EQ(0, binds);
  ASSERT_EQ(2u, demand.size());
  for (size_t i = 0; i < demand.size(); ++i) {
    EXPECT_EQ(std::pair(part.location.offset() + offsets[i], (uint64_t)(offsets[i + 1] - offsets[i])), demand[i]);
  }
  EXPECT_EQ(fetches, counts->sourceReads());
}

TEST_P(RetrievalBatchTest, FiniteStoredLimitSkipsUnrelatedDirectories) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
  const uint64_t cap = 3 * CHUNK;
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

// A column of one term with no missing entry packs no bits: a cold read of
// it fetches nothing and still returns the term, with or without a pin limit.
TEST_P(RetrievalBatchTest, SingleTermDirectColumnReadsNoPayload) {
  CollectionHelper helper;
  using Format = OrdColWriterSettings::FormatOverride;
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(Format::DIRECT);
  auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
  std::vector<Doc> docs;
  for (int i = 0; i < 4096; ++i) {
    auto row = flatdoc("id", std::to_string(i), "one_s", "same");
    if (i % 3 == 0) row.emplace_back("rare_s", "only");  // Sparse enough for RANK.
    docs.push_back(std::move(row));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto source = sourceDirectory(writer);
  auto snapshot = reopenSnapshot(*writer);
  auto counts = cache();
  StrictDirectory dir(source, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& postings = cached->segments().front().postingsReader();
  EXPECT_EQ(field_parts::OrdIndexing::RANK, postings.fieldInfo("rare_s")->ordColumn()->indexing);
  for (const char* name : {"one_s", "rare_s"}) EXPECT_EQ(0u, postings.fieldInfo(name)->ordColumn()->valuesBytes);
  for (bool finite : {false, true}) {
    SCOPED_TRACE(finite);
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    if (finite) req->setReadPinLimit(16 * CHUNK);
    req->topDocs().allQuery().limit(4).fields({"one_s", "rare_s"});
    req->execute(-2);
    ASSERT_OK(req);
    EXPECT_EQ(rows({flatdoc("one_s", "same", "rare_s", "only"), flatdoc("one_s", "same"), flatdoc("one_s", "same"),
                    flatdoc("one_s", "same", "rare_s", "only")}),
              rows(req->getAllDocs()));
  }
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
  // The reference core sends the resident body through the same exact round.
  EXPECT_EQ(GetParam() ? 3 : 4, deferredBodies);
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

constexpr int denseNumericDocsPerSegment = 8 * NumColumnFormat::BLOCK_SIZE + 7;
constexpr int denseNumericSegments = 2;

bool indexDenseNumericFixture(CollectionHelper& helper) {
  helper.getIndexWriter()->setMergeFactor(denseNumericSegments + 2);
  // A filter would move the number's block table into a chunk that opening the reader loads.
  helper.getIndexWriter()->idFilterOptions.kind = IdFilter::Kind::NONE;
  SplitMix64 rng(18);
  for (int seg = 0; seg < denseNumericSegments; ++seg) {
    std::vector<Doc> docs;
    docs.reserve(denseNumericDocsPerSegment);
    for (int doc = 0; doc < denseNumericDocsPerSegment; ++doc) {
      auto value = doc == 0 ? INT64_MIN : (doc == 1 ? INT64_MAX : (int64_t)rng());
      // z_i keeps sample_i out of the chunk opening the segment reads.
      docs.push_back(flatdoc("id", std::to_string(seg * denseNumericDocsPerSegment + doc), "sample_i", value,
                             "z_i", (int64_t)rng()));
    }
    if (!helper.indexAll(docs, UpdateMessage::COMMIT).success) return false;
  }
  return true;
}

TEST_P(RetrievalBatchTest, DenseNumericPointWaves) {
  CollectionHelper helper;
  ASSERT_TRUE(indexDenseNumericFixture(helper));
  auto writer = helper.getIndexWriter();
  constexpr int docsPerSegment = denseNumericDocsPerSegment;
  constexpr int segments = denseNumericSegments;
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto oracle = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ((size_t)segments, oracle->segments().size());

  auto run = [&](uint64_t chunk, int segmentCount, int hits, PartKind warm, bool cancel, bool limited) {
    auto counts = cache(false, chunk);
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    if (limited) req->setReadPinLimit(2 * chunk);
    std::stop_source stopSource;
    if (cancel) req->control.setStopToken(stopSource.get_token());
    std::vector<segdoc> docs;
    std::vector<std::vector<RowIndex>> rows(segmentCount);
    std::vector<int64_t> expected(segmentCount * hits), actual(expected.size());
    for (int seg = 0; seg < segmentCount; ++seg) {
      auto& direct = oracle->segments()[seg].postingsReader();
      auto& postings = index->segments()[seg].postingsReader();
      const auto& field = *postings.fieldInfo("sample_i");
      const auto& number = *field.numberColumn();
      IntColReader reader(direct, *direct.fieldInfo("sample_i"));
      IntColReader::SparseValues values(reader);
      int tail = docsPerSegment - 1 - (warm == PartKind::COLUMN ? (int)(chunk / 8 + 8) : 0);
      for (int i = hits - 1; i >= 0; --i) {
        // Reversed destinations, repeated docs, distant values and the short tail.
        int doc = i < 2 ? 0 : (i == hits - 1 ? tail : tail / hits * i);
        docs.emplace_back(seg, doc);
        auto row = (RowIndex)docs.size() - 1;
        rows[seg].push_back(row);
        expected[row] = values.valueAt(doc);
      }
      std::ranges::reverse(rows[seg]);
      if (warm == PartKind::COLUMN_INDEX) {
        TestReadScope held;
        postings.core().slice(number.index().subSlice(0, NumColumnFormat::descriptorBytes(field.numValues)), warm);
      }
      if (warm == PartKind::COLUMN) {
        TestReadScope held;
        auto table = number.index().location.offset() / chunk * chunk;
        auto values = number.blocks();
        postings.core().slice(values.subSlice(0, table - values.location.offset() - kReadViewSlack), warm);
      }
    }

    std::vector<std::pair<PartKind, uint64_t>> demand;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) demand.emplace_back(read.kind, read.extent.length());
    });
    int waves = 0;
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* { ++waves; return nullptr; });
    if (cancel) {
      Signal::listen("retrievalNumericView", [&](void*, void* arg, void*) -> void* {
        EXPECT_EQ(PartKind::COLUMN_INDEX, static_cast<ReadRange*>(arg)->kind());
        stopSource.request_stop();
        return nullptr;
      });
    }
    auto clear = scope_guard([] {
      Signal::unlisten("retrievalReadWave");
      Signal::unlisten("retrievalNumericView");
    });
    auto read = [&] {
      RetrievalBatch batch(*req);
      for (int seg = 0; seg < segmentCount; ++seg) {
        auto& postings = index->segments()[seg].postingsReader();
        batch.deferNumeric(postings, *postings.fieldInfo("sample_i"), rows[seg], docs,
            batch.numericOutput([&](uint32_t row, int64_t value) { actual[row] = value; }));
      }
      batch.resolve();
    };
    if (cancel) {
      EXPECT_THROW(read(), RequestInterrupted);
      EXPECT_EQ(1, waves);
      EXPECT_EQ(0u, req->readPinnedBytes());
      return;
    }
    read();
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(0u, req->readPinnedBytes());
    if (limited) {
      EXPECT_LE(req->readPinnedPeak(), 2 * chunk);
      EXPECT_GT(waves, 2);
      return;
    }

    EXPECT_EQ((int)(warm == PartKind::CONTROL ? 2 : 1), waves);
    auto tableBytes = NumColumnFormat::descriptorBytes(docsPerSegment);
    size_t tables = 0;
    bool seenValues = false;
    for (auto [kind, bytes] : demand) {
      if (kind == PartKind::COLUMN_INDEX) {
        EXPECT_FALSE(seenValues);
        EXPECT_EQ(tableBytes, bytes);
        ++tables;
      } else {
        EXPECT_EQ(PartKind::COLUMN, kind);
        EXPECT_LE(bytes, 2 * sizeof(int64_t));
        seenValues = true;
      }
    }
    if (warm == PartKind::COLUMN_INDEX) {
      EXPECT_EQ(0u, tables);
    } else {
      // A descriptor can share a cache chunk with a catalog part opened by IndexReader.
      EXPECT_GT(tables, 0u);
      EXPECT_LE(tables, (size_t)segmentCount);
    }
    EXPECT_EQ(warm != PartKind::COLUMN, seenValues);
    auto fetches = counts->sourceReads();
    waves = 0;
    std::ranges::fill(actual, 41);
    read();
    EXPECT_EQ(expected, actual);
    EXPECT_EQ(0, waves);
    EXPECT_EQ(fetches, counts->sourceReads());
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_GT(counts->discardUnpinned(), 0u);
  };

  for (uint64_t chunk : std::set<uint64_t>{CHUNK, 65536}) {
    run(chunk, 1, 10, PartKind::CONTROL, false, false);
    run(chunk, segments, 100, PartKind::CONTROL, false, false);
  }
  run(CHUNK, 1, 10, PartKind::COLUMN_INDEX, false, false);
  run(CHUNK, 1, 10, PartKind::COLUMN, false, false);
  run(CHUNK, 1, 10, PartKind::CONTROL, true, false);
  run(CHUNK, 1, 10, PartKind::CONTROL, false, true);
}

TEST_P(RetrievalBatchTest, DenseNumericLocalHandoffAndRelease) {
  CollectionHelper helper;
  ASSERT_TRUE(indexDenseNumericFixture(helper));
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  IndexReader direct(*source, snapshot);
  auto& directPostings = direct.segments().front().postingsReader();
  IntColReader oracle(directPostings, *directPostings.fieldInfo("sample_i"));
  IntColReader::SparseValues expected(oracle);

  enum class Case { TABLE_HOLE, VALUE_HOLE, WARM, CANCEL, THROW };
  for (auto scenario : {Case::TABLE_HOLE, Case::VALUE_HOLE, Case::WARM, Case::CANCEL, Case::THROW}) {
    SCOPED_TRACE((int)scenario);
    auto counts = cache();
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto& postings = index->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo("sample_i");
    auto table = postings.core().part(field.numberColumn()->index(), PartKind::COLUMN_INDEX)
        .subrange(0, NumColumnFormat::descriptorBytes(field.numValues));
    auto part = postings.core().part(field.numberColumn()->blocks(), PartKind::COLUMN);
    auto value = [&](int doc) {
      auto block = oracle.blockInfo(doc / NumColumnFormat::BLOCK_SIZE);
      EXPECT_EQ(NumBlockInfo::RAW_BITS, block.bits());
      return part.subrange(block.payloadOffset() + doc % NumColumnFormat::BLOCK_SIZE * sizeof(int64_t),
                           sizeof(int64_t));
    };
    constexpr int gap = 2 * NumColumnFormat::BLOCK_SIZE;
    std::array docs = {segdoc(0, 3 * gap), segdoc(0, 0), segdoc(0, 2 * gap), segdoc(0, 2 * gap), segdoc(0, 1)};
    std::array<RowIndex, 5> order{1, 4, 3, 2, 0};
    std::shared_ptr<cache::FileState> imageState;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::COLUMN) imageState = read.file;
    });
    {
      TestReadScope warm;
      if (scenario != Case::TABLE_HOLE) currentReadScope()->pin(table);
      currentReadScope()->pin(value(0));
      currentReadScope()->pin(value(1));
      currentReadScope()->pin(value(gap));
      if (scenario != Case::VALUE_HOLE) currentReadScope()->pin(value(2 * gap));
      currentReadScope()->pin(value(3 * gap));
    }
    auto liveLoans = [&] {
      if (!GetParam()) return 0;
      auto& nodes = *cache::pinFile(*imageState)->nodes;
      int live = 0;
      for (uint32_t i = 0, size = nodes.count.load(); i < size; ++i) {
        auto* node = nodes.at(i);
        live += node->lock.load() == &node->itemLock;
      }
      return live;
    };
    ASSERT_TRUE(imageState);
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    std::array<int, 5> writes{};
    int numericWaves = 0;
    counts->observeRounds([&](auto reads) {
      ++numericWaves;
      for (const auto& read : reads) {
        EXPECT_TRUE(read.kind == PartKind::COLUMN_INDEX ||
                    read.extent.offset() == value(2 * gap).extent().offset());
        EXPECT_EQ(read.kind == PartKind::COLUMN_INDEX ? table.extent().length() : sizeof(int64_t),
                  read.extent.length());
      }
    });
    auto run = [&](bool reclaim, bool firstAttempt = false) {
      RetrievalBatch batch(*req);
      auto load = [&] {
        auto selection = batch.numericSource(postings, field, order, docs);
        EXPECT_TRUE(selection.local);
        batch.loadNumericPoints(postings, field, order, docs, selection.local, [&](RowIndex row, int64_t decoded) {
          EXPECT_EQ(expected.valueAt(docs[row].docId()), decoded);
          ++writes[row];
          if (row != 1) return;
          if (reclaim) {
            EXPECT_EQ((int)GetParam(), liveLoans());
            EXPECT_GT(counts->discardUnpinned(), 0u);
            if (GetParam()) {
              auto& image = *cache::pinFile(*imageState);
              EXPECT_TRUE(image.rangeResident((uint32_t)(value(0).extent().offset() / CHUNK),
                                              (uint32_t)(value(0).extent().offset() / CHUNK)));
              EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, (uint32_t)(value(gap).extent().offset() / CHUNK)));
            }
          }
          if (scenario == Case::CANCEL) stopSource.request_stop();
          if (scenario == Case::THROW) throw std::logic_error("numeric writer failed");
        });
      };
      if (scenario == Case::CANCEL) {
        EXPECT_THROW(load(), RequestInterrupted);
      } else if (scenario == Case::THROW) {
        EXPECT_THROW(load(), std::logic_error);
      } else {
        load();
      }
      EXPECT_EQ(0, liveLoans());
      EXPECT_EQ(0u, req->readPinnedBytes());
      if (scenario == Case::VALUE_HOLE && firstAttempt) {
        EXPECT_EQ((std::array<int, 5>{0, 1, 0, 0, 1}), writes);
        EXPECT_EQ(0, numericWaves);
      }
      if (scenario == Case::TABLE_HOLE && firstAttempt) {
        EXPECT_EQ((std::array<int, 5>{}), writes);
        EXPECT_EQ(0, numericWaves);
      }
      if (!reclaim || scenario == Case::WARM) batch.resolve();
      EXPECT_EQ(0, liveLoans());
      EXPECT_EQ(0u, req->readPinnedBytes());
    };
    bool fails = scenario == Case::CANCEL || scenario == Case::THROW;
    run(fails, true);
    if (fails) {
      EXPECT_EQ((std::array<int, 5>{0, 1, 0, 0, scenario == Case::CANCEL}), writes);
      EXPECT_EQ(0, numericWaves);
      EXPECT_GT(counts->discardUnpinned(), 0u);
      TestReadScope check;
      EXPECT_FALSE(currentReadScope()->tryPin(value(0)));
      continue;
    }
    EXPECT_EQ((std::array<int, 5>{1, 1, 1, 1, 1}), writes);
    EXPECT_EQ((int)(scenario == Case::TABLE_HOLE || scenario == Case::VALUE_HOLE), numericWaves);
    auto sourceReads = counts->sourceReads();
    numericWaves = 0;
    writes.fill(0);
    run(false);
    EXPECT_EQ((std::array<int, 5>{1, 1, 1, 1, 1}), writes);
    EXPECT_EQ(sourceReads, counts->sourceReads());
    EXPECT_EQ(0, numericWaves);
    if (scenario == Case::WARM) {
      TestReadScope keep;
      ASSERT_TRUE(currentReadScope()->tryPin(value(2 * gap)));
      ASSERT_TRUE(currentReadScope()->tryPin(value(3 * gap)));
      writes.fill(0);
      run(true);
      EXPECT_EQ((std::array<int, 5>{1, 1, 1, 1, 1}), writes);
      EXPECT_EQ(0, numericWaves);
      EXPECT_GT(counts->discardUnpinned(), 0u);
      EXPECT_FALSE(currentReadScope()->tryPin(value(0)));
    }
  }
}

TEST_P(RetrievalBatchTest, DenseNumericLocalTableSlotGeometry) {
  if (!GetParam()) GTEST_SKIP() << "checks native item slots";
  CollectionHelper helper;
  enum class Case { FIT, STRADDLE, OVERSIZE, ZERO_WIDTH };
  for (auto scenario : {Case::FIT, Case::STRADDLE, Case::OVERSIZE, Case::ZERO_WIDTH}) {
    SCOPED_TRACE((int)scenario);
    constexpr uint64_t limit = cache::kResidentReadBytes;
    constexpr uint64_t descriptorBytes = sizeof(NumBlockInfo);
    bool zero = scenario == Case::ZERO_WIDTH;
    bool fit = scenario == Case::FIT || zero;
    uint64_t tableBytes = zero ? descriptorBytes :
        (scenario == Case::OVERSIZE ? limit + descriptorBytes : limit - descriptorBytes);
    int32_t docs = (int32_t)(tableBytes / descriptorBytes * NumColumnFormat::BLOCK_SIZE);
    auto dir = std::make_shared<RAMDir>();
    PostingsWriter writer(*dir, 1, 1, docs);
    auto pad = [&](size_t bytes) {
      auto padding = writer.getOutputStream();
      std::vector<char> data(bytes);
      padding->write(data.data(), data.size());
      return writer.finishStream(std::move(padding));
    };
    auto header = alignUp(Postings::LUXIR_HEADER.size(), MAX_ALIGN);
    auto leading = pad(2 * CHUNK - header);
    ASSERT_EQ(2 * CHUNK, leading.end().offset());
    std::vector<NumBlockInfo> descriptors(tableBytes / descriptorBytes);
    uint64_t rawBytes = NumColumnFormat::BLOCK_SIZE * sizeof(int64_t);
    uint64_t blockBytes = zero ? 0 : alignUp(rawBytes, CHUNK);
    if (scenario == Case::STRADDLE) blockBytes += descriptorBytes;
    for (auto& descriptor : descriptors) {
      descriptor.baseBits = 7;
      descriptor.setPayload(blockBytes, 0);
    }
    auto stream = writer.getOutputStream();
    if (!zero) {
      descriptors.front().setPayload(0, NumBlockInfo::RAW_BITS);
      std::vector<char> payload(blockBytes);
      std::array<int64_t, 2> first{17, -31};
      std::memcpy(payload.data(), first.data(), sizeof(first));
      stream->write(payload.data(), payload.size());
    }
    stream->write(descriptors.data(), tableBytes);
    int64_t leaves = NumColumnFormat::LeafMeta::leafCount(docs);
    std::vector<NumBlockZone> zones(descriptors.size() + leaves, NumBlockZone{7, 7});
    if (!zero) {
      zones.front() = {-31, 17};
      std::fill_n(zones.begin() + descriptors.size(), NumColumnFormat::LEAVES_PER_BLOCK, NumBlockZone{0, 0});
      zones[descriptors.size()] = {-31, 17};
    }
    stream->write(zones.data(), zones.size() * sizeof(NumBlockZone));
    std::vector<uint32_t> orderByZone(leaves);
    for (bool descending : {false, true}) {
      NumColumnFormat::leafVisitOrder(std::span(zones).last(leaves), descending, orderByZone);
      stream->write(orderByZone.data(), orderByZone.size() * sizeof(uint32_t));
    }
    stream->writeInt(0);
    auto indexBytes = NumColumnFormat::LeafMeta::minimumIndexBytes(docs);
    ASSERT_EQ(blockBytes + indexBytes, stream.pos());
    auto slice = writer.finishStream(std::move(stream));
    auto& written = writer.addField(SpaceOrdinal::ROOT, "sample_i");
    written.header.type = FieldType::INT;
    written.header.flags = FieldType::COLUMN_STORED;
    written.setColumn(WrittenColumn{field_parts::NumberColumn{slice.location, blockBytes, indexBytes},
                                   docs, WrittenPresence{docs, {}}, {}, {},
                                   zero ? field_parts::ScalarBounds{7, 7} : field_parts::ScalarBounds{-31, 17}});
    pad(CHUNK);
    writeUnversionedRuns(writer);
    std::vector<FileDescriptor> files;
    ASSERT_TRUE(writer.finish(nullptr, &files));

    auto counts = cache();
    StrictDirectory directory(dir, counts, StrictWholeFiles::DENY);
    auto source = SegmentCore::source(1, 1, writer.catalogRange(), docs, files);
    auto core = SegmentCore::create(directory, 1, 1, source);
    auto& postings = core->rootReader();
    const auto& field = *postings.fieldInfo("sample_i");
    auto table = core->part(field.numberColumn()->index(), PartKind::COLUMN_INDEX).subrange(0, tableBytes);
    auto values = core->part(field.numberColumn()->blocks(), PartKind::COLUMN).whole();
    auto unrelated = core->part(leading.subSlice(CHUNK, 1), PartKind::CONTROL).whole();
    EXPECT_EQ(fit, ReadScopeAccess::ItemRead::fitsSlot(table));
    std::shared_ptr<cache::FileState> state;
    counts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::COLUMN_INDEX) state = read.file;
    });
    {
      TestReadScope warm;
      currentReadScope()->pin(table);
      currentReadScope()->pin(values);
      currentReadScope()->pin(unrelated);
    }
    ASSERT_TRUE(state);
    auto& image = *cache::pinFile(*state);
    auto [first, last] = image.protectedChunks(table.extent().offset(), table.extent().end());
    auto charge = image.chargeFor(first, last + 1);
    EXPECT_EQ(zero ? CHUNK : (fit ? limit : limit + CHUNK), charge);
    auto req = localReq(helper.getSearchEngine());
    RetrievalBatch batch(*req);
    std::array hits = {segdoc(0, 0), segdoc(0, 1)};
    std::array<RowIndex, 2> order{0, 1};
    ASSERT_TRUE(RetrievalBatch::cachedNumericPoints(postings, field));
    ASSERT_TRUE(batch.numericSource(postings, field, order, hits).local);
    auto before = counts->readCounts();
    auto reads = counts->sourceReads();
    int writes = 0;
    batch.loadNumericPoints(postings, field, order, hits, true, [&](RowIndex row, int64_t value) {
      EXPECT_EQ(zero ? 7 : (row ? -31 : 17), value);
      EXPECT_EQ(fit ? 0 : charge, req->readPinnedBytes());
      if (writes++ != 0) return;
      int slots = 0;
      for (uint32_t i = 0, n = image.nodes->count.load(); i < n; ++i) {
        auto* node = image.nodes->at(i);
        if (node->lock.load() != &node->itemLock) continue;
        cache::SpinGuard guard(node->itemLock);
        for (uint32_t j = 0; j < node->used; ++j) slots += node->recs[j].file == image.id;
      }
      EXPECT_EQ(scenario == Case::FIT ? 2 : 1, slots);
      EXPECT_GT(counts->discardUnpinned(), 0u);
      EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, (uint32_t)(unrelated.extent().offset() / CHUNK)));
      EXPECT_TRUE(image.rangeResident(first, last));
      if (!zero) {
        auto chunk = (uint32_t)(values.extent().offset() / CHUNK);
        EXPECT_TRUE(image.rangeResident(chunk, chunk));
      }
    });
    EXPECT_EQ(2, writes);
    batch.resolve();
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_EQ(reads, counts->sourceReads());
    EXPECT_EQ(before.rounds, counts->readCounts().rounds);
    EXPECT_EQ(fit, before.ledgers == counts->readCounts().ledgers);
    EXPECT_GT(counts->discardUnpinned(), 0u);
    EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, first));
  }
}

TEST_P(RetrievalBatchTest, DenseNumericLocalRefusedCheckout) {
  if (!GetParam()) GTEST_SKIP() << "checks native item node checkout";
  CollectionHelper helper;
  ASSERT_TRUE(indexDenseNumericFixture(helper));
  auto writer = helper.getIndexWriter();
  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto memory = std::make_shared<StorageMemory>(budget);
  auto counts = cache(false, CHUNK, std::make_shared<StorageAllocationAccount>(memory));
  StrictDirectory directory(sourceDirectory(writer), counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  auto& postings = index->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("sample_i");
  auto table = postings.core().part(field.numberColumn()->index(), PartKind::COLUMN_INDEX)
      .subrange(0, NumColumnFormat::descriptorBytes(field.numValues));
  auto value = postings.core().part(field.numberColumn()->blocks(), PartKind::COLUMN).subrange(0, sizeof(int64_t));
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  ReadScopeAccess access(req->readScope);
  ReadScopeAccess::owner(req->readScope, table.file());
  uint64_t tableCharge = 0;
  {
    auto warm = req->makeReadScope();
    warm.pin(table);
    tableCharge = req->readPinnedBytes();
    warm.pin(value);
    ASSERT_GT(req->readPinnedBytes(), tableCharge);
  }
  auto charge = StorageCharge(memory, budget - memory->bytes() - (sizeof(cache::Node) - 1));
  std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
  while (true) {
    auto loan = std::make_unique<ReadScopeAccess::ItemRead>(access, value.file(), 1);
    if (!*loan) break;
    loans.push_back(std::move(loan));
  }
  ASSERT_FALSE(loans.empty());
  int tableProbes = 0;
  counts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
    if (kind == PartKind::COLUMN_INDEX && ++tableProbes == 1) {
      // The failed checkout has already happened. Give the ordinary scope one pooled node.
      loans.pop_back();
    }
  });
  auto clear = scope_guard([&] { counts->observeChecks({}); });
  auto before = counts->sourceReads();
  auto rounds = counts->readCounts().rounds;
  std::array docs = {segdoc(0, 0)};
  std::array<RowIndex, 1> order{0};
  RetrievalBatch batch(*req);
  int writes = 0;
  auto selection = batch.numericSource(postings, field, order, docs);
  ASSERT_TRUE(selection.local);
  batch.loadNumericPoints(postings, field, order, docs, selection.local, [&](RowIndex row, int64_t decoded) {
    EXPECT_EQ(0u, row);
    EXPECT_EQ(INT64_MIN, decoded);
    EXPECT_GT(req->readPinnedBytes(), tableCharge);
    ++writes;
  });
  EXPECT_EQ(1, writes);
  EXPECT_EQ(1, tableProbes);
  EXPECT_EQ(0u, req->readPinnedBytes());
  batch.resolve();
  EXPECT_EQ(before, counts->sourceReads());
  EXPECT_EQ(rounds, counts->readCounts().rounds);
}

TEST_P(RetrievalBatchTest, DenseNumericSourceErrorWinsOverPinRefusal) {
  CollectionHelper helper;
  ASSERT_TRUE(indexDenseNumericFixture(helper));
  auto writer = helper.getIndexWriter();
  auto source = std::make_shared<SourceFailureDirectory>(sourceDirectory(writer));
  auto counts = cache();
  StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(directory, reopenSnapshot(*writer));
  auto& postings = index->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("sample_i");
  auto table = postings.core().part(field.numberColumn()->index(), PartKind::COLUMN_INDEX)
      .subrange(0, NumColumnFormat::descriptorBytes(field.numValues));
  auto values = postings.core().part(field.numberColumn()->blocks(), PartKind::COLUMN);
  constexpr int coldDoc = 6 * NumColumnFormat::BLOCK_SIZE;
  auto first = values.subrange(0, sizeof(int64_t));
  auto second = values.subrange(coldDoc * sizeof(int64_t), sizeof(int64_t));
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  uint64_t cap = 0;
  {
    auto measure = req->makeReadScope();
    measure.pin(table);
    cap = req->readPinnedBytes();
  }
  req->setReadPinLimit(cap);
  req->readScope.pin(table);
  {
    TestReadScope warm;
    currentReadScope()->pin(first);
    ASSERT_FALSE(currentReadScope()->tryPin(second));
  }
  source->refuse = true;
  ReadRound round(req->readScope);
  auto firstSlot = round.require(first);
  auto secondSlot = round.require(second);
  round.submit();
  round.wait();
  ASSERT_FALSE(round.ok(firstSlot));
  ASSERT_FALSE(round.ok(secondSlot));
  try {
    std::rethrow_exception(round.error(firstSlot));
  } catch (const ResourceExhaustedError& e) {
    EXPECT_EQ("request_pin_limit_exceeded", e.code);
  }
  EXPECT_THROW(std::rethrow_exception(round.error(secondSlot)), std::system_error);
  auto submitted = counts->readCounts().rounds;
  std::array docs = {segdoc(0, 0), segdoc(0, coldDoc)};
  std::array<RowIndex, 2> order{0, 1};
  RetrievalBatch batch(*req);
  batch.deferNumeric(postings, field, order, docs, batch.numericOutput([](RowIndex, int64_t) {
    ADD_FAILURE() << "the failed wave must not scatter";
  }));
  try {
    batch.resolve();
    ADD_FAILURE() << "expected the second slot's source error";
  } catch (const std::system_error& e) {
    EXPECT_EQ(std::errc::resource_unavailable_try_again, e.code());
  }
  EXPECT_EQ(cap, req->readPinnedBytes());
  RecordProperty("mixed_errors_rounds", (int)(counts->readCounts().rounds - submitted));
}

TEST_P(RetrievalBatchTest, DenseNumericPinLimits) {
  CollectionHelper helper;
  ASSERT_TRUE(indexDenseNumericFixture(helper));
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto oracle = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ((size_t)denseNumericSegments, oracle->segments().size());

  auto finiteRuns = [&] {
    auto counts = cache();
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto child = [&](int seg) -> PostingsReader& { return index->segments()[seg].postingsReader(); };
    auto table = [&](int seg) {
      const auto& field = *child(seg).fieldInfo("sample_i");
      return child(seg).core().part(field.numberColumn()->index(), PartKind::COLUMN_INDEX)
          .subrange(0, NumColumnFormat::descriptorBytes(field.numValues));
    };
    auto value = [&](int seg) {
      return child(seg).core().part(child(seg).fieldInfo("sample_i")->numberColumn()->blocks(), PartKind::COLUMN)
          .subrange(0, sizeof(int64_t));
    };
    auto charge = [&](auto... ranges) {
      auto req = localReq(helper.getSearchEngine());
      (req->readScope.pin(ranges), ...);
      return req->readPinnedBytes();
    };
    uint64_t firstTable = charge(table(0));
    uint64_t bothTables = charge(table(0), table(1));
    uint64_t oneRun = charge(table(0), value(0));
    uint64_t cap = std::max(oneRun, charge(table(1), value(1)));
    ASSERT_GT(charge(table(0), table(1), value(0)), cap);

    auto finite = [&](const char* label, int runCount, uint64_t limit, bool retain, bool refused) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->setReadPinLimit(limit);
      if (retain) req->readScope.pin(table(0));
      auto before = req->readPinnedBytes();
      auto submitted = counts->readCounts().rounds;
      std::array docs = {segdoc(0, 0), segdoc(1, 0)};
      std::array<RowIndex, 2> order{0, 1};
      std::vector<int64_t> actual;
      RetrievalBatch batch(*req);
      auto output = batch.numericOutput([&](uint32_t, int64_t value) { actual.push_back(value); });
      for (int seg = 0; seg < runCount; ++seg) {
        batch.deferNumeric(child(seg), *child(seg).fieldInfo("sample_i"),
                           std::span(order).subspan(seg, 1), docs, output);
      }
      if (refused) {
        try {
          batch.resolve();
          ADD_FAILURE() << "expected a storage pin-limit error";
        } catch (const ResourceExhaustedError& e) {
          EXPECT_EQ("request_pin_limit_exceeded", e.code);
          EXPECT_NE(std::string_view(e.what()).find("retained="), std::string_view::npos);
        }
        EXPECT_TRUE(actual.empty());
      } else {
        batch.resolve();
        EXPECT_EQ(std::vector<int64_t>(runCount, INT64_MIN), actual);
      }
      EXPECT_EQ(before, req->readPinnedBytes());
      EXPECT_LE(req->readPinnedPeak(), limit);
      auto attempts = counts->readCounts().rounds - submitted;
      RecordProperty(label, (int)attempts);
    };
    // If both tables fit, the combined value attempt and its first singleton
    // must also be refused before the two runs can resolve independently.
    finite("two_runs", 2, cap, false, false);
    finite("preheld_table", 1, oneRun, true, false);
    finite("irreducible_value", 1, firstTable, true, true);

    // The right scalar spans a chunk boundary because of its readable slack.
    auto right = child(1).core().part(child(1).fieldInfo("sample_i")->numberColumn()->blocks(), PartKind::COLUMN);
    auto start = right.whole().extent().offset();
    int32_t rightDoc = (int32_t)((CHUNK - start % CHUNK) / sizeof(int64_t) - 1);
    ASSERT_GE(rightDoc, 0);
    auto rightValue = right.subrange(rightDoc * sizeof(int64_t), sizeof(int64_t));
    auto stagedCap = charge(table(0), table(1), value(0));
    ASSERT_GE(stagedCap, bothTables);
    ASSERT_GE(stagedCap, charge(table(1), rightValue));
    ASSERT_LT(stagedCap, charge(table(0), table(1), rightValue));
    auto staged = [&] {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->setReadPinLimit(stagedCap);
      auto submitted = counts->readCounts().rounds;
      std::array docs = {segdoc(0, 0), segdoc(1, rightDoc)};
      std::array<RowIndex, 2> order{0, 1};
      std::array<int, 2> writes{};
      bool stagedWithBothTables = false;
      Signal::listen("retrievalNumericView", [&](void*, void* range, void*) -> void* {
        const auto& read = *static_cast<ReadRange*>(range);
        if (read.kind() == PartKind::COLUMN && &read.file() == &value(0).file() &&
            req->readPinnedBytes() == stagedCap) {
          EXPECT_EQ((std::array<int, 2>{}), writes);
          stagedWithBothTables = true;
        }
        return nullptr;
      });
      auto clear = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
      RetrievalBatch batch(*req);
      auto output = batch.numericOutput([&](uint32_t row, int64_t actual) {
        auto& direct = oracle->segments()[row].postingsReader();
        IntColReader reader(direct, *direct.fieldInfo("sample_i"));
        EXPECT_EQ(IntColReader::SparseValues(reader).valueAt(docs[row].docId()), actual);
        ++writes[row];
      });
      for (int seg = 0; seg < 2; ++seg) {
        batch.deferNumeric(child(seg), *child(seg).fieldInfo("sample_i"),
                           std::span(order).subspan(seg, 1), docs, output);
      }
      batch.resolve();
      EXPECT_EQ((std::array<int, 2>{1, 1}), writes);
      EXPECT_TRUE(stagedWithBothTables);
      RecordProperty("staged_left", (int)(counts->readCounts().rounds - submitted));
      EXPECT_EQ(0u, req->readPinnedBytes());
    };
    staged();

    // At 64 KiB a RAW block and its slack need at most two chunks.
    if (CHUNK <= 16384) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->setReadPinLimit(firstTable + 2 * CHUNK);
      req->readScope.pin(table(0));
      auto before = req->readPinnedBytes();
      auto submitted = counts->readCounts().rounds;
      auto& postings = child(0);
      constexpr int rows = NumColumnFormat::BLOCK_SIZE;
      std::vector<segdoc> docs;
      std::vector<RowIndex> order;
      for (int i = 0; i <= rows; ++i) {
        docs.emplace_back(0, std::max(0, i - 1)); // Repeat rank zero without leaving a byte gap.
        order.push_back((RowIndex)i);
      }
      uint64_t firstPayloadBytes = 0;
      counts->observeRounds([&](auto reads) {
        for (const auto& read : reads) {
          if (read.kind == PartKind::COLUMN && !firstPayloadBytes) firstPayloadBytes = read.extent.length();
        }
      });
      auto clear = scope_guard([&] { counts->observeRounds({}); });
      auto& direct = oracle->segments().front().postingsReader();
      IntColReader reader(direct, *direct.fieldInfo("sample_i"));
      IntColReader::SparseValues expected(reader);
      RetrievalBatch batch(*req);
      RowIndex written = 0;
      batch.deferNumeric(postings, *postings.fieldInfo("sample_i"), order, docs,
          batch.numericOutput([&](RowIndex row, int64_t value) {
            EXPECT_EQ(written++, row);
            EXPECT_EQ(expected.valueAt(docs[row].docId()), value);
          }));
      batch.resolve();
      EXPECT_EQ((RowIndex)docs.size(), written);
      EXPECT_EQ(rows * sizeof(int64_t), firstPayloadBytes);
      auto attempts = counts->readCounts().rounds - submitted;
      EXPECT_GT(attempts, 2u);
      RecordProperty("merged_window", (int)attempts);
      EXPECT_EQ(before, req->readPinnedBytes());
      EXPECT_LE(req->readPinnedPeak(), firstTable + 2 * CHUNK);
    }
  };
  finiteRuns();

  if (!GetParam()) return;
  auto oneByte = [&](bool headroom, bool hole) {
    auto counts = cache(headroom);
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto& postings = index->segments().front().postingsReader();
    const auto& field = *postings.fieldInfo("sample_i");
    const auto& number = *field.numberColumn();
    auto table = postings.core().part(number.index(), PartKind::COLUMN_INDEX)
        .subrange(0, NumColumnFormat::descriptorBytes(field.numValues));
    int32_t doc = denseNumericDocsPerSegment / 2 + 4;
    auto& direct = oracle->segments().front().postingsReader();
    IntColReader reader(direct, *direct.fieldInfo("sample_i"));
    auto info = reader.blockInfo(doc / NumColumnFormat::BLOCK_SIZE);
    ASSERT_EQ(NumBlockInfo::RAW_BITS, info.bits());
    auto value = postings.core().part(number.blocks(), PartKind::COLUMN).subrange(
        info.payloadOffset() + doc % NumColumnFormat::BLOCK_SIZE * sizeof(int64_t), sizeof(int64_t));
    auto expected = IntColReader::SparseValues(reader).valueAt(doc);
    {
      TestReadScope warm;
      currentReadScope()->pin(table);
      if (!hole) currentReadScope()->pin(value);
    }
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    req->setReadPinLimit(1);
    if (headroom) {
      EXPECT_EQ(!hole, req->readScope.tryPin(value).has_value());
      EXPECT_STREQ("headroom", req->readScope.protection());
    }
    auto fetches = counts->sourceReads();
    auto submitted = counts->readCounts().rounds;
    std::array docs = {segdoc(0, doc)};
    std::array<RowIndex, 1> order{0};
    std::vector<int64_t> output;
    RetrievalBatch batch(*req);
    batch.deferNumeric(postings, field, order, docs,
        batch.numericOutput([&](uint32_t, int64_t value) { output.push_back(value); }));
    if (headroom) {
      batch.resolve();
      EXPECT_EQ(std::vector<int64_t>{expected}, output);
      EXPECT_EQ(fetches + hole, counts->sourceReads());
      EXPECT_STREQ("headroom", req->readScope.protection());
    } else {
      try {
        batch.resolve();
        ADD_FAILURE() << "expected a storage pin-limit error";
      } catch (const ResourceExhaustedError& e) {
        EXPECT_EQ("request_pin_limit_exceeded", e.code);
      }
      EXPECT_TRUE(output.empty());
    }
    auto attempts = counts->readCounts().rounds - submitted;
    EXPECT_EQ(headroom ? 2u : 1u, attempts);
    RecordProperty(headroom ? (hole ? "headroom_hole" : "headroom_warm") : "recording_one_byte", (int)attempts);
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_EQ(0u, req->readPinnedPeak());
  };
  oneByte(true, false);
  oneByte(true, true);
  oneByte(false, false);
}

TEST_P(RetrievalBatchTest, DenseNumericPackedWindowsAndResidentDamage) {
  CollectionHelper helper;
  constexpr int count = NumColumnFormat::BLOCK_SIZE + 12;
  std::vector<Doc> docs;
  for (int i = 0; i < count; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "packed_i", (int64_t)(i % 4), "zero_i", (int64_t)7));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(1u, direct->segments().size());
  auto& oracle = direct->segments().front().postingsReader();
  const auto& packed = *oracle.fieldInfo("packed_i");
  const auto& zero = *oracle.fieldInfo("zero_i");
  auto info = IntColReader(oracle, packed).blockInfo(0);
  ASSERT_EQ(2, info.bits());
  ASSERT_EQ(0, IntColReader(oracle, zero).blockInfo(0).bits());

  {
    auto counts = cache();
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto index = std::make_shared<IndexReader>(directory, snapshot);
    auto& postings = index->segments().front().postingsReader();
    std::array hits = {segdoc(0, 16), segdoc(0, 1), segdoc(0, 1), segdoc(0, 2), segdoc(0, 4),
                       segdoc(0, 5), segdoc(0, 6), segdoc(0, 7), segdoc(0, 8), segdoc(0, 9)};
    std::array<RowIndex, hits.size()> order{1, 2, 3, 4, 5, 6, 7, 8, 9, 0};
    using Span = std::pair<uint64_t, uint64_t>;
    std::vector<Span> demanded;
    counts->observeRounds([&](auto reads) {
      for (auto& read : reads) {
        if (read.kind == PartKind::COLUMN) demanded.emplace_back(read.extent.offset(), read.extent.length());
      }
    });
    for (std::string_view name : {"packed_i", "zero_i"}) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      req->setReadPinLimit(16 * CHUNK);
      RetrievalBatch batch(*req);
      std::vector<int64_t> output(hits.size(), -1);
      auto submitted = counts->readCounts().rounds;
      batch.deferNumeric(postings, *postings.fieldInfo(name), order, hits,
          batch.numericOutput([&](uint32_t row, int64_t value) { output[row] = value; }));
      batch.resolve();
      if (name == "packed_i") {
        auto offset = packed.numberColumn()->blocks().location.offset() + info.payloadOffset();
        EXPECT_EQ((std::vector<Span>{{offset, 3}, {offset + 4, 1}}), demanded);
        for (size_t i = 0; i < hits.size(); ++i) EXPECT_EQ(hits[i].docId() % 4, output[i]);
        EXPECT_EQ(2u, counts->readCounts().rounds - submitted);
      } else {
        EXPECT_TRUE(demanded.empty());
        EXPECT_EQ(std::vector<int64_t>(hits.size(), 7), output);
        EXPECT_EQ(1u, counts->readCounts().rounds - submitted);
      }
      EXPECT_EQ(0u, req->readPinnedBytes());
      demanded.clear();
    }
  }

  if (!GetParam()) return; // The warm dense bulk projection uses native headroom.
  auto& core = oracle.core();
  auto descriptor = packed.numberColumn()->index().location;
  auto name = Postings::getIndexFileName(core.segmentName(), descriptor.filenum());
  auto damaged = std::make_shared<RAMDir>();
  for (const auto& file : snapshot.files) {
    if (file.name != name) {
      damaged->copyFile(*source, file.name);
      continue;
    }
    auto original = source->openFile(name, {.size = file.size});
    TestReadScope read;
    auto bytes = currentReadScope()->pin(ReadPart::wholeFile(*original, PartKind::CONTROL).whole());
    auto copy = damaged->createFile(name);
    OutputStream stream(copy.get());
    auto offset = descriptor.offset();
    info.setPayload(info.payloadOffset(), 63);
    stream.write(bytes.data(), offset);
    stream.write((const char*)&info, sizeof(info));
    stream.write(bytes.data() + offset + sizeof(info), bytes.size() - offset - sizeof(info));
    stream.close();
    damaged->finishFile(*copy);
  }
  auto counts = cache(true);
  StrictDirectory directory(damaged, counts, StrictWholeFiles::DENY);
  auto index = std::make_shared<IndexReader>(directory, snapshot);
  auto& postings = index->segments().front().postingsReader();
  const auto& field = *postings.fieldInfo("packed_i");
  {
    TestReadScope warm;
    postings.core().slice(field.numberColumn()->blocks(), PartKind::COLUMN);
    postings.core().slice(field.numberColumn()->index(), PartKind::COLUMN_INDEX);
  }
  auto req = localReq(helper.getSearchEngine());
  req->reader = index;
  RetrievalBatch batch(*req);
  std::array<RowIndex, 1> order{0};
  auto fetches = counts->sourceReads();
  try {
    batch.numericSource(postings, field, order, std::array{segdoc(0, 0)});
    ADD_FAILURE() << "expected a corrupt numeric descriptor";
  } catch (const SegmentCorruptError& e) {
    std::string_view message = e.what();
    EXPECT_NE(message.find("invalid numeric block width"), std::string_view::npos);
    EXPECT_NE(message.find("field 'packed_i'"), std::string_view::npos);
    EXPECT_NE(message.find(std::format("file '{}'", name)), std::string_view::npos);
    EXPECT_NE(message.find(std::format("Segment '{}'", core.segmentName())), std::string_view::npos);
  }
  int32_t good = NumColumnFormat::BLOCK_SIZE + 1;
  auto views = batch.numericSource(postings, field, order, std::array{segdoc(0, good)}).whole;
  ASSERT_TRUE(views);
  int64_t value = -1;
  IntColReader::projectDense((*views)[0], (*views)[1], count, std::array{good},
      [&](size_t, int32_t, int64_t decoded) { value = decoded; });
  EXPECT_EQ(good % 4, value);
  EXPECT_EQ(fetches, counts->sourceReads());
}

TEST_P(RetrievalBatchTest, DenseNumericPointOutput) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(5);
  for (int seg = 0; seg < 3; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 12; ++i) {
      auto id = std::format("{}-{}", seg, i);
      auto doc = flatdoc("id", id, "order_i", (int64_t)(i % 3));
      if (seg != 1) {
        doc.emplace_back("sample_i", i % 2 ? INT64_MIN + i : INT64_MAX - i);
        doc.emplace_back("sample_f", i < 2 ? std::bit_cast<float>((uint32_t)i << 31) : (float)i / 13);
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(3u, direct->segments().size());
  auto prefix = direct->segments().front().segmentCore().segmentName();
  for (bool headroom : {false, true}) {
    auto counts = cache(headroom);
    MixedDirectory directory(source, counts, std::string(prefix));
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    auto query = [&](const auto& index, api::DocFormat format) {
      auto req = localReq(helper.getSearchEngine());
      req->reader = index;
      auto& op = req->topDocs().allQuery().fields({"sample_i", "sample_f"}).limit(36).documentFormat(format);
      qb::sort(op, "order_i", qb::DESC);
      req->execute(-1);
      return req;
    };
    for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS}) {
      auto expected = query(direct, format);
      auto actual = query(cached, format);
      ASSERT_OK(expected);
      ASSERT_OK(actual);
      EXPECT_EQ(36, actual->docList()->row_count);
      EXPECT_EQ(rows(expected->getAllDocs()), rows(actual->getAllDocs()));
      if (format == api::DocFormat::COLUMNS) {
        auto values = [](const auto& req) { return std::get<api::ColFloat>(req->docList()->columns.at("sample_f").kind).v; };
        EXPECT_TRUE(std::ranges::equal(values(expected), values(actual), [](float a, float b) {
          return std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
        }));
      }
    }
  }
}

TEST_P(RetrievalBatchTest, NumericArrayProjection) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"ordered", "sorted"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::INT;
    field.column = true;
    field.multi = name == std::string_view("ordered") ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
  }
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(5);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "ordered", vec_i(9, 0, 9), "sorted", vec_i(9, 0, 9)),
                               flatdoc("id", "b"),
                               flatdoc("id", "c", "ordered", vec_i(4, 0, -2), "sorted", vec_i(4, 0, -2))},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "d", "ordered", vec_i(0), "sorted", vec_i(3))},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "e")}, UpdateMessage::COMMIT).success);
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(3u, direct->segments().size());
  auto& first = direct->segments()[0].postingsReader();
  ASSERT_TRUE(first.fieldInfo("ordered")->endValueRanks());
  ASSERT_TRUE(first.fieldInfo("ordered")->docsBitmap());
  auto& array = *first.fieldInfo("ordered");
  ASSERT_EQ(array.docsBitmap().location.filenum(), array.endValueRanks().location.filenum());
  ASSERT_EQ(array.docsBitmap().location.filenum(), array.numberColumn()->location.filenum());
  ASSERT_FALSE(direct->segments()[1].postingsReader().fieldInfo("ordered")->endValueRanks());
  auto query = [&](const auto& index, api::DocFormat format) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = index;
    auto& op = req->topDocs().allQuery().fields({"ordered", "sorted"}).limit(5).documentFormat(format);
    qb::sort(op, "id", qb::DESC);
    req->execute(-2);
    return req;
  };
  for (bool headroom : {false, true}) {
    auto counts = cache(headroom);
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS}) {
      auto expected = query(direct, format);
      auto actual = query(cached, format);
      ASSERT_OK(expected);
      ASSERT_OK(actual);
      EXPECT_EQ(rows(expected->getAllDocs()), rows(actual->getAllDocs()));
      auto before = counts->sourceReads();
      auto warm = query(cached, format);
      ASSERT_OK(warm);
      EXPECT_EQ(rows(expected->getAllDocs()), rows(warm->getAllDocs()));
      EXPECT_EQ(before, counts->sourceReads());
    }
  }
}

struct NumericArrayTestOutput {
  using Element = int64_t;
  std::pmr::memory_resource& memory;
  std::span<std::span<const int64_t>> actual;
  size_t& allocations;
  size_t& writes;
  std::stop_source* cancel = nullptr; // Used by the exact-decode cancellation case.

  Element* allocate(size_t n) const {
    ++allocations;
    std::span<const int64_t> unpublished;
    return api::build::allocArray(unpublished, n, memory);
  }
  void write(Element* data, size_t offset, std::span<const int64_t> values) const {
    writes += values.size();
    std::ranges::copy(values, data + offset);
    if (cancel) cancel->request_stop();
  }
  void publish(uint32_t row, const int64_t* data, size_t n) const {
    EXPECT_TRUE(actual[row].empty());
    actual[row] = std::span(data, n);
  }
  void writeDirect(size_t row, int64_t value, int64_t offset, int64_t count) const {
    if (offset == 0) publish(row, allocate((size_t)count), (size_t)count);
    write(const_cast<Element*>(actual[row].data()), (size_t)offset, std::span(&value, 1));
  }
};

TEST_P(RetrievalBatchTest, NumericArrayWholeChecks) {
  CollectionHelper helper;
  enum class Case { DENSE, SPARSE, GAP, TERMINAL, BITMAP, LEAF, END_ENCODING, VALUE_ENCODING };
  constexpr std::pair<Case, bool> cases[] = {
      {Case::DENSE, true}, {Case::SPARSE, true}, {Case::TERMINAL, true}, {Case::BITMAP, true}, {Case::LEAF, true},
      {Case::GAP, false}, {Case::TERMINAL, false}, {Case::BITMAP, false},
      {Case::END_ENCODING, false}, {Case::VALUE_ENCODING, false},
  };
  for (auto [test, headroom] : cases) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE((int)test);
    SCOPED_TRACE(headroom);
    bool sparse = test != Case::DENSE;
    int32_t docs = sparse ? 5 : 4;
    auto dir = std::make_shared<RAMDir>();
    PostingsWriter posting(*dir, 1, 1, docs);
    auto& field = posting.addField(SpaceOrdinal::ROOT, "whole_i");
    field.header.type = FieldType::INT;
    field.header.flags = FieldType::COLUMN_STORED | FieldType::MULTI_VALUED | FieldType::MULTI_ARRAY;
    auto output = posting.getOutputStream();
    constexpr int64_t data[] = {1, 90, 91, 30, 31, 30, -10, 70};
    constexpr int64_t total = std::size(data);
    output->writeBytes(std::string_view((const char*)data, sizeof(data)));
    NumBlockInfo values;
    values.setPayload(0, test == Case::VALUE_ENCODING ? 63 : NumBlockInfo::RAW_BITS);
    output->writeBytes(std::string_view((const char*)&values, sizeof(values)));
    auto indexBytes = NumColumnFormat::LeafMeta::minimumIndexBytes(total);
    output->writeBytes(std::string(indexBytes - sizeof(values) - sizeof(uint32_t), '\0'));
    output->writeInt(test == Case::LEAF ? (int32_t)total + 1 : 0);
    auto number = posting.finishStream(std::move(output));
    auto ends = posting.getOutputStream();
    int64_t endpoints[] = {1, test == Case::GAP ? 0 : 3, 6, test == Case::TERMINAL ? 7 : total};
    ends->writeBytes(std::string_view((const char*)endpoints, sizeof(endpoints)));
    NumBlockInfo mono;
    mono.setPayload(0, NumBlockInfo::RAW_BITS);
    if (test == Case::END_ENCODING) mono.gcd = 2;
    ends->writeBytes(std::string_view((const char*)&mono, sizeof(mono)));
    auto sidecar = posting.finishStream(std::move(ends));
    MemPool pool;
    auto presence = sparse ? PresenceWriter::write(pool, posting, SpaceOrdinal::ROOT, 4, [&](auto add) {
      for (int32_t doc : {0, 2, 3, 4}) add(doc);
    }) : WrittenPresence{4, {}};
    if (test == Case::BITMAP) {
      auto broken = posting.getOutputStream();
      broken->writeBytes(std::string(presence.bitmap.bytes, '\0'));
      presence.bitmap = posting.finishStream(std::move(broken));
    }
    field.setColumn(WrittenColumn{field_parts::NumberColumn{number.location, sizeof(data), indexBytes}, total,
        presence, sidecar, {}, field_parts::ScalarBounds{-10, 91}});
    writeUnversionedRuns(posting);
    std::vector<FileDescriptor> files;
    ASSERT_TRUE(posting.finish(nullptr, &files));
    auto segment = SegmentCore::source(1, 1, posting.catalogRange(), docs, files);

    auto counts = cache(headroom);
    StrictDirectory directory(dir, counts, StrictWholeFiles::DENY);
    auto core = SegmentCore::create(directory, 1, 1, segment);
    auto& reader = core->rootReader();
    auto& info = *reader.fieldInfo("whole_i");
    {
      TestReadScope warm;
      if (info.docsBitmap()) core->slice(info.docsBitmap(), PartKind::DOCS_BITMAP);
      core->slice(info.endValueRanks(), PartKind::COLUMN_INDEX);
      core->slice(info.numberColumn()->index(), PartKind::COLUMN_INDEX);
      core->slice(info.numberColumn()->blocks(), PartKind::COLUMN);
    }

    int32_t doc = sparse ? 2 : 1;
    std::array hits = {segdoc(0, doc), segdoc(0, doc), segdoc(0, docs - 1)};
    std::array<uint32_t, 3> order = {1, 0, 2};
    std::array<std::span<const int64_t>, 3> actual;
    std::pmr::monotonic_buffer_resource memory;
    size_t allocations = 0, writes = 0, views = 0;
    auto req = localReq(helper.getSearchEngine());
    auto before = counts->sourceReads();
    RetrievalBatch batch(*req);
    auto load = [&] {
      batch.loadNumericArrays(reader, info, order, hits, NumericArrayTestOutput{memory, actual, allocations, writes});
    };
    auto direct = SegmentCore::create(*dir, 1, 1, segment);
    auto& oracle = direct->rootReader();
    std::array<std::vector<int64_t>, 3> expected;
    auto projectDirect = [&] {
      TestReadScope reads;
      IntColReader::getValues(pool, oracle, *oracle.fieldInfo("whole_i"), std::array{doc, doc, docs - 1},
          [&](size_t i, int32_t, int64_t value, int64_t, int64_t) { expected[order[i]].push_back(value); });
    };
    if (test == Case::DENSE || test == Case::SPARSE) {
      projectDirect();
      Signal::listen("retrievalNumericView", [&](void*, void*, void*) -> void* { ++views; return nullptr; });
      auto clear = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
      load();
      for (size_t row = 0; row < order.size(); ++row) EXPECT_TRUE(std::ranges::equal(actual[row], expected[row]));
      EXPECT_EQ(order.size(), allocations);
      auto readViews = views;
      batch.resolve();
      EXPECT_EQ(readViews, views);
      EXPECT_EQ(order.size(), allocations);
    } else {
      const char* reason = test == Case::GAP ? "invalid monotonic endpoint gap"
          : test == Case::TERMINAL ? "last end-value rank"
          : test == Case::BITMAP ? (headroom ? "invalid docs bitmap" : "invalid sparse bitmap bucket count")
          : test == Case::LEAF ? "invalid numeric sketch size"
          : test == Case::END_ENCODING ? "invalid monotonic endpoint block encoding"
          : "invalid numeric block width";
      auto corrupt = [&](auto&& run) {
        try {
          run();
          ADD_FAILURE() << "expected " << reason;
        } catch (const SegmentCorruptError& e) {
          EXPECT_NE(std::string_view(e.what()).find(reason), std::string_view::npos) << e.what();
        }
      };
      if (headroom) corrupt(projectDirect);
      corrupt([&] { load(); batch.resolve(); });
      EXPECT_EQ(0u, writes);
      for (const auto& row : actual) EXPECT_TRUE(row.empty());
    }
    EXPECT_EQ(before, counts->sourceReads());
  }
}

TEST_P(RetrievalBatchTest, NumericArrayTilesAndPinLimits) {
  CollectionHelper helper;
  auto dir = std::make_shared<RAMDir>();
  PostingsWriter writer(*dir, 1, 1, 4);
  auto padding = writer.getOutputStream();
  padding->writeBytes(std::string(2 * CHUNK, 'x'));
  writer.finishStream(std::move(padding));
  auto& field = writer.addField(SpaceOrdinal::ROOT, "array_i");
  field.header.type = FieldType::INT;
  field.header.flags = FieldType::COLUMN_STORED | FieldType::MULTI_VALUED | FieldType::MULTI_ARRAY;
  writer.setOutputAccounting([](int64_t delta, bool staging) { return !staging || delta <= 0; });
  auto output = writer.getOutputStream();
  IntColWriter numbers(*output, field.header, false);
  auto prefix = (size_t)std::max<uint64_t>(CHUNK / sizeof(int64_t), NumColumnFormat::BLOCK_SIZE) - 128;
  auto longRow = (size_t)(5 * CHUNK / sizeof(int64_t) + 17'000);
  std::vector<int64_t> values(prefix + 1024 + longRow);
  SplitMix64 rng(82);
  for (auto& value : values) {
    value = (int64_t)rng();
    numbers.addInt64(value);
  }
  auto written = numbers.finish(writer, std::move(output));
  ASSERT_EQ(values.size() * sizeof(int64_t), written.column.blocksBytes);
  ASSERT_NE(prefix / NumColumnFormat::BLOCK_SIZE, (prefix + 1023) / NumColumnFormat::BLOCK_SIZE);
  auto start = written.column.location.offset() + prefix * sizeof(int64_t);
  ASSERT_NE(start / CHUNK, (start + 1023 * sizeof(int64_t)) / CHUNK);
  writer.setOutputAccounting({});
  MemPool pool;
  auto present = PresenceWriter::write(pool, writer, SpaceOrdinal::ROOT, 3, [&](auto add) {
    add(0);
    add(2);
    add(3);
  });
  writer.setOutputAccounting([](int64_t delta, bool staging) { return !staging || delta <= 0; });
  auto occupyNumbersFile = writer.getOutputStream();
  occupyNumbersFile->writeBytes("p");
  auto endpoints = writer.getOutputStream();
  MonoWriter ends(pool, *endpoints);
  for (auto count : {prefix, prefix + 1024, values.size()}) ends.addInt64((int64_t)count);
  auto sidecar = ends.finish(writer, std::move(endpoints));
  writer.finishStream(std::move(occupyNumbersFile));
  writer.setOutputAccounting({});
  field.setColumn(WrittenColumn{written.column, written.numValues, present, sidecar, {}, written.bounds});
  writeUnversionedRuns(writer);
  std::vector<FileDescriptor> files;
  ASSERT_TRUE(writer.finish(nullptr, &files));
  auto segment = SegmentCore::source(1, 1, writer.catalogRange(), 4, files);

  enum class Scenario { COLD, FINITE, CANCEL, EMPTY, SAME_OWNER_EMPTY, LATE_HOLE, WARM, WARM_CANCEL, PIN_OVERFLOW };
  constexpr std::pair<Scenario, bool> cases[] = {
      {Scenario::COLD, false}, {Scenario::FINITE, false}, {Scenario::CANCEL, false},
      {Scenario::EMPTY, false}, {Scenario::EMPTY, true}, {Scenario::SAME_OWNER_EMPTY, true},
      {Scenario::LATE_HOLE, false}, {Scenario::LATE_HOLE, true}, {Scenario::WARM, false}, {Scenario::WARM, true},
      {Scenario::WARM_CANCEL, false}, {Scenario::WARM_CANCEL, true}, {Scenario::PIN_OVERFLOW, false},
  };
  for (auto [scenario, headroom] : cases) {
    if (headroom && !GetParam()) continue;
    SCOPED_TRACE((int)scenario);
    SCOPED_TRACE(headroom);
    auto counts = cache(headroom);
    bool empty = scenario == Scenario::EMPTY || scenario == Scenario::SAME_OWNER_EMPTY;
    bool sameOwner = headroom && scenario != Scenario::EMPTY;
    auto numbers = sameOwner ? counts : cache();
    auto endpoints = sameOwner ? counts : cache(headroom);
    auto numberFile = Postings::getIndexFileName(Postings::segmentKey(1, 1), written.column.location.filenum());
    auto numberDirectory = std::make_shared<StrictDirectory>(dir, numbers, StrictWholeFiles::DENY);
    auto endpointFile = Postings::getIndexFileName(Postings::segmentKey(1, 1), sidecar.location.filenum());
    auto endpointDirectory = std::make_shared<MixedDirectory>(numberDirectory, endpoints, numberFile);
    MixedDirectory directory(endpointDirectory, counts, numberFile, endpointFile);
    auto core = SegmentCore::create(directory, 1, 1, segment);
    auto& postings = core->rootReader();
    const auto& info = *postings.fieldInfo("array_i");
    ASSERT_NE(info.docsBitmap().location.filenum(), info.numberColumn()->location.filenum());
    ASSERT_NE(info.docsBitmap().location.filenum(), info.endValueRanks().location.filenum());
    ASSERT_NE(info.endValueRanks().location.filenum(), info.numberColumn()->location.filenum());
    bool warmValues = scenario == Scenario::WARM || scenario == Scenario::WARM_CANCEL;
    if (warmValues || scenario == Scenario::LATE_HOLE || empty || scenario == Scenario::PIN_OVERFLOW) {
      TestReadScope warm;
      core->slice(info.docsBitmap(), PartKind::DOCS_BITMAP);
      if (!empty) core->slice(info.endValueRanks(), PartKind::COLUMN_INDEX);
      if (warmValues || scenario == Scenario::LATE_HOLE) {
        core->slice(info.numberColumn()->index(), PartKind::COLUMN_INDEX);
        auto payload = core->part(info.numberColumn()->blocks(), PartKind::COLUMN);
        if (warmValues) currentReadScope()->pin(payload.whole());
        // The selected row starts in a warm block and continues into a hole.
        else currentReadScope()->pin(payload.subrange(prefix * sizeof(int64_t), 128 * sizeof(int64_t)));
      }
    }
    if (scenario == Scenario::PIN_OVERFLOW) {
      // The first run validates its warm endpoints, then misses the value table.
      // Give the fresh run a cold endpoint engine and keep its numeric parts shared.
      auto coldCounts = cache();
      auto coldEndpoints = std::make_shared<MixedDirectory>(numberDirectory, coldCounts, numberFile);
      MixedDirectory coldDirectory(coldEndpoints, counts, numberFile, endpointFile);
      auto coldCore = SegmentCore::create(coldDirectory, 1, 1, segment);
      auto& cold = coldCore->rootReader();
      const auto& coldInfo = *cold.fieldInfo("array_i");
      auto req = localReq(helper.getSearchEngine());
      RetrievalBatch batch(*req);
      std::array docs = {segdoc(0, 2), segdoc(0, 2), segdoc(0, 2)};
      std::array<uint32_t, 3> rows = {0, 1, 2};
      size_t allocations = 0;
      struct Output {
        // Each 1,024-value destination fits. Three including the duplicate overflow the page.
        struct Element { char bytes[SIZE_MAX / (3 * 1024) + 1]; };
        size_t& allocations;
        Element* allocate(size_t) const {
          ++allocations;
          throw std::logic_error("array allocation before aggregate size check");
        }
        void write(Element*, size_t, std::span<const int64_t>) const {}
        void publish(uint32_t, const Element*, size_t) const {}
        void writeDirect(size_t, int64_t, int64_t, int64_t) const { allocate(1); }
      };
      auto& endsFile = core->part(info.endValueRanks(), PartKind::COLUMN_INDEX).whole().file();
      auto& coldEndsFile = coldCore->part(coldInfo.endValueRanks(), PartKind::COLUMN_INDEX).whole().file();
      ASSERT_NE(&endsFile, &coldEndsFile);
      coldCounts->discardUnpinned();
      size_t reads = 0;
      Signal::listen("retrievalNumericView", [&](void*, void* data, void*) -> void* {
        auto* file = &((const ReadRange*)data)->file();
        if (file == &endsFile || file == &coldEndsFile) ++reads;
        return nullptr;
      });
      auto clear = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
      batch.loadNumericArrays(postings, info, std::span(rows).first(2), docs, Output{allocations});
      EXPECT_GT(reads, 0u);
      auto before = reads;
      auto beforeSource = coldCounts->sourceReads();
      batch.loadNumericArrays(cold, coldInfo, std::span(rows).last(1), docs, Output{allocations});
      EXPECT_EQ(before, reads);
      EXPECT_THROW(batch.resolve(), std::bad_array_new_length);
      EXPECT_GT(coldCounts->sourceReads(), beforeSource);
      EXPECT_EQ(0u, allocations);
      continue;
    }
    auto req = localReq(helper.getSearchEngine());
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    if (scenario == Scenario::FINITE) req->setReadPinLimit(2 * CHUNK);
    std::array docs = {segdoc(0, 3), segdoc(0, 1), segdoc(0, 2), segdoc(0, 2)};
    std::array<uint32_t, 4> order = {1, 3, 2, 0};
    if (headroom && scenario == Scenario::WARM_CANCEL) docs[2] = docs[3] = docs[0];
    std::array<std::span<const int64_t>, 4> actual;
    std::pmr::monotonic_buffer_resource memory;
    size_t allocations = 0;
    size_t writes = 0;
    size_t demands = 0;
    size_t numericViews = 0;
    size_t bitmapViews = 0;
    bool checkedEndpointRelease = false;
    auto endpointRange = core->part(info.endValueRanks(), PartKind::COLUMN_INDEX).whole();
    ASSERT_NE(&endpointRange.file(), &core->part(info.numberColumn()->blocks(), PartKind::COLUMN).whole().file());
    auto observeRounds = [&](auto reads) {
      for (const auto& read : reads) {
        if (read.kind == PartKind::COLUMN || read.kind == PartKind::COLUMN_INDEX) ++demands;
        if (scenario == Scenario::LATE_HOLE && read.kind == PartKind::COLUMN) {
          EXPECT_LT(read.extent.length(), info.numberColumn()->blocksBytes);
        }
      }
    };
    counts->observeRounds(observeRounds);
    numbers->observeRounds(observeRounds);
    endpoints->observeRounds(observeRounds);
    Signal::listen("retrievalNumericView", [&](void*, void* data, void*) -> void* {
      const auto& range = *(const ReadRange*)data;
      if (range.kind() == PartKind::DOCS_BITMAP) ++bitmapViews;
      if (range.kind() == PartKind::COLUMN || range.kind() == PartKind::COLUMN_INDEX) ++numericViews;
      if (GetParam() && scenario == Scenario::COLD && !checkedEndpointRelease && range.kind() == PartKind::COLUMN) {
        checkedEndpointRelease = true;
        EXPECT_GT(endpoints->discardUnpinned(), 0u);
        EXPECT_FALSE(ReadScopeAccess(req->readScope).tryPin(endpointRange));
      }
      if (scenario == Scenario::CANCEL && range.kind() == PartKind::COLUMN) stopSource.request_stop();
      return nullptr;
    });
    auto clear = scope_guard([&] {
      counts->observeRounds({});
      numbers->observeRounds({});
      endpoints->observeRounds({});
      Signal::unlisten("retrievalNumericView");
    });
    RetrievalBatch batch(*req);
    auto rows = std::span(order);
    auto before = counts->sourceReads() + numbers->sourceReads() + endpoints->sourceReads();
    auto admissions = numbers->readCounts().ledgers;
    auto converted = longRow + 2 * 1024;
    auto load = [&] {
      batch.loadNumericArrays(postings, info, empty ? rows.first(1) : rows, docs,
                              NumericArrayTestOutput{memory, actual, allocations, writes,
                                  scenario == Scenario::WARM_CANCEL ? &stopSource : nullptr});
    };
    if (scenario == Scenario::CANCEL || scenario == Scenario::WARM_CANCEL) {
      if (scenario == Scenario::WARM_CANCEL) {
        EXPECT_THROW(load(), RequestInterrupted);
        EXPECT_GT(writes, 0u);
        EXPECT_LE(writes, NumColumnFormat::BULK_SIZE);
        if (headroom) { EXPECT_EQ(1u, allocations); }
      } else {
        EXPECT_THROW({ load(); batch.resolve(); }, RequestInterrupted);
      }
      if (!headroom) {
        for (const auto& result : actual) EXPECT_TRUE(result.empty());
      }
    } else {
      load();
      if (scenario == Scenario::WARM) {
        EXPECT_EQ(3u, allocations);
        EXPECT_EQ(converted, writes);
        EXPECT_FALSE(actual[0].empty());
      }
      if (scenario == Scenario::LATE_HOLE) {
        for (const auto& result : actual) EXPECT_TRUE(result.empty());
        if (headroom) {
          EXPECT_EQ(0u, writes);
        } else {
          EXPECT_GT(writes, 0u);
          EXPECT_LT(writes, 2 * 1024 + longRow);
          if (GetParam()) {
            auto part = core->part(info.numberColumn()->blocks(), PartKind::COLUMN);
            auto completed = part.subrange(prefix * sizeof(int64_t), 128 * sizeof(int64_t));
            EXPECT_GT(numbers->discardUnpinned(), 0u);
            EXPECT_FALSE(ReadScopeAccess(req->readScope).tryPin(completed));
          }
        }
      }
      batch.resolve();
      if (headroom && scenario == Scenario::LATE_HOLE) { EXPECT_EQ(1u, bitmapViews); }
      if (empty) {
        if (headroom) { EXPECT_EQ(0u, req->readPinnedPeak()); }
        if (!sameOwner) { EXPECT_EQ(admissions, numbers->readCounts().ledgers); }
        EXPECT_EQ(0u, demands);
        EXPECT_EQ(0u, numericViews);
        EXPECT_EQ(0u, allocations);
        EXPECT_EQ(before, counts->sourceReads() + numbers->sourceReads() + endpoints->sourceReads());
      } else {
        EXPECT_EQ(3u, allocations);
        EXPECT_EQ(converted, writes);
        EXPECT_TRUE(actual[1].empty());
        EXPECT_TRUE(std::ranges::equal(actual[0], std::span(values).last(longRow)));
        for (size_t row : {2u, 3u}) {
          EXPECT_TRUE(std::ranges::equal(actual[row], std::span(values).subspan(prefix, 1024)));
        }
        if (scenario == Scenario::WARM) {
          EXPECT_EQ(0u, demands);
          EXPECT_EQ(before, counts->sourceReads() + numbers->sourceReads() + endpoints->sourceReads());
        } else {
          EXPECT_GT(demands, 0u);
        }
      }
    }
    if (GetParam() && scenario == Scenario::COLD) { EXPECT_TRUE(checkedEndpointRelease); }
    EXPECT_EQ(0u, req->readPinnedBytes());
    if (scenario == Scenario::FINITE) { EXPECT_LE(req->readPinnedPeak(), 2 * CHUNK); }
  }
}

TEST_P(RetrievalBatchTest, NumericArrayWideRanksAndGroupedDescriptors) {
  CollectionHelper helper;
  auto dir = std::make_shared<RAMDir>();
  constexpr uint32_t docsWithField = 1025;
  constexpr uint64_t wide = 1ULL << 32;
  constexpr uint64_t tail = 16 * 1024 + docsWithField;
  constexpr uint64_t total = wide + tail;
  constexpr uint64_t blockSize = NumColumnFormat::BLOCK_SIZE;
  PostingsWriter writer(*dir, 1, 1, docsWithField);
  auto& field = writer.addField(SpaceOrdinal::ROOT, "array_i");
  field.header.type = FieldType::INT;
  field.header.flags = FieldType::COLUMN_STORED | FieldType::MULTI_VALUED | FieldType::MULTI_ARRAY;
  auto out = writer.getOutputStream();
  std::vector<int64_t> values(tail);
  std::iota(values.begin(), values.end(), (int64_t)700);
  out->writeBytes(std::string_view((const char*)values.data(), tail * sizeof(int64_t)));
  auto tableBytes = NumColumnFormat::descriptorBytes(total);
  out->writeBytes(std::string(tableBytes - NumColumnFormat::descriptorBytes(tail), '\0'));
  for (uint64_t base = 0; base < tail; base += blockSize) {
    NumBlockInfo info;
    info.setPayload(base * sizeof(int64_t), NumBlockInfo::RAW_BITS);
    out->writeBytes(std::string_view((const char*)&info, sizeof(info)));
  }
  // The catalog requires room for statistics. The checked projection reads descriptors only.
  auto indexBytes = NumColumnFormat::LeafMeta::minimumIndexBytes(total);
  const std::string zeroes(1 << 20, '\0');
  for (uint64_t left = indexBytes - tableBytes; left;) {
    auto bytes = std::min<uint64_t>(left, zeroes.size());
    out->writeBytes(std::string_view(zeroes).substr(0, bytes));
    left -= bytes;
  }
  auto column = writer.finishStream(std::move(out));
  MemPool pool;
  auto endOut = writer.getOutputStream();
  MonoWriter ends(pool, *endOut);
  ends.addInt64(wide);
  for (uint32_t i = 1; i < docsWithField; ++i) ends.addInt64(wide + 16 * 1024 + i + 1);
  auto sidecar = ends.finish(writer, std::move(endOut));
  field.setColumn(WrittenColumn{field_parts::NumberColumn{column.location, tail * sizeof(int64_t), indexBytes},
      (int64_t)total, WrittenPresence{(int32_t)docsWithField, {}}, sidecar, {},
      field_parts::ScalarBounds{0, values.back()}});
  writeUnversionedRuns(writer);
  std::vector<FileDescriptor> files;
  ASSERT_TRUE(writer.finish(nullptr, &files));
  auto segment = SegmentCore::source(1, 1, writer.catalogRange(), docsWithField, files);
  auto counts = cache();
  StrictDirectory directory(dir, counts, StrictWholeFiles::DENY);
  auto core = SegmentCore::create(directory, 1, 1, segment);
  auto& postings = core->rootReader();
  const auto& info = *postings.fieldInfo("array_i");
  auto req = localReq(helper.getSearchEngine());
  req->setReadPinLimit(3 * CHUNK);
  std::vector<segdoc> docs;
  std::vector<uint32_t> rows;
  for (uint32_t doc = 1; doc < docsWithField; doc += 2) {
    rows.push_back((uint32_t)docs.size());
    docs.emplace_back(0, doc);
  }
  std::vector<std::span<const int64_t>> actual(rows.size());
  std::pmr::monotonic_buffer_resource memory;
  size_t allocations = 0, writes = 0;
  auto table = core->part(info.numberColumn()->index(), PartKind::COLUMN_INDEX).whole().extent();
  size_t descriptorRounds = 0;
  size_t narrowDescriptors = 0;
  counts->observeRounds([&](auto reads) {
    bool narrow = false;
    for (const auto& read : reads) {
      if (read.kind == PartKind::COLUMN_INDEX && read.extent.offset() >= table.offset() &&
          read.extent.offset() < table.end() && read.extent.length() == sizeof(NumBlockInfo)) {
        ++narrowDescriptors;
        narrow = true;
      }
    }
    descriptorRounds += narrow;
  });
  auto clear = scope_guard([&] { counts->observeRounds({}); });
  RetrievalBatch batch(*req);
  batch.loadNumericArrays(postings, info, rows, docs, NumericArrayTestOutput{memory, actual, allocations, writes});
  batch.resolve();
  ASSERT_TRUE(std::ranges::equal(actual.front(), std::span(values).first(16 * 1024 + 2)));
  for (size_t row = 1; row < rows.size(); ++row) {
    ASSERT_EQ(1u, actual[row].size());
    EXPECT_EQ(values[16 * 1024 + 2 * row + 1], actual[row].front());
  }
  EXPECT_GE(narrowDescriptors, 5u);
  EXPECT_LT(descriptorRounds, 12u);
  EXPECT_LT(descriptorRounds, narrowDescriptors);
  EXPECT_EQ(0u, req->readPinnedBytes());
}

TEST_P(RetrievalBatchTest, SparseNumericProjection) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(4);
  constexpr std::array density = {1, 10, 100, 500, 990};
  constexpr std::array<std::string_view, 5> names = {"tiny_i", "thin_i", "sparse_i", "half_i", "near_i"};
  for (int seg = 0; seg < 2; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1000; ++i) {
      auto doc = flatdoc("id", std::format("{}-{:04}", seg, i), "order_i", (int64_t)((i * 113) % 1000));
      for (size_t f = 0; f < names.size(); ++f) {
        if (i % (1000 / density[f]) == 0 && (density[f] != 990 || i % 100 != 99)) {
          doc.emplace_back(std::string(names[f]), (int64_t)(i == 0 ? 0 : seg * 100 - i));
        }
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  for (bool headroom : {false, true}) {
    auto counts = cache(headroom);
    MixedDirectory directory(source, counts, std::string(direct->segments()[1].segmentCore().segmentName()));
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS}) {
      for (bool scatter : {false, true}) {
        auto query = [&](const auto& reader) {
          auto req = localReq(helper.getSearchEngine());
          req->reader = reader;
          auto& top = req->topDocs().allQuery().fields(
              {"id", "tiny_i", "thin_i", "sparse_i", "half_i", "near_i"}).limit(100).documentFormat(format);
          qb::sort(top, scatter ? "order_i" : "id", qb::ASC);
          req->execute(-1);
          return req;
        };
        auto expected = query(direct);
        auto actual = query(cached);
        ASSERT_OK(expected);
        ASSERT_OK(actual);
        EXPECT_EQ(rows(expected->getAllDocs()), rows(actual->getAllDocs()));
        auto before = counts->sourceReads();
        auto repeat = query(cached);
        ASSERT_OK(repeat);
        EXPECT_EQ(rows(expected->getAllDocs()), rows(repeat->getAllDocs()));
        EXPECT_EQ(before, counts->sourceReads());
      }
    }
  }
}

// Geo points and intervals use the int64 column paths: the same values as
// the whole reader, dense, sparse and as arrays, without reading whole columns.
TEST_P(RetrievalBatchTest, GeoPointAndIntervalProjection) {
  using FieldClass = api::FieldDef::FieldClass;
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& rank = schema.field("rank");
  rank.type = FieldClass::INT;
  rank.column = true;
  for (auto name : {"place", "places"}) {
    auto& field = schema.field(name);
    field.type = FieldClass::GEO_POINT;
    field.column = true;
    if (name == std::string_view("places")) field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.field("span").type = FieldClass::LONG_RANGE;
  schema.field("price").type = FieldClass::DOUBLE_RANGE;
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(5);
  constexpr int docsPerSegment = 700;
  auto point = [](int i) {
    return std::format("[{},{}]", (i * 37 % 3600) / 10.0 - 180, (i * 53 % 1800) / 10.0 - 90);
  };
  for (int seg = 0; seg < 2; ++seg) {
    CollectionHelper::UpdateBuilder builder;
    for (int i = 0; i < docsPerSegment; ++i) {
      // Segment 0 is dense, segment 1 sparse. Both have missing arrays.
      bool dense = seg == 0;
      auto json = std::format(R"({{"id":"{}-{:04}","rank":{})", seg, i, i * 113 % docsPerSegment);
      if (dense || i % 6 == 0) json += std::format(R"(,"place":{})", point(i + seg));
      int count = dense ? i % 4 : (i % 5 == 0 ? 2 : 0);
      if (count) {
        json += R"(,"places":[)";
        for (int p = 0; p < count; ++p) json += (p ? "," : "") + point(i * 3 + p);
        json += "]";
      }
      if (dense || i % 4 == 0) {
        json += i % 8 == 0 ? std::format(R"(,"span":{{"gte":{}}})", i - 350)
                           : std::format(R"(,"span":{{"gte":{},"lte":{}}})", i - 350, i * 7);
      }
      if (dense || i % 9 == 0) json += std::format(R"(,"price":{{"gte":{},"lte":{}}})", i / 4.0, i * 1.5 + 0.25);
      json += "}";
      builder.addRaw([json](api::Map& doc, std::pmr::memory_resource& mr) {
        ASSERT_TRUE(api::read_json(doc, api::build::arenaStr(mr, json), mr)) << json;
      });
    }
    builder.commit();
    ASSERT_TRUE(helper.submit(builder).success);
  }
  auto snapshot = reopenSnapshot(*writer);
  auto source = sourceDirectory(writer);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  ASSERT_EQ(2u, direct->segments().size());
  // A ranged read of a block without exceptions is the slots it wants, never
  // the column. A read of a block with exceptions (span's and price's open
  // and outlying bounds) runs from its first wanted slot through the
  // exceptions that end the block (NumericPointBlock): at most one block,
  // which is all there is of these one-block columns when the first slot is
  // wanted.
  std::set<std::pair<uint64_t, uint64_t>> wholeColumns;
  size_t patchedColumns = 0;
  for (auto& segment : direct->segments()) {
    for (auto name : {"place", "places", "span", "price"}) {
      auto& field = *segment.postingsReader().fieldInfo(name);
      IntColReader column(segment.postingsReader(), field);
      ASSERT_EQ(1, column.numBlocks());
      if (column.blockInfo(0).exceptions() != 0) {
        ++patchedColumns;
        continue;
      }
      auto blocks = field.numberColumn()->blocks();
      wholeColumns.emplace(blocks.location.offset(), blocks.bytes);
    }
  }
  EXPECT_EQ(3u, patchedColumns);
  auto& sparse = *direct->segments()[1].postingsReader().fieldInfo("place");
  ASSERT_TRUE(sparse.docsBitmap());
  ASSERT_FALSE(sparse.endValueRanks());
  ASSERT_TRUE(direct->segments()[0].postingsReader().fieldInfo("span")->endValueRanks());

  for (bool headroom : {false, true}) {
    auto counts = cache(headroom);
    StrictDirectory directory(source, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    for (auto format : {api::DocFormat::ROWS, api::DocFormat::COLUMNS}) {
      auto query = [&](const auto& reader) {
        auto req = localReq(helper.getSearchEngine());
        req->reader = reader;
        auto& top = req->topDocs().allQuery().fields({"id", "place", "places", "span", "price"})
            .limit(120).documentFormat(format);
        qb::sort(top, "rank", qb::ASC);
        req->execute(-1);
        std::string json;
        EXPECT_TRUE(req->ok()) << req->errorMsg();
        EXPECT_TRUE(api::write_json(*req->docList(), json));
        return json;
      };
      size_t whole = 0;
      counts->observeChecks([&](std::string_view, ReadExtent extent, PartKind kind) {
        if (kind == PartKind::COLUMN && wholeColumns.contains({extent.offset(), extent.length()})) ++whole;
      });
      auto expected = query(direct);
      EXPECT_EQ(expected, query(cached));
      counts->observeChecks({});
      // Headroom may pin a whole column through the ranged path's own views.
      if (!headroom) {
        EXPECT_EQ(0u, whole);
      }
      auto before = counts->sourceReads();
      EXPECT_EQ(expected, query(cached));
      EXPECT_EQ(before, counts->sourceReads());
    }
  }
}

TEST_P(RetrievalBatchTest, SparseNumericPresenceWavesAndPinLimits) {
  CollectionHelper helper;
  auto dir = std::make_shared<RAMDir>();
  constexpr int bucketSize = screaming::BitSet::BUCKET_SIZE;
  constexpr int container = screaming::BitSet::DENSE_CONTAINER_SIZE;
  constexpr int cardinality = 8192;
  int stride = (int)(2 * CHUNK / container) + 1;
  int buckets = 4 * stride + 2;
  int docs = buckets * bucketSize;
  PostingsWriter writer(*dir, 1, 1, docs);
  auto pad = [&] {
    auto out = writer.getOutputStream();
    out->writeBytes(std::string(2 * CHUNK, 'x'));
    writer.finishStream(std::move(out));
  };
  pad();
  // Cap staging for the value stream to force it through a real spill file.
  writer.setOutputAccounting([](int64_t delta, bool staging) { return !staging || delta <= 0; });
  auto& field = writer.addField(SpaceOrdinal::ROOT, "sparse_i");
  field.header.type = FieldType::INT;
  field.header.flags = FieldType::COLUMN_STORED;
  auto out = writer.getOutputStream();
  IntColWriter numbers(*out, field.header, false);
  auto number = [](int rank) { return (int64_t)SplitMix64((uint64_t)rank)(); };
  for (int i = 0; i < buckets * cardinality; ++i) numbers.addInt64(number(i));
  auto written = numbers.finish(writer, std::move(out));
  writer.setOutputAccounting({});
  MemPool pool;
  auto presence = PresenceWriter::write(pool, writer, SpaceOrdinal::ROOT, buckets * cardinality, [&](auto doc) {
    for (int bucket = 0; bucket < buckets; ++bucket) {
      for (int i = 0; i < cardinality; ++i) doc(bucket * bucketSize + i * 2);
    }
  });
  field.setColumn(WrittenColumn{written.column, written.numValues, presence, {}, {}, written.bounds});
  pad();
  writeUnversionedRuns(writer);
  std::vector<FileDescriptor> files;
  ASSERT_TRUE(writer.finish(nullptr, &files));
  auto source = SegmentCore::source(1, 1, writer.catalogRange(), docs, files);
  auto direct = SegmentCore::create(*dir, 1, 1, source);
  auto& directPostings = direct->rootReader();
  IntColReader oracle(directPostings, *directPostings.fieldInfo("sparse_i"));
  enum class Case { COLD, LATE_HOLE, PRESENCE_PREFIX, VALUE_PREFIX, EMPTY, CANCEL, RECLAIM, FINITE, REFUSED };
  for (auto scenario : {Case::COLD, Case::LATE_HOLE, Case::PRESENCE_PREFIX, Case::VALUE_PREFIX,
                        Case::EMPTY, Case::CANCEL, Case::RECLAIM, Case::FINITE, Case::REFUSED}) {
    SCOPED_TRACE((int)scenario);
    auto counts = cache(scenario == Case::LATE_HOLE && GetParam());
    StrictDirectory directory(dir, counts, StrictWholeFiles::DENY);
    auto core = SegmentCore::create(directory, 1, 1, source);
    auto& postings = core->rootReader();
    const auto& info = *postings.fieldInfo("sparse_i");
    auto bitmap = info.docsBitmap();
    ASSERT_NE(bitmap.location.filenum(), info.numberColumn()->index().location.filenum());
    auto bitmapPart = core->part(bitmap, PartKind::DOCS_BITMAP);
    if (scenario == Case::LATE_HOLE || scenario == Case::PRESENCE_PREFIX || scenario == Case::VALUE_PREFIX) {
      TestReadScope warm;
      auto length = buckets * sizeof(screaming::BitSet::BucketDescriptor) + sizeof(uint16_t);
      currentReadScope()->pin(bitmapPart.subrange(bitmap.bytes - length, length));
      if (scenario == Case::PRESENCE_PREFIX) {
        currentReadScope()->pin(bitmapPart.subrange(stride * container, container));
      } else {
        currentReadScope()->pin(core->part(info.numberColumn()->index(), PartKind::COLUMN_INDEX).whole());
      }
      if (scenario == Case::VALUE_PREFIX) {
        currentReadScope()->pin(bitmapPart.whole());
        int rank = stride * cardinality;
        auto block = oracle.blockInfo(rank / NumColumnFormat::BLOCK_SIZE);
        ASSERT_EQ(NumBlockInfo::RAW_BITS, block.bits());
        auto part = core->part(info.numberColumn()->blocks(), PartKind::COLUMN);
        currentReadScope()->pin(part.subrange(block.payloadOffset(), sizeof(int64_t)));
      }
    }
    auto req = localReq(helper.getSearchEngine());
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    if (scenario == Case::FINITE) req->setReadPinLimit(2 * CHUNK);
    if (scenario == Case::REFUSED) req->setReadPinLimit(1);
    int firstDoc = stride * bucketSize;
    std::array hits = {segdoc(0, firstDoc + (scenario == Case::EMPTY)), segdoc(0, firstDoc + 1),
                       segdoc(0, firstDoc), segdoc(0, 3 * stride * bucketSize), segdoc(0, 2 * stride * bucketSize)};
    std::array<RowIndex, 5> rows{2, 0, 1, 4, 3};
    std::span<const RowIndex> selected(rows);
    if (scenario == Case::EMPTY) selected = selected.subspan(1, 2);
    if (scenario == Case::LATE_HOLE) selected = selected.first(3);
    std::array<int, 5> writes{};
    unsigned waves = 0;
    uint64_t bitmapDemand = 0;
    unsigned numberDemand = 0;
    counts->observeRounds([&](auto reads) {
      ++waves;
      for (const auto& read : reads) {
        if (read.kind == PartKind::DOCS_BITMAP) bitmapDemand += read.extent.length();
        if (read.kind == PartKind::COLUMN || read.kind == PartKind::COLUMN_INDEX) ++numberDemand;
      }
    });
    Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
      if ((scenario == Case::RECLAIM && waves == 2) || (scenario == Case::LATE_HOLE && waves == 0)) {
        EXPECT_EQ(0u, req->readPinnedBytes());
      }
      if (scenario == Case::RECLAIM && waves == 2) {
        EXPECT_GT(counts->discardUnpinned(), 0u);
        EXPECT_FALSE(req->readScope.tryPin(bitmapPart.subrange(bitmap.bytes - 2, 2)));
      }
      return nullptr;
    });
    Signal::listen("retrievalNumericView", [&](void*, void* arg, void*) -> void* {
      auto kind = static_cast<ReadRange*>(arg)->kind();
      if (scenario == Case::EMPTY) {
        EXPECT_EQ(PartKind::DOCS_BITMAP, kind);
      }
      if (scenario == Case::CANCEL && kind == PartKind::DOCS_BITMAP) {
        stopSource.request_stop();
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] {
      Signal::unlisten("retrievalReadWave");
      Signal::unlisten("retrievalNumericView");
    });
    RetrievalBatch batch(*req);
    batch.loadSparseNumericPoints(postings, info, selected, hits, [&](uint32_t row, int64_t value) {
      EXPECT_EQ(number((hits[row].docId() / bucketSize) * cardinality), value);
      ++writes[row];
    });
    if (scenario == Case::PRESENCE_PREFIX || scenario == Case::VALUE_PREFIX) {
      auto expected = scenario == Case::VALUE_PREFIX ? std::array<int, 5>{1, 0, 1, 0, 0} : std::array<int, 5>{};
      EXPECT_EQ(expected, writes);
      EXPECT_EQ(0u, waves);
      EXPECT_EQ(0u, req->readPinnedBytes());
    }
    if (scenario == Case::CANCEL) {
      EXPECT_THROW(batch.resolve(), RequestInterrupted);
      EXPECT_EQ(0u, numberDemand);
    } else if (scenario == Case::REFUSED) {
      try {
        batch.resolve();
        ADD_FAILURE() << "expected a pin-limit refusal";
      } catch (const ResourceExhaustedError& error) {
        EXPECT_EQ("request_pin_limit_exceeded", error.code);
      }
      EXPECT_EQ(0u, numberDemand);
      EXPECT_EQ((std::array<int, 5>{}), writes);
    } else {
      batch.resolve();
      if (scenario == Case::EMPTY) {
        EXPECT_EQ(0u, numberDemand);
        EXPECT_EQ(2u, waves);
      } else if (scenario == Case::LATE_HOLE) {
        EXPECT_EQ((std::array<int, 5>{1, 0, 1, 0, 0}), writes);
        EXPECT_GT(bitmapDemand, 0u);
        EXPECT_LE(bitmapDemand, sizeof(uint16_t) + sizeof(uint64_t));
      } else {
        EXPECT_EQ((std::array<int, 5>{1, 0, 1, 1, 1}), writes);
        if (scenario == Case::COLD) {
          EXPECT_EQ(4u, waves);
        }
        if (scenario == Case::VALUE_PREFIX) {
          EXPECT_EQ(0u, bitmapDemand);
          EXPECT_EQ(1u, waves);
        }
        if (scenario == Case::PRESENCE_PREFIX) {
          EXPECT_GT(bitmapDemand, 0u);
          EXPECT_LT(bitmapDemand, (uint64_t)container);
        }
        if (scenario == Case::FINITE) {
          EXPECT_GT(waves, 4u);
        }
      }
    }
    EXPECT_EQ(0u, req->readPinnedBytes());
  }

  // The reference engine has no headroom owner.
  if (!GetParam()) return;
  enum class Warm { EMPTY, CANCEL_EMPTY, CANCEL_PRESENT, CANCEL_VALUES, NUMBER_HOLE, RECLAIM, THROW, REFUSE_LOAN };
  constexpr std::pair<Warm, bool> warmCases[] = {
      {Warm::EMPTY, false}, {Warm::CANCEL_EMPTY, false}, {Warm::CANCEL_PRESENT, false},
      {Warm::CANCEL_VALUES, false}, {Warm::RECLAIM, false}, {Warm::THROW, false}, {Warm::REFUSE_LOAN, false},
      {Warm::EMPTY, true}, {Warm::CANCEL_EMPTY, true}, {Warm::CANCEL_PRESENT, true}, {Warm::CANCEL_VALUES, true},
      {Warm::NUMBER_HOLE, true},
  };
  for (auto [scenario, headroom] : warmCases) {
    SCOPED_TRACE((int)scenario);
    SCOPED_TRACE(headroom);
    bool missing = scenario == Warm::EMPTY || scenario == Warm::CANCEL_EMPTY;
    constexpr uint64_t budget = 8ULL << 20;
    auto memory = std::make_shared<StorageMemory>(budget);
    auto bitmapCounts = cache(headroom, CHUNK, std::make_shared<StorageAllocationAccount>(memory));
    auto numberCounts = cache(headroom && !missing);
    auto numberFile = Postings::getIndexFileName(Postings::segmentKey(1, 1), written.column.index().location.filenum());
    auto numberDirectory = std::make_shared<StrictDirectory>(dir, numberCounts, StrictWholeFiles::DENY);
    MixedDirectory directory(numberDirectory, bitmapCounts, numberFile);
    auto core = SegmentCore::create(directory, 1, 1, source);
    auto& postings = core->rootReader();
    const auto& info = *postings.fieldInfo("sparse_i");
    auto bitmap = core->part(info.docsBitmap(), PartKind::DOCS_BITMAP).whole();
    auto payload = core->part(info.numberColumn()->blocks(), PartKind::COLUMN).whole();
    auto index = core->part(info.numberColumn()->index(), PartKind::COLUMN_INDEX).whole();
    ASSERT_NE(&bitmap.file(), &index.file());
    std::shared_ptr<cache::FileState> images[2];
    bitmapCounts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::DOCS_BITMAP) images[0] = read.file;
    });
    numberCounts->observeRounds([&](auto reads) {
      for (const auto& read : reads) if (read.kind == PartKind::COLUMN) images[1] = read.file;
    });
    {
      TestReadScope warm;
      currentReadScope()->pin(bitmap);
      if (scenario == Warm::CANCEL_PRESENT || scenario == Warm::CANCEL_VALUES ||
          scenario == Warm::RECLAIM || scenario == Warm::THROW || scenario == Warm::REFUSE_LOAN) {
        currentReadScope()->pin(payload);
        currentReadScope()->pin(index);
      }
    }
    auto loans = [&](int file) {
      if (!images[file]) return 0;
      auto& nodes = *cache::pinFile(*images[file])->nodes;
      int live = 0;
      for (uint32_t i = 0, end = nodes.count.load(); i < end; ++i) {
        auto* node = nodes.at(i);
        live += node->lock.load() == &node->itemLock;
      }
      return live;
    };

    auto req = localReq(helper.getSearchEngine());
    std::stop_source stopSource;
    req->control.setStopToken(stopSource.get_token());
    std::optional<StorageCharge> charge;
    std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> borrowed;
    bool ordinaryProbe = false;
    if (scenario == Warm::REFUSE_LOAN) {
      ReadScopeAccess access(req->readScope);
      access.owner(bitmap.file());
      auto first = std::make_unique<ReadScopeAccess::ItemRead>(access, bitmap.file(), 1);
      ASSERT_TRUE(*first);
      borrowed.push_back(std::move(first));
      charge.emplace(memory, budget - memory->bytes() - (sizeof(cache::Node) - 1));
      for (;;) {
        auto loan = std::make_unique<ReadScopeAccess::ItemRead>(access, bitmap.file(), 1);
        if (!*loan) break;
        borrowed.push_back(std::move(loan));
      }
      bitmapCounts->observeChecks([&](std::string_view, ReadExtent, PartKind kind) {
        if (!ordinaryProbe && kind == PartKind::DOCS_BITMAP) {
          // The local checkout has failed. Return a pooled node before the ordinary pin.
          borrowed.pop_back();
          ordinaryProbe = true;
        }
      });
    }
    auto uncheck = scope_guard([&] { bitmapCounts->observeChecks({}); });
    bool cancelAtBitmap = scenario == Warm::CANCEL_EMPTY || scenario == Warm::CANCEL_PRESENT;
    std::array hits = {segdoc(0, stride * bucketSize + missing)};
    std::array<RowIndex, 1> selected = {0};
    unsigned bitmapViews = 0, numberViews = 0, writes = 0;
    Signal::listen("retrievalNumericView", [&](void*, void* arg, void*) -> void* {
      auto kind = static_cast<ReadRange*>(arg)->kind();
      if (kind == PartKind::DOCS_BITMAP) {
        ++bitmapViews;
        if (scenario == Warm::RECLAIM && bitmapViews == 2) {
          EXPECT_EQ(1, loans(0));
          EXPECT_GT(bitmapCounts->discardUnpinned(), 0u);
        }
      } else {
        ++numberViews;
      }
      if ((cancelAtBitmap && kind == PartKind::DOCS_BITMAP) ||
          (scenario == Warm::CANCEL_VALUES && kind == PartKind::COLUMN_INDEX)) {
        stopSource.request_stop();
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
    auto before = numberCounts->readCounts().ledgers;
    auto load = [&](RetrievalBatch& batch) {
      batch.loadSparseNumericPoints(postings, info, selected, hits, [&](uint32_t row, int64_t value) {
        EXPECT_EQ(0u, row);
        EXPECT_EQ(number(stride * cardinality), value);
        ++writes;
        if (scenario == Warm::RECLAIM || scenario == Warm::THROW) {
          EXPECT_EQ(0, loans(0));
          EXPECT_EQ(1, loans(1));
          EXPECT_GT(numberCounts->discardUnpinned(), 0u);
        }
        if (scenario == Warm::THROW) throw std::logic_error("sparse writer");
      });
    };
    auto sourceReads = bitmapCounts->sourceReads() + numberCounts->sourceReads();
    RetrievalBatch batch(*req);
    if (cancelAtBitmap || scenario == Warm::CANCEL_VALUES) {
      try {
        load(batch);
        ADD_FAILURE() << "expected synchronous cancellation";
      } catch (const RequestInterrupted& error) {
        EXPECT_EQ(RequestControl::StopReason::EXTERNAL_STOP, error.reason);
      }
    } else if (scenario == Warm::THROW) {
      EXPECT_THROW(load(batch), std::logic_error);
    } else {
      load(batch);
      batch.resolve();
    }
    EXPECT_EQ(headroom ? 1u : 2u, bitmapViews);
    bool wrote = scenario == Warm::NUMBER_HOLE || scenario == Warm::RECLAIM || scenario == Warm::THROW ||
        scenario == Warm::REFUSE_LOAN;
    EXPECT_EQ(wrote ? 1u : 0u, writes);
    if (scenario == Warm::REFUSE_LOAN) {
      EXPECT_TRUE(ordinaryProbe);
      EXPECT_EQ(sourceReads, bitmapCounts->sourceReads() + numberCounts->sourceReads());
      borrowed.clear();
    }
    EXPECT_EQ(0, loans(0));
    EXPECT_EQ(0, loans(1));
    if (missing || cancelAtBitmap) {
      EXPECT_EQ(0u, numberViews);
      EXPECT_EQ(before, numberCounts->readCounts().ledgers);
    } else {
      EXPECT_GT(numberViews, 0u);
    }
    EXPECT_EQ(0u, req->readPinnedBytes());
  }
}

TEST_P(RetrievalBatchTest, SparseNumericCopiesOversizedIdArray) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  auto dir = std::make_shared<RAMDir>();
  constexpr int count = screaming::BitSet::BUCKET_SPARSE_MAX;
  constexpr int docs = screaming::BitSet::BUCKET_SIZE;
  PostingsWriter writer(*dir, 1, 1, docs);
  auto& field = writer.addField(SpaceOrdinal::ROOT, "sparse_i");
  field.header.type = FieldType::INT;
  field.header.flags = FieldType::COLUMN_STORED;
  auto out = writer.getOutputStream();
  IntColWriter numbers(*out, field.header, false);
  for (int i = 0; i < count; ++i) numbers.addInt64(i * 3);
  auto written = numbers.finish(writer, std::move(out));
  auto pad = writer.getOutputStream();
  pad->writeBytes(std::string(CHUNK / 2, 'x'));
  writer.finishStream(std::move(pad));
  MemPool pool;
  auto presence = PresenceWriter::write(pool, writer, SpaceOrdinal::ROOT, count, [&](auto add) {
    for (int i = 0; i < count; ++i) add(i * 2);
  });
  field.setColumn(WrittenColumn{written.column, written.numValues, presence, {}, {}, written.bounds});
  writeUnversionedRuns(writer);
  std::vector<FileDescriptor> files;
  ASSERT_TRUE(writer.finish(nullptr, &files));
  auto counts = cache();
  StrictDirectory directory(dir, counts, StrictWholeFiles::DENY);
  auto core = SegmentCore::create(directory, 1, 1, SegmentCore::source(1, 1, writer.catalogRange(), docs, files));
  auto& postings = core->rootReader();
  const auto& info = *postings.fieldInfo("sparse_i");
  auto ids = core->part(info.docsBitmap(), PartKind::DOCS_BITMAP).subrange(0, count * sizeof(uint16_t));
  ASSERT_EQ(2 * CHUNK, ids.extent().length());
  auto start = ids.extent().offset();
  auto last = start + ids.extent().protectedLength() - 1;
  ASSERT_EQ(start / CHUNK + 2, last / CHUNK);

  auto req = localReq(helper.getSearchEngine());
  req->setReadPinLimit(2 * CHUNK);
  std::array hits = {segdoc(0, 8190), segdoc(0, 1), segdoc(0, 0), segdoc(0, 4096), segdoc(0, 4096)};
  std::array<RowIndex, 5> selected = {2, 1, 3, 4, 0};
  std::array<int64_t, 5> values;
  values.fill(-1);
  unsigned fragments = 0;
  Signal::listen("retrievalNumericView", [&](void*, void* arg, void*) -> void* {
    auto& range = *static_cast<ReadRange*>(arg);
    if (range.kind() == PartKind::DOCS_BITMAP && range.extent().length() == CHUNK) {
      EXPECT_EQ(start + fragments * CHUNK, range.extent().offset());
      ++fragments;
    }
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("retrievalNumericView"); });
  RetrievalBatch batch(*req);
  batch.loadSparseNumericPoints(postings, info, selected, hits, [&](uint32_t row, int64_t value) {
    EXPECT_EQ(-1, values[row]);
    values[row] = value;
  });
  batch.resolve();
  EXPECT_EQ((std::array<int64_t, 5>{4095 * 3, -1, 0, 2048 * 3, 2048 * 3}), values);
  EXPECT_EQ(2u, fragments);
  EXPECT_EQ(2 * CHUNK, req->readPinnedPeak());
  EXPECT_EQ(0u, req->readPinnedBytes());
}

INSTANTIATE_TEST_SUITE_P(Engines, RetrievalBatchTest, ::testing::Bool(),
    [](const auto& info) { return info.param ? "Production" : "Reference"; });

} // namespace
} // namespace luxir::test
