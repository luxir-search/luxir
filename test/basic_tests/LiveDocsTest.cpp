// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include <gtest/gtest.h>

#include <future>
#include <latch>
#include <set>
#include <span>
#include <string>
#include <vector>

#include "luxir/index/IndexWriter.h"
#include "luxir/index/LiveDocsWriter.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/LiveDocsMemory.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/util/Signal.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/ReadSources.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {

class LiveDocsTest : public LuxirTest {};

namespace {

using screaming::FixedBitSet;
using screaming::RAMFixedBitSet;

// Indexes ids [from, to) as one committed segment.
void indexRange(CollectionHelper& ch, int from, int to) {
  std::vector<Doc> docs;
  for (int i = from; i < to; i++) docs.push_back(flatdoc("id", std::to_string(i)));
  ASSERT_TRUE(ch.indexAll(std::span<const Doc>(docs), UpdateMessage::COMMIT).success);
}

void deleteIds(CollectionHelper& ch, std::set<int>& live, std::initializer_list<int> ids) {
  std::vector<std::string> names;
  for (int id : ids) {
    names.push_back(std::to_string(id));
    live.erase(id);
  }
  ASSERT_TRUE(ch.deleteByIds(std::span<const std::string>(names), UpdateMessage::COMMIT).success);
}

// The committed live docs file of each segment, in manifest order; 0 for a segment without deletes.
std::vector<uint64_t> liveFileBytes(Directory& dir) {
  auto info = readDurableIndexInfo(dir);
  std::vector<uint64_t> sizes;
  for (const auto& seg : info->segments) {
    uint64_t size = 0;
    if (seg.live_gen > 0) {
      auto name = Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
      for (const auto& file : seg.files) if (file.name == name) size = file.size;
      EXPECT_EQ(size, dir.openFile(name)->size());
    }
    sizes.push_back(size);
  }
  return sizes;
}

// The "main" collection matches exactly the ids in live.
void expectLive(CollectionHelper& ch, const std::set<int>& live) {
  EXPECT_EQ((int64_t)live.size(), ch.getIndexWriter()->snapshots.readers.getReader()->liveDocs());
  std::vector<std::string> ids;
  for (int id : live) ids.push_back(std::to_string(id));
  std::ranges::sort(ids);
  EXPECT_EQ(ids, allIds(ch));
}

std::set<int> range(int from, int to) {
  std::set<int> ids;
  for (int i = from; i < to; i++) ids.insert(i);
  return ids;
}

uint64_t writeRaw(Directory& dir, uint64_t kind, int32_t maxDoc, int32_t numLive, std::span<const uint32_t> ids) {
  auto file = dir.createFile(Postings::getLiveDocsFileName(Postings::segmentKey(1, 1), 1, 1));
  OutputStream out(file.get());
  out.writeBytes(Postings::LUXIR_HEADER);
  out.writeLong((int64_t)kind);
  out.writeInt(maxDoc);
  out.writeInt(numLive);
  out.write(ids.data(), ids.size_bytes());
  out.close();
  dir.finishFile(*file);
  return file->size();
}

std::string rawBytes(Directory& dir) {
  auto file = dir.openFile(Postings::getLiveDocsFileName(Postings::segmentKey(1, 1), 1, 1));
  OperationReadScope holdReads;
  auto hold = holdReads.scope.pin(ReadPart(*file, 0, file->size(), PartKind::LIVE_DOCS).whole());
  return std::string(hold.data(), hold.size());
}

class LiveReadDirectory final : public DelegatingDirectory {
  class DirectLiveImage final : public InputFile {
    std::shared_ptr<InputFile> file;
    std::vector<uint64_t>& advisedBytes;

    void adviseDirect(ReadExtent extent) override {
      advisedBytes.push_back(extent.length());
      ReadAdvice::direct(ReadPart(*file, extent.offset(), extent.length(), PartKind::LIVE_DOCS).whole());
    }

  public:
    DirectLiveImage(std::shared_ptr<InputFile> file, std::vector<uint64_t>& advisedBytes)
        : file(std::move(file)), advisedBytes(advisedBytes) { copyImage(*this->file); }
  };

public:
  enum class Images { CACHED, DIRECT, CACHED_BASE, CACHED_LIVE };
  struct LiveSource {
    std::shared_ptr<CountingReadSource> counted;
    std::shared_ptr<GatedReadSource> gate;
  };

  const Images images;
  const bool gated;
  StrictStorageCounters counts = StrictStorageCounters(minCacheChunk());
  std::map<std::string, LiveSource, std::less<>> liveSources;
  std::vector<uint64_t> advisedBytes;

  explicit LiveReadDirectory(std::shared_ptr<Directory> dir, Images images = Images::CACHED, bool gated = false)
      : DelegatingDirectory(std::move(dir)), images(images), gated(gated) {
    counts.observeAdvice([this](auto reads) {
      for (const auto& read : reads) {
        if (read.kind == PartKind::LIVE_DOCS) advisedBytes.push_back(read.extent.length());
      }
    });
  }

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
    bool live = name.find("__L") != std::string_view::npos;
    if (images == Images::DIRECT || (live ? images == Images::CACHED_BASE : images == Images::CACHED_LIVE)) {
      auto file = delegate->openFile(name, options);
      return file && live ? std::make_shared<DirectLiveImage>(std::move(file), advisedBytes) : file;
    }
    auto source = delegate->openSource(name, options);
    if (!source || !live) return source ? counts.image(std::move(source)) : nullptr;
    auto counted = std::make_shared<CountingReadSource>(std::move(source));
    auto gate = gated ? std::make_shared<GatedReadSource>(counted) : nullptr;
    liveSources.insert_or_assign(std::string(name), LiveSource{counted, gate});
    return counts.image(gate ? std::shared_ptr<ReadSource>(gate) : counted);
  }

  uint64_t liveCalls() const {
    uint64_t calls = 0;
    for (const auto& [name, source] : liveSources) calls += source.counted->snapshot().calls;
    return calls;
  }

  template<class T> void drain(std::future<T>& result) {
    using namespace std::chrono_literals;
    while (result.valid() && result.wait_for(0ms) != std::future_status::ready) {
      for (auto& [name, source] : liveSources) {
        for (auto ticket : source.gate->pending()) source.gate->complete(ticket);
      }
      std::this_thread::sleep_for(1ms);
    }
  }
};

std::shared_ptr<Directory> shareDirectory(CollectionHelper& collection) {
  auto writer = collection.getIndexWriter();
  return std::shared_ptr<Directory>(writer, &writer->dir);
}

void indexWithDeletes(CollectionHelper& collection, int segments) {
  collection.getIndexWriter()->setMergeFactor(segments + 1);
  std::vector<std::string> deletes;
  for (int i = 0; i < segments; ++i) {
    auto id = std::to_string(i);
    ASSERT_TRUE(collection.indexAll({flatdoc("id", id + "a", "body_w", "alpha"),
                                    flatdoc("id", id + "b", "body_w", "alpha"),
                                    flatdoc("id", id + "c", "body_w", "alpha")},
                                   UpdateMessage::COMMIT).success);
    deletes.push_back(id + "a");
  }
  ASSERT_TRUE(collection.deleteByIds(deletes, UpdateMessage::COMMIT).success);
}

LocalReqHandle runLiveRequest(CollectionHelper& collection, std::shared_ptr<IndexReader> reader,
                              bool term = true, int limit = 30) {
  auto req = localReq(collection.getSearchEngine());
  req->reader = std::move(reader);
  auto& top = req->topDocs().fields({"id"}).limit(limit).countLimit();
  if (term) top.matchQuery("body_w", "alpha");
  else top.allQuery();
  req->execute(-2);
  return req;
}

std::vector<std::string_view> requestIds(const LocalReq& req) {
  auto ids = std::get<api::ColStr>(req.docList()->columns.at("id").kind).v;
  return std::vector<std::string_view>(ids.begin(), ids.end());
}

// Valid field-free segments let the live-file sizes vary independently of indexing cost.
void writeBudgetSegments(Directory& dir, CommitSnapshot& snapshot, std::span<const uint64_t> liveSizes) {
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(snapshot.bytes, arena);
  std::vector<std::vector<FileDescriptor>> files(liveSizes.size());
  std::vector<std::vector<api::FileDescriptor>> inventory(liveSizes.size());
  std::vector<api::SegmentInfo> segments(liveSizes.size());
  for (size_t i = 0; i < liveSizes.size(); ++i) {
    bool sparse = liveSizes[i] == LiveDocsWriter::HEADER_BYTES + sizeof(uint32_t);
    int32_t maxDoc = sparse ? 128 : (int32_t)((liveSizes[i] - LiveDocsWriter::HEADER_BYTES) * 8);
    PostingsWriter writer(dir, i, 1, maxDoc);
    writeUnversionedRuns(writer);
    ASSERT_TRUE(writer.finish(nullptr, &files[i]));
    RAMFixedBitSet bits(maxDoc, sparse);
    if (sparse) bits.clear(0);
    else bits.set(0);
    int32_t numLive = sparse ? maxDoc - 1 : 1;
    ASSERT_EQ(liveSizes[i], LiveDocsWriter::writeLiveDocs(dir, i, 1, 1, 1, bits, maxDoc, numLive, &files[i]));
    for (const auto& file : files[i]) inventory[i].push_back({file.name, file.size, file.xxh3});
    auto& segment = segments[i];
    segment.seg_id = i;
    segment.creator_epoch = segment.live_gen = segment.live_epoch = 1;
    segment.max_doc = maxDoc;
    segment.live_docs = numLive;
    segment.catalog = catalogRangeToManifest(writer.catalogRange());
    segment.schema = *info.schema;
    segment.files = inventory[i];
  }
  info.segments = segments;
  auto bytes = std::make_shared<std::vector<std::byte>>();
  ASSERT_TRUE(api::encode(info, *bytes));
  snapshot.bytes = std::move(bytes);
  snapshot.openCores.clear();
}

} // namespace

TEST_F(LiveDocsTest, coldRootSubmitsAllLiveFilesBeforeAnyCompletes) {
  using namespace std::chrono_literals;
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(indexWithDeletes(collection, 10));
  auto dir = shareDirectory(collection);
  auto expected = runLiveRequest(collection, std::make_shared<IndexReader>(*dir));
  ASSERT_TRUE(expected->ok()) << expected->errorMsg();
  ASSERT_EQ(20, expected->getMatchCount());

  LiveReadDirectory counted(dir, LiveReadDirectory::Images::CACHED, true);
  auto reader = std::make_shared<IndexReader>(counted);
  ASSERT_EQ(10u, counted.liveSources.size());
  ASSERT_EQ(20, reader->liveDocs());
  ASSERT_EQ(0u, counted.liveCalls());
  auto task = std::async(std::launch::async, [&] { return runLiveRequest(collection, reader); });
  auto cleanup = scope_guard([&] { counted.drain(task); });
  auto allSubmitted = [&] {
    return std::ranges::all_of(counted.liveSources, [](const auto& entry) { return !entry.second.gate->pending().empty(); });
  };
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!allSubmitted() && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
  ASSERT_TRUE(allSubmitted());
  counted.drain(task);
  auto cold = task.get();
  ASSERT_TRUE(cold->ok()) << cold->errorMsg();
  EXPECT_EQ(requestIds(*expected), requestIds(*cold));
  EXPECT_EQ(expected->getMatchCount(), cold->getMatchCount());
  EXPECT_EQ(10u, counted.advisedBytes.size());
  EXPECT_EQ(10u, counted.liveCalls());

  auto calls = counted.counts.sourceReads();
  auto warm = runLiveRequest(collection, reader);
  ASSERT_TRUE(warm->ok()) << warm->errorMsg();
  EXPECT_EQ(requestIds(*expected), requestIds(*warm));
  EXPECT_EQ(calls, counted.counts.sourceReads());
  EXPECT_EQ(10u, counted.advisedBytes.size());
}

TEST_F(LiveDocsTest, deleteOnlyReopenAdvisesChangedGenerations) {
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(indexWithDeletes(collection, 3));
  LiveReadDirectory dir(shareDirectory(collection));
  auto old = std::make_shared<IndexReader>(dir);
  auto first = runLiveRequest(collection, old);
  ASSERT_TRUE(first->ok()) << first->errorMsg();
  ASSERT_EQ(6, first->getMatchCount());
  ASSERT_EQ(3u, dir.liveCalls());

  ASSERT_TRUE(collection.deleteByIds({"0b", "2b"}, UpdateMessage::COMMIT).success);
  auto reopened = std::make_shared<IndexReader>(dir, old.get());
  ASSERT_EQ(old->coreGen(), reopened->coreGen());
  ASSERT_EQ(5u, dir.liveSources.size());
  ASSERT_EQ(3u, dir.liveCalls());
  dir.advisedBytes.clear();
  auto calls = dir.counts.sourceReads();
  auto latest = runLiveRequest(collection, reopened);
  ASSERT_TRUE(latest->ok()) << latest->errorMsg();
  EXPECT_EQ(4, latest->getMatchCount());
  EXPECT_EQ(2u, dir.advisedBytes.size());
  EXPECT_EQ(calls + 2, dir.counts.sourceReads());
  for (const auto& [name, source] : dir.liveSources) EXPECT_EQ(1u, source.counted->snapshot().calls) << name;
  auto previous = runLiveRequest(collection, old);
  ASSERT_TRUE(previous->ok()) << previous->errorMsg();
  EXPECT_EQ(requestIds(*first), requestIds(*previous));
  EXPECT_EQ(6, previous->getMatchCount());
  EXPECT_EQ(calls + 2, dir.counts.sourceReads());
  EXPECT_EQ(2u, dir.advisedBytes.size());
}

TEST_F(LiveDocsTest, matchAllAdvisesOnlyCachedLiveImages) {
  if (LuxirTest::cachedStorage()) GTEST_SKIP() << "compares direct and cached images";
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(indexWithDeletes(collection, 2));
  using Images = LiveReadDirectory::Images;
  for (auto images : {Images::DIRECT, Images::CACHED_BASE, Images::CACHED_LIVE}) {
    LiveReadDirectory dir(shareDirectory(collection), images);
    auto reader = std::make_shared<IndexReader>(dir);
    EXPECT_EQ(images == Images::CACHED_BASE, reader->hasCachedBaseImages());
    EXPECT_EQ(0u, dir.liveCalls());
    for (int i = 0; i < 2; ++i) {
      auto req = runLiveRequest(collection, reader, false);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(4, req->getMatchCount());
      EXPECT_EQ(images == Images::CACHED_LIVE ? 2u : 0u, dir.advisedBytes.size());
    }
  }
}

TEST_F(LiveDocsTest, adviceBoundsWholeFilesAndAggregate) {
  constexpr uint64_t CAP = 64 << 10;
  constexpr uint64_t TINY = LiveDocsWriter::HEADER_BYTES + sizeof(uint32_t);
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "schema"), UpdateMessage::COMMIT).success);
  for (bool byBytes : {true, false}) {
    SCOPED_TRACE(byBytes);
    auto ram = std::make_shared<RAMDir>();
    auto snapshot = *collection.getIndexWriter()->snapshots.snapshot();
    std::vector<uint64_t> sizes(byBytes ? 18 : 257, byBytes ? CAP : TINY);
    if (byBytes) sizes.front() += sizeof(uint64_t);
    ASSERT_NO_FATAL_FAILURE(writeBudgetSegments(*ram, snapshot, sizes));
    LiveReadDirectory dir(ram);
    auto reader = std::make_shared<IndexReader>(dir, snapshot);
    EXPECT_EQ(0u, dir.liveCalls());
    auto req = runLiveRequest(collection, reader, false, 0);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(reader->liveDocs(), req->getMatchCount());
    EXPECT_EQ(std::vector<uint64_t>(byBytes ? 16 : 256, byBytes ? CAP : TINY), dir.advisedBytes);
    ASSERT_EQ(sizes.size(), dir.liveSources.size());
    for (const auto& [name, source] : dir.liveSources) EXPECT_GT(source.counted->snapshot().calls, 0u) << name;
  }
}

TEST_F(LiveDocsTest, adviceLeavesCorruptionForDemand) {
  CollectionHelper collection;
  ASSERT_NO_FATAL_FAILURE(indexWithDeletes(collection, 1));
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto info = readDurableIndexInfo(writer->dir);
  const auto& seg = info->segments.front();
  auto name = Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
  auto ram = std::make_shared<RAMDir>();
  for (const auto& file : snapshot.files) if (file.name != name) ram->copyFile(writer->dir, file.name);
  auto bytes = writer->dir.readAll(name).value();
  bytes.front() ^= 1;
  auto file = ram->createFile(name);
  OutputStream out(file.get());
  out.writeBytes(bytes);
  out.close();
  ram->finishFile(*file);

  LiveReadDirectory dir(ram);
  auto reader = std::make_shared<IndexReader>(dir, snapshot);
  EXPECT_EQ(2, reader->liveDocs());
  EXPECT_EQ(0u, dir.liveCalls());
  for (int i = 0; i < 2; ++i) {
    auto req = runLiveRequest(collection, reader, false, 0);
    ASSERT_FALSE(req->ok());
    EXPECT_NE(std::string_view::npos, std::string_view(req->errorMsg()).find("invalid magic number"));
    EXPECT_EQ(1u, dir.advisedBytes.size());
  }
}

TEST_F(LiveDocsTest, writerPicksSmallerKindAndReaderRestoresBits) {
  for (int32_t deletes : {0, 1, 4, 10}) {
    RAMDir dir;
    RAMFixedBitSet bits(100, true);
    for (int32_t i = 0; i < deletes; i++) bits.clear(i * 9 + 1);
    // 100 docs take two bitmap words (16 bytes): SPARSE for at most one delete.
    bool sparse = deletes <= 1;
    uint64_t expected = sparse ? 24 + 4 * (uint64_t)deletes : 24 + 16;
    EXPECT_EQ(expected, LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 100, 100 - deletes));
    auto name = Postings::getLiveDocsFileName(Postings::segmentKey(1, 1), 1, 1);
    EXPECT_EQ(expected, dir.openFile(name)->size());

    auto before = liveDocsMemory.sparseRoots.bytes.load();
    auto views = liveDocsMemory.views.bytes.load();
    uint64_t reserved = 0;
    auto live = LiveDocs::create(dir, 1, 1, 1, 1, 100, 100 - deletes, expected, false, false,
                                 [&](size_t bytes) { reserved += bytes; });
    ASSERT_NE(nullptr, live);
    EXPECT_EQ(live->heapBytes(), reserved);
    // A sparse file is expanded into a heap bitmap with its own counter; child
    // live views keep theirs.
    uint64_t heap = sparse ? sizeof(LiveDocs) + 16 : 0;
    EXPECT_EQ(heap, live->heapBytes());
    EXPECT_EQ(before + heap, liveDocsMemory.sparseRoots.bytes.load());
    EXPECT_EQ(views, liveDocsMemory.views.bytes.load());
    EXPECT_EQ(deletes, live->numDeletes());
    for (int32_t doc = 0; doc < 100; doc++) EXPECT_EQ(bits.get(doc), live->bitset().get(doc)) << doc;
    live.reset();
    EXPECT_EQ(before, liveDocsMemory.sparseRoots.bytes.load());
  }
}

TEST_F(LiveDocsTest, sparseRoundTripWhenMaxDocFillsWholeWords) {
  RAMDir dir;
  RAMFixedBitSet bits(256, true);
  bits.clear(0);
  bits.clear(255);
  auto size = LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 256, 254);
  EXPECT_EQ(24u + 8, size);
  // Pins the SPARSE bytes, which the format reference index (one small segment
  // delete, written DENSE) does not cover.
  RAMDir expected;
  writeRaw(expected, LiveDocsWriter::SPARSE, 256, 254, std::vector<uint32_t>{0, 255});
  EXPECT_EQ(rawBytes(expected), rawBytes(dir));
  auto live = LiveDocs::create(dir, 1, 1, 1, 1, 256, 254, size, false);
  EXPECT_EQ(254, live->numLive());
  for (int32_t doc = 0; doc < 256; doc++) EXPECT_EQ(doc != 0 && doc != 255, live->bitset().get(doc)) << doc;
}

TEST_F(LiveDocsTest, writerRejectsBitsTheHeaderWouldMisstate) {
  RAMDir dir;
  RAMFixedBitSet bits(100, true);
  bits.clear(5);
  // A count that disagrees with the bits, for a SPARSE and a DENSE count.
  EXPECT_THROW(LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 100, 100), std::logic_error);
  EXPECT_THROW(LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 100, 90), std::logic_error);
  // A live bit past maxDoc, which a dense reader would map.
  bits.words[1] |= 1ULL << 40;
  EXPECT_THROW(LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 100, 99), std::logic_error);
}

TEST_F(LiveDocsTest, createRejectsRecordedLiveCountMismatch) {
  RAMDir dir;
  RAMFixedBitSet bits(100, true);
  bits.clear(5);
  bits.clear(6);
  auto size = LiveDocsWriter::writeLiveDocs(dir, 1, 1, 1, 1, bits, 100, 98);
  EXPECT_THROW(LiveDocs::create(dir, 1, 1, 1, 1, 100, 97, size, false), SegmentCorruptError);
}

TEST_F(LiveDocsTest, corruptSparseFilesThrow) {
  auto load = [](uint64_t kind, int32_t maxDoc, int32_t numLive, std::vector<uint32_t> ids) {
    RAMDir dir;
    auto size = writeRaw(dir, kind, maxDoc, numLive, ids);
    return LiveDocs::create(dir, 1, 1, 1, 1, 100, numLive, size, false);
  };
  EXPECT_EQ(97, load(LiveDocsWriter::SPARSE, 100, 97, {3, 50, 99})->numLive());
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 100, 98, {50, 3}), std::runtime_error);   // unsorted
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 100, 98, {3, 3}), std::runtime_error);    // duplicate
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 100, 99, {100}), std::runtime_error);     // id >= maxDoc
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 100, 98, {3}), std::runtime_error);       // too short
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 100, 99, {3, 4}), std::runtime_error);    // too long
  EXPECT_THROW(load(LiveDocsWriter::SPARSE, 99, 98, {3}), std::runtime_error);        // maxDoc mismatch
  EXPECT_THROW(load(3, 100, 99, {3}), std::runtime_error);                            // unknown kind
  // A DENSE body is exactly two words for 100 docs.
  EXPECT_EQ(100, load(LiveDocsWriter::DENSE, 100, 100, {~0u, ~0u, ~0u, 0xFu})->numLive());
  EXPECT_THROW(load(LiveDocsWriter::DENSE, 100, 100, {~0u, ~0u, ~0u}), std::runtime_error);
  EXPECT_THROW(load(LiveDocsWriter::DENSE, 100, 100, {~0u, ~0u, ~0u, 0xFu, 0}), std::runtime_error);
}

TEST_F(LiveDocsTest, kindFollowsDeleteCountAcrossGenerationsAndMerges) {
  LuxirNode node;
  CollectionHelper ch(node, "main");
  auto writer = ch.getIndexWriter();
  writer->setMergeFactor(1000);
  // 640 docs take ten bitmap words (80 bytes): SPARSE for at most five deletes.
  indexRange(ch, 0, 640);
  auto live = range(0, 640);
  auto written = writer->stats(false).liveDocsBytesWritten;

  deleteIds(ch, live, {7});
  EXPECT_EQ(std::vector<uint64_t>{28}, liveFileBytes(writer->dir));
  EXPECT_EQ(written + 28, writer->stats(false).liveDocsBytesWritten);
  EXPECT_EQ(1, writer->snapshots.readers.getReader()->segments()[0].numDeletes());
  expectLive(ch, live);

  deleteIds(ch, live, {0, 63, 64, 639});
  EXPECT_EQ(std::vector<uint64_t>{24 + 4 * 5}, liveFileBytes(writer->dir));
  expectLive(ch, live);
  deleteIds(ch, live, {100});
  EXPECT_EQ(std::vector<uint64_t>{24 + 80}, liveFileBytes(writer->dir));
  expectLive(ch, live);

  // The merged segment has no deletes; its first delete is sparse again.
  indexRange(ch, 640, 650);
  for (int id = 640; id < 650; id++) live.insert(id);
  writer->mergeSegments();
  writer->commit();
  EXPECT_EQ(std::vector<uint64_t>{0}, liveFileBytes(writer->dir));
  deleteIds(ch, live, {645});
  EXPECT_EQ(std::vector<uint64_t>{28}, liveFileBytes(writer->dir));
  expectLive(ch, live);
}

TEST_F(LiveDocsTest, mergeDiffWritesEitherKind) {
  for (bool dense : {false, true}) {
    LuxirNode node;
    CollectionHelper ch(node, "main");
    auto writer = ch.getIndexWriter();
    writer->setMergeFactor(1000);
    // The merged 640 docs take 80 bytes: SPARSE for at most five deletes.
    indexRange(ch, 0, 320);
    indexRange(ch, 320, 640);
    auto live = range(0, 640);
    std::latch started(1), release(1);
    Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
      started.count_down();
      release.wait();
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("mergeStart"); });
    auto merge = std::async(std::launch::async, [&] { writer->mergeSegments(); });
    {
      // Released on any exit, so the future's destructor never waits on a blocked merge.
      auto releaseMerge = scope_guard([&] { release.count_down(); });
      started.wait();
      // Deletes landing during the merge reach the output through its live docs diff.
      deleteIds(ch, live, {1, 319, 400});
      if (dense) deleteIds(ch, live, {2, 3, 320, 321});
    }
    merge.get();
    writer->updateGraph->wait_for_all();
    writer->commit();
    EXPECT_EQ(std::vector<uint64_t>{dense ? 24u + 80 : 24u + 4 * 3}, liveFileBytes(writer->dir));
    expectLive(ch, live);
  }
}

TEST_F(LiveDocsTest, indexingErrorsWriteSparseFile) {
  LuxirNode node;
  CollectionHelper ch(node, "main");
  auto writer = ch.getIndexWriter();
  std::vector<Doc> docs;
  for (int i = 0; i < 300; i++) docs.push_back(flatdoc("id", std::to_string(i)));
  docs[42] = flatdoc("id", "42", "no_such_field", "boom");
  auto result = ch.indexAll(std::span<const Doc>(docs), UpdateMessage::COMMIT);
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ(std::vector<uint64_t>{28}, liveFileBytes(writer->dir));
  EXPECT_EQ(28u, writer->stats(false).liveDocsBytesWritten);
  auto live = range(0, 300);
  live.erase(42);
  expectLive(ch, live);
}

} // namespace luxir::test
