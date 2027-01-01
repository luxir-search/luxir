// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The _source_ store through the engine: capture of documents received as Maps,
// merges that reference or relocate source files, file lifetime, damage, and the
// schema switches. HTTP capture and export are in SourceHttpTest.

#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <functional>
#include <thread>

#include "bench/ScientificText.h"
#include "luxir/index/IndexSortEligibility.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/SourceMerge.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/source/SourceFormat.h"
#include "luxir/store/OutputStream.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/SourceFiles.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

namespace luxir::test {

namespace {

using Resource = api::StoredResourceDef;

class SourceStoreTest : public LuxirTest {
protected:
  // Declares _source_ (mode=set) with `configure` applied to the entry.
  static void enableSource(CollectionHelper& helper, const std::function<void(Resource&)>& configure = {}) {
    SchemaBuilder b;
    auto& source = b.storedResource(Postings::SOURCE_RESOURCE);
    if (configure) configure(source);
    b.set(helper.collection());
  }

  static IndexResult forceMerge(CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder request;
    request.commit(true, 1);
    return helper.submit(request);
  }

  // The _source of every live document, in doc order, with "" for a null.
  static std::vector<std::string> sources(CollectionHelper& helper) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").allQuery().fields({"_source"}).limit(-1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->toString();
    std::vector<std::string> out;
    for (const auto& doc : req->getAllDocs()) {
      const auto* value = find(doc, "_source");
      const auto* text = value ? std::get_if<std::string>(value) : nullptr;
      out.push_back(text ? *text : std::string());
    }
    return out;
  }

  static std::vector<std::string> sourceFileNames(const api::IndexInfo& info) {
    std::vector<std::string> names;
    for (const auto& file : manifestFiles(info)) {
      if (isSourceFile(file.name) && !isSourceMapFile(file.name)) names.emplace_back(file.name);
    }
    std::ranges::sort(names);
    return names;
  }

  // The flags of the first doc's record in the first durable segment.
  static uint8_t firstRecordFlags(IndexWriter& iw) {
    auto info = readDurableIndexInfo(iw.dir);
    EXPECT_FALSE(info->segments.empty());
    const auto& segment = info->segments[0];
    SourceReader reader(iw.dir, Postings::getSourceMapFileName(Postings::segmentKey(segment.seg_id, segment.creator_epoch),
                                                               segment.source_gen), segment.max_doc);
    SourceReader::Cursor cursor;
    source::Record record;
    EXPECT_EQ(SourceReader::Status::OK, reader.fetch(0, cursor, record));
    return record.flags;
  }

  // Source files (not maps) in the directory, committed or not.
  static std::vector<std::string> sourceFilesOnDisk(Directory& dir) {
    std::vector<Directory::FileInfo> files;
    dir.listFiles(files);
    std::vector<std::string> names;
    for (const auto& file : files) {
      if (isSourceFile(file.name) && !isSourceMapFile(file.name)) names.push_back(file.name);
    }
    std::ranges::sort(names);
    return names;
  }

  static bool fileExists(Directory& dir, std::string_view name) {
    std::vector<Directory::FileInfo> files;
    dir.listFiles(files);
    return std::ranges::any_of(files, [&](const auto& file) { return file.name == name; });
  }

  static bool waitGone(Directory& dir, std::string_view name) {
    for (int i = 0; i < 200 && fileExists(dir, name); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return !fileExists(dir, name);
  }

  // 400 letters and spaces that compress poorly, so source files have some size.
  static std::string noise(uint64_t& seed) {
    std::string s;
    for (int i = 0; i < 400; i++) {
      seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
      s.push_back("abcdefghijklmnopqrstuvwxyz "[(seed >> 33) % 27]);
    }
    return s;
  }

  // Three committed flushes of 600 docs, each with one source file of about
  // 1 KiB blocks, larger than a by-range index read. The maps, in segment order.
  static std::vector<SourceMap> flushThreeSourceFiles(CollectionHelper& helper) {
    auto iw = helper.getIndexWriter();
    iw->setMergeFactor(100);
    enableSource(helper, [](Resource& r) { r.min_file_bytes = 0; r.max_files = 100; r.chunk_size_bytes = 1024; });
    uint64_t seed = 3;
    for (int f = 0; f < 3; f++) {
      std::vector<Doc> docs;
      for (int i = 0; i < 600; i++) docs.push_back(flatdoc("id", std::to_string(f * 600 + i), "body_s", noise(seed)));
      EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    std::vector<SourceMap> maps;
    for (const auto& segment : readDurableIndexInfo(iw->dir)->segments) {
      SourceReader reader(iw->dir, Postings::getSourceMapFileName(
          Postings::segmentKey(segment.seg_id, segment.creator_epoch), segment.source_gen), segment.max_doc);
      EXPECT_NE(nullptr, reader.sourceMap());
      if (reader.sourceMap()) maps.push_back(*reader.sourceMap());
    }
    EXPECT_EQ(3u, maps.size());
    for (const auto& map : maps) {
      EXPECT_EQ(1u, map.files.size());
      EXPECT_GT(map.files[0].bytes, 4 * (source::FileReader::kIndexHeadBytes + source::FileReader::kIndexTailBytes));
    }
    return maps;
  }

  // Every record body of a source file, in ordinal order.
  static std::vector<std::string> recordBodies(Directory& dir, const std::string& name) {
    auto bytes = dir.readAll(name);
    EXPECT_TRUE(bytes.has_value());
    if (!bytes) return {};
    auto reader = source::FileReader::open(*bytes);
    EXPECT_TRUE(reader.has_value());
    if (!reader) return {};
    std::vector<std::string> bodies;
    source::Codecs codecs;
    source::DecodedBlock decoded;
    for (size_t b = 0; b < reader->blocks().size(); b++) {
      EXPECT_TRUE(reader->readBlock(b, codecs, decoded));
      for (uint32_t i = 0; i < decoded.nDocs; i++) bodies.emplace_back(decoded.record(i).body);
    }
    return bodies;
  }

  // Overwrites a file with bytes that are not a source file.
  static void damage(Directory& dir, const std::string& name) { replace(dir, name, std::string(64, 'x')); }

  static void replace(Directory& dir, const std::string& name, const std::string& junk) {
    dir.deleteFile(name);  // files are installed create-only
    auto file = dir.createFile(name);
    OutputStream out(file.get());
    out.write(junk.data(), junk.size());
    out.close();
    dir.finishFile(*file);
    const std::string names[] = {name};
    dir.sync(names);  // a listed file must be synced before a commit publishes it
  }
};

}  // namespace

TEST_F(SourceStoreTest, keepsMapsAcrossMergesAndRetiresReplacedFiles) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "n_i", 42), flatdoc("id", "b", "s_s", "x y")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c", "k_is", std::vector<int64_t>{1, 2})}, UpdateMessage::COMMIT).success);
  auto before = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(2u, before.size());
  ASSERT_TRUE(helper.deleteById("a", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(forceMerge(helper).success);

  // Default thresholds: flushed files are tiny, so the merge relocates into one new file.
  auto after = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(1u, after.size());
  EXPECT_FALSE(std::ranges::contains(before, after[0]));
  EXPECT_EQ((std::vector<std::string>{R"({"id":"b","s_s":"x y"})", R"({"id":"c","k_is":[1,2]})"}), sources(helper));
  for (const auto& name : before) EXPECT_TRUE(waitGone(iw->dir, name)) << name;
}

// Opening a snapshot reads nothing of the source store: the map and the source
// files are opened with their manifest sizes, and the first fetch reads them.
TEST_F(SourceStoreTest, snapshotOpenReadsNoSourceFile) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "n_i", 42)}, UpdateMessage::COMMIT).success);
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  auto reader = std::make_shared<IndexReader>(dir);
  ASSERT_EQ(1u, reader->segments().size());
  const auto* source = reader->segments()[0].source();
  ASSERT_NE(nullptr, source);
  auto info = readDurableIndexInfo(iw->dir);
  std::vector<std::string> names;
  for (const auto& file : manifestFiles(*info)) {
    if (isSourceFile(file.name)) names.emplace_back(file.name);
  }
  ASSERT_EQ(2u, names.size());  // the map and one source file
  for (const auto& name : names) {
    auto stats = counters->fileStats(name);
    EXPECT_EQ(0u, stats.checks) << name;
    EXPECT_EQ(0u, stats.sizeRequests) << name;
  }
  SourceReader::Cursor cursor;
  source::Record record;
  ASSERT_EQ(SourceReader::Status::OK, source->fetch(0, cursor, record));
  std::string json;
  ASSERT_TRUE(SourceReader::renderJson(record, json));
  EXPECT_EQ(R"({"id":"a","n_i":42})", json);
  for (const auto& name : names) EXPECT_NE(0u, counters->fileStats(name).checks) << name;
  EXPECT_TRUE(source->healthy());
}

// Returning a few hits' _source reads each source file's index and the blocks
// holding those records, never a whole file.
TEST_F(SourceStoreTest, lazyStorageReadsOnlyTheReturnedRecords) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(100);
  enableSource(helper, [](Resource& r) { r.min_file_bytes = 0; r.max_files = 100; r.chunk_size_bytes = 1024; });
  constexpr int kFlushes = 3, kDocs = 600, kEvery = 200;
  uint64_t seed = 1;
  std::vector<std::string> expected;
  for (int f = 0; f < kFlushes; f++) {
    std::vector<Doc> docs;
    for (int i = 0; i < kDocs; i++) {
      auto id = std::to_string(f * kDocs + i);
      bool pick = i % kEvery == 7;
      auto body = noise(seed);
      docs.push_back(flatdoc("id", id, "pick_s", pick ? "yes" : "no", "body_s", body));
      if (pick) expected.push_back(R"({"body_s":")" + body + R"(","id":")" + id + R"(","pick_s":"yes"})");
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(forceMerge(helper).success);
  auto info = readDurableIndexInfo(iw->dir);
  ASSERT_EQ(1u, info->segments.size());
  std::vector<api::FileDescriptor> files;
  for (const auto& file : manifestFiles(*info)) {
    if (isSourceDataFile(file.name)) files.push_back(file);
  }
  ASSERT_EQ((size_t)kFlushes, files.size());  // the merged segment references every flush's file

  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("pick_s", "yes").fields({"_source"}).limit(-1);
  req->execute(std::make_shared<IndexReader>(dir));
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::string> got;
  for (const auto& doc : req->getDocs()) {
    const auto* value = find(doc, "_source");
    got.push_back(value && std::get_if<std::string>(value) ? std::get<std::string>(*value) : "");
  }
  std::ranges::sort(got);
  std::ranges::sort(expected);
  EXPECT_EQ(expected, got);

  for (const auto& file : files) {
    SCOPED_TRACE(file.name);
    auto stats = counters->fileStats(file.name);
    EXPECT_EQ(0u, stats.wholeFileAccesses);
    uint64_t metadataBytes = 0, dataParts = 0;
    for (auto [offset, length] : stats.metadataParts) metadataBytes += length;
    for (auto part : stats.parts) {
      if (stats.metadataParts.contains(part)) continue;
      dataParts++;
      EXPECT_LE(part.second, 4096u);  // one block, not the file
    }
    EXPECT_LE(dataParts, (uint64_t)(kDocs / kEvery));
    EXPECT_LE(metadataBytes, source::FileReader::kIndexHeadBytes + source::FileReader::kIndexTailBytes);
    uint64_t readBytes = 0;
    for (auto [offset, length] : stats.parts) readBytes += length;
    EXPECT_LT(readBytes * 4, (uint64_t)file.size);
  }
}

// A page of hits spread over segments reads every source map in one round, the
// index of every source file in the next and then the blocks, not three rounds
// for each segment.
// A stored field served from the source reads the same way.
TEST_F(SourceStoreTest, hitsOfSeveralSegmentsAreReadInSharedRounds) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(100);
  SchemaBuilder b;
  auto& resource = b.storedResource(Postings::SOURCE_RESOURCE);
  resource.min_file_bytes = 0;
  resource.max_files = 100;
  resource.chunk_size_bytes = 1024;
  b.storedResource(Postings::STORED_DEFAULT_RESOURCE).stored_copy = false;
  b.set(helper.collection());
  constexpr int kSegments = 4, kDocs = 600, kEvery = 200;
  uint64_t seed = 5;
  std::vector<std::string> sources, bodies;
  for (int s = 0; s < kSegments; s++) {
    std::vector<Doc> docs;
    for (int i = 0; i < kDocs; i++) {
      auto id = std::to_string(s * kDocs + i);
      bool pick = i % kEvery == 7;
      auto body = noise(seed);
      docs.push_back(flatdoc("id", id, "pick_s", pick ? "yes" : "no", "body_t", body));
      if (!pick) continue;
      bodies.push_back(body);
      sources.push_back(R"({"body_t":")" + body + R"(","id":")" + id + R"(","pick_s":"yes"})");
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  std::ranges::sort(sources);
  std::ranges::sort(bodies);

  for (std::string field : {"_source", "body_t"}) {
    SCOPED_TRACE(field);
    auto counters = std::make_shared<StrictStorageCounters>();
    StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
    auto reader = std::make_shared<IndexReader>(dir);
    ASSERT_EQ((size_t)kSegments, reader->segments().size());
    // The maps and the heads of source files each round asks for, and the
    // rounds of blocks that follow the first of the heads.
    std::vector<int64_t> maps, heads;
    int blockRounds = 0;
    counters->observeRounds([&](std::span<const cache::CacheRead> reads) {
      auto n = std::ranges::count_if(reads, [](const auto& read) {
        return read.kind == PartKind::HEADER && read.extent.offset() == 0
            && read.extent.length() == source::FileReader::kIndexHeadBytes;
      });
      if (auto m = std::ranges::count(reads, PartKind::CONTROL, &cache::CacheRead::kind)) maps.push_back(m);
      if (n) heads.push_back(n);
      else if (!heads.empty()) blockRounds += std::ranges::contains(reads, PartKind::STORED, &cache::CacheRead::kind);
    });
    auto clear = scope_guard([&] { counters->observeRounds({}); });
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").matchQuery("pick_s", "yes").fields({field}).limit(-1);
    req->execute(reader);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    std::vector<std::string> got;
    for (const auto& doc : req->getDocs()) {
      const auto* value = find(doc, field);
      got.push_back(value && std::get_if<std::string>(value) ? std::get<std::string>(*value) : "");
    }
    std::ranges::sort(got);
    EXPECT_EQ(field == "_source" ? sources : bodies, got);
    EXPECT_EQ(std::vector<int64_t>{kSegments}, maps);
    EXPECT_EQ(std::vector<int64_t>{kSegments}, heads);
    EXPECT_EQ(1, blockRounds);
  }
}

// On lazy storage a source file whose footer does not verify is read whole and
// scanned, as on local storage, and still serves every record.
TEST_F(SourceStoreTest, lazyStorageReadsAFileWithADamagedFooterWhole) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper, [](Resource& r) { r.chunk_size_bytes = 1024; });
  uint64_t seed = 2;
  std::vector<Doc> docs;
  std::vector<std::string> expected;
  for (int i = 0; i < 200; i++) {
    auto body = noise(seed);
    docs.push_back(flatdoc("id", std::to_string(i), "body_s", body));
    expected.push_back(R"({"body_s":")" + body + R"(","id":")" + std::to_string(i) + R"("})");
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto files = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(1u, files.size());
  std::string bytes = iw->dir.readAll(files[0]).value();
  ASSERT_GT(bytes.size(), source::FileReader::kIndexHeadBytes + source::FileReader::kIndexTailBytes);
  bytes[bytes.size() - 20] ^= 1;  // the footer checksum
  replace(iw->dir, files[0], bytes);

  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"_source"}).limit(-1);
  req->execute(std::make_shared<IndexReader>(dir));
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::string> got;
  for (const auto& doc : req->getAllDocs()) {
    const auto* value = find(doc, "_source");
    got.push_back(value && std::get_if<std::string>(value) ? std::get<std::string>(*value) : "");
  }
  std::ranges::sort(got);
  std::ranges::sort(expected);
  EXPECT_EQ(expected, got);
  auto stats = counters->fileStats(files[0]);
  EXPECT_EQ(1u, stats.wholeFileAccesses);
  EXPECT_EQ(2u, stats.metadataParts.size());  // the head and tail it tried first
}

// A merge that relocates source files on storage whose pins are not free reads
// each file's index and then one block at a time, never a whole file.
TEST_F(SourceStoreTest, mergeRelocationReadsLazyStorageByRange) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  auto maps = flushThreeSourceFiles(helper);
  ASSERT_EQ(3u, maps.size());
  std::vector<const SourceMap*> inputs;
  std::vector<int32_t> bases;
  std::vector<std::string> expected;
  int32_t base = 0;
  for (const auto& map : maps) {
    inputs.push_back(&map);
    bases.push_back(base);
    base += (int32_t)map.files[0].docs;
    auto bodies = recordBodies(iw->dir, map.files[0].name);
    expected.insert(expected.end(), bodies.begin(), bodies.end());
  }
  ASSERT_EQ(1800u, expected.size());

  auto settings = iw->getSchema()->source;
  settings.minLiveRatio = 2.0;  // every file is relocated
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  auto relocation = sourceFormatRelocation(dir, settings, [] { return std::string("relocated"); });
  auto result = mergeSources(settings, inputs, [&](size_t s, int32_t doc) { return bases[s] + doc; }, *relocation);
  ASSERT_TRUE(result.written.has_value());
  EXPECT_TRUE(result.unreadable.empty());
  ASSERT_EQ(1u, result.map.files.size());
  EXPECT_EQ(expected, recordBodies(iw->dir, result.map.files[0].name));

  for (const auto& map : maps) {
    SCOPED_TRACE(map.files[0].name);
    auto stats = counters->fileStats(map.files[0].name);
    EXPECT_EQ(0u, stats.wholeFileAccesses);
    EXPECT_FALSE(stats.metadataParts.empty());
    for (auto part : stats.parts) {
      if (!stats.metadataParts.contains(part)) {
        EXPECT_LE(part.second, 4096u);  // one block
      }
    }
  }
}

// A block read that fails during the copy surfaces as an input read failure
// with its cause, not as a damaged block.
TEST_F(SourceStoreTest, mergeCopyReportsAFailedBlockReadAsAReadFailure) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  auto maps = flushThreeSourceFiles(helper);
  ASSERT_EQ(3u, maps.size());
  const auto& file = maps[0].files[0];
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  auto relocation = sourceFormatRelocation(dir, iw->getSchema()->source, [] { return std::string("relocated"); });
  ASSERT_TRUE(relocation->verify(file, 0, file.docs));
  counters->failNextRounds(1);
  EXPECT_FALSE(relocation->verify(file, 0, file.docs));  // the file stays referenced
  counters->failNextRounds(1);
  uint32_t firstOut = 0;
  try {
    relocation->copy(file, 0, file.docs, firstOut);
    ADD_FAILURE() << "the copy did not fail";
  } catch (const MergeInspectionFailure& failure) {
    EXPECT_EQ(MergeReadOrigin::INPUT, failure.origin);
    EXPECT_THROW(std::rethrow_exception(failure.cause), FileIOException);
  }
}

// Dictionary training on storage whose pins are not free reads the blocks it
// samples, not the files, and trains the same dictionary as a whole read.
TEST_F(SourceStoreTest, dictionaryTrainingSamplesLazyStorageByRange) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  auto maps = flushThreeSourceFiles(helper);
  std::vector<const SourceMap*> inputs;
  uint64_t fileBytes = 0;
  for (const auto& map : maps) {
    inputs.push_back(&map);
    fileBytes += map.files[0].bytes;
  }
  auto settings = iw->getSchema()->source;
  settings.codec = source::Codec::ZSTD;
  settings.dictionaryBytes = 1024;  // a 100 KiB sample budget, a fraction of the files
  auto whole = trainSourceDictionary(iw->dir, settings, inputs);
  ASSERT_FALSE(whole.bytes.empty());
  EXPECT_EQ(102400u, whole.sample);

  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(iw, &iw->dir), counters, StrictWholeFiles::COUNT);
  EXPECT_EQ(whole.bytes, trainSourceDictionary(dir, settings, inputs).bytes);
  uint64_t read = 0;
  for (const auto& map : maps) {
    auto stats = counters->fileStats(map.files[0].name);
    EXPECT_EQ(0u, stats.wholeFileAccesses) << map.files[0].name;
    for (auto [offset, length] : stats.parts) read += length;
  }
  EXPECT_LT(read * 2, fileBytes);
}

// A merge recompresses what a flush wrote, at a higher level, once: blocks of a
// file a merge wrote are copied. An explicit zstd_level applies to both.
TEST_F(SourceStoreTest, mergeRecompressesFlushedBlocksOnce) {
  for (bool explicitLevel : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    enableSource(helper, [&](Resource& r) {
      r.zstd_dictionary = false;
      if (explicitLevel) r.zstd_level = 3;
    });
    auto iw = helper.getIndexWriter();
    auto firstPayload = [&](std::string& origin) {
      auto names = sourceFileNames(*readDurableIndexInfo(iw->dir));
      EXPECT_EQ(1u, names.size());
      auto bytes = iw->dir.readAll(names[0]);
      auto file = source::FileReader::open(*bytes);
      origin = file->header().origin;
      source::FileReader::RawBlock raw;
      EXPECT_TRUE(file->rawBlock(0, raw));
      return std::string(raw.payload);
    };
    std::vector<Doc> docs;
    for (int i = 0; i < 60; i++) docs.push_back(flatdoc("id", std::to_string(i), "body_t", scientificText(800, i)));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    std::string origins[4];
    auto flushed = firstPayload(origins[0]);
    auto merged = [&](const char* id, std::string& origin) {
      EXPECT_TRUE(helper.index(flatdoc("id", id), UpdateMessage::COMMIT).success);
      EXPECT_TRUE(forceMerge(helper).success);
      return firstPayload(origin);
    };
    auto once = merged("a", origins[1]);
    auto twice = merged("b", origins[2]);
    EXPECT_NE(SOURCE_MERGE_ORIGIN, origins[0]);
    EXPECT_EQ(SOURCE_MERGE_ORIGIN, origins[1]);
    EXPECT_EQ(explicitLevel, flushed == once);
    if (!explicitLevel) { EXPECT_LT(once.size(), flushed.size()); }
    EXPECT_EQ(once, twice);
    if (explicitLevel) {
      // Back at the default levels, merges compress at 7 but keep the level 3
      // blocks a merge wrote. Recompressing them would change their bytes.
      enableSource(helper, [](Resource& r) { r.zstd_dictionary = false; });
      EXPECT_NE(iw->getSchema()->source.zstdLevel, iw->getSchema()->source.mergeZstdLevel);
      EXPECT_EQ(flushed, merged("c", origins[3]));
    }
  }
}

TEST_F(SourceStoreTest, mergeReferencesFilesWorthKeeping) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper, [](Resource& r) { r.min_file_bytes = 0; r.max_files = 100; });
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "c")}, UpdateMessage::COMMIT).success);
  auto before = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_TRUE(forceMerge(helper).success);
  // Fully live and above the thresholds: the merged segment lists the inputs' files.
  EXPECT_EQ(before, sourceFileNames(*readDurableIndexInfo(iw->dir)));
  EXPECT_EQ(1u, helper.durableSegmentCount());
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a"})", R"({"id":"b"})", R"({"id":"c"})"}), sources(helper));
}

TEST_F(SourceStoreTest, disablingSourceCanDiscardUnreadableMapWhenStoredCopiesExist) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title_t", "one"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "title_t", "two"), UpdateMessage::COMMIT).success);
  auto info = readDurableIndexInfo(iw->dir);
  for (const auto& file : manifestFiles(*info)) {
    if (isSourceMapFile(file.name)) iw->dir.deleteFile(file.name);
  }
  enableSource(helper, [](Resource& resource) { resource.enabled = false; });
  ASSERT_TRUE(forceMerge(helper).success);
  EXPECT_EQ(1u, helper.durableSegmentCount());
  EXPECT_TRUE(sourceFileNames(*readDurableIndexInfo(iw->dir)).empty());
}

// A reopen over unchanged files does not share a source reader that failed,
// whether its open or its first read did.
TEST_F(SourceStoreTest, reopenOverUnchangedFilesRetriesAFailedSourceReader) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a")}, UpdateMessage::COMMIT).success);
  auto fetch = [](IndexReader& reader) {
    SourceReader::Cursor cursor;
    source::Record record;
    return reader.segments()[0].source()->fetch(0, cursor, record);
  };
  for (const auto& file : manifestFiles(*readDurableIndexInfo(iw->dir))) {
    if (!isSourceFile(file.name)) continue;
    std::string name(file.name);
    auto bytes = iw->dir.readAll(name);
    ASSERT_TRUE(bytes.has_value());

    iw->dir.deleteFile(name);  // its open fails
    auto missing = std::make_shared<IndexReader>(iw->dir);
    EXPECT_EQ(SourceReader::Status::UNREADABLE, fetch(*missing)) << name;

    auto previous = missing;
    if (isSourceMapFile(name)) {
      replace(iw->dir, name, std::string(bytes->size(), 'x'));  // it opens and its first read fails
      previous = std::make_shared<IndexReader>(iw->dir, missing.get());
      EXPECT_EQ(SourceReader::Status::UNREADABLE, fetch(*previous)) << name;
    }

    replace(iw->dir, name, std::string(bytes->begin(), bytes->end()));
    auto restored = std::make_shared<IndexReader>(iw->dir, previous.get());
    EXPECT_EQ(SourceReader::Status::OK, fetch(*restored)) << name;
    // A healthy one is shared.
    auto again = std::make_shared<IndexReader>(iw->dir, restored.get());
    EXPECT_EQ(restored->segments()[0].source(), again->segments()[0].source()) << name;
  }
}

TEST_F(SourceStoreTest, maxFilesBoundsTheFilesASegmentReferences) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  iw->setMergeFactor(100);
  enableSource(helper, [](Resource& r) { r.min_file_bytes = 0; r.max_files = 2; });
  for (int i = 0; i < 5; i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i)), UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ(5u, sourceFileNames(*readDurableIndexInfo(iw->dir)).size());
  ASSERT_TRUE(forceMerge(helper).success);
  // At most max_files referenced plus the one the merge wrote.
  EXPECT_LE(sourceFileNames(*readDurableIndexInfo(iw->dir)).size(), 3u);
  EXPECT_EQ(5u, sources(helper).size());
}

TEST_F(SourceStoreTest, relocationRepacksPartialBlocks) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  for (int i = 0; i < 3; i++) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(i), "t_s", "short"), UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(forceMerge(helper).success);
  auto files = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(1u, files.size());
  auto bytes = iw->dir.readAll(files[0]);
  ASSERT_TRUE(bytes.has_value());
  auto reader = source::FileReader::open(*bytes);
  ASSERT_TRUE(reader.has_value());
  // Three flushes' partial blocks fold into one block instead of three.
  EXPECT_EQ(1u, reader->blocks().size());
  EXPECT_EQ(3u, reader->docCount());
}

// A Map's keys have no order, so documents that differ only in it are stored alike.
TEST_F(SourceStoreTest, mapKeysAreStoredSorted) {
  CollectionHelper helper;
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("title_t", "x", "id", "a", "n_i", 1), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("n_i", 1, "title_t", "x", "id", "a"), UpdateMessage::COMMIT).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a","n_i":1,"title_t":"x"})"}), sources(helper));
}

TEST_F(SourceStoreTest, numericIdsAreRecordedCanonically) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", (int64_t)7, "n_i", 1), UpdateMessage::COMMIT).success);
  auto info = readDurableIndexInfo(iw->dir);
  ASSERT_EQ(1u, info->segments.size());
  const auto& segment = info->segments[0];
  SourceReader reader(iw->dir, Postings::getSourceMapFileName(Postings::segmentKey(segment.seg_id, segment.creator_epoch),
                                                              segment.source_gen), segment.max_doc);
  SourceReader::Cursor cursor;
  source::Record record;
  ASSERT_EQ(SourceReader::Status::OK, reader.fetch(0, cursor, record));
  EXPECT_EQ("7", record.id);
  EXPECT_EQ(source::kFlagProtoMap, record.flags & source::kFlagProtoMap);  // a Map, not JSON text
  EXPECT_EQ(0, record.flags & source::kFlagFiltered);
  EXPECT_EQ((std::vector<std::string>{R"({"id":7,"n_i":1})"}), sources(helper));
}

TEST_F(SourceStoreTest, unreadableMapFailsTheMergeAndDamagedFilesAreCarried) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  auto info = readDurableIndexInfo(iw->dir);
  ASSERT_EQ(2u, info->segments.size());
  auto mapName = Postings::getSourceMapFileName(Postings::segmentKey(info->segments[0].seg_id, info->segments[0].creator_epoch),
                                                info->segments[0].source_gen);
  auto files = sourceFileNames(*info);
  ASSERT_EQ(2u, files.size());

  // A damaged map: the merge cannot carry the segment's references, so it fails.
  damage(iw->dir, mapName);
  EXPECT_FALSE(forceMerge(helper).success);
  EXPECT_EQ(2u, helper.durableSegmentCount());
}

TEST_F(SourceStoreTest, damagedSourceFileStaysReferencedAndCostsOnlyItsDocs) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  auto files = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(2u, files.size());
  damage(iw->dir, files[0]);
  // Default thresholds would relocate both tiny files; the damaged one cannot be
  // verified, so the merge keeps referencing it instead of dropping its docs.
  ASSERT_TRUE(forceMerge(helper).success);
  auto after = sourceFileNames(*readDurableIndexInfo(iw->dir));
  EXPECT_TRUE(std::ranges::contains(after, files[0])) << files[0];
  auto got = sources(helper);
  ASSERT_EQ(3u, got.size());
  EXPECT_EQ("", got[0]);
  EXPECT_EQ("", got[1]);
  EXPECT_EQ(R"({"id":"c"})", got[2]);
}

TEST_F(SourceStoreTest, enabledFalseStopsCaptureAndReplaceAllKeepsTheEntry) {
  CollectionHelper helper;
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  enableSource(helper, [](Resource& r) { r.enabled = false; });
  EXPECT_FALSE(helper.collection().getSchema()->source.enabled);
  ASSERT_TRUE(helper.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a"})", ""}), sources(helper));

  // A replacement that says nothing about _source_ keeps the current entry.
  SchemaBuilder b;
  b.field("title_t").type = api::FieldDef::FieldClass::TEXT;
  auto replaced = b.replaceAll(helper.collection());
  EXPECT_FALSE(replaced->source.enabled);
  EXPECT_NE(std::string::npos, replaced->sourceDef_.find("_source_"));
  // One that names it wins.
  SchemaBuilder c;
  c.storedResource(Postings::SOURCE_RESOURCE);
  EXPECT_TRUE(c.replaceAll(helper.collection())->source.enabled);
}

TEST_F(SourceStoreTest, includesAndExcludesNarrowMapsToo) {
  CollectionHelper helper;
  enableSource(helper, [](Resource& r) {
    static const std::string_view patterns[] = {"secret_s"};
    r.excludes = patterns;
  });
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "secret_s", "k", "name_s", "n"), UpdateMessage::COMMIT).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a","name_s":"n"})"}), sources(helper));
  EXPECT_EQ(source::kFlagFiltered, firstRecordFlags(*helper.getIndexWriter()) & source::kFlagFiltered);
  // The dropped field is still indexed.
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("secret_s", "k").fields({"id"});
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(1u, req->getDocs().size());
}

TEST_F(SourceStoreTest, nonScalarIdFailsOnlyItsDocument) {
  CollectionHelper helper;
  enableSource(helper);
  auto result = helper.indexAll({flatdoc("id", vecs("x", "y")), flatdoc("id", "a")}, UpdateMessage::COMMIT);
  ASSERT_TRUE(result.success) << result.error_message;
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ(0, result.errors[0].index);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a"})"}), sources(helper));
}

TEST_F(SourceStoreTest, requestingSourceWithoutTheStoreIsAnError) {
  CollectionHelper helper;
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"_source"});
  req->execute();
  EXPECT_FALSE(req->ok());
  EXPECT_EQ("invalid_field", req->errorCode());
}

TEST_F(SourceStoreTest, overwriteThenMergeKeepsTheLiveDocsSources) {
  CollectionHelper helper;
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 1), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "n_i", 5), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "n_i", 2), UpdateMessage::COMMIT).success);  // overwrites a
  ASSERT_TRUE(helper.deleteById("b", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(forceMerge(helper).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a","n_i":2})"}), sources(helper));
}

// next_source_seq is durable only at commit, so a writer reopened after an
// uncommitted flush hands out that sequence number again. The new writer epoch
// keeps the name fresh, and the startup sweep removes the orphan.
TEST_F(SourceStoreTest, reopenAfterUncommittedFlushWritesFreshSourceNames) {
  LuxirNode node;  // its own node: the test closes the writer
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  auto committed = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(1u, committed.size());
  auto addSourced = [](IndexWriter& writer, const std::string& id, bool flush) {
    auto version = writer.stats(false).updateVersion + 1;
    auto& inverter = writer.obtainInverter(version);
    inverter.startDoc();
    inverter.getIndexHandler("id").index(inverter, id);
    inverter.addSource(id, R"({"id":")" + id + R"("})", version, source::kFlagMinifiedJson);
    inverter.finishDoc();
    writer.releaseInverter(inverter, flush);
  };
  addSourced(*iw, "b", true);
  iw->updateGraph->wait_for_all();
  auto onDisk = sourceFilesOnDisk(iw->dir);
  ASSERT_EQ(2u, onDisk.size());
  std::string orphan = onDisk[0] == committed[0] ? onDisk[1] : onDisk[0];
  iw->close();

  IndexWriter reopened(iw->snapshots);
  addSourced(reopened, "c", false);
  reopened.commit();
  auto after = sourceFileNames(*readDurableIndexInfo(iw->dir));
  ASSERT_EQ(2u, after.size());
  EXPECT_FALSE(std::ranges::contains(after, orphan));
  auto seqOf = [](const std::string& name) { return name.substr(0, name.find('.')); };
  EXPECT_TRUE(std::ranges::any_of(after, [&](const auto& name) { return seqOf(name) == seqOf(orphan); }));
  EXPECT_TRUE(waitGone(iw->dir, orphan));
}

TEST_F(SourceStoreTest, disableThenEnableCapturesOnlyWhileOn) {
  CollectionHelper helper;
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "a"), UpdateMessage::COMMIT).success);
  enableSource(helper, [](Resource& r) { r.enabled = false; });
  ASSERT_TRUE(helper.index(flatdoc("id", "b"), UpdateMessage::COMMIT).success);
  enableSource(helper);
  ASSERT_TRUE(helper.index(flatdoc("id", "c"), UpdateMessage::COMMIT).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a"})", "", R"({"id":"c"})"}), sources(helper));
}

TEST_F(SourceStoreTest, lz4SourcesSurviveAMerge) {
  CollectionHelper helper;
  enableSource(helper, [](Resource& r) { r.codec = Resource::Codec::LZ4; r.min_file_bytes = 0; });
  const std::string big(5000, 'x');
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title_t", big)}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(forceMerge(helper).success);
  EXPECT_EQ((std::vector<std::string>{R"({"id":"a","title_t":")" + big + R"("})", R"({"id":"b"})"}), sources(helper));
}

// A store trains a small dictionary from its first half MiB and a larger one
// each time a merge holds twice the sample, while files decode with their own.
TEST_F(SourceStoreTest, dictionaryGrowsWithTheStore) {
  CollectionHelper helper;
  auto iw = helper.getIndexWriter();
  enableSource(helper);
  auto format = helper.collection().getSchema()->source.dictionaryFormat();
  int next = 0;
  auto grow = [&](int docs) {
    std::vector<Doc> batch;
    for (int i = 0; i < docs; i++, next++) {
      batch.push_back(flatdoc("id", std::to_string(next), "body_t", scientificText(4000, next)));
    }
    EXPECT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
    EXPECT_TRUE(helper.index(flatdoc("id", "last"), UpdateMessage::COMMIT).success);
    EXPECT_TRUE(forceMerge(helper).success);
    auto dictionary = iw->storedDictionaries.lookup(Postings::SOURCE_RESOURCE, format);
    return dictionary ? dictionary->bytes().size() : 0;
  };
  EXPECT_EQ(0u, grow(60));  // 240 KB
  size_t first = grow(120);
  EXPECT_GT(first, 1024u);
  EXPECT_LT(first, 10000u);
  EXPECT_EQ(first, grow(20));
  EXPECT_GT(grow(300), first * 3 / 2);
  auto all = sources(helper);
  EXPECT_EQ((size_t)next + 1, all.size());
  EXPECT_EQ(0, std::ranges::count(all, std::string()));
}

TEST_F(SourceStoreTest, mergeTrainsADictionaryForLaterFilesAndARestartKeepsIt) {
  LuxirNode node;  // its own node: the test closes the writer
  CollectionHelper helper(node);
  auto iw = helper.getIndexWriter();
  // 1 KiB of capacity needs 100 KiB of source to train.
  enableSource(helper, [](Resource& r) { r.zstd_dictionary_bytes = 1024; });
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 100; i++) {
      docs.push_back(flatdoc("id", std::to_string(segment * 100 + i), "body_t", scientificText(800, segment * 100 + i)));
    }
    auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
    ASSERT_TRUE(result.success);
    ASSERT_TRUE(result.errors.empty()) << result.errors[0].error_message;
  }
  auto format = helper.collection().getSchema()->source.dictionaryFormat();
  EXPECT_EQ(nullptr, iw->storedDictionaries.lookup(Postings::SOURCE_RESOURCE, format));
  ASSERT_TRUE(forceMerge(helper).success);
  auto dictionary = iw->storedDictionaries.lookup(Postings::SOURCE_RESOURCE, format);
  ASSERT_NE(nullptr, dictionary);

  // The merge relocated the two small files into one compressed with the new
  // dictionary. A later flush uses it from 16 KiB of documents, where it earns
  // back the copy the file carries.
  auto newest = [&](size_t files) {
    auto names = sourceFileNames(*readDurableIndexInfo(iw->dir));
    EXPECT_EQ(files, names.size());
    auto bytes = iw->dir.readAll(names.back());
    auto file = source::FileReader::open(*bytes);
    std::vector<std::string> dictionaries;
    for (const auto& [id, dict] : file->dictionaries()) dictionaries.push_back(dict);
    return dictionaries;
  };
  std::vector<std::string> expected{std::string(dictionary->bytes())};
  EXPECT_EQ(expected, newest(1));
  ASSERT_TRUE(helper.index(flatdoc("id", "z", "body_t", scientificText(800, 7)), UpdateMessage::COMMIT).success);
  EXPECT_TRUE(newest(2).empty());
  std::vector<Doc> batch;
  for (int i = 0; i < 80; i++) batch.push_back(flatdoc("id", "y" + std::to_string(i), "body_t", scientificText(800, i)));
  ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  EXPECT_EQ(expected, newest(3));
  // body_t is served from the dictionary-compressed source.
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("id", "150").fields({"body_t"});
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  const auto* body = find(docs[0], "body_t");
  ASSERT_NE(nullptr, body);
  ASSERT_TRUE(std::holds_alternative<std::string>(*body));
  EXPECT_EQ(scientificText(800, 150), std::get<std::string>(*body));

  iw->close();
  IndexWriter reopened(iw->snapshots);
  // Opening reads no data; the first merge recovers the dictionary.
  EXPECT_EQ(nullptr, reopened.storedDictionaries.lookup(Postings::SOURCE_RESOURCE, format));
  reopened.recoverSourceDictionary();
  auto restored = reopened.storedDictionaries.lookup(Postings::SOURCE_RESOURCE, format);
  ASSERT_NE(nullptr, restored);
  EXPECT_EQ(dictionary->bytes(), restored->bytes());
}

TEST_F(SourceStoreTest, schemaRejectsMisuse) {
  auto rejects = [](const std::function<void(SchemaBuilder&)>& define) {
    SchemaBuilder b;
    define(b);
    EXPECT_THROW(b.build(), SchemaError);
  };
  rejects([](SchemaBuilder& b) { b.storedResource("_source_").stored_copy = false; });
  rejects([](SchemaBuilder& b) {
    b.storedResource("_source_");
    b.templ("_source_").type = api::FieldDef::FieldClass::TEXT;
  });
  rejects([](SchemaBuilder& b) { b.storedResource("_source_").layout = Resource::Layout::INLINE; });
  rejects([](SchemaBuilder& b) { b.storedResource("_stored_").layout = Resource::Layout::SEPARATED; });
  rejects([](SchemaBuilder& b) { b.storedResource("_stored_").enabled = false; });
  rejects([](SchemaBuilder& b) { b.storedResource("_stored_").max_files = 4; });
  rejects([](SchemaBuilder& b) {
    auto& r = b.storedResource("_source_");
    r.codec = api::StoredResourceDef_::Codec::LZ4;
    r.zstd_dictionary = true;
  });
  rejects([](SchemaBuilder& b) { b.field("_source_").type = api::FieldDef::FieldClass::TEXT; });
  rejects([](SchemaBuilder& b) { b.storedResource("_source_").max_files = 0; });
  rejects([](SchemaBuilder& b) { b.storedResource("_source_").min_live_ratio = 0.0; });
  rejects([](SchemaBuilder& b) {
    static const std::string_view in[] = {"a"}, out[] = {"b"};
    auto& r = b.storedResource("_source_");
    r.includes = in;
    r.excludes = out;
  });
  rejects([](SchemaBuilder& b) {
    b.storedResource("_source_");
    auto& f = b.field("body_t");
    f.type = api::FieldDef::FieldClass::TEXT;
    f.stored = true;
    f.stored_resource = "_source_";
  });
  // Accepted: the defaults, lz4, and a block doc cap.
  SchemaBuilder ok;
  auto& r = ok.storedResource("_source_");
  r.codec = Resource::Codec::LZ4;
  r.max_docs_per_chunk = 8;
  auto schema = ok.build();
  EXPECT_TRUE(schema->source.enabled);
  EXPECT_EQ(source::Codec::LZ4, schema->source.codec);
  EXPECT_EQ(8u, schema->source.maxDocsPerBlock);
  EXPECT_EQ(nullptr, schema->getFieldTypePtr("_source_"));
}

}  // namespace luxir::test
