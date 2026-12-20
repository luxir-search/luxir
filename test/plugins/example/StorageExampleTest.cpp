// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include <gtest/gtest.h>
#include <chrono>
#include <filesystem>
#include <future>
#include <set>
#include <unistd.h>

#include <atomic>
#include <functional>
#include <thread>

#include "CountingStorage.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/index/LiveDocsWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/plugin/Registries.h"
#include "luxir/reader/OwnershipShape.h"
#include "luxir/search/ProtobufSearchParser.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/server/HttpServer.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/CorruptionMarker.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/Signal.h"
#include "luxir/util/luxir_util.h"
#include "luxir/store/CheckedDirFactory.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/GatedStorage.h"
#include "test/LocalReq.h"
#include "test/HttpReq.h"
#include "test/LuxirTest.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using luxir::example::CountingLayer;
using luxir::example::CountingRamBackend;

class StorageExampleTest : public LuxirTest {
protected:
  void expectDeferredBinding(CollectionHelper& collection, std::string_view json) {
    auto writer = collection.getIndexWriter();
    auto snapshot = *writer->snapshots.snapshot();
    snapshot.openCores.clear();
    auto counters = std::make_shared<StrictStorageCounters>();
    StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counters, StrictWholeFiles::DENY);
    auto req = localReq(collection.getSearchEngine());
    req->reader = std::make_shared<IndexReader>(dir, snapshot);
    req->schema = req->reader->schema();
    ReadFrameBinding binding({&req->readScope, &req->control});
    ASSERT_TRUE(api::read_json(req->rawRequest(), json, req->mr));

    auto asks = [&] { return counters->totalChecks(); };
    auto before = asks();
    auto* root = ProtobufSearchParser(*req).parse();
    EXPECT_EQ(before, asks());
    req->materialize();
    EXPECT_GT(asks(), before);
    root->init();
  }
};

namespace {

// Holds the first thread that emits `signal` once `when` holds, until the shard has been probed,
// as a read of a slow object holds a search. Destroy it only after the request
// that emits the signal has finished.
class StalledSignal {
  std::promise<void> reached, released;
  std::shared_future<void> releasedFuture = released.get_future().share();
  std::atomic<bool> first{true};

public:
  explicit StalledSignal(std::string_view signal, std::function<bool()> when = [] { return true; }) {
    Signal::listen(signal, [this, when = std::move(when)](void*, void*, void*) -> void* {
      if (when() && first.exchange(false)) {
        reached.set_value();
        releasedFuture.wait();
      }
      return nullptr;
    });
  }

  bool awaitStall() { return reached.get_future().wait_for(std::chrono::seconds(60)) == std::future_status::ready; }
  void release() { released.set_value(); }

  // While a thread is stalled, the server's only shard must still answer.
  void expectShardAnswers(int port) {
    ASSERT_TRUE(awaitStall());
    auto health = std::async(std::launch::async, [port] { return httpRequest(port, http::verb::get, "/health"); });
    bool answered = health.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
    release();
    EXPECT_TRUE(answered);
    EXPECT_EQ(200, health.get().result_int());
  }
};

LuxirConfig remoteConfig(int slots = 0) {
  LuxirConfig config;
  config.store.layers = {"remote"};
  config.search.max_running_remote = slots;
  return config;
}

std::future<http::response<http::string_body>> searchAsync(int port, std::string body) {
  return std::async(std::launch::async, [port, body = std::move(body)] {
    return httpRequest(port, http::verb::post, "/collections/main/_search", body);
  });
}

// The JSON body without whitespace, as _stats pretty-prints.
std::string compact(std::string body) {
  std::erase_if(body, [](char c) { return c == ' ' || c == '\n'; });
  return body;
}

bool eventually(const std::function<bool()>& condition) {
  for (int i = 0; i < 6000 && !condition(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  return condition();
}

}  // namespace

TEST_F(StorageExampleTest, remoteCollectionSearchLeavesTheShard) {
  LuxirNode node(remoteConfig());
  HttpServer server(node, 1, 0);
  server.start();
  auto update = httpRequest(server.getPort(), http::verb::post, "/collections/main/_update",
      R"({"docs":[{"id":"a"},{"id":"b"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();

  for (std::string lane : {"0", "1", "-1", "-2"}) {
    SCOPED_TRACE(lane);
    StalledSignal stalled("searchRootChildStart");
    auto search = std::async(std::launch::async, [&] {
      return httpRequest(server.getPort(), http::verb::post, "/collections/main/_search",
                         R"({"query":{"all":true},"max_parallel":)" + lane + "}");
    });
    stalled.expectShardAnswers(server.getPort());
    auto response = search.get();
    EXPECT_EQ(200, response.result_int()) << response.body();
    EXPECT_NE(std::string::npos, response.body().find(R"("id":"b")")) << response.body();
  }
  server.shutdown();
}

// Production resumed after backpressure stays off the shard too. Only a
// parallel emitter emits this signal; once a batch has paused, the next one to
// emit it is a resumed one.
TEST_F(StorageExampleTest, remoteCollectionResumesProductionOffTheShard) {
  LuxirNode node(remoteConfig());
  CollectionHelper helper(node, "main");
  std::vector<Doc> docs;
  for (int i = 0; i < 2000; i++) docs.push_back(flatdoc("id", "d" + std::to_string(i), "pad_s", std::string(400, 'x')));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  HttpServer server(node, 1, 0, /*streamBufferBytes=*/4096);
  server.start();

  int64_t pausesBefore = streamPauseCount.load();
  StalledSignal stalled("emitDocsColumnsWait", [&] { return streamPauseCount.load() > pausesBefore; });
  auto search = std::async(std::launch::async, [&] {
    return httpRequest(server.getPort(), http::verb::post, "/collections/main/_search",
                       R"({"query":{"all":true},"limit":-1,"batch_size":100,"max_parallel":-1,"fields":["id","pad_s"]})");
  });
  stalled.expectShardAnswers(server.getPort());
  auto response = search.get();
  EXPECT_EQ(200, response.result_int());
  size_t count = 0;
  for (size_t pos = 0; (pos = response.body().find(R"("id":"d)", pos)) != std::string::npos; pos++) count++;
  EXPECT_EQ(2000u, count);
  server.shutdown();
}

// With one remote slot, a second search of a remote collection waits without
// starting until the first finishes, and both succeed.
TEST_F(StorageExampleTest, remoteSearchesQueueForASlot) {
  LuxirNode node(remoteConfig(1));
  HttpServer server(node, 1, 0);
  server.start();
  int port = server.getPort();
  auto update = httpRequest(port, http::verb::post, "/collections/main/_update", R"({"docs":[{"id":"a"}],"commit":{}})");
  ASSERT_EQ(200, update.result_int()) << update.body();
  auto& engine = node.getSearchEngine();
  {
    StalledSignal stalled("searchRootChildStart");
    auto first = searchAsync(port, R"({"query":{"all":true}})");
    ASSERT_TRUE(stalled.awaitStall());
    auto second = searchAsync(port, R"({"query":{"all":true},"max_parallel":-1})");
    EXPECT_TRUE(eventually([&] { return engine.getAdmission().snapshot().queued == 1; }));
    auto stats = engine.getAdmission().snapshot();
    EXPECT_EQ(1u, stats.running);
    EXPECT_EQ(1u, stats.admitted);
    auto nodeStats = compact(httpRequest(port, http::verb::get, "/_stats").body());
    EXPECT_NE(std::string::npos, nodeStats.find(R"("queued":1)")) << nodeStats;
    stalled.release();
    EXPECT_EQ(200, first.get().result_int());
    EXPECT_EQ(200, second.get().result_int());
  }
  auto stats = engine.getAdmission().snapshot();
  EXPECT_EQ(0u, stats.running);
  EXPECT_EQ(0u, stats.queued);
  EXPECT_EQ(2u, stats.admitted);
  EXPECT_EQ(1u, stats.waited);
  EXPECT_GT(stats.waitNanos, 0u);
  server.shutdown();
}

TEST_F(StorageExampleTest, failedRemoteSearchFreesItsSlot) {
  LuxirNode node(remoteConfig(1));
  CollectionHelper helper(node, "main");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a")}, UpdateMessage::COMMIT).success);
  HttpServer server(node, 1, 0);
  server.start();
  // Rejected while preparing, on the worker that holds the slot.
  auto failed = searchAsync(server.getPort(), R"({"query":{"all":true},"max_parallel":2})").get();
  EXPECT_EQ(400, failed.result_int()) << failed.body();
  EXPECT_EQ(0u, node.getSearchEngine().getAdmission().snapshot().running);
  auto next = searchAsync(server.getPort(), R"({"query":{"all":true}})").get();
  EXPECT_EQ(200, next.result_int()) << next.body();
  server.shutdown();
}

TEST_F(StorageExampleTest, nodeRunsOnPluginBackendAndLayer) {
  LuxirConfig config;
  config.store.backend = "counting_ram";
  config.store.layers = {"counting"};
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
  auto incarnation = node.collections().catalog().current("main");
  ASSERT_TRUE(incarnation);
  auto label = "t/t0/i/" + *incarnation;
  auto* backend = node.collections().storage().find<CountingRamBackend>();
  auto* layer = node.collections().storage().find<CountingLayer>();
  ASSERT_NE(nullptr, backend);
  ASSERT_NE(nullptr, layer);
  EXPECT_GT(backend->counters->count("open", label), 0u);
  EXPECT_GT(layer->counters->count("create", label), 0u);
  EXPECT_GT(layer->counters->count("open"), 0u);
  EXPECT_NE(node.collections().storage().describe().find("counting(counting_ram)"), std::string::npos);
}

TEST_F(StorageExampleTest, cacheLayerUsesPluginSourcesThroughTheCheckedWrapper) {
  LuxirConfig config;
  config.store.backend = "counting_ram";
  config.store.layers = {"counting", "cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  config.store.checked_dir.sync = "throw";
  LuxirNode node(config, LuxirNode::Mode::PULL);
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.index(flatdoc("id", "a", "text_w", "needle"), UpdateMessage::COMMIT).success);
  auto req = localReq(node.getSearchEngine());
  req->topDocs("q").matchQuery("text_w", "needle").withStats();
  req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(req->readPinnedPeak(), 0u);
  EXPECT_STREQ("headroom", req->readScope.protection());
  auto& factory = node.collections().storage();
  EXPECT_GT(factory.find<CountingLayer>()->counters->count("open"), 0u);
  EXPECT_GT(factory.find<CacheDirFactory>()->cacheStorage()->engine()->stats().fetches, 0u);
  EXPECT_TRUE(factory.exclusive());
}

TEST_F(StorageExampleTest, nodeIndexesMergesAndSearchesOnStrictRam) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  ASSERT_TRUE(h.index(flatdoc("id", "a", "cat_s", "red"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "b", "cat_s", "red"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.index(flatdoc("id", "c", "cat_s", "blue"), UpdateMessage::COMMIT).success);
  ASSERT_GT(writer->snapshots.readers.getReader()->segments().size(), 1u);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(h.submit(merge.commit(true, 1)).success);
  EXPECT_EQ(1u, writer->snapshots.readers.getReader()->segments().size());

  auto req = localReq(h.getSearchEngine());
  req->collection("main").topDocs().matchQuery("cat_s", "red").countLimit(-1);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());

  auto* layer = node.collections().storage().find<StrictLayer>();
  ASSERT_NE(nullptr, layer);
  auto snapshot = writer->snapshots.snapshot();
  EXPECT_FALSE(std::ranges::any_of(snapshot->files, [&](const auto& file) {
    return Manifest::segmentDataFile(file.name) && layer->counters->fileStats(file.name).wholeFileAccesses > 0;
  }));
}

TEST_F(StorageExampleTest, ordinalMapsBindAfterLogicalPlanning) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.indexAll({flatdoc("id", "a", "cat_s", "red"),
      flatdoc("id", "b", "cat_s", "blue")}, UpdateMessage::COMMIT).success);
  expectDeferredBinding(collection,
      R"json({"ops":{"q":{"top_docs":{"collapse":"cat_s","limit":1,"count_limit":-1}}}})json");
  expectDeferredBinding(collection, R"json({"ops":{"q":{"top_docs":{"limit":0,"ops":{
    "cat":{"field_facet":{"field":"cat_s","limit":1,"selected":["red"],
          "term_filter":{"include":["blue"]},"count_distinct":"id"}}}}}}})json");
}

TEST_F(StorageExampleTest, mergedReaderAcquiresOnlyOpenedParts) {
  LuxirConfig config;
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["freqs"] = std::make_shared<TextFieldType>("freqs", FieldType::INDEX_DOCS_FREQS, "whitespace");
  schema->fieldTypeMap["blob"] = std::make_shared<StrFieldType>("blob", FieldType::COLUMN_STORED);
  h.collection().setSchema(schema);
  auto writer = h.getIndexWriter();
  std::string blob(PostingsWriter::RAM_SPILL_BYTES + 1, 'x');
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(h.indexAll({flatdoc("id", std::to_string(2 * i), "freqs", "needle needle", "body_w", "needle needle",
                                    "blob", blob),
                            flatdoc("id", std::to_string(2 * i + 1), "freqs", "needle", "body_w", "needle")},
                           UpdateMessage::COMMIT).success);
  }
  ASSERT_EQ(2u, h.durableSegmentCount());
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(h.submit(merge.commit(true, 1)).success);
  auto info = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, info->segments.size());
  const auto& segment = info->segments.front();
  ASSERT_GT(segment.files.size(), 1u);

  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto segmentName = Postings::segmentKey(segment.seg_id, segment.creator_epoch);
  auto range = catalogRangeFromManifest(segment.catalog);
  auto source = SegmentCore::source(segment.seg_id, segment.creator_epoch, range, segment.max_doc, snapshot.files);
  auto primary = writer->dir.openFile(Postings::getIndexFileName(segmentName, 0));
  OperationReadScope catalogBytesReads;
  auto catalogBytes = catalogBytesReads.scope.pin(ReadPart(*primary, range.offset, range.length, PartKind::CATALOG).whole());
  auto catalog = SegmentCatalog::decode(
      SegmentCatalog::readDirectory(catalogBytes, range, primary->size()), source.files, {});

  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counters, StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(dir, snapshot);
  auto& postings = reader->segments().front().postingsReader();
  std::map<uint32_t, std::set<std::pair<uint64_t, uint64_t>>> expected, metadata;
  auto expectPart = [&](field_parts::Slice slice, bool metadataPart = false) {
    if (!slice.bytes) return;
    ASSERT_TRUE(slice);
    expected[slice.location.filenum()].emplace(slice.location.offset(), slice.bytes);
    if (metadataPart) metadata[slice.location.filenum()].emplace(slice.location.offset(), slice.bytes);
  };
  auto check = [&] {
    postings.core().forEachBaseFile([&](uint32_t number, uint64_t) {
      auto name = Postings::getIndexFileName(segmentName, number);
      auto stats = counters->fileStats(name);
      EXPECT_EQ(0u, stats.wholeFileAccesses) << name;
      EXPECT_EQ(0u, stats.sizeRequests) << name;  // the manifest records every size
      EXPECT_EQ(expected[number], stats.parts) << name;
      EXPECT_EQ(metadata[number], stats.metadataParts) << name;
    });
  };
  // A hashed, cached open acquires only the catalog.
  expectPart({{0, range.offset}, range.length}, true);
  check();
  auto asks = [&] { return counters->totalChecks(); };

  for (auto field : {"freqs", "body_w"}) {
    const auto* record = postings.fieldInfo(field);
    ASSERT_TRUE(record && record->terms());
    const auto& terms = *record->terms();
    ASSERT_EQ(1u, terms.runs.size());
    auto offsets = record->termBlockOffsets();
    expectPart(terms.dictionaryBlocks());
    expectPart(offsets, true);
    expectPart(record->termTrie(), true);
    expectPart(terms.runs.front().docs);
    expectPart(record->normsValues(postings.maxDoc()));
    // Ordinary terms request docs and norms; physical positions remain unopened.
    for (int i = 0; i < 2; ++i) {
      auto before = asks();
      auto reads = counters->sourceReads();
      auto req = localReq(h.getSearchEngine());
      req->topDocs().matchQuery(field, "needle").fields({"_score_"}).withStats();
      req->execute(reader);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(4, req->getMatchCount());
      check();
      if (i) { EXPECT_GT(asks(), before); EXPECT_EQ(reads, counters->sourceReads()); }
    }
  }

  // The first query that returns versions acquires the version runs, once.
  expectPart(catalog.versionRuns().slice, true);
  for (int i = 0; i < 2; ++i) {
    auto before = asks();
    auto reads = counters->sourceReads();
    auto req = localReq(h.getSearchEngine());
    req->topDocs().matchQuery("freqs", "needle").fields({"_version_"});
    req->execute(reader);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    check();
    if (i) { EXPECT_GT(asks(), before); EXPECT_EQ(reads, counters->sourceReads()); }
  }
}

namespace {

LuxirConfig deleteCostConfig(bool bloom) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  config.store.options = {{"strict", {{"whole_segment_files", "deny"}}}};
  config.index.id_filter = bloom ? "bloom" : "none";
  config.index.merge_factor = 1000;
  return config;
}

struct DeleteCostIndex {
  LuxirNode node;
  CollectionHelper h;
  std::shared_ptr<IndexWriter> writer;
  StrictStorageCounters& counters;

  explicit DeleteCostIndex(bool bloom = true)
      : node(deleteCostConfig(bloom)), h(node), writer(h.getIndexWriter()),
        counters(*node.collections().storage().find<StrictLayer>()->counters) {
    node.getIndexRamBudget().setTotalBytes(0);  // Only the measured commit applies deletes.
  }

  // One base file per segment, distinct bounds with a gap for a filter miss.
  void seed(int count) {
    for (int i = 0; i < count; ++i) {
      auto prefix = std::to_string(i);
      ASSERT_TRUE(h.indexAll({flatdoc("id", prefix + "a"), flatdoc("id", prefix + "z")},
                             UpdateMessage::COMMIT).success);
    }
    ASSERT_EQ((size_t)count, writer->snapshots.readers.getReader()->segments().size());
  }

  static std::string baseFile(const Segment& seg) {
    return Postings::getIndexFileName(seg.segmentCore().segmentName(), 0);
  }
};

} // namespace

TEST_F(StorageExampleTest, idLookupPrefetchColdAndWarm) {
  for (int count : {2, 6}) {
    DeleteCostIndex index;
    ASSERT_NO_FATAL_FAILURE(index.seed(count));
    auto reader = index.writer->snapshots.readers.getReader();
    int targets = count / 2;
    std::vector<Doc> updates;
    for (int i = 0; i < targets; ++i) updates.push_back(flatdoc("id", std::to_string(i) + "a"));
    updates.push_back(flatdoc("id", std::to_string(count - 1) + "m"));

    std::map<std::string, StrictStorageCounters::FileStats> before;
    std::map<std::string, field_parts::Slice> versions;
    for (const auto& seg : reader->segments()) {
      auto name = index.baseFile(seg);
      before[name] = index.counters.fileStats(name);
      versions[name] = seg.segmentCore().versionRunsPart();
    }
    ASSERT_TRUE(index.h.indexAll(updates, UpdateMessage::COMMIT).success);
    EXPECT_EQ(2 * count + 1, index.writer->snapshots.readers.getReader()->liveDocs());
    for (const auto& seg : reader->segments()) {
      const auto* field = seg.postingsReader().fieldInfo("id");
      auto name = index.baseFile(seg);
      SCOPED_TRACE(name);
      auto after = index.counters.fileStats(name);
      auto& was = before.at(name);
      int i = std::string_view(field->dictionaryBounds()->lower).front() - '0';
      uint64_t expectedRanges = 0;
      auto expectPart = [&](field_parts::Slice part, bool metadataPart) {
        if (!part.bytes) return;
        ASSERT_TRUE(part);
        auto key = std::pair(part.location.offset(), part.bytes);
        EXPECT_FALSE(was.parts.contains(key));
        EXPECT_TRUE(after.parts.contains(key));
        EXPECT_EQ(metadataPart, after.metadataParts.contains(key));
        ++expectedRanges;
      };
      if (i < targets || i == count - 1) expectPart(field->idFilter(), true);
      if (i < targets) {
        expectPart(field->termBlockOffsets(), true);
        expectPart(field->termTrie(), true);
        expectPart(field->terms()->dictionaryBlocks(), false);
        expectPart(versions.at(name), true);
      }
      EXPECT_EQ(expectedRanges, after.parts.size() - was.parts.size());
      was = std::move(after);
    }
    updates.clear();
    for (int i = 0; i < targets; ++i) updates.push_back(flatdoc("id", std::to_string(i) + "z"));
    ASSERT_TRUE(index.h.indexAll(updates, UpdateMessage::COMMIT).success);
    for (const auto& [name, was] : before) EXPECT_EQ(was.parts, index.counters.fileStats(name).parts);
    EXPECT_EQ(2 * count + 1, index.writer->snapshots.readers.getReader()->liveDocs());
  }
}

TEST_F(StorageExampleTest, idLookupPrefetchIssuesEachPhaseAcrossSegments) {
  for (bool filters : {true, false}) {
    DeleteCostIndex index(filters);
    ASSERT_NO_FATAL_FAILURE(index.seed(2));
    std::vector<std::set<const cache::FileState*>> frontiers;
    index.counters.observeRounds([&](std::span<const cache::CacheRead> asks) {
      if (asks.empty()) return;
      bool planning = std::ranges::any_of(asks, [](const auto& ask) {
        return ask.kind == PartKind::ID_FILTER || ask.kind == PartKind::TERM_BLOCKS;
      });
      if (!planning) return;
      auto& files = frontiers.emplace_back();
      for (const auto& ask : asks) files.insert(ask.file.get());
    });
    auto clear = scope_guard([&] { index.counters.observeRounds({}); });
    ASSERT_TRUE(index.h.deleteByIds({"0a", "1a"}, UpdateMessage::COMMIT).success);
    ASSERT_EQ(filters ? 2u : 1u, frontiers.size());
    // Each frontier is one submitted round containing both segments before any wait.
    for (const auto& files : frontiers) EXPECT_EQ(2u, files.size());
    EXPECT_EQ((std::vector<std::string>{"0z", "1z"}), allIds(index.h));
  }
}

TEST_F(StorageExampleTest, idLookupPrefetchFailedBatchRetriesOnUse) {
  for (bool filters : {true, false}) {
    DeleteCostIndex index(filters);
    ASSERT_NO_FATAL_FAILURE(index.seed(2));
    auto reader = index.writer->snapshots.readers.getReader();
    std::map<std::string, StrictStorageCounters::FileStats> before;
    for (const auto& seg : reader->segments()) before[index.baseFile(seg)] = index.counters.fileStats(index.baseFile(seg));
    int failed = 0;
    index.counters.observeRounds([&](std::span<const cache::CacheRead> asks) {
      if (failed || asks.empty()) return;
      if (asks.front().kind == (filters ? PartKind::ID_FILTER : PartKind::TERM_TRIE)) {
        ++failed;
        throw FileIOException("injected speculative round failure");
      }
    });
    auto clear = scope_guard([&] { index.counters.observeRounds({}); });
    ASSERT_TRUE(index.h.deleteByIds({"0a", "1a"}, UpdateMessage::COMMIT).success);
    EXPECT_EQ(1, failed);
    for (const auto& [name, was] : before) EXPECT_GT(index.counters.fileStats(name).checks, was.checks);
    EXPECT_EQ((std::vector<std::string>{"0z", "1z"}), allIds(index.h));
  }
}

TEST_F(StorageExampleTest, idLookupPrefetchUnpublishedLiveDocsOnDemand) {
  DeleteCostIndex index;
  ASSERT_TRUE(index.h.indexAll({flatdoc("id", "a"), flatdoc("id", "b"), flatdoc("id", "keep")},
                               UpdateMessage::COMMIT).success);
  auto reader = index.writer->snapshots.readers.getReader();
  const auto& published = reader->segments().front();
  {
    // Leave a writer generation newer than the reader by failing before publication.
    Signal::listen("commitDataSync", [](void*, void*, void*) -> void* { throw std::runtime_error("test sync failure"); });
    auto cleanup = scope_guard([] { Signal::unlisten("commitDataSync"); });
    ExpectLog quiet("test sync failure");
    ASSERT_FALSE(index.h.deleteById("a", UpdateMessage::COMMIT).success);
  }
  const auto& seg = *index.writer->segInfos.at(published.segInfo.seg_id);
  ASSERT_GT(seg.liveGen, published.segInfo.live_gen);
  ASSERT_TRUE(seg.liveFile);
  auto live = seg.liveFile->name;
  auto before = index.counters.fileStats(live);
  auto base = index.baseFile(published);
  auto baseBefore = index.counters.fileStats(base);
  ASSERT_TRUE(index.h.deleteById("b", UpdateMessage::COMMIT).success);
  auto after = index.counters.fileStats(live);
  EXPECT_EQ(before.checks + 2, after.checks); // Validate the file, then retain only the dense bitmap.
  EXPECT_EQ(baseBefore.parts, index.counters.fileStats(base).parts);
  EXPECT_EQ((std::vector<std::string>{"keep"}), allIds(index.h));
}

// Hashed cached opens check the catalogs. First use checks the version runs.
// SegmentResourceTest gates real source fills to check the shared open frontier and failure draining.
TEST_F(StorageExampleTest, snapshotOpenChecksOnlyCatalogs) {
  LuxirConfig config;
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  for (int i = 0; i < 2; ++i) {
    ASSERT_TRUE(h.indexAll({flatdoc("id", std::to_string(i), "body_w", "needle")}, UpdateMessage::COMMIT).success);
  }
  // A vector larger than a stream's RAM buffer spills to a second file.
  std::vector<float> large(PostingsWriter::RAM_SPILL_BYTES / sizeof(float) + 1, 1.0f);
  ASSERT_TRUE(h.indexAll({flatdoc("id", "large", "vec_v", large)}, UpdateMessage::COMMIT).success);
  auto info = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(3u, info->segments.size());
  std::vector<std::string> dataFiles;
  for (const auto& segment : info->segments) {
    for (const auto& file : segment.files) {
      if (Manifest::segmentDataFile(file.name)) dataFiles.emplace_back(file.name);
    }
  }
  ASSERT_GT(dataFiles.size(), info->segments.size());
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();

  auto counters = std::make_shared<StrictStorageCounters>();
  auto strict = std::make_shared<StrictDirectory>(std::shared_ptr<Directory>(writer, &writer->dir), counters,
                                                  StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(*strict, snapshot);
  ASSERT_EQ(3u, reader->segments().size());
  for (const auto& name : dataFiles) {
    auto stats = counters->fileStats(name);
    EXPECT_FALSE(stats.metadataParts.contains({0, Postings::LUXIR_HEADER.size()})) << name;
  }
  for (const auto& segment : info->segments) {
    auto name = Postings::getIndexFileName(Postings::segmentKey(segment.seg_id, segment.creator_epoch), 0);
    auto range = catalogRangeFromManifest(segment.catalog);
    EXPECT_TRUE(counters->fileStats(name).metadataParts.contains({range.offset, range.length})) << name;
  }
  // Each catalog is checked in the transient round and again for its persistent owner.
  auto checks = 2 * info->segments.size();
  EXPECT_EQ(checks, counters->totalChecks());
  reader->segments().front().segmentCore().versionRuns();
  EXPECT_EQ(checks + 1, counters->totalChecks());

  // A batch keeps its successful coverage in the operation, including overlapping asks.
  auto& core = reader->segments().front().postingsReader().core();
  auto sourceReads = counters->sourceReads();
  field_parts::Slice parts[] = {{{0, 0}, 2}, {{0, 2}, 3}, {{0, 0}, 2}};
  OperationReadScope reads;
  ReadRound round(reads.scope);
  for (auto part : parts) round.require(core.part(part, PartKind::HEADER).whole());
  round.submit();
  round.wait();
  for (size_t i = 0; i < std::size(parts); ++i) ASSERT_TRUE(round.ok(i));
  round.adopt();
  auto bytes = reads.scope.pin(core.part(parts[1], PartKind::HEADER).whole());
  EXPECT_EQ(Postings::LUXIR_HEADER.substr(2, 3), std::string_view(bytes.data(), bytes.size()));
  EXPECT_EQ(round.view(0).data(), reads.scope.pin(core.part(parts[2], PartKind::HEADER).whole()).data());
  EXPECT_EQ(sourceReads, counters->sourceReads());
}

// The canonical query shapes read parts, never whole segment files, need no
// size requests, and acquire the catalog, points directories and numeric
// column indexes as metadata.
TEST_F(StorageExampleTest, canonicalQueriesRunWithWholeSegmentFilesDenied) {
  LuxirConfig config;
  config.store.layers = {"strict"};
  config.store.options = {{"strict", {{"whole_segment_files", "deny"}}}};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  for (int batch = 0; batch < 2; batch++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 100; i++) {
      int n = batch * 100 + i;
      docs.push_back(flatdoc("id", "d" + std::to_string(n), "body_t", "alpha beta w" + std::to_string(n % 13),
                             "c_s", "c" + std::to_string(n % 5), "n_i", (int64_t)(n % 31), "t_dt", (int64_t)n * 1000));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto run = [&](auto&& build, int64_t expected) {
    auto req = localReq(h.getSearchEngine());
    build(req->collection("main"));
    req->execute();
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    if (expected >= 0) {
      EXPECT_EQ(expected, req->getMatchCount());
    }
  };
  run([](auto& r) { r.topDocs().matchQuery("c_s", "c1").countLimit(); }, 40);
  run([](auto& r) { r.topDocs().matchQuery("body_t", "alpha").withStats().fields({"id", "n_i", "c_s"}); }, 200);
  run([](auto& r) { r.topDocs().phraseText("body_t", "alpha beta").countLimit(); }, 200);
  run([](auto& r) { r.topDocs().prefixQuery("body_t", "w1").countLimit(); }, -1);
  run([](auto& r) { r.topDocs().exprQuery("n_i:[3 TO 5]").countLimit(); }, -1);
  run([](auto& r) { r.topDocs().existsQuery("n_i").countLimit(); }, 200);
  for (auto when : {"1970-01-01T00:00:05Z", "1970-01-01T00:02:30Z"}) {  // one per segment
    run([&](auto& r) { r.topDocs().matchQuery("t_dt", when).countLimit(); }, 1);
  }
  run([](auto& r) { r.facet("f", "c_s"); r.avg("a", "n_i"); r.topDocs().allQuery().countLimit(); }, 200);

  auto* layer = node.collections().storage().find<StrictLayer>();
  ASSERT_NE(nullptr, layer);
  for (const auto& file : h.getIndexWriter()->snapshots.snapshot()->files) {
    if (Manifest::segmentDataFile(file.name)) {
      EXPECT_EQ(0u, layer->counters->fileStats(file.name).wholeFileAccesses) << file.name;
      EXPECT_EQ(0u, layer->counters->fileStats(file.name).sizeRequests) << file.name;
    }
  }
  auto info = readDurableIndexInfo(h.getIndexWriter()->dir);
  ASSERT_EQ(2u, info->segments.size());
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  for (const auto& segment : info->segments) {
    auto key = Postings::segmentKey(segment.seg_id, segment.creator_epoch);
    auto expectMetadata = [&](field_parts::Slice part) {
      ASSERT_TRUE(part);
      auto name = Postings::getIndexFileName(key, part.location.filenum());
      EXPECT_TRUE(layer->counters->fileStats(name).metadataParts.contains({part.location.offset(), part.bytes}))
          << name << " @" << part.location.offset();
    };
    expectMetadata({{Postings::PRIMARY_FILE, segment.catalog.offset}, segment.catalog.length});
    auto found = std::ranges::find_if(reader->segments(), [&](const auto& open) {
      return open.postingsReader().core().id() == segment.seg_id;
    });
    ASSERT_NE(reader->segments().end(), found);
    const auto* number = found->postingsReader().fieldInfo("n_i");
    const auto* date = found->postingsReader().fieldInfo("t_dt");
    ASSERT_TRUE(number && number->numberColumn() && date);
    expectMetadata(number->numberColumn()->index());
    expectMetadata(date->pointsDirectory());
  }
}

TEST_F(StorageExampleTest, ownershipBindsAfterLogicalPlanning) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","items_nested":[{},{}]})", arena));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  expectDeferredBinding(collection, R"json({"ops":{"q":{"top_docs":{"limit":0,"count_limit":-1,
    "query":{"to_parent":{"path":"items_nested","query":{"all":true}}}}}}})json");
  expectDeferredBinding(collection, R"json({"ops":{"q":{"domain":{"to":"items_nested"},
    "top_docs":{"limit":0,"count_limit":-1}}}})json");
}

TEST_F(StorageExampleTest, nestedReaderOpensWithWholeSegmentFilesDenied) {
  LuxirConfig config;
  config.store.layers = {"strict"};
  config.store.options = {{"strict", {{"whole_segment_files", "deny"}}}};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","items_nested":[{},{}]})", arena));
  });
  ASSERT_TRUE(h.submit(input.commit()).success);
  auto reader = std::make_shared<IndexReader>(h.getIndexWriter()->dir);
  ASSERT_EQ(1u, reader->segments().size());
  const auto* shape = reader->segments().front().postingsReader().core().ownership("items_nested");
  ASSERT_TRUE(shape);
  EXPECT_EQ(2, shape->childCount());
}

// A first use whose read fails fails only that use: nothing is kept from it,
// so the next use reads again and succeeds.
TEST_F(StorageExampleTest, failedFirstUseIsRetried) {
  LuxirConfig config;
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","items_nested":[{},{}]})", arena));
  });
  ASSERT_TRUE(h.submit(input.commit()).success);
  auto writer = h.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counters, StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(dir, snapshot);
  auto& core = reader->segments().front().segmentCore();

  counters->failNextRounds(1);
  EXPECT_THROW(core.versionRuns(), FileIOException);
  EXPECT_EQ(1u, core.versionRuns().runs().size());
  counters->failNextRounds(1);
  EXPECT_THROW(core.ownership("items_nested"), FileIOException);
  ASSERT_TRUE(core.ownership("items_nested"));
  EXPECT_EQ(2, core.ownership("items_nested")->childCount());
}

// A snapshot open opens the live docs file without reading it and counts
// live rows from the manifest; the first use decodes the bitmap.
TEST_F(StorageExampleTest, liveDocsDecodeOnFirstUse) {
  LuxirConfig config;
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a", "c_s", "x"), flatdoc("id", "b", "c_s", "x"),
                          flatdoc("id", "c", "c_s", "x")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h.deleteById("b", UpdateMessage::COMMIT).success);
  auto writer = h.getIndexWriter();
  auto info = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, info->segments.size());
  const auto& segment = info->segments.front();
  auto liveName = Postings::getLiveDocsFileName(Postings::segmentKey(segment.seg_id, segment.creator_epoch),
                                                segment.live_gen, segment.live_epoch);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counters, StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(dir, snapshot);
  const auto& leaf = reader->segments().front();
  EXPECT_EQ(2, reader->liveDocs());
  EXPECT_EQ(2, leaf.numLive());
  EXPECT_TRUE(leaf.hasDeletes());
  EXPECT_EQ(0u, counters->fileStats(liveName).checks);
  EXPECT_EQ(0u, counters->fileStats(liveName).sizeRequests);

  // A demand failure fails the request; the next one decodes the bitmap.
  auto search = [&] {
    auto req = localReq(h.getSearchEngine());
    req->topDocs().matchQuery("c_s", "x").countLimit(-1);
    req->execute(reader);
    return req;
  };
  // The first failure drops the advisory hint. The second reaches demand.
  counters->failNextRounds(2);
  EXPECT_FALSE(search()->ok());
  auto req = search();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(2, req->getMatchCount());
  EXPECT_EQ(2u, counters->fileStats(liveName).checks); // Transient validation and the persistent bitmap.
  ASSERT_TRUE(leaf.liveDocs());
  EXPECT_EQ(2, leaf.liveDocs()->numLive());
}

TEST_F(StorageExampleTest, writerOpensLiveDocsAtTheirRecordedSize) {
  LuxirConfig config;
  config.server.workers = 1;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  config.store.options = {{"strict", {{"whole_segment_files", "deny"}}}};
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  auto writer = h.getIndexWriter();
  writer->snapshots.readers.idleAfterUs = 0; // Only the writer opens live docs: commits open no reader.
  auto created = writer->snapshots.readers.indexReader.load();
  for (int first : {0, 256}) {
    std::vector<Doc> docs;
    for (int i = first; i < first + 256; i++) docs.push_back(flatdoc("id", std::to_string(i)));
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto liveFiles = [&](uint64_t gen) {
    auto info = readDurableIndexInfo(writer->dir);
    std::vector<std::string> names;
    for (const auto& segment : info->segments) {
      EXPECT_EQ(gen, segment.live_gen);
      names.push_back(Postings::getLiveDocsFileName(Postings::segmentKey(segment.seg_id, segment.creator_epoch),
                                                    segment.live_gen, segment.live_epoch));
    }
    return names;
  };
  auto* layer = node.collections().storage().find<StrictLayer>();
  ASSERT_NE(nullptr, layer);
  // Each open validates the whole file at its recorded size, so the parts pin
  // the size; a dense bitmap also keeps its body.
  using Parts = std::set<std::pair<uint64_t, uint64_t>>;
  constexpr uint64_t header = LiveDocsWriter::HEADER_BYTES;
  auto expectReadsNoSize = [&](const std::vector<std::string>& names, uint64_t checks, const Parts& parts) {
    ASSERT_EQ(2u, names.size());
    for (const auto& name : names) {
      auto stats = layer->counters->fileStats(name);
      EXPECT_EQ(checks, stats.checks) << name;
      EXPECT_EQ(0u, stats.sizeRequests) << name;
      EXPECT_EQ(parts, stats.parts) << name;
    }
  };
  ASSERT_TRUE(h.deleteByIds({"0", "256"}, UpdateMessage::COMMIT).success);
  auto first = liveFiles(1);
  ASSERT_TRUE(h.deleteByIds({"1", "257"}, UpdateMessage::COMMIT).success);
  expectReadsNoSize(first, 1, {{0, header + 4}});
  auto second = liveFiles(2);

  constexpr auto timeout = std::chrono::seconds(10);
  auto unlisten = scope_guard([] { Signal::unlisten("mergeStart"); });
  std::future<IndexResult> merge;
  std::vector<std::string> third;
  // A fatal assertion here releases the merge before the completion wait below.
  auto deleteDuringMerge = [&] {
    auto started = std::make_shared<std::promise<void>>();
    auto mergeStarted = started->get_future();
    // The waiting merge can run the delete on the same indexing worker.
    auto release = node.getIndexArena().execute([] { return std::make_shared<Blocker>(); });
    auto releaseMerge = scope_guard([&] { release->notify(); });
    Signal::listen("mergeStart", [started, release](void*, void*, void*) -> void* {
      started->set_value();
      release->wait();
      return nullptr;
    });
    merge = h.submitAsync([](auto& update) { update.commit(true, 1); });
    ASSERT_EQ(std::future_status::ready, mergeStarted.wait_for(timeout)) << "merge did not start";
    // The third delete switches each 256-doc bitmap from sparse to dense.
    auto deletion = h.submitAsync([](auto& update) { update.remove("2").remove("258").commit(); });
    ASSERT_EQ(std::future_status::ready, deletion.wait_for(timeout)) << "delete did not commit during merge";
    ASSERT_TRUE(deletion.get().success);
    third = liveFiles(3);
  };
  deleteDuringMerge();
  ASSERT_EQ(std::future_status::ready, merge.wait_for(timeout)) << "merge did not finish";
  ASSERT_TRUE(merge.get().success);
  if (HasFatalFailure()) return;
  expectReadsNoSize(second, 2, {{0, header + 8}});
  expectReadsNoSize(third, 2, {{0, header + 32}, {header, 32}});
  ASSERT_EQ(created, writer->snapshots.readers.indexReader.load());
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  EXPECT_EQ(506, reader->liveDocs());
}

TEST_F(StorageExampleTest, aggregateOrdinalsBindAfterLogicalPlanning) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "a", "cat_s", "red"), UpdateMessage::COMMIT).success);
  expectDeferredBinding(collection,
      R"json({"ops":{"z":"cardinality(cat_s)+1","a":"cardinality(cat_s)"}})json");
}

TEST_F(StorageExampleTest, strictRejectsInvalidWholeFileMode) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"strict"};
  config.store.options = {{"strict", {{"whole_segment_files", "allow"}}}};
  EXPECT_THROW(LuxirNode node(config), ParamError);
}

TEST_F(StorageExampleTest, unknownBackendAndLayerNamesListRegistered) {
  LuxirConfig config;
  config.store.backend = "nope";
  try {
    LuxirNode node(config);
    FAIL() << "expected an unknown backend error";
  } catch (const std::invalid_argument& e) {
    EXPECT_NE(std::string(e.what()).find("counting_ram"), std::string::npos) << e.what();
  }
  config.store.backend = "ram";
  config.store.layers = {"nope"};
  try {
    LuxirNode node(config);
    FAIL() << "expected an unknown layer error";
  } catch (const std::invalid_argument& e) {
    std::string_view error(e.what());
    auto layers = error.find("valid layers: ");
    ASSERT_NE(layers, error.npos) << e.what();
    EXPECT_NE(error.find("cache", layers), error.npos) << e.what();
    EXPECT_NE(error.find("counting", layers), error.npos) << e.what();
  }
}

TEST_F(StorageExampleTest, coreReadOnlyWrapperStaysOutsideLayers) {
  LuxirConfig config;
  ParamReader params("counting", ParamReader::Entries{});
  StorageContext ctx{config, params, {}};
  auto& storage = Registries::global().storage;
  auto layered = storage.makeLayer("counting", storage.makeBackend("counting_ram", ctx), ctx);
  std::string path = "t/t0/i/00000000001";
  ReadOnlyDirFactory readOnly(std::make_unique<CheckedDirFactory>(std::move(layered), CheckedDirMode::THROW));
  EXPECT_EQ("read_only(checked(counting(counting_ram)))", readOnly.describe());
  auto* layer = readOnly.find<CountingLayer>();
  ASSERT_NE(nullptr, layer);
  EXPECT_NE(nullptr, readOnly.find<CountingRamBackend>());
  EXPECT_EQ(&readOnly, readOnly.find<ReadOnlyDirFactory>());
  auto dir = readOnly.directory(StorageRoot::AUTHORITATIVE, path);
  EXPECT_THROW(dir->createFile("f"), ReadOnlyError);
  EXPECT_EQ(0u, layer->counters->count("create"));  // refused before the layer saw it
  EXPECT_THROW(readOnly.removeTree(StorageRoot::AUTHORITATIVE, path), ReadOnlyError);
}

TEST_F(StorageExampleTest, nodesCountIndependently) {
  LuxirConfig config;
  config.store.backend = "counting_ram";
  config.store.layers = {"counting"};
  LuxirNode first(config), second(config);
  auto* firstBackend = first.collections().storage().find<CountingRamBackend>();
  auto* secondBackend = second.collections().storage().find<CountingRamBackend>();
  auto* firstLayer = first.collections().storage().find<CountingLayer>();
  auto* secondLayer = second.collections().storage().find<CountingLayer>();
  ASSERT_TRUE(firstBackend && secondBackend && firstLayer && secondLayer);
  auto firstBefore = firstBackend->counters->count("open");
  auto before = secondBackend->counters->count("open");
  CollectionHelper h(first, "additional");
  ASSERT_TRUE(h.indexAll({flatdoc("id", "a")}, UpdateMessage::COMMIT).success);
  EXPECT_GT(firstBackend->counters->count("open"), firstBefore);
  EXPECT_EQ(before, secondBackend->counters->count("open"));
  EXPECT_GT(firstLayer->counters->count("create"), 0u);
  EXPECT_EQ(0u, secondLayer->counters->count("create"));
}

TEST_F(StorageExampleTest, unknownOptionsFailStartup) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"counting"};
  config.store.options = {{"cache", {{"bytes", "10G"}}}};
  try { LuxirNode node(config); FAIL() << "accepted an unconfigured component"; }
  catch (const ParamError& e) {
    EXPECT_STREQ("store options for unconfigured component 'cache'; configured components: ram, counting", e.what());
  }
  config.store.options = {{"counting", {{"anything", "1"}}}};
  try { LuxirNode node(config); FAIL() << "accepted an unknown layer key"; }
  catch (const ParamError& e) {
    EXPECT_STREQ("store layer 'counting': unknown parameter 'anything'; it takes no parameters", e.what());
  }
  config.store.options = {{"ram", {{"anything", "1"}}}};
  try { LuxirNode node(config); FAIL() << "accepted an unknown backend key"; }
  catch (const ParamError& e) {
    EXPECT_STREQ("store backend 'ram': unknown parameter 'anything'; it takes no parameters", e.what());
  }
}

TEST_F(StorageExampleTest, pluginRamBackendAlsoRejectsReadOnly) {
  LuxirConfig config;
  config.store.backend = "counting_ram";
  config.read_only = true;
  EXPECT_THROW(LuxirNode node(config), std::runtime_error);
}

// Reopening a writer at startup reads its commit root once and lists its
// incarnation once: the recovery check, the marker check, the writer and its
// orphan sweep share one listing. On an object store a listing is a paginated
// request priced like a write, so each extra one shows on every restart.
TEST_F(StorageExampleTest, aWriterOpenListsItsIncarnationOnce) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-open-listing-" + std::to_string(::getpid()));
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.layers = {"counting"};
  std::string label;
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    ASSERT_TRUE(h.indexAll({flatdoc("id", "a"), flatdoc("id", "b")}, UpdateMessage::COMMIT).success);
    auto incarnation = node.collections().catalog().current("main");
    ASSERT_TRUE(incarnation);
    label = "t/t0/i/" + *incarnation;
    // A marker naming a committed file: the reopen verifies it and clears it.
    auto dir = node.collections().catalog().directory(*incarnation);
    auto files = h.getIndexWriter()->snapshots.snapshot()->files;
    ASSERT_FALSE(files.empty());
    std::vector<std::string> suspects{files.front().name};
    CorruptionMarker::write(*dir, suspects, "test suspect");
  }
  LuxirNode reopened(config);
  auto* layer = reopened.collections().storage().find<CountingLayer>();
  ASSERT_NE(nullptr, layer);
  auto collection = reopened.getCollection("main");
  ASSERT_NE(nullptr, collection);
  EXPECT_EQ(2, collection->getReaderManager().getReader()->liveDocs());
  EXPECT_EQ(1u, layer->counters->count("list", label)) << "a writer open listed its incarnation more than once";
  auto dir = reopened.collections().catalog().directory(*reopened.collections().catalog().current("main"));
  EXPECT_FALSE(CorruptionMarker::present(*dir)) << "the verified marker was not cleared";
}

TEST_F(StorageExampleTest, aFollowerOpenListsItsIncarnationOnce) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"counting"};
  config.replication.source = "http://127.0.0.1:1";
  LuxirNode node(config, LuxirNode::Mode::PULL);
  auto& collections = node.collections();
  auto& catalog = collections.catalog();
  auto id = catalog.reserve("main");
  auto dir = catalog.directory(id);
  {
    CommitSnapshotRegistry snapshots(*dir);
    IndexWriter writer(snapshots, {}, nullptr, 10, id);
    auto snapshot = snapshots.snapshot();
    ASSERT_FALSE(snapshot->files.empty());
    CorruptionMarker::write(*dir, std::array{snapshot->files.front().name}, "test suspect");
  }
  catalog.activate("main", id);

  auto* layer = collections.storage().find<CountingLayer>();
  ASSERT_NE(nullptr, layer);
  auto lists = [&] { return layer->counters->count("list", "t/t0/i/" + id); };
  auto before = lists();
  collections.open(Collections::Role::FOLLOWER);
  EXPECT_EQ(id, node.getCollection("main")->getShard()->getSnapshots().snapshot()->id.incarnation);
  EXPECT_EQ(before + 1, lists());
  EXPECT_FALSE(CorruptionMarker::present(*dir));
}
