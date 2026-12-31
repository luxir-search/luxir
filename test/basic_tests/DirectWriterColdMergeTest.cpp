// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/server/Stats.h"
#include "luxir/server/Prometheus.h"
#include "luxir/util/Signal.h"
#include "test/ColdMergeFixture.h"
#include "test/CollectionHelper.h"
#include "test/QueryBuild.h"
#include "test/SignalGate.h"

#include <format>
#include <iostream>
#include <ranges>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;
using Clock = std::chrono::steady_clock;

void checkStageReads(const InputInventory& inputs, std::span<const S3FaultProxy::Request> trace) {
  std::map<std::string_view, std::vector<S3FaultProxy::Request::Range>> ranges;
  std::map<std::string_view, size_t> heads;
  for (const auto& req : trace) {
    auto path = std::string_view(req.path);
    if (!path.starts_with(inputs.tree)) continue;
    auto name = path.substr(inputs.tree.size());
    auto file = inputs.files.find(name);
    if (file == inputs.files.end() || !numbered(file->second)) continue;
    if (req.method == "HEAD") {
      EXPECT_EQ(200u, req.upstreamStatus);
      ++heads[name];
    }
    if (req.method == "GET") {
      ASSERT_EQ(206u, req.upstreamStatus);
      ASSERT_TRUE(req.range);
      ranges[name].push_back(*req.range);
    }
  }
  constexpr uint64_t width = 8 * MiB;
  for (const auto& [name, file] : inputs.files) {
    if (!numbered(file)) continue;
    SCOPED_TRACE(name);
    EXPECT_EQ(1u, heads[name]);
    auto& reads = ranges[name];
    ASSERT_EQ(1 + (file.bytes - 1) / width, reads.size());
    std::ranges::sort(reads, {}, &S3FaultProxy::Request::Range::offset);
    for (size_t i = 0; i < reads.size(); ++i) {
      EXPECT_EQ(i * width, reads[i].offset);
      EXPECT_EQ(std::min(width, file.bytes - i * width), reads[i].length);
    }
  }
}

struct MergeWindow {
  ColdMergeBucket& bucket;
  IndexWriter& writer;
  CacheDirFactory& cache;
  size_t first = 0, last = 0;
  cache::CacheStats before, after;

  MergeWindow(ColdMergeBucket& bucket, LuxirNode& node, IndexWriter& writer)
      : bucket(bucket), writer(writer), cache(*node.collections().storage().find<CacheDirFactory>()) {
    Signal::listen("mergeStart", [this](void*, void*, void*) -> void* {
      first = this->bucket.proxy.requests();
      before = cache.stats();
      return nullptr;
    });
    Signal::listen("mergeInputDone", [this](void* owner, void*, void*) -> void* {
      if (owner == &this->writer) {
        last = this->bucket.proxy.requests();
        after = cache.stats();
      }
      return nullptr;
    });
  }
  ~MergeWindow() {
    writer.testDrain();
    Signal::unlisten("mergeStart");
    Signal::unlisten("mergeInputDone");
  }
  void check(const InputInventory& inputs) const {
    ASSERT_GT(last, first);
    auto trace = bucket.proxy.trace();
    checkStageReads(inputs, std::span(trace).subspan(first, last - first));
    EXPECT_EQ(before.fetches, after.fetches);
    EXPECT_EQ(before.fetchBytes, after.fetchBytes);
    EXPECT_EQ(before.admissionFailures, after.admissionFailures);
    EXPECT_LE(after.residentBytes, before.residentBytes);
  }
};

std::vector<Doc> mergedRows(LuxirNode& node, bool knn) {
  auto req = localReq(node.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").fields({"id", "body_text", "rank_i", "tag_s"});
  if (knn) {
    top.rawQuery() = qb::knn(top.mr(), "cold_v", {8.25f, 1, 2}, 5, 0, true);
    top.limit(5);
  } else {
    top.phraseQuery("phrase_text", {"cold", "merge"}).limit(-1);
    qb::sort(top, "tag_s", qb::ASC);
    qb::sort(top, "rank_i", qb::DESC);
  }
  req->execute(-2);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  return req->getAllDocs();
}

TEST(DirectWriterTest, VersityColdMergeMatchesFilesystem) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp warmScratch, coldScratch, localScratch;
  InputInventory inputs;
  {
    LuxirNode writer(bucket.config(warmScratch, 64 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL, 0, "main", true));
    inputs = inputInventory(writer, bucket.options.bucket, bucket.prefix);
  }
  LuxirConfig localConfig;
  localConfig.store.backend = "fs";
  localConfig.store.data_dir = localScratch.path;
  localConfig.index.merge_factor = 1000;
  LuxirNode local(localConfig, Mode::PULL);
  ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(local, MergeCorpus::SMALL, 0, "main", true));
  ASSERT_TRUE(forceMerge(local).success);

  auto allowance = numberedBytes(inputs);
  LuxirNode cold(bucket.config(coldScratch, 64 * MiB, allowance), Mode::PULL);
  auto index = CollectionHelper(cold).getIndexWriter();
  MergeWindow window(bucket, cold, *index);
  ASSERT_EQ(3u, index->stats(false, false).segments);
  auto before = bucket.proxy.requests();
  auto result = forceMerge(cold);
  ASSERT_TRUE(result.success) << result.error_code << " " << result.error_message;
  index->testDrain();
  window.check(inputs);
  api::StatsResponse stats;
  std::pmr::monotonic_buffer_resource memory;
  gatherStats(cold, {}, stats, memory);
  ASSERT_TRUE(stats.object_merge_stage);
  EXPECT_EQ(1u, stats.object_merge_stage->staged);
  EXPECT_EQ(allowance, stats.object_merge_stage->peak_reserved_bytes);
  EXPECT_EQ(0u, stats.object_merge_stage->reserved_bytes);
  EXPECT_EQ(allowance, stats.object_merge_stage->read_bytes);
  std::string json;
  ASSERT_TRUE(api::write_json(stats, json));
  EXPECT_TRUE(json.contains("\"object_merge_stage\""));
  EXPECT_TRUE(json.contains("\"read_bytes\""));
  auto prometheus = renderPrometheus(stats);
  EXPECT_TRUE(prometheus.contains("luxir_object_merge_stage_staged_total 1"));
  EXPECT_TRUE(prometheus.contains(std::format("luxir_object_merge_stage_limit_bytes {}", allowance)));
  EXPECT_EQ(1u, index->stats(false, false).segments);
  EXPECT_TRUE(std::ranges::any_of(bucket.proxy.trace() | std::views::drop(before),
      [](const auto& request) { return request.range.has_value(); }));
  for (bool knn : {false, true}) {
    SCOPED_TRACE(knn);
    auto expected = mergedRows(local, knn);
    ASSERT_EQ(knn ? 5u : 12u, expected.size());
    auto actual = mergedRows(cold, knn);
    ASSERT_EQ(expected.size(), actual.size());
    for (size_t i = 0; i < actual.size(); ++i) EXPECT_TRUE(docEquals(expected[i], actual[i])) << i;
  }
}

TEST(DirectWriterTest, VersityCacheLimitedMergeWaitsForInputChange) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  ColdMergeBucket bucket;
  Temp warm, cold, smallerAllowance, larger;
  InputInventory inputs;
  {
    LuxirNode writer(bucket.config(warm, 64 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL, 32000));
    inputs = inputInventory(writer, bucket.options.bucket, bucket.prefix);
  }
  CacheDirFactory::overflowForTests = false;  // As with a full disk: the cache's refusal stands.
  auto restore = scope_guard([] { CacheDirFactory::overflowForTests = true; });
  ASSERT_GT(inputs.largestRun, kTooSmallCache);
  SignalGate starts("mergeStart"), stageReads("mergeStageCopy");
  {
    LuxirNode writer(bucket.config(cold, kTooSmallCache), Mode::PULL);
    CollectionHelper helper(writer);
    auto index = helper.getIndexWriter();
    auto select = [&] {
      index->setMergeFactor(1000);
      index->testDrain();
      index->setMergeFactor(3);
      index->testDrain();
    };
    auto first = bucket.proxy.requests();
    select();
    ASSERT_EQ(1u, starts.calls().size());
    auto failure = index->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_NE(std::string::npos, failure->message.find("cache full"));
    EXPECT_TRUE(failure->message.contains("staging=disabled"));
    auto parked = bucket.proxy.requests();
    select();
    select();
    EXPECT_FALSE(poll([&] { return starts.calls().size() > 1; }, 1s));
    auto trace = bucket.proxy.trace();
    auto attemptedRequests = std::span(trace).subspan(first, parked - first);
    auto attempted = inputReads(inputs, attemptedRequests);
    EXPECT_GT(attempted.total.getBytes, 0u);
    EXPECT_TRUE(stageReads.calls().empty());
    auto blocked = inputReads(inputs, std::span(trace).subspan(parked));
    EXPECT_EQ(0u, blocked.total.gets());
    EXPECT_EQ(0u, blocked.total.getBytes);
    EXPECT_EQ(0u, blocked.incompleteGets);

    auto forced = forceMerge(writer);
    EXPECT_FALSE(forced.success);
    EXPECT_EQ("cache_memory_limit", forced.error_code);
    ASSERT_EQ(2u, starts.calls().size());
    ASSERT_TRUE(helper.deleteById("8", UpdateMessage::COMMIT).success);
    select();
    ASSERT_EQ(3u, starts.calls().size());
    EXPECT_EQ(23u, index->stats(false, false).liveDocs);
  }
  {
    uint64_t size = numberedBytes(inputs);
    LuxirNode writer(bucket.config(smallerAllowance, kTooSmallCache, size - 1), Mode::PULL);
    auto index = CollectionHelper(writer).getIndexWriter();
    index->setMergeFactor(3);
    index->testDrain();
    auto failure = index->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_TRUE(failure->message.contains("staging=limit"));
    auto parked = bucket.proxy.requests();
    index->setMergeFactor(1000);
    index->testDrain();
    index->setMergeFactor(3);
    index->testDrain();
    auto trace = bucket.proxy.trace();
    EXPECT_EQ(0u, inputReads(inputs, std::span(trace).subspan(parked)).total.gets());
    auto result = forceMerge(writer);
    EXPECT_FALSE(result.success);
    EXPECT_EQ("cache_memory_limit", result.error_code);
    EXPECT_TRUE(result.error_message.contains("staging=limit")) << result.error_message;
    EXPECT_TRUE(result.error_message.contains(std::format("cache.bytes={}", kTooSmallCache)));
    EXPECT_TRUE(result.error_message.contains(std::format("stage_input_bytes={}", size)));
    auto stats = writer.collections().objectMergeStageStats().value();
    EXPECT_EQ(2u, stats.fallback_limit);
    EXPECT_EQ(0u, stats.ranges);
    EXPECT_EQ(0u, stats.reserved_bytes);
    EXPECT_TRUE(stageReads.calls().empty());
    EXPECT_EQ(3u, CollectionHelper(writer).durableSegmentCount());
  }
  LuxirNode writer(bucket.config(larger, 64 * MiB), Mode::PULL);
  auto index = CollectionHelper(writer).getIndexWriter();
  index->setMergeFactor(3);
  index->testDrain();
  EXPECT_EQ(6u, starts.calls().size());
  EXPECT_EQ(1u, index->stats(false, false).segments);
  EXPECT_EQ(23u, index->stats(false, false).liveDocs);
}

void printReads(const InputReads& reads) {
  std::cout << "| Key kind | Input bytes | GETs | GET bytes | GETs by size (64/256/1024 KiB/+ tail) |\n"
            << "|---|---:|---:|---:|---:|\n";
  auto row = [](std::string_view name, const InputReads::Kind& b) {
    std::cout << std::format("| {} | {} | {} | {} | {}/{}/{}/{} |\n",
                             name, b.inputBytes, b.gets(), b.getBytes, b.sizes[0], b.sizes[1], b.sizes[2], b.sizes[3]);
  };
  for (const auto& [name, kind] : reads.kinds) row(name, kind);
  row("Total", reads.total);
}

std::optional<bool> measure(ColdMergeBucket& bucket, const InputInventory& inputs, uint64_t budget,
                            std::string_view label, uint64_t stageBytes, bool automatic = false) {
  Temp scratch;
  auto open = bucket.proxy.counts();
  LuxirNode cold(bucket.config(scratch, budget, stageBytes), Mode::PULL);
  auto opened = bucket.proxy.counts();
  auto index = CollectionHelper(cold).getIndexWriter();
  auto* cache = cold.collections().storage().find<CacheDirFactory>();
  if (!cache || index->stats(false, false).segments != 8) {
    ADD_FAILURE() << "cold writer needs eight input segments and a cache";
    return {};
  }

  std::mutex mutex;
  std::vector<size_t> starts;
  size_t selection = 0;
  size_t mergeFirst = 0, mergeLast = 0;
  cache::CacheStats beforeMerge, afterMerge;
  Signal::listen("mergeSelection", [&](void* owner, void*, void*) -> void* {
    if (owner == index.get()) {
      const std::lock_guard lock(mutex);
      selection = bucket.proxy.requests();
    }
    return nullptr;
  });
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    const std::lock_guard lock(mutex);
    starts.push_back(selection);
    mergeFirst = bucket.proxy.requests();
    beforeMerge = cache->stats();
    return nullptr;
  });
  Signal::listen("mergeInputDone", [&](void* owner, void*, void*) -> void* {
    if (owner == index.get()) {
      const std::lock_guard lock(mutex);
      mergeLast = bucket.proxy.requests();
      afterMerge = cache->stats();
    }
    return nullptr;
  });
  auto stop = scope_guard([&] {
    if (automatic) index->setMergeFactor(1000);
    index->testDrain();
    Signal::unlisten("mergeSelection");
    Signal::unlisten("mergeStart");
    Signal::unlisten("mergeInputDone");
  });
  auto metrics = [&] { return index->metrics->counts().activities[metricActivity(MetricStage::MERGE)]; };
  auto before = cache->stats();
  auto initial = metrics();
  auto first = bucket.proxy.requests();
  auto start = Clock::now();
  std::optional<IndexResult> forced;
  if (automatic) {
    index->setMergeFactor(8);
    std::this_thread::sleep_until(start + 5s);
  } else {
    forced = forceMerge(cold);
    index->testDrain();
  }
  auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
  auto [trace, attempts] = [&] {
    const std::lock_guard lock(mutex);
    return std::pair(bucket.proxy.trace(), starts);
  }();
  auto done = metrics();
  auto after = cache->stats();
  auto stats = index->stats(false, false);
  auto failure = index->testLastMergeFailure();
  if (automatic) index->setMergeFactor(1000);
  auto reads = inputReads(inputs, std::span(trace).subspan(first));
  auto failed = (size_t)MetricOutcome::ERROR;
  std::cout << std::format("\n{}{}: cache {} stage {} bytes, largest {} run {} bytes, reopen GETs {} HEADs {}\n",
                           label, automatic ? " automatic" : "", budget, stageBytes, inputs.largestKind, inputs.largestRun,
                           opened.gets - open.gets, opened.heads - open.heads);
  if (!automatic) printReads(reads);
  std::cout << std::format("Wall {:.3f} s, completed merge work {:.3f} s, starts {}, merge errors {}, segments {}, active merges {}\n",
                           seconds, (done.nanos - initial.nanos) / 1e9, attempts.size(),
                           done.completed[failed] - initial.completed[failed], stats.segments, stats.activeMerges);
  std::cout << std::format("Input GETs {} bytes {}, duplicate bytes {}, unfinished GETs {}, fraction of input {:.3f}, "
                           "HEADs {}, output PUTs {}, control PUTs {}\n", reads.total.gets(), reads.total.getBytes,
                           reads.repeatedBytes, reads.incompleteGets, (double)reads.total.getBytes / inputs.bytes,
                           reads.heads, reads.outputPuts, reads.controlPuts);
  std::cout << std::format("Cache before -> after: fetches {} -> {}, fetchBytes {} -> {}, "
                           "admissionFailures {} -> {}, restoredChunks {} -> {}, discardedChunks {} -> {}\n",
                           before.fetches, after.fetches, before.fetchBytes, after.fetchBytes, before.admissionFailures,
                           after.admissionFailures, before.restoredChunks, after.restoredChunks,
                           before.discardedChunks, after.discardedChunks);
  if (automatic) {
    EXPECT_EQ(1u, attempts.size());
    uint64_t firstGets = 0, firstBytes = 0, retryGets = 0, retryBytes = 0, retriesWithGets = 0;
    for (size_t i = 0; i < attempts.size(); ++i) {
      size_t next = i + 1 == attempts.size() ? trace.size() : attempts[i + 1];
      auto part = inputReads(inputs, std::span(trace).subspan(attempts[i], next - attempts[i]));
      if (!i) {
        firstGets = part.total.gets();
        firstBytes = part.total.getBytes;
      } else {
        retryGets += part.total.gets();
        retryBytes += part.total.getBytes;
        if (part.total.gets()) ++retriesWithGets;
      }
    }
    std::cout << std::format("First attempt {} GETs, {} bytes. Later attempts {} GETs, {} bytes across {} retries with GETs.\n",
                             firstGets, firstBytes, retryGets, retryBytes, retriesWithGets);
    EXPECT_EQ(0u, retryGets);
    EXPECT_EQ(0u, retryBytes);
  } else {
    std::cout << std::format("Client: {} {}\n", forced->success ? "success" : forced->error_code, forced->error_message);
    EXPECT_EQ(1u, attempts.size());
    EXPECT_EQ(forced->success ? 1u : 8u, stats.segments);
    if (stageBytes && forced->success) {
      EXPECT_GT(mergeLast, mergeFirst);
      if (mergeLast > mergeFirst) {
        checkStageReads(inputs, std::span(trace).subspan(mergeFirst, mergeLast - mergeFirst));
        auto selected = inputReads(inputs, std::span(trace).subspan(first, mergeFirst - first));
        auto merged = inputReads(inputs, std::span(trace).subspan(mergeFirst, mergeLast - mergeFirst));
        auto published = inputReads(inputs, std::span(trace).subspan(mergeLast));
        std::cout << std::format("Selection/staging/publication input GETs {}/{}/{}, HEADs {}/{}/{}; "
                                 "merge cache deltas fetch {} bytes {} failures {} resident {} -> {}\n",
                                 selected.total.gets(), merged.total.gets(), published.total.gets(),
                                 selected.heads, merged.heads, published.heads,
                                 afterMerge.fetches - beforeMerge.fetches, afterMerge.fetchBytes - beforeMerge.fetchBytes,
                                 afterMerge.admissionFailures - beforeMerge.admissionFailures,
                                 beforeMerge.residentBytes, afterMerge.residentBytes);
        EXPECT_EQ(beforeMerge.fetches, afterMerge.fetches);
        EXPECT_EQ(beforeMerge.fetchBytes, afterMerge.fetchBytes);
        EXPECT_EQ(beforeMerge.admissionFailures, afterMerge.admissionFailures);
        EXPECT_LE(afterMerge.residentBytes, beforeMerge.residentBytes);
      }
      Temp reopen;
      LuxirNode reader(bucket.config(reopen, budget), Mode::PULL);
      EXPECT_EQ(1u, CollectionHelper(reader).durableSegmentCount());
    }
  }
  if (failure) {
    std::cout << std::format("Worker phase {}: {}\n", failure->phase, failure->message);
  }
  return forced ? std::optional(forced->success) : std::nullopt;
}

TEST(DirectWriterTest, VersityColdMergeMeasurement) {
  if (!versityConfigured() || env("LUXIR_MEASURE_COLD_MERGE").empty()) GTEST_SKIP() << "cold merge measurement is opt-in";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  for (auto corpus : {MergeCorpus::STORED, MergeCorpus::POSTINGS}) {
    std::cout << "\nCorpus " << (corpus == MergeCorpus::STORED ? "stored" : "postings") << '\n';
    for (std::string_view label : {"roomy", "quarter", "below-run"}) {
      for (bool stage : {false, true}) {
        SCOPED_TRACE(std::format("{} stage={}", label, stage));
        ColdMergeBucket bucket;
        InputInventory inputs;
        {
          Temp scratch;
          LuxirNode warm(bucket.config(scratch, 256 * MiB), Mode::PULL);
          ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(warm, corpus));
          inputs = inputInventory(warm, bucket.options.bucket, bucket.prefix);
        }
        ASSERT_GT(inputs.largestRun, MiB);
        uint64_t budget = label == "roomy" ? inputs.bytes * 2 :
                          label == "quarter" ? inputs.bytes / 4 : std::min(2 * MiB, inputs.largestRun * 3 / 4);
        auto allowance = stage ? (corpus == MergeCorpus::STORED ? 256 * MiB : 64 * MiB) : 0;
        auto success = measure(bucket, inputs, budget, label, allowance);
        ASSERT_TRUE(success);
        ASSERT_TRUE((!stage && label != "roomy") || *success);
        if (!*success) measure(bucket, inputs, budget, label, 0, true);
      }
    }
  }
}

} // namespace
} // namespace luxir::test
