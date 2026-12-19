// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/util/Signal.h"
#include "test/BucketTestUtils.h"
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
constexpr uint64_t MiB = 1 << 20;

struct ColdMergeBucket {
  S3Options options = testS3Options();
  S3ObjectStore origin;
  std::string prefix = "cold-merge-" + newUuid() + '/';
  S3FaultProxy proxy;

  ColdMergeBucket() : origin(options), proxy(options.endpoint) {}
  ~ColdMergeBucket() { clean(origin, prefix); }

  LuxirConfig config(const Temp& scratch, uint64_t cacheBytes) {
    auto config = directWriterConfig(scratch.path, prefix, proxy.endpoint());
    config.store.options["cache"]["bytes"] = std::to_string(cacheBytes);
    config.index.merge_factor = 1000; // Suppress automatic merges during ingest and cold open.
    config.index.max_inverter_ram_mb = 256;
    return config;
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  ColdMergeBucket bucket;
  Temp warmScratch, coldScratch, localScratch;
  {
    LuxirNode writer(bucket.config(warmScratch, 64 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL));
  }
  LuxirConfig localConfig;
  localConfig.store.backend = "fs";
  localConfig.store.data_dir = localScratch.path;
  localConfig.index.merge_factor = 1000;
  LuxirNode local(localConfig, Mode::PULL);
  ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(local, MergeCorpus::SMALL));
  ASSERT_TRUE(forceMerge(local).success);

  LuxirNode cold(bucket.config(coldScratch, 64 * MiB), Mode::PULL);
  auto index = CollectionHelper(cold).getIndexWriter();
  ASSERT_EQ(3u, index->stats(false, false).segments);
  auto before = bucket.proxy.requests();
  auto result = forceMerge(cold);
  ASSERT_TRUE(result.success) << result.error_code << " " << result.error_message;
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
  if (!versityConfigured()) GTEST_SKIP() << "versitygw is unset";
  ColdMergeBucket bucket;
  Temp warm, cold, larger;
  InputInventory inputs;
  {
    LuxirNode writer(bucket.config(warm, 64 * MiB), Mode::PULL);
    ASSERT_NO_FATAL_FAILURE(buildMergeCorpus(writer, MergeCorpus::SMALL, 32000));
    inputs = inputInventory(writer, bucket.options.bucket, bucket.prefix);
  }
  ASSERT_GT(inputs.largestRun, 2 * MiB);
  SignalGate starts("mergeStart");
  {
    LuxirNode writer(bucket.config(cold, 2 * MiB), Mode::PULL);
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
    auto parked = bucket.proxy.requests();
    select();
    select();
    EXPECT_FALSE(poll([&] { return starts.calls().size() > 1; }, 1s));
    auto trace = bucket.proxy.trace();
    auto attempted = inputReads(inputs, std::span(trace).subspan(first, parked - first));
    EXPECT_GT(attempted.total.getBytes, 0u);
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
  LuxirNode writer(bucket.config(larger, 64 * MiB), Mode::PULL);
  auto index = CollectionHelper(writer).getIndexWriter();
  index->setMergeFactor(3);
  index->testDrain();
  EXPECT_EQ(4u, starts.calls().size());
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
                            std::string_view label, bool automatic = false) {
  Temp scratch;
  auto open = bucket.proxy.counts();
  LuxirNode cold(bucket.config(scratch, budget), Mode::PULL);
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
    return nullptr;
  });
  auto stop = scope_guard([&] {
    if (automatic) index->setMergeFactor(1000);
    index->testDrain();
    Signal::unlisten("mergeSelection");
    Signal::unlisten("mergeStart");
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
  std::cout << std::format("\n{}{}: cache {} bytes, largest {} run {} bytes, reopen GETs {} HEADs {}\n",
                           label, automatic ? " automatic" : "", budget, inputs.largestKind, inputs.largestRun,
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
  }
  if (failure) {
    std::cout << std::format("Worker phase {}: {}\n", failure->phase, failure->message);
  }
  return forced ? std::optional(forced->success) : std::nullopt;
}

TEST(DirectWriterTest, VersityColdMergeMeasurement) {
  if (!versityConfigured() || env("LUXIR_MEASURE_COLD_MERGE").empty()) GTEST_SKIP() << "cold merge measurement is opt-in";
  for (auto corpus : {MergeCorpus::STORED, MergeCorpus::POSTINGS}) {
    std::cout << "\nCorpus " << (corpus == MergeCorpus::STORED ? "stored" : "postings") << '\n';
    for (std::string_view label : {"roomy", "quarter", "below-run"}) {
      SCOPED_TRACE(label);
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
      auto success = measure(bucket, inputs, budget, label);
      ASSERT_TRUE(success);
      ASSERT_TRUE(label != "roomy" || *success);
      if (!*success) measure(bucket, inputs, budget, label, true);
    }
  }
}

} // namespace
} // namespace luxir::test
