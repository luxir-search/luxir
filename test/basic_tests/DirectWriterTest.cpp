// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/server/BucketSyncer.h"
#include "luxir/server/Stats.h"
#include "luxir/server/Prometheus.h"
#include "luxir/store/object/ObjectRetirement.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/util/Signal.h"
#include "test/BucketTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/RamObjectStore.h"
#include "test/S3FaultProxy.h"
#include "test/SchemaBuilder.h"
#include "test/SignalGate.h"
#include <array>
#include <future>

namespace luxir::test {
namespace {

using namespace bucket_test;
using Mode = LuxirNode::Mode;

std::shared_ptr<ObjectStore> fixtureReader;
const bool registered = [] {
  StorageRegistry::global().addBackend("direct_writer_ram", [](const StorageContext& ctx) {
    return std::make_unique<ObjectDirFactory>(fixtureReader, "direct_writer_ram", "fixture", "", 32 << 20,
        ObjectAccess::WRITE, std::stop_token(), ctx.config.store.data_dir);
  });
  return true;
}();

LuxirConfig ramWriterConfig(const std::filesystem::path& scratch) {
  LuxirConfig config;
  config.node.id = "direct-fixture";
  config.store.backend = "direct_writer_ram";
  config.store.data_dir = scratch;
  config.store.layers = {"cache"};
  config.store.options["cache"]["bytes"] = "32MiB";
  return config;
}

TEST(DirectWriterTest, WriterDestructionAfterItsDirectoryExpires) {
  for (bool fenced : {false, true}) {
    SCOPED_TRACE(fenced);
    auto store = std::make_shared<RamObjectStore>();
    fixtureReader = store->client();
    auto clear = scope_guard([] { fixtureReader.reset(); });
    Temp scratch;
    auto config = ramWriterConfig(scratch.path);
    config.index.max_inverter_ram_mb = 256;
    LuxirNode writer(config, Mode::PULL);
    largeStoredSchema(writer);
    ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false, false).success);
    auto& workers = fixtureReader->uploadWorkers();
    ASSERT_GT(workers.stats().tailBytes, 0u);
    std::weak_ptr<Directory> directory;
    std::shared_ptr<IndexWriter> index;
    {
      auto shard = writer.getCollection("main")->getShard();
      directory = shard->getDirectory();
      index = shard->requireIndexWriter();
    }
    if (fenced) index->fail("test fence before first close");
    writer.deleteCollection(CollectionId::of("main"));
    ASSERT_TRUE(directory.expired());
    EXPECT_EQ(0u, workers.stats().allocatedBytes);
    EXPECT_TRUE(std::ranges::any_of(store->takeRequests(), [](const auto& req) {
      return req.operation == RamObjectStore::ABORT_UPLOAD;
    }));
    index.reset();
  }
}

TEST(DirectWriterTest, VersityFileExtentsAndCursorContracts) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Temp scratch;
  auto options = testS3Options();
  S3FaultProxy proxy(options.endpoint);
  options.endpoint = proxy.endpoint();
  auto store = std::make_shared<S3ObjectStore>(options);
  auto prefix = "direct-files-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(*store, prefix); });
  ObjectDirFactory factory(store, "fixture", "writer", prefix, 32 << 20,
                           ObjectAccess::WRITE, std::stop_token(), scratch.path);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  auto write = [&](OutputStream& out, std::string_view data) {
    if (data.empty()) return;
    auto first = std::min(data.size(), (size_t)objectSinglePutBytes - 2);
    RAMFile staged("append");
    OutputStream tail(&staged);
    out.write(data.data(), first / 2);
    tail.write(data.data() + first / 2, first - first / 2);
    tail.close();
    out.appendFile(staged);
    EXPECT_EQ(0u, staged.size());
    out.flush(true);
    if (data.size() - first >= 3) {
      ASSERT_GE(out.reserve(3), 3u);
      memcpy(out.ptr(), data.data() + first, 3);
      out.advance(3);
      first += 3;
    }
    out.write(data.data() + first, data.size() - first);
    out.flush(true);
    EXPECT_EQ(data.size(), out.size());
  };
  for (auto size : std::array<uint64_t, 6>{0, objectSinglePutBytes - 1, objectSinglePutBytes, objectSinglePutBytes + 1,
                    2 * objectSinglePutBytes, 3 * objectSinglePutBytes}) {
    SCOPED_TRACE(size);
    auto name = std::to_string(size);
    auto key = prefix + name;
    std::string data(size, 'x');
    if (size) data.back() = 'z';
    if (size > objectSinglePutBytes) data.replace(objectSinglePutBytes - 2, 3, "abc");
    auto file = dir->createFile(name, {.expectedSize = size});
    file->limitWriteBuffer(64 << 10);
    OutputStream out(file.get());
    write(out, data);
    if (size > objectSinglePutBytes) {
      ASSERT_TRUE(poll([&] {
        return std::ranges::any_of(proxy.trace(), [&](const auto& request) {
          return request.path.ends_with(key) && request.partNumber == 1;
        });
      }));
    }
    EXPECT_FALSE(store->probe(key));
    out.close();
    EXPECT_FALSE(store->probe(key));
    dir->finishFile(*file);
    EXPECT_THROW(dir->finishFile(*file), FileIOException);
    EXPECT_EQ(size, file->descriptor().size);
    EXPECT_EQ(XXH3_64bits(data.data(), data.size()), file->descriptor().xxh3);
    std::vector<uint64_t> parts, expected;
    for (const auto& request : proxy.trace()) {
      if (request.path.ends_with(key) && request.partNumber) parts.push_back(request.length);
    }
    if (size > objectSinglePutBytes) {
      for (uint64_t left = size; left;) {
        auto length = std::min(left, objectSinglePutBytes);
        expected.push_back(length);
        left -= length;
      }
    }
    EXPECT_EQ(expected, parts);
    auto stored = readObjectRanges(*store, key);
    ASSERT_TRUE(stored && *stored == data);
    if (size == objectSinglePutBytes + 1) {
      auto collision = dir->createFile(name);
      OutputStream duplicate(collision.get());
      write(duplicate, data);
      duplicate.close();
      EXPECT_THROW(dir->finishFile(*collision), FileIOException);
      EXPECT_THROW(dir->finishFile(*collision), FileIOException);
      stored = readObjectRanges(*store, key);
      EXPECT_TRUE(stored && *stored == data);
    }
  }
}

TEST(DirectWriterTest, FinalRamAppendDoesNotAllocateAnotherTail) {
  Temp scratch;
  auto store = std::make_shared<RamObjectStore>();
  ObjectDirFactory factory(store, "fixture", "writer", "", 32 << 20,
                           ObjectAccess::WRITE, std::stop_token(), scratch.path);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  std::string data(2 * objectSinglePutBytes, 'r');
  for (bool continued : {false, true}) {
    auto name = std::to_string(continued);
    auto file = dir->createFile(name);
    RAMFile staged("append");
    OutputStream tail(&staged), out(file.get());
    tail.writeBytes(data);
    tail.close();
    out.appendFile(staged);
    EXPECT_EQ(data.size(), out.size());
    EXPECT_EQ(0u, out.reserved());
    EXPECT_EQ(0u, file->pendingWriteBytes());
    if (continued) out.write('s');
    out.close();
    dir->finishFile(*file);
    auto stored = readObjectRanges(*store, name);
    ASSERT_TRUE(stored && *stored == (continued ? data + 's' : data));
  }
}

TEST(DirectWriterTest, VersityAbandonAndStopCancelActiveFiles) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Temp scratch;
  auto options = testS3Options();
  S3FaultProxy proxy(options.endpoint);
  options.endpoint = proxy.endpoint();
  auto store = std::make_shared<S3ObjectStore>(options);
  auto prefix = "direct-cancel-" + newUuid() + '/';
  ObjectDirFactory factory(store, "fixture", "writer", prefix, 32 << 20,
                           ObjectAccess::WRITE, std::stop_token(), scratch.path);
  std::string data(objectSinglePutBytes + 1, 'x');
  for (bool stop : {false, true}) {
    auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
    auto name = std::to_string(stop);
    auto key = prefix + name;
    auto before = proxy.counts();
    auto paused = proxy.pausedRequests();
    proxy.next({.method = "PUT", .path = '/' + options.bucket + '/' + key, .partNumber = 1},
               S3FaultProxy::DELAY_AND_DROP);
    auto file = dir->createFile(name);
    OutputStream out(file.get());
    auto release = scope_guard([&] { proxy.releaseDelayed(); });
    out.writeBytes(data);
    out.flush(true);
    ASSERT_TRUE(poll([&] { return proxy.pausedRequests() > paused; }));
    if (stop) dir->stopWrites();
    else dir->abandonFile(name);
    EXPECT_THROW(out.close(), FileIOException);
    file.reset();
    EXPECT_EQ(before.aborts + 1, proxy.counts().aborts);
    EXPECT_EQ(before.posts + 1, proxy.counts().posts);
    EXPECT_FALSE(store->probe(key));
    EXPECT_EQ(0u, store->uploadWorkers().stats().allocatedBytes);
  }
}

TEST(DirectWriterTest, VersityAbandonPrefixCancelsSiblingsAndLeavesOtherFiles) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Temp scratch;
  auto options = testS3Options();
  S3ObjectStore origin(options);
  S3FaultProxy proxy(options.endpoint);
  options.endpoint = proxy.endpoint();
  auto store = std::make_shared<S3ObjectStore>(options);
  auto prefix = "direct-abandon-prefix-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(origin, prefix); });
  ObjectDirFactory factory(store, "fixture", "writer", prefix, 32 << 20,
                           ObjectAccess::WRITE, std::stop_token(), scratch.path);
  auto dir = factory.directory(StorageRoot::AUTHORITATIVE, "");
  std::string data(objectSinglePutBytes + 1, 'x');
  std::array<std::unique_ptr<File>, 3> files;
  std::array<OutputStream, 3> outputs{OutputStream(), OutputStream(), OutputStream()};
  auto release = scope_guard([&] { proxy.releaseDelayed(); });
  for (size_t i = 0; i < files.size(); ++i) {
    auto name = i == 2 ? "keep" : "drop-" + std::to_string(i);
    proxy.next({.method = "PUT", .path = '/' + options.bucket + '/' + prefix + name, .partNumber = 1},
               S3FaultProxy::DELAY);
    files[i] = dir->createFile(name, {.mergeOutput = true});
    outputs[i].setFile(files[i].get());
    outputs[i].writeBytes(data);
    outputs[i].flush(true);
  }
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 3; }));
  dir->abandonPrefix("drop-");
  for (size_t i = 0; i < 2; ++i) {
    EXPECT_THROW(outputs[i].close(), FileIOException);
    files[i].reset();
    EXPECT_FALSE(origin.probe(prefix + "drop-" + std::to_string(i)));
  }
  EXPECT_EQ(2u, proxy.counts().aborts);
  proxy.releaseDelayed();
  outputs[2].close();
  dir->finishFile(*files[2]);
  EXPECT_TRUE(origin.probe(prefix + "keep"));
  dir->stopWrites();
  auto late = dir->createFile("late");
  OutputStream out(late.get());
  EXPECT_THROW(out.write('x'), FileIOException);
  EXPECT_FALSE(origin.probe(prefix + "late"));
  EXPECT_EQ(0u, store->uploadWorkers().stats().allocatedBytes);
}

std::vector<std::string> largeStoredRow(LuxirNode& node, std::string_view id) {
  auto req = localReq(node.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("id", id).fields({"body_text", "notes_text"});
  req->execute(-2);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  std::vector<std::string> values;
  auto docs = req->getAllDocs();
  EXPECT_EQ(1u, docs.size());
  for (const auto& doc : docs) {
    for (auto field : {"body_text", "notes_text"}) {
      if (auto* value = find(doc, field)) values.push_back(std::get<std::string>(*value));
    }
  }
  return values;
}

TEST(DirectWriterTest, RejectedIdleMultipartFlushKeepsAcknowledgedRows) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  config.index.max_ram_mb = 0;
  config.index.max_inverter_ram_mb = 256;
  LuxirNode writer(config, Mode::PULL);
  largeStoredSchema(writer);
  ASSERT_TRUE(largeStoredBatch(writer, 0, 40, false).success);
  ASSERT_TRUE(poll([&] {
    return std::ranges::any_of(store->takeRequests(), [](const auto& req) {
      return req.operation == RamObjectStore::PUT_PART;
    });
  }));
  auto index = writer.getCollection("main")->getShard()->requireIndexWriter();
  auto before = index->snapshots.snapshot()->id;
  {
    int rejections = 0;
    Signal::listen("rejectIdleFlushSubmission", [&](void* owner, void* inverter, void*) -> void* {
      if (owner != index.get()) return nullptr;
      ++rejections;
      return inverter;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("rejectIdleFlushSubmission"); });
    CollectionHelper::UpdateBuilder commit;
    auto rejected = CollectionHelper(writer).submit(commit.commit());
    EXPECT_FALSE(rejected.success);
    EXPECT_FALSE(rejected.commit);
    EXPECT_EQ(1, rejections);
    EXPECT_EQ(before, index->snapshots.snapshot()->id);
    EXPECT_FALSE(index->isClosed());
  }
  CollectionHelper::UpdateBuilder commit;
  ASSERT_TRUE(CollectionHelper(writer).submit(commit.commit()).success);
  std::vector<std::pair<std::string, std::string>> expected;
  for (int i = 0; i < 40; ++i) expected.emplace_back(std::to_string(i), std::to_string(i));
  std::ranges::sort(expected);
  EXPECT_EQ(expected, searchRows(writer));
}

TEST(DirectWriterTest, VersityMultipartFlushAndMergeWithOneFreePartSlot) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Temp scratch, localScratch;
  auto options = testS3Options();
  S3ObjectStore origin(options);
  auto prefix = "direct-large-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(origin, prefix); });
  S3FaultProxy writerProxy(options.endpoint), readerProxy(options.endpoint);
  auto config = directWriterConfig(scratch.path, prefix, writerProxy.endpoint());
  config.store.options["s3"]["merge-tail-bytes"] = "64MiB";
  config.store.options["s3"]["stall-timeout-s"] = "60";
  config.index.max_inverter_ram_mb = 256;
  config.index.background_threads = -1;
  LuxirConfig localConfig;
  localConfig.store.backend = "fs";
  localConfig.store.data_dir = localScratch.path;
  LuxirNode writer(config, Mode::PULL), local(localConfig, Mode::PULL);
  largeStoredSchema(writer);
  largeStoredSchema(local);
  auto current = [&] { return writer.getCollection("main")->getShard()->getSnapshots().snapshot(); };
  auto multipart = [](const auto& root) {
    return std::ranges::count_if(root->files, [](const auto& file) { return file.size > objectSinglePutBytes; });
  };
  for (int first : {0, 40}) {
    auto result = largeStoredBatch(writer, first, 40, first != 0);
    ASSERT_TRUE(result.success) << result.error_message;
    if (!first) {
      api::StatsResponse stats;
      std::pmr::monotonic_buffer_resource memory;
      gatherStats(writer, {}, stats, memory);
      auto tails = stats.object_upload_tail_bytes.value_or(0);
      ASSERT_GT(tails, 0u);
      ASSERT_TRUE(stats.memory);
      EXPECT_GE(stats.memory->indexing_budget.reserved_bytes, tails);
      CollectionHelper::UpdateBuilder commit;
      ASSERT_TRUE(CollectionHelper(writer).submit(commit.commit()).success);
    }
    ASSERT_TRUE(largeStoredBatch(local, first, 40, true).success);
    EXPECT_GE(multipart(current()), 1);
  }
  auto readConfig = readerConfig(writerConfig({}, prefix, true), true);
  readConfig.store.options["s3"]["endpoint"] = readerProxy.endpoint();
  LuxirNode reader(readConfig, Mode::PULL);
  auto sameRows = [&] {
    EXPECT_EQ(searchRows(local), searchRows(reader));
    for (auto id : {"0", "79"}) {
      auto expected = largeStoredRow(local, id);
      ASSERT_EQ(2u, expected.size());
      EXPECT_TRUE(expected == largeStoredRow(reader, id));
    }
  };
  sameRows();
  auto before = current();

  std::atomic<int32_t> streams = 0;
  Signal::listen("mergeOutputStreams", [&](void* count, void*, void*) -> void* {
    streams = *(int32_t*)count;
    return nullptr;
  });
  auto stopObserving = scope_guard([] { Signal::unlisten("mergeOutputStreams"); });
  auto* factory = writer.collections().storage().find<ObjectDirFactory>();
  auto& transport = factory->transport();
  auto& workers = transport.uploadWorkers();
  std::vector<ObjectUpload> held;
  std::future<IndexResult> merging;
  std::future<void> foreground;
  auto release = scope_guard([&] {
    for (auto& job : held) job.cancel();
    writerProxy.releaseDelayed();
  });
  std::string part(objectSinglePutBytes + 1, 's');
  for (int i = 0; i < 4; ++i) {
    auto key = prefix + "held-" + std::to_string(i);
    writerProxy.next({.method = "PUT", .path = '/' + options.bucket + '/' + key, .partNumber = 1},
                     S3FaultProxy::DELAY);
    held.push_back(createObject(transport, key, UploadLane::BULK));
    appendUpload(held.back(), part);
  }
  ASSERT_TRUE(poll([&] { return writerProxy.pausedRequests() == 4; }));
  ASSERT_EQ(4 * objectSinglePutBytes, workers.stats().flightBytes);
  merging = std::async(std::launch::async, [&] {
    CollectionHelper::UpdateBuilder merge;
    return CollectionHelper(writer).submit(merge.commit(true, 1));
  });
  ASSERT_TRUE(poll([&] {
    auto stats = workers.stats();
    return stats.waitingForFlight > 0 && stats.flightBytes == 4 * objectSinglePutBytes;
  }));
  foreground = std::async(std::launch::async, [&] {
    auto dir = factory->directory(StorageRoot::AUTHORITATIVE, "");
    auto file = dir->createFile("foreground-test");
    OutputStream out(file.get());
    out.write('f');
    out.close();
    dir->finishFile(*file);
  });
  ASSERT_EQ(std::future_status::ready, foreground.wait_for(8s));
  ASSERT_NO_THROW(foreground.get());
  EXPECT_TRUE(origin.probe(prefix + "foreground-test"));
  EXPECT_EQ(std::future_status::timeout, merging.wait_for(0s));
  writerProxy.releaseDelayed(1);
  auto merged = merging.get();
  ASSERT_TRUE(merged.success) << merged.error_message;
  ASSERT_NE(before->id, current()->id);
  EXPECT_EQ(7, streams.load());
  EXPECT_EQ(1u, writer.getCollection("main")->getShard()->getReaderManager().indexReader.load()->segments().size());
  EXPECT_GE(multipart(current()), 2);
  EXPECT_EQ(3 * objectSinglePutBytes, workers.stats().flightBytes);
  EXPECT_EQ(4u, writerProxy.pausedRequests());

  CollectionHelper::UpdateBuilder localMerge;
  ASSERT_TRUE(CollectionHelper(local).submit(localMerge.commit(true, 1)).success);
  auto gets = readerProxy.counts().gets;
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  sameRows();
  EXPECT_GT(readerProxy.counts().gets, gets);
  auto fetched = readerProxy.trace();
  auto mergedRoot = current();
  EXPECT_TRUE(std::ranges::any_of(mergedRoot->files, [&](const auto& file) {
    return file.size > objectSinglePutBytes && std::ranges::any_of(fetched, [&](const auto& request) {
      return request.method == "GET" && request.path.ends_with('/' + file.name);
    });
  }));
}

TEST(DirectWriterTest, VersityMultipartPartFailureDiscardsAddAndKeepsMergeInputs) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  Temp scratch;
  auto options = testS3Options();
  S3ObjectStore origin(options);
  auto prefix = "direct-part-error-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(origin, prefix); });
  S3FaultProxy proxy(options.endpoint);
  auto config = directWriterConfig(scratch.path, prefix, proxy.endpoint());
  config.store.options["s3"]["max-attempts"] = "1";
  config.index.max_inverter_ram_mb = 256;
  LuxirNode writer(config, Mode::PULL);
  largeStoredSchema(writer);
  ASSERT_TRUE(add(writer, "baseline"));
  auto shard = writer.getCollection("main")->getShard();
  auto failPart = [&] { proxy.next({.method = "PUT", .partNumber = 1}, S3FaultProxy::RESPONSE, 503); };
  auto assertAborted = [&](size_t faultsBefore, size_t traceStart) {
    EXPECT_EQ(faultsBefore + 1, proxy.faultedPuts());
    auto trace = proxy.trace();
    auto failed = std::find_if(trace.begin() + (ptrdiff_t)traceStart, trace.end(), [](const auto& request) {
      return request.partNumber == 1 && request.injectedStatus == 503;
    });
    ASSERT_NE(trace.end(), failed);
    ASSERT_FALSE(failed->uploadId.empty());
    ASSERT_TRUE(poll([&] {
      return std::ranges::any_of(proxy.trace(), [&](const auto& request) {
        return request.method == "DELETE" && request.path == failed->path && request.uploadId == failed->uploadId;
      });
    }));
    auto key = failed->path.substr(options.bucket.size() + 2);
    EXPECT_FALSE(origin.probe(key));
  };
  auto before = shard->getSnapshots().snapshot()->id;
  auto faults = proxy.faultedPuts();
  auto traceStart = proxy.trace().size();
  failPart();
  auto failed = largeStoredBatch(writer, 100, 76, true);
  EXPECT_FALSE(failed.success);
  EXPECT_FALSE(failed.commit);
  EXPECT_TRUE(failed.errors.empty());
  EXPECT_EQ(before, shard->getSnapshots().snapshot()->id);
  EXPECT_FALSE(shard->requireIndexWriter()->isClosed());
  auto addTrace = proxy.trace();
  EXPECT_TRUE(std::none_of(addTrace.begin() + (ptrdiff_t)traceStart, addTrace.end(), [](const auto& request) {
    return request.method == "PUT" && request.path.ends_with("/STATE");
  }));
  assertAborted(faults, traceStart);

  ASSERT_TRUE(largeStoredBatch(writer, 0, 20, true).success);
  ASSERT_TRUE(largeStoredBatch(writer, 20, 20, true).success);
  auto readConfig = readerConfig(writerConfig({}, prefix, true), true);
  LuxirNode reader(readConfig, Mode::PULL);
  auto rows = searchRows(reader);
  ASSERT_EQ(41u, rows.size());
  faults = proxy.faultedPuts();
  traceStart = proxy.trace().size();
  failPart();
  CollectionHelper::UpdateBuilder merge;
  auto result = CollectionHelper(writer).submit(merge.commit(true, 1));
  EXPECT_FALSE(result.success);
  assertAborted(faults, traceStart);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(rows, searchRows(reader));
  auto after = CollectionHelper(writer).index(
      flatdoc("id", "after", "text_w", "needle", "title_s", "stored after"), UpdateMessage::COMMIT);
  ASSERT_TRUE(after.success);
  ASSERT_TRUE(after.commit);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  auto readerRoot = reader.getCollection("main")->getShard()->getSnapshots().snapshot();
  ASSERT_EQ(*after.commit, readerRoot->id);
  rows.emplace_back("after", "stored after");
  std::ranges::sort(rows);
  EXPECT_EQ(rows, searchRows(reader));
}

TEST(DirectWriterTest, FailedMergeLeavesTheObjectThatWonTheName) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  LuxirNode writer(ramWriterConfig(scratch.path), Mode::PULL);
  ASSERT_TRUE(add(writer, "one"));
  ASSERT_TRUE(add(writer, "two"));
  auto shard = writer.getCollection("main")->getShard();
  auto tree = "t/t0/i/" + shard->getSnapshots().snapshot()->id.incarnation + '/';
  std::string key;
  std::string_view winner = "preexisting private output";
  {
    Signal::listen("postingsBeforeCollapse", [&](void* data, void*, void*) -> void* {
      auto& output = *(PostingsWriter*)data;
      key = tree + Postings::getIndexFileName(Postings::segmentKey(output.getSegId(), output.creatorEpoch),
                                             Postings::PRIMARY_FILE);
      EXPECT_EQ(ObjectStore::Outcome::APPLIED,
                store->put(key, std::as_bytes(std::span(winner)), ObjectStore::Condition::createOnly()).outcome);
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("postingsBeforeCollapse"); });
    CollectionHelper::UpdateBuilder merge;
    EXPECT_FALSE(CollectionHelper(writer).submit(merge.commit(true, 1)).success);
  }
  ASSERT_FALSE(key.empty());
  auto saved = readObjectRanges(*store, key);
  ASSERT_TRUE(saved);
  EXPECT_EQ(winner, *saved);
  ASSERT_TRUE(add(writer, "three"));
  EXPECT_EQ(3u, searchRows(writer).size());
}

TEST(DirectWriterTest, RetirementWaitsForTheWindowAndAnOldReader) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  CleanupTime time;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  LuxirNode writer(config, Mode::PULL, time.clock());
  ASSERT_TRUE(add(writer, "one"));
  auto shard = writer.getCollection("main")->getShard();
  auto& registry = shard->getSnapshots();
  auto old = registry.snapshot();
  ASSERT_EQ(2u, old->files.size()); // One physical segment file and the schema.
  auto reader = shard->getReaderManager().getReader();
  ASSERT_TRUE(reader);
  auto prefix = "t/t0/i/" + old->id.incarnation + '/';
  auto dataKey = prefix + old->files.front().name;
  auto manifestKey = prefix + old->manifestName();

  ASSERT_TRUE(add(writer, "two"));
  ASSERT_TRUE(add(writer, "three"));
  ASSERT_TRUE(CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  ASSERT_EQ(2u, registry.snapshot()->files.size());
  ASSERT_NE(old->files.front().name, registry.snapshot()->files.front().name);
  time.advance(99);
  registry.expire();
  EXPECT_TRUE(store->probe(dataKey));
  EXPECT_TRUE(store->probe(manifestKey));

  time.advance(1);
  registry.expire();
  ASSERT_TRUE(poll([&] { return !store->probe(manifestKey); }));
  EXPECT_TRUE(store->probe(dataKey));
  EXPECT_EQ(1, reader->liveDocs());
  std::atomic<int> attempts = 0;
  Signal::listen("ramObjectBeforeRemove", [&](void*, void* data, void*) -> void* {
    return *(std::string_view*)data == dataKey && ++attempts == 1 ? data : nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforeRemove"); });
  reader.reset();
  EXPECT_TRUE(poll([&] { return !store->probe(dataKey); }));
  EXPECT_EQ(2, attempts.load());
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  EXPECT_EQ(3u, searchRows(writer).size());
}

// An idle collection's publications release its reader, so a retired object
// goes once retention passes, without another search.
TEST(DirectWriterTest, IdleCollectionRetiresWithoutASearch) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  CleanupTime time;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  LuxirNode writer(config, Mode::PULL, time.clock());
  ASSERT_TRUE(add(writer, "one"));
  auto shard = writer.getCollection("main")->getShard();
  auto& registry = shard->getSnapshots();
  auto& readers = shard->getReaderManager();
  auto old = registry.snapshot();
  auto dataKey = "t/t0/i/" + old->id.incarnation + '/' + old->files.front().name;
  ASSERT_EQ(1, readers.getReader()->liveDocs());
  readers.idleAfterUs = 0;
  ASSERT_TRUE(add(writer, "two"));
  ASSERT_TRUE(CollectionHelper(writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  ASSERT_NE(old->files.front().name, registry.snapshot()->files.front().name);
  old.reset();
  time.advance(100);
  registry.expire();
  EXPECT_TRUE(poll([&] { return !store->probe(dataKey); }));
}

// Every listed page is a request, so a reopened writer serves before it lists
// its index, and retires what older writers left after that.
TEST(DirectWriterTest, ReopenServesBeforeItListsTheIndex) {
  auto store = std::make_shared<RamObjectStore>(std::chrono::milliseconds(), 2);
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  CleanupTime time;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
  ASSERT_TRUE(add(*writer, "one"));
  auto old = writer->getCollection("main")->getShard()->getSnapshots().snapshot();
  auto tree = "t/t0/i/" + old->id.incarnation + '/';
  auto dropped = tree + old->files.front().name;
  ASSERT_TRUE(add(*writer, "two"));
  ASSERT_TRUE(CollectionHelper(*writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  auto live = writer->getCollection("main")->getShard()->getSnapshots().snapshot();
  ASSERT_NE(old->files.front().name, live->files.front().name);
  writer.reset();
  ASSERT_TRUE(store->probe(dropped));

  auto listed = [&] {
    return std::ranges::any_of(store->takeRequests(), [&](const auto& request) {
      return request.operation == RamObjectStore::LIST && request.key == tree;
    });
  };
  store->takeRequests();
  SignalGate sweep("orphanSweep", 1), swept("orphanSweepDone");
  writer = std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
  EXPECT_EQ(2u, searchRows(*writer).size());
  ASSERT_TRUE(add(*writer, "three"));
  ASSERT_TRUE(CollectionHelper(*writer).indexAll({}, UpdateMessage::COMMIT, 1).success);
  ASSERT_TRUE(sweep.wait());
  EXPECT_FALSE(listed());
  EXPECT_TRUE(store->probe(dropped));

  sweep.open();
  ASSERT_TRUE(swept.wait());
  EXPECT_TRUE(listed());
  auto& registry = writer->getCollection("main")->getShard()->getSnapshots();
  for (const auto& file : registry.snapshot()->files) EXPECT_TRUE(store->probe(tree + file.name)) << file.name;
  time.advance(100);
  registry.expire();
  EXPECT_TRUE(poll([&] { return !store->probe(dropped); }));
  for (const auto& file : registry.snapshot()->files) EXPECT_TRUE(store->probe(tree + file.name)) << file.name;
  writer.reset();
  LuxirNode reopened(config, Mode::PULL, time.clock());
  EXPECT_EQ(3u, searchRows(reopened).size());
}

// A commit can replace a live-docs file the opened commit had, while a merge
// that selected its generation has yet to open it.
TEST(DirectWriterTest, SweepLeavesTheFilesOfARunningMerge) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  CleanupTime time;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  auto files = [](LuxirNode& node) {
    std::set<std::string> names;
    for (const auto& file : node.getCollection("main")->getShard()->getSnapshots().snapshot()->files) names.insert(file.name);
    return names;
  };
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
  std::vector<Doc> docs;
  for (auto id : {"one", "two", "three"}) docs.push_back(flatdoc("id", id, "text_w", "needle", "title_s", "t"));
  ASSERT_TRUE(CollectionHelper(*writer).indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(add(*writer, "four"));
  auto undeleted = files(*writer);
  ASSERT_TRUE(CollectionHelper(*writer).deleteById("one", UpdateMessage::COMMIT).success);
  auto opened = files(*writer);
  writer.reset();

  SignalGate sweep("orphanSweep", 1), swept("orphanSweepDone"), merge("mergeStart", 1);
  writer = std::make_unique<LuxirNode>(config, Mode::PULL, time.clock());
  auto shard = writer->getCollection("main")->getShard();
  shard->getReaderManager().idleAfterUs = 0;
  auto merging = std::async(std::launch::async,
                            [&] { return CollectionHelper(*writer).indexAll({}, UpdateMessage::COMMIT, 1).success; });
  ASSERT_TRUE(merge.wait());
  ASSERT_TRUE(CollectionHelper(*writer).deleteById("two", UpdateMessage::COMMIT).success);
  auto current = files(*writer);
  std::vector<std::string> replaced;
  for (const auto& name : opened) if (!undeleted.contains(name) && !current.contains(name)) replaced.push_back(name);
  ASSERT_EQ(1u, replaced.size());
  auto liveDocs = "t/t0/i/" + shard->getSnapshots().snapshot()->id.incarnation + '/' + replaced.front();
  sweep.open();
  ASSERT_TRUE(swept.wait());
  time.advance(100);
  shard->getSnapshots().expire();
  EXPECT_FALSE(poll([&] { return !store->probe(liveDocs); }, 1s));

  merge.open();
  EXPECT_TRUE(merging.get());
  writer->collections().refreshSharedStorage(writer->getControlExecutor()).get();
  EXPECT_EQ((std::vector<std::pair<std::string, std::string>>{{"four", "stored four"}, {"three", "t"}}), searchRows(*writer));
  EXPECT_EQ(1u, shard->requireIndexWriter()->stats(false, false).segments);
  // The writer lets go of it once the merge is done.
  time.advance(100);
  shard->getSnapshots().expire();
  EXPECT_TRUE(poll([&] { return !store->probe(liveDocs); }));
}

TEST(DirectWriterTest, CloseWaitsForTheSweepAndSkipsItsListing) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  ASSERT_TRUE(add(*writer, "one"));
  writer.reset();

  SignalGate sweep("orphanSweep", 1), swept("orphanSweepDone");
  writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  ASSERT_TRUE(sweep.wait());
  auto closing = std::async(std::launch::async, [&] { writer.reset(); });
  EXPECT_EQ(std::future_status::timeout, closing.wait_for(200ms));
  sweep.open();
  ASSERT_EQ(std::future_status::ready, closing.wait_for(10s));
  EXPECT_TRUE(swept.calls().empty());
  LuxirNode reopened(config, Mode::PULL);
  EXPECT_EQ(1u, searchRows(reopened).size());
}

TEST(DirectWriterTest, SharedReservationFencesBothBootstrapOrders) {
  for (bool directWaits : {false, true}) {
    SCOPED_TRACE(directWaits);
    auto store = std::make_shared<RamObjectStore>();
    auto directClient = store->client();
    auto syncClient = store->client();
    fixtureReader = directClient;
    auto clear = scope_guard([] { fixtureReader.reset(); });
    Temp directScratch, syncScratch;
    auto direct = ramWriterConfig(directScratch.path);
    auto sync = writerConfig(syncScratch.path, "", false);
    std::promise<void> atPut, released;
    auto waiting = atPut.get_future();
    auto release = released.get_future().share();
    auto* loser = directWaits ? directClient.get() : syncClient.get();
    Signal::listen("ramObjectBeforePut", [&](void* client, void* data, void*) -> void* {
      auto& put = *(RamObjectStore::PutAttempt*)data;
      if (client == loser && put.key == ObjectDirFactory::writerReservation) {
        atPut.set_value();
        release.wait();
      }
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforePut"); });
    std::unique_ptr<LuxirNode> syncing;
    std::future<std::unique_ptr<LuxirNode>> writing;
    auto unblock = scope_guard([&] { if (release.wait_for(0s) != std::future_status::ready) released.set_value(); });
    auto openDirect = [&] { return std::make_unique<LuxirNode>(direct, Mode::PULL); };
    if (directWaits) writing = std::async(std::launch::async, openDirect);
    else {
      syncing = std::make_unique<LuxirNode>(sync, Mode::PULL, LuxirNode::Clock::now, syncClient);
      ASSERT_TRUE(add(*syncing, "one"));
    }
    ASSERT_EQ(std::future_status::ready, waiting.wait_for(10s));
    EXPECT_FALSE(store->probe("LAYOUT"));
    if (directWaits) {
      syncing = std::make_unique<LuxirNode>(sync, Mode::PULL, LuxirNode::Clock::now, store->client());
      ASSERT_TRUE(add(*syncing, "one"));
      ASSERT_TRUE(inSync(*syncing));
      released.set_value();
      EXPECT_THROW(writing.get(), ObjectReservationConflict);
      syncing.reset();
      LuxirNode reopened(sync, Mode::PULL, LuxirNode::Clock::now, store->client());
      EXPECT_TRUE(inSync(reopened));
    } else {
      auto writer = openDirect();
      ASSERT_TRUE(add(*writer, "one"));
      released.set_value();
      ASSERT_TRUE(poll([&] { return syncing->getBucketSyncer()->status().state == "stopped"; }));
      writer.reset();
      auto reopened = openDirect();
      EXPECT_EQ(1u, searchRows(*reopened).size());
    }
    auto marker = store->getWhole(ObjectDirFactory::writerReservation, 128);
    ASSERT_TRUE(marker);
    EXPECT_TRUE(marker->bytes.starts_with(directWaits ? "sync:" : "direct:"));
  }
}

TEST(DirectWriterTest, MarkerWithoutLayoutCanReopen) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  auto owner = "direct:" + config.node.id;
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put(ObjectDirFactory::writerReservation,
      std::as_bytes(std::span(owner)), ObjectStore::Condition::createOnly()).outcome);
  LuxirNode writer(config, Mode::PULL);
  EXPECT_TRUE(add(writer, "one"));
  api::StatsResponse stats;
  std::pmr::monotonic_buffer_resource memory;
  gatherStats(writer, {}, stats, memory);
  std::string json;
  ASSERT_TRUE(api::write_json(stats, json));
  EXPECT_EQ(0u, stats.object_retirement_dropped);
  EXPECT_TRUE(json.contains(R"("object_retirement_dropped":)"));
  EXPECT_EQ(0u, stats.object_retirement_pending);
  EXPECT_EQ(0u, stats.object_retirement_retrying);
  auto prometheus = renderPrometheus(stats);
  for (auto name : {"object_retirement_pending", "object_retirement_retrying"}) {
    auto metric = std::string("luxir_") + name;
    EXPECT_TRUE(json.contains('"' + std::string(name) + "\":0"));
    EXPECT_TRUE(prometheus.contains("# TYPE " + metric + " gauge\n"));
    EXPECT_TRUE(prometheus.contains('\n' + metric + " 0\n"));
  }
  EXPECT_EQ(0u, stats.object_upload_tail_bytes);
  EXPECT_EQ(0u, stats.object_upload_flight_bytes);
  EXPECT_GT(stats.object_upload_peak_tail_bytes.value_or(0), 0u);
  EXPECT_GT(stats.object_upload_peak_flight_bytes.value_or(0), 0u);
  for (auto name : {"object_upload_tail_bytes", "object_upload_peak_tail_bytes",
                    "object_upload_flight_bytes", "object_upload_peak_flight_bytes"}) {
    EXPECT_TRUE(json.contains(name));
    EXPECT_TRUE(prometheus.contains(std::string("luxir_") + name + ' '));
  }
}

TEST(DirectWriterTest, SameIdTakeoverFencesOnRefreshWithUnchangedTip) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch, replacement;
  auto config = ramWriterConfig(scratch.path);
  LuxirNode writer(config, Mode::PULL);
  ASSERT_TRUE(add(writer, "one"));
  auto original = writer.getCollection("main")->getShard()->requireIndexWriter();
  config.store.data_dir = replacement.path;
  LuxirNode successor(config, Mode::PULL);
  EXPECT_EQ(original->snapshots.snapshot()->id,
            successor.getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  writer.collections().refreshSharedStorage(writer.getControlExecutor()).get();
  EXPECT_TRUE(original->isClosed());
  EXPECT_THROW((void)CollectionHelper(writer), CollectionUnavailableError);
}

TEST(DirectWriterTest, FailedManifestDistinguishesMissingStateFromReadError) {
  for (bool missing : {false, true}) {
    SCOPED_TRACE(missing);
    auto store = std::make_shared<RamObjectStore>();
    fixtureReader = store->client();
    auto clear = scope_guard([] { fixtureReader.reset(); });
    Temp scratch;
    LuxirNode writer(ramWriterConfig(scratch.path), Mode::PULL);
    ASSERT_TRUE(add(writer, "first"));
    CollectionHelper helper(writer);
    auto index = helper.getIndexWriter();
    auto root = index->snapshots.snapshot();
    auto tree = "t/t0/i/" + root->id.incarnation + '/';
    auto stateKey = tree + "STATE";
    auto manifestPrefix = tree + std::string(Manifest::kPrefix);
    std::atomic<int> stateReads = 0;
    {
      Signal::listen("ramObjectBeforePut", [&](void* client, void* data, void*) -> void* {
        auto& attempt = *(RamObjectStore::PutAttempt*)data;
        if (client != fixtureReader.get() || !attempt.key.starts_with(manifestPrefix)) return nullptr;
        if (missing) store->remove(stateKey);
        return data;
      });
      Signal::listen("ramObjectBeforeWhole", [&](void* client, void* data, void*) -> void* {
        if (client != fixtureReader.get() || *(std::string_view*)data != stateKey) return nullptr;
        ++stateReads;
        return missing ? nullptr : data;
      });
      auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforePut"); Signal::unlisten("ramObjectBeforeWhole"); });
      auto result = helper.index(flatdoc("id", "second"), UpdateMessage::COMMIT);
      EXPECT_FALSE(result.success);
      EXPECT_FALSE(result.commit);
    }
    EXPECT_EQ(1, stateReads.load());
    EXPECT_EQ(missing, index->isClosed());
    if (missing) {
      EXPECT_FALSE(helper.index(flatdoc("id", "third")).success);
    } else {
      ASSERT_TRUE(add(writer, "third"));
    }
  }
}

TEST(DirectWriterTest, TreeRetirementWaitsForColdRangeAndRetriesFailedDelete) {
  auto store = std::make_shared<RamObjectStore>();
  fixtureReader = store->client();
  auto clear = scope_guard([] { fixtureReader.reset(); });
  Temp scratch;
  auto config = ramWriterConfig(scratch.path);
  config.store.retention_ms = 100;
  LuxirNode writer(config, Mode::PULL);
  ASSERT_TRUE(add(writer, "one"));
  auto shard = writer.getCollection("main")->getShard();
  auto snapshot = shard->getSnapshots().snapshot();
  auto segment = snapshot->files.front();
  auto dir = shard->getDirectory();
  auto file = dir->openFile(segment.name); // Versioned source, separate from the writer's manifest-bound cache entry.
  ASSERT_TRUE(file);
  auto prefix = "t/t0/i/" + snapshot->id.incarnation + '/';
  auto key = prefix + segment.name;
  auto original = store->getWhole(key, 8 << 20);
  ASSERT_TRUE(original);
  writer.deleteCollection(CollectionId::of("main"));
  shard.reset();
  auto retired = writer.collections().catalog().owned(snapshot->id.incarnation);
  ASSERT_TRUE(retired.retired_ms);
  auto expired = TenantCatalog::Clock::time_point(std::chrono::milliseconds(*retired.retired_ms + 100));
  TenantCatalog catalog(writer.collections().storage(), "t0", config.node.id, writer.nodeLifetime(), [=] { return expired; });
  catalog.expire();
  EXPECT_FALSE(store->probe(prefix + "STATE"));
  EXPECT_EQ("retiring", catalog.owned(snapshot->id.incarnation).state);
  EXPECT_THROW(dir->openFile(segment.name, {.allowDeferredMissing = true, .size = segment.size}), ReadExpiredError);
  store->takeRequests();
  {
    OperationReadScope reads;
    auto bytes = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
    EXPECT_EQ(original->bytes, std::string_view(bytes.data(), bytes.size()));
  }
  EXPECT_TRUE(std::ranges::any_of(store->takeRequests(), [&](const auto& request) {
    return request.operation == RamObjectStore::RANGE && request.key == key;
  }));
  file.reset();
  {
    bool attempted = false;
    Signal::listen("ramObjectBeforeRemove", [&](void*, void* data, void*) -> void* {
      if (*(std::string_view*)data != key) return nullptr;
      attempted = true;
      return data;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforeRemove"); });
    ASSERT_TRUE(poll([&] { catalog.expire(); return attempted; }));
  }
  EXPECT_EQ("retiring", catalog.owned(snapshot->id.incarnation).state);
  catalog.expire();
  EXPECT_TRUE(objects(*store, prefix).empty());
  EXPECT_TRUE(catalog.read().entries.empty());
}

TEST(DirectWriterTest, CheckedClaimCancelsOnlyItsOwnPut) {
  Temp scratch;
  auto store = std::make_shared<RamObjectStore>();
  CheckedDirFactory factory(std::make_unique<ObjectDirFactory>(store, "fixture", "writer", "", 32 << 20,
      ObjectAccess::WRITE, std::stop_token(), scratch.path), CheckedDirMode::THROW);
  auto claim = factory.directory(StorageRoot::AUTHORITATIVE, "claim", {.account = {}, .writer = true});
  auto old = claim->createFile("old");
  OutputStream out(old.get());
  out.write('a');
  out.close();
  SignalGate put("ramObjectBeforePut", 1, 1, store.get());
  auto result = std::async(std::launch::async, [&] { claim->finishFile(*old); });
  auto release = scope_guard([&] { put.open(); });
  ASSERT_TRUE(put.wait());
  claim->stopWrites();
  auto next = factory.directory(StorageRoot::AUTHORITATIVE, "claim", {.account = {}, .writer = true});
  auto current = next->createFile("new");
  OutputStream newOut(current.get());
  newOut.write('b');
  newOut.close();
  next->finishFile(*current);
  put.open();
  EXPECT_THROW(result.get(), ObjectStoreError);
  EXPECT_FALSE(store->probe("claim/old"));
  EXPECT_TRUE(store->probe("claim/new"));
}

TEST(DirectWriterTest, RetirementKeepsHintReplacingCancelledDelete) {
  auto store = std::make_shared<RamObjectStore>();
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put("file", {}, ObjectStore::Condition::createOnly()).outcome);
  ObjectRetirement retirement(store);
  SignalGate remove("ramObjectBeforeRemove", 1, 1, store.get(), true);
  std::stop_source first, second;
  retirement.retire("file", first.get_token());
  ASSERT_TRUE(remove.wait());
  first.request_stop();
  retirement.retire("file", second.get_token());
  remove.open();
  ASSERT_TRUE(remove.wait(2));
  EXPECT_TRUE(poll([&] { return !store->probe("file"); }));
}

TEST(DirectWriterTest, RetirementRetriesUnderNewWork) {
  auto store = std::make_shared<RamObjectStore>(1ms);
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put("retry", {}, ObjectStore::Condition::createOnly()).outcome);
  size_t fresh = 0;
  int attempts = 0;
  ObjectRetirement retirement(store, 20ms, 80ms);
  Signal::listen("ramObjectBeforeRemove", [&](void* client, void* data, void*) -> void* {
    if (client != store.get()) return nullptr;
    auto key = *(std::string_view*)data;
    if (key == "retry" && ++attempts == 2) return nullptr;
    if (attempts < 2) retirement.retire("fresh/" + std::to_string(++fresh), std::stop_token());
    return key == "retry" ? data : nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforeRemove"); });
  retirement.retire("retry", std::stop_token());
  EXPECT_TRUE(poll([&] { return !store->probe("retry"); }, 4s));
}

TEST(DirectWriterTest, RetirementNewWorkRunsUnderPersistentRetries) {
  auto store = std::make_shared<RamObjectStore>();
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, store->put("fresh", {}, ObjectStore::Condition::createOnly()).outcome);
  int failed = 0;
  ObjectRetirement retirement(store, 20ms, 80ms);
  Signal::listen("ramObjectBeforeRemove", [&](void* client, void* data, void*) -> void* {
    if (client != store.get() || *(std::string_view*)data == "fresh") return nullptr;
    if (++failed == 4) retirement.retire("fresh", std::stop_token());
    // Four failing transfers keep a retry due by the time the next can run.
    std::this_thread::sleep_for(50ms);
    return data;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("ramObjectBeforeRemove"); });
  for (int i = 0; i < 4; ++i) retirement.retire(std::to_string(i), std::stop_token());
  EXPECT_TRUE(poll([&] { return !store->probe("fresh"); }, 5s));
}

TEST(DirectWriterTest, RetirementRefusesLeasesDuringDeleteAndRetryDelay) {
  auto store = std::make_shared<RamObjectStore>();
  SignalGate remove("ramObjectBeforeRemove", 1, 2, store.get(), true);
  ObjectRetirement retirement(store, 100ms, 1s);
  auto unblock = scope_guard([&] { remove.open(); });
  retirement.retire("retry", std::stop_token());
  ASSERT_TRUE(remove.wait());
  EXPECT_FALSE(retirement.hold("retry"));
  auto held = retirement.hold("held");
  ASSERT_TRUE(held);
  retirement.retire("held", std::stop_token());
  retirement.retire("next", std::stop_token());
  auto before = retirement.stats();
  EXPECT_EQ(3u, before.pending);
  EXPECT_EQ(0u, before.retrying);
  held.reset();
  remove.open(1);
  ASSERT_TRUE(remove.wait(2)); // The other key is running while the failed key waits.
  EXPECT_EQ("next", *(const std::string_view*)remove.calls()[1][1]);
  EXPECT_FALSE(retirement.hold("retry"));
  auto waiting = retirement.stats();
  EXPECT_EQ(3u, waiting.pending);
  EXPECT_EQ(1u, waiting.retrying);
}

TEST(DirectWriterTest, VersityRetirementRetriesLostDeleteReply) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  auto options = testS3Options();
  S3ObjectStore origin(options);
  auto key = "direct-retired-" + newUuid();
  auto cleanup = scope_guard([&] { clean(origin, key); });
  ASSERT_EQ(ObjectStore::Outcome::APPLIED, origin.put(key, {}, ObjectStore::Condition::createOnly()).outcome);
  S3FaultProxy proxy(options.endpoint);
  options.endpoint = proxy.endpoint();
  options.maxAttempts = 1;
  auto store = std::make_shared<S3ObjectStore>(options);
  ObjectRetirement retirement(store, 20ms, 1s);
  proxy.nextDelete(key, S3FaultProxy::LOSE_REPLY);
  proxy.nextDelete(key, S3FaultProxy::DELAY_REPLY);
  retirement.retire(key, std::stop_token());
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 1; }));
  EXPECT_EQ((std::vector<unsigned>{204, 204}), proxy.faultReplies());
  EXPECT_FALSE(origin.probe(key));
  EXPECT_FALSE(retirement.hold(key));
  proxy.releaseDelayed();
  EXPECT_TRUE(poll([&] { return bool(retirement.hold(key)); }));
}

TEST(DirectWriterTest, VersityRetirementUsesShortRetryBeforeLongBackoffs) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  auto options = testS3Options();
  S3ObjectStore origin(options);
  auto prefix = "direct-retired-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(origin, prefix); });
  auto a = prefix + "a";
  auto b = prefix + "b";
  for (const auto& key : {a, b}) {
    ASSERT_EQ(ObjectStore::Outcome::APPLIED, origin.put(key, {}, ObjectStore::Condition::createOnly()).outcome);
  }
  S3FaultProxy proxy(options.endpoint);
  options.endpoint = proxy.endpoint();
  options.maxAttempts = 1;
  auto pathA = '/' + options.bucket + '/' + a;
  auto pathB = '/' + options.bucket + '/' + b;
  proxy.next({.method = "DELETE", .path = pathA}, S3FaultProxy::DELAY, 403, "<Error><Code>AccessDenied</Code></Error>");
  proxy.next({.method = "DELETE", .path = pathB}, S3FaultProxy::RESPONSE, 500);
  proxy.next({.method = "DELETE", .path = pathB}, S3FaultProxy::DELAY, 500);
  proxy.next({.method = "DELETE", .path = pathA}, S3FaultProxy::DELAY);
  proxy.next({.method = "DELETE", .path = pathB}, S3FaultProxy::DELAY);

  using Clock = std::chrono::steady_clock;
  constexpr auto longDelay = 900ms;
  ObjectRetirement retirement(std::make_shared<S3ObjectStore>(options), 100ms, longDelay);
  auto unblock = scope_guard([&] { proxy.releaseDelayed(); });
  retirement.retire(a, {});
  retirement.retire(b, {});
  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 1; }));
  auto first = retirement.stats();
  EXPECT_EQ(2u, first.pending);
  EXPECT_EQ(0u, first.retrying);
  auto firstRefused = Clock::now();
  proxy.releaseDelayed();

  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 2; }));
  auto trace = proxy.trace();
  ASSERT_EQ(3u, trace.size());
  EXPECT_EQ(pathA, trace[0].path);
  EXPECT_EQ(403u, trace[0].injectedStatus);
  EXPECT_EQ(pathB, trace[1].path);
  EXPECT_EQ(500u, trace[1].injectedStatus);
  ASSERT_EQ(pathB, trace[2].path);
  auto retrying = retirement.stats();
  EXPECT_EQ(2u, retrying.pending);
  EXPECT_EQ(2u, retrying.retrying);
  EXPECT_FALSE(retirement.hold(a));
  EXPECT_FALSE(retirement.hold(b));
  auto secondFailed = Clock::now();
  proxy.releaseDelayed();

  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 3; }));
  ASSERT_EQ(pathA, proxy.trace().back().path);
  EXPECT_GE(Clock::now() - firstRefused, longDelay);
  EXPECT_FALSE(retirement.hold(b));
  proxy.releaseDelayed();

  ASSERT_TRUE(poll([&] { return proxy.pausedRequests() == 4; }));
  trace = proxy.trace();
  ASSERT_EQ(5u, trace.size());
  EXPECT_EQ(500u, trace[2].injectedStatus);
  EXPECT_EQ(pathB, trace.back().path);
  EXPECT_GE(Clock::now() - secondFailed, longDelay);
  auto recovering = retirement.stats();
  EXPECT_EQ(1u, recovering.pending);
  EXPECT_EQ(1u, recovering.retrying);
  EXPECT_FALSE(retirement.hold(b));
  proxy.releaseDelayed();
  ASSERT_TRUE(poll([&] { return retirement.stats().pending == 0; }));
  EXPECT_EQ(0u, retirement.stats().retrying);
  EXPECT_FALSE(origin.probe(a));
  EXPECT_FALSE(origin.probe(b));
}

TEST(DirectWriterTest, RetirementCountsDroppedHints) {
  auto store = std::make_shared<RamObjectStore>();
  SignalGate remove("ramObjectBeforeRemove", 1, 1, store.get());
  ObjectRetirement retirement(store);
  auto unblock = scope_guard([&] { remove.open(); });
  retirement.retire("blocked", std::stop_token());
  ASSERT_TRUE(remove.wait());
  for (size_t i = 1; i <= 65'536; ++i) retirement.retire(std::to_string(i), std::stop_token());
  auto stats = retirement.stats();
  EXPECT_EQ(1u, stats.dropped);
  EXPECT_EQ(65'536u, stats.pending);
  EXPECT_EQ(0u, stats.retrying);
}

TEST(DirectWriterTest, VersityCommitRestartAndFence) {
  if (!versityConfigured()) GTEST_SKIP() << "no S3 test server (tools/s3-test-server)";
  if (!proxyOrigin()) GTEST_SKIP() << "the proxy needs an HTTP origin";
  auto options = testS3Options();
  S3ObjectStore store(options);
  auto prefix = "luxir-direct-" + newUuid() + '/';
  auto cleanup = scope_guard([&] { clean(store, prefix); });
  Temp firstScratch, nextScratch, replacementScratch;
  S3FaultProxy writerProxy(options.endpoint), readerProxy(options.endpoint);
  auto config = directWriterConfig(firstScratch.path, prefix, writerProxy.endpoint());
  auto readConfig = readerConfig(writerConfig({}, prefix, true), true);
  readConfig.store.options["s3"]["endpoint"] = readerProxy.endpoint();
  S3FaultProxy::Counts writerCounts, readerCounts;
  auto count = [](const S3FaultProxy& proxy, S3FaultProxy::Counts& previous, std::string_view phase) {
    auto current = proxy.counts();
    S3FaultProxy::Counts delta{current.puts - previous.puts, current.gets - previous.gets,
                              current.heads - previous.heads, current.lists - previous.lists};
    fmt::print("direct storage {}: PUT {} GET {} HEAD {} LIST {}\n",
               phase, delta.puts, delta.gets, delta.heads, delta.lists);
    previous = current;
    return delta;
  };
  auto addGenerated = [](LuxirNode& node, std::string title) {
    CollectionHelper::UpdateBuilder update;
    update.add(flatdoc("text_w", "needle", "title_s", std::move(title))).returnIds().commit();
    return CollectionHelper(node).submit(update);
  };

  auto writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  count(writerProxy, writerCounts, "writer bootstrap");
  SchemaBuilder schema;
  schema.idMode(api::SchemaDef::IdMode::GENERATE);
  schema.set(*writer->getCollection("main"));
  count(writerProxy, writerCounts, "set generated IDs");
  auto firstAdd = addGenerated(*writer, "one");
  ASSERT_TRUE(firstAdd.success);
  ASSERT_EQ(1u, firstAdd.ids.size());
  auto first = count(writerProxy, writerCounts, "writer commit");
  EXPECT_EQ(3u, first.puts); // Segment, immutable manifest, then STATE.
  EXPECT_EQ(1u, first.gets);
  EXPECT_EQ(0u, first.heads);
  EXPECT_EQ(0u, first.lists);
  LuxirNode reader(readConfig, Mode::PULL);
  count(readerProxy, readerCounts, "reader open");
  auto original = searchRows(reader);
  count(readerProxy, readerCounts, "reader search");
  ASSERT_EQ(1u, original.size());
  EXPECT_EQ("one", original.front().second);
  EXPECT_EQ(firstAdd.ids.front(), original.front().first);
  EXPECT_FALSE(original.front().first.empty());
  writer.reset();
  EXPECT_FALSE(std::filesystem::exists(firstScratch.path / "t"));

  config.store.data_dir = nextScratch.path;
  writer = std::make_unique<LuxirNode>(config, Mode::PULL);
  count(writerProxy, writerCounts, "writer restart");
  std::string secondId;
  {
    Signal::listen("commitDataSync", [&](void*, void*, void*) -> void* {
      writerProxy.next(S3FaultProxy::DELAY); // Let the immutable manifest through.
      writerProxy.next(S3FaultProxy::DELAY, 1, 1h); // Pause STATE before it reaches the bucket.
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("commitDataSync"); });
    auto append = std::async(std::launch::async, [&] { return addGenerated(*writer, "two"); });
    auto release = scope_guard([&] { writerProxy.releaseDelayed(); });
    ASSERT_TRUE(poll([&] { return writerProxy.counts().puts == writerCounts.puts + 3 && writerProxy.inFlight() == 1; }));
    reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
    EXPECT_EQ(original, searchRows(reader));
    count(readerProxy, readerCounts, "reader refresh before STATE");
    EXPECT_EQ(std::future_status::timeout, append.wait_for(0s));
    writerProxy.releaseDelayed();
    auto secondAdd = append.get();
    ASSERT_TRUE(secondAdd.success);
    ASSERT_EQ(1u, secondAdd.ids.size());
    secondId = secondAdd.ids.front();
    EXPECT_NE(firstAdd.ids.front(), secondId);
  }
  auto second = count(writerProxy, writerCounts, "writer append commit");
  EXPECT_EQ(3u, second.puts);
  EXPECT_EQ(2u, second.gets);
  EXPECT_EQ(0u, second.heads);
  EXPECT_EQ(0u, second.lists);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  count(readerProxy, readerCounts, "reader refresh");
  auto appended = searchRows(reader);
  count(readerProxy, readerCounts, "reader search after refresh");
  ASSERT_EQ(2u, appended.size());
  EXPECT_EQ(writer->getCollection("main")->getShard()->getSnapshots().snapshot()->id,
            reader.getCollection("main")->getShard()->getSnapshots().snapshot()->id);
  EXPECT_TRUE(std::ranges::contains(appended, original.front()));
  EXPECT_TRUE(std::ranges::contains(appended, std::pair(secondId, std::string("two"))));

  config.store.data_dir = replacementScratch.path;
  LuxirNode replacement(config, Mode::PULL);
  EXPECT_FALSE(addGenerated(*writer, "fenced").success);
  EXPECT_THROW(addGenerated(*writer, "fenced again"), CollectionUnavailableError);
  reader.collections().refreshSharedStorage(reader.getControlExecutor()).get();
  EXPECT_EQ(appended, searchRows(reader));
}

} // namespace
} // namespace luxir::test
