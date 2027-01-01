// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "luxir/index/SourceWriter.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/util/ReservedHandler.h"
#include "luxir/util/TbbWorkers.h"
#include <boost/asio/bind_allocator.hpp>
#include <boost/asio/any_io_executor.hpp>
#include <boost/asio/io_context.hpp>
#include <boost/asio/post.hpp>

#include "luxir/plugin/Plugin.h"

#include <new>

namespace {
// Wrap real allocations only in this executable. The main test/benchmark binary
// and production server retain their normal allocator and allocation cost.
struct AllocationFailure {
  static thread_local AllocationFailure* active;
  int remaining;
  void* first = nullptr;
  bool released = false;

  explicit AllocationFailure(int remaining) : remaining(remaining) { active = this; }
  ~AllocationFailure() { active = nullptr; }
};
thread_local AllocationFailure* AllocationFailure::active = nullptr;

void recordDelete(void* ptr) {
  auto* failure = AllocationFailure::active;
  if (failure && ptr && ptr == failure->first) failure->released = true;
}
} // namespace

extern "C" void* __real__Znwm(size_t size);
extern "C" void __real__ZdlPv(void* ptr);
extern "C" void __real__ZdlPvm(void* ptr, size_t size);

extern "C" void* __wrap__Znwm(size_t size) {
  auto* failure = AllocationFailure::active;
  if (failure && failure->remaining >= 0 && failure->remaining-- == 0) {
    throw std::bad_alloc();
  }
  void* ptr = __real__Znwm(size);
  if (failure && !failure->first) failure->first = ptr;
  return ptr;
}
extern "C" void __wrap__ZdlPv(void* ptr) {
  recordDelete(ptr);
  __real__ZdlPv(ptr);
}
extern "C" void __wrap__ZdlPvm(void* ptr, size_t size) {
  recordDelete(ptr);
  __real__ZdlPvm(ptr, size);
}

TEST(ResponseAllocationFailureTest, releasesFreshArenaOnEveryAllocationFailure) {
  luxir::initPlugins(luxir::addConfiguredPlugins);
  luxir::TbbWorkerJoin tbbWorkers;
  luxir::LuxirNode node;
  luxir::test::CollectionHelper collection(node, "response_allocation_failure");
  auto request = luxir::test::localReq(node.getSearchEngine());
  request->reader = collection.collection().getReaderManager().getReader();

  bool succeeded = false;
  int constructionFailures = 0;
  for (int failAt = 0; failAt < 16 && !succeeded; ++failAt) {
    bool allocated;
    bool released;
    {
      AllocationFailure failure(failAt);
      try {
        auto* response = luxir::SearchResponse::create(*request, false);
        failure.remaining = -1;
        luxir::releaseArena(&response->arena);
        succeeded = true;
      } catch (const std::bad_alloc&) {
        if (failure.first) ++constructionFailures;
      }
      allocated = failure.first != nullptr;
      released = failure.released;
    }
    // The first successful allocation is createArena()'s combined backing block.
    EXPECT_TRUE(!allocated || released) << "failure at allocation " << failAt;
  }
  EXPECT_GT(constructionFailures, 0);
  EXPECT_TRUE(succeeded);

  auto* final = luxir::SearchResponse::create(*request);
  EXPECT_EQ(&request->arena, &final->arena); // The request still owns the final arena.
}

TEST(ResponseAllocationFailureTest, reservedCompletionCanPostWithHeapExhausted) {
  boost::asio::io_context context;
  boost::asio::any_io_executor executor = context.get_executor();
  luxir::ReservedHandlerAllocator<> allocator;
  int completed = 0;
  auto post = [&] {
    AllocationFailure failure(0);
    boost::asio::post(executor, boost::asio::bind_allocator(allocator, [&] { ++completed; }));
    EXPECT_EQ(0, failure.remaining); // No operator new call was needed.
  };
  ASSERT_NO_THROW(post());
  context.run();
  context.restart();
  ASSERT_NO_THROW(post()); // The first handler returned the reservation.
  context.run();
  EXPECT_EQ(2, completed);
}

// Whichever allocation of a first fetch fails, the reader reads both files
// afterwards: nothing stays latched or half built.
TEST(SourceAllocationFailureTest, fetchRecoversFromEveryAllocationFailure) {
  using namespace luxir;
  RAMDir dir;
  const std::string bodies[] = {R"({"id":"a"})", R"({"id":"b"})"};
  const std::string mapName = Postings::getSourceMapFileName(Postings::segmentKey(0, 1), 1);
  std::vector<FileDescriptor> files;
  SourceMap map;
  for (int i = 0; i < 2; ++i) {
    std::string name = i == 0 ? "v00.1" : "v01.1";
    SourceFileSink sink(dir, name);
    source::FileWriter writer(sink, {}, "test", 0);
    writer.add({.id = {}, .body = bodies[i]});
    writer.finish();
    files.push_back(sink.finish());
    map.files.push_back({name, 1, files.back().size});
    map.addRun(i, 1, (uint32_t)i, 0);
  }
  map.write(dir, mapName, nullptr, &files);

  bool succeeded = false;
  for (int failAt = 0; failAt < 200 && !succeeded; ++failAt) {
    SourceReader reader(dir, mapName, 2, files);
    source::Record record;
    {
      SourceReader::Cursor cursor;
      AllocationFailure failure(failAt);
      try {
        reader.fetch(0, cursor, record);
      } catch (const std::bad_alloc&) {
      }
      succeeded = failure.remaining >= 0;  // every allocation was let through
    }
    SourceReader::Cursor cursor;
    for (int doc = 0; doc < 2; ++doc) {
      auto status = reader.fetch(doc, cursor, record);
      EXPECT_EQ(SourceReader::Status::OK, status) << "doc " << doc << ", failure at allocation " << failAt;
      if (status != SourceReader::Status::OK) continue;
      EXPECT_EQ(bodies[doc], record.body) << "failure at allocation " << failAt;
    }
    EXPECT_TRUE(reader.healthy()) << "failure at allocation " << failAt;
  }
  EXPECT_TRUE(succeeded);
}
