// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <future>
#include <latch>
#include <string>
#include <thread>
#include <vector>

#include "test/LuxirTest.h"
#include "test/HttpReq.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/server/HttpServer.h"
#include "luxir/util/Signal.h"

namespace luxir::test {

using namespace std::chrono_literals;

// What a request that has nothing to do with a busy one still gets.  A held
// request stands for a slow one, so no assertion compares timings.
class NoisyNeighborTest : public LuxirTest {
protected:
  // Every search but the first of its shape counts as cheap, on any machine.
  static LuxirConfig config() {
    LuxirConfig config;
    config.server.workers = 2;
    config.search.cheap_max_us = 60'000'000;
    return config;
  }
  LuxirNode node{config()};
  // One shard thread, so every connection shares it.
  HttpServer server{node, 1, 0};

  void SetUp() override {
    server.start();
    for (auto collection : {"noisy", "quiet"}) {
      auto response = post(collection, "_update", R"({"docs":[{"id":"a"}],"commit":{}})");
      ASSERT_EQ(200, response.result_int()) << response.body();
    }
  }
  void TearDown() override { server.shutdown(); }

  http::response<http::string_body> post(std::string_view collection, std::string_view action, std::string body,
                                         std::chrono::steady_clock::duration timeout = {}) {
    return httpRequest(server.getPort(), http::verb::post,
                       "/collections/" + std::string(collection) + "/" + std::string(action), std::move(body),
                       "application/json", timeout);
  }

  static std::string all(int maxParallel) {
    return R"({"query":{"all":true},"max_parallel":)" + std::to_string(maxParallel) + "}";
  }

  // Holds `count` searches of "noisy" as they start to execute, and expects a
  // search of "quiet" on another connection to be answered meanwhile.
  void expectQuietSearchCompletes(int noisyMaxParallel, int count = 1, int quietMaxParallel = 0) {
    std::promise<void> release;
    auto released = release.get_future().share();
    std::latch entered(count);
    std::atomic<int> taken{0};
    Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
      if (((SearchRequest*)request)->proto.collection != "noisy" || taken.fetch_add(1) >= count) return nullptr;
      entered.count_down();
      released.wait_for(60s);
      return nullptr;
    });
    std::vector<std::future<http::response<http::string_body>>> noisy;
    for (int i = 0; i < count; i++) {
      noisy.push_back(std::async(std::launch::async, [&] { return post("noisy", "_search", all(noisyMaxParallel)); }));
    }
    waitForLatch(entered);
    try {
      auto quiet = post("quiet", "_search", all(quietMaxParallel), 5s);
      EXPECT_EQ(200, quiet.result_int()) << quiet.body();
    } catch (const boost::system::system_error& e) {
      ADD_FAILURE() << "the search of \"quiet\" waited for the one of \"noisy\": " << e.what();
    }
    release.set_value();
    for (auto& search : noisy) EXPECT_EQ(200, search.get().result_int());
    Signal::unlisten("searchPrepare");
  }

  SearchScheduler::Stats stats() { return node.getSearchEngine().schedulerStats(); }

  static bool waitUntil(auto condition) {
    for (auto end = std::chrono::steady_clock::now() + 30s; !condition(); std::this_thread::sleep_for(1ms)) {
      if (std::chrono::steady_clock::now() > end) return false;
    }
    return true;
  }

  // Runs it until its cost is known: that is learned after the reply.
  void warm(int maxParallel) {
    auto cheap = [&] { auto s = stats(); return s.receiver + s.light; };
    ASSERT_TRUE(waitUntil([&, before = cheap()] {
      post("quiet", "_search", all(maxParallel));
      return cheap() > before;
    }));
  }
};

TEST_F(NoisyNeighborTest, arenaSearchLeavesItsShardFree) { expectQuietSearchCompletes(1); }

TEST_F(NoisyNeighborTest, defaultSearchLeavesItsShardFree) { expectQuietSearchCompletes(0); }

// With every worker taken, on the shard's own thread or on a light one.
TEST_F(NoisyNeighborTest, cheapSearchNeedsNoWorker) {
  warm(0);
  expectQuietSearchCompletes(0, 2, 0);
}
TEST_F(NoisyNeighborTest, cheapSearchOffItsShardNeedsNoWorker) {
  warm(1);
  auto light = stats().light;
  expectQuietSearchCompletes(0, 2, 1);
  EXPECT_EQ(light + 1, stats().light);
}

// A failed search does not make the next one look cheap.
TEST_F(NoisyNeighborTest, failedSearchTeachesNothing) {
  for (int i = 0; i < 3; i++) {
    EXPECT_EQ(400, post("quiet", "_search", R"({"query":{"expr":{"q":"((("}}})").result_int());
    ASSERT_TRUE(waitUntil([&] { return stats().queueRunning == 0; }));
  }
  EXPECT_EQ(3u, stats().queued);
}

// A search that waits for a worker answers at its time limit, although every
// worker stays taken: on its own, and after a wait for a commit.
TEST_F(NoisyNeighborTest, timeoutEndsAWaitingSearch) {
  std::promise<void> release;
  auto released = release.get_future().share();
  std::latch entered(2);
  std::atomic<int> executed{0};
  Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
    if (((SearchRequest*)request)->proto.collection == "quiet") executed++;
    else entered.count_down(), released.wait_for(60s);
    return nullptr;
  });
  std::vector<std::future<http::response<http::string_body>>> noisy;
  for (int i = 0; i < 2; i++) {
    noisy.push_back(std::async(std::launch::async, [&] { return post("noisy", "_search", all(0)); }));
  }
  waitForLatch(entered);
  auto future = node.getCollection("quiet")->getShard()->getIndexWriter()->snapshots.snapshot()->id;
  future.index_gen++;
  for (const auto& query : {std::string(), "&min_commit=" + future.token()}) {
    try {
      auto late = post("quiet", "_search?timeout_ms=100" + query, all(1), 30s);
      EXPECT_EQ(503, late.result_int());
      EXPECT_NE(std::string::npos, late.body().find("deadline_exceeded")) << late.body();
    } catch (const boost::system::system_error& e) {
      ADD_FAILURE() << "no answer while the workers were taken: " << e.what();
    }
  }
  EXPECT_EQ(0u, stats().queueWaiting);
  release.set_value();
  for (auto& search : noisy) EXPECT_EQ(200, search.get().result_int());
  EXPECT_EQ(0, executed);
  Signal::unlisten("searchPrepare");
}

// A search that still waits for a worker when its client resets the connection
// leaves the queue and does not run.
TEST_F(NoisyNeighborTest, resetEndsAWaitingSearch) {
  std::promise<void> release;
  auto released = release.get_future().share();
  std::latch entered(2);
  std::atomic<int> executed{0};
  Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
    if (((SearchRequest*)request)->proto.collection == "quiet") executed++;
    else entered.count_down(), released.wait_for(60s);
    return nullptr;
  });
  std::vector<std::future<http::response<http::string_body>>> noisy;
  for (int i = 0; i < 2; i++) {
    noisy.push_back(std::async(std::launch::async, [&] { return post("noisy", "_search", all(0)); }));
  }
  waitForLatch(entered);
  {
    net::io_context context;
    tcp::socket socket(context);
    socket.connect({net::ip::make_address("127.0.0.1"), (unsigned short)server.getPort()});
    http::request<http::string_body> request(http::verb::post, "/collections/quiet/_search", 11, all(0));
    request.prepare_payload();
    http::write(socket, request);
    ASSERT_TRUE(waitUntil([&] { return stats().queueWaiting == 1; }));
    socket.set_option(net::socket_base::linger(true, 0));
    socket.close();  // sends a reset; the destructor would not
  }
  // The shard sees the reset before it answers a later connection.
  EXPECT_EQ(200, httpRequest(server.getPort(), http::verb::get, "/health").result_int());
  EXPECT_TRUE(waitUntil([&] { return stats().queueWaiting == 0; }));
  release.set_value();
  for (auto& search : noisy) EXPECT_EQ(200, search.get().result_int());
  ASSERT_TRUE(waitUntil([&] { return stats().queueWaiting == 0 && stats().queueRunning == 0; }));
  EXPECT_EQ(0, executed);
  Signal::unlisten("searchPrepare");
}

} // namespace luxir::test
