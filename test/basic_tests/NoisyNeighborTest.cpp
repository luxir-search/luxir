// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <atomic>
#include <chrono>
#include <future>
#include <string>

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
  LuxirNode node{LuxirConfig{}};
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

  // Holds a search of "noisy" as it starts to execute, and expects a default
  // search of "quiet" on another connection to be answered meanwhile.
  void expectQuietSearchCompletes(int noisyMaxParallel) {
    std::promise<void> entered, release;
    auto released = release.get_future().share();
    std::atomic<bool> taken{false};
    Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
      if (((SearchRequest*)request)->proto.collection != "noisy" || taken.exchange(true)) return nullptr;
      entered.set_value();
      released.wait_for(60s);
      return nullptr;
    });
    auto noisy = std::async(std::launch::async, [&] {
      return post("noisy", "_search", R"({"query":{"all":true},"max_parallel":)" + std::to_string(noisyMaxParallel) + "}");
    });
    EXPECT_EQ(std::future_status::ready, entered.get_future().wait_for(30s));
    try {
      auto quiet = post("quiet", "_search", R"({"query":{"all":true}})", 5s);
      EXPECT_EQ(200, quiet.result_int()) << quiet.body();
    } catch (const boost::system::system_error& e) {
      ADD_FAILURE() << "the search of \"quiet\" waited for the one of \"noisy\": " << e.what();
    }
    release.set_value();
    EXPECT_EQ(200, noisy.get().result_int());
    Signal::unlisten("searchPrepare");
  }
};

TEST_F(NoisyNeighborTest, arenaSearchLeavesItsShardFree) { expectQuietSearchCompletes(1); }

// Fails: a default search runs on its shard's only thread, so the other
// connections of that shard wait until it ends.  Enable it with the fix.
TEST_F(NoisyNeighborTest, DISABLED_defaultSearchLeavesItsShardFree) { expectQuietSearchCompletes(0); }

} // namespace luxir::test
