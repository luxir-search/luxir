// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <future>
#include <latch>
#include <random>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

#include "test/LuxirTest.h"
#include "luxir/api/luxir_types_json.hpp"
#include "luxir/search/SearchScheduler.h"
#include "luxir/search/SearchShape.h"

namespace luxir::test {

using namespace std::chrono_literals;

TEST(SearchCostsTest, followsTheRecentHigh) {
  auto costs = std::make_unique<SearchCosts>();
  EXPECT_EQ(SearchCosts::UNKNOWN, costs->get(7));
  costs->learn(7, 10, false);  // says nothing about a whole one
  EXPECT_EQ(SearchCosts::UNKNOWN, costs->get(7));
  costs->learn(7, 100, true);
  costs->learn(7, 9000, false);
  EXPECT_EQ(9000u, costs->get(7));
  costs->learn(7, 100, false);
  EXPECT_EQ(9000u, costs->get(7));
  costs->learn(7, 1000, true);
  EXPECT_EQ(8000u, costs->get(7));
  for (int i = 0; i < 100; i++) costs->learn(7, 100, true);
  EXPECT_EQ(100u, costs->get(7));
  EXPECT_EQ(SearchCosts::UNKNOWN, costs->get(7 | 1ull << 40));
}

TEST(SearchCostsTest, sleepingHoldsTheThread) {
  auto start = threadHeldNanos();
  std::this_thread::sleep_for(20ms);
  if (access("/proc/thread-self/schedstat", R_OK) != 0) GTEST_SKIP();
  EXPECT_GE(threadHeldNanos() - start, 15'000'000u);
}

TEST(SearchShapeTest, valuesDoNotCountButStructureDoes) {
  auto shape = [](std::string_view json, std::string_view tenant = "t0") {
    std::pmr::monotonic_buffer_resource mr;
    api::SearchRequest request;
    EXPECT_TRUE(api::read_json(request, json, mr)) << json;
    return searchShape(tenant, request);
  };
  auto term = [](std::string text, std::string field = "title", std::string rest = "") {
    return R"({"collection":"c","query":{"match":{"field":")" + field + R"(","val":")" + text + R"("}})" + rest + "}";
  };
  auto base = shape(term("one"));
  EXPECT_EQ(base, shape(term("other")));
  EXPECT_NE(base, shape(term("one", "body")));
  EXPECT_NE(base, shape(term("one two three")));
  EXPECT_NE(base, shape(term("one"), "t1"));
  EXPECT_EQ(shape(term("one", "title", R"(,"limit":10)")), shape(term("one", "title", R"(,"limit":12)")));
  EXPECT_NE(shape(term("one", "title", R"(,"limit":10)")), shape(term("one", "title", R"(,"limit":1000)")));
  EXPECT_EQ(shape(term("one", "title", R"(,"request_id":"a")")), shape(term("one", "title", R"(,"request_id":"b")")));

  auto facet = [](std::string field) {
    return R"({"collection":"c","ops":{"f":{"field_facet":{"field":")" + field + R"("}}}})";
  };
  EXPECT_NE(shape(facet("a_s")), shape(facet("b_s")));

  auto expr = [](std::string q) { return R"({"collection":"c","query":{"expr":{"q":")" + q + R"("}}})"; };
  EXPECT_EQ(shape(expr("title:one AND price:>=5")), shape(expr("title:two AND price:>=77")));
  EXPECT_NE(shape(expr("title:one")), shape(expr("body:one")));

  auto knn = [](std::string vector) {
    return R"({"collection":"c","query":{"knn":{"field":"v","k":10,"query":)" + vector + "}}}";
  };
  EXPECT_EQ(shape(knn("[0.5,1.5]")), shape(knn("[2.5,3.5]")));
}

class SearchSchedulerTest : public LuxirTest {
protected:
  oneapi::tbb::task_arena arena{1, 0};
  SearchScheduler scheduler{arena, 1, 1000};
  std::promise<void> release;

  void enqueue(const std::string& collection, SearchScheduler::Task task) {
    scheduler.enqueue(collection, std::move(task), {}, SearchScheduler::Clock::time_point::max(), {});
  }

  // Occupies the only worker until `release`.
  void hold() {
    std::latch running(1);
    enqueue("a", [&running, released = release.get_future().share()] {
      running.count_down();
      released.wait_for(60s);
    });
    waitForLatch(running);
  }
};

TEST_F(SearchSchedulerTest, collectionsTakeTurns) {
  hold();
  std::string order;
  for (int i = 0; i < 3; i++) enqueue("a", [&] { order += 'a'; });
  enqueue("b", [&] { order += 'b'; });
  enqueue("c", [&] { order += 'c'; });
  EXPECT_EQ(5u, scheduler.stats().queueWaiting);
  release.set_value();
  // Stopping finishes what waits, and then takes nothing more.
  scheduler.stop();
  EXPECT_EQ("abcaa", order);
  EXPECT_ANY_THROW(enqueue("a", [] {}));
  EXPECT_ANY_THROW(scheduler.runLight([] {}));
}

TEST_F(SearchSchedulerTest, stopAndDeadlineEndAWait) {
  hold();
  std::string order;
  std::stop_source before, during;
  before.request_stop();
  auto never = SearchScheduler::Clock::time_point::max();
  auto add = [&](std::stop_token stop, SearchScheduler::Clock::time_point deadline, char name) {
    scheduler.enqueue("a", [&] { order += "ran"; }, stop, deadline, [&order, name] { order += name; });
  };
  add(before.get_token(), never, 'b');
  add(during.get_token(), never, 'd');
  EXPECT_EQ("b", order);
  during.request_stop();
  EXPECT_EQ("bd", order);
  std::promise<void> late;
  scheduler.enqueue("a", [&] { order += "ran"; }, {}, SearchScheduler::Clock::now() + 5ms, [&] { late.set_value(); });
  EXPECT_EQ(std::future_status::ready, late.get_future().wait_for(60s));
  EXPECT_EQ(0u, scheduler.stats().queueWaiting);
  // The collection's turns go on.
  enqueue("a", [&] { order += 'a'; });
  release.set_value();
  scheduler.stop();
  EXPECT_EQ("bda", order);
}

// Turns, stops and deadlines that meet: each search either runs or ends, once.
TEST_F(SearchSchedulerTest, everyWaitRunsOrEndsOnce) {
  constexpr int COUNT = 2000;
  std::vector<std::atomic<int>> ran(COUNT), ended(COUNT);
  std::vector<std::stop_source> stops(COUNT);
  std::mt19937 random(7);
  std::jthread stopper([&] {
    for (auto& stop : stops) {
      stop.request_stop();
      std::this_thread::sleep_for(5us);
    }
  });
  for (int i = 0; i < COUNT; i++) {
    auto deadline = random() % 3 ? SearchScheduler::Clock::time_point::max()
                                 : SearchScheduler::Clock::now() + std::chrono::microseconds(random() % 2000);
    scheduler.enqueue("c" + std::to_string(i % 5), [&, i] { ran[i]++; }, stops[i].get_token(), deadline,
                      [&, i] { ended[i]++; });
  }
  scheduler.stop();
  EXPECT_EQ(0u, scheduler.stats().queueWaiting);
  for (int i = 0; i < COUNT; i++) ASSERT_EQ(1, ran[i] + ended[i]) << i;
}

TEST_F(SearchSchedulerTest, lightThreadsDoNotWaitForWorkers) {
  hold();
  std::latch ran(10);
  for (int i = 0; i < 10; i++) scheduler.runLight([&] { ran.count_down(); });
  waitForLatch(ran);
  EXPECT_EQ(1u, scheduler.stats().lightThreads);
  release.set_value();
}

} // namespace luxir::test
