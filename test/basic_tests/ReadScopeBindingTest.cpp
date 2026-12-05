// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include <thread>
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TaskSpawnCounter.h"

namespace luxir::test {

TEST(ReadScopeBindingTest, UnusedScopeAndBindingAllocateNothing) {
  if (!memtrack::counting_enabled) GTEST_SKIP();
  auto* previous = currentReadScope;
  memtrack::AllocScope allocations;
  {
    OperationReadScope owner;
    ReadScopeBinding binding(&owner.scope);
    {
      ReadScopeBinding missing(nullptr);
      if (currentReadScope) std::terminate();
    }
    if (currentReadScope != &owner.scope) std::terminate();
  }
  auto bytes = allocations.bytes();
  EXPECT_EQ(0, bytes);
  EXPECT_EQ(previous, currentReadScope);
}

TEST(ReadScopeBindingTest, InlineEntriesRestoreEvenAfterThrowing) {
  OperationReadScope owner, nested;
  ReadScopeBinding binding(&owner.scope);
  oneapi::tbb::task_arena arena(1);
  for (auto* target : {&arena, (oneapi::tbb::task_arena*)nullptr}) {
    FanoutScope runner(target, FanoutPolicy::EVERY);
    runner.enter([&] {
      EXPECT_EQ(&owner.scope, currentReadScope);
      runner.enter([&] { currentReadScope = &nested.scope; });
      EXPECT_EQ(&owner.scope, currentReadScope);
      EXPECT_THROW(runner.enter([&] {
        currentReadScope = &nested.scope;
        throw std::runtime_error("entry failed");
      }), std::runtime_error);
      EXPECT_EQ(&owner.scope, currentReadScope);
    });
    EXPECT_EQ(&owner.scope, currentReadScope);
  }
}

TEST(ReadScopeBindingTest, EveryInlineFanoutBranchPreservesTheCaller) {
  OperationReadScope owner;
  ReadScopeBinding binding(&owner.scope);
  FanoutGrainGuard grain(FANOUT_GRAIN_NEVER);
  FanoutScope never(nullptr, FanoutPolicy::ADAPTIVE);
  FanoutGrainGuard enabled(50'000);
  FanoutScope adaptive(nullptr, FanoutPolicy::ADAPTIVE);
  auto make = [&](size_t) {
    EXPECT_EQ(&owner.scope, currentReadScope);
    currentReadScope = nullptr;  // Also restore a factory before invoking its child.
    return [&] {
      EXPECT_EQ(&owner.scope, currentReadScope);
      currentReadScope = nullptr;
    };
  };
  auto size = [](size_t) { ADD_FAILURE() << "serial path asked for sizes"; return FanoutSize{}; };
  task_group_fanout(nullptr, 3, FanoutKind::EXHAUSTIVE, size, make);
  for (size_t n : {0u, 1u, 2u}) task_group_fanout(&adaptive, n, FanoutKind::EXHAUSTIVE, size, make);
  task_group_fanout(&never, 4, FanoutKind::EXHAUSTIVE, size, make);
  task_group_fanout(&adaptive, 4, FanoutKind::SERIAL, size, make);
  task_group_fanout(nullptr, 3, make);
  task_group_fanout(&adaptive, 4, make);
  EXPECT_EQ(&owner.scope, currentReadScope);
}

TEST(ReadScopeBindingTest, PublishedAndGroupedAdaptiveChildrenInheritAndRestore) {
  OperationReadScope owner;
  ReadScopeBinding binding(&owner.scope);
  FanoutLoadGuard load;
  FanoutGrainGuard grain(50'000);
  TaskClockGuard clock(0);
  auto caller = std::this_thread::get_id();
  for (auto policy : {FanoutPolicy::EVERY, FanoutPolicy::ADAPTIVE}) {
    FanoutScope runner(nullptr, policy);
    std::atomic<int> completed = 0;
    auto make = [&](size_t) {
      EXPECT_EQ(&owner.scope, currentReadScope);
      currentReadScope = nullptr;
      return [&] {
        EXPECT_EQ(&owner.scope, currentReadScope);
        if (std::this_thread::get_id() == caller) taskClockNsForTests.fetch_add(30'000);
        ++completed;
        currentReadScope = nullptr;
      };
    };
    auto shares = task_group_fanout(&runner, 8, FanoutKind::EXHAUSTIVE, [&](size_t) {
      EXPECT_EQ(&owner.scope, currentReadScope);
      currentReadScope = nullptr;
      return FanoutSize{1, 0};
    }, make);
    runner.join();
    EXPECT_GT(shares, 0);
    EXPECT_EQ(8, completed);
    EXPECT_EQ(&owner.scope, currentReadScope);
    if (policy == FanoutPolicy::EVERY) {
      task_group_fanout(&runner, 3, make);
      runner.join();
      EXPECT_EQ(11, completed);
    }
  }
}

TEST(ReadScopeBindingTest, CapturesAtSubmissionAndRestoresAStolenWorker) {
  OperationReadScope first, second;
  oneapi::tbb::task_arena arena(2, 1);
  auto caller = std::this_thread::get_id();
  FanoutScope runner(&arena, FanoutPolicy::EVERY);
  for (auto* scope : {&first.scope, &second.scope, (ReadScope*)nullptr}) {
    ReadScopeBinding binding(scope);
    std::promise<void> ran;
    auto ready = ran.get_future();
    runner.spawn([&] {
      EXPECT_NE(caller, std::this_thread::get_id());
      EXPECT_EQ(scope, currentReadScope);
      currentReadScope = &first.scope;
      ran.set_value();
    });
    ready.get();  // The caller does not enter a stealing wait; a worker must execute the share.
    runner.join();
    EXPECT_EQ(scope, currentReadScope);
  }
  std::promise<ReadScope*> observed;
  auto ready = observed.get_future();
  arena.enqueue([&] { observed.set_value(currentReadScope); });
  EXPECT_EQ(nullptr, ready.get());
}

TEST(ReadScopeBindingTest, NestedCancelledAndThrowingTasksRestoreTheWaiter) {
  OperationReadScope owner, waiter, nested;
  ReadScopeBinding binding(&owner.scope);
  oneapi::tbb::task_arena arena(1);
  arena.execute([&] {
    FanoutScope outer(&arena, FanoutPolicy::EVERY);
    outer.spawn([&] {
      EXPECT_EQ(&owner.scope, currentReadScope);
      {
        ReadScopeBinding nestedBinding(&nested.scope);
        auto child = outer.child();
        child.spawn([&] { EXPECT_EQ(&nested.scope, currentReadScope); });
        child.join();
      }
      EXPECT_EQ(&owner.scope, currentReadScope);
      currentReadScope = nullptr;
      throw std::runtime_error("share failed");
    });
    ReadScopeBinding waiting(&waiter.scope);
    EXPECT_THROW(outer.join(), std::runtime_error);
    EXPECT_EQ(&waiter.scope, currentReadScope);
    FanoutScope cancelled(&arena, FanoutPolicy::EVERY);
    cancelled.spawn([] { ADD_FAILURE() << "cancelled share ran"; });
    cancelled.cancel();
    cancelled.join();
    EXPECT_EQ(&waiter.scope, currentReadScope);
  });
  EXPECT_EQ(&owner.scope, currentReadScope);
}

TEST(ReadScopeBindingTest, AsyncNodeCapturesEachWaitIncludingMissingBinding) {
  OperationReadScope owner;
  ReadScope* expected = nullptr;
  BlockerAsyncNode* node = nullptr;
  BlockerAsyncNode blocker([&] {
    EXPECT_EQ(expected, currentReadScope);
    currentReadScope = nullptr;
    node->notify();
  });
  node = &blocker;
  for (auto* scope : {&owner.scope, (ReadScope*)nullptr}) {
    ReadScopeBinding binding(scope);
    expected = scope;
    blocker.wait();
    EXPECT_EQ(scope, currentReadScope);
  }
}

TEST(ReadScopeBindingTest, RequestEntryOverridesAmbientForExplainSerialAndQueued) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "one", "value_i", 7)}, UpdateMessage::COMMIT);
  std::atomic<int> prepared = 0;
  Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
    EXPECT_EQ(&((SearchRequest*)request)->readScope, currentReadScope);
    ++prepared;
    return nullptr;
  });
  auto* ambient = currentReadScope;
  auto source = localReq(helper.getSearchEngine());
  source->collection(helper.collection().getId().name);
  source->topDocs().allQuery().fields({"id"});
  helper.getSearchEngine().explain(source->rawRequest(), {});
  EXPECT_EQ(ambient, currentReadScope);
  for (int mode : {-2, -1, 0, 1}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(helper.collection().getId().name);
    req->topDocs().allQuery().fields({"id"});
    req->engine.submit(*req.get(), mode);
    EXPECT_EQ(ambient, currentReadScope);
    ASSERT_FALSE(req->responses.empty());
    EXPECT_FALSE(hasError(req->responses.back()->proto));
  }
  class QueuedRequest final : public LocalReq {
    std::promise<void>& completed;
  public:
    QueuedRequest(SearchEngine& engine, google::protobuf::Arena& arena, std::promise<void>& completed)
        : LocalReq(engine, arena), completed(completed) {}
    ReplyStatus reply(SearchResponse& response) override {
      EXPECT_NE(&readScope, currentReadScope);
      auto status = LocalReq::reply(response);
      if (response.last) completed.set_value();
      return status;
    }
  };
  std::promise<void> completed;
  auto ready = completed.get_future();
  auto* arena = createArena();
  auto req = LocalReqHandle(arenaCreate<QueuedRequest>(*arena, helper.getSearchEngine(), *arena, completed));
  req->collection(helper.collection().getId().name);
  req->topDocs().allQuery().fields({"id"});
  req->engine.dispatch(*req.get(), 1, SearchEngine::Receiver::MAY_EXECUTE);
  ready.get();
  EXPECT_EQ(ambient, currentReadScope);
  EXPECT_EQ(6, prepared);
}

TEST(ReadScopeBindingTest, DeletesAndMergeBatchesUseOperationOwners) {
  CollectionHelper helper;
  for (int i = 0; i < 3; ++i) {
    helper.index(flatdoc("id", std::to_string(i), "text_t", "one two"), UpdateMessage::COMMIT);
  }
  auto* ambient = currentReadScope;
  std::atomic<int> deletes = 0, batches = 0;
  std::atomic<ReadScope*> merger = nullptr;
  Signal::listen("deleteAppliedToSegment", [&](void*, void*, void*) -> void* {
    EXPECT_NE(nullptr, currentReadScope);
    EXPECT_NE(ambient, currentReadScope);
    ++deletes;
    return nullptr;
  });
  helper.deleteById("0", UpdateMessage::COMMIT);
  EXPECT_GT(deletes, 0);
  Signal::listen("mergeRowMaps", [&](void*, void*, void*) -> void* {
    EXPECT_NE(nullptr, currentReadScope);
    EXPECT_NE(ambient, currentReadScope);
    merger = currentReadScope;
    return nullptr;
  });
  Signal::listen("segmentMergeBody", [&](void*, void*, void*) -> void* {
    EXPECT_EQ(merger.load(), currentReadScope);
    ++batches;
    return nullptr;
  });
  CollectionHelper::UpdateBuilder update;
  update.commit(true, 1);
  ASSERT_TRUE(helper.submit(update).success);
  EXPECT_GT(batches, 0);
  EXPECT_EQ(ambient, currentReadScope);
}

} // namespace luxir::test
