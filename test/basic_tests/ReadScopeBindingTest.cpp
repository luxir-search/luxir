// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <barrier>
#include <future>
#include <thread>
#include "luxir/store/CacheRound.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/cache/RangeCache.h"
#include "luxir/util/SharedLazyCell.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/ReadSources.h"
#include "test/TaskSpawnCounter.h"

namespace luxir::test {

namespace {

void expectFrame(ReadScope* scope, const RequestControl* caller) {
  EXPECT_EQ(scope, currentReadScope());
  EXPECT_EQ(caller, currentReadFrame.caller);
}

} // namespace

TEST(ReadScopeBindingTest, UnusedScopeAndBindingAllocateNothing) {
  if (!memtrack::counting_enabled) GTEST_SKIP();
  auto previous = currentReadFrame;
  memtrack::AllocScope allocations;
  {
    OperationReadScope owner;
    RequestControl control;
    ReadFrameBinding binding({&owner.scope, &control});
    {
      ReadFrameBinding missing(ReadFrame::independent());
      if (currentReadScope() || currentReadFrame.caller) std::terminate();
    }
    if (currentReadScope() != &owner.scope || currentReadFrame.caller != &control) std::terminate();
  }
  auto bytes = allocations.bytes();
  EXPECT_EQ(0, bytes);
  expectFrame(previous.scope, previous.caller);
}

TEST(ReadScopeBindingTest, InlineEntriesRestoreEvenAfterThrowing) {
  OperationReadScope owner, nested;
  RequestControl control;
  ReadFrameBinding binding({&owner.scope, &control});
  oneapi::tbb::task_arena arena(1);
  for (auto* target : {&arena, (oneapi::tbb::task_arena*)nullptr}) {
    FanoutScope runner(target, FanoutPolicy::EVERY);
    runner.enter([&] {
      expectFrame(&owner.scope, &control);
      runner.enter([&] { currentReadFrame = {&nested.scope, nullptr}; });
      expectFrame(&owner.scope, &control);
      EXPECT_THROW(runner.enter([&] {
        currentReadFrame = {&nested.scope, nullptr};
        throw std::runtime_error("entry failed");
      }), std::runtime_error);
      expectFrame(&owner.scope, &control);
    });
    expectFrame(&owner.scope, &control);
  }
}

TEST(ReadScopeBindingTest, EveryInlineFanoutBranchPreservesTheCaller) {
  OperationReadScope owner;
  RequestControl control;
  ReadFrameBinding binding({&owner.scope, &control});
  FanoutGrainGuard grain(FANOUT_GRAIN_NEVER);
  FanoutScope never(nullptr, FanoutPolicy::ADAPTIVE);
  FanoutGrainGuard enabled(50'000);
  FanoutScope adaptive(nullptr, FanoutPolicy::ADAPTIVE);
  auto make = [&](size_t) {
    expectFrame(&owner.scope, &control);
    currentReadFrame = {};  // Also restore a factory before invoking its child.
    return [&] {
      expectFrame(&owner.scope, &control);
      currentReadFrame = {};
    };
  };
  auto size = [](size_t) { ADD_FAILURE() << "serial path asked for sizes"; return FanoutSize{}; };
  task_group_fanout(nullptr, 3, FanoutKind::EXHAUSTIVE, size, make);
  for (size_t n : {0u, 1u, 2u}) task_group_fanout(&adaptive, n, FanoutKind::EXHAUSTIVE, size, make);
  task_group_fanout(&never, 4, FanoutKind::EXHAUSTIVE, size, make);
  task_group_fanout(&adaptive, 4, FanoutKind::SERIAL, size, make);
  task_group_fanout(nullptr, 3, make);
  task_group_fanout(&adaptive, 4, make);
  expectFrame(&owner.scope, &control);
}

TEST(ReadScopeBindingTest, PublishedAndGroupedAdaptiveChildrenInheritAndRestore) {
  OperationReadScope owner;
  RequestControl control;
  ReadFrameBinding binding({&owner.scope, &control});
  FanoutLoadGuard load;
  FanoutGrainGuard grain(50'000);
  TaskClockGuard clock(0);
  auto caller = std::this_thread::get_id();
  for (auto policy : {FanoutPolicy::EVERY, FanoutPolicy::ADAPTIVE}) {
    FanoutScope runner(nullptr, policy);
    std::atomic<int> completed = 0;
    auto make = [&](size_t) {
      expectFrame(&owner.scope, &control);
      currentReadFrame = {};
      return [&] {
        expectFrame(&owner.scope, &control);
        if (std::this_thread::get_id() == caller) taskClockNsForTests.fetch_add(30'000);
        ++completed;
        currentReadFrame = {};
      };
    };
    auto shares = task_group_fanout(&runner, 8, FanoutKind::EXHAUSTIVE, [&](size_t) {
      expectFrame(&owner.scope, &control);
      currentReadFrame = {};
      return FanoutSize{1, 0};
    }, make);
    runner.join();
    EXPECT_GT(shares, 0);
    EXPECT_EQ(8, completed);
    expectFrame(&owner.scope, &control);
    if (policy == FanoutPolicy::EVERY) {
      task_group_fanout(&runner, 3, make);
      runner.join();
      EXPECT_EQ(11, completed);
    } else {
      int before = completed;
      detail::publishFanoutShare(&runner, 0, 2, 0, make);
      runner.join();
      EXPECT_EQ(before + 2, completed);
    }
    expectFrame(&owner.scope, &control);
  }
}

TEST(ReadScopeBindingTest, CapturesAtSubmissionAndRestoresAStolenWorker) {
  OperationReadScope first, second;
  RequestControl firstControl, secondControl;
  oneapi::tbb::task_arena arena(2, 1);
  auto caller = std::this_thread::get_id();
  FanoutScope runner(&arena, FanoutPolicy::EVERY);
  for (auto frame : {ReadFrame{&first.scope, &firstControl},
                     ReadFrame{&second.scope, &secondControl},
                     ReadFrame{nullptr, &firstControl}, ReadFrame{}}) {
    ReadFrameBinding binding(frame);
    std::promise<void> ran;
    auto ready = ran.get_future();
    runner.spawn([&] {
      EXPECT_NE(caller, std::this_thread::get_id());
      expectFrame(frame.scope, frame.caller);
      currentReadFrame = {&first.scope, &firstControl};
      ran.set_value();
    });
    ready.get();  // The caller does not enter a stealing wait; a worker must execute the share.
    runner.join();
    expectFrame(frame.scope, frame.caller);
  }
  oneapi::tbb::task_arena oneSeat(1);
  oneSeat.execute([&] {
    for (auto frame : {ReadFrame::independent(), ReadFrame::independent(&first.scope)}) {
      FanoutScope share(&oneSeat, FanoutPolicy::EVERY);
      bool ran = false;
      withReadFrame(frame, [&] {
        share.spawn([&] {
          EXPECT_EQ(caller, std::this_thread::get_id());
          expectFrame(frame.scope, frame.caller);
          ran = true;
          currentReadFrame = {};
          if (frame.scope) throw std::runtime_error("share failed");
        });
      });
      ReadFrameBinding waiter({&second.scope, &secondControl});
      if (frame.scope) {
        EXPECT_THROW(share.join(), std::runtime_error);
      } else {
        share.join();
      }
      EXPECT_TRUE(ran);
      expectFrame(&second.scope, &secondControl);
    }
  });
}

TEST(ReadScopeBindingTest, NestedCancelledAndThrowingTasksRestoreTheWaiter) {
  OperationReadScope owner, waiter, nested;
  RequestControl control, waitingControl;
  ReadFrameBinding binding({&owner.scope, &control});
  oneapi::tbb::task_arena arena(1);
  arena.execute([&] {
    FanoutScope outer(&arena, FanoutPolicy::EVERY);
    outer.spawn([&] {
      expectFrame(&owner.scope, &control);
      withReadScope(&nested.scope, [&] {
        auto child = outer.child();
        child.spawn([&] { expectFrame(&nested.scope, &control); });
        child.join();
      });
      expectFrame(&owner.scope, &control);
      currentReadFrame = {};
      throw std::runtime_error("share failed");
    });
    ReadFrameBinding waiting({&waiter.scope, &waitingControl});
    EXPECT_THROW(outer.join(), std::runtime_error);
    expectFrame(&waiter.scope, &waitingControl);
    FanoutScope cancelled(&arena, FanoutPolicy::EVERY);
    cancelled.spawn([] { ADD_FAILURE() << "cancelled share ran"; });
    cancelled.cancel();
    EXPECT_THROW(cancelled.join(), RequestInterrupted);
    expectFrame(&waiter.scope, &waitingControl);
  });
  expectFrame(&owner.scope, &control);
}

// Unwinding joins the published tasks, but leaves it to the error to say why
// the request stopped.
TEST(ReadScopeBindingTest, UnwoundScopeRecordsNoStop) {
  OperationReadScope owner;
  RequestControl control;
  ReadFrameBinding binding({&owner.scope, &control});
  oneapi::tbb::task_arena arena(1);
  EXPECT_THROW({
    FanoutScope scope(&arena, FanoutPolicy::EVERY);
    scope.spawn([] {});
    throw std::runtime_error("failed before join");
  }, std::runtime_error);
  EXPECT_EQ(RequestControl::StopReason::NONE, control.latchedReason());
}

TEST(ReadScopeBindingTest, AsyncNodeCapturesEachWaitIncludingMissingBinding) {
  OperationReadScope owner;
  RequestControl control;
  ReadFrame expected;
  BlockerAsyncNode* node = nullptr;
  BlockerAsyncNode blocker([&] {
    expectFrame(expected.scope, expected.caller);
    currentReadFrame = {};
    node->notify();
  });
  node = &blocker;
  for (auto frame : {ReadFrame{&owner.scope, &control}, ReadFrame{}}) {
    ReadFrameBinding binding(frame);
    expected = frame;
    blocker.wait();
    expectFrame(frame.scope, frame.caller);
  }
}

TEST(ReadScopeBindingTest, ConcurrentRequestsCanSubstituteTheSamePersistentScope) {
  CollectionHelper helper;
  auto first = localReq(helper.getSearchEngine());
  auto second = localReq(helper.getSearchEngine());
  ResourceReadScope persistent(ReadRole::PERSISTENT);
  std::barrier both(2);
  auto run = [&](SearchRequest* req) {
    ReadFrameBinding binding({&req->readScope, &req->control});
    withReadScope(&persistent.scope, [&] {
      both.arrive_and_wait();
      expectFrame(&persistent.scope, &req->control);
    });
    expectFrame(&req->readScope, &req->control);
  };
  std::jthread worker(run, first.get());
  run(second.get());
}

TEST(ReadScopeBindingTest, NestedSharedBuildMasksAndRestoresOnException) {
  OperationReadScope caller, operation;
  RequestControl control;
  ReadFrameBinding binding({&caller.scope, &control});
  SharedLazyCell<int> outer, inner;
  EXPECT_THROW(outer.getOrCreate([&]() -> std::shared_ptr<int> {
    expectFrame(nullptr, nullptr);
    return withReadScope(&operation.scope, [&]() -> std::shared_ptr<int> {
      auto value = inner.getOrCreate([&] {
        expectFrame(nullptr, nullptr);
        return std::make_shared<int>(7);
      });
      expectFrame(&operation.scope, nullptr);
      EXPECT_EQ(7, *value);
      throw std::runtime_error("build failed");
    });
  }), std::runtime_error);
  expectFrame(&caller.scope, &control);
}

TEST(ReadScopeBindingTest, CrossEngineInlineCompletionUsesAnEmptyFrame) {
  using namespace cache;
  constexpr uint64_t chunk = 64 * 1024;
  constexpr uint64_t bytes = 2 * chunk;
  auto image = std::make_shared<char[]>(bytes);
  image[0] = 'x';
  image[chunk] = 'y';
  class ObservedSource final : public ReadSource {
    RAMReadSource inner;
  public:
    int entries = 0;

    ObservedSource(std::shared_ptr<const char[]> image, uint64_t bytes)
        : inner(std::move(image), bytes, {"ram", "dir", "inc", "file"}) {}
    uint64_t size() const override { return inner.size(); }
    const ReadIdentity& identity() const override { return inner.identity(); }
    Shape shape() const override { return inner.shape(); }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
      expectFrame(nullptr, nullptr);
      ++entries;
      inner.read(ops, std::move(done));
    }
  };
  auto source = std::make_shared<ObservedSource>(image, bytes);
  auto gated = std::make_shared<GatedReadSource>(source);
  int firstPublications = 0;
  CacheOptions firstOptions;
  firstOptions.chunkBytes = chunk;
  firstOptions.testHook = [&](HookPoint point) {
    if (point != HookPoint::FILL_PUBLISHING) return;
    expectFrame(nullptr, nullptr);
    ++firstPublications;
  };
  auto first = std::make_shared<RangeCache>(firstOptions);
  auto firstLedger = first->createLedger(ReadRole::OPERATION, {});
  auto firstFile = first->open(source->identity(), bytes, gated, {});
  OperationReadScope firstScope, secondScope;
  RequestControl firstControl, secondControl;
  auto submitFirst = [&](uint64_t offset) {
    ReadFrameBinding binding({&firstScope.scope, &firstControl});
    auto round = std::make_unique<Round>(first, firstLedger, ReadRole::OPERATION, nullptr);
    round->require({firstFile, ReadExtent(bytes, offset, 1), PartKind::DOCS});
    round->submit();
    expectFrame(&firstScope.scope, &firstControl);
    return round;
  };
  auto finishFirst = [&](Round& round, char value) {
    ReadFrameBinding binding({&firstScope.scope, &firstControl});
    round.wait();
    ASSERT_TRUE(round.ok(0));
    EXPECT_EQ(value, round.view(0)[0]);
    expectFrame(&firstScope.scope, &firstControl);
  };
  auto firstRound = submitFirst(0);
  auto pending = gated->pending();
  ASSERT_EQ(1u, pending.size());
  CacheOptions options;
  options.testHook = [&](HookPoint point) {
    if (point != HookPoint::FILL_PUBLISHING) return;
    expectFrame(nullptr, nullptr);
    gated->complete(pending.front());
  };
  auto second = std::make_shared<RangeCache>(options);
  auto secondLedger = second->createLedger(ReadRole::OPERATION, {});
  {
    ReadFrameBinding binding({&secondScope.scope, &secondControl});
    Round round(second, secondLedger, ReadRole::OPERATION, {});
    round.require({second->open(source->identity(), bytes, source, {}), ReadExtent(bytes, 0, 1), PartKind::DOCS});
    round.submit();
    EXPECT_EQ(1, firstPublications);
    round.wait();
    ASSERT_TRUE(round.ok(0));
    EXPECT_EQ('x', round.view(0)[0]);
    expectFrame(&secondScope.scope, &secondControl);
  }
  finishFirst(*firstRound, 'x');
  firstRound = submitFirst(chunk);
  pending = gated->pending();
  ASSERT_EQ(1u, pending.size());
  EXPECT_EQ(3, source->entries);
  EXPECT_EQ(1, firstPublications);
  {
    ReadFrameBinding sentinel({&secondScope.scope, &secondControl});
    gated->complete(pending.front());
    EXPECT_EQ(2, firstPublications);
    expectFrame(&secondScope.scope, &secondControl);
  }
  finishFirst(*firstRound, 'y');
}

TEST(ReadScopeBindingTest, RequestEntryOverridesAmbientForExplainSerialAndQueued) {
  CollectionHelper helper;
  helper.indexAll({flatdoc("id", "one", "value_i", 7)}, UpdateMessage::COMMIT);
  std::atomic<int> prepared = 0;
  Signal::listen("searchPrepare", [&](void* request, void*, void*) -> void* {
    auto& req = *static_cast<SearchRequest*>(request);
    expectFrame(&req.readScope, &req.control);
    EXPECT_FALSE(req.control.stopToken().stop_possible());
    ++prepared;
    return nullptr;
  });
  OperationReadScope ambientReads;
  RequestControl ambientControl;
  ReadFrameBinding ambientBinding({&ambientReads.scope, &ambientControl});
  auto source = localReq(helper.getSearchEngine());
  source->collection(helper.collection().getId().name);
  source->topDocs().allQuery().fields({"id"});
  helper.getSearchEngine().explain(source->rawRequest(), {}).notes;
  expectFrame(&ambientReads.scope, &ambientControl);
  for (int mode : {-2, -1, 0, 1}) {
    auto req = localReq(helper.getSearchEngine());
    req->collection(helper.collection().getId().name);
    req->topDocs().allQuery().fields({"id"});
    req->engine.submit(*req.get(), mode);
    expectFrame(&ambientReads.scope, &ambientControl);
    ASSERT_FALSE(req->responses.empty());
    EXPECT_FALSE(hasError(req->responses.back()->proto));
  }
  class QueuedRequest final : public LocalReq {
    std::promise<void>& completed;
  public:
    QueuedRequest(SearchEngine& engine, google::protobuf::Arena& arena, std::promise<void>& completed)
        : LocalReq(engine, arena), completed(completed) {}
    ReplyStatus reply(SearchResponse& response) override {
      EXPECT_NE(&readScope, currentReadScope());
      EXPECT_NE(&control, currentReadFrame.caller);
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
  expectFrame(&ambientReads.scope, &ambientControl);
  EXPECT_EQ(6, prepared);
}

TEST(ReadScopeBindingTest, DeletesAndMergeBatchesUseOperationOwners) {
  CollectionHelper helper;
  for (int i = 0; i < 3; ++i) {
    helper.index(flatdoc("id", std::to_string(i), "text_t", "one two"), UpdateMessage::COMMIT);
  }
  OperationReadScope ambientReads;
  RequestControl ambientControl;
  ReadFrameBinding ambientBinding({&ambientReads.scope, &ambientControl});
  std::atomic<int> deletes = 0, batches = 0;
  std::atomic<ReadScope*> merger = nullptr;
  Signal::listen("deleteAppliedToSegment", [&](void*, void*, void*) -> void* {
    EXPECT_NE(nullptr, currentReadScope());
    EXPECT_NE(&ambientReads.scope, currentReadScope());
    EXPECT_EQ(nullptr, currentReadFrame.caller);
    ++deletes;
    return nullptr;
  });
  helper.deleteById("0", UpdateMessage::COMMIT);
  EXPECT_GT(deletes, 0);
  Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
    expectFrame(nullptr, nullptr);
    return nullptr;
  });
  Signal::listen("mergeRowMaps", [&](void*, void*, void*) -> void* {
    EXPECT_NE(nullptr, currentReadScope());
    EXPECT_NE(&ambientReads.scope, currentReadScope());
    EXPECT_EQ(nullptr, currentReadFrame.caller);
    merger = currentReadScope();
    return nullptr;
  });
  Signal::listen("segmentMergeBody", [&](void*, void*, void*) -> void* {
    expectFrame(merger.load(), nullptr);
    ++batches;
    return nullptr;
  });
  CollectionHelper::UpdateBuilder update;
  update.commit(true, 1);
  ASSERT_TRUE(helper.submit(update).success);
  EXPECT_GT(batches, 0);
  expectFrame(&ambientReads.scope, &ambientControl);
}

} // namespace luxir::test
