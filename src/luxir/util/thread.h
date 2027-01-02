// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <thread>
#include <utility>
#include <type_traits>
#include <vector>
#include "TaskWork.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "LoadSignal.h"
#include "luxir_util.h"
#include <pthread.h>
#include <algorithm>
#include <oneapi/tbb/flow_graph.h>
#include <oneapi/tbb/info.h>
#include <oneapi/tbb/task_arena.h>
#include <oneapi/tbb/task_group.h>
#include "luxir/util/CrashHandler.h"

namespace luxir {

/// Label the calling thread for ps/top/gdb (15-char kernel limit), and give it
/// an alternate signal stack so a stack overflow on it is reported.
inline void nameThisThread(const char* name) {
#if defined(__APPLE__)
  pthread_setname_np(name);
#else
  pthread_setname_np(pthread_self(), name);
#endif
  installCrashAltStack();
}


/// Threads that can compute at once in an arena of the given max_concurrency.
/// The node arena also reserves a slot per transport thread (see LuxirNode),
/// so its max_concurrency overstates parallelism; cap at the affinity width.
inline int computeWidth(int arenaConcurrency) {
  return std::max(1, std::min(arenaConcurrency, oneapi::tbb::info::default_concurrency()));
}


inline std::atomic<bool> countTaskSpawnsForTests{false};
inline std::atomic<int64_t> taskSpawnsForTests{0};

enum class FanoutPolicy : uint8_t { ADAPTIVE, EVERY };

// Owns lazy publication, cancellation and joining. Null scope pointers still
// mean that the entire subtree must run synchronously on the calling thread.
class FanoutScope {
  oneapi::tbb::task_arena* arena;
  FanoutPolicy policy;
  bool isolatedContext;
  std::atomic<bool> joined{false};
  std::atomic<bool> treePublished = false;
  std::atomic<bool>* publications;
  uint64_t grain;
  // oneTBB's cancellation query is non-const.
  mutable std::optional<oneapi::tbb::task_group_context> context;
  std::optional<oneapi::tbb::isolated_task_group> group;
  // execute() resets the ambient cancellation context even in the same arena.
  // Remember scope-managed entries and tasks so nested groups can bind to the
  // running share's context instead of the arena's default context.
  inline static thread_local oneapi::tbb::task_arena* currentArena = nullptr;

  FanoutScope(oneapi::tbb::task_arena* arena, FanoutPolicy policy,
              bool isolatedContext, uint64_t grain, std::atomic<bool>* publications = nullptr)
      : arena(arena), policy(policy), isolatedContext(isolatedContext),
        publications(publications ? publications : &treePublished),
        grain(grain == 0 && policy == FanoutPolicy::ADAPTIVE ? FANOUT_GRAIN_NEVER : grain) {}

  oneapi::tbb::task_group_status drain() {
    auto status = oneapi::tbb::complete;
    enter([&] {
      // TBB drains and resets its context even when wait rethrows a task error.
      auto finish = scope_guard([&] { joined.store(true, std::memory_order_relaxed); });
      status = group->wait();
    });
    return status;
  }

public:
  FanoutScope(oneapi::tbb::task_arena* arena, FanoutPolicy policy, bool isolatedContext = false)
      : FanoutScope(arena, policy, isolatedContext, fanoutGrainNs.load(std::memory_order_relaxed)) {}
  FanoutScope(const FanoutScope&) = delete;
  FanoutScope& operator=(const FanoutScope&) = delete;

  FanoutScope child(bool isolatedContext = false, uint64_t minGrainNs = 0) const {
    return FanoutScope(arena, policy, isolatedContext, std::max(grain, minGrainNs), publications);
  }
  oneapi::tbb::task_arena* getArena() const { return arena; }
  FanoutPolicy getPolicy() const { return policy; }
  bool publishesEvery() const { return policy == FanoutPolicy::EVERY; }
  uint64_t grainNs() const { return grain; }
  bool published() const { return group.has_value(); }
  bool treeHasPublished() const { return publications->load(std::memory_order_relaxed); }
  bool canceled() const { return context && context->is_group_execution_cancelled(); }
  void cancel() { if (context) context->cancel_group_execution(); }

  template <typename F>
  void enter(F&& f) {
    auto frame = currentReadFrame;
    if (!arena || currentArena == arena) {
      withReadFrame(frame, std::forward<F>(f));
    } else {
      arena->execute([&, frame] {
        ReadFrameBinding binding(frame);
        auto previous = std::exchange(currentArena, arena);
        auto restore = scope_guard([&] { currentArena = previous; });
        std::forward<F>(f)();
      });
    }
  }

  template <typename F>
  void spawn(F&& f) {
    enter([&] {
      // Only the owning thread can see an absent group: no share can run
      // request code until this first spawn has fully constructed the group.
      if (!group) {
        context.emplace(isolatedContext ? oneapi::tbb::task_group_context::isolated
                                        : oneapi::tbb::task_group_context::bound);
        group.emplace(*context);
        publications->store(true, std::memory_order_relaxed);
      }
      // A scope can be reused after join (the stored-field fallback does so).
      // Shares can also spawn while the owner is joining, hence the atomic.
      joined.store(false, std::memory_order_relaxed);
      group->run([f = std::forward<F>(f), taskArena = currentArena, frame = currentReadFrame] {
        ReadFrameBinding binding(frame);
        auto previous = std::exchange(currentArena, taskArena);
        auto restore = scope_guard([&] { currentArena = previous; });
        try { f(); }
        catch (const RequestInterrupted& stop) {
          if (frame.caller) frame.caller->taskFailed(stop);
          throw;
        }
        catch (...) {
          if (frame.caller) frame.caller->taskFailed(std::current_exception());
          throw;
        }
      });
    });
  }

  // Throws if the group was cancelled: a task that had not started never runs, so
  // what the fan-out produced can be incomplete.
  void join() {
    if (!group || drain() != oneapi::tbb::canceled) return;
    if (auto* caller = currentReadFrame.caller) caller->taskCancelled();
    throw RequestInterrupted(RequestControl::StopReason::SCHEDULER_CANCELLED);
  }

  ~FanoutScope() {
    if (!group || joined.load(std::memory_order_relaxed)) return;
    cancel();
    // Not join(): this can unwind an error the request has not recorded yet.
    try { drain(); } catch (...) {}
  }
};

// Hands out the children [begin, end) of a fan-out, the last one first, to streams on
// several threads. Empty once all are taken or the scope is cancelled.
class FanoutClaim {
  struct Cursor {
    FanoutScope& scope;
    size_t begin;
    size_t end;
    size_t streams;
    std::atomic<size_t> taken = 0;

    Cursor(FanoutScope& scope, size_t begin, size_t end, size_t streams)
        : scope(scope), begin(begin), end(end), streams(streams) {}
  };

  std::shared_ptr<Cursor> cursor;
  size_t streamIndex = 0;

public:
  FanoutClaim(FanoutScope& scope, size_t begin, size_t end, size_t streams)
      : cursor(std::make_shared<Cursor>(scope, begin, end, streams)) {}

  FanoutClaim forStream(size_t index) const {
    auto claim = *this;
    claim.streamIndex = index;
    return claim;
  }

  size_t index() const { return streamIndex; }
  size_t streams() const { return cursor->streams; }

  std::optional<size_t> operator()() const {
    if (cursor->scope.canceled()) return std::nullopt;
    pollReadRequest();
    size_t taken = cursor->taken.fetch_add(1, std::memory_order_relaxed);
    if (taken >= cursor->end - cursor->begin) return std::nullopt;
    return cursor->end - 1 - taken;
  }
};

namespace detail {

class FanoutShareTiming {
  uint64_t startNs;
  uint64_t estimatedNs;
public:
  FanoutShareTiming(uint64_t publishedNs, std::thread::id publisher, uint64_t estimatedNs)
      : startNs(TaskClock{}()), estimatedNs(estimatedNs) {
    uint64_t delay = startNs - publishedNs;
    fanoutShareStartDelayNsSum.fetch_add(delay, std::memory_order_relaxed);
    fanoutShareStartDelayCount.fetch_add(1, std::memory_order_relaxed);
    uint64_t maximum = fanoutShareStartDelayNsMax.load(std::memory_order_relaxed);
    while (maximum < delay && !fanoutShareStartDelayNsMax.compare_exchange_weak(
        maximum, delay, std::memory_order_relaxed)) {}
    if (publisher == std::this_thread::get_id()) {
      fanoutSharePublisherRuns.fetch_add(1, std::memory_order_relaxed);
    }
  }
  ~FanoutShareTiming() {
    if (estimatedNs) {
      uint64_t elapsed = TaskClock{}() - startNs;
      fanoutShareRunNsSum.fetch_add(elapsed, std::memory_order_relaxed);
      fanoutShareEstimatedNsSum.fetch_add(estimatedNs, std::memory_order_relaxed);
    }
  }
};

template<class MakeTask>
auto makeFanoutTask(ReadFrame frame, MakeTask& makeTask, size_t i) {
  return withReadFrame(frame, [&] { return makeTask(i); });
}

template<class MakeTask>
void runFanoutTask(ReadFrame frame, MakeTask& makeTask, size_t i) {
  auto task = makeFanoutTask(frame, makeTask, i);
  withReadFrame(frame, task);
}

template <typename Task>
void publishFanoutTask(FanoutScope* tg, uint64_t estimatedNs, Task task) {
  tg->spawn([task = std::move(task), publishedNs = TaskClock{}(),
             publisher = std::this_thread::get_id(), estimatedNs] {
    FanoutShareTiming timing(publishedNs, publisher, estimatedNs);
    LoadScope load(LoadKind::SHARE);
    FanoutCreditScope credit;
    task();
  });
  if (countTaskSpawnsForTests.load(std::memory_order_relaxed)) {
    taskSpawnsForTests.fetch_add(1, std::memory_order_relaxed);
  }
}

// Construct owned children on the caller before handing the share to TBB.
template <typename MakeTask>
void publishFanoutShare(FanoutScope* tg, size_t begin, size_t end,
                        uint64_t estimatedNs, MakeTask& makeTask) {
  auto frame = currentReadFrame;
  using Task = std::decay_t<std::invoke_result_t<MakeTask&, size_t>>;
  if constexpr (requires { makeTask.share(begin, end); }) {
    publishFanoutTask(tg, estimatedNs, withReadFrame(frame, [&] { return makeTask.share(begin, end); }));
  } else if (begin + 1 == end) {
    publishFanoutTask(tg, estimatedNs, makeFanoutTask(frame, makeTask, begin));
  } else {
    std::vector<Task> tasks;
    tasks.reserve(end - begin);
    for (size_t i = begin; i < end; i++) tasks.push_back(makeFanoutTask(frame, makeTask, i));
    publishFanoutTask(tg, estimatedNs, [tasks = std::move(tasks), tg] {
      auto frame = currentReadFrame;
      for (size_t i = tasks.size(); i-- > 0;) {
        if (tg->canceled()) break;
        withReadFrame(frame, tasks[i]);
      }
    });
  }
}

template <typename MakeTask>
concept MakesFanoutStream = requires(MakeTask& maker, FanoutClaim claim) { maker.stream(claim); };

template <MakesFanoutStream MakeTask>
size_t runFanoutRange(ReadFrame frame, MakeTask& maker, size_t begin, size_t end) {
  size_t next = withReadFrame(frame, [&] {
    pollReadRequest();
    return maker.range(begin, end);
  });
  assert(next <= begin);
  return next;
}

template <typename MakeTask>
void runFanoutForward(ReadFrame frame, MakeTask& maker, size_t n) {
  if constexpr (MakesFanoutStream<MakeTask>) {
    if (n) runFanoutRange(frame, maker, 0, n);
  } else {
    for (size_t i = 0; i < n; i++) runFanoutTask(frame, maker, i);
  }
}

inline size_t childrenForCredit(uint64_t missingNs, uint64_t elapsedNs, size_t children, size_t remaining) {
  if (elapsedNs == 0) {
    // The clock gave no rate. Sample a longer range.
    children = std::min(children, remaining);
    return children + std::min(children, remaining - children);
  }
  uint64_t nsPerChild = std::max<uint64_t>(1, elapsedNs / children);
  return (size_t)std::min<uint64_t>(remaining, 1 + (missingNs - 1) / nsPerChild);
}

template <MakesFanoutStream MakeTask>
auto publishFanoutStreams(FanoutScope* tg, size_t begin, size_t end, MakeTask& makeTask,
                          const TaskShares& shares = {}, size_t keep = 0) {
  auto frame = currentReadFrame;
  size_t streams = shares.empty() ? end - begin : shares.size();
  FanoutClaim claim(*tg, begin, end, streams);
  // Build the caller first so shared results can be allocated before publication.
  auto caller = withReadFrame(frame, [&] { return makeTask.stream(claim); });
  if (!caller) {
    runFanoutRange(frame, makeTask, begin, end);
    return caller;
  }
  tg->enter([&] {
    size_t index = 1;
    for (size_t s = 0; s < streams; s++) {
      if (s == keep) continue;
      uint64_t estimate = shares.empty() ? 0 : shares[s].work;
      auto task = withReadFrame(frame, [&] { return makeTask.stream(claim.forStream(index++)); });
      assert(task);
      publishFanoutTask(tg, estimate, std::move(*task));
      fanoutPublishedStreams.fetch_add(1, std::memory_order_relaxed);
    }
  });
  return caller;
}

template <MakesFanoutStream MakeTask>
size_t runEveryFanoutStream(FanoutScope* tg, size_t n, MakeTask& makeTask) {
  auto frame = currentReadFrame;
  if (n == 2) {
    runFanoutRange(frame, makeTask, 0, n);
    return 0;
  }
  // Let the owner open the sources used by its first range before freezing.
  size_t end = runFanoutRange(frame, makeTask, n - 1, n);
  if (tg->canceled()) return 0;
  if (end < 2) {
    if (end) runFanoutRange(frame, makeTask, 0, end);
    return 0;
  }
  auto caller = publishFanoutStreams(tg, 0, end, makeTask);
  if (!caller) return 0;
  withReadFrame(frame, *caller);
  return end - 1;
}

inline void countFanoutOutcome(FanoutOutcome outcome) {
  fanoutOutcomes[(size_t)outcome].fetch_add(1, std::memory_order_relaxed);
}

// A viable split the load budget refused, by the load tier that refused it.
inline FanoutOutcome loadOutcome(LoadClass cls) {
  return cls == LoadClass::IDLE_CORE ? FanoutOutcome::CAPPED
      : cls == LoadClass::SIBLINGS_ONLY ? FanoutOutcome::SIBLINGS_ONLY : FanoutOutcome::SATURATED;
}

}

struct FanoutSize { uint64_t units = 0; uint64_t steal = 0; uint64_t stealNs = 0; };

enum class FanoutKind {
  EXHAUSTIVE,  // Order-free; the last child is the cheapest probe.
  PRUNED,      // Ranked, with a shared competitive bound; worst to best.
  SERIAL       // Caller order under a grain; no publication.
};

// True when the sized fan-out starts the caller at the last child.
inline bool fanoutCallerStartsAtBack(const FanoutScope* tg) {
  return tg && (tg->publishesEvery() || tg->grainNs() != FANOUT_GRAIN_NEVER);
}

// Whether an adaptive fan-out would find a free core now. The siblings of busy ones do not
// count, as they only get larger shares.
inline bool fanoutFindsFreeCore(const FanoutScope* tg) {
  return tg && !tg->publishesEvery() && tg->grainNs() != FANOUT_GRAIN_NEVER
      && LoadRegistry::look() == LoadClass::IDLE_CORE;
}

/// Children are listed so the LAST is what the caller should run first.
/// sizeOf(i) supplies relative work and extra steal cost in site-local units,
/// only after credit is earned. makeTask runs on the caller, may read borrowed
/// state, and returns a callable that owns its captures. A makeTask with
/// share(begin, end) builds each published share whole instead, so that its
/// children can share state: the callable runs children end - 1 down to begin
/// and checks for cancellation between them. A maker with stream(claim) runs
/// pending children inline with range(begin, end) between checks. It returns
/// the new end, at or below begin if it finished more children than requested.
/// At the first split, the caller and every published stream take children from one cursor.
/// The caller's stream may return an empty optional to veto the split.
/// Returns shares published.
template <typename SizeOf, typename MakeTask>
size_t task_group_fanout(FanoutScope* tg, size_t n, FanoutKind kind,
                         SizeOf&& sizeOf, MakeTask&& makeTask) try {
  auto frame = currentReadFrame;
  if (!tg || n < 2) {
    detail::runFanoutForward(frame, makeTask, n);
    return 0;
  }
  if (tg->publishesEvery()) {
    if constexpr (detail::MakesFanoutStream<MakeTask>) {
      return detail::runEveryFanoutStream(tg, n, makeTask);
    } else {
      tg->enter([&] {
        for (size_t i = 0; i + 1 < n; i++) detail::publishFanoutShare(tg, i, i + 1, 0, makeTask);
      });
      detail::runFanoutTask(frame, makeTask, n - 1);
    }
    return n - 1;
  }
  uint64_t grain = tg->grainNs();
  if (grain == FANOUT_GRAIN_NEVER) {
    detail::runFanoutForward(frame, makeTask, n);
    return 0;
  }
  if (n == 2 || kind == FanoutKind::SERIAL) {
    if constexpr (detail::MakesFanoutStream<MakeTask>) {
      if (!tg->canceled()) detail::runFanoutRange(frame, makeTask, 0, n);
    } else {
      for (size_t i = n; i-- > 0;) {
        if (tg->canceled()) break;
        detail::runFanoutTask(frame, makeTask, i);
      }
    }
    return 0;
  }

  std::optional<FanoutCreditScope> credit;
  if (!fanoutTaskStart) credit.emplace();
  size_t begin = 0, end = n;
  uint64_t mark = TaskClock{}();
  size_t markEnd = n;
  size_t ran = 0, nextCheck = 1, published = 0;
  size_t refusalDistance = 1;  // Of a stream maker: children until the check after this one.
  // Idle cores can appear while a long tail is still running.
  constexpr size_t MAX_LOAD_RETRY_DISTANCE = 16;
  bool earnedCredit = false;
  boost::container::small_vector<FanoutSize, 16> sizes;
  boost::container::small_vector<TaskWork, 16> costs;
  while (begin < end) {
    if (tg->canceled()) break;
    if constexpr (detail::MakesFanoutStream<MakeTask>) {
      size_t remaining = end - begin;
      size_t batch = nextCheck - ran;
      // Keep the last chance to earn initial credit. After a refusal,
      // finish in one range if the next check would come too late.
      if (remaining <= 2 || (earnedCredit && batch > remaining - 2)) batch = remaining;
      else batch = std::min(batch, remaining - 2);
      size_t before = end;
      end = detail::runFanoutRange(frame, makeTask, end - batch, end);
      ran += before - end;
      if (end - begin < 2) {
        if (begin < end && !tg->canceled()) detail::runFanoutRange(frame, makeTask, begin, end);
        break;
      }
    } else {
      detail::runFanoutTask(frame, makeTask, --end);
      ++ran;
      // Two children left is the last point a share can be published.
      if (end - begin < 2 || (ran != nextCheck && end - begin != 2)) continue;
    }
    uint64_t now = TaskClock{}();
    uint64_t creditElapsed = now - *fanoutTaskStart;
    // Before initial credit, sample after 1, 2, 4, ... children.
    earnedCredit |= creditElapsed >= grain;
    nextCheck = earnedCredit ? ran + 1 : ran * 2;
    uint64_t dt = now - mark;
    size_t from = markEnd;
    mark = now;
    markEnd = end;
    if (kind == FanoutKind::PRUNED && from == n) continue;
    if (creditElapsed < grain) {
      if constexpr (detail::MakesFanoutStream<MakeTask>) {
        if (earnedCredit) {
          nextCheck = ran + detail::childrenForCredit(grain - creditElapsed, dt, from - end, end - begin);
        }
      }
      continue;
    }
    if (sizes.empty()) {
      sizes.reserve(n);
      for (size_t i = 0; i < n; i++) sizes.push_back(withReadFrame(frame, [&] { return sizeOf(i); }));
    }
    __uint128_t units = 0;
    for (size_t i = end; i < from; i++) units += sizes[i].units;
    if (units == 0 || dt == 0) continue;
    auto scale = [&](uint64_t value) {
      return (uint64_t)std::min<__uint128_t>(
          (__uint128_t)value * dt / units, UINT64_MAX);
    };
    costs.clear();
    costs.reserve(end - begin);
    for (size_t i = begin; i < end; i++) {
      costs.emplace_back(scale(sizes[i].units), taskWorkAdd(scale(sizes[i].steal), sizes[i].stealNs));
    }
    auto shares = planTaskShares(costs, grain, n);
    if (shares.empty()) {
      detail::countFanoutOutcome(FanoutOutcome::NO_SPLIT);
      if constexpr (detail::MakesFanoutStream<MakeTask>) {
        refusalDistance = std::min(refusalDistance, SIZE_MAX / 2) * 2;
        nextCheck = ran + std::min(end - begin, refusalDistance);
      }
      continue;
    }
    auto budget = LoadRegistry::fanoutBudget(grain);
    fanoutTaskStart = now;
    shares = budget.grainNs == FANOUT_GRAIN_NEVER ? TaskShares{}
        : planTaskShares(costs, budget.grainNs, (size_t)budget.maxPublished + 1);
    if (shares.empty()) {
      detail::countFanoutOutcome(detail::loadOutcome(budget.cls));
      if constexpr (detail::MakesFanoutStream<MakeTask>) {
        // A stop and a look are not free: on a busy server most of them are for nothing. The
        // next one comes after a grain of new work at the rate just observed, or later.
        refusalDistance = std::min(refusalDistance, MAX_LOAD_RETRY_DISTANCE / 2) * 2;
        nextCheck = ran + std::min(end - begin, std::max(refusalDistance,
            detail::childrenForCredit(grain, dt, from - end, end - begin)));
      }
      continue;
    }
    size_t keep = shares.size() - 1;
    if (kind == FanoutKind::EXHAUSTIVE) {
      for (size_t s = 0; s < shares.size(); s++) if (shares[s].work >= shares[keep].work) keep = s;
    }
    uint64_t largestPublished = 0;
    auto recordPublication = [&] {
      fanoutShareCreditNsSum.fetch_add(creditElapsed, std::memory_order_relaxed);
      fanoutShareDecisions[std::min(shares.size(), size_t{5}) - 2].fetch_add(1, std::memory_order_relaxed);
      fanoutShareKeptEstimatedNsSum.fetch_add(shares[keep].work, std::memory_order_relaxed);
      detail::countFanoutOutcome(FanoutOutcome::PUBLISHED);
      fanoutPublishedShares.fetch_add(shares.size() - 1, std::memory_order_relaxed);
      fanoutShareLargestPublishedEstimatedNsSum.fetch_add(largestPublished, std::memory_order_relaxed);
    };
    if constexpr (detail::MakesFanoutStream<MakeTask>) {
      auto caller = detail::publishFanoutStreams(tg, begin, end, makeTask, shares, keep);
      if (!caller) {
        detail::countFanoutOutcome(FanoutOutcome::VETOED);
        return 0;
      }
      for (size_t s = 0; s < shares.size(); s++) {
        if (s != keep) largestPublished = std::max(largestPublished, shares[s].work);
      }
      recordPublication();
      withReadFrame(frame, *caller);
      return shares.size() - 1;
    } else {
      tg->enter([&] {
        for (size_t s = 0; s < shares.size(); s++) {
          if (s == keep) continue;
          largestPublished = std::max(largestPublished, shares[s].work);
          detail::publishFanoutShare(tg, begin + shares[s].begin, begin + shares[s].end, shares[s].work, makeTask);
          ++published;
        }
      });
      recordPublication();
    }
    size_t newBegin = begin + shares[keep].begin;
    end = begin + shares[keep].end;
    begin = newBegin;
    mark = now;
    markEnd = end;
  }
  return published;
} catch (const RequestInterrupted& stop) {
  if (auto* caller = currentReadFrame.caller) caller->taskFailed(stop);
  throw;
} catch (...) {
  if (auto* caller = currentReadFrame.caller) caller->taskFailed(std::current_exception());
  throw;
}

/// Unsized sites publish only under EVERY; all others run forward.
template <typename MakeTask>
size_t task_group_fanout(FanoutScope* tg, size_t n, MakeTask&& makeTask) try {
  auto frame = currentReadFrame;
  if (!tg || n < 2 || !tg->publishesEvery()) {
    detail::runFanoutForward(frame, makeTask, n);
    return 0;
  }
  if constexpr (detail::MakesFanoutStream<MakeTask>) {
    return detail::runEveryFanoutStream(tg, n, makeTask);
  } else {
    tg->enter([&] {
      for (size_t i = 0; i + 1 < n; i++) detail::publishFanoutShare(tg, i, i + 1, 0, makeTask);
    });
    detail::runFanoutTask(frame, makeTask, n - 1);
  }
  return n - 1;
} catch (const RequestInterrupted& stop) {
  if (auto* caller = currentReadFrame.caller) caller->taskFailed(stop);
  throw;
} catch (...) {
  if (auto* caller = currentReadFrame.caller) caller->taskFailed(std::current_exception());
  throw;
}


// A simple (but heavyweight) class like a latch so that one can block waiting on an async action to complete.
// When this class waits, it enters the TBB work stealing loop.
class Blocker {
  tbb::flow::graph g;

  // If we don't need to pass data, it might be simpler (or maybe faster) to
  // just use graph.reserve_wait() and graph.release_wait() directly.

public:
  Blocker() : g() {
    g.reserve_wait();
  }

  // If this blocker is used in a loop, call this again to cause the next call to wait() to block again.
  void reserve_wait() {
    g.reserve_wait();
  }

  // enter TBB work-stealing loop until someone else calls blocker.notify()
  void wait() {
    g.wait_for_all();  // this "blocks" (but enters TBB work stealing loop)
  }

  // call this to signal that the async work is done and that the wait() call can return.
  void notify() {
    g.release_wait(); // notifies flow graph that async work has been completed.
  }
};



// A simple (but heavyweight) class like a latch so that one can block waiting on an async action to complete.
// When this class waits, it enters the TBB work stealing loop.
class BlockerAsyncNode {
  using node_t = tbb::flow::async_node<ReadFrame, void*>;
  using gateway_t = node_t::gateway_type;
  tbb::flow::graph g;
  std::function<void()> action;
  node_t asyncNode;

  // If we don't need to pass data, it might be simpler (or maybe faster) to
  // just use graph.reserve_wait() and graph.release_wait() directly.

public:
  BlockerAsyncNode(std::function<void()> action) :
          action(std::move(action)),
          asyncNode(g, tbb::flow::unlimited, [this](ReadFrame frame, gateway_t& gateway) {
            ReadFrameBinding binding(frame);
            gateway.reserve_wait(); // notifies flow graph that async work has been submitted.  Do this first to avoid race conditions.
            this->action(); // do our action after so there is no possibility of notify() being called first!
          } )
  {
  }

  // call this to kick off the async work and then wait for someone to call notify()
  void wait() {
    asyncNode.try_put(currentReadFrame);
    g.wait_for_all();  // this "blocks" (but enters TBB work stealing loop)
  }

  // call this to signal that the async work is done and that the wait() call can return.
  void notify() {
    asyncNode.gateway().release_wait(); // notifies flow graph that async work has been completed.
  }
};


}
