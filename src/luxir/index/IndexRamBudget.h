// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/util/ApiError.h"
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include <boost/container/small_vector.hpp>

namespace luxir {

class MergeBudgetBusy : public ResourceExhaustedError {
public:
  const int64_t minimum;
  const int64_t demand;

  MergeBudgetBusy(int64_t minimum, int64_t demand)
    : ResourceExhaustedError("serial merge reservation unavailable (" + std::to_string(minimum)
          + " bytes)", "index_sort_order_budget"), minimum(minimum), demand(demand) {}
};

class MergeBudgetLimit : public ResourceExhaustedError {
public:
  const int64_t required;
  const int64_t limit;

  MergeBudgetLimit(int64_t required, int64_t limit, const char* code = "merge_posting_workspace_limit", std::string_view resource = "serial merge")
    : ResourceExhaustedError(std::string(resource) + " requires " + std::to_string(required)
          + " bytes; configured limit is " + std::to_string(limit), code),
      required(required), limit(limit) {}
};

// A shared pool of indexing RAM that concurrent work reserves against before
// launching.  There is NO blocking acquire, condition variable, or thread that
// waits for capacity.  Callers that cannot reserve hold their work as data and
// register a callback that capacity releases ping.  The callback only retries
// admission or schedules reclaim work: work waits, threads never do.  That rule
// makes the budget safe to share across TBB task workers, where a thread parked
// on a full budget could be the only thread able to run the task that releases
// it.
//
// Reservation admission remains lock-free: total and reserved are relaxed
// atomics, and tryAcquire uses a CAS.  A small registry mutex serializes merge
// demand, draining-inverter accounting, and callback lifetime.  Callbacks are
// copied while holding that mutex and invoked only after it is released.  The
// lock order at clients is driver/index mutex -> registry mutex; the budget
// never takes a client mutex.
//
// Merge demand reserves dynamic headroom without statically partitioning the
// pool. A draining inverter's non-packet bytes remain reserved until freed,
// but are discounted from pressure because they are on their way out. Retained
// delete packets stay reserved, and are discounted only once retirable: a pass,
// or the commit that claimed them, is then taking them out, and shedding
// inverters for them would only cut segments that make that work slower. A
// live inverter's delete bytes count twice: once in its reservation and once
// for the packet it leaves behind, which stays reserved while its successor
// refills. The pressure predicate is:
//
//   reserved + live inverter delete bytes + min(pending merge demand, total / 2)
//     - draining inverter RAM - retirable packets > total
//
// Shedding against that sum keeps one generation's packets and the next
// generation's inverters inside the pool together.
//
// Demand counts toward pressure only up to half the pool.  Uncapped, a large
// merge's demand (often more than the whole pool) keeps pressure permanently
// true while it waits, so every inverter past the shed floor is flushed at
// the end of its batch: about one tiny segment per bulk, which feeds the
// merge backlog that produced the demand.  With the cap, inverters keep at
// least half the pool and merges wait for the rest; demand values beyond the
// cap (including those from zero-stream partition range batches) are
// operationally identical.  The comparison is performed by subtraction to
// avoid overflow.
//
// Inverters and retained delete work can resynchronize an existing reservation.
// A merge's serial workspace and extra parallel lanes must fit before use.
// Reservation clients include merge row maps, field merges, inverters,
// retained delete packets and delete-application scratch.
// Future reclaimable clients, such as vector index builds, can use the same
// pressure-listener mechanism.
class IndexRamBudget {
  struct CallbackSlot {
    std::mutex mutex;
    std::function<void()> callback;

    explicit CallbackSlot(std::function<void()>&& callback)
      : callback(std::move(callback)) {}

    void notify() noexcept {
      const std::lock_guard<std::mutex> lock(mutex);
      if (!callback) return;
      try {
        callback();
      } catch (...) {
        // Guard destruction and reservation release must remain noexcept.  The
        // next capacity or pressure transition will retry the notification.
      }
    }

    void disable() noexcept {
      const std::lock_guard<std::mutex> lock(mutex);
      callback = {};
    }
  };

  struct MergeDemandEntry {
    std::shared_ptr<CallbackSlot> callback;
    int64_t bytes = 0;
    int64_t requiredLimit = 0;
    int64_t minimumFree = 0;
    uint64_t waitingSince = 0;
    bool registered = true;
  };

  struct PressureEntry {
    std::shared_ptr<CallbackSlot> callback;
    bool registered = true;
  };

public:
  class MergeDemandRegistration {
    IndexRamBudget* budget = nullptr;
    std::shared_ptr<MergeDemandEntry> entry;

    MergeDemandRegistration(IndexRamBudget& budget,
                            std::shared_ptr<MergeDemandEntry>&& entry)
      : budget(&budget), entry(std::move(entry)) {}

    friend class IndexRamBudget;

  public:
    MergeDemandRegistration() = default;
    MergeDemandRegistration(const MergeDemandRegistration&) = delete;
    MergeDemandRegistration& operator=(const MergeDemandRegistration&) = delete;

    MergeDemandRegistration(MergeDemandRegistration&& other) noexcept
      : budget(other.budget), entry(std::move(other.entry)) {
      other.budget = nullptr;
    }

    MergeDemandRegistration& operator=(MergeDemandRegistration&& other) noexcept {
      if (this != &other) {
        reset();
        budget = other.budget;
        entry = std::move(other.entry);
        other.budget = nullptr;
      }
      return *this;
    }

    ~MergeDemandRegistration() { reset(); }

    void publish(int64_t bytes, int64_t minimumFree = 0) {
      assert(bytes >= 0);
      if (budget != nullptr) budget->publishDemand(entry, bytes, minimumFree);
    }

    // Subscribe and read the cap in one critical section. Ordinary capacity
    // releases wake only consumers that also published outstanding demand.
    int64_t watchLimit(int64_t required) {
      const std::lock_guard lock(budget->registryMutex);
      entry->requiredLimit = required;
      return budget->totalBytes();
    }

    void reset() noexcept {
      if (budget == nullptr) return;
      IndexRamBudget* target = budget;
      target->unregisterDemand(entry);
      entry->callback->disable();
      budget = nullptr;
      entry.reset();
    }

    explicit operator bool() const { return budget != nullptr; }
  };

  class PressureRegistration {
    IndexRamBudget* budget = nullptr;
    std::shared_ptr<PressureEntry> entry;

    PressureRegistration(IndexRamBudget& budget,
                         std::shared_ptr<PressureEntry>&& entry)
      : budget(&budget), entry(std::move(entry)) {}

    friend class IndexRamBudget;

  public:
    PressureRegistration() = default;
    PressureRegistration(const PressureRegistration&) = delete;
    PressureRegistration& operator=(const PressureRegistration&) = delete;

    PressureRegistration(PressureRegistration&& other) noexcept
      : budget(other.budget), entry(std::move(other.entry)) {
      other.budget = nullptr;
    }

    PressureRegistration& operator=(PressureRegistration&& other) noexcept {
      if (this != &other) {
        reset();
        budget = other.budget;
        entry = std::move(other.entry);
        other.budget = nullptr;
      }
      return *this;
    }

    ~PressureRegistration() { reset(); }

    void reset() noexcept {
      if (budget == nullptr) return;
      IndexRamBudget* target = budget;
      target->unregisterPressure(entry);
      entry->callback->disable();
      budget = nullptr;
      entry.reset();
    }

    explicit operator bool() const { return budget != nullptr; }
  };

  class Guard {
  public:
    enum class Kind { Work, Draining, Transient, RetainedDeletes, RetirableDeletes };

  private:
    IndexRamBudget* budget = nullptr;
    int64_t bytes = 0;
    int64_t drainingBytes = 0;
    // Delete bytes within `bytes` that pressure counts again while this is Work.
    int64_t deleteBytes = 0;
    Kind kind = Kind::Work;

    friend class IndexRamBudget;

  public:
    Guard() = default;
    Guard(IndexRamBudget& budget, int64_t bytes) : budget(&budget), bytes(bytes) {}
    Guard(const Guard&) = delete;
    Guard& operator=(const Guard&) = delete;

    Guard(Guard&& other) noexcept
      : budget(other.budget), bytes(other.bytes), drainingBytes(other.drainingBytes),
        deleteBytes(other.deleteBytes), kind(other.kind) {
      other.budget = nullptr;
      other.bytes = 0;
      other.drainingBytes = 0;
      other.deleteBytes = 0;
      other.kind = Kind::Work;
    }

    Guard& operator=(Guard&& other) noexcept {
      if (this != &other) {
        release();
        budget = other.budget;
        bytes = other.bytes;
        drainingBytes = other.drainingBytes;
        deleteBytes = other.deleteBytes;
        kind = other.kind;
        other.budget = nullptr;
        other.bytes = 0;
        other.drainingBytes = 0;
        other.deleteBytes = 0;
        other.kind = Kind::Work;
      }
      return *this;
    }

    ~Guard() { release(); }

    void release() noexcept {
      if (budget != nullptr) {
        budget->releaseReservation(bytes, drainingBytes, kind, kind == Kind::Work ? deleteBytes : 0);
        budget = nullptr;
        bytes = 0;
        drainingBytes = 0;
        deleteBytes = 0;
        kind = Kind::Work;
      }
    }

    Guard splitWork(int64_t amount) {
      assert(kind == Kind::Work && !drainingBytes && !deleteBytes && amount >= 0 && amount <= bytes);
      bytes -= amount;
      return Guard(*budget, amount);
    }

    void transferWorkTo(Guard& target, int64_t amount) {
      assert(budget == target.budget && kind == Kind::Work && target.kind == Kind::Work);
      assert(!deleteBytes && !target.deleteBytes && amount >= 0 && amount <= bytes);
      bytes -= amount;
      target.bytes += amount;
    }

    bool tryResize(int64_t newBytes) {
      assert(newBytes >= 0);
      assert(budget != nullptr);
      assert(kind == Kind::Work);
      if (!budget->tryResize(bytes, newBytes)) return false;
      bytes = newBytes;
      return true;
    }

    // Optional work alongside this reservation, including while it drains.
    std::optional<Guard> tryAcquireAdditional(int64_t amount) const {
      return budget ? budget->tryAcquireGuard(amount) : std::optional<Guard>(std::in_place);
    }

    // Unconditionally resizes this reservation, overdrawing the cap like
    // forceAcquire.  Returns true when the pool is over its cap afterwards
    // (never when uncapped), so a resync plus the over-budget check costs a
    // single reservation atomic op.  `newDeleteBytes` is the part of the
    // reservation a flush would leave behind as a packet.
    bool forceResize(int64_t newBytes, int64_t newDeleteBytes = 0) {
      assert(newBytes >= 0);
      assert(newDeleteBytes >= 0 && newDeleteBytes <= newBytes);
      assert(budget != nullptr);
      assert(kind == Kind::Work);
      bool over = budget->forceAdjust(newBytes - bytes, newDeleteBytes - deleteBytes);
      bytes = newBytes;
      deleteBytes = newDeleteBytes;
      return over;
    }

    // Exclude the bytes that a flush retains as a packet. Pressure
    // flushes claim a victim only while global pressure still exists, so
    // concurrent writers cannot all act on the same stale pressure snapshot.
    void markDraining(int64_t retainedBytes = 0) {
      assert(budget != nullptr);
      assert(kind == Kind::Work);
      assert(retainedBytes >= 0 && retainedBytes <= bytes);
      budget->markDraining(bytes - retainedBytes, deleteBytes);
      drainingBytes = bytes - retainedBytes;
      kind = Kind::Draining;
    }

    bool tryMarkDrainingForPressure(int64_t retainedBytes = 0) {
      assert(budget != nullptr);
      assert(kind == Kind::Work);
      assert(retainedBytes >= 0 && retainedBytes <= bytes);
      if (!budget->tryMarkDrainingForPressure(bytes - retainedBytes, deleteBytes)) return false;
      drainingBytes = bytes - retainedBytes;
      kind = Kind::Draining;
      return true;
    }

    // Transfer existing non-draining bytes, charging any excess as packet growth.
    Guard transferToRetainedDeletes(int64_t actual) {
      assert(budget != nullptr && kind == Kind::Draining);
      assert(actual >= 0 && bytes >= drainingBytes);
      int64_t transferred = std::min(actual, nonDrainingSize());
      Guard retained(*budget, actual);
      retained.kind = Kind::RetainedDeletes;
      budget->retainedDeleteBytes.fetch_add(actual, std::memory_order_relaxed);
      bytes -= transferred;
      if (actual > transferred) budget->forceAdjust(actual - transferred);
      return retained;
    }

    // Adjusts working bytes while preserving any delete reservation. When
    // draining, move reserved and draining bytes together under the budget lock.
    void adjustSize(int64_t delta) noexcept {
      assert(budget != nullptr);
      if (kind == Kind::Work) {
        forceResize(bytes + delta, deleteBytes);
        return;
      }
      assert(kind == Kind::Draining);
      assert(drainingBytes + delta >= 0);
      budget->adjustDraining(delta);
      bytes += delta;
      drainingBytes += delta;
    }

    void clearDraining() noexcept {
      assert(budget != nullptr);
      assert(kind == Kind::Draining);
      budget->clearDraining(drainingBytes, deleteBytes);
      drainingBytes = 0;
      kind = Kind::Work;
    }

    // A retained packet that a pass or its commit will retire leaves pressure; idempotent.
    void markRetirable() noexcept {
      assert(budget != nullptr);
      if (kind == Kind::RetirableDeletes) return;
      assert(kind == Kind::RetainedDeletes);
      budget->retirableDeleteBytes.fetch_add(bytes, std::memory_order_relaxed);
      kind = Kind::RetirableDeletes;
    }

    int64_t size() const { return bytes; }
    int64_t nonDrainingSize() const { return bytes - drainingBytes; }
    bool isDraining() const { return kind == Kind::Draining; }
    explicit operator bool() const { return budget != nullptr; }
  };

private:
  std::atomic<int64_t> total = 0;
  std::atomic<int64_t> reserved = 0;
  std::atomic<int64_t> retainedDeleteBytes = 0;
  // Sum of Work guards' deleteBytes: packets that live inverters will leave.
  std::atomic<int64_t> liveDeleteBytes = 0;
  std::atomic<int64_t> retirableDeleteBytes = 0;

  // Relaxed mirror of "any registered demand entry has nonzero bytes",
  // maintained under registryMutex, read lock-free by pressurePossible().
  std::atomic<int32_t> nonzeroDemands = 0;
  mutable std::mutex registryMutex;
  std::vector<std::shared_ptr<MergeDemandEntry>> mergeDemands;
  std::vector<std::shared_ptr<PressureEntry>> pressureListeners;
  // Pinged on every capacity release, like merge demand: writers holding
  // update batches back (admissionHeld) retry them.
  std::vector<std::shared_ptr<PressureEntry>> capacityListeners;
  int64_t drainingBytes = 0;
  // The part of drainingBytes charged by forceAcquireTransient.  It leaves
  // when its owner completes, not when a flush does.
  int64_t transientBytes = 0;
  uint64_t nextWaiter = 0;

  using CallbackList = boost::container::small_vector<std::shared_ptr<CallbackSlot>, 8>;

  int64_t effectiveDemandLocked(int64_t cap) const {
    assert(cap > 0);
    int64_t demand = 0;
    for (const auto& entry : mergeDemands) {
      if (!entry->registered || entry->bytes == 0) continue;
      int64_t available = cap - demand;
      if (entry->bytes >= available) return cap;
      demand += entry->bytes;
    }
    return demand;
  }

  int64_t projectedDeltaLocked() const {
    return liveDeleteBytes.load(std::memory_order_relaxed)
        - retirableDeleteBytes.load(std::memory_order_relaxed);
  }

  // The pressure predicate without merge demand.
  int64_t liveLocked() const {
    int64_t current = reserved.load(std::memory_order_relaxed);
    assert(current >= drainingBytes);
    return current - drainingBytes + projectedDeltaLocked();
  }

  bool completionNeedsSpaceLocked(int64_t cap) const {
    int64_t freeAfterDraining = cap - (reservedBytes() - drainingBytes - retirableDeleteBytes.load(std::memory_order_relaxed));
    return std::ranges::any_of(mergeDemands, [&](const auto& entry) {
      return entry->bytes && entry->minimumFree > 0 && entry->minimumFree <= cap
          && entry->minimumFree > freeAfterDraining;
    });
  }

  bool pressureNeededLocked() const {
    int64_t cap = total.load(std::memory_order_relaxed);
    if (cap == 0) return false;
    int64_t live = liveLocked();
    if (live > cap || completionNeedsSpaceLocked(cap)) return true;
    return effectiveDemandLocked(mergeDemandPressureCap(cap)) > cap - live;
  }

  MergeDemandEntry* firstFeasibleCompletionLocked() const {
    auto cap = totalBytes();
    auto free = cap ? cap - reservedBytes() : INT64_MAX;
    MergeDemandEntry* first = nullptr;
    for (const auto& entry : mergeDemands) {
      if (entry->minimumFree && entry->minimumFree <= free &&
          (!first || entry->waitingSince < first->waitingSince)) first = entry.get();
    }
    return first;
  }

  void collectAdmissionCallbacksLocked(CallbackList& callbacks) const {
    callbacks.reserve(callbacks.size() + mergeDemands.size() + capacityListeners.size());
    auto* first = firstFeasibleCompletionLocked();
    for (const auto& entry : mergeDemands) {
      if (entry->registered && entry->bytes != 0 && (!entry->minimumFree || entry.get() == first)) {
        callbacks.push_back(entry->callback);
      }
    }
    for (const auto& entry : capacityListeners) {
      if (entry->registered) callbacks.push_back(entry->callback);
    }
  }

  void collectPressureCallbacksLocked(CallbackList& callbacks) const {
    callbacks.reserve(callbacks.size() + pressureListeners.size());
    for (const auto& entry : pressureListeners) {
      if (entry->registered) callbacks.push_back(entry->callback);
    }
  }

  static void notifyCallbacks(CallbackList& callbacks) noexcept {
    for (const auto& callback : callbacks) callback->notify();
  }

  void notifyAfterReservationGrowth() noexcept {
    CallbackList pressure;
    try {
      {
        const std::lock_guard<std::mutex> lock(registryMutex);
        if (pressureNeededLocked()) collectPressureCallbacksLocked(pressure);
      }
      notifyCallbacks(pressure);
    } catch (...) {
    }
  }

  void notifyCapacityReleased() noexcept {
    CallbackList admissions;
    try {
      {
        const std::lock_guard<std::mutex> lock(registryMutex);
        collectAdmissionCallbacksLocked(admissions);
      }
      notifyCallbacks(admissions);
    } catch (...) {
    }
  }

  bool tryResize(int64_t oldBytes, int64_t newBytes) {
    assert(oldBytes >= 0 && newBytes >= 0);
    if (newBytes <= oldBytes) {
      [[maybe_unused]] int64_t prev =
          reserved.fetch_sub(oldBytes - newBytes, std::memory_order_relaxed);
      assert(prev >= oldBytes);
      if (newBytes != oldBytes) notifyCapacityReleased();
      return true;
    }
    if (!reserveGrowth(newBytes - oldBytes)) return false;
    notifyAfterReservationGrowth();
    return true;
  }

  bool reserveGrowth(int64_t bytes) {
    int64_t cap = totalBytes();
    auto current = reservedBytes();
    do {
      if (cap && (current > cap || bytes > cap - current)) return false;
    } while (!reserved.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed));
    return true;
  }

  // Moves reserved by delta unconditionally; true when the pool ends up over
  // its cap (never when uncapped).
  bool forceAdjust(int64_t delta, int64_t deleteDelta = 0) {
    if (deleteDelta != 0) {
      [[maybe_unused]] int64_t live = liveDeleteBytes.fetch_add(deleteDelta, std::memory_order_relaxed) + deleteDelta;
      assert(live >= 0);
    }
    int64_t now = reserved.fetch_add(delta, std::memory_order_relaxed) + delta;
    assert(now >= 0);
    if (delta + deleteDelta > 0) notifyAfterReservationGrowth();
    if (delta < 0) notifyCapacityReleased();
    int64_t cap = total.load(std::memory_order_relaxed);
    return cap != 0 && now > cap;
  }

  void releaseReservation(int64_t bytes, int64_t draining, Guard::Kind kind = Guard::Kind::Work,
                          int64_t deletes = 0) noexcept {
    CallbackList admissions;
    CallbackList pressure;
    try {
      {
        const std::lock_guard<std::mutex> lock(registryMutex);
        [[maybe_unused]] int64_t prev =
            reserved.fetch_sub(bytes, std::memory_order_relaxed);
        assert(prev >= bytes);
        assert(draining >= 0 && draining <= bytes && drainingBytes >= draining);
        drainingBytes -= draining;
        if (kind == Guard::Kind::Transient) {
          assert(draining == bytes && transientBytes >= bytes);
          transientBytes -= bytes;
        }
        if (deletes != 0) {
          [[maybe_unused]] int64_t live = liveDeleteBytes.fetch_sub(deletes, std::memory_order_relaxed);
          assert(live >= deletes);
        }
        if (kind == Guard::Kind::RetirableDeletes) {
          [[maybe_unused]] int64_t retirable = retirableDeleteBytes.fetch_sub(bytes, std::memory_order_relaxed);
          assert(retirable >= bytes);
        }
        if (kind == Guard::Kind::RetainedDeletes || kind == Guard::Kind::RetirableDeletes) {
          [[maybe_unused]] int64_t retained = retainedDeleteBytes.fetch_sub(bytes, std::memory_order_relaxed);
          assert(retained >= bytes && draining == 0);
        }
        collectAdmissionCallbacksLocked(admissions);
        if (pressureNeededLocked()) collectPressureCallbacksLocked(pressure);
      }
      notifyCallbacks(admissions);
      notifyCallbacks(pressure);
    } catch (...) {
    }
  }

  // A draining inverter's packet bytes are plain reservations from here on.
  void markDraining(int64_t bytes, int64_t deletes) {
    const std::lock_guard<std::mutex> lock(registryMutex);
    assert(bytes >= 0);
    assert(reserved.load(std::memory_order_relaxed) >= drainingBytes + bytes);
    drainingBytes += bytes;
    liveDeleteBytes.fetch_sub(deletes, std::memory_order_relaxed);
  }

  bool tryMarkDrainingForPressure(int64_t bytes, int64_t deletes) {
    const std::lock_guard<std::mutex> lock(registryMutex);
    assert(bytes >= 0);
    if (!pressureNeededLocked()) return false;
    assert(reserved.load(std::memory_order_relaxed) >= drainingBytes + bytes);
    drainingBytes += bytes;
    liveDeleteBytes.fetch_sub(deletes, std::memory_order_relaxed);
    return true;
  }

  void adjustDraining(int64_t delta) noexcept {
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      assert(drainingBytes + delta >= 0);
      reserved.fetch_add(delta, std::memory_order_relaxed);
      drainingBytes += delta;
    }
    if (delta < 0) notifyCapacityReleased();
  }

  void clearDraining(int64_t bytes, int64_t deletes) noexcept {
    CallbackList admissions;
    CallbackList pressure;
    try {
      {
        const std::lock_guard<std::mutex> lock(registryMutex);
        assert(drainingBytes >= bytes);
        drainingBytes -= bytes;
        liveDeleteBytes.fetch_add(deletes, std::memory_order_relaxed);
        // Less draining can lift admissionHeld().
        collectAdmissionCallbacksLocked(admissions);
        if (pressureNeededLocked()) collectPressureCallbacksLocked(pressure);
      }
      notifyCallbacks(admissions);
      notifyCallbacks(pressure);
    } catch (...) {
    }
  }

  void publishDemand(const std::shared_ptr<MergeDemandEntry>& entry, int64_t bytes, int64_t minimumFree) {
    CallbackList pressure;
    std::shared_ptr<CallbackSlot> ready;
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      if (!entry->registered) return;
      if ((entry->bytes == 0) != (bytes == 0)) {
        nonzeroDemands.fetch_add(bytes != 0 ? 1 : -1, std::memory_order_relaxed);
      }
      bool wasWaiting = entry->minimumFree != 0;
      entry->bytes = bytes;
      if (minimumFree && !entry->minimumFree) entry->waitingSince = ++nextWaiter;
      entry->minimumFree = minimumFree;
      if (minimumFree || wasWaiting) {
        if (auto* first = firstFeasibleCompletionLocked()) ready = first->callback;
      }
      if (pressureNeededLocked()) collectPressureCallbacksLocked(pressure);
    }
    notifyCallbacks(pressure);
    if (ready) ready->notify();
  }

  void unregisterDemand(const std::shared_ptr<MergeDemandEntry>& entry) noexcept {
    try {
      std::shared_ptr<CallbackSlot> ready;
      {
        const std::lock_guard lock(registryMutex);
        if (entry->bytes) nonzeroDemands.fetch_sub(1, std::memory_order_relaxed);
        entry->bytes = 0;
        entry->registered = false;
        std::erase(mergeDemands, entry);
        if (entry->minimumFree) {
          if (auto* first = firstFeasibleCompletionLocked()) ready = first->callback;
        }
      }
      if (ready) ready->notify();
    } catch (...) {
    }
  }

  void unregisterPressure(const std::shared_ptr<PressureEntry>& entry) noexcept {
    try {
      const std::lock_guard<std::mutex> lock(registryMutex);
      entry->registered = false;
      std::erase(pressureListeners, entry);
      std::erase(capacityListeners, entry);
    } catch (...) {
    }
  }

public:
  // The most pending merge demand that counts toward inverter pressure.
  static int64_t mergeDemandPressureCap(int64_t totalBytes) {
    return std::max<int64_t>(1, totalBytes / 2);
  }

  explicit IndexRamBudget(int64_t totalBytes = 0) : total(totalBytes) {
    assert(totalBytes >= 0);
  }

  bool tryAcquire(int64_t bytes) {
    assert(bytes >= 0);
    return tryResize(0, bytes);
  }

  // At a capacity wake the oldest feasible parked writer claims its whole
  // completion path atomically. Resizing its phase leases spends that credit.
  std::optional<Guard> claimCompletion(MergeDemandRegistration& owner, int64_t& wanted) {
    {
      const std::lock_guard lock(registryMutex);
      auto& entry = *owner.entry;
      wanted = entry.minimumFree;
      auto cap = totalBytes();
      if (!wanted || (cap && wanted > cap)) return Guard(*this, 0);
      if (&entry != firstFeasibleCompletionLocked()) return {};
      if (!reserveGrowth(wanted)) return {};
      entry.bytes = entry.minimumFree = 0;
      nonzeroDemands.fetch_sub(1, std::memory_order_relaxed);
    }
    notifyAfterReservationGrowth();
    return Guard(*this, wanted);
  }

  std::optional<Guard> tryAcquireGuard(int64_t bytes) {
    if (!tryAcquire(bytes)) return std::nullopt;
    return Guard(*this, bytes);
  }

  Guard forceAcquire(int64_t bytes) {
    assert(bytes >= 0);
    forceAdjust(bytes);
    return Guard(*this, bytes);
  }

  void release(int64_t bytes) noexcept {
    assert(bytes >= 0);
    releaseReservation(bytes, 0);
  }

  // Charges bytes that leave on their own, such as admitted update requests
  // waiting for or in the update graph (UpdateAdmission).  Like a draining
  // inverter they count for merge admission, so merges wait while ingest has
  // RAM queued, but not for pressure: flushing inverters would not free them,
  // only cut small segments.  They are not flush bytes, though: they leave
  // when their update completes, which a held batch never reaches, so
  // admissionHeld() leaves them out.  Never refuses and never blocks; the
  // caller bounds what it charges.
  Guard forceAcquireTransient(int64_t bytes) {
    assert(bytes >= 0);
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      reserved.fetch_add(bytes, std::memory_order_relaxed);
      drainingBytes += bytes;
      transientBytes += bytes;
    }
    Guard guard(*this, bytes);
    guard.drainingBytes = bytes;
    guard.kind = Guard::Kind::Transient;
    return guard;
  }

  MergeDemandRegistration registerMergeDemand(std::function<void()>&& callback) {
    auto slot = std::make_shared<CallbackSlot>(std::move(callback));
    auto entry = std::make_shared<MergeDemandEntry>();
    entry->callback = std::move(slot);
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      mergeDemands.push_back(entry);
    }
    return MergeDemandRegistration(*this, std::move(entry));
  }

  PressureRegistration registerPressureListener(std::function<void()>&& callback) {
    auto slot = std::make_shared<CallbackSlot>(std::move(callback));
    auto entry = std::make_shared<PressureEntry>();
    entry->callback = std::move(slot);
    bool notify = false;
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      pressureListeners.push_back(entry);
      notify = pressureNeededLocked();
    }
    PressureRegistration registration(*this, std::move(entry));
    if (notify) registration.entry->callback->notify();
    return registration;
  }

  // Called (outside the budget's locks) whenever capacity may have been
  // released, including a drop in draining bytes.  The callback must not block
  // or take a lock that is held while releasing a reservation; it only
  // schedules a retry.  Unregistered by resetting the returned registration.
  PressureRegistration registerCapacityListener(std::function<void()>&& callback) {
    auto slot = std::make_shared<CallbackSlot>(std::move(callback));
    auto entry = std::make_shared<PressureEntry>();
    entry->callback = std::move(slot);
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      capacityListeners.push_back(entry);
    }
    return PressureRegistration(*this, std::move(entry));
  }

  // Whether new document batches should wait before taking an inverter.
  // Pressure discounts draining inverters (they are on their way out), so on
  // its own it bounds only the live inverters: when flushes fall behind
  // ingest, each generation of inverters fills to the cap and is shed while
  // the previous ones still drain, and the reservations, all of them real
  // memory, grow without bound.  Holding new batches while reservations
  // exceed the cap AND some flush is draining bounds them at the cap plus
  // the batches already running.  A draining flush always drains (it never
  // waits on a held batch), so a held batch is always released; with nothing
  // draining the cap stays soft as before, and pressure sheds an idle
  // inverter, which then drains.  Transient bytes (forceAcquireTransient)
  // count on neither side: a held batch keeps its own request bytes charged,
  // so holding for them would never end.
  bool admissionHeld() const {
    const std::lock_guard<std::mutex> lock(registryMutex);
    int64_t cap = total.load(std::memory_order_relaxed);
    return cap != 0 && drainingBytes > transientBytes
        && reserved.load(std::memory_order_relaxed) - transientBytes > cap;
  }

  // True when reservations exceed the cap (never when uncapped).  This does
  // not include pending demand or discount draining reservations.
  bool overBudget() const {
    int64_t cap = total.load(std::memory_order_relaxed);
    return cap != 0 && reserved.load(std::memory_order_relaxed) > cap;
  }

  bool pressureNeeded() const {
    const std::lock_guard<std::mutex> lock(registryMutex);
    return pressureNeededLocked();
  }

  // True when the predicate's live term exceeds the cap (never when
  // uncapped): pressure that holds without any merge demand.
  bool needsImmediateRelief() const {
    const std::lock_guard<std::mutex> lock(registryMutex);
    int64_t cap = totalBytes();
    return cap && liveLocked() > cap;
  }

  bool needsCompletionSpace() const {
    const std::lock_guard lock(registryMutex);
    auto cap = totalBytes();
    return cap && completionNeedsSpaceLocked(cap);
  }

  // Conservative lock-free pre-check: false only when pressure is provably
  // absent (reservations plus live delete bytes within cap and no published
  // merge demand), so callers
  // can skip victim scans and the registry mutex on per-release fast paths.
  // May return true where the locked predicate says no (draining discount,
  // demand under headroom) - it gates the probe, never decides a shed.  Safe
  // against staleness: same-thread reservation growth is visible to a
  // subsequent read, and cross-thread growth or demand publication pings the
  // pressure listeners, which re-enter the gated path with the gate true
  // (draining growth does not ping: it cannot create pressure).
  bool pressurePossible() const {
    int64_t cap = total.load(std::memory_order_relaxed);
    if (cap == 0) return false;
    return reserved.load(std::memory_order_relaxed) + projectedDeltaLocked() > cap
        || nonzeroDemands.load(std::memory_order_relaxed) != 0;
  }

  void setTotalBytes(int64_t totalBytes) {
    assert(totalBytes >= 0);
    CallbackList admissions;
    CallbackList pressure;
    {
      const std::lock_guard<std::mutex> lock(registryMutex);
      int64_t old = total.load(std::memory_order_relaxed);
      total.store(totalBytes, std::memory_order_relaxed);
      if (totalBytes == 0 || (old != 0 && totalBytes > old)) {
        for (const auto& entry : mergeDemands) {
          if (entry->bytes || (entry->requiredLimit > old && (totalBytes == 0 || totalBytes >= entry->requiredLimit)))
            admissions.push_back(entry->callback);
        }
      }
      if (pressureNeededLocked()) collectPressureCallbacksLocked(pressure);
    }
    notifyCallbacks(admissions);
    notifyCallbacks(pressure);
  }

  int64_t totalBytes() const {
    return total.load(std::memory_order_relaxed);
  }

  int64_t reservedBytes() const {
    return reserved.load(std::memory_order_relaxed);
  }

  int64_t retainedDeleteBytesCount() const {
    return retainedDeleteBytes.load(std::memory_order_relaxed);
  }

  int64_t liveDeleteBytesCount() const {
    return liveDeleteBytes.load(std::memory_order_relaxed);
  }

  int64_t retirableDeleteBytesCount() const {
    return retirableDeleteBytes.load(std::memory_order_relaxed);
  }

  int64_t drainingBytesCount() const {
    const std::lock_guard<std::mutex> lock(registryMutex);
    return drainingBytes;
  }

  int64_t pendingMergeDemandBytes() const {
    const std::lock_guard<std::mutex> lock(registryMutex);
    int64_t cap = total.load(std::memory_order_relaxed);
    int64_t limit = cap == 0 ? std::numeric_limits<int64_t>::max() : cap;
    int64_t demand = 0;
    for (const auto& entry : mergeDemands) {
      if (!entry->registered || entry->bytes == 0) continue;
      int64_t available = limit - demand;
      if (entry->bytes >= available) return limit;
      demand += entry->bytes;
    }
    return demand;
  }
};

} // namespace luxir
