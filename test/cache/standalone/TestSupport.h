// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

// Shared by the isolated cache core test and benchmark: a pattern file that needs no storage, a
// source whose completions the test controls, and counting accounts.

#include <atomic>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#include "luxir/store/ReadAccounts.h"
#include "luxir/store/ReadSource.h"

namespace luxir::cachetest {

// Every 8-byte word of a pattern file holds a mix of its own offset, so any view can be checked and
// discarded memory (zeros) never passes.
inline uint64_t wordAt(uint64_t offset) noexcept { return (offset * 0x9E3779B97F4A7C15ull) | 1; }

inline void fillPattern(char* dest, uint64_t offset, uint64_t length) noexcept {
  uint64_t at = offset;
  uint64_t end = offset + length;
  while (at < end && (at & 7)) {
    *dest++ = (char)(wordAt(at & ~(uint64_t)7) >> (8 * (at & 7)));
    ++at;
  }
  for (; at + 8 <= end; at += 8, dest += 8) {
    uint64_t word = wordAt(at);
    std::memcpy(dest, &word, 8);
  }
  for (; at < end; ++at) *dest++ = (char)(wordAt(at & ~(uint64_t)7) >> (8 * (at & 7)));
}

inline bool checkPattern(const char* data, uint64_t offset, uint64_t length) noexcept {
  uint64_t at = offset;
  uint64_t end = offset + length;
  for (; at < end && (at & 7); ++at, ++data) {
    if (*data != (char)(wordAt(at & ~(uint64_t)7) >> (8 * (at & 7)))) return false;
  }
  for (; at + 8 <= end; at += 8, data += 8) {
    uint64_t word;
    std::memcpy(&word, data, 8);
    if (word != wordAt(at)) return false;
  }
  for (; at < end; ++at, ++data) {
    if (*data != (char)(wordAt(at & ~(uint64_t)7) >> (8 * (at & 7)))) return false;
  }
  return true;
}

// A pattern file as a read source. Inline by default; gated, it holds every op until the test
// completes it, in the order and on the thread the test chooses. Counts what the cache issued.
class GateSource final : public ReadSource {
public:
  struct Op {
    uint64_t offset;
    uint64_t length;
  };
private:
  struct Pending {
    ReadOp op;
    ReadDone done;
    size_t index;
  };
  ReadIdentity fileIdentity;
  uint64_t bytes;
  mutable std::mutex mu;
  std::deque<Pending> pending;
  std::vector<Op> issued;
  uint64_t opCount = 0;
  uint32_t inFlight = 0;
  uint32_t peakInFlight = 0;

  void finish(const ReadOp& op, const ReadDone& done, size_t index) noexcept {
    std::exception_ptr error;
    uint64_t number;
    {
      std::lock_guard<std::mutex> lock(mu);
      number = served++;
    }
    if (fault) error = fault(op, number);
    // A failed read may leave its destination partly written.
    if (!dry) fillPattern(op.dest, op.offset, error ? op.length / 2 : op.length);
    {
      std::lock_guard<std::mutex> lock(mu);
      --inFlight;
    }
    done(index, error);
  }
public:
  Shape form = {0, 0, 64};
  std::atomic<bool> gated = false;
  bool logging = true;
  bool failShape = false;
  bool dry = false;    // Complete without writing: for sizes no test could back with memory.
  uint64_t served = 0; // Ops completed, in completion order: the number a fault sees.
  // Returns the error an op fails with, or null. Called once per completion.
  std::function<std::exception_ptr(const ReadOp&, uint64_t number)> fault;

  GateSource(std::string name, uint64_t size) : fileIdentity{"test", "ns", "1", std::move(name)}, bytes(size) {}
  uint64_t size() const override { return bytes; }
  const ReadIdentity& identity() const override { return fileIdentity; }
  Shape shape() const override {
    if (failShape) throw std::runtime_error("injected shape failure");
    return form;
  }

  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    for (size_t i = 0; i < ops.size(); ++i) {
      bool hold;
      {
        std::lock_guard<std::mutex> lock(mu);
        ++opCount;
        if (logging) issued.push_back(Op{ops[i].offset, ops[i].length});
        if (++inFlight > peakInFlight) peakInFlight = inFlight;
        hold = gated.load();
        if (hold) pending.push_back(Pending{ops[i], done, i});
      }
      if (!hold) finish(ops[i], done, i);
    }
  }

  // Completes up to count held ops on this thread and returns how many it completed.
  size_t release(size_t count = (size_t)-1, bool newestFirst = false) {
    size_t completed = 0;
    while (completed < count) {
      Pending next;
      {
        std::lock_guard<std::mutex> lock(mu);
        if (pending.empty()) break;
        if (newestFirst) {
          next = std::move(pending.back());
          pending.pop_back();
        } else {
          next = std::move(pending.front());
          pending.pop_front();
        }
      }
      finish(next.op, next.done, next.index);
      ++completed;
    }
    return completed;
  }
  size_t held() const {
    std::lock_guard<std::mutex> lock(mu);
    return pending.size();
  }
  uint64_t ops() const {
    std::lock_guard<std::mutex> lock(mu);
    return opCount;
  }
  uint32_t peak() const {
    std::lock_guard<std::mutex> lock(mu);
    return peakInFlight;
  }
  std::vector<Op> log() const {
    std::lock_guard<std::mutex> lock(mu);
    return issued;
  }
  void clearLog() {
    std::lock_guard<std::mutex> lock(mu);
    issued.clear();
  }
};

// A pin account that counts, and refuses past its limit.
class CountingPins final : public PinAccount {
public:
  std::atomic<uint64_t> held = 0;
  std::atomic<uint64_t> charges = 0;
  std::atomic<uint64_t> releases = 0;
  uint64_t limit = ~(uint64_t)0;
  void charge(uint64_t bytes) override {
    uint64_t now = held.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    if (now > limit) {
      held.fetch_sub(bytes, std::memory_order_relaxed);
      throw std::runtime_error("pin budget exceeded");
    }
    charges.fetch_add(1, std::memory_order_relaxed);
  }
  void release(uint64_t bytes) noexcept override {
    held.fetch_sub(bytes, std::memory_order_relaxed);
    releases.fetch_add(1, std::memory_order_relaxed);
  }
};

// An allocation account with a hard limit, like a bounded StorageMemory reservation.
class CapAllocation final : public AllocationAccount {
public:
  std::atomic<uint64_t> used = 0;
  std::atomic<uint64_t> peak = 0;
  std::atomic<uint64_t> refusals = 0;
  std::atomic<uint64_t> attempts = 0;  // Calls of tryReserve: every allocation the core makes asks first.
  uint64_t limit = ~(uint64_t)0;
  // Arm only in tests with no concurrent users of this account.
  bool limitAfterNextReservation = false;
  std::function<void(uint64_t bytes)> releasing;  // Called first in release(), with the bytes about to go back.
  bool tryReserve(uint64_t bytes) noexcept override {
    attempts.fetch_add(1, std::memory_order_relaxed);
    uint64_t current = used.load(std::memory_order_relaxed);
    do {
      if (bytes > limit || current > limit - bytes) {
        refusals.fetch_add(1, std::memory_order_relaxed);
        return false;
      }
    } while (!used.compare_exchange_weak(current, current + bytes));
    uint64_t now = current + bytes;
    if (limitAfterNextReservation) {
      limit = now;
      limitAfterNextReservation = false;
    }
    uint64_t seen = peak.load(std::memory_order_relaxed);
    while (now > seen && !peak.compare_exchange_weak(seen, now, std::memory_order_relaxed)) {}
    return true;
  }
  void release(uint64_t bytes) noexcept override {
    if (releasing) releasing(bytes);
    used.fetch_sub(bytes);
  }
};

} // namespace luxir::cachetest
