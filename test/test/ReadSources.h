// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>
#include "luxir/store/ReadIOPool.h"
#include "luxir/store/ReadSource.h"

namespace luxir::test {

class CountingReadSource final : public ReadSource {
public:
  struct Op {
    uint64_t round;
    uint64_t offset;
    uint64_t length;
    bool advisory;
    bool metadata;
    const ReadContext* context;
  };
  struct Counts {
    uint64_t calls = 0;
    uint64_t ops = 0;
    uint64_t bytes = 0;
    std::vector<Op> submissions;
    std::vector<Op> promotions;  // Round is the number of read calls before it.
  };
private:
  std::shared_ptr<ReadSource> inner;
  mutable std::mutex mutex;
  Counts counts;
public:
  explicit CountingReadSource(std::shared_ptr<ReadSource> inner);
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  void promote(const ReadOp& op) noexcept override;
  Counts snapshot() const;
};

class GatedReadSource final : public ReadSource {
  struct State;
  std::shared_ptr<ReadSource> inner;
  std::shared_ptr<State> state;
public:
  explicit GatedReadSource(std::shared_ptr<ReadSource> inner);
  ~GatedReadSource() override;
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  void promote(const ReadOp& op) noexcept override { inner->promote(op); }
  void setEnqueueLimit(size_t accepted);  // Excess ops fail inline without issue. Lowering applies to a submission under way.
  std::vector<uint64_t> pending() const;
  // Waits for the underlying op, then delivers its completion, optionally replacing its error.
  void complete(uint64_t ticket, std::exception_ptr error = {});
};

struct ReadDelay {
  std::chrono::microseconds latency = std::chrono::microseconds(0);
  uint64_t bytesPerSecond = 0;  // Zero means unlimited aggregate bandwidth.
  uint32_t concurrency = 1;
  uint64_t throttleEvery = 0;  // Every Nth op fails with EAGAIN; zero disables injection.
  std::function<void(const ReadOp&)> onStart = nullptr;  // Runs on the worker before the simulated delay.
  bool slows() const { return latency.count() || bytesPerSecond; }
};

// An op whose context expires during its latency fails with ReadAbandonedError, as a remote source would.
class DelayingReadSource final : public ReadSource {
  struct State;
  std::shared_ptr<State> state;
  std::shared_ptr<ReadIOPool> pool;
public:
  DelayingReadSource(std::shared_ptr<ReadSource> inner, ReadDelay delay);
  ~DelayingReadSource() override;
  uint64_t size() const override;
  const ReadIdentity& identity() const override;
  Shape shape() const override;
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override;
  void promote(const ReadOp& op) noexcept override { pool->promote(op); }
  uint32_t peakConcurrency() const;
};

} // namespace luxir::test
