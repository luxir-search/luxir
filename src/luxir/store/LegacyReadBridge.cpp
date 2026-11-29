// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "InputFile.h"
#include "CacheRound.h"
#include "ReadScopeState.h"

namespace luxir {
namespace {

// Legacy callers have no request entitlement; the cache still accounts physical allocations.
class LegacyPinAccount final : public PinAccount {
public:
  void charge(uint64_t) override {}
  void release(uint64_t) noexcept override {}
};

// Temporary all-or-error adapter. Each returned hold retains this operation's scope, never a copy.
class LegacyBatch final : public HoldOwner, public std::enable_shared_from_this<LegacyBatch> {
  read_detail::ScopeState scope;
  std::unique_ptr<cache::Round> round;
  AcquireDone done;
  size_t count = 0;
  std::atomic<size_t> remaining = 0;
  std::shared_ptr<LegacyBatch> self;  // Keeps pending work, then all returned holds, alive until joined release.
  std::mutex mutex;
  bool submitted = false;
  bool settled = false;

  void ready() noexcept {
    {
      std::lock_guard lock(mutex);
      settled = true;
      if (!submitted) return;
    }
    complete();
  }

  void complete() noexcept {
    std::vector<HeldRange> holds;
    std::exception_ptr failure;
    round->wait();
    for (size_t i = 0; i < count; ++i) {
      if (!round->ok(i)) { failure = round->error(i); break; }
    }
    if (!failure) {
      try { holds.reserve(count); }
      catch (...) { failure = std::current_exception(); }
    }
    if (!failure) {
      round->adopt();
      remaining.store(count, std::memory_order_relaxed);
      for (size_t i = 0; i < count; ++i) {
        auto view = round->view(i);
        holds.emplace_back(view.data(), view.size(), this);
      }
    }
    // Failed batches release all successful slots before invoking the legacy completion.
    if (failure) round.reset();
    if (failure || !count) self.reset();
    auto callback = std::move(done);
    callback(std::move(holds), failure);
  }
public:
  explicit LegacyBatch(AcquireDone done)
      : scope(ReadRole::OPERATION, std::make_shared<LegacyPinAccount>()), done(std::move(done)) {}
  void prepare(const std::shared_ptr<cache::CacheCore>& core, std::span<const cache::CacheRead> reads) {
    auto& parent = scope.get(core);
    auto weak = weak_from_this();
    round = std::make_unique<cache::Round>(core, parent.ledger, scope.role, scope.account, [weak]() noexcept {
      auto batch = weak.lock();
      batch->ready();
    });
    for (const auto& read : reads) round->require(read);
    count = reads.size();
  }
  void submit() noexcept {
    self = shared_from_this();
    round->submit();
    bool finish;
    {
      std::lock_guard lock(mutex);
      submitted = true;
      finish = settled;
    }
    if (finish) complete();
  }
  void release(const HeldRange&) noexcept override {
    if (remaining.fetch_sub(1, std::memory_order_acq_rel) == 1) {
      auto keepAlive = std::move(self);
    }
  }
};

// These are legacy hints only; typed callers name the actual parent kind through ReadPart.
PartKind legacyKind(ReadClass kind) { return kind == ReadClass::METADATA ? PartKind::CATALOG : PartKind::DOCS; }

} // namespace

void InputFile::acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept {
  std::vector<HeldRange> direct;
  std::exception_ptr failure;
  try {
    if (!directImage && std::any_of(ranges.begin(), ranges.end(), [](ByteRange range) { return range.length != 0; })) {
      std::vector<cache::CacheRead> reads;
      reads.reserve(ranges.size());
      for (auto range : ranges) {
        ReadExtent extent(imageSize(), range.offset, range.length);
        auto kind = legacyKind(range.readClass);
        if (extent.length()) checkRead(extent, kind);
        reads.push_back({imageState, extent, kind});
      }
      auto batch = std::make_shared<LegacyBatch>(done);
      batch->prepare(imageCore, reads);
      batch->submit();
      return;
    }
    direct.reserve(ranges.size());
    for (auto range : ranges) {
      checkRange(range, imageBytes);
      if (!range.length) direct.emplace_back();
      else direct.push_back(acquire(range));
    }
  } catch (...) { direct.clear(); failure = std::current_exception(); }
  done(std::move(direct), failure);
}

} // namespace luxir
