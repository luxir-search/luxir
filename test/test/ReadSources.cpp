// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadSources.h"

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <map>
#include <stdexcept>
#include <utility>

namespace luxir::test {

CountingReadSource::CountingReadSource(std::shared_ptr<ReadSource> inner) : inner(std::move(inner)) {
  if (!this->inner) throw std::invalid_argument("counting source needs an inner source");
}

void CountingReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  try {
    std::lock_guard lock(mutex);
    uint64_t round = counts.calls++;
    counts.ops += ops.size();
    for (auto op : ops) {
      counts.bytes += op.length;
      counts.submissions.push_back({round, op.offset, op.length, op.advisory, op.metadata, op.context});
    }
  } catch (...) {
    auto error = std::current_exception();
    for (size_t i = 0; i < ops.size(); ++i) done(i, error);
    return;
  }
  inner->read(ops, std::move(done));
}

void CountingReadSource::promote(const ReadOp& op) noexcept {
  try {
    std::lock_guard lock(mutex);
    counts.promotions.push_back({counts.calls, op.offset, op.length, op.advisory, op.metadata, op.context});
  } catch (...) {}  // A hint: losing the record loses nothing else.
  inner->promote(op);
}

CountingReadSource::Counts CountingReadSource::snapshot() const {
  std::lock_guard lock(mutex);
  return counts;
}

struct GatedReadSource::State {
  struct Pending {
    size_t slot;
    std::shared_ptr<ReadDone> done;
    std::exception_ptr error;
    bool ready = false;
    bool released = false;
  };
  std::mutex mutex;
  std::condition_variable changed;
  std::map<uint64_t, std::shared_ptr<Pending>> pending;
  uint64_t nextTicket = 0;
  size_t accepted = std::numeric_limits<size_t>::max();
  std::exception_ptr cancelled = readSourceError({}, ECANCELED);
};

GatedReadSource::GatedReadSource(std::shared_ptr<ReadSource> inner)
    : inner(std::move(inner)), state(std::make_shared<State>()) {
  if (!this->inner) throw std::invalid_argument("gated source needs an inner source");
}

GatedReadSource::~GatedReadSource() {
  // In-flight completions retain State and deliver cancellation once their writes have stopped.
  for (;;) {
    std::shared_ptr<State::Pending> pending;
    bool ready;
    {
      std::lock_guard lock(state->mutex);
      if (state->pending.empty()) break;
      auto it = state->pending.begin();
      pending = it->second;
      state->pending.erase(it);
      ready = pending->ready;
      pending->released = true;
    }
    if (ready) (*pending->done)(pending->slot, state->cancelled);
  }
}

void GatedReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  std::shared_ptr<ReadDone> completion;
  size_t accepted = 0;
  try {
    completion = std::make_shared<ReadDone>(done);
    std::lock_guard lock(state->mutex);
    accepted = state->accepted;
  } catch (...) {
    auto error = std::current_exception();
    for (size_t i = 0; i < ops.size(); ++i) done(i, error);
    return;
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    std::exception_ptr error;
    try {
      if (i >= accepted) throw std::system_error(EAGAIN, std::generic_category(), "gated enqueue failure");
      auto pending = std::make_shared<State::Pending>();
      pending->slot = i;
      pending->done = completion;
      // Construct the callback before publishing Pending; allocation failure leaves no orphan ticket.
      ReadDone callback = [state = state, pending](size_t, std::exception_ptr failure) noexcept {
        bool released;
        {
          std::lock_guard lock(state->mutex);
          pending->error = failure;
          pending->ready = true;
          released = pending->released;
          state->changed.notify_all();
        }
        if (released) (*pending->done)(pending->slot, state->cancelled);
      };
      {
        std::lock_guard lock(state->mutex);
        // A drain lowers the limit, then completes the tickets it can see. Add none after that.
        if (i >= state->accepted) throw std::system_error(EAGAIN, std::generic_category(), "gated enqueue failure");
        state->pending.emplace(state->nextTicket++, pending);
      }
      inner->read(ops.subspan(i, 1), std::move(callback));
      continue;
    } catch (...) { error = std::current_exception(); }
    (*completion)(i, error);
  }
}

void GatedReadSource::setEnqueueLimit(size_t accepted) {
  std::lock_guard lock(state->mutex);
  state->accepted = accepted;
}

std::vector<uint64_t> GatedReadSource::pending() const {
  std::lock_guard lock(state->mutex);
  std::vector<uint64_t> result;
  for (const auto& entry : state->pending) result.push_back(entry.first);
  return result;
}

void GatedReadSource::complete(uint64_t ticket, std::exception_ptr error) {
  std::shared_ptr<State::Pending> pending;
  {
    std::unique_lock lock(state->mutex);
    pending = state->pending.at(ticket);
    state->pending.erase(ticket);
    state->changed.wait(lock, [&] { return pending->ready; });
    if (!error) error = pending->error;
  }
  (*pending->done)(pending->slot, error);
}

struct DelayingReadSource::State {
  std::shared_ptr<ReadSource> inner;
  ReadDelay delay;
  std::mutex mutex;
  std::chrono::steady_clock::time_point nextByte;
  uint64_t submitted = 0;
  uint32_t active = 0;
  uint32_t peak = 0;

  State(std::shared_ptr<ReadSource> inner, ReadDelay delay) : inner(std::move(inner)), delay(delay) {}

  void read(ReadOp op, uint64_t sequence) {
    if (delay.onStart) delay.onStart(op);
    auto due = std::chrono::steady_clock::now() + delay.latency;
    if (delay.bytesPerSecond) {
      double seconds = (double)op.length / (double)delay.bytesPerSecond;
      if (seconds >= (double)std::chrono::nanoseconds::max().count() / 1e9) {
        throw std::out_of_range("delaying source duration overflow");
      }
      auto duration = std::chrono::duration_cast<std::chrono::steady_clock::duration>(std::chrono::duration<double>(seconds));
      std::lock_guard lock(mutex);
      auto begin = std::max(due, nextByte);
      if (duration > std::chrono::steady_clock::time_point::max() - begin) {
        throw std::out_of_range("delaying source deadline overflow");
      }
      nextByte = begin + duration;
      due = nextByte;
    }
    if (op.context) {
      // Latency is waiting to start: past the reader's deadline or stop, give the op up (ReadContext).
      std::mutex waiting;
      std::condition_variable_any woken;
      std::unique_lock lock(waiting);
      woken.wait_until(lock, op.context->stop, std::min(due, op.context->deadline), [] { return false; });
      op.context->check();
    }
    std::this_thread::sleep_until(due);
    if (delay.throttleEvery && (sequence + 1) % delay.throttleEvery == 0) {
      throw std::system_error(EAGAIN, std::generic_category(), "injected read throttling");
    }
    struct Completion {
      std::mutex mutex;
      std::condition_variable ready;
      bool finished = false;
      std::exception_ptr error;
    };
    auto completion = std::make_shared<Completion>();
    inner->read(std::span(&op, 1), [completion](size_t, std::exception_ptr error) noexcept {
      std::lock_guard lock(completion->mutex);
      completion->error = error;
      completion->finished = true;
      completion->ready.notify_one();
    });
    std::unique_lock lock(completion->mutex);
    completion->ready.wait(lock, [&] { return completion->finished; });
    if (completion->error) std::rethrow_exception(completion->error);
  }
};

DelayingReadSource::DelayingReadSource(std::shared_ptr<ReadSource> inner, ReadDelay delay)
    : state(std::make_shared<State>(std::move(inner), delay)) {
  if (!state->inner || delay.latency.count() < 0 || delay.latency > std::chrono::hours(24)) {
    throw std::invalid_argument("invalid delaying source options");
  }
  pool = std::make_shared<ReadIOPool>(delay.concurrency);
}

DelayingReadSource::~DelayingReadSource() = default;
uint64_t DelayingReadSource::size() const { return state->inner->size(); }
const ReadIdentity& DelayingReadSource::identity() const { return state->inner->identity(); }
ReadSource::Shape DelayingReadSource::shape() const {
  auto result = state->inner->shape();
  result.concurrency = std::min(result.concurrency, state->delay.concurrency);
  return result;
}

uint32_t DelayingReadSource::peakConcurrency() const {
  std::lock_guard lock(state->mutex);
  return state->peak;
}

void DelayingReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  std::shared_ptr<ReadDone> completion;
  try { completion = std::make_shared<ReadDone>(done); }
  catch (...) {
    auto error = std::current_exception();
    for (size_t i = 0; i < ops.size(); ++i) done(i, error);
    return;
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    std::exception_ptr error;
    try {
      ReadOp op = ops[i];
      checkReadOp(op, size());
      uint64_t sequence;
      {
        std::lock_guard lock(state->mutex);
        sequence = state->submitted++;
      }
      if (!pool->enqueue([state = state, op, sequence, completion, i]() noexcept {
        {
          std::lock_guard lock(state->mutex);
          state->peak = std::max(state->peak, ++state->active);
        }
        std::exception_ptr failure;
        try { state->read(op, sequence); } catch (...) { failure = std::current_exception(); }
        {
          std::lock_guard lock(state->mutex);
          --state->active;
        }
        (*completion)(i, failure);
      }, &op)) throw std::system_error(ECANCELED, std::generic_category(), "delaying source is stopping");
      continue;
    } catch (...) { error = std::current_exception(); }
    (*completion)(i, error);
  }
}

} // namespace luxir::test
