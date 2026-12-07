// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheEngine.h"

#include <condition_variable>
#include <mutex>
#include <new>
#include <thread>

// Transient refusals. A fetch whose op the source refused with EAGAIN waits out a backoff on one
// process-wide timer thread, then goes back to the head of its file's queue. Nothing sleeps on the
// thread that completed the refused op: that may be a source's own callback thread, or a request's.

namespace luxir::cache {

using Clock = std::chrono::steady_clock;

// Never destroyed. A listed fetch holds its file's handle and, through it, the engine: an engine may
// be let go on this thread, and a reissue may still be due while the process exits.
class RetryTimer {
  std::mutex mu;
  std::condition_variable wake;
  Fetch* head = nullptr;  // Listed fetches, earliest due first.
  bool started = false;

  void run() noexcept {
    std::unique_lock<std::mutex> lock(mu);
    for (;;) {
      if (!head) {
        wake.wait(lock);
        continue;
      }
      Clock::time_point now = Clock::now();
      if (head->due > now) {
        wake.wait_until(lock, head->due);
        continue;
      }
      Fetch* due = head;
      Fetch* last = head;
      while (last->timerNext && last->timerNext->due <= now) last = last->timerNext;
      head = last->timerNext;
      last->timerNext = nullptr;
      lock.unlock();
      // Reissues run with no lock of the timer held: a source that completes inline may refuse again
      // and list the fetch anew.
      while (due) {
        Fetch* fetch = due;
        due = fetch->timerNext;
        fetch->timerNext = nullptr;
        fetch->file->engine->reissue(fetch);
      }
      lock.lock();
    }
  }

public:
  // False when the thread cannot be started: the caller fails the fetch instead.
  bool ready() noexcept {
    std::lock_guard<std::mutex> lock(mu);
    if (!started) {
      try {
        std::thread([this]() noexcept { run(); }).detach();
        started = true;
      } catch (...) {
      }
    }
    return started;
  }

  void add(Fetch* fetch) noexcept {
    bool first;
    {
      std::lock_guard<std::mutex> lock(mu);
      Fetch** at = &head;
      while (*at && (*at)->due <= fetch->due) at = &(*at)->timerNext;
      fetch->timerNext = *at;
      *at = fetch;
      first = head == fetch;
    }
    if (first) wake.notify_one();
  }
};

namespace {
RetryTimer* retryTimer() noexcept {
  static RetryTimer* timer = new (std::nothrow) RetryTimer();
  return timer;
}
} // namespace

bool Engine::retryLater(Fetch& fetch) noexcept {
  Clock::time_point now = Clock::now();
  if (!fetch.retries) fetch.refusedAt = now;
  Clock::time_point end = fetch.refusedAt + opts.transientBudget;
  RetryTimer* timer = retryTimer();
  if (now >= end || !timer || !timer->ready()) return false;
  std::chrono::microseconds delay = opts.retryDelay;
  for (uint32_t i = 0; i < fetch.retries && delay < opts.maxRetryDelay; ++i) delay *= 2;
  fetch.due = std::min(now + std::min(delay, opts.maxRetryDelay), end);
  ++fetch.retries;
  counters.fetchRetries.fetch_add(1, std::memory_order_relaxed);
  FileImpl& file = *fetch.file;
  {
    std::lock_guard<std::mutex> lock(file.loadMu);
    --file.inflight;
    file.hold = file.inflight != 0;  // A throttled source gets nothing new before it completes an op.
  }
  timer->add(&fetch);
  return true;
}

void Engine::reissue(Fetch* fetch) noexcept {
  // Held to the end of this call, as in onRead(): once queued, the fetch may finish on another thread.
  std::shared_ptr<FileState> keep = fetch->handle;
  FileImpl& file = *fetch->file;
  std::exception_ptr expired;
  {
    std::lock_guard<std::mutex> lock(file.loadMu);
    if (file.expired) {
      // Its missing chunks stay missing: it fails as an op of the file would, which counts it out again.
      expired = file.expired;
      ++file.inflight;
    } else {
      fetch->next = file.queueHead;
      file.queueHead = fetch;
      if (!file.queueTail) file.queueTail = fetch;
    }
  }
  if (expired) onRead(fetch, std::move(expired));
  else pump(file);
}

} // namespace luxir::cache
