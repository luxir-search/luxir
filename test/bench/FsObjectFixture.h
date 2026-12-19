// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/DirectoryFactory.h"
#include "luxir/store/FSReadHandle.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/object/ObjectStore.h"

#include <condition_variable>
#include <functional>
#include <future>
#include <list>
#include <thread>

namespace luxir::test {

// A frozen FS index underneath the object transport. One timer schedules the
// delay for each admitted request. Only the local file work uses worker slots.
// With a bandwidth limit, range reads also share that many bytes per second:
// each finishes its transfer after the delay and after the ranges admitted
// before it, holding its slot meanwhile. Whole gets, probes and lists take the delay only.
class FsObjectFixture final : public ObjectStore {
public:
  using Clock = std::chrono::steady_clock;
  enum Operation { WHOLE, PROBE, LIST, RANGE, OPERATIONS };
  struct Event {
    Operation operation;
    std::string file;
    uint64_t offset = 0;
    uint64_t length = 0;
    Clock::time_point start; // Admission to a transfer slot.
    Clock::time_point end;   // Local I/O has finished and the slot is about to be released.
  };
private:
  struct Job {
    Event event;
    Clock::time_point due; // When the local work may start.
    std::move_only_function<void(Event&)> work;
    std::move_only_function<void(std::exception_ptr)> done;
  };
  using Kind = ObjectStoreError::Kind;
  static constexpr uint32_t slots = 64;
  const std::filesystem::path base;
  FSDirFactory files;
  const std::chrono::milliseconds delay;
  const uint64_t bytesPerSecond; // Zero means unlimited.
  Clock::time_point nextByte;   // When the bandwidth is free again. Under mutex.
  ReadIOPool workers;
  std::mutex mutex;
  std::condition_variable changed;
  std::list<std::unique_ptr<Job>> pending;
  std::list<std::unique_ptr<Job>> delayed;  // By due time.
  std::vector<Event> events;
  uint32_t active = 0;
  uint32_t completing = 0;                 // Callbacks may enqueue another request.
  bool stopping = false;
  std::thread timer;

  struct Work {
    FsObjectFixture* store;
    std::unique_ptr<Job> job;
    void operator()() noexcept {
      std::exception_ptr error;
      try { job->work(job->event); }
      catch (...) { error = std::current_exception(); }
      store->finish(std::move(job), std::move(error));
    }
  };

  void finish(std::unique_ptr<Job> job, std::exception_ptr error) noexcept {
    job->event.end = Clock::now();
    {
      std::lock_guard lock(mutex);
      events.push_back(std::move(job->event));
      --active;
      ++completing;
      changed.notify_all();
    }
    auto done = std::move(job->done);
    job.reset();
    done(std::move(error));
    {
      std::lock_guard lock(mutex);
      --completing;
      changed.notify_all();
    }
  }

  void run() {
    std::unique_lock lock(mutex);
    for (;;) {
      if (stopping) return;
      while (active < slots && !pending.empty()) {
        auto& job = *pending.front();
        job.event.start = Clock::now();
        job.due = job.event.start + delay;
        if (bytesPerSecond && job.event.operation == RANGE) {
          auto transfer = std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>((double)job.event.length / (double)bytesPerSecond));
          job.due = nextByte = std::max(job.due, nextByte) + transfer;
        }
        // Keep due order. Without a bandwidth limit that is admission order, so this stays at the end.
        auto at = delayed.end();
        while (at != delayed.begin() && job.due < (*std::prev(at))->due) --at;
        delayed.splice(at, pending, pending.begin());
        ++active;
      }
      if (delayed.empty()) {
        changed.wait(lock);
        continue;
      }
      auto due = delayed.front()->due;
      if (Clock::now() < due) {
        changed.wait_until(lock, due);
        continue;
      }
      Work work = {this, std::move(delayed.front())};
      delayed.pop_front();
      lock.unlock();
      try {
        if (!workers.tryEnqueue(work)) throw ObjectStoreError(Kind::CANCELLED, "fixture workers stopped");
      } catch (...) {
        finish(std::move(work.job), std::current_exception());
      }
      lock.lock();
    }
  }

  void submit(std::unique_ptr<Job>& job) {
    std::lock_guard lock(mutex);
    if (stopping) throw ObjectStoreError(Kind::CANCELLED, "fixture stopped");
    pending.push_back(std::move(job));
    changed.notify_all();
  }

  template<class F>
  auto sync(Operation operation, std::string_view key, F work) {
    std::optional<std::invoke_result_t<F, Event&>> result;
    std::promise<void> done;
    auto completion = done.get_future();
    auto job = std::make_unique<Job>();
    job->event = {operation, std::string(key), 0, 0, {}, {}};
    job->work = [&](Event& event) { result.emplace(work(event)); };
    job->done = [&](std::exception_ptr error) {
      if (error) done.set_exception(std::move(error));
      else done.set_value();
    };
    submit(job);
    completion.get();
    return std::move(*result);
  }

  std::shared_ptr<FSReadHandle> open(std::string_view key) const {
    auto checked = DirectoryFactory::checkedPath(StorageRoot::AUTHORITATIVE, key);
    return FSReadHandle::open(base / checked, {});
  }

  static void read(FSReadHandle& file, ReadOp op) {
    try { file.read(op, {.transientRetries = 0}); }
    catch (const std::exception& error) {
      throw ObjectStoreError(Kind::DAMAGED, error.what());
    }
  }

public:
  FsObjectFixture(const std::filesystem::path& root, std::chrono::milliseconds delay, uint64_t bytesPerSecond = 0)
      : base(std::filesystem::canonical(root)), files(base, true), delay(delay), bytesPerSecond(bytesPerSecond), workers(4),
        timer([this] { run(); }) {}
  ~FsObjectFixture() override {
    waitIdle();
    {
      std::lock_guard lock(mutex);
      stopping = true;
      changed.notify_all();
    }
    timer.join();
  }

  void waitIdle() {
    std::unique_lock lock(mutex);
    changed.wait(lock, [&] { return pending.empty() && !active && !completing; });
  }

  std::vector<Event> takeEvents() {
    waitIdle();
    std::lock_guard lock(mutex);
    return std::exchange(events, {});
  }

  std::optional<Whole> getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop = {}) override {
    if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "object request cancelled");
    return sync(WHOLE, key, [&](Event& event) -> std::optional<Whole> {
      auto file = open(key);
      if (!file) return {};
      if (file->size() > maxBytes) throw ObjectStoreError(Kind::DAMAGED, "fixture object exceeds whole-get limit");
      std::string bytes((size_t)file->size(), '\0');
      read(*file, {0, file->size(), bytes.data()});
      event.length = bytes.size();
      return Whole{std::move(bytes), file->identity().version};
    });
  }

  std::optional<Probe> probe(std::string_view key, std::stop_token stop = {}) override {
    if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "object request cancelled");
    return sync(PROBE, key, [&](Event&) -> std::optional<Probe> {
      auto file = open(key);
      if (!file) return {};
      return Probe{file->size(), file->identity().version};
    });
  }

  Page list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop = {}, Condition::Admission lane = Condition::CONTROL) override {
    if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "object request cancelled");
    return sync(LIST, prefix, [&](Event&) {
      constexpr auto root = StorageRoot::AUTHORITATIVE;
      if (delimiter != '/' || (!prefix.empty() && !prefix.ends_with('/'))) {
        throw std::invalid_argument("fixture lists directories with delimiter '/'");
      }
      auto directory = prefix.empty() ? prefix : prefix.substr(0, prefix.size() - 1);
      auto children = files.children(root, directory);
      std::vector<Directory::FileInfo> listing;
      files.directory(root, directory)->listFiles(listing);
      Page page;
      size_t count = 0;
      auto child = token ? std::ranges::upper_bound(children, *token, {}, &DirectoryFactory::Child::name) : children.begin();
      auto entry = listing.begin();
      for (; child != children.end() && count < 1000; ++child) {
        auto key = std::string(prefix) + child->name;
        if (child->directory) page.prefixes.push_back(std::move(key) + '/');
        else {
          while (entry != listing.end() && entry->name < child->name) ++entry;
          if (entry == listing.end() || entry->name != child->name) continue;
          page.objects.push_back({std::move(key), entry->size});
        }
        ++count;
      }
      if (child != children.end()) page.next = std::prev(child)->name;
      return page;
    });
  }

  ReadSource::Shape rangeShape() const override {
    // Covers the node, range and callback captures, and the copied FS layout key.
    return {1 << 20, 8 << 20, slots, (uint32_t)(sizeof(Job) + sizeof(Range) + 1024)};
  }

  void getRange(Range range, std::unique_ptr<Completion> done) noexcept override {
    std::unique_ptr<Job> job;
    // The callback holder is allocated before consuming done so failed admission can still finish it.
    std::shared_ptr<std::unique_ptr<Completion>> completion;
    try {
      job = std::make_unique<Job>();
      job->event = {RANGE, std::string(range.key), range.op.offset, range.op.length, {}, {}};
      job->work = [this, range](Event&) {
        auto file = open(range.key);
        if (!file) throw ObjectStoreError(Kind::MISSING, "missing fixture object: " + std::string(range.key));
        if (!range.version.empty() && range.version != file->identity().version) {
          throw ObjectStoreError(Kind::VERSION_CHANGED, "fixture version changed: " + std::string(range.key));
        }
        if (range.totalSize != file->size()) {
          throw ObjectStoreError(Kind::DAMAGED, "fixture size changed: " + std::string(range.key));
        }
        checkReadOp(range.op, file->size());
        read(*file, range.op);
      };
      completion = std::make_shared<std::unique_ptr<Completion>>(std::move(done));
      job->done = [holder = completion](std::exception_ptr error) mutable {
        auto done = std::move(*holder);
        holder.reset();
        Completion::finish(std::move(done), std::move(error));
      };
      // On success the receiver is the only callback holder.
      completion.reset();
      submit(job);
    } catch (...) {
      auto error = std::current_exception();
      if (job && job->done) {
        auto callback = std::move(job->done);
        job.reset();
        callback(error);
      } else {
        if (completion) done = std::move(*completion);
        job.reset();
        Completion::finish(std::move(done), error);
      }
    }
  }
};

} // namespace luxir::test
