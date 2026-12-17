// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BucketCleanup.h"

#include <set>
#include <utility>

#include "luxir/index/CommitSnapshot.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/object/ObjectStore.h"
#include "luxir/util/Signal.h"

namespace luxir {
namespace {
using namespace std::chrono_literals;

BucketCleanup::Batch list(ObjectStore& store, const std::string& prefix, bool trees, std::stop_token stop) {
  BucketCleanup::Batch found;
  std::optional<std::string> token;
  do {
    auto page = store.list(prefix, '/', token, stop, ObjectStore::Condition::CLEANUP);
    if (trees) {
      for (const auto& key : page.prefixes) {
        if (!key.starts_with(prefix) || !key.ends_with('/')) continue;
        auto name = std::string_view(key).substr(prefix.size());
        if (name.empty()) continue;
        name.remove_suffix(1);
        if (CommitId::validIncarnation(name)) found.push_back({std::string(name)});
      }
    } else {
      for (const auto& [key, size] : page.objects) {
        if (!key.starts_with(prefix)) continue;
        auto name = std::string_view(key).substr(prefix.size());
        if (!name.contains('/') && Manifest::indexFile(name)) found.push_back({std::string(name), size});
      }
    }
    if (token && token == page.next) throw std::runtime_error("bucket cleanup listing did not advance");
    token = std::move(page.next);
  } while (token);
  return found;
}
} // namespace

BucketCleanup::BucketCleanup(std::chrono::milliseconds retention, Now now)
    : retention(retention), now(std::move(now)) {}

void BucketCleanup::start(ObjectStore& store, std::string prefix, std::function<void(std::string_view)> ready) {
  thread = std::jthread([this, &store, prefix = std::move(prefix), ready = std::move(ready)](std::stop_token stop) {
    run(store, prefix, ready, stop);
  });
}

void BucketCleanup::stop() {
  if (thread.joinable()) {
    thread.request_stop();
    thread.join();
  }
}

void BucketCleanup::scan(std::string_view path, std::shared_ptr<const CommitSnapshot> tip) {
  std::lock_guard lock(mutex);
  auto& job = jobs[std::string(path)];
  if (!job) job = std::make_shared<Job>();
  if (tip) job->tip = std::move(tip);
  if (job->phase == IDLE) {
    job->phase = SCAN;
    job->due = now();
    ++changes;
    wake.notify_one();
  } else job->again = true;
}

void BucketCleanup::forget(std::string_view path) {
  std::lock_guard lock(mutex);
  jobs.erase(path);
}

std::optional<BucketCleanup::Batch> BucketCleanup::take(std::string_view path) {
  std::lock_guard lock(mutex);
  auto it = jobs.find(path);
  if (it == jobs.end() || it->second->phase != READY) return {};
  it->second->phase = CHECKING;
  return std::move(it->second->batch);
}

void BucketCleanup::finish(std::string_view path, Batch batch, bool revisit) {
  bool authorized = !batch.empty();
  {
    std::lock_guard lock(mutex);
    auto it = jobs.find(path);
    if (it == jobs.end()) return;
    auto& job = *it->second;
    job.again |= revisit;
    if (!authorized) {
      job.phase = std::exchange(job.again, false) ? SCAN : IDLE;
      job.due = now() + (revisit ? retention : 0ms); // What blocked it can last, and nothing is urgent.
    } else {
      job.phase = DELETE;
      job.due = now() + retention;
      job.batch = std::move(batch);
    }
    ++changes;
    wake.notify_one();
  }
  if (authorized) Signal::emit("bucketCleanupAuthorized", this, &path);
}

void BucketCleanup::error(std::string_view path, std::string message) {
  std::lock_guard lock(mutex);
  progress.error = std::string(path) + ": " + std::move(message);
}

BucketCleanup::Status BucketCleanup::status() {
  std::lock_guard lock(mutex);
  return progress;
}

void BucketCleanup::run(ObjectStore& store, const std::string& prefix,
                        const std::function<void(std::string_view)>& ready, std::stop_token stop) {
  while (!stop.stop_requested()) {
    std::string path;
    std::shared_ptr<Job> job;
    std::shared_ptr<const CommitSnapshot> tip;
    Phase phase = IDLE;
    {
      std::unique_lock lock(mutex);
      auto due = Clock::time_point::max();
      auto selected = jobs.end();
      for (auto it = jobs.begin(); it != jobs.end(); ++it) {
        auto& entry = *it->second;
        if ((entry.phase == SCAN || entry.phase == DELETE) && entry.due < due) {
          due = entry.due;
          selected = it;
        }
      }
      auto time = now();
      if (due > time) {
        auto seen = changes;
        auto changed = [&] { return changes != seen; };
        if (due == Clock::time_point::max()) wake.wait(lock, stop, changed);
        else wake.wait_for(lock, stop, due - time, changed);
        continue;
      }
      path = selected->first;
      job = selected->second;
      phase = job->phase;
      tip = job->tip;
    }

    Batch found;
    std::string error;
    auto key = prefix + path;
    bool skipped = false;
    auto remove = [&](const std::string& name, uint64_t size) {
      try { store.remove(name, stop); }
      catch (const ObjectStoreError& e) {
        // Refused, for instance by an object lock. The next scan tries it again.
        if (e.kind() != ObjectStoreError::Kind::CONFIGURATION) throw;
        skipped = true;
        this->error(path, e.what());
        return;
      }
      std::lock_guard lock(mutex);
      ++progress.removed;
      progress.bytes += size;
    };
    try {
      if (phase == SCAN) {
        found = list(store, key, !tip, stop);
        if (tip) {
          std::set<std::string_view, std::less<>> live;
          auto manifest = tip->manifestName();
          live.insert(manifest);
          for (const auto& file : tip->files) live.insert(file.name);
          std::erase_if(found, [&](const auto& item) { return live.contains(item.name); });
        }
      } else {
        while (!job->batch.empty()) {
          const auto& item = job->batch.back();
          if (tip) remove(key + item.name, item.size);
          else {
            auto tree = key + item.name + '/';
            if (job->children.empty()) {
              auto children = list(store, tree, false, stop);
              children.push_back({"STATE"});
              job->children = std::move(children);
            }
            while (!job->children.empty()) {
              const auto& child = job->children.back();
              remove(tree + child.name, child.size);
              if (child.name == "STATE") Signal::emit("bucketCleanupStateRemoved", this, &tree);
              job->children.pop_back();
            }
          }
          job->batch.pop_back();
        }
      }
    } catch (const std::exception& e) { error = e.what(); }

    bool notify = false;
    {
      std::lock_guard lock(mutex);
      auto registered = jobs.find(path);
      if (registered == jobs.end() || registered->second != job) continue;
      job->again |= skipped;
      if (!error.empty()) {
        progress.error = path + ": " + error;
        job->due = now() + job->backoff;
        job->backoff = std::min(job->backoff * 2, 60'000ms);
      } else {
        job->backoff = 100ms;
        if (!found.empty()) {
          job->batch = std::move(found);
          job->phase = READY;
          notify = true;
        } else {
          job->phase = std::exchange(job->again, false) ? SCAN : IDLE;
          job->due = now();
        }
      }
    }
    if (notify) ready(path);
  }
}

} // namespace luxir
