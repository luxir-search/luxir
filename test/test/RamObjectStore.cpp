// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "RamObjectStore.h"

#include "luxir/store/DirectoryFactory.h"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <map>

namespace luxir::test {
namespace {
using Kind = ObjectStoreError::Kind;
}

struct RamObjectStore::State {
  std::mutex mutex;
  std::condition_variable stopped;
  std::atomic<bool> closing = false;
  const std::chrono::milliseconds delay;
  const size_t pageSize;
  uint64_t revision = 0; // Versions of fixture objects are never reused.
  std::map<std::string, Whole, std::less<>> keys;
  std::vector<Request> requests;

  State(std::chrono::milliseconds delay, size_t pageSize) : delay(delay), pageSize(pageSize) {
    if (!pageSize || delay.count() < 0) throw std::invalid_argument("invalid RAM object store options");
  }

  void request(std::unique_lock<std::mutex>& lock, Operation operation, std::string_view key,
               uint64_t offset = 0, uint64_t length = 0) {
    if (closing.load(std::memory_order_relaxed)) throw ObjectStoreError(Kind::CANCELLED, "RAM object store is stopping");
    requests.push_back({operation, std::string(key), offset, length});
    if (delay.count() && stopped.wait_for(lock, delay, [&] { return closing.load(std::memory_order_relaxed); })) {
      throw ObjectStoreError(Kind::CANCELLED, "RAM object store stopped during request");
    }
  }

  void read(Range range) {
    std::unique_lock lock(mutex);
    request(lock, RANGE, range.key, range.op.offset, range.op.length);
    auto entry = keys.find(range.key);
    if (entry == keys.end()) throw ObjectStoreError(Kind::MISSING, "missing object: " + std::string(range.key));
    if (!range.version.empty() && entry->second.version != range.version) {
      throw ObjectStoreError(Kind::VERSION_CHANGED, "object version changed: " + std::string(range.key));
    }
    const auto& bytes = entry->second.bytes;
    if (bytes.size() != range.totalSize) {
      throw ObjectStoreError(Kind::DAMAGED, "object total size differs from expected size: " + std::string(range.key));
    }
    checkReadOp(range.op, bytes.size());
    if (range.op.length) std::memcpy(range.op.dest, bytes.data() + range.op.offset, range.op.length);
  }
};

struct RamObjectStore::RangeTask {
  std::shared_ptr<State> state;
  Range range;
  std::unique_ptr<Completion> done;
  void operator()() noexcept {
    std::exception_ptr error;
    try { state->read(range); }
    catch (...) { error = std::current_exception(); }
    Completion::finish(std::move(done), std::move(error));
  }
};

RamObjectStore::RamObjectStore(std::chrono::milliseconds delay, size_t pageSize)
    : state(std::make_shared<State>(delay, pageSize)), workers(4) {}

void RamObjectStore::import(DirectoryFactory& source, std::string_view prefix) {
  std::string root(prefix);
  if (!root.empty() && !root.ends_with('/')) root += '/';
  auto copy = [&](this auto& self, const std::string& path) -> void {
    constexpr auto authoritative = StorageRoot::AUTHORITATIVE;
    auto dir = source.directory(authoritative, path);
    for (const auto& child : source.children(authoritative, path)) {
      auto relative = path.empty() ? child.name : path + '/' + child.name;
      if (child.directory) {
        self(relative);
      } else if (auto bytes = dir->readAll(child.name)) {
        std::lock_guard lock(state->mutex);
        auto& object = state->keys[root + relative];
        if (object.version.empty() || object.bytes != *bytes) {
          object = {std::move(*bytes), std::to_string(++state->revision)};
        }
      }
    }
  };
  copy("");
}

void RamObjectStore::erase(std::string_view key) {
  std::lock_guard lock(state->mutex);
  state->keys.erase(key);
}

std::vector<RamObjectStore::Request> RamObjectStore::takeRequests() {
  std::lock_guard lock(state->mutex);
  return std::exchange(state->requests, {});
}

void RamObjectStore::shutdown() {
  {
    std::lock_guard lock(state->mutex);
    state->closing.store(true, std::memory_order_relaxed);
  }
  state->stopped.notify_all();
}

std::optional<ObjectStore::Whole> RamObjectStore::getWhole(std::string_view key, uint64_t maxBytes) {
  std::unique_lock lock(state->mutex);
  state->request(lock, WHOLE, key);
  auto it = state->keys.find(key);
  if (it == state->keys.end()) return {};
  if (it->second.bytes.size() > maxBytes) throw ObjectStoreError(Kind::DAMAGED, "object exceeds whole-get limit");
  return it->second;
}

std::optional<ObjectStore::Probe> RamObjectStore::probe(std::string_view key) {
  std::unique_lock lock(state->mutex);
  state->request(lock, PROBE, key);
  auto it = state->keys.find(key);
  if (it == state->keys.end()) return {};
  return Probe{it->second.bytes.size(), it->second.version};
}

ObjectStore::Page RamObjectStore::list(std::string_view prefix, char delimiter, std::optional<std::string_view> token) {
  std::unique_lock lock(state->mutex);
  state->request(lock, LIST, prefix);
  Page page;
  auto it = token ? state->keys.upper_bound(*token) : state->keys.lower_bound(prefix);
  auto matches = [&] { return it != state->keys.end() && it->first.starts_with(prefix); };
  for (size_t count = 0; matches(); ++count) {
    if (count == state->pageSize) {
      page.next = std::prev(it)->first;
      break;
    }
    auto split = it->first.find(delimiter, prefix.size());
    if (split == std::string::npos) {
      page.objects.push_back({it->first, it->second.bytes.size()});
      ++it;
    } else {
      const auto& child = page.prefixes.emplace_back(it->first.substr(0, split + 1));
      do { ++it; } while (it != state->keys.end() && it->first.starts_with(child));
    }
  }
  return page;
}

ReadSource::Shape RamObjectStore::rangeShape() const {
  return {64 << 10, 8 << 20, 16, (uint32_t)ReadIOPool::queuedBytes<RangeTask>()};
}

void RamObjectStore::getRange(Range range, std::unique_ptr<Completion> done) noexcept {
  RangeTask task = {state, range, std::move(done)};
  try {
    if (!state->closing.load(std::memory_order_relaxed) && workers.tryEnqueue(task)) return;
    throw ObjectStoreError(Kind::CANCELLED, "RAM object store is stopping");
  } catch (...) { Completion::finish(std::move(task.done), std::current_exception()); }
}

} // namespace luxir::test
