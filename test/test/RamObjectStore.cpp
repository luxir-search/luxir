// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "RamObjectStore.h"

#include "luxir/store/DirectoryFactory.h"
#include "luxir/store/object/Crc64Nvme.h"
#include "luxir/util/Signal.h"
#include <atomic>
#include <condition_variable>
#include <cstring>
#include <map>

namespace luxir::test {
namespace {
using Kind = ObjectStoreError::Kind;
void checkStop(std::stop_token stop) {
  if (stop.stop_requested()) throw ObjectStoreError(Kind::CANCELLED, "RAM object request cancelled");
}
}

struct RamObjectStore::State {
  std::mutex mutex;
  std::condition_variable stopped;
  const std::chrono::milliseconds delay;
  const size_t pageSize;
  const bool reportChecksum;
  uint64_t revision = 0; // Versions of fixture objects are never reused.
  std::map<std::string, Whole, std::less<>> keys;
  struct Pending {
    std::string key;
    std::map<uint32_t, Whole> parts;
  };
  std::map<std::string, Pending, std::less<>> uploads;
  std::vector<Request> requests;

  State(std::chrono::milliseconds delay, size_t pageSize, bool reportChecksum)
      : delay(delay), pageSize(pageSize), reportChecksum(reportChecksum) {
    if (!pageSize || delay.count() < 0) throw std::invalid_argument("invalid RAM object store options");
  }

  void request(std::unique_lock<std::mutex>& lock, const std::atomic<bool>& closing, Operation operation, std::string_view key,
               uint64_t offset = 0, uint64_t length = 0) {
    if (closing.load(std::memory_order_relaxed)) throw ObjectStoreError(Kind::CANCELLED, "RAM object store is stopping");
    requests.push_back({operation, std::string(key), offset, length});
    if (delay.count() && stopped.wait_for(lock, delay, [&] { return closing.load(std::memory_order_relaxed); })) {
      throw ObjectStoreError(Kind::CANCELLED, "RAM object store stopped during request");
    }
  }

  Mutation install(std::string_view key, std::string bytes, Condition condition) {
    auto it = keys.find(key);
    if (condition.version ? it == keys.end() || it->second.version != *condition.version : it != keys.end()) {
      return {Outcome::REFUSED, {}};
    }
    auto version = std::to_string(++revision);
    keys.insert_or_assign(std::string(key), Whole{std::move(bytes), version});
    return {Outcome::APPLIED, std::move(version)};
  }

  auto pending(const Upload& upload) {
    auto it = uploads.find(upload.id);
    if (it == uploads.end() || it->second.key != upload.key) {
      throw ObjectStoreError(Kind::MISSING, "unknown RAM upload for " + upload.key);
    }
    return it;
  }

  void read(Range range, const std::atomic<bool>& closing) {
    std::unique_lock lock(mutex);
    request(lock, closing, RANGE, range.key, range.op.offset, range.op.length);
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
  std::shared_ptr<std::atomic<bool>> closing;
  Range range;
  std::unique_ptr<Completion> done;
  void operator()() noexcept {
    std::exception_ptr error;
    try { state->read(range, *closing); }
    catch (...) { error = std::current_exception(); }
    Completion::finish(std::move(done), std::move(error));
  }
};

RamObjectStore::RamObjectStore(std::chrono::milliseconds delay, size_t pageSize, bool reportChecksum)
    : state(std::make_shared<State>(delay, pageSize, reportChecksum)), workers(4) {}

RamObjectStore::RamObjectStore(std::shared_ptr<State> state) : state(std::move(state)), workers(4) {}
std::shared_ptr<RamObjectStore> RamObjectStore::client() const {
  return std::shared_ptr<RamObjectStore>(new RamObjectStore(state));
}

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

void RamObjectStore::shutdown() noexcept {
  {
    std::lock_guard lock(state->mutex);
    closing->store(true, std::memory_order_relaxed);
  }
  state->stopped.notify_all();
}

std::optional<ObjectStore::Whole> RamObjectStore::getWhole(std::string_view key, uint64_t maxBytes, std::stop_token stop) {
  checkStop(stop);
  if (Signal::emit("ramObjectBeforeWhole", this, &key)) throw ObjectStoreError(Kind::RETRY_EXHAUSTED, "RAM whole fault");
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, WHOLE, key);
  auto it = state->keys.find(key);
  if (it == state->keys.end()) return {};
  if (it->second.bytes.size() > maxBytes) throw ObjectStoreError(Kind::DAMAGED, "object exceeds whole-get limit");
  return it->second;
}

std::optional<ObjectStore::Probe> RamObjectStore::probe(std::string_view key, std::stop_token stop) {
  checkStop(stop);
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, PROBE, key);
  auto it = state->keys.find(key);
  if (it == state->keys.end()) return {};
  return Probe{it->second.bytes.size(), it->second.version};
}

ObjectStore::Page RamObjectStore::list(std::string_view prefix, char delimiter, std::optional<std::string_view> token, std::stop_token stop, Condition::Admission lane) {
  checkStop(stop);
  ListAttempt attempt{prefix, token, lane == Condition::CLEANUP};
  if (Signal::emit("ramObjectBeforeList", this, &attempt)) throw ObjectStoreError(Kind::RETRY_EXHAUSTED, "RAM listing fault");
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, LIST, prefix);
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

ObjectStore::Mutation RamObjectStore::put(std::string_view key, std::span<const std::byte> bytes,
                                           Condition condition, std::stop_token stop) {
  if (condition.crc64nvme && *condition.crc64nvme != Crc64Nvme::digest(bytes)) {
    throw ObjectStoreError(Kind::DAMAGED, "bad RAM PUT checksum for " + std::string(key));
  }
  std::unique_lock lock(state->mutex);
  checkStop(stop);
  state->request(lock, *closing, PUT, key, 0, bytes.size());
  checkStop(stop);
  PutAttempt attempt{key, bytes, condition};
  lock.unlock();
  if (Signal::emit("ramObjectBeforePut", this, &attempt)) return {Outcome::UNKNOWN, {}};
  lock.lock();
  checkStop(stop);
  auto result = state->install(key, std::string((const char*)bytes.data(), bytes.size()), condition);
  lock.unlock();
  if (result.outcome == Outcome::APPLIED && Signal::emit("ramObjectAfterPut", this, &attempt)) return {Outcome::UNKNOWN, {}};
  return result;
}

ObjectStore::Upload RamObjectStore::beginUpload(std::string_view key, std::stop_token stop, Condition::Admission lane) {
  std::unique_lock lock(state->mutex);
  checkStop(stop);
  state->request(lock, *closing, BEGIN_UPLOAD, key);
  checkStop(stop);
  auto id = std::to_string(++state->revision);
  state->uploads.emplace(id, State::Pending{std::string(key), {}});
  return {std::string(key), std::move(id), lane};
}

ObjectStore::Part RamObjectStore::putPart(const Upload& upload, uint32_t number, std::span<const std::byte> bytes,
                                         std::stop_token stop) {
  if (!number || number > maxParts || bytes.empty() || bytes.size() > maxPartBytes) {
    throw std::invalid_argument("invalid RAM multipart part");
  }
  std::unique_lock lock(state->mutex);
  checkStop(stop);
  state->request(lock, *closing, PUT_PART, upload.key, number, bytes.size());
  checkStop(stop);
  auto& parts = state->pending(upload)->second.parts;
  auto tag = std::to_string(++state->revision);
  parts.insert_or_assign(number, Whole{std::string((const char*)bytes.data(), bytes.size()), tag});
  return {number, std::move(tag), Crc64Nvme::digest(bytes)};
}

ObjectStore::Mutation RamObjectStore::completeUpload(const Upload& upload, std::span<const Part> parts,
                                                      Checksum checksum, std::stop_token stop) {
  if (parts.empty() || parts.size() > maxParts || !checksum.size || checksum.size > maxObjectBytes) {
    throw std::invalid_argument("invalid RAM multipart completion");
  }
  std::unique_lock lock(state->mutex);
  checkStop(stop);
  state->request(lock, *closing, COMPLETE_UPLOAD, upload.key);
  checkStop(stop);
  auto pending = state->pending(upload);
  if (state->keys.contains(upload.key)) return {Outcome::REFUSED, {}};
  std::string bytes;
  Crc64Nvme crc;
  uint32_t number = 0;
  for (const auto& part : parts) {
    auto found = pending->second.parts.find(++number);
    if (part.number != number || found == pending->second.parts.end() || part.tag != found->second.version ||
        (number < parts.size() && found->second.bytes.size() < minPartBytes)) {
      throw ObjectStoreError(Kind::DAMAGED, "invalid RAM upload part for " + upload.key);
    }
    auto data = std::as_bytes(std::span(found->second.bytes));
    if (Crc64Nvme::digest(data) != part.checksum) throw ObjectStoreError(Kind::DAMAGED, "bad RAM part checksum");
    crc.update(data);
    bytes += found->second.bytes;
  }
  if (bytes.size() != checksum.size || crc.value() != checksum.crc64nvme) {
    throw ObjectStoreError(Kind::DAMAGED, "bad RAM full object checksum for " + upload.key);
  }
  auto result = state->install(upload.key, std::move(bytes), Condition::createOnly());
  state->uploads.erase(pending);
  return result;
}

void RamObjectStore::abortUpload(const Upload& upload, std::stop_token stop) {
  checkStop(stop);
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, ABORT_UPLOAD, upload.key);
  auto it = state->uploads.find(upload.id);
  if (it != state->uploads.end() && it->second.key == upload.key) state->uploads.erase(it);
}

std::expected<ObjectStore::Checksum, ObjectStore::ChecksumMiss> RamObjectStore::checksum(std::string_view key,
                                                                                       std::stop_token stop) {
  checkStop(stop);
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, CHECKSUM, key);
  auto it = state->keys.find(key);
  if (it == state->keys.end()) return std::unexpected(ChecksumMiss::ABSENT);
  if (!state->reportChecksum) return std::unexpected(ChecksumMiss::UNAVAILABLE);
  const auto& bytes = it->second.bytes;
  return Checksum{bytes.size(), Crc64Nvme::digest(std::as_bytes(std::span(bytes)))};
}

void RamObjectStore::remove(std::string_view key, std::stop_token stop) {
  checkStop(stop);
  if (Signal::emit("ramObjectBeforeRemove", this, &key)) throw ObjectStoreError(Kind::RETRY_EXHAUSTED, "RAM delete fault");
  std::unique_lock lock(state->mutex);
  state->request(lock, *closing, REMOVE, key);
  state->keys.erase(key);
}

ReadSource::Shape RamObjectStore::rangeShape() const {
  return {1 << 20, 8 << 20, 16, (uint32_t)ReadIOPool::queuedBytes<RangeTask>()};
}

void RamObjectStore::getRange(Range range, std::unique_ptr<Completion> done) noexcept {
  RangeTask task = {state, closing, range, std::move(done)};
  try {
    if (!closing->load(std::memory_order_relaxed) && workers.tryEnqueue(task)) return;
    throw ObjectStoreError(Kind::CANCELLED, "RAM object store is stopping");
  } catch (...) { Completion::finish(std::move(task.done), std::current_exception()); }
}

} // namespace luxir::test
