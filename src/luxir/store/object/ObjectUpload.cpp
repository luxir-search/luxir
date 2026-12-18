// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ObjectUpload.h"
#include "Crc64Nvme.h"
#include "luxir/store/FileIOException.h"
#include "luxir/util/luxir_util.h"

#include <algorithm>
#include <cstring>
#include <future>
#include <mutex>
#include <thread>
#define XXH_STATIC_LINKING_ONLY
#include <xxhash.h>

namespace luxir {
namespace {

enum class UploadIntent { CREATE, UPLOAD_OR_REUSE };

void checkStop(std::stop_token stop) {
  if (stop.stop_requested()) throw ObjectStoreError(ObjectStoreError::Kind::CANCELLED, "object upload cancelled");
}

void readBytes(ReadSource& source, uint64_t offset, std::span<std::byte> dest, std::stop_token stop) {
  auto limit = source.shape().maxBytes;
  while (!dest.empty()) {
    checkStop(stop);
    auto count = limit ? std::min<uint64_t>(limit, dest.size()) : dest.size();
    ReadOp op{offset, count, (char*)dest.data()};
    auto done = std::make_shared<std::promise<std::exception_ptr>>();
    auto result = done->get_future();
    source.read(std::span(&op, 1), [done](size_t, std::exception_ptr error) { done->set_value(std::move(error)); });
    if (auto error = result.get()) std::rethrow_exception(error);
    offset += count;
    dest = dest.subspan(count);
  }
}

void verifyTaken(ObjectStore& store, std::string_view key, const ObjectStore::Mutation& result,
                 ObjectStore::Checksum expected, UploadIntent intent, std::stop_token stop,
                 std::span<const std::byte> small = {}) {
  if (intent == UploadIntent::CREATE && result.outcome == ObjectStore::Outcome::REFUSED) {
    throw ObjectStoreError(ObjectStoreError::Kind::VERSION_CHANGED, "object already exists: " + std::string(key));
  }
  auto unresolved = [&] {
    return PublicationOutcomeUnknown("cannot confirm object upload: " + std::string(key) + result.diagnostic());
  };
  auto observe = [&](auto&& read) {
    try { return read(); }
    catch (...) {
      if (result.outcome == ObjectStore::Outcome::UNKNOWN) throw unresolved();
      throw;
    }
  };
  if (auto actual = observe([&] { return store.checksum(key, stop); })) {
    if (actual->size == expected.size && actual->crc64nvme == expected.crc64nvme) return;
    throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + std::string(key));
  }
  if (expected.size <= objectSinglePutBytes) {
    if (auto found = observe([&] { return store.probe(key, stop); })) {
      if (found->size != expected.size) {
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already has a different size: " + std::string(key));
      }
      if (auto actual = observe([&] { return store.getWhole(key, expected.size, stop); })) {
        if (actual->bytes.size() == small.size() &&
            (small.empty() || std::memcmp(actual->bytes.data(), small.data(), small.size()) == 0)) return;
        throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + std::string(key));
      }
    }
  }
  if (result.outcome == ObjectStore::Outcome::UNKNOWN) throw unresolved();
  throw ObjectStoreError(ObjectStoreError::Kind::CONFIGURATION,
                         "cannot verify taken object without a full checksum or small body: " + std::string(key));
}

} // namespace

void proveObjectConditions(ObjectStore& store, std::string_view key, std::stop_token stop) {
  using Outcome = ObjectStore::Outcome;
  auto bytes = [](std::string_view value) { return std::as_bytes(std::span(value)); };
  auto cleanup = scope_guard([&] {
    try { store.remove(key, stop); } catch (...) {}
  });
  auto expect = [&](const ObjectStore::Mutation& result, Outcome wanted) {
    if (result.outcome == Outcome::UNKNOWN) {
      throw ObjectStoreError(ObjectStoreError::Kind::RETRY_EXHAUSTED, "bucket capability probe has an unknown outcome");
    }
    if (result.outcome != wanted) throw ObjectConditionsUnsupported("bucket does not honor conditional publication");
  };
  auto create = ObjectStore::Condition::createOnly();
  auto first = store.put(key, bytes("one"), create, stop);
  expect(first, Outcome::APPLIED);
  expect(store.put(key, bytes("two"), create, stop), Outcome::REFUSED);
  auto second = store.put(key, bytes("two"), ObjectStore::Condition::match(first.version), stop);
  expect(second, Outcome::APPLIED);
  expect(store.put(key, bytes("three"), ObjectStore::Condition::match(first.version), stop), Outcome::REFUSED);
  auto upload = store.beginUpload(key, stop);
  auto abort = scope_guard([&] { try { store.abortUpload(upload); } catch (...) {} });
  auto part = store.putPart(upload, 1, bytes("three"), stop);
  expect(store.completeUpload(upload, std::span(&part, 1), {5, part.checksum}, stop), Outcome::REFUSED);
  auto observed = store.getWhole(key, 32, stop);
  if (!observed || observed->bytes != "two" || observed->version != second.version) {
    throw ObjectConditionsUnsupported("bucket capability probe changed the protected object");
  }
}

void UploadBudget::Release::operator()(std::byte* storage) const noexcept {
  delete[] storage;
  std::lock_guard lock(budget->mutex);
  budget->used -= bytes;
  if (!priority) budget->bulkUsed -= bytes;
  budget->released.notify_all();
}

UploadBudget::Buffer UploadBudget::allocate(uint64_t bytes, std::stop_token stop, bool priority) {
  {
    std::unique_lock lock(mutex);
    auto bulkLimit = limit - reserve;
    released.wait(lock, stop, [&] {
      return used == 0 || (used <= limit && bytes <= limit - used &&
                           (priority || (bulkUsed <= bulkLimit && bytes <= bulkLimit - bulkUsed)));
    });
    checkStop(stop);
    used += bytes;
    if (!priority) bulkUsed += bytes;
  }
  Buffer buffer(nullptr, Release{this, bytes, priority});
  try { buffer.reset(new std::byte[bytes]); }
  catch (...) {
    buffer.get_deleter()(nullptr);
    throw;
  }
  return buffer;
}

uint64_t objectUploadPartBytes(uint64_t size) {
  if (size > ObjectStore::maxObjectBytes) throw std::invalid_argument("object exceeds multipart size limit");
  return size <= objectSinglePutBytes ? size :
      std::max(objectSinglePutBytes, (size + ObjectStore::maxParts - 1) / ObjectStore::maxParts);
}

namespace {
void upload(ObjectStore& store, std::string_view key, uint64_t size, const ObjectFill& fill, UploadIntent intent,
            std::stop_token stop, const UploadCheck& check) {
  auto width = objectUploadPartBytes(size);
  if (key.empty()) throw std::invalid_argument("object upload needs a key");
  checkStop(stop);
  alignas(64) XXH3_state_t hash;
  if (check.xxh3) XXH3_64bits_reset(&hash);
  auto read = [&](uint64_t offset, std::span<std::byte> bytes, std::stop_token token) {
    checkStop(token);
    if (bytes.empty()) return;
    fill(offset, bytes, token);
    if (check.xxh3) XXH3_64bits_update(&hash, bytes.data(), bytes.size());
  };
  auto confirmed = [&](uint64_t count) { if (check.confirmed) check.confirmed(count); };
  auto verify = [&] {
    if (check.xxh3 && *check.xxh3 != XXH3_64bits_digest(&hash)) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "local file checksum differs from manifest: " + std::string(key));
    }
  };
  UploadBudget own(64ULL << 20);
  auto& budget = check.budget ? *check.budget : own;
  if (size <= objectSinglePutBytes) {
    auto storage = budget.allocate(size, stop, check.priority);
    auto bytes = std::span(storage.get(), (size_t)size);
    read(0, bytes, stop);
    verify();
    checkStop(stop);
    auto condition = ObjectStore::Condition::createOnly();
    if (check.priority) condition.admission = ObjectStore::Condition::SMALL_UPLOAD;
    auto result = store.put(key, bytes, condition, stop);
    if (result.outcome != ObjectStore::Outcome::APPLIED) {
      verifyTaken(store, key, result, {size, Crc64Nvme::digest(bytes)}, intent, stop, bytes);
    }
    confirmed(size);
    return;
  }

  auto count = (uint32_t)((size + width - 1) / width);
  auto lanes = std::min<uint32_t>(count, 4);
  if (auto existing = intent == UploadIntent::UPLOAD_OR_REUSE ? store.checksum(key, stop) : std::nullopt) {
    if (existing->size != size) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already has a different size: " + std::string(key));
    }
    auto storage = budget.allocate(width, stop);
    Crc64Nvme crc;
    for (uint64_t offset = 0; offset < size; offset += width) {
      auto bytes = std::span(storage.get(), (size_t)std::min(width, size - offset));
      read(offset, bytes, stop);
      crc.update(bytes);
    }
    verify();
    if (crc.value() != existing->crc64nvme) {
      throw ObjectStoreError(ObjectStoreError::Kind::DAMAGED, "object already contains different bytes: " + std::string(key));
    }
    confirmed(size);
    return;
  }
  auto session = store.beginUpload(key, stop);
  bool applied = false;
  auto abort = scope_guard([&] {
    if (applied) return;
    try { store.abortUpload(session); }
    catch (...) { /* Preserve the original outcome and leave cleanup to the store. */ }
  });
  std::vector<ObjectStore::Part> parts(count);
  std::mutex input;
  std::mutex failures;
  std::exception_ptr failure;
  uint32_t next = 0;
  Crc64Nvme crc;
  std::stop_source cancel;
  std::stop_callback external(stop, [&] { cancel.request_stop(); });
  auto token = cancel.get_token();
  auto worker = [&] {
    try {
      for (;;) {
        {
          std::lock_guard lock(input);
          if (next == count) return;
        }
        // Waits before taking the input lock, so a waiting lane never blocks one that has a buffer.
        auto storage = budget.allocate(width, token);
        uint32_t part;
        std::span<std::byte> bytes;
        {
          // Hash in source order, then release the input lock for concurrent PUTs.
          std::lock_guard lock(input);
          checkStop(token);
          if (next == count) return;
          part = next++;
          auto offset = part * width;
          bytes = std::span(storage.get(), (size_t)std::min(width, size - offset));
          read(offset, bytes, token);
          crc.update(bytes);
        }
        parts[part] = store.putPart(session, part + 1, bytes, token);
        confirmed(bytes.size());
      }
    } catch (...) {
      {
        std::lock_guard lock(failures);
        if (!failure) failure = std::current_exception();
      }
      cancel.request_stop();
    }
  };
  {
    std::vector<std::jthread> workers;
    try {
      workers.reserve(lanes - 1);
      for (size_t i = 1; i < lanes; ++i) workers.emplace_back(worker);
    } catch (...) {
      cancel.request_stop();
      throw;
    }
    worker();
  }
  if (failure) std::rethrow_exception(failure);
  checkStop(stop);
  verify();
  ObjectStore::Checksum checksum{size, crc.value()};
  auto result = store.completeUpload(session, parts, checksum, stop);
  applied = result.outcome == ObjectStore::Outcome::APPLIED;
  // A matching object checksum does not identify the upload session that installed it.
  if (!applied) verifyTaken(store, key, result, checksum, intent, stop);
}
} // namespace

void createObject(ObjectStore& store, std::string_view key, uint64_t size, const ObjectFill& fill,
                  uint64_t xxh3, std::stop_token stop, UploadBudget* budget) {
  upload(store, key, size, fill, UploadIntent::CREATE, stop, {.budget = budget, .xxh3 = xxh3, .priority = true});
}

void uploadOrReuseObject(ObjectStore& store, std::string_view key, ReadSource& source, std::stop_token stop,
                         const UploadCheck& check) {
  upload(store, key, source.size(), [&](uint64_t offset, std::span<std::byte> bytes, std::stop_token token) {
    readBytes(source, offset, bytes, token);
  }, UploadIntent::UPLOAD_OR_REUSE, stop, check);
}

} // namespace luxir
