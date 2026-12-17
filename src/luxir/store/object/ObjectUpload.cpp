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

namespace luxir {
namespace {

constexpr uint64_t preferredPartBytes = 8ULL << 20;
constexpr uint64_t workingBytes = 64ULL << 20;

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
                 ObjectStore::Checksum expected, std::stop_token stop, std::span<const std::byte> small = {}) {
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
  if (expected.size <= preferredPartBytes) {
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

void uploadObject(ObjectStore& store, std::string_view key, ReadSource& source, std::stop_token stop) {
  auto size = source.size();
  if (key.empty() || size > ObjectStore::maxObjectBytes) throw std::invalid_argument("invalid object upload size or key");
  checkStop(stop);
  if (size <= preferredPartBytes) {
    auto storage = std::make_unique_for_overwrite<std::byte[]>(size);
    auto bytes = std::span(storage.get(), (size_t)size);
    readBytes(source, 0, bytes, stop);
    auto result = store.put(key, bytes, ObjectStore::Condition::createOnly(), stop);
    if (result.outcome != ObjectStore::Outcome::APPLIED) {
      verifyTaken(store, key, result, {size, Crc64Nvme::digest(bytes)}, stop, bytes);
    }
    return;
  }

  auto width = std::max(preferredPartBytes, (size + ObjectStore::maxParts - 1) / ObjectStore::maxParts);
  auto count = (uint32_t)((size + width - 1) / width);
  // Large files may need a single part larger than the normal working budget.
  auto lanes = std::min<uint64_t>({count, 4, std::max<uint64_t>(1, workingBytes / width)});
  auto upload = store.beginUpload(key, stop);
  bool applied = false;
  auto abort = scope_guard([&] {
    if (applied) return;
    try { store.abortUpload(upload, stop); }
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
      auto storage = std::make_unique_for_overwrite<std::byte[]>(width);
      for (;;) {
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
          readBytes(source, offset, bytes, token);
          crc.update(bytes);
        }
        parts[part] = store.putPart(upload, part + 1, bytes, token);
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
  ObjectStore::Checksum checksum{size, crc.value()};
  auto result = store.completeUpload(upload, parts, checksum, stop);
  applied = result.outcome == ObjectStore::Outcome::APPLIED;
  if (!applied) verifyTaken(store, key, result, checksum, stop);
}

} // namespace luxir
