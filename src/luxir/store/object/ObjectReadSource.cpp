// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectReadSource.h"
#include "luxir/store/StorageReadError.h"

#include <cerrno>
#include <variant>

namespace luxir {
namespace {

using Callback = std::variant<ReadDone, std::shared_ptr<ReadDone>>;

class RangeCompletion final : public ObjectStore::Completion {
  const ReadIdentity& identity;  // The caller holds the source through this completion.
  size_t index;
  Callback done;
public:
  RangeCompletion(const ReadIdentity& identity, size_t index, Callback done) noexcept
      : identity(identity), index(index), done(std::move(done)) {}

  void complete(std::exception_ptr error) noexcept override {
    if (error) {
      try { std::rethrow_exception(error); }
      catch (const ObjectStoreError& failure) {
        switch (failure.kind()) {
        case ObjectStoreError::Kind::MISSING:
          error = readSourceError(identity, ENOENT);
          break;
        case ObjectStoreError::Kind::VERSION_CHANGED:
          error = readSourceError(identity, ESTALE);
          break;
        case ObjectStoreError::Kind::RETRY_EXHAUSTED:
          try { throw ReadRetryExhaustedError(failure.what()); }
          catch (...) { error = std::current_exception(); }
          break;
        default:
          break;
        }
      } catch (...) {}
    }
    auto callback = std::move(done);
    auto op = index;
    delete this;
    if (auto* single = std::get_if<ReadDone>(&callback)) (*single)(op, std::move(error));
    else (*std::get<std::shared_ptr<ReadDone>>(callback))(op, std::move(error));
  }
};

} // namespace

ObjectReadSource::ObjectReadSource(std::shared_ptr<ObjectStore> store, ReadIdentity identity, uint64_t size, std::shared_ptr<void> lease)
    : store(std::move(store)), fileIdentity(std::move(identity)), bytes(size), lease(std::move(lease)) {}

ReadSource::Shape ObjectReadSource::shape() const {
  auto result = store->rangeShape();
  result.queuedBytes += sizeof(RangeCompletion);
  return result;
}

void ObjectReadSource::read(std::span<const ReadOp> ops, ReadDone done) noexcept {
  // Inline completion can release the source and the last store owner on the final op.
  auto transport = store;
  std::shared_ptr<ReadDone> batch;
  if (ops.size() > 1) {
    // One callback owner for the batch, independent of individual request reservations.
    try { batch = std::make_shared<ReadDone>(std::move(done)); }
    catch (...) {
      auto error = std::current_exception();
      for (size_t i = 0; i < ops.size(); ++i) done(i, error);
      return;
    }
  }
  for (size_t i = 0; i < ops.size(); ++i) {
    auto op = ops[i];
    std::exception_ptr error;
    try {
      checkReadOp(op, bytes);
      if (op.length) {
        // Allocate before moving the final callback, so allocation failure can still complete it.
        auto completion = std::unique_ptr<RangeCompletion>(new RangeCompletion(fileIdentity, i,
            batch ? Callback(batch) : Callback(std::move(done))));
        transport->getRange({fileIdentity.incarnation, fileIdentity.version, bytes, op}, std::move(completion));
        continue;
      }
    } catch (...) {
      error = std::current_exception();
    }
    (batch ? *batch : done)(i, std::move(error));
  }
}

} // namespace luxir
