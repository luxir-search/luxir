// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "CacheDirectory.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {
namespace {
class CachedChecksumReader final : public ChecksumReader {
  std::shared_ptr<ChecksumReader> held;
  std::shared_ptr<cache::RangeCache> core;
  std::shared_ptr<AllocationAccount> account;
public:
  CachedChecksumReader(std::shared_ptr<ChecksumReader> held, std::shared_ptr<cache::RangeCache> core,
                       std::shared_ptr<AllocationAccount> account)
      : held(std::move(held)), core(std::move(core)), account(std::move(account)) {}
  uint64_t size() const override { return held->size(); }
  std::shared_ptr<InputFile> map() override { return std::make_shared<CachedInputFile>(core, held->source(), account); }
  std::shared_ptr<ReadSource> source() override { return held->source(); }
  FileCheck checksum(const std::function<void(size_t)>& progress = {}) override { return held->checksum(progress); }
};
}

CacheStorage::CacheStorage(cache::CacheOptions options, std::shared_ptr<StorageMemory> nodeMemory)
    : nodeMemory(std::move(nodeMemory)) {
  if (!options.capacityBytes) throw std::invalid_argument("cache storage needs a positive byte budget");
  try { core = std::make_shared<cache::RangeCache>(options, std::make_shared<StorageAllocationAccount>(this->nodeMemory)); }
  catch (...) { rethrowStorageReadError(); }
}

CacheDirectory::CacheDirectory(std::shared_ptr<Directory> delegate, std::shared_ptr<CacheStorage> storage,
                               std::shared_ptr<StorageMemory> memory)
    : DelegatingDirectory(std::move(delegate)), storage(std::move(storage)) {
  if (!this->delegate || !this->storage) throw std::invalid_argument("cache directory needs a source directory and storage");
  account = std::make_shared<StorageAllocationAccount>(memory ? std::move(memory) : this->storage->memory());
}

std::shared_ptr<InputFile> CacheDirectory::openFile(std::string_view name, OpenOptions options) {
  auto source = delegate->openSource(name, options);
  if (!source) return {};
  return std::make_shared<CachedInputFile>(storage->engine(), std::move(source), account);
}

std::shared_ptr<ChecksumReader> CacheDirectory::openChecksum(std::string_view name, bool direct) {
  auto held = delegate->openChecksum(name, direct);
  if (!held) return {};
  return std::make_shared<CachedChecksumReader>(std::move(held), storage->engine(), account);
}

} // namespace luxir
