// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "InputFile.h"
#include "AcquireJoin.h"
#include "RAMReadSource.h"

namespace luxir {

InputFile::InputFile(const char* base, uint64_t bytes) { setDirectImage(base, bytes); }

void InputFile::setDirectImage(const char* base, uint64_t bytes) {
  if (directImage || imageCore || bytes > SIZE_MAX || (bytes && !base)
      || (uintptr_t)base % kReadViewAlign) throw std::invalid_argument("invalid direct image");
  imageBase = base;
  imageBytes = bytes;
  directImage = true;
}

InputFile::InputFile(std::shared_ptr<cache::CacheCore> core, std::shared_ptr<ReadSource> source,
                     std::shared_ptr<AllocationAccount> account) : imageCore(std::move(core)) {
  if (!imageCore || !source || source->size() > SIZE_MAX) throw std::invalid_argument("invalid cached image");
  imageBytes = source->size();
  imageState = imageCore->open(source->identity(), imageBytes, source, std::move(account));
}

uint64_t InputFile::imageSize() const {
  if (!directImage && !imageCore) throw std::logic_error("InputFile has no image");
  return imageBytes;
}

void InputFile::copyImage(const InputFile& file) {
  if (directImage || imageCore) throw std::logic_error("cannot replace an InputFile image");
  file.imageSize();
  imageBase = file.imageBase;
  imageBytes = file.imageBytes;
  directImage = file.directImage;
  imageCore = file.imageCore;
  imageState = file.imageState;
}

HeldRange InputFile::acquireLegacy(ByteRange range) {
  checkRange(range, imageSize());
  if (!range.length) return {};
  auto holds = acquireAll(std::span(&range, 1));
  return std::move(holds.front());
}

std::vector<HeldRange> InputFile::acquireAll(std::span<const ByteRange> ranges) {
  std::vector<HeldRange> result;
  AcquireJoin join;
  join.acquire(*this, ranges, [&](std::vector<HeldRange>&& holds) { result = std::move(holds); });
  join.wait();
  return result;
}

std::unique_ptr<char[]> RAMInputFile::allocate(size_t size) {
  static_assert(__STDCPP_DEFAULT_NEW_ALIGNMENT__ >= kReadViewAlign);
  return std::make_unique_for_overwrite<char[]>(std::max(size, kReadViewAlign));
}

RAMInputFile::RAMInputFile(std::unique_ptr<char[]> fileData, size_t size, StorageCharge charge)
    : data(fileData.release(), [charge = std::move(charge)](const char* bytes) { delete[] bytes; }), sz(size) { setDirectImage(data.get(), sz); }

size_t RAMInputFile::size() { return sz; }

std::shared_ptr<ReadSource> RAMInputFile::source(ReadIdentity identity) const {
  return std::make_shared<RAMReadSource>(data, sz, std::move(identity));
}

} // namespace luxir
