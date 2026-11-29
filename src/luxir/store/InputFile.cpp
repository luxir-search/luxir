// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "InputFile.h"
#include "AcquireJoin.h"
#include "RAMReadSource.h"

namespace luxir {

void InputFile::acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept {
  std::vector<HeldRange> holds;
  std::exception_ptr failure;
  try {
    holds.reserve(ranges.size());
    for (const auto& range : ranges) holds.push_back(acquire(range));
  } catch (...) {
    holds.clear();
    failure = std::current_exception();
  }
  done(std::move(holds), std::move(failure));
}

std::vector<HeldRange> InputFile::acquireAll(std::span<const ByteRange> ranges) {
  std::vector<HeldRange> result;
  AcquireJoin join;
  join.acquire(*this, ranges, [&](std::vector<HeldRange>&& holds) { result = std::move(holds); });
  join.wait();
  return result;
}

RAMInputFile::RAMInputFile(std::unique_ptr<char[]> fileData, size_t size, StorageCharge charge)
    : data(fileData.release(), [charge = std::move(charge)](const char* bytes) { delete[] bytes; }), sz(size) {}

size_t RAMInputFile::size() { return sz; }

HeldRange RAMInputFile::acquire(ByteRange range) {
  checkRange(range, sz);
  return {data.get() + range.offset, range.length};
}

std::shared_ptr<ReadSource> RAMInputFile::source(ReadIdentity identity) const {
  return std::make_shared<RAMReadSource>(data, sz, std::move(identity));
}

} // namespace luxir
