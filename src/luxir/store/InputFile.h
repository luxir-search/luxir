// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "HeldRange.h"
#include "StorageMemory.h"

namespace luxir {
class ReadSource;
struct ReadIdentity;

class InputFile {
protected:
  static void checkRange(ByteRange range, uint64_t size) {
    if (range.offset > size || range.length > size - range.offset) {
      throw std::out_of_range("InputFile range exceeds file size");
    }
  }

public:
  virtual ~InputFile() = default;

  virtual size_t size() = 0;

  virtual HeldRange acquire(ByteRange range) = 0;

  // Acquires a batch of ranges together, so a backend can merge them and
  // issue them at once. Reports every outcome through `done`, called exactly
  // once, possibly before returning, from any thread: one hold per range in
  // the order requested and a null error, or no holds and the error. Never
  // throws; `done` must not throw either. The holds follow the contract of
  // single acquires. `ranges` is valid only during the call. The default
  // acquires each range in turn and completes inline.
  virtual void acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept;

  // Blocks until the batch completes; returns its holds in the order
  // requested or throws its error.
  std::vector<HeldRange> acquireAll(std::span<const ByteRange> ranges);
  // True when all acquisitions return null-owner views valid for the file's lifetime.
  virtual bool holdsFree() const { return false; }

  // Advisory asynchronous readahead; memory-backed inputs need no work.
  virtual void prefetch(size_t offset, size_t length) {}
};

class RAMInputFile : public InputFile {
  std::shared_ptr<const char[]> data;
  size_t sz;
public:
  RAMInputFile(std::unique_ptr<char[]> fileData, size_t size, StorageCharge charge = {});
  size_t size() override;
  HeldRange acquire(ByteRange range) override;
  bool holdsFree() const override { return true; }
  std::shared_ptr<ReadSource> source(ReadIdentity identity) const;
};

} // namespace luxir
