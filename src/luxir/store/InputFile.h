// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "HeldRange.h"
#include "StorageMemory.h"
#include "CacheCore.h"

namespace luxir {
class ReadSource;
struct ReadIdentity;

class InputFile {
  const char* imageBase = nullptr;
  uint64_t imageBytes = 0;
  bool directImage = false;
  std::shared_ptr<cache::CacheCore> imageCore;
  std::shared_ptr<cache::FileState> imageState;
  friend class ReadPart;
  friend class ReadScope;
  friend class ReadRound;
  friend class ReadAdvice;
  friend class SegmentCore;

  ReadView directView(uint64_t offset, uint64_t length) const {
    checkRange({offset, length}, imageBytes);
    return {imageBase + offset, (size_t)length};
  }
  uint64_t imageSize() const;
  HeldRange acquireLegacy(ByteRange range);
protected:
  InputFile() = default;
  InputFile(const char* base, uint64_t bytes);
  void setDirectImage(const char* base, uint64_t bytes);
  void copyImage(const InputFile& file);
  // Logical checks run before cached access, including hits; direct images need none.
  virtual void checkRead(ReadExtent extent, PartKind kind) const {}
  // Kernel advice only; cache-backed advice is submitted through ReadRound.
  virtual void adviseDirect(ReadExtent extent) {}
  static void checkDelegate(const InputFile& file, ReadExtent extent, PartKind kind) { file.checkRead(extent, kind); }
  static void checkRange(ByteRange range, uint64_t size) {
    if (range.offset > size || range.length > size - range.offset) {
      throw std::out_of_range("InputFile range exceeds file size");
    }
  }

public:
  InputFile(std::shared_ptr<cache::CacheCore> core, std::shared_ptr<ReadSource> source,
            std::shared_ptr<AllocationAccount> account);
  virtual ~InputFile() = default;

  virtual size_t size() { return (size_t)imageBytes; }

  virtual HeldRange acquire(ByteRange range) {
    if (directImage) {
      if (!range.length) { checkRange(range, imageBytes); return {}; }
      auto view = directView(range.offset, range.length);
      return {view.data(), view.size()};
    }
    return acquireLegacy(range);
  }

  // Acquires a batch of ranges together, so a backend can merge them and
  // issue them at once. Reports every outcome through `done`, called exactly
  // once, possibly before returning, from any thread: one hold per range in
  // the order requested and a null error, or no holds and the error. Never
  // throws; `done` must not throw either. The holds follow the contract of
  // single acquires. `ranges` is valid only during the call. Cached images
  // aggregate a round's independent slots into the legacy all-or-error result.
  virtual void acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept;

  // Blocks until the batch completes; returns its holds in the order
  // requested or throws its error.
  std::vector<HeldRange> acquireAll(std::span<const ByteRange> ranges);
  // True when all acquisitions return null-owner views valid for the file's lifetime.
  virtual bool holdsFree() const { return directImage; }

  // Advisory asynchronous readahead; memory-backed inputs need no work.
  virtual void prefetch(size_t offset, size_t length) {
    if (offset < imageBytes && length) adviseDirect(ReadExtent(imageBytes, offset, std::min((uint64_t)length, imageBytes - offset)));
  }
};

class RAMInputFile : public InputFile {
  std::shared_ptr<const char[]> data;
  size_t sz;
public:
  // Even tiny arrays must be large enough for the file's alignment contract.
  static std::unique_ptr<char[]> allocate(size_t size);
  RAMInputFile(std::unique_ptr<char[]> fileData, size_t size, StorageCharge charge = {});
  size_t size() override;
  std::shared_ptr<ReadSource> source(ReadIdentity identity) const;
};

} // namespace luxir
