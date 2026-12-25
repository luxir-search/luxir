// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "StorageMemory.h"
#include "CacheCore.h"

namespace luxir {
class ReadSource;
struct ReadIdentity;
namespace cache { struct PinFile; }

class InputFile {
  const char* imageBase = nullptr;
  uint64_t imageBytes = 0;
  bool directImage = false;
  std::shared_ptr<cache::CacheCore> imageCore;
  std::shared_ptr<cache::FileState> imageState;
  cache::PinFile* pinImage = nullptr; // Borrowed hot fields, retained by imageState; null for other engines.
  friend class ReadPart;
  friend class ReadScope;
  friend class ReadScopeAccess;
  friend struct ScopedReadPin;
  friend class ReadRound;
  friend class ReadAdvice;
  friend class SegmentCore;

  ReadView directView(uint64_t offset, uint64_t length) const {
    if (offset > imageBytes || length > imageBytes - offset) {
      throw std::out_of_range("InputFile range exceeds file size");
    }
    return {imageBase + offset, (size_t)length};
  }
  uint64_t imageSize() const {
    if (!directImage && !imageCore) throw std::logic_error("InputFile has no image");
    return imageBytes;
  }
protected:
  InputFile() = default;
  InputFile(const char* base, uint64_t bytes);
  void setDirectImage(const char* base, uint64_t bytes);
  void copyImage(const InputFile& file);
  // Logical checks run before cached access, including hits; direct images need none.
  virtual void checkRead(ReadExtent extent, PartKind kind) const {}
  // Kernel advice only; cache-backed advice is submitted through ReadRound.
  virtual void adviseDirect(ReadExtent extent) {}

public:
  InputFile(std::shared_ptr<cache::CacheCore> core, std::shared_ptr<ReadSource> source,
            std::shared_ptr<AllocationAccount> account);
  InputFile(const InputFile&) = delete;
  InputFile& operator=(const InputFile&) = delete;
  virtual ~InputFile() = default;

  virtual size_t size() { return (size_t)imageBytes; }
  // See CacheCore::readThroughBytes. Zero for a direct image.
  uint64_t readThroughBytes() const noexcept { return imageCore ? imageCore->readThroughBytes(*imageState) : 0; }
  // See CacheCore::finishedReading. Nothing for a direct image.
  void finishedReading(ReadExtent extent) const noexcept { if (imageCore) imageCore->finishedReading(*imageState, extent); }
};

class ReadPart {
  friend class ReadScopeAccess;
  InputFile* input;
  ReadExtent bounds;
  PartKind partKind;
public:
  ReadPart(InputFile& file, uint64_t offset, uint64_t length, PartKind kind)
      : input(&file), bounds(file.imageSize(), offset, length), partKind(kind) {}
  static ReadPart wholeFile(InputFile& file, PartKind kind);
  bool directlyMapped() const { return input->directImage; }
  ReadRange whole() const { return ReadRange(*input, bounds, partKind); }
  ReadRange subrange(uint64_t relativeOffset, uint64_t length) const {
    return ReadRange(*input, bounds.subrange(relativeOffset, length), partKind);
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
