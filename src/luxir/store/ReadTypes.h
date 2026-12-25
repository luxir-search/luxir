// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <stdexcept>

namespace luxir {

class InputFile;

// Nonempty views protect readable slack up to EOF and preserve file-offset alignment.
inline constexpr size_t kReadViewSlack = 16;
inline constexpr size_t kReadViewAlign = 16;

enum class PartKind : uint8_t {
  HEADER, CATALOG, CONTROL, TERM_BLOCKS, TERM_OFFSETS, TERM_TRIE, DOCS, POSITIONS, NORMS,
  DOCS_BITMAP, COLUMN, COLUMN_INDEX, POINTS, POINTS_INDEX, STORED, STORED_INDEX, VECTORS,
  VECTOR_LISTS, ID_FILTER, VERSIONS, LIVE_DOCS, TERM_GUIDE,
  OVERLAY  // a plugin segment overlay's bytes
};

// Metadata is what locates data: headers, the catalog, term routing, column and
// block indexes, filters and version runs. Everything else is data.
constexpr bool isMetadata(PartKind kind) noexcept {
  switch (kind) {
    case PartKind::HEADER: case PartKind::CATALOG: case PartKind::CONTROL: case PartKind::TERM_OFFSETS:
    case PartKind::TERM_TRIE: case PartKind::TERM_GUIDE: case PartKind::COLUMN_INDEX: case PartKind::POINTS_INDEX:
    case PartKind::STORED_INDEX: case PartKind::ID_FILTER: case PartKind::VERSIONS:
      return true;
    default:
      return false;
  }
}

using ReadView = std::span<const char>;

// Checked numeric extent shared with the standalone cache, independent of InputFile.
class ReadExtent {
  uint64_t fileBytes;
  uint64_t start;
  uint64_t bytes;
public:
  ReadExtent(uint64_t fileSize, uint64_t offset, uint64_t length)
      : fileBytes(fileSize), start(offset), bytes(length) {
    if (offset > fileSize || length > fileSize - offset || length > std::numeric_limits<size_t>::max()) {
      throw std::out_of_range("read extent exceeds file or addressable length");
    }
    if (protectedLength() > std::numeric_limits<size_t>::max()) {
      throw std::out_of_range("read extent slack exceeds addressable length");
    }
  }
  uint64_t checkedSubrangeOffset(uint64_t relativeOffset, uint64_t length) const {
    if (relativeOffset > bytes || length > bytes - relativeOffset) {
      throw std::out_of_range("read range exceeds parent part");
    }
    return start + relativeOffset;
  }
  ReadExtent subrange(uint64_t relativeOffset, uint64_t length) const {
    // Its logical end and its slack stay within the already validated parent.
    auto child = *this;
    child.start = checkedSubrangeOffset(relativeOffset, length);
    child.bytes = length;
    return child;
  }
  uint64_t fileSize() const noexcept { return fileBytes; }
  uint64_t offset() const noexcept { return start; }
  uint64_t length() const noexcept { return bytes; }
  uint64_t end() const noexcept { return start + bytes; }
  // Empty asks protect nothing; nonempty asks include slack only within the file.
  uint64_t protectedLength() const noexcept {
    return bytes ? bytes + std::min((uint64_t)kReadViewSlack, fileBytes - end()) : 0;
  }
};

class ReadPart;

struct ReadRange {
private:
  InputFile* input;
  ReadExtent bounds;
  PartKind partKind;
  bool readOnce = false;
  friend class ReadPart;
  ReadRange(InputFile& file, ReadExtent extent, PartKind kind) : input(&file), bounds(extent), partKind(kind) {}
public:
  InputFile& file() const noexcept { return *input; }
  const ReadExtent& extent() const noexcept { return bounds; }
  PartKind kind() const noexcept { return partKind; }
  // The same range as part of one pass over data larger than a cache should keep: see CacheRead::onePass.
  ReadRange asOnePass() const noexcept { auto range = *this; range.readOnce = true; return range; }
  bool onePass() const noexcept { return readOnce; }
};

} // namespace luxir
