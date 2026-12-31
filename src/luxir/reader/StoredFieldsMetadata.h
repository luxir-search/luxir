// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <vector>

#include "FieldParts.h"
#include "ReaderErrors.h"
#include "StoredChunkCodec.h"
#include "luxir/store/ResourceReadScope.h"

namespace luxir {

class PostingsReader;
// An opened stored resource with independent owners for names and dictionary bytes.
class StoredFieldsMetadata {
  friend class PostingsReader;
  std::shared_ptr<InputFile> file; // Names and dictionary occupy the same stored stream.
  ResourceReadScope namesReads;
  std::vector<PackedTerm> names;  // Borrowed names in stored field ID order.
  // Per field id: whether a doc missing its values may hold them in its source.
  std::vector<bool> backed;
  field_parts::Slice dictionaryPart;
  struct StoredDictionaryResource;
  mutable std::atomic<const StoredDictionaryResource*> dictionaryResource = nullptr; // Built by either raw or decoder access.

  const StoredDictionaryResource* openDictionary(bool residentOnly) const;

public:
  // Empty for an id that no doc of this segment uses.
  std::span<const PackedTerm> fieldNames() const noexcept { return names; }
  bool sourceBacked(size_t fid) const noexcept { return fid < backed.size() && backed[fid]; }
  int32_t fieldId(std::string_view name) const {
    if (name.empty()) return -1;
    for (size_t i = 0; i < names.size(); ++i) {
      if (names[i] == name) return (int32_t)i;
    }
    return -1;
  }

  StoredFieldsMetadata(std::shared_ptr<InputFile> file, const field_parts::Stored& stored, SegmentReadContext context);
  ~StoredFieldsMetadata();
  // Both views remain valid until this metadata owner is destroyed; raw access does not build a decoder.
  std::string_view dictionary() const;
  const StoredDecompressionDictionary* decompressionDictionary(bool residentOnly = false) const;
  size_t allocatedBytes() const {
    return sizeof(*this) + names.capacity() * sizeof(names[0]) + backed.capacity() / 8;
  }
};

} // namespace luxir
