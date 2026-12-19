// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <format>
#include <optional>
#include <string_view>

#include "luxir/codec/VectorCodec.h"
#include "luxir/reader/FieldRecordCodec.h"
#include "luxir/reader/VectorReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/ApiError.h"

namespace luxir {

// The persisted type and layout of one contributing field. NONE represents
// a field with no contribution to the merge.
struct MergeFieldSignature {
  FieldType::Type type = FieldType::NONE;
  uint32_t typeParameters = 0;
  bool stringBytes = false;
  std::optional<VectorEncoding> vectorEncoding{};
  int32_t vectorDims = 0;

  static MergeFieldSignature classify(const FieldRecordHeader& header, PostingsReader& reader, int32_t ordinal) {
    MergeFieldSignature field{header.type, header.typeParameters};
    auto storage = FieldType::storage(header.type);
    if (storage == FieldType::Storage::TERMS) {
      field.stringBytes = hasBytesColumn(header);
    } else if (storage == FieldType::Storage::VECTOR && hasBytesColumn(header)) {
      const auto& record = *reader.fieldInfo(ordinal);
      field.vectorEncoding = VectorReader::encodingOf(record);
      field.vectorDims = VectorReader::dimensionsOf(record, record.bytesStride());
    }
    return field;
  }

  static MergeFieldSignature fromSchema(FieldType* type) {
    if (!type) return {};
    MergeFieldSignature field{type->type(), type->segmentTypeParameters()};
    if (auto* vector = dynamic_cast<const VectorFieldType*>(type)) {
      field.vectorEncoding = vector->encoding();
      field.vectorDims = vector->storedDims();
    } else if (FieldType::storage(field.type) == FieldType::Storage::TERMS) {
      auto flags = type->segmentFlags();
      field.stringBytes = (flags & FieldType::COLUMN_STORED) &&
          field_parts::columnKind(field.type, flags) == field_parts::ColumnKind::BYTES;
    }
    return field;
  }

  static bool hasBytesColumn(const auto& field) {
    return field.columnKind() == field_parts::ColumnKind::BYTES;
  }

  bool empty() const { return type == FieldType::NONE; }

  bool compatibleWith(const MergeFieldSignature& other) const {
    return empty() || other.empty() ||
        (compatiblePersistedType(*this, other) && stringBytes == other.stringBytes &&
         (!vectorEncoding || !other.vectorEncoding ||
          (vcodec::convertible(*vectorEncoding, *other.vectorEncoding) &&
           (!vectorDims || !other.vectorDims || vectorDims == other.vectorDims))));
  }

  void add(const MergeFieldSignature& other) {
    if (empty()) *this = other;
    else if (!vectorEncoding) {
      vectorEncoding = other.vectorEncoding;
      vectorDims = other.vectorDims;
    }
  }
};

inline constexpr char MIXED_STRING_STORAGE[] = "mixed_string_storage";

inline ApiError mixedStringStorage(std::string_view field) {
  return ApiError(ErrorKind::FAILED_PRECONDITION, MIXED_STRING_STORAGE, std::format(
      "Cannot merge segments that index the string field '{}' with segments that hold it column-only", field));
}

inline constexpr char MIXED_VECTOR_DIMENSIONS[] = "mixed_vector_dimensions";

inline ApiError mixedVectorDimensions(std::string_view field) {
  return ApiError(ErrorKind::FAILED_PRECONDITION, MIXED_VECTOR_DIMENSIONS, std::format(
      "Cannot merge segments with different stored dimensions for vector field '{}'", field));
}

}  // namespace luxir
