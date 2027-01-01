// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "luxir/util/StrRef.h"
#include "luxir/util/encoding.h"

namespace luxir {

enum class QueryKind : uint8_t;

enum class FilterKeyScope : uint8_t {
  SEGMENT_STABLE = 0,
  CORE_STABLE = 1,
  READER_STABLE = 2,
  // Keeps request-local identity and ownership without shared-cache traffic.
  REQUEST_STABLE = 3,
  UNCACHEABLE = 4
};

inline bool usesSharedFilterCache(FilterKeyScope scope) {
  return scope <= FilterKeyScope::READER_STABLE;
}

inline FilterKeyScope strongestFilterKeyScope(FilterKeyScope a,
                                               FilterKeyScope b) {
  return (uint8_t)a >= (uint8_t)b ? a : b;
}

// In-memory keys cannot outlive their process-local encoder, so tags only need
// to be distinct within a build. Renumbering them is therefore harmless.
enum class FilterKeyTag : uint8_t {
  BOOLEAN_MANDATORY = 40,
  BOOLEAN_OPTIONAL = 41,
  BOOLEAN_PROHIBITED = 42,
  BOOLEAN_FILTER = 43,
  CHOSEN_WORD = 44,  // no query, see FilterCache::Fact
  NEAREST_SCANS = 45,
};

// Correctness envelope: output path, schemaGen and timeZone, plus coreGen for CORE_STABLE scope.
struct FilterKeyContext {
  uint64_t schemaGen = 0;
  uint64_t coreGen = 0;
  std::string_view timeZone;
  std::string_view path = {};
  // The operator limits how many dictionary terms a request may examine, so what
  // a query finds may depend on the ones beside it.
  bool limitedScans = false;
};

class FilterKey {
  std::vector<std::byte> bytes_;
  uint64_t hash_ = 0;

  static uint64_t hashBytes(std::span<const std::byte> bytes) {
    return Hash::hash(bytes.data(), bytes.size());
  }

public:
  FilterKey() = default;

  explicit FilterKey(std::vector<std::byte> bytes)
    : bytes_(std::move(bytes)), hash_(hashBytes(bytes_)) {}

  explicit FilterKey(std::string_view bytes)
    : bytes_(std::as_bytes(std::span(bytes)).begin(),
             std::as_bytes(std::span(bytes)).end()),
      hash_(hashBytes(bytes_)) {}

  static FilterKey withHashForTest(std::string_view bytes, uint64_t hash) {
    FilterKey key(bytes);
    key.hash_ = hash;
    return key;
  }

  const std::vector<std::byte>& bytes() const { return bytes_; }
  uint64_t hash() const { return hash_; }

  friend bool operator==(const FilterKey& a, const FilterKey& b) {
    return a.bytes_ == b.bytes_;
  }
};

struct FilterKeyHash {
  size_t operator()(const FilterKey& key) const {
    return (size_t)key.hash();
  }
};

class FilterKeyBuilder {
  std::vector<std::byte> bytes;

  template <typename T>
  void appendFixed(T value) {
    static_assert(std::is_trivially_copyable_v<T>);
    size_t offset = bytes.size();
    bytes.resize(offset + sizeof(value));
    memcpy(bytes.data() + offset, &value, sizeof(value));
  }

  void appendBytes(std::span<const std::byte> value) {
    bytes.insert(bytes.end(), value.begin(), value.end());
  }

public:
  bool isEmpty() const { return bytes.empty(); }

  void appendKind(QueryKind kind) {
    bytes.push_back((std::byte)kind);
  }

  void appendTag(FilterKeyTag tag) {
    bytes.push_back((std::byte)tag);
  }

  void appendByte(uint8_t value) {
    bytes.push_back((std::byte)value);
  }

  void appendBool(bool value) {
    bytes.push_back(value ? std::byte{1} : std::byte{0});
  }

  void appendInt32(int32_t value) {
    appendInt64(value);
  }

  void appendUInt32(uint32_t value) {
    size_t offset = bytes.size();
    bytes.resize(offset + MAX_VINT_SIZE);
    char* start = (char*)bytes.data() + offset;
    char* end = writeVInt(start, value);
    bytes.resize(offset + (size_t)(end - start));
  }

  void appendInt64(int64_t value) {
    size_t offset = bytes.size();
    bytes.resize(offset + MAX_VLONG_SIZE);
    char* start = (char*)bytes.data() + offset;
    char* end = writeZLong(start, value);
    bytes.resize(offset + (size_t)(end - start));
  }

  void appendUInt64(uint64_t value) {
    size_t offset = bytes.size();
    bytes.resize(offset + MAX_VLONG_SIZE);
    char* start = (char*)bytes.data() + offset;
    char* end = writeVLong(start, value);
    bytes.resize(offset + (size_t)(end - start));
  }

  void appendFloat(float value) {
    appendFixed(value);
  }

  void appendDouble(double value) {
    appendFixed(value);
  }

  void appendSize(size_t value) {
    appendUInt64((uint64_t)value);
  }

  void appendString(std::string_view value) {
    appendSize(value.size());
    appendBytes(std::as_bytes(std::span(value)));
  }

  void appendTerm(std::string_view value) {
    assert(value.size() <= PackedTerm::MAX_LEN);
    bytes.push_back((std::byte)value.size());
    appendBytes(std::as_bytes(std::span(value)));
  }

  void appendOptionalTerm(const std::optional<std::string_view>& value) {
    appendBool(value.has_value());
    if (value) appendTerm(*value);
  }

  FilterKey finishStructural(FilterKeyScope scope,
                             const FilterKeyContext& ctx) && {
    FilterKeyBuilder envelope;
    envelope.appendUInt64(ctx.schemaGen);
    // Root keys retain their compact envelope. The scoped envelope has a
    // distinct tag, followed by the output path; no root payload can alias it.
    envelope.bytes.push_back((std::byte)((uint8_t)scope + (ctx.path.empty() ? 0 : 128)));
    if (scope == FilterKeyScope::CORE_STABLE) {
      envelope.appendUInt64(ctx.coreGen);
    }
    // Coerced leaf values are authoritative, but retaining the timezone
    // identity makes cross-timezone reuse impossible even when two coercions
    // happen to produce the same value.
    envelope.appendString(ctx.timeZone);
    if (!ctx.path.empty()) envelope.appendString(ctx.path);
    envelope.appendBytes(bytes);
    return FilterKey(std::move(envelope.bytes));
  }

  std::optional<FilterKey> finish(FilterKeyScope scope,
                                  const FilterKeyContext& ctx) && {
    if (scope == FilterKeyScope::UNCACHEABLE) return std::nullopt;
    return std::move(*this).finishStructural(scope, ctx);
  }
};

} // namespace luxir
