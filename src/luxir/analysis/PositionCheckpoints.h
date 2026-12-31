// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <memory_resource>
#include <optional>

#include "luxir/analysis/Analyzer.h"
#include "luxir/codec/PackedList.h"

namespace luxir {

// Maps field positions to values and byte offsets, so that analysis of a long
// stored text can start near a position. One stored entry per document and
// physical TEXT field, next to the text in its logical field's resource:
//
//   u8            shift of the grid interval
//   var           number of values
//   var           positions between two values, if there is more than one
//   list          length of each value in positions, trailing holes included
//   -- the rest only if some value is longer than the interval --
//   var slope     bytes per grid step, 8 fractional bits
//   var least     zigzag, smallest residual
//   list          residuals: offset - (slope * grid >> 8) - least
//
// Each list is a PackedList. A value of length n has (n - 1) >> shift anchors,
// all values back to back. Anchor j is the byte offset in the value of the first
// token at or after local position j << shift, or the end of the value.
class PositionCheckpoints {
public:
  // One grid interval of a value. The byte range holds exactly the tokens at
  // positions [start, end), so a term's tokens in it pair up, in order, with
  // the term's postings in it.
  struct Bucket {
    uint32_t value;
    int32_t start, end;  // Half-open field positions.
    uint32_t startOffset, endOffset;  // Half-open byte range in value.
    bool operator==(const Bucket&) const = default;
  };

private:
  struct Value {
    uint32_t start, length;  // Field positions [start, start + length).
    uint32_t base;           // Anchors of the values before this one.
  };
  std::span<const std::string_view> values;
  std::pmr::vector<Value> index;
  PackedList offsets;
  uint8_t shift = SHIFT;  // Log2 of the grid interval stored in the entry.
  uint64_t slope = 0;  // Bytes per grid step, 8 fractional bits.
  int64_t least = 0;   // Smallest residual.

  explicit PositionCheckpoints(std::pmr::memory_resource& mr) : index(&mr) {}
  uint32_t offset(const Value& v, uint32_t grid) const;

public:
  static constexpr uint8_t SHIFT = 7;
  static constexpr uint32_t INTERVAL = 1u << SHIFT;

  // The stored entry is named after its physical field. No field name starts with '_'.
  static constexpr std::string_view PREFIX = "_checkpoints_";
  static std::string storedName(std::string_view field) { return std::string(PREFIX).append(field); }
  static bool isEntry(std::string_view name) { return name.starts_with(PREFIX); }
  static std::string_view fieldOf(std::string_view entry) { return entry.substr(PREFIX.size()); }

  // The raw encoder takes lengths per value and anchors at each interior grid
  // point. The recorder applies the size and eligibility gates.
  static void encode(std::span<const uint32_t> lengths, std::span<const uint32_t> anchors,
                     std::string& out, uint8_t shift = SHIFT, uint32_t gap = TextPosition::GAP);

  // Empty if the entry was written for a different number of values, as when
  // the field changed between single and multi. The result borrows both arguments.
  static std::optional<PositionCheckpoints> open(std::string_view entry, std::span<const std::string_view> values,
      std::pmr::memory_resource& mr = *std::pmr::get_default_resource());
  std::pair<int32_t, int32_t> valueSpan(uint32_t value) const {
    const auto& entry = index[value];
    return {(int32_t)entry.start, (int32_t)(entry.start + entry.length)};
  }
  std::optional<uint32_t> valueAt(int32_t position) const;
  std::optional<Bucket> bucketAt(int32_t position) const;
};

// Collects one document's entry while its values are analyzed.
class CheckpointRecorder {
  std::vector<uint32_t> lengths;
  std::vector<uint32_t> anchors;
  size_t cap = 0;  // Anchors allowed for this document's text size.

  bool append(size_t end, uint32_t offset);

public:
  // False if the values are too small for an entry.
  bool start(std::span<const std::string_view> values);
  size_t anchorCount() const { return anchors.size(); }
  // Both return false when the document must go without an entry. `base` is
  // anchorCount() at the start of the value.
  bool token(size_t base, uint32_t local, uint32_t offset) {
    auto end = base + (local >> PositionCheckpoints::SHIFT);
    return end <= anchors.size() || append(end, offset);
  }
  bool endValue(size_t base, int64_t length, uint32_t bytes);
  void encode(std::string& out) const { PositionCheckpoints::encode(lengths, anchors, out); }
  size_t ramBytes() const {
    return lengths.capacity() * sizeof(uint32_t) + anchors.capacity() * sizeof(uint32_t);
  }
};

// The tokens of a field's stored values. The chain and values must outlive the
// stream.
class FieldTokenStream {
  TokenChain& chain;
  std::span<const std::string_view> values;
  TextPosition walk;
  uint32_t end = 0;     // Stop before this value.
  uint32_t origin = 0;  // Byte offset of the analyzed text in its stored value.
  bool pin = false;     // The next token sits at the bucket's first position.
  bool open = false;    // The chain holds text of values[value].

  void analyze(std::string_view text);

public:
  uint32_t value = 0;
  // Field position, including the gaps between values. Exact after start().
  // After seek() it is too low by the number of positions without a token, such
  // as removed stop words, at the start of the bucket.
  int32_t position = -1;
  int startOffset = 0, endOffset = 0;  // Byte offsets in values[value].

  FieldTokenStream(TokenChain& chain, std::span<const std::string_view> values) : chain(chain), values(values) {}

  void start();  // All values.
  // Only the tokens of one bucket. Requires chain.tokenLocal, and the analyzer
  // that produced the entry.
  void seek(const PositionCheckpoints::Bucket& bucket);
  bool next();

  // The current token's attributes refer to the analyzed text.
  const Token& token() { return chain.getToken(); }
};

} // namespace luxir
