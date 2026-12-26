// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <span>
#include <vector>

// The scan of a TermHeads table: which heads can begin a term similar to a
// pattern. TermHeads.h describes the table.
namespace luxir::heads {

inline constexpr int UNITS = 6;      // Code points of a head.
inline constexpr int TOP_UNITS = 3;  // Code points of a top.
inline constexpr int MAX_EDITS = 2;
// Heads whose codes lie together. A scan may read this far past the codes.
inline constexpr size_t CHUNK = 64;

// No unit has this code. It fills the columns after a term's end.
inline constexpr uint8_t PADDING = 0;

struct Table {
  const uint8_t* codes;     // Codes after the top's, by top and chunk.
  const uint8_t* topCodes;  // TOP_UNITS columns.
  const char* topStarts;    // First head of each top and the head count, u32.
  uint32_t tops;
  uint32_t firstTop;        // The tops to scan, up to endTop.
  uint32_t endTop;
};

// The part of a pattern that heads can show. Longer patterns are cut.
struct Pattern {
  static constexpr int MAX_UNITS = UNITS + MAX_EDITS + 1;
  std::array<uint8_t, TOP_UNITS> lead{};  // Codes that a head must begin with.
  int leadUnits = 0;
  std::array<uint8_t, MAX_UNITS> codes{};  // The others follow, with edits.
  int units = 0;
  int edits = 0;  // 1 or 2.
  bool prefix = false;
  bool swaps = false;
  // Equal codes mean equal units for every unit of the pattern.
  bool exact = false;
};

// Consecutive heads whose terms are all at one distance, or must be read.
struct Range {
  static constexpr int32_t UNKNOWN = -1;
  uint32_t lo;
  uint32_t hi;
  int32_t edits;

  bool operator==(const Range&) const = default;
};

// Ranges in head order. Its functions are out of line because a kernel must
// not instantiate shared code for its own target.
class Ranges {
  std::vector<Range> ranges;

public:
  Ranges();
  ~Ranges();
  void add(uint32_t lo, uint32_t hi, int32_t edits);
  // Adds ranges that overlap none of these.
  void merge(const Ranges& other);
  std::span<const Range> all() const { return ranges; }
};

// Adds the matching heads: whole tops to `tops`, the others to `heads`. Returns
// how many tops and heads it compared, not counting tops with another lead.
using ScanFn = uint64_t (*)(const Table& table, const Pattern& pattern, Ranges& tops, Ranges& heads);

struct Kernel {
  const char* name;
  ScanFn scan;
};

// Kernels this CPU can run, the portable one first and the fastest last. All
// return the same ranges.
std::span<const Kernel> supported();

} // namespace luxir::heads
