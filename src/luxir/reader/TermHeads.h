// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "SimilarPattern.h"
#include "TermHeadsKernel.h"

namespace luxir {

// How a dictionary's terms begin, laid out for finding the ones similar to a
// word. Edits near the start of a word lead all over the dictionary, so a walk
// has to look at every short beginning in turn. Here a vector register of them
// is compared at once, and only the terms behind the survivors are read.
//
// A head is a run of consecutive terms with the same first six code points,
// and a top is a run of heads with the same first three. A scan compares the
// tops, then the heads of the tops that are still in reach. Each code point is
// one byte (codeOf); equal bytes of unequal code points only cost a look at
// the terms.
//
// Layout, in bytes from the start, little endian and unaligned:
//   codes        u8[3 * heads]  Fourth to sixth code of each head. The heads of
//                a top lie together in chunks of 64 (its last chunk may be
//                shorter): the chunk's fourth codes, its fifth, its sixth.
//   slack        u8[64]         Zero, so that a scan can load whole registers.
//   run starts   u64[terms / 64 + 1]  One bit per term, set at the first term
//                of each head, and one set bit after the last term.
//   samples      u32[heads / 64 + 1]  First term of every 64th head, where
//                head `heads` starts after the last term.
//   top codes    u8[3 * tops]   All first codes, all second, all third.
//   top starts   u32[tops + 1]  First head of each top, then the head count.
//   footer       u8 version, u8 zero[3], u32 terms, u32 heads, u32 tops
class TermHeads {
public:
  static constexpr uint8_t VERSION = 1;
  static constexpr size_t FOOTER_BYTES = 16;
  static constexpr uint64_t NONE = ~0ull;  // Not the codes of any term.

  // One byte per code point: ASCII as it is, with zero moved out of the way of
  // heads::PADDING, and all others spread over the remaining codes.
  static constexpr uint8_t codeOf(uint32_t unit) {
    if (unit < 0x80) return unit == 0 ? 0x80 : (uint8_t)unit;
    return (uint8_t)(0x81 + unit % 127);
  }

  // Whether a table helps to find the terms similar to a pattern. Without edits
  // none is needed. Behind an exact lead longer than a top, a head shows too
  // little of the rest to do better than a walk. And a lead that ends inside a
  // code point does not show in the codes, as a term may complete it.
  static bool helps(const SimilarPattern& pattern) {
    auto lead = pattern.leadUnits();
    return pattern.maxEdits() > 0 && lead.size() <= heads::TOP_UNITS
        && (lead.empty() || !(lead.back() & fuzzy_units::INVALID_UNIT));
  }

  class Builder;

  // Takes a dictionary's terms in order and tells how large their table is.
  class Counter {
    friend class Builder;
    uint64_t last = NONE;  // Codes of the last term.
    uint32_t terms = 0;
    uint32_t heads = 0;
    uint32_t tops = 0;

  public:
    void add(std::string_view term);
    size_t tableBytes() const;
  };

  // Takes the terms that were counted, in the same order, and writes each part
  // of the table to its place. So a build never holds more than the table.
  class Builder {
    static constexpr size_t PENDING = 1024;

    const Counter counted;
    std::vector<char> table;
    char* codes;      // Where the next chunk goes.
    char* starts;     // The others are where their part begins.
    char* samples;
    char* topCodes;
    char* topStarts;
    uint8_t chunk[heads::UNITS - heads::TOP_UNITS][heads::CHUNK];
    size_t chunkHeads = 0;
    uint64_t lastTop = NONE;
    uint32_t headCount = 0;
    uint32_t topCount = 0;

    // Codes and first terms of the pending heads. A head's codes are in one
    // number, the first in the low byte. Each term is written behind the last
    // head and stays if it starts one, hence the extra place: no branch
    // depends on which terms do, which is hard to predict.
    uint64_t pendingCodes[PENDING + 1];
    uint32_t pendingTerms[PENDING + 1];
    size_t pending = 0;
    uint64_t last = NONE;  // Codes of the last term.
    uint32_t terms = 0;

    void flushPending();
    void startHead(uint64_t codes, uint32_t term);
    void flushChunk();
    void startAt(uint32_t term);

  public:
    explicit Builder(const Counter& counted);
    void add(std::string_view term);
    std::vector<char> finish();
  };

  // First terms of heads. Cheap for heads in increasing order.
  class Ordinals {
    const TermHeads& table;
    uint32_t head = 0;
    uint32_t ordinal = 0;

  public:
    explicit Ordinals(const TermHeads& table) : table(table) {}
    // First term of a head, or the term count for the head count.
    int64_t firstTerm(uint32_t target);
  };

private:
  const char* starts;
  const char* samples;
  heads::Table table;
  uint32_t terms;
  uint32_t headCount;
  heads::ScanFn scan;

  template <class T>
  static T read(const char* from, size_t index) {
    T value;
    std::memcpy(&value, from + index * sizeof(T), sizeof(T));
    return value;
  }

  TermHeads() = default;

  uint32_t topOf(int64_t term) const;

public:
  // The table in `bytes`, which must outlive it, or none when they are not one.
  static std::optional<TermHeads> parse(std::span<const char> bytes,
                                        const heads::Kernel& kernel = heads::supported().back());

  uint32_t numTerms() const { return terms; }
  uint32_t numHeads() const { return headCount; }
  uint32_t numTops() const { return table.tops; }

  // This table for searches of only the terms [lo, hi): find() skips the tops
  // that hold none of them. It may still find heads of other terms.
  TermHeads within(int64_t lo, int64_t hi) const;

  // Adds the heads that can hold a term within the pattern's distance, in
  // order, and returns how many tops and heads it compared. Only for patterns
  // that a table helps with.
  uint64_t find(const SimilarPattern& pattern, heads::Ranges& found) const;
};

} // namespace luxir
