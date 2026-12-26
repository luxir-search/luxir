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
// The parts are in the order a writer can complete them: codes go out while
// terms arrive, and the rest is small.
class TermHeads {
public:
  static constexpr uint8_t VERSION = 1;
  static constexpr size_t FOOTER_BYTES = 16;

  // One byte per code point: ASCII as it is, with zero moved out of the way of
  // heads::PADDING, and all others spread over the remaining codes.
  static constexpr uint8_t codeOf(uint32_t unit) {
    if (unit < 0x80) return unit == 0 ? 0x80 : (uint8_t)unit;
    return (uint8_t)(0x81 + unit % 127);
  }

  // Takes a dictionary's terms in order. Holds the table built so far and the
  // heads that are not in it yet.
  class Builder {
    static constexpr size_t PENDING = 1024;
    static constexpr uint64_t NONE = ~0ull;  // Not the codes of any term.

    std::vector<char> codes;
    std::vector<uint64_t> starts;
    std::vector<uint32_t> samples;
    std::vector<uint8_t> topCodes[heads::TOP_UNITS];
    std::vector<uint32_t> topStarts;
    uint8_t chunk[heads::UNITS - heads::TOP_UNITS][heads::CHUNK];
    size_t chunkHeads = 0;
    uint64_t lastTop = NONE;
    uint32_t headCount = 0;

    // Codes and first terms of the pending heads. A head's codes are in one
    // number, the first in the low byte. Each term is written behind the last
    // head and stays if it starts one, hence the extra place: no branch
    // depends on which terms do, which is hard to predict.
    uint64_t pendingCodes[PENDING + 1];
    uint32_t pendingTerms[PENDING + 1];
    size_t pending = 0;
    uint64_t last = NONE;  // Codes of the last term.
    uint32_t terms = 0;

    void addCodes(uint64_t codes);
    void flushPending();
    void startHead(uint64_t codes, uint32_t term);
    void flushChunk();

  public:
    void add(std::string_view term);
    // Goes on with the terms of `next`, which all sort after these. The result
    // is the one of a single builder, so parts of a dictionary can be built at
    // the same time.
    void append(Builder&& next);
    uint32_t numTerms() const { return terms; }
    size_t sizeInBytes() const;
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

public:
  // The table in `bytes`, which must outlive it, or none when they are not one.
  static std::optional<TermHeads> parse(std::span<const char> bytes,
                                        const heads::Kernel& kernel = heads::supported().back());

  uint32_t numTerms() const { return terms; }
  uint32_t numHeads() const { return headCount; }
  uint32_t numTops() const { return table.tops; }

  // Adds the heads that can hold a term within the pattern's one or two edits,
  // in order, and returns how many tops and heads it compared. The pattern has
  // no exact lead.
  uint64_t find(const SimilarPattern& pattern, heads::Ranges& found) const;
};

} // namespace luxir
