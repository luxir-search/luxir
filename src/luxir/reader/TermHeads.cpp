// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermHeads.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <stdexcept>

#include "luxir/util/screaming.h"

namespace luxir {

static_assert(std::endian::native == std::endian::little);

using heads::CHUNK;
using heads::TOP_UNITS;
using heads::UNITS;

namespace {

constexpr uint64_t HIGH_BITS = 0x8080808080808080;
constexpr uint64_t ONES = 0x0101010101010101;
constexpr uint64_t HEAD_MASK = (1ull << (8 * UNITS)) - 1;
constexpr uint64_t TOP_MASK = (1ull << (8 * TOP_UNITS)) - 1;

// The first bytes of a term, one per code, the first in the low byte.
uint64_t firstBytes(std::string_view term) {
  static_assert(UNITS == 6);
  if (term.size() >= UNITS) [[likely]] {
    uint32_t low;
    uint16_t high;
    memcpy(&low, term.data(), 4);
    memcpy(&high, term.data() + 4, 2);
    return low | (uint64_t)high << 32;
  }
  uint64_t bytes = 0;
  for (size_t i = 0; i < term.size(); i++) bytes |= (uint64_t)(uint8_t)term[i] << (8 * i);
  return bytes;
}

// The codes of a term's first code points, the first in the low byte.
uint64_t codesOf(std::string_view term) {
  uint64_t bytes = firstBytes(term);
  uint64_t present = term.size() >= UNITS ? HEAD_MASK : (1ull << (8 * term.size())) - 1;
  // Plain ASCII without a zero byte is its own code. The test for zero is
  // exact because no byte has its high bit set.
  if (((bytes | (bytes - (ONES & present))) & HIGH_BITS & present) == 0) [[likely]] return bytes;
  uint64_t codes = 0;
  size_t at = 0;
  for (int i = 0; i < UNITS && at < term.size(); i++) {
    uint32_t unit = (uint8_t)term[at];
    int len = fuzzy_units::sequenceAt(term, at);
    if (len == 0) unit |= fuzzy_units::INVALID_UNIT;
    else if (len > 1) unit = fuzzy_units::decodeSequence((const uint8_t*)term.data() + at, len);
    at += (size_t)std::max(len, 1);
    codes |= (uint64_t)TermHeads::codeOf(unit) << (8 * i);
  }
  return codes;
}

// Byte sizes of the parts for given counts.
struct Extents {
  uint64_t codes;
  uint64_t starts;
  uint64_t samples;
  uint64_t topCodes;
  uint64_t topStarts;

  Extents(uint64_t terms, uint64_t heads, uint64_t tops)
      : codes((UNITS - TOP_UNITS) * heads + CHUNK), starts((terms / 64 + 1) * sizeof(uint64_t)),
        samples((heads / CHUNK + 1) * sizeof(uint32_t)), topCodes(TOP_UNITS * tops),
        topStarts((tops + 1) * sizeof(uint32_t)) {}

  uint64_t total() const { return codes + starts + samples + topCodes + topStarts + TermHeads::FOOTER_BYTES; }
};

void write(char* values, size_t index, uint32_t value) { memcpy(values + index * sizeof(value), &value, sizeof(value)); }

} // namespace

void TermHeads::Counter::add(std::string_view term) {
  uint64_t codes = codesOf(term);
  uint64_t changed = codes ^ last;
  terms++;
  heads += changed != 0;
  tops += (changed & TOP_MASK) != 0;
  last = codes;
}

size_t TermHeads::Counter::tableBytes() const { return Extents(terms, heads, tops).total(); }

TermHeads::Builder::Builder(const Counter& counted) : counted(counted), table(counted.tableBytes()) {
  Extents extents(counted.terms, counted.heads, counted.tops);
  codes = table.data();
  starts = codes + extents.codes;
  samples = starts + extents.starts;
  topCodes = samples + extents.samples;
  topStarts = topCodes + extents.topCodes;
}

void TermHeads::Builder::add(std::string_view term) {
  uint64_t codes = codesOf(term);
  pendingCodes[pending] = codes;
  pendingTerms[pending] = terms++;
  pending += codes != last;
  last = codes;
  if (pending == PENDING) flushPending();
}

void TermHeads::Builder::flushPending() {
  for (size_t i = 0; i < pending; i++) startHead(pendingCodes[i], pendingTerms[i]);
  pending = 0;
}

inline void TermHeads::Builder::startHead(uint64_t head, uint32_t term) {
  assert(headCount < counted.heads);
  bool newTop = (head & TOP_MASK) != lastTop;
  if (newTop || chunkHeads == CHUNK) flushChunk();
  if (newTop) {
    assert(topCount < counted.tops);
    for (int c = 0; c < TOP_UNITS; c++) topCodes[(size_t)c * counted.tops + topCount] = (char)(head >> (8 * c));
    write(topStarts, topCount++, headCount);
    lastTop = head & TOP_MASK;
  }
  for (int c = TOP_UNITS; c < UNITS; c++) chunk[c - TOP_UNITS][chunkHeads] = (uint8_t)(head >> (8 * c));
  chunkHeads++;
  startAt(term);
  headCount++;
}

// Marks the start of head `headCount`, which for the last one is the end.
inline void TermHeads::Builder::startAt(uint32_t term) {
  starts[term / 8] |= (char)(1 << (term % 8));
  if (headCount % CHUNK == 0) write(samples, headCount / CHUNK, term);
}

void TermHeads::Builder::flushChunk() {
  for (const auto& column : chunk) codes = std::copy_n((const char*)column, chunkHeads, codes);
  chunkHeads = 0;
}

std::vector<char> TermHeads::Builder::finish() {
  flushPending();
  flushChunk();
  assert(terms == counted.terms && headCount == counted.heads && topCount == counted.tops);
  startAt(terms);
  write(topStarts, topCount, headCount);
  const uint32_t footer[] = {VERSION, terms, headCount, topCount};
  static_assert(sizeof(footer) == FOOTER_BYTES);
  memcpy(table.data() + table.size() - FOOTER_BYTES, footer, FOOTER_BYTES);
  return std::move(table);
}

std::optional<TermHeads> TermHeads::parse(std::span<const char> bytes, const heads::Kernel& kernel) {
  if (bytes.size() < FOOTER_BYTES) return {};
  const char* footer = bytes.data() + bytes.size() - FOOTER_BYTES;
  TermHeads view;
  view.terms = read<uint32_t>(footer, 1);
  view.headCount = read<uint32_t>(footer, 2);
  view.table.tops = read<uint32_t>(footer, 3);
  Extents extents(view.terms, view.headCount, view.table.tops);
  if (read<uint32_t>(footer, 0) != VERSION || extents.total() != bytes.size()) return {};
  view.starts = bytes.data() + extents.codes;
  view.samples = view.starts + extents.starts;
  view.table.codes = (const uint8_t*)bytes.data();
  view.table.topCodes = (const uint8_t*)view.samples + extents.samples;
  view.table.topStarts = (const char*)view.table.topCodes + extents.topCodes;
  view.scan = kernel.scan;
  if (read<uint32_t>(view.table.topStarts, view.table.tops) != view.headCount) return {};
  view.table.firstTop = 0;
  view.table.endTop = view.table.tops;
  return view;
}

TermHeads TermHeads::within(int64_t lo, int64_t hi) const {
  if (lo == 0 && hi == terms) return *this;
  TermHeads part = *this;
  part.table.firstTop = lo < hi ? topOf(lo) : 0;
  part.table.endTop = lo < hi ? topOf(hi - 1) + 1 : 0;
  return part;
}

// The top that holds a term.
uint32_t TermHeads::topOf(int64_t term) const {
  auto lastUpTo = [](const char* values, uint32_t count, uint32_t limit) {
    return screaming::gallopLowerBound(0, count, limit + 1, [&](int64_t i) { return read<uint32_t>(values, (size_t)i); }) - 1;
  };
  auto sample = lastUpTo(samples, headCount / CHUNK + 1, (uint32_t)term);
  uint32_t first = read<uint32_t>(samples, (size_t)sample);
  // The set bits up to the term, from that of the sampled head on.
  auto word = (int64_t)first / 64;
  uint64_t bits = read<uint64_t>(starts, (size_t)word) & (~0ull << (first % 64));
  int64_t started = 0;
  for (; word < term / 64; bits = read<uint64_t>(starts, (size_t)++word)) started += std::popcount(bits);
  started += std::popcount(bits & (~0ull >> (63 - term % 64)));
  auto head = (uint32_t)(sample * (int64_t)CHUNK + started - 1);
  return (uint32_t)lastUpTo(table.topStarts, table.tops, head);
}

int64_t TermHeads::Ordinals::firstTerm(uint32_t target) {
  assert(target <= table.headCount);
  if (target < head || target / CHUNK != head / CHUNK) {
    head = target / CHUNK * CHUNK;
    ordinal = read<uint32_t>(table.samples, target / CHUNK);
  }
  auto ahead = (int32_t)(target - head);
  if (ahead == 0) return ordinal;
  // The start of the current head is the first set bit left in its word.
  size_t word = ordinal / 64;
  uint64_t bits = read<uint64_t>(table.starts, word) & (~0ull << (ordinal % 64));
  for (int32_t count; (count = std::popcount(bits)) <= ahead; ahead -= count) {
    bits = read<uint64_t>(table.starts, ++word);
  }
  head = target;
  ordinal = (uint32_t)(word * 64) + (uint32_t)screaming::BitSet::selectInWord(bits, ahead);
  return ordinal;
}

uint64_t TermHeads::find(const SimilarPattern& pattern, heads::Ranges& found) const {
  assert(helps(pattern));
  heads::Pattern p;
  p.edits = pattern.maxEdits();
  p.prefix = pattern.isPrefix();
  p.swaps = pattern.transpositions();
  p.exact = true;
  // Takes the units there is room for. The lead fits.
  auto take = [&](std::span<const uint32_t> units, auto& codes) {
    size_t n = std::min(units.size(), codes.size());
    for (size_t i = 0; i < n; i++) {
      codes[i] = codeOf(units[i]);
      p.exact &= units[i] < 0x80;
    }
    return (int)n;
  };
  p.leadUnits = take(pattern.leadUnits(), p.lead);
  p.units = take(pattern.units(), p.codes);
  heads::Ranges tops;
  uint64_t compared = scan(table, p, tops, found);
  found.merge(tops);
  return compared;
}

} // namespace luxir
