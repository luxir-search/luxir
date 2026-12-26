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

} // namespace

void TermHeads::Builder::add(std::string_view term) {
  addCodes(codesOf(term));
}

inline void TermHeads::Builder::addCodes(uint64_t codes) {
  pendingCodes[pending] = codes;
  pendingTerms[pending] = terms++;
  pending += codes != last;
  last = codes;
  if (pending == PENDING) flushPending();
}

void TermHeads::Builder::flushPending() {
  starts.resize(terms / 64 + 1);
  for (size_t i = 0; i < pending; i++) startHead(pendingCodes[i], pendingTerms[i]);
  pending = 0;
}

inline void TermHeads::Builder::startHead(uint64_t head, uint32_t term) {
  bool newTop = (head & TOP_MASK) != lastTop;
  if (newTop || chunkHeads == CHUNK) flushChunk();
  if (newTop) {
    for (int c = 0; c < TOP_UNITS; c++) topCodes[c].push_back((uint8_t)(head >> (8 * c)));
    topStarts.push_back(headCount);
    lastTop = head & TOP_MASK;
  }
  for (int c = TOP_UNITS; c < UNITS; c++) chunk[c - TOP_UNITS][chunkHeads] = (uint8_t)(head >> (8 * c));
  chunkHeads++;
  starts[term / 64] |= 1ull << (term & 63);
  if (headCount % CHUNK == 0) samples.push_back(term);
  headCount++;
}

void TermHeads::Builder::flushChunk() {
  for (const auto& column : chunk) codes.insert(codes.end(), column, column + chunkHeads);
  chunkHeads = 0;
}

void TermHeads::Builder::append(Builder&& next) {
  if (next.terms == 0) return;
  next.flushPending();
  next.flushChunk();
  next.topStarts.push_back(next.headCount);
  uint32_t base = terms;
  uint32_t top = 0;
  uint32_t head = 0;
  for (uint32_t word = 0; word < next.starts.size(); word++) {
    for (uint64_t bits = next.starts[word]; bits; bits &= bits - 1, head++) {
      if (head == next.topStarts[top + 1]) top++;
      uint32_t chunkStart = head - (head - next.topStarts[top]) % CHUNK;
      uint32_t chunkSize = std::min<uint32_t>(next.topStarts[top + 1] - chunkStart, CHUNK);
      uint64_t code = 0;
      for (int c = 0; c < TOP_UNITS; c++) code |= (uint64_t)next.topCodes[c][top] << (8 * c);
      for (int c = TOP_UNITS; c < UNITS; c++) {
        size_t at = (size_t)(UNITS - TOP_UNITS) * chunkStart + (size_t)(c - TOP_UNITS) * chunkSize + (head - chunkStart);
        code |= (uint64_t)(uint8_t)next.codes[at] << (8 * c);
      }
      terms = base + word * 64 + (uint32_t)std::countr_zero(bits);
      addCodes(code);
    }
  }
  terms = base + next.terms;
}

size_t TermHeads::Builder::sizeInBytes() const {
  size_t bytes = codes.capacity() + starts.capacity() * sizeof(uint64_t) + samples.capacity() * sizeof(uint32_t)
      + topStarts.capacity() * sizeof(uint32_t);
  for (const auto& column : topCodes) bytes += column.capacity();
  return bytes;
}

std::vector<char> TermHeads::Builder::finish() {
  flushPending();
  flushChunk();
  codes.resize(codes.size() + CHUNK);
  starts.back() |= 1ull << (terms & 63);
  if (headCount % CHUNK == 0) samples.push_back(terms);
  auto tops = (uint32_t)topStarts.size();
  topStarts.push_back(headCount);

  std::vector<char> out = std::move(codes);
  Extents extents(terms, headCount, tops);
  out.reserve(extents.total());
  auto append = [&](const auto& part) {
    auto bytes = std::as_bytes(std::span(part));
    out.insert(out.end(), (const char*)bytes.data(), (const char*)bytes.data() + bytes.size());
  };
  append(starts);
  append(samples);
  for (const auto& column : topCodes) append(column);
  append(topStarts);
  append(std::array<uint32_t, 4>{VERSION, terms, headCount, tops});
  assert(out.size() == extents.total());
  return out;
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
  return view;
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
  assert(pattern.exactLead().empty() && pattern.maxEdits() >= 1);
  heads::Pattern p;
  auto units = pattern.units();
  p.units = (int)std::min(units.size(), p.codes.size());
  p.edits = pattern.maxEdits();
  p.prefix = pattern.isPrefix();
  p.swaps = pattern.transpositions();
  p.exact = std::ranges::all_of(units.first((size_t)p.units), [](uint32_t unit) { return unit < 0x80; });
  for (size_t i = 0; i < (size_t)p.units; i++) p.codes[i] = codeOf(units[i]);
  heads::Ranges tops;
  uint64_t compared = scan(table, p, tops, found);
  found.merge(tops);
  return compared;
}

} // namespace luxir
