// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "DocsGroupEntries.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <numeric>

#include "PostingsGroupTable.h"
#include "ReaderErrors.h"
#include "luxir/codec/Codec.h"
#include "luxir/codec/PackedTail.h"
#include "luxir/util/screaming.h"

namespace luxir {
namespace {

using Table = PostingsGroupTable;
constexpr int32_t BLOCK_SIZE = Postings::DOCS_BLOCK_SIZE;

[[noreturn]] void invalid(const char* reason) {
  throw SegmentCorruptError(reason);
}

ReadView take(InputStream& input, uint64_t bytes) {
  if (bytes > (uint64_t) input.left()) invalid("postings group range is truncated");
  const char* begin = input.ptr();
  input.skip((int64_t) bytes);
  return {begin, (size_t) bytes};
}

ReadView remaining(const InputStream& input) {
  return {input.ptr(), (size_t) input.left()};
}

InputStream stream(ReadView bytes) {
  return InputStream(bytes.data(), bytes.data() + bytes.size());
}

uint64_t checkedVlong15(InputStream& input) {
  auto low = Table::read<2>(take(input, 2).data());
  if (!(low & 0x8000u)) return low;
  uint64_t high = input.checkedVlong();
  if (high > (UINT64_MAX >> 15)) invalid("postings group vint15 overflow");
  return (low & 0x7fffu) | (high << 15);
}

void decodeTail(ReadView bytes, std::span<int32_t> docs, int32_t firstPossible, bool freqs) {
  if (bytes.empty()) invalid("missing postings tail header");
  auto* raw = (const uint8_t*) bytes.data();
  uint32_t code = raw[0] >> 5;
  if (code == PackedTail::TF_ESCAPE &&
      (bytes.size() < 2 || raw[1] < PackedTail::TF_ESCAPE || raw[1] > 31)) {
    invalid("invalid postings tail frequency width");
  }
  auto header = PackedTail::readHeader(raw);
  if ((!freqs && header.tfBits) || header.encodedBytes((uint32_t) docs.size()) != bytes.size()) {
    invalid("invalid postings tail length");
  }
  // The shared tail kernel loads whole words. The padding belongs to scratch.
  std::array<uint8_t, PackedTail::MAX_BYTES + PackedTail::OVERREAD> padded;
  memcpy(padded.data(), raw, bytes.size());
  std::fill_n(padded.data() + bytes.size(), PackedTail::OVERREAD, 0);
  PackedTail::decodeDocs(padded.data(), header, (uint32_t) docs.size(),
                         (uint32_t) firstPossible - 1, docs.data());
}

void decodeBitmap(InputStream& input, std::span<int32_t> docs, int32_t words,
                  int32_t firstPossible, int32_t lastDoc) {
  if (words > 63 || words != (lastDoc - firstPossible) / 64 + 1) {
    invalid("invalid postings bitmap length");
  }
  auto data = take(input, words * sizeof(uint64_t));
  size_t count = 0;
  for (int32_t i = 0; i < words; ++i) {
    uint64_t word;
    memcpy(&word, data.data() + i * sizeof(word), sizeof(word));
    if ((size_t) std::popcount(word) > docs.size() - count) invalid("postings bitmap population exceeds block");
    while (word) {
      int64_t doc = (int64_t) firstPossible + i * 64 + std::countr_zero(word);
      if (doc > lastDoc) invalid("postings bitmap doc exceeds block");
      docs[count++] = (int32_t) doc;
      word &= word - 1;
    }
  }
  if (count != docs.size()) invalid("invalid postings bitmap population");
}

void decodeBlock(ReadView bytes, std::span<int32_t> docs, int32_t firstPossible, int32_t lastDoc, bool freqs) {
  if (docs.size() < BLOCK_SIZE) {
    decodeTail(bytes, docs, firstPossible, freqs);
    return;
  }
  auto input = stream(bytes);
  int32_t token = (int8_t) take(input, 1).front();
  if (token == Postings::DOC_BLOCK_PACKED) {
    uint32_t base = firstPossible == 0 ? 0 : (uint32_t) firstPossible - 1;
    auto length = LuxirPFORd::decodeCheckedBlock(remaining(input), reinterpret_cast<uint32_t*>(docs.data()),
                                                 base, (uint32_t) lastDoc, firstPossible == 0);
    if (!length) invalid("invalid packed postings docs block");
    input.skip(length);
  } else if (token == Postings::DOC_BLOCK_CONTIGUOUS) {
    if (lastDoc - firstPossible + 1 != BLOCK_SIZE) invalid("invalid contiguous postings block");
    std::iota(docs.begin(), docs.end(), firstPossible);
  } else if (token < 0) {
    decodeBitmap(input, docs, -token, firstPossible, lastDoc);
  } else {
    invalid("unknown postings docs block token");
  }
  if (freqs) {
    auto length = LuxirPFOR::checkedBlockBytes(remaining(input));
    if (!length) invalid("invalid packed postings frequency frame");
    input.skip(length);
  }
  if (input.left()) invalid("postings block has trailing bytes");
}

void checkDocs(std::span<const int32_t> docs, int32_t first, int32_t last) {
  int32_t previous = first - 1;
  for (int32_t doc : docs) {
    if (doc <= previous || doc > last) invalid("postings doc outside block or out of order");
    previous = doc;
  }
}

size_t atLeast(std::span<const int32_t> targets, int32_t doc) {
  if (targets.empty()) return 0;
  return screaming::gallopLowerBound(targets.data(), targets.data() + targets.size(), doc) - targets.data();
}

void intersect(std::span<const int32_t> docs, std::span<const int32_t>& targets,
               std::span<int32_t> matches, size_t& written) {
  if (targets.empty() || targets.front() > docs.back()) return;
  const int32_t* doc = docs.data();
  const int32_t* end = doc + docs.size();
  while (!targets.empty()) {
    doc = screaming::gallopLowerBound(doc, end, targets.front());
    if (doc == end) break;
    targets = targets.subspan(atLeast(targets, *doc));
    if (!targets.empty() && targets.front() == *doc) {
      matches[written++] = *doc++;
      targets = targets.subspan(1);
    }
  }
  targets = targets.subspan(atLeast(targets, docs.back() + 1));
}

} // namespace

std::optional<DocsGroupEntries::Range> DocsGroupEntries::entryRange(const TermsEnum::PostingsFacts& facts,
                                                                   int32_t maxDoc) {
  const auto& state = facts.state;
  int32_t df = state.docFreq;
  uint64_t bytes = facts.docs.bytes;
  if (df <= 0 || df > maxDoc || (state.hasPositions && !state.hasFreqs) ||
      (state.hasFreqs && state.totalTermFreq < df)) {
    invalid("invalid postings term facts");
  }
  if (Postings::pulses(df)) {
    if (bytes || state.pulsedDoc < 0 || state.pulsedDoc >= maxDoc) invalid("invalid pulsed postings term");
    return std::nullopt;
  }
  if (!bytes || bytes > seg_location::maxOffset() - facts.docs.location.offset() || state.pulsedDoc != -1) {
    invalid("invalid postings docs extent");
  }
  int32_t groups = Table::groupCount(df);
  if (groups == 0) {
    if (bytes > PackedTail::MAX_BYTES) invalid("invalid headerless postings extent");
    return std::nullopt;
  }
  uint64_t length = (uint64_t) groups * Table::entryBytes(state.hasFreqs, state.hasPositions);
  if (length >= bytes) invalid("postings entries exceed docs extent");
  return Range{bytes - length, length};
}

DocsGroupEntries::DocsGroupEntries(const TermsEnum::PostingsFacts& facts, int32_t maxDoc, ReadView entries)
    : bodyEnd(facts.docs.bytes), df(facts.state.docFreq), maxDoc(maxDoc), pulsedDoc(facts.state.pulsedDoc),
      width((uint8_t) Table::entryBytes(facts.state.hasFreqs, facts.state.hasPositions)), freqs(facts.state.hasFreqs) {
  auto range = entryRange(facts, maxDoc);
  if (entries.size() != (range ? range->length : 0)) invalid("wrong postings entry view length");
  if (!range) return;

  uint32_t frontier = freqs ? Table::frontierEnd(entries.data() + entries.size()) : 0;
  if (frontier >= range->offset) invalid("postings frontiers exceed bodies");
  bodyEnd = range->offset - frontier;
  int32_t groups = Table::groupCount(df);
  int32_t previousDoc = -1;
  uint64_t previousOffset = 0;
  uint64_t previousTf = 0;
  uint32_t previousFrontier = 0;
  for (int32_t g = 0; g < groups; ++g) {
    const char* entry = entries.data() + (size_t) g * width;
    uint32_t last = (uint32_t) Table::read<4>(entry);
    uint64_t start = Table::read<5>(entry + 4);
    int32_t count = std::min(Table::DOCS_PER_GROUP, df - g * Table::DOCS_PER_GROUP);
    int32_t left = df - g * Table::DOCS_PER_GROUP - count;
    if (start >= bodyEnd || (g == 0 ? start != 0 : start <= previousOffset)) {
      invalid("postings group body offsets out of order or outside term");
    }
    if (last >= (uint32_t) (maxDoc - left) || (int64_t) last - previousDoc < count) {
      invalid("postings group doc keys out of order or outside term");
    }
    if (facts.state.hasPositions) {
      uint64_t tf = Table::read<6>(entry + 9);
      if ((g == 0 ? tf != 0 : tf < previousTf + Table::DOCS_PER_GROUP) ||
          tf > (uint64_t) facts.state.totalTermFreq - (count + left)) {
        invalid("invalid postings group cumulative frequency");
      }
      previousTf = tf;
    }
    if (freqs) {
      uint32_t end = Table::frontierEnd(entry + width);
      if (end <= previousFrontier || end > frontier) invalid("invalid postings group frontier offset");
      previousFrontier = end;
    }
    previousDoc = (int32_t) last;
    previousOffset = start;
  }
  rows.assign(entries.begin(), entries.end());
}

int32_t DocsGroupEntries::lastDoc(int32_t ordinal) const {
  return (int32_t) Table::read<4>(row(ordinal));
}

DocsGroupEntries::Group DocsGroupEntries::group(int32_t ordinal, int32_t groups) const {
  using Layout = Group::Layout;
  if (groups == 0) {
    if (pulsedDoc >= 0) return Group({0, 0}, pulsedDoc, pulsedDoc, df, Layout::PULSE, freqs);
    return Group({0, bodyEnd}, 0, maxDoc - 1, df, Layout::TAIL, freqs);
  }
  uint64_t start = Table::read<5>(row(ordinal) + 4);
  uint64_t end = ordinal + 1 == groups ? bodyEnd : Table::read<5>(row(ordinal + 1) + 4);
  int32_t count = std::min(Table::DOCS_PER_GROUP, df - ordinal * Table::DOCS_PER_GROUP);
  int32_t first = ordinal == 0 ? 0 : lastDoc(ordinal - 1) + 1;
  return Group({start, end - start}, first, lastDoc(ordinal), count, Layout::BLOCKS, freqs);
}

std::optional<DocsGroupEntries::Landing> DocsGroupEntries::next(std::span<const int32_t>& targets,
                                                               int32_t& from) const {
  if (targets.empty()) return std::nullopt;
  int32_t groups = Table::groupCount(df);
  if (from < 0 || from > groups) throw std::invalid_argument("invalid postings group cursor");
  if (groups != 0) {
    from = (int32_t) screaming::gallopLowerBound(from, groups, targets.front(),
        [&](int64_t ordinal) { return lastDoc((int32_t) ordinal); });
    if (from == groups) {
      targets = {};
      return std::nullopt;
    }
  }
  auto selected = group(from, groups);
  size_t end = atLeast(targets, selected.lastPossible + 1);
  if (end == 0) {
    targets = {};
    return std::nullopt;
  }
  auto run = targets.first(end);
  targets = targets.subspan(end);
  return Landing{selected, run};
}

size_t DocsGroupEntries::Group::visit(ReadView body, std::span<const int32_t> targets,
                                     std::span<int32_t> matches) const {
  if (body.size() != range.length) invalid("wrong postings group body view length");
  if (matches.size() < std::min(targets.size(), (size_t) count)) {
    throw std::invalid_argument("postings group output span is too small");
  }
  size_t written = 0;
  if (layout == Layout::PULSE) {
    intersect(std::span(&lastPossible, 1), targets, matches, written);
    return written;
  }

  std::array<int32_t, BLOCK_SIZE> docs;
  if (layout == Layout::TAIL) {
    auto decoded = std::span(docs).first(count);
    decodeTail(body, decoded, firstPossible, freqs);
    checkDocs(decoded, firstPossible, lastPossible);
    intersect(decoded, targets, matches, written);
    return written;
  }

  try {
    auto input = stream(body);
    int32_t blocks = (count + BLOCK_SIZE - 1) / BLOCK_SIZE;
    int32_t checkpointCount = (uint8_t) take(input, 1).front();
    if (checkpointCount >= blocks) invalid("too many postings group checkpoints");
    auto checkpoints = take(input, checkpointCount * 8);
    const char* blockStart = input.ptr();
    int32_t low = firstPossible;
    int32_t left = count;
    for (int32_t block = 0; block < blocks; ++block) {
      if (!checkpoints.empty() && (uint8_t) checkpoints[3] == block) {
        if (Table::read<3>(checkpoints.data()) != (uint64_t) (input.ptr() - blockStart) ||
            Table::read<4>(checkpoints.data() + 4) != (uint32_t) (low - 1)) {
          invalid("postings checkpoint disagrees with block");
        }
        checkpoints = checkpoints.subspan(8);
      }
      auto headerLength = input.checkedVint();
      auto header = stream(take(input, headerLength));
      uint64_t delta = checkedVlong15(header);
      auto blockLength = checkedVlong15(header);
      if ((!freqs && header.left()) || (freqs && !header.left())) invalid("invalid postings block header length");
      uint64_t base = low == 0 ? 0 : (uint64_t) low - 1;
      int32_t size = std::min(BLOCK_SIZE, left);
      if (delta > (uint64_t) lastPossible - base || base + delta + 1 < (uint64_t) low + size) {
        invalid("postings block doc count or last key outside group");
      }
      int32_t last = (int32_t) (base + delta);
      auto decoded = std::span(docs).first(size);
      decodeBlock(take(input, blockLength), decoded, low, last, freqs);
      checkDocs(decoded, low, last);
      if (decoded.back() != last) invalid("postings block last doc disagrees with header");
      intersect(decoded, targets, matches, written);
      low = last + 1;
      left -= size;
    }
    if (!checkpoints.empty() || input.left() || low - 1 != lastPossible) {
      invalid("postings group end disagrees with entry");
    }
  } catch (const SegmentCorruptError&) {
    throw;
  } catch (const std::runtime_error& error) {
    throw SegmentCorruptError(error.what());
  }
  return written;
}

} // namespace luxir
