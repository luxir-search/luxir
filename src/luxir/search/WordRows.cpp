// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "WordRows.h"

#include <bit>
#include <stdexcept>
#include <utility>

#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/analysis/Analyzer.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/SegmentTableCache.inl"
#include "luxir/search/Similarity.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"

namespace luxir {

namespace {

uint64_t wordAt(int32_t position, uint32_t ordinal) {
  return ((uint64_t)(uint32_t)position << 32) | ordinal;
}

WordOccurrence occurrence(uint64_t word) {
  auto position = (int32_t)(word >> 32);
  return {position, position, (uint32_t)word};
}

template <class T>
size_t bytesOf(const std::vector<T>& values) {
  return values.capacity() * sizeof(T);
}

// Gaps of one, stacks, and the usual value transition are in the packed
// word. Holes and exceptional transitions use a row-local vint stream.
constexpr int32_t VALUE_JUMP = TextPosition::GAP + 1;

size_t sparseScratchWidth(const DecodedFieldRecord& field, unsigned ordinalBits) {
  auto* ends = field.valueEnds();
  // Unknown ends provide no bound on the positions of their words.
  return ends && ends->bounds.min >= 0 && std::bit_width((uint64_t)ends->bounds.max) + ordinalBits <= 32
      ? sizeof(uint32_t) : sizeof(uint64_t);
}

size_t packedBytes(uint64_t slots, unsigned width) {
  return (size_t)((slots * width + 63) / 64) * sizeof(uint64_t);
}

uint64_t codeAt(std::span<const uint64_t> packed, uint64_t slot, unsigned width) {
  uint64_t bit = slot * width;
  size_t block = (size_t)(bit >> 6);
  auto shift = bit & 63;
  uint64_t code = packed[block] >> shift;
  if (shift + width > 64) code |= packed[block + 1] << (64 - shift);
  return code & ((1ULL << width) - 1);
}

void putCode(std::span<uint64_t> packed, uint64_t slot, unsigned width, uint64_t code) {
  uint64_t bit = slot * width;
  size_t block = (size_t)(bit >> 6);
  auto shift = bit & 63;
  packed[block] |= code << shift;
  if (shift + width > 64) packed[block + 1] |= code >> (64 - shift);
}

struct SparseRow {
  int32_t doc;
  size_t first = 0;
  size_t past = 0;
};

constexpr uint64_t decoderBytes = sizeof(TermsEnum) + sizeof(TermsEnum::Scan) + sizeof(DocsPosEnum)
    + sizeof(PosEnum) + sizeof(MemPool) + 4 * (PackedTerm::MAX_BYTES + 64)
    + sizeof(IntColReader) + sizeof(IntColReader::BlockValues) + sizeof(NormsReader);

struct BuildAbandoned {};

} // namespace

uint64_t WordRows::atDoc(int32_t doc) const {
  size_t index = (size_t)doc;
  size_t block = index / DOCS_PER_OFFSET;
  auto offset = offsets[block];
  for (size_t i = block * DOCS_PER_OFFSET; i < index; ++i) {
    uint8_t size = lengths[i];
    offset += size == SPARSE ? 0 : size;
  }
  return offset;
}

uint32_t WordRows::at(uint64_t slot) const {
  return (uint32_t)codeAt(packed, slot, width);
}

void WordRows::put(uint64_t slot, uint32_t code) {
  putCode(packed, slot, width, code);
}

size_t WordRows::sparseLength(int32_t doc) const {
  auto size = sparseLengths[(size_t)doc];
  if (size != SPARSE) return size;
  auto row = std::ranges::lower_bound(longRows, doc, {}, &LongRow::doc);
  assert(row != longRows.end() && row->doc == doc);
  return row->words;
}

uint64_t WordRows::sparseOffset(int32_t doc) const {
  auto block = (size_t)doc / DOCS_PER_OFFSET;
  auto offset = sparseOffsets[block];
  for (auto i = block * DOCS_PER_OFFSET; i < (size_t)doc; ++i) offset += sparseLength((int32_t)i);
  return offset;
}

std::span<const WordRows::Extra> WordRows::extraWords(int32_t doc) const {
  if (extras.empty()) return {};
  auto [first, past] = std::ranges::equal_range(extras, doc, {}, &Extra::doc);
  return {first, past};
}

uint64_t WordRows::allocatedBytes() const {
  return bytesOf(lengths) + bytesOf(offsets) + bytesOf(packed) + bytesOf(sparseLengths)
      + bytesOf(sparseOffsets) + bytesOf(longRows) + bytesOf(sparseWords) + bytesOf(jumpRows)
      + bytesOf(jumps) + bytesOf(extras);
}

size_t WordRows::capacity(int32_t doc) const {
  auto size = lengths[(size_t)doc];
  return size == SPARSE ? sparseLength(doc) : size + extraWords(doc).size();
}

std::span<WordOccurrence> WordRows::read(int32_t doc, std::span<WordOccurrence> into) const {
  size_t written = 0;
  auto size = lengths[(size_t)doc];
  if (size == SPARSE) {
    auto count = sparseLength(doc);
    if (into.size() < count) throw std::length_error("word row output span");
    auto slot = sparseOffset(doc);
    const uint8_t* jump = nullptr;
    int32_t pos = -1;
    auto first = slot;
    for (auto& out : into.first(count)) {
      if (((slot - first) & 1023) == 1023) pollReadRequest();
      auto code = codeAt(sparseWords, slot++, width + 2);
      auto tag = code & 3;
      if (tag < 3) {
        constexpr int32_t delta[] = {1, 0, VALUE_JUMP};
        pos += delta[tag];
      } else {
        if (!jump) {
          auto at = std::ranges::lower_bound(jumpRows, doc, {}, &JumpRow::doc);
          assert(at != jumpRows.end() && at->doc == doc);
          jump = jumps.data() + at->first;
        }
        uint32_t delta = 0;
        unsigned shift = 0;
        for (uint8_t b; (b = *jump++) >= 128; shift += 7) delta |= (uint32_t)(b & 127) << shift;
        delta |= (uint32_t)jump[-1] << shift;
        pos = (int32_t)((int64_t)pos + delta);
      }
      out = {pos, pos, (uint32_t)(code >> 2)};
    }
    return into.first(count);
  }
  auto over = extraWords(doc);
  if (into.size() < size + over.size()) throw std::length_error("word row output span");
  if (size == 0 && over.empty()) return into.first(0);
  auto slot = size ? atDoc(doc) : 0;
  size_t other = 0;
  auto appendExtra = [&] {
    if ((other & 1023) == 1023) pollReadRequest();
    into[written++] = occurrence(over[other++].word);
  };
  for (int32_t pos = 0; pos < size; ++pos, ++slot) {
    auto code = at(slot);
    if (!code) continue;
    auto word = wordAt(pos, code - 1);
    while (other < over.size() && over[other].word < word) appendExtra();
    into[written++] = occurrence(word);
  }
  while (other < over.size()) appendExtra();
  return into.first(written);
}

SegmentTableSize WordRowsPolicy::estimatedBytes(const DecodedFieldRecord& field, int32_t maxDoc) {
  using Context = SegmentTableCache<WordRowsPolicy>::BuildContext;
  using Rows = WordRows;
  uint64_t words = (uint64_t)field.indexedTotals().sumTotalTermFreq;
  unsigned width = (unsigned)std::bit_width((uint64_t)field.indexedTotals().numTerms);
  if (words > (uint64_t)INT64_MAX / 80) return {UINT64_MAX, UINT64_MAX};
  auto addresses = (uint64_t)maxDoc + ((uint64_t)maxDoc + Rows::DOCS_PER_OFFSET - 1) / Rows::DOCS_PER_OFFSET * 8;
  auto ready = Context::tableOverhead + addresses + packedBytes(words, width);
  if ((field.flags & FieldType::MULTI_VALUED) || words > 39 * (uint64_t)field.docsWithField) {
    ready += addresses + packedBytes(words, width + 2) - packedBytes(words, width);
    return {ready, ready + decoderBytes + words * sparseScratchWidth(field, width)
                + (uint64_t)field.docsWithField * sizeof(SparseRow) + ready / 8 + 4096};
  }
  // A single short value normally scatters without temporary word storage.
  return {ready, ready + decoderBytes + ready / 4 + 4096};
}

auto WordRowsPolicy::build(SegmentTableCache<WordRowsPolicy>::BuildContext& context,
                           PostingsReader& postings, const DecodedFieldRecord& field, int64_t width)
    -> SegmentTableCache<WordRowsPolicy>::BuildContext::Result {
  using Rows = WordRows;
  if (context.cancelled()) return {};
  auto estimate = context.estimate();
  if (!estimate.peak) return {};
  auto budget = context.reserve(estimate);
  if (!budget || context.cancelled()) return {};
  Signal::emit("wordRowsBuild");
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  auto termsCount = (uint64_t)field.indexedTotals().numTerms;
  auto tokens = (uint64_t)field.indexedTotals().sumTotalTermFreq;
  Rows rows;
  rows.width = (uint8_t)std::bit_width(termsCount);
  using Context = SegmentTableCache<WordRowsPolicy>::BuildContext;
  std::vector<SparseRow> sparseRows;
  const auto scratchWidth = sparseScratchWidth(field, rows.width);
  const bool narrow = scratchWidth == sizeof(uint32_t);
  std::vector<uint32_t> narrowWords;
  std::vector<uint64_t> wideWords;
  size_t sparseTotal = 0;
  auto hasRoom = [&](uint64_t extra) {
    uint64_t wanted = Context::tableOverhead + rows.allocatedBytes() + decoderBytes
        + bytesOf(sparseRows) + bytesOf(narrowWords) + bytesOf(wideWords) + extra;
    if (wanted <= estimate.peak) return true;
    // Positions, stacks and holes are not in the header totals. On an
    // underestimate remember the peak so another build can reserve it
    // up front. If the current budget could still work, give it one try.
    constexpr uint64_t max = INT64_MAX;
    uint64_t perWord = 6 * sizeof(Rows::Extra) + 10;
    uint64_t perDoc = sizeof(SparseRow) + sizeof(Rows::LongRow) + sizeof(Rows::JumpRow) + 4;
    auto worst = Context::tableOverhead + decoderBytes + perDoc * (uint64_t)postings.maxDoc();
    worst = tokens > (max - worst) / perWord ? max : worst + perWord * tokens;
    context.needs({estimate.ready, std::max(wanted, std::min(context.limit(), worst))});
    return false;
  };

  size_t numDocs = (size_t)postings.maxDoc();
  size_t checkpoints = (numDocs + Rows::DOCS_PER_OFFSET - 1) / Rows::DOCS_PER_OFFSET;
  if (!hasRoom(numDocs + checkpoints * sizeof(uint64_t))) return {};
  rows.lengths.resize(numDocs);
  rows.offsets.resize(checkpoints);

  // Ends describe the span exactly. Arrays and long values use sparse rows:
  // storing their absolute positions also elides every inter-value gap.
  if (auto ends = field.valueEnds()) {
    IntColReader column(postings, field, *ends);
    IntColReader::BlockValues values(column, false);
    auto* ranks = column.getEndValueRankReader();
    const auto& docs = column.docsReader();
    auto sparse = docs.bitmapIterator();
    for (int32_t rank = 0; rank < docs.docsWithField(); ++rank) {
      if (!(rank & 4095) && context.cancelled()) return {};
      auto doc = docs.allRows() ? rank : sparse.next();
      auto [first, past] = ranks ? ranks->valuesAt(rank) : std::pair<int64_t, int64_t>{rank, (int64_t)rank + 1};
      if (first < 0 || past <= first || past > column.numValues()) {
        throw SegmentCorruptError("invalid value-end ranks for word rows");
      }
      auto end = past - first == 1 ? values.valueAt(first) : Rows::SPARSE;
      rows.lengths[(size_t)doc] = end >= 0 && end < Rows::SPARSE ? (uint8_t)end : Rows::SPARSE;
    }
  } else {
    NormsReader norms(postings, field);
    NormsReader::Iterator doc(norms);
    for (int32_t id = doc.next(); id != NormsReader::ENDDOC; id = doc.next()) {
      if (!(doc.rank() & 4095) && context.cancelled()) return {};
      auto code = doc.value();
      auto count = SmallFloat::byte4ToInt(code);
      bool exact = !(field.flags & FieldType::MULTI_VALUED)
          && count < Rows::SPARSE && SmallFloat::intToByte4(count + 1) != code;
      // A norm is a token count, not a position extent. A word beyond this
      // dense prefix is retained in the overflow with its absolute position.
      rows.lengths[(size_t)id] = exact ? (uint8_t)count : Rows::SPARSE;
    }
  }

  uint64_t slots = 0;
  size_t sparseCount = 0;
  for (size_t i = 0; i < numDocs; ++i) {
    if (!(i & 4095) && context.cancelled()) return {};
    if (!(i % Rows::DOCS_PER_OFFSET)) rows.offsets[i / Rows::DOCS_PER_OFFSET] = slots;
    auto size = rows.lengths[i];
    // Bound dense holes by the actual token count for this segment.
    if (size != Rows::SPARSE && size > tokens - slots) size = rows.lengths[i] = Rows::SPARSE;
    sparseCount += size == Rows::SPARSE;
    slots += size == Rows::SPARSE ? 0 : size;
  }
  size_t denseBytes = packedBytes(slots, rows.width);
  if (!hasRoom(denseBytes + sparseCount * sizeof(SparseRow))) return {};
  rows.packed.resize(denseBytes / sizeof(uint64_t));
  if (slots == 0) std::vector<uint64_t>().swap(rows.offsets);
  sparseRows.reserve(sparseCount);
  if (sparseCount) {
    for (size_t doc = 0; doc < numDocs; ++doc) {
      if (!(doc & 4095) && context.cancelled()) return {};
      if (rows.lengths[doc] == Rows::SPARSE) sparseRows.push_back({(int32_t)doc});
    }
  }

  auto& file = postings.core().part(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole().file();
  auto window = TermsEnum::Scan::windowFor(ReadAdvice::dataCapacity(file), (uint64_t)width);
  MemPool pool;
  auto visitTerms = [&](auto&& visit) {
    TermsEnum terms(pool, postings, field, TermsEnum::Exact());
    TermsEnum::Scan scan(terms, window);
    while (terms.nextTerm(scan)) {
      if (!(terms.ord() & 255) && context.cancelled()) return false;
      if (!visit(terms)) return false;
    }
    return true;
  };

  // Count only the exceptional rows before allocating their words. The
  // dictionary walk intersects the sparse docs using postings seeks.
  if (sparseCount) {
    bool counted = visitTerms([&](TermsEnum& terms) {
      DocsFreqEnum docs(terms.postingsState());
      for (size_t i = 0; i < sparseCount;) {
        if (!(i & 4095) && context.cancelled()) return false;
        auto at = docs.advance(sparseRows[i].doc);
        if (at == PostingsReader::END) break;
        i = (size_t)screaming::gallopLowerBound((int64_t)i, (int64_t)sparseCount, at,
            [&](int64_t rank) { return sparseRows[(size_t)rank].doc; });
        if (i == sparseCount) break;
        if (at == sparseRows[i].doc) {
          sparseRows[i++].past += (size_t)docs.termFreq();
        }
      }
      return true;
    });
    if (!counted) return {};
    for (auto& row : sparseRows) {
      row.first = sparseTotal;
      sparseTotal += row.past;
      row.past = sparseTotal;
    }
    if (sparseTotal > tokens) throw SegmentCorruptError("word rows exceed field frequencies");
    if (!hasRoom(sparseTotal * scratchWidth)) return {};
    if (narrow) narrowWords.resize(sparseTotal);
    else wideWords.resize(sparseTotal);
  }

  auto overflow = [&](int32_t doc, uint64_t word) {
    if (rows.extras.size() == rows.extras.capacity()) {
      size_t capacity = std::max<size_t>(16, 2 * rows.extras.size());
      if (!hasRoom(capacity * sizeof(Rows::Extra))) return false;
      rows.extras.reserve(capacity);
    }
    rows.extras.push_back({doc, word});
    return true;
  };
  uint64_t visited = 0;
  bool scattered = visitTerms([&](TermsEnum& terms) {
    uint32_t ord = (uint32_t)terms.ord();
    DocsPosEnum docs(terms.postingsState());
    PosEnum positions(docs);
    for (auto doc = docs.nextDoc(); doc != PostingsReader::END; doc = docs.nextDoc()) {
      auto size = rows.lengths[(size_t)doc];
      auto* sparse = size == Rows::SPARSE
          ? &*std::ranges::lower_bound(sparseRows, doc, {}, &SparseRow::doc) : nullptr;
      auto slot = size && !sparse ? rows.atDoc(doc) : 0;
      positions.startPositions();
      for (auto pos = positions.nextPosition(); pos != PostingsReader::END; pos = positions.nextPosition()) {
        if (!(visited++ & 4095) && context.cancelled()) return false;
        if (sparse) {
          if (sparse->first == sparse->past) throw SegmentCorruptError("word row exceeded its term frequencies");
          auto code = ((uint64_t)pos << rows.width) | ord;
          if (narrow) {
            if (code > UINT32_MAX) throw SegmentCorruptError("word row position exceeds value-end bounds");
            narrowWords[sparse->first++] = (uint32_t)code;
          } else {
            wideWords[sparse->first++] = code;
          }
        } else if (pos < size && !rows.at(slot + (uint32_t)pos)) {
          rows.put(slot + (uint32_t)pos, ord + 1);
        } else if (!overflow(doc, wordAt(pos, ord))) {
          return false;
        }
      }
    }
    return true;
  });
  if (!scattered || context.cancelled()) return {};
  try {
    auto pollSort = [&](const auto& left, const auto& right) {
      if (!(visited++ & 4095) && context.cancelled()) throw BuildAbandoned{};
      return left < right;
    };
    size_t start = 0;
    for (auto& row : sparseRows) {
      if (!(visited++ & 4095) && context.cancelled()) return {};
      if (row.first != row.past) throw SegmentCorruptError("word row differs from its term frequencies");
      row.first = start;
      if (narrow) std::ranges::sort(std::span(narrowWords).subspan(start, row.past - start), pollSort);
      else std::ranges::sort(std::span(wideWords).subspan(start, row.past - start), pollSort);
      start = row.past;
    }
    std::ranges::sort(rows.extras, pollSort, [](const Rows::Extra& word) {
      return std::pair(word.doc, word.word);
    });
  } catch (const BuildAbandoned&) {
    return {};
  }
  if (sparseCount) {
    const auto ordinalMask = (1ULL << rows.width) - 1;
    auto forEachGap = [&](auto&& visit) {
      for (const auto& row : sparseRows) {
        int64_t previous = -1;
        for (size_t i = row.first; i < row.past; ++i) {
          if (!(visited++ & 4095) && context.cancelled()) return false;
          auto word = narrow ? narrowWords[i] : wideWords[i];
          auto pos = (int64_t)(word >> rows.width);
          auto delta = (uint32_t)(pos - previous);
          visit(row, previous == -1, (uint32_t)(word & ordinalMask), delta);
          previous = pos;
        }
      }
      return true;
    };
    auto tagOf = [](uint32_t delta) -> unsigned {
      return delta == 1 ? 0 : delta == 0 ? 1 : delta == VALUE_JUMP ? 2 : 3;
    };
    size_t gapBytes = 0, gaps = 0, longCount = 0;
    int32_t lastGap = -1;
    if (!forEachGap([&](const SparseRow& row, bool first, uint32_t, uint32_t delta) {
      longCount += first && row.past - row.first >= Rows::SPARSE;
      if (tagOf(delta) != 3) return;
      if (lastGap != row.doc) {
        ++gaps;
        lastGap = row.doc;
      }
      gapBytes += (std::bit_width(delta) + 6) / 7;
    })) return {};
    auto packedSize = packedBytes(sparseTotal, rows.width + 2);
    if (!hasRoom(numDocs + checkpoints * sizeof(uint64_t) + longCount * sizeof(Rows::LongRow)
                 + packedSize + gaps * sizeof(Rows::JumpRow) + gapBytes)) return {};
    rows.sparseLengths.resize(numDocs);
    rows.sparseOffsets.resize(checkpoints);
    rows.longRows.reserve(longCount);
    rows.sparseWords.resize(packedSize / sizeof(uint64_t));
    rows.jumpRows.reserve(gaps);
    rows.jumps.reserve(gapBytes);
    for (const auto& row : sparseRows) {
      size_t size = row.past - row.first;
      rows.sparseLengths[(size_t)row.doc] = (uint8_t)std::min<size_t>(Rows::SPARSE, size);
      if (size >= Rows::SPARSE) rows.longRows.push_back({row.doc, size});
    }
    uint64_t offset = 0;
    for (size_t i = 0; i < numDocs; ++i) {
      if (!(i & 4095) && context.cancelled()) return {};
      if (!(i % Rows::DOCS_PER_OFFSET)) rows.sparseOffsets[i / Rows::DOCS_PER_OFFSET] = offset;
      offset += rows.sparseLength((int32_t)i);
    }
    size_t slot = 0;
    if (!forEachGap([&](const SparseRow& row, bool, uint32_t ord, uint32_t delta) {
      auto tag = tagOf(delta);
      putCode(rows.sparseWords, slot++, rows.width + 2, ((uint64_t)ord << 2) | tag);
      if (tag != 3) return;
      if (rows.jumpRows.empty() || rows.jumpRows.back().doc != row.doc) {
        rows.jumpRows.push_back({row.doc, rows.jumps.size()});
      }
      while (delta >= 128) {
        rows.jumps.push_back((uint8_t)(delta | 128));
        delta >>= 7;
      }
      rows.jumps.push_back((uint8_t)delta);
    })) return {};
    std::vector<SparseRow>().swap(sparseRows);
    std::vector<uint32_t>().swap(narrowWords);
    std::vector<uint64_t>().swap(wideWords);
  }
  if (context.cancelled()) return {};
  context.shrink(*budget, Context::tableOverhead + rows.allocatedBytes());
  return context.finish(std::move(rows), std::move(*budget));
}

const WordRows* WordRowsSearch::find(const IndexReader& reader, const Segment& segment,
                                    const DecodedFieldRecord& field, double avoidedPostings) {
  auto* fields = reader.wordRows();
  if (!fields || !fields->settings().limit() || !fields->settings().eligible(field)) return nullptr;
  return search.find(*fields, reader, segment, field, std::max(0.0, avoidedPostings));
}

template class SegmentTableCache<WordRowsPolicy>;
template class SegmentTableFields<WordRowsPolicy>;
template class SegmentTableSearch<WordRowsPolicy>;

} // namespace luxir
