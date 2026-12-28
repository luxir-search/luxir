// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <span>

#include "luxir/reader/WordOccurrence.h"
#include "luxir/search/SegmentTableCache.h"

namespace luxir {

// A segment's raw postings transposed by document and position. A row never
// consults its segment. For marked fields the ends independently locate an
// occurrence's value. Unmarked fields retain the coordinates without inferring
// boundaries from holes.
class WordRows {
  friend struct WordRowsPolicy;
  static constexpr uint8_t SPARSE = 255;
  static constexpr size_t DOCS_PER_OFFSET = 16;

  struct LongRow {
    int32_t doc;
    size_t words;
  };
  struct JumpRow {
    int32_t doc;
    size_t first;
  };
  struct Extra {
    int32_t doc;
    uint64_t word;  // (absolute position << 32) | ordinal
  };

  std::vector<uint8_t> lengths;
  std::vector<uint64_t> offsets;
  std::vector<uint64_t> packed;
  std::vector<uint8_t> sparseLengths;
  std::vector<uint64_t> sparseOffsets;
  std::vector<LongRow> longRows;
  std::vector<uint64_t> sparseWords;
  std::vector<JumpRow> jumpRows;
  std::vector<uint8_t> jumps;
  std::vector<Extra> extras;
  uint8_t width = 0;

  uint64_t atDoc(int32_t doc) const;
  uint32_t at(uint64_t slot) const;
  void put(uint64_t slot, uint32_t code);
  size_t sparseLength(int32_t doc) const;
  uint64_t sparseOffset(int32_t doc) const;
  std::span<const Extra> extraWords(int32_t doc) const;
  uint64_t allocatedBytes() const;

public:
  // Upper bound for the caller's span. Stacks count separately. May include
  // holes in a short row; read() returns only words in (position, ordinal) order.
  size_t capacity(int32_t doc) const;
  std::span<WordOccurrence> read(int32_t doc, std::span<WordOccurrence> into) const;
};

struct WordRowsPolicy {
  struct Settings {
    bool eligible(const DecodedFieldRecord& field) const {
      return FieldType::storage(field.type) == FieldType::Storage::TEXT
          && FieldType::hasPositions(field.flags) && field.norms() && field.terms()
          && field.indexedTotals().numTerms > 0 && field.indexedTotals().numTerms <= UINT32_MAX;
    }
  };

  using Data = WordRows;
  using BuildInfo = SegmentTableSize;
  static constexpr MetricStage stage = MetricStage::WORD_ROWS_BUILD;
  static constexpr std::string_view limitOption = "search.word-rows-max-bytes";

  static double work(const DecodedFieldRecord& field) { return field.docsWithField; }
  static double buildCost(const DecodedFieldRecord& field) { return (double)field.indexedTotals().sumTotalTermFreq; }
  static double avoided(double postings, double) { return postings; }
  static double admissionWork(double misses, double) { return misses; }
  static bool paysFor(double lost, double saving) { return lost < saving || lost == 0; }
  // The largest table, and the most memory for its build, by the lengths of the documents. Holes that no
  // value end tells and words at one position can take more. Empty if cancelled.
  static std::optional<SegmentTableSize> measure(PostingsReader&, const DecodedFieldRecord&,
                                                 std::function_ref<bool()> cancelled);
  static auto build(SegmentTableCache<WordRowsPolicy>::BuildContext&, PostingsReader&,
                    const DecodedFieldRecord&, int64_t width)
      -> SegmentTableCache<WordRowsPolicy>::BuildContext::Result;

private:
  static bool visitLengths(PostingsReader&, const DecodedFieldRecord&, std::function_ref<bool()> cancelled,
                           auto&& visit);
};

extern template class SegmentTableCache<WordRowsPolicy>;
extern template class SegmentTableFields<WordRowsPolicy>;
extern template class SegmentTableSearch<WordRowsPolicy>;

class WordRowsCache : public SegmentTableCache<WordRowsPolicy> {
public:
  using SegmentTableCache::SegmentTableCache;
};

class WordRowsFields : public SegmentTableFields<WordRowsPolicy> {
public:
  using SegmentTableFields::SegmentTableFields;
};

class WordRowsSearch {
  SegmentTableSearch<WordRowsPolicy> search;

public:
  // Pass the estimated postings visits this probe would save. Demand is
  // counted once per segment/request. Returned rows stay pinned by this search.
  const WordRows* find(const IndexReader&, const Segment&, const DecodedFieldRecord&,
                       double avoidedPostings);
};

} // namespace luxir
