// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <mutex>

#include "PrefixFrequencyStats.h"
#include "Query.h"

namespace luxir {

// The documents of a segment that have a split or a row of letters, once somebody has read
// them all: the count for which it was chosen, or of a begun split the first reader who was to
// see most of them. The readers of a list share them, and so do its steps.
class PairDocs {
  std::mutex making;
  std::unique_ptr<DocSet> docs;
  std::atomic<DocSet*> made{nullptr};
  RequestMemTracker* memory = nullptr;
  size_t charged = 0;

  DocSet* publish(RequestMemTracker& tracker, std::unique_ptr<DocSet> all, size_t charge);

public:
  ~PairDocs();

  DocSet* get() const { return made.load(std::memory_order_acquire); }

  // Both return null if the request has no memory for them.
  DocSet* keep(RequestMemTracker& tracker, std::unique_ptr<DocSet> all);
  DocSet* getOrMake(RequestMemTracker& tracker, int32_t maxDoc, std::function_ref<std::unique_ptr<DocSet>()> make);
};

// The postings of a begun split.
struct PairSize {
  TermFreqStats ends = {};  // the terms that the second half begins, in all of the segment
  int32_t leftDocs = 0;
  int64_t leftPositions = 0;
};

// What a split or a row was found to have in one field, by segment.
struct CountedSplit {
  struct Segment {
    PairSize size;  // of a begun split
    PairDocs docs;
  };

  std::span<const int32_t> upper;  // documents
  std::span<Segment> segments = {};

  DocSet* docs(int32_t ord) const { return segments.empty() ? nullptr : segments[(size_t)ord].docs.get(); }
};

// The exact positional prefix reader for a split or an open quote. The
// sample ranges are individual postings blocks of the split's left term.
class PrefixPair {
public:
  struct Range {
    int32_t from, to;
  };

  // How the documents are found, for tests. AUTO keeps those that were counted, and else
  // chooses by the price.
  enum class Docs { AUTO, WINDOWS, WHOLE };
  static inline Docs docsForTests = Docs::AUTO;

  // So many positions of the left term are held at a time, or four times as many if that is all.
  static inline size_t mostPositions = 1 << 18;

  // The left term has the given size in the ranges.
  static std::unique_ptr<DocSet> read(IndexReader::Segment& segment, const DecodedFieldRecord& field,
      std::string_view left, std::string_view right, std::span<const Range> ranges, const PairSize& size);
  static Query::Weight* weight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::string_view left, std::string_view right, const CountedSplit& plan);
  static Query::Weight* phraseWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
      std::span<const PrefixUseStats::Segment> frequencies, int64_t prefixDocFreq, int32_t flags, float multiplier);
};

}  // namespace luxir
