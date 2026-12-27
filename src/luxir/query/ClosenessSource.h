// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <string_view>

#include "luxir/query/Closeness.h"
#include "luxir/search/IndexReader.h"

namespace luxir {

struct CachedTermInfo;
class RequestMemTracker;
class WordRowsSearch;

// An admitted indexed label. A split has a second term, and a row of three letters one
// between the two; a begun split takes the right term from the beginning. A corrected
// union uses words.
struct ClosenessLabel {
  enum class Shape : uint8_t { TERM, PREFIX, TERMS, SPLIT, BEGUN_SPLIT };
  using Kind = ClosenessPlace::Kind;

  struct Kinds {
    std::optional<Kind> exact;
    std::optional<Kind> completion;

    std::optional<Kind> at(bool whole) const { return whole ? exact : completion; }
  };

  Shape shape = Shape::TERM;
  std::string_view term;
  std::string_view second;
  std::span<const std::string_view> words;
  CachedTermInfo* firstTerm = nullptr;
  CachedTermInfo* secondTerm = nullptr;
  bool literal = false;       // the exact spelling, allowing for a join or split
  bool corrected = false;     // corrected prefixes have no exact/finished member
  std::string_view middle = {};

  Kinds kinds(bool begun) const {
    const auto whole = literal ? Kind::LITERAL : Kind::FINISHED;
    if (shape == Shape::TERM) return {whole, {}};
    if (shape == Shape::SPLIT) return {whole, {}};
    return {shape == Shape::TERMS || corrected ? std::nullopt : std::optional(whole),
            begun ? std::optional(Kind::BEGUN) : std::nullopt};
  }

  std::optional<Kind> matchedKind(bool begun, bool exact) const {
    auto possible = kinds(begun);
    // A begun split's text match verifies adjacency but does not identify
    // whether the right word is exact. Its positions can still prove that.
    if (shape == Shape::BEGUN_SPLIT && !possible.completion) return possible.exact;
    return possible.at(exact);
  }
};

struct PricedClosenessLabel {
  const ClosenessLabel* label;
  float price;  // at tf 1, before the reading factor and exact-completion bonus
};

// One field and segment in one scorer. Batches and their requested rows go
// forward in docid order; the last row can be used again. A batch can name
// docs for which no positions will eventually be requested.
//
// Routes provide the same absolute, inclusive extents, preserving stacks
// (including different kinds at one extent), stop-word holes and gaps between
// values. Splits contribute every adjacent pair, or row of three. The slot is
// sorted by (first,last). The separate [S,E) list includes empty values when
// covered. Without ends, one open interval represents the field, whose
// indexed value gaps still prevent cross-value links. A lead probe checks for
// any globally frequent token exactly at S, in that value, on this row.
class ClosenessSource {
public:
  enum class Route { AUTO, CURSORS, MASKED, ROWS };
  static inline Route routeForTests = Route::AUTO;
  using Places = std::vector<ClosenessPlace, MemPool::allocator<ClosenessPlace>>;

  // The source may read ahead, but the norm and interval probes use this batch.
  virtual void batch(std::span<const int32_t> candidates, bool competitive) = 0;
  // Temporarily borrow the parent batch across several pricing sub-batches.
  // The array stays immutable until detached.
  virtual void candidateBatch(std::span<const int32_t> candidates) = 0;
  // Fills exact E for this batch when every row has one value starting at 0.
  virtual bool singleEnds(std::span<int32_t> ends) = 0;
  virtual void row(int32_t doc) = 0;
  virtual std::span<const ClosenessValue> intervals() = 0;
  virtual void slot(std::span<const PricedClosenessLabel> labels, Places& out) = 0;
  virtual bool frequentLead(int32_t start) = 0;
};

// An optional stable superset of rows in which this label can contribute
// proximity. A request outside the superset still gets its exact positions.
using ClosenessMask = std::function<std::span<const int32_t>(const ClosenessLabel& label, int64_t candidateBudget)>;
// Returns the covered end, or from if a dense walk costs less.
using ClosenessRangeMask = std::function<int32_t(int32_t from, int32_t to, std::pmr::vector<int32_t>&)>;

ClosenessSource* postingClosenessSource(MemPool& pool,
    const IndexReader& reader, IndexReader::Segment& segment, const DecodedFieldRecord& field,
    bool ends, bool begun, bool hasBegun, const IndexReader::FrequentWords* frequent,
    int64_t candidates, WordRowsSearch& rows, double savedPostings, RequestMemTracker& memory,
    ClosenessMask mask, ClosenessRangeMask rangeMask);

} // namespace luxir
