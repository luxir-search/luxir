// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <string_view>

#include "Query.h"

namespace luxir {

class ReadDeclarer;

// What a document lacks of the typed words, and how far the others are from what was
// typed: words that relaxing left out, changed letters, and splits, joins and marks.
// Fewer are better, in this order.
enum class MatchKey : uint8_t { MISSING, TYPOS, SPACING };

// As a sort, an expression or a list of fields calls them.
constexpr std::array<std::string_view, 3> MATCH_KEY_NAMES{"_missing_", "_typos_", "_spacing_"};
constexpr std::string_view nameOf(MatchKey key) { return MATCH_KEY_NAMES[(size_t)key]; }
constexpr std::optional<MatchKey> matchKeyNamed(std::string_view name) {
  for (size_t k = 0; k < MATCH_KEY_NAMES.size(); k++) if (name == MATCH_KEY_NAMES[k]) return (MatchKey)k;
  return std::nullopt;
}

// The three counts in one number, which compares and adds up like them.
struct MatchCost {
  static constexpr int BITS = 20;
  static constexpr int64_t NO_WAY = 1LL << 61;  // the document does not match

  static constexpr int shift(MatchKey key) { return BITS * (2 - (int)key); }
  static constexpr int64_t of(MatchKey key, int64_t count) { return count << shift(key); }
  static constexpr int64_t mask(MatchKey key) { return (key == MatchKey::MISSING ? -1 : (1LL << BITS) - 1) << shift(key); }
  static constexpr int64_t get(int64_t cost, MatchKey key) { return cost >> shift(key) & ((1 << BITS) - 1); }
};

// A part of a typed query that decides which documents match. What only ranks is not
// in it.
struct TypedPart {
  enum class Kind : uint8_t {
    WORDS,    // a TypoQuery
    OTHER,    // a query in which nothing can differ, so matching costs nothing
    WITHOUT,  // the same, but it must not match
    ALL,      // of the parts
    SOME,     // the cheapest of the parts, as many as atLeast says
    ROWS,     // the only part, in the cheapest of the rows under a document
  };

  Kind kind = Kind::OTHER;
  bool optional = false;  // WORDS: a document can lack all of them
  int32_t atLeast = 0;
  Query* query = nullptr;  // of a leaf, and the ToParentQuery of ROWS
  std::span<const TypedPart> parts = {};

  static TypedPart of(MemPool& pool, Query& query);

  bool hasWords() const;
};

// Counts what documents have of typed words. All counts of a document describe the same
// way to find them in it: the cheapest one with which it matches. So they do not depend
// on scores, nor on what is asked for. Its weights and cursors are its own.
class MatchCounts {
public:
  IndexReader& view;

  struct Range {
    int64_t least = 0;
    int64_t most = 0;

    bool constant() const { return least == most; }
    bool operator==(const Range&) const = default;
  };
  using Ranges = std::array<Range, 3>;  // by key

  class Reader {
  public:
    // Documents ascend, also from one call to the next.
    virtual void read(std::span<const int32_t> docs, std::span<int64_t> costs) = 0;
  };

  // `matched`: only documents that match the typed query are asked for. Others lack all of
  // its words, and have nothing changed.
  explicit MatchCounts(IndexReader& view) : view(view) {}
  static const MatchCounts& make(Query::Context& context, const TypedPart& typed, bool matched);
  static void declareReads(ReadDeclarer& reads, Query::PlanningContext& planning, const TypedPart& typed, bool matched);

  // Between which numbers the counts of any document are.
  virtual const Ranges& ranges() const = 0;
  // Counts behind `finest` stay 0, which can save reading.
  virtual Reader& reader(MemPool& pool, IndexReader::Segment& segment, MatchKey finest,
                         const Query::Demand& demand = {}) const = 0;
};

// Reads the counts of documents that may be before those of the call before. That opens the
// segment again, so it should be rare.
class MatchCursor {
  const MatchCounts& counts;
  MatchKey finest;
  MemPool pool;
  MemPool::save_point empty = pool.getSavePoint();
  int32_t segment = -1;
  int32_t last = -1;
  MatchCounts::Reader* reader = nullptr;

public:
  MatchCursor(const MatchCounts& counts, MatchKey finest) : counts(counts), finest(finest) {}

  const MatchCounts& getCounts() const { return counts; }

  void setSegment(int32_t segment);
  // The documents of one call ascend.
  void read(std::span<const int32_t> docs, std::span<int64_t> costs);
};

} // namespace luxir
