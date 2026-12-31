// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <cstring>
#include <functional>
#include <span>
#include <stdint.h>
#include <string_view>
#include <vector>

#include <boost/unordered/unordered_flat_map.hpp>

#include "luxir/reader/SimilarRanges.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/Similarity.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/StrRef.h"

namespace luxir {

struct SimilarTerm {
  static constexpr int NO_EDITS = SimilarPattern::MAX_EDITS + 1;

  std::string_view term;
  int edits;
  int beginningEdits = NO_EDITS;
  std::span<Similarity::TermStats> stats;  // By field, summed over the segments added so far.
  std::span<int64_t> liveLower = {};  // By field, only for readers with deletes.

  // Documents in the field that has the term in most.
  int64_t count() const {
    int64_t most = 0;
    for (const auto& field : stats) most = std::max(most, field.docFreq);
    return most;
  }

  int64_t leastLive() const { return liveLower.empty() ? count() : std::ranges::max(liveLower); }

  bool asBeginning() const { return beginningEdits < edits; }
  int cheapestEdits() const { return std::min(edits, beginningEdits); }
};

// Merges the similar terms of a reader's segments, and of the fields searched
// together, by term bytes. A segment adds all of its matches, so the counts are
// exact, and any choice of the best ones comes after the last segment.
class SimilarTerms {
  MemPool& pool;  // Holds the term bytes and the statistics.
  size_t fields;
  bool hasDeletes;
  boost::unordered_flat_map<std::string_view, uint32_t, PackedTermHash, PackedTermEqual> index;
  std::vector<SimilarTerm> terms;

public:
  explicit SimilarTerms(MemPool& pool, size_t fields = 1, bool hasDeletes = false)
      : pool(pool), fields(fields), hasDeletes(hasDeletes) {}

  // Adds one segment's range (see visitSimilar) and returns its summed docFreq. If terms are
  // found by how they begin, `whole` can tell the edits of all of one. Otherwise what is similar
  // as a whole was added before.
  template<bool Beginning = false>
  int64_t add(TermsEnum& te, const SimilarRange& range, size_t field = 0, int32_t deletes = 0,
              const std::function_ref<int(std::string_view)>* whole = nullptr) {
    int64_t docFreqs = 0;
    te.seekOrd(range.lo);
    for (int64_t ord = range.lo; ord < range.hi; ord++) {
      if (ord != range.lo) te.nextTerm();
      auto bytes = (std::string_view)te.term();
      auto found = index.find(bytes);
      if (found == index.end()) {
        char* copy = pool.alloc(bytes.size());
        if (!bytes.empty()) memcpy(copy, bytes.data(), bytes.size());
        std::string_view term(copy, bytes.size());
        found = index.emplace(term, (uint32_t)terms.size()).first;
        terms.push_back({term, !Beginning ? range.edits : whole ? (*whole)(term) : SimilarTerm::NO_EDITS, SimilarTerm::NO_EDITS,
                         pool.make_span_zeroed<Similarity::TermStats>(fields),
                         hasDeletes ? pool.make_span_zeroed<int64_t>(fields) : std::span<int64_t>()});
      }
      auto& term = terms[found->second];
      if constexpr (Beginning) {
        term.beginningEdits = range.edits;
        // The whole search already visited every field and segment for this term.
        if (!whole && term.edits != SimilarTerm::NO_EDITS) continue;
      }
      auto& stats = term.stats[field];
      int32_t docFreq = te.docFreq();
      if (hasDeletes) term.liveLower[field] += std::max(0, docFreq - deletes);
      stats.docFreq += docFreq;
      stats.totalTermFreq += te.totalTermFreq();
      docFreqs += docFreq;
    }
    return docFreqs;
  }

  // In no useful order.
  std::span<const SimilarTerm> all() const { return terms; }
  std::span<SimilarTerm> all() { return terms; }

  // Null if no segment had the term. Not after best().
  const SimilarTerm* find(std::string_view term) const {
    assert(index.size() == terms.size());
    auto found = index.find(term);
    return found == index.end() ? nullptr : &terms[found->second];
  }

  void clear() {
    index.clear();
    terms.clear();
  }

  static bool better(const SimilarTerm& a, const SimilarTerm& b) {
    if (a.cheapestEdits() != b.cheapestEdits()) return a.cheapestEdits() < b.cheapestEdits();
    int64_t aCount = a.count();
    int64_t bCount = b.count();
    if (aCount != bCount) return aCount > bCount;
    return a.term < b.term;
  }

  // The closest terms, the most frequent first at the same distance. Call it
  // after the last segment. Reorders all().
  std::span<SimilarTerm> best(size_t count) {
    count = std::min(count, terms.size());
    std::partial_sort(terms.begin(), terms.begin() + (ptrdiff_t)count, terms.end(), better);
    index.clear();
    return std::span(terms).first(count);
  }
};

} // namespace luxir
