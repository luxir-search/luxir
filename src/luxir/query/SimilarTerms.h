// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstring>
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
  std::string_view term;
  int edits;
  Similarity::TermStats stats;  // Summed over the segments added so far.
};

// Merges the similar terms of a reader's segments by term bytes. A segment
// adds all of its matches, so the counts are exact, and any choice of the best
// ones comes after the last segment.
class SimilarTerms {
  MemPool& pool;  // Holds the term bytes.
  boost::unordered_flat_map<std::string_view, uint32_t, PackedTermHash, PackedTermEqual> index;
  std::vector<SimilarTerm> terms;

public:
  explicit SimilarTerms(MemPool& pool) : pool(pool) {}

  // Adds one segment's range (see visitSimilar) and returns its summed docFreq.
  int64_t add(TermsEnum& te, const SimilarRange& range) {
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
        terms.push_back({term, range.edits, {}});
      }
      auto& stats = terms[found->second].stats;
      int32_t docFreq = te.docFreq();
      stats.docFreq += docFreq;
      stats.totalTermFreq += te.totalTermFreq();
      docFreqs += docFreq;
    }
    return docFreqs;
  }

  // In no useful order.
  std::span<const SimilarTerm> all() const { return terms; }

  static bool better(const SimilarTerm& a, const SimilarTerm& b) {
    if (a.edits != b.edits) return a.edits < b.edits;
    if (a.stats.docFreq != b.stats.docFreq) return a.stats.docFreq > b.stats.docFreq;
    return a.term < b.term;
  }

  // The closest terms, the most frequent first at the same distance. Call it
  // after the last segment. Reorders all().
  std::span<const SimilarTerm> best(size_t count) {
    count = std::min(count, terms.size());
    std::partial_sort(terms.begin(), terms.begin() + (ptrdiff_t)count, terms.end(), better);
    index.clear();
    return std::span(terms).first(count);
  }
};

} // namespace luxir
