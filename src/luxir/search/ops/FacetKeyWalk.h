// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <memory_resource>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "FacetEmit.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/util/MemPool.h"

namespace luxir {

// A field facet page in key order, read from the term dictionaries instead of
// counting the whole domain. Terms are the facet keys in key order (string
// terms by bytes, numeric terms in their order-preserving encoding), so the
// page after a start key is the next `limit` terms, past the start, whose
// postings meet the domain at least mincount times. The walk counts only the
// terms it passes: a page costs what it skips over, not the field's
// cardinality, and a later page costs no more than the first.
//
// Segments advance together a chunk at a time. Each segment bounds the chunk
// at the term `chunk` ords past its own position, and the tightest bound
// wins, so no segment reads more than `chunk` terms a round, whichever key
// ranges the segments cover (keys that follow index order give each segment
// its own range). Every segment reads its terms inside the bounds forward,
// which a descending page then consumes from the top. Chunks double, so a
// sparse domain costs a logarithmic number of seeks. The chunk's hits are
// request memory.
//
// The walk is priced as it goes. Each term visited costs one unit, and a
// postings intersection a further docFreq / 64. Past `budget` units the walk
// stops and the caller counts the domain the ordinary way, which bounds a
// domain too sparse for the walk to about twice the ordinary cost.
class FacetKeyWalk {
  struct Segment {
    int32_t segnum;
    TermsEnum* terms;
    DomainView view;
    const DecodedFieldRecord* info;
  };

  struct Hit {
    int64_t key;
    int64_t count;
    bool accepted;
  };

  IndexReader& reader;
  MemPool& pool;
  std::vector<Segment> segments;
  double work = 0;
  RequestMemResource hitMemory;
  std::pmr::vector<Hit> hits{&hitMemory};

  int32_t countCurrent(Segment& segment) {
    if (segment.view.card == 0) return 0;
    int32_t docFreq = segment.terms->docFreq();
    if (segment.view.compCard == 0) return docFreq;
    work += (double)docFreq / 64;
    DocsOnlyEnum postings(*segment.terms);
    return countTermInDomain(segment.view, postings, docFreq);
  }

public:
  // Termless segments are skipped: they hold no key to count. So are segments
  // the domain misses, unless the page keeps zero counts (mincount 0): their
  // terms are keys of the page even where no document of the domain has them.
  FacetKeyWalk(IndexReader& reader, MemPool& pool, IndexReader::FieldSegments fields,
               std::span<const DomainHandle> domains, bool zeroCounts,
               RequestMemTracker& tracker, std::string_view detail)
      : reader(reader), pool(pool), hitMemory(tracker, detail, "facet key walk") {
    auto all = reader.segments();
    // A DomainView may point into itself (its materialized bits), so the
    // segments never move once added.
    segments.reserve(all.size());
    for (size_t segnum = 0; segnum < all.size(); segnum++) {
      const auto* info = fields.at(segnum);
      if (info == nullptr || info->terms() == nullptr || info->indexedTotals().numTerms == 0) continue;
      DocSet* domain = domains.empty() ? nullptr : domains[segnum].get(all[segnum]);
      auto* terms = pool.make<TermsEnum>(pool, all[segnum].postingsReader(), *info);
      segments.push_back({(int32_t)segnum, terms, DomainView(domain, all[segnum].maxDoc()), info});
      auto& added = segments.back();
      if (added.view.card == 0 && !zeroCounts) {
        segments.pop_back();
        continue;
      }
      if (added.view.compCard != 0 && added.view.card != 0) added.view.materializeBits(pool);
    }
  }

  double cost() const { return work; }

  // The domain's documents without the field, over every segment.
  int64_t missing(IndexReader::FieldSegments fields, std::span<const DomainHandle> domains) {
    int64_t total = 0;
    auto all = reader.segments();
    for (size_t segnum = 0; segnum < all.size(); segnum++) {
      DocSet* domain = domains.empty() ? nullptr : domains[segnum].get(all[segnum]);
      DomainView view(domain, all[segnum].maxDoc());
      const auto* info = fields.at(segnum);
      if (info == nullptr) {
        total += view.card;
      } else if (view.compCard == 0) {
        total += (int64_t)view.maxDoc - info->docsWithField;
      } else {
        view.materializeBits(pool);
        DocsReader docs(all[segnum].postingsReader(), *info);
        total += countMissingInDomain(view, docs);
      }
    }
    return total;
  }

  // One term's count in the domain, for a selected value off the page.
  int64_t countTerm(std::string_view term) {
    int64_t total = 0;
    for (auto& segment : segments) {
      if (segment.terms->seek(term)) total += countCurrent(segment);
    }
    return total;
  }

  // The page: up to `limit` keys, in page order, after the start bound.
  // Ascending pages hold keys whose term is >= `from` (unset: from the first
  // term); descending pages keys whose term is < `from` (unset: from the last).
  // keyOf(segnum, local ord, term) maps a term to its facet key, which
  // must order like the term; accept(key, term) keeps a key off the page
  // without stopping the walk. Null when the walk would cost more than
  // `budget` units (negative: no limit).
  template <typename KeyOf, typename Accept>
  std::optional<std::vector<FacetCandidate<int64_t>>> page(
      std::optional<std::string> from, bool descending, int64_t limit, int64_t minCount,
      double budget, KeyOf&& keyOf, Accept&& accept) {
    std::vector<FacetCandidate<int64_t>> out;
    if (limit == 0 || segments.empty()) return out;
    int64_t floor = std::max<int64_t>(minCount, 0);
    if (minCount < 0) floor = 1;
    int64_t chunk = std::max<int64_t>(64, limit < 0 ? 1024 : 2 * limit);
    // Ascending: [lo, hi). Descending: [lo, hi) with hi the previous lo.
    std::optional<std::string> lo, hi;
    if (descending) hi = std::move(from);
    else lo = std::move(from);
    // The term at `ord` of one segment.
    auto termAt = [](TermsEnum& terms, int64_t ord) {
      terms.seekCeil("");
      terms.seekOrd(ord);
      return std::string_view(terms.term());
    };
    // The ord of a segment's first term at or after `bound` (unset: 0, or
    // the term count when `end`).
    auto ceilOrd = [](TermsEnum& terms, const std::optional<std::string>& bound, bool end) {
      if (!bound) return end ? terms.numTerms() : (int64_t)0;
      return terms.seekCeil(*bound) ? terms.ord() : terms.numTerms();
    };
    for (;;) {
      // The bound no segment reads past `chunk` terms within: ascending the
      // smallest of the terms `chunk` ords past each segment's start,
      // descending the largest of those `chunk` ords before each one's end.
      // A segment with fewer terms left sets none.
      std::optional<std::string> bound;
      for (auto& segment : segments) {
        TermsEnum& terms = *segment.terms;
        if (descending) {
          int64_t top = ceilOrd(terms, hi, true);
          if (top - chunk <= 0) continue;
          std::string_view term = termAt(terms, top - chunk);
          if (!bound || term > *bound) bound = std::string(term);
        } else {
          int64_t bottom = ceilOrd(terms, lo, false);
          if (bottom + chunk >= terms.numTerms()) continue;
          std::string_view term = termAt(terms, bottom + chunk);
          if (!bound || term < *bound) bound = std::string(term);
        }
      }
      if (descending) lo = std::move(bound);
      else hi = std::move(bound);
      work += 64.0 * (double)segments.size();
      hits.clear();
      for (auto& segment : segments) {
        TermsEnum& terms = *segment.terms;
        if (!terms.seekCeil(lo ? std::string_view(*lo) : std::string_view())) continue;
        do {
          std::string_view term(terms.term());
          if (hi && term >= *hi) break;
          work += 1;
          int64_t count = countCurrent(segment);
          // Counts sum across segments before mincount applies.
          if (count > 0 || floor == 0) {
            int64_t key = keyOf(segment.segnum, terms.ord(), term);
            hits.push_back({key, count, accept(key, term)});
          }
          if (budget >= 0 && work > budget) return std::nullopt;
        } while (terms.nextTerm());
      }
      std::sort(hits.begin(), hits.end(), [&](const Hit& a, const Hit& b) {
        return descending ? a.key > b.key : a.key < b.key;
      });
      for (size_t i = 0; i < hits.size();) {
        Hit merged = hits[i];
        size_t j = i + 1;
        for (; j < hits.size() && hits[j].key == merged.key; j++) merged.count += hits[j].count;
        i = j;
        if (!merged.accepted || merged.count < floor) continue;
        out.push_back({merged.key, merged.count, {}});
        if ((int64_t)out.size() == limit) return out;
      }
      if (descending ? !lo : !hi) return out;
      if (descending) hi = std::move(lo);
      else lo = std::move(hi);
      if (chunk < (int64_t)1 << 40) chunk *= 2;
    }
  }
};

} // namespace luxir
