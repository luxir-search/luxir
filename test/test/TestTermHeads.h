// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <ranges>
#include <string_view>
#include <utility>
#include <vector>

#include "luxir/reader/TermHeads.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/server/LuxirNode.h"
#include "test/LuxirTest.h"

namespace luxir::test {

// The table of some terms in order.
template <class Terms>
std::vector<char> buildTermHeads(const Terms& terms) {
  TermHeads::Counter counted;
  for (std::string_view term : terms) counted.add(term);
  TermHeads::Builder builder(counted);
  for (std::string_view term : terms) builder.add(term);
  return builder.finish();
}

// The table of a dictionary, in the simplest way.
inline std::vector<char> buildTermHeads(TermsEnum& te) {
  return buildTermHeads(std::views::iota((int64_t)0, te.numTerms()) | std::views::transform([&](int64_t ord) {
    te.seekOrd(ord);
    return (std::string_view)te.term();
  }));
}

// Calls fn with every segment and field that has a dictionary.
template <class Fn>
void forEachDictionary(IndexReader& reader, Fn&& fn) {
  for (auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    for (int32_t i = 0; i < postings.numFields(); i++) {
      auto* field = postings.fieldInfo(i);
      if (field->terms()) fn(segment, *field);
    }
  }
}

// Lookups in the node's segments use tables from the first term on, for as long
// as this lives, and no limit on their memory. build() makes them all.
struct SmallTermHeads {
  TermHeadsCache& cache = LuxirTest::luxirNode->getTermHeads();
  const int32_t minTerms = std::exchange(cache.minTerms, 0);
  const uint64_t maxBytes = cache.stats().maxBytes;

  SmallTermHeads() { cache.setMaxBytes(TermHeadsCache::UNLIMITED); }
  ~SmallTermHeads() {
    cache.minTerms = minTerms;
    cache.setMaxBytes(maxBytes);
  }
  // Tables come with a second search.
  void build(IndexReader& reader) {
    for (int i = 0; i < 2; i++) {
      TermHeadsSearch search;
      forEachDictionary(reader, [&](const Segment& segment, const DecodedFieldRecord& field) {
        MemPool pool;
        TermsEnum te(pool, segment.postingsReader(), field);
        search.find(reader, segment, field, te, SimilarPattern("abcde", 2));
      });
    }
    cache.waitIdle();
  }
};

} // namespace luxir::test
