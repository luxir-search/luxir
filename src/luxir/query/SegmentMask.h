// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "SegmentSet.h"

namespace luxir {

// Raw membership of one root in its validation context.
class SegmentMask {
  enum class State { CATALOG, EXACT, FINAL };

  std::vector<uint64_t> catalog;
  std::vector<uint64_t> exact; // Copy on the first exact exclusion.
  size_t segments;
  size_t catalogExcluded = 0;
  size_t excludedCount = 0;
  State state = State::CATALOG;

  bool includes(const std::vector<uint64_t>& words, size_t ord) const noexcept {
    assert(ord < segments);
    return (words[ord / 64] & (1ULL << (ord % 64))) != 0;
  }

  SegmentSet view(const std::vector<uint64_t>& words, size_t excluded) const noexcept {
    if (excluded == 0) return {};
    if (excluded == segments) return SegmentSet::empty();
    return SegmentSet(words.data(), segments);
  }

public:
  // Populated during planning only for explain or profiling.
  std::vector<std::string> reasons;

  explicit SegmentMask(size_t segments) : catalog((segments + 63) / 64, UINT64_MAX), segments(segments) {
    if (segments % 64) catalog.back() = (1ULL << (segments % 64)) - 1;
  }

  void excludeCatalog(size_t ord) noexcept {
    assert(state == State::CATALOG && includes(catalog, ord));
    catalog[ord / 64] &= ~(1ULL << (ord % 64));
    ++excludedCount;
  }

  void finishCatalog() noexcept {
    assert(state == State::CATALOG);
    catalogExcluded = excludedCount;
    state = State::EXACT;
  }

  void excludeExact(size_t ord) {
    assert(state == State::EXACT && test(ord));
    if (exact.empty()) exact = catalog;
    exact[ord / 64] &= ~(1ULL << (ord % 64));
    ++excludedCount;
  }

  void finishProof() noexcept {
    assert(state == State::EXACT);
    state = State::FINAL;
  }

  // Both views remain immutable once lent. An open proof lends the catalog view.
  SegmentSet consumers() const noexcept {
    assert(state != State::CATALOG);
    if (hasExactExclusions() && proofFinal()) return view(exact, excludedCount);
    return view(catalog, catalogExcluded);
  }

  bool test(size_t ord) const noexcept { return includes(exact.empty() ? catalog : exact, ord); }
  bool excludedExactly(size_t ord) const noexcept {
    return hasExactExclusions() && includes(catalog, ord) && !includes(exact, ord);
  }
  bool proofFinal() const noexcept { return state == State::FINAL; }
  bool hasExactExclusions() const noexcept { return !exact.empty(); }
  bool catalogRestricted() const noexcept { return catalogExcluded != 0; }
  bool prunesAny() const noexcept { return excludedCount != 0; }
  bool none() const noexcept { return segments != 0 && excludedCount == segments; }
};

} // namespace luxir
