// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>
#include "SegmentSet.h"

namespace luxir {

// Intrinsic raw membership in one validation context.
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
    return words.empty() || (words[ord / 64] & (1ULL << (ord % 64))) != 0;
  }

  void full(std::vector<uint64_t>& words) const {
    size_t count = (segments + 63) / 64;
    if (SkipStats::enabled) SkipStats::segmentMaskWords += (int64_t)count;
    words.assign(count, UINT64_MAX);
    if (segments % 64) words.back() = (1ULL << (segments % 64)) - 1;
  }

  SegmentSet view(const std::vector<uint64_t>& words, size_t excluded) const noexcept {
    if (excluded == 0) return {};
    if (excluded == segments) return SegmentSet::empty();
    return SegmentSet(words.data(), segments);
  }

public:
  // Populated during planning only for explain or profiling.
  std::vector<std::string> reasons;

  explicit SegmentMask(size_t segments) : segments(segments) {}

  void excludeCatalog(size_t ord) {
    assert(state == State::CATALOG && includes(catalog, ord));
    if (catalog.empty()) full(catalog);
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
    if (exact.empty()) {
      if (catalog.empty()) full(exact);
      else {
        exact = catalog;
        if (SkipStats::enabled) SkipStats::segmentMaskWords += (int64_t)catalog.size();
      }
    }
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

// One occurrence's proof in the row space of its consuming weight.
struct SegmentUse {
  const SegmentMask* intrinsic;
  const SegmentUse* inherited = nullptr;
  bool awaitingFacts = false; // The local proof can settle from the term facts this weight binds.
  mutable std::optional<SegmentSet> effective = std::nullopt; // Computed on the serial binding path after settlement.

  bool settle(MemPool& pool) const {
    if (effective) return true;
    if (!ownProofFinal() || (inherited && !inherited->settle(pool))) return false;
    auto local = intrinsic ? intrinsic->consumers() : SegmentSet();
    effective = inherited ? local.intersect(pool, *inherited->effective) : local;
    return true;
  }

  bool ownProofFinal() const noexcept {
    return intrinsic ? intrinsic->proofFinal() : !awaitingFacts;
  }

  const SegmentMask* exclusion(size_t ord) const noexcept {
    for (auto* use = this; use; use = use->inherited) {
      if (use->intrinsic && !use->intrinsic->test(ord)) return use->intrinsic;
    }
    return nullptr;
  }

  bool test(size_t ord) const noexcept { return effective ? effective->test(ord) : !exclusion(ord); }

  bool settled() const noexcept {
    for (auto* use = this; use; use = use->inherited) {
      if (use->effective) return true;
      if (!use->ownProofFinal()) return false;
    }
    return true;
  }

  SegmentSet consumers(MemPool& pool) const {
    if (settle(pool)) return *effective;
    auto result = intrinsic ? intrinsic->consumers() : SegmentSet();
    for (auto* use = inherited; use && !result.none(); use = use->inherited) {
      if (use->intrinsic) result = result.intersect(pool, use->intrinsic->consumers());
    }
    return result;
  }
};

} // namespace luxir
