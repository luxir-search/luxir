// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <unordered_map>

#include "Query.h"

namespace luxir {

// The postings, identities and query coordinates consumed by a positional matcher.
// Union slots supply their own cursors.
struct PositionalSlots {
  std::span<CachedTermInfo* const> facts;
  std::span<const std::string_view> keys;
  std::span<const int32_t> positions;
};

class PositionalCover {
  // By segment. Null where the words are read as they are, &absent where a pair proves no match.
  std::span<const PositionalSlots*> overrides;
  ExecutionProfileRun* profile = nullptr;

  void profileSlots(Query::Context& context, CachedFieldInfo& field, size_t segment,
                    std::span<const std::string_view> words, std::span<const size_t> chosen, bool missing);
  void select(Query::Context& context, CachedFieldInfo& field, const PositionalSlots& words, SegmentSet parts,
              std::span<const CommonGramLookup* const> pairs, std::pmr::memory_resource* memory);
  using PairFields = std::pmr::unordered_map<CachedTermInfo*, CachedFieldInfo*>;
  void bindStreams(Query::Context& context, const Query& owner, CachedFieldInfo& field, const PositionalSlots& words,
                   bool scored, const CommonGramLookup* exactPair, std::span<const int32_t> upper,
                   const PairFields* pairs);

public:
  static inline const PositionalSlots absent{};

  // Resolve the distinct pair statistics before selecting the positional layout.
  void plan(Query::Context& context, CachedFieldInfo& field, const PositionalSlots& words, CachedFieldInfo* grams,
            bool residentOnly = false, const Query* owner = nullptr, bool scored = false,
            std::span<const int32_t> upper = {});

  void bindPairStreams(Query::Context& context, const Query& owner, CachedFieldInfo& field, const PositionalSlots& words,
                       bool scored, const CommonGramLookup& pair) {
    bindStreams(context, owner, field, words, scored, &pair, {}, nullptr);
  }

  void profilePair(Query::Context& context, CachedFieldInfo& field,
                   std::span<const std::string_view> words, const CommonGramLookup& pair);

  void noteUse(size_t segment) const noexcept {
    if (!profile) return;
    auto& piece = profile->pieces[segment];
    // The plan filled the note on the planning thread. More than one
    // execution consumer can use the same weight in this segment.
    if (!piece.details.empty()) std::atomic_ref<bool>(piece.complete).store(true, std::memory_order_relaxed);
  }

  const PositionalSlots& slotsFor(const PositionalSlots& words, size_t segment) const {
    if (!overrides.empty() && overrides[segment]) return *overrides[segment];
    return words;
  }
};

}  // namespace luxir
