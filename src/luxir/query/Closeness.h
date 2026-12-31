// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>

#include "luxir/query/TypedLayout.h"

namespace luxir {

namespace closeness {

inline float round(float value) {
#if defined(__has_builtin) && __has_builtin(__builtin_assoc_barrier)
  return __builtin_assoc_barrier(value);
#elif defined(__has_builtin) && __has_builtin(__arithmetic_fence)
  return __arithmetic_fence(value);
#else
  volatile float rounded = value;
  return rounded;
#endif
}

inline constexpr int64_t deviation = 7;

inline float link(float from, float to, int64_t miss = 0) {
  constexpr float gapWeight[] = {0.125f, 0.125f, 0.125f, 0.125f, 0.25f, 0.25f, 0.5f, 1.0f,
                                 0.5f, 0.25f, 0.25f, 0.125f, 0.125f, 0.125f, 0.125f};
  return round(round(round(from + to) * 0.5f) * gapWeight[miss + deviation]);
}

inline float total(float weight, float factor, float score) {
  return round(weight * round(factor * score));
}

inline float completeScore(float text, float factor, float bonus) {
  return round(factor * round(text + bonus));
}

inline float mixedScore(float text, float factor, float bonus) {
  return round(text + round(factor * bonus));
}

// Coefficients for a complete typed run, with and without value alignment.
struct Shares {
  float exact;
  float start;
  float whole;
};

struct RunShares {
  Shares single;
  Shares multiple;

  static Shares make(float exact, float start, float whole) {
    start = round(exact + start);
    return {exact, start, round(start + whole)};
  }

  RunShares(float start = 0.0f, float whole = 0.0f)
      : single(make(0.0f, start, whole)), multiple(make(1.0f, start, whole)) {}

  const Shares& forRun(bool many) const { return many ? multiple : single; }
};

} // namespace closeness

// One occurrence at a tf-1 price, from its first to its last position,
// inclusive of any gaps in a phrase.
struct ClosenessPlace {
  enum class Kind : uint8_t { LITERAL, FINISHED, BEGUN };

  int32_t first;
  int32_t last;
  float price;
  Kind kind = Kind::LITERAL;
};

struct ClosenessSlot {
  // Where the next slot stands directly behind the one before, a path can leave this one out, as
  // if nothing had been typed between them: never, only if a whole word of the next one stands
  // there, or whatever does. Not the first and the last slot of a run, nor two neighbors.
  enum class Pass : uint8_t { NEVER, FINISHED, ANY };

  std::span<const ClosenessPlace> places;  // ascending by (first, last), with ties
  TypedLayout::Word typed;
  Pass pass = Pass::NEVER;
  int32_t widest = 0;  // largest last - first in places
};

struct ClosenessValue {
  int32_t start;
  int32_t end;  // exclusive
};

struct ClosenessField {
  std::span<const ClosenessSlot> slots;    // selected path, in typed order
  std::span<const TypedLayout::Run> runs; // indexed by slots' run ordinals
  std::span<const ClosenessValue> values; // ascending, disjoint, including empty values
  float factor = 1.0f;
  closeness::RunShares shares{0.25f, 0.25f};
  // Whether a globally frequent word occurs at the given value's start.
  std::optional<std::function_ref<bool(int32_t)>> frequentLead = {};
  float weight = 1.0f;
};

struct ClosenessState {
  int32_t first;
  int32_t last;
  int64_t value;
  float price;
  float backwardPrice;
  float forward;
  float backward;
  float exact;
  float aligned[2];  // [S, S+1], after accounting for typed leading holes
  float literal[2];
};

struct ClosenessScratch {
  static constexpr size_t BANKS = 3;
  std::span<ClosenessState> states;  // so many banks, each as long as the largest slot list
  std::span<float> leads = {};       // one per value, only with multiple values and frequentLead
};

// One field and document. Every occurrence lies in one supplied value.
// Excluded slots have run -1. A missing slot stays in its run with an empty
// list, breaking links and preventing a complete run.
//
// Take the best forward or quarter-weight backward chain, or a complete run
// at the exact typed gaps. Value shares require alignment at S or at S+1
// with evidence at S. Whole also requires literals and the exclusive end,
// including typed trailing holes. Each operation rounds separately in binary32.
float fieldCloseness(const ClosenessField& field, ClosenessScratch scratch);

} // namespace luxir
