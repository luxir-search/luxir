// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <span>

#include "luxir/query/TypedLayout.h"

namespace luxir {

// One occurrence at a tf-1 price. The inclusive extent has width 0 or 1.
struct ClosenessPlace {
  enum class Kind : uint8_t { LITERAL, FINISHED, BEGUN };

  int32_t first;
  int32_t last;
  float price;
  Kind kind = Kind::LITERAL;
};

struct ClosenessSlot {
  std::span<const ClosenessPlace> places;  // ascending by (first, last), with ties
  TypedLayout::Word typed;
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
  float start = 0.25f;
  float whole = 0.25f;
  // Whether a globally frequent word occurs at the given value's start.
  std::optional<std::function_ref<bool(int32_t)>> frequentLead = {};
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
  std::span<ClosenessState> states;  // two banks, each as long as the largest slot list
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
