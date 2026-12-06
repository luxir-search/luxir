// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/value/AggregateExpr.h"

namespace luxir {

class RequestMemTracker;

// Term hashes by global ordinal (XXH3 of the term bytes) for one string
// column, shared by every cardinality_state bucket of an op in one request:
// each distinct term is looked up and hashed at most once per request rather
// than once per bucket. The table (8 bytes per ordinal) is allocated on the
// first conversion and charged to the request memory tracker until the op is
// destroyed with the request; when the charge is refused, conversions look
// terms up directly instead. Filled
// lazily, or in one sequential pass over each segment's dictionary once a
// conversion covers enough of the ordinal space.
class AggregateTermHashCache {
public:
  struct Table;

  AggregateTermHashCache(RequestMemTracker& tracker, std::string detail);
  ~AggregateTermHashCache();

  // Null when the table is unavailable for `source`.
  std::shared_ptr<Table> table(const AggregateOrdinalSource& source);

private:
  RequestMemTracker& tracker;
  std::string detail;
  std::mutex mutex;
  std::shared_ptr<Table> current;
  bool unavailable = false;
};

// Mergeable sketch states: percentile_state and cardinality_state return the
// serialized t-digest and distinct-count sketch (util/SketchState.h) instead
// of a number. They live in their own translation unit so their template
// instances do not take the inlining budget of the registry's accumulate
// loops.
ResolvedAggregate resolvePercentileState(
    const ValueNode* input, std::span<AggregateConstant> arguments);
ResolvedAggregate resolveCardinalityState(
    const ValueNode* input, std::span<AggregateConstant> arguments);
AggregateConstant canonicalPercentileStateArgument(
    std::span<const AggregateConstant> arguments, uint8_t index);

// Shared argument checks; each throws std::runtime_error naming `function`.
void requireNumericInput(const ValueNode* input, std::string_view function);
void validateCardinality(const ValueNode* input, std::span<const AggregateConstant> arguments,
                         std::string_view function);

// Merges of serialized states passed in a $var: percentile_merge($s, p),
// cardinality_merge($s), percentile_merge_state($s), and
// cardinality_merge_state($s). They read no documents: the parser merges the
// states once and the call is a constant of the bucket expression.
struct StateMergeFunction {
  enum class Kind : uint8_t { PERCENTILE, CARDINALITY, PERCENTILE_STATE, CARDINALITY_STATE };

  std::string_view name;
  uint8_t minArguments = 1;
  uint8_t maxArguments = 1;
  Kind kind = Kind::PERCENTILE;
};

const StateMergeFunction* findStateMerge(std::string_view name);

// Appends the states a $var holds: bytes, base64 strings, nulls (skipped), or
// an array of them. Decoded bytes live in `arena`. Throws std::runtime_error.
void collectStates(const api::Val& value, std::pmr::memory_resource& arena,
                   std::vector<std::string_view>& states);

// Validates and merges `states`, then reads the function's result; BYTES
// results live in `arena`, and the merge's working memory comes from
// `scratch`. Throws std::runtime_error on a malformed state, states of
// different value domains, or a bad argument.
BucketScalar mergeStates(const StateMergeFunction& function,
                         std::span<const std::string_view> states,
                         std::span<const AggregateConstant> arguments,
                         std::pmr::memory_resource& arena,
                         std::pmr::memory_resource& scratch);

} // namespace luxir
