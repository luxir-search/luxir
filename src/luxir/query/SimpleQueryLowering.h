// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <memory_resource>
#include <span>
#include <string_view>

#include "luxir/api/luxir_types.hpp"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/SimpleQueryInput.h"
#include "luxir/schema/ValCoerce.h"

namespace luxir {

struct SimpleQueryOptions {
  // The fields unfielded (bare) clauses expand over; must be non-empty and
  // every name must resolve to a queryable field.  Scores of a field are
  // multiplied by its weight.
  std::span<const api::WeightedField> fields;
  // Arm selection by FieldType.  The schema snapshot is immutable for the
  // request lifetime.
  Schema* schema = nullptr;
  // The names field: syntax may target (empty = none); any other is just text,
  // silently.  Those with fields are checked whether typed or not.  One without
  // is a name of the schema or a pattern for them, and dead where the schema has
  // no queryable field for what is typed.
  api::map_view<std::string_view, api::Qualifier> qualifiers;
  // Clause juxtaposition AND multi-term combination within an analyzed token
  // (Lucene passes its default operator into per-token analysis the same
  // way).  Unset = OR.
  api::Match_::Operator operator_ = api::Match_::Operator::OPERATOR_UNSPECIFIED;
  // Minimum number of top-level optional USER clauses that must match.
  // Applied here, where user clauses are distinguishable from per-field
  // expansion; silently inapplicable when the top level cannot honor it
  // (that is contingent on user input, which must not cost warnings).
  int32_t min_match = 0;
  // Query-named analyzer set on every TEXT leaf (Match / PhraseQuery);
  // empty = each field's own.  Non-TEXT leaves never carry it.
  std::string_view analyzer;
  // A prefix of fewer bytes is a word (see ParseContext::minLiteralPrefix).
  int32_t min_prefix_length = 0;
  // Used only while validating DATE field:value arms. Lowering receives this
  // same whole context through ParseContext/QueryBuilder.
  CoerceContext coerceContext;
  FieldResolver* fieldResolver = nullptr;

  explicit SimpleQueryOptions(const CoerceContext& coerceContext)
    : coerceContext(coerceContext) {}
};

// How deep the queries of a result can nest, whatever was typed.  A level of the
// input is one BooleanQuery, a second where it combines runs of alternatives, and
// a third around a name that is text with the group after it.  A filter among
// alternatives takes one more, but the level it comes from then takes only one.
// What is typed at the innermost level can take four: a name that is text beside
// its phrase, the fields, a weight, and the leaf.
inline constexpr int SIMPLE_QUERY_NESTING = 3 * SIMPLE_QUERY_LEVELS + 4;

struct SimpleQueryResult {
  // nullptr = no effective clauses (empty/all-operator input): match nothing.
  const api::Query* root = nullptr;
  std::span<const api::Warning> warnings;  // arena-backed
};

// Turns search box input into an api::Query subtree in `arena`.
//
// NEVER fails on the input: every q degrades to some query that its fields can
// build, a colon token whose name is no qualifier is literal text, and
// degradations worth declaring go on the warnings list.  Bad options do fail.
//
// SCHEMA-AWARE: FieldType selects the most natural arm for each clause (a
// quoted value against an unanalyzed STRING/ID field is an exact-term Match,
// not a PhraseQuery) so the emitted tree - the one echo mode shows - is the
// honest representation.  Text stays uninterpreted: token bytes pass through,
// and analysis happens at query build like every other node.  It is analyzed
// here only to ask whether a field would refuse it, and whether it has any word:
// what has none is left out where something else is typed, as in `rock & roll`.
//
// The tree refers to q and to the names in the options, which must outlive it.
// It is spliced where the simple_query arm sat, and lowered by the same
// ProtobufQueryParser -> QueryBuilder path as every other node.
SimpleQueryResult parseSimpleQuery(std::string_view q, const SimpleQueryOptions& options,
                                   std::pmr::memory_resource& arena);

} // namespace luxir
