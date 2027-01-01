// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <memory_resource>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "luxir/api/luxir_types.hpp"
#include "luxir/query/FieldResolver.h"
#include "luxir/query/SimpleQueryInput.h"
#include "luxir/query/Spellings.h"
#include "luxir/query/TypedProximity.h"
#include "luxir/query/TypedText.h"
#include "luxir/schema/ValCoerce.h"

namespace luxir {

struct NearestTerms;

struct MultiTermLimits;
struct TypedLayout;

struct SimpleQueryOptions {
  // The query of the request, as errors call it.
  std::string_view query = "simple_query";
  // The fields unfielded (bare) clauses expand over; must be non-empty and
  // every name must resolve to a queryable field.  Scores of a field are
  // multiplied by its weight.
  std::span<const api::SimpleField> fields;
  std::span<const api::InstantField> instantFields;
  std::optional<size_t> caret;  // byte offset, for a search box with completion on
  std::optional<size_t> valuePosition;  // the box's caret even with completion off
  std::optional<size_t> facetCaret;  // replace the named value here with truth
  bool caretAsBeginning = false;  // give a plain filter value at the caret its beginning reading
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
  // The fields of a list without any weight count 1, 1/3, 1/5 and so on, instead
  // of the same.
  bool weighByOrder = false;
  // Used only while validating DATE field:value arms. Lowering receives this
  // same whole context through ParseContext/QueryBuilder.
  CoerceContext coerceContext;
  FieldResolver* fieldResolver = nullptr;
  // How plain words are looked up together (see TypedText).  Unset = each on its
  // own, as it is typed.
  std::optional<TypedWords::Rules> words;
  std::string factorOrderError;  // for a name with both letter corrections and spacing
  bool noEditAtCaret = false;  // the letters of the word at the caret stay, in every field
  std::optional<std::span<const std::string_view>> optionalBetween;  // see TypedWords::Place::between
  std::optional<FieldTypoOptions> fieldTypos;
  const Synonyms* synonyms = nullptr;
  // A clause scores best + tie * (sum - best) over its fields.
  float tie = 1.0f;
  // See SimpleQuerySyntax.
  bool searchBox = false;
  bool excluded = false;  // the box as a whole is used as an exclusion
  bool hasPopularity = false;
  std::optional<TypedProximity> proximity;
  IndexReader* reader = nullptr;
  bool captureLayout = false;  // internal scoring geometry, also available in resolved explain
  const MultiTermLimits* multiTermLimits = nullptr;

  explicit SimpleQueryOptions(const CoerceContext& coerceContext)
    : coerceContext(coerceContext) {}
};

struct SimpleQueryClauses;
struct SimpleQueryWords;
struct SimpleQueryQuote;
struct SimpleQueryReadings;

// A query of the input: what one unit searches for, over all of its fields,
// words that are looked up together, or a list of clauses.  Empty, it says
// nothing.
struct SimpleQueryNode {
  const api::Query* unit = nullptr;
  const SimpleQueryClauses* clauses = nullptr;
  const SimpleQueryWords* words = nullptr;
  const SimpleQueryQuote* quote = nullptr;
  const SimpleQueryReadings* readings = nullptr;
  // The nested path where one row has to match a unit or words in all their
  // fields together.  Names in the unit are relative to it.
  std::optional<std::string_view> path = {};

  explicit operator bool() const { return unit || clauses || words || quote || readings; }
};

struct SimpleQueryReadings {
  const api::Query* exact;
  const api::Query* otherCase;
  const api::Query* beginning;
  std::span<const SimpleQueryNearestField> nearest;
  size_t value;  // in the typed values of this box
  bool limitedBeginning;
  bool beginningFirst;
  const FirstFoundReading* nearestReading = nullptr;
};

struct GreedyQualifierField {
  const ResolvedFieldHandle* target;
  std::string_view term;
  bool caseless;
  bool prefix;
};

struct GreedyQualifierCut {
  std::span<const GreedyQualifierField> fields;
  std::string_view text;
  size_t after;
  size_t end;
  bool whole;
  bool caretBeginning;
  bool caretWord;  // This whole cut ends at the word that carries the caret.
};

struct GreedyQualifierRun {
  std::string_view name;
  std::string_view head;
  size_t first;
  std::vector<GreedyQualifierCut> cuts;
  std::optional<size_t> chosen;
  bool beginning = false;
  bool correctable = false;
  std::span<const SimpleQueryNearestField> nearest{};
  const FirstFoundReading* reading = nullptr;
};

struct GreedyNearestEnd {
  SimpleQueryNearestField pattern;
  size_t cut;
  bool eligible;
  const NearestTerms* hit = nullptr;
};

struct GreedyNearestField {
  const ResolvedFieldHandle* target;
  std::string_view first;
  std::pair<int, int> lengths;
  std::vector<GreedyNearestEnd> ends;
};

struct GreedyNearestFields {
  std::function_ref<std::vector<GreedyNearestField>(const GreedyQualifierRun&, std::optional<size_t>)> get;
};

struct GreedyQualifierReads {
  const SimpleQueryInput* prepared;
  std::function_ref<void(std::span<GreedyQualifierRun>, GreedyNearestFields)> resolve;
  std::function_ref<void(SimpleQueryInput&&)> save;
};

// A quoted leaf whose text ends at the caret. Its fields retain the choice
// between an exact phrase and an open phrase independently.
struct SimpleQueryQuote {
  std::string_view text;
  std::string_view analyzer;
  struct Field {
    const api::Query* exact;
    std::string_view name;  // relative to the node's nested path
    float weight;
    std::optional<float> prefixLengthWeight;
  };
  std::span<const Field> fields;
  float tie;
};

// With the names and meanings of api::BooleanQuery.
struct SimpleQueryClauses {
  std::span<const SimpleQueryNode> required{};
  std::span<const SimpleQueryNode> optional{};
  std::span<const SimpleQueryNode> prohibited{};
  std::span<const SimpleQueryNode> filter{};
  int32_t min_match = 0;
};

// Plain words of one clause list, for a TypoQuery.
struct SimpleQueryWords {
  TypedWords typed;
  int32_t min_match = 0;       // places, 0 for all of them
  float tie = 1.0f;
  const TypedLayout* layout = nullptr;
  const TypedProximity* proximity = nullptr;
  int32_t min_remaining = -1;  // -1 if this clause cannot relax
  std::span<const TypedText::Phrase> phrase = {};
};

// How deep the query of a unit can nest: the fields, a weight, and the leaf.  The
// lists above it are bounded by SIMPLE_QUERY_LEVELS, whatever was typed.
inline constexpr int SIMPLE_QUERY_UNIT_NESTING = 3;

struct SimpleQueryResult {
  SimpleQueryNode root;  // empty = no effective clauses (empty/all-operator input)
  bool silent = false;   // nothing in it says what to search for: "&" in a text field
  std::span<const api::Warning> warnings;  // arena-backed
  std::span<const api::TypedValue> values;
  std::optional<size_t> caretValue = {};  // a plain value with a beginning available
  std::span<const size_t> joinedValues = {};  // reports that also keep AS_TYPED
  struct FacetSlot {
    std::string_view field;
    std::string_view prefix;
    api::TypedFacetSpan typed;
  };
  std::optional<FacetSlot> facet;
};

// Turns search box input into a query tree in `arena`.
//
// NEVER fails on the input: every q degrades to some query that its fields can
// build, a colon token whose name is no qualifier is literal text, and
// degradations worth declaring go on the warnings list.  Bad options do fail.
//
// SCHEMA-AWARE: FieldType selects the most natural arm for each clause (a
// quoted value against an unanalyzed STRING/ID field is an exact-term Match,
// not a PhraseQuery).  Text stays uninterpreted: token bytes pass through, and
// analysis happens at query build like every other node.  It is analyzed here
// only to ask whether a field would refuse it, and whether it has any word: what
// has none is left out where something else is typed, as in `rock & roll`.
//
// Plain words that are looked up together are the exception: they are analyzed
// here, as min_match counts their places.
//
// The tree refers to q and to the names in the options, which must outlive it.
// ProtobufQueryParser builds its units like any other query of a request.
SimpleQueryResult parseSimpleQuery(std::string_view q, const SimpleQueryOptions& options,
                                   std::pmr::memory_resource& arena, std::optional<size_t> caret = {},
                                   const GreedyQualifierReads* greedy = nullptr);

} // namespace luxir
