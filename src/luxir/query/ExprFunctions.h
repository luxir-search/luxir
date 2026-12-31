// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <string_view>
#include <utility>
#include <variant>

#include <boost/describe/enumerators.hpp>
#include <boost/mp11/algorithm.hpp>

#include <glaze/reflection/get_name.hpp>
#include <glaze/reflection/to_tuple.hpp>
#include <glaze/tuplet/tuple.hpp>

#include "luxir/api/luxir_types.hpp"

// Metadata for the expr language's function-call form. Callable query types use
// name(main value, arg=value, ...), where the function name is the Query oneof
// arm's JSON name and argument names are the message's field names. One
// vocabulary spans protobuf, JSON, and the query string, but each new arm must
// explicitly opt into callability below.
//
// Member names come from glaze pure reflection over the aggregate message
// structs.  That is deliberately meta-independent (member_names / to_tie never
// consult glz::meta, which only the generated metadata TU defines), so the
// names here cannot diverge from the generated JSON dialect; the one
// reserved-word escape (operator_) is undone by jsonName().

namespace luxir::expr {

// JSON names of the api::Query oneof arms, ordered by variant index (= proto
// field order).  The static_assert keeps this table in lockstep with the
// variant: a new arm fails to compile until it is named here (and its expr
// callability decided).
inline constexpr std::array<std::string_view, 29> ARM_NAMES = {
    "",               // monostate (unset)
    "match",          // Match
    "boolean",        // BooleanQuery
    "all",            // bool - callable as all(), handled specially
    "exists",         // ExistsQuery
    "phrase",         // PhraseQuery
    "knn",            // KnnQuery - structured-only (Vector is not expressible)
    "constant_score", // ConstantScoreQuery
    "prefix",         // PrefixQuery
    "fuzzy",          // FuzzyQuery
    "simple_query",   // SimpleQuery
    "range",          // RangeQuery
    "expr",           // ExprQuery - not callable within expr (write it inline)
    "geo_box",        // GeoBoxQuery - not callable in this pass
    "geo_distance",   // GeoDistanceQuery - not callable in this pass
    "boost",          // BoostQuery
    "rescore",        // RescoreQuery
    "wildcard",       // WildcardQuery
    "regex",          // RegexQuery
    "any_of",         // AnyOfQuery - exact scalar/list input
    "multi_match",    // MultiMatchQuery
    "geo_polygon",    // GeoPolygonQuery - not callable in this pass
    "dis_max",        // DisMaxQuery
    "plugin",         // PluginQuery - called by the plugin's own name (QueryRegistry)
    "to_parent",      // ToParentQuery - structured scope boundary
    "sparse",         // SparseQuery - structured-only (like knn)
    "rank_feature",   // RankFeatureQuery - structured-only (nested function messages)
    "match_phrase_prefix", // MatchPhrasePrefixQuery
    "instant_query",  // InstantQuery
};
static_assert(std::variant_size_v<decltype(api::Query::kind)> == ARM_NAMES.size(),
              "Query gained an arm: name it in ARM_NAMES and decide its expr callability");

// The one positional argument a function accepts: its "main value" (the same
// role as Solr local-params' v).  This is DECLARED knowledge, standing in for
// a json_name-style custom proto option until the generator grows one, and is
// deliberately the only per-function table in the language.  Empty = named
// arguments only.  The parse form follows the member's TYPE: raw text for
// string/Val slots, a sub-expression for Query slots.
inline constexpr std::string_view mainValueArg(std::string_view fn) {
  if (fn == "match") return "val";
  if (fn == "any_of") return "values";
  if (fn == "exists") return "field";
  if (fn == "phrase") return "text";
  if (fn == "match_phrase_prefix") return "text";
  if (fn == "simple_query") return "q";
  if (fn == "instant_query") return "q";
  if (fn == "prefix") return "prefix";
  if (fn == "wildcard") return "pattern";
  if (fn == "regex") return "pattern";
  if (fn == "fuzzy") return "term";
  if (fn == "constant_score") return "query";
  if (fn == "boost") return "query";
  if (fn == "rescore") return "query";
  if (fn == "multi_match") return "text";
  return {};
}

inline constexpr std::string_view valueExprArg(std::string_view fn) {
  return fn == "rescore" ? "expr" : std::string_view{};
}

// Enum arguments accept JSON's lowercase spelling and the C++ enum spelling.
inline bool enumNameMatches(std::string_view text, std::string_view name) {
  if (text.size() != name.size()) return false;
  for (size_t i = 0; i < text.size(); i++) {
    char c = text[i];
    if (c >= 'a' && c <= 'z') c = (char)(c - 'a' + 'A');
    if (c != name[i]) return false;
  }
  return true;
}

template <typename E, typename F>
void forEachEnumValue(F&& f) {
  boost::mp11::mp_for_each<boost::describe::describe_enumerators<E>>(
      [&](auto entry) { f(std::string_view(entry.name), entry.value); });
}

// The JSON/proto name of a C++ member: strip the trailing '_' some members
// carry to dodge C++ keywords (operator_ -> "operator").
inline constexpr std::string_view jsonName(std::string_view member) {
  if (!member.empty() && member.back() == '_') member.remove_suffix(1);
  return member;
}

// Emplace the message arm named `name` in q and invoke f on the fresh
// message.  Returns false when no callable message arm has that name; the
// caller owns the error. "all" is the bool-arm special case; expr, knn, and
// geo queries deliberately remain structured-only.
template <typename F>
bool withCallableArm(api::Query& q, std::string_view name, F&& f) {
  bool called = false;
  auto tryArm = [&]<size_t I>() {
    using Arm = std::variant_alternative_t<I, decltype(api::Query::kind)>;
    if constexpr (std::is_same_v<Arm, api::Match> ||
                  std::is_same_v<Arm, api::AnyOfQuery> ||
                  std::is_same_v<Arm, api::BooleanQuery> ||
                  std::is_same_v<Arm, api::ExistsQuery> ||
                  std::is_same_v<Arm, api::PhraseQuery> ||
                  std::is_same_v<Arm, api::MatchPhrasePrefixQuery> ||
                  std::is_same_v<Arm, api::ConstantScoreQuery> ||
                  std::is_same_v<Arm, api::PrefixQuery> ||
                  std::is_same_v<Arm, api::WildcardQuery> ||
                  std::is_same_v<Arm, api::RegexQuery> ||
                  std::is_same_v<Arm, api::FuzzyQuery> ||
                  std::is_same_v<Arm, api::SimpleQuery> ||
                  std::is_same_v<Arm, api::InstantQuery> ||
                  std::is_same_v<Arm, api::MultiMatchQuery> ||
                  std::is_same_v<Arm, api::DisMaxQuery> ||
                  std::is_same_v<Arm, api::RangeQuery> ||
                  std::is_same_v<Arm, api::BoostQuery> ||
                  std::is_same_v<Arm, api::RescoreQuery>) {
      if (!called && name == ARM_NAMES[I]) {
        called = true;
        f(q.kind.template emplace<I>());
      }
    }
  };
  [&]<size_t... I>(std::index_sequence<I...>) {
    (tryArm.template operator()<I>(), ...);
  }(std::make_index_sequence<ARM_NAMES.size()>{});
  return called;
}

// Invoke f(memberRef) on the member of `arm` whose JSON name is `name`.
// Returns false when no member matches.
template <typename Arm, typename F>
bool withMember(Arm& arm, std::string_view name, F&& f) {
  constexpr auto& names = glz::member_names<Arm>;
  auto tie = glz::to_tie(arm);
  bool found = false;
  auto tryMember = [&]<size_t I>() {
    if (!found && jsonName(names[I]) == name) {
      found = true;
      f(glz::get<I>(tie));
    }
  };
  [&]<size_t... I>(std::index_sequence<I...>) {
    (tryMember.template operator()<I>(), ...);
  }(std::make_index_sequence<names.size()>{});
  return found;
}

} // namespace luxir::expr
