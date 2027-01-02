// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SearchShape.h"

#include <algorithm>
#include <bit>
#include <cctype>
#include <span>
#include <type_traits>
#include <utility>
#include <variant>

#include <glaze/reflection/get_name.hpp>
#include <glaze/reflection/to_tuple.hpp>
#include <xxhash.h>

namespace luxir {

namespace {

template<class T> struct IsMap : std::false_type {};
template<class V> struct IsMap<api::map_view<std::string_view, V>> : std::true_type {};
template<class T> struct IsSpan : std::false_type {};
template<class T> struct IsSpan<std::span<const T>> : std::true_type {};
template<class T> struct IsVariant : std::false_type {};
template<class... T> struct IsVariant<std::variant<T...>> : std::true_type {};
template<class T> concept Pointing = requires(const T& t) { (bool)t.has_value(); *t; };

// Members whose text names something in the schema or selects behavior.  Any
// other text is taken for user input.
constexpr bool isName(std::string_view member) {
  for (std::string_view name : {"field", "fields", "name", "names", "path", "owner", "unit", "analyzer", "dimension",
                                "score", "time_zone", "replay", "to", "except_ops", "half_life"}) {
    if (member == name) return true;
  }
  return false;
}

class Hasher {
  // Elements of a list that are looked at; past these only their number counts.
  static constexpr size_t MAX_ELEMENTS = 32;
  uint64_t state = 0;

  void add(uint64_t value) { state = XXH3_64bits_withSeed(&value, sizeof(value), state); }
  void addName(std::string_view text) { state = XXH3_64bits_withSeed(text.data(), text.size(), state + 1); }
  void addSize(uint64_t n) { add((uint64_t)std::bit_width(n)); }

  void addWords(std::string_view text) {
    uint64_t words = 0;
    bool inWord = false;
    for (char c : text) {
      bool space = std::isspace((unsigned char)c);
      words += !space && !inWord;
      inWord = !space;
      if (words == 16) break;
    }
    add(words);
  }

  static bool identifier(char c) { return std::isalnum((unsigned char)c) || c == '_' || c == '.'; }

  // The fields, functions and operators of an expression.  In a query
  // (`onlyApplied`) other words are values, so only what is applied to
  // something counts: a field before ':' or a function before '('.
  void addExpression(std::string_view text, bool onlyApplied) {
    for (size_t i = 0; i < text.size();) {
      char c = text[i];
      if (c == '"' || c == '\'') {
        size_t end = text.find(c, i + 1);
        i = end == std::string_view::npos ? text.size() : end + 1;
        add('"');
      } else if (identifier(c)) {
        size_t begin = i;
        while (i < text.size() && identifier(text[i])) i++;
        auto word = text.substr(begin, i - begin);
        bool applied = i < text.size() && (text[i] == ':' || text[i] == '(');
        bool number = std::isdigit((unsigned char)c);
        if (applied || (!onlyApplied && !number)) addName(word); else add('w');
      } else {
        if (!std::isspace((unsigned char)c)) add((unsigned char)c);
        i++;
      }
    }
  }

  void addValue(const api::Val& value) {
    add(value.kind.index());
    std::visit([&]<class T>(const T& arm) {
      if constexpr (std::is_same_v<T, std::string_view>) addWords(arm);
      else if constexpr (requires { arm.v.size(); }) addSize(arm.v.size());
    }, value.kind);
  }

  template<class T>
  void addMember(const T& value, std::string_view member) {
    if constexpr (std::is_same_v<T, std::string_view>) {
      if (member == "expr") addExpression(value, false);
      else if (isName(member)) addName(value);
      else addWords(value);
    } else if constexpr (std::is_same_v<T, api::Val>) {
      addValue(value);
    } else if constexpr (std::is_same_v<T, ::hpp_proto::bytes_view>) {
      addSize(value.size());
    } else if constexpr (std::is_same_v<T, bool> || std::is_enum_v<T>) {
      add((uint64_t)value);
    } else if constexpr (std::is_integral_v<T>) {
      add((uint64_t)std::bit_width((std::make_unsigned_t<T>)value));
    } else if constexpr (std::is_floating_point_v<T> || std::is_same_v<T, std::monostate>) {
      // A weight or a coordinate does not say what the search costs.
    } else if constexpr (IsMap<T>::value) {
      using Mapped = typename T::element_type::second_type;
      addSize(value.size());
      // Dimensions of a sparse vector are values; other keys are names.
      if constexpr (!std::is_floating_point_v<Mapped>) {
        for (size_t i = 0; i < std::min(value.size(), MAX_ELEMENTS); i++) {
          addName(value[i].first);
          addMember(value[i].second, {});
        }
      }
    } else if constexpr (IsSpan<T>::value) {
      using Element = std::remove_cv_t<typename T::element_type>;
      addSize(value.size());
      if constexpr (std::is_class_v<Element> && !IsSpan<Element>::value) {
        if (!std::is_same_v<Element, std::string_view> || isName(member)) {
          for (size_t i = 0; i < std::min(value.size(), MAX_ELEMENTS); i++) addMember(value[i], member);
        }
      }
    } else if constexpr (IsVariant<T>::value) {
      add(value.index());
      std::visit([&](const auto& arm) { addMember(arm, {}); }, value);
    } else if constexpr (Pointing<T>) {
      add(value.has_value());
      if (value.has_value()) addMember(*value, member);
    } else if constexpr (requires { *value; }) {
      addMember(*value, member);  // indirect_view: always present
    } else if constexpr (std::is_same_v<T, api::ExprQuery>) {
      addExpression(value.q, true);
    } else {
      static_assert(std::is_aggregate_v<T>);
      addMembers(value);
    }
  }

  template<class T>
  void addMembers(const T& message) {
    constexpr size_t n = glz::detail::count_members<T>;
    if constexpr (n > 0) {
      auto members = glz::to_tie(message);
      [&]<size_t... I>(std::index_sequence<I...>) {
        (addMember(glz::get<I>(members), glz::member_names<T>[I]), ...);
      }(std::make_index_sequence<n>{});
    }
  }

public:
  uint64_t hash(std::string_view tenant, const api::SearchRequest& request) {
    addName(tenant);
    addName(request.collection);
    addMember(request.ops, "ops");
    addMember(request.vars, "vars");
    add(request.flags & request.flags_set);
    add((uint64_t)request.profile);
    add((uint64_t)request.response_format);
    return state ? state : 1;
  }
};

}

uint64_t searchShape(std::string_view tenant, const api::SearchRequest& request) {
  return Hasher().hash(tenant, request);
}

}
