// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <array>
#include <bit>

#include <glaze/reflection/get_name.hpp>
#include <glaze/reflection/to_tuple.hpp>

#include "luxir_types.hpp"

// Walks over the members of the API messages, by type.
namespace luxir::api::reflection {

template<class T> struct IsMap : std::false_type {};
template<class V> struct IsMap<map_view<std::string_view, V>> : std::true_type {};
template<class T> struct IsSpan : std::false_type {};
template<class E> struct IsSpan<std::span<const E>> : std::true_type {};
template<class T> struct IsVariant : std::false_type {};
template<class... A> struct IsVariant<std::variant<A...>> : std::true_type {};
template<class T> struct IsIndirect : std::false_type {};
template<class U> struct IsIndirect<hpp_proto::indirect_view<U>> : std::true_type {};
template<class U> struct IsIndirect<hpp_proto::optional_indirect_view<U>> : std::true_type {};
template<class T> concept Optional = requires(const T& value) { value.has_value(); *value; };

template<class T, class Visit>
void members(T& message, Visit visit) {
  constexpr size_t count = glz::detail::count_members<std::remove_const_t<T>>;
  if constexpr (count > 0) {
    auto tuple = glz::to_tie(message);
    [&]<size_t... I>(std::index_sequence<I...>) {
      (visit.template operator()<I>(glz::get<I>(tuple)), ...);
    }(std::make_index_sequence<count>{});
  }
}

template<class T>
bool equalContent(const T& a, const T& b) {
  if constexpr (Optional<T>) {
    return a.has_value() == b.has_value() && (!a.has_value() || equalContent(*a, *b));
  } else if constexpr (IsIndirect<T>::value) {
    return equalContent(*a, *b);
  } else if constexpr (IsMap<T>::value) {
    auto matches = [](T left, T right) {
      for (const auto& [key, value] : left) {
        if (&value != left.find(key)) continue;
        auto* other = right.find(key);
        if (!other || !equalContent(value, *other)) return false;
      }
      return true;
    };
    return matches(a, b) && matches(b, a);
  } else if constexpr (IsSpan<T>::value) {
    return std::ranges::equal(a, b, [](const auto& left, const auto& right) { return equalContent(left, right); });
  } else if constexpr (IsVariant<T>::value) {
    return a.index() == b.index() && std::visit([&]<class Arm>(const Arm& arm) {
      return equalContent(arm, std::get<Arm>(b));
    }, a);
  } else if constexpr (std::is_floating_point_v<T>) {
    return std::bit_cast<std::array<std::byte, sizeof(T)>>(a) == std::bit_cast<std::array<std::byte, sizeof(T)>>(b);
  } else if constexpr (std::is_aggregate_v<T> && !std::is_same_v<T, std::monostate>) {
    auto right = glz::to_tie(b);
    bool same = true;
    members(a, [&]<size_t I>(const auto& member) {
      if (same) same = equalContent(member, glz::get<I>(right));
    });
    return same;
  } else {
    return a == b;
  }
}

} // namespace luxir::api::reflection
