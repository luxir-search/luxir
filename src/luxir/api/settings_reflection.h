// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "reflection.h"

namespace luxir::api::settings_detail {

using namespace reflection;

template<class T, class... U>
constexpr bool isOneOf = (std::is_same_v<T, U> || ...);

template<class T>
constexpr bool wholeValue = isOneOf<T, Val, Vector, ArrVal, ArrStr, ArrInt, ArrFloat, ArrDouble, ArrBin,
    ArrArrStr, ArrArrInt, ArrArrFloat, ArrArrDouble, ArrVector, TypoLengths, Synonyms, CalendarGap,
    PrefixLengthWeight, RelaxThreshold, Query>;

template<class T>
constexpr bool zeroIsAbsent = std::is_same_v<T, Match_::Operator>;

template<class T>
constexpr bool hasOffSwitch = isOneOf<T, Typos, Relax, InstantPrefix, Proximity>;

template<class Visit>
bool visitQueryBox(Visit visit) {
  return visit.template operator()<InstantQuery>("instant_query")
      || visit.template operator()<SimpleQuery>("simple_query");
}

template<class T, size_t I>
constexpr std::string_view memberName() {
  std::string_view name = glz::member_names<T>[I];
  if (name.ends_with('_')) name.remove_suffix(1);
  return name;
}

} // namespace luxir::api::settings_detail
