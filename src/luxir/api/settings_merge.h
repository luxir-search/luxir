// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir_types.hpp"

#include <array>
#include <functional>

namespace luxir::api {

inline constexpr std::array<std::string_view, 10> searchOpArms = {
    "", "top_docs", "fusion", "field_facet", "range_facet", "query_facet", "composite_facet", "typed_facet", "expr_op", "plugin"};
static_assert(searchOpArms.size() == std::variant_size_v<decltype(SearchOp::kind)>);

inline bool validSearchName(std::string_view name) {
  return !name.empty() && name.find_first_not_of(
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-") == std::string_view::npos;
}

void unsetMembers(TopDocs& stored, std::span<const std::string_view> pointers, std::pmr::memory_resource& mr);
void mergeSettings(TopDocs& stored, const TopDocs& request, std::pmr::memory_resource& mr);

// Reject request-only members in a stored list. Throws RequestError.
void checkStoredSettings(const TopDocs& stored);
// Gives every box that takes its text from the request a sample of one.
void sampleSettingsQueries(TopDocs& stored, bool addRootBox, std::pmr::memory_resource& mr);
bool sameSettings(const TopDocs& first, const TopDocs& second);
bool sameSettings(const Synonyms& first, const Synonyms& second);

using SearchOps = decltype(SearchRequest::ops);
using SettingsLookup = std::function_ref<void(std::string_view, std::string_view, TopDocs&)>;
std::array<std::string_view, 3> namedSettings(SearchOps ops);
SearchOps resolveSettings(SearchOps ops, SettingsLookup lookup, std::pmr::memory_resource& mr);

} // namespace luxir::api
