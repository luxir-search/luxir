// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "JsonRequest.h"

#include <memory_resource>
#include <new>
#include <span>
#include <string>
#include <utility>

#include "luxir/api/build.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/proto.h"

namespace luxir {

void parseQueryRequest(std::string_view body, luxir::api::SearchRequest& out,
                       std::pmr::memory_resource& arena) {
  namespace api = luxir::api;

  // One strict parse: the SearchRequest dialect reader (json_dialect.h) accepts
  // the full form, the root top_docs shorthand, and request-level keys mixed
  // with shorthand keys at the same root.
  std::string err;
  if (!api::read_json(out, body, arena, &err)) {
    throw RequestError(!err.empty() ? err : "invalid JSON", "invalid_json");
  }
}

void overlayQueryRequest(std::string_view overlay, luxir::api::SearchRequest& out,
                         std::pmr::memory_resource& arena) {
  namespace api = luxir::api;
  std::string err;
  const size_t sent = out.vars.size();
  if (!api::merge_json(out, overlay, arena, &err)) {
    throw RequestError(!err.empty() ? err : "invalid URL request-field overlay");
  }
  // The variables of the overlay were read behind those of the body, which they replace.
  if (out.vars.size() == sent) return;
  auto last = lastWins(out.vars);
  auto* var = api::build::allocArray(out.vars, last.size(), arena);
  for (const auto& [name, value] : last) *var++ = {name, *value};
}

} // namespace luxir
