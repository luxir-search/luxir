// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Text formats that arrive in requests: regular expressions, dates, the JSON
// search request, and NDJSON update framing.

#include <memory_resource>
#include <string_view>

#include "FuzzTarget.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/NdjsonFramer.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/automaton/Automaton.h"
#include "luxir/util/automaton/RegExpParser.h"

using namespace luxir;

LUXIR_FUZZ_TARGET(regex) {
  // The first byte picks case sensitivity, the rest is the pattern.
  if (size == 0) return;
  automaton::Budget budget;
  (void)automaton::compileRegex(luxir::fuzz::text(data + 1, size - 1), budget, nullptr, (data[0] & 1) != 0);
}

LUXIR_FUZZ_TARGET(date) {
  constexpr int64_t now = 1'700'000'000'000;
  auto input = luxir::fuzz::text(data, size);
  (void)parseDateRange(input, now, TimeZone::utc());
  (void)parseDateRange(input, now, TimeZone::fixed(330));
  (void)parseDateToEpochMillis(input, now, TimeZone::utc());
}

LUXIR_FUZZ_TARGET(json_search_request) {
  std::pmr::monotonic_buffer_resource arena;
  api::SearchRequest request;
  parseQueryRequest(luxir::fuzz::text(data, size), request, arena);
}

LUXIR_FUZZ_TARGET(ndjson) {
  // Feed in uneven pieces so records straddle feeds.
  NdjsonFramer framer;
  std::string_view input = luxir::fuzz::text(data, size);
  std::string_view record;
  size_t piece = 1;
  while (!input.empty()) {
    size_t n = std::min(piece, input.size());
    framer.feed(input.substr(0, n));
    input.remove_prefix(n);
    while (framer.next(record)) {
    }
    piece = piece * 3 + 1;
  }
  while (framer.finish(record)) {
  }
}
