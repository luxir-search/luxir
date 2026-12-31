// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/format.h>
#include <limits>

#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/util/StrRef.h"
#include "luxir/util/ApiError.h"

namespace luxir {

// A document's positions continue across batches of stored values.
class TextTokenWalk {
  TextPosition position;
  bool first = true;
  CheckpointRecorder* checkpoints;

public:
  // Bump when the walk, value gap or long-term fitting changes terms or positions.
  static constexpr uint8_t VERSION = 1;

  struct Span {
    int64_t start, end;
    bool operator==(const Span&) const = default;
  };

  explicit TextTokenWalk(CheckpointRecorder* checkpoints = nullptr) : checkpoints(checkpoints) {}

  bool recordedCheckpoints() const { return checkpoints != nullptr; }

  template<bool CheckSpan = false, class Visitor>
  Span value(TokenChain& chain, std::string_view value, TermPolicy policy,
             std::string_view field, Visitor&& visit) {
    auto origin = position.step(first ? 0 : TextPosition::GAP) + 1;
    if constexpr (CheckSpan) {
      if (origin < 0 || origin >= INT32_MAX) [[unlikely]] invalidSpan(field);
    }
    size_t base = checkpoints ? checkpoints->anchorCount() : 0;
    first = false;
    chain.setValue(value);
    chain.reset();
    Token& tok = chain.getToken();
    PackedTerm::TermBuffer scratch;
    while (chain.tail->incrementToken()) {
      auto term = PackedTerm::fitTerm(policy, tok.text, scratch);
      if (!term) {
        throw DocumentError(fmt::format("Field '{}': text token is {} bytes after analysis; maximum is {}",
                                        field, tok.text.size(), PackedTerm::MAX_LEN));
      }
      auto pos = position.step(tok.positionIncrement);
      if constexpr (CheckSpan) {
        if (tok.positionIncrement < 0 || pos < origin) [[unlikely]] invalidSpan(field);
      }
      if (pos >= std::numeric_limits<int32_t>::max()) {
        throw DocumentError(fmt::format("Field '{}': text position exceeds the indexed range", field));
      }
      if (checkpoints) [[unlikely]] {
        if (!checkpoints->token(base, (uint32_t)(pos - origin), (uint32_t)tok.startOffset)) checkpoints = nullptr;
      }
      visit(*term, (int32_t)pos);
    }
    auto trailing = chain.end();
    auto end = position.step(trailing) + 1;
    if constexpr (CheckSpan) {
      if (trailing < 0 || end >= INT32_MAX) [[unlikely]] invalidSpan(field);
    }
    if (checkpoints && (end > INT32_MAX || !checkpoints->endValue(base, end - origin, (uint32_t)value.size()))) {
      checkpoints = nullptr;
    }
    return {origin, end};
  }

private:
  [[noreturn]] static LUXIR_NOINLINE void invalidSpan(std::string_view field) {
    throw DocumentError(fmt::format("Field '{}': invalid text value position span", field));
  }
};

} // namespace luxir
