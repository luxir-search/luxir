// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/format.h>
#include <limits>

#include "luxir/analysis/PositionCheckpoints.h"
#include "luxir/schema/FieldType.h"
#include "luxir/util/ApiError.h"

namespace luxir {

// A document's positions continue across batches of stored values.
class TextTokenWalk {
  int64_t pos = -1;
  bool first = true;
  // Position checkpoints, recorded when the caller supplies a list (see PositionCheckpoints.h).
  std::vector<PositionCheckpoint>* checkpoints;
  // A checkpoint is due at the first resumable token once this many tokens follow the previous one
  // (or the start): tokens, not positions, so gaps between short values add no checkpoints.
  int untilCheckpoint;
  int candidates = 0;  // failed candidates since the checkpoint fell due
  uint32_t valueIndex = 0;

public:
  // Tokens tried as a checkpoint before giving up for an interval.
  static constexpr int MAX_CHECKPOINT_CANDIDATES = 16;

  explicit TextTokenWalk(std::vector<PositionCheckpoint>* checkpoints = nullptr)
    : checkpoints(checkpoints),
      untilCheckpoint(checkpoints ? PositionCheckpoints::INTERVAL : std::numeric_limits<int>::max()) {}

  template<class Visitor>
  void value(TokenChain& chain, std::string_view value, TermPolicy policy,
             std::string_view field, Visitor&& visit) {
    if (!first) pos += TextFieldType::POSITION_INCREMENT_GAP;
    first = false;
    chain.setValue(value);
    chain.reset();
    Token& tok = chain.getToken();
    PackedTerm::TermBuffer scratch;
    bool valueStart = true;
    while (chain.tail->incrementToken()) {
      auto term = PackedTerm::fitTerm(policy, tok.text, scratch);
      if (!term) {
        throw DocumentError(fmt::format("Field '{}': text token is {} bytes after analysis; maximum is {}",
                                        field, tok.text.size(), PackedTerm::MAX_LEN));
      }
      pos += tok.positionIncrement;
      if (pos >= std::numeric_limits<int32_t>::max()) {
        throw DocumentError(fmt::format("Field '{}': text position exceeds the indexed range", field));
      }
      if (--untilCheckpoint < 0) [[unlikely]] {
        // A value's first token always resumes: analysis of the value from its start. Inside a value,
        // only where the chain can resume.
        int offset = valueStart ? 0 : tok.positionIncrement > 0 ? chain.resumeOffset() : -1;
        if (offset >= 0) {
          checkpoints->push_back({valueIndex, (uint32_t)offset, (int32_t)pos});
          untilCheckpoint = PositionCheckpoints::INTERVAL - 1;
          candidates = 0;
        } else if (++candidates == MAX_CHECKPOINT_CANDIDATES) {
          // Text with few resume points (no spaces, as in CJK): try again an interval later.
          untilCheckpoint = PositionCheckpoints::INTERVAL - 1;
          candidates = 0;
        }
      }
      valueStart = false;
      visit(*term, (int32_t)pos);
    }
    pos += chain.end();
    ++valueIndex;
  }
};

} // namespace luxir
