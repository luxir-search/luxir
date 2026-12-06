// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <fmt/format.h>
#include <limits>

#include "luxir/schema/FieldType.h"
#include "luxir/util/ApiError.h"

namespace luxir {

// A document's positions continue across batches of stored values.
class TextTokenWalk {
  int64_t pos = -1;
  bool first = true;

public:
  template<class Visitor>
  void value(TokenChain& chain, std::string_view value, TermPolicy policy,
             std::string_view field, Visitor&& visit) {
    if (!first) pos += TextFieldType::POSITION_INCREMENT_GAP;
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
      pos += tok.positionIncrement;
      if (pos >= std::numeric_limits<int32_t>::max()) {
        throw DocumentError(fmt::format("Field '{}': text position exceeds the indexed range", field));
      }
      visit(*term, (int32_t)pos);
    }
    pos += chain.end();
  }
};

} // namespace luxir
