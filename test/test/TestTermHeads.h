// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <string_view>
#include <vector>

#include "luxir/reader/TermHeads.h"
#include "luxir/reader/TermsEnum.h"

namespace luxir::test {

// The table of a dictionary, which the engine itself does not build.
inline std::vector<char> buildTermHeads(TermsEnum& te) {
  TermHeads::Builder builder;
  for (int64_t ord = 0; ord < te.numTerms(); ord++) {
    te.seekOrd(ord);
    builder.add((std::string_view)te.term());
  }
  return builder.finish();
}

} // namespace luxir::test
