// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "InputFile.h"

namespace luxir {

// Storage policy access for allocation-free direct-image advice; never exposes addresses.
class ReadAdvice {
public:
  static bool isDirect(const InputFile& file) noexcept { return file.directImage; }
  static uint64_t dataCapacity(const InputFile& file) noexcept {
    return file.imageCore ? file.imageCore->dataCapacity() : UINT64_MAX;
  }
  static uint64_t chunkBytes(const InputFile& file) noexcept;
  static bool resident(ReadRange range) noexcept;
  static void direct(ReadRange range) {
    auto& file = range.file();
    if (file.directImage && range.extent().length()) file.adviseDirect(range.extent());
  }
};

} // namespace luxir
