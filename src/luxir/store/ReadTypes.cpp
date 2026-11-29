// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadTypes.h"

#include "InputFile.h"

namespace luxir {

ReadPart::ReadPart(InputFile& file, uint64_t offset, uint64_t length, PartKind kind)
    : input(&file), bounds(file.imageSize(), offset, length), partKind(kind) {}

ReadPart ReadPart::wholeFile(InputFile& file, PartKind kind) {
  return ReadPart(file, 0, file.imageSize(), kind);
}

} // namespace luxir
