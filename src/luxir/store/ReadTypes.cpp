// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ReadTypes.h"

#include "InputFile.h"

namespace luxir {

ReadPart ReadPart::wholeFile(InputFile& file, PartKind kind) {
  return ReadPart(file, 0, file.imageSize(), kind);
}

} // namespace luxir
