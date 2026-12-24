// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "IntColWriter.h"

namespace luxir {

NumColumnFormat::BlockCodecs fieldColumnCodecs(FieldType::Type type) {
  NumColumnFormat::BlockCodecs codecs;
  codecs.enabled = type != FieldType::TEXT;
  codecs.linear = type != FieldType::TEXT;
  codecs.domain = type == FieldType::FLOAT ? NumColumnFormat::ValueDomain::FLOAT
      : type == FieldType::DOUBLE ? NumColumnFormat::ValueDomain::DOUBLE
      : NumColumnFormat::ValueDomain::INT;
  return codecs;
}

} // namespace luxir
