// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/index/PostingsWriter.h"
#include "luxir/util/NumericUtils.h"

#include <optional>

namespace luxir {

// Writes the DOCS-only terms of a numeric field, one per distinct value, from
// its (value, docid) pairs in value then docid order. A document that repeats
// a value is posted once.
class NumericTermsWriter {
  TextWriter writer;
  std::optional<int64_t> current;
  int32_t previousDoc = -1;
  char packed[PackedTerm::getMemSize(8)];

public:
  NumericTermsWriter(PostingsWriter& postingsWriter, SpaceOrdinal space,
                     const PostingsWriter::IndexFieldInfo& field, bool merging = false)
      : writer(postingsWriter) {
    writer.startField(space, field);
    if (merging) writer.boundMergeTrie();
  }

  void add(int64_t value, int32_t doc) {
    if (current != value) {
      assert(!current || *current < value);
      if (current) writer.endTerm(PackedTerm(packed));
      auto term = encodeNumericTerm(value);
      PackedTerm::write(packed, term.data(), (uint32_t)term.size());
      writer.startTerm(PackedTerm(packed));
      current = value;
      previousDoc = -1;
    }
    if (doc != previousDoc) writer.addDoc(doc, 1);
    previousDoc = doc;
  }

  WrittenTerms finish() {
    if (current) writer.endTerm(PackedTerm(packed));
    return writer.endField();
  }
};

}  // namespace luxir
