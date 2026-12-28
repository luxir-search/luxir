// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <memory>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

#include "luxir/reader/NormsReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/schema/FieldType.h"
#include "luxir/search/IndexReader.h"

namespace luxir {

// The words of a document from its stored text, analyzed again. For the few documents of which
// a query needs every word that starts with a letter, this is far less work than to find them in
// the postings of all these words. It tells which postings to read: what a word contributes
// comes from there.
class StoredWords {
  const TextFieldType& type;
  std::string_view source;  // the field that keeps the text
  int32_t fid;
  StoredFieldsReader reader;
  std::optional<NormsReader> norms;
  double meanWords;
  double chunkTarget;
  std::unique_ptr<TokenChain> chain;
  std::pmr::string bytes;
  std::pmr::vector<std::string_view> words;

  uint8_t length(int32_t doc) const {
    if (norms->isByDoc()) return norms->byDocValue(doc);
    auto rank = norms->docsReader().rankOf(doc);
    return rank < 0 ? 0 : norms->valueAtRank(rank);
  }

public:
  StoredWords(IndexReader::Segment& segment, const DecodedFieldRecord& field, const TextFieldType& type,
              std::string_view source, const DecodedFieldRecord& resource, int32_t fid, std::pmr::memory_resource* memory);

  // Null if the text is not kept, can be another one than the one indexed (the segment has
  // documents older than a definition), or would have to be fetched one document at a time.
  static std::unique_ptr<StoredWords> open(const IndexReader& reader, IndexReader::Segment& segment,
                                           const DecodedFieldRecord& field, std::pmr::memory_resource* memory);

  // Costs in lists of postings that could be opened instead.
  static constexpr double OPEN_COST = 60;
  double cost(int32_t doc) const;  // of reading a document

  // Each word as often as the postings have to have it, until the next read. None if these cannot
  // be the words that were indexed: the text can be missing, and an analyzer of another build of
  // the engine or of a plugin can see other words in it. That shows here only if their number is
  // another one, which the norm tells exactly up to 40.
  std::span<const std::string_view> read(int32_t doc);
};

} // namespace luxir
