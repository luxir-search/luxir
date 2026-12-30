// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ListPhraseMatcher.h"
#include "luxir/query/VerifiedScorer.h"

#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/util/proto.h"

namespace luxir {

namespace {

class StoredPhraseVerifier final : public StoredVerifier {
  StoredFieldsReader reader;
  const PhraseQuery::StoredSource& source;
  int32_t fid;
  std::unique_ptr<TokenChain> chain;
  PhrasePositionLists termPositions;
  ListPhraseMatcher matcher;
  struct SourceFallback {
    SourceReader& reader;
    SourceReader::Cursor cursor;
    SourceReader::Fields fields;

    explicit SourceFallback(SourceReader& reader) : reader(reader) {}
  };
  std::optional<SourceFallback> fallback;

public:
  StoredPhraseVerifier(const PhraseQuery& query, const PhraseQuery::StoredSource& source,
                       IndexReader::Segment& segment, const DecodedFieldRecord& resource, int32_t fid)
    : reader(segment.postingsReader(), resource, StoredFieldsReader::Access::STREAM_CHUNKS),
      source(source), fid(fid), chain(source.type.analyzer_->createChain()),
      matcher(termPositions, PhraseQuery::singleTermSlots(query.getTerms()),
              query.getPositions(), query.getSlop()) {
    if (reader.sourceBacked(fid) && segment.source()) fallback.emplace(*segment.source());
  }

  bool matches(int32_t doc) override {
    termPositions.clear();
    TextTokenWalk walk;
    auto analyze = [&](std::span<const std::string_view> values) {
      for (auto value : values) {
        walk.value(*chain, value, source.type.longTerms, source.field,
                   [&](std::string_view term, int32_t pos) {
          auto* positions = termPositions.find(term);
          if (positions && (positions->empty() || positions->back() != pos)) {
            positions->push_back(pos);
          }
        });
      }
    };
    try {
      if (!reader.readFieldById(doc, fid, analyze) && fallback) {
        source::Record record;
        auto status = fallback->reader.fetch(doc, fallback->cursor, record);
        if (status == SourceReader::Status::UNREADABLE) {
          throw std::runtime_error(std::format("stored field {} of doc {} may live in unreadable source {}",
                                              source.field, doc, fallback->reader.name()));
        }
        if (status == SourceReader::Status::OK && fallback->fields.parse(record)) {
          fallback->fields.values(source.field, analyze);
        }
      }
    } catch (const DocumentError&) {
      // A value rejected by the analyzer cannot supply a verified match.
      return false;
    }
    return matcher.matches();
  }
};

} // namespace

Query::ScorerSupplier* PhraseQuery::Weight::storedSupplier(
    MemPool& targetPool, IndexReader::Segment& segment, Query::SupplierExecutionMode executionMode) {
  auto* child = storedWeight->scorerSupplier(targetPool, segment, executionMode);
  if (!child) return nullptr;
  const auto& source = *query.storedSource;
  auto& reader = segment.postingsReader();
  const auto* resource = reader.fieldInfo(source.resource);
  if (!resource || !resource->stored()) return nullptr;
  int32_t fid = reader.openStoredMetadata(*resource)->fieldId(source.field);
  if (fid < 0) return nullptr;
  auto create = [this, &source, &segment, resource, fid] {
    return luxir::arenaCreate<StoredPhraseVerifier>(*arena, query, source, segment, *resource, fid);
  };
  return targetPool.make<VerifiedSupplier<decltype(create)>>(child, create);
}

} // namespace luxir
