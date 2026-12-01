// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "TermFactsCache.h"
#include <stdexcept>
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

bool cachedParts(PostingsReader& reader, const DecodedFieldRecord& field) {
  auto* terms = field.terms();
  auto cached = [&](field_parts::Slice part) {
    return part.bytes && !ReadAdvice::isDirect(*reader.core().getFile(part.location.filenum()));
  };
  if (terms) {
    if (cached(terms->dictionaryBlocks())) return true;
    for (const auto& run : terms->runs) if (cached(run.docs) || cached(run.positions)) return true;
  }
  if (auto* norms = field.norms(); norms && (cached(field_parts::normsValues(*norms, reader.maxDoc(), field.docsWithField))
      || (field.docsWithField != reader.maxDoc() && cached(field.docsBitmap())))) return true;
  return false;
}

} // namespace

void CachedTermInfo::checkAbsent(size_t segment, DocsEnumTier tier) const {
  if (cold && !cold->segments.empty() && cold->segments[segment].status != SegmentFacts::Status::ABSENT) {
    throw ApiError(ErrorKind::INTERNAL, "unbound_term_stream", tier == DocsEnumTier::POSITIONS
        ? "term positions consumed before binding" : "term docs consumed before binding");
  }
}

bool TermFactsCache::hasCachedParts(const CachedFieldInfo& field) {
  for (size_t i = 0; i < numSegments(); ++i) {
    if (auto* info = field.segInfos.at(i); info && cachedParts(reader.segments()[i].postingsReader(), *info)) return true;
  }
  return false;
}

CachedTermInfo* TermFactsCache::bindStaged(CachedFieldInfo& field, std::string_view term, uint8_t products, const SegmentSet& segments) {
  checkpoint();
  auto iter = field.termInfos.find(term);
  if (iter == field.termInfos.end()) {
    iter = field.termInfos.try_emplace(ownKey(term)).first;
    iter->second.unresolved = true;
  }
  auto& result = iter->second;
  if (!result.unresolved) {
    if (result.termStats.docFreq == 0) return nullptr;
    if (!(products & (TERM_DOCS | TERM_POSITIONS | FIELD_NORMS)) || segments.none()
        || (result.cold->requestedReady && result.cold->requested->covers(products, segments))) {
      return &result;
    }
  }
  auto* scope = currentReadScope;
  if (!scope) throw std::logic_error("cached exact lookup requires a bound ReadScope");
  TermReadResolver::bindTerm(*scope, *this, field, iter->first, result, products, segments);
  return result.termStats.docFreq ? &result : nullptr;
}

void TermFactsCache::bindNorms(CachedFieldInfo& field, SegmentSet segments) {
  checkpoint();
  if (segments.none() || (field.cold->requestedReady && field.cold->requested->covers(FIELD_NORMS, segments))) return;
  auto* scope = currentReadScope;
  if (!scope) throw std::logic_error("cached field norms require a bound ReadScope");
  TermReadResolver::bindNorms(*scope, *this, field, segments);
}

} // namespace luxir
