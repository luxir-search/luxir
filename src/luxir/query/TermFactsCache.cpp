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
  auto* scope = currentReadScope;
  if (!scope) throw std::logic_error("cached exact lookup requires a bound ReadScope");
  auto iter = field.termInfos.find(term);
  if (iter == field.termInfos.end()) iter = field.termInfos.try_emplace(ownKey(term)).first;
  auto& result = iter->second;
  auto& state = result.coldState(pool);
  if (state.segments.empty()) {
    // Publish the arrays together; failed allocation must leave the entry retryable.
    auto segments = pool.make_span<CachedTermInfo::SegmentFacts>(numSegments());
    auto states = pool.make_span_zeroed<const TermsEnum::PostingsState*>(3 * numSegments());
    state.segments = segments;
    result.postingsStates = states.data();
    result.positionsStates = states.data() + numSegments();
    result.metadataStates = states.data() + 2 * numSegments();
    result.unresolved = true;
  }
  using Status = CachedTermInfo::SegmentFacts::Status;
  for (size_t i = 0; i < numSegments(); ++i) {
    auto& segment = state.segments[i];
    auto* info = field.segInfos.at(i);
    if (!info || segment.status == Status::ABSENT
        || (segment.status == Status::UNRESOLVED && termAbsent(field, i, term))) {
      segment.status = Status::ABSENT;
      continue;
    }
    auto& postings = reader.segments()[i].postingsReader();
    if (segment.status == Status::UNRESOLVED) {
      if (cachedParts(postings, *info)) {
        TermsEnum exact(pool, postings, *info, TermsEnum::Exact{});
        auto facts = exact.lookupExact(term, *scope, pool);
        if (!facts) {
          segment.status = Status::ABSENT;
          continue;
        }
        segment.facts = *facts;
      } else {
        auto* terms = getTermsEnum(field, i);
        if (!terms->seek(term)) {
          segment.status = Status::ABSENT;
          continue;
        }
        segment.facts.state = terms->postingsState();
        segment.bound = TERM_DOCS | (segment.facts.state.hasPositions ? TERM_POSITIONS : 0);
        result.postingsStates[i] = &segment.facts.state;
        result.positionsStates[i] = &segment.facts.state;
      }
      segment.status = Status::FOUND;
      result.metadataStates[i] = &segment.facts.state;
    }
    if (segment.status != Status::FOUND || !segments.test(i)) continue;
    uint8_t missing = products & ~segment.bound;
    bool docs = (missing & TERM_DOCS) != 0;
    bool positions = (missing & TERM_POSITIONS) != 0 && segment.facts.state.hasPositions;
    if (docs || positions) {
      auto bound = segment.facts.pinPostings(postings.core(), *scope, docs, positions);
      if (segment.bound & TERM_DOCS) bound.docIS = segment.facts.state.docIS;
      if (segment.bound & TERM_POSITIONS) bound.posIS = segment.facts.state.posIS;
      segment.facts.state = bound;
      segment.bound |= (docs ? TERM_DOCS : 0) | (positions ? TERM_POSITIONS : 0);
      if (segment.bound & TERM_DOCS) result.postingsStates[i] = &segment.facts.state;
      if ((segment.bound & TERM_DOCS)
          && (!segment.facts.state.hasPositions || (segment.bound & TERM_POSITIONS))) {
        result.positionsStates[i] = &segment.facts.state;
      }
    }
  }
  result.termStats = {};
  bool found = false;
  for (const auto& segment : state.segments) {
    if (segment.status != Status::FOUND) continue;
    found = true;
    result.termStats.docFreq += segment.facts.state.docFreq;
    result.termStats.totalTermFreq += segment.facts.state.totalTermFreq;
  }
  result.unresolved = false;
  if (found && (products & FIELD_NORMS)) bindNorms(field, segments, &result);
  return found ? &result : nullptr;
}

void TermFactsCache::bindNorms(CachedFieldInfo& field, SegmentSet segments, const CachedTermInfo* term) {
  if (segments.none()) return;
  auto& normsReady = field.coldState(pool).normsReady;
  if (normsReady.empty()) normsReady = pool.make_span_zeroed<uint8_t>(numSegments());
  constexpr uint8_t VALUES = 1, BITMAP = 2;
  for (size_t i = 0; i < numSegments(); ++i) {
    if (!segments.test(i) || (term && term->cold->segments[i].status != CachedTermInfo::SegmentFacts::Status::FOUND)) continue;
    auto& ready = normsReady[i];
    if (ready == (VALUES | BITMAP)) continue;
    auto* info = field.segInfos.at(i);
    if (!info || !info->norms()) {
      ready = VALUES | BITMAP;
      continue;
    }
    auto& postings = reader.segments()[i].postingsReader();
    if (!(ready & BITMAP)) {
      if (info->docsWithField != postings.maxDoc()) postings.core().slice(info->docsBitmap(), PartKind::DOCS_BITMAP);
      ready |= BITMAP;
    }
    if (!(ready & VALUES)) {
      auto values = info->normsValues(postings.maxDoc());
      if (values.bytes) postings.core().slice(values, PartKind::NORMS);
      ready |= VALUES;
    }
  }
}

} // namespace luxir
