// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "TermFactsCache.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir {
namespace {

bool cachedParts(PostingsReader& reader, const DecodedFieldRecord& field) {
  auto* terms = field.terms();
  if (!terms) return false;
  auto cached = [&](field_parts::Slice part) {
    return part.bytes && !ReadAdvice::isDirect(*reader.core().getFile(part.location.filenum()));
  };
  if (cached(terms->dictionaryBlocks())) return true;
  for (const auto& run : terms->runs) if (cached(run.docs) || cached(run.positions)) return true;
  return false;
}

} // namespace

bool TermFactsCache::hasCachedParts(const CachedFieldInfo& field) {
  for (size_t i = 0; i < numSegments(); ++i) {
    if (auto* info = field.segInfos.at(i); info && cachedParts(reader.segments()[i].postingsReader(), *info)) return true;
  }
  return false;
}

CachedTermInfo* TermFactsCache::bindStaged(CachedFieldInfo& field, std::string_view term, uint8_t products) {
  auto* scope = currentReadScope;
  if (!scope) throw std::logic_error("cached exact lookup requires a bound ReadScope");
  auto iter = field.termInfos.find(term);
  if (iter == field.termInfos.end()) iter = field.termInfos.try_emplace(ownKey(term)).first;
  auto& result = iter->second;
  if (result.segments.empty()) {
    // Publish the arrays together; failed allocation must leave the entry retryable.
    auto segments = pool.make_span<CachedTermInfo::SegmentFacts>(numSegments());
    auto states = pool.make_span_zeroed<const TermsEnum::PostingsState*>(numSegments());
    result.segments = segments;
    result.postingsStates = states;
    result.unresolved = true;
  }
  using Status = CachedTermInfo::SegmentFacts::Status;
  for (size_t i = 0; i < numSegments(); ++i) {
    auto& segment = result.segments[i];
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
      }
      segment.status = Status::FOUND;
    }
    if (segment.status != Status::FOUND) continue;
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
    }
  }
  result.termStats = {};
  bool found = false;
  for (const auto& segment : result.segments) {
    if (segment.status != Status::FOUND) continue;
    found = true;
    result.termStats.docFreq += segment.facts.state.docFreq;
    result.termStats.totalTermFreq += segment.facts.state.totalTermFreq;
  }
  result.unresolved = false;
  return found ? &result : nullptr;
}

} // namespace luxir
