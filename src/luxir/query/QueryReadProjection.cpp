// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ExistsQuery.h"
#include "luxir/query/ReadDeclarer.h"

#include "luxir/query/BooleanQuery.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/DisMaxQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/GeoBoxQuery.h"
#include "luxir/query/GeoDistanceQuery.h"
#include "luxir/query/GeoPolygonQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhrasePrefixQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/RangeFieldQuery.h"
#include "luxir/query/RescoreQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/reader/SimilarPattern.h"

namespace luxir {

namespace {

bool catalogHasCommonGrams(const IndexReader& reader, std::string_view field) {
  try {
    auto lookup = reader.lookupField(field);
    return !lookup.mismatchedSchemaType && lookup.segments.hasCommonGrams();
  } catch (const std::runtime_error&) {
    // Unavailable catalog evidence leaves the ordinary declaration in place.
    // The demand reports a field error if an enclosing proof still needs it.
    return false;
  }
}

} // namespace

void TermQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags, float) const {
  reads.term(planning, field, term, TERM_STATS | TERM_DOCS | ((flags & NEED_SCORES) ? FIELD_NORMS : 0));
}

// Each named term is an exact lookup; a set past MAX_DECLARED_TERMS reads only
// its field up front and walks the dictionary on demand.
void TermInSetQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  auto declared = declaredTerms();
  if (declared.empty()) return reads.field(planning, field);
  for (auto term : declared) reads.term(planning, field, term, TERM_STATS | TERM_DOCS);
}

void PhraseQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags, float multiplier) const {
  uint8_t products = TERM_STATS | TERM_DOCS | TERM_POSITIONS | ((flags & NEED_SCORES) ? FIELD_NORMS : 0);
  bool residentOnly = flags & TERM_STATS_ONLY;
  if (residentOnly || (maySelectCachedPhraseStreams(planning) && catalogHasCommonGrams(planning.topReader, field))) {
    uint8_t pairs = planning.commonGrams && canUseCommonGrams()
        ? TERM_STATS | TERM_DOCS | (terms.size() == 2 ? 0 : TERM_POSITIONS) : 0;
    return reads.positional(planning, field, terms, positions, products, pairs);
  }
  if (anchors.any()) {
    auto source = planning.topReader.requireValueEnds(field);
    if (singletonPlan(source)) products &= ~TERM_POSITIONS;
    if (source.exists() && planning.topReader.hasCachedBaseImages()) {
      // Column payload is deliberately deferred: the scorer owns one
      // replaceable page window, not a whole payload pin for each segment.
      auto select = [&](std::function_ref<bool(const DecodedFieldRecord&)> wanted) {
        return SegmentSet::select(planning.pool, source.size(), [&](size_t segment) {
          auto* record = source.at(segment);
          return record && record->valueEnds() && wanted(*record);
        });
      };
      auto presence = select([&](const auto& record) { return terms.empty() || needsEnds(record); });
      if (!presence.none()) reads.field(planning, field, FIELD_PRESENCE, presence);
    } else if (source.exists()) {
      auto needed = SegmentSet::select(planning.pool, source.size(), [&](size_t i) {
        auto* record = source.at(i);
        return record && record->valueEnds() && needsEnds(*record);
      });
      if (!needed.none()) reads.field(planning, endColumn, FIELD_COLUMN, needed);
    }
  }
  if (slotTerms.empty()) {
    for (auto term : getTerms()) reads.term(planning, getField(), term, products);
  } else {
    for (auto slot : slotTerms) {
      for (auto term : slot) reads.term(planning, getField(), term, products);
    }
  }
  if (storedSource) reads.child(storedSource->conjunction, planning, flags, multiplier);
}

// Postings are read on demand once a scan discovers the terms.
void MultiTermQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (!scansDictionary()) return reads.undeclared(*this);
  std::string successor;
  bool staged = planning.topReader.hasCachedBaseImages() || reads.tracksOccurrences();
  reads.dictionary(planning, field, staged ? dictionaryInterval(successor) : TermInterval{},
                   false, staged ? dictionaryCover() : nullptr);
}

void AutomatonQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                  float multiplier) const {
  if ((flags & NEED_SCORES) && hasScoredRewrite()) {
    std::string successor;
    bool staged = planning.topReader.hasCachedBaseImages() || reads.tracksOccurrences();
    return reads.dictionary(planning, field, staged ? dictionaryInterval(successor) : TermInterval{},
                            true, staged ? dictionaryCover() : nullptr);
  }
  MultiTermQuery::declareReads(reads, planning, flags, multiplier);
}

void FuzzyQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (prefixLength > 0 && (planning.topReader.hasCachedBaseImages() || reads.tracksOccurrences())) {
    std::string successor;
    auto interval = dictionaryInterval(makePattern(), successor);
    if (!interval.whole()) return reads.dictionary(planning, field, interval, true);
  }
  reads.field(planning, field, TERM_DICTIONARY);
}

// Which terms the prefix reaches is known only after the dictionary scan.
void PhrasePrefixQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                    float multiplier) const {
  auto fallback = [&] {
    if (planning.topReader.hasCachedBaseImages()) {
      reads.conditionalChild(*limitFallback, planning, flags, multiplier, {ReadEdge::Role::CHILD, 1});
    } else {
      reads.child(*limitFallback, planning, flags, multiplier, {ReadEdge::Role::CHILD, 1});
    }
  };
  if (openWord) {
    openWord->declareReads(reads, planning, flags, multiplier);
    fallback();
    return;
  }
  if (!limitFallback) {
    std::string successor;
    return reads.dictionary(planning, field, TermInterval::prefix(prefix, successor), true);
  }
  reads.field(planning, field, TERM_DICTIONARY | ((flags & NEED_SCORES) ? FIELD_NORMS : 0));
  fallback();
  uint8_t products = TERM_STATS | TERM_DOCS | TERM_POSITIONS | ((flags & NEED_SCORES) ? FIELD_NORMS : 0);
  if (planning.topReader.hasCachedBaseImages() && planning.commonGrams
      && catalogHasCommonGrams(planning.topReader, field)) {
    return reads.positional(planning, field, terms, positions, products, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
  }
  for (auto term : terms) reads.term(planning, field, term, products);
}

// A range reads its parts whole where the column's bounds leave it open: the
// documents with a value where it covers them, else the column, and the
// points where its supplier reaches them. A forced arm reads on demand.
void NumericPredicateQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (forcedArm || !planning.topReader.hasCachedBaseImages()) return;
  auto segInfos = planning.topReader.field(field);
  if (!segInfos.exists()) return;
  auto parts = [&](size_t segment) {
    const auto* info = segInfos.at(segment);
    return info && info->numberColumn() ? rangeParts(*info) : RangeParts::NONE;
  };
  auto select = [&](auto wanted) {
    return SegmentSet::select(planning.pool, planning.topReader.segments().size(),
                              [&](size_t segment) { return wanted(parts(segment)); });
  };
  reads.field(planning, field, FIELD_PRESENCE, select([](RangeParts p) { return p == RangeParts::DOCS; }));
  reads.field(planning, field, FIELD_COLUMN, select([](RangeParts p) { return p >= RangeParts::COLUMN; }));
  reads.field(planning, field, FIELD_POINTS, select([](RangeParts p) { return p == RangeParts::COLUMN_POINTS; }));
}

void declarePointReads(ReadDeclarer& reads, Query::PlanningContext& planning, std::string_view field) {
  if (!planning.topReader.hasCachedBaseImages()) return;
  auto segInfos = planning.topReader.field(field);
  if (!segInfos.exists()) return;
  auto select = [&](bool points) {
    return SegmentSet::select(planning.pool, planning.topReader.segments().size(), [&](size_t segment) {
      const auto* info = segInfos.at(segment);
      return info && info->numberColumn() && (info->points() != nullptr) == points;
    });
  };
  reads.field(planning, field, FIELD_POINTS, select(true));
  reads.field(planning, field, FIELD_COLUMN, select(false));
}

void GeoBoxQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (!isEmpty()) declarePointReads(reads, planning, field);
}

void GeoDistanceQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (!isEmpty()) declarePointReads(reads, planning, field);
}

void GeoPolygonQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (!isEmpty()) declarePointReads(reads, planning, field);
}

void RangeFieldQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  declarePointReads(reads, planning, field);
}

// A field some documents of a segment lack is answered from its docs bitmap;
// a segment where all or none have it reads nothing.
void ExistsQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t, float) const {
  if (!planning.topReader.hasCachedBaseImages()) return;
  auto segInfos = planning.topReader.field(field);
  if (!segInfos.exists()) return;
  reads.field(planning, field, FIELD_PRESENCE,
              SegmentSet::select(planning.pool, planning.topReader.segments().size(), [&](size_t segment) {
    const auto* info = segInfos.at(segment);
    return info && info->docsWithField > 0 && info->docsWithField < planning.topReader.segments()[segment].maxDoc();
  }));
}

void BoostQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                              float multiplier) const {
  reads.child(*child, planning, flags, multiplier * boost, {ReadEdge::Role::FORWARD});
}

void ForcePrepareQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                     float multiplier) const {
  reads.child(*child, planning, flags, multiplier, {ReadEdge::Role::FORWARD});
}

void ConstantScoreQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                       float) const {
  reads.child(*child, planning, childFlags(flags), 1.0f, {ReadEdge::Role::FORWARD});
}

void MinScoreQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                  float) const {
  reads.child(*child, planning, childFlags(flags), 1.0f, {ReadEdge::Role::FORWARD});
}

void RescoreQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                 float) const {
  reads.child(*child, planning, childFlags(flags, childNeedsScore(flags)), 1.0f, {ReadEdge::Role::FORWARD});
}

void ToParentQuery::declareReads(ReadDeclarer& reads, PlanningContext&, int32_t flags,
                                 float multiplier) const {
  auto effective = reduction;
  int32_t childFlags = childWeightMode(flags, effective, multiplier);
  if (source.topReader.hasCachedBaseImages()) reads.independentRoot(*child, source, childFlags);
  else reads.child(*child, source, childFlags);
}

void CombinedFieldQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                      float multiplier) const {
  if (!(flags & NEED_SCORES)) {
    reads.child(membershipQuery(planning), planning, flags, multiplier, {ReadEdge::Role::EQUIVALENT});
    return;
  }
  // A hit in one field needs lengths from all fields. A field-only
  // request includes sparse presence even when the field omits norms.
  for (auto field : fields) reads.field(planning, field, FIELD_NORMS);
  for (const auto& term : terms) reads.term(planning, fields[term.field], term.text, TERM_STATS | TERM_DOCS);
}

void DisMaxQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                               float multiplier) const {
  if (auto* membership = membershipForWeight(flags)) {
    reads.child(*membership, planning, flags, multiplier, {ReadEdge::Role::FORWARD});
  } else {
    for (size_t i = 0; i < disjuncts.size(); ++i) {
      reads.child(*disjuncts[i], planning, flags, multiplier, {ReadEdge::Role::OPTIONAL, i});
    }
  }
}

void BooleanQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags,
                                 float multiplier) const {
  dispatchWeight(planning, [&](Query& child) {
    reads.child(child, planning, flags, multiplier, {ReadEdge::Role::EQUIVALENT});
  }, [&](const CompiledBoolean& plan) {
    using Role = Query::ReadEdge::Role;
    bool cacheEnabled = mandatoryCacheEnabled(planning.topReader);
    for (size_t i = 0; i < plan.mandatory.size(); ++i) {
      auto* query = plan.mandatory[i];
      int32_t childFlags = mandatoryWeightMode(*query, flags).flags;
      reads.child(*query, planning, childFlags, multiplier, {Role::MANDATORY, i});
      // Only the built weight can settle whether a second cache weight is needed.
      if (cacheEnabled && (childFlags & (NEED_SCORES | ALLOW_PRUNING))) {
        reads.child(*query, planning, filterWeightFlags(flags), 1.0f, {Role::RAW_MANDATORY, i});
      }
    }
    auto optional = plan.optionalForWeight(flags);
    for (size_t i = 0; i < optional.size(); ++i) {
      reads.child(*optional[i], planning, flags, multiplier, {Role::OPTIONAL, i});
    }
    auto filter = [&](Query& child, int32_t childFlags, ReadEdge edge) {
      if (mayRequirePreparation()) {
        if (reads.hasCatalogRestriction(planning) ||
            (planning.topReader.hasCachedBaseImages() && child.getKind() != QueryKind::TERM))
          reads.independentRoot(child, planning, childFlags, edge);
        else reads.independentChild(child, planning, childFlags, edge);
      } else {
        reads.child(child, planning, childFlags, 1.0f, edge);
      }
    };
    for (size_t i = 0; i < plan.prohibited.size(); ++i) {
      filter(*plan.prohibited[i], exclusionWeightFlags(flags), {Role::PROHIBITED, i});
    }
    for (size_t i = 0; i < plan.filter.size(); ++i) {
      filter(*plan.filter[i], filterWeightFlags(flags), {Role::FILTER, i});
    }
  });
}

} // namespace luxir
