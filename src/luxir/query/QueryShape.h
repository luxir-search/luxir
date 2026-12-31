// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <limits>
#include <utility>

#include "Query.h"
#include "BoostQuery.h"
#include "ConstantScoreQuery.h"
#include "ForcePrepareQuery.h"
#include "RescoreQuery.h"
#include "MinScoreQuery.h"
#include "DisMaxQuery.h"
#include "BooleanQuery.h"
#include "PluginQueryBase.h"
#include "ToParentQuery.h"

namespace luxir {

// Score-only optional consumers still count here, even when an unscored
// Weight can omit them. Eligibility must not depend on execution flags.
inline bool logicalConsumesDomain(const Query& query, DomainConsumer match) {
  switch (query.getKind()) {
    case QueryKind::TO_PARENT:
      return logicalConsumesDomain(*((const ToParentQuery&)query).getChild(), match);
    case QueryKind::KNN:
      return true;
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeConsumesDomain(match);
    case QueryKind::BOOST:
      return logicalConsumesDomain(*static_cast<const BoostQuery&>(query).getChild(), match);
    case QueryKind::CONSTANT_SCORE:
      return logicalConsumesDomain(*static_cast<const ConstantScoreQuery&>(query).getChild(), match);
    case QueryKind::RESCORE:
      return logicalConsumesDomain(*static_cast<const RescoreQuery&>(query).getChild(), match);
    case QueryKind::MIN_SCORE:
      return logicalConsumesDomain(*static_cast<const MinScoreQuery&>(query).getChild(), match);
    case QueryKind::FORCE_PREPARE:
      return logicalConsumesDomain(*static_cast<const ForcePrepareQuery&>(query).getChild(), match);
    case QueryKind::DIS_MAX:
      return std::ranges::any_of(
          static_cast<const DisMaxQuery&>(query).getDisjuncts(),
          [match](const Query* child) { return logicalConsumesDomain(*child, match); });
    case QueryKind::PLUGIN:
      return match == DomainConsumer::ANY && static_cast<const PluginQueryBase&>(query).logicalConsumesDomain();
    case QueryKind::TERM:
    case QueryKind::PHRASE:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::ALL:
    case QueryKind::NONE:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::TEST:
      return false;
  }
  assert(false);
  std::unreachable();
}

// Whether every match scores the same when scores are requested.
inline bool scoresUniformly(Query& query) {
  return scoreProfile(query).kind != Query::ScoreProfile::Kind::VARIABLE
      || ToParentQuery::uniformScore(query).has_value();
}

inline Query::ScoreProfile scoreProfile(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::TO_PARENT:
      return ((const ToParentQuery&)query).getReduction().kind != RowReduction::NONE ? Query::ScoreProfile::variable()
          : Query::ScoreProfile::explicitUniform(0.0f);
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeScoreProfile();
    case QueryKind::BOOST: {
      const auto& boost = static_cast<const BoostQuery&>(query);
      Query::ScoreProfile profile = scoreProfile(*boost.getChild());
      if (profile.kind == Query::ScoreProfile::Kind::VARIABLE) return profile;
      profile.value *= boost.getBoost();
      return profile;
    }
    case QueryKind::CONSTANT_SCORE: {
      const auto& constant = static_cast<const ConstantScoreQuery&>(query);
      return constant.getScoreProfile();
    }
    case QueryKind::FORCE_PREPARE:
      return scoreProfile(*static_cast<const ForcePrepareQuery&>(query).getChild());
    case QueryKind::RESCORE: {
      const auto& rescore = static_cast<const RescoreQuery&>(query);
      return rescore.getConstantOutput().has_value()
          ? Query::ScoreProfile::explicitUniform(*rescore.getConstantOutput())
          : Query::ScoreProfile::variable();
    }
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::ALL:
      return Query::ScoreProfile::automatic(1.0f);
    case QueryKind::TERM:
    case QueryKind::PHRASE:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::KNN:
    case QueryKind::NONE:
    case QueryKind::MIN_SCORE:
    case QueryKind::DIS_MAX:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return Query::ScoreProfile::variable();
  }
  assert(false);
  std::unreachable();
}

// Of how many scores that of a document is the sum, at most. Those in a nested Boolean count
// each, as it may be scored as one with the clauses around it.
inline size_t scoresAdded(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeScoresAdded();
    case QueryKind::BOOST:
      return scoresAdded(*static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::RESCORE:
      return scoresAdded(*static_cast<const RescoreQuery&>(query).getChild());
    case QueryKind::FORCE_PREPARE:
      return scoresAdded(*static_cast<const ForcePrepareQuery&>(query).getChild());
    case QueryKind::PLUGIN:
      return std::numeric_limits<int32_t>::max();  // it does not say
    default:
      return 1;
  }
}

inline bool canOmitWeightForCacheFirstMembership(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::TO_PARENT:
      return canOmitWeightForCacheFirstMembership(
          *static_cast<const ToParentQuery&>(query).getChild());
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query)
          .shapeCanOmitWeightForCacheFirstMembership();
    case QueryKind::BOOST:
      return canOmitWeightForCacheFirstMembership(
          *static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::CONSTANT_SCORE:
      return canOmitWeightForCacheFirstMembership(
          *static_cast<const ConstantScoreQuery&>(query).getChild());
    case QueryKind::RESCORE:
      return canOmitWeightForCacheFirstMembership(
          *static_cast<const RescoreQuery&>(query).getChild());
    case QueryKind::DIS_MAX:
      return canOmitWeightForCacheFirstMembership(
          *static_cast<const DisMaxQuery&>(query).getMembership());
    case QueryKind::TERM:
    case QueryKind::PHRASE:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::KNN:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::ALL:
    case QueryKind::NONE:
      return true;
    case QueryKind::FORCE_PREPARE:
    case QueryKind::MIN_SCORE:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return false;
  }
  assert(false);
  std::unreachable();
}

inline bool exactDomainIdentity(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::BOOST:
      return exactDomainIdentity(
          *static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::CONSTANT_SCORE:
      return exactDomainIdentity(
          *static_cast<const ConstantScoreQuery&>(query).getChild());
    case QueryKind::FORCE_PREPARE:
      return exactDomainIdentity(
          *static_cast<const ForcePrepareQuery&>(query).getChild());
    case QueryKind::RESCORE:
      return exactDomainIdentity(
          *static_cast<const RescoreQuery&>(query).getChild());
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeExactDomainIdentity();
    case QueryKind::ALL:
      return true;
    case QueryKind::TERM:
    case QueryKind::PHRASE:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::DIS_MAX:
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::KNN:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::NONE:
    case QueryKind::MIN_SCORE:
    case QueryKind::TO_PARENT:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return false;
  }
  assert(false);
  std::unreachable();
}

inline bool directCountAvailable(const Query& query, IndexReader& reader) {
  switch (query.getKind()) {
    case QueryKind::TERM:
      return std::none_of(
          reader.segments().begin(), reader.segments().end(),
          [](const IndexReader::Segment& segment) {
            return segment.mayHaveDeletes();
          });
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query)
          .shapeDirectCountAvailable(reader);
    case QueryKind::BOOST:
      return directCountAvailable(
          *static_cast<const BoostQuery&>(query).getChild(), reader);
    case QueryKind::CONSTANT_SCORE:
      return directCountAvailable(
          *static_cast<const ConstantScoreQuery&>(query).getChild(), reader);
    case QueryKind::RESCORE:
      return directCountAvailable(
          *static_cast<const RescoreQuery&>(query).getChild(), reader);
    case QueryKind::DIS_MAX:
      return directCountAvailable(
          *static_cast<const DisMaxQuery&>(query).getMembership(), reader);
    case QueryKind::ALL:
    case QueryKind::NONE:
      return true;
    case QueryKind::PHRASE:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::FORCE_PREPARE:
    case QueryKind::FUZZY:
    case QueryKind::TYPO:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::KNN:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::MIN_SCORE:
    case QueryKind::TO_PARENT:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return false;
  }
  assert(false);
  std::unreachable();
}

inline bool hasRequiredConjunction(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query).shapeHasRequiredConjunction();
    case QueryKind::BOOST:
      return hasRequiredConjunction(*static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::CONSTANT_SCORE:
      return hasRequiredConjunction(*static_cast<const ConstantScoreQuery&>(query).getChild());
    case QueryKind::FORCE_PREPARE:
      return hasRequiredConjunction(*static_cast<const ForcePrepareQuery&>(query).getChild());
    case QueryKind::RESCORE:
      return hasRequiredConjunction(*static_cast<const RescoreQuery&>(query).getChild());
    default:
      return false;
  }
}

inline Query::VerificationWork membershipVerificationWork(const Query& query) {
  switch (query.getKind()) {
    case QueryKind::TERM:
    case QueryKind::COMBINED_FIELDS:
    case QueryKind::TYPO:
      return Query::VerificationWork::ABSENT;
    case QueryKind::PHRASE:
      return Query::VerificationWork::PRESENT;
    case QueryKind::BOOLEAN:
      return static_cast<const BooleanQuery&>(query)
          .shapeMembershipVerificationWork();
    case QueryKind::BOOST:
      return membershipVerificationWork(
          *static_cast<const BoostQuery&>(query).getChild());
    case QueryKind::CONSTANT_SCORE:
      return membershipVerificationWork(
          *static_cast<const ConstantScoreQuery&>(query).getChild());
    case QueryKind::MIN_SCORE:
      return Query::VerificationWork::PRESENT;
    case QueryKind::DIS_MAX:
      return membershipVerificationWork(
          *static_cast<const DisMaxQuery&>(query).getMembership());
    case QueryKind::FORCE_PREPARE:
    case QueryKind::FUZZY:
    case QueryKind::PHRASE_PREFIX:
    case QueryKind::NUMERIC_PREDICATE:
    case QueryKind::KNN:
    case QueryKind::AUTOMATON:
    case QueryKind::SOURCE_VERIFIED:
    case QueryKind::PREFIX:
    case QueryKind::TERM_RANGE:
    case QueryKind::TERM_IN_SET:
    case QueryKind::EXISTS:
    case QueryKind::GEO_BOX:
    case QueryKind::GEO_DISTANCE:
    case QueryKind::GEO_POLYGON:
    case QueryKind::RANGE_FIELD:
    case QueryKind::ALL:
    case QueryKind::NONE:
    case QueryKind::RESCORE:
    case QueryKind::TO_PARENT:
    case QueryKind::PLUGIN:
    case QueryKind::TEST:
      return Query::VerificationWork::UNKNOWN;
  }
  assert(false);
  std::unreachable();
}

} // namespace luxir
