// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Segment pruning: evaluates logical query trees against the segments' field
// record headers (Query::mayMatch over a CatalogSummaryView) and turns the
// verdicts into intrinsic membership masks. Masks belong to the query and its
// validation context. See docs/design/storage.md (Query-time pruning).

#include <functional>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include <boost/unordered/unordered_node_map.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include "SegmentMask.h"
#include "Query.h"

namespace luxir {

class QueryPruning {
public:
  struct Membership {
    SegmentMask mask;
    // A preflight may compute the mask before the first root weight attempt.
    bool weightAttempted = false;
  };

  enum class TermEvidence { POSSIBLE, ABSENT, PENDING };
  using ExactEvidence = std::function_ref<TermEvidence(const Query::PlanningContext&, size_t,
                                                       std::string_view, std::string_view)>;
  enum class Verdict { POSSIBLE, EMPTY, PENDING };
  enum class InitialProof { CATALOG, EMPTY, EXACT_TERMS };

  Verdict refine(const Query& query, const Query::PlanningContext& planning, SegmentMask& mask,
                 size_t segment, const ExactEvidence& evidence, bool checkPending);

private:
  friend class CatalogSummaryView;
  using PlanKey = std::pair<const Query::PlanningContext*, const Query*>;
  boost::unordered_node_map<PlanKey, Membership> membershipMemo;

  // All plans on a reader share its positive, absent and unusable fields.
  using FieldMemo = boost::unordered_flat_map<std::string, std::optional<IndexReader::FieldSegments>,
                                               PackedTermHash, PackedTermEqual>;
  std::map<const IndexReader*, FieldMemo> fields;

  // Membership overlay answers by field and term, so a term is probed once
  // however many clauses ask about it. One byte per segment: 0 not asked,
  // 1 proven absent, 2 no proof.
  boost::unordered_flat_map<std::string, std::vector<uint8_t>> membershipProofs;
  FailedOverlays failedOverlays;

public:
  // Disables every proof, including the skipped statistics seeks, so pruned
  // and unpruned execution can be compared.
  static inline bool disableForTests = false;
  // Tests seek each term whose statistics lookup the catalog would skip and fail on a hit.
  static inline bool verifyTermAbsenceForTests = false;

  // How a root's membership starts. A term root on cached images skips the catalog walk: its read
  // resolver applies the same field record and term bounds to each segment, with no read, and the
  // weight's proof takes the absences from it.
  static InitialProof rootProof(const Query& query, const Query::PlanningContext& planning) noexcept {
    return query.getKind() == QueryKind::TERM && planning.topReader.hasCachedBaseImages()
        ? InitialProof::EXACT_TERMS : InitialProof::CATALOG;
  }

  // The segments where `query`'s header proofs allow a match, deletes
  // ignored, by ordinal, memoized for the request. A segment outside it holds
  // no document matching `query`, deleted or not, so its cached membership
  // is exactly empty.
  Membership& membership(const Query& query, const Query::PlanningContext& planning,
                         InitialProof proof = InitialProof::CATALOG);
  SegmentMask* findMask(const Query& query, const Query::PlanningContext& planning) {
    auto found = membershipMemo.find({&planning, &query});
    return found == membershipMemo.end() ? nullptr : &found->second.mask;
  }
  const SegmentMask* findMask(const Query& query, const Query::PlanningContext& planning) const {
    auto found = membershipMemo.find({&planning, &query});
    return found == membershipMemo.end() ? nullptr : &found->second.mask;
  }
};

} // namespace luxir
