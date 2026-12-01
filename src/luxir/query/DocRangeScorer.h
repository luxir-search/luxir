// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>

#include "Query.h"

namespace luxir {

// Every doc of one non-empty docid range [first, end) of a segment, at a
// constant score. A predicate whose matches are known to be contiguous (a
// range on the leading key of a segment in index sort order) runs as this:
// no per-doc test, no bitset, and a count that is the range's length.
class DocRangeScorer final : public Query::ConstantScorer {
  int32_t first;
  int32_t end;
  int32_t docid = -1;
  int32_t lastDoc;

public:
  DocRangeScorer(int32_t first, int32_t end, float constantScore)
      : Query::ConstantScorer(constantScore), first(first), end(end), lastDoc(end - 1) {
    assert(first >= 0 && first < end);
  }

  [[gnu::cold]] void reset() override {
    docid = -1;
    lastDoc = end - 1;
  }

  int32_t next() override {
    if (docid >= lastDoc) {
      docid = PostingsReader::END;
    } else {
      docid = docid < first ? first : docid + 1;
    }
    return docid;
  }

  int32_t advance(int32_t target) override {
    assert(docId() < target);
    target = std::max(target, first);
    docid = target > lastDoc ? PostingsReader::END : target;
    return docid;
  }

  int32_t docId() override { return docid; }

  void exhaust() override { lastDoc = -1; }

  void fillScoredWindowBits(std::span<uint64_t> words, int32_t start, int32_t windowEnd) override {
    fillWindowBits(words, start, windowEnd);
  }

  void fillWindowBits(std::span<uint64_t> windowBits, int32_t windowStart, int32_t windowEnd) override {
    skipCount(SkipStats::countBulkFillCalls);
    if (windowEnd <= windowStart || docid == PostingsReader::END || docid >= windowEnd) return;

    int32_t from = std::max(windowStart, std::max(docid, first));
    int32_t to = std::min(windowEnd, lastDoc + 1);
    if (from < to) {
      int32_t firstBit = from - windowStart;
      int32_t lastBit = to - windowStart;
      int32_t firstWord = firstBit >> 6;
      int32_t lastWord = (lastBit - 1) >> 6;
      uint64_t firstMask = ~0ULL << (firstBit & 63);
      uint64_t lastMask = ~0ULL >> (63 - ((lastBit - 1) & 63));
      if (firstWord == lastWord) {
        windowBits[(size_t)firstWord] |= firstMask & lastMask;
      } else {
        windowBits[(size_t)firstWord] |= firstMask;
        std::fill(windowBits.begin() + firstWord + 1, windowBits.begin() + lastWord, ~0ULL);
        windowBits[(size_t)lastWord] |= lastMask;
      }
    }
    docid = windowEnd <= lastDoc ? windowEnd : PostingsReader::END;
  }
};

class DocRangeSupplier final : public Query::ScorerSupplier {
  IndexReader::Segment& segment;
  int32_t first;
  int32_t end;
  float score;
  bool needsScores;

  class Plan final : public Query::ScorerPlan {
    DocRangeSupplier& supplier;

  protected:
    Query::Scorer* buildScorer(MemPool& targetPool) override {
      return targetPool.make<DocRangeScorer>(supplier.first, supplier.end, supplier.score);
    }

    Query::Scorer* buildIndependentScorer(MemPool& targetPool) override {
      return targetPool.make<DocRangeScorer>(supplier.first, supplier.end, supplier.score);
    }

  public:
    [[gnu::cold]] bool supportsReset() const noexcept override {
      return unscoredResetUse() && !supplier.needsScores;
    }

    Plan(DocRangeSupplier& supplier, const Query::PlanContext& planContext,
         const Query::ScorerShape& shape, int64_t cost)
        : Query::ScorerPlan(planContext, shape, cost), supplier(supplier) {}
  };

public:
  DocRangeSupplier(IndexReader::Segment& segment, int32_t first, int32_t end, float score, bool needsScores)
      : segment(segment), first(first), end(end), score(score), needsScores(needsScores) {}

  int64_t cost() override { return end - first; }

  MembershipWork membershipWork(int32_t maxDoc) override {
    unused(maxDoc);
    double matches = (double)cost();
    return {matches, 4 * matches, 0, 32, 64, 0, true};
  }

  Query::ScorerShape describeScorer(const Query::PlanContext& buildContext) const override {
    unused(buildContext);
    return {
      .matchState = Query::MatchState::NONEMPTY,
      .directKind = Query::DirectScorerKind::OTHER,
      .reportedTwoPhase = Query::ReportedTwoPhase::NO,
      .windowFillClause = Query::ClauseShape::DIRECT,
      .termDisjunctionClause = Query::ClauseShape::NONE,
      .termConjunctionClause = Query::ClauseShape::NONE,
      .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
      .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
      .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
    };
  }

  Query::ScorerPlan* resolve(MemPool& planPool, const Query::PlanContext& planContext) override {
    return planPool.make<Plan>(*this, planContext, describeScorer(planContext), cost());
  }

  // The count is the range's length when nothing is deleted; every other
  // consumer pulls or window-fills the scorer.
  BulkPlan planBulk(BulkUse use, const BulkScorerContext& bulkContext) override {
    unused(use);
    if (bulkContext.requireConstantCount && !segment.mayHaveDeletes()) {
      return {BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO, nullptr, end - first};
    }
    return {};
  }
};

} // namespace luxir
