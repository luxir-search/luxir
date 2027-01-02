// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// BooleanQuery execution: its Weight and the scorers the Weight selects.
// Scorers come first so the Weight's inline members see complete types.

#pragma once

#include <bit>
#include <functional>
#include <type_traits>

#include "BooleanQuery.h"
#include "MultiTermQuery.h"
#include "NumericPredicateQuery.h"
#include "PhraseQuery.h"
#include "ScoreCompact.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/util/Signal.h"
#include "luxir/util/screaming.h"
#include "luxir/util/thread.h"

namespace luxir {

class BooleanQuery::MandOptScorer final : public Query::Scorer {
  struct ApproxSlot {
    Query::Scorer* scorer = nullptr;
    bool twoPhase = false;

    int32_t next() const {
      return twoPhase ? scorer->approximationNext() : scorer->next();
    }

    int32_t advance(int32_t target) const {
      return twoPhase ? scorer->approximationAdvance(target) : scorer->advance(target);
    }

    int32_t docId() const {
      return twoPhase ? scorer->approximationDocId() : scorer->docId();
    }
  };

  ApproxSlot mand;
  ApproxSlot opt;
  int32_t id = -1;
  float minCompetitiveScore = 0.0f;
  float reqMaxScore = std::numeric_limits<float>::infinity();
  std::span<ClauseFloorTarget> clauseFloors;
  int32_t windowUpTo = -1;
  float windowReqMaxScore = std::numeric_limits<float>::infinity();
  float windowMaxScore = std::numeric_limits<float>::infinity();
  bool optIsRequired = false;
  int32_t optCheckedDoc = -1;
  bool optCheckedMatch = false;
#ifndef NDEBUG
  enum class IterationProtocol : uint8_t { NONE, INTERNAL, EXTERNAL };
  IterationProtocol iterationProtocol = IterationProtocol::NONE;
#endif
  // The window walk earns its keep through skips and conjunction windows.
  // When neither happens for a stretch (small corpora, low thresholds), it
  // disables itself and only re-arms once theta has grown past the theta it
  // failed at by the near-bound margin. The global reqMaxScore collapse in
  // setMinCompetitiveScore stays active regardless. Patience must survive a
  // fragment storm: windows split at every optional-side doc, so one coarse
  // competitive group can produce dozens of useless evals before the walk
  // reaches the next group where bounds actually change.
  static constexpr int32_t kWindowWalkPatience = 64;
  int32_t uselessWindowEvals = 0;
  bool windowWalkDisabled = false;
  float windowWalkDisabledAtTheta = 0.0f;

  bool anyTwoPhase() const {
    return mand.twoPhase || opt.twoPhase;
  }

#ifndef NDEBUG
  void markInternalProtocol() {
    assert(iterationProtocol != IterationProtocol::EXTERNAL);
    iterationProtocol = IterationProtocol::INTERNAL;
  }

  void markExternalProtocol() {
    assert(iterationProtocol != IterationProtocol::INTERNAL);
    iterationProtocol = IterationProtocol::EXTERNAL;
  }
#endif

  bool optCanExist(int32_t upTo) const {
    int32_t optDoc = opt.docId();
    return optDoc != luxir::PostingsReader::END && optDoc <= upTo;
  }

  bool optMatches() {
    if (!opt.twoPhase) {
      return true;
    }
    int32_t doc = opt.docId();
    if (optCheckedDoc != doc) {
      optCheckedDoc = doc;
      skipCount(SkipStats::mandOptOptionalVerifies);
      optCheckedMatch = opt.scorer->matches();
    }
    return optCheckedMatch;
  }

  float maxScoreAt(int32_t upTo, bool refined) {
    float maxScore = refined ? mand.scorer->refineMaxScore(upTo)
                             : mand.scorer->getMaxScore(upTo);
    if (optCanExist(upTo)) {
      SumScoreBound sum;
      sum.add(maxScore);
      sum.add(optionalUpperBound(
          refined ? opt.scorer->refineMaxScore(upTo)
                  : opt.scorer->getMaxScore(upTo)));
      return sum.bound(true);
    }
    return maxScore;
  }

  ScoreBounds scoreBoundsAt(int32_t upTo, bool refined) {
    ScoreBounds bounds = refined ? mand.scorer->refineScoreBounds(upTo)
                                 : mand.scorer->getScoreBounds(upTo);
    if (optCanExist(upTo)) {
      SumScoreBounds sum;
      sum.add(bounds);
      sum.add(optionalScoreBounds(refined ? opt.scorer->refineScoreBounds(upTo)
                                         : opt.scorer->getScoreBounds(upTo)));
      return sum.bounds();
    }
    return bounds;
  }

  void refineWindowNearTheta() {
    if (!(minCompetitiveScore > 0.0f)) {
      return;
    }

    if (windowReqMaxScore >= minCompetitiveScore && std::isfinite(windowReqMaxScore)
        && (double) minCompetitiveScore >= kRefineBeta * (double) windowReqMaxScore) {
      float refinedReqMax = mand.scorer->refineMaxScore(windowUpTo);
      if (refinedReqMax < windowReqMaxScore) {
        windowReqMaxScore = refinedReqMax;
      }
    }

    if (windowMaxScore >= minCompetitiveScore && std::isfinite(windowMaxScore)
        && (double) minCompetitiveScore >= kRefineBeta * (double) windowMaxScore) {
      float refinedMax = maxScoreAt(windowUpTo, true);
      if (refinedMax < windowMaxScore) {
        windowMaxScore = refinedMax;
      }
    }
  }

  void moveToNextBlock(int32_t target) {
    skipCount(SkipStats::mandOptWindowEvals);
    windowUpTo = advanceShallow(target);
    windowReqMaxScore = mand.scorer->getMaxScore(windowUpTo);
    windowMaxScore = maxScoreAt(windowUpTo, false);
    refineWindowNearTheta();
    optIsRequired = windowReqMaxScore < minCompetitiveScore;
    if (optIsRequired) {
      skipCount(SkipStats::mandOptConjunctionWindows);
    }
  }

  int32_t advanceImpacts(int32_t target) {
    if (windowWalkDisabled) {
      if (windowWalkDisabledAtTheta >= kRefineBeta * (double) minCompetitiveScore) {
        return target;
      }
      windowWalkDisabled = false;
      uselessWindowEvals = 0;
    }
    bool evaluated = false;
    if (target > windowUpTo) {
      moveToNextBlock(target);
      evaluated = true;
    }

    for (;;) {
      if (windowMaxScore >= minCompetitiveScore) {
        // Patience is charged per window EVALUATION, never per advance:
        // in-window advances answer from the cached bound and carry no
        // signal about whether the walk is paying off.
        if (evaluated) {
          if (optIsRequired) {
            uselessWindowEvals = 0;
          } else if (++uselessWindowEvals > kWindowWalkPatience) {
            windowWalkDisabled = true;
            windowWalkDisabledAtTheta = minCompetitiveScore;
          }
        }
        return target;
      }
      uselessWindowEvals = 0;
      skipCount(SkipStats::mandOptWindowSkips);
      if (windowUpTo >= luxir::PostingsReader::END - 1) {
        return luxir::PostingsReader::END;
      }
      target = windowUpTo + 1;
      moveToNextBlock(target);
      evaluated = true;
    }
  }

  int32_t advanceInternal(int32_t target) {
    if (target == luxir::PostingsReader::END) {
      id = mand.docId() < target ? mand.advance(target) : target;
      return id;
    }

    int32_t reqDoc = target;
    advanceHead:
    for (;;) {
      if (minCompetitiveScore > 0.0f) {
        reqDoc = advanceImpacts(reqDoc);
      }
      if (mand.docId() < reqDoc) {
        reqDoc = mand.advance(reqDoc);
      }
      if (reqDoc == luxir::PostingsReader::END || !optIsRequired) {
        id = reqDoc;
        return id;
      }

      int32_t upperBound = reqMaxScore < minCompetitiveScore
        ? luxir::PostingsReader::END
        : windowUpTo;
      if (reqDoc > upperBound) {
        continue;
      }

      for (;;) {
        int32_t optDoc = opt.docId();
        if (optDoc < reqDoc) {
          optDoc = opt.advance(reqDoc);
        }
        if (optDoc > upperBound) {
          reqDoc = upperBound >= luxir::PostingsReader::END - 1
            ? luxir::PostingsReader::END
            : upperBound + 1;
          goto advanceHead;
        }

        if (optDoc != reqDoc) {
          reqDoc = mand.advance(optDoc);
          if (reqDoc > upperBound) {
            goto advanceHead;
          }
        }

        if (reqDoc == luxir::PostingsReader::END || optDoc == reqDoc) {
          id = reqDoc;
          return id;
        }
      }
    }
  }

  int32_t nextMatched(int32_t doc) {
    while (doc != luxir::PostingsReader::END && !matches()) {
      doc = approximationNext();
    }
    return doc;
  }

public:
  int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
    return id = mand.scorer->advanceApproximationWindow(min, max);
  }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    // Optionals contribute scores only; membership does not need to visit
    // them or inherit the scored iterator's competitive restrictions.
    return id = mand.scorer->advanceWindow(min, max);
  }

  void fillWindowBits(std::span<uint64_t> words, int32_t min,
                      int32_t max) override {
    mand.scorer->fillWindowBits(words, min, max);
    id = std::max(max, mand.scorer->docId());
  }

  [[gnu::cold]] void prepareMembership() override {
    mand.scorer->prepareMembership();
    opt.scorer->prepareMembership();
  }

  [[gnu::cold]] void reset() override {
    mand.scorer->reset();
    opt.scorer->reset();
    id = windowUpTo = optCheckedDoc = -1;
    minCompetitiveScore = 0.0f;
    reqMaxScore = mand.scorer->getMaxScoreForSetup(PostingsReader::END);
    windowReqMaxScore = windowMaxScore = std::numeric_limits<float>::infinity();
    optIsRequired = optCheckedMatch = windowWalkDisabled = false;
    uselessWindowEvals = 0;
    windowWalkDisabledAtTheta = 0.0f;
#ifndef NDEBUG
    iterationProtocol = IterationProtocol::NONE;
#endif
  }

  MandOptScorer(luxir::MemPool& targetPool,
                Scorer* mandScorer, bool mandTwoPhase,
                Scorer* optScorer, bool optTwoPhase,
                bool enableTwoPhase, bool optionalFloorPays = false,
                bool requiredFloorPays = false)
    : mand{mandScorer, enableTwoPhase && mandTwoPhase},
      opt{optScorer, enableTwoPhase && optTwoPhase} {
    reqMaxScore = mand.scorer->getMaxScoreForSetup(luxir::PostingsReader::END);
    if (optionalFloorPays || requiredFloorPays) {
      Scorer* clauses[] = {mandScorer, optScorer};
      float maxima[] = {optionalUpperBound(reqMaxScore), requiredFloorPays
          ? optionalUpperBound(optScorer->getMaxScoreForSetup(PostingsReader::END))
          : std::numeric_limits<float>::infinity()};
      uint8_t pays[] = {(uint8_t)requiredFloorPays,
          (uint8_t)(optionalFloorPays && reqMaxScore > 0.0f && std::isfinite(reqMaxScore))};
      clauseFloors = makeClauseFloorTargets(targetPool, clauses, maxima, pays);
    }
  }

  Scorer* requiredScorerForTests() const { return mand.scorer; }
  Scorer* optionalScorerForTests() const { return opt.scorer; }

  int32_t docId() override {
    return id;
  }

  int32_t next() override {
    assert(id != luxir::PostingsReader::END);
    int32_t doc = approximationNext();
    return anyTwoPhase() ? nextMatched(doc) : doc;
  }

  int32_t advance(int32_t docid) override {
    int32_t doc = approximationAdvance(docid);
    return anyTwoPhase() ? nextMatched(doc) : doc;
  }

  int32_t approximationNext() override {
#ifndef NDEBUG
    markInternalProtocol();
#endif
    assert(id != luxir::PostingsReader::END);
    // Without a threshold the window walk is inert and optIsRequired can
    // never be set; keep the mandatory clause on its sequential next()
    // (exhaustive consumers like exact counts scan every posting, and the
    // advance path costs measurably more per step).
    if (!(minCompetitiveScore > 0.0f)) {
      id = mand.next();
      return id;
    }
    return advanceInternal(mand.docId() + 1);
  }

  int32_t approximationAdvance(int32_t target) override {
#ifndef NDEBUG
    markInternalProtocol();
#endif
    if (!(minCompetitiveScore > 0.0f)) {
      id = mand.advance(target);
      return id;
    }
    return advanceInternal(target);
  }

  int32_t approximationDocId() override {
    return id;
  }

  std::span<DocsPosEnum*> approximationEnums() override {
    if (!mand.twoPhase) {
      return {};
    }
    // This deliberately projects only the mandatory side. The outer
    // conjunction can globally order a selective filter with a phrase's
    // postings, while matchesAt() retains the dynamic opt-is-required test.
    // The scorer's private approximation remains opaque so its local
    // block-max walk can still require the optional side.
    return mand.scorer->approximationEnums();
  }

  bool matchesAt(int32_t doc) override {
#ifndef NDEBUG
    markExternalProtocol();
#endif
    id = doc;
    if (!mand.scorer->matchesAt(doc)) {
      return false;
    }

    if (optIsRequired) {
      int32_t optDoc = opt.docId();
      if (optDoc < doc) {
        optDoc = opt.advance(doc);
      }
      if (optDoc != doc) {
        return false;
      }
      if (!optMatches()) {
        opt.next();
        return false;
      }
    } else if (opt.docId() == doc && !optMatches()) {
      opt.next();
    }
    return true;
  }

  bool matches() override {
#ifndef NDEBUG
    markInternalProtocol();
#endif
    int32_t reqDoc = mand.docId();
    if (mand.twoPhase && !mand.scorer->matches()) {
      return false;
    }

    if (optIsRequired) {
      int32_t optDoc = opt.docId();
      if (optDoc < reqDoc) {
        optDoc = opt.advance(reqDoc);
      }
      if (optDoc != reqDoc) {
        return false;
      }
      if (!optMatches()) {
        opt.next();
        return false;
      }
    } else if (opt.docId() == reqDoc && !optMatches()) {
      opt.next();
    }
    return true;
  }

  float matchCost() override {
    float cost = 1.0f;
    if (mand.twoPhase) {
      cost += mand.scorer->matchCost();
    }
    if (opt.twoPhase) {
      cost += opt.scorer->matchCost();
    }
    return cost;
  }

  float score() override {
    float score = mand.scorer->score();
    // Consult the optional scorer for this exact doc (Lucene's ReqOptSumScorer
    // style): advance it only if behind, then add its score on an exact hit.
    int32_t optDoc = opt.docId();
    if (optDoc < id) {
      optDoc = opt.advance(id);
    }
    if (optDoc == id && !optMatches()) {
      optDoc = opt.next();
    }
    if (optDoc == id) {
      score += opt.scorer->score();
    }
    return score;
  }

  void setMinCompetitiveScore(float minScore) override {
    // Term clauses keep theta at the MandOpt level: a derived floor switches
    // their bulk fill from vectorized block scoring to scalar impact hopping,
    // which can cost far more than the skips it adds.
    if (minScore > minCompetitiveScore) {
      minCompetitiveScore = minScore;
      windowUpTo = -1;
    }
    if (reqMaxScore < minScore) {
      optIsRequired = true;
      if (reqMaxScore == 0.0f) {
        opt.scorer->setMinCompetitiveScore(minScore);
      }
    }
    if (!clauseFloors.empty()) forwardClauseFloors(clauseFloors, minScore, 2);
  }

  float getMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, false);
  }

  float refineMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, true);
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return scoreBoundsAt(upTo, false);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return scoreBoundsAt(upTo, true);
  }

  int32_t advanceShallow(int32_t target) override {
    int32_t upTo = mand.scorer->advanceShallow(target);
    int32_t optDoc = opt.docId();
    if (optDoc != luxir::PostingsReader::END) {
      if (optDoc <= target) {
        upTo = std::min(upTo, opt.scorer->advanceShallow(target));
      } else {
        upTo = std::min(upTo, optDoc - 1);
      }
    }
    return upTo;
  }
}; // MandOptScorer

class BooleanQuery::FilterOnlyBulkScorer final : public BulkScorer {
  BulkScorer* lead;
  std::span<uint64_t> filterWords;
  std::span<uint64_t> combinedWords;  // right for the window at hand only
  DomainWindow domain;
  int32_t filterCard;
  int32_t maxDoc;

  // Intersect the filter clauses and the caller's filter in [min, end), the
  // window that domain found. Returns the size that both would have if every
  // window were like this one, 0 only for an empty window: the lead weighs the
  // size of its filter against its own cost, and that is for the segment.
  int32_t combine(DocSet* incoming, int32_t min, int32_t end) {
    size_t first = (size_t) min >> 6, last = (size_t) (end - 1) >> 6;
    int32_t card = 0;
    if (asArray(incoming) == nullptr) {
      const auto& bits = ((BitDocSet*) incoming)->bits();
      for (size_t word = first; word <= last; word++) {
        combinedWords[word] = filterWords[word] & bits.words[word];
        card += (int32_t) std::popcount(combinedWords[word]);
      }
      return segmentCard(card, end - min, incoming);
    }
    std::fill(combinedWords.begin() + first, combinedWords.begin() + last + 1, 0);
    for (int32_t doc : domain.arrayDocs()) {
      uint64_t bit = filterWords[(size_t) doc >> 6] & (1ULL << (doc & 63));
      combinedWords[(size_t) doc >> 6] |= bit;
      card += bit != 0;
    }
    return segmentCard(card, end - min, incoming);
  }

  // Never more than either filter has: the window of an array ends behind the
  // last doc in it, so it can be short.
  int32_t segmentCard(int32_t windowCard, int32_t span, DocSet* incoming) const {
    int64_t scaled = (int64_t) windowCard * maxDoc / span;
    return (int32_t) std::min({scaled, (int64_t) filterCard, (int64_t) incoming->card()});
  }

  // Run the lead's next window under the filter clauses and the caller's
  // filter, which can be another one with every call.
  template <class F>
  int32_t withFilter(DocSet* incoming, int32_t min, int32_t max, F&& leadWindow) {
    max = std::min(max, maxDoc);
    if (filterWords.empty()) {
      // Single filter clause: the lead already IS the whole filter.
      return leadWindow(incoming, min, max);
    }
    if (incoming == nullptr) {
      BitDocSet filter(FixedBitSet(filterWords.data(), maxDoc), filterCard);
      return leadWindow(&filter, min, max);
    }
    while ((min = domain.next(incoming, min)) < max) {
      int32_t end = domain.end(incoming, min, min + std::min(max - min, (int32_t) DocsEnumMeta::L1_DOCS));
      if (int32_t card = combine(incoming, min, end)) {
        BitDocSet filter(FixedBitSet(combinedWords.data(), maxDoc), card);
        int32_t next = leadWindow(&filter, min, end);
        return next == PostingsReader::END && end < max ? end : next;
      }
      min = end;
    }
    return PostingsReader::END;
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    lead->prepareMembership();
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    lead->reposition(target);
    domain = {};
  }

  FilterOnlyBulkScorer(BulkScorer* lead,
                       std::span<uint64_t> filterWords,
                       std::span<uint64_t> combinedWords,
                       int32_t filterCard, int32_t maxDoc)
    : lead(lead), filterWords(filterWords), combinedWords(combinedWords),
      filterCard(filterCard), maxDoc(maxDoc) {}

  BulkScorer* leadForTests() const { return lead; }

  void setTopKDepth(int32_t topK, bool allowPruning) override {
    unused(allowPruning);
    lead->setTopKDepth(topK, false);
  }

  void pauseAt(int32_t doc) override { lead->pauseAt(doc); }

  bool supportsMatchWindows() const override {
    return lead->supportsMatchWindows();
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* incoming,
                          int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    // Filter clauses are non-scoring: emitted docs carry the Boolean's
    // constant score (0), never the lead clause's own scores, and the
    // lead must not prune on its own impacts.
    unused(minCompetitiveScore);
    out = {.min = min, .max = min};
    int32_t next = withFilter(incoming, min, max, [&](DocSet* filter, int32_t start, int32_t end) {
      return lead->scoreNextWindow(out, filter, start, end, 0.0f);
    });
    std::fill(out.scores.begin(), out.scores.begin() + out.size, 0.0f);
    return next;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* incoming,
                          int32_t min, int32_t max) override {
    out = {.min = min, .max = min};
    return withFilter(incoming, min, max, [&](DocSet* filter, int32_t start, int32_t end) {
      return lead->matchNextWindow(out, filter, start, end);
    });
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* incoming, int32_t min, int32_t max) override {
    return withFilter(incoming, min, max, [&](DocSet* filter, int32_t start, int32_t end) {
      return lead->countNextWindow(count, domainOut, filter, start, end);
    });
  }
};

class BooleanQuery::MandOptBulkScorer final : public BulkScorer {
  constexpr static int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
  constexpr static int32_t kWindowWords = kWindowSize / 64;
  static_assert((kWindowSize % 64) == 0);

  Query::Scorer* mand;
  std::span<Query::Scorer*> opts;
  std::span<int64_t> optLeadCosts;
  std::span<float> optWindowMax;
  std::span<int32_t> optOrder;
  std::span<double> optRemainingMax;
  std::span<uint64_t> windowBits;
  // Valid only for set bits in windowBits; first touch overwrites the row.
  std::span<float> windowScores;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  WindowFilter* windowFilter = nullptr;

  int32_t maxDoc;
  int64_t mandCost;
  int32_t windowStart = 0;
  int32_t windowEnd = 0;
  int32_t liveOptCount = 0;
  float minCompetitiveScore = std::numeric_limits<float>::lowest();
  double scoreBoundFactor = 1.0;
  float mandWindowMax = std::numeric_limits<float>::infinity();
  double optWindowMaxSum = 0.0;
  std::span<ClauseFloorTarget> clauseFloors;
  DomainWindow domain;

  static bool lessMaxScore(float a, float b) {
    bool finiteA = std::isfinite(a);
    bool finiteB = std::isfinite(b);
    if (finiteA != finiteB) return finiteA;
    return a < b;
  }

  bool greaterWindowOrder(int32_t a, int32_t b) const {
    float maxA = optWindowMax[(size_t) a];
    float maxB = optWindowMax[(size_t) b];
    if (maxA != maxB) return lessMaxScore(maxB, maxA);
    return a < b;
  }

  bool competitiveEnabled() const {
    return minCompetitiveScore > 0.0f;
  }

  bool canReach(float score, double bound) const {
    return scoreCanReach(score, bound, minCompetitiveScore, scoreBoundFactor);
  }

  void clearWindowBits() {
    std::fill(windowBits.begin(), windowBits.end(), 0);
  }

  void addWindowScore(int32_t index, float score) {
    uint64_t& word = windowBits[(size_t) (index >> 6)];
    uint64_t mask = 1ULL << (index & 63);
    if ((word & mask) == 0) {
      word |= mask;
      windowScores[(size_t) index] = score;
    } else {
      windowScores[(size_t) index] += score;
    }
  }

  bool acceptsDoc(DocSet* filter, int32_t doc) const {
    return (filter == nullptr || filter->get(doc))
        && (windowFilter == nullptr || windowFilter->accepts(doc));
  }

  void setWindowBounds(int32_t start, int32_t max) {
    windowStart = start;
    int32_t requestedEnd = windowStart + kWindowSize;
    if (requestedEnd < windowStart) {
      requestedEnd = max;
    }
    windowEnd = std::min(std::min(requestedEnd, max), maxDoc);
  }

  void prepareOutputWindow(ScoreWindow& out) {
    out.min = windowStart;
    out.max = windowEnd;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;
  }

  int32_t computeSkipUpTo(int32_t target, int32_t max) {
    int32_t upTo = mand->advanceShallow(target);
    if (upTo >= max) {
      upTo = max - 1;
    }
    for (size_t i = 0; i < opts.size(); i++) {
      auto* opt = opts[i];
      int32_t doc = opt->docId();
      if (doc == PostingsReader::END) {
        continue;
      }
      if (doc <= target) {
        upTo = std::min(upTo, opt->advanceShallow(target));
      } else {
        upTo = std::min(upTo, doc - 1);
      }
    }
    if (upTo >= max) {
      upTo = max - 1;
    }
    return std::max(upTo, target);
  }

  float skipMaxScoreAt(int32_t upTo, bool refined) {
    SumScoreBound sum;
    sum.add(refined ? mand->refineMaxScore(upTo) : mand->getMaxScore(upTo));
    for (size_t i = 0; i < opts.size(); i++) {
      auto* opt = opts[i];
      int32_t doc = opt->docId();
      if (doc != PostingsReader::END && doc <= upTo) {
        sum.add(optionalUpperBound(
            refined ? opt->refineMaxScore(upTo)
                    : opt->getMaxScore(upTo)));
      }
    }
    return sum.bound(true);
  }

  int32_t skipToCompetitiveWindow(int32_t start, int32_t max) {
    int32_t target = start;
    while (target < max) {
      int32_t upTo = computeSkipUpTo(target, max);
      float maxScore = skipMaxScoreAt(upTo, false);
      if (maxScore >= minCompetitiveScore && std::isfinite(maxScore)
          && (double) minCompetitiveScore >= kRefineBeta * maxScore) {
        float refined = skipMaxScoreAt(upTo, true);
        if (refined < maxScore) {
          maxScore = refined;
        }
      }
      if (!(maxScore < minCompetitiveScore)) {
        return target;
      }
      skipCount(SkipStats::mandOptBulkWindowSkips);
      if (upTo >= max - 1 || upTo >= PostingsReader::END - 1) {
        return PostingsReader::END;
      }
      target = upTo + 1;
    }
    return target;
  }

  void sortWindowOrder() {
    for (int32_t i = 1; i < liveOptCount; i++) {
      int32_t idx = optOrder[(size_t) i];
      int32_t j = i;
      while (j > 0 && greaterWindowOrder(idx, optOrder[(size_t) j - 1])) {
        optOrder[(size_t) j] = optOrder[(size_t) j - 1];
        j--;
      }
      optOrder[(size_t) j] = idx;
    }
  }

  void buildRemainingMax() {
    optRemainingMax[(size_t) liveOptCount] = 0.0;
    for (int32_t i = liveOptCount; i-- > 0; ) {
      int32_t idx = optOrder[(size_t) i];
      optRemainingMax[(size_t) i] =
          optRemainingMax[(size_t) i + 1] + (double) optWindowMax[(size_t) idx];
    }
    optWindowMaxSum = optRemainingMax[0];
  }

  void updateProductionMaxScores() {
    int32_t mandDoc = mand->docId();
    if (mandDoc >= windowEnd) {
      mandWindowMax = 0.0f;
    } else {
      mand->advanceShallowForSetup(windowStart);
      mandWindowMax = mand->getMaxScoreForSetup(windowEnd - 1);
    }

    liveOptCount = 0;
    for (size_t i = 0; i < opts.size(); i++) {
      auto* opt = opts[i];
      int32_t doc = opt->docId();
      if (doc >= windowEnd) {
        optWindowMax[i] = 0.0f;
        continue;
      }
      opt->advanceShallowForSetup(windowStart);
      optWindowMax[i] = optionalUpperBound(
          opt->getMaxScoreForSetup(windowEnd - 1));
      optOrder[(size_t) liveOptCount++] = (int32_t) i;
    }
    sortWindowOrder();
    buildRemainingMax();
  }

  void updateLiveOptsWithoutBounds() {
    mandWindowMax = std::numeric_limits<float>::infinity();
    liveOptCount = 0;
    optWindowMaxSum = 0.0;
    for (size_t i = 0; i < opts.size(); i++) {
      optWindowMax[i] = 0.0f;
      if (opts[i]->docId() < windowEnd) {
        optOrder[(size_t) liveOptCount++] = (int32_t) i;
      }
    }
    optRemainingMax[(size_t) liveOptCount] = 0.0;
    for (int32_t i = liveOptCount; i-- > 0; ) {
      optRemainingMax[(size_t) i] = 0.0;
    }
  }

  void setupProductionWindow(int32_t start, int32_t max) {
    setWindowBounds(start, max);
    if (competitiveEnabled()) {
      updateProductionMaxScores();
    } else {
      updateLiveOptsWithoutBounds();
    }
    skipCount(SkipStats::mandOptBulkWindows);
  }

  void recordCompaction(int32_t before, int32_t after) {
    if (SkipStats::enabled && after < before) {
      SkipStats::mandOptBulkCompactions += (int64_t) (before - after);
    }
  }

  int32_t compactCompetitive(ScoreWindow& out, double bound) {
    float threshold = competitiveScoreThreshold(minCompetitiveScore, scoreBoundFactor, bound);
    int32_t write = compactByScoreThreshold(out.docs.data(), out.scores.data(),
                                            out.size, threshold);
    recordCompaction(out.size, write);
    return write;
  }

  void finishCompetitive(ScoreWindow& out) {
    if (competitiveEnabled()) {
      out.size = compactByScoreNotLessThanThreshold(out.docs.data(), out.scores.data(),
                                                    out.size, minCompetitiveScore);
    }
  }

  int64_t liveOptLeadCostSum() const {
    int64_t sum = 0;
    for (int32_t i = 0; i < liveOptCount; i++) {
      int64_t cost = optLeadCosts[(size_t) optOrder[(size_t) i]];
      if (cost <= 0) {
        continue;
      }
      int64_t room = std::numeric_limits<int64_t>::max() - sum;
      if (cost >= room) {
        return std::numeric_limits<int64_t>::max();
      }
      sum += cost;
    }
    return sum;
  }

  bool useOptDrivenFill() const {
    return competitiveEnabled() && !canReach(0.0f, (double) mandWindowMax)
        && liveOptLeadCostSum() < mandCost;
  }

  void applyOptSweeps(ScoreWindow& out) {
    if (competitiveEnabled()) {
      out.size = compactCompetitive(out, optRemainingMax[0]);
    }
    for (int32_t i = 0; i < liveOptCount && out.size > 0; i++) {
      int32_t idx = optOrder[(size_t) i];
      skipCount(SkipStats::mandOptBulkSweeps);
      out.size = opts[(size_t) idx]->applyToCandidates(out.docs.data(), out.scores.data(),
                                                       out.size, false);
      if (competitiveEnabled() && i + 1 < liveOptCount) {
        out.size = compactCompetitive(out, optRemainingMax[(size_t) i + 1]);
      }
    }
    finishCompetitive(out);
  }

  bool fillMandDrivenCandidates(ScoreWindow& out, DocSet* filter) {
    prepareOutputWindow(out);
    if (mand->docId() < windowStart && mand->advance(windowStart) == PostingsReader::END) {
      return false;
    }

    if (filter == nullptr && windowFilter == nullptr) {
      int32_t n;
      while ((n = mand->fillScoreBlock(out.docs.data() + out.size,
                                       out.scores.data() + out.size,
                                       kWindowSize - out.size, windowEnd)) > 0) {
        skipCount(SkipStats::maxScoreDirectFills);
        out.size += n;
        assert(out.size <= kWindowSize);
      }
      applyOptSweeps(out);
      return mand->docId() != PostingsReader::END;
    }

    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    DocSetProbe accepted(filter);
    int32_t n;
    while ((n = mand->fillScoreBlock(blockDocs, blockScores,
                                     Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
      accepted.intersect({blockDocs, (size_t) n}, [&](int32_t doc, int32_t i) LUXIR_INLINE {
        if (!acceptsDoc(nullptr, doc)) return;
        assert(out.size < kWindowSize);
        out.docs[(size_t) out.size] = doc;
        out.scores[(size_t) out.size] = blockScores[i];
        out.size++;
      });
    }
    applyOptSweeps(out);
    return mand->docId() != PostingsReader::END;
  }

  void extractOptDrivenCandidates(ScoreWindow& out) {
    int32_t innerSize = windowEnd - windowStart;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        out.docs[(size_t) out.size] = windowStart + index;
        out.scores[(size_t) out.size] = windowScores[(size_t) index];
        out.size++;
        bits &= bits - 1;
      }
    }
  }

  // Aligned: 32 bytes off a cache line costs a scored page 1 to 3%.
  [[gnu::aligned(64)]] bool fillOptDrivenCandidates(ScoreWindow& out, DocSet* filter) {
    skipCount(SkipStats::mandOptBulkOptDrivenWindows);
    prepareOutputWindow(out);
    clearWindowBits();
    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    for (int32_t i = 0; i < liveOptCount; i++) {
      auto* opt = opts[(size_t) optOrder[(size_t) i]];
      if (opt->docId() < windowStart) {
        opt->advance(windowStart);
      }
      DocSetProbe accepted(filter);
      int32_t n;
      while ((n = opt->fillScoreBlock(blockDocs, blockScores,
                                      Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
        accepted.intersect({blockDocs, (size_t) n}, [&](int32_t doc, int32_t j) LUXIR_INLINE {
          if (acceptsDoc(nullptr, doc)) addWindowScore(doc - windowStart, blockScores[j]);
        });
      }
    }

    extractOptDrivenCandidates(out);
    if (competitiveEnabled()) {
      out.size = compactCompetitive(out, (double) mandWindowMax);
    }
    if (out.size == 0) {
      return mand->docId() != PostingsReader::END;
    }
    if (mand->docId() < windowStart && mand->advance(windowStart) == PostingsReader::END) {
      out.size = 0;
      return false;
    }
    int32_t before = out.size;
    out.size = mand->applyToCandidates(out.docs.data(), out.scores.data(),
                                       out.size, true);
    recordCompaction(before, out.size);
    finishCompetitive(out);
    return mand->docId() != PostingsReader::END;
  }

public:
  // What it costs to lead with an optional clause of `cost` docs, in
  // mandatory postings. Leading saves a sweep over the clause, which for a set
  // only tests bits while the mandatory list is scored in blocks, so a set has
  // to be far smaller to pay. Measured over sets from 1:30 to 3:2.
  static int64_t leadCost(int64_t cost, bool set) {
    int64_t each = set ? 8 : 1;
    return cost > std::numeric_limits<int64_t>::max() / each
        ? std::numeric_limits<int64_t>::max() : cost * each;
  }

  [[gnu::cold]] void prepareMembership() override {
    mand->prepareMembership();
    for (auto* scorer : opts) scorer->prepareMembership();
    if (windowFilter != nullptr) windowFilter->prepareMembership();
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    mand->reset();
    for (auto* scorer : opts) scorer->reset();
    if (windowFilter != nullptr) windowFilter->reset();
    domain = {};
    windowStart = windowEnd = liveOptCount = 0;
    minCompetitiveScore = std::numeric_limits<float>::lowest();
    mandWindowMax = std::numeric_limits<float>::infinity();
    optWindowMaxSum = 0.0;
  }

  MandOptBulkScorer(luxir::MemPool& pool, Query::Scorer* mand,
                    std::span<Query::Scorer*> opts, std::span<int64_t> optLeadCosts,
                    int32_t maxDoc, int64_t mandCost,
                    std::span<const uint8_t> floorPays = {}, bool requiredFloorPays = false)
      : mand(mand),
        opts(opts),
        optLeadCosts(optLeadCosts),
        optWindowMax(pool.make_arr<float>(opts.size()), opts.size()),
        optOrder(pool.make_arr<int32_t>(opts.size()), opts.size()),
        optRemainingMax(pool.make_arr<double>(opts.size() + 1), opts.size() + 1),
        windowBits(pool.make_arr<uint64_t>((size_t) kWindowWords), (size_t) kWindowWords),
        windowScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
        outDocs(pool.make_arr<int32_t>((size_t) kWindowSize), (size_t) kWindowSize),
        outScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
        maxDoc(maxDoc),
        mandCost(mandCost) {
    assert(mand != nullptr);
    assert(!opts.empty());
    assert(floorPays.empty() || floorPays.size() == opts.size());
    scoreBoundFactor = 1.0 + (double) (opts.size() + 1) * 0x1p-24;
    bool optionalFloorPays = std::any_of(floorPays.begin(), floorPays.end(),
                                         [](uint8_t pays) { return pays != 0; });
    if (requiredFloorPays || optionalFloorPays) {
      boost::container::small_vector<Query::Scorer*, 16> clauses(opts.size() + 1);
      boost::container::small_vector<float, 16> maxima(clauses.size());
      boost::container::small_vector<uint8_t, 16> pays(clauses.size());
      clauses[0] = mand;
      maxima[0] = optionalFloorPays
          ? optionalUpperBound(mand->getMaxScoreForSetup(PostingsReader::END))
          : std::numeric_limits<float>::infinity();
      pays[0] = (uint8_t)requiredFloorPays;
      for (size_t i = 0; i < opts.size(); i++) {
        clauses[i + 1] = opts[i];
        maxima[i + 1] = optionalUpperBound(opts[i]->getMaxScoreForSetup(PostingsReader::END));
        pays[i + 1] = floorPays.empty() ? 0 : floorPays[i];
      }
      clauseFloors = makeClauseFloorTargets(pool, clauses, maxima, pays);
    }
  }

  std::span<Query::Scorer*> optionalScorersForTests() const { return opts; }
  Query::Scorer* requiredScorerForTests() const { return mand; }

  bool attachWindowFilter(WindowFilter* filter) override {
    assert(!filter->probes());
    if (filter->probes()) return false;
    assert(windowFilter == nullptr);
    windowFilter = filter;
    return true;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }
    if (minCompetitiveScore > this->minCompetitiveScore) {
      this->minCompetitiveScore = minCompetitiveScore;
      if (!clauseFloors.empty()) {
        forwardClauseFloors(clauseFloors, minCompetitiveScore, opts.size() + 1);
      }
    }

    int32_t start = domain.next(filter, min);
    if (competitiveEnabled() && start < max) {
      start = skipToCompetitiveWindow(start, max);
    }
    if (start >= max) {
      out.max = max;
      return PostingsReader::END;
    }

    setupProductionWindow(start, max);
    // Candidates require an unconsumed mandatory doc inside the window; an
    // empty window must not pay the fill (opt-driven would decode every
    // optional posting only to intersect against nothing).
    int32_t mandDoc = mand->docId();
    if (mandDoc >= windowEnd) {
      out.min = windowStart;
      out.max = windowEnd;
      if (mandDoc == PostingsReader::END) {
        out.max = max;
        return PostingsReader::END;
      }
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    if (windowFilter != nullptr
        && !windowFilter->prepare(windowStart, windowEnd)) {
      prepareOutputWindow(out);
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    bool mandMayContinue = useOptDrivenFill()
        ? fillOptDrivenCandidates(out, filter)
        : fillMandDrivenCandidates(out, filter);
    if (!mandMayContinue && out.size == 0) {
      out.max = max;
      return PostingsReader::END;
    }
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    setWindowBounds(std::min(domain.next(filter, min), max), max);
    windowEnd = domain.end(filter, windowStart, windowEnd);
    prepareOutputWindow(out);
    if (windowStart >= windowEnd
        || (filter != nullptr && filter->card() == 0)) {
      return PostingsReader::END;
    }
    skipCount(SkipStats::mandOptBulkWindows);
    if (windowFilter != nullptr
        && !windowFilter->prepare(windowStart, windowEnd)) {
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    clearWindowBits();
    // Optionals never change membership. Use the mandatory producer's
    // bounded fill instead of its scored block fill, which may verify an
    // arbitrarily long suffix while looking for the next exact hit.
    mand->fillWindowBits(windowBits, windowStart, windowEnd);
    domain.intersect(filter, windowBits, windowStart, windowEnd);
    for (size_t word = 0; word < windowBits.size(); word++) {
      uint64_t bits = windowBits[word];
      while (bits != 0) {
        int32_t doc = windowStart + (int32_t)(word << 6)
            + (int32_t)std::countr_zero(bits);
        if (doc >= windowEnd) break;
        if (acceptsDoc(nullptr, doc)) out.docs[(size_t)out.size++] = doc;
        bits &= bits - 1;
      }
    }
    // The fill leaves the mandatory cursor at a lower bound on its next
    // match, possibly END: resume there rather than at the window end.
    int32_t resume = std::max(windowEnd, mand->docId());
    return resume >= max ? PostingsReader::END : resume;
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    ScoreWindow out;
    int32_t next = matchNextWindow(out, filter, min, max);
    count += out.size;
    if (domainOut != nullptr) {
      skipCount(SkipStats::bulkDomainWindowsFed);
      for (int32_t doc : out.docs.first((size_t)out.size)) domainOut->add(doc);
    }
    return next;
  }
}; // MandOptBulkScorer

// Add rank-only SHOULD scores to an exact required-body bulk stream.
// Membership and the mandatory score are owned by required; optionals can
// only add score, so sweeping them over the surviving batch preserves the
// Boolean match set and score-addition order. This decorator deliberately
// disables pruning: the required-body bounds do not include the optional
// contribution.
class BooleanQuery::OptionalScoreBulkScorer final : public BulkScorer {
  BulkScorer* required;
  std::span<Query::Scorer*> optional;

public:
  [[gnu::cold]] void prepareMembership() override {
    required->prepareMembership();
    for (auto* scorer : optional) scorer->prepareMembership();
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    required->reposition(target);
    for (auto* scorer : optional) scorer->reset();
  }

  OptionalScoreBulkScorer(BulkScorer* required,
                          std::span<Query::Scorer*> optional)
      : required(required), optional(optional) {
    assert(required != nullptr);
    assert(!optional.empty());
  }

  void setTopKDepth(int32_t topK, bool allowPruning) override {
    assert(!allowPruning);
    unused(allowPruning);
    required->setTopKDepth(topK, false);
  }

  void pauseAt(int32_t doc) override { required->pauseAt(doc); }

  bool willCountDense() const override {
    return required->willCountDense();
  }

  bool supportsMatchWindows() const override {
    return required->supportsMatchWindows();
  }

  bool attachWindowFilter(WindowFilter* filter) override {
    return required->attachWindowFilter(filter);
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    unused(minCompetitiveScore);
    int32_t next = required->scoreNextWindow(
        out, filter, min, max, std::numeric_limits<float>::lowest());
    for (auto* scorer : optional) {
      int32_t size = scorer->applyToCandidates(
          out.docs.data(), out.scores.data(), out.size, false);
      assert(size == out.size);
      unused(size);
    }
    return next;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    return required->matchNextWindow(out, filter, min, max);
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min,
                          int32_t max) override {
    return required->countNextWindow(
        count, domainOut, filter, min, max);
  }
};

class BooleanQuery::MandNotScorer final : public Query::Scorer {
  Scorer* mandScorer;
  Scorer* notScorer;
  int32_t id = -1;
  int32_t notid = -1;
  bool notTwoPhase;
public:
  Query::Scorer* requiredScorerForTests() const { return mandScorer; }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    min = std::max(min, id);
    if (min >= max) return min;
    while (min < max) {
      [[maybe_unused]] int32_t before = id;
      id = mandScorer->advanceWindow(min, max);
      assert(id >= before);
      if (id >= max) return id;
      notid = notScorer->advanceWindow(id, id + 1);
      if (notid != id) return id;
      min = id + 1;
    }
    return id = max;
  }

  [[gnu::cold]] void prepareMembership() override {
    mandScorer->prepareMembership();
    notScorer->prepareMembership();
  }

  [[gnu::cold]] void reset() override {
    mandScorer->reset();
    notScorer->reset();
    id = notid = -1;
  }

  static inline bool disableNotTwoPhaseForTests = false;

  MandNotScorer(luxir::MemPool& targetPool,
                Scorer* mandScorer, Scorer* notScorer,
                bool prohibitedTwoPhase, bool enableTwoPhase)
    : mandScorer(mandScorer), notScorer(notScorer),
      notTwoPhase(enableTwoPhase && prohibitedTwoPhase) {
    unused(targetPool);
  }

  int32_t docId() override {
    return id;
  }

  int32_t next() override {
    assert(id != luxir::PostingsReader::END);
    id = mandScorer->next();
    return doNext();
  }

  int32_t advance(int32_t docid) override {
    id = mandScorer->advance(docid);
    return doNext();
  }

  float score() override {
    return mandScorer->score();
  }

  void setMinCompetitiveScore(float minScore) override {
    mandScorer->setMinCompetitiveScore(minScore);
  }

  float getMaxScore(int32_t upTo) override {
    return mandScorer->getMaxScore(upTo);
  }

  float refineMaxScore(int32_t upTo) override {
    return mandScorer->refineMaxScore(upTo);
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return mandScorer->getScoreBounds(upTo);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return mandScorer->refineScoreBounds(upTo);
  }

  int32_t advanceShallow(int32_t target) override {
    return mandScorer->advanceShallow(target);
  }

  float getMaxScoreForSetup(int32_t upTo) override {
    return mandScorer->getMaxScoreForSetup(upTo);
  }

  int32_t advanceShallowForSetup(int32_t target) override {
    return mandScorer->advanceShallowForSetup(target);
  }

private:

  // mandScorer should be advanced and id set before calling this
  int32_t doNext() {
    while (id != luxir::PostingsReader::END) {
      if (notid < id) {
        notid = notTwoPhase ? notScorer->approximationAdvance(id)
                            : notScorer->advance(id);
      }
      if (notid > id) {
        return id;
      }
      if (notTwoPhase && !notScorer->matches()) {
        return id;
      }
      // at this point, notid == id, so we need to try another id by calling next again.
      id = mandScorer->next();
    }
    return id;  // only way to reach here is if we hit the end
  }
}; // MandNotScorer


class BooleanQuery::ConjunctionScorer final : public Query::Scorer {
  struct ApproxSlot {
    enum class Kind : uint8_t {
      SINGLE_PHASE,
      TWO_PHASE,
      DOCS_ENUM
    };

    Query::Scorer* scorer = nullptr;
    DocsPosEnum* docsEnum = nullptr;
    int64_t cost = 0;
    Kind kind = Kind::SINGLE_PHASE;

    int32_t next() const {
      switch (kind) {
        case Kind::SINGLE_PHASE: return scorer->next();
        case Kind::TWO_PHASE: return scorer->approximationNext();
        case Kind::DOCS_ENUM: return docsEnum->next();
      }
      std::unreachable();
    }

    int32_t advance(int32_t target) const {
      switch (kind) {
        case Kind::SINGLE_PHASE: return scorer->advance(target);
        case Kind::TWO_PHASE: return scorer->approximationAdvance(target);
        case Kind::DOCS_ENUM: return docsEnum->advance(target);
      }
      std::unreachable();
    }

    int32_t docId() const {
      switch (kind) {
        case Kind::SINGLE_PHASE: return scorer->docId();
        case Kind::TWO_PHASE: return scorer->approximationDocId();
        case Kind::DOCS_ENUM: return docsEnum->docId();
      }
      std::unreachable();
    }
  };

  struct VerifierSlot {
    Query::Scorer* scorer = nullptr;
    size_t approxIndex = 0;
    float matchCost = 0.0f;
    bool externallyDriven = false;

    bool matches(int32_t doc) const {
      return externallyDriven ? scorer->matchesAt(doc) : scorer->matches();
    }
  };

  enum class ExactApproxKind : uint8_t {
    DOCS_ENUM,
    TERM_SCORER,
    DOC_SET,
  };

  std::span<Query::Scorer*> scorers; // subset of required clauses that contributes to score()
  std::span<Query::Scorer*> conjunctionClauses; // every direct required clause
  std::span<ApproxSlot> approximations; // every required clause, ascending cost (lead first)
  std::span<VerifierSlot> verifiers; // two-phase clauses sorted by matchCost
  std::span<ExactApproxKind> exactApproxKinds;

  int32_t docid = -1;
  // The last doc the verifiers decided in advanceWindow().
  int32_t checkedDoc = -1;
  bool checkedMatch = false;
  float minCompetitiveScore = 0.0f;
  // Lead docs <= competitiveUpTo lie in block ranges whose summed clause
  // bounds passed the threshold check; they skip re-evaluation.  Reset when
  // the threshold rises.
  int32_t competitiveUpTo = -1;
  // Consecutive competitive (non-skipping) evaluations back off: each
  // failure extends the certified horizon geometrically, so hopeless bound
  // checks decay to O(log) per threshold epoch instead of one evaluation
  // per posting block of the densest clause (a stopword-ish phrase member
  // otherwise pays impact walks on every block that never prune).  A
  // successful skip or a threshold rise resets to fine granularity;
  // instances that have proven able to skip (skipSeen) ramp far more
  // gently so intermittent skip opportunities survive.  The policy only
  // changes how often bounds are consulted - admitted ranges are still
  // fully intersected and verified, so results are exact regardless.
  int failStreak = 0;
  bool skipSeen = false;
  bool competitivePruning;
  int64_t skippedRangeCount = 0;

  // Skip past doc-block ranges where the SUM of the scoring clauses' score
  // bounds cannot reach the collector's threshold (Lucene's
  // BlockMaxConjunctionScorer shape).  Returns a possibly-competitive target
  // or END.  A clause without impact data bounds as +infinity; that caches
  // as competitive-through-upTo, so the check stays one compare per lead
  // move rather than a permanent re-evaluation.
  int32_t advanceTarget(int32_t target) {
    if (target <= competitiveUpTo || !(minCompetitiveScore > 0.0f)
        || disablePruningForTests) {
      return target;
    }
    for (;;) {
      if (target >= luxir::PostingsReader::END - 1) {
        return luxir::PostingsReader::END;
      }
      skipCount(SkipStats::conjRangeEvals);
      int32_t evalStartTarget = target;
      int32_t upTo = luxir::PostingsReader::END;
      for (auto* scorer : scorers) {
        upTo = std::min(upTo, scorer->advanceShallow(target));
      }
      float maxScore = getMaxScore(upTo);
      // The pull conjunction refines near-theta ranges to block granularity.
      // Its members can be two-phase, so a skipped range can avoid position
      // verification. The all-term bulk scorer stays group-granular to avoid
      // refining every candidate window.
      bool competitive = !(maxScore < minCompetitiveScore);
      if (competitive && std::isfinite(maxScore)
          && (double) minCompetitiveScore >= kRefineBeta * maxScore) {
        // Sum the refined bounds afresh. Replacing a large cheap bound by
        // subtraction can lose the smaller addends in the original total.
        competitive = !(refineMaxScore(upTo) < minCompetitiveScore);
        if (competitive) {
          int32_t refinedUpTo = luxir::PostingsReader::END;
          for (auto* scorer : scorers) {
            refinedUpTo = std::min(refinedUpTo, scorer->advanceShallow(target));
          }
          if (refinedUpTo < upTo) {
            upTo = refinedUpTo;
            competitive = !(refineMaxScore(upTo) < minCompetitiveScore);
          }
        }
      }
      if (competitive) {
        competitiveUpTo = upTo;
        if (failStreak > 0 && upTo < luxir::PostingsReader::END - 1) {
          constexpr int kBackoffShiftCap = 15;
          int kBackoffInitialShift = skipSeen ? 15 : 3;
          int shift = failStreak - 1 - kBackoffInitialShift;
          int64_t span = (int64_t) upTo - (int64_t) evalStartTarget + 1;
          int64_t extension = shift >= 0
              ? span << std::min(shift, kBackoffShiftCap)
              : std::max<int64_t>(1, span >> -shift);
          int64_t extended = (int64_t) upTo + extension;
          int64_t maxDoc = (int64_t) luxir::PostingsReader::END - 1;
          int32_t backedOffUpTo = (int32_t) std::min(extended, maxDoc);
          if (backedOffUpTo > upTo) {
            competitiveUpTo = backedOffUpTo;
            skipCount(SkipStats::conjEvalBackoffs);
          }
        }
        if (failStreak <= 15 + 15) {
          failStreak++;
        }
        return target;
      }
      skippedRangeCount++;
      skipCount(SkipStats::conjRangeSkips);
      failStreak = 0;
      skipSeen = true;
      if (upTo >= luxir::PostingsReader::END - 1) {
        return luxir::PostingsReader::END;
      }
      target = upTo + 1;
    }
  }

  // Route a lead landing doc through advanceTarget so every candidate that
  // enters the conjunction loop is in a competitive block range.
  int32_t leadTo(int32_t id) {
    for (;;) {
      int32_t pruned = advanceTarget(id);
      if (pruned == id) {
        return id;
      }
      if (pruned == luxir::PostingsReader::END) {
        return luxir::PostingsReader::END;
      }
      id = approximations[0].advance(pruned);
    }
  }

  static std::optional<ExactApproxKind> directKind(Query::Scorer& scorer) {
    // These leaves are final, so exact type equality identifies the
    // specialization without walking their inheritance trees.
    static_assert(std::is_final_v<DirectTermScorer>
                  && std::is_final_v<PreparedDocSetScorer>);
    const std::type_info& type = typeid(scorer);
    if (type == typeid(DirectTermScorer)) return ExactApproxKind::TERM_SCORER;
    if (type == typeid(PreparedDocSetScorer)) return ExactApproxKind::DOC_SET;
    return std::nullopt;
  }

  int32_t exactNext(size_t index) {
    const ApproxSlot& approximation = approximations[index];
    switch (exactApproxKinds[index]) {
      case ExactApproxKind::DOCS_ENUM:
        return approximation.docsEnum->next();
      case ExactApproxKind::TERM_SCORER:
        return disableExactFreqOnSurvivalForTests
            ? static_cast<TermQuery::Scorer*>(
                  approximation.scorer)->next()
            : static_cast<TermQuery::Scorer*>(
                  approximation.scorer)->nextScoredProbe();
      case ExactApproxKind::DOC_SET:
        return static_cast<QueryPrep::DocSetScorer*>(
            approximation.scorer)->next();
    }
    std::unreachable();
  }

  int32_t exactAdvance(size_t index, int32_t target) {
    const ApproxSlot& approximation = approximations[index];
    switch (exactApproxKinds[index]) {
      case ExactApproxKind::DOCS_ENUM:
        return approximation.docsEnum->advance(target);
      case ExactApproxKind::TERM_SCORER:
        return disableExactFreqOnSurvivalForTests
            ? static_cast<TermQuery::Scorer*>(
                  approximation.scorer)->advance(target)
            : static_cast<TermQuery::Scorer*>(
                  approximation.scorer)->advanceScoredProbe(target);
      case ExactApproxKind::DOC_SET:
        return static_cast<QueryPrep::DocSetScorer*>(
            approximation.scorer)->advance(target);
    }
    std::unreachable();
  }

  int32_t exactDocId(size_t index) {
    const ApproxSlot& approximation = approximations[index];
    switch (exactApproxKinds[index]) {
      case ExactApproxKind::DOCS_ENUM:
        return approximation.docsEnum->docId();
      case ExactApproxKind::TERM_SCORER:
        return static_cast<TermQuery::Scorer*>(
            approximation.scorer)->docId();
      case ExactApproxKind::DOC_SET:
        return static_cast<QueryPrep::DocSetScorer*>(
            approximation.scorer)->docId();
    }
    std::unreachable();
  }

  int32_t doNextExact(int32_t target) {
    outer:
    for (;;) {
      if (target == luxir::PostingsReader::END) {
        docid = target;
        return docid;
      }
      for (size_t j = 1; j < approximations.size(); j++) {
        if (exactDocId(j) < target) {
          int32_t id = exactAdvance(j, target);
          assert(id >= target);
          if (id > target) {
            target = exactAdvance(0, id);
            goto outer;
          }
        }
      }
      for (auto& verifier : verifiers) {
        if (!verifier.matches(target)) {
          int32_t id = exactNext(verifier.approxIndex);
          target = verifier.approxIndex == 0
              ? id : exactAdvance(0, id);
          goto outer;
        }
      }
      docid = target;
      return docid;
    }
  }

  // internal utility method where first approximation has already been advanced to target.
  int32_t doNext(int32_t target) {
    ApproxSlot& first = approximations[0];

    outer:
    for (;;) {
      if (target == luxir::PostingsReader::END) {
        docid = target;
        return docid;
      }
      for (int j = 1; j < (int) approximations.size(); j++) {
        // advance() is strict; skip sub-scorers already on target.
        if (approximations[(size_t) j].docId() < target) {
          int32_t id = approximations[(size_t) j].advance(target);
          assert(id >= target);
          if (id > target) {
            target = leadTo(first.advance(id));
            goto outer;  // could perhaps replace with "j=0; continue;" but that seems potentially worse?
          }
        }
      }
      // if we made it through the loop, all approximations matched.
      for (auto& verifier : verifiers) {
        if (!verifier.matches(target)) {
          int32_t id = approximations[verifier.approxIndex].next();
          target = leadTo(verifier.approxIndex == 0 ? id : first.advance(id));
          goto outer;
        }
      }
      docid = target;
      return docid;
    }
    // unreachable
  }

public:
  std::span<Query::Scorer*> scoringScorersForTests() const { return scorers; }

  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : conjunctionClauses) scorer->prepareMembership();
  }

  [[gnu::cold]] void reset() override {
    for (auto* scorer : conjunctionClauses) scorer->reset();
    docid = competitiveUpTo = checkedDoc = -1;
    minCompetitiveScore = 0.0f;
    failStreak = 0;
    skipSeen = false;
  }

  // Test hook: disable block-max range skipping. The default evaluates each
  // scorer's natural bound horizon without imposing a minimum stride.
  static inline bool disablePruningForTests = false;
  static inline bool disableApproxFlattenForTests = false;
  static inline bool disableExactDirectApproximationsForTests = false;
  static inline bool disableExactFreqOnSurvivalForTests = false;

  // allCosts contains each allScorers entry's resolved plan cost, what it
  // iterates. scoringScorers is the subset whose score() contributes to the
  // conjunction score (filter clauses iterate but do not score); every entry
  // must also appear in allScorers.
  // TODO: if any scoring scorer is boosted to 0 it could be dropped from the
  // scoring subset while staying in allScorers.
  ConjunctionScorer(luxir::MemPool& pool, std::span<Query::Scorer*> allScorers,
                    std::span<int64_t> allCosts,
                    std::span<const uint8_t> twoPhaseScorers,
                    std::span<Query::Scorer*> scoringScorers,
                    bool competitivePruning,
                    bool enableTwoPhase)
          : scorers(scoringScorers), conjunctionClauses(allScorers),
            competitivePruning(competitivePruning) {
    assert(allScorers.size() == allCosts.size());
    assert(allScorers.size() == twoPhaseScorers.size());
    auto flattened = pool.make_span<std::span<DocsPosEnum*>>(allScorers.size());
    size_t approximationCount = 0;
    size_t verifierCount = 0;
    bool expanded = false;
    for (size_t i = 0; i < allScorers.size(); i++) {
      bool twoPhase = enableTwoPhase && twoPhaseScorers[i] != 0;
      if (twoPhase && !disableApproxFlattenForTests) {
        flattened[i] = allScorers[i]->approximationEnums();
        expanded |= !flattened[i].empty();
      }
      approximationCount += flattened[i].empty() ? 1 : flattened[i].size();
      if (twoPhase) verifierCount++;
    }

    approximations = pool.make_span<ApproxSlot>(approximationCount);
    verifiers = pool.make_span<VerifierSlot>(verifierCount);
    size_t approximationIndex = 0;
    size_t verifierIndex = 0;
    for (size_t i = 0; i < allScorers.size(); i++) {
      Query::Scorer* scorer = allScorers[i];
      bool twoPhase = enableTwoPhase && twoPhaseScorers[i] != 0;
      if (!flattened[i].empty()) {
        for (DocsPosEnum* docsEnum : flattened[i]) {
          approximations[approximationIndex++] = {
            nullptr, docsEnum, docsEnum->numDocs(),
            ApproxSlot::Kind::DOCS_ENUM};
        }
        verifiers[verifierIndex++] = {scorer, 0, scorer->matchCost(), true};
        continue;
      }
      approximations[approximationIndex++] = {
        scorer, nullptr, allCosts[i],
        twoPhase ? ApproxSlot::Kind::TWO_PHASE
                 : ApproxSlot::Kind::SINGLE_PHASE};
    }
    assert(approximationIndex == approximations.size());
    if (expanded) {
      std::stable_sort(approximations.begin(), approximations.end(),
                       [](const ApproxSlot& a, const ApproxSlot& b) {
                         return a.cost < b.cost;
                       });
    }
    for (size_t i = 0; i < approximations.size(); i++) {
      if (approximations[i].kind == ApproxSlot::Kind::TWO_PHASE) {
        Query::Scorer* scorer = approximations[i].scorer;
        verifiers[verifierIndex++] = {scorer, i, scorer->matchCost(), false};
      }
    }
    assert(verifierIndex == verifiers.size());
    std::sort(verifiers.begin(), verifiers.end(),
              [](const VerifierSlot& a, const VerifierSlot& b) {
                return a.matchCost < b.matchCost;
              });
    if (!competitivePruning
        && !disableExactDirectApproximationsForTests) {
      auto kinds =
          pool.make_span<ExactApproxKind>(approximations.size());
      bool supported = true;
      for (size_t i = 0; i < approximations.size(); i++) {
        const ApproxSlot& approximation = approximations[i];
        if (approximation.kind == ApproxSlot::Kind::DOCS_ENUM) {
          kinds[i] = ExactApproxKind::DOCS_ENUM;
          continue;
        }
        if (approximation.kind == ApproxSlot::Kind::SINGLE_PHASE) {
          if (auto kind = directKind(*approximation.scorer)) {
            kinds[i] = *kind;
            continue;
          }
        }
        supported = false;
        break;
      }
      if (supported) {
        exactApproxKinds = kinds;
        skipCount(SkipStats::conjExactDirectApproxEngagements);
      }
    }
    if (SkipStats::enabled && !approximations.empty()) {
      SkipStats::ConjunctionSelection selected{SkipStats::collectingSegment, approximations.front().cost,
                                                approximations.size(), -1};
      Signal::emit("conjunctionSelection", &selected, static_cast<Query::Scorer*>(this));
    }
  }

  // Whether a conjunction of just these clauses runs the exact
  // direct-approximation loop: no pruning, and each clause single-phase and
  // a direct term or doc set.
  static bool exactAlone(std::span<Query::Scorer* const> clauses,
                         std::span<const uint8_t> twoPhase, bool competitivePruning) {
    if (competitivePruning || disableExactDirectApproximationsForTests) return false;
    for (size_t i = 0; i < clauses.size(); i++) {
      if (twoPhase[i] != 0 || !directKind(*clauses[i])) return false;
    }
    return true;
  }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    // Keep ownership of flattened approximation enums after a scored
    // prefix. Their phrase verifier's local docid can lag those cursors.
    auto answer = [&](int32_t doc) {
      assert(doc >= docid);
      return docid = doc;
    };
    // Once this scorer moved on, an exclusion around it can have moved on too
    // and would miss a doc before the last answer.
    min = std::max(min, docid);
    if (min >= max) return min;
    while (min < max) {
      if (min == checkedDoc) {
        if (checkedMatch) return answer(min);
        min++;
        continue;
      }
      bool aligned = true;
      for (const auto& slot : approximations) {
        int32_t doc;
        if (slot.kind == ApproxSlot::Kind::DOCS_ENUM) {
          doc = slot.docsEnum->docId();
          if (doc < min) doc = slot.docsEnum->advance(min);
        } else if (slot.kind == ApproxSlot::Kind::TWO_PHASE) {
          doc = slot.scorer->advanceApproximationWindow(min, max);
        } else {
          doc = slot.scorer->advanceWindow(min, max);
        }
        if (doc >= max) return answer(doc);
        if (doc != min) {
          min = doc;
          aligned = false;
          break;
        }
      }
      if (!aligned) continue;
      if (!verifiers.empty()) skipCount(SkipStats::boundedVerifies);
      for (const auto& verifier : verifiers) {
        bool matched = verifier.externallyDriven ? verifier.matches(min)
            : verifier.scorer->advanceWindow(min, min + 1) == min;
        if (!matched) {
          aligned = false;
          break;
        }
      }
      checkedDoc = min;
      checkedMatch = aligned;
      if (aligned) return answer(min);
      min++;
    }
    return answer(max);
  }

  int32_t next() override {
    assert(docid != luxir::PostingsReader::END);
    if (!exactApproxKinds.empty()) {
      return doNextExact(exactNext(0));
    }
    return doNext(leadTo(approximations[0].next()));
  }

  int32_t advance(int32_t docid) override {
    if (!exactApproxKinds.empty()) {
      return doNextExact(exactAdvance(0, docid));
    }
    return doNext(leadTo(approximations[0].advance(docid)));
  }

  /// doc we are positioned on
  int32_t docId() override {
    return docid;
  }

  float score() override {
    float score = 0.0f;
    for (auto* scorer: scorers) {
      assert(scorer->docId() == docid);
      score += scorer->score();
    }
    return score;
  }

  std::span<Query::Scorer*> flatConjunctionScorers() override {
    return conjunctionClauses;
  }

  void setMinCompetitiveScore(float minScore) override {
    // The threshold applies to the conjunction's SUM; children must not see
    // it when multiple scoring children contribute (a child pruning on its
    // own score alone would drop docs whose sum is competitive). With one
    // scoring child its score is the sum, so forwarding is exact. `scorers`
    // excludes every non-scoring required/filter member by construction.
    if (scorers.size() == 1) {
      scorers[0]->setMinCompetitiveScore(minScore);
    }
    if (minScore > minCompetitiveScore) {
      failStreak = 0;
    }
    minCompetitiveScore = minScore;
    competitiveUpTo = -1;  // re-evaluate block ranges under the higher threshold
  }

  // Bounds for a parent compound scorer: sum of clause bounds over the range
  // (infinity propagates from clauses without impact data).
  float getMaxScore(int32_t upTo) override {
    return sumMaxScores<false>(scorers, upTo, false);
  }

  float refineMaxScore(int32_t upTo) override {
    return sumMaxScores<false>(scorers, upTo, true);
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return sumScoreBounds<false>(scorers, upTo, false);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return sumScoreBounds<false>(scorers, upTo, true);
  }

  int32_t advanceShallow(int32_t target) override {
    int32_t upTo = luxir::PostingsReader::END;
    for (auto* scorer : scorers) {
      upTo = std::min(upTo, scorer->advanceShallow(target));
    }
    return upTo;
  }

  int64_t skippedRanges() const {
    return skippedRangeCount;
  }
}; // ConjuctionScorer

// The last stage over the required clauses: `body` is their intersection, or a
// lone one, without the documents of the exclusions that need no check. Capture
// the independent siblings' scores while they rest on each survivor, then price
// the deferred clause against the whole batch, in the original addition order.
class BooleanQuery::CandidateConjunctionScorer final : public Query::Scorer {
  static constexpr size_t CAPACITY = DocsEnumMeta::L1_DOCS;
  // The floor rises fastest at first, and all of a run is gathered and priced
  // with the floor that it began with.
  static constexpr size_t FIRST_RUN = 16;
  static constexpr int32_t END = PostingsReader::END;
  Query::Scorer& body;
  std::span<Query::Scorer*> before;
  std::span<Query::Scorer*> after;
  Query::Scorer& deferred;
  ScoreBounds bounds;
  float deferredMax;
  std::span<int32_t> docs;
  std::span<int32_t> pricedDocs;
  std::span<float> prices;
  std::span<float> trailing;
  std::span<float> floors;
  size_t wanted = 1;
  size_t at = 0, size = 0, priced = 0;
  ScoreFloorProvider* parentFloors;
  bool lookAhead;  // the body may pass over documents by the floor
  int32_t current = -1;
  float floor = std::numeric_limits<float>::lowest();
  float runFloor = floor;  // when the run was gathered

  float totalPrice(float score, size_t original) const {
    for (float part : trailing.subspan(original * after.size(), after.size())) score += part;
    return score;
  }

  void pricePending() {
    // The consumer may have jumped inside an unpriced run. Price only as
    // many of its remaining matches as the consumer is now taking.
    priced = std::min(size, at + wanted);
    deferred.applyToCandidates(docs.data() + at, prices.data() + at, (int32_t)(priced - at), false);
    for (size_t i = at; i < priced; ++i) prices[i] = totalPrice(prices[i], i);
  }

  static float deferredFloor(float minimum, float prefix, std::span<const float> suffix) {
    for (size_t i = suffix.size(); i > 0; --i) minimum = subtractScoreFloor(minimum, suffix[i - 1]);
    return subtractScoreFloor(minimum, prefix);
  }

  size_t translateFloors() {
    size_t write = 0;
    for (size_t i = 0; i < size; ++i) {
      float minimum = floors[i];
      if (minimum > bounds.hi) continue;
      auto suffix = trailing.subspan(i * after.size(), after.size());
      minimum = deferredFloor(minimum, prices[i], suffix);
      if (minimum > deferredMax) continue;
      pricedDocs[write] = docs[i];
      prices[write] = prices[i];
      floors[write++] = minimum;
    }
    return write;
  }

  void refill(int32_t target) {
    size = at = priced = 0;
    runFloor = floor;
    // Floors of a parent for each document are at least the one that it has for all.
    const bool local = floor > 0.0f && parentFloors == nullptr;
    ReadRequestPoll poll;
    size_t checked = 0;
    for (int32_t doc = body.advance(target); doc != END;) {
      poll();
      float score = 0.0f;
      for (auto* scorer : before) score += scorer->score();
      auto suffix = trailing.subspan(size * after.size(), after.size());
      for (size_t i = 0; i < after.size(); ++i) suffix[i] = after[i]->score();
      float minimum = local ? deferredFloor(floor, score, suffix) : floor;
      if (!local || minimum <= deferredMax) {
        docs[size] = doc;
        prices[size] = score;
        if (local) {
          pricedDocs[size] = doc;
          floors[size] = minimum;
        }
        ++size;
      }
      if (++checked == wanted) break;
      doc = body.next();
    }
    if (size == 0) return;
    assert(docs[size - 1] <= deferred.docId());
    size_t toPrice = size;
    if (!local) {
      if (!parentFloors || !parentFloors->floors(docs.first(size), floors.first(size))) return;
      toPrice = translateFloors();
    }
    size_t kept = toPrice == 0 ? 0 : (size_t)deferred.applyToCandidatesWithFloors(
        pricedDocs.data(), prices.data(), floors.first(toPrice));
    size_t original = 0;
    size_t write = 0;
    for (size_t i = 0; i < kept; ++i) {
      while (docs[original] != pricedDocs[i]) ++original;
      float score = totalPrice(prices[i], original);
      if (score < floor) continue;
      docs[write] = pricedDocs[i];
      prices[write++] = score;
    }
    size = priced = write;
  }

public:
  // Without a collector floor a wide drive would price every candidate,
  // even when the native exact-count composition can rank separately.
  static bool admits(bool competitive, int64_t leadCost) {
    return competitive || leadCost <= 8 * (int64_t)CAPACITY;
  }

  CandidateConjunctionScorer(MemPool& pool, Query::Scorer& body,
      std::span<Query::Scorer*> scoring, size_t index, ScoreFloorProvider* parentFloors, bool lookAhead)
      : body(body), before(scoring.first(index)), after(scoring.subspan(index + 1)), deferred(*scoring[index]),
        bounds(body.getScoreBounds(END)), deferredMax(deferred.getMaxScoreForSetup(END)), docs(pool.make_span<int32_t>(CAPACITY)),
        pricedDocs(pool.make_span<int32_t>(CAPACITY)), prices(pool.make_span<float>(CAPACITY)),
        trailing(pool.make_span<float>(CAPACITY * after.size())), floors(pool.make_span<float>(CAPACITY)),
        parentFloors(parentFloors), lookAhead(lookAhead) {}

  int32_t docId() override { return current; }
  int32_t next() override {
    // Sequential collectors open with next(). Candidate probes open with
    // advance() and keep their initial run of one.
    if (current < 0) wanted = FIRST_RUN;
    return current == END ? END : advance(current + 1);
  }
  int32_t advance(int32_t target) override {
    if (current >= target) return current;
    size_t previous = at;
    at = (size_t)(screaming::gallopLowerBound(docs.data() + at, docs.data() + size, target) - docs.data());
    // A probe only needs the next competitive match. Grow when a caller
    // consumes a priced run that left the floor as it was, or when another run
    // is needed to answer it.
    if (target > current + 1) wanted = 1;
    else if (at >= priced && previous < priced && floor == runFloor) wanted = std::min(wanted * 2, CAPACITY);
    while (at == size) {
      if (body.docId() == END) return current = END;
      refill(std::max(target, body.docId() + 1));
      if (size == 0) wanted = std::min(wanted * 2, CAPACITY);
    }
    return current = docs[at];
  }
  float score() override {
    if (at >= priced) pricePending();
    return prices[at];
  }

  // The body may already be ahead of the buffered documents.
  ScoreBounds getScoreBounds(int32_t) override { return bounds; }
  ScoreBounds refineScoreBounds(int32_t) override { return bounds; }
  float getMaxScore(int32_t) override { return bounds.hi; }
  float refineMaxScore(int32_t) override { return bounds.hi; }
  float getMaxScoreForSetup(int32_t) override { return bounds.hi; }

  void setMinCompetitiveScore(float minScore) override {
    if (minScore <= floor) return;
    floor = minScore;
    if (lookAhead) body.setMinCompetitiveScore(minScore);
  }
};

struct BooleanQuery::PostingsCandidateBatch {
  int32_t size;
  int32_t nextDoc;
};

// Copy sorted docs from the one-way docs-only stream. nextDoc carries the
// first unconsumed posting because docsEnum rests on the last consumed one.
inline BooleanQuery::PostingsCandidateBatch BooleanQuery::copyPostingsCandidates(
    DocsFreqEnum& docsEnum, std::span<int32_t> outDocs,
    int32_t nextDoc, int32_t min, int32_t upTo) {
  int32_t doc = nextDoc;
  if (doc < min) {
    doc = docsEnum.docId();
    if (doc < min) {
      doc = docsEnum.advanceDocOnly(min);
    }
  }
  if (doc >= upTo) {
    return {0, doc};
  }

  int32_t size = 0;
  while (size < (int32_t) outDocs.size()) {
    std::span<const int32_t> blockDocs =
        docsEnum.peekDocOnlyBlock();
    if (blockDocs.empty()) {
      break;
    }
    assert(blockDocs.front() >= min);
    int32_t available = (int32_t) blockDocs.size();
    const int32_t* rangeEnd = screaming::gallopLowerBound(
        blockDocs.data(), blockDocs.data() + available, upTo);
    int32_t count = std::min(
        (int32_t) (rangeEnd - blockDocs.data()),
        (int32_t) outDocs.size() - size);
    if (count == 0) {
      break;
    }
    std::copy_n(
        blockDocs.begin(), count, outDocs.begin() + size);
    size += count;
    docsEnum.consumeDocOnlyBlock(count);
    if (count < available) {
      break;
    }
  }

  std::span<const int32_t> remaining =
      docsEnum.peekDocOnlyBlock();
  return {
      size,
      remaining.empty() ? PostingsReader::END : remaining.front()};
}

inline BooleanQuery::PostingsCandidateBatch BooleanQuery::copyPostingsCandidates(
    DocsOnlyEnum& docsEnum, std::span<int32_t> outDocs,
    int32_t nextDoc, int32_t min, int32_t upTo) {
  int32_t doc = nextDoc;
  if (doc < min) {
    doc = docsEnum.docId();
    if (doc < min) {
      doc = docsEnum.advance(min);
    }
  }
  if (doc >= upTo) {
    return {0, doc};
  }

  int32_t size = 0;
  while (size < (int32_t) outDocs.size()) {
    std::span<const int32_t> blockDocs = docsEnum.peekDocBlock();
    if (blockDocs.empty()) {
      break;
    }
    assert(blockDocs.front() >= min);
    const int32_t* rangeEnd = screaming::gallopLowerBound(
        blockDocs.data(), blockDocs.data() + blockDocs.size(), upTo);
    int32_t count = std::min(
        (int32_t) (rangeEnd - blockDocs.data()),
        (int32_t) outDocs.size() - size);
    if (count == 0) {
      break;
    }
    std::copy_n(blockDocs.begin(), count, outDocs.begin() + size);
    size += count;
    docsEnum.consumeDocBlock(count);
    if (count < (int32_t) blockDocs.size()) {
      break;
    }
  }

  std::span<const int32_t> remaining = docsEnum.peekDocBlock();
  return {
      size,
      remaining.empty() ? PostingsReader::END : remaining.front()};
}

// Exact docs-only conjunction of direct terms. Keeping this separate from
// the scored conjunction avoids constructing frequency cursors and dense
// scoring scratch that exact membership never uses.
class BooleanQuery::ExactDocsOnlyTermConjunctionBulkScorer final : public BulkScorer {
  static constexpr int32_t kBatchSize = 1024;
  MemPool& pool;
  std::span<DocsOnlyEnum*> terms;
  std::span<int32_t> candidates;
  std::span<float> scores;
  ArrayDocSetCursor domain;
  int32_t maxDoc;
  int32_t nextLeadDoc = -1;

  static int32_t retainCandidates(
      DocsOnlyEnum& docsEnum, int32_t* docs, int32_t size) {
    int32_t current = docsEnum.docId();
    int32_t read = 0;
    int32_t write = 0;
    while (read < size) {
      if (current > docs[read]) {
        read = (int32_t) (screaming::gallopLowerBound(
            docs + read, docs + size, current) - docs);
        if (read == size) {
          break;
        }
      }
      int32_t target = docs[read];
      if (current < target) {
        current = docsEnum.advance(target);
      }
      if (current == target) {
        docs[write++] = target;
      }
      read++;
    }
    return write;
  }

  PostingsCandidateBatch nextBatch(DocSet* filter,
                                   int32_t min, int32_t max) {
    skipCount(SkipStats::exactTermCountBatches);
    // The shorter of the first term and an array filter gives the candidates.
    const ArrDocSet* array = asArray(filter);
    size_t clause = 0;
    PostingsCandidateBatch batch;
    int32_t size;
    if (array != nullptr && (int64_t) array->docs().size() < terms[0]->numDocs()) {
      size = domain.take(*array, min, max, candidates, batch.nextDoc);
      if (batch.nextDoc >= max) batch.nextDoc = PostingsReader::END;
    } else {
      batch = copyPostingsCandidates(*terms[0], candidates, nextLeadDoc, min, max);
      nextLeadDoc = batch.nextDoc;
      size = 0;
      DocSetProbe accepted(filter);
      accepted.intersect(candidates.first((size_t) batch.size),
                         [&](int32_t doc, int32_t) LUXIR_INLINE { candidates[(size_t) size++] = doc; });
      clause = 1;
    }
    for (; clause < terms.size() && size > 0; clause++) {
      size = retainCandidates(*terms[clause], candidates.data(), size);
    }
    batch.size = size;
    return batch;
  }

public:
  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    for (auto* term : terms) term->reset();
    domain = {};
    nextLeadDoc = -1;
  }

  ExactDocsOnlyTermConjunctionBulkScorer(
      MemPool& pool, std::span<DocsOnlyEnum*> terms,
      int32_t maxDoc)
      : pool(pool),
        terms(terms),
        candidates(pool.make_span<int32_t>(kBatchSize)),
        maxDoc(maxDoc) {
    assert(terms.size() >= 3);
    skipCount(SkipStats::exactTermCountEngagements);
  }

  bool supportsMatchWindows() const override {
    return true;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    unused(minCompetitiveScore);
    int32_t next = matchNextWindow(out, filter, min, max);
    if (scores.empty()) {
      scores = pool.make_span<float>(kBatchSize);
    }
    std::fill_n(scores.begin(), out.size, 0.0f);
    out.scores = scores;
    return next;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    out.min = min;
    out.max = max;
    out.docs = candidates;
    out.scores = scores;
    if (min >= max || (filter != nullptr && filter->card() == 0)) {
      out.size = 0;
      return PostingsReader::END;
    }
    PostingsCandidateBatch batch = nextBatch(filter, min, max);
    out.max = std::min(max, batch.nextDoc);
    out.size = batch.size;
    return batch.nextDoc;
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max || (filter != nullptr && filter->card() == 0)) {
      return PostingsReader::END;
    }
    if (domainOut != nullptr) {
      skipCount(SkipStats::bulkDomainWindowsFed);
    }
    PostingsCandidateBatch batch = nextBatch(filter, min, max);
    count += batch.size;
    if (domainOut != nullptr) {
      for (int32_t i = 0; i < batch.size; i++) {
        domainOut->add(candidates[(size_t) i]);
      }
    }
    return batch.nextDoc;
  }
};

// Bulk execution for pure conjunctions (every clause required, no two-phase
// members; required-but-non-scoring clauses carry zero score and bounds):
// windows anchor on the lead's current doc,
// whole windows are skipped when the summed clause bounds cannot reach the
// threshold (Lucene BlockMaxConjunctionBulkScorer shape), and surviving
// windows intersect the lead's decoded blocks against the other clauses in
// candidate batches - one tight pass per clause with early candidate
// abandonment, instead of a per-doc virtual leapfrog.
class BooleanQuery::ConjunctionBulkScorer final : public BulkScorer {
public:
  // Dense count windows engage when the lead matches at least
  // maxDoc/kDenseThresholdInverse docs. Word-encoded block fills remain
  // useful at lower lead densities than scalar clause leapfrogging.
  static constexpr int32_t kDenseThresholdInverse = 512;
  static constexpr int32_t kDenseLeapfrogThreshold =
      DocsEnumMeta::L1_DOCS / 32;
  // With fewer docs of an array filter in a window, the clauses are probed for
  // each doc instead of filled. The two cost the same at 19 to 34 docs, for
  // clauses that match a tenth to a half of the segment.
  static constexpr int32_t kDomainLeapfrogThreshold = DocsEnumMeta::L1_DOCS / 256;
  // A DocSet first fill is not enough work to amortize term leapfrogging.
  // Keep filling through the first query clause, then apply the ordinary
  // intermediate-cardinality crossover.
  static constexpr int32_t kDocSetLeadLeapfrogThreshold = 1;
  // Disabled because scalar per-survivor advances cost more than streaming
  // term tail fills. The environment override is a test hook for changes
  // that reduce the per-probe cost.
  static constexpr int32_t kTermLeadLeapfrogThreshold = 0;
  // Direct-term and DocSet tails switch to sparse lead iteration while the
  // lead is still denser than the disjunction-group crossover because their
  // sparse path avoids group construction.
  static constexpr int32_t kTermTailDenseThresholdInverse = 128;
  // Bound filtered-conjunction candidate buffers while amortizing clause
  // cursor setup. Count and scored routes share the same production batch.
  static constexpr int32_t kFilteredConjunctionBatchSize = 1024;
  static constexpr int32_t kCandidateCountSampleSize = 256;
  static constexpr int32_t kIntegratedCountMinClauses = 3;
  // Exact filtered COUNT samples 256 candidates before replacing the dense
  // route, then uses the full batch after admission. Candidate probing wins
  // when the call-time domain and first tail membership together remove
  // nearly all of the raw postings feed; otherwise direct window fills
  // retain better locality. The 5M
  // intersection corpus crosses over between 4.5% and 8.7% survivors;
  // 1/14 admits the measured middle band while retaining margin before the
  // first dense winner.
  static constexpr int32_t kCandidateCountFirstTailDensityInverse = 14;
  static inline int32_t denseThresholdInverseForTests = [] {
    const char* value = std::getenv("LUXIR_DENSE_THRESHOLD_INVERSE");
    return value != nullptr ? std::atoi(value) : kDenseThresholdInverse;
  }();
  static inline int32_t denseLeapfrogThresholdForTests = [] {
    const char* value = std::getenv("LUXIR_DENSE_LEAPFROG_THRESHOLD");
    return value != nullptr ? std::atoi(value) : kDenseLeapfrogThreshold;
  }();
  static inline int32_t docSetLeadLeapfrogThresholdForTests =
      kDocSetLeadLeapfrogThreshold;
  static inline int32_t termLeadLeapfrogThresholdForTests = [] {
    const char* value =
        std::getenv("LUXIR_TERM_LEAD_LEAPFROG_THRESHOLD");
    return value != nullptr ? std::atoi(value) : kTermLeadLeapfrogThreshold;
  }();
  static inline int32_t termTailDenseThresholdInverseForTests = [] {
    const char* value =
        std::getenv("LUXIR_TERM_TAIL_DENSE_THRESHOLD_INVERSE");
    return value != nullptr
        ? std::atoi(value) : kTermTailDenseThresholdInverse;
  }();
  static inline int32_t candidateCountFirstTailDensityInverseForTests = [] {
    const char* value =
        std::getenv("LUXIR_CANDIDATE_COUNT_SURVIVOR_INVERSE");
    return value != nullptr
        ? std::atoi(value) : kCandidateCountFirstTailDensityInverse;
  }();
  // The generic lead fill consumes one postings block at a time.
  static inline int32_t filteredConjunctionBatchSizeForTests =
      kFilteredConjunctionBatchSize;
  static inline bool disableDisjGroupBulkForTests = false;
  static inline bool disableDenseScoredForTests = false;
  static inline bool disableScoredProbeForTests = false;
  static inline bool disableBatchBoundForTests = false;
  static inline bool disableExactScoredBoundsBypassForTests = false;
  static inline bool disableDirectDenseClausesForTests = false;
  static inline bool disableNegatedCountForTests = false;
  static inline bool disableCandidateCountRetainForTests =
      std::getenv("LUXIR_DISABLE_CANDIDATE_COUNT_RETAIN") != nullptr;

private:
  static constexpr int32_t kChunk = Postings::DOCS_BLOCK_SIZE;
  static constexpr int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t kWindowWords = kWindowSize / 64;
  static_assert((kWindowSize % 64) == 0);

  struct TermClause {
    std::span<Query::Scorer*> members;
  };

  // No match of the member before doc is left.  exact: doc is one.
  struct MemberDoc {
    int32_t doc;
    int32_t member : 31;
    uint32_t exact : 1;
  };

  struct DenseClause {
    std::span<Query::Scorer*> members;
    std::span<DocsFreqEnum*> probes;  // of each member, null if it has none
    DocsFreqEnum* postings = nullptr;  // the probe of a lone member
    // The rest is for several members.  One is asked itself.
    // No match of the clause before doc is left.  exact: doc is one.
    int32_t doc = -1;
    bool exact = false;
    // While few of many alternatives have a doc in a window, they are a min-heap
    // on their next docs, and a window costs a visit of those few.  Crowded, all
    // are visited: that costs less than to repair the heap for each.
    bool crowded = true;
    std::span<MemberDoc> heap;
    TermQuery::Scorer* term = nullptr;
    QueryPrep::DocSetScorer* docSet = nullptr;

    void setMembers(MemPool& pool, std::span<Query::Scorer*> scorers) {
      members = scorers;
      probes = pool.make_span<DocsFreqEnum*>(scorers.size());
      for (size_t i = 0; i < scorers.size(); i++) probes[i] = scorers[i]->windowFilterProbeDocsEnum();
      if (scorers.size() == 1) postings = probes[0];
      if (scorers.size() > 1) heap = pool.make_span<MemberDoc>(scorers.size());
    }

    void reset() {
      doc = -1;
      exact = false;
      crowded = true;
    }

    // Where a member stands: no match before it is left, but for its own doc.
    int32_t memberDocId(size_t i) {
      return probes[i] != nullptr ? probes[i]->docId() : members[i]->docId();
    }

    // Move the first member of the heap to its new place.
    void replaceTop(MemberDoc moved) {
      size_t hole = 0;
      for (size_t child; (child = 2 * hole + 1) < heap.size(); hole = child) {
        if (child + 1 < heap.size() && heap[child + 1].doc < heap[child].doc) child++;
        if (heap[child].doc >= moved.doc) break;
        heap[hole] = heap[child];
      }
      heap[hole] = moved;
      doc = heap[0].doc;
      exact = heap[0].exact;
    }

    // Choose between heap and walk by how many members had a doc this time.  All
    // are done with the docs before from.
    void setCrowded(size_t hits, int32_t from) {
      bool now = heap.empty() || hits * 8 > heap.size();
      if (now == crowded) return;
      crowded = now;
      if (crowded) return;
      for (size_t i = 0; i < heap.size(); i++) {
        int32_t at = memberDocId(i);
        heap[i] = {std::max(from, at), (int32_t) i, probes[i] != nullptr && at >= from};
      }
      std::ranges::make_heap(heap, std::greater{}, &MemberDoc::doc);
      doc = heap[0].doc;
      exact = heap[0].exact;
    }
  };

  struct BufferedTerm {
    TermQuery::Scorer* scorer = nullptr;
    std::span<int32_t> docs;
    std::span<float> scores;
    int32_t index = 0;
    int32_t size = 0;
    int32_t doc = -1;  // the next one while a block is filled
  };

  // Cheapest producer leads; candidate filters are owned by windowFilter.
  std::span<Query::Scorer*> scorers;
  std::span<Query::Scorer*> prohibitedScorers;
  std::span<TermQuery::Scorer*> candidateProhibitedTerms;
  std::span<DocSet*> candidateProhibitedDocSets;
  std::span<DocSetProbe> candidateProhibitedDocSetProbes;
  std::span<const uint8_t> scoringClauses;
  std::span<TermQuery::Scorer*> termScorers; // populated when every scorer is a term
  std::span<TermClause> termClauses;  // direct terms or decomposed flat unions
  std::span<DenseClause> denseClauses; // exact window-fill capable clauses
  std::span<DenseClause> prohibitedDenseClauses;
  std::span<uint8_t> prohibitedExhausted;
  std::span<float> windowMax;         // per-clause bound over the current window
  std::span<double> suffixMax;        // suffixMax[c] = sum of windowMax[c..n)
  std::span<int32_t> candDocs;
  std::span<float> candScores;
  std::span<int32_t> boundDrops;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  std::span<uint64_t> windowBits;
  std::span<uint64_t> clauseBits;
  std::span<int32_t> denseFreqs;
  std::span<uint64_t> groupMatchBits;
  std::span<float> groupScores;
  std::span<BufferedTerm> leadGroupTerms;
  WindowFilter* windowFilter = nullptr;
  std::span<Query::MembershipProof*> membershipProofs;
  DomainWindow domain;
  int64_t leadCost;
  int32_t maxDoc;
  int32_t pauseAfter = PostingsReader::END;
  float minCompetitiveScore = std::numeric_limits<float>::lowest();
  double scoreBoundFactor = 1.0;
  // At most two score addends: see boundBelowFloor.
  bool exactScoreBound = false;
  int64_t skippedWindowCount = 0;
  int32_t candidateBatchSize;
  int32_t matchesPerWindow = kWindowSize;  // where a page ends a window that is not dense
  bool scored;  // or planned for membership alone
  bool allTermScorers = false;
  bool allTermClauses = false;
  bool allDenseClauses = false;
  bool hasDisjGroup = false;
  bool denseHasDisjGroup = false;
  bool negatedCountPath = false;
  bool denseCountPath = false;
  bool countLeadIsDocSet = false;
  bool termTailScorers = false;
  bool sparseEligibleTails = false;
  bool denseScoredEligible = false;
  bool denseScoredCostRejected = false;
  bool competitivePruning = true;
  int32_t candidateProofCount;
  // Dense-scored norms: either a flat byte array shared by all clauses, or
  // (CONSTANT / docid-addressed PACKED) the shared reader, decoded for the
  // window survivors into denseNormBuf before the per-clause scoring loop.
  const uint8_t* denseScoredNorms = nullptr;
  const NormsReader* denseScoredByDoc = nullptr;
  std::span<uint8_t> denseNormBuf;
  TermQuery::Scorer* candidatePostingsLead = nullptr;
  TermQuery::Scorer* candidateLeadScoreScorer = nullptr;
  std::span<uint8_t> candidateFilters;
  std::span<DocSet*> candidateFilterDocSets;
  // Forward membership cursors over the DocSet filter clauses: candidates
  // ascend across batches and windows, so galloping probes replace the
  // per-candidate virtual get() (a from-scratch binary search on ARRAY
  // sets). One cursor per clause, private to this scorer's single scan.
  std::span<DocSetProbe> candidateFilterProbes;
  int32_t nextCandidatePostingsLeadDoc = -1;

  enum class CandidateCountAdmission : uint8_t {
    NONE,
    SAMPLING,
    ADMITTED,
    DENSE
  };
  CandidateCountAdmission candidateCountAdmission =
      CandidateCountAdmission::NONE;

  enum class DenseScoredAdmission : uint8_t {
    SCORE_FIRST,
    SAMPLING,
    ADMITTED
  };
  DenseScoredAdmission denseScoredAdmission =
      DenseScoredAdmission::SCORE_FIRST;
  int32_t denseSampleWindows = 0;
  int64_t denseSampleLead = 0;
  int64_t denseSampleSurvivors = 0;
  int32_t denseScoredTopK = 0;
  CandidateCountAdmission initialCandidateCountAdmission =
      CandidateCountAdmission::NONE;

  // Dense-scored admission considers requested depth, an initial survivor
  // sample, and non-lead cost. Keep the parameters together.
  static constexpr int32_t kDenseScoredMinTopK = 100;
  static constexpr int32_t kDenseAdmissionSampleWindows = 8;
  static constexpr int32_t kDenseAdmissionMinLeadPerWindow = 32;
  static constexpr int32_t kDenseAdmissionMaxNonLeadCostRatio = 8;
  // Minimum filter density (maxDoc/this) for the dense scored path to stay
  // eligible when a window filter is attached; see attachWindowFilter.
  static constexpr int64_t kDenseScoredMinFilterDensityInverse = 16;
  static constexpr int32_t kDenseAdmissionMaxDensityTopK = 1000;
  static constexpr int32_t kDenseAdmissionMinDensityPercent = 10;
  static constexpr int32_t kDenseAdmissionMaxDensityPercent = 60;
  static constexpr int32_t kDenseAdmissionDensityTopKSpan =
      kDenseAdmissionMaxDensityTopK - kDenseScoredMinTopK;
  static constexpr int32_t kDenseAdmissionDensityDenominator =
      100 * kDenseAdmissionDensityTopKSpan;

  static int32_t denseAdmissionDensityNumerator(int32_t topK) {
    int32_t clampedTopK = std::clamp(
        topK, kDenseScoredMinTopK, kDenseAdmissionMaxDensityTopK);
    return kDenseAdmissionMinDensityPercent * kDenseAdmissionDensityTopKSpan
        + (clampedTopK - kDenseScoredMinTopK)
            * (kDenseAdmissionMaxDensityPercent
                - kDenseAdmissionMinDensityPercent);
  }

  bool acceptsDoc(DocSet* filter, int32_t doc) {
    if (filter != nullptr && !filter->get(doc)) {
      return false;
    }
    return windowFilter == nullptr
        || (windowFilter->probes() ? windowFilter->acceptsProbe(doc)
                                   : windowFilter->accepts(doc));
  }

  TermQuery::Scorer* termClauseMember(size_t clause, size_t member) {
    return static_cast<TermQuery::Scorer*>(
        termClauses[clause].members[member]);
  }

  int32_t termClauseDocId(size_t clause) {
    int32_t doc = PostingsReader::END;
    for (size_t member = 0; member < termClauses[clause].members.size(); member++) {
      doc = std::min(doc, termClauseMember(clause, member)->docsEnum.docId());
    }
    return doc;
  }

  int32_t denseClauseDocId(const DenseClause& clause) {
    if (clause.term != nullptr) {
      return clause.term->docsEnum.docId();
    }
    if (clause.docSet != nullptr) {
      return clause.docSet->docId();
    }
    return clause.members.size() == 1 ? clause.members[0]->docId() : clause.doc;
  }

  int32_t denseClauseCountAdvance(
      DenseClause& clause, int32_t target, int32_t max) {
    if (clause.postings != nullptr) {
      int32_t doc = clause.postings->docId();
      return doc < target ? clause.postings->advanceDocOnly(target) : doc;
    }
    if (clause.docSet != nullptr) {
      int32_t doc = clause.docSet->docId();
      return doc < target ? clause.docSet->advance(target) : doc;
    }
    if (clause.members.size() == 1) return clause.members[0]->advanceWindow(target, max);
    if (clause.doc >= target && (clause.exact || clause.doc >= max)) return clause.doc;
    size_t hits = 0;
    // Beyond max the doc of a member without a probe is a bound that nothing has
    // verified.
    auto seek = [&](size_t i, int32_t from) {
      int32_t doc = clause.memberDocId(i);
      hits += (size_t) (doc < target);
      if (clause.probes[i] == nullptr) return clause.members[i]->advanceWindow(from, max);
      return doc < target ? clause.probes[i]->advanceDocOnly(target) : doc;
    };
    if (clause.crowded) {
      int32_t least = PostingsReader::END;
      size_t first = 0;
      for (size_t i = 0; i < clause.members.size(); i++) {
        int32_t doc = seek(i, target);
        if (doc < least) {
          least = doc;
          first = i;
        }
      }
      clause.doc = least;
      clause.exact = least < max || clause.probes[first] != nullptr;
    } else {
      while (clause.doc < target || (!clause.exact && clause.doc < max)) {
        size_t i = (size_t) clause.heap[0].member;
        int32_t doc = seek(i, std::max(target, clause.doc));
        clause.replaceTop({doc, (int32_t) i, doc < max || clause.probes[i] != nullptr});
      }
    }
    // Only a doc that is asked for alone tells about the next one: after a window
    // the members have moved before.  A member may stand before its answer, so the
    // answer is not read from the new heap.
    int32_t answer = clause.doc;
    if (max == target + 1) clause.setCrowded(hits, target);
    return answer;
  }

  void fillDenseClauseWindowBits(DenseClause& clause,
                                 std::span<uint64_t> bits,
                                 int32_t windowBase, int32_t windowEnd) {
    if (clause.term != nullptr) {
      clause.term->fillWindowBits(bits, windowBase, windowEnd);
      return;
    }
    if (clause.docSet != nullptr) {
      clause.docSet->fillWindowBits(bits, windowBase, windowEnd);
      return;
    }
    if (clause.members.size() == 1) {
      clause.members[0]->fillWindowBits(bits, windowBase, windowEnd);
      return;
    }
    size_t hits = 0;
    if (clause.crowded) {
      int32_t least = PostingsReader::END;
      for (size_t i = 0; i < clause.members.size(); i++) {
        int32_t doc = clause.memberDocId(i);
        if (doc < windowEnd) {
          clause.members[i]->fillWindowBits(bits, windowBase, windowEnd);
          doc = clause.memberDocId(i);
          // A probe is left at its last doc, others may be at their next one.
          hits += (size_t) (clause.probes[i] == nullptr || doc >= windowBase);
        }
        least = std::min(least, doc);
      }
      clause.doc = std::max(windowEnd, least);
      clause.exact = false;
    } else {
      for (; clause.doc < windowEnd; hits++) {
        size_t i = (size_t) clause.heap[0].member;
        clause.members[i]->fillWindowBits(bits, windowBase, windowEnd);
        int32_t doc = clause.memberDocId(i);
        bool exact = clause.probes[i] != nullptr;
        if (exact && doc < windowEnd) doc = clause.probes[i]->advanceDocOnly(windowEnd);
        clause.replaceTop({std::max(windowEnd, doc), (int32_t) i, exact});
      }
    }
    clause.setCrowded(hits, windowEnd);
  }

  // Returns whether any window bit survives the exclusions; the subtraction
  // loop accumulates it.
  bool applyProhibitedWindowBits(int32_t windowBase, int32_t windowEnd) {
    if (!negatedCountPath) {
      return true;
    }
    skipCount(SkipStats::negatedCountWindows);
    for (size_t clause = 0; clause < prohibitedDenseClauses.size(); clause++) {
      if (prohibitedExhausted[clause] != 0) {
        continue;
      }
      DenseClause& denseClause = prohibitedDenseClauses[clause];
      int32_t doc = denseClauseDocId(denseClause);
      // General fills own their bounded verification. Pre-driving their
      // exact cursors would inspect the suffix before a single bit is used.
      // A clause with a doc in the last window is likely to have one in this,
      // and its fill finds it.
      if (doc < windowBase - kWindowSize
          && (denseClause.term != nullptr || denseClause.docSet != nullptr)) {
        doc = denseClauseCountAdvance(denseClause, windowBase, windowEnd);
      }
      if (doc == PostingsReader::END) {
        prohibitedExhausted[clause] = 1;
        continue;
      }
      if (doc >= windowEnd) {
        continue;
      }

      clearWindowBits(clauseBits);
      fillDenseClauseWindowBits(
          denseClause, clauseBits, windowBase, windowEnd);
      skipCount(SkipStats::negatedCountExclFills);
      uint64_t remaining = 0;
      for (int32_t word = 0; word < kWindowWords; word++) {
        windowBits[(size_t) word] &= ~clauseBits[(size_t) word];
        remaining |= windowBits[(size_t) word];
      }
      if (denseClauseDocId(denseClause) == PostingsReader::END) {
        prohibitedExhausted[clause] = 1;
      }
      if (remaining == 0) return false;
    }
    return true;
  }

  int32_t termClauseAdvanceShallow(size_t clause, int32_t target) {
    int32_t upTo = PostingsReader::END;
    for (size_t member = 0; member < termClauses[clause].members.size(); member++) {
      upTo = std::min(upTo,
          termClauseMember(clause, member)->advanceShallow(target));
    }
    return upTo;
  }

  float termClauseGetMaxScore(size_t clause, int32_t upTo) {
    bool disjunction = termClauses[clause].members.size() > 1;
    SumScoreBound sum;
    for (size_t member = 0; member < termClauses[clause].members.size(); member++) {
      float bound = termClauseMember(clause, member)->getMaxScore(upTo);
      if (!std::isfinite(bound)) return std::numeric_limits<float>::infinity();
      sum.add(disjunction ? optionalUpperBound(bound) : bound);
    }
    return sum.bound(true);
  }

  int32_t leadTermGroupDocId() {
    int32_t doc = PostingsReader::END;
    for (auto& term : leadGroupTerms) {
      int32_t termDoc = term.index < term.size
        ? term.docs[(size_t) term.index]
        : term.scorer->docsEnum.docId();
      doc = std::min(doc, termDoc);
    }
    return doc;
  }

  int32_t advanceLeadTermGroup(int32_t target) {
    int32_t doc = PostingsReader::END;
    for (auto& term : leadGroupTerms) {
      while (term.index < term.size && term.docs[(size_t) term.index] < target) {
        term.index++;
      }
      int32_t termDoc;
      if (term.index < term.size) {
        termDoc = term.docs[(size_t) term.index];
      } else {
        term.index = 0;
        term.size = 0;
        termDoc = term.scorer->docsEnum.docId();
        if (termDoc < target) {
          termDoc = term.scorer->advance(target);
        }
      }
      doc = std::min(doc, termDoc);
    }
    return doc;
  }

  LUXIR_NOINLINE int32_t refillLeadGroupTerm(BufferedTerm& term, int32_t upTo) {
    term.index = 0;
    term.size = term.scorer->fillScoreBlock(
        term.docs.data(), term.scores.data(), kChunk, upTo);
    return term.size == 0 ? PostingsReader::END : term.docs[0];
  }

  // The next docs of the leading union and their scores.  A term that has none
  // left before upTo is not asked again.
  LUXIR_NOINLINE int32_t fillLeadTermGroupScoreBlock(int32_t* docs, float* scores,
                                                     int32_t count, int32_t upTo) {
    auto nextDoc = [&](BufferedTerm& term) LUXIR_INLINE {
      return term.index < term.size ? term.docs[(size_t) term.index]
                                    : refillLeadGroupTerm(term, upTo);
    };
    int32_t doc = PostingsReader::END;
    for (auto& term : leadGroupTerms) {
      term.doc = nextDoc(term);
      doc = std::min(doc, term.doc);
    }
    int32_t filled = 0;
    while (filled < count && doc < upTo) {
      float score = 0.0f;
      int32_t next = PostingsReader::END;
      for (auto& term : leadGroupTerms) {
        if (term.doc == doc) {
          score += term.scores[(size_t) term.index];
          term.index++;
          term.doc = nextDoc(term);
        }
        next = std::min(next, term.doc);
      }
      docs[filled] = doc;
      scores[filled] = score;
      filled++;
      doc = next;
    }
    return filled;
  }

  int32_t fillTermClauseLeadScoreBlock(int32_t* docs, float* scores,
                                       int32_t count, int32_t upTo) {
    if (leadGroupTerms.empty()) {
      return termClauseMember(0, 0)->fillScoreBlock(
          docs, scores, count, upTo);
    }
    return fillLeadTermGroupScoreBlock(docs, scores, count, upTo);
  }

  int32_t termClauseScoreDocId(size_t clause) {
    return clause == 0 && !leadGroupTerms.empty()
      ? leadTermGroupDocId()
      : termClauseDocId(clause);
  }

  int32_t termClauseScoreAdvance(size_t clause, int32_t target) {
    if (clause == 0 && !leadGroupTerms.empty()) {
      return advanceLeadTermGroup(target);
    }
    int32_t doc = PostingsReader::END;
    for (size_t member = 0; member < termClauses[clause].members.size(); member++) {
      auto* scorer = termClauseMember(clause, member);
      int32_t memberDoc = scorer->docId();
      if (memberDoc < target) memberDoc = scorer->advance(target);
      doc = std::min(doc, memberDoc);
    }
    return doc;
  }

  int32_t compactByRemainingBound(int32_t size, double remaining) {
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      if (boundBelowFloor((double) candScores[(size_t) i] + remaining)) {
        continue;
      }
      if (write != i) {
        candDocs[(size_t) write] = candDocs[(size_t) i];
        candScores[(size_t) write] = candScores[(size_t) i];
      }
      write++;
    }
    return write;
  }

  // True when no match bounded by `bound` (a double sum of clause scores and
  // their maxima) can reach the floor. One or two float addends round once,
  // and fl(a + b) is order-free and monotone in each addend, so the bound
  // rounded to float is exact: ties at a uniform score, whose floor sits one
  // float above it, are rejected. More addends round per step and keep the
  // relative slack.
  bool boundBelowFloor(double bound) const LUXIR_INLINE {
    if (exactScoreBound) return (float) bound < minCompetitiveScore;
    return bound * scoreBoundFactor < (double) minCompetitiveScore;
  }

  bool remainingBoundCanDrop(double remaining) const {
    return minCompetitiveScore > 0.0f
        && boundBelowFloor(remaining);
  }

  int32_t batchCompactByRemainingBound(
      int32_t size, double remaining) LUXIR_INLINE {
    for (int32_t i = 0; i < size; i++) {
      boundDrops[(size_t) i] =
          boundBelowFloor((double) candScores[(size_t) i] + remaining);
    }

    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      if (boundDrops[(size_t) i] != 0) continue;
      if (write != i) {
        candDocs[(size_t) write] = candDocs[(size_t) i];
        candScores[(size_t) write] = candScores[(size_t) i];
      }
      write++;
    }
    return write;
  }

  LUXIR_NOINLINE int32_t applyTermGroupToCandidates(size_t clause, int32_t size) {
    size_t words = ((size_t) size + 63) >> 6;
    std::fill(groupMatchBits.begin(), groupMatchBits.begin() + (ptrdiff_t) words, 0);
    std::fill(groupScores.begin(), groupScores.begin() + size, 0.0f);
    auto matches = groupMatchBits.first(words);
    for (size_t member = 0; member < termClauses[clause].members.size(); member++) {
      termClauseMember(clause, member)->addToCandidates(
          candDocs.data(), groupScores.data(), size, matches);
    }
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      if ((matches[(size_t) (i >> 6)] & (1ULL << (i & 63))) == 0) continue;
      candDocs[(size_t) write] = candDocs[(size_t) i];
      candScores[(size_t) write] = candScores[(size_t) i] + groupScores[(size_t) i];
      write++;
    }
    return write;
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t scorerDocId(size_t index) {
    if constexpr (TermFast) {
      return termScorers[index]->docsEnum.docId();
    } else if constexpr (TermTailFast) {
      return index == 0 ? scorers[0]->docId()
                        : termScorers[index]->docsEnum.docId();
    } else {
      return scorers[index]->docId();
    }
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t scorerAdvance(size_t index, int32_t target) {
    if constexpr (TermFast) {
      return termScorers[index]->docsEnum.advance(target);
    } else if constexpr (TermTailFast) {
      return index == 0 ? scorers[0]->advance(target)
                        : termScorers[index]->docsEnum.advance(target);
    } else {
      return scorers[index]->advance(target);
    }
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t scorerAdvanceLead(int32_t target) {
    const int64_t before =
        SkipStats::enabled ? SkipStats::tfreqBlocksDecoded : 0;
    int32_t doc = scorerAdvance<TermFast, TermTailFast>(0, target);
    if (SkipStats::enabled) {
      SkipStats::conjScoredLeadFreqDecodes +=
          SkipStats::tfreqBlocksDecoded - before;
    }
    return doc;
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t scorerCountSeek(size_t index, int32_t target, int32_t max) {
    auto seekTerm = [&](size_t termIndex) {
      auto& docs = termScorers[termIndex]->docsEnum;
      int32_t doc = docs.docId();
      return doc < target ? docs.advanceDocOnly(target) : doc;
    };
    if constexpr (TermFast) {
      return seekTerm(index);
    } else if constexpr (TermTailFast) {
      return index == 0
          ? scorers[0]->advanceWindow(target, max) : seekTerm(index);
    } else {
      // A DocSet clause makes allTermScorers false, but it must not demote
      // the remaining terms to generic Scorer::advance (which can decode
      // frequencies). Preserve the docs-only word-probe route per clause.
      if (termScorers[index] != nullptr) {
        return seekTerm(index);
      }
      return scorers[index]->advanceWindow(target, max);
    }
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t scorerAdvanceShallow(size_t index, int32_t target) {
    if constexpr (TermFast) {
      return termScorers[index]->advanceShallow(target);
    } else if constexpr (TermTailFast) {
      return index == 0 ? scorers[0]->advanceShallow(target)
                        : termScorers[index]->advanceShallow(target);
    } else {
      return scorers[index]->advanceShallow(target);
    }
  }

  template <bool TermFast, bool TermTailFast = false>
  float scorerGetMaxScore(size_t index, int32_t upTo) {
    if constexpr (TermFast) {
      return termScorers[index]->getMaxScore(upTo);
    } else if constexpr (TermTailFast) {
      return index == 0 ? scorers[0]->getMaxScore(upTo)
                        : termScorers[index]->getMaxScore(upTo);
    } else {
      return scorers[index]->getMaxScore(upTo);
    }
  }

  template <bool TermFast>
  int32_t scorerFillScoreBlock(size_t index, int32_t* docs, float* scores,
                               int32_t count, int32_t upTo) {
    if constexpr (TermFast) {
      return termScorers[index]->fillScoreBlock(docs, scores, count, upTo);
    } else {
      return scorers[index]->fillScoreBlock(docs, scores, count, upTo);
    }
  }

  template <bool CheckBound>
  int32_t LUXIR_INLINE applyScoredProbeToCandidates(
      TermQuery::Scorer* scorer, int32_t size,
      double remaining) {
    // Child probes mutate postings, never the parent's scratch bindings.
    // Retain the bases across probes instead of reloading each candidate.
    int32_t* docs = candDocs.data();
    float* scores = candScores.data();
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      int32_t doc = docs[(size_t) i];
      float sum = scores[(size_t) i];
      if constexpr (CheckBound) {
        if (boundBelowFloor((double) sum + remaining)) {
          continue;
        }
      }
      float clauseScore;
      if (!scorer->matchScoredProbe(doc, clauseScore)) continue;
      docs[(size_t) write] = doc;
      scores[(size_t) write] = sum + clauseScore;
      write++;
    }
    return write;
  }

  template <bool CheckBound, bool TermFast, bool TermTailFast = false>
  int32_t LUXIR_INLINE applyScorerToCandidates(
      size_t clause, int32_t size, double remaining) {
    // A batch probes one child. Retain that binding across its calls rather
    // than recovering it from the parent's span and clause index per doc.
    auto* scorer = [&] {
      if constexpr (TermFast || TermTailFast) return termScorers[clause];
      else return scorers[clause];
    }();
    int32_t scorerDoc;
    if constexpr (TermFast || TermTailFast) {
      assert(!TermTailFast || clause > 0);
      scorerDoc = scorer->docsEnum.docId();
    } else {
      scorerDoc = scorer->docId();
    }
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      int32_t doc = candDocs[(size_t) i];
      float sum = candScores[(size_t) i];
      if constexpr (CheckBound) {
        if (boundBelowFloor((double) sum + remaining)) {
          continue;
        }
      }
      if (scorerDoc < doc) {
        if constexpr (TermFast || TermTailFast) {
          scorerDoc = disableScoredProbeForTests
              ? scorer->docsEnum.advance(doc) : scorer->advanceScoredProbe(doc);
        } else {
          scorerDoc = scorer->advance(doc);
        }
      }
      if (scorerDoc != doc) continue;
      candDocs[(size_t) write] = doc;
      candScores[(size_t) write] = sum + scorer->score();
      write++;
    }
    return write;
  }

  int32_t advanceCandidatePostingsLead(int32_t target) {
    int32_t doc = nextCandidatePostingsLeadDoc;
    if (doc < target) {
      auto& docsEnum = candidatePostingsLead->docsEnum;
      doc = docsEnum.docId();
      if (doc < target) {
        doc = docsEnum.advanceDocOnly(target);
      }
      nextCandidatePostingsLeadDoc = doc;
    }
    return doc;
  }

  int32_t gatherCandidatePostingsLead(int32_t min, int32_t upTo) {
    PostingsCandidateBatch batch = copyPostingsCandidates(
        candidatePostingsLead->docsEnum, candDocs,
        nextCandidatePostingsLeadDoc, min, upTo);
    nextCandidatePostingsLeadDoc = batch.nextDoc;
    std::fill(
        candScores.begin(), candScores.begin() + batch.size, 0.0f);
    return batch.size;
  }

  // Keep the first n candidates' docs and scores that the caller's filter and
  // a filled window filter accept.
  LUXIR_NOINLINE int32_t retainAccepted(DocSetProbe& accepted, bool fillFilter, int32_t n) {
    int32_t* docs = candDocs.data();
    float* scores = candScores.data();
    int32_t write = 0;
    accepted.intersect({docs, (size_t) n}, [&](int32_t doc, int32_t i) LUXIR_INLINE {
      if (fillFilter && !windowFilter->accepts(doc)) return;
      docs[write] = doc;
      scores[write++] = scores[i];
    });
    return write;
  }

  // The same for docs alone, and any window filter. Which filters there are is
  // settled once for the batch.
  LUXIR_NOINLINE int32_t retainAcceptedDocs(DocSetProbe& accepted, int32_t n) {
    int32_t* docs = candDocs.data();
    auto retain = [&](auto accepts) LUXIR_INLINE {
      int32_t write = 0;
      accepted.intersect({docs, (size_t) n}, [&](int32_t doc, int32_t) LUXIR_INLINE {
        if (accepts(doc)) docs[write++] = doc;
      });
      return write;
    };
    if (windowFilter == nullptr) {
      return accepted.acceptsAll() ? n : retain([](int32_t) LUXIR_INLINE { return true; });
    }
    if (windowFilter->probes()) {
      return retain([&](int32_t doc) LUXIR_INLINE { return windowFilter->acceptsProbe(doc); });
    }
    return retain([&](int32_t doc) LUXIR_INLINE { return windowFilter->accepts(doc); });
  }

  int32_t compactCandidateFilters(int32_t size, DocSetProbe& accepted) {
    size = retainAcceptedDocs(accepted, size);
    int32_t write;

    assert(candidateFilters.size() == scorers.size());
    assert(candidateFilterDocSets.size() == scorers.size());
    for (size_t clause = 0; clause < scorers.size() && size > 0;
         clause++) {
      if (candidateFilters[clause] == 0) {
        continue;
      }
      DocSet* docSet = candidateFilterDocSets[clause];
      TermQuery::Scorer* term = termScorers[clause];
      assert(docSet != nullptr || term != nullptr);
      write = 0;
      for (int32_t i = 0; i < size; i++) {
        int32_t doc = candDocs[(size_t) i];
        bool accepted;
        if (docSet != nullptr) {
          accepted = candidateFilterProbes[clause].get(doc);
        } else {
          int32_t filterDoc = term->docsEnum.docId();
          if (filterDoc < doc) {
            filterDoc = term->docsEnum.advanceDocOnly(doc);
          }
          accepted = filterDoc == doc;
        }
        if (accepted) {
          candDocs[(size_t) write++] = doc;
        }
      }
      size = write;
    }
    return size;
  }

  int32_t compactCandidateProhibited(int32_t size) {
    if ((candidateProhibitedTerms.empty()
         && candidateProhibitedDocSets.empty())
        || size == 0) {
      return size;
    }
    size_t words = ((size_t) size + 63) >> 6;
    std::fill(clauseBits.begin(), clauseBits.begin() + (ptrdiff_t) words, 0);
    auto matches = clauseBits.first(words);
    for (auto* term : candidateProhibitedTerms) {
      term->addMatchesToCandidates(candDocs.data(), size, matches);
    }
    for (DocSetProbe& probe : candidateProhibitedDocSetProbes) {
      for (int32_t i = 0; i < size; i++) {
        if (probe.get(candDocs[(size_t) i])) {
          matches[(size_t) (i >> 6)] |= 1ULL << (i & 63);
        }
      }
    }
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      if ((matches[(size_t) (i >> 6)] & (1ULL << (i & 63))) != 0) {
        continue;
      }
      candDocs[(size_t) write] = candDocs[(size_t) i];
      candScores[(size_t) write] = candScores[(size_t) i];
      write++;
    }
    return write;
  }

  int32_t compactCompetitiveCandidates(int32_t size) {
    if (minCompetitiveScore == std::numeric_limits<float>::lowest()) {
      return size;
    }
    int32_t write = 0;
    for (int32_t i = 0; i < size; i++) {
      if (candScores[(size_t) i] < minCompetitiveScore) {
        continue;
      }
      candDocs[(size_t) write] = candDocs[(size_t) i];
      candScores[(size_t) write] = candScores[(size_t) i];
      write++;
    }
    return write;
  }

  template <bool TermFast, bool TermTailFast = false,
            bool CandidatePostingsFeed = false,
            bool CandidateTermFeed = false>
  int32_t scoreNextWindowImpl(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                              float minCompetitiveScore) {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return luxir::PostingsReader::END;
    }
    if (minCompetitiveScore > this->minCompetitiveScore) {
      this->minCompetitiveScore = minCompetitiveScore;
    }

    int32_t leadDoc;
    if constexpr (CandidatePostingsFeed) {
      assert(candidatePostingsLead != nullptr);
      leadDoc = advanceCandidatePostingsLead(min);
    } else {
      leadDoc = scorerDocId<TermFast, TermTailFast>(0);
      if (leadDoc < min) {
        leadDoc = scorerAdvanceLead<TermFast, TermTailFast>(min);
      }
    }
    const bool exactDrive =
        !competitivePruning && !disableExactScoredBoundsBypassForTests;
    DocSetProbe accepted(filter);
    if constexpr (CandidateTermFeed) {
      assert(CandidatePostingsFeed);
      assert(candidateLeadScoreScorer != nullptr);
    }

    for (;;) {
      if (leadDoc == luxir::PostingsReader::END) {
        out.max = max;
        return luxir::PostingsReader::END;
      }
      if (leadDoc >= max) {
        out.max = max;
        return leadDoc;
      }

      int32_t upTo = max - 1;
      if (exactDrive) {
        // Exact collection pins theta at the lowest float, so score bounds
        // cannot reject a window or candidate. Keep the same lead batches
        // and scored resident probes without parsing impact headers merely
        // to establish a useless bound horizon.
      } else {
        // Window = [leadDoc, upTo], bounded by the scoring clauses' shallow
        // blocks. A filter is a zero-score required clause: it owns
        // membership and may own the candidate feed, but contributes no
        // score bound and must not parse frequency/impact data here.
        // Child calls cannot change the parent's clause count. Keep it
        // local across shallow probes rather than reloading after each one.
        const size_t numScorers = scorers.size();
        for (size_t c = 0; c < numScorers; c++) {
          if (scoringClauses[c] != 0) {
            upTo = std::min(
                upTo,
                scorerAdvanceShallow<TermFast, TermTailFast>(c, leadDoc));
          }
        }
        if (upTo < leadDoc) {
          upTo = leadDoc;
        }
        suffixMax[numScorers] = 0.0;
        for (size_t c = numScorers; c-- > 0; ) {
          windowMax[c] = scoringClauses[c] != 0
              ? scorerGetMaxScore<TermFast, TermTailFast>(c, upTo)
              : 0.0f;
          suffixMax[c] = suffixMax[c + 1] + (double) windowMax[c];
        }
        // Keep all-term bulk bounds group-granular so candidate windows do
        // not pay for block-level refinement.
        if (boundBelowFloor(suffixMax[0])) {
          skippedWindowCount++;
          if (upTo >= max - 1) {
            out.max = max;
            return upTo + 1;
          }
          if constexpr (CandidatePostingsFeed) {
            leadDoc = advanceCandidatePostingsLead(upTo + 1);
          } else {
            leadDoc = scorerAdvanceLead<TermFast, TermTailFast>(upTo + 1);
          }
          continue;
        }
      }

      // Produce this window: chunks of lead docs, one pass per other clause.
      if (windowFilter != nullptr && windowFilter->requiresBoundedWindow()
          && upTo - leadDoc >= kWindowSize) {
        upTo = leadDoc + kWindowSize - 1;
      }
      out.max = upTo + 1;
      if (windowFilter != nullptr && !windowFilter->probes()
          && !windowFilter->prepare(leadDoc, upTo + 1)) {
        out.min = leadDoc;
        return upTo + 1;
      }
      // Last lead doc fully decided (emitted or rejected).  Resume from this,
      // not from lead->docId(): fill contracts differ on where the lead rests
      // after a fill (TermQuery leaves it ON the last emitted doc; the base
      // Scorer contract has already advanced PAST it), so a docId()-based
      // resume can skip a doc at a buffer boundary.
      int32_t lastDecided = -1;
      // A filter that fills the window is at its end already and cannot go back: no pause
      // before that. The window is short, and out has room for all batches of it.
      const int32_t pause = windowFilter != nullptr && windowFilter->requiresBoundedWindow()
          ? PostingsReader::END : pauseAfter;
      for (;;) {
        if (out.size + candidateBatchSize > (int32_t) outDocs.size() || lastDecided >= pause) {
          // out is nearly full, or the caller wants to pause: the next call goes on
          // in this window right after the last decided doc.
          assert(lastDecided >= 0);
          return lastDecided + 1;
        }
        int32_t n;
        if constexpr (CandidatePostingsFeed) {
          n = gatherCandidatePostingsLead(leadDoc, upTo + 1);
        } else {
          const int64_t leadFreqDecodesBefore =
              SkipStats::enabled ? SkipStats::tfreqBlocksDecoded : 0;
          n = scorerFillScoreBlock<TermFast>(
              0, candDocs.data(), candScores.data(), kChunk, upTo + 1);
          if (SkipStats::enabled) {
            SkipStats::conjScoredLeadFreqDecodes +=
                SkipStats::tfreqBlocksDecoded - leadFreqDecodesBefore;
          }
        }
        if (n == 0) {
          break;
        }
        lastDecided = candDocs[(size_t) n - 1];
        if constexpr (CandidateTermFeed) {
          n = compactCandidateFilters(n, accepted);
          if (n > 0) {
            n = applyScoredProbeToCandidates<false>(
                candidateLeadScoreScorer, n,
                std::numeric_limits<double>::infinity());
          }
          for (size_t c = 1; c < scorers.size() && n > 0; c++) {
            if (candidateFilters[c] != 0) {
              continue;
            }
            assert(termScorers[c] != nullptr);
            n = applyScoredProbeToCandidates<false>(
                termScorers[c], n,
                std::numeric_limits<double>::infinity());
          }
        } else {
          bool fillFilter = windowFilter != nullptr && !windowFilter->probes();
          if (filter != nullptr || fillFilter) n = retainAccepted(accepted, fillFilter, n);
          for (size_t c = 1; c < scorers.size() && n > 0; c++) {
            const double remaining = exactDrive
                ? std::numeric_limits<double>::infinity()
                : suffixMax[c];  // clauses [c, end) add at most this
            const bool batchBound = !disableBatchBoundForTests;
            if (batchBound && remainingBoundCanDrop(remaining)) {
              n = batchCompactByRemainingBound(n, remaining);
              if (n == 0) continue;
            }
            if constexpr (TermFast || TermTailFast) {
              if (!disableScoredProbeForTests) {
                n = batchBound
                    ? applyScoredProbeToCandidates<false>(
                        termScorers[c], n, remaining)
                    : applyScoredProbeToCandidates<true>(
                        termScorers[c], n, remaining);
                continue;
              }
            }
            n = batchBound
                ? applyScorerToCandidates<
                    false, TermFast, TermTailFast>(c, n, remaining)
                : applyScorerToCandidates<
                    true, TermFast, TermTailFast>(c, n, remaining);
          }
        }
        if (!candidateProhibitedTerms.empty()
            || !candidateProhibitedDocSets.empty()) {
          n = compactCompetitiveCandidates(n);
          n = compactCandidateProhibited(n);
        }
        for (int32_t i = 0; i < n; i++) {
          if (candScores[(size_t) i] < this->minCompetitiveScore) continue;
          int32_t doc = candDocs[(size_t) i];
          if constexpr (!CandidateTermFeed) {
            if (windowFilter != nullptr && windowFilter->probes()
                && !windowFilter->acceptsProbe(doc)) continue;
          }
          outDocs[(size_t) out.size] = doc;
          outScores[(size_t) out.size] = candScores[(size_t) i];
          out.size++;
        }
      }
      return upTo + 1;
    }
  }

  int32_t scoreNextWindowTermClauses(ScoreWindow& out, DocSet* filter,
                                     int32_t min, int32_t max,
                                     float minCompetitiveScore) {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) return PostingsReader::END;
    if (minCompetitiveScore > this->minCompetitiveScore) {
      this->minCompetitiveScore = minCompetitiveScore;
    }

    int32_t leadDoc = termClauseScoreDocId(0);
    if (leadDoc < min) leadDoc = termClauseScoreAdvance(0, min);
    DocSetProbe accepted(filter);

    for (;;) {
      if (leadDoc == PostingsReader::END) {
        out.max = max;
        return PostingsReader::END;
      }
      if (leadDoc >= max) {
        out.max = max;
        return leadDoc;
      }

      int32_t upTo = max - 1;
      for (size_t c = 0; c < termClauses.size(); c++) {
        upTo = std::min(upTo, termClauseAdvanceShallow(c, leadDoc));
      }
      if (upTo < leadDoc) upTo = leadDoc;
      suffixMax[termClauses.size()] = 0.0;
      for (size_t c = termClauses.size(); c-- > 0; ) {
        windowMax[c] = termClauseGetMaxScore(c, upTo);
        suffixMax[c] = suffixMax[c + 1] + (double) windowMax[c];
      }
      if (boundBelowFloor(suffixMax[0])) {
        skippedWindowCount++;
        if (upTo >= max - 1) {
          out.max = max;
          return upTo + 1;
        }
        leadDoc = termClauseScoreAdvance(0, upTo + 1);
        continue;
      }

      skipCount(SkipStats::conjDisjGroupScoreWindows);
      if (windowFilter != nullptr && windowFilter->requiresBoundedWindow()
          && upTo - leadDoc >= kWindowSize) {
        upTo = leadDoc + kWindowSize - 1;
      }
      out.max = upTo + 1;
      if (windowFilter != nullptr && !windowFilter->probes()
          && !windowFilter->prepare(leadDoc, upTo + 1)) {
        out.min = leadDoc;
        return upTo + 1;
      }
      int32_t lastDecided = -1;
      for (;;) {
        if (out.size + kChunk > (int32_t) outDocs.size()) {
          assert(lastDecided >= 0);
          return lastDecided + 1;
        }
        int32_t n = fillTermClauseLeadScoreBlock(
            candDocs.data(), candScores.data(), kChunk, upTo + 1);
        if (n == 0) break;
        lastDecided = candDocs[(size_t) n - 1];

        bool fillFilter = windowFilter != nullptr && !windowFilter->probes();
        if (filter != nullptr || fillFilter) n = retainAccepted(accepted, fillFilter, n);

        for (size_t c = 1; c < termClauses.size() && n > 0; c++) {
          double remaining = suffixMax[c];
          if (termClauses[c].members.size() > 1) {
            n = compactByRemainingBound(n, remaining);
            if (n > 0) n = applyTermGroupToCandidates(c, n);
            continue;
          }

          auto* scorer = termClauseMember(c, 0);
          int32_t scorerDoc = scorer->docId();
          int32_t write = 0;
          for (int32_t i = 0; i < n; i++) {
            int32_t doc = candDocs[(size_t) i];
            float sum = candScores[(size_t) i];
            if (boundBelowFloor((double) sum + remaining)) {
              continue;
            }
            if (scorerDoc < doc) scorerDoc = scorer->advance(doc);
            if (scorerDoc != doc) continue;
            candDocs[(size_t) write] = doc;
            candScores[(size_t) write] = sum + scorer->score();
            write++;
          }
          n = write;
        }

        for (int32_t i = 0; i < n; i++) {
          if (candScores[(size_t) i] < this->minCompetitiveScore) continue;
          int32_t doc = candDocs[(size_t) i];
          if (windowFilter != nullptr && windowFilter->probes()
              && !windowFilter->acceptsProbe(doc)) continue;
          outDocs[(size_t) out.size] = doc;
          outScores[(size_t) out.size] = candScores[(size_t) i];
          out.size++;
        }
      }
      return upTo + 1;
    }
  }

  void clearWindowBits(std::span<uint64_t> bits) {
    std::fill(bits.begin(), bits.end(), 0);
  }

  // Stops at the first nonzero word, so a dense window reads one word.
  bool anyWindowBits() const {
    for (uint64_t bits : windowBits) {
      if (bits != 0) return true;
    }
    return false;
  }

  int64_t popCountWindowBits() const {
    int64_t total = 0;
    for (uint64_t bits : windowBits) {
      total += std::popcount(bits);
    }
    return total;
  }

  [[gnu::noinline]] int32_t proofLowerBoundAll(int32_t target) {
    for (;;) {
      int32_t before = target;
      for (auto* proof : membershipProofs) {
        target = proof->nextPossible(target);
        if (target == PostingsReader::END) return target;
      }
      if (target == before) return target;
    }
  }

  [[gnu::always_inline]] int32_t proofLowerBound(int32_t target) {
    assert(!membershipProofs.empty());
    if (membershipProofs.size() == 1) return membershipProofs.front()->nextPossible(target);
    return proofLowerBoundAll(target);
  }

  // An array filter with fewer docs than the cheapest clause.
  bool domainLeads(const DocSet* filter) const {
    const ArrDocSet* array = asArray(filter);
    return array != nullptr && (int64_t) array->docs().size() < leadCost;
  }

  // No doc from target up to the returned one can match, whatever the clauses say.
  [[gnu::always_inline]] int32_t nextPossible(DocSet* filter, int32_t target) {
    if (!membershipProofs.empty()) target = proofLowerBound(target);
    return domain.next(filter, target);
  }

  int32_t ratchetDenseWindow(DocSet* filter, int32_t min, int32_t max) {
    min = nextPossible(filter, min);
    if (min >= max) return min;
    for (size_t c = 0; c < denseClauses.size(); c++) {
      // A bounded exact seek retains late-range jumps without verifying
      // past the caller's span. Its approximation may be unconfirmed at the
      // previous bound, so generic leaves must re-enter the bounded API.
      int32_t doc;
      if (denseClauses[c].term == nullptr
          && denseClauses[c].docSet == nullptr) {
        doc = denseClauseCountAdvance(denseClauses[c], min, max);
      } else {
        doc = denseClauseDocId(denseClauses[c]);
        if (doc < min) doc = denseClauseCountAdvance(denseClauses[c], min, max);
      }
      if (doc > min) min = nextPossible(filter, doc);
      if (min >= max) {
        break;
      }
    }
    // May be >= max (or END): every doc below it fails some clause, so it
    // is a sound resume point either way.
    return min;
  }

  // Probe the clauses for each of a window's few docs.  A doc stays that all of
  // them match, or with kExcluded that none does.  Returns whether any stays.
  template <bool kExcluded = false>
  bool leapfrogDenseClauses(std::span<DenseClause> clauses,
                            int32_t windowBase, int32_t windowEnd) {
    int32_t innerSize = windowEnd - windowBase;
    uint64_t remaining = 0;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        int32_t doc = windowBase + index;
        for (DenseClause& clause : clauses) {
          int32_t clauseDoc;
          if (clause.postings != nullptr) {
            clauseDoc = clause.postings->docId();
            if (clauseDoc < doc) clauseDoc = clause.postings->advanceDocOnlyInline(doc);
          } else {
            clauseDoc = denseClauseCountAdvance(clause, doc, doc + 1);
          }
          if ((clauseDoc == doc) == kExcluded) {
            windowBits[(size_t) word] &= ~(1ULL << bit);
            break;
          }
        }
        bits &= bits - 1;
      }
      remaining |= windowBits[(size_t) word];
    }
    return remaining != 0;
  }

  void applyWindowFilter(int32_t windowBase, int32_t windowEnd) {
    if (windowFilter == nullptr) return;
    for (auto* proof : membershipProofs.first((size_t)candidateProofCount)) {
      // The ratchet established a possible start for every proof.
      if (windowEnd > proof->possibleEnd()) proof->intersect(windowBits, windowBase);
    }
    windowFilter->intersect(windowBits, windowBase);
  }

  bool fillDenseWindowBits(DocSet* filter, int32_t min, int32_t max,
                           int32_t& windowBase, int32_t& windowEnd) {
    windowBase = ratchetDenseWindow(filter, min, max);
    windowEnd = windowBase;
    if (windowBase >= max) {
      return false;
    }

    int32_t requestedEnd = windowBase + kWindowSize;
    if (requestedEnd < windowBase) {
      requestedEnd = max;
    }
    windowEnd = std::min(requestedEnd, max);
    windowEnd = domain.end(filter, windowBase, windowEnd);

    if (windowFilter != nullptr
        && !windowFilter->prepare(windowBase, windowEnd)) {
      return false;
    }
    clearWindowBits(windowBits);
    if (asArray(filter) != nullptr
        && (int32_t) domain.arrayDocs().size() < kDomainLeapfrogThreshold) {
      // The filter's few docs are a first clause that is there already.
      for (int32_t doc : domain.arrayDocs()) {
        int32_t index = doc - windowBase;
        windowBits[(size_t) index >> 6] |= 1ULL << (index & 63);
      }
      if (!leapfrogDenseClauses(denseClauses, windowBase, windowEnd)
          || (negatedCountPath
              && !leapfrogDenseClauses<true>(prohibitedDenseClauses, windowBase, windowEnd))) {
        return false;
      }
      applyWindowFilter(windowBase, windowEnd);
      return true;
    }
    fillDenseClauseWindowBits(
        denseClauses[0], windowBits, windowBase, windowEnd);
    auto belowLeapfrogThreshold = [&](int32_t threshold) {
      int32_t card = 0;
      for (uint64_t bits : windowBits) {
        card += (int32_t) std::popcount(bits);
      }
      return card < threshold;
    };
    int32_t threshold = countLeadIsDocSet
        ? docSetLeadLeapfrogThresholdForTests
        : termLeadLeapfrogThresholdForTests;
    // The loops below that rewrite the window report whether it kept a bit.
    // A lone lead fill is a scorer's own kernel: test its first nonzero word.
    bool nonEmpty = denseClauses.size() > 1 || anyWindowBits();
    if (threshold > 0 && denseClauses.size() >= 2
        && belowLeapfrogThreshold(threshold)) {
      if (!countLeadIsDocSet) {
        skipCount(SkipStats::conjTermLeadFirstFillLeapfrogs);
      }
      nonEmpty = leapfrogDenseClauses(denseClauses.subspan(1), windowBase, windowEnd);
    } else {
      for (size_t c = 1; c < denseClauses.size(); c++) {
        clearWindowBits(clauseBits);
        fillDenseClauseWindowBits(
            denseClauses[c], clauseBits, windowBase, windowEnd);
        uint64_t remaining = 0;
        for (int32_t w = 0; w < kWindowWords; w++) {
          windowBits[(size_t) w] &= clauseBits[(size_t) w];
          remaining |= windowBits[(size_t) w];
        }
        nonEmpty = remaining != 0;
        if (c + 1 < denseClauses.size()
            && belowLeapfrogThreshold(
                denseLeapfrogThresholdForTests)) {
          nonEmpty = leapfrogDenseClauses(denseClauses.subspan(c + 1), windowBase, windowEnd);
          break;
        }
      }
    }

    // An empty window skips the exclusion, domain and filter work.
    if (!nonEmpty || !applyProhibitedWindowBits(windowBase, windowEnd)) return false;
    domain.intersect(filter, windowBits, windowBase, windowEnd);
    applyWindowFilter(windowBase, windowEnd);
    return true;
  }

  void emitWindowBits(ScoreWindow& out, int32_t windowBase,
                      int32_t windowEnd) const {
    int32_t innerSize = windowEnd - windowBase;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        assert(out.size < kWindowSize);
        out.docs[(size_t) out.size] = windowBase + index;
        out.size++;
        bits &= bits - 1;
      }
    }
  }

  std::span<int32_t> denseClauseFreqs(size_t clause) {
    return denseFreqs.subspan(
        clause * (size_t) kWindowSize, (size_t) kWindowSize);
  }

  int32_t ratchetDenseScoredWindow(DocSet* filter, int32_t min, int32_t max) {
    min = nextPossible(filter, min);
    if (min >= max) return min;
    for (TermQuery::Scorer* scorer : termScorers) {
      int32_t doc = scorer->docId();
      if (doc < min) {
        doc = scorer->advance(min);
      }
      if (doc > min) min = nextPossible(filter, doc);
      if (min >= max) {
        break;
      }
    }
    return min;
  }

  bool fillDenseScoredWindowBits(
      DocSet* filter, int32_t min, int32_t max,
      int32_t& windowBase, int32_t& windowEnd, int64_t& leadPostings) {
    windowBase = ratchetDenseScoredWindow(filter, min, max);
    windowEnd = windowBase;
    leadPostings = 0;
    if (windowBase >= max) {
      return false;
    }

    windowEnd = windowBase + std::min(kWindowSize, max - windowBase);
    windowEnd = domain.end(filter, windowBase, windowEnd);
    if (windowFilter != nullptr
        && !windowFilter->prepare(windowBase, windowEnd)) {
      return false;
    }

    clearWindowBits(windowBits);
    termScorers[0]->fillWindowBitsAndFreqs(
        windowBits, denseClauseFreqs(0), windowBase, windowEnd);
    leadPostings = popCountWindowBits();
    for (size_t c = 1; c < termScorers.size(); c++) {
      clearWindowBits(clauseBits);
      termScorers[c]->fillWindowBitsAndFreqs(
          clauseBits, denseClauseFreqs(c), windowBase, windowEnd);
      for (int32_t w = 0; w < kWindowWords; w++) {
        windowBits[(size_t) w] &= clauseBits[(size_t) w];
      }
    }

    domain.intersect(filter, windowBits, windowBase, windowEnd);
    if (windowFilter != nullptr) {
      windowFilter->intersect(windowBits, windowBase);
    }
    return true;
  }

  void finishDenseAdmissionSample(bool terminal) {
    if (denseScoredAdmission != DenseScoredAdmission::SAMPLING
        || (denseSampleWindows < kDenseAdmissionSampleWindows && !terminal)) {
      return;
    }
    bool leadAccepted = denseSampleLead
        >= (int64_t) kDenseAdmissionMinLeadPerWindow * denseSampleWindows;
    bool densityAccepted =
        denseSampleSurvivors * kDenseAdmissionDensityDenominator
        <= denseSampleLead
            * denseAdmissionDensityNumerator(denseScoredTopK);
    if (!densityAccepted) {
      skipCount(SkipStats::conjDenseScoredDensityRejects);
    }
    // Construction already bounds non-lead fill cost relative to the lead;
    // this sample therefore gates on useful lead volume and survivor density
    // instead of imposing an unrelated absolute survivor cap.
    bool admitted = leadAccepted && densityAccepted;
    denseScoredAdmission = admitted
        ? DenseScoredAdmission::ADMITTED
        : DenseScoredAdmission::SCORE_FIRST;
    skipCount(admitted ? SkipStats::conjDenseScoredAdmits
                       : SkipStats::conjDenseScoredLatchBacks);
  }

  int32_t scoreNextWindowDense(ScoreWindow& out, DocSet* filter,
                               int32_t min, int32_t max,
                               float minCompetitiveScore) {
    unused(minCompetitiveScore);
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }

    int32_t windowBase;
    int32_t windowEnd;
    int64_t leadPostings;
    bool windowReady = fillDenseScoredWindowBits(
        filter, min, max, windowBase, windowEnd, leadPostings);
    if (windowBase >= max) {
      out.max = max;
      finishDenseAdmissionSample(true);
      return windowBase;
    }
    out.min = windowBase;
    out.max = windowEnd;
    if (windowReady) {
      emitWindowBits(out, windowBase, windowEnd);
    }

    skipCount(SkipStats::conjDenseScoredWindows);
    if (denseScoredAdmission == DenseScoredAdmission::SAMPLING) {
      denseSampleWindows++;
      denseSampleLead += leadPostings;
      denseSampleSurvivors += out.size;
    }

    const uint8_t* denseNorms = denseScoredNorms;
    if (denseNorms == nullptr) {
      // survivors match every clause, so they all have the field
      denseScoredByDoc->byDocValues(out.docs.data(), out.size, denseNormBuf.data());
    }
    for (int32_t i = 0; i < out.size; i++) {
      int32_t doc = out.docs[(size_t) i];
      int32_t offset = doc - windowBase;
      int64_t norm = denseNorms != nullptr ? denseNorms[doc] : denseNormBuf[(size_t) i];
      float score = 0.0f;
      for (size_t c = 0; c < termScorers.size(); c++) {
        score += termScorers[c]->scoreFreqWithNorm(
            denseClauseFreqs(c)[(size_t) offset], norm);
      }
      out.scores[(size_t) i] = score;
    }
    bool terminal = windowEnd >= max;
    finishDenseAdmissionSample(terminal);
    return terminal ? PostingsReader::END : windowEnd;
  }

  int32_t countNextWindowDense(int64_t& count, DocSetBuilder* domainOut,
                               DocSet* filter, int32_t min, int32_t max) {
    int32_t windowBase;
    int32_t windowEnd;
    bool windowReady = fillDenseWindowBits(
        filter, min, max, windowBase, windowEnd);
    if (windowBase >= max) {
      return windowBase;
    }
    skipCount(SkipStats::conjDenseCountWindows);
    if (denseHasDisjGroup) {
      skipCount(SkipStats::conjDisjGroupCountWindows);
    }
    if (!windowReady) {
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    int32_t wordCard = (int32_t) popCountWindowBits();
    if (domainOut != nullptr && wordCard != 0) {
      domainOut->addWindowWords(
          windowBits.data(), windowBase, windowEnd, wordCard);
    }
    count += wordCard;

    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  template <bool TermFast, bool TermTailFast = false, typename Consumer>
  int32_t visitNextWindowSparse(DocSet* filter, int32_t min, int32_t max,
                                int32_t& windowEnd, Consumer consume) {
    windowEnd = max;
    if (windowFilter != nullptr && !windowFilter->probes()) {
      if (windowFilter->requiresBoundedWindow()) {
        windowEnd = min + std::min(kWindowSize, max - min);
      }
      if (!windowFilter->prepare(min, windowEnd)) {
        return windowEnd;
      }
    }
    // An array filter leads, so every target is in it.
    DocSet* accepting = asArray(filter) == nullptr ? filter : nullptr;
    const bool led = accepting != filter || !membershipProofs.empty();
    int32_t target = min;
    while (target < windowEnd) {
      if (led) target = nextPossible(filter, target);
      if (target >= windowEnd) return target;
      int32_t doc = scorerCountSeek<TermFast, TermTailFast>(
          0, target, windowEnd);
      if (doc >= windowEnd) {
        return doc;  // sound resume point (or END); covers doc == END
      }
      target = led ? nextPossible(filter, doc) : doc;
      if (target != doc) continue;

      bool matched = true;
      for (size_t c = 1; c < scorers.size(); c++) {
        int32_t scorerDoc = scorerCountSeek<TermFast, TermTailFast>(
            c, target, windowEnd);
        if (scorerDoc != target) {
          target = scorerDoc;
          matched = false;
          break;
        }
      }
      if (!matched) {
        continue;
      }

      if (acceptsDoc(accepting, target)) {
        bool keepGoing = consume(target);
        target++;
        if (!keepGoing) {
          windowEnd = target;
          return target;
        }
      } else {
        target++;
      }
    }
    return target;  // >= windowEnd: failing clause position or matched doc + 1
  }

  template <bool TermFast, bool TermTailFast = false>
  int32_t countNextWindowSparse(int64_t& count, DocSetBuilder* domainOut,
                                DocSet* filter, int32_t min, int32_t max) {
    skipCount(SkipStats::conjCountFallbacks);
    int32_t windowEnd;
    return visitNextWindowSparse<TermFast, TermTailFast>(
        filter, min, max, windowEnd, [&](int32_t doc) {
          count++;
          if (domainOut != nullptr) {
            domainOut->add(doc);
          }
          return true;
        });
  }

  int32_t countNextWindowCandidateBatch(
      int64_t& count, DocSetBuilder* domainOut, DocSet* filter,
      int32_t min, int32_t max) {
    int32_t size = 0;
    int32_t sampleInput = 0;
    int32_t doc;
    if (candidatePostingsLead != nullptr) {
      size_t gatherSize = candidateCountAdmission
              == CandidateCountAdmission::SAMPLING
          ? std::min<size_t>(
              candDocs.size(), (size_t) kCandidateCountSampleSize)
          : candDocs.size();
      PostingsCandidateBatch batch = copyPostingsCandidates(
          candidatePostingsLead->docsEnum, candDocs.first(gatherSize),
          nextCandidatePostingsLeadDoc, min, max);
      size = batch.size;
      sampleInput = size;
      doc = batch.nextDoc;
      nextCandidatePostingsLeadDoc = doc;
      DocSetProbe accepted(filter);
      size = retainAcceptedDocs(accepted, size);
    } else {
      // This route is admitted only for a direct materialized DocSet lead;
      // generic verification-bearing leads use bounded window production.
      assert(countLeadIsDocSet && windowFilter == nullptr);
      doc = scorers[0]->docId();
      if (doc < min) {
        doc = scorers[0]->advance(min);
      }
      DocSetProbe accepted(filter);
      while (doc < max && size < candidateBatchSize) {
        if (accepted.get(doc)) {
          candDocs[(size_t) size++] = doc;
        }
        doc = scorers[0]->next();
      }
      sampleInput = size;
    }

    int32_t sampleFirstTailSurvivors = size;
    for (size_t clause = 1; clause < scorers.size() && size > 0;
         clause++) {
      if (disableCandidateCountRetainForTests) {
        size_t words = ((size_t) size + 63) >> 6;
        std::fill(
            clauseBits.begin(),
            clauseBits.begin() + (ptrdiff_t) words, 0);
        termScorers[clause]->addMatchesToCandidates(
            candDocs.data(), size, clauseBits.first(words));
        int32_t write = 0;
        for (int32_t i = 0; i < size; i++) {
          if ((clauseBits[(size_t) (i >> 6)]
               & (1ULL << (i & 63))) != 0) {
            candDocs[(size_t) write++] = candDocs[(size_t) i];
          }
        }
        size = write;
      } else {
        size = termScorers[clause]->retainMatchesToCandidates(
            candDocs.data(), size);
      }
      if (clause == 1) {
        sampleFirstTailSurvivors = size;
      }
    }

    if (candidateCountAdmission == CandidateCountAdmission::SAMPLING
        && sampleInput > 0) {
      bool admitted = (int64_t) sampleFirstTailSurvivors
              * candidateCountFirstTailDensityInverseForTests
          <= sampleInput;
      candidateCountAdmission = admitted
          ? CandidateCountAdmission::ADMITTED
          : CandidateCountAdmission::DENSE;
      if (admitted) {
        skipCount(SkipStats::filteredCountCandidateAdmits);
      } else {
        candidatePostingsLead = nullptr;
        skipCount(SkipStats::filteredCountCandidateDenseLatchBacks);
      }
    }

    count += size;
    if (domainOut != nullptr) {
      for (int32_t i = 0; i < size; i++) {
        domainOut->add(candDocs[(size_t) i]);
      }
    }
    skipCount(SkipStats::filteredConjBatchCountWindows);
    return doc;
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : scorers) scorer->prepareMembership();
    for (auto* scorer : prohibitedScorers) scorer->prepareMembership();
    for (auto* term : candidateProhibitedTerms) term->prepareMembership();
    if (candidateLeadScoreScorer != nullptr) candidateLeadScoreScorer->prepareMembership();
    if (windowFilter != nullptr) windowFilter->prepareMembership();
    // Counting reads the postings and not these buffers: a term with docs left
    // in its buffer starts over, and seeks to where the count begins.
    for (auto& term : leadGroupTerms) {
      if (term.index < term.size) term.scorer->reset();
      term.index = term.size = 0;
    }
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    for (auto* scorer : scorers) scorer->reset();
    for (auto* scorer : prohibitedScorers) scorer->reset();
    for (auto* term : candidateProhibitedTerms) term->reset();
    if (candidateLeadScoreScorer != nullptr) candidateLeadScoreScorer->reset();
    if (windowFilter != nullptr) windowFilter->reset();
    for (auto* proof : membershipProofs) proof->reset();
    for (auto& clause : denseClauses) clause.reset();
    for (auto& clause : prohibitedDenseClauses) clause.reset();
    domain = {};
    for (size_t i = 0; i < candidateFilterProbes.size(); i++) {
      candidateFilterProbes[i].reset(candidateFilterDocSets[i]);
    }
    for (size_t i = 0; i < candidateProhibitedDocSetProbes.size(); i++) {
      candidateProhibitedDocSetProbes[i].reset(candidateProhibitedDocSets[i]);
    }
    for (auto& term : leadGroupTerms) term.index = term.size = 0;
    std::fill(prohibitedExhausted.begin(), prohibitedExhausted.end(), 0);
    nextCandidatePostingsLeadDoc = -1;
    candidateCountAdmission = initialCandidateCountAdmission;
    if (candidateCountAdmission == CandidateCountAdmission::SAMPLING) {
      // A failed sample clears this alias to select dense execution.
      candidatePostingsLead = termScorers[0];
    }
    denseScoredAdmission = DenseScoredAdmission::SCORE_FIRST;
    denseSampleWindows = 0;
    denseSampleLead = denseSampleSurvivors = 0;
    minCompetitiveScore = std::numeric_limits<float>::lowest();
  }

  ConjunctionBulkScorer(luxir::MemPool& pool, std::span<Query::Scorer*> scorers,
                        std::span<Query::Scorer*> prohibitedScorers,
                        std::span<TermQuery::Scorer*>
                            candidateProhibitedTerms,
                        std::span<DocSet*>
                            candidateProhibitedDocSets,
                        std::span<const uint8_t> scoringClauses,
                        int32_t maxDoc, int64_t leadCost,
                        int64_t nonLeadCost, bool scoredConstruction,
                        bool scored, bool countLeadIsDocSet,
                        TermQuery::Scorer* candidatePostingsLead,
                        TermQuery::Scorer* candidateLeadScoreScorer,
                        std::span<uint8_t> candidateFilters,
                        std::span<DocSet*> candidateFilterDocSets,
                        bool plannedNegatedCount,
                        bool recordRouteCommitment,
                        std::span<const ConjunctionClauseLayout>
                            plannedClauses,
                        std::span<const ConjunctionClauseLayout>
                            plannedProhibitedClauses,
                        ConjunctionRoute plannedRoute,
                        WindowFilter* membershipFilter,
                        std::span<Query::MembershipProof*> membershipProofs,
                        int32_t candidateProofCount)
      : scorers(scorers),
        prohibitedScorers(prohibitedScorers),
        candidateProhibitedTerms(candidateProhibitedTerms),
        candidateProhibitedDocSets(candidateProhibitedDocSets),
        scoringClauses(scoringClauses),
        termScorers(pool.make_arr<TermQuery::Scorer*>(scorers.size()), scorers.size()),
        termClauses(pool.make_arr<TermClause>(scorers.size()), scorers.size()),
        denseClauses(pool.make_arr<DenseClause>(scorers.size()), scorers.size()),
        prohibitedDenseClauses(
            pool.make_arr<DenseClause>(prohibitedScorers.size()),
            prohibitedScorers.size()),
        prohibitedExhausted(
            pool.make_arr<uint8_t>(prohibitedScorers.size()),
            prohibitedScorers.size()),
        windowMax(pool.make_arr<float>(scorers.size()), scorers.size()),
        suffixMax(pool.make_arr<double>(scorers.size() + 1), scorers.size() + 1),
        candDocs(pool.make_arr<int32_t>(
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
        candScores(pool.make_arr<float>(
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
        boundDrops(pool.make_arr<int32_t>(
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
            (size_t) (countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk)),
        outDocs(pool.make_arr<int32_t>((size_t) kWindowSize), (size_t) kWindowSize),
        outScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
        windowBits(pool.make_arr<uint64_t>((size_t) kWindowWords), (size_t) kWindowWords),
        clauseBits(pool.make_arr<uint64_t>((size_t) kWindowWords), (size_t) kWindowWords),
        groupMatchBits(
            pool.make_arr<uint64_t>(((size_t) kChunk + 63) >> 6),
            ((size_t) kChunk + 63) >> 6),
        groupScores(pool.make_arr<float>((size_t) kChunk), (size_t) kChunk),
        windowFilter(membershipFilter),
        membershipProofs(membershipProofs),
        leadCost(leadCost),
        maxDoc(maxDoc),
        candidateBatchSize(
            countLeadIsDocSet || candidatePostingsLead != nullptr
                ? filteredConjunctionBatchSizeForTests : kChunk),
        scored(scored),
        countLeadIsDocSet(countLeadIsDocSet),
        candidateProofCount(candidateProofCount),
        candidatePostingsLead(candidatePostingsLead),
        candidateLeadScoreScorer(candidateLeadScoreScorer),
        candidateFilters(candidateFilters),
        candidateFilterDocSets(candidateFilterDocSets) {
    assert(!scorers.empty());
    assert(scoringClauses.size() == scorers.size());
    assert(plannedClauses.size() == scorers.size());
    assert(plannedProhibitedClauses.size()
           == prohibitedScorers.size());
    assert(candidateBatchSize >= kChunk);
    if (!candidateFilterDocSets.empty()) {
      candidateFilterProbes =
          pool.make_span<DocSetProbe>(candidateFilterDocSets.size());
      for (size_t i = 0; i < candidateFilterDocSets.size(); i++) {
        candidateFilterProbes[i].reset(candidateFilterDocSets[i]);
      }
    }
    if (!candidateProhibitedDocSets.empty()) {
      candidateProhibitedDocSetProbes =
          pool.make_span<DocSetProbe>(candidateProhibitedDocSets.size());
      for (size_t i = 0; i < candidateProhibitedDocSets.size(); i++) {
        candidateProhibitedDocSetProbes[i].reset(
            candidateProhibitedDocSets[i]);
      }
    }
    std::fill(prohibitedExhausted.begin(), prohibitedExhausted.end(), 0);
    allTermScorers = true;
    termTailScorers = scorers.size() > 1;
    sparseEligibleTails = scorers.size() > 1;
    allTermClauses = true;
    allDenseClauses = true;
    bool hasDirectDenseClause = false;
    auto setClause = [&](DenseClause& clause, const auto& layout) {
      clause.setMembers(pool, layout.denseMembers);
      if (!scoredConstruction && !disableDirectDenseClausesForTests && layout.denseMembers.size() == 1) {
        clause.term = layout.directTerm;
        clause.docSet = layout.directDocSet;
      }
      return clause.term != nullptr || clause.docSet != nullptr;
    };
    size_t scoreAddends = 0;
    for (size_t i = 0; i < scorers.size(); i++) {
      std::span<Query::Scorer*> denseMembers =
          plannedClauses[i].denseMembers;
      hasDirectDenseClause |= setClause(denseClauses[i], plannedClauses[i]);
      allDenseClauses &= !denseMembers.empty();
      denseHasDisjGroup |= denseMembers.size() > 1;

      termScorers[i] = plannedClauses[i].directTerm;
      allTermScorers &= termScorers[i] != nullptr;
      if (i > 0) {
        termTailScorers &= termScorers[i] != nullptr;
        sparseEligibleTails &= termScorers[i] != nullptr
            || denseClauses[i].docSet != nullptr;
      }
      if (termScorers[i] != nullptr) {
        termClauses[i].members = scorers.subspan(i, 1);
        scoreAddends += (size_t) (scoringClauses[i] != 0);
        continue;
      }
      std::span<Query::Scorer*> members =
          plannedClauses[i].termMembers;
      termClauses[i].members = members;
      allTermClauses &= !members.empty();
      hasDisjGroup |= !members.empty();
      if (scoringClauses[i] != 0) {
        scoreAddends += members.empty() ? 1 : members.size();
      }
    }
    if (hasDirectDenseClause && recordRouteCommitment) {
      skipCount(SkipStats::conjDirectDenseEngagements);
    }
    bool allDenseProhibited = true;
    for (size_t i = 0; i < prohibitedScorers.size(); i++) {
      std::span<Query::Scorer*> denseMembers =
          plannedProhibitedClauses[i].denseMembers;
      switch (plannedProhibitedClauses[i].windowFillKind) {
        case Query::ClauseShape::DIRECT:
          prohibitedScorers[i]->recordWindowFilterCommit(true);
          break;
        case Query::ClauseShape::FLAT_DISJUNCTION:
          prohibitedScorers[i]->recordWindowFilterCommit(false);
          if (!denseMembers.empty()) {
            for (Query::Scorer* member : denseMembers) {
              member->recordWindowFilterCommit(true);
            }
          }
          break;
        case Query::ClauseShape::FLAT_CONJUNCTION:
          assert(false);
          break;
        case Query::ClauseShape::NONE:
          prohibitedScorers[i]->recordWindowFilterCommit(false);
          break;
        case Query::ClauseShape::UNKNOWN:
          assert(false);
          break;
      }
      setClause(prohibitedDenseClauses[i], plannedProhibitedClauses[i]);
      allDenseProhibited &= !denseMembers.empty();
    }
    // Bounds cover the same number of float additions as final scoring,
    // including every member contribution inside decomposed unions.
    scoreBoundFactor = 1.0 + (double) scoreAddends * 0x1p-24;
    exactScoreBound = scoreAddends <= 2;
    if (scored && allTermClauses && termClauses[0].members.size() > 1) {
      size_t memberCount = termClauses[0].members.size();
      leadGroupTerms = pool.make_span<BufferedTerm>(memberCount);
      auto docs = pool.make_span<int32_t>(memberCount * (size_t) kChunk);
      auto scores = pool.make_span<float>(memberCount * (size_t) kChunk);
      for (size_t member = 0; member < memberCount; member++) {
        leadGroupTerms[member].scorer = termClauseMember(0, member);
        leadGroupTerms[member].docs = docs.subspan(member * (size_t) kChunk,
                                                   (size_t) kChunk);
        leadGroupTerms[member].scores = scores.subspan(member * (size_t) kChunk,
                                                       (size_t) kChunk);
      }
    }
    assert(plannedNegatedCount
           == (!prohibitedScorers.empty()
               || !candidateProhibitedTerms.empty()
               || !candidateProhibitedDocSets.empty()));
    negatedCountPath = plannedNegatedCount;
    int32_t denseThresholdInverse =
        !scoredConstruction && sparseEligibleTails
        ? termTailDenseThresholdInverseForTests
        : denseThresholdInverseForTests;
    denseCountPath = allDenseClauses && allDenseProhibited
        && maxDoc >= kWindowSize
        && leadCost >= std::max<int64_t>(
            1, (int64_t) maxDoc / denseThresholdInverse);
    if (!scoredConstruction) {
      denseCountPath = plannedRoute == ConjunctionRoute::COUNT_DENSE
          || plannedRoute == ConjunctionRoute::COUNT_POSTINGS_SAMPLE;
    }
    if (candidatePostingsLead != nullptr && !scoredConstruction) {
      assert(denseCountPath);
      candidateCountAdmission = CandidateCountAdmission::SAMPLING;
      initialCandidateCountAdmission = candidateCountAdmission;
    }
    denseScoredEligible = scoredConstruction && denseCountPath
        && !negatedCountPath && allTermScorers
        && candidatePostingsLead == nullptr
        && !disableDenseScoredForTests;
    if (denseScoredEligible) {
      TermQuery::Scorer* first = termScorers[0];
      denseScoredNorms = first->flatNormsBase;
      denseScoredByDoc = first->byDocNorms;
      for (TermQuery::Scorer* scorer : termScorers) {
        bool sameNorms = denseScoredNorms != nullptr
            ? scorer->flatNormsBase == denseScoredNorms
            : denseScoredByDoc != nullptr && scorer->byDocNorms != nullptr
                && scorer->byDocNorms->sharesNorms(*denseScoredByDoc);
        denseScoredEligible &= scorer->simScorer != nullptr && sameNorms;
      }
      if (denseScoredEligible) {
        denseScoredCostRejected =
            nonLeadCost
                > leadCost * kDenseAdmissionMaxNonLeadCostRatio;
        denseScoredEligible &= !denseScoredCostRejected;
      }
      if (denseScoredEligible) {
        denseFreqs = pool.make_span<int32_t>(
            scorers.size() * (size_t) kWindowSize);
        if (denseScoredNorms == nullptr) {
          denseNormBuf = pool.make_span<uint8_t>((size_t) kWindowSize);
        }
      }
    }
  }

  void pauseAt(int32_t doc) override { pauseAfter = std::max(doc, 1) - 1; }

  void setTopKDepth(int32_t topK, bool allowPruning) override {
    if (!scored) matchesPerWindow = std::clamp(topK, 1, kWindowSize);
    competitivePruning = allowPruning;
    if (!allowPruning && !disableExactScoredBoundsBypassForTests) {
      skipCount(SkipStats::conjExactScoredBoundsBypasses);
    }
    // Unpruned collection has no score skips, so model it at the maximum
    // depth used by the density policy. The requested depth only sizes the
    // heap when pruning is disabled.
    int32_t effectiveTopK = allowPruning
        ? topK : kDenseAdmissionMaxDensityTopK;
    if (effectiveTopK < kDenseScoredMinTopK
        || denseScoredAdmission != DenseScoredAdmission::SCORE_FIRST) {
      return;
    }
    if (denseScoredCostRejected) {
      skipCount(SkipStats::conjDenseScoredCostRejects);
    }
    if (!denseScoredEligible) {
      return;
    }
    denseScoredTopK = effectiveTopK;
    denseScoredAdmission = DenseScoredAdmission::SAMPLING;
  }

  bool willCountDense() const override {
    return denseCountPath && candidatePostingsLead == nullptr;
  }

  bool willSampleCandidateCount() const {
    return candidateCountAdmission == CandidateCountAdmission::SAMPLING;
  }

  bool supportsMatchWindows() const override {
    return candidateProhibitedTerms.empty() && candidateProhibitedDocSets.empty();
  }

  bool attachWindowFilter(WindowFilter* filter) override {
    if (!allTermClauses || windowFilter != nullptr) {
      return false;
    }
    windowFilter = filter;
    // Candidate COUNT does not prepare WindowFilter windows. Preserve the
    // BulkScorer filter contract by selecting its exact dense sibling before
    // iteration; sparse execution already checks WindowFilter per match.
    if (candidateCountAdmission == CandidateCountAdmission::SAMPLING) {
      candidateCountAdmission = CandidateCountAdmission::DENSE;
      initialCandidateCountAdmission = candidateCountAdmission;
      candidatePostingsLead = nullptr;
    }
    // The dense scored path fills every clause before applying the filter,
    // so a selective filter discards most of that work. Require the filter
    // to match at least maxDoc/kDenseScoredMinFilterDensityInverse docs;
    // sparser filters remain on score-first execution.
    if (filter->cost()
        < (int64_t) maxDoc
            / kDenseScoredMinFilterDensityInverse) {
      if (denseScoredEligible) {
        skipCount(SkipStats::conjDenseScoredFilterRejects);
      }
      denseScoredEligible = false;
    }
    return true;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    if (!scored) {
      // Membership adds nothing to a score. Its match windows subtract the
      // exclusions and leave every clause where a count can go on.
      int32_t next = matchNextWindow(out, filter, min, max);
      std::fill_n(outScores.begin(), out.size, 0.0f);
      return next;
    }
    if (denseScoredAdmission != DenseScoredAdmission::SCORE_FIRST) {
      return scoreNextWindowDense(
          out, filter, min, max, minCompetitiveScore);
    }
    if (domainLeads(filter)) {
      // Exact block windows reach to the end of the request otherwise.
      max = std::min(max, maxDoc);
      min = std::min(domain.next(filter, min), max);
      if (min < max) {
        max = domain.end(filter, min, min + std::min(max - min, kWindowSize));
      }
    }
    if (allTermClauses && hasDisjGroup) {
      return scoreNextWindowTermClauses(
          out, filter, min, max, minCompetitiveScore);
    }
    if ((countLeadIsDocSet || candidatePostingsLead != nullptr)
        && termTailScorers) {
      skipCount(SkipStats::filteredConjBatchScoreWindows);
    }
    if (candidateLeadScoreScorer != nullptr) {
      if (!termTailScorers) {
        skipCount(SkipStats::filteredConjBatchScoreWindows);
      }
      return scoreNextWindowImpl<true, false, true, true>(
          out, filter, min, max, minCompetitiveScore);
    }
    if (candidatePostingsLead != nullptr) {
      return scoreNextWindowImpl<true, false, true>(
          out, filter, min, max, minCompetitiveScore);
    }
    return allTermScorers
        ? scoreNextWindowImpl<true>(out, filter, min, max, minCompetitiveScore)
        : termTailScorers
            ? scoreNextWindowImpl<false, true>(
                out, filter, min, max, minCompetitiveScore)
            : scoreNextWindowImpl<false>(
                out, filter, min, max, minCompetitiveScore);
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    assert(candidateProhibitedTerms.empty() && candidateProhibitedDocSets.empty());
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }
    if (denseCountPath) {
      int32_t windowBase;
      int32_t windowEnd;
      bool windowReady = fillDenseWindowBits(
          filter, min, max, windowBase, windowEnd);
      if (windowBase >= max) {
        out.max = max;
        return windowBase;
      }
      skipCount(SkipStats::conjDenseMatchWindows);
      out.min = windowBase;
      out.max = windowEnd;
      if (windowReady) {
        emitWindowBits(out, windowBase, windowEnd);
      }
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    skipCount(SkipStats::conjMatchFallbacks);
    // A filter that fills windows cannot prepare the rest of one again.
    int32_t limit = windowFilter != nullptr && windowFilter->requiresBoundedWindow()
        ? kWindowSize : matchesPerWindow;
    int32_t windowEnd;
    auto emit = [&](int32_t doc) {
      assert(out.size < kWindowSize);
      out.docs[(size_t) out.size] = doc;
      out.size++;
      return out.size < limit;
    };
    int32_t next = allTermScorers
        ? visitNextWindowSparse<true>(filter, min, max, windowEnd, emit)
        : termTailScorers
            ? visitNextWindowSparse<false, true>(
                filter, min, max, windowEnd, emit)
            : visitNextWindowSparse<false>(
                filter, min, max, windowEnd, emit);
    out.max = windowEnd;
    return next;
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }
    assert(candidateProhibitedTerms.empty() && candidateProhibitedDocSets.empty());
    if (domainOut != nullptr) {
      skipCount(SkipStats::bulkDomainWindowsFed);
    }
    // Batches read the lead clause.  A domain of fewer docs leads instead, in
    // the routes below.
    bool batches = !disableFilteredConjunctionBatchForTests && termTailScorers && !domainLeads(filter);
    if (batches && candidatePostingsLead != nullptr) {
      return countNextWindowCandidateBatch(
          count, domainOut, filter, min, max);
    }
    if (denseCountPath) {
      return countNextWindowDense(count, domainOut, filter, min, max);
    }
    if (batches && countLeadIsDocSet) {
      return countNextWindowCandidateBatch(
          count, domainOut, filter, min, max);
    }
    return allTermScorers
        ? countNextWindowSparse<true>(count, domainOut, filter, min, max)
        : termTailScorers
            ? countNextWindowSparse<false, true>(
                count, domainOut, filter, min, max)
            : countNextWindowSparse<false>(
                count, domainOut, filter, min, max);
  }

  int64_t skippedWindows() const {
    return skippedWindowCount;
  }

  bool denseScoredLatchedBackForTests() const {
    return denseScoredEligible && denseSampleWindows > 0
        && denseScoredAdmission == DenseScoredAdmission::SCORE_FIRST;
  }

  int32_t denseScoredSampleWindowsForTests() const {
    return denseSampleWindows;
  }

  bool denseScoredCostRejectedForTests() const {
    return denseScoredCostRejected;
  }

  std::span<TermQuery::Scorer*> termScorersForTests() {
    return termScorers;
  }
}; // ConjunctionBulkScorer


// Shared by both score policies, so a flag set through DisjunctionScorer also
// reaches the dis_max instantiation.
struct BooleanQuery::DisjunctionTestFlags {
  static inline bool disableDisjTwoPhaseForTests = false;
  static inline bool disableTwoWayForTests = false;
  // Keep dis_max (tie > 0) disjuncts as opaque clauses instead of flattening
  // their SUM-disjunction clauses into one grouped MaxScore.
  static inline bool disableDisMaxFlatteningForTests = false;
};

// At tie 0 the best disjunct is the score: a disjunct below theta either
// cannot win or is irrelevant to the winning score. Every disjunct gets theta
// unchanged. At positive tie every matched disjunct contributes, so forwarding
// would need the others' maxima; deriving those floors showed no gain. The
// MaxScore dis_max prunes positive tie by flattening SUM disjuncts instead
// (MaxScoreDisjunctionScorerT::flatten).
// Floor setters retain the positioned doc; only subsequent navigation moves it.
inline void forwardDisMaxFloor(std::span<Query::Scorer* const> clauses, float theta) {
  for (auto* clause : clauses) clause->setMinCompetitiveScore(theta);
}

template<bool DISMAX>
class BooleanQuery::DisjunctionScorerT final : public Query::Scorer,
                                               public DisjunctionTestFlags {
  struct ApproxSlot {
    Scorer* scorer = nullptr;
    bool twoPhase = false;
    int32_t doc = -1;

    int32_t next() {
      doc = twoPhase ? scorer->approximationNext() : scorer->next();
      return doc;
    }

    int32_t advance(int32_t target) {
      doc = twoPhase ? scorer->approximationAdvance(target) : scorer->advance(target);
      return doc;
    }

    int32_t docId() const {
      return doc;
    }

    float matchCost() const {
      return twoPhase ? scorer->matchCost() : 0.0f;
    }
  };

  std::span<Scorer*> clauses;  // stable decomposition order
  std::span<ApproxSlot> members;  // stable score order and protocol latches
  std::span<ApproxSlot*> heap;
  std::span<ApproxSlot*> verificationOrder;

  constexpr static auto idComparator = [](ApproxSlot& a, ApproxSlot& b) {
    return b.docId() < a.docId();
  };

  luxir::IndirectPQ<ApproxSlot, decltype(idComparator)> pq;

  int32_t docid = -1;
  // Scorers expose no approximation cost for a weighted estimate.
  float verificationCost = 0.0f;
  bool anyTwoPhase = false;
  bool twoWay;
  bool forwardDisMaxFloors;
  [[no_unique_address]] std::conditional_t<DISMAX, float, SumScorePolicy> tie;

  static std::span<ApproxSlot> makeMembers(
      luxir::MemPool& pool, std::span<Scorer*> scorers,
      std::span<const uint8_t> twoPhaseScorers,
      bool enableTwoPhase) {
    assert(scorers.size() == twoPhaseScorers.size());
    auto members = pool.make_span<ApproxSlot>(scorers.size());
    for (size_t i = 0; i < scorers.size(); i++) {
      bool twoPhase = enableTwoPhase && twoPhaseScorers[i] != 0;
      int32_t doc = twoPhase ? scorers[i]->approximationDocId()
                             : scorers[i]->docId();
      members[i] = {scorers[i], twoPhase, doc};
    }
    return members;
  }

  static std::span<ApproxSlot*> makePointers(luxir::MemPool& pool,
                                              std::span<ApproxSlot> members) {
    auto pointers = pool.make_span<ApproxSlot*>(members.size());
    for (size_t i = 0; i < members.size(); i++) pointers[i] = &members[i];
    return pointers;
  }

  float disMaxMaxScoreAt(int32_t upTo, bool refined) {
    DisMaxBounds bounds;
    for (auto& member : members) {
      int32_t doc = member.docId();
      if (doc != luxir::PostingsReader::END && doc <= upTo) {
        bounds.add(refined ? member.scorer->refineMaxScore(upTo)
                           : member.scorer->getMaxScore(upTo));
      }
    }
    return bounds.upper(tie, 1.0 + (double) (members.size() + 4) * 0x1p-24);
  }

  int32_t nextMatched(int32_t doc) {
    while (doc != luxir::PostingsReader::END && !matches()) {
      doc = approximationNext();
    }
    return doc;
  }

public:
  std::span<Query::Scorer*> clauseScorersForTests() const { return clauses; }

  int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
    int32_t doc = PostingsReader::END;
    for (auto& member : members) {
      member.doc = member.scorer->advanceApproximationWindow(min, max);
      doc = std::min(doc, member.doc);
    }
    return docid = doc;
  }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    int32_t doc = PostingsReader::END;
    for (auto& member : members) {
      member.doc = member.scorer->advanceWindow(min, max);
      doc = std::min(doc, member.doc);
    }
    assert(doc >= docid);
    return docid = doc;
  }

  void fillWindowBits(std::span<uint64_t> words, int32_t min,
                      int32_t max) override {
    docid = PostingsReader::END;
    for (auto& member : members) {
      member.scorer->fillWindowBits(words, min, max);
      member.doc = member.scorer->docId();
      docid = std::min(docid, std::max(max, member.doc));
    }
  }

  [[gnu::cold]] void prepareMembership() override {
    for (auto& member : members) member.scorer->prepareMembership();
  }

  [[gnu::cold]] void reset() override {
    for (size_t i = 0; i < members.size(); i++) {
      members[i].scorer->reset();
      members[i].doc = -1;
      heap[i] = &members[i];
    }
    pq.reset(members.size());
    docid = -1;
  }

  DisjunctionScorerT(luxir::MemPool& pool, std::span<Scorer*> scorers,
                    std::span<const uint8_t> twoPhaseScorers,
                    bool enableTwoPhase, float tie = 0.0f, bool forwardFloors = true)
          : clauses(scorers),
            members(makeMembers(
                pool, scorers, twoPhaseScorers, enableTwoPhase)),
            heap(makePointers(pool, members)),
            verificationOrder(makePointers(pool, members)), pq(heap),
            twoWay(scorers.size() == 2 && !disableTwoWayForTests),
            forwardDisMaxFloors(DISMAX && tie == 0.0f && forwardFloors) {
    if constexpr (DISMAX) this->tie = tie;
    for (auto& member : members) {
      if (member.twoPhase) {
        anyTwoPhase = true;
        verificationCost = std::max(verificationCost, member.matchCost());
      }
    }
    std::stable_sort(verificationOrder.begin(), verificationOrder.end(),
                     [](const ApproxSlot* a, const ApproxSlot* b) {
                       return a->matchCost() < b->matchCost();
                     });
  }

  int32_t next() override {
    return nextMatched(approximationNext());
  }

  int32_t advance(int32_t target) override {
    return nextMatched(approximationAdvance(target));
  }

  int32_t approximationNext() override {
    // Contract: callers must not re-poll after END (see Query::Scorer).
    assert(docid != luxir::PostingsReader::END);
    if (twoWay) {
      if (members[0].docId() == docid) {
        members[0].next();
      }
      if (members[1].docId() == docid) {
        members[1].next();
      }
      docid = std::min(members[0].docId(), members[1].docId());
      return docid;
    }
    assert(pq.size() > 0);
    int currid = docid;
    assert(pq.top().docId() == docid);

    docid = pq.top().next();
    for (;;) {
      if (docid == luxir::PostingsReader::END) {
        pq.removeTop();
        if (pq.size() == 0) {
          break;
        }
      } else {
        bool changed = pq.updateTop();
        if (!changed) {
          // we didn't change the top scorer, so we are done.
          break;
        }
      }

      // OK, heap was changed, so lets look at the lowest id now.
      docid = pq.top().docId();
      if (docid <= currid) {  // really, it should never be less, just equal if multiple scorers matched the same doc
        docid = pq.top().next();
      }
    }

    return docid;
  }

  // Advance every member below target through its latched protocol. On the
  // heap path each member is touched at most once: it surfaces at the top
  // while behind, advances to >= target, and sifts down.
  int32_t approximationAdvance(int32_t target) override {
    assert(docid < target);
    if (twoWay) {
      if (members[0].docId() < target) {
        members[0].advance(target);
      }
      if (members[1].docId() < target) {
        members[1].advance(target);
      }
      docid = std::min(members[0].docId(), members[1].docId());
      return docid;
    }
    while (pq.size() > 0 && pq.top().docId() < target) {
      if (pq.top().advance(target) == luxir::PostingsReader::END) {
        pq.removeTop();
      } else {
        pq.updateTop();
      }
    }
    docid = pq.size() > 0 ? pq.top().docId() : luxir::PostingsReader::END;
    return docid;
  }

  /// doc we are positioned on
  int32_t docId() override {
    return docid;
  }

  int32_t approximationDocId() override {
    return docid;
  }

  bool matches() override {
    for (ApproxSlot* member : verificationOrder) {
      if (member->docId() != docid) continue;
      if (!member->twoPhase || member->scorer->matches()) return true;
    }
    return false;
  }

  float matchCost() override {
    return verificationCost;
  }

  std::span<Scorer*> flatDisjunctionScorers() override {
    if constexpr (DISMAX) return {};
    return clauses;
  }

  float score() override {
    assert(docid != luxir::PostingsReader::END);
    assert(twoWay || (pq.size() > 0 && docid == pq.top().docId()));
    if constexpr (DISMAX) {
      float sum = 0.0f;
      float best = -std::numeric_limits<float>::infinity();
      for (auto& member : members) {
        if (member.docId() == docid
            && (!member.twoPhase || member.scorer->matches())) {
          float score = member.scorer->score();
          sum += score;
          best = std::max(best, score);
        }
      }
      return disMaxScore(best, sum, tie);
    } else {
      float score = 0.0f;
      for (auto& member : members) {
        if (member.docId() == docid
            && (!member.twoPhase || member.scorer->matches())) {
          score += member.scorer->score();
        }
      }
      return score;
    }
  }

  void setMinCompetitiveScore(float minScore) override {
    if constexpr (DISMAX) {
      if (forwardDisMaxFloors) forwardDisMaxFloor(clauses, minScore);
    }
  }

  bool usesTwoWayMergeForTests() const {
    return twoWay;
  }

  int32_t advanceShallow(int32_t target) override {
    int32_t upTo = luxir::PostingsReader::END;
    for (auto& member : members) {
      if (member.docId() != luxir::PostingsReader::END) {
        upTo = std::min(upTo, member.scorer->advanceShallow(target));
      }
    }
    return upTo;
  }

  float maxScoreAt(int32_t upTo, bool refined) {
    if constexpr (DISMAX) {
      return disMaxMaxScoreAt(upTo, refined);
    } else {
      SumScoreBound sum;
      for (auto& member : members) {
        int32_t doc = member.docId();
        if (doc != PostingsReader::END && doc <= upTo) {
          sum.add(optionalUpperBound(refined ? member.scorer->refineMaxScore(upTo)
                                             : member.scorer->getMaxScore(upTo)));
        }
      }
      return sum.bound(true);
    }
  }

  float getMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, false);
  }

  float refineMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, true);
  }

  ScoreBounds scoreBoundsAt(int32_t upTo, bool refined) {
    if constexpr (DISMAX) {
      DisMaxBounds bounds;
      for (auto& member : members) {
        int32_t doc = member.docId();
        if (doc != luxir::PostingsReader::END && doc <= upTo) {
          bounds.add(refined ? member.scorer->refineScoreBounds(upTo)
                             : member.scorer->getScoreBounds(upTo));
        }
      }
      return bounds.bounds(tie, 1.0 + (double) (members.size() + 4) * 0x1p-24);
    } else {
      SumScoreBounds sum;
      for (auto& member : members) {
        int32_t doc = member.docId();
        if (doc == luxir::PostingsReader::END || doc > upTo) {
          continue;
        }
        ScoreBounds bounds = refined ? member.scorer->refineScoreBounds(upTo)
                                     : member.scorer->getScoreBounds(upTo);
        sum.add(optionalScoreBounds(bounds));
      }
      return sum.bounds();
    }
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return scoreBoundsAt(upTo, false);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return scoreBoundsAt(upTo, true);
  }
}; // DisjunctionScorer


template<bool DISMAX>
class BooleanQuery::MaxScoreDisjunctionScorerT final : public Query::Scorer {
  std::span<Scorer*> scorers;  // stable global-max order, used for deterministic scoring
  std::span<float> clauseMax;
  std::span<float> windowMax;
  std::span<int32_t> windowOrder;
  std::span<bool> isEssential;
  std::span<Scorer*> essentialPointers;
  // Probe order + cumulative bounds for the demoted (non-essential) clauses:
  // neOrder[0..splitIndex) ascending by bound, nePrefix[s] = sum of bounds
  // over neOrder[0..s]. DISMAX combines this sum with the last (largest)
  // bound in the prefix (see scoreCurrentDoc).
  std::span<int32_t> neOrder;
  std::span<double> nePrefix;
  // Scores of the current doc's matched clauses, to add them in `scorers`
  // order once a pruned visit has probed them out of that order.
  std::span<int32_t> matchedClauses;
  std::span<float> matchedScores;
  // Grouped dis_max (tie > 0, empty otherwise). A disjunct that is itself a
  // SUM MaxScore disjunction contributes its clauses here instead of one
  // opaque clause, so a demoted term of one field no longer has to be visited
  // because its field's disjunct is essential. groupClauses lists every clause
  // in canonical order: groups in the order this scorer would have sorted the
  // disjuncts, and inside a group the disjunct's own clause order.
  // canonicalIndex maps a clause of `scorers` to its position there and
  // canonicalGroup a position to its group. Summing each group from its last
  // clause down, and the groups from the last down, reproduces the score
  // bits of the unflattened dis_max over the disjuncts' canonical sums.
  std::span<int32_t> canonicalIndex;
  std::span<int32_t> canonicalGroup;
  std::span<int32_t> groupStart;
  std::span<Scorer*> groupClauses;
  std::span<double> groupAcc;
  // nePrefixGroup[s * groups + g]: group g's share of nePrefix[s].
  std::span<double> nePrefixGroup;

  // TODO: OPT: heapifying with virtual methods prob isn't a good idea... pull out and save the docid.
  constexpr static auto idComparator = [](Query::Scorer& a, Query::Scorer& b) { return b.docId() < a.docId(); };

  luxir::IndirectPQ<Scorer, decltype(idComparator)> pq;

  int32_t maxDoc;
  int32_t windowSize;
  bool globalMode;
  bool forwardDisMaxFloors;
  std::span<ClauseFloorTarget> clauseFloors;
  int32_t windowStart = -1;
  int32_t windowEnd = 0;
  size_t splitIndex = 0;
  float minCompetitiveScore = std::numeric_limits<float>::lowest();
  int32_t docid = -1;
  float currentScore = 0.0f;
  int64_t visitedCandidates = 0;
  // Inflates double split/probe bounds to cover float score accumulation.
  // Without headroom, rounding could make a demoted-only doc competitive.
  // DISMAX also allows for its final combination, and its exported bounds use
  // the same headroom plus outward float rounding.
  double scoreBoundFactor = 1.0;
  int64_t nonEssentialLookups = 0;
  [[no_unique_address]] std::conditional_t<DISMAX, float, SumScorePolicy> tie;

  static bool lessMaxScore(float a, float b) {
    bool finiteA = std::isfinite(a);
    bool finiteB = std::isfinite(b);
    if (finiteA != finiteB) return finiteA;
    return a < b;
  }

  static int32_t normalizeWindowSize(int32_t requestedWindowSize) {
    return requestedWindowSize > 0 ? requestedWindowSize : DocsEnumMeta::L1_DOCS;
  }

  void sortByClauseMax() {
    for (size_t i = 1; i < scorers.size(); i++) {
      Scorer* scorer = scorers[i];
      float maxScore = clauseMax[i];
      int32_t canonical = canonicalIndex.empty() ? 0 : canonicalIndex[i];
      size_t j = i;
      while (j > 0 && lessMaxScore(maxScore, clauseMax[j - 1])) {
        scorers[j] = scorers[j - 1];
        clauseMax[j] = clauseMax[j - 1];
        if (!canonicalIndex.empty()) canonicalIndex[j] = canonicalIndex[j - 1];
        j--;
      }
      scorers[j] = scorer;
      clauseMax[j] = maxScore;
      if (!canonicalIndex.empty()) canonicalIndex[j] = canonical;
    }
  }

  bool lessWindowOrder(int32_t a, int32_t b) const {
    return lessMaxScore(windowMax[(size_t) a], windowMax[(size_t) b]);
  }

  void sortWindowOrder() {
    for (size_t i = 1; i < windowOrder.size(); i++) {
      int32_t idx = windowOrder[i];
      size_t j = i;
      while (j > 0 && lessWindowOrder(idx, windowOrder[j - 1])) {
        windowOrder[j] = windowOrder[j - 1];
        j--;
      }
      windowOrder[j] = idx;
    }
  }

  void clearEssentialFlags() {
    for (size_t i = 0; i < isEssential.size(); i++) {
      isEssential[i] = false;
    }
  }

  void rebuildGlobalHeap() {
    clearEssentialFlags();
    size_t essentialCount = scorers.size() - splitIndex;
    for (size_t i = 0; i < essentialCount; i++) {
      isEssential[splitIndex + i] = true;
      essentialPointers[i] = scorers[splitIndex + i];
    }
    double acc = 0.0;
    for (size_t s = 0; s < splitIndex; s++) {
      neOrder[s] = (int32_t) s;  // global order is already ascending clauseMax
      acc += (double) clauseMax[s];
      nePrefix[s] = acc;
    }
    fillGroupPrefix(clauseMax);
    pq.reset(essentialCount);
  }

  void resetGroupAcc() {
    for (double& acc : groupAcc) acc = 0.0;
  }

  void fillGroupPrefix(std::span<const float> bounds) {
    if (canonicalIndex.empty()) return;
    size_t groups = groupAcc.size();
    resetGroupAcc();
    for (size_t s = 0; s < splitIndex; s++) {
      size_t idx = (size_t) neOrder[s];
      groupAcc[(size_t) canonicalGroup[(size_t) canonicalIndex[idx]]] += (double) bounds[idx];
      std::copy(groupAcc.begin(), groupAcc.end(), nePrefixGroup.begin() + (std::ptrdiff_t) (s * groups));
    }
  }

  // The dis_max best of a demoted prefix once clause `clause` (bound `upper`)
  // joins it. Ungrouped, the prefix is ascending, so its last bound is the
  // largest. Grouped, a group's bound is the sum of its clauses' bounds.
  double prefixBest(size_t clause, float upper, double best) {
    if (canonicalIndex.empty()) return (double) upper;
    double& acc = groupAcc[(size_t) canonicalGroup[(size_t) canonicalIndex[clause]]];
    acc += (double) upper;
    return std::max(best, acc);
  }

  // Whether every match of clause i scores exactly `bound`.
  bool isConstant(size_t i, float bound) const {
    auto constant = scorers[i]->constantContribution();
    return constant.has_value() && *constant == bound;
  }

  void updateGlobalSplit() {
    // Accumulate clamped bounds in double. In ascending order, the last bound
    // is the prefix maximum, so both SUM and DISMAX prefix bounds are monotone.
    // Only demote a prefix whose rounded bound is strictly below the threshold.
    double sum = 0.0;
    FloatSumBound bound;
    double best = 0.0;
    resetGroupAcc();
    size_t newSplit = 0;
    for (; newSplit < scorers.size(); newSplit++) {
      if (!std::isfinite(clauseMax[newSplit])) break;
      double nextSum = sum + (double) clauseMax[newSplit];
      if constexpr (DISMAX) {
        best = prefixBest(newSplit, clauseMax[newSplit], best);
        if (!(disMaxUpperBound(best, nextSum, tie, scoreBoundFactor)
              < minCompetitiveScore)) break;
      } else {
        // Exact for constant scores, so top hits that tie at the largest
        // possible score demote every clause and end the scorer.
        FloatSumBound next = bound;
        next.add(clauseMax[newSplit], isConstant(newSplit, clauseMax[newSplit]));
        if (!(next.upper(scoreBoundFactor) < (double) minCompetitiveScore)) break;
        bound = next;
      }
      sum = nextSum;
    }
    if (newSplit > splitIndex) {
      splitIndex = newSplit;
      rebuildGlobalHeap();
    }
  }

  // Largest non-essential prefix whose combined window bound stays under the
  // threshold, accumulated in double (conservative, as in updateGlobalSplit).
  size_t computeWindowSplit() {
    double sum = 0.0;
    FloatSumBound bound;
    double best = 0.0;
    resetGroupAcc();
    size_t s = 0;
    for (; s < scorers.size(); s++) {
      float maxScore = windowMax[(size_t) windowOrder[s]];
      if (!std::isfinite(maxScore)) break;
      double nextSum = sum + (double) maxScore;
      if constexpr (DISMAX) {
        best = prefixBest((size_t) windowOrder[s], maxScore, best);
        if (!(disMaxUpperBound(best, nextSum, tie, scoreBoundFactor)
              < minCompetitiveScore)) break;
      } else {
        FloatSumBound next = bound;
        next.add(maxScore, isConstant((size_t) windowOrder[s], maxScore));
        if (!(next.upper(scoreBoundFactor) < (double) minCompetitiveScore)) break;
        bound = next;
      }
      sum = nextSum;
    }
    return s;
  }

  // Rebuild the essential heap from the window-essential clauses (windowOrder
  // suffix from splitIndex) at their CURRENT positions.
  void rebuildWindowEssentialHeap() {
    clearEssentialFlags();
    size_t essentialCount = 0;
    for (size_t i = splitIndex; i < scorers.size(); i++) {
      int32_t idx = windowOrder[i];
      isEssential[(size_t) idx] = true;
      essentialPointers[essentialCount++] = scorers[(size_t) idx];
    }
    double acc = 0.0;
    for (size_t s = 0; s < splitIndex; s++) {
      neOrder[s] = windowOrder[s];
      acc += (double) windowMax[(size_t) windowOrder[s]];
      nePrefix[s] = acc;
    }
    fillGroupPrefix(windowMax);
    pq.reset(essentialCount);
  }

  void setupWindow(int32_t start) {
    windowStart = start;
    int32_t remaining = maxDoc - windowStart;
    windowEnd = remaining > windowSize ? windowStart + windowSize : maxDoc;

    // Setup never moves clause iterators: lagging clauses are advanced by
    // whoever needs them (the essential heap drive, or a per-candidate
    // probe), so demoted clauses that are never probed never advance.
    for (size_t i = 0; i < scorers.size(); i++) {
      int32_t doc = scorers[i]->docId();
      if (doc >= windowEnd) {
        // Iterators only move forward, so 0 is this clause's exact bound
        // for the window, not just a valid upper bound.
        windowMax[i] = 0.0f;
      } else {
        scorers[i]->advanceShallowForSetup(windowStart);
        windowMax[i] = optionalUpperBound(
            scorers[i]->getMaxScoreForSetup(windowEnd - 1));
      }
      windowOrder[i] = (int32_t) i;
    }
    sortWindowOrder();

    splitIndex = computeWindowSplit();
    rebuildWindowEssentialHeap();
  }

  // The threshold rose mid-window: re-partition against the SAME window maxes so
  // a window does not keep driving clauses the now-higher threshold has demoted.
  // splitIndex only advances within a window (theta is monotonic); the next
  // window boundary recomputes it from scratch via setupWindow.
  void updateWindowSplit() {
    size_t newSplit = computeWindowSplit();
    if (newSplit > splitIndex) {
      splitIndex = newSplit;
      rebuildWindowEssentialHeap();
    }
  }

  // The recorded clause scores added from the last clause down, the order an
  // unpruned visit adds them in (and the bulk scorer's canonical order).
  float canonicalSum(size_t matched) {
    for (size_t i = 1; i < matched; i++) {
      int32_t clause = matchedClauses[i];
      float score = matchedScores[i];
      size_t j = i;
      for (; j > 0 && matchedClauses[j - 1] > clause; j--) {
        matchedClauses[j] = matchedClauses[j - 1];
        matchedScores[j] = matchedScores[j - 1];
      }
      matchedClauses[j] = clause;
      matchedScores[j] = score;
    }
    float sum = 0.0f;
    for (size_t i = matched; i-- > 0; ) sum += matchedScores[i];
    return sum;
  }

  // The grouped dis_max of the recorded clause scores: each group summed from
  // its last canonical clause down, then the groups combined like the
  // unflattened dis_max, from the last group down.
  float groupedCanonicalScore(size_t matched) {
    for (size_t i = 1; i < matched; i++) {
      int32_t clause = matchedClauses[i];
      float score = matchedScores[i];
      size_t j = i;
      for (; j > 0 && matchedClauses[j - 1] > clause; j--) {
        matchedClauses[j] = matchedClauses[j - 1];
        matchedScores[j] = matchedScores[j - 1];
      }
      matchedClauses[j] = clause;
      matchedScores[j] = score;
    }
    float sum = 0.0f;
    float best = -std::numeric_limits<float>::infinity();
    int32_t group = -1;
    float groupSum = 0.0f;
    for (size_t i = matched; i-- > 0; ) {
      int32_t next = canonicalGroup[(size_t) matchedClauses[i]];
      if (next != group) {
        if (group >= 0) {
          sum += groupSum;
          best = std::max(best, groupSum);
        }
        group = next;
        groupSum = 0.0f;
      }
      groupSum += matchedScores[i];
    }
    if (group >= 0) {
      sum += groupSum;
      best = std::max(best, groupSum);
    }
    return disMaxScore(best, sum, tie);
  }

  // scoreCurrentDoc for a grouped dis_max. The probe bound adds each group's
  // unprobed demoted bounds to that group's partial sum.
  void scoreCurrentDocGrouped() {
    size_t matched = 0;
    double best = 0.0;
    double total = 0.0;
    size_t groups = groupAcc.size();
    resetGroupAcc();
    auto add = [&](size_t clause, float score) {
      int32_t canonical = canonicalIndex[clause];
      matchedClauses[matched] = canonical;
      matchedScores[matched++] = score;
      double clamped = (double) optionalUpperBound(score);
      double& acc = groupAcc[(size_t) canonicalGroup[(size_t) canonical]];
      acc += clamped;
      best = std::max(best, acc);
      total += clamped;
    };
    for (size_t i = scorers.size(); i-- > 0; ) {
      if (isEssential[i] && scorers[i]->docId() == docid) add(i, scorers[i]->score());
    }
    for (size_t s = splitIndex; s-- > 0; ) {
      double bestBound = best;
      for (size_t g = 0; g < groups; g++) {
        bestBound = std::max(bestBound, groupAcc[g] + nePrefixGroup[s * groups + g]);
      }
      if (disMaxUpperBound(bestBound, total + nePrefix[s], tie, scoreBoundFactor)
          < minCompetitiveScore) {
        break;
      }
      size_t idx = (size_t) neOrder[s];
      auto* scorer = scorers[idx];
      nonEssentialLookups++;
      if (scorer->docId() < docid) scorer->advance(docid);
      if (scorer->docId() == docid) add(idx, scorer->score());
    }
    currentScore = groupedCanonicalScore(matched);
    visitedCandidates++;
  }

  void scoreCurrentDoc() {
    // Essential clauses sit on the heap at docid: sum them first, then probe
    // the demoted clauses from the largest bound down, abandoning the doc as
    // soon as the unprobed bounds cannot lift it over the threshold (the
    // bulk scorer's scoreCandidate shape).  An abandoned doc keeps its
    // partial score, which is below the pushed threshold, so the collector
    // discards it. Probed clauses are summed again from the last of `scorers`
    // down, the order an unpruned visit adds them in, so a doc's score bits
    // do not depend on the partition at the time it was visited.
    size_t matched = 0;
    auto record = [&](size_t clause, float score) {
      matchedClauses[matched] = (int32_t) clause;
      matchedScores[matched++] = score;
    };
    if constexpr (DISMAX) {
      if (!canonicalIndex.empty()) {
        scoreCurrentDocGrouped();
        return;
      }
      float sum = 0.0f;
      float best = -std::numeric_limits<float>::infinity();
      double partialClampedSum = 0.0;
      auto add = [&](size_t clause, float score) {
        record(clause, score);
        sum += score;
        best = std::max(best, score);
        partialClampedSum += (double) optionalUpperBound(score);
      };
      for (size_t i = scorers.size(); i-- > 0; ) {
        if (isEssential[i] && scorers[i]->docId() == docid) {
          add(i, scorers[i]->score());
        }
      }
      for (size_t s = splitIndex; s-- > 0; ) {
        // The remaining prefix is in ascending bound order. Signed scores
        // contribute only their positive part to the upper-bound sum.
        size_t idx = (size_t) neOrder[s];
        float remainingMax = globalMode ? clauseMax[idx] : windowMax[idx];
        if (disMaxUpperBound(std::max(best, remainingMax),
                             partialClampedSum + nePrefix[s], tie, scoreBoundFactor)
            < minCompetitiveScore) {
          break;
        }
        auto* scorer = scorers[(size_t) neOrder[s]];
        nonEssentialLookups++;
        if (scorer->docId() < docid) scorer->advance(docid);
        if (scorer->docId() == docid) add(idx, scorer->score());
      }
      if (tie != 0.0f && splitIndex > 0) sum = canonicalSum(matched);
      currentScore = disMaxScore(best, sum, tie);
    } else {
      float sum = 0.0f;
      for (size_t i = scorers.size(); i-- > 0; ) {
        if (isEssential[i] && scorers[i]->docId() == docid) {
          float score = scorers[i]->score();
          record(i, score);
          sum += score;
        }
      }
      for (size_t s = splitIndex; s-- > 0; ) {
        if (((double) sum + nePrefix[s]) * scoreBoundFactor < (double) minCompetitiveScore) {
          break;
        }
        size_t idx = (size_t) neOrder[s];
        auto* scorer = scorers[idx];
        nonEssentialLookups++;
        if (scorer->docId() < docid) {
          scorer->advance(docid);
        }
        if (scorer->docId() == docid) {
          float score = scorer->score();
          record(idx, score);
          sum += score;
        }
      }
      currentScore = splitIndex > 0 ? canonicalSum(matched) : sum;
    }
    visitedCandidates++;
  }

  template<bool SEEK>
  int32_t seekEssential(int32_t target) {
    while (pq.size() != 0) {
      Scorer& top = pq.top();
      int32_t doc = top.docId();
      if (doc >= target) return doc;
      if constexpr (SEEK) {
        doc = top.advance(target);
      } else {
        doc = doc < windowStart ? top.advance(windowStart) : top.next();
      }
      if (doc == PostingsReader::END) {
        pq.removeTop();
      } else {
        pq.updateTop();
      }
    }
    return PostingsReader::END;
  }

  template<bool SEEK>
  int32_t moveTo(int32_t target) {
    int32_t doc = PostingsReader::END;
    if (globalMode) {
      if (!SEEK || target < maxDoc) doc = seekEssential<SEEK>(target);
    } else {
      while (target < maxDoc) {
        if (target >= windowEnd) {
          int32_t start = windowEnd;
          // Jump to the existing window grid before computing its bounds.
          if constexpr (SEEK) {
            if (target > start) start = target - target % windowSize;
          }
          setupWindow(start);
        }
        int32_t candidate = seekEssential<SEEK>(target);
        if (candidate < windowEnd) {
          doc = candidate;
          break;
        }
        // Clauses demoted here may be essential in the next window.
        target = windowEnd;
      }
    }
    docid = doc;
    if (doc == PostingsReader::END) {
      currentScore = 0.0f;
    } else {
      scoreCurrentDoc();
    }
    return doc;
  }

  std::span<Scorer*> groupAt(size_t group) const {
    return groupClauses.subspan((size_t) groupStart[group],
                                (size_t) (groupStart[group + 1] - groupStart[group]));
  }

  size_t groupCount() const {
    return groupStart.empty() ? 0 : groupStart.size() - 1;
  }

  // A group's bound as its disjunct would report it: the float sum of its
  // clauses' clamped bounds (the SUM disjunction's getMaxScore).
  float groupMaxScoreAt(size_t group, int32_t upTo, bool refined) const {
    float sum = 0.0f;
    for (auto* scorer : groupAt(group)) {
      float maxScore = optionalUpperBound(
          refined ? scorer->refineMaxScore(upTo) : scorer->getMaxScore(upTo));
      if (!std::isfinite(maxScore)) return std::numeric_limits<float>::infinity();
      sum += maxScore;
    }
    return sum;
  }

  float disMaxMaxScoreAt(int32_t upTo, bool refined) {
    DisMaxBounds bounds;
    if (!canonicalIndex.empty()) {
      for (size_t g = 0; g < groupCount(); g++) bounds.add(groupMaxScoreAt(g, upTo, refined));
      return bounds.upper(tie, scoreBoundFactor);
    }
    for (auto* scorer : scorers) {
      bounds.add(refined ? scorer->refineMaxScore(upTo) : scorer->getMaxScore(upTo));
    }
    return bounds.upper(tie, scoreBoundFactor);
  }

  // A group's bounds as the sum of its clauses' optional bounds.
  static ScoreBounds sumOptionalScoreBounds(std::span<Scorer*> clauses, int32_t upTo,
                                            bool refined) {
    SumScoreBounds sum;
    for (auto* scorer : clauses) {
      sum.add(optionalScoreBounds(refined ? scorer->refineScoreBounds(upTo)
                                          : scorer->getScoreBounds(upTo)));
    }
    return sum.bounds();
  }

  ScoreBounds disMaxScoreBoundsAt(int32_t upTo, bool refined) {
    DisMaxBounds bounds;
    if (!canonicalIndex.empty()) {
      for (size_t g = 0; g < groupCount(); g++) {
        bounds.add(sumOptionalScoreBounds(groupAt(g), upTo, refined));
      }
      return bounds.bounds(tie, scoreBoundFactor);
    }
    for (auto* scorer : scorers) {
      bounds.add(refined ? scorer->refineScoreBounds(upTo) : scorer->getScoreBounds(upTo));
    }
    return bounds.bounds(tie, scoreBoundFactor);
  }

  struct Flattened {
    std::span<Scorer*> scorers;
    std::span<int32_t> canonicalIndex;
    std::span<int32_t> canonicalGroup;
    std::span<int32_t> groupStart;
    std::span<Scorer*> groupClauses;
  };

  // Flatten a dis_max with tie > 0 whose disjuncts include SUM MaxScore
  // disjunctions (per-field multi_match, best_fields with a tie breaker). The
  // unflattened scorer cannot prune inside a disjunct: at positive tie every
  // matched disjunct adds to the score, so no floor reaches the disjuncts, and
  // every doc matching any term of any field is scored. Leaves anything else
  // as given.
  static Flattened flatten(luxir::MemPool& pool, std::span<Scorer*> scorers, float tie) {
    using SumScorer = MaxScoreDisjunctionScorerT<false>;
    Flattened out{scorers, {}, {}, {}, {}};
    if (!DISMAX || tie == 0.0f || DisjunctionTestFlags::disableDisMaxFlatteningForTests) return out;
    size_t total = 0;
    bool any = false;
    for (auto* scorer : scorers) {
      if (auto* sum = dynamic_cast<SumScorer*>(scorer)) {
        total += sum->canonicalClauses().size();
        any = true;
      } else {
        total++;
      }
    }
    if (!any) return out;
    // Order the disjuncts as the unflattened constructor's sortByClauseMax
    // would (a stable insertion sort by global bound).
    size_t groups = scorers.size();
    auto order = pool.make_span<Scorer*>(groups);
    auto orderMax = pool.make_span<float>(groups);
    for (size_t i = 0; i < groups; i++) {
      Scorer* scorer = scorers[i];
      float maxScore = optionalUpperBound(scorer->getMaxScoreForSetup(PostingsReader::END));
      size_t j = i;
      while (j > 0 && lessMaxScore(maxScore, orderMax[j - 1])) {
        order[j] = order[j - 1];
        orderMax[j] = orderMax[j - 1];
        j--;
      }
      order[j] = scorer;
      orderMax[j] = maxScore;
    }
    out.scorers = pool.make_span<Scorer*>(total);
    out.groupClauses = pool.make_span<Scorer*>(total);
    out.canonicalIndex = pool.make_span<int32_t>(total);
    out.canonicalGroup = pool.make_span<int32_t>(total);
    out.groupStart = pool.make_span<int32_t>(groups + 1);
    size_t next = 0;
    for (size_t g = 0; g < groups; g++) {
      out.groupStart[g] = (int32_t) next;
      auto add = [&](Scorer* clause) {
        out.groupClauses[next] = clause;
        out.scorers[next] = clause;
        out.canonicalIndex[next] = (int32_t) next;
        out.canonicalGroup[next] = (int32_t) g;
        next++;
      };
      if (auto* sum = dynamic_cast<SumScorer*>(order[g])) {
        for (auto* clause : sum->canonicalClauses()) add(clause);
      } else {
        add(order[g]);
      }
    }
    out.groupStart[groups] = (int32_t) next;
    return out;
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : scorers) scorer->prepareMembership();
  }

  // The passed in span of scorers will be modified (rearranged).
  MaxScoreDisjunctionScorerT(luxir::MemPool& pool, std::span<Scorer*> scorers,
                            int32_t maxDoc, int32_t windowSize = DocsEnumMeta::L1_DOCS,
                            float tie = 0.0f, std::span<const uint8_t> floorPays = {},
                            bool forwardFloors = true)
          : MaxScoreDisjunctionScorerT(pool, flatten(pool, scorers, tie), maxDoc, windowSize,
                                       tie, floorPays, forwardFloors) {}

  MaxScoreDisjunctionScorerT(luxir::MemPool& pool, Flattened flat,
                            int32_t maxDoc, int32_t windowSize,
                            float tie, std::span<const uint8_t> floorPays,
                            bool forwardFloors)
          : scorers(flat.scorers),
            clauseMax(pool.make_arr<float>(scorers.size()), scorers.size()),
            windowMax(pool.make_arr<float>(scorers.size()), scorers.size()),
            windowOrder(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            isEssential(pool.make_arr<bool>(scorers.size()), scorers.size()),
            essentialPointers(pool.make_arr<Scorer*>(scorers.size()), scorers.size()),
            neOrder(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            nePrefix(pool.make_arr<double>(scorers.size()), scorers.size()),
            matchedClauses(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            matchedScores(pool.make_arr<float>(scorers.size()), scorers.size()),
            canonicalIndex(flat.canonicalIndex),
            canonicalGroup(flat.canonicalGroup),
            groupStart(flat.groupStart),
            groupClauses(flat.groupClauses),
            groupAcc(pool.make_span<double>(groupStart.empty() ? 0 : groupStart.size() - 1)),
            nePrefixGroup(pool.make_span<double>(groupAcc.size() * scorers.size())),
            pq(essentialPointers, (size_t) 0),
            maxDoc(maxDoc),
            windowSize(normalizeWindowSize(windowSize)),
            globalMode(normalizeWindowSize(windowSize) >= maxDoc),
            forwardDisMaxFloors(DISMAX && tie == 0.0f && forwardFloors) {
    // Float-summation error headroom for the double split bound (see member).
    scoreBoundFactor = 1.0 + (double) scorers.size() * 0x1p-24;
    if constexpr (DISMAX) {
      this->tie = tie;
      // Grouped, the group sums add one more float addition per group.
      scoreBoundFactor += (4.0 + (double) groupAcc.size()) * 0x1p-24;
    }
    for (size_t i = 0; i < scorers.size(); i++) {
      clauseMax[i] = optionalUpperBound(
          scorers[i]->getMaxScoreForSetup(PostingsReader::END));
    }
    if constexpr (!DISMAX) {
      if (forwardFloors) {
        clauseFloors = makeClauseFloorTargets(pool, scorers, clauseMax, floorPays);
      }
    }
    sortByClauseMax();
    for (size_t i = 0; i < scorers.size(); i++) {
      windowOrder[i] = (int32_t) i;
    }
    rebuildGlobalHeap();
  }

  int32_t next() override {
    assert(docid != luxir::PostingsReader::END);
    return moveTo<false>(docid + 1);
  }

  int32_t advance(int32_t target) override {
    if (docid == PostingsReader::END) return docid;
    assert(docid < target);
    return moveTo<true>(target);
  }

  int32_t docId() override {
    return docid;
  }

  float score() override {
    return currentScore;
  }

  void setMinCompetitiveScore(float minScore) override {
    if (minScore > minCompetitiveScore) {
      minCompetitiveScore = minScore;
      if constexpr (DISMAX) {
        if (forwardDisMaxFloors) forwardDisMaxFloor(scorers, minScore);
      } else if (!clauseFloors.empty()) {
        forwardClauseFloors(clauseFloors, minScore, scorers.size() + 1);
      }
      if (globalMode) {
        updateGlobalSplit();
      } else if (docid >= 0 && docid < windowEnd) {
        updateWindowSplit();
      }
    }
  }

  float getMaxScore(int32_t upTo) override {
    if constexpr (DISMAX) {
      return disMaxMaxScoreAt(upTo, false);
    } else {
      return sumMaxScores<true>(scorers, upTo, false);
    }
  }

  float refineMaxScore(int32_t upTo) override {
    if constexpr (DISMAX) {
      return disMaxMaxScoreAt(upTo, true);
    } else {
      return sumMaxScores<true>(scorers, upTo, true);
    }
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    if constexpr (DISMAX) {
      return disMaxScoreBoundsAt(upTo, false);
    } else {
      return sumScoreBounds<true>(scorers, upTo, false);
    }
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    if constexpr (DISMAX) {
      return disMaxScoreBoundsAt(upTo, true);
    } else {
      return sumScoreBounds<true>(scorers, upTo, true);
    }
  }

  int64_t visited() const {
    return visitedCandidates;
  }

  // The clauses in the order score() adds them, from the last down.
  std::span<Scorer*> canonicalClauses() const {
    return scorers;
  }

  int64_t nonEssentialLookupCount() const {
    return nonEssentialLookups;
  }

  int32_t currentSplitIndex() const {
    return (int32_t) splitIndex;
  }

  std::span<Scorer*> clauseScorersForTests() {
    return scorers;
  }
}; // MaxScoreDisjunctionScorer


// Exact filtered term disjunctions gather a batch from the filter feed, then
// sweep each term clause over those monotone candidates. Clause-at-a-time
// execution preserves each term's resident-block probe state across adjacent
// candidates, and scoring decodes frequencies only in blocks with survivors.
class BooleanQuery::FilteredDisjunctionBulkScorer final : public BulkScorer {
  // Bound candidate and score buffers while amortizing each clause sweep.
  static constexpr int32_t kBatchSize = DocsEnumMeta::L1_DOCS;
  static constexpr int32_t kMatchWords = (kBatchSize + 63) >> 6;

  Query::Scorer* filterScorer;
  TermQuery::Scorer* postingsScorer;
  std::span<const int32_t> filterDocs;
  std::span<TermQuery::Scorer*> termScorers;
  std::span<uint64_t> matchedWords;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  int32_t maxDoc;
  int32_t nextFilterDoc = -1;
  size_t nextFilterIndex = 0;
  int32_t candidateCount = 0;

  int32_t gatherPostingsCandidates(DocSet* externalFilter, int32_t min,
                                    int32_t max) {
    int32_t upTo = std::min(max, maxDoc);
    PostingsCandidateBatch batch = copyPostingsCandidates(
        postingsScorer->docsEnum, outDocs, nextFilterDoc, min, upTo);
    candidateCount = batch.size;
    nextFilterDoc = batch.nextDoc;
    if (externalFilter != nullptr) {
      int32_t retained = 0;
      DocSetProbe(externalFilter).intersect(
          outDocs.first((size_t) candidateCount),
          [&](int32_t doc, int32_t) LUXIR_INLINE { outDocs[(size_t) retained++] = doc; });
      candidateCount = retained;
    }
    return nextFilterDoc >= upTo
        ? PostingsReader::END : nextFilterDoc;
  }

  int32_t gatherScorerCandidates(DocSet* externalFilter, int32_t min,
                                 int32_t max) {
    // Planning admits only direct DocSets here, or a direct term when the
    // block-gather test control is disabled. These advances never verify.
    int32_t doc = nextFilterDoc;
    if (doc < min) {
      doc = filterScorer->docId();
      if (doc < min) {
        doc = filterScorer->advance(min);
      }
    }
    candidateCount = 0;
    DocSetProbe accepted(externalFilter);
    while (doc < max && doc < maxDoc && candidateCount < kBatchSize) {
      if (accepted.get(doc)) {
        outDocs[(size_t) candidateCount++] = doc;
      }
      doc = filterScorer->next();
    }
    nextFilterDoc = doc;
    return doc >= max || doc >= maxDoc
        ? PostingsReader::END : doc;
  }

  int32_t gatherArrayCandidates(DocSet* externalFilter, int32_t min,
                                int32_t max) {
    const int32_t* begin = filterDocs.data() + nextFilterIndex;
    const int32_t* end = filterDocs.data() + filterDocs.size();
    if (begin != end && *begin < min) {
      begin = screaming::gallopLowerBound(begin, end, min);
    }
    int32_t upTo = std::min(max, maxDoc);
    const int32_t* rangeEnd =
        screaming::gallopLowerBound(begin, end, upTo);
    candidateCount = 0;
    if (externalFilter == nullptr) {
      int32_t count = std::min(
          (int32_t) (rangeEnd - begin), kBatchSize);
      std::copy_n(begin, count, outDocs.begin());
      candidateCount = count;
      begin += count;
    } else {
      DocSetProbe accepted(externalFilter);
      while (begin != rangeEnd && candidateCount < kBatchSize) {
        int32_t doc = *begin++;
        if (accepted.get(doc)) {
          outDocs[(size_t) candidateCount++] = doc;
        }
      }
    }
    nextFilterIndex = (size_t) (begin - filterDocs.data());
    if (begin == end || (begin != end && *begin >= upTo)) {
      return PostingsReader::END;
    }
    return *begin;
  }

  int32_t gatherCandidates(DocSet* externalFilter, int32_t min,
                           int32_t max) {
    // A caller may change domains between windows. Keep the postings feed
    // docs-only throughout; filtering the batch must not resume scored next().
    if (postingsScorer != nullptr
        && !disableFilteredDisjunctionPostingsBlockGatherForTests) {
      return gatherPostingsCandidates(externalFilter, min, max);
    }
    return filterDocs.empty()
        ? gatherScorerCandidates(externalFilter, min, max)
        : gatherArrayCandidates(externalFilter, min, max);
  }

  void fillMatches(bool withScores) {
    size_t words = ((size_t) candidateCount + 63) >> 6;
    std::fill(matchedWords.begin(),
              matchedWords.begin() + (ptrdiff_t) words, 0);
    if (withScores) {
      std::fill(outScores.begin(),
                outScores.begin() + candidateCount, 0.0f);
      for (auto* scorer : termScorers) {
        scorer->addToCandidates(
            outDocs.data(), outScores.data(), candidateCount,
            matchedWords.first(words));
      }
    } else {
      for (auto* scorer : termScorers) {
        scorer->addMatchesToCandidates(
            outDocs.data(), candidateCount, matchedWords.first(words));
      }
    }
  }

  bool matched(int32_t index) const {
    return (matchedWords[(size_t) (index >> 6)]
            & (1ULL << (index & 63))) != 0;
  }

  void countMatches(int64_t& count, DocSetBuilder* domainOut) {
    // DocSetBuilder requires globally increasing docs. Clause-at-a-time
    // compaction emits term groups instead, so keep the original candidate
    // order whenever a downstream domain is requested.
    if (disableFilteredDisjunctionCountCompactionForTests
        || domainOut != nullptr) {
      fillMatches(false);
      for (int32_t i = 0; i < candidateCount; i++) {
        if (matched(i)) {
          count++;
          if (domainOut != nullptr) {
            domainOut->add(outDocs[(size_t) i]);
          }
        }
      }
      return;
    }

    for (auto* scorer : termScorers) {
      size_t words = ((size_t) candidateCount + 63) >> 6;
      std::fill(matchedWords.begin(),
                matchedWords.begin() + (ptrdiff_t) words, 0);
      scorer->addMatchesToCandidates(
          outDocs.data(), candidateCount, matchedWords.first(words));
      int32_t write = 0;
      for (int32_t i = 0; i < candidateCount; i++) {
        if (matched(i)) {
          count++;
          if (domainOut != nullptr) {
            domainOut->add(outDocs[(size_t) i]);
          }
        } else {
          outDocs[(size_t) write++] = outDocs[(size_t) i];
        }
      }
      candidateCount = write;
      if (candidateCount == 0) {
        break;
      }
    }
  }

  void emit(ScoreWindow& out, int32_t min, int32_t max, int32_t next,
            bool withScores, float minCompetitiveScore) {
    int32_t write = 0;
    for (int32_t i = 0; i < candidateCount; i++) {
      if (!matched(i)
          || (withScores
              && outScores[(size_t) i] < minCompetitiveScore)) {
        continue;
      }
      if (write != i) {
        outDocs[(size_t) write] = outDocs[(size_t) i];
        if (withScores) {
          outScores[(size_t) write] = outScores[(size_t) i];
        }
      }
      write++;
    }
    out.min = min;
    out.max = next == PostingsReader::END ? max : next;
    out.size = write;
    out.docs = outDocs.first((size_t) write);
    out.scores = outScores.first((size_t) write);
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    if (filterScorer != nullptr) filterScorer->prepareMembership();
    for (auto* term : termScorers) term->prepareMembership();
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    if (filterScorer != nullptr) filterScorer->reset();
    for (auto* term : termScorers) term->reset();
    nextFilterDoc = -1;
    nextFilterIndex = 0;
    candidateCount = 0;
  }

  FilteredDisjunctionBulkScorer(
      MemPool& pool, Query::Scorer* filterScorer,
      std::span<const int32_t> filterDocs,
      std::span<TermQuery::Scorer*> termScorers, int32_t maxDoc,
      TermQuery::Scorer* postingsScorer)
      : filterScorer(filterScorer), postingsScorer(postingsScorer),
        filterDocs(filterDocs),
        termScorers(termScorers),
        matchedWords(pool.make_span<uint64_t>((size_t) kMatchWords)),
        outDocs(pool.make_span<int32_t>((size_t) kBatchSize)),
        outScores(pool.make_span<float>((size_t) kBatchSize)),
        maxDoc(maxDoc) {
    assert((filterScorer == nullptr) != filterDocs.empty());
    assert(postingsScorer == nullptr || postingsScorer == filterScorer);
    skipCount(SkipStats::filteredDisjBatchEngagements);
    if (postingsScorer != nullptr) {
      skipCount(
          SkipStats::filteredDisjBatchPostingsFeedEngagements);
    }
  }

  bool supportsMatchWindows() const override {
    return true;
  }

  bool supportsExactCandidateScoring() const override {
    return true;
  }

  void scoreCandidatesExact(std::span<int32_t> docs,
                            std::span<float> scores) override {
    assert(docs.size() == scores.size());
    assert(docs.size() <= outDocs.size());
    std::fill(scores.begin(), scores.end(), 0.0f);
    size_t words = (docs.size() + 63) >> 6;
    std::fill(matchedWords.begin(),
              matchedWords.begin() + (ptrdiff_t) words, 0);
    auto matches = matchedWords.first(words);
    for (auto* scorer : termScorers) {
      scorer->addToCandidates(
          docs.data(), scores.data(), (int32_t) docs.size(), matches);
    }
#ifndef NDEBUG
    for (size_t i = 0; i < docs.size(); i++) {
      assert((matches[i >> 6] & (1ULL << (i & 63))) != 0);
    }
#endif
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    out = {.min = min, .max = min, .docs = outDocs, .scores = outScores};
    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    int32_t next = gatherCandidates(filter, min, max);
    if (candidateCount > 0) {
      skipCount(SkipStats::filteredDisjBatchScoreWindows);
      fillMatches(true);
      emit(out, min, max, next, true, minCompetitiveScore);
    }
    return next;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    out = {.min = min, .max = min, .docs = outDocs, .scores = outScores};
    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    int32_t next = gatherCandidates(filter, min, max);
    if (candidateCount > 0) {
      skipCount(SkipStats::filteredDisjBatchMatchWindows);
      fillMatches(false);
      emit(out, min, max, next, false,
           std::numeric_limits<float>::lowest());
    }
    return next;
  }

  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min,
                          int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    int32_t next = gatherCandidates(filter, min, max);
    if (candidateCount > 0) {
      skipCount(SkipStats::filteredDisjBatchCountWindows);
      countMatches(count, domainOut);
      if (domainOut != nullptr) {
        skipCount(SkipStats::bulkDomainWindowsFed);
      }
    }
    return next;
  }
};

class BooleanQuery::MaxScoreBulkScorer final : public BulkScorer {
public:
  static inline bool disableDisjConjBulkForTests = false;

  constexpr static int32_t kWindowSize = DocsEnumMeta::L1_DOCS;
  constexpr static int32_t kWindowWords = kWindowSize / 64;
  constexpr static size_t kBs1MinClauses = 16;
  // Zeroing the score row costs about as much as a few hundred postings, so
  // it pays only when the clauses being filled average at least 4096/16 = 256
  // per window.
  constexpr static int32_t kDenseFillMaxWindowsPerPosting = 16;
  // The identity avoids streaming the largest postings list by probing it
  // once per doc from the smaller terms. A df ratio alone misprices that
  // trade because dense word-encoded postings stream cheaply. Bound the
  // absolute probe count as well, while retaining a ratio floor so small,
  // balanced unions use ordinary enumeration.
  constexpr static int64_t kDisjunctionCountIdentityMaxProbes = 1024;
  constexpr static int64_t kDisjunctionCountIdentityMinDfRatio = 32;

private:
  // Drive from the domain when card*nClauses*W < sum(clause.cost()). W models
  // a scalar advance relative to vectorized block decode and is sensitive to
  // both implementations. It decides the order of a sum, see allowAnySumOrder.
  constexpr static int64_t W_BITSET = 32;
  constexpr static int64_t W_ARRAY = 28;
  static_assert((kWindowSize % 64) == 0);

  struct CountClause {
    std::span<Query::Scorer*> terms;
  };

  std::span<Query::Scorer*> scorers;  // stable global-max order
  std::span<int64_t> clauseCosts;     // kept aligned with scorers
  std::span<float> clauseMax;
  std::span<float> windowMax;
  std::span<int32_t> windowOrder;
  std::span<bool> isEssential;
  // nonEssentialPrefixMax[s] = sum of windowMax over windowOrder[0..s]: the
  // most the not-yet-swept non-essential clauses can add when sweeps run from
  // s = splitIndex-1 downward.
  std::span<double> nonEssentialPrefixMax;
  std::span<size_t> nonEssentialPrefixConstantCounts;
  std::span<float> constantTotals;
  std::span<float> compactThresholds;
  std::span<float> compactThresholdMcs;
  std::span<bool> compactThresholdReady;
  std::span<uint64_t> windowBits;
  // One shared per-window score accumulation row for all fill modes.
  // A slot is valid only under a set window bit. fillDense zeroes the row
  // before accumulating; the other fills never clear it and addWindowScore
  // overwrites on the first touch of a window.
  // Clauses add into it in fill order, so the sum's rounding depends on
  // which clauses are essential in a window. Score bits are not guaranteed
  // identical across execution paths.
  std::span<float> windowScores;
  std::span<int32_t> outDocs;
  std::span<float> outScores;
  std::span<CountClause> countClauses;
  std::span<Query::Scorer*> countTerms;
  std::span<uint64_t> countClauseBits;
  std::span<uint64_t> countTermBits;
  std::span<TermQuery::Scorer*> disjCountIdentityOthers;
  TermQuery::Scorer* disjCountIdentityLargest = nullptr;
  // Immutable admission metadata across traversal-local fallbacks. Zero
  // means the identity was not configured, or an attachment disabled it.
  int64_t disjCountIdentityLargestDf = 0;
  std::span<Query::Scorer*> exclusionScorers;  // flattened OR
  std::span<uint64_t> exclusionBits;           // current production window
  WindowFilter* windowFilter = nullptr;
  std::span<Query::Scorer*> requiredScorers;
  std::span<int64_t> requiredScorerCosts;
  WindowBitIntersection requiredIntersection;

  int32_t maxDoc;
  int64_t aggregateClauseCost;
  // Postings of the essential clauses of the current partition. Zero when the
  // clause costs were not retained.
  int64_t essentialClauseCost = 0;
  DomainWindow domain;
  std::array<uint64_t, kWindowWords> domainMaskScratch;
  DomainWindow::Mask domainMask;
  int32_t windowStart = 0;
  int32_t windowEnd = 0;
  int32_t outerWindowStart = 0;
  int32_t outerWindowEnd = 0;
  bool outerWindowReady = false;
  int64_t numOuterWindows = 0;
  int64_t numCandidates = 0;
  int32_t minWindowSize = 1;
  size_t splitIndex = 0;
  size_t firstRequired = 0;
  int64_t bs1Windows = 0;
  int64_t domainDriveWindows = 0;
  float minCompetitiveScore = std::numeric_limits<float>::lowest();
  float nextPartitionMcs = std::numeric_limits<float>::infinity();
  double scoreBoundFactor = 1.0;
  float uniformConstant = 0.0f;
  bool exactUniformConstant = false;
  bool exactSums = false;  // constant scores whose sums never round
  bool anySumOrder = false;  // see allowAnySumOrder
  bool disjConjCountPath = false;
  std::span<ClauseFloorTarget> clauseFloors;

  void configureDisjunctionCountIdentity(luxir::MemPool& pool,
                                         bool enabled,
                                         size_t largestIndex) {
    if (!enabled) return;
    assert(clauseCosts.size() == scorers.size());
    assert(largestIndex < scorers.size());
    assert(dynamic_cast<DirectTermScorer*>(
        scorers[largestIndex]) != nullptr);

    disjCountIdentityOthers =
        pool.make_span<TermQuery::Scorer*>(scorers.size() - 1);
    size_t other = 0;
    for (size_t i = 0; i < scorers.size(); i++) {
      if (i != largestIndex) {
        auto* term = dynamic_cast<DirectTermScorer*>(scorers[i]);
        assert(term != nullptr);
        disjCountIdentityOthers[other++] = term;
      }
    }
    assert(other == disjCountIdentityOthers.size());
    disjCountIdentityLargest =
        static_cast<TermQuery::Scorer*>(scorers[largestIndex]);
    disjCountIdentityLargestDf = clauseCosts[largestIndex];
  }

  // Exact unscored count decomposition is all-or-nothing. Any opaque or
  // non-term member leaves the existing top-level scorer path in control.
  void configureDisjConjCount(luxir::MemPool& pool, bool enable) {
    if (!enable || disableDisjConjBulkForTests) {
      return;
    }

    size_t termCount = 0;
    bool hasConjunction = false;
    for (auto* scorer : scorers) {
      if (dynamic_cast<DirectTermScorer*>(scorer) != nullptr) {
        termCount++;
        continue;
      }
      auto terms = scorer->flatConjunctionScorers();
      if (terms.empty()) {
        return;
      }
      for (auto* term : terms) {
        if (dynamic_cast<DirectTermScorer*>(term) == nullptr) {
          return;
        }
      }
      termCount += terms.size();
      hasConjunction = true;
    }
    if (!hasConjunction) {
      return;
    }

    countClauses = pool.make_span<CountClause>(scorers.size());
    countTerms = pool.make_span<Query::Scorer*>(termCount);
    size_t termIndex = 0;
    for (size_t i = 0; i < scorers.size(); i++) {
      auto* scorer = scorers[i];
      auto terms = scorer->flatConjunctionScorers();
      if (terms.empty()) {
        countTerms[termIndex] = scorer;
        countClauses[i].terms = countTerms.subspan(termIndex, 1);
        termIndex++;
        continue;
      }
      for (auto* term : terms) {
        countTerms[termIndex++] = term;
      }
      countClauses[i].terms = countTerms.subspan(termIndex - terms.size(), terms.size());
    }
    assert(termIndex == countTerms.size());
    countClauseBits = pool.make_span<uint64_t>((size_t) kWindowWords);
    countTermBits = pool.make_span<uint64_t>((size_t) kWindowWords);
    disjConjCountPath = true;
  }

  static bool lessMaxScore(float a, float b) {
    bool finiteA = std::isfinite(a);
    bool finiteB = std::isfinite(b);
    if (finiteA != finiteB) return finiteA;
    return a < b;
  }

  void sortByClauseMax() {
    for (size_t i = 1; i < scorers.size(); i++) {
      Query::Scorer* scorer = scorers[i];
      int64_t cost = clauseCosts.empty() ? 0 : clauseCosts[i];
      float maxScore = clauseMax[i];
      size_t j = i;
      while (j > 0 && lessMaxScore(maxScore, clauseMax[j - 1])) {
        scorers[j] = scorers[j - 1];
        if (!clauseCosts.empty()) {
          clauseCosts[j] = clauseCosts[j - 1];
        }
        clauseMax[j] = clauseMax[j - 1];
        j--;
      }
      scorers[j] = scorer;
      if (!clauseCosts.empty()) {
        clauseCosts[j] = cost;
      }
      clauseMax[j] = maxScore;
    }
  }

  bool canReach(float score, double bound) const {
    return scoreCanReach(score, bound, minCompetitiveScore, scoreBoundFactor);
  }

  bool constantCanReach(size_t contributionCount) const {
    assert(exactUniformConstant);
    assert(contributionCount < constantTotals.size());
    return constantTotals[contributionCount] >= minCompetitiveScore;
  }

  size_t constantContributionCount(float maxScore) const {
    assert(exactUniformConstant);
    return uniformConstant == 0.0f || maxScore != 0.0f ? 1 : 0;
  }

  float constantCompetitiveThreshold(size_t remainingCount) const {
    assert(exactUniformConstant);
    for (size_t matched = 0; matched + remainingCount < constantTotals.size(); matched++) {
      if (constantTotals[matched + remainingCount] >= minCompetitiveScore) {
        return constantTotals[matched];
      }
    }
    return std::numeric_limits<float>::infinity();
  }

  static float firstFloatGreaterThan(double value) {
    if (std::isnan(value)) {
      return std::numeric_limits<float>::infinity();
    }
    if (value < (double) std::numeric_limits<float>::lowest()) {
      return std::numeric_limits<float>::lowest();
    }
    if (value == std::numeric_limits<double>::infinity()) {
      return std::numeric_limits<float>::infinity();
    }
    float candidate = (float) value;
    if ((double) candidate <= value) {
      candidate = std::nextafter(candidate, std::numeric_limits<float>::infinity());
    }
    return candidate;
  }

  bool lessWindowOrder(int32_t a, int32_t b) const {
    // Lucene's score-per-cost order prevents a boosted dense clause from
    // becoming the union driver ahead of much cheaper sparse clauses. Keep
    // raw-max order for two and three clauses: there it preserves Luxir's
    // single-essential direct-fill path and is faster despite extra probes.
    if (scorers.size() >= kCostAwareOrderMinClauses) {
      float maxA = windowMax[(size_t) a];
      float maxB = windowMax[(size_t) b];
      bool finiteA = std::isfinite(maxA);
      bool finiteB = std::isfinite(maxB);
      if (finiteA != finiteB) return finiteA;
      double ratioA = (double) maxA
        / (double) std::max<int64_t>(1, clauseCosts[(size_t) a]);
      double ratioB = (double) maxB
        / (double) std::max<int64_t>(1, clauseCosts[(size_t) b]);
      return ratioA < ratioB;
    }
    return lessMaxScore(windowMax[(size_t) a], windowMax[(size_t) b]);
  }

  void sortWindowOrder() {
    for (size_t i = 1; i < windowOrder.size(); i++) {
      int32_t idx = windowOrder[i];
      size_t j = i;
      while (j > 0 && lessWindowOrder(idx, windowOrder[j - 1])) {
        windowOrder[j] = windowOrder[j - 1];
        j--;
      }
      windowOrder[j] = idx;
    }
  }

  void clearEssentialFlags() {
    for (size_t i = 0; i < isEssential.size(); i++) {
      isEssential[i] = false;
    }
  }

  size_t computeWindowSplit() const {
    if (exactUniformConstant) {
      size_t contributionCount = 0;
      size_t s = 0;
      for (; s < scorers.size(); s++) {
        float maxScore = windowMax[(size_t) windowOrder[s]];
        contributionCount += constantContributionCount(maxScore);
        if (constantCanReach(contributionCount)) break;
      }
      return s;
    }
    double sum = 0.0;
    size_t s = 0;
    for (; s < scorers.size(); s++) {
      float maxScore = windowMax[(size_t) windowOrder[s]];
      if (!std::isfinite(maxScore)) break;
      double nextSum = sum + (double) maxScore;
      if (canReach(0.0f, nextSum)) break;
      sum = nextSum;
    }
    return s;
  }

  float computeNextPartitionMcs() const {
    if (exactUniformConstant) {
      size_t contributionCount = 0;
      for (size_t s = 0; s < scorers.size(); s++) {
        float maxScore = windowMax[(size_t) windowOrder[s]];
        contributionCount += constantContributionCount(maxScore);
        if (constantCanReach(contributionCount)) {
          return std::nextafter(constantTotals[contributionCount],
                                std::numeric_limits<float>::infinity());
        }
      }
      return std::numeric_limits<float>::infinity();
    }
    double sum = 0.0;
    for (size_t s = 0; s < scorers.size(); s++) {
      float maxScore = windowMax[(size_t) windowOrder[s]];
      if (!std::isfinite(maxScore)) {
        break;
      }
      double nextSum = sum + (double) maxScore;
      if (canReach(0.0f, nextSum)) {
        return firstFloatGreaterThan(nextSum * scoreBoundFactor);
      }
      sum = nextSum;
    }
    return std::numeric_limits<float>::infinity();
  }

  void markEssentialScorers() {
    clearEssentialFlags();
    for (size_t i = splitIndex; i < scorers.size(); i++) {
      isEssential[(size_t) windowOrder[i]] = true;
    }
  }

  bool useBs1ForWindow() const {
    // Dense shared-row fill is useful only when every clause is essential.
    // Once a clause is non-essential, the ordinary path can leave its
    // postings untouched and probe only surviving candidates.
    return scorers.size() >= kBs1MinClauses && splitIndex == 0;
  }

  void updateMaxWindowScores(int32_t start, int32_t end) {
    for (size_t i = 0; i < scorers.size(); i++) {
      int32_t doc = scorers[i]->docId();
      if (doc >= end) {
        windowMax[i] = 0.0f;
      } else {
        scorers[i]->advanceShallowForSetup(start);
        windowMax[i] = optionalUpperBound(
            scorers[i]->getMaxScoreForSetup(end - 1));
      }
      windowOrder[i] = (int32_t) i;
    }
  }

  void promoteRequiredScorers() {
    assert(scorers.size() - splitIndex == 1);
    firstRequired = splitIndex;
    if (exactUniformConstant) {
      size_t requiredCount = constantContributionCount(
          windowMax[(size_t) windowOrder[splitIndex]]);
      while (firstRequired > 0) {
        size_t boundCount = requiredCount;
        if (firstRequired > 1) {
          boundCount += nonEssentialPrefixConstantCounts[firstRequired - 2];
        }
        if (constantCanReach(boundCount)) {
          break;
        }
        firstRequired--;
        requiredCount += constantContributionCount(
            windowMax[(size_t) windowOrder[firstRequired]]);
      }
      return;
    }
    double maxRequiredScore = (double) windowMax[(size_t) windowOrder[splitIndex]];
    // Generic promotion is only a sweep-time intersection. The invariant is:
    // after promoting windowOrder[firstRequired],
    // any buffer doc that misses that clause cannot reach theta even if it
    // takes every lower non-essential clause. That makes dropping it from the
    // union buffer safe for top-k scoring; count/domain paths do not use this
    // scorer loop.
    while (firstRequired > 0) {
      double bound = maxRequiredScore;
      if (firstRequired > 1) {
        bound += nonEssentialPrefixMax[firstRequired - 2];
      }
      if (canReach(0.0f, bound)) {
        break;
      }
      firstRequired--;
      maxRequiredScore += (double) windowMax[(size_t) windowOrder[firstRequired]];
    }
  }

  void partitionWindow() {
    sortWindowOrder();
    splitIndex = computeWindowSplit();
    nextPartitionMcs = computeNextPartitionMcs();
    markEssentialScorers();
    essentialClauseCost = 0;
    if (!clauseCosts.empty()) {
      for (size_t i = splitIndex; i < scorers.size(); i++) {
        essentialClauseCost += std::min<int64_t>(
            clauseCosts[(size_t) windowOrder[i]], maxDoc);
      }
    }
    std::fill(compactThresholdReady.begin(), compactThresholdReady.end(), false);
    if (exactUniformConstant) {
      skipCount(SkipStats::maxScoreExactConstantPartitions);
      size_t contributionCount = 0;
      for (size_t s = 0; s < splitIndex; s++) {
        contributionCount += constantContributionCount(
            windowMax[(size_t) windowOrder[s]]);
        nonEssentialPrefixConstantCounts[s] = contributionCount;
      }
    } else {
      double acc = 0.0;
      for (size_t s = 0; s < splitIndex; s++) {
        acc += (double) windowMax[(size_t) windowOrder[s]];
        nonEssentialPrefixMax[s] = acc;
      }
    }
    firstRequired = splitIndex;
    if (scorers.size() - splitIndex == 1) {
      promoteRequiredScorers();
    }
  }

  int32_t computeOuterWindowMax(int32_t start, int32_t max) {
    if (scorers.empty()) return std::min(max, maxDoc);
    size_t firstWindowLead = std::min(splitIndex, scorers.size() - 1);
    int32_t end = PostingsReader::END;
    for (size_t i = firstWindowLead; i < scorers.size(); i++) {
      auto* scorer = scorers[(size_t) windowOrder[i]];
      if (scorer->docId() >= max) continue;
      int32_t target = std::max(scorer->docId(), start);
      int32_t upTo = scorer->advanceShallowForSetup(target);
      if (upTo != PostingsReader::END) {
        end = std::min(end, upTo >= PostingsReader::END - 1 ? PostingsReader::END : upTo + 1);
      }
    }

    if (scorers.size() - firstWindowLead > 1) {
      int64_t threshold = numOuterWindows * 32LL * (int64_t) scorers.size();
      if (numCandidates < threshold) {
        minWindowSize = std::min(minWindowSize << 1, kWindowSize);
      } else {
        minWindowSize = 1;
      }
      int32_t minWindowEnd = start + std::min(minWindowSize, max - start);
      end = std::max(end, minWindowEnd);
    }

    end = std::min(std::min(end, max), maxDoc);
    if (end <= start) {
      end = start + std::min(kWindowSize, max - start);
    }
    return end;
  }

  void setupOuterWindow(int32_t start, int32_t max) {
    skipCount(SkipStats::maxScoreOuterWindows);
    outerWindowStart = start;
    outerWindowEnd = computeOuterWindowMax(start, max);
    for (;;) {
      updateMaxWindowScores(start, outerWindowEnd);
      partitionWindow();
      int32_t nextEnd = computeOuterWindowMax(start, max);
      if (nextEnd >= outerWindowEnd) {
        break;
      }
      outerWindowEnd = nextEnd;
      skipCount(SkipStats::maxScoreOuterWindowRefines);
    }
    outerWindowReady = true;
    numOuterWindows++;
  }

  void setupWindow(int32_t start, int32_t max) {
    if (!outerWindowReady || start < outerWindowStart || start >= outerWindowEnd) {
      setupOuterWindow(start, max);
    }
    setWindowBounds(start, std::min(outerWindowEnd, max));
    skipCount(SkipStats::maxScoreInnerWindows);
  }

  int32_t consumeOuterWindow(ScoreWindow& out, int32_t max) {
    windowEnd = std::min(outerWindowEnd, max);
    out.min = windowStart;
    out.max = windowEnd;
    out.size = 0;
    return windowEnd == max ? PostingsReader::END : windowEnd;
  }

  bool positionEssentialScorers(int32_t& top1, int32_t& top2, int32_t& top1Index) {
    top1 = PostingsReader::END;
    top2 = PostingsReader::END;
    top1Index = -1;
    for (size_t i = splitIndex; i < scorers.size(); i++) {
      int32_t scorerIndex = windowOrder[i];
      auto* scorer = scorers[(size_t) scorerIndex];
      int32_t doc = scorer->docId();
      if (doc < windowStart) {
        doc = scorer->advance(windowStart);
      }
      if (doc == PostingsReader::END) {
        continue;
      }
      if (doc < top1) {
        top2 = top1;
        top1 = doc;
        top1Index = scorerIndex;
      } else if (doc < top2) {
        top2 = doc;
      }
    }
    return top1Index >= 0;
  }

  void anchorWindowAt(int32_t top1, int32_t max) {
    if (top1 <= windowStart) {
      return;
    }
    setWindowBounds(top1, std::min(outerWindowEnd, max));
    skipCount(SkipStats::maxScoreAnchorJumps);
  }

  std::span<Query::Scorer*> prepareRequiredScorers() {
    assert(exactUniformConstant);
    assert(firstRequired < splitIndex);
    size_t count = 0;
    for (size_t s = firstRequired; s < scorers.size(); s++) {
      int32_t scorerIndex = windowOrder[s];
      Query::Scorer* scorer = scorers[(size_t) scorerIndex];
      int64_t cost = clauseCosts.empty() ? 0 : clauseCosts[(size_t) scorerIndex];
      size_t insert = count;
      while (insert > 0 && cost < requiredScorerCosts[insert - 1]) {
        requiredScorers[insert] = requiredScorers[insert - 1];
        requiredScorerCosts[insert] = requiredScorerCosts[insert - 1];
        insert--;
      }
      requiredScorers[insert] = scorer;
      requiredScorerCosts[insert] = cost;
      count++;
    }
    return requiredScorers.first(count);
  }

  int32_t seekRequiredIntersection(std::span<Query::Scorer*> required,
                                   int32_t target) {
    assert(required.size() >= 2);
    for (;;) {
      Query::Scorer* lead = required[0];
      int32_t leadDoc = lead->docId();
      if (leadDoc < target) {
        leadDoc = lead->advance(target);
        skipCount(SkipStats::maxScoreRequiredIntersectionLeapfrogAdvances);
      }
      if (leadDoc == PostingsReader::END) {
        return leadDoc;
      }

      bool restart = false;
      for (size_t i = 1; i < required.size(); i++) {
        Query::Scorer* scorer = required[i];
        int32_t doc = scorer->docId();
        if (doc < leadDoc) {
          doc = scorer->advance(leadDoc);
          skipCount(SkipStats::maxScoreRequiredIntersectionLeapfrogAdvances);
        }
        if (doc == PostingsReader::END) {
          return doc;
        }
        if (doc > leadDoc) {
          target = doc;
          restart = true;
          break;
        }
      }
      if (!restart) {
        return leadDoc;
      }
    }
  }

  void clearWindowBits() {
    std::fill(windowBits.begin(), windowBits.end(), 0);
  }

  void prepareExclusionWindow() {
    if (exclusionScorers.empty()) {
      return;
    }
    // This is intentionally not a WindowFilter complement. Exclusions are
    // sparse OR bits consumed with AND-NOT at candidate formation.
    assert(windowEnd >= windowStart);
    assert(windowEnd - windowStart <= kWindowSize);
    std::fill(exclusionBits.begin(), exclusionBits.end(), 0);
    skipCount(SkipStats::bulkExclusionWindows);
    for (Query::Scorer* scorer : exclusionScorers) {
      scorer->fillWindowBits(exclusionBits, windowStart, windowEnd);
      skipCount(SkipStats::bulkExclusionFills);
    }
  }

  bool isExcluded(int32_t doc) const {
    if (exclusionBits.empty()) {
      return false;
    }
    assert(doc >= windowStart && doc < windowEnd);
    int32_t index = doc - windowStart;
    return (exclusionBits[(size_t) (index >> 6)]
            & (1ULL << (index & 63))) != 0;
  }

  void removeExcludedWindowBits(std::span<uint64_t> bits) const {
    if (exclusionBits.empty()) {
      return;
    }
    assert(bits.size() == exclusionBits.size());
    for (size_t word = 0; word < bits.size(); word++) {
      bits[word] &= ~exclusionBits[word];
    }
  }

  static void clearCountBits(std::span<uint64_t> bits) {
    std::fill(bits.begin(), bits.end(), 0);
  }

  int32_t nextDisjunctionCountIdentityDoc(int32_t target) {
    int32_t next = PostingsReader::END;
    for (auto* scorer : disjCountIdentityOthers) {
      int32_t doc = scorer->docId();
      if (doc < target) {
        // Docs-only: the window loop also fills these scorers' bits, which
        // switches their enums to docs-only consumption; a scored advance
        // may not follow that.
        doc = scorer->advanceDocOnly(target);
      }
      next = std::min(next, doc);
    }
    return next;
  }

  int32_t countDisjunctionIdentity(int64_t& count) {
    skipCount(SkipStats::disjCountIdentityEngagements);
    count += disjCountIdentityLargestDf;

    int32_t cursor = 0;
    while (cursor < maxDoc) {
      int32_t windowBase = nextDisjunctionCountIdentityDoc(cursor);
      if (windowBase == PostingsReader::END) {
        break;
      }
      int32_t requestedEnd = windowBase + kWindowSize;
      if (requestedEnd < windowBase) {
        requestedEnd = maxDoc;
      }
      int32_t identityWindowEnd = std::min(requestedEnd, maxDoc);

      clearWindowBits();
      for (auto* scorer : disjCountIdentityOthers) {
        scorer->fillWindowBits(windowBits, windowBase, identityWindowEnd);
      }

      int32_t candidates = 0;
      int32_t innerSize = identityWindowEnd - windowBase;
      for (int32_t word = 0; word < kWindowWords; word++) {
        uint64_t bits = windowBits[(size_t) word];
        while (bits != 0) {
          int32_t bit = (int32_t) std::countr_zero(bits);
          int32_t index = (word << 6) + bit;
          if (index >= innerSize) {
            break;
          }
          outDocs[(size_t) candidates++] = windowBase + index;
          bits &= bits - 1;
        }
      }

      std::fill_n(outScores.data(), candidates, 0.0f);
      int32_t members = disjCountIdentityLargest->applyToCandidates(
          outDocs.data(), outScores.data(), candidates, true);
      count += candidates - members;
      cursor = identityWindowEnd;
    }
    return PostingsReader::END;
  }

  void fillDisjConjCountBits() {
    clearWindowBits();
    for (auto& clause : countClauses) {
      if (clause.terms.size() == 1) {
        clause.terms[0]->fillWindowBits(windowBits, windowStart, windowEnd);
        continue;
      }

      clearCountBits(countClauseBits);
      clause.terms[0]->fillWindowBits(countClauseBits, windowStart, windowEnd);
      for (size_t term = 1; term < clause.terms.size(); term++) {
        clearCountBits(countTermBits);
        clause.terms[term]->fillWindowBits(countTermBits, windowStart, windowEnd);
        for (size_t word = 0; word < countClauseBits.size(); word++) {
          countClauseBits[word] &= countTermBits[word];
        }
      }
      for (size_t word = 0; word < windowBits.size(); word++) {
        windowBits[word] |= countClauseBits[word];
      }
    }
  }

  bool prepareExhaustiveWindow(DocSet* filter, int32_t min, int32_t max) {
    setDomainWindow(filter, min, max);
    if (windowFilter != nullptr
        && !windowFilter->prepare(windowStart, windowEnd)) {
      return false;
    }
    prepareExclusionWindow();
    return true;
  }

  bool fillDisjConjWindowBits(DocSet* filter, int32_t min, int32_t max) {
    if (!prepareExhaustiveWindow(filter, min, max)) {
      return false;
    }
    skipCount(SkipStats::disjConjGroupCountWindows);
    fillDisjConjCountBits();
    domain.intersect(filter, windowBits, windowStart, windowEnd);
    if (windowFilter != nullptr) {
      windowFilter->intersect(windowBits, windowStart);
    }
    removeExcludedWindowBits(windowBits);
    return true;
  }

  bool fillPlainWindowBits(DocSet* filter, int32_t min, int32_t max) {
    if (!prepareExhaustiveWindow(filter, min, max)) {
      return false;
    }
    clearWindowBits();
    for (size_t i = 0; i < scorers.size(); i++) {
      scorers[i]->fillWindowBits(windowBits, windowStart, windowEnd);
    }
    domain.intersect(filter, windowBits, windowStart, windowEnd);
    if (windowFilter != nullptr) {
      windowFilter->intersect(windowBits, windowStart);
    }
    removeExcludedWindowBits(windowBits);
    return true;
  }

  // Work for each window is out of line and work for each doc inline: a loop then
  // has the registers to itself, whatever the compiler makes of the rest.
  LUXIR_NOINLINE bool fillExhaustiveWindowBits(DocSet* filter, int32_t min, int32_t max) {
    if (disjConjCountPath) {
      return fillDisjConjWindowBits(filter, min, max);
    }
    return fillPlainWindowBits(filter, min, max);
  }

  LUXIR_NOINLINE void emitWindowBits(ScoreWindow& out) {
    int32_t innerSize = windowEnd - windowStart;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        out.docs[(size_t) out.size] = windowStart + index;
        out.size++;
        bits &= bits - 1;
      }
    }
  }

  void setWindowBit(int32_t index) {
    windowBits[(size_t) (index >> 6)] |= 1ULL << (index & 63);
  }

  // The cost is that of the clauses the fill streams. A common clause that is
  // not essential adds nothing to the row, so it must not count toward it.
  bool useDenseFill(int64_t filledClauseCost) const {
    return filledClauseCost >= maxDoc / kDenseFillMaxWindowsPerPosting;
  }

  // Unfiltered accumulation of the essential clauses, or of every clause, into
  // a zeroed row: no first-touch branch, which is unpredictable while clauses
  // overlap. 0 + score == score and the clause order is unchanged, so the sums
  // match addWindowScore bit for bit (but for a -0 score, which becomes +0).
  void fillDense(bool allClauses) {
    std::fill_n(windowScores.data(), windowEnd - windowStart, 0.0f);
    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    for (size_t i = scorers.size(); i-- > 0; ) {
      if (!allClauses && !isEssential[i]) {
        continue;
      }
      auto* scorer = scorers[i];
      if (scorer->docId() < windowStart) {
        scorer->advance(windowStart);
      }
      int32_t n;
      while ((n = scorer->fillScoreBlock(blockDocs, blockScores,
                                         Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
        for (int32_t j = 0; j < n; j++) {
          int32_t index = blockDocs[j] - windowStart;
          windowScores[(size_t) index] += blockScores[j];
          setWindowBit(index);
        }
      }
    }
  }

  LUXIR_INLINE void addWindowScore(int32_t index, float score) {
    uint64_t& word = windowBits[(size_t) (index >> 6)];
    uint64_t mask = 1ULL << (index & 63);
    if ((word & mask) == 0) {
      word |= mask;
      windowScores[(size_t) index] = score;
    } else {
      windowScores[(size_t) index] += score;
    }
  }

  // What a prepared window accepts. The fill loops copy it, so that their
  // writes do not force a reload for each posting.
  struct Acceptance {
    DomainWindow::Mask domain;
    DomainWindow::Mask filter;
    DomainWindow::Mask excluded;
    bool all;

    LUXIR_INLINE bool get(int32_t doc) const {
      return all || (domain.get(doc) && filter.get(doc)
                     && (excluded.acceptsAll() || !excluded.get(doc)));
    }
  };

  Acceptance acceptance() const {
    auto filter = windowFilter == nullptr ? DomainWindow::Mask{} : windowFilter->mask();
    DomainWindow::Mask excluded{exclusionBits, windowStart};
    return {domainMask, filter, excluded,
            domainMask.acceptsAll() && filter.acceptsAll() && excluded.acceptsAll()};
  }

  bool verifyMatch(Query::Scorer* scorer, int32_t doc) const {
    unused(scorer, doc);
    // Reserved for two-phase: approximation hits will call matches() here.
    return true;
  }

  bool shouldDriveFromDomain(DocSet* filter) {
    if (disableBulkDomainDriveForTests || filter == nullptr) {
      return false;
    }
    int64_t card = (int64_t) filter->card();
    if (card == 0 || aggregateClauseCost <= 0) {
      return false;
    }
    int64_t weight = filter->type == DocSet::BITSET ? W_BITSET : W_ARRAY;
    int64_t nClauses = (int64_t) scorers.size();
    if (nClauses <= 0 || nClauses > std::numeric_limits<int64_t>::max() / weight) {
      return false;
    }
    // Drive cost is roughly card*nClauses scalar advances. Stream cost is
    // roughly sum(clause.cost()) vectorized decodes.
    return card <= (aggregateClauseCost - 1) / (nClauses * weight);
  }

  // Cap an anchored window to one L1 block without overflowing at segment end.
  void setWindowBounds(int32_t start, int32_t max) {
    assert(start <= max && max <= maxDoc);
    windowStart = start;
    windowEnd = start + std::min(kWindowSize, max - start);
  }

  void setDomainWindow(DocSet* filter, int32_t start, int32_t max) {
    setWindowBounds(start, max);
    windowEnd = domain.end(filter, windowStart, windowEnd);
  }

  // The whole range, when nothing but the clauses is asked about its docs.
  void setDomainCountWindow(DocSet* filter, int32_t start, int32_t max) {
    if (windowFilter != nullptr || !exclusionScorers.empty()) return setDomainWindow(filter, start, max);
    windowStart = start;
    windowEnd = domain.end(filter, start, max);
  }

  LUXIR_INLINE bool scoreDomainDoc(int32_t doc, float& score) {
    float sum = 0.0f;
    bool matched = false;
    for (size_t i = scorers.size(); i-- > 0; ) {
      auto* scorer = scorers[i];
      if (scorer->docId() < doc) {
        scorer->advance(doc);
      }
      if (scorer->docId() == doc && verifyMatch(scorer, doc)) {
        sum += scorer->score();
        matched = true;
      }
    }
    score = sum;
    return matched;
  }

  LUXIR_INLINE void collectDomainDoc(ScoreWindow& out, int32_t doc) {
    float score = 0.0f;
    if (!scoreDomainDoc(doc, score)) {
      return;
    }
    if (score >= minCompetitiveScore) {
      assert(out.size < kWindowSize);
      out.docs[(size_t) out.size] = doc;
      out.scores[(size_t) out.size] = score;
      out.size++;
    }
  }

  // Visit every domain doc in the current window in order.
  template <typename PerDoc>
  void forEachDomainDoc(DocSet* filter, PerDoc&& perDoc) {
    if (filter->type == DocSet::ARRAY) {
      for (int32_t doc : domain.arrayDocs()) {
        if ((windowFilter == nullptr || windowFilter->accepts(doc))
            && !isExcluded(doc)) {
          perDoc(doc);
        }
      }
      return;
    }

    assert(filter->type == DocSet::BITSET);
    const FixedBitSet& bits = ((BitDocSet*) filter)->bits();
    int32_t doc = windowStart - 1;
    while (doc + 1 < windowEnd) {
      doc = bits.nextSetBit(doc + 1, windowEnd);
      if (doc >= windowEnd) {
        break;
      }
      if ((windowFilter == nullptr || windowFilter->accepts(doc))
          && !isExcluded(doc)) {
        perDoc(doc);
      }
    }
  }

  LUXIR_NOINLINE void fillDomainDrivenCandidates(ScoreWindow& out, DocSet* filter) {
    prepareOutputWindow(out);
    forEachDomainDoc(filter, [&](int32_t doc) LUXIR_INLINE { collectDomainDoc(out, doc); });
  }

  // Membership-only variant of scoreDomainDoc: stops at the first matching
  // clause instead of advancing and scoring all of them.
  LUXIR_INLINE bool matchesAnyClause(int32_t doc) {
    for (size_t i = 0; i < scorers.size(); i++) {
      auto* scorer = scorers[i];
      if (scorer->advanceWindow(doc, doc + 1) == doc) {
        return true;
      }
    }
    return false;
  }

  LUXIR_NOINLINE void matchDomainDocs(ScoreWindow& out, DocSet* filter) {
    forEachDomainDoc(filter, [&](int32_t doc) LUXIR_INLINE {
      if (matchesAnyClause(doc)) {
        assert(out.size < kWindowSize);
        out.docs[(size_t) out.size++] = doc;
      }
    });
  }

  LUXIR_NOINLINE void countDomainDocs(int64_t& count, DocSetBuilder* domainOut, DocSet* filter) {
    forEachDomainDoc(filter, [&](int32_t doc) LUXIR_INLINE {
      if (matchesAnyClause(doc)) {
        count++;
        if (domainOut != nullptr) domainOut->add(doc);
      }
    });
  }

  // Essential clauses drive via the block-fill API rather than per-doc
  // next()/score(): whole decoded blocks land at once and text terms score
  // through the vectorized flat-norms kernel, which matches the scalar clause
  // score bit for bit (BM25Scorer::scoreBlock), so a window's sums are the
  // canonical ones when its clauses are added in canonical order.
  // No clause-level threshold is ever pushed by this bulk scorer, so the
  // block fills below cannot skip docs.
  LUXIR_NOINLINE void fillEssentialCandidates() {
    clearWindowBits();
    const auto accepted = acceptance();
    // Filtered fills can reject nearly every posting before it reaches the
    // row, so only windows that accept every doc take the zeroed-row path.
    if (accepted.all && useDenseFill(essentialClauseCost)) {
      fillDense(false);
      return;
    }
    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    for (size_t i = scorers.size(); i-- > 0; ) {
      if (!isEssential[i]) {
        continue;
      }
      auto* scorer = scorers[i];
      if (scorer->docId() < windowStart) {
        scorer->advance(windowStart);
      }
      int32_t n;
      while ((n = scorer->fillScoreBlock(blockDocs, blockScores,
                                         Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
        for (int32_t j = 0; j < n; j++) {
          int32_t doc = blockDocs[j];
          if (accepted.get(doc)) {
            int32_t index = doc - windowStart;
            addWindowScore(index, blockScores[j]);
          }
        }
      }
    }
  }

  LUXIR_NOINLINE void fillBs1Candidates() {
    clearWindowBits();
    if (useDenseFill(aggregateClauseCost)) {
      fillDense(true);
      return;
    }
    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    for (size_t i = scorers.size(); i-- > 0; ) {
      auto* scorer = scorers[i];
      int32_t doc = scorer->docId();
      if (doc < windowStart) {
        scorer->advance(windowStart);
      }
      int32_t count = 0;
      while ((count = scorer->fillScoreBlock(
                  blockDocs, blockScores, Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
        for (int32_t j = 0; j < count; j++) {
          int32_t index = blockDocs[j] - windowStart;
          addWindowScore(index, blockScores[j]);
        }
      }
    }
  }

  void prepareOutputWindow(ScoreWindow& out) {
    out.min = windowStart;
    out.max = windowEnd;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;
  }

  bool prepareFilterWindow(ScoreWindow& out, DocSet* filter) {
    auto mask = domain.prepareMask(filter, domainMaskScratch, windowStart, windowEnd);
    if (!mask && sumOrderMatters()) {
      // Read it all the same: what the clauses have left decides the order.
      std::ranges::fill(domainMaskScratch, 0);
      mask = DomainWindow::Mask{domainMaskScratch, windowStart};
    }
    if (!mask || (windowFilter != nullptr
                  && !windowFilter->prepare(windowStart, windowEnd))) {
      prepareOutputWindow(out);
      return false;
    }
    domainMask = *mask;
    prepareExclusionWindow();
    return true;
  }

  // An empty window can be the first of many in a gap between members. Where
  // the next one starts decides which floor it sees, and so the order of sums.
  int32_t afterEmptyWindow(DocSet* filter, int32_t max) {
    int32_t next = windowEnd;
    if (sumOrderMatters()) return next >= max ? PostingsReader::END : next;
    if (windowFilter != nullptr) next = windowFilter->nextMember(next, max);
    if (filter != nullptr) next = domain.nextMember(*filter, next, max);
    return next >= max ? PostingsReader::END : next;
  }

  void recordBufferDrops(int32_t before, int32_t after) {
    if (SkipStats::enabled && after < before) {
      SkipStats::maxScoreBufferCompactions += (int64_t) (before - after);
    }
  }

  float cachedCompetitiveThreshold(size_t sweepLevel) {
    bool refresh = compactThresholdReady[sweepLevel];
    if (!refresh || compactThresholdMcs[sweepLevel] != minCompetitiveScore) {
      if (exactUniformConstant) {
        compactThresholds[sweepLevel] = constantCompetitiveThreshold(
            nonEssentialPrefixConstantCounts[sweepLevel]);
      } else {
        // A stale threshold from a lower mcs in this partition is the ideal
        // bisection seed: the exact result moves at most a few ulps.
        compactThresholds[sweepLevel] =
            refresh
              ? competitiveScoreThreshold(minCompetitiveScore, scoreBoundFactor,
                                          nonEssentialPrefixMax[sweepLevel],
                                          (double) compactThresholds[sweepLevel])
              : competitiveScoreThreshold(minCompetitiveScore, scoreBoundFactor,
                                          nonEssentialPrefixMax[sweepLevel]);
      }
      if (refresh) {
        skipCount(SkipStats::maxScoreThresholdRefreshes);
      }
      compactThresholdMcs[sweepLevel] = minCompetitiveScore;
      compactThresholdReady[sweepLevel] = true;
    }
    return compactThresholds[sweepLevel];
  }

  int32_t compactCompetitive(ScoreWindow& out, size_t sweepLevel) {
    float threshold = cachedCompetitiveThreshold(sweepLevel);
    int32_t write = compactByScoreThreshold(out.docs.data(), out.scores.data(),
                                            out.size, threshold);
    if (SkipStats::enabled) {
      SkipStats::maxScoreCompactionInput += out.size;
      SkipStats::maxScoreCompactionKept += write;
      if (sweepLevel < SkipStats::MAX_SWEEP_LEVELS) {
        SkipStats::maxScoreCompactionInputByLevel[sweepLevel] += out.size;
        SkipStats::maxScoreCompactionKeptByLevel[sweepLevel] += write;
      }
    }
    recordBufferDrops(out.size, write);
    return write;
  }

  void finishCompetitive(ScoreWindow& out) {
    int32_t before = out.size;
    out.size = compactByScoreNotLessThanThreshold(out.docs.data(), out.scores.data(),
                                                  out.size, minCompetitiveScore);
    if (SkipStats::enabled && splitIndex > 0) {
      SkipStats::maxScoreFinalCompactionInput += before;
      SkipStats::maxScoreFinalCompactionKept += out.size;
    }
  }

  void applyNonEssentialSweeps(ScoreWindow& out, size_t sweepCount) {
    if (sweepCount > 0) {
      skipCount(SkipStats::maxScoreSweepWindows);
      if (SkipStats::enabled) {
        SkipStats::maxScoreSweepCalls += 1;
        SkipStats::maxScoreSweepEntryCandidates += out.size;
      }
    }
    // The buffer is sorted and already contains only accepted essential
    // candidates. Sweeping one non-essential clause at a time keeps each child
    // scorer monotone through the window; compactCompetitive runs before each
    // sweep and guarantees every removed doc cannot reach theta even if all
    // remaining unswept clauses hit their window maxima.
    for (size_t s = sweepCount; s-- > 0; ) {
      out.size = compactCompetitive(out, s);
      if (out.size == 0) {
        return;
      }
      bool required = s >= firstRequired;
      if (required) {
        skipCount(SkipStats::maxScoreRequiredSweeps);
      }
      int32_t before = out.size;
      auto* scorer = scorers[(size_t) windowOrder[s]];
      const int64_t advancesBefore = SkipStats::applyToCandidatesAdvances;
      const int64_t matchesBefore = SkipStats::applyToCandidatesMatches;
      if (SkipStats::enabled) {
        SkipStats::maxScoreProbeCandidates += out.size;
        if (required) {
          SkipStats::maxScoreRequiredProbeCandidates += out.size;
        } else {
          SkipStats::maxScoreOptionalProbeCandidates += out.size;
        }
        if (s < SkipStats::MAX_SWEEP_LEVELS) {
          SkipStats::maxScoreProbeCandidatesByLevel[s] += out.size;
        }
      }
      out.size = scorer->applyToCandidates(out.docs.data(), out.scores.data(),
                                           out.size, required);
      if (SkipStats::enabled) {
        const int64_t advances = SkipStats::applyToCandidatesAdvances - advancesBefore;
        const int64_t matches = SkipStats::applyToCandidatesMatches - matchesBefore;
        if (required) {
          SkipStats::maxScoreRequiredMatches += matches;
        } else {
          SkipStats::maxScoreOptionalMatches += matches;
        }
        if (s < SkipStats::MAX_SWEEP_LEVELS) {
          SkipStats::maxScoreAdvancesByLevel[s] += advances;
          SkipStats::maxScoreMatchesByLevel[s] += matches;
        }
      }
      if (required) {
        recordBufferDrops(before, out.size);
      }
    }
    finishCompetitive(out);
  }

  void applyNonEssentialSweeps(ScoreWindow& out) {
    applyNonEssentialSweeps(out, splitIndex);
  }

  LUXIR_NOINLINE void fillRequiredIntersectionCandidates(
      ScoreWindow& out, std::span<Query::Scorer*> required) {
    assert(exactUniformConstant);
    assert(firstRequired < splitIndex);
    assert(required.size() == scorers.size() - firstRequired);
    prepareOutputWindow(out);
    skipCount(SkipStats::maxScoreRequiredIntersectionWindows);
    int32_t card = requiredIntersection.prepareScored(required, windowStart, windowEnd);
    skipCount(SkipStats::maxScoreRequiredIntersectionBitsetWindows);
    if (card == 0) {
      return;
    }

    float requiredScore = constantTotals[required.size()];
    int32_t innerSize = windowEnd - windowStart;
    const auto accepted = acceptance();
    auto bits = requiredIntersection.bits();
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t wordBits = bits[(size_t) word];
      while (wordBits != 0) {
        int32_t bit = (int32_t) std::countr_zero(wordBits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        int32_t doc = windowStart + index;
        if (accepted.get(doc)) {
          out.docs[(size_t) out.size] = doc;
          out.scores[(size_t) out.size] = requiredScore;
          out.size++;
        }
        wordBits &= wordBits - 1;
      }
    }
    if (SkipStats::enabled) {
      SkipStats::maxScoreRequiredIntersectionDocs += out.size;
    }
    applyNonEssentialSweeps(out, firstRequired);
  }

  LUXIR_NOINLINE void finalizeCandidates(ScoreWindow& out) {
    prepareOutputWindow(out);

    int32_t innerSize = windowEnd - windowStart;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        int32_t doc = windowStart + index;
        out.docs[(size_t) out.size] = doc;
        out.scores[(size_t) out.size] = windowScores[(size_t) index];
        out.size++;
        bits &= bits - 1;
      }
    }
    applyNonEssentialSweeps(out);
  }

  // With one essential clause each candidate surfaces exactly once, so its
  // blocks stream straight to the candidate buffer with no bitset/score-row
  // accumulation pass. The non-essential side is still swept clause-at-a-time
  // over the whole buffer rather than probed per candidate.
  LUXIR_NOINLINE void fillSingleEssentialCandidates(ScoreWindow& out, int32_t essentialIdx) {
    prepareOutputWindow(out);
    auto* scorer = scorers[(size_t) essentialIdx];
    if (scorer->docId() < windowStart) {
      scorer->advance(windowStart);
    }

    const auto accepted = acceptance();
    if (accepted.all) {
      int32_t n;
      while ((n = scorer->fillScoreBlock(out.docs.data() + out.size,
                                         out.scores.data() + out.size,
                                         kWindowSize - out.size, windowEnd)) > 0) {
        skipCount(SkipStats::maxScoreDirectFills);
        out.size += n;
        assert(out.size <= kWindowSize);
      }
      applyNonEssentialSweeps(out);
      return;
    }

    int32_t blockDocs[Postings::DOCS_BLOCK_SIZE];
    float blockScores[Postings::DOCS_BLOCK_SIZE];
    int32_t n;
    while ((n = scorer->fillScoreBlock(blockDocs, blockScores,
                                       Postings::DOCS_BLOCK_SIZE, windowEnd)) > 0) {
      for (int32_t j = 0; j < n; j++) {
        int32_t doc = blockDocs[j];
        if (!accepted.get(doc)) {
          continue;
        }
        assert(out.size < kWindowSize);
        out.docs[(size_t) out.size] = doc;
        out.scores[(size_t) out.size] = blockScores[j];
        out.size++;
      }
    }
    applyNonEssentialSweeps(out);
  }

  LUXIR_NOINLINE void finalizeBs1Candidates(ScoreWindow& out) {
    prepareOutputWindow(out);
    const auto accepted = acceptance();

    int32_t innerSize = windowEnd - windowStart;
    for (int32_t word = 0; word < kWindowWords; word++) {
      uint64_t bits = windowBits[(size_t) word];
      while (bits != 0) {
        int32_t bit = (int32_t) std::countr_zero(bits);
        int32_t index = (word << 6) + bit;
        if (index >= innerSize) {
          break;
        }
        int32_t doc = windowStart + index;
        // Shared-row fill defers filter membership to one check per candidate.
        // Selective filters may accumulate rejected docs, but this mode is
        // restricted to dense, all-essential windows.
        if (accepted.get(doc)) {
          float score = windowScores[(size_t) index];
          if (score >= minCompetitiveScore) {
            out.docs[(size_t) out.size] = doc;
            out.scores[(size_t) out.size] = score;
            out.size++;
          }
        }
        bits &= bits - 1;
      }
    }
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : scorers) scorer->prepareMembership();
    for (auto* scorer : exclusionScorers) scorer->prepareMembership();
    if (windowFilter != nullptr) windowFilter->prepareMembership();
  }

  [[gnu::cold]] void reposition(int32_t target) override {
    unused(target);
    assert(target >= 0 && target <= maxDoc);
    for (auto* scorer : scorers) scorer->reset();
    for (auto* scorer : exclusionScorers) scorer->reset();
    if (windowFilter != nullptr) windowFilter->reset();
    domain = {};
    domainMask = {};
    windowStart = windowEnd = outerWindowStart = outerWindowEnd = 0;
    outerWindowReady = false;
    splitIndex = firstRequired = 0;
    minWindowSize = 1;
    minCompetitiveScore = std::numeric_limits<float>::lowest();
    nextPartitionMcs = std::numeric_limits<float>::infinity();
    std::fill(compactThresholdReady.begin(), compactThresholdReady.end(), false);
    for (size_t i = 0; i < windowOrder.size(); i++) windowOrder[i] = (int32_t) i;
    disjCountIdentityLargest = nullptr;
    if (disjCountIdentityLargestDf > 0) {
      // Admission requires the largest df to dominate all the others, so
      // it identifies exactly one retained child. Recover it on this cold
      // path instead of growing every bulk product with a saved pointer.
      for (size_t i = 0; i < clauseCosts.size(); i++) {
        if (clauseCosts[i] == disjCountIdentityLargestDf) {
          assert(disjCountIdentityLargest == nullptr);
          disjCountIdentityLargest =
              static_cast<TermQuery::Scorer*>(scorers[i]);
        }
      }
      assert(disjCountIdentityLargest != nullptr);
    }
  }

  std::span<Query::Scorer*> clauseScorersForTests() const { return scorers; }

  // The passed in span of scorers will be modified (rearranged).
  MaxScoreBulkScorer(luxir::MemPool& pool, std::span<Query::Scorer*> scorers,
                     std::span<int64_t> clauseCosts,
                     std::span<Query::Scorer*> exclusionScorers,
                     int32_t maxDoc, int64_t aggregateClauseCost,
                     bool enableDisjConjCount,
                     bool enableDisjunctionCountIdentity,
                     size_t identityLargestIndex,
                     bool uniformConstantCandidate,
                     std::span<const uint8_t> floorPays = {})
          : scorers(scorers),
            clauseCosts(clauseCosts),
            clauseMax(pool.make_arr<float>(scorers.size()), scorers.size()),
            windowMax(pool.make_arr<float>(scorers.size()), scorers.size()),
            windowOrder(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            isEssential(pool.make_arr<bool>(scorers.size()), scorers.size()),
            nonEssentialPrefixMax(pool.make_arr<double>(scorers.size()), scorers.size()),
            compactThresholds(pool.make_arr<float>(scorers.size()), scorers.size()),
            compactThresholdMcs(pool.make_arr<float>(scorers.size()), scorers.size()),
            compactThresholdReady(pool.make_arr<bool>(scorers.size()), scorers.size()),
            windowBits(pool.make_arr<uint64_t>((size_t) kWindowWords), (size_t) kWindowWords),
            windowScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
            outDocs(pool.make_arr<int32_t>((size_t) kWindowSize), (size_t) kWindowSize),
            outScores(pool.make_arr<float>((size_t) kWindowSize), (size_t) kWindowSize),
            exclusionScorers(exclusionScorers),
            exclusionBits(
                exclusionScorers.empty()
                  ? std::span<uint64_t>{}
                  : pool.make_span<uint64_t>((size_t) kWindowWords)),
            maxDoc(maxDoc),
            aggregateClauseCost(aggregateClauseCost) {
    assert(clauseCosts.empty() || scorers.size() == clauseCosts.size());
    scoreBoundFactor = 1.0 + (double) scorers.size() * 0x1p-24;
    if (uniformConstantCandidate && !scorers.empty()) {
      auto contribution = scorers[0]->constantContribution();
      exactUniformConstant = contribution.has_value()
        && std::isfinite(*contribution) && *contribution >= 0.0f;
      for (size_t i = 1; exactUniformConstant && i < scorers.size(); i++) {
        auto next = scorers[i]->constantContribution();
        exactUniformConstant = next.has_value() && *next == *contribution;
      }
      if (exactUniformConstant) {
        uniformConstant = *contribution;
        nonEssentialPrefixConstantCounts = pool.make_span<size_t>(scorers.size());
        constantTotals = pool.make_span<float>(scorers.size() + 1);
        requiredScorers = pool.make_span<Query::Scorer*>(scorers.size());
        requiredScorerCosts = pool.make_span<int64_t>(scorers.size());
        requiredIntersection.initialize(pool);
        constantTotals[0] = 0.0f;
        for (size_t i = 1; i < constantTotals.size(); i++) {
          constantTotals[i] = constantTotals[i - 1] + uniformConstant;
        }
      }
    }
    for (size_t i = 0; i < scorers.size(); i++) {
      clauseMax[i] = optionalUpperBound(
          scorers[i]->getMaxScoreForSetup(PostingsReader::END));
    }
    FloatSumBound total;
    exactSums = true;
    for (size_t i = 0; exactSums && i < scorers.size(); i++) {
      auto constant = scorers[i]->constantContribution();
      exactSums = constant.has_value() && *constant >= 0.0f && *constant == clauseMax[i];
      total.add(clauseMax[i], true);
    }
    exactSums = exactSums && total.isExact();
    if (exactSums) scoreBoundFactor = 1.0;
    clauseFloors = makeClauseFloorTargets(pool, scorers, clauseMax, floorPays);
    sortByClauseMax();
    for (size_t i = 0; i < scorers.size(); i++) {
      windowOrder[i] = (int32_t) i;
    }
    configureDisjConjCount(pool, enableDisjConjCount);
    configureDisjunctionCountIdentity(
        pool, enableDisjunctionCountIdentity, identityLargestIndex);
  }

  bool supportsMatchWindows() const override {
    return true;
  }

  // The canonical score of a pure disjunction adds the matched clause scores
  // from the last of `scorers` (the largest global bound) down to the first.
  // An exhaustive window adds them in that order, and so does a pruned window
  // whose non-essential clauses are the leading ones: its essential sums come
  // first and its sweeps run from the last non-essential clause down.
  // The candidates have passed the exclusions already.
  bool supportsExactCandidateScoring() const override {
    return requiredScorers.empty();
  }

  bool scoresInAnyOrder() const override {
    return exactUniformConstant || exactSums;
  }

  // Two orders of up to 128 nonnegative addends differ by less than 2^-16 of
  // the sum, the margin within which such a ranking scores again.
  void allowAnySumOrder() override {
    anySumOrder = supportsExactCandidateScoring() && scorers.size() <= 128
        && std::ranges::all_of(scorers, [](Query::Scorer* scorer) {
             return scorer->getScoreBounds(PostingsReader::END).lo >= 0.0f;
           });
  }

  bool sumOrderMatters() const { return !anySumOrder && !scoresInAnyOrder(); }

  void scoreCandidatesExact(std::span<int32_t> docs,
                            std::span<float> scores) override {
    assert(docs.size() == scores.size());
    assert(supportsExactCandidateScoring());
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (size_t i = scorers.size(); i-- > 0; ) {
      scorers[i]->applyToCandidates(
          docs.data(), scores.data(), (int32_t) docs.size(), false);
    }
  }

  // The window's sweeps visit `scorers` from splitIndex - 1 down to 0, after
  // the essential sums, which is the canonical order.
  bool nonEssentialAreLeadingClauses() const {
    for (size_t s = 0; s < splitIndex; s++) {
      if (windowOrder[s] != (int32_t) s) return false;
    }
    return true;
  }

  bool attachWindowFilter(WindowFilter* filter) override {
    assert(!filter->probes());
    if (filter->probes()) return false;
    assert(windowFilter == nullptr);
    windowFilter = filter;
    // The identity counts the full largest term without consulting the
    // filter. Attachment survives every traversal, unlike a per-call
    // domain's temporary fallback to ordinary enumeration.
    disjCountIdentityLargest = nullptr;
    disjCountIdentityLargestDf = 0;
    return true;
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max,
                          float minCompetitiveScore) override {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    auto* exact = windowFilter == nullptr ? nullptr : windowFilter->exactDocSet();
    if ((exact != nullptr && exact->card() == 0) || (filter != nullptr && filter->card() == 0)) {
      return PostingsReader::END;
    }
    if (minCompetitiveScore > this->minCompetitiveScore) {
      this->minCompetitiveScore = minCompetitiveScore;
      if (!clauseFloors.empty()) {
        forwardClauseFloors(clauseFloors, minCompetitiveScore, scorers.size() + 1);
      }
      bool insideOuterWindow = outerWindowReady && min >= outerWindowStart && min < outerWindowEnd;
      if (!insideOuterWindow || disablePartitionLatchForTests
          || minCompetitiveScore >= nextPartitionMcs) {
        if (insideOuterWindow && !disablePartitionLatchForTests) {
          skipCount(SkipStats::maxScorePartitionLatchBreaks);
        }
        outerWindowReady = false;
      } else {
        skipCount(SkipStats::maxScorePartitionLatchReuses);
      }
    }

    if (sumOrderMatters()) {
      min = domain.next(filter, min);
      if (min >= max) {
        return PostingsReader::END;
      }
    }
    // Driving from the domain adds in canonical order. Above this density
    // windows are faster, for a consumer that does not depend on the order.
    if (shouldDriveFromDomain(filter)
        && (sumOrderMatters()
            || filterDensityBelow(filter->card(), maxDoc, kMaskFilterDensityInverse))) {
      setDomainWindow(filter, min, max);
      domainDriveWindows++;
      if (!prepareFilterWindow(out, nullptr)) {
        return afterEmptyWindow(filter, max);
      }
      fillDomainDrivenCandidates(out, filter);
      out.canonicalScores = true;  // scoreDomainDoc adds in canonical order
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    setupWindow(min, max);
    out.canonicalScores = scoresInAnyOrder() || nonEssentialAreLeadingClauses();
    if (splitIndex < scorers.size() && useBs1ForWindow()) {
      if (!prepareFilterWindow(out, filter)) {
        return afterEmptyWindow(filter, max);
      }
      bs1Windows++;
      fillBs1Candidates();
      finalizeBs1Candidates(out);
    } else if (!disableWindowDispatchForTests && splitIndex == scorers.size()) {
      skipCount(SkipStats::maxScoreDeadOuterJumps);
      int32_t next = consumeOuterWindow(out, max);
      numCandidates += out.size;
      return next;
    } else if (splitIndex < scorers.size()) {
      if (!disableWindowDispatchForTests) {
        if (exactUniformConstant && firstRequired < splitIndex) {
          auto required = prepareRequiredScorers();
          int32_t common = seekRequiredIntersection(required, windowStart);
          if (common >= std::min(outerWindowEnd, max)) {
            int32_t next = consumeOuterWindow(out, max);
            numCandidates += out.size;
            return next;
          }
          anchorWindowAt(common, max);
          if (!prepareFilterWindow(out, filter)) {
            return afterEmptyWindow(filter, max);
          }
          fillRequiredIntersectionCandidates(out, required);
        } else {
          int32_t top1 = PostingsReader::END;
          int32_t top2 = PostingsReader::END;
          int32_t top1Index = -1;
          if (!positionEssentialScorers(top1, top2, top1Index)
              || top1 >= std::min(outerWindowEnd, max)) {
            int32_t next = consumeOuterWindow(out, max);
            numCandidates += out.size;
            return next;
          }
          anchorWindowAt(top1, max);
          bool singleEssential = scorers.size() - splitIndex == 1;
          if (!singleEssential) {
            if (top2 >= windowEnd) {
              singleEssential = true;
              skipCount(SkipStats::maxScoreTop2Conversions);
            } else if (top2 - kWindowSize / 2 >= top1) {
              windowEnd = top2;
              singleEssential = true;
              skipCount(SkipStats::maxScoreHalfWindowClips);
            }
          }
          if (!prepareFilterWindow(out, filter)) {
            return afterEmptyWindow(filter, max);
          }
          if (singleEssential) {
            fillSingleEssentialCandidates(out, top1Index);
          } else {
            fillEssentialCandidates();
            finalizeCandidates(out);
          }
        }
      } else if (scorers.size() - splitIndex == 1) {
        if (!prepareFilterWindow(out, filter)) {
          return afterEmptyWindow(filter, max);
        }
        fillSingleEssentialCandidates(out, windowOrder[splitIndex]);
      } else {
        if (!prepareFilterWindow(out, filter)) {
          return afterEmptyWindow(filter, max);
        }
        fillEssentialCandidates();
        finalizeCandidates(out);
      }
    } else {
      clearWindowBits();
      out.min = windowStart;
      out.max = windowEnd;
    }

    numCandidates += out.size;
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  int32_t matchNextWindow(ScoreWindow& out, DocSet* filter,
                          int32_t min, int32_t max) override {
    out.min = min;
    out.max = min;
    out.size = 0;
    out.docs = outDocs;
    out.scores = outScores;

    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }
    min = domain.next(filter, min);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (shouldDriveFromDomain(filter)) {
      setDomainWindow(filter, min, max);
      domainDriveWindows++;
      prepareOutputWindow(out);
      if (windowFilter != nullptr
          && !windowFilter->prepare(windowStart, windowEnd)) {
        return windowEnd >= max ? PostingsReader::END : windowEnd;
      }
      prepareExclusionWindow();
      matchDomainDocs(out, filter);
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }

    bool windowReady = fillExhaustiveWindowBits(filter, min, max);
    prepareOutputWindow(out);
    if (windowReady) {
      emitWindowBits(out);
    }
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  // Exhaustive window count: per-clause block drives OR into the window
  // bitset, then popcount. No score rows, no impact bookkeeping, no
  // candidate materialization - counting needs none of them. Only used for
  // count-only collection, where nothing ever raises a clause's competitive
  // threshold, so the block fills below cannot skip.
  int32_t countNextWindow(int64_t& count, DocSetBuilder* domainOut,
                          DocSet* filter, int32_t min, int32_t max) override {
    max = std::min(max, maxDoc);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (filter != nullptr && filter->card() == 0) {
      return PostingsReader::END;
    }
    if (disjCountIdentityLargest != nullptr
        && (filter != nullptr || domainOut != nullptr)) {
      if (filter != nullptr) {
        skipCount(SkipStats::disjCountIdentityFilterFallbacks);
      }
      if (domainOut != nullptr) {
        skipCount(SkipStats::disjCountIdentityDomainOutputFallbacks);
      }
      // The caller will resume this scorer window by window. Latch onto the
      // ordinary enumeration path so each fallback is counted once.
      disjCountIdentityLargest = nullptr;
    }
    if (disjCountIdentityLargest != nullptr
        && min == 0 && max == maxDoc) {
      return countDisjunctionIdentity(count);
    }
    if (domainOut != nullptr) {
      skipCount(SkipStats::bulkDomainWindowsFed);
    }
    min = domain.next(filter, min);
    if (min >= max) {
      return PostingsReader::END;
    }
    if (shouldDriveFromDomain(filter)) {
      setDomainCountWindow(filter, min, max);
      domainDriveWindows++;
      if (windowFilter != nullptr
          && !windowFilter->prepare(windowStart, windowEnd)) {
        return windowEnd >= max ? PostingsReader::END : windowEnd;
      }
      prepareExclusionWindow();
      countDomainDocs(count, domainOut, filter);
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    if (!fillExhaustiveWindowBits(filter, min, max)) {
      return windowEnd >= max ? PostingsReader::END : windowEnd;
    }
    int32_t wordCard = 0;
    for (size_t w = 0; w < windowBits.size(); w++) {
      wordCard += (int32_t) std::popcount(windowBits[w]);
    }
    if (domainOut != nullptr && wordCard != 0) {
      domainOut->addWindowWords(
          windowBits.data(), windowStart, windowEnd, wordCard);
    }
    count += wordCard;
    return windowEnd >= max ? PostingsReader::END : windowEnd;
  }

  int64_t bs1WindowCount() const {
    return bs1Windows;
  }

  int64_t domainDriveWindowCount() const {
    return domainDriveWindows;
  }

  float nextPartitionMcsForTests() const {
    return nextPartitionMcs;
  }

  int32_t outerWindowEndForTests() const {
    return outerWindowEnd;
  }

  bool usesCostAwareWindowOrderForTests() const {
    return scorers.size() >= kCostAwareOrderMinClauses;
  }
}; // MaxScoreBulkScorer


class BooleanQuery::MinShouldMatchWandScorer final : public Query::Scorer {
  std::span<Scorer*> scorers;
  std::span<float> clauseMax;
  std::span<int32_t> head;
  std::span<int32_t> tail;
  std::span<int32_t> lead;
  int32_t minMatch;
  int32_t headSize = 0;
  int32_t tailSize = 0;
  int32_t leadSize = 0;
  double tailMaxScore = 0.0;
  double leadMaxScore = 0.0;
  float minCompetitiveScore = std::numeric_limits<float>::lowest();
  int32_t docid = -1;
  float currentScore = 0.0f;
  bool scoreReady = false;
  int64_t visitedCandidates = 0;
  // Inflates the pivot's double max-sum so it is a true UPPER bound on the float
  // score() returned for a candidate.  score() is a sequential float accumulation
  // of matching clause scores, which can round above the exact double sum of the
  // per-clause maxima by up to ~(m-1) ULP for m clauses; comparing the exact sum
  // against theta could otherwise skip a doc whose score() rounds > theta.
  double scoreBoundFactor = 1.0;

  // True when no doc the (lead+tail) maxima could produce can be competitive,
  // accounting for score()'s float-summation rounding.  +inf maxima (non-impact
  // clauses) and theta == lowest() both make this false, so pruning never engages
  // there - the scorer degrades to exhaustive.
  bool maxScoreBelowThreshold(double maxSum) const {
    return maxSum * scoreBoundFactor < (double) minCompetitiveScore;
  }

  bool headLess(int32_t a, int32_t b) const {
    int32_t docA = scorers[(size_t) a]->docId();
    int32_t docB = scorers[(size_t) b]->docId();
    if (docA != docB) return docA > docB;
    return a > b;
  }

  bool tailLess(int32_t a, int32_t b) const {
    float maxA = clauseMax[(size_t) a];
    float maxB = clauseMax[(size_t) b];
    if (maxA != maxB) return maxA < maxB;
    return a > b;
  }

  bool tailGreater(int32_t a, int32_t b) const {
    float maxA = clauseMax[(size_t) a];
    float maxB = clauseMax[(size_t) b];
    if (maxA != maxB) return maxA > maxB;
    return a < b;
  }

  void heapifyTail() {
    auto comp = [this](int32_t a, int32_t b) { return tailLess(a, b); };
    std::make_heap(tail.begin(), tail.begin() + tailSize, comp);
  }

  void recomputeTailMaxScore() {
    double sum = 0.0;
    for (int32_t i = 0; i < tailSize; i++) {
      sum += (double) clauseMax[(size_t) tail[(size_t) i]];
    }
    tailMaxScore = sum;
  }

  void addHead(int32_t idx) {
    if (scorers[(size_t) idx]->docId() == PostingsReader::END) return;
    auto comp = [this](int32_t a, int32_t b) { return headLess(a, b); };
    head[(size_t) headSize++] = idx;
    std::push_heap(head.begin(), head.begin() + headSize, comp);
  }

  int32_t popHead() {
    auto comp = [this](int32_t a, int32_t b) { return headLess(a, b); };
    std::pop_heap(head.begin(), head.begin() + headSize, comp);
    return head[(size_t) --headSize];
  }

  void addTail(int32_t idx) {
    auto comp = [this](int32_t a, int32_t b) { return tailLess(a, b); };
    tail[(size_t) tailSize++] = idx;
    std::push_heap(tail.begin(), tail.begin() + tailSize, comp);
    tailMaxScore += (double) clauseMax[(size_t) idx];
  }

  int32_t popTail() {
    auto comp = [this](int32_t a, int32_t b) { return tailLess(a, b); };
    std::pop_heap(tail.begin(), tail.begin() + tailSize, comp);
    int32_t idx = tail[(size_t) --tailSize];
    recomputeTailMaxScore();
    return idx;
  }

  // Keep the tail unable to produce a competitive min-should-match hit by
  // itself. If adding idx would break that invariant, evict the highest-max
  // tail clause so it can be advanced into the head.
  int32_t insertTailWithOverflow(int32_t idx) {
    bool scorePrunable = maxScoreBelowThreshold(
        tailMaxScore + (double) clauseMax[(size_t) idx]);
    if (scorePrunable || tailSize + 1 < minMatch) {
      if (scorePrunable) {
        skipCount(SkipStats::wandAdvancePrunes);
      }
      addTail(idx);
      return -1;
    }
    if (tailSize == 0) {
      return idx;
    }

    int32_t top = tail[0];
    if (!tailGreater(top, idx)) {
      return idx;
    }
    tail[0] = idx;
    heapifyTail();
    recomputeTailMaxScore();
    return top;
  }

  void advanceToHead(int32_t idx, int32_t target) {
    auto* scorer = scorers[(size_t) idx];
    if (scorer->docId() < target) {
      scorer->advance(target);
    }
    addHead(idx);
  }

  void clearLead() {
    leadSize = 0;
    leadMaxScore = 0.0;
  }

  void addLead(int32_t idx) {
    lead[(size_t) leadSize++] = idx;
    leadMaxScore += (double) clauseMax[(size_t) idx];
  }

  void pushBackLeads(int32_t target) {
    for (int32_t i = 0; i < leadSize; i++) {
      int32_t evicted = insertTailWithOverflow(lead[(size_t) i]);
      if (evicted >= 0) {
        advanceToHead(evicted, target);
      }
    }
    clearLead();
  }

  void advanceHead(int32_t target) {
    while (headSize > 0 && scorers[(size_t) head[0]]->docId() < target) {
      int32_t idx = popHead();
      int32_t evicted = insertTailWithOverflow(idx);
      if (evicted >= 0) {
        advanceToHead(evicted, target);
      }
    }
  }

  void resetForTarget(int32_t target) {
    headSize = 0;
    tailSize = 0;
    clearLead();
    tailMaxScore = 0.0;
    scoreReady = false;
    for (size_t i = 0; i < scorers.size(); i++) {
      if (scorers[i]->docId() == PostingsReader::END) {
        continue;
      }
      if (scorers[i]->docId() < target) {
        int32_t evicted = insertTailWithOverflow((int32_t) i);
        if (evicted >= 0) {
          advanceToHead(evicted, target);
        }
      } else {
        addHead((int32_t) i);
      }
    }
  }

  void moveHeadToLead() {
    clearLead();
    if (headSize == 0) return;
    docid = scorers[(size_t) head[0]]->docId();
    while (headSize > 0 && scorers[(size_t) head[0]]->docId() == docid) {
      addLead(popHead());
    }
  }

  bool candidateMatchesPivot() {
    while (maxScoreBelowThreshold(leadMaxScore) || leadSize < minMatch) {
      if (maxScoreBelowThreshold(leadMaxScore + tailMaxScore)
          || leadSize + tailSize < minMatch) {
        skipCount(SkipStats::wandCandidatePrunes);
        return false;
      }
      int32_t idx = popTail();
      auto* scorer = scorers[(size_t) idx];
      if (scorer->docId() < docid) {
        scorer->advance(docid);
      }
      if (scorer->docId() == docid) {
        addLead(idx);
      } else {
        addHead(idx);
      }
    }
    return true;
  }

  int32_t doAdvance(int32_t target) {
    resetForTarget(target);
    for (;;) {
      if (headSize == 0) {
        docid = PostingsReader::END;
        currentScore = 0.0f;
        scoreReady = true;
        return docid;
      }
      moveHeadToLead();
      if (candidateMatchesPivot()) {
        visitedCandidates++;
        currentScore = 0.0f;
        scoreReady = false;
        return docid;
      }
      target = docid + 1;
      pushBackLeads(target);
      advanceHead(target);
    }
  }

public:
  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : scorers) scorer->prepareMembership();
  }

  MinShouldMatchWandScorer(luxir::MemPool& pool, std::span<Scorer*> scorers, int32_t minMatch)
          : scorers(scorers),
            clauseMax(pool.make_arr<float>(scorers.size()), scorers.size()),
            head(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            tail(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            lead(pool.make_arr<int32_t>(scorers.size()), scorers.size()),
            minMatch(minMatch) {
    assert(minMatch >= 1);
    assert((int32_t)scorers.size() > minMatch);
    // Worst-case relative error of summing scorers.size() non-negative floats in
    // float arithmetic is bounded by (m-1)*u, u = 2^-24; round the double max-sum
    // up by that so it bounds score()'s float accumulation from above.
    scoreBoundFactor = 1.0 + (double) scorers.size() * 0x1p-24;
    for (size_t i = 0; i < scorers.size(); i++) {
      clauseMax[i] = optionalUpperBound(
          scorers[i]->getMaxScore(PostingsReader::END));
    }
  }

  int32_t next() override {
    assert(docid != luxir::PostingsReader::END);
    return doAdvance(docid + 1);
  }

  int32_t advance(int32_t target) override {
    assert(docid < target);
    return doAdvance(target);
  }

  int32_t docId() override {
    return docid;
  }

  float score() override {
    if (scoreReady) return currentScore;
    float sum = 0.0f;
    for (size_t i = 0; i < scorers.size(); i++) {
      if (scorers[i]->docId() < docid) {
        scorers[i]->advance(docid);
      }
      if (scorers[i]->docId() == docid) {
        sum += scorers[i]->score();
      }
    }
    currentScore = sum;
    scoreReady = true;
    return currentScore;
  }

  void setMinCompetitiveScore(float minScore) override {
    if (minScore > minCompetitiveScore) {
      minCompetitiveScore = minScore;
    }
  }

  int32_t advanceShallow(int32_t target) override {
    int32_t upTo = PostingsReader::END;
    for (auto* scorer : scorers) {
      if (scorer->docId() != PostingsReader::END) {
        upTo = std::min(upTo, scorer->advanceShallow(target));
      }
    }
    return upTo;
  }

  float maxScoreAt(int32_t upTo, bool refined) {
    SumScoreBound sum;
    for (auto* scorer : scorers) {
      int32_t doc = scorer->docId();
      if (doc != PostingsReader::END && doc <= upTo) {
        float bound = optionalUpperBound(refined ? scorer->refineMaxScore(upTo)
                                                  : scorer->getMaxScore(upTo));
        if (bound == std::numeric_limits<float>::infinity()) return bound;
        sum.add(bound);
      }
    }
    return sum.bound(true);
  }

  float getMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, false);
  }

  float refineMaxScore(int32_t upTo) override {
    return maxScoreAt(upTo, true);
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return sumScoreBounds<true>(scorers, upTo, false);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return sumScoreBounds<true>(scorers, upTo, true);
  }

  int64_t visited() const {
    return visitedCandidates;
  }
}; // MinShouldMatchWandScorer


// Matches docs where at least `minMatch` of the sub-scorers match (the
// OR..AND middle ground). Called only for 1 < minMatch < scorers.size().
//
// With scorers sorted by ascending cost, the first N - minMatch + 1 are leads.
// Any match must hit at least one lead, so leads generate candidates and the
// tail only confirms them.
//
// TODO: OPT lead with a doc-ordered priority queue (like DisjunctionScorer)
// and rebalance lead/tail once block-max scoring exists.
class BooleanQuery::MinShouldMatchScorer final : public Query::Scorer {
  std::span<Scorer*> scorers;  // ascending cost: leads first, then tail
  int32_t minMatch;
  int32_t leadCount;           // scorers[0, leadCount) lead; [leadCount, N) tail
  int32_t docid = -1;
  int32_t confirmed = -1;      // the match that advanceWindow returned last

  std::span<Scorer*> leads() { return scorers.subspan(0, (size_t)leadCount); }
  std::span<Scorer*> tail() { return scorers.subspan((size_t)leadCount); }

  // First doc >= target carrying at least minMatch matching sub-scorers.
  int32_t findNext(int32_t target) {
    for (;;) {
      // Advance lagging leads and use their minimum as the candidate.
      int32_t candidate = PostingsReader::END;
      for (auto* s : leads()) {
        if (s->docId() < target) s->advance(target);
        if (s->docId() < candidate) candidate = s->docId();
      }
      if (candidate == PostingsReader::END) {
        return docid = PostingsReader::END;
      }

      int32_t freq = 0;
      for (auto* s : leads()) {
        if (s->docId() == candidate) freq++;
      }

      // Top up from the tail, advancing onto the candidate only as needed.
      auto t = tail();
      for (size_t i = 0; i < t.size(); i++) {
        if (freq >= minMatch) break;                            // confirmed match
        if (freq + (int32_t)(t.size() - i) < minMatch) break;   // can't reach it
        if (t[i]->docId() < candidate) t[i]->advance(candidate);
        if (t[i]->docId() == candidate) freq++;
      }

      if (freq >= minMatch) {
        return docid = candidate;
      }
      target = candidate + 1;  // candidate fell short; look past it
    }
  }

public:
  int32_t advanceWindow(int32_t min, int32_t max) override {
    if (min >= max) return max;
    min = std::max(min, docid);
    if (min >= max) return min;
    // Asked again, as a composite around this one does for every doc.
    if (min == confirmed) return min;
    while (min < max) {
      // The leads' answers are exact: those that answer the candidate have it.
      int32_t candidate = PostingsReader::END;
      int32_t freq = 0;
      for (auto* child : leads()) {
        int32_t doc = child->advanceWindow(min, max);
        if (doc < candidate) {
          candidate = doc;
          freq = 0;
        }
        if (doc == candidate) freq++;
      }
      if (candidate >= max) return docid = candidate;
      skipCount(SkipStats::boundedVerifies);
      auto rest = tail();
      for (size_t i = 0; i < rest.size() && freq < minMatch && freq + (int32_t)(rest.size() - i) >= minMatch; i++) {
        freq += rest[i]->advanceWindow(candidate, candidate + 1) == candidate;
      }
      if (freq >= minMatch) return docid = confirmed = candidate;
      min = candidate + 1;
    }
    return docid = max;
  }

  [[gnu::cold]] void prepareMembership() override {
    for (auto* scorer : scorers) scorer->prepareMembership();
  }

  [[gnu::cold]] void reset() override {
    for (auto* scorer : scorers) scorer->reset();
    docid = confirmed = -1;
  }

  MinShouldMatchScorer(luxir::MemPool& pool, std::span<Scorer*> costAscendingScorers, int32_t minMatch)
          : scorers(costAscendingScorers), minMatch(minMatch),
            leadCount((int32_t)costAscendingScorers.size() - minMatch + 1) {
    unused(pool);
    assert(minMatch >= 2);
    assert((int32_t)scorers.size() >= minMatch);
    assert(leadCount >= 1);
  }

  int32_t next() override {
    assert(docid != luxir::PostingsReader::END);
    return findNext(docid + 1);
  }

  int32_t advance(int32_t target) override {
    assert(docid < target);  // strict, and (END < target) is never true: also latches END
    return findNext(target);
  }

  int32_t docId() override {
    return docid;
  }

  float score() override {
    // findNext may stop before every matching tail scorer has advanced.
    float score = 0.0f;
    for (auto* s : leads()) {
      if (s->docId() == docid) score += s->score();
    }
    for (auto* s : tail()) {
      if (s->docId() < docid) s->advance(docid);
      if (s->docId() == docid) score += s->score();
    }
    return score;
  }

  ScoreBounds getScoreBounds(int32_t upTo) override {
    return sumScoreBounds<true>(scorers, upTo, false);
  }

  ScoreBounds refineScoreBounds(int32_t upTo) override {
    return sumScoreBounds<true>(scorers, upTo, true);
  }
}; // MinShouldMatchScorer

class BooleanQuery::Weight final : public Query::Weight {
#ifndef NDEBUG
  friend class BooleanQuery;
#endif
  std::span<Query::Weight*> mandatoryWeights;
  std::span<uint8_t> mandatoryScores;
  struct MandatoryCache {
    size_t clause;
    Query::Weight* weight;
    Query::Weight* rawWeight;
    FilterCache::Use* use;
    float score;
  };
  std::span<MandatoryCache> mandatoryCache;
  std::span<Query::Weight*> optionalWeights;
  std::span<Query::Weight*> prohibitedWeights;
  std::span<Query::Weight*> filterWeights;
  std::span<FilterCache::Use*> prohibitedUses;
  std::span<FilterCache::Use*> filterUses;
  std::span<uint8_t> prohibitedCacheRoutes;
  struct PendingExclusions : ExclusionRouting {
    Weight* weight;
    std::span<Query*> clauses;
  };
  ScorePolicy scorePolicy;
  // A term conjunction that may have windowed segments: their matches, the
  // whole answer when unscored, or the filtered domain of the scored lead.
  const Query* windowOwner = nullptr;
  int minShouldMatch = 0;
  bool needsScores = false;
  bool allowsPruning = false;
  bool uniformConstantCandidate = false;
  bool prohibitedCacheEnabled = false;
  bool sparseFilteredTopKEligible = false;
  SparseFilteredTopKFamily sparseFilteredTopKFamilyKind =
      SparseFilteredTopKFamily::CONJUNCTION;

  bool foldsProhibitedDomain() const {
    return !prohibitedWeights.empty()
        && (QueryPrep::anyConsumesDomain(mandatoryWeights)
            || QueryPrep::anyConsumesDomain(optionalWeights));
  }

  static bool sparseFilteredTopKMandatory(Query* query) {
    while (query->getKind() == QueryKind::BOOST) {
      query = static_cast<BoostQuery*>(query)->getChild();
    }
    if (query->getKind() == QueryKind::TERM) {
      return true;
    }
    return query->getKind() == QueryKind::PHRASE
        && static_cast<PhraseQuery*>(query)->getSlop() == 0;
  }

  static bool lessMaxScore(float a, float b) {
    bool finiteA = std::isfinite(a);
    bool finiteB = std::isfinite(b);
    if (finiteA != finiteB) return finiteA;
    return a < b;
  }

  static bool filterDensityRoutesToPull(int64_t filterCost,
                                        int32_t maxDoc) {
    return filterDensityBelow(
        filterCost, maxDoc, kMaskFilterDensityInverse);
  }

  static QueryPrep::ProhibitedCacheRoute prohibitedCacheRoute(
      std::span<const uint8_t> routes, size_t clause,
      size_t segmentOrd, size_t segmentCount) {
    if (routes.empty()) return QueryPrep::ProhibitedCacheRoute::NONE;
    assert(segmentOrd < segmentCount);
    assert(clause * segmentCount + segmentOrd < routes.size());
    return (QueryPrep::ProhibitedCacheRoute)
        routes[clause * segmentCount + segmentOrd];
  }

  // Match MaxScoreDisjunctionScorer's stable score order when an externally
  // driven disjunction uses the plain heap scorer instead.
  static void sortByMaxScore(MemPool& targetPool,
                             std::span<Query::Scorer*> scorers) {
    auto bounds = targetPool.make_span<float>(scorers.size());
    for (size_t i = 0; i < scorers.size(); i++) {
      bounds[i] = optionalUpperBound(
          scorers[i]->getMaxScoreForSetup(PostingsReader::END));
    }
    for (size_t i = 1; i < scorers.size(); i++) {
      Query::Scorer* scorer = scorers[i];
      float bound = bounds[i];
      size_t j = i;
      while (j > 0 && lessMaxScore(bound, bounds[j - 1])) {
        scorers[j] = scorers[j - 1];
        bounds[j] = bounds[j - 1];
        j--;
      }
      scorers[j] = scorer;
      bounds[j] = bound;
    }
  }

  // Returns a span of Weights, corresponding to the given span of Queries. Some weights can be null.
  std::span<Query::Weight*> createWeights(luxir::MemPool& targetPool,
                                          std::span<Query*> queries, auto&& build) {
    if (queries.size() == 0) {
      return {};
    }
    auto weights = targetPool.make_arr<Query::Weight*>(queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
      weights[i] = build(*queries[i], i);
    }
    return {weights, queries.size()};
  }

  // A required clause that scores every match the same is a filter and a
  // constant. One that is constant only because nothing asked for its score is
  // not: its set would be valued by the time of requests it does not govern.
  static std::optional<float> mandatoryConstant(Query& query, Query::Weight& weight, bool contributes) {
    if (contributes) {
      if (!weight.isConstantScoring()) return std::nullopt;
    } else if (!luxir::scoresUniformly(query)) {
      return std::nullopt;
    }
    if (weight.matchesAllDocs() || weight.needsPrepare() || weight.consumesDomain()) return std::nullopt;
    return contributes ? weight.constantContribution() : std::optional<float>(0.0f);
  }

  void createMandatoryWeights(Context& context, const Query& owner, std::span<Query*> queries,
                              int32_t flags, float multiplier) {
    if (queries.empty()) return;
    mandatoryWeights = context.pool.make_span<Query::Weight*>(queries.size());
    mandatoryScores = context.pool.make_span<uint8_t>(queries.size());
    bool cacheEnabled = mandatoryCacheEnabled(context.topReader);
    size_t candidates = 0;
    for (size_t i = 0; i < queries.size(); i++) {
      auto [childFlags, contributes] = mandatoryWeightMode(*queries[i], flags);
      mandatoryScores[i] = contributes ? 1 : 0;
      mandatoryWeights[i] = context.buildChildWeight(owner, *queries[i], childFlags, multiplier,
                                                     {ReadEdge::Role::MANDATORY, i});
      if (cacheEnabled && mandatoryConstant(*queries[i], *mandatoryWeights[i], contributes)) candidates++;
    }
    if (candidates == 0) return;
    size_t used = 0;
    for (size_t i = 0; i < queries.size(); i++) {
      auto* weight = mandatoryWeights[i];
      auto constant = mandatoryConstant(*queries[i], *weight, mandatoryScores[i] != 0);
      if (!constant) continue;
      auto* use = context.getFilterUse(*queries[i]);
      if (!use) continue;
      if (mandatoryCache.empty()) mandatoryCache = context.pool.make_span<MandatoryCache>(candidates);
      auto* raw = !weight->needsScores() && !weight->allowsPruning() ? weight
          : context.buildChildWeight(owner, *queries[i], filterWeightFlags(flags), 1.0f,
                                     {ReadEdge::Role::RAW_MANDATORY, i});
      use->observe();
      mandatoryCache[used++] = {i, weight, raw, use, *constant};
    }
    mandatoryCache = mandatoryCache.first(used);
  }

  // The required (mandatory + filter) clauses of one segment, built but not
  // yet composed: `all`, in ascending plan cost (`costs`), is empty when there
  // are no required clauses at all, and `scoring` is the subset that
  // contributes to score(). `unsatisfiable` is true when a required clause
  // cannot match this segment, so the whole boolean cannot match it. `cost`
  // is the cheapest required supplier's cost, which the filter-density gates
  // read.
  struct Required {
    std::span<Query::Scorer*> all;
    std::span<int64_t> costs;
    std::span<uint8_t> twoPhase;
    std::span<Query::Scorer*> scoring;
    bool unsatisfiable;
    int64_t cost;
    size_t deferred = SIZE_MAX;  // in `scoring`, the last that can price candidates
  };

  // Conjunction work a produced clause can spare, in point emissions (see
  // Query::Demand): stepping one lead posting list to its next candidate,
  // advancing one sibling posting list to a candidate in a pull conjunction,
  // and aligning one sibling in a window. Fitted on the 5M-document board's
  // forced-arm oracle (hugin, 2026-10-28): a lead step also carries the
  // conjunction's per-candidate work and the verification it reaches, and a
  // union lead pays it once per child, since each candidate steps its heap;
  // sibling advances match a phrase sibling's measured cost (sort_i 1%,
  // '"ugly people"' COUNT); window alignment fitted with 4a.
  static constexpr double PULL_LEAD_STEP_POINTS = 32;
  static constexpr double PULL_ADVANCE_POINTS = 75;
  static constexpr double WINDOW_ALIGN_POINTS = 4;
  // Source grouping's split of a sibling term's pull work
  // (Supplier::siblingWork): an advance call and a decoded posting block,
  // in column checks (PointsMaterialize::VERIFY_POINTS each), from fitting
  // flat and grouped request times to their measured counters on the
  // two-filter boards (1,596 requests, hugin, 2026-10-29): an advance about
  // 1.07 checks, a block about 8.4. The block price aggregates the
  // postings encodings those boards hold; it is not a portable per-block
  // cost.
  static constexpr double PULL_STEP_POINTS = 21;
  static constexpr double PULL_BLOCK_POINTS = 168;
  // How many times the work it adds a verifier's spared sibling work must
  // reach before it joins a source group: the robust spread (1.4826 MAD,
  // e^0.475) of the log ratio of measured to modelled spared work over the
  // requests that fit would group. Within it the flat schedule stays.
  static constexpr double SOURCE_GROUP_MARGIN = 1.6;

  // The required side's leading exact group a pull plan selected
  // (Supplier::planSourceGroup), built by nestSourceGroup: its members by
  // required-plan index, two or more single-phase unscored clauses or one
  // with a verifier; what it emits, which places it; and how many of the
  // other required clauses precede it.
  struct SourceGroup {
    std::span<const uint8_t> members;
    int64_t cost = 0;
    size_t position = 0;
    // A two-phase verifier member confirms the source's documents inside.
    bool verified = false;
  };

  struct PullChildPlan {
    int64_t cost = 0;
    Query::ScorerSupplier* supplier = nullptr;
    Query::ScorerPlan* plan = nullptr;
    bool scoring = false;
  };

  static Query::PlanContext scorerBuildContext(
      const Query::Demand& demand) {
    Query::PlanContext buildContext =
        MultiTermQuery::Weight::scorerBuildContext(
            demand, PhraseQuery::ScorerControls::disableSortForTests,
            PhraseQuery::ScorerControls::disableRepeatDedupForTests,
            PhraseQuery::disableShapesForTests);
    buildContext.numericPredicateDisableShapesForTests =
        NumericPredicateQuery::disableShapesForTests;
    buildContext.disableBooleanTwoPhaseForTests =
        disableTwoPhaseForTests;
    buildContext.disableDisjunctionTwoPhaseForTests =
        DisjunctionScorer::disableDisjTwoPhaseForTests;
    buildContext.disableMandNotTwoPhaseForTests =
        MandNotScorer::disableNotTwoPhaseForTests;
    buildContext.disableFilteredUnionWandForTests =
        disableFilteredUnionWandForTests;
    return buildContext;
  }

  static Query::PlanContext scorerBuildContext(
      int64_t leadCost,
      Query::ExecutionUse horizon = Query::ExecutionUse::PULL) {
    return scorerBuildContext(
        Query::Demand::fromLeadCost(leadCost, horizon));
  }

  // Build the required clauses from the child plans retained by the Boolean
  // plan. Mandatory clauses score; filters only constrain iteration. Resolve
  // has already ordered them by their plans' costs, each resolved under its
  // pull demand.
  static Required assembleRequired(
      MemPool& targetPool,
      std::span<PullChildPlan> entries,
      int64_t leadCost) {
    size_t scoringCapacity = 0;
    for (const PullChildPlan& entry : entries) {
      scoringCapacity += entry.scoring ? 1 : 0;
    }
    if (entries.empty()) return {{}, {}, {}, {}, false, 0};

    auto* all = targetPool.make_arr<Query::Scorer*>(entries.size());
    auto* costs = targetPool.make_arr<int64_t>(entries.size());
    auto twoPhase = targetPool.make_span<uint8_t>(entries.size());
    Query::Scorer** scoring = scoringCapacity == 0
      ? nullptr
      : targetPool.make_arr<Query::Scorer*>(scoringCapacity);
    size_t allCount = 0;
    size_t scoringCount = 0;
    size_t deferred = SIZE_MAX;
    for (auto& e : entries) {
      auto* scorer = e.plan->build(targetPool);
      if (scorer == nullptr) return {{}, {}, {}, {}, true, 0};
      all[allCount] = scorer;
      assert(e.plan->shape().reportedTwoPhase
             != Query::ReportedTwoPhase::UNKNOWN);
      twoPhase[allCount] = e.plan->shape().reportedTwoPhase
          == Query::ReportedTwoPhase::YES;
      costs[allCount++] = e.cost;
      if (e.scoring) {
        if (e.plan->shape().scoresVisitedCandidates) deferred = scoringCount;
        scoring[scoringCount++] = scorer;
      }
    }

    return {std::span<Query::Scorer*>(all, allCount),
            std::span<int64_t>(costs, allCount), twoPhase.first(allCount),
            std::span<Query::Scorer*>(scoring, scoringCount), false, leadCost, deferred};
  }

  // The required clauses as one scorer. A lone scoring clause (one
  // mandatory, no filters) needs no wrapper; a conjunction confirms its
  // two-phase clauses itself, so it is not two-phase to its parent.
  static Query::Scorer* composeRequired(
      MemPool& targetPool, const Required& req, bool allowsPruning,
      bool enableTwoPhase, bool& twoPhase) {
    if (req.all.size() == 1 && req.scoring.size() == 1) {
      twoPhase = req.twoPhase[0] != 0;
      return req.all[0];
    }
    twoPhase = false;
    return targetPool.make<BooleanQuery::ConjunctionScorer>(
        targetPool, req.all, req.costs, req.twoPhase, req.scoring,
        allowsPruning, enableTwoPhase);
  }

  // The matches of `body`, with the deferred clause priced for many together.
  static Query::Scorer* priceCandidates(
      MemPool& targetPool, Query::Scorer& body, const Required& req, int32_t maxDoc, bool allowsPruning,
      bool scoresAfterMembership, Query::ScoreFloorFactory* floorFactory) {
    auto* floors = floorFactory ? (*floorFactory)(body) : nullptr;
    if (!CandidateConjunctionScorer::admits(floors || (allowsPruning && !scoresAfterMembership), req.cost)) {
      return &body;
    }
    // The clause can use them, too: what cannot reach its own is gone before the other
    // clauses are asked. But a floor is that of the whole hit, so only without other
    // scores; beside optional clauses and for another policy there are none at all.
    // Whoever has to see every match does not raise them: an exact count, a facet,
    // a collapse that needs all, or the count that a relaxed list goes by. A min_score
    // raises them to what a match has to have.
    if (floors && req.scoring.size() == 1) req.scoring[0]->attachScoreFloors(floors);
    // A look ahead at a window costs as much as several hundred candidates that
    // have floors of their own: it does not pay where another clause leads to fewer.
    // The eighth is a share of the documents. The sixteenth that a look counts
    // with (Outlook::READ) is what one match weighs, and knows nothing of these floors.
    bool lookAhead = !floors || req.all[0] == req.scoring[req.deferred] || req.costs[0] >= maxDoc / 8;
    return targetPool.make<CandidateConjunctionScorer>(
        targetPool, body, req.scoring, req.deferred, floors, lookAhead);
  }

  // What a nested conjunction emits, which places it: the conjunction yield
  // of its members' outputs, at most its lead's cost. Plans
  // (planSourceGroup) and assembly (nestRequired) share it.
  static int64_t nestedCost(int64_t leadCost, std::span<const int64_t> outputs, int32_t maxDoc) {
    double universe = (double)std::max(1, maxDoc);
    boost::container::small_vector<double, 16> selectivities;
    for (int64_t output : outputs) selectivities.push_back((double)output / universe);
    return std::min(leadCost, (int64_t)std::ceil(
        universe * Supplier::conjunctionYield(selectivities)));
  }

  // The clauses (in cost order) a nested clause of this cost follows: those
  // it is not sparser than.
  static size_t nestedPosition(int64_t cost, std::span<const int64_t> others) {
    return (size_t)(std::upper_bound(others.begin(), others.end(), cost) - others.begin());
  }

  // The required clauses (in cost order) a constraining optional group of
  // this cost follows: those it does not undercut, required first on ties.
  static size_t groupPosition(std::span<const int64_t> required, int64_t groupCost) {
    size_t position = 0;
    while (position < required.size() && required[position] <= groupCost) position++;
    return position;
  }

  // The required clauses composed as one clause led by the cheapest. A
  // parent places it by what it emits (nestedCost), not by its lead's cost.
  static Required nestRequired(
      MemPool& targetPool, const Required& req, bool allowsPruning,
      bool enableTwoPhase, int32_t maxDoc) {
    auto all = targetPool.make_span<Query::Scorer*>(1);
    auto costs = targetPool.make_span<int64_t>(1);
    auto twoPhase = targetPool.make_span<uint8_t>(1);
    bool composedTwoPhase;
    all[0] = composeRequired(targetPool, req, allowsPruning, enableTwoPhase, composedTwoPhase);
    costs[0] = nestedCost(req.costs.front(), req.costs, maxDoc);
    twoPhase[0] = (uint8_t)composedTwoPhase;
    return {all, costs, twoPhase, req.scoring.empty() ? all.first(0) : all,
            false, req.cost};
  }

  // The required clauses with the plan's source group (planSourceGroup)
  // nested as one exact clause at its planned place: its single-phase members
  // as their intersection when two or more, and a selected verifier
  // confirming the source's documents behind them, so the parent advances its
  // other clauses only to confirmed ones. The other clauses keep their cost
  // order.
  static Required nestSourceGroup(
      MemPool& targetPool, const Required& req, const SourceGroup& group,
      bool enableTwoPhase) {
    if (group.members.empty()) return req;
    assert(group.members.size() == req.all.size());
    size_t count = 0;
    for (uint8_t member : group.members) count += member;
    size_t sources = count - (group.verified ? 1 : 0);
    auto sourceAll = targetPool.make_span<Query::Scorer*>(sources);
    auto sourceCosts = targetPool.make_span<int64_t>(sources);
    auto sourceTwoPhase = targetPool.make_span<uint8_t>(sources);
    std::fill(sourceTwoPhase.begin(), sourceTwoPhase.end(), 0);
    Query::Scorer* verifier = nullptr;
    int64_t verifierCost = 0;
    for (size_t i = 0, j = 0; i < req.all.size(); i++) {
      if (!group.members[i]) continue;
      if (req.twoPhase[i]) {
        assert(group.verified && verifier == nullptr);
        verifier = req.all[i];
        verifierCost = req.costs[i];
        continue;
      }
      sourceAll[j] = req.all[i];
      sourceCosts[j++] = req.costs[i];
    }
    bool ignored;
    Query::Scorer* scorer = sources == 1 ? sourceAll[0]
        : composeRequired(targetPool, {sourceAll, sourceCosts, sourceTwoPhase, {}, false, sourceCosts[0]},
                          false, enableTwoPhase, ignored);
    if (verifier != nullptr) {
      skipCount(SkipStats::conjSourceGroupedVerifiers);
      auto all = targetPool.make_span<Query::Scorer*>(2);
      auto costs = targetPool.make_span<int64_t>(2);
      auto twoPhase = targetPool.make_span<uint8_t>(2);
      all[0] = scorer;
      costs[0] = sourceCosts[0];
      twoPhase[0] = 0;
      all[1] = verifier;
      costs[1] = verifierCost;
      twoPhase[1] = 1;
      scorer = composeRequired(targetPool, {all, costs, twoPhase, {}, false, group.cost},
                               false, enableTwoPhase, ignored);
    }
    size_t size = req.all.size() - count + 1;
    auto all = targetPool.make_span<Query::Scorer*>(size);
    auto costs = targetPool.make_span<int64_t>(size);
    auto twoPhase = targetPool.make_span<uint8_t>(size);
    size_t j = 0;
    // A constructed conjunction is exact to its parent (composeRequired).
    auto place = [&] {
      all[j] = scorer;
      costs[j] = group.cost;
      twoPhase[j++] = 0;
    };
    for (size_t i = 0, rest = 0; i < req.all.size(); i++) {
      if (group.members[i]) continue;
      if (rest++ == group.position) place();
      all[j] = req.all[i];
      costs[j] = req.costs[i];
      twoPhase[j++] = req.twoPhase[i];
    }
    if (j < size) place();
    return {all, costs, twoPhase, req.scoring, false, req.cost, req.deferred};
  }

  static Query::Scorer* makeDisjunctionScorer(
      MemPool& pool, ScorePolicy policy, std::span<Query::Scorer*> scorers,
      std::span<const uint8_t> floorPays, int32_t maxDoc,
      const Query::PlanContext& context) {
    bool forward = !context.disableClauseFloorForwardingForTests;
    if (policy.kind == ScorePolicy::DISMAX) {
      return pool.make<MaxScoreDisjunctionScorerT<true>>(
          pool, scorers, maxDoc, DocsEnumMeta::L1_DOCS, policy.tie, floorPays, forward);
    }
    return pool.make<MaxScoreDisjunctionScorerT<false>>(
        pool, scorers, maxDoc, DocsEnumMeta::L1_DOCS, 0.0f, floorPays, forward);
  }

  static Query::Scorer* makeDisjunctionScorer(
      MemPool& pool, ScorePolicy policy, std::span<Query::Scorer*> scorers,
      std::span<const uint8_t> twoPhase, bool enableTwoPhase, bool forwardFloors) {
    if (policy.kind == ScorePolicy::DISMAX) {
      return pool.make<DisjunctionScorerT<true>>(
          pool, scorers, twoPhase, enableTwoPhase, policy.tie, forwardFloors);
    }
    return pool.make<DisjunctionScorerT<false>>(
        pool, scorers, twoPhase, enableTwoPhase);
  }

  // Optional clauses a match needs. min_match makes them a constraint; with it
  // unset they only rank beside a required clause or a filter, and alone one of
  // them has to match.
  static int neededOptionals(int minShouldMatch, bool hasRequired) {
    return hasRequired ? minShouldMatch : std::max(1, minShouldMatch);
  }

  // Keep clause wiring in one place so prepared and non-prepared execution
  // cannot diverge on filter/prohibited semantics.
  static Query::Scorer* assembleScorer(
      MemPool& targetPool,
      IndexReader::Segment& segment,
      std::span<PullChildPlan> requiredPlans,
      std::span<PullChildPlan> optionalPlans,
      std::span<PullChildPlan> prohibitedPlans,
      int64_t requiredLeadCost,
      const SourceGroup& sourceGroup,
      size_t mandatoryCount,
      size_t filterCount,
      size_t optionalSourceCount,
      size_t prohibitedSourceCount,
      int minShouldMatch,
      bool needsScores,
      bool externallyDriven,
      bool allowsPruning,
      ScorePolicy scorePolicy,
      const Query::PlanContext& planContext,
      Query::ScoreFloorFactory* floorFactory) {
    bool enableTwoPhase = !planContext.disableBooleanTwoPhaseForTests;
    Required req = assembleRequired(targetPool, requiredPlans, requiredLeadCost);
    if (req.unsatisfiable) return nullptr;
    if (optionalSourceCount != 0 || scorePolicy.kind != ScorePolicy::SUM) floorFactory = nullptr;
    bool hasRequired = !req.all.empty();
    bool optionalsConstrain = neededOptionals(minShouldMatch, hasRequired) >= 1;

    // For min-should-match (> 1) order the optional scorers by cost so the
    // pigeonhole lead/tail split leads with the cheapest (sparsest) iterators.
    auto optionalScorersStorage =
        targetPool.make_span<Query::Scorer*>(optionalPlans.size());
    auto optionalTwoPhaseStorage =
        targetPool.make_span<uint8_t>(optionalPlans.size());
    auto optionalDirectTermStorage =
        targetPool.make_span<uint8_t>(optionalPlans.size());
    auto optionalCostsStorage = minShouldMatch >= 1
        ? targetPool.make_span<int64_t>(optionalPlans.size())
        : std::span<int64_t>{};
    boost::container::small_vector<uint8_t, 16> optionalFloorPays;
    size_t optionalCount = 0;
    for (PullChildPlan& child : optionalPlans) {
      Query::Scorer* scorer = child.plan->build(targetPool);
      if (scorer == nullptr) continue;
      optionalScorersStorage[optionalCount] = scorer;
      optionalFloorPays.push_back(child.plan->shape().competitiveFloorPays);
      assert(child.plan->shape().reportedTwoPhase
             != Query::ReportedTwoPhase::UNKNOWN);
      optionalTwoPhaseStorage[optionalCount] =
          child.plan->shape().reportedTwoPhase
              == Query::ReportedTwoPhase::YES;
      optionalDirectTermStorage[optionalCount] =
          child.plan->shape().directKind
              == Query::DirectScorerKind::TERM;
      if (minShouldMatch >= 1) {
        optionalCostsStorage[optionalCount] = child.cost;
      }
      optionalCount++;
    }
    auto optionalScorers = optionalScorersStorage.first(optionalCount);
    auto optionalTwoPhase =
        optionalTwoPhaseStorage.first(optionalCount);
    auto optionalDirectTerm =
        optionalDirectTermStorage.first(optionalCount);
    auto optionalCosts = minShouldMatch >= 1
        ? optionalCostsStorage.first(optionalCount)
        : std::span<int64_t>{};
    Query::Scorer* optScorer = nullptr;
    bool optTwoPhase = false;
    bool optFloorPays = false;
    if (!optionalScorers.empty()) {
      int optCount = (int)optionalScorers.size();
      bool directWindowFilters = false;
      if (mandatoryCount == 0 && filterCount != 0 && hasRequired) {
        directWindowFilters = requiredPlans.size() == filterCount
            && std::all_of(
                requiredPlans.begin(), requiredPlans.end(),
                [](const PullChildPlan& child) {
                  return child.plan->shape().windowFillClause
                      == Query::ClauseShape::DIRECT;
                });
      }
      bool flatTermDisjunction = optCount >= 2
          && std::all_of(
              optionalDirectTerm.begin(), optionalDirectTerm.end(),
              [](uint8_t value) { return value != 0; });
      // The filtered scored-bulk density gate has selected pull for this
      // exact shape. The filter leads the constraining conjunction unless it
      // verifies, and WAND is the sole scoring disjunction member.
      bool useFilteredUnionWand = !disableFilteredUnionWandForTests
          && needsScores && minShouldMatch == 1
          && mandatoryCount == 0 && prohibitedSourceCount == 0
          && directWindowFilters && flatTermDisjunction
          && req.scoring.empty()
          && filterDensityRoutesToPull(req.cost, segment.maxDoc());
      bool plainExternalDisjunction = externallyDriven && needsScores
        && !hasRequired && prohibitedSourceCount == 0
        && minShouldMatch <= 1 && optCount >= 2;
      if (plainExternalDisjunction) {
        sortByMaxScore(targetPool, optionalScorers);
      }
      bool useMaxScoreDisjunction = needsScores && !hasRequired
        && prohibitedSourceCount == 0 && minShouldMatch <= 1 && optCount >= 2
        && !plainExternalDisjunction;
      // minShouldMatch applies to optional scorers that exist in this segment.
      if (minShouldMatch <= 1) {
        if (optCount == 1) {
          optScorer = optionalScorers[0];
          optFloorPays = optionalFloorPays[0];
          optTwoPhase = optionalTwoPhase[0] != 0;
        } else if (useFilteredUnionWand) {
          optScorer = targetPool.make<BooleanQuery::MinShouldMatchWandScorer>(
            targetPool, optionalScorers, 1);
        } else if (useMaxScoreDisjunction) {
          optScorer = makeDisjunctionScorer(
              targetPool, scorePolicy, optionalScorers, optionalFloorPays,
              segment.maxDoc(), planContext);
        } else {
          optScorer = makeDisjunctionScorer(
              targetPool, scorePolicy, optionalScorers, optionalTwoPhase,
              !planContext.disableBooleanTwoPhaseForTests
                  && !planContext.disableDisjunctionTwoPhaseForTests,
              !planContext.disableClauseFloorForwardingForTests);
          optTwoPhase = !planContext.disableBooleanTwoPhaseForTests
              && !planContext.disableDisjunctionTwoPhaseForTests
              && std::any_of(
                  optionalTwoPhase.begin(), optionalTwoPhase.end(),
                  [](uint8_t value) { return value != 0; });
        }
      } else if (optCount == minShouldMatch) {
        // Every surviving optional clause is required and scores.
        optScorer = targetPool.make<BooleanQuery::ConjunctionScorer>(
          targetPool, optionalScorers, optionalCosts, optionalTwoPhase,
          optionalScorers,
          allowsPruning,
          !planContext.disableBooleanTwoPhaseForTests);
      } else if (optCount > minShouldMatch) {
        bool useWand = needsScores && !hasRequired
            && prohibitedSourceCount == 0;
        if (useWand) {
          optScorer = targetPool.make<BooleanQuery::MinShouldMatchWandScorer>(
            targetPool, optionalScorers, minShouldMatch);
        } else {
          optScorer = targetPool.make<BooleanQuery::MinShouldMatchScorer>(
            targetPool, optionalScorers, minShouldMatch);
        }
      }
    }

    // The matches of a scorer that no exclusion has, or none of those that
    // are verified, or that are not.
    enum class Exclusions : uint8_t { ALL, DIRECT, VERIFIED };
    auto exclude = [&](Query::Scorer* scorer, Exclusions which) -> Query::Scorer* {
      auto scorers = targetPool.make_span<Query::Scorer*>(prohibitedPlans.size());
      auto twoPhase = targetPool.make_span<uint8_t>(prohibitedPlans.size());
      size_t count = 0;
      for (PullChildPlan& child : prohibitedPlans) {
        assert(child.plan->shape().reportedTwoPhase
               != Query::ReportedTwoPhase::UNKNOWN);
        bool verified = child.plan->shape().reportedTwoPhase == Query::ReportedTwoPhase::YES;
        if (which != Exclusions::ALL && verified != (which == Exclusions::VERIFIED)) continue;
        Query::Scorer* prohibited = child.plan->build(targetPool);
        if (prohibited == nullptr) continue;
        scorers[count] = prohibited;
        twoPhase[count++] = verified;
      }
      if (count == 0) return scorer;
      scorers = scorers.first(count);
      twoPhase = twoPhase.first(count);
      bool enableUnionTwoPhase = enableTwoPhase && !planContext.disableDisjunctionTwoPhaseForTests;
      Query::Scorer* prohibited = count == 1 ? scorers[0]
          : targetPool.make<BooleanQuery::DisjunctionScorer>(
              targetPool, scorers, twoPhase, enableUnionTwoPhase);
      bool prohibitedTwoPhase = count == 1 ? twoPhase[0] != 0
          : enableUnionTwoPhase && std::ranges::any_of(twoPhase, std::identity());
      return targetPool.make<BooleanQuery::MandNotScorer>(
          targetPool, scorer, prohibited, prohibitedTwoPhase,
          enableTwoPhase && !planContext.disableMandNotTwoPhaseForTests);
    };
    // A clause that prices candidates comes after the exclusions, so that they
    // are gathered without the excluded documents, but not after those that
    // are verified: that is left for the ones that reach the floor.
    Exclusions left = Exclusions::ALL;
    auto composePriced = [&](bool& twoPhase) -> Query::Scorer* {
      auto* body = composeRequired(targetPool, req, allowsPruning, enableTwoPhase, twoPhase);
      if (req.deferred == SIZE_MAX || (req.all.size() == 1 && prohibitedPlans.empty())) return body;
      left = Exclusions::VERIFIED;
      twoPhase = false;
      return priceCandidates(targetPool, *exclude(body, Exclusions::DIRECT), req, segment.maxDoc(), allowsPruning,
                             planContext.scoresAfterMembership, floorFactory);
    };

    Query::Scorer* boolScorer = nullptr;
    if (!hasRequired) {
      // No required clauses: the optional side stands alone.
      if (optScorer == nullptr) return nullptr;
      boolScorer = optScorer;
    } else if (optScorer == nullptr) {
      // Required clauses present, but no optional scorer survived this
      // segment (the optional terms are absent, or fewer survive than
      // minShouldMatch).  A constraining optional group means no match here -
      // returning the required side would wrongly emit filter/required-only
      // docs.  A rank-only group is simply absent.
      if (optionalsConstrain && optionalSourceCount != 0) return nullptr;
      bool twoPhase;
      boolScorer = composePriced(twoPhase);
    } else if (!optionalsConstrain) {
      // min_match unset with required/filter clauses: optionals rank
      // coincident matches but never decide them.
      bool reqTwoPhase;
      Query::Scorer* reqScorer = composePriced(reqTwoPhase);
      const PullChildPlan* loneScoring = nullptr;
      size_t scoringCount = 0;
      for (const auto& child : requiredPlans) {
        if (!child.scoring) continue;
        scoringCount++;
        loneScoring = &child;
      }
      bool reqFloorPays = scoringCount == 1
          && loneScoring->plan->shape().competitiveFloorPays;
      boolScorer = targetPool.make<BooleanQuery::MandOptScorer>(
          targetPool, reqScorer, reqTwoPhase, optScorer, optTwoPhase,
          enableTwoPhase,
          optFloorPays && !planContext.disableClauseFloorForwardingForTests,
          reqFloorPays && !planContext.disableClauseFloorForwardingForTests);
    } else {
      // min_match >= 1 alongside required/filter clauses: the optional
      // group is one more required clause, placed in cost order (required
      // first on ties) so the cheaper side leads. The required clauses join
      // the group's conjunction, which confirms each two-phase one per
      // candidate; a nested required conjunction would confirm them inside
      // its advance and walk them doc by doc. Required clauses that run the
      // exact direct-approximation loop on their own, which the group would
      // leave, stay one nested clause. Otherwise the plan's source group
      // (planSourceGroup) nests as one: two or more single-phase unscored
      // clauses (filters, or any required clause under an unscored consumer)
      // as their intersection, often far smaller than any one of them, or
      // one with a verifier it confirms first. Scores sum the scoring
      // required clauses, then the group.
      if (BooleanQuery::ConjunctionScorer::exactAlone(req.all, req.twoPhase, allowsPruning)) {
        req = nestRequired(targetPool, req, allowsPruning, enableTwoPhase, segment.maxDoc());
      } else {
        req = nestSourceGroup(targetPool, req, sourceGroup, enableTwoPhase);
      }
      size_t count = req.all.size() + 1;
      auto all = targetPool.make_span<Query::Scorer*>(count);
      auto costs = targetPool.make_span<int64_t>(count);
      auto twoPhase = targetPool.make_span<uint8_t>(count);
      int64_t groupCost = optionalCost(
          optionalCosts, minShouldMatch, segment.maxDoc());
      size_t group = groupPosition(req.costs, groupCost);
      for (size_t i = 0, j = 0; j < count; j++) {
        if (j == group) {
          all[j] = optScorer;
          costs[j] = groupCost;
          twoPhase[j] = (uint8_t)optTwoPhase;
          continue;
        }
        all[j] = req.all[i];
        costs[j] = req.costs[i];
        twoPhase[j] = req.twoPhase[i];
        i++;
      }
      auto scoring = targetPool.make_span<Query::Scorer*>(req.scoring.size() + 1);
      std::copy(req.scoring.begin(), req.scoring.end(), scoring.begin());
      scoring.back() = optScorer;
      boolScorer = targetPool.make<BooleanQuery::ConjunctionScorer>(
          targetPool, all, costs, twoPhase, scoring, allowsPruning,
          enableTwoPhase);
    }

    return exclude(boolScorer, left);
  }

  // Estimates the optional group's match cost: disjunction is the sum (capped),
  // min-should-match the sum of the cheapest n - mm + 1, all-required the rarest.
  static int64_t optionalCost(std::span<const int64_t> costs,
                              int minShouldMatch, int64_t maxDoc) {
    int n = (int) costs.size();
    if (n == 0) return 0;
    if (minShouldMatch >= n) {
      int64_t m = maxDoc;
      for (auto c : costs) m = std::min(m, c);
      return m;
    }
    int take = minShouldMatch <= 1 ? n : n - minShouldMatch + 1;
    boost::container::small_vector<int64_t, 16> sorted(costs.begin(), costs.end());
    if (take < n) std::sort(sorted.begin(), sorted.end());
    int64_t sum = 0;
    for (int i = 0; i < take; i++) {
      int64_t cost = sorted[(size_t) i];
      if (cost >= maxDoc - sum) return maxDoc;
      sum += cost;
    }
    return sum;
  }

  static int64_t optionalCost(
      MemPool& targetPool,
      IndexReader::Segment& segment,
      std::span<Query::SegmentSource* const> optionalSources,
      int minShouldMatch,
      int64_t maxDoc) {
    boost::container::small_vector<int64_t, 16> costs;
    for (auto* source : optionalSources) {
      auto* supplier = source->scorerSupplier(targetPool, segment);
      costs.push_back(supplier == nullptr ? 0 : supplier->cost());
    }
    return optionalCost(costs, minShouldMatch, maxDoc);
  }

  class Supplier final : public Query::ScorerSupplier {
    MemPool& pool;
    IndexReader::Segment& segment;
    std::span<Query::ScorerSupplier* const> mandatoryShapeSuppliers;
    std::span<const uint8_t> mandatoryScores;
    std::span<Query::SegmentSource* const> optionalSources;
    std::span<Query::SegmentSource* const> prohibitedSources;
    std::span<Query::ScorerSupplier* const> filterSuppliers;
    std::span<Query::ScorerSupplier* const> optionalShapeSuppliers;
    std::span<Query::ScorerSupplier* const> prohibitedShapeSuppliers;
    int64_t shapeRequiredCost;
    int minShouldMatch;
    bool needsScores;
    bool allowsPruning;
    bool uniformConstantCandidate;
    // Set only while the pruning top-k planner asks for a filter-led
    // candidate route: filters behind the lead are then probed.
    bool probeTailFilters = false;
    ScorePolicy scorePolicy;
    Query::SupplierExecutionMode executionMode;

    static Query::ScorerShape emptyShape() {
      Query::ScorerShape shape;
      shape.matchState = Query::MatchState::EMPTY;
      return shape;
    }

    static Query::ScorerShape opaqueShape(
        Query::MatchState matchState,
        Query::ReportedTwoPhase reportedTwoPhase =
            Query::ReportedTwoPhase::NO) {
      return {
        .matchState = matchState,
        .directKind = Query::DirectScorerKind::OTHER,
        .reportedTwoPhase = reportedTwoPhase,
        .windowFillClause = Query::ClauseShape::NONE,
        .termDisjunctionClause = Query::ClauseShape::NONE,
        .termConjunctionClause = Query::ClauseShape::NONE,
        .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
        .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
        .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
      };
    }

    static Query::ScorerShape maskSupplierAccess(
        Query::ScorerShape shape) {
      shape.independentTerm =
          Query::IndependentTermAccess::UNSUPPORTED;
      shape.docsOnly = Query::DocsOnlyAccess::UNSUPPORTED;
      shape.directDocSet = Query::DirectDocSetAccess::UNSUPPORTED;
      return shape;
    }

    // A pull resolve's child plans before resolution: required clauses in
    // cost order, each with the context it resolves under (the Boolean's lead,
    // which counts a constraining optional group, and its pull demand), and
    // optional clauses, in cost order under min_match > 1. Describing reads
    // the same contexts, so a required clause describes the arm it resolves
    // to; resolve can still make a described verifier the producing lead,
    // which a two-phase consumer serves.
    struct ChildPlans {
      boost::container::small_vector<PullChildPlan, 16> required;
      boost::container::small_vector<Query::PlanContext, 16> requiredContexts;
      boost::container::small_vector<PullChildPlan, 16> optional;
      bool requiredUnsatisfiable = false;

      const Query::PlanContext& contextOf(const Query::ScorerSupplier* supplier) const {
        for (size_t i = 0; i < required.size(); i++) {
          if (required[i].supplier == supplier) return requiredContexts[i];
        }
        std::unreachable();
      }
    };

    ChildPlans childPlans(MemPool& planPool, const Query::PlanContext& planContext) const {
      ChildPlans plans;
      for (size_t i = 0; i < mandatoryShapeSuppliers.size(); i++) {
        Query::ScorerSupplier* child = mandatoryShapeSuppliers[i];
        if (child == nullptr) {
          plans.requiredUnsatisfiable = true;
          continue;
        }
        plans.required.push_back({
            child->cost(), child, nullptr, mandatoryScores[i] != 0});
      }
      for (Query::ScorerSupplier* child : filterSuppliers) {
        if (child == nullptr) {
          plans.requiredUnsatisfiable = true;
          continue;
        }
        plans.required.push_back({child->cost(), child, nullptr, false});
      }
      std::sort(
          plans.required.begin(), plans.required.end(),
          [](const PullChildPlan& left, const PullChildPlan& right) {
            return left.cost < right.cost;
          });
      for (Query::ScorerSupplier* child : optionalShapeSuppliers) {
        if (child == nullptr) continue;
        int64_t childCost = minShouldMatch >= 1 ? child->cost() : 0;
        plans.optional.push_back({childCost, child, nullptr, false});
      }
      if (minShouldMatch > 1) {
        std::sort(
            plans.optional.begin(), plans.optional.end(),
            [](const PullChildPlan& left, const PullChildPlan& right) {
              return left.cost < right.cost;
            });
      }
      Query::PlanContext requiredContext = childPlanContext(planContext, pullCost());
      auto demands = pullDemands(planPool, requiredContext, plans.required, plans.optional);
      double left = planContext.demand.scoredShare * notExcluded() / std::max(1, segment.maxDoc());
      for (size_t i = 0; i < plans.required.size(); i++) {
        Query::PlanContext& context = plans.requiredContexts.emplace_back(requiredContext);
        context.demand.sparedWork = demands[i].sparedWork;
        context.demand.expectedCandidates = demands[i].candidates;
        context.demand.scoredShare = left * demands[i].candidates;
      }
      return plans;
    }

    static bool fillExpansionMemos(
        std::span<Query::ScorerSupplier* const> suppliers,
        const Query::PlanContext& buildContext) {
      bool filled = false;
      for (auto* supplier : suppliers) {
        if (supplier != nullptr
            && supplier->fillExpansionMemo(buildContext)) {
          filled = true;
        }
      }
      return filled;
    }

    static Query::VerificationWork mergeVerificationWork(
        std::span<Query::ScorerSupplier* const> suppliers,
        const Query::PlanContext& buildContext) {
      bool unknown = false;
      bool partial = false;
      for (auto* supplier : suppliers) {
        if (supplier == nullptr) continue;
        Query::VerificationWork work =
            supplier->verificationWork(buildContext);
        if (work == Query::VerificationWork::PRESENT) {
          return work;
        }
        partial |= work == Query::VerificationWork::PARTIAL;
        unknown |= work == Query::VerificationWork::UNKNOWN;
      }
      if (partial) return Query::VerificationWork::PARTIAL;
      return unknown ? Query::VerificationWork::UNKNOWN
                     : Query::VerificationWork::ABSENT;
    }

    static Query::ScorerShape describeResolved(
        Query::ScorerSupplier* supplier,
        const Query::PlanContext& buildContext) {
      Query::ScorerShape shape = supplier->describeScorer(buildContext);
      bool unknown = shape.matchState == Query::MatchState::UNKNOWN
          || shape.directKind == Query::DirectScorerKind::UNKNOWN
          || shape.reportedTwoPhase == Query::ReportedTwoPhase::UNKNOWN
          || shape.windowFillClause == Query::ClauseShape::UNKNOWN
          || shape.termDisjunctionClause == Query::ClauseShape::UNKNOWN;
      if (unknown && supplier->fillExpansionMemo(buildContext)) {
        shape = supplier->describeScorer(buildContext);
      }
      return shape;
    }

    using Shapes = boost::container::small_vector<Query::ScorerShape, 16>;

    // The shape of each child in one context. Callers read every property
    // from it: describing a nested Boolean describes its whole subtree, so a
    // description per property would multiply at each level.
    static Shapes describeChildren(
        std::span<Query::ScorerSupplier* const> suppliers,
        const Query::PlanContext& buildContext) {
      Shapes shapes;
      shapes.reserve(suppliers.size());
      for (auto* supplier : suppliers) {
        if (supplier != nullptr) shapes.push_back(supplier->describeScorer(buildContext));
      }
      return shapes;
    }

    static bool anyMatchState(std::span<const Query::ScorerShape> shapes, Query::MatchState state) {
      return std::ranges::contains(shapes, state, &Query::ScorerShape::matchState);
    }

    static Query::ReportedTwoPhase disjunctionTwoPhase(
        std::span<const Query::ScorerShape> shapes,
        const Query::PlanContext& buildContext) {
      if (buildContext.disableBooleanTwoPhaseForTests
          || buildContext.disableDisjunctionTwoPhaseForTests) {
        return Query::ReportedTwoPhase::NO;
      }
      bool unknown = false;
      for (const auto& member : shapes) {
        if (member.matchState != Query::MatchState::NONEMPTY) continue;
        if (member.reportedTwoPhase == Query::ReportedTwoPhase::YES) {
          return Query::ReportedTwoPhase::YES;
        }
        unknown |= member.reportedTwoPhase
            == Query::ReportedTwoPhase::UNKNOWN;
      }
      return unknown ? Query::ReportedTwoPhase::UNKNOWN
                     : Query::ReportedTwoPhase::NO;
    }

    static Query::ClauseShape flatClauseShape(
        std::span<const Query::ScorerShape> shapes, bool windowFill) {
      bool unknown = false;
      for (const auto& member : shapes) {
        if (member.matchState != Query::MatchState::NONEMPTY) continue;
        bool direct = windowFill
            ? member.windowFillClause == Query::ClauseShape::DIRECT
            : member.directKind == Query::DirectScorerKind::TERM;
        if (direct) continue;
        bool memberUnknown = windowFill
            ? member.windowFillClause == Query::ClauseShape::UNKNOWN
            : member.directKind == Query::DirectScorerKind::UNKNOWN;
        if (!memberUnknown) return Query::ClauseShape::NONE;
        unknown = true;
      }
      return unknown ? Query::ClauseShape::UNKNOWN
                     : Query::ClauseShape::FLAT_DISJUNCTION;
    }

    // The union of children whose match states are all known: nothing, the
    // one child that can match, or a disjunction.
    static Query::ScorerShape unionShape(
        std::span<const Query::ScorerShape> shapes,
        const Query::PlanContext& buildContext) {
      constexpr auto matchState = &Query::ScorerShape::matchState;
      auto first = std::ranges::find(shapes, Query::MatchState::NONEMPTY, matchState);
      if (first == shapes.end()) return emptyShape();
      if (std::ranges::count(shapes, Query::MatchState::NONEMPTY, matchState) == 1) return *first;
      Query::ScorerShape shape = opaqueShape(
          Query::MatchState::NONEMPTY, disjunctionTwoPhase(shapes, buildContext));
      shape.windowFillClause = flatClauseShape(shapes, true);
      shape.termDisjunctionClause = flatClauseShape(shapes, false);
      return shape;
    }

    struct RequiredShape {
      Query::ScorerShape shape;
      // Whether only filters are required and each fills windows directly;
      // unset while that depends on an unknown shape.
      std::optional<bool> directFilters = false;
    };

    RequiredShape requiredShape(const ChildPlans& members) const {
      if (members.requiredUnsatisfiable || members.required.empty()) return {emptyShape()};
      Query::MatchState state = Query::MatchState::NONEMPTY;
      std::optional<bool> directFilters = mandatoryShapeSuppliers.empty();
      bool allTerms = true;
      Query::ScorerShape scoring;
      size_t scoringCount = 0;
      for (size_t i = 0; i < members.required.size(); i++) {
        const PullChildPlan& child = members.required[i];
        Query::ScorerShape shape = child.supplier->describeScorer(members.requiredContexts[i]);
        if (shape.matchState == Query::MatchState::EMPTY) return {emptyShape()};
        if (shape.matchState == Query::MatchState::UNKNOWN) state = Query::MatchState::UNKNOWN;
        if (directFilters != false && shape.windowFillClause != Query::ClauseShape::DIRECT) {
          if (shape.windowFillClause == Query::ClauseShape::UNKNOWN) directFilters = std::nullopt;
          else directFilters = false;
        }
        allTerms &= shape.directKind == Query::DirectScorerKind::TERM;
        if (child.scoring) {
          scoring = shape;
          scoringCount++;
        }
      }
      if (members.required.size() == 1 && scoringCount == 1) return {scoring};
      Query::ScorerShape shape = opaqueShape(state);
      // A conjunction hands its floor to a lone scoring clause unchanged.
      shape.competitiveFloorPays = scoringCount == 1 && scoring.competitiveFloorPays;
      if (allTerms) shape.termConjunctionClause = Query::ClauseShape::FLAT_CONJUNCTION;
      return {shape, directFilters};
    }

    Query::ScorerShape optionalShape(
        std::span<const Query::ScorerShape> shapes,
        const Query::PlanContext& buildContext,
        bool hasRequired, std::optional<bool> directFilters) const {
      auto count = std::ranges::count(
          shapes, Query::MatchState::NONEMPTY, &Query::ScorerShape::matchState);
      if (count < std::max(1, minShouldMatch)) return emptyShape();
      if (minShouldMatch > 1) return opaqueShape(Query::MatchState::NONEMPTY);
      Query::ScorerShape shape = unionShape(shapes, buildContext);
      if (count == 1) return shape;

      Query::ClauseShape termShape = shape.termDisjunctionClause;
      bool filteredUnionWandCandidate =
          !buildContext.disableFilteredUnionWandForTests
          && needsScores && minShouldMatch == 1
          && mandatoryShapeSuppliers.empty() && prohibitedSources.empty()
          && filterDensityRoutesToPull(
              shapeRequiredCost, segment.maxDoc());
      if (filteredUnionWandCandidate
          && (!directFilters.has_value()
              || termShape == Query::ClauseShape::UNKNOWN)) {
        Query::ScorerShape unresolved;
        unresolved.matchState = Query::MatchState::NONEMPTY;
        unresolved.directKind = Query::DirectScorerKind::OTHER;
        return unresolved;
      }
      bool useFilteredUnionWand = filteredUnionWandCandidate
          && *directFilters
          && termShape == Query::ClauseShape::FLAT_DISJUNCTION;
      bool plainExternalDisjunction =
          buildContext.demand.candidates
              != std::numeric_limits<int64_t>::max()
          && needsScores && !hasRequired && prohibitedSources.empty()
          && minShouldMatch <= 1;
      bool useMaxScoreDisjunction = needsScores && !hasRequired
          && prohibitedSources.empty() && minShouldMatch <= 1
          && !plainExternalDisjunction;
      if (useFilteredUnionWand || useMaxScoreDisjunction) {
        shape = opaqueShape(Query::MatchState::NONEMPTY);
        shape.competitiveFloorPays = useMaxScoreDisjunction;
        return shape;
      }

      if (needsScores && scorePolicy.kind == ScorePolicy::DISMAX && scorePolicy.tie == 0.0f) {
        // Heap children already use scalar iteration, so term floors do not
        // replace a vectorized score fill here.
        shape.competitiveFloorPays = termShape == Query::ClauseShape::FLAT_DISJUNCTION
            || std::ranges::any_of(shapes, &Query::ScorerShape::competitiveFloorPays);
      }
      return shape;
    }

    static Query::ReportedTwoPhase mandOptTwoPhase(
        Query::ScorerShape required, Query::ScorerShape optional,
        const Query::PlanContext& buildContext) {
      if (buildContext.disableBooleanTwoPhaseForTests) {
        return Query::ReportedTwoPhase::NO;
      }
      if (required.reportedTwoPhase == Query::ReportedTwoPhase::YES
          || optional.reportedTwoPhase == Query::ReportedTwoPhase::YES) {
        return Query::ReportedTwoPhase::YES;
      }
      if (required.reportedTwoPhase == Query::ReportedTwoPhase::NO
          && optional.reportedTwoPhase == Query::ReportedTwoPhase::NO) {
        return Query::ReportedTwoPhase::NO;
      }
      return Query::ReportedTwoPhase::UNKNOWN;
    }

    Query::PlanContext childPlanContext(
        const Query::PlanContext& parentContext,
        const Query::Demand& demand) const {
      Query::PlanContext childContext = parentContext;
      // Pull's local demand prices the approximation between seeks. Short
      // total exposure must not replace that approximation with verification.
      childContext.demand = demand.horizon == Query::ExecutionUse::PULL
          ? demand : demand.exposedTo(parentContext.expectedSpan, segment.maxDoc());
      childContext.membershipConsumption = Query::MembershipConsumption::WINDOWS;
      childContext.prefixUncertain = true;
      return childContext;
    }

    Query::PlanContext childPlanContext(
        const Query::PlanContext& parentContext,
        int64_t leadCost) const {
      return childPlanContext(
          parentContext, Query::Demand::fromLeadCost(
              leadCost, parentContext.demand.horizon));
    }

    static bool resettableChildren(const auto& children) {
      return std::all_of(children.begin(), children.end(), [](const auto& child) {
        return child.plan != nullptr && child.plan->supportsReset();
      });
    }

    class PullScorerPlan final : public Query::ScorerPlan {
      Supplier& supplier;
      std::span<PullChildPlan> required;
      std::span<PullChildPlan> optional;
      std::span<PullChildPlan> prohibited;
      int64_t requiredLeadCost;
      SourceGroup sourceGroup;
      bool requiredUnsatisfiable;

    protected:
      Query::Scorer* buildScorer(MemPool& targetPool) override {
        return buildScorer(targetPool, nullptr);
      }

      Query::Scorer* buildScorer(MemPool& targetPool, Query::ScoreFloorFactory* floorFactory) override {
        if (requiredUnsatisfiable) return nullptr;
        for (const PullChildPlan& child : prohibited) {
          QueryPrep::recordProhibitedCacheRoute(
              child.supplier,
              QueryPrep::ProhibitedCacheRouteFamily::PULL);
        }
        return assembleScorer(
            targetPool, supplier.segment, required, optional, prohibited,
            requiredLeadCost, sourceGroup, supplier.mandatoryShapeSuppliers.size(),
            supplier.filterSuppliers.size(),
            supplier.optionalSources.size(),
            supplier.prohibitedSources.size(), supplier.minShouldMatch,
            supplier.needsScores,
            demand().candidates
                != std::numeric_limits<int64_t>::max(),
            supplier.allowsPruning, supplier.scorePolicy, context(), floorFactory);
      }

    public:
      bool hasRequiredScoreOrder(const auto& entries) const {
        return std::ranges::equal(required, entries, [](const auto& pull, const auto& bulk) {
          return pull.scoring && pull.supplier == bulk.supplier;
        });
      }

      [[gnu::cold]] bool supportsReset() const noexcept override {
        return unscoredResetUse() && !supplier.needsScores && !requiredUnsatisfiable
            && resettableChildren(required)
            && resettableChildren(optional)
            && resettableChildren(prohibited);
      }

      PullScorerPlan(
          Supplier& supplier,
          const Query::PlanContext& planContext,
          const Query::ScorerShape& shape,
          int64_t cost,
          std::span<PullChildPlan> required,
          std::span<PullChildPlan> optional,
          std::span<PullChildPlan> prohibited,
          int64_t requiredLeadCost,
          SourceGroup sourceGroup,
          bool requiredUnsatisfiable)
        : Query::ScorerPlan(planContext, shape, cost),
          supplier(supplier), required(required), optional(optional),
          prohibited(prohibited), requiredLeadCost(requiredLeadCost),
          sourceGroup(sourceGroup), requiredUnsatisfiable(requiredUnsatisfiable) {}
    };

  public:
    Supplier(MemPool& pool, IndexReader::Segment& segment,
             std::span<Query::ScorerSupplier* const> mandatoryShapeSuppliers,
             std::span<const uint8_t> mandatoryScores,
             std::span<Query::SegmentSource* const> optionalSources,
             std::span<Query::SegmentSource* const> prohibitedSources,
             std::span<Query::ScorerSupplier* const> filterSuppliers,
             std::span<Query::ScorerSupplier* const>
                 optionalShapeSuppliers,
             std::span<Query::ScorerSupplier* const>
                 prohibitedShapeSuppliers,
             int64_t shapeRequiredCost,
             int minShouldMatch,
             bool needsScores,
             bool allowsPruning,
             bool uniformConstantCandidate,
             Query::SupplierExecutionMode executionMode,
             ScorePolicy scorePolicy)
      : pool(pool), segment(segment), mandatoryShapeSuppliers(mandatoryShapeSuppliers),
        mandatoryScores(mandatoryScores),
        optionalSources(optionalSources), prohibitedSources(prohibitedSources),
        filterSuppliers(filterSuppliers),
        optionalShapeSuppliers(optionalShapeSuppliers),
        prohibitedShapeSuppliers(prohibitedShapeSuppliers),
        shapeRequiredCost(shapeRequiredCost),
        minShouldMatch(minShouldMatch),
        needsScores(needsScores), allowsPruning(allowsPruning),
        uniformConstantCandidate(uniformConstantCandidate),
        scorePolicy(scorePolicy), executionMode(executionMode) {}

    int64_t cost() override { return pullCost(); }

    // cost(), which describing reads too.
    int64_t pullCost() const {
      int64_t maxDoc = segment.maxDoc();
      if (!mandatoryShapeSuppliers.empty() || !filterSuppliers.empty()) {
        int64_t requiredCost = maxDoc;
        for (auto* supplier : mandatoryShapeSuppliers) {
          if (supplier == nullptr) return 0;
          requiredCost = std::min(requiredCost, supplier->cost());
        }
        for (auto* supplier : filterSuppliers) {
          if (supplier == nullptr) return 0;
          requiredCost = std::min(requiredCost, supplier->cost());
        }
        if (minShouldMatch >= 1 && !optionalShapeSuppliers.empty()) {
          boost::container::small_vector<int64_t, 16> costs;
          for (auto* supplier : optionalShapeSuppliers) {
            costs.push_back(supplier == nullptr ? 0 : supplier->cost());
          }
          requiredCost = std::min(
              requiredCost,
              optionalCost(costs, minShouldMatch, maxDoc));
        }
        return requiredCost;
      }
      boost::container::small_vector<int64_t, 16> costs;
      for (auto* supplier : optionalShapeSuppliers) {
        costs.push_back(supplier == nullptr ? 0 : supplier->cost());
      }
      return optionalCost(costs, minShouldMatch, maxDoc);
    }

    int neededOptionals() const {
      return Weight::neededOptionals(minShouldMatch, !mandatoryShapeSuppliers.empty() || !filterSuppliers.empty());
    }

    // Unscored membership that filters or exclusions restrict window by window.
    bool hasRestrictedMembership() const {
      int needed = neededOptionals();
      return !needsScores && needed <= 1 && optionalSources.empty() == (needed < 1)
          && (!mandatoryShapeSuppliers.empty() || !optionalSources.empty())
          && (!prohibitedSources.empty() || !filterSuppliers.empty());
    }

    // Fraction of the segment matching an optional group under child
    // independence. Adds the children's work and yield knowledge to work; a
    // minimum-should-match cap bounds the group but does not estimate it.
    static double optionalYield(std::span<Query::ScorerSupplier* const> optional,
                                int minShouldMatch, int32_t maxDoc, MembershipWork& work) {
      double universe = (double)std::max(1, maxDoc);
      double missing = 1;
      double sum = 0;
      for (auto* child : optional) {
        if (child == nullptr) continue;
        auto childWork = child->membershipWork(maxDoc);
        missing *= 1 - childWork.matches / universe;
        sum += childWork.matches;
        work.addWork(childWork);
        work.knownMatches &= childWork.knownMatches;
      }
      double yield = 1 - missing;
      if (minShouldMatch > 1) {
        yield = std::min(yield, sum / minShouldMatch / universe);
        work.knownMatches = false;
      }
      return yield;
    }

    MembershipWork membershipWork(int32_t maxDoc) override {
      MembershipWork work{(double)maxDoc, 0, 0, 42, 128, 0, true};
      double universe = (double)std::max(1, maxDoc);
      bool required = !mandatoryShapeSuppliers.empty() || !filterSuppliers.empty();
      auto intersect = [&](auto suppliers) {
        for (auto* child : suppliers) {
          if (child == nullptr) { work.matches = 0; continue; }
          auto childWork = child->membershipWork(maxDoc);
          work.matches *= childWork.matches / universe;
          work.addWork(childWork);
          work.knownMatches &= childWork.knownMatches;
          // Every match lies inside each required clause's hull.
          work.hull = std::min(work.hull, childWork.hull);
        }
      };
      intersect(mandatoryShapeSuppliers);
      intersect(filterSuppliers);
      if (!required || minShouldMatch > 0) {
        work.matches *= optionalYield(optionalShapeSuppliers, minShouldMatch, maxDoc, work);
      }
      for (auto* child : prohibitedShapeSuppliers) {
        if (child == nullptr) continue;
        auto childWork = child->membershipWork(maxDoc);
        work.matches *= 1 - childWork.matches / universe;
        work.addWork(childWork);
        work.knownMatches &= childWork.knownMatches;
      }
      // Child independence is a yield prior, never a membership claim.
      // Round observations replace it when correlation makes it optimistic.
      work.produce += 8 * work.matches;
      return work;
    }

    Query::ScorerShape describeScorer(
        const Query::PlanContext& buildContext) const override {
      skipCount(SkipStats::booleanDescriptions);
      bool hasRequired = !mandatoryShapeSuppliers.empty()
          || !filterSuppliers.empty();
      Query::PlanContext unboundedContext = childPlanContext(
          buildContext, std::numeric_limits<int64_t>::max());
      ChildPlans members = childPlans(pool, buildContext);
      auto [required, directFilters] = requiredShape(members);
      if (hasRequired
          && required.matchState == Query::MatchState::EMPTY) {
        return maskSupplierAccess(required);
      }
      Shapes optionals = describeChildren(optionalShapeSuppliers, unboundedContext);
      if (anyMatchState(optionals, Query::MatchState::UNKNOWN)) {
        auto shape = maskSupplierAccess({});
        // A union of exact children stays exact even when resolving may
        // elide some children or leave just one of them.
        if ((!hasRequired || required.reportedTwoPhase == Query::ReportedTwoPhase::NO)
            && std::ranges::all_of(optionals, [](const auto& member) {
              return member.matchState == Query::MatchState::EMPTY
                  || member.reportedTwoPhase == Query::ReportedTwoPhase::NO;
            })) shape.reportedTwoPhase = Query::ReportedTwoPhase::NO;
        return shape;
      }

      Query::ScorerShape optional =
          optionalShape(optionals, buildContext, hasRequired, directFilters);
      bool optionalsConstrain = neededOptionals() >= 1;
      Query::ScorerShape positive;
      if (!hasRequired) {
        positive = optional;
      } else if (optional.matchState == Query::MatchState::EMPTY) {
        if (optionalsConstrain && !optionalSources.empty()) {
          positive = emptyShape();
        } else {
          positive = required;
        }
      } else if (!optionalsConstrain) {
        Query::MatchState state = required.matchState;
        positive = opaqueShape(
            state, mandOptTwoPhase(required, optional, buildContext));
      } else {
        positive = opaqueShape(required.matchState);
        bool requiredScores = std::any_of(mandatoryScores.begin(), mandatoryScores.end(),
                                          [](uint8_t scores) { return scores != 0; });
        positive.competitiveFloorPays = !requiredScores && optional.competitiveFloorPays;
      }
      if (positive.matchState == Query::MatchState::EMPTY) {
        return maskSupplierAccess(positive);
      }

      Shapes exclusions = describeChildren(prohibitedShapeSuppliers, unboundedContext);
      if (anyMatchState(exclusions, Query::MatchState::UNKNOWN)) {
        // Excluding is exact to its parent. If the positive side is already
        // exact, eliding an empty exclusion cannot change that protocol.
        if (positive.reportedTwoPhase == Query::ReportedTwoPhase::NO) {
          auto shape = opaqueShape(positive.matchState);
          shape.competitiveFloorPays = positive.competitiveFloorPays;
          return maskSupplierAccess(shape);
        }
        return maskSupplierAccess({});
      }
      if (anyMatchState(exclusions, Query::MatchState::NONEMPTY)) {
        bool floorPays = positive.competitiveFloorPays;
        positive = opaqueShape(positive.matchState);
        positive.competitiveFloorPays = floorPays;
      }
      if (scorePolicy.kind == ScorePolicy::DISMAX) {
        bool floorPays = positive.competitiveFloorPays;
        positive = opaqueShape(positive.matchState, positive.reportedTwoPhase);
        positive.competitiveFloorPays = floorPays;
      }
      return maskSupplierAccess(positive);
    }

    Query::VerificationWork verificationWork(
        const Query::PlanContext& buildContext) const override {
      ChildPlans members = childPlans(pool, buildContext);
      Query::VerificationWork result = Query::VerificationWork::ABSENT;
      auto merge = [&](Query::VerificationWork next) {
        if (next == Query::VerificationWork::PRESENT
            || result == Query::VerificationWork::ABSENT
            || (result == Query::VerificationWork::UNKNOWN
                && next == Query::VerificationWork::PARTIAL)) {
          result = next;
        }
      };
      auto summarize = [&](
          std::span<Query::ScorerSupplier* const> suppliers,
          const Query::PlanContext& context) {
        Query::VerificationWork next =
            mergeVerificationWork(suppliers, context);
        merge(next);
      };
      for (const PullChildPlan& child : members.required) {
        merge(mergeVerificationWork(std::span(&child.supplier, 1),
                                    members.contextOf(child.supplier)));
      }

      bool hasRequired = !mandatoryShapeSuppliers.empty()
          || !filterSuppliers.empty();
      Query::PlanContext unboundedContext = childPlanContext(
          buildContext, std::numeric_limits<int64_t>::max());
      if (minShouldMatch >= 1 || !hasRequired) {
        Query::VerificationWork optional = mergeVerificationWork(
            optionalShapeSuppliers, unboundedContext);
        if (optional == Query::VerificationWork::PRESENT) {
          size_t liveOptionals = std::count_if(
              optionalShapeSuppliers.begin(), optionalShapeSuppliers.end(),
              [](auto* supplier) { return supplier != nullptr; });
          int requiredOptionals = std::max(1, minShouldMatch);
          if (requiredOptionals < (int)liveOptionals) {
            optional = Query::VerificationWork::PARTIAL;
          }
        }
        merge(optional);
      }
      summarize(prohibitedShapeSuppliers, unboundedContext);
      return result;
    }

    Query::UnresolvedSupplierCause unresolvedScorerCause(
        const Query::PlanContext& buildContext) const override {
      ChildPlans members = childPlans(pool, buildContext);
      for (auto suppliers : {
               mandatoryShapeSuppliers, filterSuppliers}) {
        for (auto* supplier : suppliers) {
          if (supplier == nullptr) continue;
          const Query::PlanContext& context = members.contextOf(supplier);
          if (supplier->describeScorer(context).hasUnknown()) {
            return supplier->unresolvedScorerCause(context);
          }
        }
      }
      Query::PlanContext unboundedContext = childPlanContext(
          buildContext, std::numeric_limits<int64_t>::max());
      for (auto suppliers : {
               optionalShapeSuppliers, prohibitedShapeSuppliers}) {
        for (auto* supplier : suppliers) {
          if (supplier != nullptr
              && supplier->describeScorer(unboundedContext).hasUnknown()) {
            return supplier->unresolvedScorerCause(unboundedContext);
          }
        }
      }
      return Query::UnresolvedSupplierCause::OTHER;
    }

    bool fillExpansionMemo(
        const Query::PlanContext& buildContext) override {
      bool filled = fillExpansionMemos(
          mandatoryShapeSuppliers, buildContext);
      filled = fillExpansionMemos(filterSuppliers, buildContext)
          || filled;
      filled = fillExpansionMemos(optionalShapeSuppliers, buildContext)
          || filled;
      filled = fillExpansionMemos(prohibitedShapeSuppliers, buildContext)
          || filled;
      return filled;
    }

    Query::ScorerPlan* resolve(
        MemPool& planPool,
        const Query::PlanContext& planContext) override {
      int64_t resolvedCost = cost();
      ChildPlans plans = childPlans(planPool, planContext);
      auto& required = plans.required;
      auto& optional = plans.optional;
      boost::container::small_vector<PullChildPlan, 16> prohibited;
      bool requiredUnsatisfiable = plans.requiredUnsatisfiable;
      int64_t requiredLeadCost = required.empty()
          ? std::numeric_limits<int64_t>::max() : required.front().cost;
      for (Query::ScorerSupplier* child : prohibitedShapeSuppliers) {
        if (child != nullptr) {
          prohibited.push_back({0, child, nullptr, false});
        }
      }

      auto requiredPlans =
          planPool.make_span<PullChildPlan>(required.size());
      auto optionalPlans =
          planPool.make_span<PullChildPlan>(optional.size());
      auto prohibitedPlans =
          planPool.make_span<PullChildPlan>(prohibited.size());
      std::copy(required.begin(), required.end(), requiredPlans.begin());
      std::copy(optional.begin(), optional.end(), optionalPlans.begin());
      std::copy(prohibited.begin(), prohibited.end(), prohibitedPlans.begin());

      SourceGroup sourceGroup;
      if (!requiredUnsatisfiable) {
        // Required clauses are advanced to the Boolean's candidates, so their
        // demand is its lead (see childPlans). requiredLeadCost stays the
        // required side's own lead.
        for (size_t i = 0; i < requiredPlans.size(); i++) {
          PullChildPlan& child = requiredPlans[i];
          child.plan = child.supplier->resolve(planPool, plans.requiredContexts[i]);
          assert(child.plan != nullptr);
          // The conjunction iterates each clause's resolved cost, which for
          // a two-phase clause is its approximation, not its match estimate.
          child.cost = child.plan->cost();
        }
        Query::PlanContext unboundedContext = childPlanContext(
            planContext, std::numeric_limits<int64_t>::max());
        // Each clause priced its siblings as iterating their supplier costs,
        // so the conjunction must keep a clause that does to lead. When every
        // required clause iterates more (a verifier walks its documents with
        // a value) and no optional group constrains, the lowest-yield one
        // leads unbounded, which makes it produce.
        bool groupConstrains = minShouldMatch >= 1 && !optionalPlans.empty();
        if (!groupConstrains && !requiredPlans.empty()
            && std::all_of(requiredPlans.begin(), requiredPlans.end(),
                [](const PullChildPlan& child) { return child.cost > child.supplier->cost(); })) {
          auto yield = [&](const PullChildPlan& child) {
            return child.supplier->membershipWork(segment.maxDoc()).matches;
          };
          PullChildPlan& lead = *std::min_element(
              requiredPlans.begin(), requiredPlans.end(),
              [&](const PullChildPlan& left, const PullChildPlan& right) {
                return yield(left) < yield(right);
              });
          lead.plan = lead.supplier->resolve(planPool, unboundedContext);
          assert(lead.plan != nullptr);
          lead.cost = lead.plan->cost();
        }
        std::stable_sort(
            requiredPlans.begin(), requiredPlans.end(),
            [](const PullChildPlan& left, const PullChildPlan& right) {
              return left.cost < right.cost;
            });
        for (PullChildPlan& child : optionalPlans) {
          child.plan = child.supplier->resolve(
              planPool, unboundedContext);
          assert(child.plan != nullptr);
          if (minShouldMatch >= 1) child.cost = child.plan->cost();
        }
        for (PullChildPlan& child : prohibitedPlans) {
          child.plan = child.supplier->resolve(
              planPool, unboundedContext);
          assert(child.plan != nullptr);
        }
        if (groupConstrains) sourceGroup = planSourceGroup(planPool, requiredPlans, optionalPlans);
        resolvedCost = iteratedCost(requiredPlans, optionalPlans);
      }

      Query::ScorerShape shape = describeScorer(planContext);
      // Still open when a child that may match nothing stands beside a
      // verifier. next() and advance() are right for either kind.
      if (shape.reportedTwoPhase == Query::ReportedTwoPhase::UNKNOWN) {
        shape.reportedTwoPhase = Query::ReportedTwoPhase::NO;
      }
      return planPool.make<PullScorerPlan>(
          *this, planContext, shape, resolvedCost,
          requiredPlans, optionalPlans, prohibitedPlans,
          requiredLeadCost, sourceGroup, requiredUnsatisfiable);
    }

    // A required clause a source group may hold as a source: single-phase
    // and unscored.
    static bool unscoredSource(const PullChildPlan& child) {
      return !child.scoring
          && child.plan->shape().reportedTwoPhase != Query::ReportedTwoPhase::YES;
    }

    // The source group nestSourceGroup builds facing a constraining optional
    // group: the single-phase unscored required clauses, when two or more, as
    // their intersection placed by what it emits; and, when that source leads,
    // at most one verifier confirmed inside (sourceGroupVerifier). None when
    // neither applies.
    SourceGroup planSourceGroup(MemPool& planPool, std::span<const PullChildPlan> required,
                                std::span<const PullChildPlan> optional) const {
      boost::container::small_vector<int64_t, 16> sourceCosts, others;
      for (const PullChildPlan& child : required) {
        (unscoredSource(child) ? sourceCosts : others).push_back(child.cost);
      }
      if (sourceCosts.empty()) return {};
      int64_t cost = sourceCosts.size() == 1 ? sourceCosts[0]
          : nestedCost(sourceCosts[0], sourceCosts, segment.maxDoc());
      auto members = planPool.make_span<uint8_t>(required.size());
      for (size_t i = 0; i < required.size(); i++) members[i] = unscoredSource(required[i]);
      SourceGroup group{members, cost, nestedPosition(cost, others), false};
      if (group.position == 0) {
        auto [verifier, matches] = sourceGroupVerifier(required, optional, cost);
        if (verifier >= 0) {
          members[(size_t)verifier] = 1;
          std::array<int64_t, 2> outputs{cost, matches};
          group.cost = nestedCost(cost, outputs, segment.maxDoc());
          group.verified = true;
        }
      }
      if (sourceCosts.size() < 2 && !group.verified) return {};
      return group;
    }

    // The verifier worth confirming inside a leading source, and its
    // estimated matches, or -1. Only shapes whose work is described: the one
    // two-phase required clause, unscored, its arm quoting a check price
    // (ScorerShape::verificationPoints); a source whose members each estimate
    // their yield and their docid support (MembershipWork::knownHull), since
    // grouped the source produces every document up to each confirmed one
    // where flat it leaps the union's gaps, and an exact producer can hide
    // other work (a nested Boolean's own verifiers); and siblings that walk
    // term postings, scored required terms and a minimum-should-match-1 union
    // of terms. Anything else keeps the flat schedule.
    //
    // Both schedules follow one leapfrog model, the source's E documents
    // uniform in its hull: a sibling takes a target at each document of the
    // stream reaching it that it holds (its density in the hull) and one per
    // gap of its own the rest land in (siblingTargets). Flat, the stream is
    // the source's documents and the verifier checks those every sibling
    // holds; grouped, the stream is the confirmed ones and the group scans
    // about 1/pass source documents per target its first sibling takes, at
    // most E and never fewer than flat, and each document it hands the parent
    // crosses one more conjunction. The verifier joins when the sibling work
    // it spares (siblingWork, at PULL_STEP_POINTS and PULL_BLOCK_POINTS) is
    // positive and exceeds SOURCE_GROUP_MARGIN times the work it adds.
    std::pair<int, int64_t> sourceGroupVerifier(
        std::span<const PullChildPlan> required, std::span<const PullChildPlan> optional,
        int64_t sourceCost) const {
      constexpr std::pair<int, int64_t> none{-1, 0};
      if (disableSourceGroupingForTests || minShouldMatch != 1) return none;
      auto term = [](const PullChildPlan& child) {
        return child.plan->shape().directKind == Query::DirectScorerKind::TERM;
      };
      boost::container::small_vector<int64_t, 16> members;
      for (const PullChildPlan& child : optional) {
        if (!term(child)) return none;
        members.push_back(child.cost);
      }
      int64_t groupCost = optionalCost(members, minShouldMatch, segment.maxDoc());
      if (members.empty() || groupPosition(std::span<const int64_t>(&sourceCost, 1), groupCost) != 1) {
        return none;
      }
      int verifier = -1;
      boost::container::small_vector<int64_t, 8> terms;
      for (size_t i = 0; i < required.size(); i++) {
        const PullChildPlan& child = required[i];
        if (unscoredSource(child)) continue;
        if (child.plan->shape().reportedTwoPhase == Query::ReportedTwoPhase::YES) {
          if (verifier >= 0 || child.scoring || !child.plan->shape().verificationPoints) return none;
          verifier = (int)i;
        } else if (term(child)) {
          terms.push_back(child.cost);
        } else {
          return none;
        }
      }
      if (verifier < 0) return none;
      double maxDoc = (double)std::max(1, segment.maxDoc());
      boost::container::small_vector<double, 8> yields;
      double hull = 1;
      for (const PullChildPlan& child : required) {
        if (!unscoredSource(child)) continue;
        auto work = child.supplier->membershipWork(segment.maxDoc());
        if (!work.knownMatches || !work.knownHull) return none;
        yields.push_back(std::clamp(work.matches / maxDoc, 0.0, 1.0));
        hull = std::min(hull, std::clamp(work.hull, 0.0, 1.0));
      }
      const PullChildPlan& check = required[(size_t)verifier];
      double matches = std::clamp(
          check.supplier->membershipWork(segment.maxDoc()).matches, 0.0, (double)check.cost);
      if (forceSourceGroupingForTests) return {verifier, (int64_t)std::ceil(matches)};
      double emitted = maxDoc * conjunctionYield(yields);
      double pass = matches / maxDoc;
      // The siblings in the parent's order: by cost, the scored terms before
      // the union on ties (groupPosition).
      struct Sibling {
        int64_t cost;
        bool group;
      };
      boost::container::small_vector<Sibling, 8> siblings;
      for (int64_t cost : terms) siblings.push_back({cost, false});
      siblings.push_back({groupCost, true});
      std::stable_sort(siblings.begin(), siblings.end(),
          [](const Sibling& a, const Sibling& b) { return a.cost < b.cost; });
      double flat = emitted, grouped = emitted * pass, together = 1, spared = 0, rounds = -1;
      for (const Sibling& sibling : siblings) {
        boost::container::small_vector<double, 8> postings;
        if (sibling.group) {
          for (int64_t member : members) postings.push_back((double)member);
        } else {
          postings.push_back((double)sibling.cost);
        }
        // Membership is the members' independent union, iteration their
        // postings.
        double total = 0;
        double missed = 1;
        for (double member : postings) {
          total += member;
          missed *= 1 - std::min(1.0, member / maxDoc);
        }
        double density = 1 - missed;
        double flatTargets = siblingTargets(flat, density, total * hull);
        double groupedTargets = siblingTargets(grouped, density, total * hull);
        if (rounds < 0) rounds = groupedTargets;
        for (double member : postings) {
          SiblingWork before = siblingWork(member, flatTargets, hull, segment.maxDoc());
          SiblingWork after = siblingWork(member, groupedTargets, hull, segment.maxDoc());
          spared += (before.advances - after.advances) * PULL_STEP_POINTS
              + (before.blocks - after.blocks) * PULL_BLOCK_POINTS;
        }
        together *= density;
        flat *= density;
        grouped *= density;
      }
      double checkedBeside = emitted * together;
      double checkedInside = pass > 0 ? std::min(emitted, rounds / pass) : emitted;
      // Each document the group hands its parent also crosses its exact
      // conjunction, an advance call's worth.
      double added = std::max(0.0, checkedInside - checkedBeside)
          * *check.plan->shape().verificationPoints + rounds * PULL_STEP_POINTS;
      if (spared <= 0 || spared <= SOURCE_GROUP_MARGIN * added) return none;
      return {verifier, (int64_t)std::ceil(matches)};
    }

    // What the resolved Boolean iterates: its cheapest required clause, or
    // the optional group when that constrains.
    int64_t iteratedCost(std::span<const PullChildPlan> required,
                         std::span<const PullChildPlan> optional) {
      int64_t lead = required.empty() ? std::numeric_limits<int64_t>::max()
          : required.front().cost;
      if ((required.empty() || minShouldMatch >= 1) && !optional.empty()) {
        boost::container::small_vector<int64_t, 16> group;
        for (const PullChildPlan& child : optional) group.push_back(child.plan->cost());
        lead = std::min(lead, optionalCost(group, minShouldMatch, segment.maxDoc()));
      }
      return lead == std::numeric_limits<int64_t>::max() ? cost() : lead;
    }

    // Fraction of the segment surviving a conjunction of clauses with these
    // selectivities. Clauses of a real query co-occur, so independence
    // undercounts; exponential backoff raises the most selective clause to
    // the power 1 and each next one to half the previous exponent. On the
    // 5M-document board's pull conjunctions (2026-10-28) it estimated the
    // candidates reaching a verifier at 0.85x of actual (rms factor 2.9);
    // independence gave 0.06x and the lead's cost 9.4x.
    static double conjunctionYield(std::span<const double> selectivities) {
      boost::container::small_vector<double, 16> sorted(
          selectivities.begin(), selectivities.end());
      std::sort(sorted.begin(), sorted.end());
      double yield = 1;
      double weight = 1;
      for (double selectivity : sorted) {
        yield *= std::pow(std::clamp(selectivity, 0.0, 1.0), weight);
        weight /= 2;
      }
      return yield;
    }

    // Distinct bins, of n equally likely, that t uniform draws land in.
    static double occupancy(double t, double n) {
      return n <= 0 ? 0 : n * (1 - std::exp(-std::max(t, 0.0) / n));
    }

    // Targets a leapfrogging sibling takes from a stream of `docs` documents
    // spread over its candidates' hull: one at each it holds (`density` of
    // the hull) and one per gap of its `inside` documents there the others
    // land in.
    static double siblingTargets(double docs, double density, double inside) {
      return docs * density + occupancy(docs * (1 - density), inside);
    }

    struct SiblingWork {
      double advances;
      double blocks;
    };

    // What a sibling term of `postings` documents does advanced to `targets`
    // targets spread over the candidates' hull: an advance call per gap of
    // its documents inside the hull a target lands in, and a decoded block
    // per posting block meeting the hull a target lands in. The hull is
    // taken as numeric leaves of LEAF_ZONE_SIZE values (documents, for a
    // dense single-valued column) scattered independently at density `hull`,
    // which a block spanning S docids meets with probability
    // 1 - (1 - hull)^(1 + S / LEAF_ZONE_SIZE). That models a scattered range;
    // a contiguous docid window meets fewer blocks (its share plus the
    // boundary ones), which a scalar hull cannot tell apart. Checked against
    // measured advances and decoded blocks, flat and grouped, on the
    // two-filter boards (hugin, 2026-10-29).
    static SiblingWork siblingWork(double postings, double targets, double hull, int32_t maxDoc) {
      double universe = (double)std::max(1, maxDoc);
      double span = Postings::DOCS_BLOCK_SIZE * universe / std::max(1.0, postings);
      double reach = 1 - std::pow(1 - std::clamp(hull, 0.0, 1.0),
                                  1 + span / NumColumnFormat::LEAF_ZONE_SIZE);
      return {occupancy(targets, postings * hull),
              occupancy(targets, postings / Postings::DOCS_BLOCK_SIZE * reach)};
    }

    struct PullDemand {
      // The pull conjunction work that producing the clause would spare.
      double sparedWork;
      // The candidates reaching the clause if it verifies: the conjunction
      // of the other approximations, every document when there are none.
      double candidates;
    };

    // For each required clause, its pull demand priced from its yield and
    // hull: the lead's emissions it skips by leapfrogging, to at most its
    // yield and the lead's documents inside its hull; the advances of
    // siblings for the candidates it rejects (placed after it) or that lie
    // outside its hull (placed before it); and the candidates it faces when
    // verifying. Approximations are expanded as the conjunction expands them.
    boost::container::small_vector<PullDemand, 16> pullDemands(
        MemPool& planPool, const Query::PlanContext& context,
        std::span<const PullChildPlan> required,
        std::span<const PullChildPlan> optional) const {
      struct Approximation {
        int64_t cost;
        // Posting lists one advance moves: an optional group's children.
        double postings;
        size_t owner;
      };
      boost::container::small_vector<Approximation, 16> approximations;
      boost::container::small_vector<int64_t, 16> costs;
      for (size_t i = 0; i < required.size(); i++) {
        costs.clear();
        required[i].supplier->approximationCosts(planPool, context, costs);
        for (int64_t cost : costs) approximations.push_back({cost, 1.0, i});
      }
      if (minShouldMatch >= 1 && !optional.empty()) {
        boost::container::small_vector<int64_t, 16> group;
        for (const PullChildPlan& child : optional) group.push_back(child.cost);
        approximations.push_back({optionalCost(group, minShouldMatch, segment.maxDoc()),
                                  (double)optional.size(), required.size()});
      }
      std::stable_sort(approximations.begin(), approximations.end(),
          [](const Approximation& a, const Approximation& b) { return a.cost < b.cost; });
      double maxDoc = (double)std::max(1, segment.maxDoc());
      boost::container::small_vector<PullDemand, 16> demands(required.size(), {0, -1});
      boost::container::small_vector<double, 16> selectivities;
      for (size_t i = 0; i < required.size(); i++) {
        auto work = required[i].supplier->membershipWork(segment.maxDoc());
        double yield = std::clamp(work.matches, 0.0, maxDoc);
        double hull = std::clamp(work.hull, yield / maxDoc, 1.0);
        double& spared = demands[i].sparedWork;
        selectivities.clear();
        for (const Approximation& a : approximations) {
          if (a.owner == i) continue;
          double cost = std::min((double)a.cost, maxDoc);
          if (selectivities.empty()) {
            // The lead the clause leaves when it verifies.
            spared += (cost - std::min(cost * hull, yield)) * a.postings * PULL_LEAD_STEP_POINTS;
          } else {
            double survivors = maxDoc * conjunctionYield(selectivities);
            double kept = cost > yield ? yield / maxDoc : hull;
            spared += survivors * (1 - kept) * a.postings * PULL_ADVANCE_POINTS;
          }
          selectivities.push_back(cost / maxDoc);
        }
        demands[i].candidates = maxDoc * conjunctionYield(selectivities);
      }
      return demands;
    }

    Query::PlanContext makePlanContext(
        const Query::Demand& demand) const override {
      return scorerBuildContext(demand);
    }

    DocSet* exactDocSet() override {
      // Apply the filter-clause test hook to the degenerate single-filter
      // DocSet path as well.
      if (!needsScores && disableFilterClauseCountForTests) {
        return nullptr;
      }
      if (!mandatoryShapeSuppliers.empty() || !optionalSources.empty()
          || !prohibitedSources.empty() || filterSuppliers.size() != 1
          || filterSuppliers[0] == nullptr || minShouldMatch != 0) {
        return nullptr;
      }
      return filterSuppliers[0]->exactDocSet();
    }

    Query::ScorerSupplier::ExactCountTopKCosts
    exactCountTopKCosts() override {
      if (!mandatoryShapeSuppliers.empty() || optionalSources.size() < 2
          || !prohibitedSources.empty() || filterSuppliers.size() != 1
          || filterSuppliers[0] == nullptr || minShouldMatch != 1) {
        return {};
      }
      return {
        filterSuppliers[0]->cost(),
        optionalCost(
            pool, segment, optionalSources, minShouldMatch,
            segment.maxDoc())
      };
    }

    // Fraction of the segment that the exclusions leave, all if one of them
    // does not know what it matches.
    double notExcluded() const {
      if (prohibitedShapeSuppliers.empty()) return 1;
      MembershipWork work{0, 0, 0, 0, 0, 0, true};
      double excluded = optionalYield(prohibitedShapeSuppliers, 1, segment.maxDoc(), work);
      return work.knownMatches ? 1 - excluded : 1;
    }

    enum class ConjunctionMode : uint8_t {
      SCORED_BODY,
      EXHAUSTIVE,
      CANDIDATE,
    };

    enum class EnclosingFilters : uint8_t {
      NOT_SUPPLIED,
      CONSUMED,
    };

    struct ConjunctionBulkResult {
      BulkScorer* bulk;
      ConjunctionRoute route;
      EnclosingFilters enclosingFilters;

      ConjunctionBulkResult(
          BulkScorer* bulk, ConjunctionRoute route,
          EnclosingFilters enclosingFilters)
          : bulk(bulk), route(route),
            enclosingFilters(enclosingFilters) {
        assert(bulk != nullptr);
      }

      bool usesCandidateRoute() const {
        return route == ConjunctionRoute::CANDIDATE_DOC_SET_FILTER
            || route == ConjunctionRoute::CANDIDATE_POSTINGS_FILTER
            || route == ConjunctionRoute::CANDIDATE_SCORING_TERM;
      }
    };

    using MaybeConjunctionBulk = std::optional<ConjunctionBulkResult>;

    using AcceptedConjunctionRoutes = uint32_t;

    enum class ConjunctionPlanStatus : uint8_t {
      READY,
      DECLINED,
      NO_MATCH,
    };

    struct BooleanBulkBuildState : BulkBuildState {
      enum class Kind : uint8_t {
        CONJUNCTION,
        MAND_OPT,
        MAX_SCORE,
        FILTERED_DISJUNCTION,
        EXACT_FILTERED_MAND_OPT,
        FILTERED_BODY,
        FILTER_ONLY,
        DELEGATE_CHILD,
      };

      Kind kind;

      explicit BooleanBulkBuildState(Kind kind) : kind(kind) {}
    };

    struct PlannedEntry {
      int64_t cost;
      Query::ScorerSupplier* supplier;
      Query::ScorerShape shape;
      bool optionalGroup;
      bool filter;
      bool docSetFilter;
      bool scoring;
      size_t order;
      Query::PlanContext buildContext = {};
      Query::ScorerPlan* plan = nullptr;
    };

    struct PlannedSupplier {
      Query::ScorerSupplier* supplier;
      Query::ScorerShape shape;
      Query::PlanContext buildContext = {};
      Query::ScorerPlan* plan = nullptr;
    };

    struct ConjunctionPlan : BooleanBulkBuildState {
      ConjunctionMode mode = ConjunctionMode::SCORED_BODY;
      ConjunctionRoute route = ConjunctionRoute::GENERIC;
      BulkUse use = BulkUse::MATCH_WINDOWS;
      EnclosingFilters enclosingFilters = EnclosingFilters::NOT_SUPPLIED;
      std::span<PlannedEntry> entries;
      std::span<PlannedSupplier> candidateFilters;
      std::span<PlannedSupplier> optionalGroup;
      std::span<PlannedSupplier> prohibited;
      int64_t leadCost = 0;
      int64_t nonLeadCost = 0;
      bool hasOptionalGroup = false;
      bool termFeed = false;
      bool docSetSparseEligible = false;
      bool recordConjunctionConstruction = false;
      bool hasDirectDenseClause = false;
      bool negatedCount = false;
      Query::ScorerPlan* independentLeadPlan = nullptr;
      Query::UnresolvedSupplierCause unresolvedCause =
          Query::UnresolvedSupplierCause::NONE;

      ConjunctionPlan()
        : BooleanBulkBuildState(
              BooleanBulkBuildState::Kind::CONJUNCTION) {}
    };

    struct MandOptPlan : BooleanBulkBuildState {
      PlannedSupplier mandatory;
      std::span<PlannedSupplier> optional;
      std::span<int64_t> optionalLeadCosts;
      int64_t mandatoryCost = 0;

      MandOptPlan()
        : BooleanBulkBuildState(Kind::MAND_OPT) {}
    };

    enum class MaxScoreCountRoute : uint8_t {
      ORDINARY,
      DISJUNCTION_IDENTITY,
      DISJUNCTION_OF_CONJUNCTIONS,
    };

    enum class DisjunctionIdentityFallback : uint8_t {
      NONE,
      DELETES,
      NON_TERM,
      PROFITABILITY,
    };

    struct MaxScorePlan : BooleanBulkBuildState {
      std::span<PlannedSupplier> optional;
      std::span<int64_t> optionalCosts;
      std::span<PlannedSupplier> prohibited;
      int64_t aggregateClauseCost = 0;
      MaxScoreCountRoute countRoute = MaxScoreCountRoute::ORDINARY;
      DisjunctionIdentityFallback identityFallback =
          DisjunctionIdentityFallback::NONE;
      size_t identityLargestIndex = 0;
      bool uniformConstantCandidate = false;

      MaxScorePlan()
        : BooleanBulkBuildState(Kind::MAX_SCORE) {}
    };

    struct FilteredDisjunctionPlan : BooleanBulkBuildState {
      PlannedSupplier filter{};
      DocSet* filterDocs = nullptr;
      bool arrayFilterFeed = false;
      bool postingsFilterFeed = false;
      std::span<PlannedSupplier> optional;

      FilteredDisjunctionPlan()
        : BooleanBulkBuildState(Kind::FILTERED_DISJUNCTION) {}
    };

    enum class FilteredDisjunctionDisposition : uint8_t {
      DECLINED,
      BULK,
      TWO_PHASE_PULL,
    };

    struct FilteredDisjunctionPlanningResult {
      BulkPlan plan;
      FilteredDisjunctionDisposition disposition;
    };

    struct ExactFilteredMandOptPlan : BooleanBulkBuildState {
      ConjunctionPlan* required = nullptr;
      std::span<PlannedSupplier> optional;

      ExactFilteredMandOptPlan()
        : BooleanBulkBuildState(Kind::EXACT_FILTERED_MAND_OPT) {}
    };

    struct FilteredBodyPlan : BooleanBulkBuildState {
      Query::ScorerSupplier* bodySupplier = nullptr;
      BulkPlan bodyPlan;
      std::span<PlannedSupplier> filters;
      DocSet* exactFilter = nullptr;
      int64_t filterCost = 0;
      bool probe = false;

      FilteredBodyPlan()
        : BooleanBulkBuildState(Kind::FILTERED_BODY) {}
    };

    struct PlannedBulkSupplier {
      Query::ScorerSupplier* supplier = nullptr;
      int64_t cost = 0;
      BulkPlan plan;
    };

    struct FilterOnlyPlan : BooleanBulkBuildState {
      std::span<PlannedBulkSupplier> filters;

      FilterOnlyPlan()
        : BooleanBulkBuildState(Kind::FILTER_ONLY) {}
    };

    struct DelegateChildPlan : BooleanBulkBuildState {
      Query::ScorerSupplier* child = nullptr;
      BulkPlan childPlan;

      DelegateChildPlan()
        : BooleanBulkBuildState(Kind::DELEGATE_CHILD) {}
    };

    struct ConjunctionPlanningResult {
      ConjunctionPlanStatus status;
      ConjunctionPlan plan;
    };

    static constexpr AcceptedConjunctionRoutes routeBit(
        ConjunctionRoute route) {
      return 1u << (uint32_t) route;
    }

    static constexpr AcceptedConjunctionRoutes candidateRouteMask() {
      return routeBit(ConjunctionRoute::CANDIDATE_DOC_SET_FILTER)
          | routeBit(ConjunctionRoute::CANDIDATE_POSTINGS_FILTER)
          | routeBit(ConjunctionRoute::CANDIDATE_SCORING_TERM);
    }

    static constexpr AcceptedConjunctionRoutes countRouteMask(
        bool includeDocSetSparse) {
      AcceptedConjunctionRoutes routes =
          routeBit(ConjunctionRoute::COUNT_EXACT_DOCS_ONLY)
          | routeBit(ConjunctionRoute::COUNT_POSTINGS_SAMPLE)
          | routeBit(ConjunctionRoute::COUNT_DENSE);
      if (includeDocSetSparse) {
        routes |= routeBit(ConjunctionRoute::COUNT_DOC_SET_SPARSE);
      }
      return routes;
    }

    static constexpr AcceptedConjunctionRoutes allRouteMask() {
      return (1u << ((uint32_t) ConjunctionRoute::COUNT_DOC_SET_SPARSE + 1))
          - 1;
    }

    static std::optional<bool> directTerm(
        const Query::ScorerShape& shape) {
      if (shape.directKind == Query::DirectScorerKind::UNKNOWN) {
        return std::nullopt;
      }
      return shape.directKind == Query::DirectScorerKind::TERM;
    }

    static std::optional<bool> directDocSet(
        const Query::ScorerShape& shape) {
      if (shape.directDocSet == Query::DirectDocSetAccess::UNKNOWN) {
        return std::nullopt;
      }
      return shape.directDocSet == Query::DirectDocSetAccess::SUPPORTED;
    }

    static std::optional<bool> windowFillClause(
        const Query::ScorerShape& shape) {
      switch (shape.windowFillClause) {
        case Query::ClauseShape::DIRECT:
          return true;
        case Query::ClauseShape::FLAT_DISJUNCTION:
          return !ConjunctionBulkScorer::disableDisjGroupBulkForTests;
        case Query::ClauseShape::FLAT_CONJUNCTION:
          return false;
        case Query::ClauseShape::NONE:
          return false;
        case Query::ClauseShape::UNKNOWN:
          return std::nullopt;
      }
      std::unreachable();
    }

    static Query::UnresolvedSupplierCause firstUnresolvedCause(
        std::span<Query::ScorerSupplier* const> suppliers,
        const Query::PlanContext& buildContext) {
      for (auto* supplier : suppliers) {
        if (supplier != nullptr
            && supplier->describeScorer(buildContext).hasUnknown()) {
          return supplier->unresolvedScorerCause(buildContext);
        }
      }
      return Query::UnresolvedSupplierCause::OTHER;
    }

    Query::PlanContext bulkScorerBuildContext(
        Query::Demand fullDemand, const BulkScorerContext& bulkContext) const {
      auto context = scorerBuildContext(
          fullDemand.exposedTo(bulkContext.expectedConsumption.span, segment.maxDoc()));
      context.expectedSpan = bulkContext.expectedConsumption.span;
      context.demand.drains = bulkContext.expectedConsumption.drains;
      return context;
    }

    Query::Demand windowFillDemand(
        int64_t candidates, BulkUse use) const {
      assert(candidates >= 0);
      assert(windowFillSpanScaleForTests > 0);
      int64_t span = candidates
              > segment.maxDoc() / windowFillSpanScaleForTests
          ? segment.maxDoc()
          : candidates * windowFillSpanScaleForTests;
      return Query::Demand::fromCandidatesAndSpan(
          candidates, span, use);
    }

    using MembershipQuotes = boost::container::small_vector<
        std::optional<MembershipQuote>, 16>;

    static void orderMembershipCandidates(
        boost::container::small_vector<PlannedEntry, 16>& candidates,
        const MembershipQuotes& quotes) {
      for (size_t begin = 0; begin < candidates.size();) {
        if (!quotes[candidates[begin].order]) {
          begin++;
          continue;
        }
        size_t end = begin + 1;
        while (end < candidates.size() && quotes[candidates[end].order]) end++;
        std::stable_sort(candidates.begin() + begin, candidates.begin() + end,
            [&](const PlannedEntry& a, const PlannedEntry& b) {
              const auto& qa = *quotes[a.order];
              const auto& qb = *quotes[b.order];
              double rejectA = 1 - qa.matches;
              double rejectB = 1 - qb.matches;
              if (rejectA <= 0) return false;
              if (rejectB <= 0) return true;
              return qa.work * rejectB < qb.work * rejectA;
            });
        begin = end;
      }
    }

    LUXIR_NOINLINE void planMembershipOrder(
        boost::container::small_vector<PlannedEntry, 16>& producers,
        boost::container::small_vector<PlannedEntry, 16>& candidates,
        BulkUse use, const ConjunctionControlForTests* control) {
      using Consumption = Query::MembershipConsumption;
      if (candidates.empty() || (producers.size() != 1 && candidates.size() < 2)) return;
      if (control != nullptr && (!control->order.empty() || !control->proofs)) return;

      int32_t maxDoc = segment.maxDoc();
      auto unit = scorerBuildContext(Query::Demand::fromCandidatesAndSpan(1, 1, use));
      unit.membershipConsumption = Consumption::CANDIDATES;
      // Compare one candidate after proof projection. UNKNOWN entries divide
      // the sequence into independent runs; no quoted filter crosses them.
      MembershipQuotes quotes(producers.size() + candidates.size());
      for (const auto& entry : candidates) {
        quotes[entry.order] = entry.supplier->quoteMembership(unit);
      }
      orderMembershipCandidates(candidates, quotes);
      // A test's forced consumption fixes the split this plan starts from.
      if (producers.size() != 1) return;
      for (const auto& entry : candidates) {
        if (!quotes[entry.order]) return;
      }

      auto full = scorerBuildContext(Query::Demand::fromCandidatesAndSpan(maxDoc, maxDoc, use));
      const auto incumbent = producers.front();
      bool termLead = incumbent.shape.directKind == Query::DirectScorerKind::TERM;
      auto incumbentProduction = incumbent.supplier->quoteMembership(full);
      if (!termLead && !incumbentProduction) return;
      if (!termLead) {
        quotes[incumbent.order] = incumbent.supplier->quoteMembership(unit);
        if (!quotes[incumbent.order]) return;
      }
      double incumbentMatches = termLead ? (double)incumbent.cost : incumbentProduction->matches;
      size_t selected = candidates.size();
      MembershipQuote production{incumbentMatches, 0};
      for (size_t i = 0; i < candidates.size(); i++) {
        auto quote = candidates[i].supplier->quoteMembership(full);
        if (quote && quote->matches < production.matches) {
          selected = i;
          production = *quote;
        }
      }
      if (selected == candidates.size()) return;

      auto challenger = candidates[selected];
      auto alternative = candidates;
      alternative.erase(alternative.begin() + selected);
      if (!termLead) alternative.insert(alternative.begin(), incumbent);
      orderMembershipCandidates(alternative, quotes);

      // Retain a term's full-traversal debit in both plans. Changing the lead
      // earns no speculative credit for reduced posting production.
      double commonWork = termLead ? incumbent.supplier->membershipWork(maxDoc).produce : 0;
      auto scaledMatches = [&](size_t ordinal, double matches, double limit, bool adverse) {
        double scale = !adverse ? 1.0 : ordinal == challenger.order ? 2.0 : 1.0 / 1.5;
        return std::clamp(matches * scale, 0.0, limit);
      };
      auto price = [&](bool alternate, bool adverse) {
        double work = commonWork;
        double count;
        if (alternate) {
          work += production.work;
          count = scaledMatches(challenger.order, production.matches, maxDoc, adverse);
          // The adverse case gives other producers no selectivity credit.
          if (termLead && !adverse) count *= (double)incumbent.cost / maxDoc;
        } else if (termLead) {
          count = (double)incumbent.cost;
        } else {
          work += incumbentProduction->work;
          count = scaledMatches(incumbent.order, incumbentProduction->matches, maxDoc, adverse);
        }
        const auto& filters = alternate ? alternative : candidates;
        for (const auto& entry : filters) {
          auto context = full;
          context.membershipConsumption = Consumption::CANDIDATES;
          context.demand.candidates = (int64_t)std::ceil(count);
          auto quote = entry.supplier->quoteMembership(context);
          if (!quote) return std::numeric_limits<double>::infinity();
          work += quote->work;
          count = scaledMatches(entry.order, quote->matches, count, adverse);
        }
        return work;
      };
      // Stress shared yields consistently: raise the challenger's yield and
      // lower the others in both plans. Full scans retain their full debit.
      if (price(true, false) > 0.75 * price(false, false)
          || price(true, true) >= price(false, true)) return;

      challenger.buildContext = full;
      challenger.shape = challenger.supplier->describeScorer(full);
      producers.clear();
      producers.push_back(challenger);
      double count = production.matches;
      if (termLead) {
        auto term = incumbent;
        term.buildContext = scorerBuildContext(windowFillDemand((int64_t)std::ceil(count), use));
        term.shape = term.supplier->describeScorer(term.buildContext);
        producers.push_back(term);
        count *= (double)incumbent.cost / maxDoc;
      }
      candidates = std::move(alternative);
      for (auto& entry : candidates) {
        entry.buildContext = scorerBuildContext(windowFillDemand((int64_t)std::ceil(count), use));
        entry.buildContext.membershipConsumption = Consumption::CANDIDATES;
        entry.shape = entry.supplier->describeScorer(entry.buildContext);
        auto quote = entry.supplier->quoteMembership(entry.buildContext);
        assert(quote);
        if (quote) count = quote->matches;
      }
    }

    ConjunctionPlanningResult planConjunctionEntries(
        MemPool& targetPool, ConjunctionMode mode,
        AcceptedConjunctionRoutes acceptedRoutes,
        BulkUse use,
        std::span<Query::ScorerSupplier* const>
            enclosingFilterSuppliers,
        const BulkScorerContext& bulkContext) {
      ConjunctionPlan plan;
      plan.mode = mode;
      plan.use = use;
      bool perEntryDemand = mode == ConjunctionMode::EXHAUSTIVE
          && isMembershipWindowUse(use);
      const auto* control = perEntryDemand ? conjunctionControlForTests : nullptr;
      plan.enclosingFilters = enclosingFilterSuppliers.empty()
          ? EnclosingFilters::NOT_SUPPLIED
          : EnclosingFilters::CONSUMED;
      bool exhaustive = mode == ConjunctionMode::EXHAUSTIVE;
      bool includeFilters = mode != ConjunctionMode::SCORED_BODY;
      if (!includeFilters && !enclosingFilterSuppliers.empty()) {
        assert(false);
        return {ConjunctionPlanStatus::DECLINED, plan};
      }

      boost::container::small_vector<PlannedEntry, 16> entries;
      size_t entryOrder = 0;
      for (size_t i = 0; i < mandatoryShapeSuppliers.size(); i++) {
        auto* supplier = mandatoryShapeSuppliers[i];
        if (supplier == nullptr) {
          return {ConjunctionPlanStatus::NO_MATCH, plan};
        }
        entries.push_back({
            supplier->cost(), supplier, {}, false, false, false,
            mandatoryScores[i] != 0, entryOrder++});
      }
      if (includeFilters) {
        for (auto* supplier : filterSuppliers) {
          if (supplier == nullptr) {
            return {ConjunctionPlanStatus::NO_MATCH, plan};
          }
          entries.push_back({
              supplier->cost(), supplier, {}, false, true, false,
              false, entryOrder++});
        }
        for (auto* supplier : enclosingFilterSuppliers) {
          if (supplier == nullptr) {
            return {ConjunctionPlanStatus::NO_MATCH, plan};
          }
          entries.push_back({
              supplier->cost(), supplier, {}, false, true, false,
              false, entryOrder++});
        }
      }

      boost::container::small_vector<Query::ScorerSupplier*, 16>
          optionalSuppliers;
      boost::container::small_vector<int64_t, 16> optionalCosts;
      plan.hasOptionalGroup = exhaustive && neededOptionals() >= 1
          && !optionalSources.empty();
      if (plan.hasOptionalGroup) {
        for (auto* supplier : optionalShapeSuppliers) {
          if (supplier == nullptr) continue;
          optionalSuppliers.push_back(supplier);
          optionalCosts.push_back(supplier->cost());
        }
        if (optionalSuppliers.empty()) {
          return {ConjunctionPlanStatus::NO_MATCH, plan};
        }
        entries.push_back({
            optionalCost(optionalCosts, 1, segment.maxDoc()), nullptr, {},
            true, false, false, false, entryOrder++});
      }
      if (entries.empty()
          || (entries.size() < 2
              && (!exhaustive || prohibitedSources.empty()))) {
        return {ConjunctionPlanStatus::DECLINED, plan};
      }
      std::sort(entries.begin(), entries.end(),
                [](const PlannedEntry& a, const PlannedEntry& b) {
                  return a.cost != b.cost ? a.cost < b.cost
                                          : a.order < b.order;
                });
      if (control != nullptr) {
        assert(!plan.hasOptionalGroup);
        assert(control->consumption.empty() || control->consumption.size() == entries.size());
        if (!control->order.empty()) {
          assert(control->order.size() == entries.size());
          auto sorted = entries;
          for (size_t i = 0; i < entries.size(); i++) {
            auto entry = std::find_if(sorted.begin(), sorted.end(), [&](const PlannedEntry& entry) {
              return entry.order == control->order[i];
            });
            assert(entry != sorted.end());
            entries[i] = *entry;
          }
        }
      }
      plan.leadCost = entries[0].cost;
      for (size_t i = 1; i < entries.size(); i++) {
        plan.nonLeadCost += entries[i].cost;
      }

      Query::PlanContext groupContext;
      Shapes groupShapes;
      auto describeGroup = [&](const Query::PlanContext& context) {
        if (!groupShapes.empty() && context == groupContext) return;
        groupContext = context;
        groupShapes = describeChildren(optionalSuppliers, context);
      };
      for (size_t i = 0; i < entries.size(); i++) {
        PlannedEntry& entry = entries[i];
        Query::Demand demand = Query::Demand::fromLeadCost(plan.leadCost, use);
        if (perEntryDemand) {
          demand = entries.size() == 1
              ? Query::Demand::fromCandidatesAndSpan(
                  segment.maxDoc(), segment.maxDoc(), use)
              : windowFillDemand(entries[i == 0 ? 1 : 0].cost, use);
        }
        entry.buildContext = bulkScorerBuildContext(demand, bulkContext);
        if (perEntryDemand && i > 0 && !entry.optionalGroup) {
          entry.buildContext.membershipConsumption = Query::MembershipConsumption::EITHER;
          // Only the candidate option consumes the incoming lead's opportunities.
          // Nested seek producers retain their own span-scaled local demand.
          entry.buildContext.demand.candidates = std::min(
              entry.buildContext.demand.candidates, bulkContext.expectedConsumption.candidates);
          // Survivors of the entries ahead, scaled to the consumer exposure
          // like the lead's candidates; unknown when any yield is unknown.
          double universe = (double)std::max(1, segment.maxDoc());
          MembershipWork ahead{0, 0, 0, 0, 0, 0, true};
          boost::container::small_vector<double, 16> selectivities;
          for (size_t j = 0; j < i; j++) {
            if (entries[j].optionalGroup) {
              selectivities.push_back(
                  optionalYield(optionalSuppliers, minShouldMatch, segment.maxDoc(), ahead));
              continue;
            }
            auto work = entries[j].supplier->membershipWork(segment.maxDoc());
            selectivities.push_back(work.matches / universe);
            ahead.knownMatches &= work.knownMatches;
          }
          double left = conjunctionYield(selectivities);
          double survivors = std::min(1.0,
              (double)bulkContext.expectedConsumption.span / universe) * universe * left;
          auto& entryDemand = entry.buildContext.demand;
          entryDemand.expectedCandidates = ahead.knownMatches
              ? std::min(survivors, (double)entryDemand.candidates) : -1;
          entryDemand.scoredShare = ahead.knownMatches ? left : 1;
          // A producer placed ahead spares aligning the siblings ahead of
          // this entry for the candidates it rejects.
          double yield = std::clamp(entries[i].supplier->membershipWork(segment.maxDoc()).matches,
              0.0, universe);
          entryDemand.sparedWork = WINDOW_ALIGN_POINTS * (double)(i - 1)
              * (double)entryDemand.candidates * (1 - yield / universe);
          if (control != nullptr) {
            if (!control->consumption.empty()) {
              entry.buildContext.membershipConsumption = control->consumption[entry.order];
            }
          }
        }
        const Query::PlanContext& buildContext = entry.buildContext;
        if (entry.optionalGroup) {
          describeGroup(buildContext);
          if (anyMatchState(groupShapes, Query::MatchState::UNKNOWN)) {
            plan.unresolvedCause = firstUnresolvedCause(
                optionalSuppliers, buildContext);
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          entry.shape = unionShape(groupShapes, buildContext);
          if (entry.shape.matchState == Query::MatchState::EMPTY) {
            return {ConjunctionPlanStatus::NO_MATCH, plan};
          }
        } else {
          entry.shape = entry.supplier->describeScorer(buildContext);
          if (plan.unresolvedCause
                  == Query::UnresolvedSupplierCause::NONE
              && entry.shape.hasUnknown()) {
            plan.unresolvedCause =
                entry.supplier->unresolvedScorerCause(buildContext);
          }
          if (entry.shape.matchState == Query::MatchState::EMPTY) {
            return {ConjunctionPlanStatus::NO_MATCH, plan};
          }
        }
      }

      boost::container::small_vector<PlannedEntry, 16> candidateFilters;
      if (perEntryDemand) {
        entries.erase(std::remove_if(entries.begin(), entries.end(), [&](const PlannedEntry& entry) {
          if (entry.shape.membershipConsumption != Query::MembershipConsumption::CANDIDATES) {
            return false;
          }
          assert(entry.shape.windowFillClause == Query::ClauseShape::DIRECT);
          candidateFilters.push_back(entry);
          return true;
        }), entries.end());
        assert(!entries.empty());
        // Only producers can ratchet the lead's exposure. A sole producer
        // must be able to produce the complete membership span.
        auto& lead = entries[0];
        lead.buildContext = bulkScorerBuildContext(entries.size() == 1
            ? Query::Demand::fromCandidatesAndSpan(segment.maxDoc(), segment.maxDoc(), use)
            : windowFillDemand(entries[1].cost, use), bulkContext);
        if (lead.optionalGroup) {
          describeGroup(lead.buildContext);
          lead.shape = unionShape(groupShapes, lead.buildContext);
        } else {
          lead.shape = lead.supplier->describeScorer(lead.buildContext);
        }
        // Membership-order quotes debit full traversal. Keep the incumbent
        // for partial consumers until that comparison prices partial traversal.
        if (bulkContext.expectedConsumption.span >= segment.maxDoc()
            && !needsScores && !plan.hasOptionalGroup && prohibitedSources.empty()
            && !segment.mayHaveDeletes()
            && !candidateFilters.empty() && (entries.size() == 1 || candidateFilters.size() > 1)) {
          planMembershipOrder(entries, candidateFilters, use, control);
          plan.leadCost = entries[0].cost;
        }
      }
      plan.nonLeadCost = 0;
      for (size_t i = 1; i < entries.size(); i++) plan.nonLeadCost += entries[i].cost;
      plan.candidateFilters = targetPool.make_span<PlannedSupplier>(candidateFilters.size());
      for (size_t i = 0; i < candidateFilters.size(); i++) {
        const auto& entry = candidateFilters[i];
        plan.candidateFilters[i] = {entry.supplier, entry.shape, entry.buildContext};
      }

      boost::container::small_vector<Query::ScorerSupplier*, 16>
          prohibitedSuppliers;
      for (auto* supplier : prohibitedShapeSuppliers) {
        if (supplier != nullptr) {
          prohibitedSuppliers.push_back(supplier);
        }
      }
      Query::Demand prohibitedBuildDemand = perEntryDemand
          ? windowFillDemand(entries[0].cost, use)
          : Query::Demand::fromLeadCost(plan.leadCost, use);
      Query::PlanContext prohibitedBuildContext =
          bulkScorerBuildContext(prohibitedBuildDemand, bulkContext);
      Shapes prohibitedShapes = describeChildren(
          prohibitedSuppliers, prohibitedBuildContext);
      if (anyMatchState(prohibitedShapes, Query::MatchState::UNKNOWN)) {
        plan.unresolvedCause = firstUnresolvedCause(
            prohibitedSuppliers, prohibitedBuildContext);
            return {ConjunctionPlanStatus::DECLINED, plan};
      }

      plan.entries = targetPool.make_span<PlannedEntry>(entries.size());
      std::copy(entries.begin(), entries.end(), plan.entries.begin());
      plan.optionalGroup =
          targetPool.make_span<PlannedSupplier>(optionalSuppliers.size());
      for (size_t i = 0; i < optionalSuppliers.size(); i++) {
        plan.optionalGroup[i] = {optionalSuppliers[i], groupShapes[i], groupContext};
        if (plan.unresolvedCause
                == Query::UnresolvedSupplierCause::NONE
            && plan.optionalGroup[i].shape.hasUnknown()) {
          plan.unresolvedCause =
              optionalSuppliers[i]->unresolvedScorerCause(groupContext);
        }
      }
      plan.prohibited = targetPool.make_span<PlannedSupplier>(
          prohibitedSuppliers.size());
      for (size_t i = 0; i < prohibitedSuppliers.size(); i++) {
        plan.prohibited[i] = {
            prohibitedSuppliers[i], prohibitedShapes[i], prohibitedBuildContext};
        if (plan.unresolvedCause
                == Query::UnresolvedSupplierCause::NONE
            && plan.prohibited[i].shape.hasUnknown()) {
          plan.unresolvedCause =
              prohibitedSuppliers[i]->unresolvedScorerCause(
                  prohibitedBuildContext);
        }
      }
      plan.negatedCount = std::any_of(
          plan.prohibited.begin(), plan.prohibited.end(),
          [](const PlannedSupplier& prohibited) {
            return prohibited.shape.matchState
                == Query::MatchState::NONEMPTY;
          });

      auto finishRoute = [&](ConjunctionRoute route,
                             bool constructsConjunction) {
        plan.route = route;
        plan.recordConjunctionConstruction = constructsConjunction;
        ConjunctionPlanStatus status =
            (acceptedRoutes & routeBit(route)) != 0
            ? ConjunctionPlanStatus::READY
            : ConjunctionPlanStatus::DECLINED;
        if (control != nullptr) {
          if (status == ConjunctionPlanStatus::READY && control->observe) {
            for (size_t i = 0; i < plan.entries.size(); i++) {
              const auto& entry = plan.entries[i];
              control->observe(entry.order, Query::MembershipConsumption::WINDOWS, i,
                  *entry.supplier, entry.buildContext, entry.shape);
            }
            for (size_t i = 0; i < plan.candidateFilters.size(); i++) {
              const auto& entry = plan.candidateFilters[i];
              control->observe(candidateFilters[i].order, Query::MembershipConsumption::CANDIDATES, i,
                  *entry.supplier, entry.buildContext, entry.shape);
            }
          }
        }
        return ConjunctionPlanningResult{status, plan};
      };

      bool exactFilteredTermConjunction =
          mode == ConjunctionMode::EXHAUSTIVE
          && !needsScores && !disableExactTermCountForTests
          && plan.candidateFilters.empty()
          && (!filterSuppliers.empty()
              || !enclosingFilterSuppliers.empty());
      if (exactFilteredTermConjunction) {
        bool structurallySupported = plan.entries.size()
                >= ConjunctionBulkScorer::kIntegratedCountMinClauses
            && prohibitedSources.empty() && !plan.hasOptionalGroup;
        if (!structurallySupported) {
          exactFilteredTermConjunction = false;
        }
      }
      if (exactFilteredTermConjunction) {
        bool supported = true;
        for (const PlannedEntry& entry : plan.entries) {
          if (entry.shape.docsOnly == Query::DocsOnlyAccess::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          supported &= entry.shape.docsOnly
              == Query::DocsOnlyAccess::SUPPORTED;
        }
        if (supported) {
          return finishRoute(
              ConjunctionRoute::COUNT_EXACT_DOCS_ONLY, false);
        }
        // Non-postings filters can still participate in the mixed window
        // routes below, including filters supplied by an enclosing query.
      }

      for (const PlannedEntry& entry : plan.entries) {
        if (entry.shape.directKind == Query::DirectScorerKind::UNKNOWN
            || entry.shape.windowFillClause
                == Query::ClauseShape::UNKNOWN
            || entry.shape.termDisjunctionClause
                == Query::ClauseShape::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
        }
      }

      if (mode != ConjunctionMode::EXHAUSTIVE) {
        for (const PlannedEntry& entry : plan.entries) {
          if (entry.shape.reportedTwoPhase
              == Query::ReportedTwoPhase::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          if (entry.shape.reportedTwoPhase
              == Query::ReportedTwoPhase::YES) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
        }
      }

      if (mode == ConjunctionMode::CANDIDATE) {
        if (plan.entries[0].filter) {
          // Filters behind the lead filter become candidate probes: a DocSet
          // or postings membership check per competitive lead candidate. The
          // scored tail then starts at the first scored entry.
          size_t tailFilters = 0;
          for (size_t i = 1; i < plan.entries.size(); i++) {
            if (plan.entries[i].filter) tailFilters++;
          }
          if (tailFilters > 0 && probeTailFilters) {
            if (disableCandidateTailFiltersForTests
                || !plan.candidateFilters.empty()
                || tailFilters + 1 >= plan.entries.size()) {
              return {ConjunctionPlanStatus::DECLINED, plan};
            }
            auto kept = targetPool.make_span<PlannedEntry>(
                plan.entries.size() - tailFilters);
            auto probes =
                targetPool.make_span<PlannedSupplier>(tailFilters);
            size_t keptCount = 0;
            size_t probeCount = 0;
            for (size_t i = 0; i < plan.entries.size(); i++) {
              const PlannedEntry& entry = plan.entries[i];
              if (i == 0 || !entry.filter) {
                kept[keptCount++] = entry;
                continue;
              }
              std::optional<bool> docSet = directDocSet(entry.shape);
              std::optional<bool> term = directTerm(entry.shape);
              if (!docSet.has_value() || !term.has_value()
                  || (!*docSet && !*term)) {
                return {ConjunctionPlanStatus::DECLINED, plan};
              }
              probes[probeCount++] = {
                  entry.supplier, entry.shape, entry.buildContext};
            }
            plan.entries = kept;
            plan.candidateFilters = probes;
            plan.nonLeadCost = 0;
            for (size_t i = 1; i < plan.entries.size(); i++) {
              plan.nonLeadCost += plan.entries[i].cost;
            }
          }
          for (size_t i = 1; i < plan.entries.size(); i++) {
            std::optional<bool> term = directTerm(plan.entries[i].shape);
            if (!term.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
            }
            if (!*term) {
              return {ConjunctionPlanStatus::DECLINED, plan};
            }
          }
          std::optional<bool> leadDocSet =
              directDocSet(plan.entries[0].shape);
          if (!leadDocSet.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          plan.entries[0].docSetFilter = *leadDocSet;
          int64_t minRatio = *leadDocSet
              ? multiTermBatchMinRatioDocSet
              : multiTermBatchMinRatioPostings;
          // Probed filters add work per candidate, and a body that prunes
          // well can beat a lead that is only a few times cheaper.
          if (!plan.candidateFilters.empty()) minRatio *= 2;
          // entries[1] is the cheapest scored clause once probed filters
          // have left the entry list.
          if (plan.entries[1].cost
              < minRatio * plan.entries[0].cost) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
        } else {
          std::optional<bool> leadTerm =
              directTerm(plan.entries[0].shape);
          if (!leadTerm.has_value()
              || plan.entries[0].shape.independentTerm
                  == Query::IndependentTermAccess::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          if (disableCandidateTermFeedForTests
              || !plan.entries[0].scoring || !*leadTerm
              || plan.entries[0].shape.independentTerm
                  != Query::IndependentTermAccess::SUPPORTED
              || plan.entries[0].cost
                     * kTermFeedMaxLeadFractionForTests
                  > segment.maxDoc()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          for (PlannedEntry& entry : plan.entries) {
            std::optional<bool> term = directTerm(entry.shape);
            if (!term.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
            }
            if (entry.filter) {
              std::optional<bool> docSet = directDocSet(entry.shape);
              if (!docSet.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
              }
              entry.docSetFilter = *docSet;
              if (!*docSet && !*term) {
                return {ConjunctionPlanStatus::DECLINED, plan};
              }
            } else if (!entry.scoring || !*term) {
              return {ConjunctionPlanStatus::DECLINED, plan};
            }
            if (entry.docSetFilter
                && plan.entries[0].cost
                       * kTermFeedMinDocSetFilterRatio
                    > entry.cost) {
              return {ConjunctionPlanStatus::DECLINED, plan};
            }
          }
          plan.termFeed = true;
        }

        for (const PlannedSupplier& prohibited : plan.prohibited) {
          if (prohibited.shape.matchState == Query::MatchState::EMPTY) {
            continue;
          }
          if (prohibited.shape.termDisjunctionClause
                  == Query::ClauseShape::UNKNOWN
              || prohibited.shape.directDocSet
                  == Query::DirectDocSetAccess::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          bool termMembership =
              prohibited.shape.termDisjunctionClause
                  == Query::ClauseShape::DIRECT
              || prohibited.shape.termDisjunctionClause
                  == Query::ClauseShape::FLAT_DISJUNCTION;
          bool docSetMembership = prohibited.shape.directDocSet
              == Query::DirectDocSetAccess::SUPPORTED;
          if (!termMembership && !docSetMembership) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
        }

        if (plan.termFeed) {
          return finishRoute(
              ConjunctionRoute::CANDIDATE_SCORING_TERM, true);
        }
        if (plan.entries[0].docSetFilter) {
          plan.docSetSparseEligible = plan.candidateFilters.empty();
          return finishRoute(
              ConjunctionRoute::CANDIDATE_DOC_SET_FILTER, true);
        }
        if (!disableFilteredConjunctionPostingsFeedForTests) {
          std::optional<bool> leadTerm =
              directTerm(plan.entries[0].shape);
          if (!leadTerm.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          if (*leadTerm) {
            return finishRoute(
                ConjunctionRoute::CANDIDATE_POSTINGS_FILTER, true);
          }
        }
        return finishRoute(ConjunctionRoute::GENERIC, true);
      }

      if (mode == ConjunctionMode::SCORED_BODY) {
        return finishRoute(ConjunctionRoute::GENERIC, true);
      }

      bool postingsSampleCandidate = !needsScores
          && plan.candidateFilters.empty()
          && !disableIntegratedFilteredCountForTests
          && (!filterSuppliers.empty()
              || !enclosingFilterSuppliers.empty())
          && plan.entries.size()
              >= ConjunctionBulkScorer::kIntegratedCountMinClauses
          && prohibitedSources.empty() && !plan.hasOptionalGroup
          && segment.maxDoc() >= DocsEnumMeta::L1_DOCS
          && plan.leadCost >= std::max<int64_t>(
              1, (int64_t) segment.maxDoc()
                  / ConjunctionBulkScorer::
                      termTailDenseThresholdInverseForTests);
      if (postingsSampleCandidate) {
        bool allTerms = true;
        for (const PlannedEntry& entry : plan.entries) {
          std::optional<bool> term = directTerm(entry.shape);
          if (!term.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          allTerms &= *term;
        }
        if (allTerms) {
          plan.hasDirectDenseClause =
              !ConjunctionBulkScorer::disableDirectDenseClausesForTests;
          return finishRoute(
              ConjunctionRoute::COUNT_POSTINGS_SAMPLE, true);
        }
      }

      bool allDense = true;
      for (const PlannedEntry& entry : plan.entries) {
        std::optional<bool> dense = windowFillClause(entry.shape);
        if (!dense.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
        }
        allDense &= *dense;
      }
      bool allDenseProhibited = true;
      for (const PlannedSupplier& prohibited : plan.prohibited) {
        if (prohibited.shape.matchState == Query::MatchState::EMPTY) {
          continue;
        }
        std::optional<bool> dense = windowFillClause(prohibited.shape);
        if (!dense.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
        }
        allDenseProhibited &= *dense;
      }

      if (!ConjunctionBulkScorer::disableDirectDenseClausesForTests) {
        for (const PlannedEntry& entry : plan.entries) {
          if (entry.shape.windowFillClause
              != Query::ClauseShape::DIRECT) {
            continue;
          }
          if (entry.shape.directKind
              == Query::DirectScorerKind::UNKNOWN) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          plan.hasDirectDenseClause |=
              entry.shape.directKind == Query::DirectScorerKind::TERM
              || entry.shape.directKind
                  == Query::DirectScorerKind::DOC_SET;
        }
      }

      bool sparseEligibleTails = plan.entries.size() > 1;
      if (allDense) {
        for (size_t i = 1; i < plan.entries.size(); i++) {
          std::optional<bool> term = directTerm(plan.entries[i].shape);
          if (!term.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          bool directDenseDocSet =
              !ConjunctionBulkScorer::disableDirectDenseClausesForTests
              && plan.entries[i].shape.windowFillClause
                  == Query::ClauseShape::DIRECT
              && plan.entries[i].shape.directKind
                  == Query::DirectScorerKind::DOC_SET;
          sparseEligibleTails &= *term || directDenseDocSet;
        }
      }
      int32_t denseThresholdInverse = sparseEligibleTails && plan.candidateFilters.empty()
          ? ConjunctionBulkScorer::termTailDenseThresholdInverseForTests
          : ConjunctionBulkScorer::denseThresholdInverseForTests;
      bool denseCount = allDense && allDenseProhibited
          && segment.maxDoc() >= DocsEnumMeta::L1_DOCS
          && plan.leadCost >= std::max<int64_t>(
              1, (int64_t) segment.maxDoc() / denseThresholdInverse);
      if (denseCount) {
        return finishRoute(ConjunctionRoute::COUNT_DENSE, true);
      }

      std::optional<bool> leadDocSet =
          directDocSet(plan.entries[0].shape);
      if (!leadDocSet.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
      }
      plan.entries[0].docSetFilter = *leadDocSet;
      plan.docSetSparseEligible = *leadDocSet && plan.candidateFilters.empty();
      if (plan.docSetSparseEligible) {
        for (size_t i = 1; i < plan.entries.size(); i++) {
          std::optional<bool> term = directTerm(plan.entries[i].shape);
          if (!term.has_value()) {
            return {ConjunctionPlanStatus::DECLINED, plan};
          }
          plan.docSetSparseEligible &= *term;
        }
      }
      if (plan.docSetSparseEligible && prohibitedSources.empty()) {
        return finishRoute(
            ConjunctionRoute::COUNT_DOC_SET_SPARSE, true);
      }
      if (!plan.prohibited.empty()) {
        return {ConjunctionPlanStatus::DECLINED, plan};
      }
      return finishRoute(ConjunctionRoute::GENERIC, true);
    }

    ConjunctionPlanningResult planConjunction(
        MemPool& targetPool, ConjunctionMode mode,
        AcceptedConjunctionRoutes acceptedRoutes,
        BulkUse use,
        std::span<Query::ScorerSupplier* const>
            enclosingFilterSuppliers = {},
        const BulkScorerContext& bulkContext = {}) {
      // Expansion capture does not depend on leadCost. Resolve it before
      // planConjunctionEntries reads supplier costs and sorts the entries, so
      // memo-backed costs determine both entry order and the build context.
      Query::PlanContext buildContext =
          scorerBuildContext(segment.maxDoc(), use);
      fillExpansionMemos(mandatoryShapeSuppliers, buildContext);
      fillExpansionMemos(filterSuppliers, buildContext);
      fillExpansionMemos(optionalShapeSuppliers, buildContext);
      fillExpansionMemos(prohibitedShapeSuppliers, buildContext);
      fillExpansionMemos(enclosingFilterSuppliers, buildContext);
      // A membership producer consumes physical spans, not just candidate
      // docids. Choose child arms and the route from that demand together.
      return planConjunctionEntries(targetPool, mode, acceptedRoutes, use,
                                  enclosingFilterSuppliers, bulkContext);
    }

    void resolveConjunctionChildren(
        MemPool& planPool, ConjunctionPlan& plan) {
      auto resolveChild = [&](PlannedSupplier& child) {
        child.plan = child.supplier->resolve(planPool, child.buildContext);
        assert(child.plan != nullptr);
      };

      for (PlannedEntry& entry : plan.entries) {
        if (entry.optionalGroup) {
          for (PlannedSupplier& child : plan.optionalGroup) {
            resolveChild(child);
          }
          continue;
        }
        entry.plan = entry.supplier->resolve(planPool, entry.buildContext);
        assert(entry.plan != nullptr);
      }
      if (plan.termFeed) {
        Query::PlanContext planContext = scorerBuildContext(
            plan.leadCost, plan.use);
        plan.independentLeadPlan =
            plan.entries[0].supplier->resolve(planPool, planContext);
        assert(plan.independentLeadPlan != nullptr);
      }
      for (PlannedSupplier& child : plan.prohibited) resolveChild(child);
      for (PlannedSupplier& child : plan.candidateFilters) resolveChild(child);
    }

    static bool resettableConjunction(const ConjunctionPlan& plan) {
      for (const auto& entry : plan.entries) {
        if (!entry.optionalGroup && !entry.plan->supportsReset()) return false;
      }
      return resettableChildren(plan.candidateFilters)
          && resettableChildren(plan.optionalGroup)
          && resettableChildren(plan.prohibited)
          && (plan.independentLeadPlan == nullptr
              || plan.independentLeadPlan->supportsReset());
    }

    [[gnu::cold]] bool bulkStateSupportsReposition(const BulkBuildState& state) const noexcept override {
      assert(state.owner == this);
      if (needsScores) return false;
      // These child plans preserve the bulk request's horizon. Reuse that
      // resolved fact instead of capturing the use again in the parent.
      switch (static_cast<const BooleanBulkBuildState&>(state).kind) {
        case BooleanBulkBuildState::Kind::CONJUNCTION: {
          const auto& plan = static_cast<const ConjunctionPlan&>(state);
          return isMembershipWindowUse(plan.use) && resettableConjunction(plan);
        }
        case BooleanBulkBuildState::Kind::MAND_OPT: {
          const auto& plan = static_cast<const MandOptPlan&>(state);
          return isMembershipWindowUse(plan.mandatory.plan->demand().horizon)
              && plan.mandatory.plan->supportsReset() && resettableChildren(plan.optional);
        }
        case BooleanBulkBuildState::Kind::MAX_SCORE: {
          const auto& plan = static_cast<const MaxScorePlan&>(state);
          return isMembershipWindowUse(plan.optional[0].plan->demand().horizon)
              && resettableChildren(plan.optional) && resettableChildren(plan.prohibited);
        }
        case BooleanBulkBuildState::Kind::FILTERED_DISJUNCTION: {
          const auto& plan = static_cast<const FilteredDisjunctionPlan&>(state);
          return isMembershipWindowUse(plan.optional[0].plan->demand().horizon)
              && (plan.filter.plan == nullptr || plan.filter.plan->supportsReset())
              && resettableChildren(plan.optional);
        }
        case BooleanBulkBuildState::Kind::FILTER_ONLY: {
          const auto& plan = static_cast<const FilterOnlyPlan&>(state);
          // The other filters are materialized once during construction.
          return !plan.filters.empty()
              && plan.filters[0].plan.supportsReposition() == BulkAnswer::YES;
        }
        case BooleanBulkBuildState::Kind::DELEGATE_CHILD:
          return static_cast<const DelegateChildPlan&>(state)
              .childPlan.supportsReposition() == BulkAnswer::YES;
        case BooleanBulkBuildState::Kind::EXACT_FILTERED_MAND_OPT:
        case BooleanBulkBuildState::Kind::FILTERED_BODY:
          return false;
      }
      std::unreachable();
    }

    static BulkPlan knownBulkPlan(
        BulkAnswer available, BulkAnswer matchWindows,
        BulkAnswer exactCandidateScoring,
        BulkAnswer consumesFilters = BulkAnswer::NO,
        WindowFilterConsumption windowFilterConsumption = WindowFilterConsumption::NO) {
      BulkPlan plan{
        available,
        matchWindows,
        exactCandidateScoring,
        consumesFilters,
      };
      plan.windowFilterConsumption = windowFilterConsumption;
      return plan;
    }

    static BulkPlan noBulkPlan() {
      return knownBulkPlan(
          BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO);
    }

    static BulkPlan matchWindowBulkPlan() {
      return knownBulkPlan(
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::NO,
          BulkAnswer::NO, WindowFilterConsumption::FILL);
    }

    static bool exactPositiveTerm(const auto& entry, const BulkScorerContext& bulkContext) {
      return entry.plan->shape().directKind == Query::DirectScorerKind::TERM
          && entry.supplier->planBulk(BulkUse::SCORED_WINDOWS, bulkContext).windowScores
              == WindowScores::EXACT_NONNEGATIVE;
    }

    [[gnu::noinline]] WindowScores conjunctionWindowScores(
        const ConjunctionPlan& plan, const BulkScorerContext& bulkContext) {
      if (!needsScores || plan.mode != ConjunctionMode::SCORED_BODY
          || plan.route != ConjunctionRoute::GENERIC || !filterSuppliers.empty()
          || !optionalSources.empty() || !prohibitedSources.empty()) return WindowScores::UNKNOWN;
      for (const PlannedEntry& entry : plan.entries) {
        if (!entry.scoring || entry.plan->cost() != entry.cost
            || !exactPositiveTerm(entry, bulkContext)) return WindowScores::UNKNOWN;
      }
      // Both native drives add direct terms in entry order. Pull uses the
      // same cost order for distinct term costs, which do not change at
      // resolve time. Two nonnegative addends can also be swapped exactly.
      if (plan.entries.size() <= 2
          || std::adjacent_find(plan.entries.begin(), plan.entries.end(),
              [](const PlannedEntry& a, const PlannedEntry& b) { return a.cost >= b.cost; })
              == plan.entries.end()) return WindowScores::EXACT_NONNEGATIVE;

      // Pull sorts ties by the order left by its initial cost-only sort.
      // Compare the actual resolved order, including above the sort's
      // insertion threshold. Do not change either execution's score bits.
      auto demand = Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max());
      auto* pull = static_cast<PullScorerPlan*>(resolve(pool, makePlanContext(demand)));
      return pull->hasRequiredScoreOrder(plan.entries)
          ? WindowScores::EXACT_NONNEGATIVE : WindowScores::UNKNOWN;
    }

    BulkPlan planConjunctionBulk(
        BulkUse use, ConjunctionMode mode,
        AcceptedConjunctionRoutes acceptedRoutes,
        std::span<Query::ScorerSupplier* const>
            enclosingFilterSuppliers = {},
        const BulkScorerContext& bulkContext = {}) {
      ConjunctionPlanningResult planning = planConjunction(
          pool, mode, acceptedRoutes, use,
          enclosingFilterSuppliers, bulkContext);
      switch (planning.status) {
        case ConjunctionPlanStatus::READY: {
          // The pull conjunction can collect exact survivors before asking
          // a candidate-priced child for any scores. The scored-window lead
          // drive would price before the remaining required clauses match,
          // which it does well beside another scoring clause if scores are cheap.
          auto scoring = std::ranges::count_if(planning.plan.entries, &PlannedEntry::scoring);
          if (needsScores && use == BulkUse::SCORED_WINDOWS && scoring <= 2 &&
              CandidateConjunctionScorer::admits(
                  allowsPruning && !bulkContext.requireCanonicalWindowScores &&
                      !bulkContext.expectedConsumption.drains,
                  planning.plan.leadCost) &&
              std::ranges::any_of(planning.plan.entries, [&](const auto& e) {
                return e.scoring && e.shape.scoresVisitedCandidates && (scoring == 1 || e.shape.dearScores);
              })) {
            // Two addends also preserve the native window's score bits when
            // its cost order would differ from pull.
            return noBulkPlan();
          }
          bool acceptsWindowFilter = planning.plan.candidateFilters.empty();
          for (const PlannedEntry& entry : planning.plan.entries) {
            acceptsWindowFilter &=
                entry.shape.termDisjunctionClause
                    == Query::ClauseShape::DIRECT
                || (!ConjunctionBulkScorer::
                         disableDisjGroupBulkForTests
                    && entry.shape.termDisjunctionClause
                        == Query::ClauseShape::FLAT_DISJUNCTION);
          }
          BulkPlan bulkPlan = knownBulkPlan(
              BulkAnswer::YES, BulkAnswer::YES,
              BulkAnswer::NO,
              enclosingFilterSuppliers.empty()
                  ? BulkAnswer::NO : BulkAnswer::YES,
              acceptsWindowFilter
                  ? WindowFilterConsumption::FILL_OR_PROBE : WindowFilterConsumption::NO);
          resolveConjunctionChildren(pool, planning.plan);
          if (use == BulkUse::SCORED_WINDOWS && bulkContext.requireCanonicalWindowScores) {
            bulkPlan.windowScores = conjunctionWindowScores(planning.plan, bulkContext);
          }
          auto* buildPlan = pool.make<ConjunctionPlan>(planning.plan);
          buildPlan->owner = this;
          bulkPlan.buildState = buildPlan;
          return bulkPlan;
        }
        case ConjunctionPlanStatus::DECLINED:
        case ConjunctionPlanStatus::NO_MATCH:
          return noBulkPlan();
      }
      std::unreachable();
    }

    bool filteredDisjunctionDensityDecline() const {
      if (disableFilteredDisjunctionBatchForTests || allowsPruning
          || !mandatoryShapeSuppliers.empty() || optionalSources.size() < 2
          || !prohibitedSources.empty() || filterSuppliers.size() != 1
          || minShouldMatch != 1 || filterSuppliers[0] == nullptr) {
        return false;
      }
      int32_t densityInverse = needsScores
          ? filteredDisjunctionBatchDensityInverseForTests
          : QueryPrep::kSparseBatchCountOwnDensityInverse;
      return densityInverse <= 0
          || filterSuppliers[0]->cost()
              > segment.maxDoc() / densityInverse;
    }

    // Build a bulk conjunction from the required clause boundaries.
    // EXHAUSTIVE includes filters and count-only optional groups.
    // CANDIDATE includes direct filters but retains scored, single-phase
    // construction. The cheapest required clause can then own a docs-only
    // feed for exact or pruned collection; scoring clauses alone supply
    // score bounds. SCORED_BODY leaves filters to a window mask selected by
    // the filtered scored-body route.
    MaybeConjunctionBulk buildConjunction(
        MemPool& targetPool, const ConjunctionPlan& plan) {
      QueryPrep::ProhibitedCacheRouteFamily prohibitedFamily =
          plan.mode == ConjunctionMode::CANDIDATE
          ? QueryPrep::ProhibitedCacheRouteFamily::CANDIDATE
          : QueryPrep::ProhibitedCacheRouteFamily::DENSE_COUNT;
      for (const PlannedSupplier& prohibited : plan.prohibited) {
        QueryPrep::recordProhibitedCacheRoute(
            prohibited.supplier, prohibitedFamily);
      }
      auto assertBuildDemand = [&](const Query::Demand& demand) {
        assert(demand.horizon == plan.use);
        if (isMembershipWindowUse(plan.use)) {
          assert(demand.candidates >= 0);
          assert(demand.candidates <= segment.maxDoc());
          assert(demand.span >= demand.candidates);
          assert(demand.span <= segment.maxDoc());
        } else {
          assert(demand.candidates == plan.leadCost);
          assert(demand.span == plan.leadCost);
        }
      };
      for (const PlannedEntry& entry : plan.entries) {
        assertBuildDemand(entry.buildContext.demand);
      }
      for (const PlannedSupplier& member : plan.optionalGroup) {
        assertBuildDemand(member.buildContext.demand);
      }
      for (const PlannedSupplier& prohibited : plan.prohibited) {
        assertBuildDemand(prohibited.buildContext.demand);
      }
      for (const PlannedSupplier& filter : plan.candidateFilters) {
        assertBuildDemand(filter.buildContext.demand);
      }
      auto selected = [&](BulkScorer* bulk) {
        if (SkipStats::enabled) {
          SkipStats::ConjunctionSelection event{segment.ord, plan.leadCost, plan.entries.size(), (int)plan.route};
          Signal::emit("conjunctionSelection", &event, bulk);
        }
        return ConjunctionBulkResult{bulk, plan.route, plan.enclosingFilters};
      };
      if (plan.route == ConjunctionRoute::COUNT_EXACT_DOCS_ONLY) {
        auto countTermEnums =
            targetPool.make_span<DocsOnlyEnum*>(plan.entries.size());
        for (size_t i = 0; i < plan.entries.size(); i++) {
          assert(plan.entries[i].shape.docsOnly
                 == Query::DocsOnlyAccess::SUPPORTED);
          assert(plan.entries[i].plan != nullptr);
          countTermEnums[i] =
              plan.entries[i].plan->buildDocsOnly(targetPool);
          if (countTermEnums[i] == nullptr) {
            return {};
          }
        }
        return selected(targetPool.make<ExactDocsOnlyTermConjunctionBulkScorer>(
            targetPool, countTermEnums, segment.maxDoc()));
      }

      auto* arr =
          targetPool.make_arr<Query::Scorer*>(plan.entries.size());
      auto clauseScores =
          targetPool.make_span<uint8_t>(plan.entries.size());
      auto materializeClause = [&](Query::Scorer** scorerSlot,
                                   const Query::ScorerShape& shape) {
        Query::Scorer* scorer = *scorerSlot;
        ConjunctionClauseLayout layout;
        layout.windowFillKind = shape.windowFillClause;
        switch (shape.directKind) {
          case Query::DirectScorerKind::TERM:
            layout.directTerm =
                dynamic_cast<DirectTermScorer*>(scorer);
            assert(layout.directTerm != nullptr);
            break;
          case Query::DirectScorerKind::DOC_SET:
            layout.directDocSet =
                dynamic_cast<PreparedDocSetScorer*>(scorer);
            assert(layout.directDocSet != nullptr);
            break;
          case Query::DirectScorerKind::OTHER:
          case Query::DirectScorerKind::UNKNOWN:
            break;
        }
        switch (shape.windowFillClause) {
          case Query::ClauseShape::DIRECT:
            layout.denseMembers = {scorerSlot, 1};
            break;
          case Query::ClauseShape::FLAT_DISJUNCTION:
            if (!ConjunctionBulkScorer::disableDisjGroupBulkForTests) {
              layout.denseMembers = scorer->flatDisjunctionScorers();
              assert(!layout.denseMembers.empty());
            }
            break;
          case Query::ClauseShape::FLAT_CONJUNCTION:
            assert(false);
            break;
          case Query::ClauseShape::NONE:
          case Query::ClauseShape::UNKNOWN:
            break;
        }
        switch (shape.termDisjunctionClause) {
          case Query::ClauseShape::DIRECT:
            assert(layout.directTerm != nullptr);
            layout.termMembers = {scorerSlot, 1};
            break;
          case Query::ClauseShape::FLAT_DISJUNCTION:
            if (!ConjunctionBulkScorer::disableDisjGroupBulkForTests) {
              layout.termMembers = scorer->flatDisjunctionScorers();
              assert(!layout.termMembers.empty());
#ifndef NDEBUG
              for (Query::Scorer* member : layout.termMembers) {
                assert(dynamic_cast<DirectTermScorer*>(member) != nullptr);
              }
#endif
            }
            break;
          case Query::ClauseShape::FLAT_CONJUNCTION:
            assert(false);
            break;
          case Query::ClauseShape::NONE:
          case Query::ClauseShape::UNKNOWN:
            break;
        }
        return layout;
      };
      auto clauseLayouts =
          targetPool.make_span<ConjunctionClauseLayout>(
              plan.entries.size());
      for (size_t i = 0; i < plan.entries.size(); i++) {
        const PlannedEntry& entry = plan.entries[i];
        Query::Scorer* scorer;
        if (entry.optionalGroup) {
          auto* members = targetPool.make_arr<Query::Scorer*>(
              plan.optionalGroup.size());
          auto memberTwoPhase = targetPool.make_span<uint8_t>(
              plan.optionalGroup.size());
          size_t memberCount = 0;
          for (const PlannedSupplier& memberPlan : plan.optionalGroup) {
            assert(memberPlan.plan != nullptr);
            auto* member = memberPlan.plan->build(targetPool);
            if (member != nullptr) {
              members[memberCount] = member;
              assert(memberPlan.plan->shape().reportedTwoPhase
                     != Query::ReportedTwoPhase::UNKNOWN);
              memberTwoPhase[memberCount] =
                  memberPlan.plan->shape().reportedTwoPhase
                      == Query::ReportedTwoPhase::YES;
              memberCount++;
            }
          }
          if (memberCount == 0) {
            return {};
          }
          scorer = memberCount == 1
              ? members[0]
              : targetPool.make<BooleanQuery::DisjunctionScorer>(
                  targetPool,
                  std::span<Query::Scorer*>(members, memberCount),
                  memberTwoPhase.first(memberCount),
                  false);
        } else {
          assert(entry.plan != nullptr);
          scorer = entry.plan->build(targetPool);
        }
        if (scorer == nullptr) {
          return {};
        }
        if (plan.mode != ConjunctionMode::EXHAUSTIVE) {
          assert(entry.plan->shape().reportedTwoPhase
                 == Query::ReportedTwoPhase::NO);
          if (entry.plan->shape().reportedTwoPhase
              != Query::ReportedTwoPhase::NO) {
            return {};
          }
        }
        arr[i] = scorer;
        clauseScores[i] = entry.scoring;
        clauseLayouts[i] = materializeClause(arr + i, entry.shape);
      }

      TermQuery::Scorer* candidateLeadScoreScorer = nullptr;
      std::span<uint8_t> candidateFilters;
      std::span<DocSet*> candidateFilterDocSets;
      if (plan.termFeed) {
        assert(plan.independentLeadPlan != nullptr);
        candidateLeadScoreScorer = dynamic_cast<DirectTermScorer*>(
            plan.independentLeadPlan->buildIndependent(targetPool));
        assert(candidateLeadScoreScorer != nullptr);
        if (candidateLeadScoreScorer == nullptr) {
          return {};
        }
        candidateFilters =
            targetPool.make_span<uint8_t>(plan.entries.size());
        candidateFilterDocSets =
            targetPool.make_span<DocSet*>(plan.entries.size());
        std::fill(candidateFilters.begin(), candidateFilters.end(), 0);
        std::fill(
            candidateFilterDocSets.begin(),
            candidateFilterDocSets.end(), nullptr);
        for (size_t i = 0; i < plan.entries.size(); i++) {
          if (!plan.entries[i].filter) continue;
          candidateFilters[i] = 1;
          if (auto* supplier =
                  dynamic_cast<PreparedDocSetSupplier*>(
                      plan.entries[i].supplier)) {
            candidateFilterDocSets[i] = supplier->docSet();
          }
        }
      }

      bool runtimeDocSetSparseEligible =
          plan.entries[0].docSetFilter && plan.candidateFilters.empty();
      if (runtimeDocSetSparseEligible) {
        for (size_t i = 1; i < plan.entries.size(); i++) {
          if (clauseLayouts[i].directTerm == nullptr) {
            runtimeDocSetSparseEligible = false;
            break;
          }
        }
      }
#ifndef NDEBUG
      assert(runtimeDocSetSparseEligible == plan.docSetSparseEligible);
#endif

      TermQuery::Scorer* candidatePostingsLead = nullptr;
      if (plan.route == ConjunctionRoute::CANDIDATE_SCORING_TERM
          || plan.route
              == ConjunctionRoute::CANDIDATE_POSTINGS_FILTER
          || plan.route == ConjunctionRoute::COUNT_POSTINGS_SAMPLE) {
        candidatePostingsLead = clauseLayouts[0].directTerm;
        assert(candidatePostingsLead != nullptr);
        if (candidatePostingsLead == nullptr) {
          return {};
        }
      }

      Query::Scorer** prohibitedArr = nullptr;
      size_t prohibitedCount = 0;
      std::span<ConjunctionClauseLayout> prohibitedLayouts;
      std::span<TermQuery::Scorer*> candidateProhibitedTerms;
      std::span<DocSet*> candidateProhibitedDocSets;
      if (plan.mode == ConjunctionMode::EXHAUSTIVE) {
        prohibitedArr = targetPool.make_arr<Query::Scorer*>(
            plan.prohibited.size());
        prohibitedLayouts =
            targetPool.make_span<ConjunctionClauseLayout>(
            plan.prohibited.size());
        for (const PlannedSupplier& prohibited : plan.prohibited) {
          assert(prohibited.plan != nullptr);
          auto* scorer = prohibited.plan->build(targetPool);
          if (scorer != nullptr) {
            prohibitedArr[prohibitedCount] = scorer;
            prohibitedLayouts[prohibitedCount] =
                materializeClause(
                    prohibitedArr + prohibitedCount,
                    prohibited.shape);
            prohibitedCount++;
          }
        }
      } else if (plan.mode == ConjunctionMode::CANDIDATE
                 && !plan.prohibited.empty()) {
        auto& terms = *targetPool.make_vec<TermQuery::Scorer*>();
        auto& docSets = *targetPool.make_vec<DocSet*>();
        for (const PlannedSupplier& prohibited : plan.prohibited) {
          assert(prohibited.plan != nullptr);
          auto* scorer = prohibited.plan->build(targetPool);
          if (scorer == nullptr) continue;
          if (prohibited.shape.directDocSet
              == Query::DirectDocSetAccess::SUPPORTED) {
            auto* docSetScorer =
                dynamic_cast<PreparedDocSetScorer*>(scorer);
            assert(docSetScorer != nullptr);
            if (docSetScorer == nullptr) return {};
            docSets.push_back(docSetScorer->docSet());
            continue;
          }
          if (auto* term = dynamic_cast<DirectTermScorer*>(scorer)) {
            terms.push_back(term);
            continue;
          }
          auto members = scorer->flatDisjunctionScorers();
          assert(!members.empty());
          if (members.empty()) {
            return {};
          }
          for (auto* member : members) {
            auto* term = dynamic_cast<DirectTermScorer*>(member);
            assert(term != nullptr);
            if (term == nullptr) {
              return {};
            }
            terms.push_back(term);
          }
        }
        candidateProhibitedTerms = {terms.data(), terms.size()};
        candidateProhibitedDocSets = {docSets.data(), docSets.size()};
      }

      WindowFilter* membershipFilter = nullptr;
      if (!plan.candidateFilters.empty()) {
        auto filters = targetPool.make_span<Query::Scorer*>(plan.candidateFilters.size());
        for (size_t i = 0; i < filters.size(); i++) {
          filters[i] = plan.candidateFilters[i].plan->build(targetPool);
          if (filters[i] == nullptr) return {};
        }
        membershipFilter = targetPool.make<WindowFilter>(targetPool, filters, true);
      }
      boost::container::small_vector<Query::MembershipProof*, 8> proofs;
      int32_t candidateProofCount = 0;
      if (plan.mode == ConjunctionMode::EXHAUSTIVE && isMembershipWindowUse(plan.use)
          && (conjunctionControlForTests == nullptr || conjunctionControlForTests->proofs)) {
        auto collectProof = [&](Query::ScorerPlan* child) {
          if (child != nullptr) {
            if (auto* proof = child->buildMembershipProof(targetPool)) proofs.push_back(proof);
          }
        };
        for (const auto& entry : plan.candidateFilters) collectProof(entry.plan);
        candidateProofCount = (int32_t)proofs.size();
        for (const auto& entry : plan.entries) collectProof(entry.plan);
      }
      std::span<Query::MembershipProof*> membershipProofs;
      if (!proofs.empty()) {
        membershipProofs = targetPool.make_span<Query::MembershipProof*>(proofs.size());
        std::copy(proofs.begin(), proofs.end(), membershipProofs.begin());
      }
      auto* bulk = targetPool.make<BooleanQuery::ConjunctionBulkScorer>(
          targetPool,
          std::span<Query::Scorer*>(arr, plan.entries.size()),
          std::span<Query::Scorer*>(prohibitedArr, prohibitedCount),
          candidateProhibitedTerms, candidateProhibitedDocSets,
          clauseScores, segment.maxDoc(),
          plan.leadCost, plan.nonLeadCost,
          plan.mode != ConjunctionMode::EXHAUSTIVE,
          needsScores && plan.mode != ConjunctionMode::EXHAUSTIVE,
          plan.entries[0].docSetFilter && plan.candidateFilters.empty(), candidatePostingsLead,
          candidateLeadScoreScorer, candidateFilters,
          candidateFilterDocSets, plan.negatedCount, false,
          clauseLayouts,
          prohibitedLayouts.first(prohibitedCount), plan.route, membershipFilter,
          membershipProofs, candidateProofCount);

#ifndef NDEBUG
      ConjunctionRoute builtRoute = ConjunctionRoute::GENERIC;
      if (plan.mode == ConjunctionMode::CANDIDATE) {
        if (plan.termFeed && candidatePostingsLead != nullptr) {
          builtRoute = ConjunctionRoute::CANDIDATE_SCORING_TERM;
        } else if (candidatePostingsLead != nullptr) {
          builtRoute = ConjunctionRoute::CANDIDATE_POSTINGS_FILTER;
        } else if (plan.entries[0].docSetFilter) {
          builtRoute = ConjunctionRoute::CANDIDATE_DOC_SET_FILTER;
        }
      } else if (plan.mode == ConjunctionMode::EXHAUSTIVE) {
        if (bulk->willSampleCandidateCount()) {
          builtRoute = ConjunctionRoute::COUNT_POSTINGS_SAMPLE;
        } else if (bulk->willCountDense()) {
          builtRoute = ConjunctionRoute::COUNT_DENSE;
        } else if (runtimeDocSetSparseEligible
                   && prohibitedSources.empty()) {
          builtRoute = ConjunctionRoute::COUNT_DOC_SET_SPARSE;
        }
      }
      assert(builtRoute == plan.route);
#endif
      return selected(bulk);
    }

    void recordConjunctionPlanCommitment(
        const ConjunctionPlan& plan) const {
      if (plan.recordConjunctionConstruction
          && plan.hasDirectDenseClause) {
        skipCount(SkipStats::conjDirectDenseEngagements);
      }
    }

    void recordCandidateConjunctionEngagement(
        const ConjunctionBulkResult& result) const {
      assert(result.usesCandidateRoute());
      skipCount(SkipStats::filteredConjBatchEngagements);
      if (mandatoryShapeSuppliers.size() > 1) {
        skipCount(SkipStats::filteredConjBatchMultiTermEngagements);
      }
      if (result.route
          == ConjunctionRoute::CANDIDATE_POSTINGS_FILTER) {
        skipCount(SkipStats::filteredConjBatchPostingsFeedEngagements);
      }
      if (result.route == ConjunctionRoute::CANDIDATE_SCORING_TERM) {
        skipCount(SkipStats::candidateTermFeedEngagements);
      }
    }

    BulkPlan planMandOptBulk(
        BulkUse use,
        const Query::ScorerSupplier::BulkScorerContext& bulkContext) {
      auto* mandSupplier = mandatoryShapeSuppliers[0];
      if (mandSupplier == nullptr) {
        return noBulkPlan();
      }
      if (bulkContext.hasFilter()
          && !disableFilteredMandOptFillGateForTests
          && filterDensityBelow(
              bulkContext.filterCost, segment.maxDoc(),
              kMandOptScalarFillDensityInverse)
          && mandSupplier->scoreBlockFillKind()
              == Query::ScorerSupplier::ScoreBlockFillKind::DEFAULT_SCALAR) {
        return noBulkPlan();
      }
      int64_t mandCost = mandSupplier->cost();
      Query::Demand demand = Query::Demand::fromLeadCost(mandCost, use);
      Query::PlanContext buildContext = bulkScorerBuildContext(demand, bulkContext);
      Query::ScorerShape mandShape =
          describeResolved(mandSupplier, buildContext);
      if (mandShape.matchState != Query::MatchState::NONEMPTY
          || mandShape.reportedTwoPhase != Query::ReportedTwoPhase::NO) {
        return noBulkPlan();
      }

      boost::container::small_vector<PlannedSupplier, 16> optional;
      boost::container::small_vector<int64_t, 16> optionalLeadCosts;
      for (auto* supplier : optionalShapeSuppliers) {
        if (supplier == nullptr) {
          continue;
        }
        int64_t cost = supplier->cost();
        Query::ScorerShape shape =
            describeResolved(supplier, buildContext);
        if (shape.matchState == Query::MatchState::EMPTY) {
          continue;
        }
        if (shape.matchState != Query::MatchState::NONEMPTY
            || shape.reportedTwoPhase != Query::ReportedTwoPhase::NO) {
          return noBulkPlan();
        }
        optional.push_back({supplier, shape, buildContext});
        optionalLeadCosts.push_back(BooleanQuery::MandOptBulkScorer::leadCost(
            cost, shape.directDocSet == Query::DirectDocSetAccess::SUPPORTED));
      }
      if (optional.empty()) {
        return noBulkPlan();
      }

      auto* state = pool.make<MandOptPlan>();
      state->owner = this;
      state->mandatory = {mandSupplier, mandShape, buildContext};
      state->mandatory.plan = mandSupplier->resolve(pool, buildContext);
      state->mandatoryCost = mandCost;
      state->optional = pool.make_span<PlannedSupplier>(optional.size());
      state->optionalLeadCosts = pool.make_span<int64_t>(optionalLeadCosts.size());
      for (size_t i = 0; i < optional.size(); i++) {
        optional[i].plan = optional[i].supplier->resolve(
            pool, buildContext);
        state->optional[i] = optional[i];
        state->optionalLeadCosts[i] = optionalLeadCosts[i];
      }
      BulkPlan plan = matchWindowBulkPlan();
      plan.buildState = state;
      plan.windowFilterConsumption = WindowFilterConsumption::FILL;
      return plan;
    }

    BulkScorer* buildMandOptBulk(
        MemPool& targetPool, const MandOptPlan& plan) {
      Query::Scorer* mandatory = plan.mandatory.plan->build(targetPool);
      assert(mandatory != nullptr);
      auto optional = targetPool.make_span<Query::Scorer*>(
          plan.optional.size());
      boost::container::small_vector<uint8_t, 16> floorPays;
      for (size_t i = 0; i < plan.optional.size(); i++) {
        optional[i] = plan.optional[i].plan->build(targetPool);
        assert(optional[i] != nullptr);
        floorPays.push_back(plan.optional[i].plan->shape().competitiveFloorPays);
      }
      return targetPool.make<BooleanQuery::MandOptBulkScorer>(
          targetPool, mandatory, optional, plan.optionalLeadCosts,
          segment.maxDoc(), plan.mandatoryCost, floorPays,
          plan.mandatory.plan->shape().competitiveFloorPays);
    }

    BulkPlan delegatedBulkPlan(Query::ScorerSupplier* child, const BulkPlan& childPlan) {
      auto* state = pool.make<DelegateChildPlan>();
      state->owner = this;
      state->child = child;
      state->childPlan = childPlan;
      BulkPlan plan = childPlan;
      plan.buildState = state;
      return plan;
    }

    BulkPlan planMaxScoreBulk(BulkUse use,
                              bool withBulkExclusion = false,
                              const BulkScorerContext& bulkContext = {}) {
      Query::Demand optionalDemand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max(), use);
      Query::PlanContext optionalContext =
          bulkScorerBuildContext(optionalDemand, bulkContext);
      boost::container::small_vector<PlannedSupplier, 16> optional;
      boost::container::small_vector<int64_t, 16> optionalCosts;
      // Count-only identity routing needs every per-segment term df even for
      // the common two-clause case. Scored execution keeps its existing
      // four-clause threshold for retaining costs.
      bool retainCosts = !needsScores
          || optionalSources.size() >= kCostAwareOrderMinClauses;
      int64_t aggregateClauseCost = 0;
      for (auto* supplier : optionalShapeSuppliers) {
        if (supplier == nullptr) {
          continue;
        }
        int64_t cost = supplier->cost();
        Query::ScorerShape shape =
            describeResolved(supplier, optionalContext);
        if (shape.matchState == Query::MatchState::EMPTY) {
          continue;
        }
        if (shape.matchState != Query::MatchState::NONEMPTY) {
          return noBulkPlan();
        }
        optional.push_back({supplier, shape, optionalContext});
        optionalCosts.push_back(cost);
        if (cost > 0
            && aggregateClauseCost < std::numeric_limits<int64_t>::max()) {
          int64_t room = std::numeric_limits<int64_t>::max()
              - aggregateClauseCost;
          if (cost >= room) {
            aggregateClauseCost = std::numeric_limits<int64_t>::max();
          } else {
            aggregateClauseCost += cost;
          }
        }
      }
      // A scored query that counts windows is ranked in a pass of its own, so
      // its matches are read twice. The sum of several clauses wins that back
      // by ranking in windows. A lone clause or the best of several wins it
      // back by skipping postings, and needs many matches left by the filter.
      if (needsScores && use == BulkUse::COUNT_WINDOWS
          && (optional.size() == 1 || scorePolicy.kind != ScorePolicy::SUM)) {
        // Read again: a prefix knows its cost once it has been described.
        double matches = (double)pullCost();
        if (bulkContext.hasFilter()) {
          matches *= std::min(1.0, (double)bulkContext.filterCost / segment.maxDoc());
        }
        if (matches * kCountApartMinDensityInverse < segment.maxDoc()) return noBulkPlan();
      }
      if (optional.size() == 1 && !withBulkExclusion) {
        // The supplier would have been this clause, had the others been known
        // to match nothing before their terms were looked up. It knows its
        // count without reading then, which nothing asks it for here, so its
        // windows have to be worth it.
        int64_t windows = segment.maxDoc() / DocsEnumMeta::L1_DOCS + 1;
        if (optional[0].supplier->cost() < windows * (allowsPruning ? kLoneMinPrunedWindowMatches : kLoneMinWindowMatches)) {
          return noBulkPlan();
        }
        BulkPlan plan = optional[0].supplier->planBulk(use, bulkContext);
        return plan.available == BulkAnswer::YES
            ? delegatedBulkPlan(optional[0].supplier, plan) : plan;
      }
      if (optional.size() < 2) {
        return noBulkPlan();
      }

      Query::Demand exclusionDemand = Query::Demand::fromLeadCost(
          aggregateClauseCost, use);
      Query::PlanContext exclusionContext =
          bulkScorerBuildContext(exclusionDemand, bulkContext);
      boost::container::small_vector<PlannedSupplier, 16> prohibited;
      if (withBulkExclusion) {
        for (auto* supplier : prohibitedShapeSuppliers) {
          if (supplier == nullptr) {
            continue;
          }
          Query::ScorerShape shape =
              describeResolved(supplier, exclusionContext);
          if (shape.matchState == Query::MatchState::EMPTY) {
            continue;
          }
          if (shape.matchState != Query::MatchState::NONEMPTY
              || (shape.windowFillClause != Query::ClauseShape::DIRECT
                  && shape.windowFillClause
                      != Query::ClauseShape::FLAT_DISJUNCTION)) {
            return noBulkPlan();
          }
          prohibited.push_back({supplier, shape, exclusionContext});
        }
      }

      auto* state = pool.make<MaxScorePlan>();
      state->owner = this;
      state->aggregateClauseCost = aggregateClauseCost;
      state->uniformConstantCandidate = uniformConstantCandidate;
      state->optional = pool.make_span<PlannedSupplier>(optional.size());
      state->optionalCosts = retainCosts
          ? pool.make_span<int64_t>(optional.size())
          : std::span<int64_t>{};
      for (size_t i = 0; i < optional.size(); i++) {
        optional[i].plan = optional[i].supplier->resolve(
            pool, optionalContext);
        state->optional[i] = optional[i];
        if (retainCosts) state->optionalCosts[i] = optionalCosts[i];
      }
      state->prohibited =
          pool.make_span<PlannedSupplier>(prohibited.size());
      for (size_t i = 0; i < prohibited.size(); i++) {
        prohibited[i].plan = prohibited[i].supplier->resolve(
            pool, exclusionContext);
        state->prohibited[i] = prohibited[i];
      }

      if (!needsScores && !disableDisjunctionCountIdentityForTests) {
        if (segment.mayHaveDeletes()) {
          state->identityFallback =
              DisjunctionIdentityFallback::DELETES;
        } else {
        bool allTerms = true;
        size_t largestIndex = 0;
        int64_t largestDf = -1;
        int64_t totalDf = 0;
        for (size_t i = 0; i < optional.size(); i++) {
          allTerms &= optional[i].shape.directKind
              == Query::DirectScorerKind::TERM;
          int64_t df = optionalCosts[i];
          if (df > largestDf) {
            largestDf = df;
            largestIndex = i;
          }
          totalDf = df >= std::numeric_limits<int64_t>::max() - totalDf
              ? std::numeric_limits<int64_t>::max()
              : totalDf + df;
        }
        int64_t otherDf = totalDf == std::numeric_limits<int64_t>::max()
            ? totalDf : totalDf - largestDf;
        if (!allTerms) {
          state->identityFallback =
              DisjunctionIdentityFallback::NON_TERM;
        } else if (otherDf > 0
            && otherDf
                <= MaxScoreBulkScorer::kDisjunctionCountIdentityMaxProbes
            && otherDf
                <= largestDf
                    / MaxScoreBulkScorer::
                        kDisjunctionCountIdentityMinDfRatio) {
          state->countRoute =
              MaxScoreCountRoute::DISJUNCTION_IDENTITY;
          state->identityLargestIndex = largestIndex;
        } else {
          state->identityFallback =
              DisjunctionIdentityFallback::PROFITABILITY;
        }
        }
      }

      if (!needsScores
          && state->countRoute == MaxScoreCountRoute::ORDINARY
          && !MaxScoreBulkScorer::disableDisjConjBulkForTests) {
        bool hasConjunction = false;
        bool supported = true;
        for (const PlannedSupplier& child : optional) {
          supported &= child.shape.termConjunctionClause
                  == Query::ClauseShape::DIRECT
              || child.shape.termConjunctionClause
                  == Query::ClauseShape::FLAT_CONJUNCTION;
          hasConjunction |= child.shape.termConjunctionClause
              == Query::ClauseShape::FLAT_CONJUNCTION;
        }
        if (supported && hasConjunction) {
          state->countRoute =
              MaxScoreCountRoute::DISJUNCTION_OF_CONJUNCTIONS;
        }
      }

      BulkPlan plan = matchWindowBulkPlan();
      plan.buildState = state;
      plan.windowFilterConsumption = WindowFilterConsumption::FILL;
      if (use == BulkUse::SCORED_WINDOWS && bulkContext.requireCanonicalWindowScores
          && needsScores && state->optional.size() == 2 && optionalSources.size() == 2
          && mandatoryShapeSuppliers.empty() && filterSuppliers.empty() && prohibitedSources.empty()
          && exactPositiveTerm(state->optional[0], bulkContext)
          && exactPositiveTerm(state->optional[1], bulkContext)) {
        // Two nonnegative addends have the same sum in either MaxScore
        // partition order, and an unmatched term contributes nothing.
        plan.windowScores = WindowScores::EXACT_NONNEGATIVE;
      }
      // A scored disjunction rescores candidates exactly, which the
      // exact-count composition needs from its scoring bulk.
      if (needsScores && use == BulkUse::EXACT_CANDIDATE_SCORING
          && mandatoryShapeSuppliers.empty()) {
        plan.supportsExactCandidateScoring = BulkAnswer::YES;
      }
      return plan;
    }

    BulkScorer* buildMaxScoreBulk(
        MemPool& targetPool, const MaxScorePlan& plan) {
      for (const PlannedSupplier& prohibited : plan.prohibited) {
        QueryPrep::recordProhibitedCacheRoute(
            prohibited.supplier,
            QueryPrep::ProhibitedCacheRouteFamily::MAX_SCORE);
      }
      switch (plan.identityFallback) {
        case DisjunctionIdentityFallback::NONE:
          break;
        case DisjunctionIdentityFallback::DELETES:
          skipCount(SkipStats::disjCountIdentityDeleteFallbacks);
          break;
        case DisjunctionIdentityFallback::NON_TERM:
          skipCount(SkipStats::disjCountIdentityNonTermFallbacks);
          break;
        case DisjunctionIdentityFallback::PROFITABILITY:
          skipCount(
              SkipStats::disjCountIdentityProfitabilityFallbacks);
          break;
      }
      auto optional = targetPool.make_span<Query::Scorer*>(
          plan.optional.size());
      boost::container::small_vector<uint8_t, 16> floorPays;
      for (size_t i = 0; i < plan.optional.size(); i++) {
        optional[i] = plan.optional[i].plan->build(targetPool);
        assert(optional[i] != nullptr);
        floorPays.push_back(plan.optional[i].plan->shape().competitiveFloorPays);
      }
      auto& exclusion = *targetPool.make_vec<Query::Scorer*>();
      for (const PlannedSupplier& child : plan.prohibited) {
        Query::Scorer* scorer = child.plan->build(targetPool);
        assert(scorer != nullptr);
        scorer->recordWindowFilterCommit(true);
        if (child.shape.windowFillClause == Query::ClauseShape::DIRECT) {
          exclusion.push_back(scorer);
        } else {
          auto members = scorer->flatDisjunctionScorers();
          assert(!members.empty());
          for (Query::Scorer* member : members) {
            member->recordWindowFilterCommit(true);
            exclusion.push_back(member);
          }
        }
      }
      if (!plan.prohibited.empty()) {
        skipCount(SkipStats::bulkExclusionEngagements);
      }
      return targetPool.make<BooleanQuery::MaxScoreBulkScorer>(
          targetPool, optional, plan.optionalCosts,
          std::span<Query::Scorer*>(exclusion.data(), exclusion.size()),
          segment.maxDoc(), plan.aggregateClauseCost,
          plan.countRoute
              == MaxScoreCountRoute::DISJUNCTION_OF_CONJUNCTIONS,
          plan.countRoute
              == MaxScoreCountRoute::DISJUNCTION_IDENTITY,
          plan.identityLargestIndex, plan.uniformConstantCandidate, floorPays);
    }

    int64_t minFilterCost() const {
      int64_t cost = std::numeric_limits<int64_t>::max();
      for (auto* supplier : filterSuppliers) {
        if (supplier == nullptr) {
          return -1;
        }
        cost = std::min(cost, supplier->cost());
      }
      return cost;
    }

    FilteredDisjunctionPlanningResult planFilteredDisjunctionBulk(
        BulkUse use, const BulkScorerContext& bulkContext = {}) {
      auto declined = [&]() {
        return FilteredDisjunctionPlanningResult{
          noBulkPlan(), FilteredDisjunctionDisposition::DECLINED};
      };
      if (disableFilteredDisjunctionBatchForTests || allowsPruning
          || mandatoryShapeSuppliers.size() != 0 || optionalSources.size() < 2
          || prohibitedSources.size() != 0 || filterSuppliers.size() != 1
          || minShouldMatch != 1) {
        return declined();
      }
      auto* filterSupplier = filterSuppliers[0];
      if (filterSupplier == nullptr) return declined();
      int64_t filterCost = filterSupplier->cost();
      int32_t densityInverse = needsScores
          ? filteredDisjunctionBatchDensityInverseForTests
          : QueryPrep::kSparseBatchCountOwnDensityInverse;
      if (densityInverse <= 0
          || filterCost > segment.maxDoc() / densityInverse) {
        return declined();
      }

      Query::Demand filterDemand = Query::Demand::fromLeadCost(
          filterCost, use);
      Query::PlanContext filterContext =
          bulkScorerBuildContext(filterDemand, bulkContext);
      PlannedSupplier filter{};
      DocSet* filterDocs = nullptr;
      bool arrayFilterFeed = false;
      bool postingsFilterFeed = false;
      if (auto* docSetSupplier =
              dynamic_cast<PreparedDocSetSupplier*>(filterSupplier)) {
        DocSet* docs = docSetSupplier->docSet();
        if (docs == nullptr || docs->card() == 0) {
          return declined();
        }
        if (!disableFilteredDisjunctionArrayFeedForTests
            && docs->type == DocSet::ARRAY) {
          filterDocs = docs;
          arrayFilterFeed = true;
        } else {
          Query::ScorerShape shape =
              filterSupplier->describeScorer(filterContext);
          filter = {filterSupplier, shape, filterContext};
        }
      } else if (!QueryPrep::
                     disableSparseBatchPostingsFeedForTests) {
        Query::ScorerShape shape =
            describeResolved(filterSupplier, filterContext);
        if (shape.matchState == Query::MatchState::NONEMPTY
            && shape.directKind == Query::DirectScorerKind::TERM) {
          filter = {filterSupplier, shape, filterContext};
          postingsFilterFeed = true;
        }
      }
      if (!arrayFilterFeed && filter.supplier == nullptr) {
        return declined();
      }

      Query::Demand optionalDemand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max(), use);
      Query::PlanContext optionalContext =
          bulkScorerBuildContext(optionalDemand, bulkContext);
      boost::container::small_vector<PlannedSupplier, 16> entries;
      for (auto* supplier : optionalShapeSuppliers) {
        if (supplier == nullptr) {
          continue;
        }
        Query::ScorerShape shape =
            describeResolved(supplier, optionalContext);
        if (shape.matchState == Query::MatchState::EMPTY) {
          continue;
        }
        if (shape.reportedTwoPhase == Query::ReportedTwoPhase::YES) {
          return {
            noBulkPlan(),
            FilteredDisjunctionDisposition::TWO_PHASE_PULL,
          };
        }
        if (shape.matchState != Query::MatchState::NONEMPTY
            || shape.directKind != Query::DirectScorerKind::TERM) {
          return declined();
        }
        entries.push_back({supplier, shape, optionalContext});
      }
      if (entries.empty()) {
        return declined();
      }
      if (!needsScores) {
        std::sort(entries.begin(), entries.end(),
                  [](const PlannedSupplier& a,
                     const PlannedSupplier& b) {
                    return a.supplier->cost() > b.supplier->cost();
                  });
      }

      auto* state = pool.make<FilteredDisjunctionPlan>();
      state->owner = this;
      state->filter = filter;
      state->filterDocs = filterDocs;
      state->arrayFilterFeed = arrayFilterFeed;
      state->postingsFilterFeed = postingsFilterFeed;
      if (filter.supplier != nullptr) {
        state->filter.plan = filter.supplier->resolve(
            pool, filterContext);
      }
      state->optional = pool.make_span<PlannedSupplier>(entries.size());
      for (size_t i = 0; i < entries.size(); i++) {
        entries[i].plan = entries[i].supplier->resolve(
            pool, optionalContext);
        state->optional[i] = entries[i];
      }
      BulkPlan plan = knownBulkPlan(
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::YES);
      plan.buildState = state;
      // The resolved context already retains the use. Do not keep another
      // copy live across child planning and its virtual calls.

      return {plan, FilteredDisjunctionDisposition::BULK};
    }

    BulkScorer* buildFilteredDisjunctionBulk(
        MemPool& targetPool, const FilteredDisjunctionPlan& plan) {
      Query::Scorer* filterScorer = nullptr;
      std::span<const int32_t> filterDocs;
      TermQuery::Scorer* postingsScorer = nullptr;
      if (plan.arrayFilterFeed) {
        assert(plan.filterDocs != nullptr
               && plan.filterDocs->type == DocSet::ARRAY);
        filterDocs = ((ArrDocSet*) plan.filterDocs)->docs();
      } else {
        filterScorer = plan.filter.plan->build(targetPool);
        assert(filterScorer != nullptr);
        if (plan.postingsFilterFeed) {
          postingsScorer = dynamic_cast<DirectTermScorer*>(filterScorer);
          assert(postingsScorer != nullptr);
        }
      }
      auto terms = targetPool.make_span<TermQuery::Scorer*>(
          plan.optional.size());
      for (size_t i = 0; i < plan.optional.size(); i++) {
        Query::Scorer* scorer = plan.optional[i].plan->build(targetPool);
        terms[i] = dynamic_cast<DirectTermScorer*>(scorer);
        assert(terms[i] != nullptr);
      }
      return targetPool.make<BooleanQuery::FilteredDisjunctionBulkScorer>(
          targetPool, filterScorer, filterDocs, terms,
          segment.maxDoc(), postingsScorer);
    }

    BulkPlan planExactFilteredMandOptBulk(BulkUse use) {
      if (disableExactFilteredMandOptCompositionForTests || allowsPruning
          || mandatoryShapeSuppliers.size() != 1 || optionalSources.empty()
          || !prohibitedSources.empty() || filterSuppliers.size() != 1
          || minShouldMatch >= 1) {
        return noBulkPlan();
      }

      ConjunctionPlanningResult required = planConjunction(
          pool, ConjunctionMode::CANDIDATE,
          candidateRouteMask(), BulkUse::EXACT_CANDIDATE_SCORING);
      if (required.status != ConjunctionPlanStatus::READY
          || (required.plan.route
                  != ConjunctionRoute::CANDIDATE_DOC_SET_FILTER
              && required.plan.route
                  != ConjunctionRoute::CANDIDATE_POSTINGS_FILTER
              && required.plan.route
                  != ConjunctionRoute::CANDIDATE_SCORING_TERM)) {
        return noBulkPlan();
      }

      auto* mandatorySupplier = mandatoryShapeSuppliers[0];
      if (mandatorySupplier == nullptr) {
        return noBulkPlan();
      }
      int64_t leadCost = std::min(
          mandatorySupplier->cost(), filterSuppliers[0]->cost());
      Query::Demand demand = Query::Demand::fromLeadCost(leadCost, use);
      Query::PlanContext context = scorerBuildContext(demand);
      boost::container::small_vector<PlannedSupplier, 16> optional;
      for (auto* supplier : optionalShapeSuppliers) {
        if (supplier == nullptr) {
          continue;
        }
        Query::ScorerShape shape = describeResolved(supplier, context);
        if (shape.matchState == Query::MatchState::EMPTY) {
          continue;
        }
        if (shape.matchState != Query::MatchState::NONEMPTY
            || shape.reportedTwoPhase
                != Query::ReportedTwoPhase::NO) {
          return noBulkPlan();
        }
        optional.push_back({supplier, shape, context});
      }

      auto* state = pool.make<ExactFilteredMandOptPlan>();
      state->owner = this;
      state->required = pool.make<ConjunctionPlan>(required.plan);
      resolveConjunctionChildren(pool, *state->required);
      state->optional = pool.make_span<PlannedSupplier>(optional.size());
      for (size_t i = 0; i < optional.size(); i++) {
        optional[i].plan = optional[i].supplier->resolve(pool, context);
        state->optional[i] = optional[i];
      }
      BulkPlan plan = knownBulkPlan(
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::YES);
      plan.buildState = state;
      return plan;
    }

    BulkScorer* buildExactFilteredMandOptBulk(
        MemPool& targetPool, const ExactFilteredMandOptPlan& plan) {
      MaybeConjunctionBulk required =
          buildConjunction(targetPool, *plan.required);
      assert(required && required->usesCandidateRoute());
      if (!required) return nullptr;
      recordCandidateConjunctionEngagement(*required);
      skipCount(SkipStats::exactFilteredMandOptCompositions);
      if (plan.optional.empty()) return required->bulk;
      auto optional = targetPool.make_span<Query::Scorer*>(
          plan.optional.size());
      for (size_t i = 0; i < plan.optional.size(); i++) {
        optional[i] = plan.optional[i].plan->build(targetPool);
        assert(optional[i] != nullptr);
      }
      return targetPool.make<BooleanQuery::OptionalScoreBulkScorer>(
          required->bulk, optional);
    }

    BulkPlan planFilteredScoredBulk(BulkUse use, const BulkScorerContext& bulkContext) {
      // This route makes its scored body the membership source. A filter-led
      // query with no mandatory clause instead has rank-only optionals, so it
      // must stay on the pull MandOptScorer path.
      if (!needsScores || filterSuppliers.empty()
          || minShouldMatch > 1
          || (mandatoryShapeSuppliers.empty() && minShouldMatch < 1)) {
        return noBulkPlan();
      }
      int64_t localFilterCost = minFilterCost();
      if (localFilterCost < 0) {
        return noBulkPlan();
      }
      if (filterDensityRoutesToPull(
              localFilterCost, segment.maxDoc())) {
        return noBulkPlan();
      }

      BulkPlan exactMandOpt = planExactFilteredMandOptBulk(use);
      if (exactMandOpt.available == BulkAnswer::YES) {
        return exactMandOpt;
      }

      bool triedBody = allowsPruning && use == BulkUse::SCORED_WINDOWS
          && mandatoryShapeSuppliers.size() == 1 && mandatoryScores[0] != 0
          && mandatoryShapeSuppliers[0] != nullptr
          && optionalSources.empty() && minShouldMatch == 0 && prohibitedSources.empty()
          && describeResolved(mandatoryShapeSuppliers[0],
                 makePlanContext(Query::Demand::fromLeadCost(localFilterCost))).directKind
              == Query::DirectScorerKind::TERM;
      if (triedBody) {
        // Let a lone term use its own competitive window bounds.
        auto body = planWindowFilteredBody(
            mandatoryShapeSuppliers[0], localFilterCost, use, bulkContext);
        if (body.available == BulkAnswer::YES) return body;
      }

      // Let a direct filter participate in the same cost ordering as the
      // scored required terms. The cheapest required clause owns a docs-only
      // candidate feed, while the scored clauses define the competitive
      // window bound and score only survivors. If admission declines, retain
      // the existing scored-body plus WindowFilter plan below. With several
      // filters only a filter-led feed is taken: the cheapest filter leads
      // and the others are probed per candidate. A scored term feed over
      // several filters measured slower than the fallback for rare terms.
      // Its exclusions are checked as survivors score, so it cannot count
      // beside one.
      if (allowsPruning && !disableFilteredConjunctionBatchForTests
          && !mandatoryShapeSuppliers.empty() && optionalSources.empty()
          && minShouldMatch == 0
          && (prohibitedSources.empty() || !isMembershipWindowUse(use))) {
        probeTailFilters = true;
        ConjunctionPlanningResult candidate = planConjunction(
            pool, ConjunctionMode::CANDIDATE,
            candidateRouteMask(), BulkUse::EXACT_CANDIDATE_SCORING);
        probeTailFilters = false;
        if (candidate.status == ConjunctionPlanStatus::READY
            && (filterSuppliers.size() == 1
                || candidate.plan.route
                    != ConjunctionRoute::CANDIDATE_SCORING_TERM)) {
          resolveConjunctionChildren(pool, candidate.plan);
          auto* state = pool.make<ConjunctionPlan>(candidate.plan);
          state->owner = this;
          BulkPlan plan = knownBulkPlan(
              BulkAnswer::YES, prohibitedSources.empty() ? BulkAnswer::YES : BulkAnswer::NO, BulkAnswer::YES);
          plan.buildState = state;
          return plan;
        }
      }

      // Exclusions are admitted only by the candidate conjunction above.
      // The scored-body plus WindowFilter fallback has no AND-NOT stage.
      if (!prohibitedSources.empty() || triedBody) {
        return noBulkPlan();
      }

      // Ask the positive body to plan its own bulk route. This keeps route
      // identity and filter-sensitive admission in the supplier that will
      // construct the scorer, independent of whether normalization exposed
      // the body directly or wrapped it as a single child.
      Query::ScorerSupplier* bodySupplier = nullptr;
      if (mandatoryShapeSuppliers.size() == 1 && optionalSources.empty()
          && minShouldMatch < 1) {
        bodySupplier = mandatoryShapeSuppliers[0];
      } else if (mandatoryShapeSuppliers.empty() && optionalSources.size() == 1) {
        bodySupplier = optionalSources[0]->scorerSupplier(
            pool, segment, executionMode);
      } else {
        bodySupplier = makeSupplier(
            pool, segment, mandatoryShapeSuppliers, mandatoryScores,
            optionalSources,
            std::span<Query::SegmentSource* const>{},
            std::span<Query::ScorerSupplier* const>{},
            std::span<Query::ScorerSupplier* const>{}, minShouldMatch,
            needsScores, allowsPruning, uniformConstantCandidate,
            executionMode, scorePolicy);
      }
      return planWindowFilteredBody(bodySupplier, localFilterCost, use, bulkContext);
    }

    BulkPlan planWindowFilteredBody(Query::ScorerSupplier* bodySupplier, int64_t localFilterCost,
                                   BulkUse use, const BulkScorerContext& bulkContext) {
      if (bodySupplier == nullptr) return noBulkPlan();
      int64_t bodyCost = bodySupplier->cost();
      BulkScorerContext childContext{
          localFilterCost, filterSuppliers};
      childContext.expectedConsumption = bulkContext.expectedConsumption;
      BulkPlan bodyPlan = bodySupplier->planBulk(use, childContext);
      if (bodyPlan.available != BulkAnswer::YES) {
        return noBulkPlan();
      }
      if (bodyPlan.consumesFilters == BulkAnswer::YES) {
        return delegatedBulkPlan(bodySupplier, bodyPlan);
      }
      if (bodyPlan.consumesFilters != BulkAnswer::NO
          || bodyPlan.windowFilterConsumption == WindowFilterConsumption::NO) {
        return noBulkPlan();
      }

      auto attach = [&](std::span<PlannedSupplier> filters, DocSet* exact, bool probe) {
        auto* state = pool.make<FilteredBodyPlan>();
        state->owner = this;
        state->bodySupplier = bodySupplier;
        state->bodyPlan = bodyPlan;
        state->filterCost = localFilterCost;
        state->probe = probe;
        state->exactFilter = exact;
        state->filters = pool.make_span<PlannedSupplier>(filters.size());
        for (size_t i = 0; i < filters.size(); i++) {
          auto& filter = filters[i];
          filter.plan = filter.supplier->resolve(pool, filter.buildContext);
          state->filters[i] = filter;
        }
        BulkPlan plan = bodyPlan;
        plan.buildState = state;
        return plan;
      };

      bool probe = bodyPlan.windowFilterConsumption == WindowFilterConsumption::FILL_OR_PROBE
          && !disableFilterMaskProbeForTests
          && localFilterCost > 0
          && localFilterCost >= (int64_t) segment.maxDoc()
                                   / kMaskProbeMinFilterDensityInverse
          && bodyCost <= (localFilterCost - 1) / kMaskProbeAdvanceWeight;
      if (allowsPruning && use == BulkUse::SCORED_WINDOWS
          && filterSuppliers.size() == 1 && filterSuppliers[0] != nullptr) {
        if (auto* exact = filterSuppliers[0]->exactDocSet()) {
          return attach({}, exact, probe && exact->type == DocSet::BITSET);
        }
      }
      // A mask consumes the physical windows reached by the body, not just
      // its candidate docids. Resolve the filter for the consumption chosen
      // here so a sparse verifier cannot turn into a whole-column scan.
      Query::Demand filterDemand = windowFillDemand(bodyCost, use);
      Query::PlanContext filterContext = scorerBuildContext(filterDemand);
      // A probing filter sees only the body's matches; a filling one walks
      // the windows.
      auto bodyWork = bodySupplier->membershipWork(segment.maxDoc());
      boost::container::small_vector<PlannedSupplier, 16> filters;
      for (;;) {
        filterContext.membershipConsumption = probe
            ? Query::MembershipConsumption::CANDIDATES
            : Query::MembershipConsumption::WINDOWS;
        filterContext.demand.expectedCandidates =
            probe && bodyWork.knownMatches ? bodyWork.matches : -1;
        filters.clear();
        bool retryFill = false;
        for (Query::ScorerSupplier* supplier : filterSuppliers) {
          if (supplier == nullptr) return noBulkPlan();
          Query::ScorerShape shape = describeResolved(supplier, filterContext);
          if (shape.matchState == Query::MatchState::EMPTY) return noBulkPlan();
          // Keep the prior admission for fill-only bodies. Unknown predicates
          // can be much cheaper to verify on pull candidates than to fill.
          if (bodyPlan.windowFilterConsumption == WindowFilterConsumption::FILL
              && shape.matchState == Query::MatchState::UNKNOWN) return noBulkPlan();
          if (probe && shape.membershipConsumption != Query::MembershipConsumption::CANDIDATES) {
            retryFill = true;
            break;
          }
          if (shape.windowFillClause != Query::ClauseShape::DIRECT) return noBulkPlan();
          filters.push_back({supplier, shape, filterContext});
        }
        if (!retryFill) break;
        probe = false;
      }
      // The sparsest filter first: a fill stops at the first empty
      // intersection and a probe at the first rejecting filter. A stable
      // insertion sort over costs read once (cost() is not always a field
      // read): a query carries few filters, and it allocates nothing.
      if (filters.size() > 1) {
        boost::container::small_vector<int64_t, 16> costs;
        for (const auto& filter : filters) costs.push_back(filter.supplier->cost());
        for (size_t i = 1; i < filters.size(); i++) {
          size_t j = i;
          while (j > 0 && costs[j - 1] > costs[i]) j--;
          std::rotate(filters.begin() + j, filters.begin() + i,
                      filters.begin() + i + 1);
          std::rotate(costs.begin() + j, costs.begin() + i,
                      costs.begin() + i + 1);
        }
      }
      return attach({filters.data(), filters.size()}, nullptr, probe);
    }

    BulkScorer* buildFilteredBodyBulk(
        MemPool& targetPool, const FilteredBodyPlan& plan) {
      WindowFilter* filter;
      if (plan.exactFilter != nullptr) {
        filter = targetPool.make<WindowFilter>(targetPool, *plan.exactFilter, plan.probe);
      } else {
        auto scorers = targetPool.make_span<Query::Scorer*>(plan.filters.size());
        for (size_t i = 0; i < plan.filters.size(); i++) {
          scorers[i] = plan.filters[i].plan->build(targetPool);
          if (scorers[i] == nullptr) return nullptr;
        }
        filter = targetPool.make<WindowFilter>(targetPool, scorers, plan.probe, plan.filterCost);
      }
      BulkScorer* bulk = plan.bodySupplier->buildBulk(targetPool, plan.bodyPlan);
      if (bulk == nullptr) return nullptr;
      bool attached = bulk->attachWindowFilter(filter);
      assert(attached);
      return attached ? bulk : nullptr;
    }

    BulkPlan planFilterOnlyBulk(BulkUse use, const BulkScorerContext& bulkContext) {
      boost::container::small_vector<PlannedBulkSupplier, 16> entries;
      entries.reserve(filterSuppliers.size());
      // Every filter is read over the whole segment, however few documents
      // another one leaves. Tell each the least any other matches: one that
      // is dear to read and cheap to check then declines.
      const Query::ScorerSupplier* rarest = nullptr;
      int64_t least = std::numeric_limits<int64_t>::max(), nextLeast = least;
      if (filterSuppliers.size() > 1) {
        for (auto* supplier : filterSuppliers) {
          if (supplier == nullptr) return noBulkPlan();
          // cost() can be a prior; a column's sketch knows its range's yield.
          int64_t matches = std::min(supplier->cost(),
              (int64_t)std::ceil(supplier->membershipWork(segment.maxDoc()).matches));
          if (matches < least) {
            nextLeast = least;
            least = matches;
            rarest = supplier;
          } else {
            nextLeast = std::min(nextLeast, matches);
          }
        }
      }
      auto withSiblings = [&](const Query::ScorerSupplier* child, BulkScorerContext context) {
        context.siblingCost = std::min(bulkContext.siblingCost, child == rarest ? nextLeast : least);
        return context;
      };
      for (auto* supplier : filterSuppliers) {
        if (supplier == nullptr) return noBulkPlan();
        BulkPlan child = supplier->planBulk(use, withSiblings(supplier, {}));
        if (child.available != BulkAnswer::YES
            || child.hasConstantCount()) return noBulkPlan();
        entries.push_back({supplier, supplier->cost(), child});
      }
      std::sort(entries.begin(), entries.end(),
                [](const PlannedBulkSupplier& a,
                   const PlannedBulkSupplier& b) {
                  return a.cost < b.cost;
                });
      if (!entries.empty() && std::min(bulkContext.expectedConsumption.span,
                                       bulkContext.prefixSpan) < segment.maxDoc()) {
        auto& lead = entries[0];
        lead.plan = lead.supplier->planBulk(use, withSiblings(lead.supplier, bulkContext));
        if (lead.plan.available != BulkAnswer::YES || lead.plan.hasConstantCount()) return noBulkPlan();
      }
      auto* state = pool.make<FilterOnlyPlan>();
      state->owner = this;
      state->filters = pool.make_span<PlannedBulkSupplier>(entries.size());
      std::copy(entries.begin(), entries.end(), state->filters.begin());
      BulkPlan plan = knownBulkPlan(
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::NO);
      plan.buildState = state;
      return plan;
    }

    BulkScorer* buildFilterOnlyBulk(
        MemPool& targetPool, const FilterOnlyPlan& plan) {
      auto bulks = targetPool.make_span<BulkScorer*>(
          plan.filters.size());
      for (size_t i = 0; i < plan.filters.size(); i++) {
        bulks[i] = plan.filters[i].supplier->buildBulk(
            targetPool, plan.filters[i].plan);
        assert(bulks[i] != nullptr);
      }
      if (bulks.size() == 1) {
        // Wrap even the single-clause case: the wrapper owns the
        // non-scoring contract (constant-0 score windows, no impact
        // pruning by the lead).
        return targetPool.make<BooleanQuery::FilterOnlyBulkScorer>(
            bulks[0], std::span<uint64_t>{}, std::span<uint64_t>{},
            0, segment.maxDoc());
      }

      int32_t maxDoc = segment.maxDoc();
      size_t wordCount = FixedBitSet::sizeInWords(maxDoc);
      auto filterWords = targetPool.make_span<uint64_t>(wordCount);
      auto clauseWords = targetPool.make_span<uint64_t>(wordCount);
      bool first = true;
      for (size_t i = 1; i < bulks.size(); i++) {
        DocSetBuilder builder(maxDoc);
        int64_t count = 0;
        for (int32_t cursor = 0;
             cursor != PostingsReader::END && cursor < maxDoc; ) {
          int32_t next = bulks[i]->countNextWindow(
              count, &builder, nullptr, cursor, maxDoc);
          if (next == PostingsReader::END) {
            break;
          }
          assert(next > cursor);
          cursor = next;
        }
        assert(count == builder.card());
        auto docs = builder.build();
        std::fill(clauseWords.begin(), clauseWords.end(), 0);
        if (docs->type == DocSet::BITSET) {
          const auto& bits = ((BitDocSet*) docs.get())->bits();
          std::copy(bits.words, bits.words + wordCount, clauseWords.begin());
        } else {
          for (int32_t doc : ((ArrDocSet*) docs.get())->docs()) {
            clauseWords[(size_t) doc >> 6] |= 1ULL << (doc & 63);
          }
        }
        if (first) {
          std::copy(clauseWords.begin(), clauseWords.end(), filterWords.begin());
          first = false;
        } else {
          for (size_t word = 0; word < wordCount; word++) {
            filterWords[word] &= clauseWords[word];
          }
        }
      }

      int32_t filterCard = 0;
      for (uint64_t word : filterWords) {
        filterCard += (int32_t) std::popcount(word);
      }
      return targetPool.make<BooleanQuery::FilterOnlyBulkScorer>(
          bulks[0], filterWords, clauseWords, filterCard, maxDoc);
    }

    BulkPlan planBulk(
        BulkUse use, const BulkScorerContext& bulkContext) override {
      // The bulk scorers add scores up, but matches do not depend on the policy.
      if (scorePolicy.kind != ScorePolicy::SUM && use != BulkUse::COUNT_WINDOWS) return noBulkPlan();
      if (bulkContext.requireExactRankingScores) {
        BulkPlan plan;
        if (bulkContext.requireLoneScore) {
          bool lone = std::ranges::count_if(optionalShapeSuppliers, [](auto* child) { return child != nullptr; }) == 1;
          if (!lone || !mandatoryShapeSuppliers.empty() || !filterSuppliers.empty()) return plan;
        } else if (mandatoryShapeSuppliers.empty()) {
          return plan;  // optional clauses alone can add up in another order
        }
        for (size_t i = 0; i < mandatoryShapeSuppliers.size(); i++) {
          auto* child = mandatoryShapeSuppliers[i];
          if (mandatoryScores[i] && child != nullptr
              && child->planBulk(use, bulkContext).rankingScoresExact != BulkAnswer::YES) return plan;
        }
        for (auto* child : optionalShapeSuppliers) {
          if (child != nullptr
              && child->planBulk(use, bulkContext).rankingScoresExact != BulkAnswer::YES) return plan;
        }
        plan.rankingScoresExact = BulkAnswer::YES;
        return plan;
      }
      if (bulkContext.requireConstantCount) {
        if (mandatoryShapeSuppliers.empty() && prohibitedSources.empty()
            && filterSuppliers.empty() && minShouldMatch <= 1
            && optionalShapeSuppliers.size() == 1
            && optionalShapeSuppliers[0] != nullptr) {
          return optionalShapeSuppliers[0]->planBulk(use, bulkContext);
        }
        return noBulkPlan();
      }
      bool hasEnclosingFilters = bulkContext.hasFilter()
          || !bulkContext.filterSuppliers.empty();
      if (hasEnclosingFilters && !filterSuppliers.empty()) {
        return noBulkPlan();
      }

      if (hasEnclosingFilters && !disableIntegratedFilteredCountForTests
          && !needsScores && optionalSources.empty()
          && prohibitedSources.empty() && minShouldMatch < 1) {
        if (mandatoryShapeSuppliers.size() == 1) {
          Query::ScorerSupplier* child = mandatoryShapeSuppliers[0];
          if (child != nullptr) {
            BulkPlan childPlan = child->planBulk(use, bulkContext);
            if (childPlan.available == BulkAnswer::YES
                && childPlan.consumesFilters == BulkAnswer::YES) {
              return delegatedBulkPlan(child, childPlan);
            }
          }
        } else if (mandatoryShapeSuppliers.size() >= 2
                   && !bulkContext.filterSuppliers.empty()) {
          BulkPlan plan = planConjunctionBulk(
              use, ConjunctionMode::EXHAUSTIVE, allRouteMask(),
              bulkContext.filterSuppliers, bulkContext);
          if (plan.available == BulkAnswer::YES) return plan;
        }
      }
      if (bulkContext.requireFilterConsumption) {
        return noBulkPlan();
      }

      if (mandatoryShapeSuppliers.empty() && optionalSources.empty()
          && prohibitedSources.empty() && !filterSuppliers.empty()) {
        return planFilterOnlyBulk(use, bulkContext);
      }

      if (needsScores && !prohibitedSources.empty()) {
        if (!filterSuppliers.empty()
            && !disableFilteredScoredBulkForTests) {
          BulkPlan filtered = planFilteredScoredBulk(use, bulkContext);
          if (filtered.available == BulkAnswer::YES) return filtered;
        }
        bool maxScoreShape = mandatoryShapeSuppliers.empty()
            && filterSuppliers.empty() && minShouldMatch <= 1
            && optionalSources.size() >= 2;
        if (!maxScoreShape || disableBulkExclusionForTests) {
          return noBulkPlan();
        }
        return planMaxScoreBulk(use, true, bulkContext);
      }

      if (!filterSuppliers.empty() && mandatoryShapeSuppliers.empty()
          && prohibitedSources.empty() && optionalSources.size() >= 2
          && minShouldMatch == 1 && !allowsPruning) {
        auto disjunction = planFilteredDisjunctionBulk(use, bulkContext);
        if (disjunction.disposition
            == FilteredDisjunctionDisposition::BULK) {
          return disjunction.plan;
        }
        if (disjunction.disposition
            == FilteredDisjunctionDisposition::TWO_PHASE_PULL) {
          return noBulkPlan();
        }
      }

      if (needsScores && !allowsPruning
          && !disableFilteredConjunctionBatchForTests
          && !filterSuppliers.empty()
          && mandatoryShapeSuppliers.size() >= 1
          && (!disableFilteredConjMultiTermForTests
              || mandatoryShapeSuppliers.size() == 1)
          && optionalSources.empty() && prohibitedSources.empty()) {
        BulkPlan candidate = planConjunctionBulk(
            BulkUse::EXACT_CANDIDATE_SCORING,
            ConjunctionMode::CANDIDATE, candidateRouteMask());
        if (candidate.available == BulkAnswer::YES) return candidate;
      }

      if (hasRestrictedMembership()) {
        if (!prohibitedSources.empty()
            && ConjunctionBulkScorer::disableNegatedCountForTests) {
          return noBulkPlan();
        }
        // One clause or one union beside exclusions: ranking reads the postings
        // that the count reads, unless it can skip some, and that takes more
        // blocks of them than hits.
        if (filterSuppliers.empty() && mandatoryShapeSuppliers.size() + (size_t)!optionalSources.empty() == 1
            && cost() < bulkContext.hitsRankedApart * Postings::DOCS_BLOCK_SIZE) {
          return noBulkPlan();
        }
        if (!disableIntegratedFilteredCountForTests
            && mandatoryShapeSuppliers.size() == 1
            && optionalSources.empty() && prohibitedSources.empty()
            && !filterSuppliers.empty() && minShouldMatch < 1) {
          Query::ScorerSupplier* child = mandatoryShapeSuppliers[0];
          int64_t filterCost = minFilterCost();
          if (child != nullptr && filterCost >= 0) {
            BulkScorerContext context{
                filterCost, filterSuppliers, true};
            context.expectedConsumption = bulkContext.expectedConsumption;
            BulkPlan childPlan = child->planBulk(use, context);
            if (childPlan.available == BulkAnswer::YES
                && childPlan.consumesFilters == BulkAnswer::YES) {
              return delegatedBulkPlan(child, childPlan);
            }
          }
        }
        BulkPlan conjunction = planConjunctionBulk(
            use, ConjunctionMode::EXHAUSTIVE,
            countRouteMask(!disableFilterClauseCountForTests), {}, bulkContext);
        if (conjunction.available == BulkAnswer::YES) {
          return conjunction;
        }
        bool pureFilteredDisjunction = mandatoryShapeSuppliers.empty()
            && prohibitedSources.empty() && optionalSources.size() >= 2
            && minShouldMatch == 1;
        if (!pureFilteredDisjunction) return noBulkPlan();
        return planFilteredDisjunctionBulk(use, bulkContext).plan;
      }

      if (needsScores && !filterSuppliers.empty()) {
        return disableFilteredScoredBulkForTests
            ? noBulkPlan() : planFilteredScoredBulk(use, bulkContext);
      }
      if (optionalSources.empty() && prohibitedSources.empty()
          && filterSuppliers.empty() && mandatoryShapeSuppliers.size() >= 2) {
        // An unscored count or domain over required clauses alone is
        // membership like a filtered count body: per-clause demand lets a
        // verifying clause (a column check beside a term) take the lead's
        // candidates in batches, and its proofs skip whole windows.
        if (!needsScores && isMembershipWindowUse(use)
            && !disableRequiredCountMembershipForTests) {
          BulkPlan membership = planConjunctionBulk(
              use, ConjunctionMode::EXHAUSTIVE,
              countRouteMask(!disableFilterClauseCountForTests), {}, bulkContext);
          if (membership.available == BulkAnswer::YES) return membership;
        }
        return planConjunctionBulk(
            use, ConjunctionMode::SCORED_BODY,
            routeBit(ConjunctionRoute::GENERIC), {}, bulkContext);
      }
      if (!disableMandOptBulkForTests && mandatoryShapeSuppliers.size() == 1
          && !optionalSources.empty() && prohibitedSources.empty()
          && filterSuppliers.empty() && minShouldMatch < 1) {
        return planMandOptBulk(use, bulkContext);
      }
      if (!mandatoryShapeSuppliers.empty() || !prohibitedSources.empty()
          || !filterSuppliers.empty() || minShouldMatch > 1
          || optionalSources.size() < 2) {
        return noBulkPlan();
      }
      return planMaxScoreBulk(use, false, bulkContext);
    }

    void recordBulkPlanCommitment(
        BulkUse use, const BulkScorerContext& bulkContext,
        const BulkPlan& plan) override {
      if (plan.available == BulkAnswer::NO && needsScores
          && !prohibitedSources.empty()) {
        bool maxScoreShape = mandatoryShapeSuppliers.empty()
            && filterSuppliers.empty() && minShouldMatch <= 1
            && optionalSources.size() >= 2;
        if (!maxScoreShape) {
          skipCount(SkipStats::bulkExclusionShapeFallbacks);
        } else if (disableBulkExclusionForTests) {
          skipCount(SkipStats::bulkExclusionDisabledFallbacks);
        } else {
          size_t positiveCount = 0;
          Query::PlanContext context = scorerBuildContext(
              Query::Demand::fromLeadCost(
                  std::numeric_limits<int64_t>::max(), use));
          for (Query::ScorerSupplier* supplier
               : optionalShapeSuppliers) {
            if (supplier != nullptr
                && describeResolved(supplier, context).matchState
                    == Query::MatchState::NONEMPTY) {
              positiveCount++;
            }
          }
          if (positiveCount < 2) {
            skipCount(
                SkipStats::bulkExclusionPositiveSegmentFallbacks);
          } else {
            skipCount(SkipStats::bulkExclusionUnsupportedFallbacks);
          }
        }
      }
      if (plan.available == BulkAnswer::NO
          && bulkContext.hasFilter()
          && !disableMandOptBulkForTests
          && mandatoryShapeSuppliers.size() == 1
          && !optionalSources.empty() && prohibitedSources.empty()
          && filterSuppliers.empty() && minShouldMatch < 1
          && !disableFilteredMandOptFillGateForTests
          && filterDensityBelow(
              bulkContext.filterCost, segment.maxDoc(),
              kMandOptScalarFillDensityInverse)
          && mandatoryShapeSuppliers[0] != nullptr
          && mandatoryShapeSuppliers[0]->scoreBlockFillKind()
              == Query::ScorerSupplier::ScoreBlockFillKind::
                  DEFAULT_SCALAR) {
        skipCount(SkipStats::mandOptBulkScalarFillFallbacks);
      }
      int64_t localFilterCost = minFilterCost();
      if (plan.available == BulkAnswer::NO && needsScores
          && !filterSuppliers.empty() && localFilterCost >= 0
          && !filterDensityRoutesToPull(
              localFilterCost, segment.maxDoc())) {
        Query::ScorerSupplier* body = nullptr;
        if (mandatoryShapeSuppliers.size() == 1 && optionalSources.empty()
            && minShouldMatch < 1) {
          body = mandatoryShapeSuppliers[0];
        } else if (mandatoryShapeSuppliers.empty()
                   && optionalSources.size() == 1) {
          body = optionalShapeSuppliers[0];
        } else {
          body = makeSupplier(
              pool, segment, mandatoryShapeSuppliers, mandatoryScores,
              optionalSources,
              std::span<Query::SegmentSource* const>{},
              std::span<Query::ScorerSupplier* const>{},
              std::span<Query::ScorerSupplier* const>{},
              minShouldMatch, needsScores, allowsPruning,
              uniformConstantCandidate, executionMode, scorePolicy);
        }
        if (body != nullptr) {
          BulkScorerContext childContext{
              localFilterCost, filterSuppliers};
          BulkPlan childPlan = body->planBulk(use, childContext);
          if (childPlan.available == BulkAnswer::NO) {
            body->recordBulkPlanCommitment(
                use, childContext, childPlan);
          }
        }
      }
      if (use == BulkUse::COUNT_WINDOWS
          && plan.available == BulkAnswer::NO) {
        recordDisjunctionCountIdentityShapeFallbacks();
      }
      if (bulkContext.hasFilter()
          || !bulkContext.filterSuppliers.empty()
          || bulkContext.requireFilterConsumption) {
        return;
      }
      if (use == BulkUse::EXACT_CANDIDATE_SCORING) {
        if (filteredDisjunctionDensityDecline()) {
          skipCount(SkipStats::filteredDisjBatchDensityFallbacks);
        }
        return;
      }

      if (!hasRestrictedMembership()) return;
      bool pureFilteredDisjunction = mandatoryShapeSuppliers.empty()
          && prohibitedSources.empty() && optionalSources.size() >= 2
          && minShouldMatch == 1;
      if (!pureFilteredDisjunction) {
        return;
      }
      if (filteredDisjunctionDensityDecline()) {
        skipCount(SkipStats::filteredDisjBatchDensityFallbacks);
      }
      auto disjunction = planFilteredDisjunctionBulk(use);
      if (disjunction.plan.available == BulkAnswer::NO) {
        skipCount(SkipStats::disjCountIdentityFilterFallbacks);
      }
    }

    void recordDisjunctionCountIdentityShapeFallbacks() const {
      if (needsScores || optionalSources.size() < 2) return;
      if (!mandatoryShapeSuppliers.empty()) {
        skipCount(SkipStats::disjCountIdentityRequiredFallbacks);
      }
      if (!prohibitedSources.empty()) {
        skipCount(SkipStats::disjCountIdentityProhibitedFallbacks);
      }
      if (minShouldMatch > 1) {
        skipCount(SkipStats::disjCountIdentityMinMatchFallbacks);
      }
    }

    BulkScorer* buildBulk(
        MemPool& targetPool, const BulkPlan& plan) override {
      assert(plan.buildState != nullptr
             && plan.buildState->owner == this);
      auto* state = static_cast<const BooleanBulkBuildState*>(
          plan.buildState);
      switch (state->kind) {
        case BooleanBulkBuildState::Kind::CONJUNCTION: {
          const auto& conjunction =
              *static_cast<const ConjunctionPlan*>(state);
          if (conjunction.use == BulkUse::COUNT_WINDOWS) {
            recordDisjunctionCountIdentityShapeFallbacks();
          }
          recordConjunctionPlanCommitment(conjunction);
          MaybeConjunctionBulk result =
              buildConjunction(targetPool, conjunction);
          if (!result) return nullptr;
          if (result->usesCandidateRoute()) {
            recordCandidateConjunctionEngagement(*result);
          } else if (conjunction.mode == ConjunctionMode::EXHAUSTIVE
                     && result->route
                         == ConjunctionRoute::COUNT_POSTINGS_SAMPLE) {
            skipCount(SkipStats::filteredConjBatchEngagements);
            skipCount(
                SkipStats::filteredConjBatchPostingsFeedEngagements);
          }
          return result->bulk;
        }
        case BooleanBulkBuildState::Kind::MAND_OPT:
          return buildMandOptBulk(
              targetPool, *static_cast<const MandOptPlan*>(state));
        case BooleanBulkBuildState::Kind::MAX_SCORE:
          return buildMaxScoreBulk(
              targetPool, *static_cast<const MaxScorePlan*>(state));
        case BooleanBulkBuildState::Kind::FILTERED_DISJUNCTION:
          return buildFilteredDisjunctionBulk(
              targetPool,
              *static_cast<const FilteredDisjunctionPlan*>(state));
        case BooleanBulkBuildState::Kind::EXACT_FILTERED_MAND_OPT:
          return buildExactFilteredMandOptBulk(
              targetPool,
              *static_cast<const ExactFilteredMandOptPlan*>(state));
        case BooleanBulkBuildState::Kind::FILTERED_BODY:
          return buildFilteredBodyBulk(
              targetPool,
              *static_cast<const FilteredBodyPlan*>(state));
        case BooleanBulkBuildState::Kind::FILTER_ONLY:
          return buildFilterOnlyBulk(
              targetPool, *static_cast<const FilterOnlyPlan*>(state));
        case BooleanBulkBuildState::Kind::DELEGATE_CHILD: {
          const auto& delegated =
              *static_cast<const DelegateChildPlan*>(state);
          return delegated.child->buildBulk(
              targetPool, delegated.childPlan);
        }
      }
      std::unreachable();
    }
  };

  template <typename SourceAt>
  static std::span<Query::ScorerSupplier*> collectMandatorySuppliers(
      MemPool& targetPool, IndexReader::Segment& segment, size_t count,
      SourceAt sourceAt, Query::SupplierExecutionMode executionMode,
      std::span<const MandatoryCache> cache, IndexReader& reader, bool allowsPruning) {
    if (count == 0) return {};
    auto suppliers = targetPool.make_span<Query::ScorerSupplier*>(count);
    size_t next = 0;
    auto mode = allowsPruning ? QueryPrep::FilterSupplierMode::DENSITY_ROUTED
        : QueryPrep::FilterSupplierMode::EXHAUSTIVE_CLAUSE;
    for (size_t i = 0; i < count; i++) {
      if (next < cache.size() && cache[next].clause == i) {
        const auto& entry = cache[next++];
        suppliers[i] = QueryPrep::filterSupplier(targetPool, *entry.weight, entry.use,
            reader, segment, mode, 0, executionMode,
            entry.use->work((size_t)segment.ord).observedOnly(), entry.rawWeight, entry.score);
      } else {
        suppliers[i] = sourceAt(i).scorerSupplier(targetPool, segment, executionMode);
      }
    }
    return suppliers;
  }

  static Query::ScorerSupplier* makeSupplier(
      MemPool& targetPool,
      IndexReader::Segment& segment,
      std::span<Query::ScorerSupplier* const> mandatorySuppliers,
      std::span<const uint8_t> mandatoryScores,
      std::span<Query::SegmentSource* const> optionalSources,
      std::span<Query::SegmentSource* const> prohibitedSources,
      std::span<Query::ScorerSupplier* const> prohibitedShapeSuppliers,
      std::span<Query::ScorerSupplier* const> filterSuppliers,
      int minShouldMatch,
      bool needsScores,
      bool allowsPruning,
      bool uniformConstantCandidate,
      Query::SupplierExecutionMode executionMode,
      ScorePolicy scorePolicy) {
    // Weight-time optional removal can expose a Boolean child that
    // normalization could not unwrap while the optionals were still present.
    // Preserve the child's complete supplier contract, including bulkScorer.
    if (minShouldMatch < 1 && mandatorySuppliers.size() == 1
        && optionalSources.empty()
        && prohibitedSources.empty() && filterSuppliers.empty()) {
      auto* child = mandatorySuppliers[0];
      if (child != nullptr) return child;
    }
    auto optionalShapeSuppliers = QueryPrep::collectSuppliers(
        targetPool, segment, optionalSources, executionMode);
    assert(prohibitedShapeSuppliers.size() == prohibitedSources.size());
    // A pure disjunction whose live clauses reduce to one in this segment
    // is that clause: its matches and scores are the boolean's. Preserve
    // the survivor's complete supplier contract, including bulkScorer, so
    // a dropped-clause singleton keeps the clause's own execution routes.
    // A clause is dead only when its own shape proves it empty; the cost
    // check just keeps describeScorer off live-clause construction.
    if (minShouldMatch <= 1 && mandatorySuppliers.empty()
        && prohibitedSources.empty() && filterSuppliers.empty()) {
      Query::ScorerSupplier* survivor = nullptr;
      bool single = true;
      for (auto* supplier : optionalShapeSuppliers) {
        if (supplier == nullptr) continue;
        if (supplier->cost() == 0) {
          auto planContext = supplier->makePlanContext(
              Query::Demand::fromLeadCost(0));
          if (supplier->describeScorer(planContext).matchState
              == Query::MatchState::EMPTY) {
            continue;
          }
        }
        if (survivor != nullptr) {
          single = false;
          break;
        }
        survivor = supplier;
      }
      if (single && survivor != nullptr) {
        return survivor;
      }
    }
    int64_t shapeRequiredCost = segment.maxDoc();
    for (auto* supplier : mandatorySuppliers) {
      if (supplier != nullptr) {
        shapeRequiredCost = std::min(shapeRequiredCost, supplier->cost());
      }
    }
    for (auto* supplier : filterSuppliers) {
      if (supplier != nullptr) {
        shapeRequiredCost = std::min(shapeRequiredCost, supplier->cost());
      }
    }
    return targetPool.make<Supplier>(
      targetPool, segment, mandatorySuppliers, mandatoryScores, optionalSources,
      prohibitedSources, filterSuppliers,
      optionalShapeSuppliers, prohibitedShapeSuppliers, shapeRequiredCost,
      minShouldMatch, needsScores, allowsPruning,
      uniformConstantCandidate, executionMode, scorePolicy);
  }

  class BooleanPreparedWeight final : public Query::Weight::PreparedWeight {
    std::span<Query::Weight*> filterWeights;
    IndexReader& reader;
    std::vector<QueryPrep::PreparedSource> mandatorySources;
    std::vector<uint8_t> mandatoryScores;
    std::span<const MandatoryCache> mandatoryCache;
    std::vector<QueryPrep::PreparedSource> optionalSources;
    std::vector<QueryPrep::PreparedSource> prohibitedSources;
    std::vector<DomainHandle> filterDomains;
    std::span<const uint8_t> prohibitedCacheRoutes;
    bool hasFilters = false;
    // The prohibited clauses are folded into filterDomains.
    bool prohibitedFolded = false;
    bool prohibitedCacheEnabled = false;
    ScorePolicy scorePolicy;
    int minShouldMatch = 0;
    bool needsScores = false;
    bool allowsPruning = false;
    bool uniformConstantCandidate = false;
    Query::SupplierExecutionMode preparedMode;

  public:
    BooleanPreparedWeight(std::span<Query::Weight*> filterWeights,
                          IndexReader& reader,
                          std::vector<QueryPrep::PreparedSource>&& mandatorySources,
                          std::span<const uint8_t> mandatoryScores,
                          std::span<const MandatoryCache> mandatoryCache,
                          std::vector<QueryPrep::PreparedSource>&& optionalSources,
                          std::vector<QueryPrep::PreparedSource>&& prohibitedSources,
                          std::vector<DomainHandle>&& filterDomains,
                          std::span<const uint8_t> prohibitedCacheRoutes,
                          bool hasFilters, bool prohibitedFolded,
                          bool prohibitedCacheEnabled,
                          int minShouldMatch, bool needsScores,
                          bool allowsPruning,
                          bool uniformConstantCandidate,
                          ScorePolicy scorePolicy, Query::SupplierExecutionMode preparedMode)
      : filterWeights(filterWeights), reader(reader),
        mandatorySources(std::move(mandatorySources)),
        mandatoryScores(mandatoryScores.begin(), mandatoryScores.end()), mandatoryCache(mandatoryCache),
        optionalSources(std::move(optionalSources)),
        prohibitedSources(std::move(prohibitedSources)),
        filterDomains(std::move(filterDomains)),
        prohibitedCacheRoutes(prohibitedCacheRoutes),
        hasFilters(hasFilters), prohibitedFolded(prohibitedFolded),
        prohibitedCacheEnabled(prohibitedCacheEnabled),
        scorePolicy(scorePolicy), minShouldMatch(minShouldMatch),
        needsScores(needsScores), allowsPruning(allowsPruning),
        uniformConstantCandidate(uniformConstantCandidate), preparedMode(preparedMode) {}

    size_t retainedBytes() const noexcept override {
      size_t bytes = sizeof(*this) + mandatoryScores.capacity() * sizeof(uint8_t)
          + filterDomains.capacity() * sizeof(DomainHandle);
      // Only directly owned materializations belong to this prepared
      // window. Borrowed cache primitives keep their external accounting.
      for (const auto& domain : filterDomains) {
        if (domain.ownsStorage()) bytes += domain.get()->ramBytesUsed();
      }
      for (const auto* sources : {&mandatorySources, &optionalSources, &prohibitedSources}) {
        bytes += sources->capacity() * sizeof(QueryPrep::PreparedSource);
        for (const auto& source : *sources) if (source.prepared) bytes += source.prepared->retainedBytes();
      }
      return bytes;
    }

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      if (hasFilters
          && preparedMode != Query::SupplierExecutionMode::RAW_MEMBERSHIP
          && executionMode
              == Query::SupplierExecutionMode::RAW_MEMBERSHIP) {
        throw std::logic_error(
            "raw membership cannot consume a prepared filter domain");
      }
      std::span<Query::ScorerSupplier*> filterSuppliers;
      if (hasFilters) {
        auto* filterDomain = filterDomains[(size_t)segment.ord].get();
        filterSuppliers = {targetPool.make_arr<Query::ScorerSupplier*>(1), 1};
        filterSuppliers[0] = targetPool.make<QueryPrep::DocSetSupplier>(filterDomain, segment);
      }
      std::span<Query::SegmentSource*> prohibitedSegmentSources;
      std::span<Query::ScorerSupplier*> prohibitedSuppliers;
      if (!prohibitedFolded) {
        prohibitedSegmentSources = QueryPrep::segmentSources(
            targetPool, QueryPrep::preparedSpan(prohibitedSources));
        prohibitedSuppliers = targetPool.make_span<Query::ScorerSupplier*>(
            prohibitedSources.size());
      }
      size_t segmentCount = reader.segments().size();
      for (size_t i = 0; i < prohibitedSuppliers.size(); i++) {
        QueryPrep::ProhibitedCacheRoute route = prohibitedCacheRoute(
            prohibitedCacheRoutes, i, (size_t) segment.ord, segmentCount);
        prohibitedSuppliers[i] = QueryPrep::prohibitedSupplier(
            targetPool, prohibitedSources[i], reader, segment,
            prohibitedCacheEnabled, route, executionMode);
      }
      auto mandatorySuppliers = collectMandatorySuppliers(
          targetPool, segment, mandatorySources.size(),
          [&](size_t i) -> Query::SegmentSource& {
            return mandatorySources[i].segmentSource();
          }, executionMode, mandatoryCache, reader, allowsPruning);
      return makeSupplier(
        targetPool, segment, mandatorySuppliers,
        mandatoryScores,
        QueryPrep::segmentSources(targetPool, QueryPrep::preparedSpan(optionalSources)),
        prohibitedSegmentSources, prohibitedSuppliers,
        filterSuppliers, minShouldMatch, needsScores, allowsPruning,
        uniformConstantCandidate, executionMode, scorePolicy);
    }

    Query::Scorer* createScorerImpl(MemPool& targetPool, IndexReader::Segment& segment) override {
      Query::ScorerSupplier* supplier = scorerSupplier(targetPool, segment);
      Query::Demand demand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(
          targetPool, supplier->makePlanContext(demand))->build(targetPool);
    }

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      for (const auto& source : mandatorySources) source.releaseSegmentState(segment);
      for (const auto& source : optionalSources) source.releaseSegmentState(segment);
      for (const auto& source : prohibitedSources) source.releaseSegmentState(segment);
      for (auto* weight : filterWeights) weight->releaseSegmentState(segment);
      for (const auto& entry : mandatoryCache) {
        if (entry.rawWeight != entry.weight) entry.rawWeight->releaseSegmentState(segment);
      }
    }

    bool outputIsSubsetOfDomain() const noexcept override {
      // Filter domains are materialized inside the outer prepare domains and
      // installed as a required supplier, so every emitted doc is a member
      // of the domain this weight was prepared against.
      return hasFilters;
    }

    PreparedDomainDependence domainDependence() const noexcept override {
      if (hasFilters) return PreparedDomainDependence::PREPARE_DOMAIN;
      auto strongest = PreparedDomainDependence::QUERY_CANONICAL;
      auto include = [&](const std::vector<QueryPrep::PreparedSource>& sources) {
        for (const auto& source : sources) {
          if ((uint8_t) source.domainDependence > (uint8_t) strongest) {
            strongest = source.domainDependence;
          }
        }
      };
      include(mandatorySources);
      include(optionalSources);
      include(prohibitedSources);
      return strongest;
    }
  };


  void routeProhibited(Context& context, std::span<Query*> prohibitedClauses,
                       bool independentFilters, bool preparationFilters) {
    bool foldProhibited = foldsProhibitedDomain();
    size_t segmentCount = context.topReader.segments().size();
    prohibitedUses = context.pool.make_span<FilterCache::Use*>(
        prohibitedWeights.size());
    std::fill(prohibitedUses.begin(), prohibitedUses.end(), nullptr);
    if (!foldProhibited) {
      prohibitedCacheRoutes = context.pool.make_span<uint8_t>(
          prohibitedWeights.size() * segmentCount);
      std::fill(
          prohibitedCacheRoutes.begin(), prohibitedCacheRoutes.end(), 0);
    }

    MemPool routePool;
    for (size_t clause = 0; clause < prohibitedWeights.size(); clause++) {
      if (foldProhibited) {
        // Folding shares request-owned values even without a shared cache.
        prohibitedUses[clause] = context.getFilterUse(*prohibitedClauses[clause]);
        continue;
      }
      Query::Weight* prohibitedWeight = prohibitedWeights[clause];
      if (prohibitedWeight->matchesAllDocs()) continue;
      Query::VerificationWork verificationWork =
          luxir::membershipVerificationWork(*prohibitedClauses[clause]);
      bool verificationBearing =
          verificationWork == Query::VerificationWork::PRESENT
          || verificationWork == Query::VerificationWork::PARTIAL;
      bool anyRouted = false;
      for (auto& segment : context.topReader.segments()) {
        // Suppliers can materialize and publish filters; routing consumes the child's bound streams.
        if ((independentFilters || !preparationFilters) && prohibitedWeight->provenEmpty(segment)) continue;
        if (!preparationFilters && (provenEmpty(segment) || !context.consumesSegment(segment))) continue;
        auto savepoint = routePool.getSavePoint();
        Query::ScorerSupplier* supplier = nullptr;
        bool supplierBuilt = false;
        auto shortcut = prohibitedWeight->countShortcut(segment, nullptr);
        if (shortcut.maxMatches == segment.maxDoc()) {
          auto constant = QueryPrep::resolveCount(shortcut, [&](Query::Weight& resolver) {
            auto* resolved = resolver.scorerSupplier(routePool, segment);
            if (&resolver == prohibitedWeight) {
              supplier = resolved;
              supplierBuilt = true;
            }
            return resolved;
          });
          if (constant && *constant == segment.maxDoc()) {
            routePool.rewind(savepoint);
            continue;
          }
        }
        if (!supplierBuilt) supplier = prohibitedWeight->scorerSupplier(routePool, segment);
        QueryPrep::ProhibitedCacheRoute route =
            QueryPrep::ProhibitedCacheRoute::NONE;
        if (supplier != nullptr) {
          if (verificationBearing
              && !disableProhibitedVerificationCacheForTests) {
            route = QueryPrep::ProhibitedCacheRoute::VERIFICATION;
          } else if (!verificationBearing
                     && QueryPrep::prohibitedDensityRoutesToCache(
                         supplier->cost(), segment.maxDoc())) {
            route = QueryPrep::ProhibitedCacheRoute::DENSITY;
          }
        }
        prohibitedCacheRoutes[
            clause * segmentCount + (size_t) segment.ord] =
                (uint8_t) route;
        anyRouted |= route != QueryPrep::ProhibitedCacheRoute::NONE;
        routePool.rewind(savepoint);
      }
      if (anyRouted) {
        prohibitedUses[clause] = context.getFilterUse(
            *prohibitedClauses[clause]);
      }
    }
  }

public:
  static void finishExclusionRouting(ExclusionRouting& routing) {
    auto& pending = static_cast<PendingExclusions&>(routing);
    pending.weight->routeProhibited(pending.weight->context, pending.clauses, false, false);
  }

  Weight(Context& context, const Query& owner,
         CompiledBoolean& query, int32_t flags,
         float multiplier, ScorePolicy scorePolicy)
    : Query::Weight(context, owner, flags), scorePolicy(scorePolicy) {
    needsScores = (flags & Query::NEED_SCORES) != 0;
    if (query.optional.empty() && query.prohibited.empty()
        && (needsScores ? query.mandatory.size() == 1 && !query.filter.empty()
                        : query.mandatory.size() + query.filter.size() >= 2)) {
      windowOwner = &owner;
    }
    assert(scorePolicy.kind == ScorePolicy::SUM
           || (needsScores && query.mandatory.empty() && query.filter.empty()
               && query.prohibited.empty() && query.minShouldMatch == 1
               && query.optional.size() >= 2));
    allowsPruning = (flags & Query::ALLOW_PRUNING) != 0;
    // Only mandatory and optional clauses can contribute to score.
    auto mandatoryClauses = query.mandatory;
    auto optionalClauses = query.optional;
    auto prohibitedClauses = query.prohibited;
    auto filterClauses = query.filter;
    minShouldMatch = query.minShouldMatch;
    createMandatoryWeights(context, owner, mandatoryClauses, flags, multiplier);
    // With a mandatory clause and minShouldMatch unset, optional clauses are
    // a pure score add (MandOpt) - they never affect membership.  Without
    // scores they contribute nothing, so skip building their weights entirely
    // (Lucene's BooleanWeight scorer simplification).  This also exposes
    // "+a b" count-only requests to the single-clause count shortcut.
    // minShouldMatch >= 1 makes the optional group a membership constraint
    // even under a mandatory clause, so it must be kept.
    optionalWeights = createWeights(context.pool, query.optionalForWeight(flags), [&](Query& child, size_t slot) {
      return context.buildChildWeight(owner, child, flags, multiplier, {ReadEdge::Role::OPTIONAL, slot});
    });
    uniformConstantCandidate = !optionalWeights.empty()
        && std::all_of(
            optionalWeights.begin(), optionalWeights.end(),
            [](Query::Weight* weight) {
              return weight->isConstantScoring();
            });
    // Preparation can consume these domains throughout the view, independently of the outer root.
    bool preparationFilters = (!prohibitedClauses.empty() || !filterClauses.empty())
        && owner.mayRequirePreparation();
    bool independentFilters = preparationFilters && context.hasCatalogRestriction();
    auto buildFilter = [&](Query& child, int32_t childFlags, ReadEdge edge) {
      return preparationFilters ? context.buildPreparationFilter(child, childFlags, edge)
                                : context.buildChildWeight(owner, child, childFlags, 1.0f, edge);
    };
    prohibitedWeights = createWeights(context.pool, prohibitedClauses, [&](Query& child, size_t slot) {
      return buildFilter(child, exclusionWeightFlags(flags), {ReadEdge::Role::PROHIBITED, slot});
    });
    auto* filterCache = context.topReader.filterCache();
    prohibitedCacheEnabled = !QueryPrep::disableProhibitedCacheForTests
        && filterCache != nullptr && filterCache->enabled();
    if (!prohibitedWeights.empty() && (prohibitedCacheEnabled || foldsProhibitedDomain())) {
      if (!preparationFilters && context.waitsForTermReads(owner)) {
        context.routeAfterTermReads(*context.pool.make<PendingExclusions>(
            PendingExclusions{{}, this, prohibitedClauses}));
      } else {
        routeProhibited(context, prohibitedClauses, independentFilters, preparationFilters);
      }
    }
    filterWeights = createWeights(context.pool, filterClauses, [&](Query& child, size_t slot) {
      return buildFilter(child, filterWeightFlags(flags), {ReadEdge::Role::FILTER, slot});
    });
    if (!filterClauses.empty()) {
      filterUses = context.pool.make_span<FilterCache::Use*>(filterClauses.size());
      for (size_t i = 0; i < filterClauses.size(); i++) {
        filterUses[i] = context.getFilterUse(*filterClauses[i]);
        if (filterUses[i] && filterWeights[i]->observesFilterCache()) filterUses[i]->observe();
      }
    }
    if (QueryPrep::anyNeedsPrepare(mandatoryWeights) ||
        QueryPrep::anyNeedsPrepare(optionalWeights) ||
        QueryPrep::anyNeedsPrepare(prohibitedWeights) ||
        QueryPrep::anyNeedsPrepare(filterWeights)) {
      traits |= NEEDS_PREPARE;
    }
    // A consumer in either prepare stage makes this boolean one.
    if (QueryPrep::anyConsumesDomain(mandatoryWeights) ||
        QueryPrep::anyConsumesDomain(optionalWeights) ||
        QueryPrep::anyConsumesDomain(prohibitedWeights) ||
        QueryPrep::anyConsumesDomain(filterWeights)) {
      traits |= CONSUMES_DOMAIN;
    }
    // Boolean scoring is constant only when every match gets the same sum.
    // Optional clauses make the sum data-dependent; mandatory clauses are
    // safe only if each mandatory child is constant.
    bool constant = optionalWeights.empty()
      || (mandatoryWeights.empty() && filterWeights.empty()
          && optionalWeights.size() == 1
          && optionalWeights[0]->isConstantScoring());
    for (auto* w : mandatoryWeights) {
      if (!w->isConstantScoring()) constant = false;
    }
    if (constant) {
      traits |= IS_CONSTANT_SCORING;
    }
    if (query.mandatory.empty() && query.optional.empty()
        && query.prohibited.empty() && query.filter.size() == 1
        && query.filter[0]->getKind() == QueryKind::TERM) {
      traits |= PREFER_PULL_FOR_SPARSE_ARRAY_DOMAIN;
    }
    // A match needs one optional clause. An unset minShouldMatch (0) means that
    // only when no filter makes the optional clauses pure score adds.
    bool pureDisjunction = minShouldMatch == 1
        || (minShouldMatch == 0 && filterClauses.empty());
    bool directUnion = mandatoryClauses.empty()
        && prohibitedClauses.empty() && optionalClauses.size() >= 2
        && filterClauses.size() <= 1 && pureDisjunction
        && std::all_of(
            optionalClauses.begin(), optionalClauses.end(),
            [](Query* clause) {
              // A repeated multi_match term arrives boosted (duplicate merge).
              float boost = 1.0f;
              return clause->getKind() == QueryKind::TERM
                  || luxir::peelBoost(clause, boost)->getKind()
                      == QueryKind::COMBINED_FIELDS;
            });
    bool unfilteredConstantComplement = constant
        && filterWeights.empty() && optionalWeights.empty()
        && mandatoryWeights.size() == 1
        && mandatoryWeights[0]->matchesAllDocs()
        && !prohibitedWeights.empty();
    if (scorePolicy.kind == ScorePolicy::SUM
        && (directUnion || unfilteredConstantComplement)) {
      traits |= CAN_COMPOSE_EXACT_COUNT_TOPK;
    }
    bool sparseFilteredTopKConjunction = !filterWeights.empty()
        && !mandatoryClauses.empty() && optionalClauses.empty()
        && prohibitedClauses.empty() && minShouldMatch == 0
        && std::all_of(
            mandatoryClauses.begin(), mandatoryClauses.end(),
            sparseFilteredTopKMandatory);
    bool directTermUnion = directUnion
        && std::all_of(
            optionalClauses.begin(), optionalClauses.end(),
            [](Query* clause) {
              return clause->getKind() == QueryKind::TERM;
            });
    sparseFilteredTopKEligible = scorePolicy.kind == ScorePolicy::SUM
        && (sparseFilteredTopKConjunction
            || (directTermUnion && !filterWeights.empty()));
    if (directTermUnion && !filterWeights.empty()) {
      sparseFilteredTopKFamilyKind = SparseFilteredTopKFamily::UNION;
    }
  }

  void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
    for (const auto& entry : mandatoryCache) {
      if (entry.rawWeight != entry.weight) entry.rawWeight->releaseSegmentState(segment);
    }
    for (auto weights : {mandatoryWeights, optionalWeights, prohibitedWeights, filterWeights}) {
      for (auto* weight : weights) {
        if (weight) weight->releaseSegmentState(segment);
      }
    }
  }

  bool hasReleasableSegmentState() const noexcept override {
    for (const auto& entry : mandatoryCache) {
      if (entry.rawWeight != entry.weight && entry.rawWeight->hasReleasableSegmentState()) return true;
    }
    for (auto weights : {mandatoryWeights, optionalWeights, prohibitedWeights, filterWeights}) {
      for (auto* weight : weights) {
        if (weight && weight->hasReleasableSegmentState()) return true;
      }
    }
    return false;
  }

  // Filters only leave less to read for the one clause that scores.
  bool floorSavesLittle() const noexcept override {
    if (!optionalWeights.empty() || std::ranges::count(mandatoryScores, 1) != 1) return false;
    return mandatoryWeights[(size_t)(std::ranges::find(mandatoryScores, 1) - mandatoryScores.begin())]->floorSavesLittle();
  }

  bool mayRankScoresExactly(IndexReader::Segment& segment) override {
    if (isConstantScoring()) return true;
    if (scorePolicy.kind != ScorePolicy::SUM) return false;
    if (mandatoryWeights.empty() && filterWeights.empty()) {
      int nonempty = 0;
      for (auto* child : optionalWeights) {
        if (child->countShortcut(segment, nullptr).minimum() > 0 && ++nonempty >= 2) return false;
      }
    }
    for (size_t i = 0; i < mandatoryWeights.size(); i++) {
      if (mandatoryScores[i] && !mandatoryWeights[i]->mayRankScoresExactly(segment)) return false;
    }
    for (auto* child : optionalWeights) {
      if (child->countShortcut(segment, nullptr).minimum() > 0
          && !child->mayRankScoresExactly(segment)) return false;
    }
    return true;
  }

  // A lone required clause determines membership when optionals only score.
  // Required ceilings intersect; their floors use inclusion-exclusion.
  // Optional membership keeps its largest floor, and exclusions subtract ceilings.
  CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    auto bound = countBound(segment, domain, segment.maxDoc());
    if (bound.maxMatches == 0) return bound;
    size_t required = mandatoryWeights.size() + filterWeights.size();
    if (prohibitedWeights.empty() && required == 1 && minShouldMatch < 1) {
      auto* child = mandatoryWeights.empty() ? filterWeights.front() : mandatoryWeights.front();
      return child ? child->countShortcut(segment, domain) : bound;
    }
    bool canonical = isCanonicalCountDomain(segment, domain);
    int64_t floor = required ? segment.maxDoc() : 0;
    for (auto weights : {mandatoryWeights, filterWeights}) {
      for (auto* child : weights) {
        auto shortcut = child ? child->countShortcut(segment, domain) : bound;
        bound.maxMatches = std::min(bound.maxMatches, shortcut.maxMatches);
        floor = std::max<int64_t>(0, floor + shortcut.minimum() - segment.maxDoc());
      }
    }
    if (!optionalWeights.empty() && (required == 0 || minShouldMatch > 0)) {
      int64_t sum = 0;
      size_t live = 0;
      CountShortcut survivor{0, CountHow::METADATA};
      int64_t optionalFloor = 0;
      for (auto* child : optionalWeights) {
        auto shortcut = child ? child->countShortcut(segment, domain) : bound;
        if (shortcut.maxMatches > 0) {
          ++live;
          survivor = shortcut;
        }
        sum = std::min<int64_t>(segment.maxDoc(), sum + shortcut.maxMatches);
        optionalFloor = std::max(optionalFloor, shortcut.minimum());
      }
      if (minShouldMatch > (int64_t)live) return {0, CountHow::METADATA};
      if (required == 0 && prohibitedWeights.empty() && minShouldMatch <= 1 && live <= 1) {
        return survivor;
      }
      bound.maxMatches = std::min(bound.maxMatches, sum);
      if (minShouldMatch <= 1) {
        floor = required ? std::max<int64_t>(0, floor + optionalFloor - segment.maxDoc()) : optionalFloor;
      } else {
        floor = 0;
      }
    }
    if (canonical) {
      for (auto* child : prohibitedWeights) {
        auto shortcut = child ? child->countShortcut(segment, domain) : bound;
        floor = std::max<int64_t>(0, floor - shortcut.maxMatches);
      }
      bound.minMatches = std::min(floor, bound.maxMatches);
    }
    if (bound.maxMatches == 0) bound.how = CountHow::METADATA;
    return bound;
  }

  std::unique_ptr<Query::Weight::PreparedWeight> prepareImpl(Query::Weight::PrepareContext& ctx) override {
    auto filterSources = QueryPrep::prepareFilterSources(
        filterWeights, filterUses, ctx);
    auto prohibitedSources = QueryPrep::prepareFilterSources(
        prohibitedWeights, prohibitedUses, ctx);
    std::vector<DomainHandle> filterDomains(
        ctx.reader.segments().size());
    std::vector<DocSet*> childDomainPtrs(ctx.reader.segments().size());

    // A domain-consuming child (kNN) selects its top-k inside the child
    // domain, so an exclusion applied only to its output would act as a
    // post-filter and return fewer than k hits. When a mandatory/optional
    // child consumes the domain, fold the prohibited clauses into it: the
    // domain becomes outer AND filters AND NOT prohibited, and it replaces
    // the prohibited scorers as the required domain supplier, so each
    // exclusion is evaluated once.
    bool foldProhibited = foldsProhibitedDomain();
    if (!filterSources.empty() || foldProhibited) {
      auto materializeSegment = [&](size_t segnum) {
        auto* outerDomain = ctx.domainPerSeg.empty() ? nullptr : ctx.domainPerSeg[segnum];
        auto& segment = ctx.reader.segments()[segnum];
        DomainHandle domain = filterSources.empty()
            ? DomainHandle::borrowed(outerDomain).scoped(segment)
            : QueryPrep::materializeEffectiveIntersection(
                QueryPrep::preparedSpan(filterSources), ctx.reader,
                segment, outerDomain, ctx.executionMode);
        if (foldProhibited) {
          domain = QueryPrep::materializeEffectiveExclusion(
              QueryPrep::preparedSpan(prohibitedSources), ctx.reader,
              segment, std::move(domain));
        }
        filterDomains[segnum] = std::move(domain).pinnedWith(context.filterUses);
        childDomainPtrs[segnum] = ctx.executionMode == Query::SupplierExecutionMode::ORDINARY
            ? canonicalLiveDomain(filterDomains[segnum]).get() : filterDomains[segnum].get();
      };
      // Segments are independent and each task writes only its own slot, so
      // any order gives the serial loop's results; the filter cache's
      // per-segment request slots serialize same-segment work. A segment's
      // work is bounded by its outer domain, else by its docs.
      FanoutScope runner = ctx.fanout ? ctx.fanout->child() : FanoutScope(nullptr, FanoutPolicy::EVERY);
      task_group_fanout(ctx.fanout ? &runner : nullptr, ctx.reader.segments().size(), FanoutKind::EXHAUSTIVE,
          [&](size_t segnum) {
            auto& segment = ctx.reader.segments()[segnum];
            DocSet* outer = ctx.domainPerSeg.empty() ? nullptr : ctx.domainPerSeg[segnum];
            int32_t card = outer ? outer->cachedCard() : segment.maxDoc();
            return FanoutSize{(uint64_t)std::max(1, card >= 0 ? card : segment.numLive()), 0};
          },
          [&](size_t segnum) { return [&materializeSegment, segnum]() { materializeSegment(segnum); }; });
      runner.join();
    } else {
      for (size_t segnum = 0; segnum < ctx.reader.segments().size(); segnum++) {
        childDomainPtrs[segnum] = ctx.domainPerSeg.empty() ? nullptr : ctx.domainPerSeg[segnum];
      }
    }

    Query::Weight::PrepareContext childCtx{
      ctx.reader,
      std::span<DocSet* const>(childDomainPtrs.data(), childDomainPtrs.size()),
      ctx.fanout, ctx.warnings, ctx.executionMode};
    childCtx.keepSelections = ctx.keepSelections;
    auto mandatorySources = QueryPrep::prepareSources(mandatoryWeights, childCtx);
    auto optionalSources = QueryPrep::prepareSources(optionalWeights, childCtx);
    // The folded domain supplier is required, which would demote an
    // optional-only group to pure scoring; keep at least one optional
    // clause required, as it was beside a prohibited clause alone.
    int preparedMinShouldMatch = minShouldMatch;
    if (foldProhibited && filterSources.empty() && mandatoryWeights.empty()
        && !optionalWeights.empty()) {
      preparedMinShouldMatch = std::max(1, minShouldMatch);
    }

    return std::make_unique<BooleanPreparedWeight>(
      filterWeights, ctx.reader, std::move(mandatorySources), mandatoryScores, mandatoryCache,
      std::move(optionalSources),
      std::move(prohibitedSources), std::move(filterDomains),
      prohibitedCacheRoutes, !filterSources.empty() || foldProhibited,
      foldProhibited, prohibitedCacheEnabled, preparedMinShouldMatch,
      needsScores, allowsPruning,
      uniformConstantCandidate, scorePolicy, ctx.executionMode);
  }

  Query::ScorerSupplier* scorerSupplierImpl(
      luxir::MemPool& targetPool,
      luxir::IndexReader::Segment& segment,
      Query::SupplierExecutionMode executionMode) override {
    DocSet* windowed = windowOwner ? context.windowedDocs(*windowOwner, (size_t)segment.ord) : nullptr;
    if (windowed && !needsScores) return targetPool.make<QueryPrep::DocSetSupplier>(windowed, segment);
    auto optionalSources = QueryPrep::liveSources(targetPool, optionalWeights);
    auto prohibitedSources = QueryPrep::liveSources(targetPool, prohibitedWeights);
    auto prohibitedSuppliers = targetPool.make_span<Query::ScorerSupplier*>(
        prohibitedWeights.size());
    size_t segmentCount = context.topReader.segments().size();
    for (size_t i = 0; i < prohibitedWeights.size(); i++) {
      QueryPrep::PreparedSource source;
      source.weight = prohibitedWeights[i];
      source.cacheUse = prohibitedUses.empty() ? nullptr : prohibitedUses[i];
      QueryPrep::ProhibitedCacheRoute route = prohibitedCacheRoute(
          prohibitedCacheRoutes, i, (size_t) segment.ord, segmentCount);
      prohibitedSuppliers[i] = QueryPrep::prohibitedSupplier(
          targetPool, source, context.topReader, segment,
          prohibitedCacheEnabled, route, executionMode);
    }
    std::span<Query::ScorerSupplier*> filterSuppliers;
    if (windowed) {
      // The term filters' streams are unbound here; the window holds their intersection with the lead.
      filterSuppliers = targetPool.make_span<Query::ScorerSupplier*>(1);
      filterSuppliers[0] = targetPool.make<QueryPrep::DocSetSupplier>(windowed, segment);
    } else if (!filterWeights.empty()) {
      filterSuppliers = targetPool.make_span<Query::ScorerSupplier*>(
          filterWeights.size());
      for (size_t i = 0; i < filterWeights.size(); i++) {
        bool exactFilteredDisjunction = !allowsPruning
            && !disableFilteredDisjunctionBatchForTests
            && mandatoryWeights.empty() && optionalWeights.size() >= 2
            && prohibitedWeights.empty() && minShouldMatch == 1;
        bool exhaustiveFilterClause = !allowsPruning
            && (needsScores
                  ? !disableExactFilterCachePolicyForTests
                  : !disableFilterClauseCountForTests);
        QueryPrep::FilterSupplierMode mode =
            exactFilteredDisjunction
                ? QueryPrep::FilterSupplierMode::SPARSE_BATCH
                : exhaustiveFilterClause
                      ? QueryPrep::FilterSupplierMode::EXHAUSTIVE_CLAUSE
                      : QueryPrep::FilterSupplierMode::DENSITY_ROUTED;
        filterSuppliers[i] = QueryPrep::filterSupplier(
            targetPool, *filterWeights[i], filterUses[i],
            context.topReader, segment, mode,
            exactFilteredDisjunction
                ? needsScores
                      ? filteredDisjunctionBatchDensityInverseForTests
                      : QueryPrep::kSparseBatchCountOwnDensityInverse
                : 0,
            executionMode,
            filterUses[i] && filterWeights[i]->observesFilterCache()
                ? filterUses[i]->work((size_t)segment.ord) : FilterCache::Work::assumed());
      }
    }
    auto mandatorySuppliers = collectMandatorySuppliers(
        targetPool, segment, mandatoryWeights.size(),
        [&](size_t i) -> Query::SegmentSource& { return *mandatoryWeights[i]; },
        executionMode, mandatoryCache, context.topReader, allowsPruning);
    return makeSupplier(targetPool, segment, mandatorySuppliers, mandatoryScores,
                        optionalSources,
                        prohibitedSources, prohibitedSuppliers,
                        filterSuppliers, minShouldMatch,
                        needsScores, allowsPruning,
                        uniformConstantCandidate, executionMode, scorePolicy);
  }

  bool canShareSegment(IndexReader::Segment& segment) const noexcept override {
    auto safe = [&](std::span<Query::Weight* const> weights) {
      return std::ranges::all_of(weights, [&](auto* weight) {
        return !weight || weight->provenEmpty(segment) || weight->canShareSegment(segment);
      });
    };
    auto cached = [](std::span<FilterCache::Use* const> uses) {
      return std::ranges::any_of(uses, [](auto* use) { return use != nullptr; });
    };
    return mandatoryCache.empty() && !cached(filterUses) && !cached(prohibitedUses)
        && safe(mandatoryWeights) && safe(optionalWeights) && safe(prohibitedWeights) && safe(filterWeights);
  }

  bool shareSegment(IndexReader::Segment& segment) noexcept override {
    auto share = [&](std::span<Query::Weight* const> weights) {
      return std::ranges::all_of(weights, [&](auto* weight) {
        return !weight || weight->provenEmpty(segment) || weight->shareSegment(segment);
      });
    };
    return share(mandatoryWeights) && share(optionalWeights) && share(prohibitedWeights) && share(filterWeights);
  }

  void unshareSegment(IndexReader::Segment& segment) noexcept override {
    for (auto weights : {mandatoryWeights, optionalWeights, prohibitedWeights, filterWeights}) {
      for (auto* weight : weights) if (weight) weight->unshareSegment(segment);
    }
  }

  int64_t sparseFilteredTopKCostImpl(
      MemPool& targetPool, IndexReader::Segment& segment) override {
    if (!sparseFilteredTopKEligible) {
      return -1;
    }
    int64_t cost = segment.maxDoc();
    for (size_t i = 0; i < filterWeights.size(); i++) {
      auto candidate = filterUses[i] != nullptr
          ? filterUses[i]->look((size_t) segment.ord) : std::nullopt;
      if (candidate) {
        cost = std::min<int64_t>(cost, candidate->card());
        continue;
      }
      auto* supplier = filterWeights[i]->scorerSupplier(targetPool, segment);
      if (supplier == nullptr) {
        return 0;
      }
      cost = std::min(cost, supplier->cost());
    }
    return cost;
  }

  SparseFilteredTopKFamily sparseFilteredTopKFamily()
      const noexcept override {
    return sparseFilteredTopKFamilyKind;
  }

  Query::Scorer* createScorerImpl(luxir::MemPool& targetPool, luxir::IndexReader::Segment& segment) override {
    Query::ScorerSupplier* supplier = scorerSupplier(targetPool, segment);
    Query::Demand demand = Query::Demand::fromLeadCost(
        std::numeric_limits<int64_t>::max());
    return supplier->resolve(
        targetPool, supplier->makePlanContext(demand))->build(targetPool);
  }

  // Single-clause boolean shapes delegate to the wrapped clause. Filtered
  // count-only conjunctions exhaust the same per-window bulk intersection
  // used by collection, with filter clauses kept as lazy zero-score members.
}; // BooleanQuery::Weight

} // namespace luxir
