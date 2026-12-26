// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/ListPhraseMatcher.h"

#include <unordered_set>

#include "luxir/query/ValueIntervals.h"
#include "luxir/util/proto.h"

namespace luxir {

bool PhraseQuery::singletonPlan(const IndexReader::FieldSegments& source) const {
  if (!wholeWord() || forceMarkedPositionsForTests) return false;
  for (size_t i = 0; i < source.size(); ++i) {
    auto* field = source.at(i);
    if (field && field->valueEnds() && field->endValueRanks()) return false;
  }
  return true;
}

bool PhraseQuery::needsEnds(const DecodedFieldRecord& field) const {
  // With one value, its start is 0 and all indexed word positions are in it.
  if (terms.empty()) return anchors.whole();
  return anchors.hasEnd() || field.endValueRanks();
}

namespace {

int32_t markedWidth(const PhraseQuery& query) {
  return query.getAnchors().whole() && query.getSlop() == 0 ? query.getAnchors().end - query.getAnchors().start : -1;
}

void observeEndsRead() {
  if (auto* stats = MarkedPhraseStats::probe) ++stats->endsRead;
}

void observeZoneSkipped() {
  if (auto* stats = MarkedPhraseStats::probe) ++stats->zonesSkipped;
}

using PhraseValueIntervals = ValueIntervals<observeEndsRead, observeZoneSkipped>;

// A mark-only query is a presence walk. A pair must also find a zero-width
// value, which can occur at any rank of an array.
class MarkOnlyScorer final : public Query::ConstantScorer {
  PhraseValueIntervals& values;
  DocsReader docs;
  screaming::BitSet::Iterator sparse;
  int32_t maxDoc;
  int32_t doc = -1;

  void exhaust() override { doc = PostingsReader::END; }

public:
  MarkOnlyScorer(IndexReader::Segment& segment, const DecodedFieldRecord& field, PhraseValueIntervals& values)
      : ConstantScorer(0), values(values), docs(segment.postingsReader(), field),
        sparse(docs.bitmapIterator()), maxDoc(segment.maxDoc()) {}

  int32_t docId() override { return doc; }
  int32_t next() override { return doc == PostingsReader::END ? doc : advance(doc + 1); }
  int32_t advance(int32_t target) override {
    if (doc == PostingsReader::END) return doc;
    while (target < maxDoc) {
      target = values.nextCandidate(target);
      if (target >= maxDoc) break;
      int32_t candidate = target;
      if (!docs.allRows()) candidate = sparse.advance(target);
      if (candidate >= maxDoc) break;
      if (values.visit(candidate, [](int32_t, int32_t, bool) { return PhraseValueIntervals::Match{true}; })) return doc = candidate;
      target = candidate + 1;
    }
    return doc = PostingsReader::END;
  }
};

struct MarkedPositions {
  PhraseValueIntervals intervals;
  PhrasePositionLists lists;
  ListPhraseMatcher matcher;
  struct WordPositions {
    DocsPosEnum* docs;
    PosEnum* stream;
    std::vector<int32_t>* list;
    int32_t next = -1;
  };
  std::vector<WordPositions> postings;
  bool wholeWord;
  bool hasAlternatives;

  MarkedPositions(IndexReader::Segment& segment, const DecodedFieldRecord& field, const PhraseQuery& query, int64_t candidates)
      : intervals(segment, field, query.needsEnds(field), markedWidth(query), candidates),
        matcher(lists, query.hasMultiTermSlots() ? query.getSlotTerms()
                                                : std::span<const std::span<const std::string_view>>(
                                                    PhraseQuery::singleTermSlots(query.getTerms())),
                query.getPositions(), query.getSlop(), query.getAnchors()),
        wholeWord(query.wholeWord()), hasAlternatives(query.hasMultiTermSlots()) {}

  void startPositions(int32_t doc) {
    for (auto& word : postings) {
      if (word.docs->docId() == doc) {
        word.stream->startPositions();
        word.next = -1;
      } else {
        word.next = PostingsReader::END;
      }
    }
  }

  int32_t readPositions(int32_t lower, int32_t upper) {
    int32_t nextPosition = 0;
    for (auto& word : postings) {
      auto& list = *word.list;
      list.clear();
      if (word.next < lower) word.next = word.stream->advancePosition(lower);
      while (word.next < upper) {
        list.push_back(word.next);
        word.next = word.stream->nextPosition();
      }
      nextPosition = std::max(nextPosition, word.next);
      if (auto* stats = MarkedPhraseStats::probe) stats->positionsRead += list.size();
    }
    // For a slot with alternatives the bound is the first position in
    // its union, rather than the maximum of the individual word cursors.
    return hasAlternatives ? 0 : nextPosition;
  }
};

} // namespace

template<bool Sloppy>
class PhraseQuery::MarkedMatcher {
  MarkedPositions* state = nullptr;
  int64_t frequency = 0;
  float weighted = 0;

public:
  static constexpr bool IS_SLOPPY = Sloppy;

  explicit MarkedMatcher(int32_t) {}
  template<class S> void init(S&) {}
  void bind(MarkedPositions& positions) { state = &positions; }
  int32_t nextCandidate(int32_t doc) { return state->intervals.nextCandidate(doc); }
  void countNorm() {
    if (auto* stats = MarkedPhraseStats::probe) ++stats->normsRead;
  }

  template<class S>
  bool matches(S& scorer) {
    frequency = 0;
    weighted = 0;
    if (scorer.docid == PostingsReader::END) return false;
    bool loaded = false;
    bool score = scorer.simScorer != nullptr;
    bool hit = state->intervals.visit(scorer.docid, [&](int32_t start, int32_t end, bool singleton) -> PhraseValueIntervals::Match {
      // The width test already accepted E = 1. A word posting in this
      // singleton can only be at 0, regardless of stacks elsewhere.
      if (state->wholeWord && singleton && !PhraseQuery::forceMarkedPositionsForTests) {
        frequency = 1;
        return {true};
      }
      if (!loaded) {
        state->startPositions(scorer.docid);
        loaded = true;
      }
      auto nextPosition = state->readPositions(start, end);
      if (!score) return {state->matcher.matches(start, end), nextPosition};
      state->matcher.forEachMatch([&](std::span<const int32_t>, int32_t length) {
        ++frequency;
        if constexpr (Sloppy) weighted += 1.0f / (float)(1LL + length);
      }, start, end);
      return {false, nextPosition};
    });
    return hit || frequency != 0;
  }

  template<class S> float scoreFreq(S&) { return Sloppy ? weighted : (float)frequency; }
  template<class S> int32_t numMatches(S&) { return frequency; }
  template<class S> int32_t countPositionMatchesForTests(S&) { return frequency; }

  template<class S>
  float getMaxScore(S& scorer, int32_t upTo) {
    if constexpr (Sloppy) return scorer.simScorer->internalWeight();
    return ExactMatcher(0).getMaxScore(scorer, upTo);
  }
};

Query::Scorer* PhraseQuery::Weight::buildMarkedScorer(
    MemPool& targetPool, IndexReader::Segment& segment, const EstimateMemo& estimate) {
  auto& info = *record(segment);
  if (query.terms.empty()) {
    auto* ranges = arenaCreate<PhraseValueIntervals>(*arena, segment, info, query.needsEnds(info), markedWidth(query), info.docsWithField);
    return targetPool.make<MarkOnlyScorer>(segment, info, *ranges);
  }
  bool normFree = CachedFieldInfo::normFree(info);
  auto* norms = needsScores() && !normFree
      ? targetPool.make<NormsReader>(segment.postingsReader(), info) : nullptr;
  auto* similarity = normFree ? normFreeScorer : simScorer;
  auto* state = arenaCreate<MarkedPositions>(*arena, segment, info, query, estimate.approximationCost);

  auto build = [&]<class Docs, bool Sloppy>(auto open) -> Query::Scorer* {
    auto conjuncts = targetPool.make_span<Docs*>(estimate.conjunctionOrder.size());
    std::span<ImpactsIndex> impacts;
    if constexpr (!Sloppy && !std::is_same_v<Docs, UnionDocsPosEnum>) {
      if (similarity) impacts = targetPool.make_span<ImpactsIndex>(conjuncts.size());
    }
    bool allImpacts = true;
    for (size_t i = 0; i < conjuncts.size(); ++i) {
      auto* docs = open(estimate.conjunctionOrder[i]);
      if (!docs) return nullptr;
      conjuncts[i] = docs;
      if constexpr (!Sloppy && !std::is_same_v<Docs, UnionDocsPosEnum>) {
        if (!impacts.empty()) {
          impacts[i].build(targetPool, *docs, *similarity, 1.0f, true);
          allImpacts &= !impacts[i].empty();
        }
      }
    }
    using Policy = MarkedMatcher<Sloppy>;
    using Scorer = PhraseScorer<Policy, Docs, PosEnum>;
    auto* scorer = targetPool.make<Scorer>(targetPool, std::span<Docs*>{}, std::span<PosEnum*>{},
        query.positions, std::span<const int32_t>{}, conjuncts, std::span<PosEnum*>{}, norms, similarity,
        allImpacts ? impacts : std::span<ImpactsIndex>{}, std::span<const int32_t>{},
        std::span<const int32_t>{}, std::span<RepeatGroupOver<Docs, PosEnum>>{},
        estimate.approximationCost, estimate.matchCost, query.slop, (inputFlags & EXCLUSION_WINDOW_FILL) != 0);
    scorer->bindMatcher(*state);
    return scorer;
  };
  auto addPositions = [&](std::string_view term, DocsPosEnum& docs) {
    state->postings.push_back({&docs, targetPool.make<PosEnum>(docs), state->lists.find(term)});
  };
  if (!slotTermInfos.empty()) {
    // Unions align all their posting cursors to the candidate. Keep one of
    // those cursors per real term for the clipped position lists.
    std::unordered_set<std::string_view> added;
    auto open = [&](int32_t slot) {
      return openUnionSlot(targetPool, segment, slot, [&](std::string_view term, DocsPosEnum& docs) {
        if (added.insert(term).second) addPositions(term, docs);
      });
    };
    if (query.slop > 0) return build.template operator()<UnionDocsPosEnum, true>(open);
    return build.template operator()<UnionDocsPosEnum, false>(open);
  }
  if (omitPositions) {
    if (!needsScores()) return build.template operator()<DocsOnlyEnum, false>([&](int32_t slot) {
      return cachedTermInfos[slot]->useDocsEnum<DocsEnumTier::DOCS>(targetPool, segment);
    });
    return build.template operator()<DocsFreqEnum, false>([&](int32_t slot) {
      return cachedTermInfos[slot]->useDocsEnum<DocsEnumTier::FREQS>(targetPool, segment);
    });
  }
  auto open = [&](int32_t slot) {
    auto* docs = cachedTermInfos[slot]->useDocsEnum<DocsEnumTier::POSITIONS>(targetPool, segment);
    if (docs) addPositions(query.terms[slot], *docs);
    return docs;
  };
  if (query.slop > 0) return build.template operator()<DocsPosEnum, true>(open);
  return build.template operator()<DocsPosEnum, false>(open);
}

} // namespace luxir
