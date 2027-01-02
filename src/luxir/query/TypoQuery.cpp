// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TypoQuery.h"

#include <algorithm>
#include <array>
#include <bit>
#include <bitset>
#include <cmath>
#include <format>
#include <limits>
#include <numeric>
#include <ranges>
#include <stdexcept>
#include <vector>

#if defined(__AVX512BW__)
#include <immintrin.h>
#endif

#include "ClosenessSource.h"
#include "ImpactsIndex.h"
#include "ValueIntervals.h"
#include "MatchCounts.h"
#include "ParseContext.h"
#include "PhraseQuery.h"
#include "PostingsUnion.h"
#include "PrefixFrequency.h"
#include "PrefixPair.h"
#include "TermInSetQuery.h"
#include "TextCeilingsKernel.h"
#include "QueryVisitor.h"
#include "ReadDeclarer.h"
#include "TermQuery.h"
#include "ToParentQuery.h"
#include "TypedLayout.h"
#include "TypedProximity.h"
#include "WindowFillBulkScorer.h"
#include "luxir/reader/LevenshteinAutomaton.h"
#include "luxir/search/OpRecord.h"
#include "luxir/search/OwnershipRelation.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

constexpr int32_t END = PostingsReader::END;
constexpr float NO_MATCH = -std::numeric_limits<float>::infinity();
float wholeText(float score, float wholeFactor) {
  return wholeFactor > 0.0f ? roundedClauseScore(score * wholeFactor) : score;
}
static_assert(TypedWords::Factors{}.omissions.size() == TypoQuery::MAX_OMISSIONS + 1);

float completionPrice(float weight, const Similarity::BM25Scorer& bm25, int32_t norm) {
  return roundedClauseScore(weight * bm25.score(1.0f, norm));
}

#include "TypoPaths.inc"
#include "TypoProximityPlan.inc"

class TypoWeight final : public Query::Weight {
public:
  // The terms that begin with a word, or a begun split.
  struct Completion {
    Query::Weight* source;
    PrefixPair::Split* split;
    std::span<const PrefixUseStats::Segment> segments;
    int32_t first, end;
    size_t slot;
    std::span<const int32_t> pairUpper = {};

    int32_t upper(int32_t ord) const {
      return pairUpper.empty() ? segments[(size_t)ord].upper() : pairUpper[(size_t)ord];
    }
  };

  // A term, phrase or completion of one field that stands for an edge.
  struct Alternative {
    CachedTermInfo* info;   // also the whole term of a completion
    PhraseQuery::Weight* phrase;  // of a split, or of the neighbors of a missing word
    int32_t field;
    Reading from;
    uint8_t typos;    // letters that differ, and spaces and marks (see MatchCounts)
    uint8_t spacing;
    float weight;    // the field's, times the spelling's discount
    float wholeBoost;  // 0 where whole-word credit does not apply
    std::array<CachedTermInfo*, 2> halves = {};  // the two rarest terms of a phrase, for its scores
    FieldBm25 bm25 = {};  // one for all corrections in a field
    Completion* completion = nullptr;
    const CountedSplit* counted = nullptr;  // of a split
    // The word is missing between its neighbors, which has no price. Whatever else a document has
    // in its place is worth as much or more, so this is asked for last, and only where nothing is.
    // Its weight is 0, and it has no halves.
    bool free = false;
    bool everyday = false;  // in so many documents that it says little about any of them

    // The documents of a split if they are known.
    DocSet* docs(int32_t segmentOrd) const { return counted ? counted->docs(segmentOrd) : nullptr; }

    auto priceOrder() const { return std::pair(field, from); }

    // Counts that are asked for, as far as the finest one.
    int64_t cost(MatchKey finest) const {
      return (finest >= MatchKey::TYPOS ? MatchCost::of(MatchKey::TYPOS, typos) : 0)
          + (finest >= MatchKey::SPACING ? MatchCost::of(MatchKey::SPACING, spacing) : 0);
    }

    float wholeFactor(bool exact = false) const { return !completion || exact ? wholeBoost : 0.0f; }
    float textPrice(float score, bool exact = false) const {
      return wholeBoost > 0.0f && (!completion || exact) ? wholeText(score, wholeBoost) : score;
    }

    int32_t wholeCount(int32_t segmentOrd) const {
      return info ? info->docFreq(segmentOrd) : 0;
    }

    // The most it may have in a segment. That stays the same, while the documents of a begun
    // split can become known at any time.
    int64_t docFreq(IndexReader::Segment& segment) const {
      if (completion) return completion->upper(segment.ord);
      if (!phrase) return info->docFreq(segment.ord);
      int64_t most = phrase->countShortcut(segment, nullptr).maxMatches;
      auto* known = docs(segment.ord);
      return known ? std::min<int64_t>(most, known->card()) : most;
    }
  };

  // As in Spellings, but with the terms of all fields, field by field.
  struct Edge {
    int32_t first;
    int32_t places;
    std::span<const Alternative> alternatives;
    uint8_t minNorm = 0;

    int32_t end() const { return first + places; }
    bool covers(int32_t place) const { return first <= place && place < end(); }
  };

  // The documents that have one of the places that lead beside an edge. They depend on what this
  // list allows, so its next step finds its own.
  class Beside final : public PrefixPair::Domain {
    const TypoWeight& weight;
    int32_t first, end;
    std::span<PairDocs> found;  // by segment and leads
    RequestMemTracker& memory;

  public:
    Beside(Query::Context& context, const TypoWeight& weight, const Spellings::Edge& edge)
        : weight(weight), first(edge.first), end(edge.end()), found(PairDocs::make(context, context.numSegments() * MOST_LEADS)),
          memory(context.planningContext().memoryTracker) {
      static_assert(MOST_LEADS == TypoQuery::MAX_OMISSIONS + 1);
    }

    int64_t most(IndexReader::Segment& segment, size_t count) const override {
      if (count > MOST_LEADS) return segment.maxDoc();
      auto leads = weight.leadsBeside(segment, first, end, count);
      return weight.readable(segment, leads, first, end) ? leads.docs : segment.maxDoc();
    }
    DocSet* docs(IndexReader::Segment& segment, size_t count) override {
      return found[(size_t)segment.ord * MOST_LEADS + count - 1].getOrMake(memory, segment.maxDoc(), [&] {
        return weight.readLeads(segment, weight.leadsBeside(segment, first, end, count), first, end);
      });
    }
  };

private:
  const TypoQuery& query;
  float multiplier;
  std::span<CachedFieldInfo*> fields;
  std::span<const Edge> edges;
  ProximityPlan* proximity = nullptr;
  size_t completions = 0;

  class Supplier;

public:
  TypoWeight(Query::Context& context, TypoQuery& query, int32_t flags, float multiplier)
      : Query::Weight(context, query, flags), query(query), multiplier(multiplier) {
    bool scored = needsScores();
    if (!scored) traits |= IS_CONSTANT_SCORING;
    MemPool& pool = context.pool;
    const auto& typedFields = query.getTyped().fields;
    fields = pool.make_span<CachedFieldInfo*>(typedFields.size());
    std::ranges::transform(typedFields, fields.begin(), [&](const TypedWords::Field& field) {
      return context.getCachedFieldInfo(field.name);
    });
    if (scored && query.getLayout() && query.getProximity()) {
      const auto& options = *query.getProximity();
      auto scoringFields = pool.make_span<ProximityPlan::Field>(fields.size());
      for (size_t f = 0; f < fields.size(); f++) {
        if (!fields[f]) continue;
        std::shared_ptr<const IndexReader::FrequentWords> frequent;
        scoringFields[f] = ProximityPlan::field(context.topReader, typedFields[f].name, fields[f]->segInfos,
                                               options, f, frequent);
        if (frequent) arenaCreate<std::shared_ptr<const IndexReader::FrequentWords>>(context.arena(), std::move(frequent));
      }
      if (std::ranges::any_of(scoringFields, [](const auto& f) { return f.factor > 0.0f; })) {
        auto& planning = context.planningContext();
        proximity = pool.make<ProximityPlan>(context.topReader, planning.wordRows(),
                                             planning.memoryTracker, scoringFields,
                                             std::span<const ProximityPlan::Edge>{}, options.weight);
      }
    }
    std::vector<ProximityPlan::Edge> proximityEdges;
    std::vector<ProximityPlan::Alternative> proximityAlternatives;
    std::vector<Edge> found;
    std::vector<Alternative> alternatives;
    MatchLengths lengths;
    if (scored && fields.size() == 1 && query.requiredPlaces() - query.getOmissions() > 1) {
      const auto* type = context.topReader.schema()->getFieldTypePtr(typedFields.front().name);
      if (type && type->type() == FieldType::TEXT) lengths.enable(Paths(query));
    }
    const auto& rules = query.getTyped().rules;
    const int64_t everyday = std::max<int64_t>(rules.everydayCount, context.topReader.maxDoc() / rules.everydayShare);
    for (const Spellings::Edge& edge : query.spellings(context).edges) {
      Beside* beside = nullptr;
      alternatives.clear();
      proximityAlternatives.clear();
      // Here a word that was typed with a point inside is found in pieces.
      bool dividesPoint = edge.first > 0
          && query.getTyped().places[(size_t)edge.first - 1].next == TypedWords::Link::POINT;
      std::span<TypedLayout::Word> geometry;
      if (proximity) {
        geometry = pool.make_span<TypedLayout::Word>(fields.size());
        for (size_t f = 0; f < fields.size(); ++f) geometry[f] = ProximityPlan::geometry(query, typedFields[f].group, edge);
      }
      for (size_t f = 0; f < fields.size(); f++) {
        FieldBm25 corrections;
        bool positions = proximity && proximity->fields[f].factor > 0.0f;
        for (const Spelling& s : edge.spellings) {
          if (s.in(f) == Spelling::Presence::ABSENT) continue;
          bool synonym = s.kind == Spelling::Kind::SYNONYM;
          bool free = s.kind == Spelling::Kind::NEIGHBORS;
          bool split = (s.phraseTerms() || free) && !s.begun;
          bool completes = s.kind == Spelling::Kind::COMPLETION;
          bool correctedBeginning = completes && s.edits > 0;
          if ((split || completes || s.begun) && scored) context.bindDeferredFieldNorms(query, *fields[f]);
          bool term = !split && !s.begun && !correctedBeginning;
          auto* info = term ? context.getDeferredTermInfo(query, *fields[f], s.term,
              TERM_STATS | TERM_DOCS | (scored ? FIELD_NORMS : 0) | (positions ? TERM_POSITIONS : 0)) : nullptr;
          // The dictionary has the word, but an overlay of every segment rules it out.
          if (term && !info && !completes) continue;
          PhraseQuery::Weight* phrase = nullptr;
          if (split) {
            auto& positional = s.query(context, typedFields[f].name);
            if (fields[f]->staged()) {
              TermReadUse::Uses streams;
              phrase = positional.preparePositionalWeight(context, streams);
              context.bindSelectedStreams(query, streams);
            } else {
              phrase = positional.createPositionalWeight(context, 0);
            }
          }
          Alternative& a = alternatives.emplace_back(Alternative{
              .info = info,
              .phrase = phrase,
              .field = (int32_t)f, .from = s.from, .typos = (uint8_t)s.edits,
              .spacing = (uint8_t)(s.spacing + (dividesPoint && !synonym)),
              .weight = free ? 0.0f : typedFields[f].weight * s.discount,
              .wholeBoost = s.atCaret ? getFactors().wholeWord : 0.0f, .free = free});
          if (!s.counted.empty()) a.counted = &s.counted[f];
          if (completes) {
            auto& prefixQuery = *s.prefixes[f];
#ifndef NDEBUG
            if (context.logicalValidationActive()) prefixQuery.validateLogical(context.planningContext());
#endif
            auto prefix = prefixQuery.declareFrequency(context);
            // Constant-score membership, with access to the lazy supplier
            // arms if scoring will only ask for a small part of the segment.
            auto* source = prefix.createWeight(scored ? Query::NEED_SCORES | Query::ALLOW_PRUNING : 0, 1.0f, &query);
            a.completion = pool.make<Completion>(Completion{source, nullptr, prefix.segments(), edge.first, edge.end(), completions++});
          } else if (s.begun) {
            auto upper = a.counted->upper;
            if (!beside) beside = pool.make<Beside>(context, *this, edge);
            auto* pair = pool.make<PrefixPair::Split>(context, *fields[f], s.term, s.second, *a.counted, beside);
            a.completion = pool.make<Completion>(Completion{nullptr, pair, {}, edge.first, edge.end(), completions++, upper});
          }
          if (!scored) continue;
          std::array<CachedTermInfo*, 2> ends = {};  // the terms of a pair, or of a row's first and last letter
          if (free) {
            // Nothing is known of its documents before they are read.
          } else if (s.begun) {
            a.halves[0] = ends[0] = context.getDeferredTermInfo(query, *fields[f], s.term,
                                                               TERM_STATS | TERM_DOCS | (positions ? TERM_POSITIONS : 0));
          } else if (split) {
            auto get = [&](std::string_view term) {
              return context.getDeferredTermInfo(query, *fields[f], term,
                                             TERM_STATS | TERM_DOCS | (positions ? TERM_POSITIONS : 0));
            };
            ends = {get(s.term), get(s.second)};
            auto documents = [](const CachedTermInfo* term) { return term ? term->termStats.docFreq : 0; };
            a.halves = ends;
            if (documents(a.halves[1]) < documents(a.halves[0])) std::swap(a.halves[0], a.halves[1]);
            auto offer = [&](const std::string_view term) {
              auto* info = get(term);
              if (documents(info) < documents(a.halves[0])) {
                a.halves[1] = std::exchange(a.halves[0], info);
              } else if (documents(info) < documents(a.halves[1])) a.halves[1] = info;
            };
            for (auto term : s.inner) offer(term);
            for (auto forms : {s.beside.before, s.beside.behind}) if (forms.size() == 1) offer(forms.front());
            if (synonym && !a.halves[0]) {
              alternatives.pop_back();  // a reader overlay can rule out a target term
              continue;
            }
          }
          if (lengths.enabled()) lengths.add(s, edge, f);
          if (proximity && free) {
            static constexpr Spelling NOTHING{.term = {}, .kind = Spelling::Kind::NEIGHBORS};
            proximityAlternatives.push_back({&NOTHING, {}, 1, false});
          } else if (proximity) {
            proximity->fields[f].hasBegun |= completes || s.begun;
            using Shape = ClosenessLabel::Shape;
            Shape shape = s.begun ? Shape::BEGUN_SPLIT : split ? Shape::SPLIT :
                correctedBeginning ? Shape::TERMS : completes ? Shape::PREFIX : Shape::TERM;
            std::span<const std::string_view> terms;
            if (shape == Shape::TERMS) terms = static_cast<TermInSetQuery&>(*s.prefixes[f]).getTerms();
            auto exact = ProximityPlan::exact(query, edge, s);
            int32_t changes = s.edits + (s.kind == Spelling::Kind::SPLIT || s.kind == Spelling::Kind::MARK);
            if (geometry[f].origin == TypedLayout::Origin::MARK && s.kind != Spelling::Kind::MARK) ++changes;
            if (geometry[f].origin != TypedLayout::Origin::ORIGINAL) changes += edge.places - 1;
            proximityAlternatives.push_back({&s, {shape, s.term, s.second, terms,
                split ? ends[0] : a.info, ends[1],
                exact != ProximityPlan::Exact::NONE, correctedBeginning, s.inner, s.positions},
                synonym ? 0 : changes, exact == ProximityPlan::Exact::ORIGINAL});
          }
          int64_t docFreq = edge.scoredDocFreq(s, f);
          a.everyday = docFreq > everyday;
          bool shared = !a.completion && Spellings::Edge::sharesCorrectionPrice(s);
          if (shared && corrections) {
            a.bm25 = corrections;
            continue;
          }
          auto bm25 = fields[f]->bm25;
          if (a.completion) {
            const auto& field = typedFields[f];
            if (field.adaptivePrefixLength && !s.wholeDocFreq.empty()) {
              int64_t whole = s.wholeDocFreq[f];
              bm25.b *= (float)std::min((double)TypedWords::Field::DEFAULT_PREFIX_LENGTH_WEIGHT,
                                        (double)whole / (double)docFreq);
              if (auto* notes = context.planningContext().proofNotes) {
                auto line = std::format("Completion '{}' in '{}': BM25 b {} ({} whole, {} prefix documents)",
                                        s.term, field.name, bm25.b, whole, docFreq);
                if (!std::ranges::contains(*notes, line)) notes->push_back(std::move(line));
              }
            } else {
              bm25.b *= field.prefixLengthWeight;
            }
          }
          Similarity similarity(bm25);
          if (synonym) {
            const auto& stats = fields[f]->fieldStats;
            float cap = 0.0f;
            for (auto source : s.synonymSource) {
              const auto* word = context.getCachedTerminfo(*fields[f], source, TERM_STATS);
              cap += similarity.idf(word ? word->termStats.docFreq : 0, stats.docsWithField);
            }
            a.bm25 = FieldBm25::withIdf(pool, *fields[f], std::min(cap, similarity.idf(docFreq, stats.docsWithField)), similarity);
          } else a.bm25 = FieldBm25::make(pool, *fields[f], {.docFreq = docFreq}, similarity);
          if (shared) corrections = a.bm25;
        }
      }
      if (alternatives.empty()) continue;
      if (lengths.enabled()) lengths.end(edge);
      found.push_back({edge.first, edge.places, pool.copy_span(std::span(alternatives))});
      if (proximity) {
        proximityEdges.push_back({pool.copy_span(std::span(proximityAlternatives)), geometry});
      }
    }
    if (lengths.enabled() && !found.empty()) {
      lengths.order();
      uint8_t common = lengths.joins() ? 0 : lengths.bound(0);
      for (size_t e = 0; e < found.size(); ++e) {
        found[e].minNorm = lengths.joins() ? lengths.bound(e) : common;
      }
    }
    edges = pool.copy_span(std::span(found));
    if (proximity) proximity->edges = pool.copy_span(std::span(proximityEdges));
    bool raisedWhole = scored && getFactors().wholeWord > TypedWords::Factors::DEFAULT_WHOLE_WORD
        && std::ranges::any_of(found, [](const Edge& edge) {
          return std::ranges::any_of(edge.alternatives, [](const Alternative& a) {
            return a.wholeFactor(a.info != nullptr) > TypedWords::Factors::DEFAULT_WHOLE_WORD;
          });
        });
    if (proximity || raisedWhole) {
      ProximityPlan::validateScoreRange(proximity, found, multiplier, raisedWhole);
    }
  }


  const TypoQuery& getQuery() const { return query; }
  const TypedWords::Factors& getFactors() const { return query.getTyped().rules.factors; }
  std::span<const Edge> getEdges() const { return edges; }
  size_t getCompletions() const { return completions; }
  const ProximityPlan* getProximity() const { return proximity; }

  bool tallies() const noexcept override { return needsScores(); }

  // What reads them has no reset.
  bool readsPositions() const {
    return std::ranges::any_of(edges, [](const Edge& edge) {
      return std::ranges::any_of(edge.alternatives, [](const Alternative& a) {
        return a.phrase || (a.completion && !a.completion->pairUpper.empty());
      });
    });
  }
  const CachedFieldInfo& getField(int32_t field) const { return *fields[(size_t)field]; }
  float getMultiplier() const { return multiplier; }

  bool hasReleasableSegmentState() const noexcept override { return completions; }

  bool visitCompletions(auto visit) const {
    for (const Edge& edge : edges) {
      for (const Alternative& a : edge.alternatives) {
        if (a.completion && !visit(*a.completion)) return false;
      }
    }
    return true;
  }

  bool canShareSegment(IndexReader::Segment& segment) const noexcept override {
    return visitCompletions([&](const Completion& completion) {
      return !completion.source || completion.source->provenEmpty(segment)
          || completion.source->canShareSegment(segment);
    });
  }

  bool shareSegment(IndexReader::Segment& segment) noexcept override {
    return visitCompletions([&](const Completion& completion) {
      // A reader of an unsettled pair can wait for the thread making its set.
      if (completion.split && completion.upper(segment.ord) > 0
          && !completion.split->counted.docs(segment.ord)) return false;
      return !completion.source || completion.source->provenEmpty(segment)
          || completion.source->shareSegment(segment);
    });
  }

  void unshareSegment(IndexReader::Segment& segment) noexcept override {
    visitCompletions([&](const Completion& completion) {
      if (completion.source) completion.source->unshareSegment(segment);
      return true;
    });
  }

  void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
    if (!completions) return;
    for (const Edge& edge : edges) {
      for (const Alternative& a : edge.alternatives) {
        if (a.completion && a.completion->source) a.completion->source->releaseSegmentState(segment);
      }
    }
  }

  std::vector<int64_t> placeCosts(IndexReader::Segment& segment) const {
    std::vector<int64_t> docs(query.getTyped().places.size());
    for (const Edge& edge : edges) {
      int64_t inEdge = 0;
      for (const Alternative& a : edge.alternatives) inEdge += a.docFreq(segment);
      for (int32_t p = edge.first; p < edge.end(); p++) docs[(size_t)p] += inEdge;
    }
    return docs;
  }

  // The one that fewest documents have comes first.
  static std::vector<int32_t> byCost(std::span<const int64_t> docs) {
    std::vector<int32_t> places(docs.size());
    std::iota(places.begin(), places.end(), 0);
    std::ranges::stable_sort(places, {}, [&](int32_t p) { return docs[(size_t)p]; });
    return places;
  }
  std::vector<int32_t> placesByCost(IndexReader::Segment& segment) const { return byCost(placeCosts(segment)); }

  // Of each edge the first of its places in such an order.
  std::vector<size_t> ranksOfEdges(std::span<const int32_t> order) const {
    std::vector<size_t> ranks(order.size()), first(edges.size(), order.size());
    for (size_t i = 0; i < order.size(); i++) ranks[(size_t)order[i]] = i;
    for (size_t e = 0; e < edges.size(); e++) {
      for (int32_t p = edges[e].first; p < edges[e].end(); p++) first[e] = std::min(first[e], ranks[(size_t)p]);
    }
    return first;
  }

  // How many documents may match in a segment: those of the places that fewest
  // have, of which each match has at least one, or those of a needed one.
  int64_t mostMatches(IndexReader::Segment& segment) const {
    return leadsBeside(segment, 0, 0, Paths(query).omissible() + 1).docs;
  }

  // The share of a segment that has all words, taken as independent. None if words may be missing.
  std::optional<double> matchShare(IndexReader::Segment& segment) const {
    if (Paths(query).omissible() > 0) return std::nullopt;
    double share = 1;
    for (int64_t docs : placeCosts(segment)) share *= std::min(1.0, (double)docs / segment.maxDoc());
    return share;
  }

  // Places beside those of an edge of which every match with it has one. None if there are not
  // enough of them, or they are in no fewer documents than there are.
  struct Leads {
    std::vector<int32_t> places = {};
    int64_t docs;  // that have them, added up
  };

  // Such a match has one of the first `count`, or it is known to have a needed one.
  Leads leadsBeside(IndexReader::Segment& segment, int32_t first, int32_t end, size_t count) const {
    auto docs = placeCosts(segment);
    Paths paths(query);
    Leads leads{.docs = segment.maxDoc()};
    auto offer = [&](std::span<const int32_t> places) {
      int64_t sum = 0;
      for (int32_t p : places) sum += docs[(size_t)p];
      if (sum < leads.docs) leads = {{places.begin(), places.end()}, sum};
    };
    auto others = byCost(docs);
    std::erase_if(others, [&](int32_t p) { return first <= p && p < end; });
    if (count > 0 && count <= others.size()) offer(std::span(others).first(count));
    for (const int32_t& p : others) if (!paths.mayMiss((size_t)p)) offer({&p, 1});
    return leads;
  }

  // Calls with what stands for one of these places beside the edge, until told to stop.
  template<class Visit>
  bool eachLead(const Leads& leads, int32_t first, int32_t end, Visit&& visit) const {
    for (const Edge& edge : edges) {
      if (edge.first < end && first < edge.end()) continue;
      if (!std::ranges::any_of(leads.places, [&](int32_t p) { return edge.covers(p); })) continue;
      for (const Alternative& a : edge.alternatives) if (!visit(a)) return false;
    }
    return true;
  }

  // Whether they can be read without the terms of a beginning.
  bool readable(IndexReader::Segment& segment, const Leads& leads, int32_t first, int32_t end) const {
    return !leads.places.empty() && eachLead(leads, first, end, [&](const Alternative& a) {
      return !a.completion && (!a.phrase || a.docs(segment.ord) || a.halves[0]);
    });
  }

  std::unique_ptr<DocSet> readLeads(IndexReader::Segment& segment, const Leads& leads, int32_t first, int32_t end) const {
    ListUnion docs(segment.maxDoc(), leads.docs);
    eachLead(leads, first, end, [&](const Alternative& a) {
      if (a.docFreq(segment) == 0) return true;
      if (auto* counted = a.docs(segment.ord)) {
        docs.add(*counted);
        return true;
      }
      auto* term = a.info;
      if (a.phrase) term = *std::ranges::min_element(a.halves, {}, [&](auto* half) { return half->docFreq(segment.ord); });
      docs.add(*term->docsState((size_t)segment.ord));
      return true;
    });
    return docs.build();
  }

  // An alternative already covers its own places. The other places constrain
  // its candidates, including paths that can omit words.
  Query::Demand demandFor(IndexReader::Segment& segment, const Query::Demand& parent,
                          int32_t first, int32_t end) const {
    Query::Demand demand = parent;
    int64_t otherBound = leadsBeside(segment, first, end, Paths(query).omissible() + 1).docs;
    demand.candidates = std::min(demand.candidates, otherBound);
    if (!demand.drains && otherBound < segment.maxDoc()) {
      double windows = (double)((std::min<int64_t>(demand.span, segment.maxDoc()) + DocsEnumMeta::L1_DOCS - 1)
                                 / DocsEnumMeta::L1_DOCS);
      // Expected occupied windows when the other places' opportunities are
      // spread over the span. Several candidates can open the same window.
      if (windows > 0) demand.expectedWindows = (float)(-windows * std::expm1(-(double)demand.candidates / windows));
    }
    return demand;
  }

  Query::Scorer* buildScorer(MemPool& pool, IndexReader::Segment& segment, Query::Demand demand,
                            Query::SupplierExecutionMode mode);
  Query::Scorer* createScorerImpl(MemPool& pool, IndexReader::Segment& segment) override;
  Query::ScorerSupplier* scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                            Query::SupplierExecutionMode mode) override;

  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    return Query::countBound(segment, domain, mostMatches(segment));
  }
};

#include "TypoCompletions.inc"

#include "TypoMatches.inc"

#include "TypoPrices.inc"
#include "TypoProximityPrices.inc"
#include "TypoCeilings.inc"

#include "TypoOutlook.inc"

#include "TypoCounts.inc"

// Prices documents that were dropped for their floor, by cursors of its own.
template<class Pricing>
class DropCheck {
  Pricing& prices;

public:
  DropCheck(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Query::SupplierExecutionMode mode)
      : prices(*pool.make<Pricing>(pool, weight, segment, Query::Demand{}, mode, completionStates(pool, weight, segment))) {}

  // The documents ascend, also from call to call. A provider has a floor for each. Those that
  // lack a word may be dropped if they are not asked for.
  void check(std::span<const int32_t> docs, ScoreFloorProvider* provider, float floor, bool onlyComplete) {
    std::array<float, Prices::BATCH> floors, scores;
    std::array<uint8_t, Prices::BATCH> lacks{};
    for (size_t n; !docs.empty(); docs = docs.subspan(n)) {
      n = std::min(docs.size(), floors.size());
      floors.fill(floor);
      if (provider && !provider->floors(docs.first(n), std::span(floors).first(n))) {
        throw std::logic_error("documents were dropped without a floor");
      }
      prices.score(docs.data(), (int32_t)n, scores.data(), prices.getHighest(), NO_MATCH, lacks.data());
      for (size_t i = 0; i < n; i++) {
        if (scores[i] >= floors[i] && !(onlyComplete && lacks[i] > 0)) {
          throw std::logic_error(std::format("document {} was dropped with a score of {}, and {} is enough", docs[i], scores[i], floors[i]));
        }
      }
    }
  }
};

// Where trying to save something goes on, after it saved too little some times.
struct Backoff {
  int32_t retry = 0;
  int32_t misses = 0;

  void observe(int32_t doc, size_t tried, size_t saved) {
    if (saved * 8 >= tried) {
      misses = 0;
    } else if (++misses >= 3) {
      int64_t skip = (int64_t)(4 * Prices::BATCH) << std::min(misses - 3, 8);
      retry = (int32_t)std::min<int64_t>(END, doc + skip);
    }
  }
};

template<class Pricing>
class TypoScorer final : public WindowScorer<TypoScorer<Pricing>, TypoQuery::Scorer> {
  using Window = WindowScorer<TypoScorer<Pricing>, TypoQuery::Scorer>;
  friend Window;
  using Window::answered;
  using Window::docid;
  using Window::findInWindow;
  using Window::maxDoc;
  using Window::nextWindowTarget;
  using Window::resetWindow;
  using Window::seek;
  using Window::windowBits;
  using Window::windowEnd;
  using Window::windowStart;
  using Window::WINDOW_SIZE;
  using Window::WINDOW_WORDS;

  static constexpr bool positional = std::is_same_v<Pricing, ProximityPrices>;
  using Look = Outlook<Pricing>;

  // The first window of a new place is small: a caller that skips along with
  // other clauses wants little of what is there. The next ones grow.
  static constexpr int32_t FIRST_WINDOW = 256;

  using Bits = Matches::Bits;

  // The matches of the window by what they have of the places.
  struct Found {
    Bits complete;
    std::array<Bits, TypoQuery::MAX_OMISSIONS> lacking;
  };

  MemPool& pool;
  const TypoWeight& weight;
  IndexReader::Segment& segment;
  Query::Demand demand;
  Query::SupplierExecutionMode mode;
  CompletionStates expansions;
  const bool all;          // places are required, or as many as omissions allow
  const size_t omissions;
  Matches* matches = nullptr;  // made for the first window
  Pricing* prices;      // null if unscored
  Look* outlook;    // the same
  Found* found = nullptr;       // null if all matches have all places, and none are counted
  MatchTally* tally = nullptr;
  DocSet* filter = nullptr;     // of the windows, for a caller that takes them whole
  DomainWindow domain;
  float floor = NO_MATCH;  // a document that has less is not wanted
  uint32_t lanes = 0;      // by which one of the segment can have it
  int32_t windowSize = 0;
  int32_t pause = END;  // See BulkScorer::pauseAt().
  bool sorted = false;     // whether the window tells what its documents have
  bool without = false;    // those that lack a place
  Prices::Limits highest = {};  // that a document of the segment can have
  Prices::Limits limits = {};   // the same in the window
  int32_t unvisited = 0;  // the docs before it are visited or passed over
  int32_t scored = -1;
  float currentScore = 0.0f;
  uint8_t currentLacks = 0;
  Reading currentReading = Reading::TYPED;
  std::array<uint8_t, Prices::BATCH> omitted;
  ScoreFloorProvider* provider = nullptr;  // of a parent with a factor for each document
  Backoff byProvider;
  TextCeilings* ceilings = nullptr;  // once there is a floor and they pay
  double priced = 0;                 // documents, up to then
  bool signposts = true;             // for a caller that skips along with other clauses
  // Each goes through the segment on its own.
  enum class DroppedBy { PRICE, CEILING, LENGTH, PLACES, WINDOW };
  std::array<DropCheck<Pricing>*, 5> checks = {};
  int32_t checkedTo = 0;

  // The parent whose factors the ceilings know.
  ScoreFloorProvider* factors() const { return provider && provider->hasCeilings() ? provider : nullptr; }

  static constexpr int32_t CEILING_WINDOWS = 12;  // of a batch

  // What ceilings take to make, in documents to price.
  struct CeilingCost {
    static constexpr double TERM = 16;
    // With factors most documents are dropped by those, so the terms count less.
    static constexpr double FACTOR = 300;
    static constexpr double GROUP = 40;
    static constexpr double WORTH = 768;
  };

  // Whether to know what each document can have at most before it is priced: once pricing
  // would take about as long as to work out the bounds with the window that is next, if
  // there still is as much to come.
  bool ceilingsPay() const {
    if (prices == nullptr || TypoQuery::exhaustiveProximityForTests) return false;
    auto* by = factors();
    // The terms of a single place are told apart by their masks before that.
    if (!by && prices->groupTerms()) return false;
    if (TypoQuery::lookAheadForTests) return true;
    if (matches == nullptr || !((by ? by->floor() : floor) > 0.0f)) return false;
    auto expect = [&](int32_t end) { return demand.scoredShare * outlook->expect(end - windowStart); };
    double soon = priced + expect(windowEnd);
    if (by && soon < CeilingCost::WORTH) return false;
    double cost = by ? CeilingCost::FACTOR + CeilingCost::GROUP * (double)matches->countPricedAlike()
        : CeilingCost::TERM * (double)prices->countTerms((1u << prices->limits()) - 1);
    return (by || soon >= cost) && expect(maxDoc) >= cost;
  }

  Matches& open() {
    if (matches == nullptr) {
      auto by = prices && prices->groupTerms() ? Matches::GroupBy::TERM : Matches::GroupBy::READINGS;
      matches = pool.make<Matches>(pool, weight, segment, demand, mode, expansions, by);
    }
    return *matches;
  }
  Bits& window() { return *(Bits*)windowBits.data(); }
  bool looks() const { return floor > 0.0f; }

  // What is wanted by these lanes, or without scores.
  Matches::Wanted wantedBy(uint32_t lanes) {
    if (prices == nullptr) return without ? Matches::Wanted{ALL_READINGS, 0, 1} : open().widest();
    return lanes == 0 ? Matches::Wanted{} : prices->wantedBy(lanes);
  }

  // What the tally needs of every window.
  Matches::Wanted counted() {
    return tally != nullptr && tally->counts() ? open().widest() : Matches::Wanted{};
  }

  static Matches::Wanted both(Matches::Wanted a, Matches::Wanted b) {
    size_t omissible = std::max<size_t>(a.omissible, b.omissible);
    return {omissible > 0 ? ALL_READINGS : (uint8_t)(a.readings | b.readings), omissible, std::max<size_t>(a.leads, b.leads)};
  }

  // Adds the matches of [from, to) to those of the window, in the order that they are
  // asked for: what is wanted for its score, and what else is read.
  void gather(Matches::Wanted read, Matches::Wanted wanted, int32_t from, int32_t to) {
    matches->read(read, from, to);
    if (all) matches->addComplete(wanted.readings, window());
    else if (wanted.readings != 0) matches->addEnough(window());
    if (found == nullptr) return;
    if (!all) return matches->addEnough(found->complete);
    matches->addComplete(read.readings, found->complete);
    if (omissions == 0) return;
    if (read.omissible > 0) matches->addLacking(found->complete, found->lacking);
    for (size_t k = 0; k < wanted.omissible; k++) addWindow(found->lacking[k]);
  }

  void addWindow(const Bits& bits) {
    for (size_t w = 0; w < words(); w++) windowBits[w] |= bits[w];
  }

  size_t words() const { return (size_t)(windowEnd - windowStart + 63) >> 6; }

  int64_t countIn(const Bits& bits) const {
    return countMatchBits(std::span(bits).first(words()));
  }

  template <class Fn>
  void forFound(Fn&& fn) {
    fn(window());
    if (found == nullptr) return;
    fn(found->complete);
    if (omissions == 0) return;
    for (Bits& bits : found->lacking) fn(bits);
  }

  void addToTally() {
    // Where a window ends follows from the floor, too: which matches are told apart must not.
    int64_t left = tally->enough - tally->matches;
    size_t most = omissions;
    for (size_t w = 0; most > 0 && w < words(); w++) {
      uint64_t complete = found->complete[w];
      for (size_t k = 0; k < most; k++) found->complete[w] |= found->lacking[k][w];
      uint64_t first = found->complete[w];
      int64_t matches = std::popcount(first);
      for (int64_t n = left; n < matches; n++) first &= ~std::bit_floor(first);
      tally->complete += std::popcount(complete & first);
      left -= std::min(left, matches);
    }
    int64_t card = countIn(found->complete);
    tally->matches += card;
    if (tally->domain != nullptr) tally->domain->addWindowWords(found->complete.data(), windowStart, windowEnd, (int32_t)card);
  }

  // Of a match in the window, how many places it lacks.
  uint8_t lacksIn(int32_t doc) const {
    size_t bit = (size_t)(doc - windowStart);
    for (size_t k = 0; k < omissions; k++) {
      if ((found->lacking[k][bit >> 6] >> (bit & 63) & 1) != 0) return (uint8_t)(k + 1);
    }
    return 0;
  }

  void fillWindow(int32_t target, int32_t end) {
    sorted = true;
    // Of other clauses with a document in most windows, the next one is near.
    windowSize = target - nextWindowTarget <= windowSize ? std::clamp(windowSize * 4, FIRST_WINDOW, WINDOW_SIZE) : FIRST_WINDOW;
    windowStart = target;
    windowEnd = domain.end(filter, target, (int32_t)std::min<int64_t>(end, (int64_t)target + windowSize));
    Matches::Wanted counted = this->counted();
    bool counts = counted.readings != 0;
    typename Look::Window window{.start = target, .end = windowEnd, .limits = highest};
    uint32_t here = lanes;
    if (looks()) {
      window = outlook->next(target, floor);
      if (window.start > target && !counts) {
        // An empty window leads there.
        windowBits[0] = 0;
        windowEnd = target + 1;
        nextWindowTarget = window.start;
        if (SkipStats::enabled) SkipStats::typoDocsPassedOver += window.start - target;
        if (checksDrops()) checkPassed();
        return;
      }
      here = window.start > target ? 0 : prices->lanesFrom(window.limits, floor);
      windowEnd = window.end = std::min(windowEnd, window.start > target ? window.start : window.end);
    }
    if (looks()) {
      highest = prices->getHighest();
      lanes = prices->lanesFrom(highest, floor);
    }
    forFound([this](Bits& bits) { std::fill_n(bits.begin(), words(), 0); });
    int32_t docs = windowEnd - windowStart;
    bool looks = here != 0 && this->looks();
    // Look before gathering if we can avoid reading pairs for skipped parts.
    int64_t pairs = looks && !counts ? prices->countPairs(here) : 0;
    bool narrowed = pairs > 0 && outlook->narrowDown(window, (double)pairs * docs / maxDoc, outlook->expect(docs), floor);
    if (narrowed) here = prices->lanesFrom(window.limits, floor);
    Matches::Wanted wanted = wantedBy(here);
    Matches::Wanted read = both(wanted, counted);
    [[maybe_unused]] int32_t runs = 1;
    if (ceilings == nullptr && ceilingsPay()) {
      open().divide();
      const ProximityPrices* positions = nullptr;
      if constexpr (positional) positions = prices;
      ceilings = pool.make<TextCeilings>(pool, weight, segment, *prices, positions, *matches, factors());
    }
    // Further on there may be others that are wanted, if not here.
    const Matches::Wanted rest = both(wantedBy(lanes), counted);
    open().begin(windowStart, windowEnd, rest);
    if (window.passed.none()) {
      gather(read, wanted, windowStart, windowEnd);
    } else {
      docs = runs = 0;
      window.forRuns(true, [&](int32_t from, int32_t to) {
        runs++;
        gather(read, wanted, from, to);
        docs += to - from;
      });
    }
    nextWindowTarget = matches->nextOf(rest, windowEnd);
    if (filter != nullptr) forFound([this](Bits& bits) { domain.intersect(filter, bits, windowStart, windowEnd); });
    if (checksDrops() && this->looks()) checkPassed();
    if (counts) addToTally();
    limits = window.limits;
    if (prices == nullptr || here == 0) return;
    int64_t many = countIn(this->window());
    outlook->addRead(docs, many);
    if (ceilings && many > 0) {
      int32_t last = lastInWindow();
      int64_t left = keepReaching(many);
      if (SkipStats::enabled) SkipStats::typoCeilingRuns += runs > 1 && left < many;
      many = left;
      if (many == 0) {
        // The other clauses may lead far from here. So that they are asked before
        // more is read, one match stays.
        if (signposts) windowBits[(size_t)(last - windowStart) >> 6] |= 1ULL << ((last - windowStart) & 63);
        return;
      }
    }
    if (looks && prices->hasJoint()) {
      dropFrom(DroppedBy::LENGTH, nullptr, [&] { prices->keepJoint(windowBits, windowStart, windowEnd, floor); });
      int64_t left = countIn(this->window());
      if (SkipStats::enabled) SkipStats::typoDocsPassedOver += many - left;
      many = left;
    }
    if (!ceilings) priced += demand.scoredShare * (double)many;
    if (!looks || many == 0 || narrowed) return;
    GatheredMatches gathered{windowBits.first(words()), windowStart, windowEnd, *matches};
    if (!outlook->narrowDown(window, (double)many, (double)many, floor, &gathered)) return;
    limits = window.limits;
    if (!all || omissions == 0) return;
    // Of those that lack more places than can still give the floor, none is wanted.
    size_t most = wantedBy(prices->lanesFrom(limits, floor)).omissible;
    dropFrom(DroppedBy::PLACES, nullptr, [&] {
      for (size_t k = most; k < wanted.omissible; k++) {
        for (size_t w = 0; w < words(); w++) windowBits[w] &= ~found->lacking[k][w];
      }
    });
  }

  int32_t lastInWindow() const {
    size_t w = words() - 1;
    while (windowBits[w] == 0) w--;
    return windowStart + (int32_t)(w * 64) + 63 - std::countl_zero(windowBits[w]);
  }

  // Of the window's matches those that can still reach the floor, of the parent if it has a
  // factor for each. Returns how many are left.
  [[gnu::noinline]] int64_t keepReaching(int64_t many) {
    if (!outlook->affordsCeilings(words(), many)) return many;
    dropFrom(DroppedBy::CEILING, factors(), [&] {
      ceilings->keep(windowBits.first(words()), windowStart, windowEnd, *matches,
                     omissions > 0 ? std::span<const Bits>(found->lacking).first(omissions) : std::span<const Bits>{}, floor);
    });
    int64_t left = countIn(window());
    outlook->savedByCeilings(many - left);
    if (SkipStats::enabled) {
      SkipStats::typoDocsPassedOver += many - left;
      SkipStats::typoCeilingCuts += many - left;
    }
    return left;
  }

  // Not where a test counts what is read and priced.
  static bool checksDrops() { return TypoQuery::checkDropsForTests && !SkipStats::enabled; }

  // Lets drop() clear bits of the window whose documents are below the floor.
  template <class Drop>
  void dropFrom(DroppedBy by, ScoreFloorProvider* provider, Drop&& drop) {
    if (!checksDrops()) return drop();
    std::vector<uint64_t> before(std::from_range, windowBits.first(words()));
    drop();
    std::vector<int32_t> dropped;
    for (size_t w = 0; w < before.size(); w++) {
      for (uint64_t bits = before[w] & ~windowBits[w]; bits; bits &= bits - 1) {
        dropped.push_back(windowStart + (int32_t)(w * 64) + std::countr_zero(bits));
      }
    }
    checkDropped(by, dropped, provider);
  }

  // Of the documents up to the next window all but those that were gathered.
  [[gnu::cold]] void checkPassed() {
    std::vector<int32_t> passed;
    const int32_t from = std::max(windowStart, checkedTo);
    checkedTo = std::max(from, std::min(std::max(windowEnd, nextWindowTarget), maxDoc));
    for (int32_t doc = from; doc < checkedTo; doc++) {
      if (doc >= windowEnd || !(windowBits[(size_t)(doc - windowStart) >> 6] >> ((doc - windowStart) & 63) & 1)) passed.push_back(doc);
    }
    if (filter != nullptr) {
      std::vector<int32_t> wanted;
      DocSetProbe(filter).intersect(passed, [&](int32_t doc, int32_t) { wanted.push_back(doc); });
      passed.swap(wanted);
    }
    checkDropped(DroppedBy::WINDOW, passed, nullptr);
  }

  [[gnu::cold]] void checkDropped(DroppedBy by, std::span<const int32_t> docs, ScoreFloorProvider* provider) {
    auto*& check = checks[(size_t)by];
    if (check == nullptr) check = pool.make<DropCheck<Pricing>>(pool, weight, segment, mode);
    check->check(docs, provider, floor, without);
  }

  void scoreCurrent() {
    if (scored == docid) return;
    scored = docid;
    // The window may be ahead of the document.
    bool known = sorted && docid >= windowStart;
    if (known) currentLacks = lacksIn(docid);
    prices->score(&docid, 1, &currentScore, known ? limits : highest, floor, &currentLacks, known, &currentReading);
  }

  [[gnu::noinline]] void scoreWithFloors(const int32_t* docs, int32_t size, float* scores,
                                       const Prices::Limits& gathered) requires(positional) {
    std::array<float, Prices::BATCH> floors;
    if (docs[0] < byProvider.retry
        || !provider->floors({docs, (size_t)size}, std::span(floors).first((size_t)size))) {
      prices->score(docs, size, scores, gathered, floor, omitted.data(), true);
      return;
    }
    size_t saved = prices->template score<true>(docs, size, scores, gathered, floor, omitted.data(), true,
                                                nullptr, floors.data());
    byProvider.observe(docs[size - 1], (size_t)size, saved);
    for (int32_t i = 0; i < size; i++) {
      if (!(scores[i] >= floors[(size_t)i])) scores[i] = NO_MATCH;
    }
    if (checksDrops()) {
      std::vector<int32_t> dropped;
      for (int32_t i = 0; i < size; i++) if (scores[i] == NO_MATCH) dropped.push_back(docs[i]);
      checkDropped(DroppedBy::PRICE, dropped, provider);
    }
  }

  // Matches are gathered, then scored together. The limits of a batch are those of
  // the windows that it is from. Returns how many there are, and moves from behind
  // what was visited. With whole windows there can be more than count of them, or
  // fewer if the caller wants to pause.
  template <bool MAY_LACK>
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t& from, int32_t upTo, bool whole) {
    int32_t filled = 0;
    int32_t done = 0;
    Prices::Limits gathered = limits;
    bool tryFloors = false;
    if constexpr (positional) {
      tryFloors = provider != nullptr && from >= byProvider.retry
          && !TypoQuery::exhaustiveProximityForTests;
    }
    auto score = [&] {
      bool usedFloors = false;
      if constexpr (positional) {
        if (tryFloors) {
          scoreWithFloors(docs + done, filled - done, scores + done, gathered);
          usedFloors = true;
        }
      }
      if (!usedFloors) {
        if (prices != nullptr) prices->score(docs + done, filled - done, scores + done, gathered, floor, omitted.data(), true);
        else std::fill_n(scores + done, filled - done, 0.0f);
      }
      done = filled;
      gathered = limits;
    };
    int32_t begin = from;
    int32_t windows = 0;  // with ceilings, from the first match on
    while ((filled < count || (whole && from < windowEnd)) && from < upTo) {
      if (from >= windowEnd) {
        if (whole && from >= pause && from > begin) break;
        from = domain.next(filter, std::max(from, nextWindowTarget));
        if (from >= upTo) break;
        // Of a split that is read in windows only the last one is known, so what is in it is priced first.
        if (filled > done && std::ranges::any_of(expansions, &CompletionState::inWindows)) score();
        fillWindow(from, upTo);
        Look::raise(gathered, limits);
        // Once documents are dropped by their ceilings, few matches can take many windows. A caller
        // that raises the floor in between has less to read and to score.
        if (whole && ceilings != nullptr) {
          if (filled > 0 || findInWindow(from) < windowEnd) windows++;
          count = windows < CEILING_WINDOWS ? std::min(count, Postings::DOCS_BLOCK_SIZE) : 0;
        }
      }
      int32_t doc = findInWindow(from);
      if (doc >= upTo) {
        from = std::min(upTo, windowEnd);
        continue;
      }
      from = doc + 1;
      if constexpr (MAY_LACK) omitted[(size_t)(filled - done)] = lacksIn(doc);
      docs[filled++] = doc;
      if (filled - done == Prices::BATCH) score();
    }
    if (filled > done) score();
    unvisited = std::max(unvisited, from);
    if (filled > 0) docid = docs[filled - 1];
    return filled;
  }
  int32_t fillBlock(int32_t* docs, float* scores, int32_t count, int32_t& from, int32_t upTo, bool whole) {
    return omissions > 0 ? fillBlock<true>(docs, scores, count, from, upTo, whole) : fillBlock<false>(docs, scores, count, from, upTo, whole);
  }

public:
  TypoScorer(MemPool& pool, const TypoWeight& weight, IndexReader::Segment& segment, Pricing* prices,
             Query::Demand demand, Query::SupplierExecutionMode mode, CompletionStates expansions)
      : Window(pool.make_span<uint64_t>((size_t)WINDOW_WORDS), segment.maxDoc()),
        pool(pool), weight(weight), segment(segment), demand(demand), mode(mode), expansions(expansions), all(Paths(weight.getQuery()).all()),
        omissions((size_t)weight.getQuery().getOmissions()), prices(prices),
        outlook(prices != nullptr ? pool.make<Look>(*prices, segment.maxDoc(), demand.scoredShare,
            weight.getQuery().getTyped().places.size() == 1) : nullptr) {
    if (omissions > 0) found = pool.make<Found>();
    if (prices == nullptr) return;
    limits = highest = prices->getHighest();
    lanes = prices->lanesFrom(highest, floor);
  }

  void setMinCompetitiveScore(float score) override {
    if constexpr (positional) if (TypoQuery::exhaustiveProximityForTests) return;
    if (prices == nullptr || score <= floor) return;
    floor = score;
    lanes = prices->lanesFrom(highest, floor);
  }

  void onlyComplete() override {
    assert(docid < 0);
    without = omissions > 0;
    if (prices == nullptr || !without) return;
    prices->onlyComplete();
    lanes = prices->lanesFrom(highest, floor);
  }

  void setTally(MatchTally* to) {
    tally = to;
    demand.drains |= to->counts();
    if (prices && demand.drains) prices->drain();
    if (found == nullptr) found = pool.make<Found>();
  }

  // The matches of whole windows from min on, about as many as count, and those that
  // the last one has beyond that. Returns how many, and moves min to where to go on.
  int32_t fillWindows(int32_t* docs, float* scores, int32_t count, int32_t& min, int32_t max, DocSet* filter) {
    this->filter = filter;
    signposts = false;
    min = std::max(min, unvisited);
    return fillBlock(docs, scores, count, min, max, true);
  }

  void pauseAt(int32_t doc) { pause = doc; }

  void setScoreFloors(ScoreFloorProvider* to) requires(positional) { provider = to; }

  // Whoever offers them here takes one match after another.
  void attachScoreFloors(ScoreFloorProvider* to) override {
    if constexpr (positional) {
      assert(matches == nullptr);
      double most = demand.scoredShare * (double)weight.mostMatches(segment);
      bool pays = most >= CeilingCost::WORTH + CeilingCost::FACTOR || TypoQuery::lookAheadForTests;
      if (prices != nullptr && pays && to->hasCeilings()) provider = to;
    }
  }

  // Of any document. Windows are only looked at for a floor of the scorer's own,
  // which a parent can derive from this.
  float getMaxScore(int32_t) override {
    return prices != nullptr ? std::max(0.0f, *std::ranges::max_element(highest)) : 0.0f;
  }
  float getMaxScoreForSetup(int32_t upTo) override { return getMaxScore(upTo); }
  int32_t advanceShallowForSetup(int32_t target) override { return this->advanceShallow(target); }
  ScoreBounds getScoreBounds(int32_t upTo) override { return ScoreBounds::nonNegative(getMaxScore(upTo)); }

  int32_t next() override {
    if (docid == END) return END;
    return seek(std::max(docid + 1, unvisited));
  }

  // A match that was found to be below the floor has no price.
  float score() override {
    if (prices == nullptr) return 0.0f;
    scoreCurrent();
    return std::max(currentScore, 0.0f);
  }

  std::optional<Reading> reading() override {
    if (!all || lacks() > 0) return {};
    return currentReading;
  }

  int32_t lacks() override {
    if (prices == nullptr) {
      assert(sorted && windowStart <= docid && docid < windowEnd);
      return lacksIn(docid);
    }
    scoreCurrent();
    return currentLacks;
  }

  int32_t fillScoreBlock(int32_t* docs, float* scores, int32_t count, int32_t upTo) override {
    int32_t from = std::max(unvisited, docid);
    int32_t filled = fillBlock(docs, scores, count, from, std::min(upTo, maxDoc), false);
    for (int32_t i = 0; i < filled; i++) scores[i] = std::max(scores[i], 0.0f);
    return filled;
  }

  template<bool DocFloors>
  int32_t applyPositionalCandidates(int32_t* docs, float* scores, int32_t size, bool required,
                                    std::span<const float> floors = {}) requires(positional) {
    if (size == 0) return 0;
    if (Signal::observed()) {
      bool bounded = DocFloors;
      Signal::emit("typedCandidateBatch", &size, &bounded);
    }
    int32_t past = docs[size - 1] + 1;
    bool useJoint = DocFloors && prices->hasJoint();
    auto scratch = prices->candidatePriceBuffer((size_t)size * (useJoint ? 2 : 1));
    auto found = scratch.first((size_t)size);
    if constexpr (DocFloors) {
      if (useJoint) {
        auto compacted = scratch.last((size_t)size);
        size = prices->keepCandidateFloors(docs, scores, floors, compacted);
        floors = compacted.first((size_t)size);
        if (size == 0) {
          unvisited = std::max(unvisited, past);
          return 0;
        }
      }
    }
    const float coarse = required ? floor : NO_MATCH;
    for (int32_t i = 0; i < size; i += Prices::BATCH) {
      int32_t n = std::min(size - i, Prices::BATCH);
      const float* local = nullptr;
      if constexpr (DocFloors) local = floors.data() + i;
      prices->template score<DocFloors>(docs + i, n, found.data() + i, highest, coarse, nullptr,
                                        false, nullptr, local);
    }
    int32_t kept = 0;
    for (int32_t i = 0; i < size; ++i) {
      float score = found[(size_t)i];
      if constexpr (DocFloors) if (score < floors[(size_t)i]) continue;
      if (score == NO_MATCH) continue;
      scores[i] += score;
      if (required) {
        docs[kept] = docs[i];
        scores[kept++] = scores[i];
      }
    }
    unvisited = std::max(unvisited, past);
    return required ? kept : size;
  }

  int32_t applyToCandidatesWithFloors(int32_t* docs, float* scores, std::span<const float> floors) override {
    if constexpr (positional) {
      if (!TypoQuery::exhaustiveProximityForTests) {
        return applyPositionalCandidates<true>(docs, scores, (int32_t)floors.size(), true, floors);
      }
    } else if (prices != nullptr) {
      return applyWordCandidates(docs, scores, (int32_t)floors.size(), true, floors);
    }
    return applyToCandidates(docs, scores, (int32_t)floors.size(), true);
  }

  // The scores tell which candidates match, so no window is read for them.
  int32_t applyToCandidates(int32_t* docs, float* scores, int32_t size, bool required) override {
    if (prices == nullptr) return Query::Scorer::applyToCandidates(docs, scores, size, required);
    if constexpr (positional) return applyPositionalCandidates<false>(docs, scores, size, required);
    else return applyWordCandidates(docs, scores, size, required, {});
  }

  LUXIR_NO_STACK_PROTECTOR
  int32_t applyWordCandidates(int32_t* docs, float* scores, int32_t size, bool required,
                              std::span<const float> floors) requires(!positional) {
    if (Signal::observed()) {
      bool bounded = !floors.empty();
      Signal::emit("typedCandidateBatch", &size, &bounded);
    }
    float found[Prices::BATCH];
    int32_t kept = 0;
    for (int32_t i = 0; i < size; i += Prices::BATCH) {
      int32_t n = std::min(size - i, Prices::BATCH);
      float least = required ? floor : NO_MATCH;
      if (!floors.empty()) least = std::max(least, *std::min_element(&floors[(size_t)i], &floors[(size_t)i] + n));
      prices->score(docs + i, n, found, highest, least);
      for (int32_t j = 0; j < n; j++) {
        if (found[j] == NO_MATCH || (!floors.empty() && found[j] < floors[(size_t)(i + j)])) continue;
        scores[i + j] += found[j];
        if (!required) continue;
        docs[kept] = docs[i + j];
        scores[kept] = scores[i + j];
        kept++;
      }
    }
    if (size > 0) unvisited = std::max(unvisited, docs[size - 1] + 1);
    return required ? kept : size;
  }

  void fillWindowBits(std::span<uint64_t> words, int32_t start, int32_t end) override {
    skipCount(SkipStats::countBulkFillCalls);
    int32_t limit = std::min(end, maxDoc);
    int32_t from = std::max(start, windowStart);
    for (; from < std::min(limit, windowEnd); from++) {
      from = findInWindow(from);
      if (from >= limit) break;
      words[(size_t)((from - start) >> 6)] |= 1ULL << ((from - start) & 63);
    }
    from = std::max(std::max(start, windowEnd), nextWindowTarget);
    if (from < limit) {
      windowStart = windowEnd = limit;
      sorted = false;
      const auto wanted = wantedBy(lanes);
      open().begin(start, limit, wanted);
      matches->read(wanted, from, limit);
      nextWindowTarget = matches->nextOf(wanted, limit);
      Bits& to = *(Bits*)words.data();
      if (all) matches->addComplete(matches->widest().readings, to);
      else matches->addEnough(to);
      if (omissions > 0) {
        for (Bits& bits : found->lacking) bits.fill(0);
        matches->addLacking(to, found->lacking);
        for (const Bits& bits : found->lacking) {
          for (size_t w = 0; w < words.size(); w++) words[w] |= bits[w];
        }
      }
    }
    answered = std::max(answered, limit);
    unvisited = std::max(unvisited, limit);
  }

  // Candidates are looked up together as long as no word of the mask between them is
  // empty: so many documents cost less to read over than to begin again behind them.
  // But a split is looked for in the text of the candidates alone.
  void intersectCandidateBits(std::span<uint64_t> words, int32_t min) override {
    if (weight.readsPositions()) return Query::Scorer::intersectCandidateBits(words, min);
    Matches::Bits found;
    for (size_t begin = 0, end; begin < words.size(); begin = end) {
      end = begin + 1;
      if (words[begin] == 0) continue;
      while (end < words.size() && words[end] != 0 && end - begin < (size_t)WINDOW_WORDS) end++;
      int32_t base = min + (int32_t)begin * 64;
      int32_t last = min + (int32_t)end * 64 - 1 - std::countl_zero(words[end - 1]);
      std::fill_n(found.begin(), end - begin, 0);
      int32_t before = answered;
      fillWindowBits(found, base, last + 1);
      if (base <= docid && docid <= last) found[(size_t)(docid - base) >> 6] |= 1ULL << ((docid - base) & 63);
      for (size_t w = begin; w < end; w++) {
        words[w] &= found[w - begin];
        if (words[w] != 0) docid = std::max(docid, min + (int32_t)w * 64 + 63 - std::countl_zero(words[w]));
      }
      // The last one may be asked about again.
      if (docid != last) continue;
      answered = std::max(before, last);
      // It is in the window, or decided, unless this left an empty one behind it.
      if (windowStart != last + 1 || windowEnd != last + 1) continue;
      windowStart = last;
      windowBits[0] = 1;
    }
  }

  [[gnu::cold]] void reset() override {
    assert(prices == nullptr);
    if (matches != nullptr) matches->reset();
    resetWindow();
    windowSize = unvisited = 0;
  }
};

// The matches that can be among the first hits, window by window, and what all windows
// hold if that is asked for. The scores to reach are known from the hits before, so the
// first windows have few of them.
template<class Pricing>
class TypoBulkScorer final : public BulkScorer {
  static constexpr int32_t MOST = DocsEnumMeta::L1_DOCS;

  TypoScorer<Pricing>& scorer;
  int32_t maxDoc;
  int32_t wanted = Postings::DOCS_BLOCK_SIZE;
  std::span<int32_t> docs;
  std::span<float> scores;

public:
  TypoBulkScorer(MemPool& pool, TypoScorer<Pricing>& scorer, int32_t maxDoc)
      : scorer(scorer), maxDoc(maxDoc), docs(pool.make_span<int32_t>(2 * MOST)), scores(pool.make_span<float>(2 * MOST)) {}

  void pauseAt(int32_t doc) override { scorer.pauseAt(doc); }

  bool attachTally(MatchTally* to) override {
    scorer.setTally(to);
    return true;
  }

  void attachScoreFloors(ScoreFloorProvider* provider) override {
    if constexpr (std::is_same_v<Pricing, ProximityPrices>) scorer.setScoreFloors(provider);
  }

  int32_t scoreNextWindow(ScoreWindow& out, DocSet* filter, int32_t min, int32_t max, float minCompetitiveScore) override {
    max = std::min(max, maxDoc);
    out = {.min = min, .max = min, .size = 0, .docs = docs, .scores = scores, .canonicalScores = true};
    if (min >= max) return END;
    scorer.setMinCompetitiveScore(minCompetitiveScore);
    int32_t next = min;
    int32_t found = scorer.fillWindows(docs.data(), scores.data(), wanted, next, max, filter);
    wanted = std::min(wanted * 2, MOST);
    float floor = std::max(0.0f, minCompetitiveScore);
    for (int32_t i = 0; i < found; i++) {
      if (!(scores[(size_t)i] >= floor)) continue;
      docs[(size_t)out.size] = docs[(size_t)i];
      scores[(size_t)out.size++] = scores[(size_t)i];
    }
    out.max = std::min(next, max);
    return next >= max ? END : next;
  }
};

class TypoWeight::Supplier final : public Query::ScorerSupplier {
  TypoWeight& weight;
  IndexReader::Segment& segment;
  MemPool& scratch;
  int64_t docs;
  Query::SupplierExecutionMode mode;

  struct BulkState : BulkBuildState {
    Query::Demand demand;
    bool reset;
  };

  class Plan final : public Query::ScorerPlan {
    Supplier& supplier;

  protected:
    // The span of a pull is the cost of its lead, whose documents can be anywhere in what the
    // consumer is expected to reach.
    Query::Demand reached() const {
      auto demand = this->demand();
      if (demand.horizon != Query::ExecutionUse::PULL) return demand;
      int32_t maxDoc = supplier.segment.maxDoc();
      demand.span = std::max<int64_t>(demand.span, maxDoc);
      return demand.exposedTo(context().expectedSpan, maxDoc);
    }

    Query::Scorer* buildScorer(MemPool& pool) override {
      auto* scorer = supplier.weight.buildScorer(pool, supplier.segment, reached(), supplier.mode);
      if (scorer && context().passesLacking) ((TypoQuery::Scorer*)scorer)->onlyComplete();
      return scorer;
    }

  public:
    Plan(Supplier& supplier, const Query::PlanContext& context, const Query::ScorerShape& shape, int64_t cost)
        : Query::ScorerPlan(context, shape, cost), supplier(supplier) {}

    [[gnu::cold]] bool supportsReset() const noexcept override {
      return unscoredResetUse() && supplier.resets();
    }
  };

public:
  Supplier(TypoWeight& weight, IndexReader::Segment& segment, MemPool& scratch, int64_t docs,
           Query::SupplierExecutionMode mode)
      : weight(weight), segment(segment), scratch(scratch), docs(docs), mode(mode) {}

  int64_t cost() override { return docs; }

  MembershipWork membershipWork(int32_t maxDoc) override {
    auto work = Query::ScorerSupplier::membershipWork(maxDoc);
    if (auto share = weight.matchShare(segment)) {
      work.matches = *share * maxDoc;
      work.knownMatches = true;
    }
    return work;
  }

  // The scorer can start over: a phrase cannot, and scores go forward only.
  bool resets() const { return !weight.needsScores() && !weight.readsPositions(); }

  Query::ScorerShape describeScorer(const Query::PlanContext&) const override {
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
      .competitiveFloorPays = weight.needsScores(),
      .scoresVisitedCandidates = weight.needsScores()
          && !TypoQuery::disableCandidateConjunctionsForTests
          && !TypoQuery::exhaustiveProximityForTests,
      .dearScores = weight.getProximity() != nullptr,
    };
  }

  Query::ScorerPlan* resolve(MemPool& pool, const Query::PlanContext& context) override {
    return pool.make<Plan>(*this, context, describeScorer(context), cost());
  }

  BulkPlan planBulk(BulkUse use, const BulkScorerContext& context) override {
    if (context.requireExactRankingScores || context.requireConstantCount || context.requireFilterConsumption) {
      return {};
    }
    bool membership = isMembershipWindowUse(use);
    if (!membership && (use != BulkUse::SCORED_WINDOWS || !weight.needsScores())) return {};
    Query::Demand demand = context.expectedConsumption;
    demand.horizon = use;
    demand.drains |= use == BulkUse::COUNT_WINDOWS;
    if (context.hasFilter()) demand.candidates = std::min(demand.candidates, context.filterCost);
    // Pull and windows price the same paths and omissions with the same
    // arithmetic. A priced lane may stop below the floor, and only a
    // competitive, nonnegative score is emitted.
    return {.available = BulkAnswer::YES, .supportsMatchWindows = membership ? BulkAnswer::YES : BulkAnswer::NO,
            .buildState = scratch.make<BulkState>(BulkState{{this}, demand, membership && resets()}),
            .windowScores = membership ? WindowScores::UNKNOWN : WindowScores::EXACT_NONNEGATIVE};
  }

  bool bulkStateSupportsReposition(const BulkBuildState& state) const noexcept override {
    return static_cast<const BulkState&>(state).reset;
  }

  BulkScorer* buildBulk(MemPool& pool, const BulkPlan& plan) override {
    const auto& state = *static_cast<const BulkState*>(plan.buildState);
    auto* scorer = weight.buildScorer(pool, segment, state.demand, mode);
    if (scorer == nullptr) return nullptr;
    if (plan.supportsMatchWindows == BulkAnswer::YES) {
      return pool.make<WindowFillBulkScorer>(pool, scorer, segment.maxDoc(), 0.0f);
    }
    if (weight.getProximity()) {
      return pool.make<TypoBulkScorer<ProximityPrices>>(pool, *(TypoScorer<ProximityPrices>*)scorer, segment.maxDoc());
    }
    return pool.make<TypoBulkScorer<Prices>>(pool, *(TypoScorer<Prices>*)scorer, segment.maxDoc());
  }
};

Query::Scorer* TypoWeight::createScorerImpl(MemPool& pool, IndexReader::Segment& segment) {
  return buildScorer(pool, segment, {}, Query::SupplierExecutionMode::ORDINARY);
}

Query::Scorer* TypoWeight::buildScorer(MemPool& pool, IndexReader::Segment& segment, Query::Demand demand,
                                      Query::SupplierExecutionMode mode) {
  if (mostMatches(segment) == 0) return nullptr;
  demand.drains |= !needsScores();
  auto expansions = completionStates(pool, *this, segment);
  if (proximity) {
    auto* prices = pool.make<ProximityPrices>(pool, *this, segment, demand, mode, expansions);
    return pool.make<TypoScorer<ProximityPrices>>(pool, *this, segment, prices, demand, mode, expansions);
  }
  Prices* prices = needsScores() ? pool.make<Prices>(pool, *this, segment, demand, mode, expansions) : nullptr;
  return pool.make<TypoScorer<Prices>>(pool, *this, segment, prices, demand, mode, expansions);
}

Query::ScorerSupplier* TypoWeight::scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                                      Query::SupplierExecutionMode mode) {
  int64_t docs = mostMatches(segment);
  return docs == 0 ? nullptr : pool.make<Supplier>(*this, segment, pool, docs, mode);
}

} // namespace

TypoQuery::TypoQuery(const TypedWords& typed, float tie, int32_t minMatch, int32_t omissions, SpellingChoice* choice,
                     const TypedLayout* layout, const TypedProximity* proximity)
    : Query(QueryKind::TYPO), typed(typed), tie(tie), minMatch(minMatch), omissions(omissions),
      needed((int32_t)std::ranges::count_if(typed.places, [](const auto& place) { return place.needed; })),
      choice(choice), layout(layout), proximity(proximity) {
  assert(!typed.places.empty());
  assert(typed.rules.splitShare > 0 && typed.rules.begunSplitShare > 0 && typed.rules.splitSample > 0);
  assert(typed.rules.commonSplitShare > 0 && typed.rules.commonSplitRatio > 0 && typed.rules.everydayShare > 0);
  assert(std::ranges::all_of(typed.words, [&](const TypedWords::Word& word) {
    return 0 <= word.first && 1 <= word.places && (size_t)word.end() <= typed.places.size()
        && std::ranges::contains(typed.fields, word.group, &TypedWords::Field::group);
  }));
}

#include "TypoSteps.inc"

const MatchCounts& MatchCounts::make(Query::Context& context, const TypedPart& typed, bool matched) {
  size_t leaf = 0;
  auto* counts = context.pool.make<match_counts::Part>(context, typed, matched, leaf);
  if (!matched) counts->mayLackAll();
  return *counts;
}

const Spellings& TypoQuery::spellings(Context& context) const {
  struct Chosen {
    const Spellings* spellings;
  };
  return *context.getOrCreateLogicalPlan<Chosen>(*this, [&] {
    return context.pool.make<Chosen>(&Spellings::choose(context, typed, choice));
  }).spellings;
}

bool TypoQuery::equalsSameKind(const Query& other) const {
  const auto& rhs = static_cast<const TypoQuery&>(other);
  return typed == rhs.typed && std::bit_cast<uint32_t>(getTie()) == std::bit_cast<uint32_t>(rhs.getTie())
      && requiredPlaces() == rhs.requiredPlaces() && getOmissions() == rhs.getOmissions()
      && (layout == rhs.layout || (layout && rhs.layout && *layout == *rhs.layout))
      && (proximity == rhs.proximity || (proximity && rhs.proximity && *proximity == *rhs.proximity));
}

uint64_t TypoQuery::hashImpl() const {
  uint64_t value = mixHash(Query::hashImpl(), std::bit_cast<uint32_t>(getTie()));
  value = mixHash(value, requiredPlaces());
  value = mixHash(value, getOmissions());
  const auto& factors = typed.rules.factors;
  if (factors != TypedWords::Factors{}) {
    for (float factor : factors.readings) value = mixHash(value, std::bit_cast<uint32_t>(factor));
    for (float factor : factors.omissions) value = mixHash(value, std::bit_cast<uint32_t>(factor));
    value = mixHash(value, std::bit_cast<uint32_t>(factors.wholeWord));
    if (factors.synonyms != 1.0f) value = mixHash(value, std::bit_cast<uint32_t>(factors.synonyms));
  }
  for (const auto& field : typed.fields) {
    value = mixHash(value, field.name);
    if (field.adaptivePrefixLength) value = mixHash(value, UINT32_MAX);
    else if (field.prefixLengthWeight != TypedWords::Field::DEFAULT_PREFIX_LENGTH_WEIGHT) {
      value = mixHash(value, std::bit_cast<uint32_t>(field.prefixLengthWeight == 0.0f ? 0.0f : field.prefixLengthWeight));
    }
  }
  for (const auto& word : typed.words) value = mixHash(value, word.form);
  if (typed.synonyms) {
    value = mixHash(value, typed.synonyms->identity);
    for (bool enabled : typed.synonyms->enabled) value = mixHash(value, enabled);
    for (const auto& target : typed.synonyms->targets) {
      value = mixHash(value, target.first);
      value = mixHash(value, target.end);
      value = mixHash(value, target.group);
      for (auto term : target.source) value = mixHash(value, term);
      for (auto term : target.target) value = mixHash(value, term);
      for (int32_t position : target.positions) value = mixHash(value, position);
    }
  }
  if (proximity) {
    auto hashFloat = [&](std::optional<float> f) {
      value = mixHash(value, f ? std::bit_cast<uint32_t>(*f == 0.0f ? 0.0f : *f) : UINT32_MAX);
    };
    hashFloat(proximity->weight);
    hashFloat(proximity->start);
    hashFloat(proximity->whole);
    value = mixHash(value, proximity->missing);
    for (const auto& field : proximity->fields) {
      value = mixHash(value, field.off);
      hashFloat(field.factor);
      hashFloat(field.start);
      hashFloat(field.whole);
      value = mixHash(value, field.completions ? (*field.completions ? 2 : 1) : 0);
    }
  }
  if (layout) {
    value = mixHash(value, layout->runs.size());
    for (const auto& run : layout->runs) {
      value = mixHash(value, run.group);
      value = mixHash(value, run.firstPlace);
      value = mixHash(value, run.endPlace);
      value = mixHash(value, run.end);
    }
    for (const auto& word : layout->words) {
      value = mixHash(value, word.run);
      value = mixHash(value, word.first);
      value = mixHash(value, word.last);
      value = mixHash(value, (uint8_t)word.origin);
    }
  }
  return value;
}

void TypoQuery::requireProximityPositions(IndexReader& reader, std::string_view name) {
  if (!ProximityPlan::hasPositions(reader.field(name))) {
    throw RequestError(std::format("Field '{}': proximity requires indexed positions in every contributing segment", name));
  }
}

void TypoQuery::noteProximity(FieldResolver& resolver, IndexReader& reader, const TypedWords& words,
                               const TypedProximity& options) {
  for (size_t f = 0; f < words.fields.size(); ++f) {
    auto name = words.fields[f].name;
    std::shared_ptr<const IndexReader::FrequentWords> frequent;
    auto field = ProximityPlan::field(reader, name, reader.field(name), options, f, frequent);
    resolver.note(std::format("Words close together in '{}': weight {}, field factor {}, start share {}, "
                              "whole share {}, completions {}, missing {}",
                              name, options.weight, field.factor, field.shares.single.start,
                              field.wholeShare,
                              field.factor > 0.0f && field.begun ? "on" : "off",
                              options.missing ? "on" : "off"));
  }
}

void TypoQuery::validateLogicalImpl(PlanningContext&, float multiplier) const {
  if (omissions > 0 && minMatch > 0) {
    throw std::invalid_argument("documents may lack words only of those that are all required");
  }
  // A word more, or a higher score of one, may never make a score lower.
  if (!(tie >= 0.0f && tie <= 1.0f)) {
    throw std::invalid_argument(std::format("the tie of typed words must be between 0 and 1 (got {})", tie));
  }
  for (const auto& field : typed.fields) {
    if (!(field.weight >= 0.0f)) {
      throw std::invalid_argument(std::format("weight of field '{}' must not be negative (got {})", field.name, field.weight));
    }
    checkedBoostProduct(multiplier, field.weight);
  }
}

// Weights, factors, prefix length weight, the tie, and free corrections only shape scores.
// The frequencies of the reader's terms decide which spellings there are.
FilterKeyScope TypoQuery::appendFilterKey(FilterKeyBuilder& out, const FilterKeyContext& ctx) const {
  out.appendKind(kind);
  out.appendInt32(requiredPlaces());
  out.appendInt32(getOmissions());
  out.appendSize(typed.places.size());
  for (const auto& place : typed.places) {
    out.appendByte((uint8_t)place.next);
    out.appendBool(place.needed);
    out.appendBool(place.between);
  }
  out.appendSize(typed.fields.size());
  for (const auto& field : typed.fields) {
    out.appendString(field.name);
    out.appendInt32(field.group);
  }
  out.appendSize(typed.words.size());
  for (const auto& word : typed.words) {
    out.appendTerm(word.form);
    out.appendInt32(word.group);
    out.appendInt32(word.first);
    out.appendInt32(word.places);
    out.appendByte((uint8_t)word.kind | (word.unfinished ? 0x80 : 0) | (word.noEdit ? 0x40 : 0) | (word.strict ? 0x20 : 0));
    out.appendInt32(word.mark);
  }
  auto append = [&](const TypedWords::Corrections& policy) {
    out.appendBool(policy.off);
    out.appendBool(policy.spacingOff);
    out.appendByte((uint8_t)policy.noEdits);
    out.appendBool(policy.lengths.has_value());
    if (policy.lengths) {
      out.appendInt32(policy.lengths->first);
      out.appendInt32(policy.lengths->second);
    }
  };
  out.appendSize(typed.groupCorrections.size());
  std::ranges::for_each(typed.groupCorrections, append);
  append(typed.rules.corrections);
  out.appendInt64(typed.rules.common);
  out.appendInt64(typed.rules.splitCount);
  out.appendInt64(typed.rules.splitShare);
  out.appendInt64(typed.rules.commonSplitShare);
  out.appendInt64(typed.rules.commonSplitRatio);
  out.appendInt64(typed.rules.commonSplitLetters);
  out.appendInt64(typed.rules.begunSplitCount);
  out.appendInt64(typed.rules.begunSplitShare);
  out.appendInt64(typed.rules.splitSample);
  out.appendByte((uint8_t)typed.rules.loosest);
  out.appendBool(typed.rules.replaceMissing);
  out.appendBool(typed.rules.correctBeginnings);
  if (typed.synonyms) {
    out.appendUInt64(typed.synonyms->identity);
    for (bool enabled : typed.synonyms->enabled) out.appendBool(enabled);
    out.appendSize(typed.synonyms->targets.size());
    for (const auto& target : typed.synonyms->targets) {
      out.appendInt32(target.first);
      out.appendInt32(target.end);
      out.appendInt32(target.group);
      for (auto terms : {target.source, target.target}) {
        out.appendSize(terms.size());
        for (auto term : terms) out.appendTerm(term);
      }
      out.appendSize(target.positions.size());
      for (int32_t position : target.positions) out.appendInt32(position);
    }
  }
  if (std::ranges::any_of(typed.words, &TypedWords::Word::unfinished)) {
    return FilterKeyScope::UNCACHEABLE;
  }
  // What is left of the request's allowance may decide as well.
  if (ctx.limitedScans) return FilterKeyScope::REQUEST_STABLE;
  if (typed.synonyms && !typed.synonyms->targets.empty()) return FilterKeyScope::READER_STABLE;
  // How frequent the neighbors of a word that may be missing can be depends on the living documents.
  if (std::ranges::any_of(typed.places, [](const auto& place) { return place.between; })
      || ((typed.rules.replaceMissing || typed.rules.loosest != Reading::TYPED)
          && std::ranges::any_of(typed.words, [](const auto& word) { return word.kind == TypedWords::Word::Kind::TYPED; }))) {
    return FilterKeyScope::READER_STABLE;
  }
  return FilterKeyScope::CORE_STABLE;
}

void TypoQuery::declareReads(ReadDeclarer& reads, PlanningContext& planning, int32_t flags, float) const {
  for (const auto& field : typed.fields) {
    reads.field(planning, field.name, TERM_DICTIONARY | ((flags & NEED_SCORES) ? FIELD_NORMS : 0));
  }
}

Query::Weight* TypoQuery::createWeight(Context& context, int32_t flags, float multiplier) {
  return context.pool.make<TypoWeight>(context, *this, flags, multiplier);
}

void TypoQuery::visitImpl(QueryVisitor& visitor, Context& context, float boost) const {
  // The query of the phrase, a filter beside this one, shows the words of an open quote.
  int32_t quoteFirst = INT32_MAX, quoteEnd = 0;
  for (const auto& word : typed.words) {
    if (!word.strict) continue;
    quoteFirst = std::min(quoteFirst, word.first);
    quoteEnd = std::max(quoteEnd, word.end());
  }
  bool hasPhrase = quoteEnd - quoteFirst > 1;
  for (const auto& edge : spellings(context).edges) {
    if (hasPhrase && edge.first >= quoteFirst && edge.first < quoteEnd) continue;
    for (const Spelling& s : edge.spellings) {
      for (size_t f = 0; f < typed.fields.size(); f++) {
        if (s.kind == Spelling::Kind::NEIGHBORS || s.in(f) == Spelling::Presence::ABSENT) continue;
        float weight = checkedBoostProduct(boost, typed.fields[f].weight * s.discount);
        if (s.kind == Spelling::Kind::COMPLETION) {
          s.prefixes[f]->visit(visitor, context, weight);
          continue;
        }
        if (!s.phraseTerms()) {
          visitor.term(typed.fields[f].name, s.term, weight);
          continue;
        }
        if (s.begun) {
          visitor.term(typed.fields[f].name, s.term, weight);
          auto* prefix = context.pool.make<PrefixQuery>(typed.fields[f].name, s.second);
#ifndef NDEBUG
          if (context.logicalValidationActive()) prefix->validateLogical(context.planningContext(), weight);
#endif
          prefix->visit(visitor, context, weight);
          continue;
        }
        auto slots = s.slots(context.pool);
        visitor.phrase(typed.fields[f].name, slots.words, slots.positions, 0, weight);
      }
    }
  }
}

} // namespace luxir
