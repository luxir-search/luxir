// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "PrefixPair.h"

#include "ImpactsIndex.h"
#include "PostingsUnion.h"
#include "QueryPrep.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/util/thread.h"

namespace luxir {
namespace {

using State = TermsEnum::PostingsState;
constexpr int32_t END = PostingsReader::END;
constexpr int32_t WINDOW = DocsEnumMeta::L1_DOCS;

void poll() {
  if (auto* control = currentReadFrame.caller) {
    control->check();
    if (oneapi::tbb::is_current_task_group_canceling()) control->taskCancelled();
  }
}

struct Literal {
  DocsPosEnum docs;
  PosEnum positions;
  int32_t offset;

  Literal(const State& state, int32_t offset) : docs(state), positions(docs), offset(offset) {}
};

// Positions owed to the last slot of the phrase, only for the current window.
// The suffix is read as a union, one position list at a time. Each list is
// scheduled in the doc range containing its next possible document.
class PhraseWindow {
  struct Pending {
    const State* state;
    int32_t next;
    size_t link;
  };

  struct Pulse {
    int32_t doc, position;
    bool operator<(const Pulse& other) const { return doc < other.doc; }
  };

  MemPool& pool;
  IndexReader::Segment& segment;
  const DecodedFieldRecord& field;
  std::string_view prefix;
  std::span<Literal*> literals;
  Literal* lead;
  std::vector<Pending, MemPool::allocator<Pending>>& pending;
  std::vector<Pulse, MemPool::allocator<Pulse>>& pulses;
  std::vector<uint32_t, MemPool::allocator<uint32_t>>& owed;
  std::vector<size_t, MemPool::allocator<size_t>>& starts;
  std::vector<int32_t, MemPool::allocator<int32_t>>& candidates;
  static constexpr size_t NO_LIST = (size_t)-1;
  std::span<size_t> buckets;
  size_t firstBucket = 0;
  size_t nextPulse = 0;
  bool initialized = false;
  bool frequencies;

  void schedule(size_t i, int32_t next) {
    auto& bucket = buckets[(size_t)next / WINDOW];
    pending[i].next = next;
    pending[i].link = std::exchange(bucket, i);
  }

  void init() {
    buckets = pool.make_span<size_t>((size_t)(segment.maxDoc() + (int64_t)WINDOW - 1) / WINDOW);
    std::ranges::fill(buckets, NO_LIST);
    MemPool scratch;
    TermsEnum terms(scratch, segment.postingsReader(), field);
    PrefixTermsEnum suffix(terms, prefix);
    size_t visited = 0;
    while (suffix.next()) {
      if ((visited++ & 255) == 0) poll();
      auto state = terms.postingsState();
      if (state.pulsedPos >= 0) {
        pulses.push_back({state.pulsedDoc, state.pulsedPos - 1});
      } else {
        size_t i = pending.size();
        pending.push_back({pool.make<State>(state), 0, NO_LIST});
        schedule(i, DocsOnlyEnum::firstDocLowerBound(state));
      }
    }
    std::ranges::sort(pulses, {}, &Pulse::doc);
    initialized = true;
  }

  bool allLiterals(int32_t& doc) {
    for (auto* slot : literals) {
      if (slot == lead) continue;
      if (slot->docs.docId() < doc) slot->docs.advance(doc);
      if (slot->docs.docId() != doc) {
        doc = lead->docs.advance(slot->docs.docId());
        return false;
      }
    }
    return true;
  }

  void positionsOwed() {
    for (auto* lit : literals) lit->positions.startPositions();
    auto* first = literals.front();
    int32_t at = first->positions.nextPosition();
    int32_t previous = -1;
    while (at < END - first->offset) {
      int32_t base = at + first->offset;
      int32_t wanted = base;
      for (auto* lit : literals.subspan(1)) {
        int32_t position = lit->positions.advancePosition(base - lit->offset);
        if (position >= END - lit->offset) return;
        wanted = position + lit->offset;
        if (wanted != base) break;
      }
      if (wanted == base) {
        if (base != previous) owed.push_back((uint32_t)base << 1);
        previous = base;
        at = first->positions.nextPosition();
      } else {
        at = first->positions.advancePosition(wanted - first->offset);
      }
    }
  }

public:
  PhraseWindow(MemPool& pool, IndexReader::Segment& segment, const DecodedFieldRecord& field,
      std::span<const State* const> states, std::span<const int32_t> positions, std::string_view prefix,
      bool frequencies)
    : pool(pool), segment(segment), field(field), prefix(prefix), literals(pool.make_span<Literal*>(states.size())),
      lead(nullptr), pending(*pool.make_vec<Pending>()), pulses(*pool.make_vec<Pulse>()),
      owed(*pool.make_vec<uint32_t>()),
      starts(*pool.make_vec<size_t>()), candidates(*pool.make_vec<int32_t>()), frequencies(frequencies) {
    for (size_t i = 0; i < states.size(); i++) {
      literals[i] = pool.make<Literal>(*states[i], positions.back() - positions[i]);
      if (!lead || literals[i]->docs.numDocs() < lead->docs.numDocs()) lead = literals[i];
    }
  }

  DocsPosEnum& leadingDocs() const { return lead->docs; }

  void clear() {
    poll();
    candidates.clear();
    starts.clear();
    owed.clear();
  }

  // A top-k read may reject a leading candidate before decoding its positions,
  // using the leading term's frequency and the norm.
  template<class Eligible>
  int32_t collect(int32_t from, int32_t to, Eligible&& eligible) {
    int32_t doc = lead->docs.docId();
    if (doc < from) doc = lead->docs.advance(from);
    while (doc < to) {
      if (!allLiterals(doc)) continue;
      if (eligible(doc, lead->docs.termFreq())) {
        size_t start = owed.size();
        positionsOwed();
        if (owed.size() != start) {
          candidates.push_back(doc);
          starts.push_back(start);
        }
      }
      doc = lead->docs.next();
    }
    return doc;
  }

  template<class Emit>
  void verify(Emit&& emit) {
    if (candidates.empty()) return;
    assert(candidates.size() <= WINDOW);
    if (!initialized) init();
    starts.push_back(owed.size());
    std::array<int32_t, WINDOW> counts;
    std::fill_n(counts.begin(), candidates.size(), 0);
    size_t remaining = candidates.size();
    int32_t first = candidates.front();
    int32_t last = candidates.back();
    auto* end = candidates.data() + candidates.size();
    // The low bit marks a position already supplied by another alternative.
    auto hasPosition = [&](size_t i, const uint32_t*& at, const uint32_t* end, int32_t wanted) {
      uint32_t code = (uint32_t)wanted << 1;
      at = screaming::gallopLowerBound(at, end, code);
      if (at == end || *at != code) return false;
      if (!frequencies) {
        counts[i] = 1;
        remaining--;
        return true;
      }
      owed[(size_t)(at - owed.data())] |= 1;
      if ((size_t)++counts[i] == starts[i + 1] - starts[i]) remaining--;
      return false;
    };
    if (nextPulse != pulses.size()) {
      const auto* pulse = pulses.data() + nextPulse;
      const auto* pulseEnd = pulses.data() + pulses.size();
      const auto* candidate = candidates.data();
      for (; candidate != end;) {
        pulse = screaming::gallopLowerBound(pulse, pulseEnd, Pulse{*candidate, 0});
        if (pulse == pulseEnd || pulse->doc > last) break;
        candidate = screaming::gallopLowerBound(candidate, end, pulse->doc);
        if (*candidate != pulse->doc) continue;
        size_t i = (size_t)(candidate++ - candidates.data());
        int32_t id = pulse->doc;
        for (; pulse != pulseEnd && pulse->doc == id; pulse++) {
          const auto* at = owed.data() + starts[i];
          if (hasPosition(i, at, owed.data() + starts[i + 1], pulse->position)) break;
        }
      }
      nextPulse = (size_t)(pulse - pulses.data());
    }
    size_t lastBucket = (size_t)last / WINDOW;
    size_t visits = 0;
    while (remaining && firstBucket <= lastBucket) {
      auto& bucket = buckets[firstBucket];
      size_t i = std::exchange(bucket, NO_LIST);
      while (i != NO_LIST) {
        auto& entry = pending[i];
        size_t following = entry.link;
        int32_t resume = entry.next;
        if (remaining && resume <= last) {
          if ((visits++ & 255) == 0) poll();
          DocsPosEnum next(*entry.state);
          PosEnum nextPositions(next);
          const int32_t* candidate = candidates.data();
          resume = next.advance(std::max(first, resume));
          while (resume <= last) {
            candidate = screaming::gallopLowerBound(candidate, end, resume);
            if (*candidate != resume) {
              resume = next.advance(*candidate);
              continue;
            }
            size_t c = (size_t)(candidate++ - candidates.data());
            size_t begin = starts[c], past = starts[c + 1];
            if ((!frequencies && counts[c] == 0) || (frequencies && (size_t)counts[c] < past - begin)) {
              nextPositions.startPositions();
              const auto* at = owed.data() + begin;
              const auto* pastPositions = owed.data() + past;
              for (int32_t p = 0, n = next.termFreq(); p < n; p++) {
                int32_t wanted = nextPositions.nextPosition();
                if (hasPosition(c, at, pastPositions, wanted) || at == pastPositions) break;
              }
            }
            if (candidate == end) {
              resume = next.next();
              break;
            }
            resume = next.advance(*candidate);
          }
        }
        if (resume != END) schedule(i, resume);
        i = following;
      }
      // Lists ahead of the last candidate can still be in this bucket.
      if (firstBucket == lastBucket || bucket != NO_LIST) break;
      firstBucket++;
    }
    for (size_t i = 0; i < candidates.size(); i++) {
      if (counts[i]) emit(candidates[i], counts[i]);
    }
  }
};

class PairScorer final : public WindowScorer<PairScorer, Query::Scorer> {
  friend class WindowScorer<PairScorer, Query::Scorer>;

  PhraseWindow& phrase;
  const Similarity::BM25Scorer* bm25;
  const NormsReader* norms;
  std::span<float> scores;
  ImpactsIndex impacts;
  float floor = 0.0f;
  int32_t impactGroup = -1;

  int32_t norm(int32_t doc) const { return norms ? norms->value(doc) : 0; }

  void fillWindow(int32_t from, int32_t to) {
    startWindow(from, to);
    if (floor > 0 && !impacts.empty()) {
      int64_t skipped = 0;
      auto block = impacts.firstCompetitiveTarget(from, floor, skipped, impactGroup);
      impactGroup = block.group;
      if (block.doc >= windowEnd) {
        nextWindowTarget = block.doc;
        return;
      }
      from = block.doc;
      // Keep the verifier's full window. Inside it, term frequency and
      // the actual length reject candidates before their positions are read.
    }
    phrase.clear();
    nextWindowTarget = std::max(windowEnd, phrase.collect(from, windowEnd,
        [&](int32_t doc, int32_t tf) { return floor == 0 || bm25->score((float)tf, norm(doc)) >= floor; }));
    phrase.verify([&](int32_t doc, int32_t tf) {
      int32_t bit = doc - windowStart;
      windowBits[(size_t)(bit >> 6)] |= 1ULL << (bit & 63);
      if (bm25) scores[(size_t)bit] = bm25->score((float)tf, norm(doc));
    });
  }

public:
  PairScorer(MemPool& pool, int32_t maxDoc, PhraseWindow& phrase,
             const Similarity::BM25Scorer* bm25, const NormsReader* norms, bool prunes)
    : WindowScorer(pool.make_span<uint64_t>(WINDOW_WORDS), maxDoc),
      phrase(phrase), bm25(bm25), norms(norms), scores(bm25 ? pool.make_span<float>(WINDOW) : std::span<float>{}) {
    if (bm25 && prunes) impacts.build(pool, phrase.leadingDocs(), *bm25, 1.0f, true);
  }

  float score() override { return bm25 ? scores[(size_t)(docid - windowStart)] : 0.0f; }
  void setMinCompetitiveScore(float score) override { if (!impacts.empty()) floor = score; }
  float getMaxScore(int32_t) override {
    return impacts.empty() ? Query::Scorer::getMaxScore(0) : impacts.globalMaxImpact();
  }
};

class PairWeight final : public Query::Weight {
  CachedFieldInfo& field;
  std::span<const std::string_view> terms;
  std::span<const int32_t> positions;
  std::string_view prefix;
  BegunSplit plan;
  std::span<CachedTermInfo*> literals;
  const Similarity::BM25Scorer* sim = nullptr;
  const Similarity::BM25Scorer* normFree = nullptr;

  int64_t cost(IndexReader::Segment& segment) const {
    int64_t upper = plan.upper[(size_t)segment.ord];
    for (auto* term : literals) upper = std::min(upper, term ? (int64_t)term->docFreq(segment.ord) : 0);
    return upper;
  }

  class Supplier final : public Query::ScorerSupplier {
    PairWeight& weight;
    IndexReader::Segment& segment;

    class Plan final : public Query::ScorerPlan {
      const Supplier& supplier;

      Query::Scorer* buildScorer(MemPool& target) override {
        return supplier.weight.createScorer(target, supplier.segment);
      }

    public:
      Plan(const Supplier& supplier, const Query::PlanContext& context, Query::ScorerShape shape, int64_t docs)
        : Query::ScorerPlan(context, shape, docs), supplier(supplier) {}
    };

  public:
    Supplier(PairWeight& weight, IndexReader::Segment& segment) : weight(weight), segment(segment) {}
    int64_t cost() override { return weight.cost(segment); }
    Query::ScorerShape describeScorer(const Query::PlanContext& context) const override {
      return {
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = Query::ReportedTwoPhase::NO,
          .windowFillClause = Query::ClauseShape::DIRECT,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
          .membershipConsumption = context.membershipConsumption == Query::MembershipConsumption::CANDIDATES
              ? Query::MembershipConsumption::CANDIDATES : Query::MembershipConsumption::WINDOWS,
          .competitiveFloorPays = weight.allowsPruning() && weight.needsScores(),
      };
    }

    Query::ScorerPlan* resolve(MemPool& pool, const Query::PlanContext& context) override {
      return pool.make<Plan>(*this, context, describeScorer(context), cost());
    }
  };

public:
  PairWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
      std::span<const std::string_view> terms, std::span<const int32_t> positions,
      std::string_view prefix, BegunSplit plan, bool quote, int32_t flags = 0, float multiplier = 1.0f,
      int64_t prefixDocFreq = 0)
    : Query::Weight(context, owner, flags),
      field(field), terms(terms), positions(positions), prefix(prefix), plan(plan) {
    if (!needsScores()) traits |= IS_CONSTANT_SCORING;
    if (!quote) return;
    literals = context.pool.make_span<CachedTermInfo*>(terms.size());
    Similarity similarity(field.bm25);
    double idf = 0;
    for (size_t i = 0; i < terms.size(); i++) {
      literals[i] = context.getDeferredTermInfo(owner, field, terms[i],
          TERM_STATS | TERM_DOCS | TERM_POSITIONS | (needsScores() ? FIELD_NORMS : 0));
      if (auto* term = literals[i]) idf += similarity.idf(field.fieldStats, term->termStats);
    }
    if (!needsScores()) return;
    idf += similarity.idf(field.fieldStats, {.docFreq = std::min(prefixDocFreq, field.fieldStats.docsWithField)});
    sim = context.pool.make<Similarity::BM25Scorer>(similarity.getScorer(multiplier, field.fieldStats, (float)idf));
    normFree = context.pool.make<Similarity::BM25Scorer>(similarity.getNormFreeScorer(multiplier, (float)idf));
  }

  DocSet* exact(IndexReader::Segment& segment) const {
    return plan.exact.empty() ? nullptr : plan.exact[(size_t)segment.ord];
  }

  Query::Scorer* createScorerImpl(MemPool& pool, IndexReader::Segment& segment) override {
    if (auto* set = exact(segment)) return QueryPrep::createDocSetScorer(pool, set, segment);
    if (cost(segment) == 0) return nullptr;
    const auto* record = field.segInfos.at(segment);
    if (!record || !FieldType::hasPositions(record->flags)) return nullptr;
    boost::container::small_vector<const State*, 8> states;
    State first;
    if (literals.empty()) {
      MemPool scratch;
      TermsEnum termsEnum(scratch, segment.postingsReader(), *record);
      if (!termsEnum.seek(terms.front())) return nullptr;
      first = termsEnum.postingsState();
      states.push_back(&first);
    } else {
      for (auto* literal : literals) {
        auto state = literal->boundPostings((size_t)segment.ord);
        if (!state || !*state) return nullptr;
        states.push_back(*state);
      }
    }
    auto* phrase = pool.make<PhraseWindow>(pool, segment, *record, std::span<const State* const>(states),
                                          positions, prefix, needsScores());
    bool hasNorms = sim && !CachedFieldInfo::normFree(*record);
    auto* norms = hasNorms ? pool.make<NormsReader>(segment.postingsReader(), *record) : nullptr;
    return pool.make<PairScorer>(pool, segment.maxDoc(), *phrase, hasNorms ? sim : normFree, norms, allowsPruning());
  }

  Query::CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
    return Query::countBound(segment, domain, cost(segment));
  }

  Query::ScorerSupplier* scorerSupplierImpl(MemPool& pool, IndexReader::Segment& segment,
                                           Query::SupplierExecutionMode) override {
    if (auto* set = exact(segment)) return pool.make<QueryPrep::DocSetSupplier>(set, segment);
    if (cost(segment) == 0) return nullptr;
    return pool.make<Supplier>(*this, segment);
  }
};

}  // namespace

std::unique_ptr<DocSet> PrefixPair::read(IndexReader::Segment& segment, const DecodedFieldRecord& field,
    std::string_view left, std::string_view right, std::span<const Range> ranges) {
  DocSetBuilder result(segment.maxDoc());
  MemPool pool;
  TermsEnum terms(pool, segment.postingsReader(), field);
  if (ranges.empty() || !terms.seek(left)) return result.build();
  auto state = terms.postingsState();
  std::array states{(const State*)&state};
  const std::array<int32_t, 2> positions{0, 1};
  PhraseWindow phrase(pool, segment, field, states, positions, right, false);
  // The sample hands us one leading postings block in each range. Group
  // disjoint blocks without retaining more positions than one window holds.
  constexpr size_t blocks = WINDOW / Postings::DOCS_BLOCK_SIZE;
  while (!ranges.empty()) {
    auto batch = ranges.first(std::min(ranges.size(), blocks));
    phrase.clear();
    for (auto [from, to] : batch) phrase.collect(from, to, [](int32_t, int32_t) { return true; });
    phrase.verify([&](int32_t doc, int32_t) { result.add(doc); });
    ranges = ranges.subspan(batch.size());
  }
  return result.build();
}

Query::Weight* PrefixPair::weight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
    std::string_view left, std::string_view right, const BegunSplit& plan) {
  static constexpr std::array<int32_t, 2> positions{0, 1};
  auto terms = context.pool.make_span<std::string_view>(1);
  terms.front() = left;
  return context.pool.make<PairWeight>(context, owner, field, terms, positions, right, plan, false);
}

Query::Weight* PrefixPair::phraseWeight(Query::Context& context, const Query& owner, CachedFieldInfo& field,
    std::span<const std::string_view> terms, std::span<const int32_t> positions, std::string_view prefix,
    std::span<const PrefixUseStats::Segment> frequencies, int64_t prefixDocFreq, int32_t flags, float multiplier) {
  auto upper = context.pool.make_span<int32_t>(frequencies.size());
  std::ranges::transform(frequencies, upper.begin(), [](const auto& stats) { return stats.upper(); });
  return context.pool.make<PairWeight>(context, owner, field, terms, positions, prefix, BegunSplit{upper, {}},
                                        true, flags, multiplier, prefixDocFreq);
}

}  // namespace luxir
