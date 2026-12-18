// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/PhraseQuery.h"

#include <unordered_map>

#include "luxir/analysis/TextTokenWalk.h"
#include "luxir/reader/SourceReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/util/proto.h"

namespace luxir {

namespace {

class ListPositionCursor {
  std::span<const int32_t> values;
  int64_t next = 0;
  int32_t current = -1;

public:
  explicit ListPositionCursor(std::span<const int32_t> values = {}) : values(values) {}

  int32_t nextPosition() {
    return current = next < (int64_t)values.size() ? values[(size_t)next++] : PostingsReader::END;
  }

  int32_t advancePosition(int32_t target) {
    if (current >= target) return current;
    next = screaming::gallopLowerBound(next, (int64_t)values.size(), target,
                                     [&](int64_t i) { return values[(size_t)i]; });
    return nextPosition();
  }
};

// Each slot owns a cursor. Repeated terms share the immutable list and use
// the indexed sloppy matcher's collision checks.
struct StoredPhrasePositions {
  struct Group { std::vector<int32_t> slots; };
  std::span<const int32_t> positions;
  std::vector<int32_t> ordinals;
  std::vector<int32_t> slotGroup;
  std::vector<Group> groups;
  // Stored verification has one term per slot, so no slots overlap.
  std::span<const int32_t> overlapGroup;
  std::span<const std::span<int32_t>> overlaps;
  std::vector<ListPositionCursor> cursors;
  std::vector<ListPositionCursor*> slotPosEnums;

  explicit StoredPhrasePositions(std::span<const int32_t> positions)
    : positions(positions), ordinals(positions.size()), slotGroup(positions.size(), -1),
      cursors(positions.size()), slotPosEnums(positions.size()) {
    for (size_t i = 0; i < positions.size(); ++i) {
      ordinals[i] = (int32_t)i;
      slotPosEnums[i] = &cursors[i];
    }
  }

  int32_t repeatSlotFirst(int32_t slot) { return repeatSlotNext(slot); }
  int32_t repeatSlotNext(int32_t slot) { return cursors[(size_t)slot].nextPosition(); }
};

class StoredPhraseVerifier {
  StoredFieldsReader reader;
  const PhraseQuery::StoredSource& source;
  int32_t fid;
  std::unique_ptr<TokenChain> chain;
  std::unordered_map<std::string_view, size_t> termOrdinals;
  std::vector<std::vector<int32_t>> termPositions;
  std::vector<size_t> slotTerms;
  StoredPhrasePositions slots;
  PhraseQuery::ExactMatcher exact{0};
  PhraseQuery::SloppyMatcher sloppy;
  std::vector<int32_t> actual;
  std::vector<int64_t> rebased;
  struct SourceFallback {
    SourceReader& reader;
    SourceReader::Cursor cursor;
    SourceReader::Fields fields;

    explicit SourceFallback(SourceReader& reader) : reader(reader) {}
  };
  std::optional<SourceFallback> fallback;

public:
  StoredPhraseVerifier(const PhraseQuery& query, const PhraseQuery::StoredSource& source,
                       IndexReader::Segment& segment, const DecodedFieldRecord& resource, int32_t fid)
    : reader(segment.postingsReader(), resource, StoredFieldsReader::Access::STREAM_CHUNKS),
      source(source), fid(fid), chain(source.type.analyzer_->createChain()),
      slots(query.getPositions()), sloppy(query.getSlop()) {
    if (reader.sourceBacked(fid) && segment.source()) fallback.emplace(*segment.source());
    auto terms = query.getTerms();
    slotTerms.reserve(terms.size());
    std::vector<StoredPhrasePositions::Group> byTerm;
    for (size_t i = 0; i < terms.size(); ++i) {
      auto [it, inserted] = termOrdinals.try_emplace(terms[i], termOrdinals.size());
      if (inserted) byTerm.emplace_back();
      size_t term = it->second;
      slotTerms.push_back(term);
      byTerm[term].slots.push_back((int32_t)i);
    }
    termPositions.resize(termOrdinals.size());
    exact.init(slots);
    if (query.getSlop() > 0) {
      for (auto& group : byTerm) {
        if (group.slots.size() < 2) continue;
        for (int32_t slot : group.slots) slots.slotGroup[(size_t)slot] = (int32_t)slots.groups.size();
        slots.groups.push_back(std::move(group));
      }
      actual.resize(terms.size());
      rebased.resize(terms.size());
      sloppy.init(actual, rebased);
    }
  }

  bool matches(int32_t doc) {
    for (auto& positions : termPositions) positions.clear();
    TextTokenWalk walk;
    auto analyze = [&](std::span<const std::string_view> values) {
      for (auto value : values) {
        walk.value(*chain, value, source.type.longTerms, source.field,
                   [&](std::string_view term, int32_t pos) {
          auto found = termOrdinals.find(term);
          if (found == termOrdinals.end()) return;
          auto& positions = termPositions[found->second];
          if (positions.empty() || positions.back() != pos) positions.push_back(pos);
        });
      }
    };
    try {
      if (!reader.readFieldById(doc, fid, analyze) && fallback) {
        source::Record record;
        auto status = fallback->reader.fetch(doc, fallback->cursor, record);
        if (status == SourceReader::Status::UNREADABLE) {
          throw std::runtime_error(std::format("stored field {} of doc {} may live in unreadable source {}",
                                              source.field, doc, fallback->reader.name()));
        }
        if (status == SourceReader::Status::OK && fallback->fields.parse(record)) {
          fallback->fields.values(source.field, analyze);
        }
      }
    } catch (const DocumentError&) {
      // A value rejected by the analyzer cannot supply a verified match.
      return false;
    }
    for (size_t i = 0; i < slotTerms.size(); ++i) {
      const auto& positions = termPositions[slotTerms[i]];
      if (positions.empty()) return false;
      slots.cursors[i] = ListPositionCursor(positions);
    }
    return actual.empty() ? exact.firstPositionMatch(slots) : sloppy.firstPositionMatch(slots);
  }
};

// Approximation: the conjunction's matches. Verification: the stored
// source. Iteration, scores and score bounds come from the conjunction;
// bounds stay valid because verification only removes docs.
class VerifiedPhraseScorer final : public Query::Scorer {
  Query::Scorer* child;
  StoredPhraseVerifier* verifier;
  int32_t checkedDoc = -1;
  bool checkedMatch = false;

  bool verify(int32_t doc) {
    if (doc == checkedDoc) return checkedMatch;
    checkedDoc = doc;
    checkedMatch = doc != PostingsReader::END && verifier->matches(doc);
    return checkedMatch;
  }

  int32_t nextVerified(int32_t doc) {
    while (doc != PostingsReader::END && !verify(doc)) doc = child->next();
    return doc;
  }

public:
  VerifiedPhraseScorer(Query::Scorer* child, StoredPhraseVerifier* verifier) : child(child), verifier(verifier) {}

  int32_t next() override { return nextVerified(child->next()); }
  int32_t advance(int32_t target) override { return nextVerified(child->advance(target)); }
  int32_t docId() override { return child->docId(); }

  int32_t approximationNext() override { return child->next(); }
  int32_t approximationAdvance(int32_t target) override { return child->advance(target); }
  int32_t approximationDocId() override { return child->docId(); }
  bool matches() override { return verify(child->docId()); }
  // A stored read and analysis are much more expensive than postings checks.
  float matchCost() override { return child->matchCost() + 1000.0f; }

  int32_t advanceWindow(int32_t min, int32_t max) override {
    if (min >= max) return max;
    int32_t doc = child->advanceWindow(min, max);
    while (doc < max) {
      if (verify(doc)) return doc;
      doc = child->advanceWindow(doc + 1, max);
    }
    return doc;
  }

  int32_t advanceApproximationWindow(int32_t min, int32_t max) override {
    return child->advanceWindow(min, max);
  }

  [[gnu::cold]] void prepareMembership() override { child->prepareMembership(); }

  [[gnu::cold]] void reset() override {
    child->reset();
    checkedDoc = -1;
    checkedMatch = false;
  }

  float score() override { return child->score(); }
  void setMinCompetitiveScore(float minScore) override { child->setMinCompetitiveScore(minScore); }
  float getMaxScore(int32_t upTo) override { return child->getMaxScore(upTo); }
  float refineMaxScore(int32_t upTo) override { return child->refineMaxScore(upTo); }
  ScoreBounds getScoreBounds(int32_t upTo) override { return child->getScoreBounds(upTo); }
  ScoreBounds refineScoreBounds(int32_t upTo) override { return child->refineScoreBounds(upTo); }
  int32_t advanceShallow(int32_t target) override { return child->advanceShallow(target); }
};

class VerifiedPhraseSupplier final : public Query::ScorerSupplier {
  Query::ScorerSupplier* childSupplier;
  const PhraseQuery& query;
  const PhraseQuery::StoredSource& source;
  IndexReader::Segment& segment;
  const DecodedFieldRecord& resource;
  int32_t fid;
  google::protobuf::Arena& arena;

  static Query::ScorerShape wrappedShape(const Query::ScorerShape& child) {
    return {
      .matchState = child.matchState,
      .directKind = Query::DirectScorerKind::OTHER,
      .reportedTwoPhase = Query::ReportedTwoPhase::YES,
      .windowFillClause = Query::ClauseShape::NONE,
      .termDisjunctionClause = Query::ClauseShape::NONE,
      .termConjunctionClause = Query::ClauseShape::NONE,
      .independentTerm = Query::IndependentTermAccess::UNSUPPORTED,
      .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
      .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
    };
  }

  class Plan final : public Query::ScorerPlan {
    Query::ScorerPlan* childPlan;
    VerifiedPhraseSupplier& supplier;

  protected:
    Query::Scorer* buildScorer(MemPool& targetPool) override {
      Query::Scorer* childScorer = childPlan->build(targetPool);
      if (childScorer == nullptr) return nullptr;
      auto* verifier = luxir::arenaCreate<StoredPhraseVerifier>(
          supplier.arena, supplier.query, supplier.source, supplier.segment, supplier.resource, supplier.fid);
      return targetPool.make<VerifiedPhraseScorer>(childScorer, verifier);
    }

  public:
    [[gnu::cold]] bool supportsReset() const noexcept override {
      return childPlan->supportsReset();
    }

    Plan(const Query::PlanContext& planContext, const Query::ScorerShape& shape,
         int64_t cost, Query::ScorerPlan* childPlan, VerifiedPhraseSupplier& supplier)
      : Query::ScorerPlan(planContext, shape, cost),
        childPlan(childPlan), supplier(supplier) {}
  };

public:
  VerifiedPhraseSupplier(Query::ScorerSupplier* childSupplier, const PhraseQuery& query,
                         const PhraseQuery::StoredSource& source, IndexReader::Segment& segment,
                         const DecodedFieldRecord& resource, int32_t fid, google::protobuf::Arena& arena)
    : childSupplier(childSupplier), query(query), source(source), segment(segment),
      resource(resource), fid(fid), arena(arena) {}

  int64_t cost() override { return childSupplier->cost(); }

  Query::ScorerShape describeScorer(const Query::PlanContext& buildContext) const override {
    return wrappedShape(childSupplier->describeScorer(buildContext));
  }

  Query::UnresolvedSupplierCause unresolvedScorerCause(
      const Query::PlanContext& buildContext) const override {
    return childSupplier->unresolvedScorerCause(buildContext);
  }

  bool fillExpansionMemo(const Query::PlanContext& buildContext) override {
    return childSupplier->fillExpansionMemo(buildContext);
  }

  Query::ScorerPlan* resolve(MemPool& planPool, const Query::PlanContext& planContext) override {
    Query::ScorerPlan* childPlan = childSupplier->resolve(planPool, planContext);
    assert(childPlan != nullptr);
    return planPool.make<Plan>(planContext, wrappedShape(childPlan->shape()),
                               childPlan->cost(), childPlan, *this);
  }

  Query::PlanContext makePlanContext(const Query::Demand& demand) const override {
    return childSupplier->makePlanContext(demand);
  }
};


} // namespace

Query::ScorerSupplier* PhraseQuery::Weight::storedSupplier(
    MemPool& targetPool, IndexReader::Segment& segment, Query::SupplierExecutionMode executionMode) {
  auto* child = storedWeight->scorerSupplier(targetPool, segment, executionMode);
  if (!child) return nullptr;
  const auto& source = *query.storedSource;
  auto& reader = segment.postingsReader();
  const auto* resource = reader.fieldInfo(source.resource);
  if (!resource || !resource->stored()) return nullptr;
  int32_t fid = reader.openStoredMetadata(*resource)->fieldId(source.field);
  if (fid < 0) return nullptr;
  return targetPool.make<VerifiedPhraseSupplier>(child, query, source, segment, *resource, fid, *arena);
}

} // namespace luxir
