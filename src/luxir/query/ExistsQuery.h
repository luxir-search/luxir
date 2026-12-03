// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <limits>
#include <optional>
#include <span>
#include <string_view>

#include "AllQuery.h"
#include "DocSetBulkScorer.h"
#include "Query.h"
#include "luxir/reader/DocsReader.h"
#include "CatalogPredicates.h"

namespace luxir {

// Matches documents that supplied at least one accepted value for a field.
// Presence is read directly from DecodedFieldRecord, so indexed, column-only, and
// indexed text fields with no terms share the same execution path.
class ExistsQuery final : public Query {
  std::string_view field;

public:
  bool recoverableAsPredicate() const noexcept override { return true; }

  explicit ExistsQuery(std::string_view field)
    : Query(QueryKind::EXISTS), field(field) {}

  bool equalsSameKind(const Query& other) const override {
    const auto& rhs = static_cast<const ExistsQuery&>(other);
    return field == rhs.field;
  }

  uint64_t hashImpl() const override {
    return mixHash(Query::hashImpl(), field);
  }

  std::string_view getField() const { return field; }

  MatchState mayMatch(const CatalogSummaryView& view) const override {
    return proof::existsMatch(view, field);
  }

  FilterKeyScope appendFilterKey(FilterKeyBuilder& out,
                                 const FilterKeyContext& ctx) const override {
    out.appendKind(kind);
    unused(ctx);
    out.appendString(field);
    return FilterKeyScope::SEGMENT_STABLE;
  }

  class Weight;

  Weight* createWeight(Context& context, int32_t flags,
                       float multiplier = 1.0f) override;

  class Scorer final : public Query::ConstantScorer {
    DocsReader docs;
    screaming::BitSet::Iterator iterator;

  public:
    Scorer(const DocsReader& docs, float constantScore)
        : Query::ConstantScorer(constantScore),
          docs(docs), iterator(this->docs.bitmapIterator()) {
      assert(this->docs.bitset());
    }

    [[gnu::cold]] void reset() override {
      iterator.reset();
    }

    int32_t next() override {
      return iterator.next();
    }

    int32_t advance(int32_t target) override {
      assert(docId() < target);
      return iterator.advance(target);
    }

    int32_t docId() override { return iterator.val(); }

    void fillScoredWindowBits(std::span<uint64_t> words,
                              int32_t min, int32_t max) override {
      fillWindowBits(words, min, max);
    }

    // Runs fill whole words and bitmaps copy them; the cursor ends past the
    // window, as a doc-by-doc fill would leave it.
    void fillWindowBits(std::span<uint64_t> words, int32_t min,
                        int32_t max) override {
      if (min >= max) return;
      iterator.fillWindow(words, min, max);
    }
  };

  class Weight final : public Query::Weight {
    ExistsQuery& query;
    IndexReader::FieldSegments segInfos;
    float constantScore;

    const DecodedFieldRecord* segmentInfo(IndexReader::Segment& segment) const {
      return segInfos.at((size_t)segment.ord);
    }

  public:
    Weight(Context& context, ExistsQuery& query, int32_t flags,
           float constantScore)
        : Query::Weight(context, query, flags), query(query),
          segInfos(context.topReader.field(query.getField())),
          constantScore(constantScore) {
      traits |= IS_CONSTANT_SCORING;
    }

    // Header totals include deleted docs, so a restricted segment needs iteration.
    CountShortcut countShortcutImpl(IndexReader::Segment& segment, DocSet* domain) override {
      const auto* info = segmentInfo(segment);
      return countBound(segment, domain, info ? info->docsWithField : 0,
                        CountHow::METADATA);
    }

    class Supplier final : public Query::ScorerSupplier {
      IndexReader::Segment& segment;
      const DecodedFieldRecord& fieldInfo;
      float constantScore;
      bool needsScores;
      // Opened once, on first use, for planning and the scorer alike.
      std::optional<DocsReader> docs;

      const DocsReader& docsReader() {
        if (!docs) docs.emplace(segment.postingsReader(), fieldInfo);
        return *docs;
      }

      class Plan final : public Query::ScorerPlan {
        Supplier& supplier;

      protected:
        Query::Scorer* buildScorer(MemPool& targetPool) override {
          if (supplier.fieldInfo.docsWithField
              == supplier.segment.maxDoc()) {
            return targetPool.make<AllQuery::Scorer>(
                supplier.segment, supplier.constantScore);
          }
          return targetPool.make<ExistsQuery::Scorer>(
              supplier.docsReader(), supplier.constantScore);
        }

      public:
        [[gnu::cold]] bool supportsReset() const noexcept override {
          return unscoredResetUse() && !supplier.needsScores;
        }

        Plan(Supplier& supplier,
             const Query::PlanContext& planContext,
             const Query::ScorerShape& shape, int64_t cost)
          : Query::ScorerPlan(planContext, shape, cost),
            supplier(supplier) {}
      };

    public:
      Supplier(IndexReader::Segment& segment, const DecodedFieldRecord& fieldInfo,
               float constantScore, bool needsScores)
          : segment(segment), fieldInfo(fieldInfo),
            constantScore(constantScore), needsScores(needsScores) {}

      int64_t cost() override { return fieldInfo.docsWithField; }

      MembershipWork membershipWork(int32_t maxDoc) override {
        unused(maxDoc);
        double matches = (double)cost();
        return {matches, 4 * matches, 0, 32, 64, 0, true};
      }

      Query::ScorerShape describeScorer(
          const Query::PlanContext& buildContext) const override {
        unused(buildContext);
        return {
          .matchState = Query::MatchState::NONEMPTY,
          .directKind = Query::DirectScorerKind::OTHER,
          .reportedTwoPhase = Query::ReportedTwoPhase::NO,
          .windowFillClause = fieldInfo.docsWithField == segment.maxDoc()
              ? Query::ClauseShape::DIRECT
              : Query::ClauseShape::NONE,
          .termDisjunctionClause = Query::ClauseShape::NONE,
          .termConjunctionClause = Query::ClauseShape::NONE,
          .independentTerm =
              Query::IndependentTermAccess::UNSUPPORTED,
          .docsOnly = Query::DocsOnlyAccess::UNSUPPORTED,
          .directDocSet = Query::DirectDocSetAccess::UNSUPPORTED,
        };
      }

      Query::ScorerPlan* resolve(
          MemPool& planPool,
          const Query::PlanContext& planContext) override {
        return planPool.make<Plan>(
            *this, planContext, describeScorer(planContext), cost());
      }

      BulkPlan planBulk(
          BulkUse use, const BulkScorerContext& bulkContext) override {
        if (bulkContext.requireConstantCount
            && !segment.mayHaveDeletes()) {
          return {
            BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO, nullptr, cost(),
          };
        }
        // Windows from the docs bitmap pay where it is mostly runs (a run
        // fills whole words); over arrays and bitmaps the doc-at-a-time pull
        // scorer is as fast, and a sparse field's windows are mostly empty.
        if (bulkContext.requireConstantCount || !hasRuns()
            || bulkContext.requireFilterConsumption
            || bulkContext.requireExactRankingScores) {
          return {
            BulkAnswer::NO, BulkAnswer::NO, BulkAnswer::NO,
            BulkAnswer::NO,
          };
        }
        BulkPlan plan{
          BulkAnswer::YES, BulkAnswer::YES, BulkAnswer::NO, BulkAnswer::NO,
        };
        if (!needsScores && isMembershipWindowUse(use)) {
          plan.statelessReposition = BulkAnswer::YES;
        }
        return plan;
      }

      // Whether the docs bitmap is mostly runs, from its size alone: opening it
      // to look costs more than planning should. Under 1 byte per 8 docs, no
      // set of bitmaps (8448 bytes per 64K docs) or arrays alone qualifies.
      bool hasRuns() const {
        if (fieldInfo.docsWithField == 0 || fieldInfo.docsWithField == segment.maxDoc()) return false;
        auto bitmap = fieldInfo.docsBitmap();
        return bitmap && (int64_t)bitmap.bytes * 8 < (int64_t)fieldInfo.docsWithField;
      }

      // Windows straight from the docs bitmap's containers.
      BulkScorer* buildBulk(
          MemPool& targetPool, const BulkPlan& plan) override {
        assert(plan.available == BulkAnswer::YES);
        assert(!plan.hasConstantCount());
        unused(plan);
        return targetPool.make<DocSetBulkScorer>(
            targetPool, *docsReader().bitset(), segment.maxDoc(), constantScore);
      }
    };

    Query::ScorerSupplier* scorerSupplierImpl(
        MemPool& targetPool, IndexReader::Segment& segment,
        Query::SupplierExecutionMode executionMode) override {
      unused(executionMode);
      const DecodedFieldRecord* info = segmentInfo(segment);
      if (!info) return nullptr;
      return targetPool.make<Supplier>(segment, *info, constantScore, needsScores());
    }

    Query::Scorer* createScorerImpl(
        MemPool& targetPool, IndexReader::Segment& segment) override {
      Query::ScorerSupplier* supplier = scorerSupplier(targetPool, segment);
      if (supplier == nullptr) return nullptr;
      Query::Demand demand = Query::Demand::fromLeadCost(
          std::numeric_limits<int64_t>::max());
      return supplier->resolve(
          targetPool, supplier->makePlanContext(demand))->build(targetPool);
    }

  };
};

static_assert(std::is_trivially_destructible_v<ExistsQuery::Weight>);
static_assert(std::is_trivially_destructible_v<ExistsQuery::Scorer>);

} // namespace luxir
