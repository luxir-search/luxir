// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/QueryPrep.h"
#include "luxir/search/Collector.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/thread.h"

namespace luxir::QueryPrep {

int64_t countSegment(MemPool& pool, Query::ScorerSupplier* supplier,
                     DocSet* domain, int32_t maxDoc, const CountSplit* split) {
  if (supplier == nullptr) {
    skipCount(SkipStats::scalarCountConstants);
    return 0;
  }
  return countSegment(pool, *supplier, supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {}), domain, maxDoc,
                      nullptr, split);
}

int64_t countSegment(MemPool& pool, Query::ScorerSupplier& supplier, const Query::ScorerSupplier::BulkPlan& plan,
                     DocSet* domain, int32_t maxDoc, DocSetBuilder* builder, const CountSplit* split) {
  if (plan.available == Query::ScorerSupplier::BulkAnswer::YES) {
    if (plan.hasConstantCount()) {
      if (domain == nullptr && builder == nullptr) {
        skipCount(SkipStats::scalarCountConstants);
        return plan.constantCount;
      }
    } else if (auto* bulk = supplier.buildBulk(pool, plan)) {
      skipCount(SkipStats::scalarCountWindows);
      return split ? countMatches(split->tg, &split->weight, split->segment, supplier.cost(), {.bulk = bulk}, domain,
                                  builder)
          : countMatchesWindowed(bulk, domain, builder, maxDoc);
    }
  } else {
    supplier.recordBulkPlanCommitment(Query::ExecutionUse::COUNT_WINDOWS, {}, plan);
  }
  skipCount(SkipStats::scalarCountPulls);
  auto demand = Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max());
  auto* pull = supplier.resolve(pool, supplier.makePlanContext(demand));
  auto* scorer = pull->build(pool);
  if (!scorer) return 0;
  return split ? countMatches(split->tg, &split->weight, split->segment, supplier.cost(), {.scorer = scorer}, domain,
                              builder)
      : countMatchesInRange(scorer, domain, 0, maxDoc, builder);
}

int32_t countParts(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                   bool pull, DocSet* filter) {
  int32_t maxDoc = segment.maxDoc();
  if (weight == nullptr || !fanoutCallerStartsAtBack(tg) || maxDoc / 3 < segmentPartDocs
      || cost <= DocSetBuilder::arrayLimitFor(maxDoc) || !weight->reopensCheaply()) return 1;
  // A selective filter leads a pull; ranges would verify what it rejects.
  if (pull && filter && filter->card() < maxDoc / 2) return 1;
  return maxDoc / segmentPartDocs;
}

namespace {

struct CountParts {
  Query::Weight& weight;
  IndexReader::Segment& segment;
  MatchCounter own;
  DocSet* filter;
  DocSetBuilder* builder;
  const Query::ScorerSupplier::BulkScorerContext& context;
  int32_t parts;
  FanoutScope& scope;
  std::atomic<int64_t>& total;

  // Parts are listed last first: the caller starts at the last child, and
  // every thread then reads its scorer forward.
  void run(MatchCounter& counter, size_t child, DocSetBuilder* out) const {
    auto [begin, end] = DomainPart{(int32_t)(parts - 1 - child), parts}.docs(segment.maxDoc());
    int64_t count = counter.bulk ? countMatchesInRange(counter.bulk, filter, begin, end, out)
        : countMatchesInRange(counter.scorer, filter, begin, end, out);
    total.fetch_add(count, std::memory_order_relaxed);
  }

  MatchCounter reopen(MemPool& pool) const {
    auto* supplier = weight.scorerSupplier(pool, segment);
    if (supplier == nullptr) throw std::logic_error("a query matched nothing when reopened");
    if (own.bulk) {
      auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, context);
      if (plan.available == Query::ScorerSupplier::BulkAnswer::YES && !plan.hasConstantCount()) {
        if (auto* bulk = supplier->buildBulk(pool, plan)) return {.bulk = bulk};
      }
    }
    auto demand = Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max());
    auto* scorer = supplier->resolve(pool, supplier->makePlanContext(demand))->build(pool);
    if (scorer == nullptr) throw std::logic_error("a query matched nothing when reopened");
    return {.scorer = scorer};
  }

  auto operator()(size_t child) {
    return [this, child] {
      if (!builder) return run(own, child, nullptr);
      auto out = DocSetBuilder::range(*builder);
      run(own, child, &out);
    };
  }

  auto share(size_t begin, size_t end) {
    return [*this, begin, end] {
      auto guard = MemPool::threadLocalPoolGuard();
      auto counter = reopen(guard.pool());
      std::optional<DocSetBuilder> out;
      if (builder) out.emplace(DocSetBuilder::range(*builder));
      for (size_t child = end; child-- > begin && !scope.canceled();) run(counter, child, out ? &*out : nullptr);
    };
  }
};

}

int64_t countMatches(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                     MatchCounter own, DocSet* filter, DocSetBuilder* builder,
                     const Query::ScorerSupplier::BulkScorerContext& context) {
  int32_t parts = countParts(tg, weight, segment, cost, own.scorer != nullptr, filter);
  if (parts == 1) {
    return own.bulk ? countMatchesWindowed(own.bulk, filter, builder, segment.maxDoc())
        : countMatchesInRange(own.scorer, filter, 0, segment.maxDoc(), builder);
  }
  if (builder) builder->beginRanges();
  std::atomic<int64_t> total{0};
  FanoutScope scope = tg->child();
  CountParts makeTask{*weight, segment, own, filter, builder, context, parts, scope, total};
  // What a share spends on a scorer of its own, in documents.
  constexpr uint64_t REOPEN_DOCS = 1 << 14;
  task_group_fanout(&scope, (size_t)parts, FanoutKind::EXHAUSTIVE,
      [](size_t) { return FanoutSize{(uint64_t)segmentPartDocs, REOPEN_DOCS}; }, makeTask);
  scope.join();
  // If the enclosing task was cancelled, ranges were dropped and join() did not
  // throw. Callers remember the total, so a partial one must not be returned.
  pollReadRequest();
  if (builder) builder->finishRanges((int32_t)total.load());
  return total;
}

DocSet* populateRawFilter(Query::Weight& weight, Query::Weight::PreparedWeight* prepared,
                          IndexReader::Segment& segment, FilterCache::Use& use,
                          FilterCache::Probe& probe) {
  using Kind = FilterCache::Probe::Kind;
  assert(probe.kind() != Kind::HIT);

  size_t ord = (size_t)segment.ord;
  if (probe.kind() == Kind::BUILD) {
    auto buildStart = std::chrono::steady_clock::now();
    auto raw = materializeRawFilter(weight, prepared, segment);
    use.publishRawByproduct(ord, probe, std::move(raw), elapsedBuildNanos(buildStart));
    return use.rawDocSet(ord);
  }

  return use.adoptOwnedRaw(ord, probe, materializeRawFilter(weight, prepared, segment));
}

}  // namespace luxir::QueryPrep
