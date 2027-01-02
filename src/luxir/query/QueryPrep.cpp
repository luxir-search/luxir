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

int32_t segmentParts(const FanoutScope* tg, int32_t maxDoc) {
  if (!fanoutCallerStartsAtBack(tg) || maxDoc / 3 < segmentPartDocs) return 1;
  return maxDoc / segmentPartDocs;
}

int32_t countParts(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                   bool pull, DocSet* filter) {
  int32_t maxDoc = segment.maxDoc();
  int32_t parts = segmentParts(tg, maxDoc);
  if (parts == 1 || weight == nullptr
      || cost <= DocSetBuilder::arrayLimitFor(maxDoc) || !weight->reopensCheaply()) return 1;
  // A selective filter leads a pull; ranges would verify what it rejects.
  if (pull && filter && filter->card() < maxDoc / 2) return 1;
  return parts;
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
  std::atomic<int64_t>& total;

  void run(MatchCounter& counter, size_t first, size_t last, DocSetBuilder* out) const {
    auto [begin, end] = segmentPartRange(segment.maxDoc(), parts, first, last);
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

  void range(size_t begin, size_t end) {
    if (!builder) return run(own, begin, end, nullptr);
    auto out = DocSetBuilder::range(*builder);
    run(own, begin, end, &out);
  }

  auto stream(FanoutClaim claim) {
    return [this, claim] {
      auto child = claim();
      if (!child) return;
      auto count = [&](MatchCounter& counter) {
        std::optional<DocSetBuilder> out;
        if (builder) out.emplace(DocSetBuilder::range(*builder));
        do {
          run(counter, *child, *child + 1, out ? &*out : nullptr);
          child = claim();
        } while (child);
      };
      if (claim.index() == 0) {
        count(own);
      } else {
        auto guard = MemPool::threadLocalPoolGuard();
        auto counter = reopen(guard.pool());
        fanoutCountStreamsOpened.fetch_add(1, std::memory_order_relaxed);
        count(counter);
      }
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
  CountParts makeTask{*weight, segment, own, filter, builder, context, parts, total};
  // What a share spends on a scorer of its own, in documents.
  constexpr uint64_t REOPEN_DOCS = 1 << 14;
  runSegmentParts(*tg, parts, FanoutKind::EXHAUSTIVE, {(uint64_t)segmentPartDocs, REOPEN_DOCS}, makeTask);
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
