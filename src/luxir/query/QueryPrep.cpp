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
  int32_t parts = maxDoc / segmentPartDocs;
  // The step is rounded up, which can leave the last parts empty. Without them it is the same.
  int32_t step = segmentPartRange(maxDoc, parts, parts - 1, parts).second;
  parts = 1 + (maxDoc - 1) / step;
  return parts < 3 ? 1 : parts;
}

int32_t countParts(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                   bool pull, DocSet* filter) {
  int32_t maxDoc = segment.maxDoc();
  int32_t parts = segmentParts(tg, maxDoc);
  if (parts == 1 || weight == nullptr || cost <= DocSetBuilder::arrayLimitFor(maxDoc)
      || segment.segmentCore().hasCachedBaseImages() || !weight->canShareSegment(segment)) return 1;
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
  SegmentShare sharing;
  std::optional<int64_t> countBeforeFork = std::nullopt;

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

  size_t range(size_t begin, size_t end) {
    run(own, begin, end, builder);
    return begin;
  }

  auto stream(FanoutClaim claim) {
    auto task = [this, claim] {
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
        Signal::emit("countOwnerStart");
        count(own);
      } else {
        Signal::emit("countStreamClaimed");
        auto guard = MemPool::threadLocalPoolGuard();
        auto counter = reopen(guard.pool());
        fanoutCountStreamsOpened.fetch_add(1, std::memory_order_relaxed);
        count(counter);
      }
    };
    if (claim.index() == 0) {
      if (!sharing.start(weight)) return std::optional<decltype(task)>();
      if (builder) {
        countBeforeFork = total.load(std::memory_order_relaxed);
        builder->beginRanges();
      }
    }
    return std::optional(std::move(task));
  }
};

}

int64_t countMatches(FanoutScope* tg, Query::Weight* weight, IndexReader::Segment& segment, int64_t cost,
                     MatchCounter own, DocSet* filter, DocSetBuilder* builder,
                     const Query::ScorerSupplier::BulkScorerContext& context) {
  // A helper must open every supplier it consumes in its own pool.
  int32_t parts = context.filterSuppliers.empty()
      ? countParts(tg, weight, segment, cost, own.scorer != nullptr, filter) : 1;
  if (parts == 1) {
    return own.bulk ? countMatchesWindowed(own.bulk, filter, builder, segment.maxDoc())
        : countMatchesInRange(own.scorer, filter, 0, segment.maxDoc(), builder);
  }
  std::atomic<int64_t> total{0};
  CountParts makeTask{*weight, segment, own, filter, builder, context, parts, total, SegmentShare(segment)};
  // What a share spends on a scorer of its own, in documents.
  constexpr uint64_t REOPEN_DOCS = 1 << 14;
  runSegmentParts(*tg, parts, FanoutKind::EXHAUSTIVE, {(uint64_t)segmentPartDocs, REOPEN_DOCS}, makeTask);
  int64_t count = total.load(std::memory_order_relaxed);
  if (makeTask.countBeforeFork) builder->finishRanges((int32_t)(count - *makeTask.countBeforeFork));
  return count;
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
