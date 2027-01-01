// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cstdlib>
#include <cstring>
#include <format>
#include <mutex>
#include <optional>
#include <ranges>
#include <string_view>
#include <variant>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include "FacetEmit.h"
#include "FacetExecution.h"
#include "FacetKeyWalk.h"
#include "FacetOp.h"
#include "SkinnyCounter.h"
#include "luxir/query/FirstFoundQuery.h"
#include "luxir/query/MultiTermQuery.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/SimpleQueryInput.h"
#include "luxir/search/SearchOverrides.h"
#include "SpanCounter.h"
#include "FieldFacetPlanning.h"
#include "StrFacetReplay.h"
#include "luxir/util/SegmentMergeDriver.h"
#include "luxir/util/log.h"

namespace luxir {

// `out` takes add(ord, count) per counted ord and reports size(), the number
// added so far.
template<typename Counter, typename Sink>
inline void collectSparseCounts(
    Counter& counter, int64_t min, int64_t limit, Sink& out,
    bool allowEarlyStop = true) {
  // Overflowed ords are guaranteed to outrank every non-overflowed ord. Fold
  // their low bits first and clear those slots so a later scan cannot count
  // them twice.
  counter.foldOverflow([&](int64_t ord, int64_t total) {
    if (total >= min) {
      out.add(ord, total);
    }
  });

  bool sortingByCountDesc = true;  // FUTURE
  if (allowEarlyStop && sortingByCountDesc && limit != -1
      && (int64_t)out.size() >= limit) {
    // The top-K is already in hand, so release the potentially large sparse
    // table instead of scanning it.
    counter.releaseStorage();
    return;
  }

  counter.forEachCount([&](int64_t ord, int64_t count) {
    if (count >= min) {
      out.add(ord, count);
    }
  });
}

//
// expected vals = domain cardinality * field sparseness
//   field sparseness = docsWithField / maxDoc
//   TODO: for a multi-valued field, use total number of values in the field instead of numbe of docs with the field.
// 1) If expected vals is <<< unique vals: use hashmap for collector, collect global ords
//    Size for hashmap entry would be 16 bytes.  So we might break even (vs #2) if expected vals
//    is 32 times smaller than unique vals.  But #2 is also expected to have a performance advantage,
//    so maybe change the threshold to 64 times smaller.
// 2) If expected vals is << unique vals: use a skinny counter (vector of uint8_t + map for overflow)
//    if expected vals is still smaller than unique vals, we wouldn't expect many repeats and can
//    collect global ords.
// 3) if expected vals is >>> unique vals: collect segment level ords in a vector, then convert into global ord vector.
//    idea: if unique vals is large, we *could* use a separate skinny counter, and convert to global ords on bucket overflow.
//    but if unique vals is small enough it's not worth bothering?  Unless maybe if there is already a skinny counter
//    on the mergable data?
//
// Q: Is there a way to get a sense of the domain size *before* we do the facet?  One issue is that the smallest
//    segments will likely finish first, and we'll be making initial decisions based on them, while the larger
//    segments will actually be more important.
//

// A field facet over a string field returns one page: the `limit` buckets with
// the highest counts in the request's domain, ties going to the smaller global
// ord (countFieldBucketOrder). Selected values are merged into the page with
// their own counts, and mincount=0 pads a short page with zero-count values.
//
// The common route, through Calc:
//   1. Count (countSegment, per segment): each matching document's value ords
//      bump a counter whose representation follows the note above (vector,
//      skinny byte counter with an overflow map, or hash). A whole-segment,
//      delete-free domain can instead use the field's global docFreq top
//      terms without counting.
//   2. Merge: segments contribute into one MergeableStrData through the
//      SegmentMergeDriver.
//   3. Select (facetResult): every counted ord streams through OrdCountSink
//      into a bounded FieldBucketFinalizer. Nothing holds one entry per
//      counted ord; once the page is full, an ord that cannot beat its worst
//      bucket costs one comparison.
//   4. Emit (emitPage): ords become labels, the page is written to the
//      response, and deferred sub-ops run per returned bucket.
//
// Two other routes: a facet sorted by a sub-op, or one whose inlinable sub-ops
// must be computed for every bucket anyway, aggregates per bucket inline and
// selects in facetResult2. A string facet nested under a string facet
// (ColumnReplayExecutor) walks the parent's ord column once per segment,
// routing each document's child ords to the row of the returned parent
// bucket that holds it; each row's page is then selected through
// finalizeOrdCounts.
class StrFacetOp : public FieldFacetReq {
  // Refittable AUTO crossover. With ten buckets and three metrics, inline-all
  // won at 100K matching docs and lost at 10K; 48K is the initial bracketed
  // boundary.
  static constexpr int64_t INLINE_ALL_MIN_DOMAIN = 48 * 1024;
  // Vector counting spreads each segment's counters over this many lanes
  // while they fit COUNTER_LANE_BYTES (countSegment). Refittable.
  static constexpr int32_t COUNTER_LANES = 4;
  static constexpr int64_t COUNTER_LANE_BYTES = 32 * 1024;
  // Fused column metrics (init): the largest ord space, and the largest
  // multiple of the page size it may reach, for which bare-column metrics
  // join the count pass as keyed batches instead of a post-selection
  // bucket-domain feed. Refittable.
  static constexpr int64_t FUSED_METRICS_MAX_ORDS = 256;
  static constexpr int64_t FUSED_METRICS_MAX_PAGES = 4;

  std::shared_ptr<OrdMap> ordMap;
  // Normalized logical filter inputs, consumed by bindOrdinals().
  std::optional<FacetTermFilterSpec> termFilterSpec;
  // True once the map, selected buckets and ordinal filter have been bound.
  bool ordinalsBound = false;
  struct PinnedBucket {
    std::string_view key;
    std::optional<int64_t> ord;
    int64_t indexDocFreq;
  };
  std::vector<PinnedBucket> pinnedBuckets;
  bool inlineAllCandidate = false;
  // term_filter resolved over this facet's global ords; FieldFacetReq's
  // termFilter points here. Unset when no filter (or one that keeps all).
  std::optional<FacetOrdFilter> resolvedTermFilter;
  // For topTermsFillPage(), decided by the first segment that asks.
  std::once_flag topTermsTested;
  bool filteredTopTermsFillPage = false;
  // The global ords worth counting: all of them, or under a term filter the
  // span from its first range to its last, widened to the selected values.
  // Counters hold only these ords, indexed from counted.lo, and a segment
  // reads the dictionary only over its own part of them.
  FacetOrdFilter::Interval counted{0, 0};
  // Where a key walk starts (FacetKeyWalk::page): the first term the filter
  // keeps, ascending, or the term past the last one, descending. Unset starts
  // at the dictionary's end.
  std::optional<std::string> walkFrom;
  // Bytes dropped from the front of every bucket label: a flattened field's
  // key path prefix (see ResolvedFieldHandle::flatPrefix).
  size_t labelSkip = 0;

  std::string label(std::string_view term) const {
    return std::string(term.substr(std::min(labelSkip, term.size())));
  }

public:
  class MergeableStrData : public luxir::MergeableData {
  public:
    using OrdHash = BigFlatMap<int64_t, int64_t>;
    using CountVector = BigVector<int64_t>;
    std::variant<std::monostate, OrdHash, SkinnyCounter8, CountVector,
                 SpanCounter> counts;
    int64_t missing_num = 0; // number of missing values in this segment
    int64_t topTermsSegs = 0;
    // Kept apart from missing_num so a mixed domain can discard the deferred
    // segments' contribution by ignoring it, rather than subtracting it back
    // out before the replay recomputes it.
    int64_t topTermsMissing = 0;
    int64_t segsWithoutTerms = 0;  // segments with no term to count, which any strategy allows

    template<typename Counter>
    static MergeableStrData* mergeSparse(MergeableStrData* a,
                                         MergeableStrData* b) {
      auto* acounter = std::get_if<Counter>(&a->counts);
      auto* bcounter = std::get_if<Counter>(&b->counts);
      if (!acounter) {
        std::swap(a, b);
        std::swap(acounter, bcounter);
      }
      // Forced sparse modes are process-global and homogeneous.
      assert(bcounter != nullptr);
      if (acounter->distinct() < bcounter->distinct()) {
        std::swap(a, b);
        std::swap(acounter, bcounter);
      }
      acounter->merge(*bcounter);
      return a;
    }

    static MergeableStrData* merge(MergeableStrData* a, MergeableStrData* b) {
      // start by updating missing_num of both (we will return one or the other)
      a->missing_num += b->missing_num;
      b->missing_num = a->missing_num;
      a->topTermsSegs += b->topTermsSegs;
      b->topTermsSegs = a->topTermsSegs;
      a->topTermsMissing += b->topTermsMissing;
      b->topTermsMissing = a->topTermsMissing;
      a->segsWithoutTerms += b->segsWithoutTerms;
      b->segsWithoutTerms = a->segsWithoutTerms;

      if (std::holds_alternative<std::monostate>(a->counts)) {
        return b;
      }
      if (std::holds_alternative<std::monostate>(b->counts)) {
        return a;
      }

      if (std::holds_alternative<SpanCounter>(a->counts)
          || std::holds_alternative<SpanCounter>(b->counts)) {
        return mergeSparse<SpanCounter>(a, b);
      }

      // If either variant is a CountVector, merge the other into it.
      auto* avec = std::get_if<CountVector>(&a->counts);
      auto* bvec = std::get_if<CountVector>(&b->counts);

      if (avec || bvec) {
        // normalize so avec has the CountVector
        if (!avec) {
          std::swap(avec, bvec);
          std::swap(a, b);
        }

        if (bvec) {
          for (size_t i = 0u; i < bvec->size(); i++) {
            (*avec)[i] += (*bvec)[i];
          }
        } else if (auto* bord = std::get_if<OrdHash>(&b->counts)) {
          for (auto [val, count] : *bord) {
            if (val >= 0 && val < (int64_t)avec->size()) {
              (*avec)[val] += count;
            }
          }
        } else if (auto* bskinny = std::get_if<SkinnyCounter8>(&b->counts)) {
          for (size_t i = 0u; i < bskinny->counts.size(); i++) {
            (*avec)[i] += bskinny->counts[i];
          }
          for (auto [val, count] : bskinny->overflow) {
            (*avec)[val] += count;
          }
        } else {
          // should not happen
          assert(false);
        }

        return a;
      }

      // Next up: if either is a SkinnyCounter8, merge the other into it.
      // We know that we won't have a CountVector at this point.
      auto* askinny = std::get_if<SkinnyCounter8>(&a->counts);
      auto* bskinny = std::get_if<SkinnyCounter8>(&b->counts);

      if (askinny || bskinny) {
        // normalize so askinny has the SkinnyCounter8
        if (!askinny) {
          std::swap(askinny, bskinny);
          std::swap(a, b);
        }

        // normalize so "a" has larger overflow map.
        if (askinny && bskinny && askinny->overflow.size() < bskinny->overflow.size()) {
          std::swap(askinny, bskinny);
          std::swap(a, b);
        }

        if (bskinny) {
          askinny->merge(*bskinny);
        } else if (auto* bord = std::get_if<OrdHash>(&b->counts)) {
          for (auto [val, count] : *bord) {
            askinny->increment(val, count);
          }
        } else {
          // should not happen
          assert(false);
        }

        return a;
      }

      // should be only option left.
      auto* aord = &std::get<OrdHash>(a->counts);
      auto* bord = &std::get<OrdHash>(b->counts);
      assert(aord && bord);
      if (aord->size() < bord->size()) {
        std::swap(a, b);
        std::swap(aord, bord);
      }
      // Reserve for the union first; see IntFacetReq::MergeableIntFacet::merge.
      aord->reserve(aord->size() + bord->size());
      for (auto [val, count] : *bord) {
        (*aord)[val] += count;
      }

      return a;
    }

    enum class Rep { Vector, Hash, Skinny, Span };

    // Make `data.counts` the requested representation, sized for globVals,
    // folding any existing (smaller) counts in.  This is the storage-upgrade a
    // later segment performs when it wants a larger counter than the
    // merged-so-far it obtained.  Rules (matching the original calcOrdMap inline
    // logic): upgrade map/skinny -> vector and map -> skinny by snapshotting the
    // old counts, rebuilding as the larger rep, and folding the old back in via
    // merge; otherwise keep whatever data already holds (never downgrade), and
    // build fresh from monostate.  The driver owns `data` across the merge, so
    // releaseCount is never touched; merge equalizes missing_num so data's is
    // already correct. Returns whether storage was upgraded. Exposed for
    // direct unit testing of the upgrade.
    static bool ensureRep(MergeableStrData& data, Rep rep, int64_t globVals) {
      bool isMap = std::holds_alternative<OrdHash>(data.counts);
      bool isSkinny = std::holds_alternative<SkinnyCounter8>(data.counts);
      bool needUpgrade = (rep == Rep::Vector && (isMap || isSkinny))
                      || (rep == Rep::Skinny && isMap);

      std::optional<MergeableStrData> oldData;
      if (needUpgrade) {
        oldData.emplace();
        oldData->counts = std::move(data.counts);
        data.counts.emplace<std::monostate>();
      }

      // Only (re)build when there is no usable storage yet (fresh, or just
      // cleared for an upgrade); an existing equal/larger rep is kept as-is.
      if (std::holds_alternative<std::monostate>(data.counts)) {
        switch (rep) {
          case Rep::Vector: {
            data.counts.emplace<CountVector>();
            auto& vec = std::get<CountVector>(data.counts);
            if (vec.empty()) {
              vec.resize(globVals);
            }
            break;
          }
          case Rep::Hash:
            data.counts.emplace<OrdHash>();
            break;
          case Rep::Skinny:
            data.counts.emplace<SkinnyCounter8>(globVals);
            break;
          case Rep::Span:
            data.counts.emplace<SpanCounter>((size_t)globVals);
            break;
        }
      }

      if (oldData) {
        // Fold the old (smaller) rep into data's new (larger) one.  The
        // upgrade-to-larger invariant means merge returns data; defend against
        // a future variant breaking that so we never silently drop counts in a
        // release build (assert off).
        auto* result = MergeableStrData::merge(&data, &*oldData);
        assert(result == &data);
        if (result != &data) {
          data.counts = std::move(result->counts);
        }
      }
      return needUpgrade;
    }
  };


public:
  // The typed beginning of a menu, which the limits may refuse. If the list has
  // read the same beginning, its answer holds.
  struct PrefixAdmission {
    MultiTermQuery* prefix;
    Query::PlanningContext* planning;  // with the menu's allowance
    std::span<FirstFoundQuery* const> choices;
    Query::PlanningContext* listPlanning;  // where those choices were made
  };
  std::optional<PrefixAdmission> prefixAdmission;
  std::optional<api::TypedFacetSpan> typed;

  void declareOrdinalReads(ReadDeclarer& reads) const {
    if (prefixAdmission) reads.onDemand(*prefixAdmission->prefix);
  }

  StrFacetOp(SearchRequest& req, const std::shared_ptr<IndexReader>& view, const ReqFieldFacet& fieldFacet, std::string_view fieldName,
    std::string_view facetName, int64_t limit, int64_t minCount, bool missing,
    std::span<const std::string_view> selected,
    std::optional<FacetTermFilterSpec> termFilterSpec = std::nullopt, size_t labelSkip = 0) :
  FieldFacetReq(req, view, fieldFacet, fieldName, facetName, limit, minCount, missing,
                {}, selected),
  termFilterSpec(std::move(termFilterSpec)), labelSkip(labelSkip) {
    enableExecutionProfile();
  }

  // Whether the certified top terms hold a whole page. Under term_filter that
  // takes `limit` listed terms that it keeps: no other term counts more.
  bool topTermsFillPage() {
    const auto& listed = ordMap->topTerms().entries;
    if (termFilter == nullptr) return (int64_t)listed.size() >= limit;
    if (otherCount) return false;
    std::call_once(topTermsTested, [&] {
      // Counting tests terms only behind the floor of the page, so a filter
      // that refuses most listed terms should not pay for all of them here.
      constexpr int MAX_TERM_TESTS = 256;
      auto poolGuard = MemPool::threadLocalPoolGuard();
      OrdMapStr labels(poolGuard.pool(), ordMap.get(), reader, segInfos);
      int64_t kept = 0;
      int tests = 0;
      for (const auto& entry : listed) {
        if (kept == limit || tests == MAX_TERM_TESTS) break;
        if (!termFilter->containsOrd(entry.ord)) continue;
        if (termFilter->hasTermTier()) {
          tests++;
          if (!termFilter->acceptsTerm(labels.ordToStr(entry.ord))) continue;
        }
        kept++;
      }
      filteredTopTermsFillPage = kept == limit;
    });
    return filteredTopTermsFillPage;
  }

  // Bind the global map, selected term ordinals and ordinary bucket filter.
  void bindOrdinals() {
    assert(!ordinalsBound);
    if (prefixAdmission) {
      auto& admission = *prefixAdmission;
      std::optional<bool> admitted;
      for (const auto* choice : admission.choices) {
        if (choice) admitted = choice->prefixAdmission(*admission.prefix, *admission.listPlanning);
        if (admitted) break;
      }
      if (!admitted) {
        try {
          auto& context = *Query::Context::create(&req.arena, *admission.planning);
          admission.prefix->findsAnyTerm(context);
          admitted = true;
        } catch (const ResourceExhaustedError& error) {
          if (!MultiTermBudget::isLimit(error)) throw;
          admitted = false;
        }
      }
      if (!*admitted) {
        typed.reset();
        termFilterSpec->regex.emplace();  // No buckets are eligible after the refused prefix.
      }
    }
    ordMap = reader.getOrdMap(fieldName);
    if (!selectedStrings.empty() || termFilterSpec) {
      auto poolGuard = MemPool::threadLocalPoolGuard();
      OrdMapStr lookup(poolGuard.pool(), ordMap.get(), reader, segInfos);
      pinnedBuckets.reserve(selectedStrings.size());
      for (std::string_view key : selectedStrings) {
        auto stats = lookup.termStats(key);
        pinnedBuckets.push_back({key, stats.globalOrd, stats.docFreq});
      }
      if (termFilterSpec) {
        resolvedTermFilter = FacetOrdFilter::resolve(std::move(*termFilterSpec), lookup,
            ordMap ? ordMap->numOrds() : 0);
        if (resolvedTermFilter && !resolvedTermFilter->ranges().empty()) {
          // bindOrdinals runs before init() resolves the sort keys.
          auto ranges = resolvedTermFilter->ranges();
          bool descending = !fieldFacet.sort.empty() && fieldFacet.sort[0].expr == "val"
              && fieldFacet.sort[0].dir == luxir::api::SortSpec_::SortDir::DESC;
          if (!descending) {
            walkFrom = std::string(lookup.ordToStr(ranges.front().lo));
          } else if (ranges.back().hi < ordMap->numOrds()) {
            walkFrom = std::string(lookup.ordToStr(ranges.back().hi));
          }
        }
        // With limit 0 there are no ordinary buckets for it to choose, but
        // sum_other_counts still counts only the terms it keeps.
        if (resolvedTermFilter && (limit != 0 || fieldFacet.sum_other_counts.value_or(false))) {
          termFilter = &*resolvedTermFilter;
        }
      }
    }
    counted = {0, ordMap ? ordMap->numOrds() : 0};
    if (termFilter != nullptr) {
      auto ranges = resolvedTermFilter->ranges();
      counted = ranges.empty() ? FacetOrdFilter::Interval{0, 0}
                               : FacetOrdFilter::Interval{ranges.front().lo, ranges.back().hi};
      for (const auto& pin : pinnedBuckets) {
        if (!pin.ord) continue;
        bool empty = counted.lo == counted.hi;
        counted.lo = empty ? *pin.ord : std::min(counted.lo, *pin.ord);
        counted.hi = empty ? *pin.ord + 1 : std::max(counted.hi, *pin.ord + 1);
      }
    }
    termFilterSpec.reset();
    ordinalsBound = true;
  }

  bool canEmitAsBucketChild() const override {
    return true;
  }

  void init() override {
    assert(ordinalsBound);
    FieldFacetReq::init();
    if (countDistinct != nullptr) return;
    // Whether the REMAINING sub-ops join the count pass or stay behind for the
    // post-selection bucket-domain feed. limit==-1 still inlines all because
    // every bucket is returned. A finite limit that covers the index-wide
    // bucket bound only records a candidate here: calcAll resolves it from the
    // actual matching domain. The ord-column/batch feed made small-domain
    // replay cheap; with ten buckets and three metrics, inline-all won at 100K
    // matching docs and lost at 10K.
    //
    // Restricted to requests that are already inlining something (a sort key,
    // whose value decides which buckets are returned at all). Without one, the
    // count pass would otherwise be free to take a counting strategy the inline
    // path cannot reach - the docFreq-only dictionary walk among them - and
    // that trade has not been measured. LUXIR_FACET_SUBOP_INLINE=all is how to
    // measure it.
    int64_t buckets = ordMap ? ordMap->numOrds() : 0;
    // Fused column metrics: a low-cardinality facet whose sub-ops are all
    // bare-column metrics (avg/sum/min/max of a numeric column) accumulates
    // them in the one ord pass, a keyed batch per decoded ord batch into the
    // dense ord-indexed entry table, instead of materializing a domain per
    // returned bucket and walking the metric column once per bucket. Most of
    // the domain lands in the returned buckets anyway at this cardinality.
    bool fusedMetrics = inlineSubOps.empty() && !subOps.empty()
        && ordMap != nullptr
        && buckets <= FUSED_METRICS_MAX_ORDS
        && (limit < 0 || buckets <= FUSED_METRICS_MAX_PAGES * limit)
        && forcedFacetSubOpInline == FacetSubOpInlineMode::AUTO
        && std::ranges::all_of(subOps, [](const auto& subOp) {
             return subOp.second->canInlineInBucket()
                 && subOp.second->inlinesAsColumnBatch();
           });
    if (fusedMetrics) inlineRemainingSubOps();
    inlineAllCandidate = limit != -1 && !inlineSubOps.empty()
        && limit >= buckets
        && forcedFacetSubOpInline == FacetSubOpInlineMode::AUTO
        && std::ranges::any_of(subOps, [](const auto& subOp) {
             return subOp.second->canInlineInBucket();
           });
  }

  // Selects one facet's page from its counted ords as the counter yields them.
  // A high-cardinality field counts most of the domain's distinct values, so
  // nothing here holds one entry per counted ord: a uniform 2M-value field
  // over a 10M-doc domain would otherwise allocate and fill tens of MB per
  // request to return one page.
  class OrdCountSink {
    using Order = CountKeyBucketOrder<std::less<int64_t>>;
    const StrFacetOp& op;
    FieldBucketFinalizer<int64_t, std::monostate, Order> finalizer;
    Order order;
    // The default order, whose floor test below is spelled out.
    bool countDescending;
    // sum_other_counts: every ord is tested and summed, so none skips past the
    // floor; total is the sum of the counts that passed term_filter.
    bool countOther;
    int64_t total = 0;
    int64_t pageCount = 0;
    // Zero-count padding (mincount=0). Under count descending it is only
    // needed while the counted ords do not fill the page, so only that many of
    // them are remembered; any other order can rank a zero count on the page,
    // so it always pads and remembers every counted ord.
    size_t paddingTarget = 0;
    bool padAlways = false;
    // Padding remembers counted ords, every one of them when it pads
    // always: request memory.
    RequestMemResource padResource;
    std::pmr::vector<int64_t> countedOrds{&padResource};
    size_t counted = 0;
    // Once the page is full, the bucket a newcomer must beat. Nearly every
    // counted ord of a high-cardinality field loses to it, so that comparison
    // is the per-ord cost; only admissions reach the finalizer.
    bool full = false;
    int64_t floorCount = 0;
    int64_t floorOrd = 0;
    // term_filter (null keeps every ord). An ord must pass it before it is
    // counted or admitted. Its term tier runs here, behind the floor, unless
    // the caller resolved it up front (`selection`). Replay rows share one
    // Terms; otherwise the sink opens its own term lookups when it is built,
    // so no later pool scope can rewind beneath them.
    const FacetOrdFilter* filter;
    const FacetOrdFilter::Selection* selection;
    FacetOrdFilter::Terms* sharedTerms;
    std::optional<MemPool::ScopeGuard> termsPool;
    std::optional<OrdMapStr> ownLabels;
    std::optional<FacetOrdFilter::Terms> ownTerms;

    FacetOrdFilter::Terms& terms() { return sharedTerms ? *sharedTerms : *ownTerms; }

    bool accepts(int64_t ord) {
      if (selection != nullptr) return (*selection)(ord);
      return filter->containsOrd(ord)
          && (!filter->hasTermTier() || terms().acceptsTerm(ord));
    }

    LUXIR_NOINLINE void addSlow(int64_t ord, int64_t count) {
      if (filter != nullptr && !accepts(ord)) return;
      total += count;
      if (counted < paddingTarget || padAlways) countedOrds.push_back(ord);
      counted++;
      finalizer.add({ord, count, {}});
      // sum_other_counts and always-padded pages see every ord, so they never
      // skip past the floor.
      if (countOther || padAlways) return;
      if (const auto* worst = finalizer.worst()) {
        full = true;
        floorCount = worst->count;
        floorOrd = worst->key;
      }
    }

    using OrdSet = boost::unordered_flat_set<int64_t, boost::hash<int64_t>, std::equal_to<int64_t>,
        std::pmr::polymorphic_allocator<int64_t>>;

    LUXIR_NOINLINE void padFiltered(const OrdSet& present) {
      // Accepted ords come in ascending order: with value descending every
      // one is a candidate, otherwise the first `limit` zero counts win.
      size_t emitted = padAlways ? 0 : counted;
      auto pad = [&](int64_t ord) {
        if (present.contains(ord)) return true;
        finalizer.add({ord, 0, {}});
        return order.order.keyDescending || ++emitted < paddingTarget;
      };
      if (sharedTerms == nullptr) {
        ownTerms->forEachAccepted(pad);
        return;
      }
      for (size_t i = 0; order.order.keyDescending || emitted < paddingTarget; i++) {
        auto ord = sharedTerms->acceptedAt(i);
        if (!ord || !pad(*ord)) break;
      }
    }

    // Unfiltered padding: the first `paddingTarget` absent ords in value
    // order are the best zero counts.
    LUXIR_NOINLINE void padAll(const OrdSet& present) {
      int64_t numGlobalOrds = op.ordMap ? op.ordMap->numOrds() : 0;
      size_t emitted = padAlways ? 0 : counted;
      for (int64_t i = 0; i < numGlobalOrds && emitted < paddingTarget; i++) {
        int64_t ord = order.order.keyDescending ? numGlobalOrds - 1 - i : i;
        if (present.contains(ord)) continue;
        finalizer.add({ord, 0, {}});
        emitted++;
      }
    }

  public:
    OrdCountSink(const StrFacetOp& op, bool allowZeroPadding,
                 const FacetOrdFilter::Selection* selection = nullptr,
                 FacetOrdFilter::Terms* terms = nullptr)
      : op(op),
        finalizer(op.minCount, 0, op.limit, Order{op.countOrder, {}}),
        order{op.countOrder, {}},
        countDescending(op.countOrder.countDescending()),
        countOther(op.otherCount),
        padResource(op.req.memoryTracker, std::format("facet '{}'", op.facetName),
                    "facet zero-count padding"),
        filter(op.termFilter), selection(selection), sharedTerms(terms) {
      if (filter != nullptr && sharedTerms == nullptr) {
        if (filter->hasTermTier()) {
          termsPool.emplace(MemPool::threadLocal());
          ownLabels.emplace(termsPool->pool(), op.ordMap.get(), op.reader, op.segInfos);
        }
        ownTerms.emplace(*filter, ownLabels ? &*ownLabels : nullptr);
      }
      if (allowZeroPadding && op.minCount == 0) {
        int64_t numGlobalOrds = op.ordMap ? op.ordMap->numOrds() : 0;
        paddingTarget = op.limit < 0 ? (size_t)numGlobalOrds : (size_t)op.limit;
        padAlways = op.countOrder.count >= 0;
      }
    }

    LUXIR_INLINE void add(int64_t ord, int64_t count) {
      // A newcomer must beat the page's worst bucket: under count descending,
      // on count, or tie it with a smaller ord. Losing implies a full page,
      // so counted already covers paddingTarget and the ord needs neither
      // remembering nor a term_filter test.
      if (full && (countDescending
                   ? (count < floorCount || (count == floorCount && ord > floorOrd))
                   : !order(FacetCandidate<int64_t>{ord, count, {}},
                            FacetCandidate<int64_t>{floorOrd, floorCount, {}}))) {
        counted++;
        return;
      }
      addSlow(ord, count);
    }

    // Ords added so far that passed term_filter, plus the ones the floor
    // rejected once the page was full (they need no filter test). The early
    // stops in facetResult read size() >= limit as a full page.
    size_t size() const { return counted; }

    // pinCounts carries the count each selected value was found to have, read
    // by point lookup from the counter while it was still alive (see
    // facetResult). Selection never sees the pins, so nothing here scales with
    // how many are set.
    std::vector<FinalizedFacetBucket<int64_t>> finish(
        std::span<const int64_t> pinCounts = {}) {
      if (counted < paddingTarget || (padAlways && paddingTarget != 0)) {
        OrdSet present(countedOrds.begin(), countedOrds.end(), 0, boost::hash<int64_t>{},
                       std::equal_to<int64_t>{}, &padResource);
        if (filter != nullptr) padFiltered(present);
        else padAll(present);
      }
      auto page = finalizer.finish();
      pageCount = facetPageCount(page);
      return op.finishPage(std::move(page), pinCounts);
    }

    // sum_other_counts once finish() has run: the counts the filter kept, less the
    // ordinary page. `total` replaces the summed counts when the caller knows
    // them without visiting every ord.
    std::optional<int64_t> other(std::optional<int64_t> knownTotal = std::nullopt) const {
      if (!op.otherCount) return std::nullopt;
      return knownTotal.value_or(total) - pageCount;
    }
  };

  OrdCountSink ordCountSink(bool allowZeroPadding) const {
    return OrdCountSink(*this, allowZeroPadding);
  }

  // TODO: the nested replay still hands each parent bucket's child counts over
  // as a vector; have the replay bank stream its rows into an OrdCountSink and
  // delete this wrapper.
  std::vector<FinalizedFacetBucket<int64_t>> finalizeOrdCounts(
      const std::vector<std::pair<int64_t, int64_t>>& ordCounts,
      bool allowZeroPadding,
      const FacetOrdFilter::Selection* selection = nullptr,
      FacetOrdFilter::Terms* terms = nullptr) const {
    OrdCountSink sink(*this, allowZeroPadding, selection, terms);
    for (auto [ord, count] : ordCounts) sink.add(ord, count);
    return sink.finish();
  }

  std::vector<FinalizedFacetBucket<int64_t>> finishPage(
      std::vector<FinalizedFacetBucket<int64_t>> page,
      std::span<const int64_t> pinCounts) const {
    if (!pinnedBuckets.empty()) {
      std::vector<std::optional<int64_t>> pinKeys;
      std::vector<PinnedBucketValue<>> pinValues;
      pinKeys.reserve(pinnedBuckets.size());
      pinValues.reserve(pinnedBuckets.size());
      for (size_t i = 0; i < pinnedBuckets.size(); i++) {
        pinKeys.push_back(pinnedBuckets[i].ord);
        pinValues.push_back({i < pinCounts.size() ? pinCounts[i] : 0, {}});
      }
      mergePinnedBuckets<int64_t, std::monostate>(page, pinKeys, pinValues);
    }
    return page;
  }

  class Calc : public FieldFacetReq::Calc {
    ExecutionProfileRun* profileRun;
    // Incoming segment domains, kept only while something later reads them:
    // the inline-all gather and the result-child feed.
    std::vector<DomainHandle> input;
    std::vector<std::pair<const std::string_view, SearchOp*>> inlineOps;
    std::vector<std::pair<const std::string_view, SearchOp*>> feedOps;
    std::vector<uint8_t> topTermsSegments;
    SegmentMergeDriver<MergeableStrData> driver;
    SegmentMergeDriver<MergeableFieldFacetInline> inlineDriver;
    std::atomic<int32_t> gatheredDomainsSeen{0};
    int64_t inlineExpectedValues = -1;
    bool inlinePlanResolved = false;
    // A page in key order, gathered across segments and read from the term
    // dictionaries (walkKeys) when that costs less than counting.
    bool keyWalk = false;

    static int64_t scaleExpectedValues(
        int64_t domainSize, int64_t segmentValues, int32_t maxDoc) {
      if (domainSize == 0 || segmentValues == 0 || maxDoc == 0) return 0;
      __int128 scaled = (__int128)domainSize * segmentValues / maxDoc;
      return scaled > std::numeric_limits<int64_t>::max()
          ? std::numeric_limits<int64_t>::max() : (int64_t)scaled;
    }


  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : FieldFacetReq::Calc(op, parent, slot, numSlots, structural),
        profileRun(op.addExecutionProfileRun()),
        inlineOps(((StrFacetOp&)op).inlineSubOps),
        feedOps(((StrFacetOp&)op).subOps.begin(),
                ((StrFacetOp&)op).subOps.end()),
        driver(op.view->segments().size(),
               [this](std::unique_ptr<MergeableStrData> m){ facetResult(std::move(m)); }),
        inlineDriver(op.view->segments().size(),
                     [this](std::unique_ptr<MergeableFieldFacetInline> m){ facetResult2(std::move(m)); }) {
      // An inline-all candidate always starts with feed ops, so this also
      // covers its gather.
      assert(!thisOp().inlineAllCandidate || !feedOps.empty());
      keyWalk = thisOp().keyWalkCandidate() && thisOp().ordMap != nullptr
          && !thisOp().inlineAllCandidate;
      if (!feedOps.empty() || keyWalk) input.resize(op.view->segments().size());
      topTermsSegments.resize(op.view->segments().size());
      inlineDriver.setCreator([this]() {
        return createInlineData(inlineOps,
            thisOp().ordMap ? thisOp().ordMap->numOrds() : 0);
      });
    }

    StrFacetOp& thisOp() {
      return (StrFacetOp&)getOp();
    }

    void promoteRemainingInline() {
      std::vector<std::pair<const std::string_view, SearchOp*>> remaining;
      remaining.reserve(feedOps.size());
      for (auto& subOp : feedOps) {
        if (subOp.second->canInlineInBucket()) {
          inlineOps.push_back(subOp);
        } else {
          remaining.push_back(subOp);
        }
      }
      feedOps.swap(remaining);
    }

    void resolveInlinePlan(std::span<const DomainHandle> domains) {
      assert(!inlinePlanResolved);
      assert(domains.size() == thisOp().reader.segments().size());
      int64_t totalDomainSize = 0;
      inlineExpectedValues = inlineOps.empty() ? -1 : 0;
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        domains[segnum].assertScope(thisOp().reader.segments()[segnum]);
        int32_t maxDoc = thisOp().reader.segments()[segnum].maxDoc();
        int64_t domainSize = domains[segnum].get() != nullptr
            ? domains[segnum].get()->card() : maxDoc;
        if (domainSize > std::numeric_limits<int64_t>::max()
                             - totalDomainSize) {
          totalDomainSize = std::numeric_limits<int64_t>::max();
        } else {
          totalDomainSize += domainSize;
        }
        if (inlineOps.empty()) continue;
        auto* field = thisOp().ordFieldInfo((int32_t)segnum);
        if (!field) continue;
        int64_t expected = scaleExpectedValues(
            domainSize, field->numValues, maxDoc);
        if (expected > std::numeric_limits<int64_t>::max()
                           - inlineExpectedValues) {
          inlineExpectedValues = std::numeric_limits<int64_t>::max();
        } else {
          inlineExpectedValues += expected;
        }
      }
      if (thisOp().inlineAllCandidate
          && totalDomainSize >= INLINE_ALL_MIN_DOMAIN) {
        promoteRemainingInline();
      }
      inlinePlanResolved = true;
    }

    uint64_t fanoutStealUnits(int32_t segnum, uint64_t docs) override {
      auto* info = thisOp().ordFieldInfo(segnum);
      if (!info) return 0;
      int32_t maxDoc = thisOp().reader.segments()[(size_t)segnum].maxDoc();
      int64_t keys = thisOp().ordMap ? thisOp().ordMap->numOrds() : info->indexedTotals().numTerms;
      int64_t values = scaleExpectedValues((int64_t)docs, info->numValues, maxDoc);
      return (uint64_t)std::max<int64_t>(0, std::min(keys, values));
    }

    void dispatchSegments(FanoutScope* tg,
                          std::span<const DomainHandle> domains) {
      if (domains.empty()) {
        calcSegment(tg, -1, {});
        return;
      }
      task_group_fanout(tg, domains.size(), FanoutKind::EXHAUSTIVE, [&](size_t segnum) {
        uint64_t units = fanoutDomainUnits(thisOp().reader.segments()[segnum], domains[segnum]);
        return FanoutSize{units, fanoutStealUnits((int32_t)segnum, units)};
      }, [&](size_t segnum) {
        return [this, tg, segnum, domain = domains[segnum]]() {
          assert(domain.isDeliverable());
          calcSegment(tg, (int32_t)segnum, domain);
        };
      });
    }


    void calcAll(FanoutScope* tg,
                 std::span<const DomainHandle> domains) override {
      if (keyWalk && !domains.empty()) {
        // Result children read the gathered domains.
        if (domains.data() != input.data()) std::copy(domains.begin(), domains.end(), input.begin());
        if (walkKeys(input)) {
          if (feedOps.empty()) input.clear();
          return;
        }
      }
      resolveInlinePlan(domains);
      dispatchSegments(tg, domains);
    }

    // The walk's cost bound: about what counting the domain would cost, in
    // FacetKeyWalk's units. A unit (a term visited, about 25ns) measured
    // close to one counted document value (with its share of selection) on
    // the 1M-value bench field, so the bound is the values to count, or the
    // terms of an all-docs segment's dictionary walk.
    double keyWalkBudget(std::span<const DomainHandle> domains) {
      if (forcedFacetKeyWalk == FacetKeyWalkMode::ALWAYS) return -1;
      auto& facet = thisOp();
      double budget = 1024;
      double values = 0;
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        const auto* info = facet.ordFieldInfo((int32_t)segnum);
        if (info == nullptr) continue;
        auto& segment = facet.reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        DocSet* domain = domains[segnum].get(segment);
        auto terms = localRange(facet.ordMap->getSegToGlobal((int32_t)segnum),
                                info->indexedTotals().numTerms, facet.counted);
        int64_t card = domain != nullptr ? domain->card() : maxDoc;
        double segmentValues = (double)card * (double)info->numValues / std::max<int32_t>(maxDoc, 1);
        values += segmentValues;
        budget += card == maxDoc ? 0.75 * (double)(terms.hi - terms.lo) : segmentValues;
      }
      // A page needs about limit * terms / values terms walked when values
      // spread evenly over the terms; past the bound, skip the walk's setup.
      double expected = (double)facet.limit * (double)facet.ordMap->numOrds() / std::max(values, 1.0);
      return expected > budget ? 0 : budget;
    }

    // The key-ordered page from the term dictionaries. False when the walk
    // would cost more than counting; the caller then counts.
    bool walkKeys(std::span<const DomainHandle> domains) {
      auto& facet = thisOp();
      double budget = keyWalkBudget(domains);
      if (budget == 0) return false;
      std::vector<std::unique_ptr<ExecutionProfileScope>> profiles;
      auto profileDetail = [&](const std::string& detail) {
        if (profileRun == nullptr) return;
        for (auto& piece : profileRun->pieces) piece.details.emplace_back(detail);
      };
      if (profileRun != nullptr) {
        for (size_t segnum = 0; segnum < domains.size(); segnum++) {
          auto& piece = profileRun->pieces[segnum];
          profiles.push_back(std::make_unique<ExecutionProfileScope>(&piece, (int32_t)segnum));
          piece.wire.max_doc = facet.reader.segments()[segnum].maxDoc();
          piece.wire.strategy = "key-walk";
          piece.wire.cardinality = facet.ordMap->numOrds();
        }
      }
      auto poolGuard = MemPool::threadLocalPoolGuard();
      const FacetOrdFilter* filter = facet.termFilter;
      FacetKeyWalk walk(facet.reader, poolGuard.pool(), facet.segInfos, domains, facet.minCount == 0,
          facet.req.memoryTracker, std::format("facet '{}'", facet.facetName));
      std::vector<FacetCandidate<int64_t>> page;
      // A filter that keeps nothing leaves nothing to walk.
      if (filter == nullptr || !filter->ranges().empty()) {
        std::vector<OrdMap::SegToGlobal> mappings(domains.size());
        for (size_t segnum = 0; segnum < domains.size(); segnum++) {
          mappings[segnum] = facet.ordMap->getSegToGlobal((int32_t)segnum);
        }
        auto walked = walk.page(facet.walkFrom, facet.countOrder.keyDescending, facet.limit,
            facet.minCount, budget,
            [&](int32_t segnum, int64_t localOrd, std::string_view) {
              return mappings[(size_t)segnum].globalOrd(localOrd);
            },
            [&](int64_t ord, std::string_view term) {
              return filter == nullptr || (filter->containsOrd(ord)
                  && (!filter->hasTermTier() || filter->acceptsTerm(term)));
            });
        if (!walked) {
          profileDetail(std::format("key walk over budget {:.0f}, counting", budget));
          profiles.clear();
          return false;
        }
        page = std::move(*walked);
      }
      std::vector<int64_t> pinCounts;
      pinCounts.reserve(facet.pinnedBuckets.size());
      for (const auto& pin : facet.pinnedBuckets) {
        pinCounts.push_back(pin.ord ? walk.countTerm(pin.key) : 0);
      }
      int64_t missing = facet.missing ? walk.missing(facet.segInfos, domains) : 0;
      profileDetail("parent-count=key-walk");
      profileDetail(std::format("walk cost {:.0f}", walk.cost()));
      profiles.clear();
      std::vector<FinalizedFacetBucket<int64_t>> finalized;
      finalized.reserve(page.size());
      for (const auto& bucket : page) finalized.push_back({.key = bucket.key, .count = bucket.count, .payload = {}});
      emitPage(facet.finishPage(std::move(finalized), pinCounts), missing, std::nullopt);
      return true;
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domainHandle) override {
      if (keyWalk) {
        if (segnum == -1) {
          calcSegment(tg, -1, {});
          return;
        }
        assert(domainHandle.isDeliverable());
        input[(size_t)segnum] = std::move(domainHandle);
        // The last segment may clear input, so read its size before counting this one.
        auto segments = (int32_t)input.size();
        int32_t seen = gatheredDomainsSeen.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (seen == segments) calcAll(tg, input);
        return;
      }
      if (thisOp().inlineAllCandidate) {
        if (segnum == -1) {
          std::span<const DomainHandle> noDomains;
          calcAll(tg, noDomains);
          return;
        }
        assert(domainHandle.isDeliverable());
        input[(size_t)segnum] = std::move(domainHandle);
        auto segments = (int32_t)input.size();  // read first, as above
        int32_t seen = gatheredDomainsSeen.fetch_add(
            1, std::memory_order_acq_rel) + 1;
        assert(seen <= segments);
        if (seen == segments) {
          calcAll(tg, input);
          // Every feed op went inline, so no result child reads them.
          if (feedOps.empty()) input.clear();
        }
        return;
      }
      calcSegment(tg, segnum, std::move(domainHandle));
    }

    void calcSegment(FanoutScope* tg, int32_t segnum,
                     DomainHandle domainHandle) {
      // Result-child execution is synchronous under the bucket-domain stage,
      // so the per-segment parent count needs no task group.
      unused(tg);
      if (segnum == -1) {
        // Empty index - emit an empty (non-inline) result, matching prior behavior.
        driver.completeEmpty();
        return;
      }

      assert(domainHandle.isDeliverable());
      DocSet* domain = domainHandle.get(op.view->segments()[(size_t)segnum]);
      if (!feedOps.empty()) input[(size_t)segnum] = std::move(domainHandle);

      if (profileRun != nullptr) {
        auto profile = profilePiece(profileRun, segnum);
        if (!inlineOps.empty()) {
          calc2(segnum, domain, profile.get());
        } else {
          calcOrdMap(segnum, domain, profile.get());
        }
        return;
      }

      if (!inlineOps.empty()) {
        calc2(segnum, domain, nullptr);
        return;
      } else {
        calcOrdMap(segnum, domain, nullptr);
        return;
      }
    };

    // calc2's keyed metric batches from a run-encoded column: no decode per
    // doc and one ord mapping per run. A run with many in-domain docs goes to
    // the calculators whole, which spares them an entry update per doc; the
    // others fill batches. Returns the in-domain docs without a value.
    LUXIR_NOINLINE int64_t keyedRunBatches(DocSet* domain, OrdColReader& column,
                                           const OrdMap::SegToGlobal& mapping, int32_t maxDoc,
                                           MergeableFieldFacetInline& data) {
      static_assert(OrdValueBatches::BATCH_SIZE <= InlineColumnBatch::MAX_DOCS);
      constexpr int32_t WHOLE_RUN_DOCS = 64;
      OrdValueBatches::Batch batch;
      // Where each run in `batch` ends.
      std::array<uint16_t, OrdValueBatches::BATCH_SIZE> runEnds;
      size_t runs = 0;
      int64_t missing = 0;
      auto docs = [&] { return std::span<const int32_t>(batch.docs, (size_t)batch.size); };
      auto flush = [&] {
        if (batch.size == 0) return;
        data.counts.addKeyedBatch(std::span<const int64_t>(batch.ords, (size_t)batch.size), docs(),
                                  std::span<const uint16_t>(runEnds.data(), runs));
        batch.size = 0;
        runs = 0;
      };
      auto addRun = [&](int64_t ord, const OrdRun& run) {
        if (run.count < WHOLE_RUN_DOCS) {
          // Room for the entries copyDocs and the fill below write past the run.
          if (batch.size + WHOLE_RUN_DOCS + 8 > OrdValueBatches::BATCH_SIZE) flush();
          run.copyDocs(batch.docs + batch.size);
          int64_t* ords = batch.ords + batch.size;
          for (int32_t i = 0; i < run.count; i += 8) std::fill_n(ords + i, 8, ord);
          batch.size += run.count;
          runEnds[runs++] = (uint16_t)batch.size;
          return;
        }
        flush();
        run.forEachDoc([&](int32_t doc) LUXIR_INLINE {
          batch.docs[batch.size] = doc;
          if (++batch.size == OrdValueBatches::BATCH_SIZE) {
            data.counts.addRun(ord, docs());
            batch.size = 0;
          }
        });
        data.counts.addRun(ord, docs());
        batch.size = 0;
      };
      if (!forEachOrdRun(domain, column, mapping, maxDoc, missing, addRun)) {
        // A sparse array domain is walked by value (forEachOrdRun).
        OrdValueBatches values(domain, column, mapping, maxDoc, false, nullptr);
        while (values.next(batch)) flush();
        return values.missing();
      }
      flush();
      return missing;
    }

    // calc2's per-doc adds from a run-encoded column, a run's docs at a time.
    LUXIR_NOINLINE void inlineRuns(DocSet* domain, int32_t segnum, int64_t& missing_num,
                                   const OrdMap::SegToGlobal& mapping,
                                   MergeableFieldFacetInline& data) {
      ((FacetReq&)getOp()).facetSegOrdRuns(
          domain, segnum, missing_num, mapping,
          [&](int32_t docid, int64_t ord) { data.counts.add(ord, docid); },
          [&](int64_t ord, const OrdRun& run) {
            run.forEachDoc([&](int32_t docid) LUXIR_INLINE { data.counts.add(ord, docid); });
          });
    }

    void calc2(int32_t segnum, DocSet* domain,
               ExecutionProfilePieceState* profile) {
      inlineDriver.contribute([&](MergeableFieldFacetInline& data) {
        InlineSegmentScope inlineScope(data.inlineCalcs, segnum);
        auto& segment = thisOp().reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        if (profile != nullptr) {
          profile->wire.max_doc = maxDoc;
          profile->wire.domain_size = domain ? domain->card() : maxDoc;
          profile->wire.strategy = "inline";
          profile->details.emplace_back(domainDesc(domain));
        }
        auto* fieldInfo = thisOp().ordFieldInfo(segnum);
        bool found = fieldInfo != nullptr;
        if (profile != nullptr) {
          profile->wire.cardinality = found
              ? (thisOp().ordMap ? thisOp().ordMap->numOrds() : fieldInfo->indexedTotals().numTerms)
              : 0;
        }
        // A null OrdMap means the field has no values in any segment, so the
        // callback below never fires; the default identity mapping is right for
        // that case and for a single segment.
        OrdMap::SegToGlobal mapping;
        if (thisOp().ordMap) {
          mapping = thisOp().ordMap->getSegToGlobal(segnum);
        }
        int64_t domainSize = domain ? domain->card() : maxDoc;
        if (found) {
          int64_t expectedValues = inlineExpectedValues >= 0
              ? inlineExpectedValues
              : scaleExpectedValues(
                    domainSize, fieldInfo->numValues, maxDoc);
          data.counts.initialize(
              expectedValues,
              forcedInlineFacetEntryMode
                  == InlineFacetEntryMode::FORCE_DENSE,
              forcedInlineFacetEntryMode
                  == InlineFacetEntryMode::FORCE_SPARSE);
        }
        int64_t missing_num = 0;
        auto& facetReq = (FacetReq&)getOp();
        if (found && !(fieldInfo->flags & FieldType::MULTI_ARRAY)
            && data.counts.acceptsKeyedBatches()) {
          // Each decoded ord batch goes to the calculators whole: they read
          // their columns for its docs and fold the values into the ords'
          // entries in one call.
          OrdColReader ordColReader(segment.postingsReader(), *fieldInfo);
          if (ordRunWalk(ordColReader)) {
            data.missing_num += keyedRunBatches(domain, ordColReader, mapping, maxDoc, data);
          } else {
            OrdValueBatches values(domain, ordColReader, mapping, maxDoc,
                                   false, nullptr);
            OrdValueBatches::Batch batch;
            while (values.next(batch)) {
              data.counts.addKeyedBatch(
                  std::span<const int64_t>(batch.ords, (size_t)batch.size),
                  std::span<const int32_t>(batch.docs, (size_t)batch.size));
            }
            data.missing_num += values.missing();
          }
          if (profile != nullptr) {
            profile->details.emplace_back("keyed metric batches");
          }
          return;
        }
        // Ords arrive in document order; a remapped segment's are mapped a
        // batch at a time by point decodes of its deltas (an identity
        // segment's need none). Local staging may still win with enough
        // repeats; countSegment's skinny repeats>2 crossover is the prior art
        // for that measured follow-up.
        if (found && ordRunColumn(*fieldInfo)) {
          inlineRuns(domain, segnum, missing_num, mapping, data);
        } else {
          facetReq.facetSegOrdCol(
              domain, segnum, missing_num, mapping,
              [&](int32_t docid, int64_t ord) LUXIR_INLINE {
                data.counts.add(ord, docid);
              });
        }

        data.missing_num += missing_num;
      });
    }

    // countSegment's column-domain count of a run-encoded column, one add
    // per run into whichever counter the segment uses. Out of line, with
    // explicit arguments, so countSegment's value loops keep their code.
    // Returns the in-domain docs without a value.
    LUXIR_NOINLINE static int64_t countRuns(
        DocSet* domain, PostingsReader& postingsReader, const DecodedFieldRecord& fieldInfo,
        const OrdMap::SegToGlobal& mapping, const FacetOrdFilter::Interval& counted,
        int32_t maxDoc, SpanCounter* countSpan,
        MergeableStrData::CountVector* countVec, MergeableStrData::OrdHash* countMap,
        SkinnyCounter8* countSkinny) {
      OrdColReader column(postingsReader, fieldInfo);
      int64_t missing = 0;
      int64_t first = counted.lo;
      uint64_t size = (uint64_t)(counted.hi - counted.lo);
      auto add = [&](int64_t globalOrd, int64_t count) LUXIR_INLINE {
        int64_t ord = globalOrd - first;
        if ((uint64_t)ord >= size) return;
        if (countSpan != nullptr) {
          countSpan->increment(ord, count);
        } else if (countVec != nullptr) {
          (*countVec)[(size_t)ord] += count;
        } else if (countMap != nullptr) {
          (*countMap)[ord] += count;
        } else {
          countSkinny->increment(ord, count);
        }
      };
      // A sparse array domain is walked by value (forEachOrdRun).
      if (!forEachOrdRun(domain, column, mapping, maxDoc, missing,
                         [&](int64_t ord, const OrdRun& run) { add(ord, run.count); })) {
        forEachOrdValue(domain, column, mapping, maxDoc, missing,
                        [&](int32_t, int64_t ord) LUXIR_INLINE { add(ord, 1); });
      }
      return missing;
    }

    // The part of a segment's local ords that maps into `counted`. Local ords
    // follow term order, as global ords do, so it is one range.
    static FacetOrdFilter::Interval localRange(const OrdMap::SegToGlobal& mapping, int64_t segmentTerms,
                                               const FacetOrdFilter::Interval& counted) {
      auto locals = std::views::iota((int64_t)0, segmentTerms);
      auto bound = [&](int64_t globalOrd) {
        return (int64_t)(std::ranges::partition_point(locals, [&](int64_t localOrd) {
          return mapping.globalOrd(localOrd) < globalOrd;
        }) - locals.begin());
      };
      return {bound(counted.lo), bound(counted.hi)};
    }

    void calcOrdMap(int32_t segnum, DocSet* domain,
                    ExecutionProfilePieceState* profile) {
      driver.contribute([&](MergeableStrData& data) {
        countSegment(data, segnum, domain, profile, true);
      });
    }

    void countSegment(MergeableStrData& data, int32_t segnum, DocSet* domain,
                      ExecutionProfilePieceState* profile,
                      bool allowTopTerms) {
        //write only to different slots, so no need to synchronize
        auto& segment = thisOp().reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        int32_t domainSize = domain ? domain->card() : maxDoc;
        if (profile != nullptr) {
          profile->wire.max_doc = maxDoc;
          profile->wire.domain_size = domainSize;
        }
        auto poolGuard = MemPool::threadLocalPoolGuard();
        auto* info = thisOp().ordFieldInfo(segnum);
        bool found = info != nullptr;
        if (!found) {
          data.missing_num += domainSize;
          data.segsWithoutTerms++;
          if (profile != nullptr) {
            profile->wire.cardinality = 0;
            profile->wire.strategy = "none";
            profile->details.emplace_back("field not present in segment");
          }
          return; // field not found, but still a contribution (driver releases)
        }
        auto& postingsReader = segment.postingsReader();
        const auto& fieldInfo = *info;

        const auto& totals = fieldInfo.indexedTotals();
        // The segment's terms this facet counts: [firstTerm, firstTerm + segmentTerms).
        int64_t firstTerm = 0;
        int64_t segmentTerms = totals.numTerms;
        auto counted = thisOp().ordMap ? thisOp().counted : FacetOrdFilter::Interval{0, segmentTerms};
        int64_t globVals = counted.hi - counted.lo;
        bool narrowed = thisOp().ordMap && globVals < thisOp().ordMap->numOrds();
        auto& facetReq = (FacetReq&)getOp();
        OrdMap::SegToGlobal mapping;
        if (thisOp().ordMap) {
          mapping = thisOp().ordMap->getSegToGlobal(segnum);
        } else {
          mapping.numOrds = segmentTerms;
        }
        if (narrowed) {
          auto terms = localRange(mapping, segmentTerms, counted);
          firstTerm = terms.lo;
          segmentTerms = terms.hi - terms.lo;
          if (segmentTerms == 0 && !thisOp().missing) {
            data.segsWithoutTerms++;
            if (profile != nullptr) {
              profile->wire.cardinality = globVals;
              profile->wire.strategy = "none";
              profile->details.emplace_back("no filtered term in segment");
            }
            return;
          }
        }

        // Counters, local and shared, are indexed from the first counted term.
        auto forEachMappedOrd = [&](size_t size, auto&& accept) {
          OrdMap::SegToGlobal::BulkGlobalOrds mapped(mapping);
          for (size_t slot = 0; slot < size; slot++) {
            accept(slot, mapped.globalOrd(firstTerm + (int64_t)slot) - counted.lo);
          }
        };
        // add(docid, slot) for each counted value in the domain, with the
        // segment's own slots or the shared ones.
        auto forEachColumnSlot = [&](bool local, int64_t& missing, auto&& add) {
          auto ords = local ? OrdMap::SegToGlobal::identity() : mapping;
          if (!narrowed) {
            facetReq.facetSegOrdCol(domain, segnum, missing, ords, add);
            return;
          }
          int64_t first = local ? firstTerm : counted.lo;
          uint64_t size = (uint64_t)(local ? segmentTerms : globVals);
          facetReq.facetSegOrdCol(domain, segnum, missing, ords, [&](int32_t docid, int64_t ord) LUXIR_INLINE {
            uint64_t slot = (uint64_t)(ord - first);
            if (slot < size) add(docid, (int64_t)slot);
          });
        };

        DomainView domainView(domain, maxDoc);
        auto countPlan = FieldFacetCountPlan::select(
            FieldFacetCountInputs{
                .maxDoc = maxDoc,
                .domainCardinality = domainView.card,
                .complementCardinality = domainView.compCard,
                // A segment without a counted term still has its missing docs to count.
                .segmentTerms = totals.numTerms == 0 ? 0 : std::max<int64_t>(segmentTerms, 1),
                .sumDocFreq = totals.sumDocFreq,
                .docsWithField = fieldInfo.docsWithField,
                .domainHasBitset = domainView.bits != nullptr,
                .missingRequested = thisOp().missing,
                .topTermsLegal = allowTopTerms && thisOp().ordMap
                    && thisOp().countOrder.countDescending()
                    && domainView.compCard == 0 && thisOp().reader.liveDocs() == thisOp().reader.maxDoc()
                    && thisOp().limit >= 0 && thisOp().topTermsFillPage(),
                // The all-docs column reads every stored ord, including multiple ords per doc.
                .columnWork = (double)(domainView.compCard == 0 ? fieldInfo.numValues : domainView.card),
                // Forced string all-docs walk/column at one term per doc (2M): 7.6/10.2 ms.
                .walkTermCost = 0.75,
                .complementTermCost = 2.25, // DocFreq + local-to-global drain, forced partial-domain grid.
                .complementValueWork = (double)domainView.compCard,
                .complementSetupWork = domainView.bits ? 0.0 : (double)FixedBitSet::sizeInWords(maxDoc)
            },
            forcedFieldFacetStrategy);
        FieldFacetCountKind strategy = countPlan.strategy;

        if (strategy == FieldFacetCountKind::TOP_TERMS) {
          if (thisOp().missing) {
            data.topTermsMissing +=
                (int64_t)maxDoc - fieldInfo.docsWithField;
          }
          data.topTermsSegs++;
          topTermsSegments[(size_t)segnum] = 1;
          if (profile != nullptr) {
            profile->wire.cardinality = globVals;
            profile->wire.strategy = "toplist";
            profile->details.emplace_back("parent-count=top-terms");
            profile->details.emplace_back(
                "global docFreq top terms, "
                + std::to_string(thisOp().ordMap->topTerms().entries.size())
                + " listed");
          }
          return;
        }

        bool spanRep = isSparseForcedMode(forcedFacetCounterMode);
        MergeableStrData::Rep rep;
        if (spanRep) {
          rep = MergeableStrData::Rep::Span;
        } else {
          // Measured crossovers (counter-rep grid, single segment): vector wins
          // CPU from R = increments/buckets ~= 16; below R ~= 1/20 the sparse
          // reps reach CPU parity and the choice is memory, where skinny's
          // 1 B/ord stays smallest until well past that point - so the hash
          // threshold sits a step below the CPU crossover (1/32), which also
          // hedges the per-value ord mapping sparse reps pay on multi-segment
          // indexes. R understates on multi-segment indexes (errs toward
          // skinny, the memory-safe side); re-tune with the multi-segment lane.
          //
          // The adds depend on the strategy. The column walk adds 1 once per
          // in-domain doc-value: the R >= 16 vector crossover above applies
          // directly. The postings-side strategies emit pre-aggregated
          // counts - at most one add per ord, magnitude ~= domainSize/G - so
          // their add count caps at the bucket count and the vector-vs-skinny
          // question is instead whether the magnitudes fit skinny's u8:
          // vector from avg count >= 256 (small-G cells with big counts,
          // where skinny's every add would spill to its overflow map), skinny
          // below (big-G cells, where vector's O(G) int64 accumulator costs
          // more than the whole complement walk - measured 2.2x at
          // 99%/1M-terms when the per-doc R=16 rule picked vector here).
          bool postingsSide = strategy != FieldFacetCountKind::COLUMN_DOMAIN;
          int64_t adds = postingsSide
              ? std::min((int64_t)domainSize, globVals)
              : (int64_t)domainSize;
          bool wantVec = postingsSide
              ? ((int64_t)domainSize >> 8) >= globVals
              : ((int64_t)domainSize >> 4) >= globVals;
          bool wantHash = (globVals >> 5) >= adds;
          rep =
              forcedFacetCounterMode == FacetCounterMode::FORCE_VECTOR
                  ? MergeableStrData::Rep::Vector
            : forcesSkinnyRep(forcedFacetCounterMode)
                  ? MergeableStrData::Rep::Skinny
            : forcedFacetCounterMode == FacetCounterMode::FORCE_HASH
                  ? MergeableStrData::Rep::Hash
            : wantVec ? MergeableStrData::Rep::Vector
            : wantHash ? MergeableStrData::Rep::Hash
                       : MergeableStrData::Rep::Skinny;
        }

        bool repUpgraded = MergeableStrData::ensureRep(data, rep, globVals);
        auto* countSpan = std::get_if<SpanCounter>(&data.counts);
        auto* countVec = std::get_if<MergeableStrData::CountVector>(&data.counts);
        auto* countMap = std::get_if<MergeableStrData::OrdHash>(&data.counts);
        auto* countSkinny = std::get_if<SkinnyCounter8>(&data.counts);

        const char* wantedRep =
            rep == MergeableStrData::Rep::Vector ? "vector"
          : rep == MergeableStrData::Rep::Hash ? "hash"
          : rep == MergeableStrData::Rep::Skinny ? "skinny"
                                                 : "span";
        const char* usingRep =
            countSpan ? "span"
          : countVec ? "vector"
          : countMap ? "hash"
                     : "skinny";
        if (profile != nullptr) {
          // wire.strategy stays the counter representation.  How the segment was
          // counted is a second, orthogonal dimension, and details is where this
          // proto says it belongs ("terms-index vs column").
          profile->wire.cardinality = globVals;
          profile->wire.strategy = wantedRep;
          profile->details.emplace_back(
              "seg maxOrd=" + std::to_string(segmentTerms)
              + (mapping.bits == 0 ? " ords=identity" : " ords=remapped"));
          if (strategy == FieldFacetCountKind::COLUMN_DOMAIN) {
            profile->details.emplace_back("parent-count=column-domain");
            profile->details.emplace_back(domainDesc(
                domain, fieldInfo.ordColumn()->indexing == field_parts::OrdIndexing::DOC_ID));
          } else if (strategy == FieldFacetCountKind::COLUMN_COMPLEMENT) {
            profile->details.emplace_back("parent-count=column-complement");
            profile->details.emplace_back(domainView.compCard == 0
                ? "all-docs domain, docFreq-only dictionary walk"
                : ((int64_t)domainView.compCard >> 4)
                        >= (int64_t)segmentTerms
                ? "inverted domain view, int32 staging"
                : ((int64_t)segmentTerms >> 5)
                        >= (int64_t)domainView.compCard
                ? "inverted domain view, sorted-hit staging"
                : "inverted domain view, u8 staging");
          } else {
            profile->details.emplace_back("parent-count=term-driven");
            profile->details.emplace_back(
                "per-term smallest-side postings intersection");
          }
          if (!countPlan.forcedFallback.empty()) {
            profile->details.emplace_back(countPlan.forcedFallback);
          }
          if (repUpgraded) {
            profile->details.emplace_back(
                std::string("upgraded shared counters to ") + usingRep);
          } else if (wantedRep != std::string_view(usingRep)) {
            profile->details.emplace_back(
                std::string("want=") + wantedRep + ", found=" + usingRep);
          }
        }

        auto addGlobalCount = [&](int64_t slot, int64_t count) {
          assert(count > 0);
          if (countSpan != nullptr) {
            countSpan->increment(slot, count);
          } else if (countVec != nullptr) {
            (*countVec)[(size_t)slot] += count;
          } else if (countMap != nullptr) {
            (*countMap)[slot] += count;
          } else {
            assert(countSkinny != nullptr);
            countSkinny->increment(slot, count);
          }
        };

        if (strategy != FieldFacetCountKind::COLUMN_DOMAIN) {
          TermsEnum terms(poolGuard.pool(), postingsReader, fieldInfo);
          int64_t nTerms = segmentTerms;

          // One fused pass shared by every postings-side strategy: stream
          // docFreqs in local-ord order, apply the strategy's per-ord count,
          // and add only finished positive counts, mapping just the ords
          // actually emitted. SegmentMergeDriver shares one accumulator
          // across segments, so intermediate complement counts must never
          // reach it - and with counts finished inside the stream, nothing
          // here needs a separate drain pass over ord space.
          OrdMap::SegToGlobal::BulkGlobalOrds mapped(mapping);
          auto emitCounts = [&](auto&& countOf) {
            terms.forEachDocFreq(firstTerm, firstTerm + segmentTerms,
                [&](int64_t localOrd, int32_t docFreq) LUXIR_INLINE {
              int32_t count = countOf(localOrd - firstTerm, docFreq);
              if (count > 0) {
                addGlobalCount(mapped.globalOrd(localOrd) - counted.lo, count);
              }
            });
          };

          if (domainView.compCard == 0) {
            // Shared S2/S3 all-docs path: no ord column or postings enum.
            emitCounts([](int64_t, int32_t docFreq) { return docFreq; });
            if (thisOp().missing) {
              data.missing_num +=
                  (int64_t)maxDoc - fieldInfo.docsWithField;
            }
          } else if (strategy == FieldFacetCountKind::COLUMN_COMPLEMENT) {
            int64_t compMissing = 0;
            OrdColReader ordColReader(postingsReader, fieldInfo);
            bool runColumn = ordRunColumn(fieldInfo);
            // add(slot, count) per run, or add(slot) per value, of the
            // complement's counted values.
            auto stageRuns = [&](auto&& add) {
              stageComplementRuns(domainView, poolGuard.pool(), ordColReader, compMissing,
                                  [&](int64_t localOrd, int32_t count) {
                                    int64_t slot = localOrd - firstTerm;
                                    if (slot >= 0 && slot < segmentTerms) add(slot, count);
                                  });
            };
            // The membership walk dedups ARRAY ords per doc, so this counts
            // the same doc-term pairs as docFreq.
            auto stageValues = [&](auto&& add) {
              auto walk = [&](auto&& visit) {
                forEachComplementOrdValue(domainView, poolGuard.pool(), ordColReader, compMissing,
                                          thisOp().req.memoryTracker, thisOp().facetName, visit);
              };
              if (!narrowed) {
                walk([&](int32_t, int64_t localOrd) LUXIR_INLINE { add(localOrd); });
                return;
              }
              walk([&](int32_t, int64_t localOrd) LUXIR_INLINE {
                uint64_t slot = (uint64_t)(localOrd - firstTerm);
                if (slot < (uint64_t)segmentTerms) add((int64_t)slot);
              });
            };
            // Local staging is a SkinnyCounter, for skinny's reason: a u8
            // per term with per-ord overflow aggregated in its map, so
            // staging stays O(nTerms) no matter how many doc-value pairs
            // the complement holds. The narrowed instantiation keeps
            // overflow entries at 8 bytes; complement counts fit int32 by
            // maxDoc. Unlike the shared accumulator, the emit stream never
            // probes a map: any side set drains ord-sorted and merges by a
            // sentinel compare as the stream passes.
            //
            // The staging rep is picked by the same math as every other
            // counter, using the walk that fills it: compCard per-doc
            // increments over this segment's nTerms buckets. Wide (int32,
            // branch-free) from R >= 16; u8 in the middle band, where
            // 4*nTerms is worth saving and the walk hides the wrap check
            // (u8's wrap branch measured ~3ns/doc, 10-15% of the
            // walk-dominated low-cardinality cells - never pay it to shrink
            // a few-KB array); hash-aggregated below R = 1/32, where even
            // the u8 array's memset outweighs counting the few touched
            // ords. The staging-specific int32-vs-u8 crossover has not been
            // fit; 16 mirrors the shared vector crossover and may sit high.
            bool stageWide = ((int64_t)domainView.compCard >> 4) >= nTerms;
            bool stageSparse = (nTerms >> 5) >= (int64_t)domainView.compCard;
            // The sorted-side sentinel merge is written out in each arm
            // rather than shared through a helper: a lambda indirection in
            // the emit callback measured 5-15% on the O(nTerms) emit loop.
            if (stageWide) {
              std::vector<int32_t> localCounts((size_t)nTerms);
              if (runColumn) {
                stageRuns([&](int64_t slot, int32_t count) { localCounts[(size_t)slot] += count; });
              } else {
                stageValues([&](int64_t slot) LUXIR_INLINE { localCounts[(size_t)slot]++; });
              }
              emitCounts([&](int64_t localOrd, int32_t docFreq) LUXIR_INLINE {
                int32_t complementCount = localCounts[(size_t)localOrd];
                assert(complementCount <= docFreq);
                return docFreq - complementCount;
              });
            } else if (stageSparse) {
              // Collect raw ord hits and aggregate after the walk: the walk
              // callback stays a bare push (a hash probe inlined there
              // measured ~5ms/request at 99%/2Mu), and in this band the
              // sort is small by construction.
              std::vector<std::pair<int32_t, int32_t>> side;
              if (runColumn) {
                // Runs arrive as (ord, count) pairs: aggregate them the same way.
                stageRuns([&](int64_t slot, int32_t count) { side.emplace_back((int32_t)slot, count); });
                std::sort(side.begin(), side.end());
                size_t out = 0;
                for (size_t i = 0; i < side.size(); i++) {
                  if (out != 0 && side[out - 1].first == side[i].first) {
                    side[out - 1].second += side[i].second;
                  } else {
                    side[out++] = side[i];
                  }
                }
                side.resize(out);
              } else {
                std::vector<int32_t> hits;
                hits.reserve((size_t)domainView.compCard);
                stageValues([&](int64_t slot) LUXIR_INLINE { hits.push_back((int32_t)slot); });
                std::sort(hits.begin(), hits.end());
                for (size_t i = 0; i < hits.size();) {
                  size_t j = i + 1;
                  while (j < hits.size() && hits[j] == hits[i]) {
                    j++;
                  }
                  side.emplace_back(hits[i], (int32_t)(j - i));
                  i = j;
                }
              }
              size_t si = 0;
              int64_t next = side.empty()
                  ? std::numeric_limits<int64_t>::max() : side[0].first;
              emitCounts([&](int64_t localOrd, int32_t docFreq) LUXIR_INLINE {
                int32_t complementCount = 0;
                if (localOrd == next) {
                  complementCount = side[si].second;
                  si++;
                  next = si < side.size()
                      ? side[si].first : std::numeric_limits<int64_t>::max();
                }
                // Deleted postings are present in both docFreq and the
                // complement column walk, so the subtraction remains exact.
                assert(complementCount <= docFreq);
                return docFreq - complementCount;
              });
            } else {
              SkinnyCounter<uint8_t, int32_t, int32_t> local((size_t)nTerms);
              if (runColumn) {
                stageRuns([&](int64_t slot, int32_t count) { local.increment((int32_t)slot, count); });
              } else {
                stageValues([&](int64_t slot) LUXIR_INLINE { local.increment((int32_t)slot); });
              }
              std::vector<std::pair<int32_t, int32_t>> side(
                  local.overflow.begin(), local.overflow.end());
              std::sort(side.begin(), side.end());
              size_t si = 0;
              int64_t next = side.empty()
                  ? std::numeric_limits<int64_t>::max() : side[0].first;
              emitCounts([&](int64_t localOrd, int32_t docFreq) LUXIR_INLINE {
                int32_t complementCount = local.counts[(size_t)localOrd];
                if (localOrd == next) {
                  complementCount += side[si].second;
                  si++;
                  next = si < side.size()
                      ? side[si].first : std::numeric_limits<int64_t>::max();
                }
                assert(complementCount <= docFreq);
                return docFreq - complementCount;
              });
            }

            if (thisOp().missing) {
              int64_t docsWithValueInComplement =
                  domainView.compCard - compMissing;
              int64_t docsWithValueInDomain =
                  fieldInfo.docsWithField - docsWithValueInComplement;
              assert(docsWithValueInDomain >= 0
                     && docsWithValueInDomain <= domainView.card);
              data.missing_num +=
                  domainView.card - docsWithValueInDomain;
            }
          } else {
            domainView.materializeBits(poolGuard.pool());
            emitCounts([&](int64_t, int32_t docFreq) {
              DocsOnlyEnum postings(terms);
              return countTermInDomain(domainView, postings, docFreq);
            });
            if (thisOp().missing) {
              DocsReader docsReader(postingsReader, fieldInfo);
              data.missing_num +=
                  countMissingInDomain(domainView, docsReader);
            }
          }
          return;
        }

        int64_t missing_num = 0;
        // A run-encoded column counts a run at a time: one add per run
        // that meets the domain, of its in-domain doc count. With adds
        // that few, the per-value tuning below (lanes, local staging) has
        // nothing to amortize.
        if (ordRunColumn(fieldInfo)) {
          data.missing_num += countRuns(domain, postingsReader, fieldInfo, mapping, counted, maxDoc,
                                        countSpan, countVec, countMap, countSkinny);
          if (profile != nullptr) profile->details.emplace_back("run-encoded column, one add per run");
          return;
        }
        if (spanRep) {
          MergeableStrData::ensureRep(data, MergeableStrData::Rep::Span, globVals);
          assert(countSpan != nullptr);
          if (forcedFacetCounterMode == FacetCounterMode::SPAN_GLOBAL) {
            forEachColumnSlot(false, missing_num, [&](int32_t docid, int64_t ord) LUXIR_INLINE {
                unused(docid);
                countSpan->increment(ord);
              });
          } else {
            std::vector<uint32_t> localCounts(segmentTerms);
            forEachColumnSlot(true, missing_num, [&](int32_t docid, int64_t localOrd) LUXIR_INLINE {
                unused(docid);
                localCounts[(size_t)localOrd]++;
              });
            forEachMappedOrd(localCounts.size(),
                             [&](size_t localOrd, int64_t globalOrd) {
              uint32_t c = localCounts[localOrd];
              if (c > 0) {
                countSpan->increment(globalOrd, (int64_t)c);
              }
            });
          }
          data.missing_num += missing_num;
          return;
        }

        if (countVec) {
          // A vector means many increments per counter, and back-to-back
          // increments of one counter wait on each other's stores: with few
          // hot counters that chain is the walk's critical path. While the
          // segment's counters fit COUNTER_LANE_BYTES, each value counts into
          // one of COUNTER_LANES copies, picked by its doc's low bits, and the
          // drain sums them. A remapped segment likewise counts dense local
          // ords and drains them to global ords once; an identity segment with
          // a single lane counts straight into the global vector.
          // TODO: we have a countVec, but if we wanted a map, that means we
          // should probably not do 2 pass.  Unclear how often this happens.
          // for single-valued, we could get away with int32_t
          int64_t segTerms = segmentTerms;
          int32_t laneMask =
              segTerms * COUNTER_LANES * (int64_t)sizeof(int64_t)
                      <= COUNTER_LANE_BYTES
                  ? COUNTER_LANES - 1 : 0;
          bool stage = mapping.bits != 0 || laneMask != 0;
          std::vector<int64_t> localCounts(
              stage ? (size_t)segTerms * (size_t)(laneMask + 1) : 0);
          int64_t* counts = stage ? localCounts.data() : countVec->data();
          forEachColumnSlot(stage, missing_num, [&](int32_t docid, int64_t ord) LUXIR_INLINE {
              counts[(int64_t)(docid & laneMask) * segTerms + ord]++;
            });
          if (stage) {
            forEachMappedOrd((size_t)segTerms,
                             [&](size_t localOrd, int64_t globalOrd) {
              int64_t count = 0;
              for (int32_t lane = 0; lane <= laneMask; lane++) {
                count += localCounts[(size_t)lane * (size_t)segTerms + localOrd];
              }
              if (count > 0) {
                (*countVec)[globalOrd] += count;
              }
            });
          }

        } else if (countMap) {
          forEachColumnSlot(false, missing_num, [&](int32_t docid, int64_t ord) LUXIR_INLINE {
              unused(docid);
              (*countMap)[ord]++;
            });
        } else {
          assert(countSkinny);
          // Stage in local ord space first (then drain once per distinct ord)
          // only when the ords are remapped (bits != 0 - identity makes it moot)
          // and enough repeats are expected to amortize. SKINNY_GLOBAL/LOCAL
          // force the strategy for measuring the crossover; AUTO uses the
          // repeats>2 heuristic (domainSize/nTerms > 2).
          FacetCounterMode skinnyMode = forcedFacetCounterMode;
          bool useLocal =
              skinnyMode == FacetCounterMode::SKINNY_GLOBAL ? false
            : skinnyMode == FacetCounterMode::SKINNY_LOCAL  ? (mapping.bits != 0)
            : (mapping.bits != 0 && (domainSize >> 1) >= segmentTerms);
          if (useLocal) {
            std::vector<uint8_t> localCounts(segmentTerms);
            forEachColumnSlot(true, missing_num, [&](int32_t docid, int64_t localOrd) LUXIR_INLINE {
              unused(docid);
              if (++localCounts[localOrd] == 0) {
                countSkinny->increment(mapping.globalOrd(firstTerm + localOrd) - counted.lo,
                                       std::numeric_limits<uint8_t>::max() + 1);
              }
            });
            forEachMappedOrd(localCounts.size(), [&](size_t localOrd, int64_t globalOrd) {
              auto count = localCounts[localOrd];
              if (count > 0) {
                countSkinny->increment(globalOrd, count);
              }
            });
          } else {
            // Not many repeats expected, so just collect global ords directly.
            forEachColumnSlot(false, missing_num, [&](int32_t docid, int64_t ord) LUXIR_INLINE {
                unused(docid);
                countSkinny->increment(ord);
              });
          }
        }
        data.missing_num += missing_num;
    }

    void facetResult(std::unique_ptr<MergeableStrData> mergedData) {
      auto limit = thisOp().limit;

      auto missing_count = mergedData->missing_num;

      int64_t numSegments = (int64_t)thisOp().reader.segments().size();
      bool allTopTerms = mergedData->topTermsSegs > 0
          && mergedData->topTermsSegs + mergedData->segsWithoutTerms == numSegments;
      if (allTopTerms) {
        missing_count += mergedData->topTermsMissing;
      } else if (mergedData->topTermsSegs > 0) {
        // RootOp domains are uniform when there are no deletes, but filtered
        // and nested domains can cover a whole segment and only part of another.
        // Keep this slow replay so deferred segments cannot be dropped.  The
        // deferred segments' topTermsMissing is simply dropped on the floor -
        // the replay recomputes it into missing_num.
        mergedData->topTermsSegs = 0;
        for (int32_t segnum = 0; segnum < numSegments; segnum++) {
          if (topTermsSegments[(size_t)segnum] == 0) continue;
          topTermsSegments[(size_t)segnum] = 0;
          // TOP_TERMS required a full maxDoc domain and a reader without
          // deletes, so null is the same domain and cannot outlive its owner.
          countSegment(*mergedData, segnum, nullptr, nullptr, false);
        }
        missing_count = mergedData->missing_num;
      }

      // Counts for the selected values, filled from the live counter below.
      std::vector<int64_t> pinCounts;
      bool haveOrdCounts =
          allTopTerms
          || !std::holds_alternative<std::monostate>(mergedData->counts);
      auto ordCounts = thisOp().ordCountSink(haveOrdCounts);
      if (haveOrdCounts) {
        auto* mapCounts = std::get_if<MergeableStrData::OrdHash>(&mergedData->counts);
        auto* skinnyCounts = std::get_if<SkinnyCounter8>(&mergedData->counts);
        auto* vecCounts = std::get_if<MergeableStrData::CountVector>(&mergedData->counts);
        auto* spanCounts = std::get_if<SpanCounter>(&mergedData->counts);

        // What each selected value counted, read straight from the counter
        // before collection folds its overflow and clears those slots. This is
        // what lets everything below take its early exits: the page no longer
        // has to be collected in full just because a value is pinned.
        if (!thisOp().pinnedBuckets.empty() && allTopTerms) {
          // TOP_TERMS only carries the natural page. Selected values use the
          // exact point stats resolved with their ords, so an unlisted tail
          // does not disable the whole-index shortcut.
          pinCounts.reserve(thisOp().pinnedBuckets.size());
          for (const auto& pin : thisOp().pinnedBuckets) {
            pinCounts.push_back(pin.indexDocFreq);
          }
        } else if (!thisOp().pinnedBuckets.empty()) {
          pinCounts.reserve(thisOp().pinnedBuckets.size());
          for (const auto& pin : thisOp().pinnedBuckets) {
            int64_t count = 0;
            if (pin.ord.has_value()) {
              int64_t ord = *pin.ord - thisOp().counted.lo;
              if (mapCounts) {
                auto it = mapCounts->find(ord);
                if (it != mapCounts->end()) count = it->second;
              } else if (vecCounts) {
                if (ord >= 0 && (size_t)ord < vecCounts->size()) {
                  count = (*vecCounts)[ord];
                }
              } else if (skinnyCounts) {
                if (ord >= 0 && (size_t)ord < skinnyCounts->max) {
                  count = skinnyCounts->total(ord);
                }
              } else if (spanCounts) {
                if (ord >= 0 && (size_t)ord < spanCounts->maxOrd) {
                  count = spanCounts->total(ord);
                }
              }
            }
            pinCounts.push_back(count);
          }
        }
        // Collect nonzero counts first. Explicit mincount=0 pads zero-count
        // buckets after sorting/truncating the competitive nonzero buckets.
        // sum_other_counts sums counts below mincount too; the page drops them.
        auto min = thisOp().otherCount ? 1 : std::max<int64_t>(thisOp().minCount, 1);
        bool shortcuts = thisOp().pageFloorShortcuts();

        if (allTopTerms) {
          assert(thisOp().ordMap != nullptr);
          // The sink applies term_filter.
          for (const auto& entry : thisOp().ordMap->topTerms().entries) {
            if (entry.df < min) break;
            if ((int64_t)ordCounts.size() == limit) break;
            ordCounts.add(entry.ord, entry.df);
          }
        } else if (thisOp().termFilter != nullptr) {
          collectFiltered(*mergedData, *thisOp().termFilter, min, shortcuts ? limit : -1, ordCounts);
        } else if (mapCounts) {
          for (auto& [val, count] : *mapCounts) {
            if (count >= min) {
              ordCounts.add(val, count);
            }
          }
        } else if (vecCounts) {
          for (size_t i = 0; i < vecCounts->size(); i++) {
            if ((*vecCounts)[i] >= min) {
              ordCounts.add(i, (*vecCounts)[i]);
            }
          }
        } else if (skinnyCounts) {
          // first go over the overflow counts
          for (auto [ord, count] : skinnyCounts->overflow) {
            count += skinnyCounts->counts[ord];
            skinnyCounts->counts[ord] = 0;
            if (count >= min) {
              ordCounts.add(ord, count);
            }
          }

          // if we are sorting by count descending and have a limit, we can stop if the overflow
          // counts are enough to fill the limit.
          if (shortcuts && limit != -1
              && (int64_t)ordCounts.size() >= limit) {
            // already have enough counts, from overflow, and they are guaranteed to be larger than anything that didn't overflow.
          } else {
            for (size_t ord = 0; ord < skinnyCounts->counts.size(); ord++) {
              auto count = skinnyCounts->counts[ord];
              if (count >= min) {
                ordCounts.add(ord, count);
              }
            }
          }
        } else if (spanCounts) {
          collectSparseCounts(*spanCounts, min, limit, ordCounts, shortcuts);
        } else {
          assert(false);
        }

        // Bench-only exact per-request counter footprint (set LUXIR_FACET_BYTES).
        // Process RSS is too coarse for the sparse-cell wins this counter targets,
        // so report the chosen rep's heap bytes directly. Cached env read = off-path.
        static const bool logFacetBytes = std::getenv("LUXIR_FACET_BYTES") != nullptr;
        if (logFacetBytes && !allTopTerms) {
          const char* repName = "?";
          size_t bytes = 0;
          if (mapCounts) {
            repName = "hash";
            bytes = mapCounts->bucket_count()
                  * (sizeof(MergeableStrData::OrdHash::value_type) + 1);
          } else if (vecCounts) {
            repName = "vector";
            bytes = vecCounts->capacity() * sizeof(int64_t);
          } else if (skinnyCounts) {
            repName = "skinny";
            bytes = skinnyCounts->counts.capacity()
                  + skinnyCounts->overflow.bucket_count()
                      * (sizeof(std::pair<int64_t, int64_t>) + 1);
          } else if (spanCounts) {
            repName = "span";
            bytes = spanCounts->bytesUsed();
          }
          int64_t numOrds = thisOp().ordMap ? thisOp().ordMap->numOrds() : 0;
          LOG_WARN("FACETBYTES field={} rep={} numOrds={} emitted={} bytes={}",
                   thisOp().fieldName, repName, numOrds, ordCounts.size(), bytes);
        }

      }

      mergedData.reset();
      auto page = ordCounts.finish(pinCounts);
      std::optional<int64_t> total;
      if (allTopTerms && thisOp().otherCount) {
        // The page came from the index-wide list: no deletes and no filter,
        // so every value's count is its document frequency.
        total = 0;
        for (int32_t segnum = 0; segnum < numSegments; segnum++) {
          if (const auto* info = thisOp().ordFieldInfo(segnum)) *total += info->indexedTotals().sumDocFreq;
        }
      }
      emitPage(std::move(page), missing_count, ordCounts.other(total));
    }

    // Streams the counted ords term_filter can keep into the sink, which
    // applies the filter itself. Counters are indexed from counted.lo. Dense
    // ones are walked only over the
    // filter's ord intervals; sparse ones are probed per accepted ord when
    // the filter is narrower than what they hold.
    LUXIR_NOINLINE void collectFiltered(MergeableStrData& data, const FacetOrdFilter& filter,
                                        int64_t min, int64_t limit, OrdCountSink& sink) {
      struct {
        OrdCountSink& sink;
        int64_t base;
        void add(int64_t slot, int64_t count) { sink.add(base + slot, count); }
        size_t size() const { return sink.size(); }
      } out{sink, thisOp().counted.lo};
      auto* mapCounts = std::get_if<MergeableStrData::OrdHash>(&data.counts);
      auto* skinnyCounts = std::get_if<SkinnyCounter8>(&data.counts);
      auto* vecCounts = std::get_if<MergeableStrData::CountVector>(&data.counts);
      auto* spanCounts = std::get_if<SpanCounter>(&data.counts);
      auto forEachRangeOrd = [&](size_t size, auto&& visit) {
        for (const auto& interval : filter.ranges()) {
          size_t end = std::min((size_t)(interval.hi - out.base), size);
          for (size_t ord = (size_t)(interval.lo - out.base); ord < end; ord++) visit((int64_t)ord);
        }
      };
      if (vecCounts) {
        forEachRangeOrd(vecCounts->size(), [&](int64_t ord) {
          int64_t count = (*vecCounts)[(size_t)ord];
          if (count >= min) out.add(ord, count);
        });
      } else if (skinnyCounts) {
        // As the unfiltered walk: overflowed ords first, which outcount every
        // ord that did not overflow.
        for (auto [ord, count] : skinnyCounts->overflow) {
          count += skinnyCounts->counts[ord];
          skinnyCounts->counts[ord] = 0;
          if (count >= min) out.add(ord, count);
        }
        if (limit == -1 || (int64_t)out.size() < limit) {
          forEachRangeOrd(skinnyCounts->counts.size(), [&](int64_t ord) {
            int64_t count = skinnyCounts->counts[(size_t)ord];
            if (count >= min) out.add(ord, count);
          });
        }
      } else if (mapCounts) {
        if (filter.width() < (int64_t)mapCounts->size()) {
          forEachRangeOrd(std::numeric_limits<size_t>::max(), [&](int64_t ord) {
            auto it = mapCounts->find(ord);
            if (it != mapCounts->end() && it->second >= min) out.add(ord, it->second);
          });
        } else {
          for (auto& [ord, count] : *mapCounts) {
            if (count >= min) out.add(ord, count);
          }
        }
      } else if (spanCounts) {
        if (filter.width() < (int64_t)spanCounts->distinct()) {
          forEachRangeOrd(spanCounts->maxOrd, [&](int64_t ord) {
            int64_t count = spanCounts->total(ord);
            if (count >= min) out.add(ord, count);
          });
        } else {
          collectSparseCounts(*spanCounts, min, limit, out);
        }
      } else {
        assert(false);
      }
    }

    void emitPage(std::vector<FinalizedFacetBucket<int64_t>> finalized,
                  int64_t missingCount, std::optional<int64_t> other) {

      auto pool = MemPool::threadLocalPoolGuard();
      OrdMapStr labels(pool.pool(), thisOp().ordMap.get(), thisOp().reader, thisOp().segInfos);
      emitCountPage<std::string>(finalized, missingCount, other,
          [&](const auto& bucket) { return thisOp().label(bucket.pinned()
              ? thisOp().pinnedBuckets[bucket.pinIndex].key : labels.ordToStr(*bucket.key)); },
          [this](auto& buckets) { executeResultChildren(buckets); });
      if (thisOp().typed) {
        auto& out = *slotArm<api::FacetResult>(nullptr);
        auto& mr = op.req.lastResponse->mr;
        out.typed = thisOp().typed;
        if (out.bucket_ids) {
          auto labels = std::get<api::ColStr>(out.bucket_ids->kind).v;
          auto* text = build::allocArray(out.text, labels.size(), mr);
          std::ranges::transform(labels, text, [&](std::string_view value) {
            return build::arenaStr(mr, quoteTypedValue(value));
          });
        }
      }
    }


    void facetResult2(std::unique_ptr<MergeableFieldFacetInline> mergedData) {
      if (thisOp().termFilter != nullptr) {
        facetResult2Filtered(std::move(mergedData), *thisOp().termFilter);
        return;
      }
      auto poolGuard = MemPool::threadLocalPoolGuard();
      OrdMapStr labels(poolGuard.pool(), thisOp().ordMap.get(),
                       thisOp().reader, thisOp().segInfos);
      std::vector<std::optional<int64_t>> pins;
      pins.reserve(thisOp().pinnedBuckets.size());
      for (const auto& pin : thisOp().pinnedBuckets) pins.push_back(pin.ord);
      auto* counts = &mergedData->counts;
      int64_t numOrds = thisOp().ordMap ? thisOp().ordMap->numOrds() : 0;
      inlineResult<std::string>(std::move(mergedData), pins,
          [&](const auto& bucket) {
            return thisOp().label(bucket.pinned()
                ? thisOp().pinnedBuckets[bucket.pinIndex].key
                : labels.ordToStr(*bucket.key));
          }, [this](auto& buckets) { executeResultChildren(buckets); },
          std::less<int64_t>{}, AcceptAnyFacetKey{},
          [counts, numOrds](bool descending, size_t need, auto&& emit) {
            size_t emitted = 0;
            for (int64_t i = 0; i < numOrds && emitted < need; i++) {
              int64_t ord = descending ? numOrds - 1 - i : i;
              if (counts->contains(ord)) continue;
              emit(ord);
              emitted++;
            }
          });
    }

    // facetResult2 under term_filter. There is no page floor here, so the
    // term tier runs once, ascending, over the ords the filter's intervals
    // keep. Out of line, so the unfiltered page keeps its inlining.
    LUXIR_NOINLINE void facetResult2Filtered(std::unique_ptr<MergeableFieldFacetInline> mergedData,
                                             const FacetOrdFilter& filter) {
      auto poolGuard = MemPool::threadLocalPoolGuard();
      OrdMapStr labels(poolGuard.pool(), thisOp().ordMap.get(),
                       thisOp().reader, thisOp().segInfos);
      std::vector<std::optional<int64_t>> pins;
      pins.reserve(thisOp().pinnedBuckets.size());
      for (const auto& pin : thisOp().pinnedBuckets) pins.push_back(pin.ord);
      auto accept = filter.select([&](auto&& visit) {
        mergedData->counts.forEachEntry([&](int64_t key, char*) { visit(key); });
      }, labels);
      auto* counts = &mergedData->counts;
      inlineResult<std::string>(std::move(mergedData), pins,
          [&](const auto& bucket) {
            return thisOp().label(bucket.pinned()
                ? thisOp().pinnedBuckets[bucket.pinIndex].key
                : labels.ordToStr(*bucket.key));
          }, [this](auto& buckets) { executeResultChildren(buckets); },
          std::less<int64_t>{}, [&](int64_t key) { return accept(key); },
          [&](bool descending, size_t need, auto&& emit) {
            // Accepted ords come ascending: with value descending every one
            // is a candidate, otherwise the first `need` win.
            FacetOrdFilter::Terms terms(filter, filter.hasTermTier() ? &labels : nullptr);
            size_t emitted = 0;
            terms.forEachAccepted([&](int64_t ord) {
              if (counts->contains(ord)) return true;
              emit(ord);
              return descending || ++emitted < need;
            });
          });
    }


    // Build every returned bucket's domain for every segment in one pass over
    // the facet field's ord column, instead of one term seek plus postings
    // intersection per bucket.  Indexed [segment * numBuckets + owner], which is
    // what the bucket-domain executor asks for.
    //
    // A document reaches a builder at most once: the membership walk dedups
    // ARRAY terms; the segment-to-global mapping is injective.  DocSetBuilder's
    // debug monotonicity assert covers the claim.
    std::vector<DomainHandle> ordColumnBucketDomains(
        std::span<const SelectedFacetBucket<std::string_view>> buckets) {
      size_t numBuckets = buckets.size();
      size_t numSegments = input.size();
      std::vector<DomainHandle> domains(numSegments * numBuckets);
      auto selected = StrFacetSelectedOrdMap::selectedBuckets(buckets);

      for (size_t segnum = 0; segnum < numSegments; segnum++) {
        auto& segment = thisOp().reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        auto poolGuard = MemPool::threadLocalPoolGuard();
        // Reserved up front: DocSetBuilder holds a pointer into its own
        // optional bitset, so it must never be reallocated once built into.
        std::vector<DocSetBuilder> builders;
        builders.reserve(numBuckets);
        for (size_t i = 0; i < numBuckets; i++) builders.emplace_back(maxDoc);

        if (auto* info = thisOp().ordFieldInfo((int32_t)segnum)) {
          OrdColReader ordColReader(segment.postingsReader(), *info);
          auto mapping = thisOp().ordMap->getSegToGlobal((int32_t)segnum);
          StrFacetSelectedOrdMap selectedMap(mapping, selected);
          int64_t missing_num = 0;
          DocSet* domain = input[segnum].get();
          selectedMap.visit([&](const auto& ownerOfOrd) {
            // A run is a doc range with one owner: add it whole.
            if (forEachOrdRun(
                    domain, ordColReader, OrdMap::SegToGlobal::identity(), maxDoc,
                    missing_num, [&](int64_t localOrd, const OrdRun& run) {
                      int32_t owner = StrFacetSelectedOrdMap::owner(ownerOfOrd, localOrd);
                      if (owner >= 0) addOrdRun(builders[(size_t)owner], run);
                    })) {
              return;
            }
            // Whether a doc has a selected owner is hard to predict, so those
            // that have one are first put together without a branch.
            constexpr int32_t BLOCK = 256;
            int32_t docs[BLOCK];
            int32_t owners[BLOCK];
            int32_t size = 0;
            auto flush = [&]() {
              for (int32_t i = 0; i < size; i++) builders[(size_t)owners[i]].add(docs[i]);
              size = 0;
            };
            forEachOrdDocument(
                domain, ordColReader, OrdMap::SegToGlobal::identity(), maxDoc,
                missing_num, thisOp().req.memoryTracker, thisOp().facetName,
                [&](int32_t docid, int64_t localOrd) LUXIR_INLINE {
                  docs[size] = docid;
                  owners[size] = StrFacetSelectedOrdMap::owner(ownerOfOrd, localOrd);
                  size += owners[size] >= 0;
                  if (size == BLOCK) flush();
                });
            flush();
          });
        }

        for (size_t i = 0; i < numBuckets; i++) {
          domains[segnum * numBuckets + i] =
              DomainHandle(builders[i].build()).scoped(segment);
        }
      }
      return domains;
    }

    // Domain size, index size and returned coverage, for the bucket-domain
    // construction choice.
    struct BucketDomainCost {
      int64_t domainDocs = 0;
      int64_t maxDocs = 0;
      int64_t selectedDocs = 0;
    };

    BucketDomainCost bucketDomainCost(
        std::span<const SelectedFacetBucket<std::string_view>> buckets) {
      BucketDomainCost cost;
      for (size_t segnum = 0; segnum < input.size(); segnum++) {
        int32_t segmentMax =
            thisOp().reader.segments()[segnum].maxDoc();
        cost.maxDocs += segmentMax;
        DocSet* domain = input[segnum].get();
        cost.domainDocs += domain != nullptr ? domain->card() : segmentMax;
      }
      for (const auto& bucket : buckets) cost.selectedDocs += bucket.count;
      return cost;
    }

    void executeResultChildren(
        std::span<const SelectedFacetBucket<std::string_view>> buckets) {
      if (feedOps.empty()) return;

      bool tryReplay = thisOp().ordMap != nullptr
          && (forcedFacetFeedStrategy
                  == FacetFeedStrategy::STRING_COLUMN_REPLAY
              || (forcedFacetFeedStrategy == FacetFeedStrategy::AUTO
                  && feedOps.size() == 1));
      if (tryReplay) {
        StringFacetColumnSource source{
            .segInfos = thisOp().segInfos,
            .ordMap = *thisOp().ordMap,
            .domains = input,
            .buckets = buckets
        };
        FacetChildContext context{.parent = *this, .stringColumn = &source};
        std::vector<std::unique_ptr<FacetChildExecutor>> bindings;
        bindings.reserve(feedOps.size());
        for (auto& [name, child] : feedOps) {
          unused(name);
          auto* binding = child->bindFacetChild(context);
          if (binding == nullptr
              || binding->feedKind()
                     != FacetFeedKind::STRING_COLUMN_REPLAY) {
            bindings.clear();
            break;
          }
          bindings.emplace_back(binding);
        }
        bool forced = forcedFacetFeedStrategy
            == FacetFeedStrategy::STRING_COLUMN_REPLAY;
        bool dominant = bindings.size() == feedOps.size()
            && std::ranges::all_of(bindings, [](const auto& binding) {
              return binding->dominatesBucketDomains();
            });
        if (bindings.size() == feedOps.size()
            && (forced || dominant)) {
          if (profileRun != nullptr) {
            for (auto& piece : profileRun->pieces) {
              piece.details.emplace_back(
                  "result-feed=string-column-replay");
            }
          }
          for (auto& binding : bindings) binding->execute();
          return;
        }
      }

      bool ordColumnDomains = false;
      if (thisOp().ordMap != nullptr && !buckets.empty()
          && forcedFacetBucketDomainSource
                 != FacetBucketDomainSource::POSTINGS) {
        auto cost = bucketDomainCost(buckets);
        ordColumnDomains = forcedFacetBucketDomainSource
                == FacetBucketDomainSource::ORD_COLUMN
            || StrFacetBucketDomainPlan::ordColumnBeatsPostings(
                   cost.domainDocs, cost.selectedDocs, cost.maxDocs,
                   (int64_t)buckets.size(), (int64_t)input.size());
      }

      if (profileRun != nullptr) {
        for (auto& piece : profileRun->pieces) {
          // The merge callback proves all piece detail writes are finished,
          // but a final ExecutionProfileScope may not yet have set complete.
          // Do not read that non-atomic lifecycle flag here.
          piece.details.emplace_back("result-feed=bucket-domains");
          piece.details.emplace_back(
              ordColumnDomains ? "bucket-domain-source=ord-column"
                               : "bucket-domain-source=postings");
        }
      }

      std::vector<SearchOp*> children;
      children.reserve(feedOps.size());
      for (auto& [name, child] : feedOps) {
        unused(name);
        children.push_back(child);
      }

      // Each bucket domain has a single use: table entries are handed over,
      // and postings domains are materialized one at a time.
      std::vector<DomainHandle> built;
      if (ordColumnDomains) built = ordColumnBucketDomains(buckets);

      FacetBucketBlockExecutor::execute<std::string_view>(
          *this, children, buckets, *op.view,
          {FacetBucketProducer::INDEPENDENT, FacetBucketConcurrency::ANY},
          [&](size_t segnum, auto block, FacetBucketFeed feed) {
            auto* info = thisOp().ordFieldInfo((int32_t)segnum);
            for (size_t i = 0; i < block.size(); i++) {
              feed(i, ordColumnDomains
                  ? std::move(built[segnum * buckets.size()
                                    + (size_t)block[i].owner.value])
                  : materializeTermDomain((int32_t)segnum, info, block[i].key,
                                          input[segnum].get()));
            }
          }, FacetBucketBlockExecutor::BINDING_BYTES, input,
          [this](size_t segnum, auto block, DomainHandle eligibility, FacetBucketFeed feed) {
            this->identityDomains(segnum, block, std::move(eligibility), feed, thisOp().ordMap);
          });
    }
  };

  class ReplayResultWriter : public Calculator {
    StrFacetOp& child;

  public:
    ReplayResultWriter(StrFacetOp& child, Calculator& parent,
                       int64_t numSlots)
        : Calculator(child, &parent, -1, numSlots), child(child) {}

    luxir::api::Val* getTargetForSub(
        SearchResponse* resp, SearchOp& sub) override {
      unused(resp);
      unused(sub);
      return nullptr;
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domain) override {
      unused(tg);
      unused(segnum);
      unused(domain);
      assert(false);
    }

    void finish(
        StrFacetReplayBank::Rows rows,
        std::span<const int64_t> missingCounts,
        std::span<const SelectedFacetBucket<std::string_view>> buckets) {
      assert(rows.size() == buckets.size());
      assert(missingCounts.size() == buckets.size());
      auto& mr = child.req.lastResponse->mr;
      auto* target = getTarget(nullptr, [&](luxir::api::Val& val) {
        auto& arr = oneofMut<luxir::api::ArrVal>(val);
        if (arr.v.empty()) build::allocArray(arr.v, buckets.size(), mr);
      });
      auto& arr = oneofMut<luxir::api::ArrVal>(*target);

      auto poolGuard = MemPool::threadLocalPoolGuard();
      OrdMapStr ordMapStr(poolGuard.pool(), child.ordMap.get(),
                         *child.view, child.segInfos);
      // term_filter: one term-tier pass over every row's ords, and one
      // ascending accepted-ord stream for every row's zero-count padding.
      std::optional<FacetOrdFilter::Selection> selection;
      std::optional<FacetOrdFilter::Terms> terms;
      if (const auto* filter = child.termFilter) {
        selection.emplace(filter->select([&](auto&& visit) {
          for (const auto& row : rows) {
            for (auto [ord, count] : row) visit(ord);
          }
        }, ordMapStr));
        terms.emplace(*filter, filter->hasTermTier() ? &ordMapStr : nullptr);
      }
      std::vector<std::pair<std::string, int64_t>> countVec;
      for (const auto& bucket : buckets) {
        int32_t owner = bucket.owner.value;
        int32_t output = bucket.output.value;
        assert(owner >= 0 && owner < (int32_t)rows.size());
        assert(output >= 0 && output < (int32_t)arr.v.size());
        auto& ordCounts = rows[(size_t)owner];
        auto finalized = child.finalizeOrdCounts(ordCounts, true,
            selection ? &*selection : nullptr, terms ? &*terms : nullptr);
        countVec.clear();
        countVec.reserve(finalized.size());
        for (const auto& result : finalized) {
          assert(!result.pinned() && result.key.has_value());
          countVec.emplace_back(
              child.label(ordMapStr.ordToStr(*result.key)), result.count);
        }
        auto& facetResultProto = oneofMut<luxir::api::FacetResult>(
            const_cast<luxir::api::Val&>(arr.v[(size_t)output]));
        child.emitFieldBuckets(facetResultProto, countVec, mr);
        if (child.missing) {
          facetResultProto.missing = missingCounts[(size_t)owner];
        }
      }
    }
  };

  class ColumnReplayExecutor : public FacetChildExecutor {
    StrFacetOp& child;
    SearchOp::Calculator& parent;
    StringFacetColumnSource source;
    StrFacetSelectedOrdMap::Selected selectedBuckets;
    ExecutionProfileRun* profileRun;
    int64_t domainDocs = 0;
    int64_t maxDocs = 0;
    int64_t expectedUpdates = 0;

    using ArrayChildOrds = boost::unordered_flat_set<int32_t, boost::hash<int32_t>,
        std::equal_to<int32_t>, std::pmr::polymorphic_allocator<int32_t>>;

    template <typename Visit>
    static bool LUXIR_NOINLINE visitArrayChildOrds(
        OrdColReader& column, OrdColReader::Iterator& iter,
        const OrdMap::SegToGlobal& mapping, ArrayChildOrds& seen, Visit&& visit) {
      auto [start, end] = column.getStartEndValueRank(iter.rank());
      seen.clear();
      for (int64_t rank = start; rank < end; rank++) {
        int32_t ord = iter.values().valueAt(rank);
        if (seen.insert(ord).second) visit(mapping.globalOrd((int64_t)ord - 1));
      }
      return start != end;
    }

    template <bool ChildMulti, typename Visit>
    static bool visitChildOrds(
        int32_t docid, OrdColReader& childColumn,
        OrdColReader::Iterator& childIterator,
        const OrdMap::SegToGlobal& childMapping, ArrayChildOrds* arraySeen,
        Visit&& visit) {
      if (childIterator.docId() < docid) childIterator.advance(docid);
      if (childIterator.docId() != docid) return false;
      if constexpr (!ChildMulti) {
        int32_t storedOrd = childIterator.value<false>();
        if (storedOrd == 0) return false;
        visit(childMapping.globalOrd((int64_t)storedOrd - 1));
        return true;
      } else {
        if (childColumn.multiArray()) {
          assert(arraySeen != nullptr);
          return visitArrayChildOrds(childColumn, childIterator, childMapping, *arraySeen,
                                    std::forward<Visit>(visit));
        }
        auto [start, end] = childColumn.getStartEndValueRank(
            childIterator.rank());
        for (int64_t rank = start; rank < end; rank++) {
          int32_t storedOrd = childIterator.values().valueAt(rank);
          visit(childMapping.globalOrd((int64_t)storedOrd - 1));
        }
        return start != end;
      }
    }

    template <bool TrackProfile, bool ChildPresent, bool ChildMulti,
              typename Bank, typename SelectedMap>
    void replayValues(
        Bank& bank, const SelectedMap& selectedMap,
        OrdColReader& parentColumn, int32_t maxDoc, DocSet* domain,
        OrdColReader* childColumn, OrdColReader::Iterator* childIterator,
        const OrdMap::SegToGlobal* childMapping,
        std::vector<int64_t>& missingCounts,
        int64_t& routedDocs, int64_t& routedValues, ArrayChildOrds* arraySeen = nullptr) {
      int64_t numChildOrds = child.ordMap->numOrds();
      forEachSelectedBucketDoc(
          domain, parentColumn, maxDoc, selectedMap, child.req.memoryTracker, child.facetName,
          [&](int32_t docid,
              std::span<const int32_t> owners) LUXIR_INLINE {
            if constexpr (TrackProfile) routedDocs++;
            bool haveChildValue = false;
            if constexpr (ChildPresent) {
              haveChildValue = visitChildOrds<ChildMulti>(
                  docid, *childColumn, *childIterator, *childMapping, arraySeen,
                  [&](int64_t ord) LUXIR_INLINE {
                    for (int32_t owner : owners) {
                      StrFacetReplayBank::increment(
                          bank, owner, ord, numChildOrds);
                    }
                    if constexpr (TrackProfile) {
                      routedValues += (int64_t)owners.size();
                    }
                  });
            }
            if (!haveChildValue && child.missing) {
              for (int32_t owner : owners) {
                missingCounts[(size_t)owner]++;
              }
            }
          });
    }

    template <bool TrackProfile, typename Bank, typename SelectedMap>
    void LUXIR_NOINLINE replayArrayValues(
        Bank& bank, const SelectedMap& selectedMap,
        OrdColReader& parentColumn, int32_t maxDoc, DocSet* domain,
        OrdColReader& childColumn, OrdColReader::Iterator& childIterator,
        const OrdMap::SegToGlobal& childMapping, std::vector<int64_t>& missingCounts,
        int64_t& routedDocs, int64_t& routedValues) {
      FacetCountResource resource(child.req.memoryTracker, child.facetName, "facet document dedup");
      ArrayChildOrds seen(&resource);
      replayValues<TrackProfile, true, true>(bank, selectedMap, parentColumn, maxDoc, domain,
          &childColumn, &childIterator, &childMapping, missingCounts, routedDocs, routedValues, &seen);
    }

    template <bool TrackProfile, typename Bank>
    void replaySegment(Bank& bank,
                       std::vector<int64_t>& missingCounts,
                       int32_t segnum) {
      auto& segment = child.reader.segments()[(size_t)segnum];
      int32_t maxDoc = segment.maxDoc();
      auto profile = parent.profilePiece(
          TrackProfile ? profileRun : nullptr, segnum);
      int64_t routedDocs = 0;
      int64_t routedValues = 0;

      auto* parentInfo = source.segInfos.at((size_t)segnum);
      const auto* parentOrds = parentInfo ? parentInfo->ordColumn() : nullptr;
      if (!parentOrds) return;
      auto* childFieldInfo = child.ordFieldInfo(segnum);
      bool childFieldFound = childFieldInfo != nullptr;
      std::optional<OrdColReader> childColumn;
      std::optional<OrdColReader::Iterator> childIterator;
      if (!childFieldFound && !child.missing) {
        if constexpr (TrackProfile) {
          if (auto* piece = profile.get()) {
            piece->details.emplace_back(
                "feed=string-column-replay, child=absent, skipped");
          }
        }
        return;
      }

      auto& postingsReader = segment.postingsReader();
      OrdColReader parentColumn(postingsReader, *parentInfo);
      auto parentMapping = source.ordMap.getSegToGlobal(segnum);
      StrFacetSelectedOrdMap selected(parentMapping, selectedBuckets);
      auto childMapping = child.ordMap->getSegToGlobal(segnum);
      if (childFieldFound) {
        childColumn.emplace(postingsReader, *childFieldInfo);
        childIterator.emplace(*childColumn);
      }

      selected.visit([&](const auto& selectedMap) {
        DocSet* domain = source.domains[(size_t)segnum].get();
        if (!childFieldFound) {
          replayValues<TrackProfile, false, false>(
              bank, selectedMap, parentColumn, maxDoc, domain,
              nullptr, nullptr, nullptr, missingCounts,
              routedDocs, routedValues);
        } else if (childColumn->multiValued() && childColumn->multiArray()) {
          replayArrayValues<TrackProfile>(
              bank, selectedMap, parentColumn, maxDoc, domain,
              *childColumn, *childIterator, childMapping,
              missingCounts, routedDocs, routedValues);
        } else if (childColumn->multiValued()) {
          replayValues<TrackProfile, true, true>(
              bank, selectedMap, parentColumn, maxDoc, domain,
              &*childColumn, &*childIterator, &childMapping,
              missingCounts, routedDocs, routedValues);
        } else {
          replayValues<TrackProfile, true, false>(
              bank, selectedMap, parentColumn, maxDoc, domain,
              &*childColumn, &*childIterator, &childMapping,
              missingCounts, routedDocs, routedValues);
        }
      });

      if constexpr (TrackProfile) {
        if (auto* piece = profile.get()) {
          piece->details.emplace_back(std::format(
              "feed=string-column-replay, selector={}, parent={}, child={}, "
              "routed-docs={}, routed-values={}",
              selected.dense() ? "dense" : "sparse",
              parentColumn.multiValued() ? "multi" : "single",
              childFieldFound
                  ? (childColumn->multiValued() ? "multi" : "single")
                  : "absent",
              routedDocs, routedValues));
        }
      }
    }

  public:
    ColumnReplayExecutor(StrFacetOp& child,
                         SearchOp::Calculator& parent,
                         const StringFacetColumnSource& source)
        : child(child), parent(parent), source(source),
          selectedBuckets(
              StrFacetSelectedOrdMap::selectedBuckets(source.buckets)),
          profileRun(nullptr) {
      __int128 selectedRoutes = 0;
      for (const auto& bucket : source.buckets) {
        selectedRoutes += bucket.count;
      }
      __int128 childValues = 0;
      for (size_t segnum = 0; segnum < source.domains.size(); segnum++) {
        int32_t segmentMax = child.reader.segments()[segnum].maxDoc();
        maxDocs += segmentMax;
        DocSet* domain = source.domains[segnum].get();
        domainDocs += domain != nullptr ? domain->card() : segmentMax;
        auto* info = child.ordFieldInfo((int32_t)segnum);
        if (!info) continue;
        childValues += info->numValues;
      }
      __int128 estimate = maxDocs > 0
          ? (selectedRoutes * childValues + maxDocs - 1) / maxDocs
          : 0;
      expectedUpdates = (int64_t)std::min<__int128>(
          estimate, std::numeric_limits<int64_t>::max());
    }

    FacetFeedKind feedKind() const override {
      return FacetFeedKind::STRING_COLUMN_REPLAY;
    }

    bool dominatesBucketDomains() const override {
      return StrFacetColumnReplayPlan::dominatesBucketDomains(
          source.ordMap.numOrds(), child.ordMap->numOrds(),
          domainDocs, maxDocs, (int64_t)source.buckets.size(),
          expectedUpdates);
    }

    void execute() override {
      int32_t numOwners = (int32_t)source.buckets.size();
      if (numOwners == 0) return;
      profileRun = child.addExecutionProfileRun();

      StrFacetReplayBank bank(
          numOwners, child.ordMap->numOrds(), expectedUpdates);
      if (profileRun != nullptr) {
        for (auto& piece : profileRun->pieces) {
          piece.details.emplace_back(std::format(
              "bank={}, owners={}, child-ords={}, expected-updates={}",
              StrFacetReplayBank::strategyName(bank.effectiveStrategy()),
              numOwners, child.ordMap->numOrds(), expectedUpdates));
        }
      }
      std::vector<int64_t> missingCounts((size_t)numOwners);
      if (profileRun != nullptr) {
        bank.visit([&](auto& concreteBank) {
          for (int32_t segnum = 0;
               segnum < (int32_t)source.domains.size(); segnum++) {
            replaySegment<true>(concreteBank, missingCounts, segnum);
          }
        });
      } else {
        bank.visit([&](auto& concreteBank) {
          for (int32_t segnum = 0;
               segnum < (int32_t)source.domains.size(); segnum++) {
            replaySegment<false>(concreteBank, missingCounts, segnum);
          }
        });
      }

      ReplayResultWriter writer(child, parent, numOwners);
      writer.finish(bank.drain(), missingCounts, source.buckets);
    }
  };

  FacetChildExecutor* bindFacetChild(
      const FacetChildContext& context) override {
    if (inputDomain != nullptr || bucketDomain != nullptr || needsStructuralScope) return nullptr;
    if (countDistinct != nullptr || context.stringColumn == nullptr || ordMap == nullptr
        || !subOps.empty() || !inlineSubOps.empty() || !fieldFacet.sort.empty()
        || fieldFacet.sum_other_counts.value_or(false)) {
      return nullptr;
    }
    for (const auto& bucket : context.stringColumn->buckets) {
      if (!bucket.id.has_value()) return nullptr;
    }
    return new ColumnReplayExecutor(*this, context.parent,
                                    *context.stringColumn);
  }

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots,
      const StructuralConstraint* structural = nullptr) override {
    if (countDistinct != nullptr) return new DistinctCalc<true>(
        *this, parent, slot, numSlots, ordMap, {}, structural);
    return new Calc(*this, parent, slot, numSlots, structural);
  }

  // Retained by one bucket binding while its segments are fed: the
  // calculator, the count state merged across segments, and the per-segment
  // handles its result children read. Count storage is bounded over the
  // representations countSegment may pick for this ord space: a vector only
  // when forced or when some segment is large enough for the column walk's
  // R >= 16 crossover, otherwise skinny's byte per ord. Hash and span
  // counters grow with the bucket's own values and, as for IntFacetReq's
  // hash, are not charged.
  size_t facetBucketResidentBytes() const override {
    int64_t numOrds = ordMap ? ordMap->numOrds() : 0;
    if (countDistinct != nullptr) {
      return saturatingAdd(sizeof(DistinctCalc<true>), distinctBindingBytes({true, 0, (uint64_t)numOrds}));
    }
    size_t bytes = sizeof(Calc);
    if (inlineSubOps.empty()) {
      int64_t maxDoc = 0;
      for (auto& segment : reader.segments()) {
        maxDoc = std::max<int64_t>(maxDoc, segment.maxDoc());
      }
      int64_t counters = counted.hi - counted.lo;
      bool vector = forcedFacetCounterMode == FacetCounterMode::FORCE_VECTOR
          || (maxDoc >> 4) >= counters;
      bytes = saturatingAdd(bytes, saturatingMultiply((size_t)counters,
          vector ? sizeof(int64_t) : sizeof(uint8_t)));
    } else {
      size_t stride = sizeof(int64_t);
      for (auto& [name, child] : inlineSubOps) {
        stride = saturatingAdd(stride, child->inlineEntryBytes());
      }
      if (inlineAllCandidate) {
        // calcAll may promote the remaining inlinable sub-ops.
        for (auto& [name, child] : subOps) {
          if (child->canInlineInBucket()) {
            stride = saturatingAdd(stride, child->inlineEntryBytes());
          }
        }
      }
      bytes = saturatingAdd(bytes,
          FacetEntryTable::residentBytes(stride, numOrds));
    }
    if (!subOps.empty()) {
      bytes = saturatingAdd(bytes,
          saturatingMultiply(reader.segments().size(), sizeof(DomainHandle)));
    }
    return bytes;
  }
};

} // namespace luxir
