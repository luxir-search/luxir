// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/ops/FacetOp.h"
#include "luxir/search/RangeFacetCountWindow.h"

namespace luxir {

// A contributor owns missing independently of its raw-value cell window.
struct IntFacetRangeReq::DataCounts : MergeableData {
  RangeFacetCountWindow window;
  int64_t missing_num = 0;
  // Inline sub-op entries keyed by cell lower fence (init()).
  std::unique_ptr<InlineData> inlineData;
  explicit DataCounts(IntFacetRangeReq& op)
      : window(*op.grid, op.req.memoryTracker, std::format("facet '{}'", op.name)) {}
  static DataCounts* merge(DataCounts* a, DataCounts* b) {
    if (a->window.size() < b->window.size()) std::swap(a, b);
    a->window.mergeFrom(b->window);
    a->missing_num += b->missing_num;
    mergeInlineData(a->inlineData, b->inlineData);
    return a;
  }
};

// The growing policy owns only storage and the finalized layout. Segment
// delivery, retained domains, result children and routing use the fixed base.
template <bool Distinct>
struct IntFacetRangeReq::GrowingStorage {
  using Data = std::conditional_t<Distinct, DistinctFacetCounts, DataCounts>;
  static constexpr bool growing = true;
  RequestMemResource resource;
  std::pmr::vector<int64_t> layout;
  int64_t gap = 0;
  std::atomic<size_t> observed{0};
  std::atomic<size_t> retainedInputs{0};
  std::pmr::vector<RangeFacetRun> runs;

  explicit GrowingStorage(SearchOp& op)
      : resource(op.req.memoryTracker, std::format("facet '{}'", op.name), "facet range layout"),
        layout(&resource), runs(&resource) {}
  static void initialize(FixedBucketFacetReq&, Data&) {}
  void observe(const Data& data) {
    size_t bytes = sizeof(Data) + resource.bytes();
    if constexpr (Distinct) bytes += data.residentBytes();
    else bytes += data.window.residentBytes();
    size_t previous = observed.load(std::memory_order_relaxed);
    while (previous < bytes && !observed.compare_exchange_weak(previous, bytes, std::memory_order_relaxed)) {}
  }
  static Data* create(FixedBucketFacetReq& op, DistinctFacetMode) {
    auto& range = (IntFacetRangeReq&)op;
    if constexpr (Distinct) return new Data(range.req.memoryTracker,
        std::format("facet '{}'", range.name), forcedDistinctFacetMode,
        *range.grid, range.groupDimension());
    else return new Data(range);
  }
  template <typename Emit>
  void finish(FixedBucketFacetReq& op, Data& data, Emit&& emit) {
    auto release = scope_guard([&]() noexcept {
      decltype(layout) empty(&resource);
      layout.swap(empty);
      decltype(runs) emptyRuns(&resource);
      runs.swap(emptyRuns);
    });
    observe(data);
    auto& range = (IntFacetRangeReq&)op;
    auto& window = [&]() -> auto& {
      if constexpr (Distinct) return *data.cellWindow();
      else return data.window;
    }();
    if constexpr (Distinct) {
      data.widen(range.wideningStart, range.wideningEnd);
      data.finish();
    } else data.window.widen(range.wideningStart, range.wideningEnd);
    layout.reserve(window.size() + 1);
    for (size_t i = 0; i < window.size(); i++) layout.push_back(window.lowerFence(i));
    if (!window.empty()) layout.push_back(range.grid->next(range.grid->floor(layout.back())).key);
    if (!layout.empty()) for (int64_t civil : range.grid->skippedCalendarCells(layout.front(), layout.back())) {
      range.record.warnOnce("calendar_bucket_skipped",
          "facet '" + std::string(range.name) + "': calendar bucket "
          + formatEpochMillisIso8601(civil).substr(0, 10)
          + " skipped: no such local day in " + range.grid->timeZone().name());
    }
    gap = layout.empty() ? 0 : range.grid->affineGap(layout.front(), layout.back()).value_or(0);
    if (!gap) runs = range.grid->runs(layout, &resource);
    std::pmr::vector<int64_t> distinctCounts(&resource);
    CountView merged;
    if constexpr (Distinct) {
      distinctCounts.reserve(window.size());
      for (size_t i = 0; i < window.size(); i++) distinctCounts.push_back(data.count(layout[i]));
      merged = {distinctCounts, data.missing()};
    } else merged = {window.counts(), data.missing_num};
    observe(data);
    emit(merged);
  }
  size_t bucketCount(const FixedBucketFacetReq&) const { return layout.empty() ? 0 : layout.size() - 1; }
  std::pmr::vector<uint8_t> pinned(const FixedBucketFacetReq& op) {
    return std::pmr::vector<uint8_t>(bucketCount(op), 0, &resource);
  }
  std::pmr::vector<size_t> emitted(FixedBucketFacetReq& op, CountView merged, std::span<const uint8_t>) {
    std::pmr::vector<size_t> result(&resource);
    for (size_t i = 0; i < merged.counts.size(); i++) if (merged.counts[i] >= op.minCount) result.push_back(i);
    return result;
  }
  void emit(FixedBucketFacetReq& op, api::FacetResult& result, CountView merged,
            std::span<const size_t> emitted, std::pmr::memory_resource& mr) {
    ((IntFacetRangeReq&)op).emitRangeResult(result, merged, emitted, mr, layout);
  }
};

template <bool Distinct, bool Floating>
class IntFacetRangeReq::DataCalc : public FixedBucketFacetReq::Calc<Distinct, GrowingStorage<Distinct>> {
  using Base = FixedBucketFacetReq::Calc<Distinct, GrowingStorage<Distinct>>;
  using Data = typename Base::Data;
  IntFacetRangeReq& rangeOp() { return (IntFacetRangeReq&)this->getOp(); }
  FieldType::Type rangeOpType() const { return ((IntFacetRangeReq&)this->op).valueType; }

  bool finite(int64_t value) const {
    if constexpr (!Floating) return true;
    if (rangeOpType() == FieldType::Type::FLOAT) {
      return std::isfinite(sortableInt32ToFloat((int32_t)value));
    }
    return std::isfinite(sortableInt64ToDouble(value));
  }

  // WHOLE when a zone's [min, max] lies inside one grid cell. Its bounds can
  // come from docs outside the domain, so classifying never throws: a bound
  // the grid rejects decodes, and only an in-domain value fails.
  IntZoneVerdict cellZone(const RangeFacetGrid& grid, const RangeFacetCountWindow& window,
                          int64_t min, int64_t max) {
    if constexpr (Floating) {
      if (!finite(min) || !finite(max)) return IntZoneVerdict::VALUES;
    }
    // The directory is one contiguous run of cells, so a bound outside it
    // lies in a different cell from a bound inside it.
    auto first = window.find(min), last = window.find(max);
    if (first || last) {
      return first && last && *first == *last
          ? IntZoneVerdict::WHOLE : IntZoneVerdict::VALUES;
    }
    auto [lowest, highest] = grid.valueBounds();
    if (min < lowest || max > highest) return IntZoneVerdict::VALUES;
    try {
      return max < grid.next(grid.floor(min)).key
          ? IntZoneVerdict::WHOLE : IntZoneVerdict::VALUES;
    } catch (const std::runtime_error&) {
      return IntZoneVerdict::VALUES;
    }
  }

  // The record of a segment that countPoints can count.
  const DecodedFieldRecord* pointsInfo(int32_t segnum) {
    if constexpr (Distinct) return nullptr;
    const auto* info = rangeOp().pointsFacetInfo(segnum);
    return info && info->scalarBounds() ? info : nullptr;
  }

  // The segment's extrema within `clip`, and whether the grid holds them: the
  // edges between bounds it does not hold are only known to countPoints.
  struct ClippedBounds { int64_t lo, hi; bool held; };
  ClippedBounds clippedBounds(const DecodedFieldRecord& info, const PointsReader::ValueRange* clip) {
    auto [lo, hi] = *info.scalarBounds();
    if (clip) {
      lo = std::max(lo, clip->lo);
      hi = std::min(hi, clip->hi);
    }
    auto [lowest, highest] = rangeOp().grid->valueBounds();
    return {lo, hi, lo >= lowest && hi <= highest && finite(lo) && finite(hi)};
  }

  // Counts the segment's cells from its points fences, over the documents
  // with a value in `clip` (null: every document).
  void countPoints(DataCounts& data, int32_t segnum, const DecodedFieldRecord& info,
                   const PointsReader::ValueRange* clip) {
    auto& range = rangeOp();
    auto& segment = range.reader.segments()[(size_t)segnum];
    auto [lo, hi] = *info.scalarBounds();
    auto pool = MemPool::threadLocalPoolGuard();
    luxir::ColumnRange held;
    // Without a read ahead, one read of all leaves is better than one per edge.
    bool windowed = !range.req.hasReadPinLimit() && clippedBounds(info, clip).held;
    PointsReader points(segment.postingsReader(), info,
                        windowed ? PointsReader::windowIfCached(segment.postingsReader(), info, held) : nullptr);
    if (points.pointCount() != (uint64_t)info.numValues) {
      throw std::runtime_error("IntFacetRangeReq: points/column value count mismatch");
    }
    // A document in the clip has a value.
    if (!clip) data.missing_num += segment.maxDoc() - info.docsWithField;
    skipCount(SkipStats::rangeFacetPointsArms);
    auto residual = pool.pool().make_span<uint32_t>(points.maxPointsPerLeaf());
    auto raw = pool.pool().make_span<int64_t>(points.maxPointsPerLeaf());
    int64_t least = lo, greatest = hi;
    if (clip) {
      least = std::max(least, clip->lo);
      greatest = std::min(greatest, clip->hi);
    }
    if constexpr (Floating) if (!finite(lo) || !finite(hi)) {
      double max = range.valueType == FieldType::FLOAT
          ? (double)std::numeric_limits<float>::max() : std::numeric_limits<double>::max();
      least = std::max(least, range.grid->encode(-max));
      greatest = std::min(greatest, range.grid->encode(max));
    }
    if (least != lo || greatest != hi) {
      // The extrema of the values left, which are occupied as the segment's are.
      auto span = points.fenceRange(least, greatest);
      if (span.empty) return;
      if (least != lo) {
        size_t count = points.decodeLeafValuesInto(span.firstLeaf, raw, residual);
        auto first = std::lower_bound(raw.begin(), raw.begin() + count, least);
        if (first == raw.begin() + count || *first > greatest) return;
        lo = *first;
      }
      if (greatest != hi) {
        size_t count = points.decodeLeafValuesInto(span.lastLeaf, raw, residual);
        hi = *std::prev(std::upper_bound(raw.begin(), raw.begin() + count, greatest));
      }
    }

    // Exact extrema are occupied. Extend through the grid once;
    // reuse that canonical fence window for ordinal counting, including
    // when this contributor already owns other segments' cells.
    auto& window = data.window;
    window.observe(lo);
    window.observe(hi);
    size_t first = window.observe(lo), last = window.observe(hi);
    int64_t end = range.grid->next(range.grid->floor(hi)).key;
    PointsReader::OrdinalCursor ordinals(points, clip, residual, raw);
    uint64_t ordinal = ordinals.next(window.cellKey(first));
    for (size_t i = first; i <= last; i++) {
      int64_t edge = i == last ? end : window.cellKey(i + 1);
      uint64_t next = ordinals.next(edge);
      window.entry(i) += (int64_t)(next - ordinal);
      ordinal = next;
    }
  }

  void addReadAhead(NumericReadAhead& ahead, int32_t segnum, const SearchOp::Calculator::SegmentInput& input) override {
    auto& range = rangeOp();
    range.addCountReads(ahead, segnum, pointsInfo(segnum), input,
        input.range && this->takesColumnRange(segnum, *input.range),
        [&](const DecodedFieldRecord& info, const PointsReader::ValueRange* clip) -> NumericReadAhead::Edges {
          auto [lo, hi, held] = clippedBounds(info, clip);
          if (!held || lo > hi) return [](NumericReadAhead::Edge) {};
          return [grid = &*range.grid, lo, hi, clip = clip ? std::optional(*clip) : std::nullopt](NumericReadAhead::Edge edge) {
            visitClipped(clip, edge, [&](auto next) {
              for (auto cell = grid->floor(lo); cell.key <= hi;) {
                if (!next(cell.key)) return;
                cell = grid->next(cell);
              }
            });
          };
        });
  }

  bool collectsColumnRange(int32_t segnum) override { return pointsInfo(segnum) != nullptr; }

  void collectColumnRange(Data& data, int32_t segnum, const PointsReader::ValueRange& range) override {
    if constexpr (!Distinct) countPoints(data, segnum, *pointsInfo(segnum), &range);
  }

  void collectSegment(Data& data, int32_t segnum, const DomainHandle& base) override {
    auto* domain = base.get();
    auto& range = rangeOp();
    if constexpr (Distinct) {
      int64_t missing = 0;
      range.template collectGroups<true>(data, segnum, domain, [&](auto group, auto add, auto) {
        range.facetSegIntCol(domain, segnum, missing,
            [&](int32_t doc, int64_t value) LUXIR_INLINE {
              if constexpr (Floating) if (!finite(value)) return;
              add(value, group(doc));
            });
      });
      if (range.missing && missing != 0) range.template collectGroups<true>(data, segnum, domain,
          [&](auto group, auto, auto missingBucket) {
            range.forEachMissing(domain, segnum, range.numberFieldInfo(segnum),
                [&](int32_t doc) { missingBucket(group(doc)); });
          });
    } else {
      if (!range.inlineSubOps.empty()) {
        collectInline(data, segnum, domain);
        return;
      }
      if (const auto* info = domain ? nullptr : pointsInfo(segnum)) {
        countPoints(data, segnum, *info, nullptr);
        return;
      }
      // A zone inside one grid cell counts without a decode (cellZone).
      struct WindowCounter {
        DataCalc& calc;
        const RangeFacetGrid& grid;
        RangeFacetCountWindow& window;
        int64_t zoneMin = 0;
        static constexpr bool needsDocs() { return false; }
        IntZoneVerdict zone(int64_t min, int64_t max) {
          zoneMin = min;
          return calc.cellZone(grid, window, min, max);
        }
        void run(const IntZoneRun& run) {
          window.add(zoneMin, run.count);
          skipCount(SkipStats::rangeFacetZoneRuns);
        }
        LUXIR_INLINE void value(int64_t, int64_t value) {
          if constexpr (Floating) if (!calc.finite(value)) return;
          window.add(value);
        }
        // A DICT block's values, counted per dictionary value.
        void valueCount(int64_t value, int64_t count) {
          if constexpr (Floating) if (!calc.finite(value)) return;
          window.add(value, count);
        }
      } counter{*this, *range.grid, data.window};
      if (range.facetSegIntZones(domain, segnum, data.missing_num, counter)) return;
      // observe() may rebase the directory. Dedup by the stable cell key,
      // then increment the index from this observation before the next value.
      size_t index = 0;
      range.facetSegIntBuckets(domain, segnum, data.missing_num,
          [&](int64_t value) -> std::optional<int64_t> {
            if constexpr (Floating) if (!finite(value)) return std::nullopt;
            index = data.window.observe(value);
            return data.window.cellKey(index);
          }, [&](int32_t, int64_t) LUXIR_INLINE { data.window.entry(index)++; });
    }
  }

  // Counts and inline metrics in one walk, entries keyed by the cell's lower
  // fence. A zone inside one cell counts without a decode and feeds its docs
  // to the metrics as one run.
  LUXIR_NOINLINE void collectInline(DataCounts& data, int32_t segnum, DocSet* domain) {
    auto& range = rangeOp();
    auto& window = data.window;
    this->withInlineSegment(data.inlineData, segnum, domain,
        [&](InlineData&, InlineFeed& feed) {
          if (feed.keyed) {
            struct Visitor {
              static constexpr bool needsDocs() { return true; }
              DataCalc& calc;
              const RangeFacetGrid& grid;
              RangeFacetCountWindow& window;
              InlineFeed& feed;
              int64_t zoneMin = 0;
              IntZoneVerdict zone(int64_t min, int64_t max) {
                zoneMin = min;
                return calc.cellZone(grid, window, min, max);
              }
              void run(const IntZoneRun& run) {
                size_t index = window.observe(zoneMin);
                window.entry(index) += run.count;
                feed.run(window.cellKey(index), run);
                skipCount(SkipStats::rangeFacetZoneRuns);
              }
              LUXIR_INLINE void value(int64_t doc, int64_t value) {
                if constexpr (Floating) if (!calc.finite(value)) return;
                size_t index = window.observe(value);
                window.entry(index)++;
                feed.add(window.cellKey(index), (int32_t)doc);
              }
            } visitor{*this, *range.grid, window, feed};
            if (range.facetSegIntZones(domain, segnum, data.missing_num, visitor)) return;
          }
          // observe() may rebase the directory: key by the stable lower fence.
          size_t index = 0;
          range.facetSegIntBuckets(domain, segnum, data.missing_num,
              [&](int64_t value) -> std::optional<int64_t> {
                if constexpr (Floating) if (!finite(value)) return std::nullopt;
                index = window.observe(value);
                return window.cellKey(index);
              }, [&](int32_t doc, int64_t key) LUXIR_INLINE {
                window.entry(index)++;
                feed.add(key, doc);
              });
        });
  }

  void feedBucketDomains(size_t segnum,
      std::span<const SelectedFacetBucket<size_t>> block, FacetBucketFeed feed) override {
    rangeOp().feedRangeDomains(segnum, block, this->input[segnum], feed,
        {this->storage.layout, this->storage.gap, this->storage.runs}, false);
  }
  void feedIdentityDomains(size_t segnum,
      std::span<const SelectedFacetBucket<size_t>> block, DomainHandle eligibility,
      FacetBucketFeed feed) override {
    rangeOp().feedRangeDomains(segnum, block, std::move(eligibility), feed,
        {this->storage.layout, this->storage.gap, this->storage.runs}, true);
  }
public:
  using Base::Base;
};

size_t IntFacetRangeReq::facetBucketResidentBytes() const {
  if (!grid) return FixedBucketFacetReq::facetBucketResidentBytes();
  // Unknown extents are priced by their initial directory, never by the
  // field-wide span or the cap. Actual allocations use the request breaker.
  size_t bytes = countDistinct ? sizeof(DataCalc<true>) + sizeof(DistinctFacetCounts)
      + distinctBindingBytes({true, 0, 8})
      : sizeof(DataCalc<false>) + sizeof(DataCounts) + 8 * sizeof(int64_t);
  if (!subOps.empty()) bytes = saturatingAdd(bytes, reader.segments().size() * sizeof(DomainHandle));
  return bytes;
}

SearchOp::Calculator* IntFacetRangeReq::createDataCalculator(
    Calculator* parent, int64_t slot, int64_t numSlots,
    const StructuralConstraint* structural) {
  bool floating = valueType == FieldType::Type::FLOAT || valueType == FieldType::Type::DOUBLE;
  if (countDistinct) {
    if (floating) return new DataCalc<true, true>(*this, parent, slot, numSlots, structural);
    return new DataCalc<true>(*this, parent, slot, numSlots, structural);
  }
  if (floating) return new DataCalc<false, true>(*this, parent, slot, numSlots, structural);
  return new DataCalc<false>(*this, parent, slot, numSlots, structural);
}

} // namespace luxir
