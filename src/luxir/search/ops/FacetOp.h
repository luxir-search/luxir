// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <atomic>
#include <functional>
#include <set>
#include <string_view>
#include <vector>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>

#include "luxir/api/luxir_types.hpp"
#include "luxir/search/DocSet.h"
#include "luxir/search/IndexReader.h"
#include "FacetEmit.h"
#include "FacetExecution.h"
#include "DistinctFacetCounts.h"
#include "FacetTermFilter.h"
#include "SearchOp.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/DocsReader.h"
#include <limits>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/schema/Schema.h"
#include "luxir/search/OrdMapStr.h"
#include "luxir/search/RangeFacetGrid.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/util/AtomicMerger.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/SegmentMergeDriver.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/search/ops/FacetKeyWalk.h"
#include "luxir/search/ops/StrFacetReplay.h"
#include "luxir/util/Signal.h"

namespace luxir {



class FacetReq : public SearchOp {
public:
  bool needsCompleteBucketInput() const override {
    // Facets open result children after their last segment feed. A nested
    // reset must still be able to recover its ancestors on earlier segments.
    return (needsStructuralScope && !subOps.empty()) || SearchOp::needsCompleteBucketInput();
  }

  // A leaf facet counts each segment into its own merged state, as at the
  // top level, and its counts merge exactly in any order. Its segment pass
  // may run query state (bucket weights, group keys) that only one task may
  // use per segment, so bindings never share a segment.
  FacetBucketConcurrency facetBucketConcurrency() const override {
    return facetBucketSegmentLocal() ? FacetBucketConcurrency::SEGMENTS
                                     : FacetBucketConcurrency::SERIAL;
  }

  const CollapsePlan* countDistinct = nullptr;
  std::shared_ptr<const FacetGroupPlan> groupPlan;
  // RUN requires every group's matching docs to form one run in exactly one
  // segment. Index sorting alone is insufficient: it also needs ownership or
  // a key-ordered merge across segments.
  static constexpr bool isContiguous = false;
  FacetDimension groupDimension() const {
    assert(groupPlan->bound);
    return groupPlan->dimension;
  }

  template <bool Growing = false, typename Visit>
  void collectGroups(DistinctFacetCounts& data, int32_t segnum, DocSet* domain, Visit&& visit) {
    auto pool = MemPool::threadLocalPoolGuard();
    CollapseKeyReader keys(*countDistinct);
    keys.withWalk(segnum, domain, [&](auto read) {
      auto collect = [&](auto add, auto missing) {
        if constexpr (std::is_same_v<std::invoke_result_t<decltype(read), int32_t>, const CollapseKey*>) {
          int32_t previous = -1;
          GroupIdentity saved{GroupIdentity::DROP};
          visit([&](int32_t doc) {
            if (doc != previous) { saved = data.identity(*groupPlan, read(doc)); previous = doc; }
            return saved;
          }, add, missing);
        } else visit(read, add, missing);
      };
      if constexpr (Growing) data.collectValues(collect);
      else data.collect(collect);
    });
  }
  IndexReader& reader;
  std::string_view fieldName;
  int64_t limit;
  int64_t minCount; // minimum count for a facet to be included in the result
  bool missing;

  std::string_view facetName;
  IndexReader::FieldSegments segInfos;
  ValueNature outputNature = ValueNature::NUMBER;
  FieldType::Type valueType = FieldType::NONE;

  // Hands `emit` the decoder from an encoded column value to its output:
  // sortable bits back to float/double, date ticks in the request's date
  // mode, integers as stored.
  template <typename Emit>
  void withValueOutput(std::pmr::memory_resource& mr, Emit emit) const {
    switch (valueType) {
      case FieldType::FLOAT:
        emit([](int64_t value) { return sortableInt32ToFloat((int32_t)value); });
        break;
      case FieldType::DOUBLE:
        emit([](int64_t value) { return sortableInt64ToDouble(value); });
        break;
      default:
        withNatureOutput<int64_t>(outputNature, flags, mr, [this] { return fieldName; }, emit);
        break;
    }
  }

  template <typename Label>
  void emitFieldBuckets(api::FacetResult& result,
                        const std::vector<std::pair<Label, int64_t>>& buckets,
                        std::pmr::memory_resource& mr) const {
    if constexpr (std::is_same_v<Label, int64_t>) {
      withValueOutput(mr, [&](auto output) {
        emitBuckets(result, buckets, mr, output);
      });
    } else withNatureOutput<std::string_view>(outputNature, flags, mr, [this] { return fieldName; }, [&](auto output) {
      emitBuckets(result, buckets, mr, output);
    });
  }

  const DecodedFieldRecord* numberFieldInfo(int32_t segnum) const {
    const auto* info = segInfos.at((size_t)segnum);
    return info && info->numberColumn() ? info : nullptr;
  }

  const DecodedFieldRecord* ordFieldInfo(int32_t segnum) const {
    const auto* info = segInfos.at((size_t)segnum);
    return info && info->ordColumn() ? info : nullptr;
  }

  FacetReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view, std::string_view fieldName, std::string_view facetName,
    int64_t limit, int64_t minCount, bool missing)
    : SearchOp(req, view, facetName), reader(*view), fieldName(fieldName), limit(limit), minCount(minCount), missing(missing),
      facetName(facetName), segInfos(fieldName.empty() ? IndexReader::FieldSegments{} : reader.field(fieldName)) {
    if (!fieldName.empty()) {
      auto& type = *req.schema->getFieldTypeEx(fieldName);
      valueType = type.type();
      outputNature = type.valueNature();
    }
  }

  virtual ~FacetReq() = default;

  size_t distinctBindingBytes(FacetDimension values) const {
    if (DistinctFacetCounts::select(values, groupDimension(), isContiguous) == DistinctFacetMode::PAGED) {
      uint64_t groups = groupDimension().size;
      uint64_t words = groups / 64 + (groups % 64 != 0);
      return saturatingMultiply((size_t)(values.size + 1),
          (size_t)(words * 8 + (words / 64 + (words % 64 != 0) + 1) * sizeof(uint64_t*)));
    }
    // HASH grows with this bucket's touched pairs, just as a document facet's
    // hash grows with its touched values. Do not price the entire index into
    // every child binding; actual growth is enforced by the request breaker.
    return 0;
  }

  // Distinct missing counts need document identities, not a scalar missing
  // total. The column presence set is independent of bucket/range predicates.
  void forEachMissing(DocSet* domain, int32_t segnum, const DecodedFieldRecord* info, auto&& accept) {
    auto& segment = reader.segments()[(size_t)segnum];
    if (!info) {
      forEachDomainDoc(domain, segment.maxDoc(), accept);
      return;
    }
    DocsReader docs(segment.postingsReader(), *info);
    const auto* bitmap = docs.bitset();
    if (!bitmap) return;
    screaming::BitSet::Iterator values(*bitmap);
    forEachDomainDoc(domain, segment.maxDoc(), [&](int32_t doc) {
      if (values.val() < doc) values.advance(doc);
      if (values.val() != doc) accept(doc);
    });
  }

  void init() override {
    for (const auto& [childName, child] : subOps) {
      if (!child->canEmitAsBucketChild()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': child op '" + std::string(childName)
            + "' cannot emit per bucket");
      }
    }
    SearchOp::init();
  }

  // The points format here is the same one-dimensional numeric format used
  // by range counts. Other points shapes must use the column predicate.
  static bool numericIdentityPoints(const DecodedFieldRecord& info) {
    return info.points() && FieldType::isNumericColumn(info.type);
  }

  // Value counts are document counts when every present doc has one value,
  // even if the segment uses the multi-valued column representation.
  static bool valuesAreDocuments(const DecodedFieldRecord& info) {
    return info.numValues == info.docsWithField;
  }

  // Compare a block's shared column pass with its points fences before
  // constructing one predicate supplier per bucket.
  bool numericIdentitiesLead(size_t segment, const DecodedFieldRecord& info, DocSet* eligibility,
      size_t count, std::function_ref<PointsReader::ValueRange(size_t)> bounds);

  // Uncached predicate execution owns the indexed representation choice.
  DomainHandle numericPredicateIdentity(size_t segment, int64_t lo, int64_t hi,
                                       DocSet* eligibility);

  // Open the segment column. An absent field adds the
  // whole domain to missing_num; otherwise the visitor owns the column walk.
  bool withIntColumn(DocSet* domain, int32_t segnum, int64_t& missing_num,
                     auto&& visitColumn) {
    auto& segment = reader.segments()[segnum];
    int32_t maxDoc = segment.maxDoc();
    auto* info = numberFieldInfo(segnum);
    if (!info) {
      // field absent in this segment: every in-domain doc is missing.
      missing_num += domain ? domain->card() : maxDoc;
      return false;
    }
    IntColReader intColReader(segment.postingsReader(), *info);
    visitColumn(intColReader, maxDoc);
    return true;
  }

  // utility template method that calls callback with (int32 docid, int64_t value) for each doc in the domain that has
  // a value in the int column field (single or multi-valued).
  // missing is an out parameter that is incremented for every domain doc that does not have the field.
  // The value returned is if the field exists in the segment.
  bool facetSegIntCol(DocSet* domain, int32_t segnum, int64_t& missing_num, auto&& callback) {
    auto& segment = reader.segments()[segnum];
    int32_t maxDoc = segment.maxDoc();
    auto* info = numberFieldInfo(segnum);
    if (!info) {
      // field absent in this segment: every in-domain doc is missing.
      missing_num += domain ? domain->card() : maxDoc;
      return false;
    }
    // Walk the domain over the int column.  forEachIntColValue owns the
    // domain-type x single/multi x dense/sparse dispatch (and the one
    // (BitDocSet*)/(ArrDocSet*) cast); callback is per value.
    IntColReader intColReader(segment.postingsReader(), *info);
    forEachIntColValue(domain, intColReader, maxDoc, missing_num, callback);
    return true;
  }

  using DocBucketSet = boost::unordered_flat_set<int64_t, boost::hash<int64_t>,
      std::equal_to<int64_t>, std::pmr::polymorphic_allocator<int64_t>>;

  // Deliver a document once per distinct value (field facets). Only arrays
  // can repeat a value within a doc; everything else hands the caller's
  // callback to the plain walk unchanged.
  bool facetSegIntDistinct(DocSet* domain, int32_t segnum, int64_t& missing_num,
                           auto&& callback) {
    auto* info = numberFieldInfo(segnum);
    if (!info || valuesAreDocuments(*info) || !(info->flags & FieldType::MULTI_ARRAY)) {
      return facetSegIntCol(domain, segnum, missing_num,
                            std::forward<decltype(callback)>(callback));
    }
    return facetSegIntBucketsDedup(domain, segnum, missing_num,
        [](int64_t value) -> std::optional<int64_t> { return value; }, callback);
  }

  // Deliver a document once per mapped bucket. bucketOf returns an optional
  // stable key, not a growing directory's mutable index. SET mappings must be
  // monotonic: values in the same bucket are adjacent. Single-valued walks keep
  // no dedup state; ARRAY scratch is reused per doc and charged to the request.
  bool facetSegIntBuckets(DocSet* domain, int32_t segnum, int64_t& missing_num,
                          auto&& bucketOf, auto&& callback) {
    auto* info = numberFieldInfo(segnum);
    if (!info || valuesAreDocuments(*info)) {
      return facetSegIntCol(domain, segnum, missing_num,
          [&](int32_t doc, int64_t value) LUXIR_INLINE {
            if (auto bucket = bucketOf(value)) callback(doc, *bucket);
          });
    }
    return facetSegIntBucketsDedup(domain, segnum, missing_num, bucketOf, callback);
  }

  // Keep the dedup walks outside the plain walk's inlining context. Their
  // additional instantiations otherwise change GCC's hot-loop codegen.
  bool LUXIR_NOINLINE facetSegIntBucketsDedup(
      DocSet* domain, int32_t segnum, int64_t& missing_num,
      auto&& bucketOf, auto&& callback) {
    return withIntColumn(domain, segnum, missing_num,
        [&](IntColReader& column, int32_t maxDoc) {
          if (column.multiSet()) {
            int32_t lastDoc = -1;
            int64_t lastBucket = 0;
            forEachIntColValue(domain, column, maxDoc, missing_num,
                [&](int32_t doc, int64_t value) LUXIR_INLINE {
                  auto bucket = bucketOf(value);
                  if (!bucket || (doc == lastDoc && *bucket == lastBucket)) return;
                  lastDoc = doc;
                  lastBucket = *bucket;
                  callback(doc, *bucket);
                });
          } else {
            FacetCountResource resource(req.memoryTracker, facetName, "facet document dedup");
            DocBucketSet seen{&resource};
            int32_t lastDoc = -1;
            forEachIntColValue(domain, column, maxDoc, missing_num,
                [&](int32_t doc, int64_t value) LUXIR_INLINE {
                  auto bucket = bucketOf(value);
                  if (!bucket) return;
                  if (doc != lastDoc) {
                    seen.clear();
                    lastDoc = doc;
                  }
                  if (seen.insert(*bucket).second) callback(doc, *bucket);
                });
          }
        });
  }

  // callback(docid, ord) per value, ord 0-based in `ordSpace`
  // (forEachOrdValue).
  bool facetSegOrdCol(DocSet* domain, int32_t segnum, int64_t& missing_num,
                      const OrdMap::SegToGlobal& ordSpace, auto&& callback) {
    auto& segment = reader.segments()[segnum];
    int32_t maxDoc = segment.maxDoc();
    auto* info = ordFieldInfo(segnum);
    if (!info) {
      missing_num += domain ? domain->card() : maxDoc;
      return false;
    }
    OrdColReader ordColReader(segment.postingsReader(), *info);
    forEachOrdDocument(domain, ordColReader, ordSpace, maxDoc, missing_num,
                    req.memoryTracker, facetName, callback);
    return true;
  }

  // facetSegOrdCol, a run at a time on a run-encoded column (forEachOrdRun):
  // perRun(ord, const OrdRun&) once per run, else perValue(docid, ord).
  bool facetSegOrdRuns(DocSet* domain, int32_t segnum, int64_t& missing_num,
                       const OrdMap::SegToGlobal& ordSpace, auto&& perValue,
                       auto&& perRun) {
    auto& segment = reader.segments()[segnum];
    int32_t maxDoc = segment.maxDoc();
    auto* info = ordFieldInfo(segnum);
    if (!info) {
      missing_num += domain ? domain->card() : maxDoc;
      return false;
    }
    OrdColReader ordColReader(segment.postingsReader(), *info);
    if (!forEachOrdRun(domain, ordColReader, ordSpace, maxDoc, missing_num, perRun)) {
      forEachOrdDocument(domain, ordColReader, ordSpace, maxDoc, missing_num,
                         req.memoryTracker, facetName, perValue);
    }
    return true;
  }
};

// inlineResult's default key filter: every key may be an ordinary bucket.
struct AcceptAnyFacetKey {
  constexpr bool operator()(int64_t) const { return true; }
};

// inlineResult's zero-count source for mincount 0: pad(descending, need,
// emit) calls emit(key) on keys no document reached that the facet accepts,
// at least the first `need` of them in key order (descending or not). This
// default is for facets that never take mincount 0.
struct NoFacetZeroCounts {
  template <typename Emit>
  void operator()(bool, size_t, Emit&&) const {}
};

// Feeds a count page's finalizer the keys `accept` keeps, summing their counts
// for sum_other_counts when asked.
template <typename Finalizer, typename Accept>
struct FacetPageSink {
  Finalizer& finalizer;
  Accept accept;
  bool countOther;
  int64_t total = 0;

  void add(FacetCandidate<int64_t> candidate) {
    if (!accept(candidate.key)) return;
    if (countOther) total += candidate.count;
    finalizer.add(candidate);
  }
};

// The summed counts of a finished page's buckets, before pins are merged in.
template <typename Bucket>
int64_t facetPageCount(const std::vector<Bucket>& page) {
  int64_t sum = 0;
  for (const auto& bucket : page) sum += bucket.count;
  return sum;
}

class FieldFacetReq : public FacetReq {
public:
  const ReqFieldFacet& fieldFacet;
  std::span<const int64_t> selectedInts;
  std::span<const std::string_view> selectedStrings;
  // Which global ords may be ordinary buckets: a string facet's term_filter,
  // owned by StrFacetOp. Null keeps every key.
  const FacetOrdFilter* termFilter = nullptr;

  // FieldFacet.sort, resolved by init(). Empty for the default order.
  struct SortKey {
    enum Kind : uint8_t { COUNT, KEY, METRIC };
    Kind kind;
    bool descending;
    std::string_view metric;  // METRIC: the sub-operation name
  };
  std::vector<SortKey> sortKeys;
  // The order when no key is a metric; count pages select with it.
  FacetCountOrder countOrder;
  // Numeric term_filter and after over INT64 keys; unset keeps every key.
  std::optional<FacetIntKeyFilter> intKeyFilter;
  // FieldFacet.sum_other_counts: report the counts left off the ordinary page.
  bool otherCount = false;

  // The default order without sum_other_counts: pages may stop counting once the
  // highest counts are in hand.
  bool pageFloorShortcuts() const {
    return countOrder.countDescending() && !otherCount;
  }

  // A count-only page in key order (the sort begins with `val`), which the
  // term dictionaries can produce without counting the domain (FacetKeyWalk).
  // Read once init() has placed the sub-ops.
  bool keyWalkCandidate() const {
    return !sortKeys.empty() && sortKeys[0].kind == SortKey::KEY && !otherCount
        && countDistinct == nullptr && inlineSubOps.empty() && limit >= 0
        && forcedFacetKeyWalk != FacetKeyWalkMode::NEVER;
  }

protected:
  std::vector<std::pair<const std::string_view, SearchOp*>> inlineSubOps;

  void inlineRemainingSubOps() {
    std::vector<std::string_view> moved;
    for (auto& subOp : subOps) {
      if (subOp.second->canInlineInBucket()) {
        inlineSubOps.push_back(subOp);
        moved.push_back(subOp.first);
      }
    }
    for (auto& name : moved) subOps.erase(name);
  }

  // FieldFacet.sort keys: `count`, `val`, or a metric sub-operation, each
  // at most once.
  void resolveSortKeys() {
    bool metric = false;
    // Values are unique, so keys after a value key never decide: they are
    // checked, not kept.
    bool decided = false;
    for (size_t i = 0; i < fieldFacet.sort.size(); i++) {
      const auto& sort = fieldFacet.sort[i];
      if (sort.missing.has_value()
          || sort.mode != luxir::api::SortSpec_::SortMode::MODE_UNSET) {
        throw RequestError("facet '" + std::string(facetName)
            + "': sort mode and missing apply to document sorts, not bucket sorts");
      }
      for (size_t j = 0; j < i; j++) {
        if (fieldFacet.sort[j].expr == sort.expr) {
          throw RequestError("facet '" + std::string(facetName)
              + "': duplicate sort key '" + std::string(sort.expr) + "'");
        }
      }
      if (sort.expr == "_count" || sort.expr == "_key") {
        throw RequestError("facet '" + std::string(facetName) + "': unknown sort key '"
            + std::string(sort.expr) + "'; bucket sort keys are count, val, or a metric name");
      }
      if (decided) continue;
      bool descending = sort.dir == luxir::api::SortSpec_::SortDir::DESC;
      SortKey key{SortKey::METRIC, descending, sort.expr};
      if (sort.expr == "count") key.kind = SortKey::COUNT;
      else if (sort.expr == "val") key.kind = SortKey::KEY;
      metric |= key.kind == SortKey::METRIC;
      sortKeys.push_back(key);
      decided = key.kind == SortKey::KEY;
    }
    if (metric || sortKeys.empty()) return;
    // Count and value keys only. Values are unique, so a value key decides.
    countOrder.count = 0;
    for (const auto& key : sortKeys) {
      if (key.kind == SortKey::KEY) {
        countOrder.keyDescending = key.descending;
        break;
      }
      countOrder.count = key.descending ? -1 : 1;
    }
  }

  bool metricSort() const {
    return std::ranges::any_of(sortKeys, [](const auto& key) { return key.kind == SortKey::METRIC; });
  }

  // FacetResult.next_after for a page in key order: the last ordinary
  // bucket's id as emitted, ahead of any appended selections. Unset when the
  // ordinary page is empty, so a client knows the walk is done.
  template <typename Bucket>
  void setNextAfter(api::FacetResult& out, const std::vector<Bucket>& page,
                    std::pmr::memory_resource& mr) const {
    if (sortKeys.empty() || sortKeys[0].kind != SortKey::KEY || !out.bucket_ids) return;
    size_t ordinary = page.size();
    while (ordinary > 0 && page[ordinary - 1].appended) ordinary--;
    if (ordinary == 0) return;
    size_t i = ordinary - 1;
    auto* value = api::build::allocMessage<api::Val>(mr);
    std::visit([&](const auto& column) {
      using Column = std::decay_t<decltype(column)>;
      if constexpr (std::is_same_v<Column, api::ColVal>) *value = column.v[i];
      else if constexpr (std::is_same_v<Column, api::ColStr> || std::is_same_v<Column, api::ColInt>
                         || std::is_same_v<Column, api::ColFloat> || std::is_same_v<Column, api::ColDouble>) {
        value->kind = column.v[i];
      } else {
        assert(false);
      }
    }, out.bucket_ids->kind);
    out.next_after = value;
  }

public:
  void init() override {
    FacetReq::init();
    otherCount = fieldFacet.sum_other_counts.value_or(false);
    resolveSortKeys();
    if (countDistinct != nullptr) {
      // Distinct counting feeds result children with ordinary bucket document
      // domains. Metrics fold those documents, never one witness per key.
      if (metricSort()) {
        throw RequestError("facet '" + std::string(facetName)
            + "': metric sort with count_distinct is not supported yet");
      }
      return;
    }
    for (const auto& key : sortKeys) {
      if (key.kind != SortKey::METRIC) continue;
      auto iter = subOps.find(key.metric);
      if (iter == subOps.end()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': unknown sort field '" + std::string(key.metric) + "'");
      }
      if (!iter->second->canInlineInBucket()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': cannot sort by a subop without inline support: "
            + std::string(iter->second->name));
      }
      inlineSubOps.push_back(*iter);
      subOps.erase(iter);
    }

    bool inlineAll = limit == -1;
    if (forcedFacetSubOpInline == FacetSubOpInlineMode::ALL) inlineAll = true;
    if (forcedFacetSubOpInline == FacetSubOpInlineMode::SORT_KEY_ONLY) inlineAll = false;
    if (inlineAll) inlineRemainingSubOps();
  }

  class MergeableFieldFacetInline : public MergeableData {
  public:
    FacetEntryTable counts;
    int64_t missing_num = 0; // number of missing values in this segment
    std::vector<SearchOp::InlineCalculator*> inlineCalcs;
    static MergeableFieldFacetInline* merge(MergeableFieldFacetInline* a, MergeableFieldFacetInline* b) {
      // Mixed representations always merge into dense. Otherwise merge the
      // smaller touched set into the larger one; dense/dense therefore walks
      // the smaller touched list without scanning the key space.
      if (a->counts.dense() != b->counts.dense()) {
        if (b->counts.dense()) std::swap(a, b);
      } else if (a->counts.size() < b->counts.size()) {
        std::swap(a, b);
      }

      a->counts.merge(b->counts);
      a->missing_num += b->missing_num;
      return a;
    }
    ~MergeableFieldFacetInline() {
      for (auto* calc : inlineCalcs) {
        delete calc; // clean up the inline calculators
      }
    }
  };

  class Calc : public Calculator {
  protected:
    FieldFacetReq& fieldOp() { return (FieldFacetReq&)getOp(); }
    class InlineSegmentScope {
      // Aggregate startSeg binds expression programs in the thread-local pool.
      MemPool::ScopeGuard poolGuard = MemPool::threadLocalPoolGuard();
      std::span<SearchOp::InlineCalculator*> calculators;
      int32_t segnum;
      size_t started = 0;

    public:
      InlineSegmentScope(
          std::span<SearchOp::InlineCalculator*> calculators,
          int32_t segnum)
          : calculators(calculators), segnum(segnum) {
        try {
          for (; started < calculators.size(); started++) {
            calculators[started]->startSeg(segnum);
          }
        } catch (...) {
          for (size_t i = 0; i < started; i++) {
            calculators[i]->endSeg(segnum);
          }
          throw;
        }
      }

      ~InlineSegmentScope() {
        for (size_t i = 0; i < started; i++) {
          calculators[i]->endSeg(segnum);
        }
      }
    };

    template <bool Identity = false>
    DomainHandle materializeTermDomain(
        int32_t segnum, const DecodedFieldRecord* info, std::string_view term, DocSet* inputDomain) {
      auto& segment = fieldOp().reader.segments()[(size_t)segnum];
      int32_t maxDoc = segment.maxDoc();
      auto poolGuard = MemPool::threadLocalPoolGuard();
      std::unique_ptr<DocSet> domain;
      if (info && info->terms()) {
        TermsEnum terms(poolGuard.pool(), segment.postingsReader(), *info);
        if (terms.seek(term)) {
          int32_t docFreq = terms.docFreq();
          DocsOnlyEnum postings(terms);
          if constexpr (Identity) domain = materializeIdentityPostingsIntersection(
              postings, docFreq, inputDomain, maxDoc);
          else domain = materializePostingsIntersection(postings, docFreq, inputDomain, maxDoc);
        }
      }

      // A null domain means all documents, never an empty owner. Preserve an
      // explicit empty set when the field or selected value is absent.
      if (domain == nullptr) {
        DocSetBuilder empty(maxDoc);
        domain = empty.build();
      }
      return DomainHandle(std::move(domain)).scoped(segment);
    }

    template <typename Key>
    void identityDomains(size_t segnum, std::span<const SelectedFacetBucket<Key>> buckets,
                         DomainHandle eligibility, FacetBucketFeed feed,
                         const std::shared_ptr<OrdMap>& ordMap = {}) {
      auto& facet = fieldOp();
      int32_t maxDoc = facet.reader.segments()[segnum].maxDoc();
      if constexpr (std::is_same_v<Key, std::string_view>) {
        // Text buckets and ordinal buckets both have a postings identity.
        if (auto* info = facet.segInfos.at(segnum); info && info->terms()) {
          for (size_t i = 0; i < buckets.size(); i++) {
            feed(i, materializeTermDomain<true>((int32_t)segnum, info, buckets[i].key, eligibility.get()));
          }
          return;
        }
      } else {
        const auto* info = facet.numberFieldInfo((int32_t)segnum);
        if (info && numericIdentityPoints(*info)
            && facet.numericIdentitiesLead(segnum, *info, eligibility.get(), buckets.size(),
                [&](size_t i) -> PointsReader::ValueRange {
                  return {buckets[i].key, buckets[i].key};
                })) {
          for (size_t i = 0; i < buckets.size(); i++) {
            feed(i, facet.numericPredicateIdentity(
                segnum, buckets[i].key, buckets[i].key, eligibility.get()));
          }
          return;
        }
      }
      feedFacetBucketDomainChunks(maxDoc, buckets,
          forcedFacetBucketDomainByteBudget ? forcedFacetBucketDomainByteBudget
              : FACET_BUCKET_DOMAIN_BYTES, feed,
          [&](auto chunk) {
            boost::unordered_flat_map<int64_t, int32_t> owner;
            for (size_t i = 0; i < chunk.size(); i++) {
              if constexpr (std::is_same_v<Key, std::string_view>) {
                if (chunk[i].id) owner.emplace(chunk[i].id->value, (int32_t)i);
              } else owner.emplace(chunk[i].key, (int32_t)i);
            }
            return buildFacetBucketDomains(facet.reader.segments()[segnum], chunk.size(), [&](auto&& accept) {
              int64_t missing = 0;
              if constexpr (std::is_same_v<Key, std::string_view>) {
                if (ordMap) facet.facetSegOrdCol(eligibility.get(), (int32_t)segnum, missing,
                    ordMap->getSegToGlobal((int32_t)segnum), accept);
              } else facet.facetSegIntCol(eligibility.get(), (int32_t)segnum, missing, accept);
            }, [&](int64_t value) {
              auto found = owner.find(value);
              return found == owner.end() ? -1 : found->second;
            });
          });
    }

    template <typename Key, typename DomainSource>
    void executeBucketChildren(std::span<const SelectedFacetBucket<Key>> buckets,
                               FacetBucketProducer producer,
                               std::span<const DomainHandle> input, DomainSource&& source,
                               const std::shared_ptr<OrdMap>& ordMap = {}) {
      if (fieldOp().subOps.empty()) return;
      std::vector<SearchOp*> children;
      children.reserve(fieldOp().subOps.size());
      for (auto& [name, child] : fieldOp().subOps) children.push_back(child);
      // Term postings and column passes read immutable segment data into
      // call-local builders, so any calls may run at once.
      FacetBucketBlockExecutor::execute<Key>(
          *this, children, buckets, fieldOp().reader,
          {producer, FacetBucketConcurrency::ANY}, source,
          FacetBucketBlockExecutor::BINDING_BYTES,
          input, [this, &ordMap](size_t segnum, auto block, DomainHandle eligibility,
                               FacetBucketFeed feed) {
            identityDomains(segnum, block, std::move(eligibility), feed, ordMap);
          });
    }

    template <typename Key, typename Buckets, typename KeyAt, typename IdAt>
    auto selectedBuckets(
        const Buckets& finalized, KeyAt&& keyAt, IdAt&& idAt) {
      std::vector<SelectedFacetBucket<Key>> buckets;
      buckets.reserve(finalized.size());
      for (size_t i = 0; i < finalized.size(); i++) {
        buckets.push_back({keyAt(i), idAt(i), finalized[i].count,
            FacetOwnerSlot{(int32_t)i}, FacetOutputSlot{(int32_t)i},
            finalized[i].pinned() ? FacetBucketFlags::PINNED : FacetBucketFlags::NONE,
            fieldOp().countDistinct == nullptr});
      }
      return buckets;
    }

    // Selects a count page in the facet's order: enumerate(sink) adds every
    // counted key, and keys the facet's INT64 key filter refuses never reach
    // the page or sum_other_counts, which is set when the facet asks for it.
    template <typename Enumerate, typename Lookup>
    auto finishCountBuckets(Enumerate&& enumerate,
                            std::span<const std::optional<int64_t>> pins, Lookup&& count,
                            std::optional<int64_t>& other) {
      auto& facet = fieldOp();
      const FacetIntKeyFilter* keys = facet.intKeyFilter ? &*facet.intKeyFilter : nullptr;
      auto select = [&](auto order) {
        FieldBucketFinalizer<int64_t, std::monostate, decltype(order)> finalizer(
            facet.minCount, 0, facet.limit, order);
        FacetPageSink sink{finalizer,
            [keys](int64_t key) { return keys == nullptr || keys->accepts(key); },
            facet.otherCount};
        enumerate(sink);
        auto page = finalizer.finish();
        if (facet.otherCount) other = sink.total - facetPageCount(page);
        return page;
      };
      auto finalized = facet.countOrder.countDescending() ? select(countFieldBucketOrder)
          : select(CountKeyBucketOrder<std::less<int64_t>>{facet.countOrder, {}});
      std::vector<PinnedBucketValue<>> pinValues;
      for (auto key : pins) pinValues.push_back({key ? count(*key) : 0, {}});
      mergePinnedBuckets<int64_t, std::monostate>(finalized, pins, pinValues);
      return finalized;
    }

    // Count-only document and distinct facets share labels, output and child
    // routing. Their counter enumeration/lookup and domain producers differ.
    template <typename Label, typename ResolveLabel, typename ExecuteChildren>
    void emitCountPage(const std::vector<FinalizedFacetBucket<int64_t>>& finalized,
                       int64_t missing, std::optional<int64_t> other,
                       ResolveLabel&& label, ExecuteChildren&& executeChildren) {
      std::vector<std::pair<Label, int64_t>> emitted;
      emitted.reserve(finalized.size());
      for (const auto& bucket : finalized) emitted.emplace_back(label(bucket), bucket.count);
      auto& out = *slotArm<luxir::api::FacetResult>(nullptr);
      fieldOp().emitFieldBuckets(out, emitted, op.req.lastResponse->mr);
      fieldOp().setNextAfter(out, finalized, op.req.lastResponse->mr);
      if (fieldOp().missing) out.missing = missing;
      out.sum_other_counts = other;
      using ChildKey = std::conditional_t<std::is_same_v<Label, std::string>, std::string_view, Label>;
      auto buckets = selectedBuckets<ChildKey>(finalized,
          [&](size_t i) -> ChildKey { return emitted[i].first; },
          [&](size_t i) -> std::optional<FacetBucketId> {
            if constexpr (std::is_same_v<Label, int64_t>) return FacetBucketId{emitted[i].first};
            else return finalized[i].key ? std::optional(FacetBucketId{*finalized[i].key}) : std::nullopt;
          });
      executeChildren(buckets);
    }

    template <typename Data = MergeableFieldFacetInline>
    Data* createInlineData(
        std::span<const std::pair<const std::string_view, SearchOp*>> inlineOps,
        int64_t denseKeySpaceSize) {
      auto data = std::make_unique<Data>();
      data->inlineCalcs.reserve(inlineOps.size());
      for (auto& [key, subop] : inlineOps) {
        data->inlineCalcs.push_back(subop->createInlineCalculator(this, -1, -1));
      }
      std::string detail = data->inlineCalcs.size() == 1
          ? std::format("facet '{}' metric '{}'", fieldOp().facetName,
                        data->inlineCalcs.front()->getOp().name)
          : std::format("facet '{}' inline metrics", fieldOp().facetName);
      data->counts.configure(data->inlineCalcs, op.req.memoryTracker,
                             denseKeySpaceSize, std::move(detail),
                             inlineFacetEntryStatsForTests);
      return data.release();
    }

    // `accept` picks which keys may join the ordinary page; selected values
    // are captured regardless.
    // With mincount 0, `zeroCounts` adds the buckets no document reached.
    // They tie on count and on every metric, sharing one finalized empty
    // slot, so only key order separates them.
    template <typename Label, typename Data, typename ResolveLabel, typename ExecuteChildren,
              typename KeyLess = std::less<int64_t>, typename Accept = AcceptAnyFacetKey,
              typename ZeroCounts = NoFacetZeroCounts>
    void inlineResult(std::unique_ptr<Data> mergedData,
                      std::span<const std::optional<int64_t>> pinKeys,
                      ResolveLabel&& resolveLabel, ExecuteChildren&& executeChildren,
                      KeyLess keyLess = {}, Accept accept = {}, ZeroCounts zeroCounts = {}) {
      auto& mr = op.req.lastResponse->mr;  // arena for this leaf result (getTarget(nullptr) builds here)
      auto& facetResultProto = *slotArm<luxir::api::FacetResult>(nullptr);
      auto minCount = fieldOp().minCount;
      auto limit = fieldOp().limit;
      auto missing = fieldOp().missing;
      const bool padZeros = minCount == 0 && limit != 0
          && !std::is_same_v<ZeroCounts, NoFacetZeroCounts>;
      mergedData->counts.finalize(padZeros);
      const size_t emptySlot = mergedData->counts.size();

      struct InlinePayload {
        char* entry;
        size_t finalizedSlot;
      };
      auto& counts = mergedData->counts;
      auto missing_count = mergedData->missing_num;

      // The sort keys, metric keys bound to their calculators. Empty for the
      // default order. A bucket whose metric is missing sorts after one that
      // has it in either direction; value ascending breaks any tie left.
      struct BoundKey {
        typename FieldFacetReq::SortKey::Kind kind;
        bool descending;
        SearchOp::InlineCalculator* calc;
      };
      std::vector<BoundKey> sortKeys;
      for (const auto& key : fieldOp().sortKeys) {
        BoundKey bound{key.kind, key.descending, nullptr};
        if (key.kind == FieldFacetReq::SortKey::METRIC) {
          for (auto* candidate : mergedData->inlineCalcs) {
            if (candidate->getOp().name == key.metric) {
              bound.calc = candidate;
              break;
            }
          }
          assert(bound.calc != nullptr);
        }
        sortKeys.push_back(bound);
      }

      auto better = [&sortKeys, keyLess](const auto& a, const auto& b) {
        if (sortKeys.empty()) {
          if (a.count != b.count) return a.count > b.count;
          return keyLess(a.key, b.key);
        }
        for (const auto& key : sortKeys) {
          switch (key.kind) {
            case FieldFacetReq::SortKey::COUNT:
              if (a.count != b.count) return key.descending ? a.count > b.count : a.count < b.count;
              break;
            case FieldFacetReq::SortKey::KEY:
              return key.descending ? keyLess(b.key, a.key) : keyLess(a.key, b.key);
            case FieldFacetReq::SortKey::METRIC: {
              bool aMissing = key.calc->isMissing(a.payload.finalizedSlot);
              bool bMissing = key.calc->isMissing(b.payload.finalizedSlot);
              if (aMissing != bMissing) return !aMissing;
              if (aMissing) break;
              int cmp = key.calc->compare(a.payload.finalizedSlot, b.payload.finalizedSlot);
              if (cmp != 0) return key.descending ? cmp > 0 : cmp < 0;
              break;
            }
          }
        }
        return keyLess(a.key, b.key);
      };

      FieldBucketFinalizer<int64_t, InlinePayload, decltype(better)> finalizer(
          minCount, 0, limit, better);

      // A selected value's metrics live in the entry the one enumeration below
      // already visits, and its finalized slot is that enumeration's index, so
      // both are captured in passing. A facet with nothing selected never
      // enters the branch.
      boost::unordered_flat_map<int64_t, size_t> pinByKey;
      std::vector<PinnedBucketValue<InlinePayload>> pinValues(pinKeys.size());
      for (size_t i = 0; i < pinKeys.size(); i++) {
        if (pinKeys[i]) pinByKey.emplace(*pinKeys[i], i);
      }
      const bool capturePins = !pinByKey.empty();

      size_t finalizedSlot = 0;
      const bool countOther = fieldOp().otherCount;
      int64_t total = 0;
      if (finalizer.needsCandidates() || capturePins || countOther) {
        counts.forEachEntry([&](int64_t key, char* entry) {
          int64_t count = loadUnaligned<int64_t>(entry);
          if (accept(key)) {
            if (countOther) total += count;
            finalizer.add({key, count, {entry, finalizedSlot}});
          }
          if (capturePins) {
            auto pin = pinByKey.find(key);
            if (pin != pinByKey.end()) {
              pinValues[pin->second] =
                  {count, InlinePayload{entry, finalizedSlot}};
            }
          }
          finalizedSlot++;
        });
        assert(finalizedSlot == counts.size());
      }
      // An unbounded page keeps every padded bucket: request memory.
      struct PadCharge {
        RequestMemTracker& tracker;
        size_t bytes = 0;
        ~PadCharge() { tracker.release(bytes); }
      } padCharge{op.req.memoryTracker};
      if (padZeros) {
        // The first key in the sort decides among zero counts; without one,
        // value ascending breaks the tie.
        bool descending = false;
        for (const auto& key : sortKeys) {
          if (key.kind == FieldFacetReq::SortKey::KEY) {
            descending = key.descending;
            break;
          }
        }
        size_t padded = 0;
        size_t need = limit < 0 ? std::numeric_limits<size_t>::max() : (size_t)limit;
        zeroCounts(descending, need, [&](int64_t key) {
          if (limit < 0 && padded++ % 256 == 0) {
            size_t bytes = 256 * sizeof(FacetCandidate<int64_t, InlinePayload>);
            op.req.memoryTracker.charge(bytes, "facet zero-count padding",
                std::format("facet '{}'", fieldOp().facetName));
            padCharge.bytes += bytes;
          }
          finalizer.add({key, 0, {nullptr, emptySlot}});
        });
      }
      auto finalized = finalizer.finish();
      if (countOther) facetResultProto.sum_other_counts = total - facetPageCount(finalized);
      mergePinnedBuckets<int64_t, InlinePayload>(finalized, pinKeys, pinValues);

      // Resolve labels only for selected buckets. Owning strings, if needed,
      // keep borrowed child keys valid throughout synchronous execution.
      std::vector<std::pair<Label, int64_t>> emitted;
      emitted.reserve(finalized.size());
      for (const auto& bucket : finalized) {
        emitted.emplace_back(resolveLabel(bucket), bucket.count);
      }
      fieldOp().emitFieldBuckets(facetResultProto, emitted, mr);
      fieldOp().setNextAfter(facetResultProto, finalized, mr);
      if (missing) {
        facetResultProto.missing = missing_count;
      }

      // fill in results from inline calculators
      std::vector<char*> results;
      std::vector<int64_t> resultCounts;
      results.reserve(finalized.size());
      resultCounts.reserve(finalized.size());
      for (const auto& bucket : finalized) {
        bool reached = bucket.payload.has_value() && bucket.payload->entry != nullptr;
        results.push_back(reached ? bucket.payload->entry + sizeof(int64_t) : nullptr);
        resultCounts.push_back(reached ? loadUnaligned<int64_t>(bucket.payload->entry) : 0);
      }
      for (auto calc : mergedData->inlineCalcs) {
        calc->fillResult(results, resultCounts);
      }

      using ChildKey = std::conditional_t<std::is_same_v<Label, std::string>,
                                          std::string_view, Label>;
      auto buckets = selectedBuckets<ChildKey>(finalized,
          [&](size_t i) -> ChildKey { return emitted[i].first; },
          [&](size_t i) -> std::optional<FacetBucketId> {
            if constexpr (std::is_same_v<Label, int64_t>) {
              return FacetBucketId{emitted[i].first};
            } else {
              return finalized[i].key.has_value()
                  ? std::optional(FacetBucketId{*finalized[i].key}) : std::nullopt;
            }
          });
      // Inline results and sort comparisons are complete. Release their
      // per-bucket state before any selected-bucket child bindings allocate
      // their own state.
      mergedData.reset();
      executeChildren(buckets);
    }

  public:
    using Calculator::Calculator;
    luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override {
      auto* ourVal = parent->getTargetForSub(resp, op);
      luxir::api::Val* target = nullptr;
      routeTarget<luxir::api::ArrVal>(*ourVal, resp->mr,
          [&](luxir::api::Val& val) { target = &val; });
      ourVal = target;
      // the Val should either be unset, or have a FacetResult
      assert(
        ourVal != nullptr && (std::holds_alternative<luxir::api::FacetResult>(ourVal->kind)
          || std::holds_alternative<std::monostate>(ourVal->kind)));
      auto& fr = oneofMut<luxir::api::FacetResult>(*ourVal);
      // Cap = max distinct sub-op Vals written into this FacetResult's ops map.
      // Both post-selection sub-ops and inline calculators bubble through
      // here. Their calculator-local partitions are disjoint, so the backing
      // array must be sized for their sum or opsSlot's pre-sized array
      // overflows.
      std::size_t cap = fieldOp().subOps.size() + fieldOp().inlineSubOps.size();
      return build::opsSlot(fr.ops, cap, sub.name, resp->mr);
    };
  };

  // A measure-selected count binding, sharing column readers, bucket
  // finalization and child-domain execution with document facets. The ordinary
  // calculators retain their existing loops and additive reduction.
  template <bool Ordinal>
  class DistinctCalc : public Calc {
    std::shared_ptr<OrdMap> ordMap;
    SegmentMergeDriver<DistinctFacetCounts> driver;
    FacetCountResource domainResource;
    std::pmr::vector<DomainHandle> input;

    FacetDimension valueDimension;
    DistinctFacetMode mode = DistinctFacetMode::AUTO;
    void collect(DistinctFacetCounts& data, int32_t segnum, DocSet* domain) {
      auto& facet = this->fieldOp();
      auto pool = MemPool::threadLocalPoolGuard();
      auto& segment = facet.reader.segments()[(size_t)segnum];
      auto* info = Ordinal ? facet.ordFieldInfo(segnum) : facet.numberFieldInfo(segnum);
      int64_t missing = 0;
      facet.collectGroups(data, segnum, domain, [&](auto group, auto add, auto) {
        if (!info) { missing = domain ? domain->card() : segment.maxDoc(); return; }
        auto& postings = segment.postingsReader();
        if constexpr (Ordinal) {
          OrdColReader column(postings, *info);
          forEachOrdValue(domain, column, ordMap->getSegToGlobal(segnum), segment.maxDoc(), missing,
              [&](int32_t doc, int64_t value) LUXIR_INLINE { add(value, group(doc)); });
        } else {
          IntColReader column(postings, *info);
          forEachIntColValue(domain, column, segment.maxDoc(), missing,
              [&](int32_t doc, int64_t value) LUXIR_INLINE { add(value, group(doc)); });
        }
      });
      if (facet.missing && missing != 0) {
        facet.collectGroups(data, segnum, domain, [&](auto group, auto, auto missingBucket) {
          facet.forEachMissing(domain, segnum, info,
              [&](int32_t doc) { missingBucket(group(doc)); });
        });
      }
    }

    // term_filter selection: the distinct counter has no page floor, so the
    // term tier runs once over the counted ords; zero-count padding walks
    // the accepted ords only.
    template <typename Finalizer>
    LUXIR_NOINLINE void selectFiltered(const DistinctFacetCounts& data, const FacetOrdFilter& filter,
                                       OrdMapStr& labels, Finalizer& finalizer) {
      auto& facet = this->fieldOp();
      auto accept = filter.select([&](auto&& visit) {
        for (auto [value, count] : data.counts) if (count > 0) visit(value);
      }, labels);
      for (auto [value, count] : data.counts) {
        if (count > 0 && accept(value)) finalizer.add({value, count, {}});
      }
      if (facet.minCount != 0) return;
      FacetOrdFilter::Terms terms(filter, filter.hasTermTier() ? &labels : nullptr);
      int64_t padded = 0;
      terms.forEachAccepted([&](int64_t ord) {
        if (data.count(ord) != 0) return true;
        finalizer.add({ord, 0, {}});
        // Zero counts tie, and with value ascending the smaller ord wins a
        // tie, so later ones lose.
        return facet.limit < 0 || facet.countOrder.keyDescending || ++padded < facet.limit;
      });
    }

    void result(std::unique_ptr<DistinctFacetCounts> data) {
      auto& facet = this->fieldOp();
      data->finish();
      auto pool = MemPool::threadLocalPoolGuard();
      std::optional<OrdMapStr> labels;
      if constexpr (Ordinal) labels.emplace(pool.pool(), ordMap.get(), facet.reader, facet.segInfos);
      std::vector<std::optional<int64_t>> pins;
      if constexpr (Ordinal) {
        for (std::string_view selected : facet.selectedStrings) {
          pins.push_back(labels->termStats(selected).globalOrd);
        }
      } else for (int64_t selected : facet.selectedInts) pins.push_back(selected);
      std::optional<int64_t> other;
      auto finalized = this->finishCountBuckets([&](auto& finalizer) {
        if constexpr (Ordinal) if (facet.termFilter != nullptr) {
          selectFiltered(*data, *facet.termFilter, *labels, finalizer);
          return;
        }
        for (auto [value, count] : data->counts) if (count > 0) finalizer.add({value, count, {}});
        if constexpr (Ordinal) if (facet.minCount == 0) {
          for (uint64_t value = 0; value < valueDimension.size; value++) {
            if (data->count((int64_t)value) == 0) finalizer.add({(int64_t)value, 0, {}});
          }
        }
      }, pins, [&](int64_t key) { return data->count(key); }, other);
      int64_t missingCount = data->missing();
      data.reset();
      auto children = [&](auto& buckets) {
        using Key = std::conditional_t<Ordinal, std::string_view, int64_t>;
        this->template executeBucketChildren<Key>(buckets, FacetBucketProducer::JOINT, input,
          [&](size_t segnum, auto block, FacetBucketFeed feed) {
            feedFacetBucketDomainChunks(facet.reader.segments()[segnum].maxDoc(), block,
                FACET_BUCKET_DOMAIN_BYTES, feed, [&](auto chunk) {
                  boost::unordered_flat_map<int64_t, int32_t> bucketOf;
                  for (size_t i = 0; i < chunk.size(); i++) {
                    if (chunk[i].id) bucketOf.emplace(chunk[i].id->value, (int32_t)i);
                  }
                  return buildFacetBucketDomains(facet.reader.segments()[segnum], chunk.size(),
                      [&](auto&& accept) {
                        int64_t missing = 0;
                        if constexpr (Ordinal) facet.facetSegOrdCol(input[segnum].get(), (int32_t)segnum,
                            missing, ordMap->getSegToGlobal((int32_t)segnum), accept);
                        else facet.facetSegIntCol(input[segnum].get(), (int32_t)segnum, missing, accept);
                      }, [&](int64_t value) {
                        auto it = bucketOf.find(value);
                        return it == bucketOf.end() ? -1 : it->second;
                      });
                });
          }, ordMap);
      };
      if constexpr (Ordinal) this->template emitCountPage<std::string>(finalized, missingCount, other,
          [&](const auto& bucket) { return std::string(bucket.pinned() ? facet.selectedStrings[bucket.pinIndex]
              : labels->ordToStr(*bucket.key)); }, children);
      else this->template emitCountPage<int64_t>(finalized, missingCount, other,
          [](const auto& bucket) { return *bucket.key; }, children);
    }

  public:
    DistinctCalc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
                 std::shared_ptr<OrdMap> ordMap = {}, FacetDimension values = {},
                 const StructuralConstraint* structural = nullptr)
        : Calc(op, parent, slot, numSlots, structural), ordMap(std::move(ordMap)),
          driver(op.view->segments().size(),
              [this](std::unique_ptr<DistinctFacetCounts> data) { result(std::move(data)); }),
          domainResource(op.req.memoryTracker, std::format("facet '{}' domains", op.name)), input(&domainResource) {
      driver.setCreator([this]() { return new DistinctFacetCounts(this->op.req.memoryTracker,
          std::format("facet '{}'", this->op.name), mode, valueDimension, this->fieldOp().groupDimension(), FacetReq::isContiguous); });
      if constexpr (Ordinal) valueDimension = {true, 0, (uint64_t)(this->ordMap ? this->ordMap->numOrds() : 0)};
      else valueDimension = values;
      mode = DistinctFacetCounts::select(valueDimension, this->fieldOp().groupDimension(), FacetReq::isContiguous);
      if (!this->fieldOp().subOps.empty()) input.resize(op.view->segments().size());
    }

    void calc(FanoutScope* tg, int32_t segnum, DomainHandle domain) override {
      unused(tg);
      if (segnum == -1) { driver.completeEmpty(); return; }
      DocSet* docs = domain.get(op.view->segments()[(size_t)segnum]);
      if (!input.empty()) input[(size_t)segnum] = std::move(domain);
      driver.contribute([&](DistinctFacetCounts& data) { collect(data, segnum, docs); });
    }


  };

public:
  FieldFacetReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view, const ReqFieldFacet& fieldFacet,
    std::string_view fieldName, std::string_view facetName, int64_t limit,
    int64_t minCount, bool missing, std::span<const int64_t> selectedInts,
    std::span<const std::string_view> selectedStrings) :
  FacetReq(req, view, fieldName, facetName, limit, minCount, missing),
  fieldFacet(fieldFacet), selectedInts(selectedInts),
  selectedStrings(selectedStrings) {}

  virtual ~FieldFacetReq() = default;

};

class IntFacetReq : public FieldFacetReq {
  int64_t globalMin = std::numeric_limits<int64_t>::max();
  int64_t globalMax = std::numeric_limits<int64_t>::min();
  bool useVector = false;
public:
  // Tests compare the zone walk of a column-domain count with the doc walk.
  static inline bool disableZoneTermFacetForTests = false;

  class MergeableIntFacet : public MergeableData {
  public:
    using IntHash = BigFlatMap<int64_t, int64_t>;
    using CountVector = BigVector<int64_t>;
    std::variant<std::monostate, IntHash, CountVector> counts;
    int64_t missing_num = 0; // number of missing values in this segment
    int64_t minValue = 0; // minimum value in the range (used when counts is a vector)

    static MergeableIntFacet* merge(MergeableIntFacet* a, MergeableIntFacet* b) {
      // Handle uninitialized cases
      if (std::holds_alternative<std::monostate>(a->counts)) {
        return b;
      }
      if (std::holds_alternative<std::monostate>(b->counts)) {
        return a;
      }
      
      // merge the smaller collector into the larger collector, or if both the same size, merge
      // the less competitive collector into the more competitive collector.
      if (auto* amap = std::get_if<IntHash>(&a->counts)) {
        if (auto* bmap = std::get_if<IntHash>(&b->counts)) {
          // Both are maps
          if (amap->size() < bmap->size()) {
            std::swap(a, b);
            std::swap(amap, bmap);
          }
          // Reserve for the union first. b's iteration order is a's probe
          // order (same hash, position from its high bits), so keys new to
          // a arrive one table region at a time; until the size check
          // rehashes, each region overflows into the next and probe runs
          // grow along the sweep. Keys shared by both sides over-reserve
          // at most one doubling.
          amap->reserve(amap->size() + bmap->size());
          for (auto [val, count] : *bmap) {
            (*amap)[val] += count;
          }
        } else {
          // a is map, b is vector
          auto& bvec = std::get<CountVector>(b->counts);
          for (size_t i = 0; i < bvec.size(); i++) {
            if (bvec[i] > 0) {
              (*amap)[b->minValue + i] += bvec[i];
            }
          }
        }
      } else if (auto* avec = std::get_if<CountVector>(&a->counts)) {
        if (auto* bvec = std::get_if<CountVector>(&b->counts)) {
          assert(a->minValue == b->minValue && avec->size() == bvec->size());
          for (size_t i = 0; i < bvec->size(); i++) {
            (*avec)[i] += (*bvec)[i];
          }
        } else {
          // a is vector, b is map
          auto& bmap = std::get<IntHash>(b->counts);
          for (auto [val, count] : bmap) {
            int64_t idx = val - a->minValue;
            if (idx >= 0 && idx < (int64_t)avec->size()) {
              (*avec)[idx] += count;
            }
          }
        }
      }
      a->missing_num += b->missing_num;
      return a;
    }
  };
public:
  struct GlobalRange {
    int64_t min = std::numeric_limits<int64_t>::max();
    int64_t max = std::numeric_limits<int64_t>::min();
    bool useVector = false;
  };

  IntFacetReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view, const ReqFieldFacet& fieldFacet, std::string_view fieldName,
    std::string_view facetName, int64_t limit, int64_t minCount, bool missing,
    std::span<const int64_t> selected, std::optional<FacetIntKeyFilter> keyFilter = std::nullopt) :
  FieldFacetReq(req, view, fieldFacet, fieldName, facetName, limit, minCount, missing,
                selected, {}) {
    intKeyFilter = std::move(keyFilter);
    auto range = scanGlobalRange(reader, segInfos);
    globalMin = range.min;
    globalMax = range.max;
    useVector = range.useVector;
    enableExecutionProfile();
  }

  FacetDimension valueDimension() const {
    return {useVector, globalMin, useVector ? (uint64_t)globalMax - (uint64_t)globalMin + 1 : 0};
  }

  // Fused column metrics: bare-column metrics join the count pass, read once
  // per batch of documents for all of them (InlineColumnBatch), instead of a
  // domain per returned bucket that each metric walks again. That pays when
  // the returned buckets hold much of the domain: every bucket (no limit),
  // a value range within a few pages of the limit, or a sort by a metric,
  // which already folds that metric in the count pass. Refittable. Otherwise
  // the metrics wait for the returned buckets (foldResultChildren).
  static constexpr int64_t FUSED_METRICS_MAX_PAGES = 4;

  void init() override {
    FieldFacetReq::init();
    if (countDistinct != nullptr || subOps.empty()
        || forcedFacetSubOpInline != FacetSubOpInlineMode::AUTO) {
      return;
    }
    auto batched = [](const auto& subOp) {
      return subOp.second->canInlineInBucket() && (subOp.second->inlinesAsColumnBatch()
          || subOp.second->inlinesAsSegmentColumnBatch());
    };
    // An inline op that cannot take batches turns the walk per document.
    if (!std::ranges::all_of(inlineSubOps, batched)) return;
    int64_t width = useVector ? globalMax - globalMin + 1 : 0;
    bool pays = limit < 0 || !inlineSubOps.empty()
        || (useVector && width <= FUSED_METRICS_MAX_PAGES * limit);
    if (!pays) return;
    std::vector<std::string_view> moved;
    for (auto& subOp : subOps) {
      if (!batched(subOp)) continue;
      inlineSubOps.push_back(subOp);
      moved.push_back(subOp.first);
    }
    for (auto name : moved) subOps.erase(name);
  }

  bool canEmitAsBucketChild() const override {
    return true;
  }

  // Scan every segment for the column's min/max and decide vector vs map
  // storage based on the resulting range.
  static GlobalRange scanGlobalRange(IndexReader& reader, IndexReader::FieldSegments infos) {
    GlobalRange r;
    for (size_t segnum = 0; segnum < reader.segments().size(); segnum++) {
      auto* info = infos.at(segnum);
      const auto* bounds = info ? info->scalarBounds() : nullptr;
      if (!bounds) continue;
      r.min = std::min(r.min, bounds->min);
      r.max = std::max(r.max, bounds->max);
    }
    if (r.min <= r.max) {
      // width = (#distinct values) - 1, computed unsigned: max-min can exceed
      // int64 for a column spanning near the full range (signed-overflow UB).
      // range <= 100000 is equivalent to width < 100000.
      uint64_t width = (uint64_t)r.max - (uint64_t)r.min;
      // TODO: also consider total number of docs
      if (width < 100000) {
        r.useVector = true;
      }
    }
    return r;
  }

  class Calc : public FieldFacetReq::Calc {
    ExecutionProfileRun* profileRun;
    SegmentMergeDriver<MergeableIntFacet> driver;
    std::optional<SegmentMergeDriver<MergeableFieldFacetInline>> inlineDriver;
    std::vector<DomainHandle> input;
    // A page in key order, gathered across segments and read from the term
    // dictionaries (walkKeys) when every segment has them.
    bool keyWalk = false;
    std::atomic<int32_t> gatheredDomainsSeen{0};

    // A key walk needs every segment holding the field to index its terms.
    bool keyWalkable() {
      if (!thisOp().keyWalkCandidate()) return false;
      for (size_t segnum = 0; segnum < thisOp().reader.segments().size(); segnum++) {
        const auto* info = thisOp().numberFieldInfo((int32_t)segnum);
        if (info != nullptr && info->terms() == nullptr) return false;
      }
      return true;
    }

    // The walk's cost bound, as StrFacetOp's: about what counting the domain
    // would cost, in FacetKeyWalk's units.
    double keyWalkBudget(std::span<const DomainHandle> domains) {
      if (forcedFacetKeyWalk == FacetKeyWalkMode::ALWAYS) return -1;
      auto& facet = thisOp();
      double budget = 1024;
      double values = 0, terms = 0;
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        const auto* info = facet.numberFieldInfo((int32_t)segnum);
        if (info == nullptr) continue;
        auto& segment = facet.reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        DocSet* domain = domains[segnum].get(segment);
        int64_t card = domain != nullptr ? domain->card() : maxDoc;
        double segmentValues = (double)card * (double)info->numValues / std::max<int32_t>(maxDoc, 1);
        values += segmentValues;
        terms = std::max(terms, (double)info->indexedTotals().numTerms);
        budget += card == maxDoc ? (double)info->indexedTotals().numTerms : segmentValues;
      }
      // A page needs about limit * terms / values terms walked when values
      // spread evenly over the terms; past the bound, skip the walk's setup.
      double expected = (double)facet.limit * terms / std::max(values, 1.0);
      return expected > budget ? 0 : budget;
    }

    // The key-ordered page from the term dictionaries; false when the walk
    // would cost more than counting.
    bool walkKeys(std::span<const DomainHandle> domains) {
      auto& facet = thisOp();
      const FacetIntKeyFilter* keys = facet.intKeyFilter ? &*facet.intKeyFilter : nullptr;
      bool descending = facet.countOrder.keyDescending;
      double budget = keyWalkBudget(domains);
      if (budget == 0) return false;
      auto poolGuard = MemPool::threadLocalPoolGuard();
      FacetKeyWalk walk(facet.reader, poolGuard.pool(), facet.segInfos, domains, facet.minCount == 0,
          facet.req.memoryTracker, std::format("facet '{}'", facet.facetName));
      std::vector<FacetCandidate<int64_t>> page;
      if (keys == nullptr || !keys->none()) {
        std::optional<std::string> from;
        auto term = [](int64_t value) {
          auto bytes = encodeNumericTerm(value);
          return std::string(bytes.data(), bytes.size());
        };
        if (keys != nullptr && !descending && keys->lower() != std::numeric_limits<int64_t>::min()) {
          from = term(keys->lower());
        } else if (keys != nullptr && descending && keys->upper() != std::numeric_limits<int64_t>::max()) {
          from = term(keys->upper() + 1);
        }
        auto walked = walk.page(std::move(from), descending, facet.limit, facet.minCount, budget,
            [](int32_t, int64_t, std::string_view term) { return decodeNumericTerm(term); },
            [keys](int64_t value, std::string_view) { return keys == nullptr || keys->accepts(value); });
        if (!walked) {
          if (profileRun != nullptr) {
            for (auto& piece : profileRun->pieces) {
              piece.details.emplace_back(std::format("key walk over budget {:.0f}, counting", budget));
            }
          }
          return false;
        }
        page = std::move(*walked);
      }
      if (profileRun != nullptr) {
        for (size_t segnum = 0; segnum < profileRun->pieces.size(); segnum++) {
          auto& piece = profileRun->pieces[segnum];
          ExecutionProfileScope scope(&piece, (int32_t)segnum);
          piece.wire.strategy = "key-walk";
          piece.details.emplace_back("parent-count=key-walk");
          piece.details.emplace_back(std::format("walk cost {:.0f}", walk.cost()));
        }
      }
      std::vector<FinalizedFacetBucket<int64_t>> finalized;
      finalized.reserve(page.size());
      for (const auto& bucket : page) finalized.push_back({.key = bucket.key, .count = bucket.count, .payload = {}});
      std::vector<std::optional<int64_t>> pins;
      std::vector<PinnedBucketValue<>> pinValues;
      for (int64_t selected : facet.selectedInts) {
        auto bytes = encodeNumericTerm(selected);
        pins.push_back(selected);
        pinValues.push_back({walk.countTerm(std::string_view(bytes.data(), bytes.size())), {}});
      }
      mergePinnedBuckets<int64_t, std::monostate>(finalized, pins, pinValues);
      int64_t missing = facet.missing ? walk.missing(facet.segInfos, domains) : 0;
      emitCountPage<int64_t>(finalized, missing, std::nullopt,
          [](const auto& bucket) { return *bucket.key; },
          [this](auto& buckets) { executeResultChildren(buckets); });
      return true;
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : FieldFacetReq::Calc(op, parent, slot, numSlots, structural),
        profileRun(op.addExecutionProfileRun()),
        driver(op.view->segments().size(),
               [this](std::unique_ptr<MergeableIntFacet> m){ facetResult(*m); }) {
      keyWalk = keyWalkable();
      if (!thisOp().subOps.empty() || keyWalk) input.resize(op.view->segments().size());
      if (!thisOp().inlineSubOps.empty()) {
        inlineDriver.emplace(op.view->segments().size(),
            [this](std::unique_ptr<MergeableFieldFacetInline> m) {
              facetInlineResult(std::move(m));
            });
        inlineDriver->setCreator([this]() {
          return createInlineData(thisOp().inlineSubOps, thisOp().useVector
              ? thisOp().globalMax - thisOp().globalMin + 1 : 0);
        });
      }
    }
    IntFacetReq& thisOp() {
      return (IntFacetReq&)getOp();
    }

    // A key walk answers from the term dictionaries.
    void addReadAhead(NumericReadAhead& ahead, int32_t segnum, const typename SearchOp::Calculator::SegmentInput&) override {
      if (!keyWalk) ahead.column((size_t)segnum, thisOp().numberFieldInfo(segnum));
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domainHandle) override {
      assert(domainHandle.isDeliverable());
      if (segnum >= 0) domainHandle.assertScope(op.view->segments()[(size_t)segnum]);
      if (keyWalk && segnum >= 0) {
        input[(size_t)segnum] = std::move(domainHandle);
        int32_t seen = gatheredDomainsSeen.fetch_add(1, std::memory_order_acq_rel) + 1;
        if (seen < (int32_t)input.size()) return;
        if (walkKeys(input)) return;
        // Count the gathered domains the ordinary way.
        for (size_t i = 0; i < input.size(); i++) {
          auto profile = profilePiece(profileRun, (int32_t)i);
          driver.contribute([&](MergeableIntFacet& data) {
            countSegment(data, (int32_t)i, input[i].get(), profile.get());
          });
        }
        return;
      }
      DocSet* domain = domainHandle.get();
      if (!thisOp().inlineSubOps.empty()) {
        if (segnum == -1) {
          inlineDriver->completeEmpty();
          return;
        }
        if (!input.empty()) input[(size_t)segnum] = std::move(domainHandle);
        auto profile = profilePiece(profileRun, segnum);
        inlineDriver->contribute([&](MergeableFieldFacetInline& data) {
          InlineSegmentScope scope(data.inlineCalcs, segnum);
          int64_t expectedValues = domain ? domain->card()
              : thisOp().reader.segments()[(size_t)segnum].maxDoc();
          if (auto* piece = profile.get()) {
            piece->wire.max_doc = thisOp().reader.segments()[(size_t)segnum].maxDoc();
            piece->wire.domain_size = expectedValues;
            piece->wire.strategy = "inline";
            piece->details.emplace_back(domainDesc(domain));
          }
          data.counts.initialize(expectedValues,
              forcedInlineFacetEntryMode == InlineFacetEntryMode::FORCE_DENSE,
              forcedInlineFacetEntryMode == InlineFacetEntryMode::FORCE_SPARSE);
          int64_t keyBase = thisOp().useVector ? thisOp().globalMin : 0;
          thisOp().withIntColumn(domain, segnum, data.missing_num,
              [&](IntColReader& column, int32_t maxDoc) {
                if (!column.multiValued() && data.counts.acceptsKeyedBatches()) {
                  addKeyedValues(data, domain, column, maxDoc, keyBase);
                } else if (!column.multiValued() || column.multiSet()) {
                  forEachIntColValue(domain, column, maxDoc, data.missing_num,
                      [&](int32_t docid, int64_t value) LUXIR_INLINE {
                        data.counts.add(value - keyBase, docid);
                      });
                } else {
                  FacetCountResource resource(thisOp().req.memoryTracker, thisOp().facetName,
                      "facet document dedup");
                  DocBucketSet seen{&resource};
                  int32_t lastDoc = -1;
                  forEachIntColValue(domain, column, maxDoc, data.missing_num,
                      [&](int32_t docid, int64_t value) LUXIR_INLINE {
                        if (docid != lastDoc) {
                          seen.clear();
                          lastDoc = docid;
                        }
                        int64_t key = value - keyBase;
                        if (seen.insert(key).second) {
                          data.counts.touchEntry(data.counts.resolveEntry(key), docid);
                        }
                      });
                }
              });
        });
        return;
      }
      if (segnum == -1) {
        driver.completeEmpty();  // empty index -> empty result
        return;
      }
      if (!input.empty()) input[(size_t)segnum] = std::move(domainHandle);
      auto profile = profilePiece(profileRun, segnum);
      driver.contribute([&](MergeableIntFacet& data) {
        countSegment(data, segnum, domain, profile.get());
      });
    };

    void countSegment(MergeableIntFacet& data, int32_t segnum, DocSet* domain,
                      ExecutionProfilePieceState* profile);

    // The count pass as keyed batches: each batch of (value key, doc) goes to
    // the inline calculators whole, which share one read per metric column.
    LUXIR_NOINLINE void addKeyedValues(MergeableFieldFacetInline& data, DocSet* domain,
                                       IntColReader& column, int32_t maxDoc, int64_t keyBase) {
      static constexpr size_t BATCH = InlineColumnBatch::MAX_DOCS;
      static constexpr size_t FRAME = NumColumnFormat::BULK_SIZE;
      static_assert(BATCH % FRAME == 0);
      std::array<int64_t, BATCH> keys;
      std::array<int32_t, BATCH> docs;
      if (domain == nullptr && column.leafBounded()) {
        // Every document has one value, at its own rank: decode whole frames.
        for (int32_t first = 0; first < maxDoc;) {
          size_t size = std::min(BATCH, (size_t)(maxDoc - first));
          for (size_t at = 0; at < size; at += FRAME) {
            uint32_t decoded = 0;
            [[maybe_unused]] int64_t rank = column.decodeValueSubBlock(first + (int64_t)at, keys.data() + at, decoded);
            assert(rank == first + (int64_t)at && decoded == std::min(FRAME, size - at));
          }
          for (size_t i = 0; i < size; i++) {
            keys[i] -= keyBase;
            docs[i] = first + (int32_t)i;
          }
          data.counts.addKeyedBatch(std::span<const int64_t>(keys.data(), size),
                                    std::span<const int32_t>(docs.data(), size));
          first += (int32_t)size;
        }
        return;
      }
      size_t count = 0;
      forEachIntColValue(domain, column, maxDoc, data.missing_num,
          [&](int32_t docid, int64_t value) LUXIR_INLINE {
            keys[count] = value - keyBase;
            docs[count++] = docid;
            if (count == BATCH) {
              data.counts.addKeyedBatch(keys, docs);
              count = 0;
            }
          });
      if (count != 0) {
        data.counts.addKeyedBatch(std::span<const int64_t>(keys.data(), count),
                                  std::span<const int32_t>(docs.data(), count));
      }
    }

    void facetResult(MergeableIntFacet& merged) {
      auto lookup = [&](int64_t selected) -> int64_t {
        if (auto* counts = std::get_if<MergeableIntFacet::IntHash>(&merged.counts)) {
          auto it = counts->find(selected);
          return it == counts->end() ? 0 : it->second;
        }
        if (auto* counts = std::get_if<MergeableIntFacet::CountVector>(&merged.counts)) {
          uint64_t index = (uint64_t)selected - (uint64_t)merged.minValue;
          return index < counts->size() ? (*counts)[index] : 0;
        }
        return 0;
      };
      std::vector<std::optional<int64_t>> pins;
      for (int64_t selected : thisOp().selectedInts) pins.push_back(selected);
      std::optional<int64_t> other;
      auto finalized = finishCountBuckets([&](auto& finalizer) {
        if (auto* counts = std::get_if<MergeableIntFacet::IntHash>(&merged.counts)) {
          for (auto [value, count] : *counts) finalizer.add({value, count, {}});
        } else if (auto* counts = std::get_if<MergeableIntFacet::CountVector>(&merged.counts)) {
          for (size_t i = 0; i < counts->size(); i++) if ((*counts)[i] > 0) {
            finalizer.add({(int64_t)((uint64_t)merged.minValue + i), (*counts)[i], {}});
          }
        }
      }, pins, lookup, other);
      emitCountPage<int64_t>(finalized, merged.missing_num, other,
          [](const auto& bucket) { return *bucket.key; },
          [this](auto& buckets) { executeResultChildren(buckets); });
    }

    void facetInlineResult(std::unique_ptr<MergeableFieldFacetInline> data) {
      int64_t keyBase = thisOp().useVector ? thisOp().globalMin : 0;
      std::vector<std::optional<int64_t>> pins;
      pins.reserve(thisOp().selectedInts.size());
      for (int64_t value : thisOp().selectedInts) {
        if (!thisOp().useVector
            || (value >= thisOp().globalMin && value <= thisOp().globalMax)) {
          pins.emplace_back(value - keyBase);
        } else {
          pins.emplace_back(std::nullopt);
        }
      }
      auto label = [this, keyBase](const auto& bucket) {
        if (bucket.pinned()) return thisOp().selectedInts[bucket.pinIndex];
        return *bucket.key + keyBase;
      };
      auto children = [this](auto& buckets) { executeResultChildren(buckets); };
      if (const auto* keys = thisOp().intKeyFilter ? &*thisOp().intKeyFilter : nullptr) {
        inlineResult<int64_t>(std::move(data), pins, label, children, std::less<int64_t>{},
            [keys, keyBase](int64_t key) { return keys->accepts(key + keyBase); });
      } else {
        inlineResult<int64_t>(std::move(data), pins, label, children);
      }
    }

    std::vector<DomainHandle> bucketDomains(
        size_t segnum, std::span<const SelectedFacetBucket<int64_t>> buckets, DocSet* eligibility) {
      boost::unordered_flat_map<int64_t, int32_t> builderOfValue;
      builderOfValue.reserve(buckets.size());
      for (size_t i = 0; i < buckets.size(); i++) {
        builderOfValue.emplace(buckets[i].key, (int32_t)i);
      }
      return buildFacetBucketDomains(
          thisOp().reader.segments()[segnum], buckets.size(),
          [&](auto&& accept) {
            int64_t missing = 0;
            thisOp().facetSegIntCol(eligibility, (int32_t)segnum,
                                    missing, accept);
          }, [&](int64_t value) {
            auto it = builderOfValue.find(value);
            return it == builderOfValue.end() ? -1 : it->second;
          });
    }

    // Bucket domains come from the term postings, one bucket at a time, when
    // every segment holding the field has them and they read less than the
    // column pass (StrFacetBucketDomainPlan's rule for string facets).
    bool postingsBucketDomains(std::span<const SelectedFacetBucket<int64_t>> buckets) {
      if (forcedFacetBucketDomainSource == FacetBucketDomainSource::ORD_COLUMN) return false;
      int64_t domainDocs = 0, maxDocs = 0, selectedDocs = 0;
      for (size_t segnum = 0; segnum < input.size(); segnum++) {
        auto* info = thisOp().numberFieldInfo((int32_t)segnum);
        if (info != nullptr && !(info->flags & FieldType::INDEX_DOCS)) return false;
        int32_t segmentMax = thisOp().reader.segments()[segnum].maxDoc();
        maxDocs += segmentMax;
        DocSet* domain = input[segnum].get();
        domainDocs += domain != nullptr ? domain->card() : segmentMax;
      }
      if (forcedFacetBucketDomainSource == FacetBucketDomainSource::POSTINGS) return true;
      for (const auto& bucket : buckets) selectedDocs += bucket.count;
      return !StrFacetBucketDomainPlan::columnFaster(
          domainDocs, selectedDocs, maxDocs, (int64_t)buckets.size());
    }

    // Result children that walk the facet's column themselves, every bucket
    // in one pass (FacetChildExecutor), instead of bucket domains: taken when
    // every child binds and either column replay is forced or, with one
    // child, its binding dominates the bucket domains.
    bool replayResultChildren(std::span<const SelectedFacetBucket<int64_t>> buckets) {
      bool forced = forcedFacetFeedStrategy == FacetFeedStrategy::STRING_COLUMN_REPLAY;
      if (!forced && (forcedFacetFeedStrategy != FacetFeedStrategy::AUTO || thisOp().subOps.size() != 1)) {
        return false;
      }
      NumericFacetColumnSource source{.segInfos = thisOp().segInfos, .domains = input, .buckets = buckets};
      FacetChildContext context{.parent = *this, .numericColumn = &source};
      std::vector<std::unique_ptr<FacetChildExecutor>> bindings;
      bindings.reserve(thisOp().subOps.size());
      for (auto& [name, child] : thisOp().subOps) {
        unused(name);
        std::unique_ptr<FacetChildExecutor> binding(child->bindFacetChild(context));
        if (binding == nullptr || binding->feedKind() != FacetFeedKind::NUMERIC_COLUMN_REPLAY) return false;
        if (!forced && !binding->dominatesBucketDomains()) return false;
        bindings.push_back(std::move(binding));
      }
      if (profileRun) {
        for (auto& piece : profileRun->pieces) piece.details.emplace_back("result-feed=numeric-column-replay");
      }
      for (auto& binding : bindings) binding->execute();
      return true;
    }

    // The returned buckets' metrics in one more pass over the facet's column,
    // keyed by bucket (addKeyedBatch), instead of a domain per bucket that
    // each metric walks: for bare-column metrics and a column with one value
    // per document. Documents of other buckets are left out of the batches, so
    // the metric columns are read for the returned ones only.
    bool foldResultChildren(std::span<const SelectedFacetBucket<int64_t>> buckets, bool postings) {
      auto& facet = thisOp();
      if (forcedFacetSubOpInline != FacetSubOpInlineMode::AUTO
          || forcedFacetFeedStrategy != FacetFeedStrategy::AUTO
          || forcedFacetBucketDomainSource != FacetBucketDomainSource::AUTO
          || disableKeyedInlineBatchesForTests) return false;
      for (const auto& [name, child] : facet.subOps) {
        unused(name);
        if (!child->canInlineInBucket()
            || !(child->inlinesAsColumnBatch() || child->inlinesAsSegmentColumnBatch())) return false;
      }
      auto segments = facet.reader.segments();
      int64_t domainDocs = 0, selectedDocs = 0;
      for (size_t segnum = 0; segnum < input.size(); segnum++) {
        const auto* info = facet.numberFieldInfo((int32_t)segnum);
        if (info != nullptr && info->numValues != info->docsWithField) return false;
        DocSet* domain = input[segnum].get();
        domainDocs += domain != nullptr ? domain->card() : segments[segnum].maxDoc();
      }
      for (const auto& bucket : buckets) selectedDocs += bucket.count;
      // The postings of a small part of the domain read less than its column.
      if (postings && 2 * selectedDocs < domainDocs) return false;

      // The page holds the whole domain: every value may key the table itself,
      // by its offset, and none needs a lookup.
      static constexpr int64_t DIRECT_KEYS = 4096;
      int64_t width = facet.useVector ? facet.globalMax - facet.globalMin + 1 : 0;
      const bool direct = facet.useVector && width <= DIRECT_KEYS && selectedDocs >= domainDocs;
      const int64_t slots = direct ? width : (int64_t)buckets.size();
      // Each segment may hold a table until they merge. Where they do not fit,
      // the bucket domains come in blocks that do.
      auto& tracker = facet.req.memoryTracker;
      if (tracker.ceiling() != 0) {
        size_t stride = sizeof(int64_t);
        for (const auto& [name, child] : facet.subOps) {
          unused(name);
          stride = saturatingAdd(stride, child->inlineEntryBytes());
        }
        size_t bytes = saturatingMultiply(FacetEntryTable::residentBytes(stride, slots), std::max<size_t>(1, input.size()));
        if (bytes > (tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes())) / 2) return false;
      }

      // Otherwise the slot of each value, or -1. A value selected twice shares
      // one. By offset where filling that table is little beside the pass.
      const bool byOffset = facet.useVector && !direct && width <= std::max(DIRECT_KEYS, domainDocs / 8);
      std::vector<int32_t> slotOfOffset;
      boost::unordered_flat_map<int64_t, int32_t> slotOfValue;
      if (byOffset) slotOfOffset.assign((size_t)width, -1);
      auto slotAt = [&](int64_t value) LUXIR_INLINE -> int32_t {
        if (byOffset) return slotOfOffset[(size_t)(value - facet.globalMin)];
        auto found = slotOfValue.find(value);
        return found == slotOfValue.end() ? -1 : found->second;
      };
      auto held = [&](int64_t value) {
        return !facet.useVector || (value >= facet.globalMin && value <= facet.globalMax);
      };
      for (size_t i = 0; !direct && i < buckets.size(); i++) {
        int64_t value = buckets[i].key;
        if (!held(value) || slotAt(value) >= 0) continue;
        if (byOffset) slotOfOffset[(size_t)(value - facet.globalMin)] = (int32_t)i;
        else slotOfValue.emplace(value, (int32_t)i);
      }

      std::vector<std::pair<const std::string_view, SearchOp*>> children;
      for (const auto& [name, child] : facet.subOps) children.emplace_back(name, child);
      std::unique_ptr<MergeableFieldFacetInline> folded;
      SegmentMergeDriver<MergeableFieldFacetInline> folds(input.size(),
          [&](std::unique_ptr<MergeableFieldFacetInline> data) { folded = std::move(data); });
      folds.setCreator([&] { return this->createInlineData(children, slots); });
      folds.setOrdered();
      auto foldSegment = [&](size_t segnum) {
        Signal::emit("facetFoldSegment");
        folds.contribute(segnum, [&](MergeableFieldFacetInline& data) {
          DocSet* domain = input[segnum].get();
          typename FieldFacetReq::Calc::InlineSegmentScope scope(data.inlineCalcs, (int32_t)segnum);
          data.counts.initialize(domain ? domain->card() : segments[segnum].maxDoc(), false, false);
          facet.withIntColumn(domain, (int32_t)segnum, data.missing_num, [&](IntColReader& column, int32_t maxDoc) {
            if (direct && data.counts.acceptsKeyedBatches()) {
              addKeyedValues(data, domain, column, maxDoc, facet.globalMin);
            } else if (direct) {
              auto offsetOf = [&](int64_t value) LUXIR_INLINE { return (int32_t)(value - facet.globalMin); };
              foldSlots(data, domain, column, maxDoc, offsetOf);
            } else {
              foldSlots(data, domain, column, maxDoc, slotAt);
            }
          });
        });
      };
      if (input.empty()) folds.completeEmpty();
      else {
        auto fold = [&](FanoutScope* scope) {
          task_group_fanout(scope, input.size(), FanoutKind::EXHAUSTIVE,
              [&](size_t segnum) { return FanoutSize{fanoutDomainUnits(segments[segnum], input[segnum]), 0}; },
              [&](size_t segnum) { return [&foldSegment, segnum] { foldSegment(segnum); }; });
        };
        if (facet.req.tg != nullptr && fanoutCallerStartsAtBack(facet.req.tg)) {
          FanoutScope scope = facet.req.tg->child();
          fold(&scope);
          scope.join();
        } else {
          fold(nullptr);
        }
      }

      // A canceled fan-out leaves segments out, and the tables unmerged. The
      // request has failed: nothing reads these buckets.
      if (folded == nullptr) return true;
      if (profileRun) {
        for (auto& piece : profileRun->pieces) piece.details.emplace_back("result-feed=fused-columns");
      }
      folded->counts.finalize(false);
      std::vector<char*> entryOfSlot((size_t)slots, nullptr);
      folded->counts.forEachEntry([&](int64_t slot, char* entry) { entryOfSlot[(size_t)slot] = entry; });
      std::vector<char*> states;
      std::vector<int64_t> counts;
      for (const auto& bucket : buckets) {
        int32_t slot = !held(bucket.key) ? -1
            : direct ? (int32_t)(bucket.key - facet.globalMin) : slotAt(bucket.key);
        char* entry = slot < 0 ? nullptr : entryOfSlot[(size_t)slot];
        states.push_back(entry ? entry + sizeof(int64_t) : nullptr);
        counts.push_back(entry ? loadUnaligned<int64_t>(entry) : 0);
      }
      for (auto* calc : folded->inlineCalcs) calc->fillResult(states, counts);
      return true;
    }

    template <typename SlotAt>
    LUXIR_NOINLINE void foldSlots(MergeableFieldFacetInline& data, DocSet* domain,
                                  IntColReader& column, int32_t maxDoc, SlotAt& slotAt) {
      static constexpr size_t BATCH = InlineColumnBatch::MAX_DOCS;
      // A metric that takes no batches in this segment folds per document.
      const bool batches = data.counts.acceptsKeyedBatches();
      std::array<int64_t, BATCH> slots;
      std::array<int32_t, BATCH> docs;
      size_t count = 0;
      auto flush = [&] {
        if (count == 0) return;
        if (batches) {
          data.counts.addKeyedBatch(std::span<const int64_t>(slots.data(), count),
                                    std::span<const int32_t>(docs.data(), count));
        } else {
          for (size_t i = 0; i < count; i++) data.counts.add(slots[i], docs[i]);
        }
        count = 0;
      };
      auto take = [&](int32_t doc, int64_t value) LUXIR_INLINE {
        int32_t slot = slotAt(value);
        slots[count] = slot;
        docs[count] = doc;
        count += slot >= 0;
        if (count == BATCH) flush();
      };
      if (domain == nullptr && column.leafBounded()) {
        // Every document has one value, at its own rank: decode whole frames.
        std::array<int64_t, NumColumnFormat::BULK_SIZE> values;
        for (int32_t first = 0; first < maxDoc;) {
          uint32_t decoded = 0;
          [[maybe_unused]] int64_t rank = column.decodeValueSubBlock(first, values.data(), decoded);
          assert(rank == first && decoded != 0);
          for (uint32_t i = 0; i < decoded; i++) take(first + (int32_t)i, values[i]);
          first += (int32_t)decoded;
        }
      } else {
        forEachIntColValue(domain, column, maxDoc, data.missing_num, take);
      }
      flush();
    }

    void executeResultChildren(std::span<const SelectedFacetBucket<int64_t>> buckets) {
      if (thisOp().subOps.empty() || buckets.empty()) return;
      if (replayResultChildren(buckets)) return;
      bool postings = postingsBucketDomains(buckets);
      if (foldResultChildren(buckets, postings)) return;
      if (profileRun) {
        for (auto& piece : profileRun->pieces) {
          piece.details.emplace_back("result-feed=bucket-domains");
          piece.details.emplace_back(postings ? "bucket-domain-source=postings" : "bucket-domain-source=column");
        }
      }
      if (postings) {
        executeBucketChildren<int64_t>(buckets, FacetBucketProducer::INDEPENDENT, input,
            [this](size_t segnum, auto block, FacetBucketFeed feed) {
              const auto* info = thisOp().numberFieldInfo((int32_t)segnum);
              for (size_t i = 0; i < block.size(); i++) {
                auto term = encodeNumericTerm(block[i].key);
                feed(i, materializeTermDomain((int32_t)segnum, info,
                    std::string_view(term.data(), term.size()), input[segnum].get()));
              }
            });
        return;
      }
      executeBucketChildren<int64_t>(buckets, FacetBucketProducer::JOINT, input,
          [this](size_t segnum, auto block, FacetBucketFeed feed) {
            feedFacetBucketDomainChunks(
                thisOp().reader.segments()[segnum].maxDoc(), block,
                FACET_BUCKET_DOMAIN_BYTES, feed,
                [&](auto chunk) { return bucketDomains(segnum, chunk, input[segnum].get()); });
          });
    }

  };

  size_t facetBucketResidentBytes() const override {
    if (countDistinct != nullptr) {
      return saturatingAdd(sizeof(DistinctCalc<false>), distinctBindingBytes(valueDimension()));
    }
    int64_t width = useVector ? globalMax - globalMin + 1 : 0;
    size_t bytes = sizeof(Calc);
    if (inlineSubOps.empty()) {
      size_t counter = useVector
          ? (size_t)width * sizeof(int64_t)
          : 0;
      bytes = saturatingAdd(bytes, counter);
    } else {
      size_t stride = sizeof(int64_t);
      for (auto& [name, child] : inlineSubOps) {
        stride = saturatingAdd(stride, child->inlineEntryBytes());
      }
      bytes = saturatingAdd(bytes, FacetEntryTable::residentBytes(stride, width));
    }
    if (!subOps.empty()) {
      bytes = saturatingAdd(bytes,
          saturatingMultiply(reader.segments().size(), sizeof(DomainHandle)));
    }
    return bytes;
  }

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    if (countDistinct != nullptr) return new DistinctCalc<false>(
        *this, parent, slot, numSlots, {}, valueDimension(), structural);
    return new Calc(*this, parent, slot, numSlots, structural);
  };


};

class FullTextFacetReq : public FieldFacetReq {
  class MergeableStrFacet : public MergeableData {
  public:
    boost::unordered_flat_map<std::string, int64_t> counts;
    int64_t missing_num = 0; // number of missing values in this segment

    static MergeableStrFacet* merge(MergeableStrFacet* a, MergeableStrFacet* b) {
      // merge the smaller collector into the larger collector, or if both the same size, merge
      // the less competitive collector into the more competitive collector.
      if (a->counts.size() < b->counts.size()) {
        std::swap(a,b);
      }

      // Reserve for the union first; see MergeableIntFacet::merge.
      a->counts.reserve(a->counts.size() + b->counts.size());
      for (auto [val, count] : b->counts) {
        a->counts[val] += count;
      }
      a->missing_num += b->missing_num;
      return a;
    }
  };

  class MergeableTextInline : public MergeableFieldFacetInline {
    MemPool termPool;
    size_t termBytesCharged = 0;
  public:
    boost::unordered_flat_map<std::string_view, int64_t> termIds;
    std::vector<std::string_view> terms;
    RequestMemTracker* tracker = nullptr;
    std::string chargeDetail;

    int64_t termId(std::string_view term) {
      auto it = termIds.find(term);
      if (it != termIds.end()) return it->second;
      // Reserve pooled term bytes, open-addressed map slots, and amortized
      // reverse-label capacity alongside the entry table's aggregate charge.
      size_t bytes = term.size()
          + 2 * (sizeof(std::pair<std::string_view, int64_t>) + 1)
          + 2 * sizeof(std::string_view);
      tracker->charge(bytes, "facet aggregate state", chargeDetail);
      termBytesCharged += bytes;
      char* text = termPool.alloc(term.size());
      memcpy(text, term.data(), term.size());
      std::string_view stored(text, term.size());
      int64_t id = (int64_t)terms.size();
      terms.push_back(stored);
      termIds.emplace(stored, id);
      return id;
    }

    static MergeableTextInline* merge(MergeableTextInline* a, MergeableTextInline* b) {
      if (a->counts.size() < b->counts.size()) std::swap(a, b);
      a->counts.merge(b->counts, [&](int64_t id) {
        return a->termId(b->terms[(size_t)id]);
      });
      a->missing_num += b->missing_num;
      return a;
    }

    ~MergeableTextInline() {
      if (termBytesCharged != 0) tracker->release(termBytesCharged);
    }
  };

  // FieldFacet.after, an indexed term as given, and its direction.
  std::optional<std::string> afterTerm;
  bool afterDescending = false;

  bool acceptsTerm(std::string_view term) const {
    if (!afterTerm) return true;
    return afterDescending ? term < *afterTerm : term > *afterTerm;
  }

public:
  FullTextFacetReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view, const ReqFieldFacet& fieldFacet,
    std::string_view fieldName, std::string_view facetName, int64_t limit,
    int64_t minCount, bool missing,
    std::span<const std::string_view> selected,
    std::optional<std::string> afterTerm = std::nullopt, bool afterDescending = false) :
  FieldFacetReq(req, view, fieldFacet, fieldName, facetName, limit, minCount, missing,
                {}, selected),
  afterTerm(std::move(afterTerm)), afterDescending(afterDescending) {}

  bool canEmitAsBucketChild() const override {
    return true;
  }

  class Calc : public FieldFacetReq::Calc {
    SegmentMergeDriver<MergeableStrFacet> driver;
    std::optional<SegmentMergeDriver<MergeableTextInline>> inlineDriver;
    std::vector<DomainHandle> input;
  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : FieldFacetReq::Calc(op, parent, slot, numSlots, structural),
        driver(op.view->segments().size(),
               [this](std::unique_ptr<MergeableStrFacet> m){ facetResult(*m); }) {
      if (!thisOp().subOps.empty()) input.resize(op.view->segments().size());
      if (!thisOp().inlineSubOps.empty()) {
        inlineDriver.emplace(op.view->segments().size(),
            [this](std::unique_ptr<MergeableTextInline> m) {
              facetInlineResult(std::move(m));
            });
        inlineDriver->setCreator([this]() {
          std::unique_ptr<MergeableTextInline> data(
              createInlineData<MergeableTextInline>(thisOp().inlineSubOps, 0));
          data->tracker = &thisOp().req.memoryTracker;
          data->chargeDetail = std::format("facet '{}' term keys", thisOp().facetName);
          return data.release();
        });
      }
    }
    FullTextFacetReq& thisOp() {
      return (FullTextFacetReq&)getOp();
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domainHandle) override {
      assert(domainHandle.isDeliverable());
      if (segnum >= 0) domainHandle.assertScope(op.view->segments()[(size_t)segnum]);
      DocSet* domain = domainHandle.get();
      if (inlineDriver.has_value()) {
        if (segnum == -1) {
          inlineDriver->completeEmpty();
          return;
        }
        if (!input.empty()) input[(size_t)segnum] = std::move(domainHandle);
        calcInline(segnum, domain);
        return;
      }
      if (segnum == -1) {
        driver.completeEmpty();  // empty index -> empty result
        return;
      }
      if (!input.empty()) input[(size_t)segnum] = std::move(domainHandle);
      driver.contribute([&](MergeableStrFacet& data) {
        boost::unordered_flat_map<std::string, int64_t>& counts = data.counts;
        auto& segment = thisOp().reader.segments()[segnum];
        int32_t maxDoc = segment.maxDoc();
        DomainView domainView(domain, maxDoc);
        auto poolGuard = MemPool::threadLocalPoolGuard();
        auto* info = thisOp().segInfos.at((size_t)segnum);
        if (!info) {
          // field absent in this segment: all in-domain docs are missing
          data.missing_num += domainView.card;
          return;
        }
        auto& postingsReader = segment.postingsReader();
        const auto& fieldInfo = *info;
        if (domainView.compCard != 0) {
          domainView.materializeBits(poolGuard.pool());
        }
        TermsEnum tenum(poolGuard.pool(), postingsReader, fieldInfo);
        while (tenum.nextTerm()) {
          int32_t docFreq = tenum.docFreq();
          int64_t count;
          if (domainView.compCard == 0) {
            // Avoid even constructing a postings enum for the all-docs case.
            count = docFreq;
          } else {
            DocsOnlyEnum denum(tenum);
            count = countTermInDomain(domainView, denum, docFreq);
          }
          // use heterogeneous lookup in the future to avoid creating string when not needed
          if (count > 0 || thisOp().minCount == 0) {
            counts[(std::string) (std::string_view) tenum.term()] += count;
          }
        }
        if (thisOp().missing) {
          DocsReader docsReader(postingsReader, fieldInfo);
          data.missing_num += countMissingInDomain(domainView, docsReader);
        }
      });
    }

    void calcInline(int32_t segnum, DocSet* domain) {
      inlineDriver->contribute([&](MergeableTextInline& data) {
        InlineSegmentScope scope(data.inlineCalcs, segnum);
        data.counts.initialize(0, false, true);
        auto& segment = thisOp().reader.segments()[(size_t)segnum];
        DomainView view(domain, segment.maxDoc());
        auto* field = thisOp().segInfos.at((size_t)segnum);
        if (!field) {
          data.missing_num += view.card;
          return;
        }
        auto& postings = segment.postingsReader();
        const auto& info = *field;
        TermsEnum terms(MemPool::threadLocal(), postings, info);
        int32_t lastDoc = -1;
        while (terms.nextTerm()) {
          DocsOnlyEnum docs(terms);
          char* entry = nullptr;
          forEachPostingInDomain(docs, terms.docFreq(), domain,
              [&](int32_t docid) LUXIR_INLINE {
                // Resolve on the first matching doc, leaving zero-match terms
                // out of the touched-only inline result and its dictionary.
                if (entry == nullptr) {
                  // A term's postings ascend, so only its first in-domain doc
                  // can step backwards; a term with none never rewinds.
                  if (docid < lastDoc) {
                    for (auto* calc : data.inlineCalcs) calc->rewind();
                  }
                  entry = data.counts.resolveEntry(data.termId((std::string_view)terms.term()));
                }
                data.counts.touchEntry(entry, docid);
                lastDoc = docid;
              });
        }
        if (thisOp().missing) {
          DocsReader docs(postings, info);
          data.missing_num += countMissingInDomain(view, docs);
        }
      });
    }

    // mincount 0: the terms of the segment dictionaries no document in the
    // domain reached, which calcInline leaves out. An unbounded page takes
    // all of them; otherwise only the best `need` in key order can reach the
    // page, held aside (request memory) until every segment has offered its
    // own.
    void textZeroCounts(MergeableTextInline& data, bool descending, size_t need,
                        const std::function<void(int64_t)>& emit) {
      auto& facet = thisOp();
      struct Charge {
        RequestMemTracker& tracker;
        size_t bytes = 0;
        ~Charge() { tracker.release(bytes); }
      } charge{facet.req.memoryTracker};
      std::string detail = std::format("facet '{}'", facet.facetName);
      constexpr size_t SET_NODE_BYTES = 64;
      std::set<std::string> best;
      boost::unordered_flat_set<int64_t> padded;  // unbounded: ids emitted
      const bool bounded = need != std::numeric_limits<size_t>::max();
      for (size_t segnum = 0; segnum < facet.reader.segments().size(); segnum++) {
        auto* info = facet.segInfos.at(segnum);
        if (!info) continue;
        auto pool = MemPool::threadLocalPoolGuard();
        TermsEnum terms(pool.pool(), facet.reader.segments()[segnum].postingsReader(), *info);
        size_t offered = 0;
        while (terms.nextTerm()) {
          auto term = (std::string_view)terms.term();
          if (!facet.acceptsTerm(term)) continue;
          // Reached terms have an entry; an id without one is a selected term
          // or one an earlier segment padded.
          auto known = data.termIds.find(term);
          if (known != data.termIds.end() && data.counts.contains(known->second)) continue;
          if (!bounded) {
            if (known == data.termIds.end() || padded.insert(known->second).second) {
              int64_t id = data.termId(term);
              padded.insert(id);
              emit(id);
            }
            continue;
          }
          if (best.size() == need) {
            // Ascending, this segment's later terms lose too.
            if (!descending && term >= *best.rbegin()) break;
            if (descending && term <= *best.begin()) continue;
          }
          if (!best.emplace(term).second) continue;
          charge.tracker.charge(term.size() + SET_NODE_BYTES, "facet zero-count padding", detail);
          charge.bytes += term.size() + SET_NODE_BYTES;
          if (best.size() > need) {
            auto worst = descending ? best.begin() : std::prev(best.end());
            charge.tracker.release(worst->size() + SET_NODE_BYTES);
            charge.bytes -= worst->size() + SET_NODE_BYTES;
            best.erase(worst);
          }
          // Ascending, a segment's first `need` offers are its best.
          if (!descending && ++offered == need) break;
        }
      }
      for (const auto& term : best) emit(data.termId(term));
    }

    void facetInlineResult(std::unique_ptr<MergeableTextInline> data) {
      auto* raw = data.get();
      auto* terms = &data->terms;
      std::vector<std::optional<int64_t>> pins;
      pins.reserve(thisOp().selectedStrings.size());
      for (std::string_view pin : thisOp().selectedStrings) {
        // Every selected term gets an id, so a zero-count bucket padded for
        // it is the same key and merges with the pin.
        pins.push_back(data->termId(pin));
      }
      inlineResult<std::string>(std::move(data), pins,
          [this, terms](const auto& bucket) {
            return std::string(bucket.pinned()
                ? thisOp().selectedStrings[bucket.pinIndex] : (*terms)[(size_t)*bucket.key]);
          }, [this](auto& buckets) { executeResultChildren(buckets); },
          [terms](int64_t a, int64_t b) { return (*terms)[(size_t)a] < (*terms)[(size_t)b]; },
          [this, terms](int64_t key) { return thisOp().acceptsTerm((*terms)[(size_t)key]); },
          [this, raw](bool descending, size_t need, auto&& emit) {
            textZeroCounts(*raw, descending, need, emit);
          });
    }

    void executeResultChildren(
        std::span<const SelectedFacetBucket<std::string_view>> buckets) {
      executeBucketChildren<std::string_view>(buckets,
          FacetBucketProducer::INDEPENDENT, input,
          [this](size_t segnum, auto block, FacetBucketFeed feed) {
            auto* info = thisOp().segInfos.at(segnum);
            for (size_t i = 0; i < block.size(); i++) {
              feed(i, materializeTermDomain((int32_t)segnum, info, block[i].key,
                                            input[segnum].get()));
            }
          });
    }

    void facetResult(MergeableStrFacet& merged) {
      auto& mr = op.req.lastResponse->mr;  // arena for this leaf result
      auto& facetResultProto = *slotArm<luxir::api::FacetResult>(nullptr);
      auto minCount = thisOp().minCount;
      auto limit = thisOp().limit;
      auto missing = thisOp().missing;

      // TODO: stream into FieldBucketFinalizer instead of collecting every
      // counted value (see finalizeFieldBuckets in FacetEmit.h).
      std::vector<FacetCandidate<std::string>> candidates;
      int64_t total = 0;
      for (auto [val, count] : merged.counts) {
        if (!thisOp().acceptsTerm(val)) continue;
        total += count;
        candidates.push_back({std::move(val), count, {}});
      }
      std::vector<std::optional<std::string>> pins;
      std::vector<PinnedBucketValue<>> pinValues;
      pins.reserve(thisOp().selectedStrings.size());
      pinValues.reserve(thisOp().selectedStrings.size());
      for (std::string_view selected : thisOp().selectedStrings) {
        pins.emplace_back(selected);
        int64_t count = 0;
        auto it = merged.counts.find(std::string(selected));
        if (it != merged.counts.end()) count = it->second;
        pinValues.push_back({count, {}});
      }
      auto finalized = thisOp().countOrder.countDescending()
          ? finalizeCountFieldBuckets(std::move(candidates), minCount, 0, limit)
          : finalizeFieldBuckets(std::move(candidates), minCount, 0, limit,
                CountKeyBucketOrder<std::less<std::string>>{thisOp().countOrder, {}});
      if (thisOp().otherCount) facetResultProto.sum_other_counts = total - facetPageCount(finalized);
      mergePinnedBuckets<std::string, std::monostate>(finalized, pins, pinValues);
      std::vector<std::pair<std::string, int64_t>> countVec;
      countVec.reserve(finalized.size());
      for (auto& bucket : finalized) {
        assert(bucket.key.has_value());
        countVec.emplace_back(std::move(*bucket.key), bucket.count);
      }
      thisOp().emitFieldBuckets(facetResultProto, countVec, mr);
      thisOp().setNextAfter(facetResultProto, finalized, mr);
      if (missing) {
        facetResultProto.missing = merged.missing_num;
      }
      if (!thisOp().subOps.empty()) {
        auto buckets = selectedBuckets<std::string_view>(finalized,
            [&](size_t i) -> std::string_view { return countVec[i].first; },
            [](size_t) { return std::optional<FacetBucketId>(); });
        executeResultChildren(buckets);
      }
    }

  };

  size_t facetBucketResidentBytes() const override {
    return saturatingAdd(sizeof(Calc), subOps.empty() ? 0
        : saturatingMultiply(reader.segments().size(), sizeof(DomainHandle)));
  }

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    return new Calc(*this, parent, slot, numSlots, structural);
  }
};

class FixedBucketFacetReq : public FacetReq {
  size_t numBuckets;
  std::span<const size_t> selectedBuckets;

protected:
  // Sub-ops folded in the count pass, into an entry per bucket (init()),
  // instead of run over a domain per emitted bucket.
  std::vector<std::pair<const std::string_view, SearchOp*>> inlineSubOps;

public:
  using InlineData = FieldFacetReq::MergeableFieldFacetInline;
  struct CountView { std::span<const int64_t> counts; int64_t missing_num; };

  // Merges b's inline entries into a's, keeping the result in a.
  static void mergeInlineData(std::unique_ptr<InlineData>& a, std::unique_ptr<InlineData>& b) {
    if (a && b) {
      InlineData* kept = InlineData::merge(a.get(), b.get());
      if (kept != a.get()) std::swap(a, b);
    } else if (b) {
      std::swap(a, b);
    }
  }

  class MergeableFixedBuckets : public MergeableData {
  public:
    std::vector<int64_t> counts;
    int64_t missing_num = 0;
    std::unique_ptr<InlineData> inlineData;

    static MergeableFixedBuckets* merge(
        MergeableFixedBuckets* a, MergeableFixedBuckets* b) {
      if (a->counts.empty()) {
        std::swap(a, b);
      } else if (!b->counts.empty()) {
        assert(a->counts.size() == b->counts.size());
        for (size_t i = 0; i < a->counts.size(); i++) {
          a->counts[i] += b->counts[i];
        }
      }
      a->missing_num += b->missing_num;
      mergeInlineData(a->inlineData, b->inlineData);
      return a;
    }
  };

  // Buffers a facet walk's (key, doc) pairs into keyed batches for an inline
  // entry table, and feeds whole zones (all their docs in one bucket) as
  // runs. Without keyed batches, each doc goes to the table on its own.
  class InlineFeed {
    static constexpr size_t BATCH = InlineColumnBatch::MAX_DOCS;
    FacetEntryTable& table;
    std::array<int64_t, BATCH> keys;
    std::array<int32_t, BATCH> docs;
    size_t count = 0;

  public:
    const bool keyed;
    explicit InlineFeed(FacetEntryTable& table) : table(table), keyed(table.acceptsKeyedBatches()) {}

    LUXIR_INLINE void add(int64_t key, int32_t doc) {
      if (!keyed) {
        table.add(key, doc);
        return;
      }
      keys[count] = key;
      docs[count++] = doc;
      if (count == BATCH) flush();
    }

    void flush() {
      if (count == 0) return;
      table.addKeyedBatch(std::span<const int64_t>(keys.data(), count),
                          std::span<const int32_t>(docs.data(), count));
      count = 0;
    }

    // The in-domain docs of a WHOLE zone over a leafBounded() column, where
    // value ranks are docs; keyed feeds only.
    LUXIR_NOINLINE void run(int64_t key, const IntZoneRun& run) {
      assert(keyed);
      flush();
      std::array<int32_t, BATCH> runDocs;
      size_t n = 0;
      auto emit = [&](int32_t doc) LUXIR_INLINE {
        runDocs[n++] = doc;
        if (n == BATCH) {
          table.addRun(key, runDocs);
          n = 0;
        }
      };
      switch (run.kind) {
        case IntZoneRun::Kind::ALL:
          for (int64_t doc = run.begin; doc < run.end; doc++) emit((int32_t)doc);
          break;
        case IntZoneRun::Kind::BITS:
          // run.words bit 0 is doc run.begin, which a run of a run-shaped block
          // need not align to a word.
          for (int64_t base = run.begin; base < run.end; base += 64) {
            uint64_t word = run.words[(base - run.begin) / 64];
            if (run.end - base < 64) word &= (1ULL << (run.end - base)) - 1;
            for (; word != 0; word &= word - 1) {
              emit((int32_t)(base + std::countr_zero(word)));
            }
          }
          break;
        case IntZoneRun::Kind::ARRAY:
          for (int32_t doc : run.docs) emit(doc);
          break;
      }
      if (n != 0) table.addRun(key, std::span<const int32_t>(runDocs.data(), n));
    }
  };

  FixedBucketFacetReq(
      SearchRequest& req, const std::shared_ptr<IndexReader>& view, std::string_view fieldName,
      std::string_view facetName, int64_t minCount, bool missing,
      size_t numBuckets,
      std::span<const size_t> selectedBuckets)
    : FacetReq(req, view, fieldName, facetName, -1, minCount, missing),
      numBuckets(numBuckets), selectedBuckets(selectedBuckets) {}

  size_t bucketCount() const { return numBuckets; }
  size_t facetBucketResidentBytes() const override {
    size_t bytes = countDistinct == nullptr
        ? saturatingAdd(sizeof(Calc<false>) + sizeof(MergeableFixedBuckets),
            saturatingMultiply(numBuckets, sizeof(int64_t)))
        : saturatingAdd(sizeof(Calc<true>) + sizeof(DistinctFacetCounts),
            distinctBindingBytes({true, 0, (uint64_t)numBuckets}));
    if (!subOps.empty() || requiresWholeReaderDomain()) {
      bytes = saturatingAdd(bytes, FacetBucketBlockExecutor::inputDomainBytes(reader).wholeReader);
    }
    if (!inlineSubOps.empty()) {
      size_t stride = sizeof(int64_t);
      for (auto& [name, child] : inlineSubOps) {
        stride = saturatingAdd(stride, child->inlineEntryBytes());
      }
      bytes = saturatingAdd(bytes, FacetEntryTable::residentBytes(stride, (int64_t)numBuckets));
    }
    return bytes;
  }
  std::span<const size_t> selectedBucketIndexes() const {
    return selectedBuckets;
  }

  bool canEmitAsBucketChild() const override { return true; }

  virtual size_t bindingStateChunkBytes() const {
    return FacetBucketBlockExecutor::BINDING_BYTES;
  }
  virtual FacetBucketProducer bucketProducer() const = 0;
  // How a parallel block may call feedBucketDomains. A range pass reads the
  // immutable column into call-local builders, so any calls may run at once.
  virtual FacetBucketConcurrency bucketProducerConcurrency() const {
    return FacetBucketConcurrency::ANY;
  }

  virtual bool requiresWholeReaderDomain() const { return false; }

  virtual std::vector<size_t> emittedBuckets(
      CountView merged,
      std::span<const uint8_t> pinned) const {
    unused(merged);
    unused(pinned);
    std::vector<size_t> emitted;
    emitted.reserve(bucketCount());
    for (size_t i = 0; i < bucketCount(); i++) emitted.push_back(i);
    return emitted;
  }

  virtual void emitBucketResult(
      luxir::api::FacetResult& result,
      CountView merged,
      std::span<const size_t> emitted,
      std::pmr::memory_resource& mr) const = 0;

  // Storage and finalized layout are independent of the shared segment and
  // result-child lifecycle. The fixed policy is empty and keeps its old data.
  template <bool Distinct>
  struct FixedStorage {
    using Data = std::conditional_t<Distinct, DistinctFacetCounts, MergeableFixedBuckets>;
    static constexpr bool growing = false;
    explicit FixedStorage(SearchOp&) {}
    static void initialize(FixedBucketFacetReq& op, Data& data) {
      if constexpr (!Distinct) if (data.counts.empty()) data.counts.assign(op.bucketCount(), 0);
    }
    static Data* create(FixedBucketFacetReq& op, DistinctFacetMode mode) {
      if constexpr (Distinct) return new Data(op.req.memoryTracker,
          std::format("facet '{}'", op.name), mode,
          FacetDimension{true, 0, (uint64_t)op.bucketCount()}, op.groupDimension(), FacetReq::isContiguous);
      else return new Data;
    }
    template <typename Emit>
    static void finish(FixedBucketFacetReq& op, Data& data, Emit&& emit) {
      if constexpr (Distinct) {
        data.finish();
        std::vector<int64_t> counts(op.bucketCount());
        for (size_t i = 0; i < counts.size(); i++) counts[i] = data.count((int64_t)i);
        emit(CountView{counts, data.missing()});
      } else emit(CountView{data.counts, data.missing_num});
    }
    static size_t bucketCount(const FixedBucketFacetReq& op) { return op.bucketCount(); }
    static std::vector<uint8_t> pinned(const FixedBucketFacetReq& op) { return std::vector<uint8_t>(op.bucketCount()); }
    static std::vector<size_t> emitted(FixedBucketFacetReq& op, CountView counts, std::span<const uint8_t> pinned) {
      return op.emittedBuckets(counts, pinned);
    }
    static void emit(FixedBucketFacetReq& op, api::FacetResult& result, CountView counts,
                     std::span<const size_t> emitted, std::pmr::memory_resource& mr) {
      op.emitBucketResult(result, counts, emitted, mr);
    }
  };

  virtual void checkEmittedBucketCount(size_t) const {}

  template <bool Distinct = false, typename Storage = FixedStorage<Distinct>>
  class Calc : public Calculator {
  public:
    using Data = typename Storage::Data;
  private:
    SegmentMergeDriver<Data> driver;
    DistinctFacetMode mode = DistinctFacetMode::AUTO;
    std::atomic<int32_t> gatheredDomainsSeen{0};
    // The merged inline entries while the result is built.
    InlineData* inlineResult = nullptr;

  protected:
    // Per-segment incoming domains, kept only while something later reads
    // them: the whole-reader gather, and result-stage sub-op execution, where
    // the producer intersects them with each bucket.
    std::vector<DomainHandle> input;

    [[no_unique_address]] Storage storage;

    FixedBucketFacetReq& fixedOp() {
      return (FixedBucketFacetReq&)getOp();
    }

    virtual void collectSegment(
        Data& data, int32_t segnum, const DomainHandle& domain) = 0;
    // The FacetBucketBlockExecutor domain source for result children.
    virtual void feedBucketDomains(
        size_t segnum, std::span<const SelectedFacetBucket<size_t>> block,
        FacetBucketFeed feed) = 0;
    virtual void feedIdentityDomains(size_t segnum,
        std::span<const SelectedFacetBucket<size_t>> block, DomainHandle eligibility,
        FacetBucketFeed feed) = 0;
    virtual Query::Weight* bucketSelection(size_t) { return nullptr; }
    // A segment whose domain is a range of this facet's own column.
    virtual bool collectsColumnRange(int32_t segnum) {
      unused(segnum);
      return false;
    }
    virtual void collectColumnRange(Data& data, int32_t segnum, const PointsReader::ValueRange& range) {
      unused(data);
      unused(segnum);
      unused(range);
      assert(false);
      std::unreachable();
    }
    virtual void prepareGatheredDomains(FanoutScope* tg) {
      unused(tg);
    }

    void collectInputSegment(int32_t segnum, const DomainHandle& domain) {
      driver.contribute([&](Data& data) {
        storage.initialize(fixedOp(), data);
        collectSegment(data, segnum, domain);
        if constexpr (Storage::growing) storage.observe(data);
      });
    }

    void prepareAndDispatch(FanoutScope* tg) {
      prepareGatheredDomains(tg);
      task_group_fanout(tg, input.size(), FanoutKind::EXHAUSTIVE, [&](size_t segnum) {
        return FanoutSize{fanoutDomainUnits(fixedOp().reader.segments()[segnum], input[segnum]), 0};
      }, [&](size_t segnum) {
        return [this, segnum, domain = input[segnum]]() {
          collectInputSegment((int32_t)segnum, domain);
        };
      });
    }

    void facetResult(CountView merged) {
      auto& mr = op.req.lastResponse->mr;

      auto pinned = storage.pinned(fixedOp());
      for (size_t bucket : fixedOp().selectedBucketIndexes()) {
        pinned[bucket] = 1;
      }
      auto emitted = storage.emitted(fixedOp(), merged, pinned);
      fixedOp().checkEmittedBucketCount(emitted.size());
      auto* result = slotArm<luxir::api::FacetResult>(nullptr);
      storage.emit(fixedOp(), *result, merged, emitted, mr);
      fillInlineResults(emitted);
      executeResultChildren(merged, emitted, pinned);
    }

    // The emitted buckets' inline sub-op values, from the merged entries; a
    // bucket no document reached has no entry, and its metrics are null.
    void fillInlineResults(std::span<const size_t> emitted) {
      if (fixedOp().inlineSubOps.empty() || emitted.empty()) return;
      std::unique_ptr<InlineData> empty;
      InlineData* data = inlineResult;
      if (data == nullptr) {
        empty.reset(createInlineData());
        data = empty.get();
      }
      boost::unordered_flat_map<int64_t, char*> entries;
      entries.reserve(data->counts.size());
      data->counts.forEachEntry([&](int64_t key, char* entry) { entries.emplace(key, entry); });
      std::vector<char*> states;
      std::vector<int64_t> counts;
      states.reserve(emitted.size());
      counts.reserve(emitted.size());
      for (size_t bucket : emitted) {
        // A growing layout keys entries by the bucket's lower fence, which
        // stays put while the directory grows; a fixed one by bucket index.
        int64_t key;
        if constexpr (Storage::growing) key = storage.layout[bucket];
        else key = (int64_t)bucket;
        auto found = entries.find(key);
        char* entry = found == entries.end() ? nullptr : found->second;
        states.push_back(entry ? FacetEntryTable::metricState(entry) : nullptr);
        counts.push_back(entry ? loadUnaligned<int64_t>(entry) : 0);
      }
      for (auto* calc : data->inlineCalcs) calc->fillResult(states, counts);
    }

    InlineData* createInlineData() {
      auto data = std::make_unique<InlineData>();
      auto& ops = fixedOp().inlineSubOps;
      data->inlineCalcs.reserve(ops.size());
      for (auto& [key, subop] : ops) {
        data->inlineCalcs.push_back(subop->createInlineCalculator(this, -1, -1));
      }
      std::string detail = data->inlineCalcs.size() == 1
          ? std::format("facet '{}' metric '{}'", fixedOp().facetName,
                        data->inlineCalcs.front()->getOp().name)
          : std::format("facet '{}' inline metrics", fixedOp().facetName);
      // A growing layout's cells key by lower fence: sparse entries.
      int64_t keySpace = Storage::growing ? 0 : (int64_t)fixedOp().bucketCount();
      data->counts.configure(data->inlineCalcs, op.req.memoryTracker, keySpace,
                             std::move(detail), inlineFacetEntryStatsForTests);
      return data.release();
    }

    // Runs walk(inlineData, feed) with the inline calculators bound to the
    // segment, then flushes the feed.
    template <typename Walk>
    void withInlineSegment(std::unique_ptr<InlineData>& slot, int32_t segnum,
                           DocSet* domain, Walk&& walk) {
      if (!slot) slot.reset(createInlineData());
      InlineData& data = *slot;
      int32_t maxDoc = fixedOp().reader.segments()[(size_t)segnum].maxDoc();
      data.counts.initialize(domain ? domain->card() : maxDoc,
          forcedInlineFacetEntryMode == InlineFacetEntryMode::FORCE_DENSE,
          forcedInlineFacetEntryMode == InlineFacetEntryMode::FORCE_SPARSE);
      auto poolGuard = MemPool::threadLocalPoolGuard();
      auto& calcs = data.inlineCalcs;
      size_t started = 0;
      auto endSegments = scope_guard([&]() noexcept {
        for (size_t i = 0; i < started; i++) calcs[i]->endSeg(segnum);
      });
      for (; started < calcs.size(); started++) calcs[started]->startSeg(segnum);
      InlineFeed feed(data.counts);
      walk(data, feed);
      feed.flush();
    }

    // Post-selection sub-op execution sizes each bucket block from the child
    // plans' retained bytes and feeds every segment; a bucket's bindings close
    // after its last segment. The subclass producer decides how many of a
    // segment's bucket domains are alive at once.
    void executeResultChildren(
        CountView merged,
        std::span<const size_t> emitted,
        std::span<const uint8_t> pinned) {
      if (fixedOp().subOps.empty() || emitted.empty()) return;

      std::vector<SelectedFacetBucket<size_t>> buckets;
      buckets.reserve(emitted.size());
      for (size_t i = 0; i < emitted.size(); i++) {
        buckets.push_back({
            .key = emitted[i],
            .id = FacetBucketId{(int64_t)emitted[i]},
            .count = merged.counts.empty() ? 0 : merged.counts[emitted[i]],
            .owner = FacetOwnerSlot{(int32_t)i},
            .output = FacetOutputSlot{(int32_t)i},
            .flags = pinned[emitted[i]] != 0
                ? FacetBucketFlags::PINNED : FacetBucketFlags::NONE,
            .countBoundsDocs = fixedOp().countDistinct == nullptr
        });
      }

      std::vector<SearchOp*> children;
      children.reserve(fixedOp().subOps.size());
      for (auto& [name, child] : fixedOp().subOps) {
        unused(name);
        children.push_back(child);
      }

      FacetBucketBlockExecutor::execute<size_t>(
          *this, children, buckets, fixedOp().reader,
          {fixedOp().bucketProducer(), fixedOp().bucketProducerConcurrency()},
          [this](size_t segnum, auto block, FacetBucketFeed feed) {
            feedBucketDomains(segnum, block, feed);
          },
          fixedOp().bindingStateChunkBytes(),
          input, [this](size_t segnum, auto block, DomainHandle eligibility, FacetBucketFeed feed) {
            feedIdentityDomains(segnum, block, std::move(eligibility), feed);
          }, [this](const auto& bucket) { return bucketSelection(bucket.key); });
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : Calculator(op, parent, slot, numSlots, structural),
        driver(op.view->segments().size(),
               [this](std::unique_ptr<Data> merged) {
                 if constexpr (requires { merged->inlineData; }) {
                   inlineResult = merged->inlineData.get();
                 }
                 if constexpr (Storage::growing) {
                   auto release = scope_guard([&]() noexcept { input.clear(); });
                   storage.finish(fixedOp(), *merged, [this](CountView counts) { facetResult(counts); });
                 } else storage.finish(fixedOp(), *merged, [this](CountView counts) { facetResult(counts); });
               }),
        input(), storage(op) {
      if constexpr (Distinct || Storage::growing) {
        driver.setCreator([this]() { return storage.create(fixedOp(), mode); });
        if constexpr (Distinct && !Storage::growing) {
          mode = DistinctFacetCounts::select({true, 0, (uint64_t)fixedOp().bucketCount()}, fixedOp().groupDimension(), FacetReq::isContiguous);
        }
      }
      if (!fixedOp().subOps.empty() || fixedOp().requiresWholeReaderDomain()) {
        input.resize(op.view->segments().size());
      }
    }

    size_t facetBucketObservedBytes() const override {
      if constexpr (!Storage::growing) return this->op.facetBucketResidentBytes();
      else {
        size_t bytes = sizeof(*this) + storage.observed.load(std::memory_order_relaxed)
            + input.capacity() * sizeof(DomainHandle);
        bytes = saturatingAdd(bytes, storage.retainedInputs.load(std::memory_order_relaxed));
        return bytes;
      }
    }

    luxir::api::Val* getTargetForSub(
        SearchResponse* resp, SearchOp& sub) override {
      auto* ourVal = parent->getTargetForSub(resp, op);
      assert(ourVal != nullptr);
      luxir::api::Val* target = nullptr;
      routeTarget<luxir::api::ArrVal>(*ourVal, resp->mr,
          [&](luxir::api::Val& val) { target = &val; });
      auto& result = oneofMut<luxir::api::FacetResult>(*target);
      return build::opsSlot(result.ops,
          fixedOp().subOps.size() + fixedOp().inlineSubOps.size(), sub.name, resp->mr);
    }

    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domainHandle) final {
      assert(domainHandle.isDeliverable());
      if (segnum == -1) {
        driver.completeEmpty();
        return;
      }
      if (segnum >= 0) domainHandle.assertScope(op.view->segments()[(size_t)segnum]);
      if (!input.empty()) {
        if constexpr (Storage::growing) {
          if (domainHandle.ownsStorage()) domainHandle = DomainVariantPlan::account(
              std::move(domainHandle), op.req.memoryTracker, "retained range bucket inputs");
          auto* domain = domainHandle.get(op.view->segments()[(size_t)segnum]);
          if (domain && domainHandle.isCharged()) storage.retainedInputs.fetch_add(
              domain->ramBytesUsed(), std::memory_order_relaxed);
        }
        input[(size_t)segnum] = std::move(domainHandle);
      }
      if (!fixedOp().requiresWholeReaderDomain()) {
        collectInputSegment(segnum, input.empty() ? domainHandle : input[(size_t)segnum]);
        return;
      }
      int32_t seen = gatheredDomainsSeen.fetch_add(
          1, std::memory_order_acq_rel) + 1;
      assert(seen <= (int32_t)input.size());
      if (seen == (int32_t)input.size()) prepareAndDispatch(tg);
    }

    bool takesColumnRange(int32_t segnum, const SearchOp::ColumnRange& range) final {
      return op.inputDomain == nullptr && input.empty() && range.field == fixedOp().fieldName
          && collectsColumnRange(segnum);
    }

    void calcColumnRange(int32_t segnum, const SearchOp::ColumnRange& range) final {
      driver.contribute([&](Data& data) {
        storage.initialize(fixedOp(), data);
        collectColumnRange(data, segnum, range.values);
        if constexpr (Storage::growing) storage.observe(data);
      });
    }

    void calcAll(FanoutScope* tg,
                 std::span<const DomainHandle> domains) final {
      if (!fixedOp().requiresWholeReaderDomain()) {
        Calculator::calcAll(tg, domains);
        return;
      }
      assert(domains.size() == input.size());
      if (domains.empty()) {
        driver.completeEmpty();
        return;
      }
      std::copy(domains.begin(), domains.end(), input.begin());
      for (size_t i = 0; i < input.size(); i++) {
        assert(input[i].isDeliverable());
        input[i].assertScope(op.view->segments()[i]);
      }
      this->readAhead(domains);
      prepareAndDispatch(tg);
    }
  };
};

class IntFacetRangeReq : public FixedBucketFacetReq {
  std::span<const int64_t> fences;
  int64_t affineGap;
  bool affine;
  std::optional<RangeFacetGrid> grid;
  std::optional<int64_t> wideningStart, wideningEnd;
  std::span<const RangeFacetRun> runs;

  template <bool Distinct> struct GrowingStorage;
  // The op's fixed fences, or a bounds:data facet's finished layout, with their
  // lookup. zone() narrows the lookup to the buckets [lo, lo + span] that a
  // column zone's [min, max] reaches, once per zone (forEachIntColZone), so
  // zoneBucketOf() searches only the fences inside the zone: a branchless
  // compare-count over a few, or the full rule over many (unclustered data).
  struct BucketLayout {
    static constexpr size_t SCAN_FENCES = 8;
    std::span<const int64_t> fences;
    int64_t gap;
    std::span<const RangeFacetRun> runs;
    // The outer fences, held by value: a value walk's counter stores could
    // alias them through fences.
    int64_t start;
    int64_t end;
    RangeFacetRunCursor cursor{};
    size_t lo = 0;
    size_t span = 0;

    BucketLayout(std::span<const int64_t> fences, int64_t gap,
                 std::span<const RangeFacetRun> runs)
      : fences(fences), gap(gap), runs(runs),
        start(fences.empty() ? 0 : fences.front()),
        end(fences.empty() ? 0 : fences.back()) {}

    bool inRange(int64_t value) const { return value >= start && value < end; }

    // Bucket of an in-range value.
    LUXIR_INLINE size_t bucketOf(int64_t value) {
      if (gap) return (size_t)(((uint64_t)value - (uint64_t)start) / (uint64_t)gap);
      return cursor.bucketOf(value, runs, fences);
    }

    IntZoneVerdict zone(int64_t min, int64_t max) {
      if (max < start || min >= end) return IntZoneVerdict::SKIP;
      lo = min < start ? 0 : bucketOf(min);
      size_t hi = max >= end ? fences.size() - 2 : bucketOf(max);
      span = hi - lo;
      return span == 0 && min >= start && max < end
          ? IntZoneVerdict::WHOLE : IntZoneVerdict::VALUES;
    }

    // Bucket of an in-range value of the last zone().
    LUXIR_INLINE size_t zoneBucketOf(int64_t value) {
      const int64_t* inner = fences.data() + lo + 1;
      if (span <= SCAN_FENCES) {
        size_t bucket = lo;
        for (size_t i = 0; i < span; i++) bucket += (size_t)(value >= inner[i]);
        return bucket;
      }
      if (gap || !runs.empty()) return bucketOf(value);
      return lo + (size_t)(std::upper_bound(inner, inner + span, value) - inner);
    }
  };

  BucketLayout fixedLayout() const { return {fences, affine ? affineGap : 0, runs}; }

  std::vector<DomainHandle> bucketDomains(size_t segnum,
      std::span<const SelectedFacetBucket<size_t>> buckets, DocSet* eligibility,
      BucketLayout layout) {
    std::vector<int32_t> builderOfBucket(layout.fences.size() - 1, -1);
    for (size_t i = 0; i < buckets.size(); i++) builderOfBucket[buckets[i].key] = (int32_t)i;
    if (auto domains = zoneBucketDomains(segnum, buckets, builderOfBucket, eligibility, layout)) {
      return std::move(*domains);
    }
    return buildFacetBucketDomains(reader.segments()[segnum], buckets.size(),
        [&](auto&& accept) {
          int64_t missing = 0;
          facetSegIntCol(eligibility, (int32_t)segnum, missing, accept);
        }, [&](int64_t value) {
          return layout.inRange(value) ? builderOfBucket[layout.bucketOf(value)] : -1;
        });
  }

  void feedRangeDomains(size_t segnum, std::span<const SelectedFacetBucket<size_t>> block,
      DomainHandle eligibility, FacetBucketFeed feed, BucketLayout layout, bool identity) {
    if (identity) if (auto* info = numberFieldInfo((int32_t)segnum)) {
      if (numericIdentityPoints(*info)
          && numericIdentitiesLead(segnum, *info, eligibility.get(), block.size(),
              [&](size_t i) -> PointsReader::ValueRange {
                size_t bucket = block[i].key;
                return {layout.fences[bucket], layout.fences[bucket + 1] - 1};
              })) {
        for (size_t i = 0; i < block.size(); i++) {
          size_t bucket = block[i].key;
          feed(i, numericPredicateIdentity(segnum, layout.fences[bucket],
              layout.fences[bucket + 1] - 1, eligibility.get()));
        }
        return;
      }
    }
    size_t budget = identity && forcedFacetBucketDomainByteBudget
        ? forcedFacetBucketDomainByteBudget : bucketDomainByteBudget();
    feedFacetBucketDomainChunks(reader.segments()[segnum].maxDoc(), block, budget, feed,
        [&](auto chunk) { return bucketDomains(segnum, chunk, eligibility.get(), layout); });
  }

  struct DataCounts;
  template <bool Distinct, bool Floating = false> class DataCalc;
  Calculator* createDataCalculator(Calculator* parent, int64_t slot, int64_t numSlots,
                                    const StructuralConstraint* structural);

  // Walks a segment's column zone by zone (forEachIntColZone). False, having
  // visited nothing, for a column shape the zone walk does not cover.
  template <class V>
  bool facetSegIntZones(DocSet* domain, int32_t segnum, int64_t& missing_num,
                        V& visitor) {
    if (disableZoneRangeFacetForTests) return false;
    auto* info = numberFieldInfo(segnum);
    if (info && !valuesAreDocuments(*info)) return false;
    bool walked = true;
    withIntColumn(domain, segnum, missing_num,
        [&](IntColReader& column, int32_t maxDoc) {
          walked = forEachIntColZone(domain, column, maxDoc, missing_num, visitor);
        });
    return walked;
  }

  // bucketDomains over a dense single-valued column, zone by zone: a zone
  // inside one bucket adds its domain docs as a doc range, and a zone outside
  // the chunk's fences adds nothing. nullopt when the column has another shape.
  std::optional<std::vector<DomainHandle>> zoneBucketDomains(size_t segnum,
      std::span<const SelectedFacetBucket<size_t>> buckets,
      std::span<const int32_t> builderOfBucket, DocSet* eligibility,
      BucketLayout layout) {
    struct Builders {
      static constexpr bool needsDocs() { return true; }
      BucketLayout layout;
      std::span<const int32_t> builderOfBucket;
      int64_t chunkStart;
      int64_t chunkEnd;
      std::vector<DocSetBuilder> builders;
      IntZoneVerdict zone(int64_t min, int64_t max) {
        if (max < chunkStart || min >= chunkEnd) return IntZoneVerdict::SKIP;
        IntZoneVerdict verdict = layout.zone(min, max);
        // A zone whose buckets all lie outside the chunk adds nothing.
        if (verdict != IntZoneVerdict::SKIP
            && layout.span <= BucketLayout::SCAN_FENCES) {
          bool any = false;
          for (size_t i = 0; i <= layout.span; i++) {
            any |= builderOfBucket[layout.lo + i] >= 0;
          }
          if (!any) return IntZoneVerdict::SKIP;
        }
        return verdict;
      }
      void run(const IntZoneRun& run) {
        int32_t builder = builderOfBucket[layout.lo];
        if (builder < 0) return;
        auto& target = builders[(size_t)builder];
        int32_t begin = (int32_t)run.begin;
        int32_t end = (int32_t)run.end;
        switch (run.kind) {
          case IntZoneRun::Kind::ALL:
            target.addRange(begin, end);
            break;
          case IntZoneRun::Kind::BITS:
            target.addWindowWords(run.words, begin, end, (int32_t)run.count);
            break;
          case IntZoneRun::Kind::ARRAY:
            target.addSorted(run.docs);
            break;
        }
        skipCount(SkipStats::rangeFacetZoneDomainRuns);
      }
      LUXIR_INLINE void value(int64_t doc, int64_t val) {
        if (!layout.inRange(val)) return;
        int32_t builder = builderOfBucket[layout.zoneBucketOf(val)];
        if (builder >= 0) builders[(size_t)builder].add((int32_t)doc);
      }
    };
    size_t first = buckets.front().key, last = buckets.front().key;
    for (const auto& bucket : buckets) {
      first = std::min(first, bucket.key);
      last = std::max(last, bucket.key);
    }
    Builders visitor{layout, builderOfBucket, layout.fences[first],
                     layout.fences[last + 1], {}};
    int32_t maxDoc = reader.segments()[segnum].maxDoc();
    visitor.builders.reserve(buckets.size());
    for (size_t i = 0; i < buckets.size(); i++) visitor.builders.emplace_back(maxDoc);
    int64_t missing = 0;
    if (!facetSegIntZones(eligibility, (int32_t)segnum, missing, visitor)) {
      return std::nullopt;
    }
    std::vector<DomainHandle> domains;
    domains.reserve(buckets.size());
    for (auto& builder : visitor.builders) domains.push_back(DomainHandle(builder.build()).scoped(reader.segments()[segnum]));
    return domains;
  }

public:
  static inline bool disablePointsRangeFacetForTests = false;
  static inline bool disableZoneRangeFacetForTests = false;

  std::span<const int64_t> bucketFences() const { return fences; }

  IntFacetRangeReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view,
    std::string_view fieldName, std::string_view facetName,
    std::span<const int64_t> fences, bool affine, int64_t affineGap,
    int64_t minCount, bool missing,
    std::span<const size_t> selectedBuckets, std::span<const RangeFacetRun> runs)
  : FixedBucketFacetReq(
        req, view, fieldName, facetName, minCount, missing,
        fences.size() - 1, selectedBuckets),
    fences(fences), affineGap(affineGap),
    affine(affine), runs(runs) {}

  IntFacetRangeReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view,
      std::string_view fieldName, std::string_view facetName,
      RangeFacetGrid grid, std::optional<int64_t> start, std::optional<int64_t> end,
      int64_t minCount, bool missing)
    : FixedBucketFacetReq(req, view, fieldName, facetName, minCount, missing, 0, {}),
      affineGap(0), affine(false), grid(std::move(grid)),
      wideningStart(start), wideningEnd(end) {}

  size_t facetBucketResidentBytes() const override;
  bool facetBucketGrows() const override { return grid.has_value(); }

  size_t bindingStateChunkBytes() const override {
    return forcedRangeFacetBindingStateChunkBytes != 0
        ? forcedRangeFacetBindingStateChunkBytes
        : FixedBucketFacetReq::bindingStateChunkBytes();
  }

  size_t bucketDomainByteBudget() const {
    return forcedRangeFacetBucketDomainByteBudget != 0
        ? forcedRangeFacetBucketDomainByteBudget
        : FACET_BUCKET_DOMAIN_BYTES;
  }

  FacetBucketProducer bucketProducer() const override {
    return FacetBucketProducer::JOINT;
  }

  void checkEmittedBucketCount(size_t count) const override {
    if ((!subOps.empty() || !inlineSubOps.empty()) && count > 1024) throw RequestError(
        "facet '" + std::string(name) + "': range facets with sub-ops are limited to 1024 buckets");
  }

  // Fused column metrics: bare-column metrics join the count pass, read once
  // per batch of documents for all of them (InlineColumnBatch), with a zone
  // inside one bucket fed as one run, instead of a domain per emitted bucket
  // that each metric walks again. Entries are indexed by bucket over fixed
  // fences, and keyed by lower fence over bounds:data, whose directory grows.
  void init() override {
    FixedBucketFacetReq::init();
    if (countDistinct != nullptr || forcedFacetSubOpInline != FacetSubOpInlineMode::AUTO) return;
    std::vector<std::string_view> moved;
    for (auto& subOp : subOps) {
      // A reducer over a multi-valued field (min(min(f)), sum(sum(f)), the
      // value count of f) joins too: it takes the same batches in the
      // segments where f holds one value per document, and folds per document
      // where a document holds several.
      if (!subOp.second->canInlineInBucket() || !(subOp.second->inlinesAsColumnBatch()
          || subOp.second->inlinesAsSegmentColumnBatch())) continue;
      inlineSubOps.push_back(subOp);
      moved.push_back(subOp.first);
    }
    for (auto name : moved) subOps.erase(name);
  }

  // The column record of a segment whose buckets count from its points: no
  // deletes, one value per document, and no sub-op that reads documents.
  const DecodedFieldRecord* pointsFacetInfo(int32_t segnum) const {
    if (disablePointsRangeFacetForTests || !subOps.empty() || !inlineSubOps.empty()
        || reader.segments()[(size_t)segnum].hasDeletes()) return nullptr;
    const auto* info = numberFieldInfo(segnum);
    return info && numericIdentityPoints(*info) && valuesAreDocuments(*info) ? info : nullptr;
  }

  // Visits the ascending edges `visit` produces as countPoints meets them
  // within a range of values: its two ends, and the edges between them.
  static void visitClipped(const std::optional<PointsReader::ValueRange>& clip, NumericReadAhead::Edge edge,
                           auto&& visit) {
    if (!clip) return visit([&](int64_t value) { return edge(value); });
    if (!edge(clip->lo)) return;
    bool more = true;
    visit([&](int64_t value) {
      if (value <= clip->lo) return true;
      return value <= clip->hi && (more = edge(value));
    });
    if (more && clip->hi != std::numeric_limits<int64_t>::max()) edge(clip->hi + 1);
  }

  // Counts a segment's buckets from its points fences, over the documents
  // with a value in `range` (null: every document). A document in a range has
  // a value, so only the unclipped count has missing ones.
  void countPoints(MergeableFixedBuckets& data, int32_t segnum, const DecodedFieldRecord& info,
                   const PointsReader::ValueRange* range) {
    auto& segment = reader.segments()[(size_t)segnum];
    auto pool = MemPool::threadLocalPoolGuard();
    luxir::ColumnRange window;
    // Under a pin limit nothing is read ahead: one read of all leaves is better than one per edge.
    PointsReader points(segment.postingsReader(), info, req.hasReadPinLimit() ? nullptr
                        : PointsReader::windowIfCached(segment.postingsReader(), info, window));
    if (points.pointCount() != (uint64_t)info.numValues) {
      throw std::runtime_error("IntFacetRangeReq: points/column value count mismatch");
    }
    if (!range) data.missing_num += segment.maxDoc() - info.docsWithField;
    auto residuals = pool.pool().make_span<uint32_t>(points.maxPointsPerLeaf());
    auto raw = pool.pool().make_span<int64_t>(points.maxPointsPerLeaf());
    PointsReader::OrdinalCursor ordinals(points, range, residuals, raw);
    uint64_t ordinal = ordinals.next(fences.front());
    for (size_t bucket = 0; bucket < bucketCount(); bucket++) {
      uint64_t next = ordinals.next(fences[bucket + 1]);
      data.counts[bucket] += (int64_t)(next - ordinal);
      ordinal = next;
    }
    skipCount(SkipStats::rangeFacetPointsArms);
  }

  // Adds what counting a segment reads: the points its buckets' edges cut
  // where countPoints counts it, else its column. `edges` names the edges for
  // a range of the column's values.
  using RangeEdges = std::function_ref<NumericReadAhead::Edges(const DecodedFieldRecord&, const PointsReader::ValueRange*)>;
  void addCountReads(NumericReadAhead& ahead, int32_t segnum, const DecodedFieldRecord* points,
                     const Calculator::SegmentInput& input, bool takesRange, RangeEdges edges) {
    if (points && ((input.everyDoc && inputDomain == nullptr) || takesRange)) {
      ahead.pointsBetween((size_t)segnum, *points, edges(*points, takesRange ? &input.range->values : nullptr));
      return;
    }
    ahead.column((size_t)segnum, numberFieldInfo(segnum));
  }

  std::vector<size_t> emittedBuckets(
      CountView merged,
      std::span<const uint8_t> pinned) const override {
    std::vector<size_t> emitted;
    emitted.reserve(bucketCount());
    for (size_t i = 0; i < bucketCount(); i++) {
      int64_t count = merged.counts.empty() ? 0 : merged.counts[i];
      if (pinned[i] != 0 || count >= minCount) emitted.push_back(i);
    }
    return emitted;
  }

  void emitBucketResult(
      luxir::api::FacetResult& result,
      CountView merged,
      std::span<const size_t> emitted,
      std::pmr::memory_resource& mr) const override {
    emitRangeResult(result, merged, emitted, mr, fences);
  }

  void emitRangeResult(
      luxir::api::FacetResult& result, CountView merged,
      std::span<const size_t> emitted, std::pmr::memory_resource& mr,
      std::span<const int64_t> layout) const {
    size_t n = emitted.size();
    withValueOutput(mr, [&](auto decode) {
      using Outer = typename FacetOutputTypes<decltype(decode(int64_t{}))>::ArrayColumn;
      auto& bucketIds = result.bucket_ids.emplace().kind.emplace<Outer>();
      auto* pairs = build::allocArray(bucketIds.v, n, mr);
      int64_t* counts = build::allocArray(result.counts, n, mr);
      for (size_t i = 0; i < n; i++) {
        size_t bucket = emitted[i];
        auto& pair = [&]() -> auto& {
          if constexpr (std::is_same_v<Outer, api::ColVal>) return pairs[i].kind.template emplace<api::ArrVal>();
          else return pairs[i];
        }();
        auto* bounds = build::allocArray(pair.v, 2, mr);
        if constexpr (std::is_same_v<Outer, api::ColVal>) {
          bounds[0].kind = decode(layout[bucket]);
          bounds[1].kind = decode(layout[bucket + 1]);
        } else {
          bounds[0] = decode(layout[bucket]);
          bounds[1] = decode(layout[bucket + 1]);
        }
        counts[i] = merged.counts.empty() ? 0 : merged.counts[bucket];
      }
    });
    if (missing) result.missing = merged.missing_num;
  }

  template <bool Distinct = false>
  class Calc : public FixedBucketFacetReq::Calc<Distinct> {
    using Base = FixedBucketFacetReq::Calc<Distinct>;
    IntFacetRangeReq& rangeOp() {
      return (IntFacetRangeReq&)this->getOp();
    }

    void addReadAhead(NumericReadAhead& ahead, int32_t segnum, const SearchOp::Calculator::SegmentInput& input) override {
      auto& range = rangeOp();
      const auto* points = !Distinct && hasBuckets() ? range.pointsFacetInfo(segnum) : nullptr;
      range.addCountReads(ahead, segnum, points, input, input.range && this->takesColumnRange(segnum, *input.range),
          [&](const DecodedFieldRecord&, const PointsReader::ValueRange* clip) -> NumericReadAhead::Edges {
            return [fences = range.fences, clip = clip ? std::optional(*clip) : std::nullopt](NumericReadAhead::Edge edge) {
              visitClipped(clip, edge, [&](auto next) {
                for (int64_t fence : fences) if (!next(fence)) return;
              });
            };
          });
    }

    bool hasBuckets() { return rangeOp().fences.front() < rangeOp().fences.back(); }

    bool collectsColumnRange(int32_t segnum) override {
      return !Distinct && hasBuckets() && rangeOp().pointsFacetInfo(segnum) != nullptr;
    }

    void collectColumnRange(typename Base::Data& data, int32_t segnum,
                            const PointsReader::ValueRange& range) override {
      if constexpr (!Distinct) rangeOp().countPoints(data, segnum, *rangeOp().pointsFacetInfo(segnum), &range);
    }

    void collectSegment(
        typename Base::Data& data, int32_t segnum, const DomainHandle& base) override {
      auto* domain = base.get();
      if constexpr (Distinct) {
        auto& range = rangeOp();
        int64_t missing = 0;
        BucketLayout layout = range.fixedLayout();
        range.collectGroups(data, segnum, domain, [&](auto group, auto add, auto) {
          range.facetSegIntCol(domain, segnum, missing,
              [&](int32_t doc, int64_t value) LUXIR_INLINE {
                if (layout.inRange(value)) add((int64_t)layout.bucketOf(value), group(doc));
              });
        });
        if (range.missing && missing != 0) range.collectGroups(data, segnum, domain,
            [&](auto group, auto, auto missingBucket) {
              range.forEachMissing(domain, segnum, range.numberFieldInfo(segnum),
                  [&](int32_t doc) { missingBucket(group(doc)); });
            });
      } else {
      if (!rangeOp().inlineSubOps.empty()) {
        collectInline(data, segnum, domain);
        return;
      }
      if (domain == nullptr && hasBuckets()) {
        if (const auto* info = rangeOp().pointsFacetInfo(segnum)) {
          rangeOp().countPoints(data, segnum, *info, nullptr);
          return;
        }
      }
      struct Counter {
        static constexpr bool needsDocs() { return false; }
        BucketLayout layout;
        std::span<int64_t> counts;
        IntZoneVerdict zone(int64_t min, int64_t max) { return layout.zone(min, max); }
        void run(const IntZoneRun& run) {
          counts[layout.lo] += run.count;
          skipCount(SkipStats::rangeFacetZoneRuns);
        }
        LUXIR_INLINE void value(int64_t rank, int64_t val) {
          unused(rank);
          if (layout.inRange(val)) counts[layout.zoneBucketOf(val)]++;
        }
        // A DICT block's values, counted per dictionary value.
        void valueCount(int64_t val, int64_t count) {
          if (layout.inRange(val)) counts[layout.zoneBucketOf(val)] += count;
        }
      } counter{rangeOp().fixedLayout(), data.counts};
      if (rangeOp().facetSegIntZones(domain, segnum, data.missing_num, counter)) {
        return;
      }
      // Capture the layout by value so the counter store cannot alias it.
      rangeOp().facetSegIntBuckets(domain, segnum, data.missing_num,
          [layout = rangeOp().fixedLayout()](int64_t value) mutable LUXIR_INLINE -> std::optional<int64_t> {
            if (!layout.inRange(value)) return std::nullopt;
            return (int64_t)layout.bucketOf(value);
          }, [counts = std::span(data.counts)](int32_t, int64_t bucket) LUXIR_INLINE {
            counts[(size_t)bucket]++;
          });
      }
    }

    // Counts and inline metrics in one walk of the segment's values. Over a
    // dense single-valued column, a zone inside one bucket counts without a
    // decode and feeds its docs to the metrics as one run.
    LUXIR_NOINLINE void collectInline(typename Base::Data& data, int32_t segnum, DocSet* domain) {
      auto& range = rangeOp();
      std::span<int64_t> counts(data.counts);
      this->withInlineSegment(data.inlineData, segnum, domain,
          [&](InlineData&, InlineFeed& feed) {
            if (feed.keyed) {
              struct Visitor {
                static constexpr bool needsDocs() { return true; }
                BucketLayout layout;
                std::span<int64_t> counts;
                InlineFeed& feed;
                IntZoneVerdict zone(int64_t min, int64_t max) { return layout.zone(min, max); }
                void run(const IntZoneRun& run) {
                  counts[layout.lo] += run.count;
                  feed.run((int64_t)layout.lo, run);
                  skipCount(SkipStats::rangeFacetZoneRuns);
                }
                LUXIR_INLINE void value(int64_t doc, int64_t val) {
                  if (!layout.inRange(val)) return;
                  size_t bucket = layout.zoneBucketOf(val);
                  counts[bucket]++;
                  feed.add((int64_t)bucket, (int32_t)doc);
                }
              } visitor{range.fixedLayout(), counts, feed};
              if (range.facetSegIntZones(domain, segnum, data.missing_num, visitor)) return;
            }
            range.facetSegIntBuckets(domain, segnum, data.missing_num,
                [layout = range.fixedLayout()](int64_t value) mutable LUXIR_INLINE
                    -> std::optional<int64_t> {
                  if (!layout.inRange(value)) return std::nullopt;
                  return (int64_t)layout.bucketOf(value);
                }, [&](int32_t doc, int64_t bucket) LUXIR_INLINE {
                  counts[(size_t)bucket]++;
                  feed.add(bucket, doc);
                });
          });
    }

    void feedBucketDomains(size_t segnum,
        std::span<const SelectedFacetBucket<size_t>> block, FacetBucketFeed feed) override {
      auto& range = rangeOp();
      range.feedRangeDomains(segnum, block, this->input[segnum], feed,
          range.fixedLayout(), false);
    }
    void feedIdentityDomains(size_t segnum,
        std::span<const SelectedFacetBucket<size_t>> block, DomainHandle eligibility,
        FacetBucketFeed feed) override {
      auto& range = rangeOp();
      range.feedRangeDomains(segnum, block, std::move(eligibility), feed,
          range.fixedLayout(), true);
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : Base(op, parent, slot, numSlots, structural) {}
  };

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    if (grid) return createDataCalculator(parent, slot, numSlots, structural);
    if (countDistinct != nullptr) return new Calc<true>(*this, parent, slot, numSlots, structural);
    return new Calc<false>(*this, parent, slot, numSlots, structural);
  }
};

class QueryFacetReq : public FixedBucketFacetReq {
  const ReqQueryFacet& queryFacet;
  std::span<Query*> bucketQueries;
  Query::PlanningContext& planning;
  // Bucket children can reuse predicate membership in their planning view.
  bool bucketChildInPlanningView;
  std::span<Query::Weight*> bucketWeights;
  // Empty unless the facet is a bucket child in the planning view.
  std::span<FilterCache::Use*> bucketUses;
  bool preparedBuckets = false;

public:
  QueryFacetReq(
      SearchRequest& req, const std::shared_ptr<IndexReader>& view, const ReqQueryFacet& queryFacet,
      std::string_view facetName, std::span<Query*> bucketQueries,
      Query::PlanningContext& planning, bool bucketChild)
    : FixedBucketFacetReq(
          req, view, {}, facetName, 0, false, queryFacet.buckets.size(), {}),
      queryFacet(queryFacet), bucketQueries(bucketQueries), planning(planning),
      bucketChildInPlanningView(bucketChild && &planning.topReader == view.get()) {
    assert(bucketQueries.size() == queryFacet.buckets.size());
  }

  void declareReads(ReadDeclarer& reads) const override;
  // Build the bucket context, weights, filter uses and preparation state.
  void materialize() override;

  void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
    if (segmentStateRetained(segment)) return;
    for (auto* weight : bucketWeights) weight->releaseSegmentState(segment);
    SearchOp::releaseSegmentState(segment);
  }

  bool facetBucketSharesSegmentState() const override {
    return std::ranges::any_of(bucketWeights, [](const auto* weight) {
             return weight->hasReleasableSegmentState();
           })
        || SearchOp::facetBucketSharesSegmentState();
  }

  FacetBucketProducer bucketProducer() const override {
    return FacetBucketProducer::INDEPENDENT;
  }

  // Each bucket materializes from its own weight and filter-cache use.
  // Weights with releasable segment state may share it (one multiterm memo
  // per query and segment), prepared sources span segments, and a use keeps
  // per-segment state: buckets sharing one need distinct segments.
  FacetBucketConcurrency bucketProducerConcurrency() const override {
    bool shared = preparedBuckets || std::ranges::any_of(bucketWeights, [](const auto* weight) {
      return weight->hasReleasableSegmentState();
    });
    std::vector<const FilterCache::Use*> uses;
    for (const auto* use : bucketUses) if (use != nullptr) uses.push_back(use);
    std::ranges::sort(uses);
    shared = shared || std::ranges::adjacent_find(uses) != uses.end();
    return shared ? FacetBucketConcurrency::SEGMENTS : FacetBucketConcurrency::ANY;
  }

  bool needsCompleteBucketInput() const override {
    return preparedBuckets || FacetReq::needsCompleteBucketInput();
  }

  bool requiresWholeReaderDomain() const override {
    return preparedBuckets;
  }

  void emitBucketResult(
      luxir::api::FacetResult& result,
      CountView merged,
      std::span<const size_t> emitted,
      std::pmr::memory_resource& mr) const override {
    auto& ids = result.bucket_ids.emplace().kind.emplace<luxir::api::ColStr>();
    std::string_view* names = build::allocArray(ids.v, emitted.size(), mr);
    int64_t* counts = build::allocArray(result.counts, emitted.size(), mr);
    for (size_t i = 0; i < emitted.size(); i++) {
      size_t bucket = emitted[i];
      names[i] = build::arenaStr(mr, queryFacet.buckets[bucket].name);
      counts[i] = merged.counts.empty() ? 0 : merged.counts[bucket];
    }
  }

  template <bool Distinct = false>
  class Calc : public FixedBucketFacetReq::Calc<Distinct> {
    using Base = FixedBucketFacetReq::Calc<Distinct>;
    std::vector<QueryPrep::PreparedSource> preparedSources;
    std::unique_ptr<DomainVariantPlan::Reservation> preparedCharge;

    QueryFacetReq& queryOp() {
      return (QueryFacetReq&)this->getOp();
    }

    Query::SegmentSource& bucketSource(size_t bucket) {
      return preparedSources.empty()
          ? static_cast<Query::SegmentSource&>(
                *queryOp().bucketWeights[bucket])
          : preparedSources[bucket].segmentSource();
    }

    void releaseBucketState(IndexReader::Segment& segment, size_t bucket) noexcept {
      if (queryOp().segmentStateRetained(segment)) return;
      if (!preparedSources.empty()) preparedSources[bucket].releaseSegmentState(segment);
      queryOp().bucketWeights[bucket]->releaseSegmentState(segment);
    }

    const QueryPrep::PreparedSource* preparedBucket(size_t bucket) const {
      return preparedSources.empty() ? nullptr : &preparedSources[bucket];
    }

    DomainVariantPlan::SegmentSources segmentSources(IndexReader::Segment& segment) {
      auto& op = queryOp();
      return {*op.view, op.planning, segment, op.req.memoryTracker};
    }

    DomainHandle materializeBucket(IndexReader::Segment& segment, size_t bucket,
                                   const DomainHandle& domain) {
      auto& op = queryOp();
      if (!op.bucketUses.empty()) {
        return segmentSources(segment).resolve(
            *op.bucketWeights[bucket], op.bucketUses[bucket], domain, preparedBucket(bucket));
      }
      return DomainHandle(QueryPrep::materialize(bucketSource(bucket), segment, domain.get())).scoped(segment);
    }

    void prepareGatheredDomains(FanoutScope* tg) override {
      std::vector<DocSet*> domains;
      domains.reserve(this->input.size());
      for (const DomainHandle& domain : this->input) {
        domains.push_back(domain.get());
      }
      Query::Weight::PrepareContext context{
        *queryOp().view,
        std::span<DocSet* const>(domains.data(), domains.size()),
        tg, &queryOp().record};
      preparedSources = QueryPrep::prepareSources(
          queryOp().bucketWeights, context);
      assert(preparedSources.size() == queryOp().bucketCount());
      if (this->structural) {
        size_t bytes = preparedSources.capacity() * sizeof(QueryPrep::PreparedSource);
        for (const auto& source : preparedSources) {
          if (source.prepared) bytes += source.prepared->retainedBytes();
        }
        preparedCharge = std::make_unique<DomainVariantPlan::Reservation>(
            this->op.req.memoryTracker, bytes, "query bucket windows");
      }
    }

    Query::Weight* bucketSelection(size_t bucket) override {
      auto* weight = queryOp().bucketWeights[bucket];
      // A prepared predicate is still a predicate, but its execution needs the
      // complete scope. Prepare it at the same bounded stage as a selection;
      // never retain a canonical whole-reader identity table on this Calc.
      return !queryOp().bucketQueries[bucket]->recoverableAsPredicate() || weight->needsPrepare()
          ? weight : nullptr;
    }

    DomainHandle identityDomain(size_t segnum, size_t bucket, const DomainHandle& eligibility) {
      // A mixed block can memoize predicate rows beside staged rows. The
      // latter are applied by StructuralConstraint::finish, never replayed
      // from this placeholder or from the bucket's original selected window.
      if (bucketSelection(bucket)) return DomainHandle(std::make_unique<ArrDocSet>(
          std::vector<int32_t>{})).scoped(queryOp().reader.segments()[segnum]);
      auto& segment = queryOp().reader.segments()[segnum];
      auto release = scope_guard([&]() noexcept { releaseBucketState(segment, bucket); });
      auto& op = queryOp();
      if (!op.bucketUses.empty()) {
        // The identity is recovered against this eligibility, independently
        // of the incoming domain used by the bucket's count pass.
        return segmentSources(segment).resolve(*op.bucketWeights[bucket], op.bucketUses[bucket], eligibility);
      }
      return DomainHandle(QueryPrep::materialize(*op.bucketWeights[bucket], nullptr,
                                                segment, eligibility.get())).scoped(segment);
    }

    void collectSegment(
        typename Base::Data& data, int32_t segnum, const DomainHandle& base) override {
      auto& op = queryOp();
      auto& segment = op.reader.segments()[(size_t)segnum];
      for (size_t bucket = 0; bucket < op.bucketCount(); bucket++) {
        auto release = scope_guard([&]() noexcept { releaseBucketState(segment, bucket); });
        if constexpr (Distinct) {
          DomainHandle matches = materializeBucket(segment, bucket, base);
          op.collectGroups(data, segnum, matches.get(), [&](auto group, auto add, auto) {
            forEachDomainDoc(matches.get(), segment.maxDoc(), [&](int32_t doc) { add((int64_t)bucket, group(doc)); });
          });
        } else {
          if (!op.bucketUses.empty()) {
            data.counts[bucket] += segmentSources(segment).count(
                *op.bucketWeights[bucket], op.bucketUses[bucket], base, preparedBucket(bucket));
            continue;
          }

          auto guard = MemPool::threadLocalPoolGuard();
          auto* domain = base.get();
          auto* weight = op.bucketWeights[bucket];
          Query::ScorerSupplier* supplier = nullptr;
          bool supplierBuilt = false;
          auto obtainSupplier = [&]() {
            if (!supplierBuilt) {
              supplier = bucketSource(bucket).scorerSupplier(guard.pool(), segment);
              supplierBuilt = true;
            }
            return supplier;
          };
          if (domain == nullptr && !weight->needsPrepare()) {
            auto count = QueryPrep::resolveCount(weight->countShortcut(segment, domain),
                [&](Query::Weight& resolver) {
                  return &resolver == weight ? obtainSupplier() : resolver.scorerSupplier(guard.pool(), segment);
                }, Query::COUNT_EXECUTION_LIMIT);
            if (!count) count = QueryPrep::supplierCount(obtainSupplier());
            if (count) {
              data.counts[bucket] += *count;
              continue;
            }
          }
          if (auto* scorerSupplier = obtainSupplier()) {
            data.counts[bucket] += QueryPrep::materialize(scorerSupplier, guard.pool(), segment, domain)->card();
          }
        }
      }
    }

    // Bucket queries are independent: one domain is alive at a time, and the
    // bucket's query state is released before its children run.
    void feedBucketDomains(
        size_t segnum, std::span<const SelectedFacetBucket<size_t>> block,
        FacetBucketFeed feed) override {
      auto& segment = queryOp().reader.segments()[segnum];
      for (size_t i = 0; i < block.size(); i++) {
        DomainHandle domain;
        {
          auto release = scope_guard([&]() noexcept {
            releaseBucketState(segment, block[i].key);
          });
          domain = materializeBucket(segment, block[i].key, this->input[segnum]);
        }
        feed(i, std::move(domain));
      }
    }

    void feedIdentityDomains(size_t segnum,
        std::span<const SelectedFacetBucket<size_t>> block, DomainHandle eligibility,
        FacetBucketFeed feed) override {
      for (size_t i = 0; i < block.size(); i++) {
        if (queryOp().bucketWeights[block[i].key]->matchesAllDocs()) feed(i, eligibility);
        else feed(i, identityDomain(segnum, block[i].key, eligibility));
      }
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : Base(op, parent, slot, numSlots, structural) {}

    void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
      if (queryOp().segmentStateRetained(segment)) return;
      for (const auto& source : preparedSources) source.releaseSegmentState(segment);
      queryOp().releaseSegmentState(segment);
    }
  };

  Calculator* createCalculator(
      Calculator* parent, int64_t slot, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    if (countDistinct != nullptr) return new Calc<true>(*this, parent, slot, numSlots, structural);
    return new Calc<false>(*this, parent, slot, numSlots, structural);
  }
};

}
