// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <cmath>
#include <map>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>
#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include "FacetOp.h"
#include "luxir/search/Collapse.h"
#include "luxir/search/OrdMapStr.h"
#include "luxir/search/RangeFacetGrid.h"
#include "luxir/util/NumericUtils.h"

namespace luxir {

// A composite facet (CompositeFacet): each bucket is a tuple with
// one key per source, and the page is the first `limit` tuples after the
// request's after-tuple in the sources' order, each source in its own
// direction.
//
// The keys come from the sources' columns through a collapse key plan, as a
// collapsed list reads them (string keys as global ords, which follow term
// order). Histogram sources floor their values to the lower bound of their
// RangeFacetGrid cell, the bucket a RangeFacet with DATA bounds would use.
// With mincount 1 each segment's walk keeps only its own page, on the
// segment's thread as its domain arrives: a tuple that orders after a full
// page's last one cannot be on the page, and every tuple a document brings
// either lands on the page or costs that one comparison, so state is
// O(segments x limit) whatever the cardinality. The segments' pages then
// merge into the page (selectPage). A larger mincount keeps every tuple
// after the start until the counts are final, in one serial walk.
class CompositeFacetReq : public FacetReq {
public:
  struct Source {
    std::string_view field;
    FieldType::Type type = FieldType::NONE;
    ValueNature nature = ValueNature::NUMBER;
    bool descending = false;
    bool missingBucket = false;
    // Set for a histogram source: its key is the lower bound of the grid
    // cell holding the value, in the column encoding.
    std::optional<RangeFacetGrid> grid;
    // FLOAT or DOUBLE: a non-finite value has no cell.
    bool floating = false;
    // Calendar, IANA zone, and floating floors cost zone lookups or several
    // fence computations, so a walk remembers the last cell (CellCache).
    bool cached = false;
  };

  // The last cell a walk floored a histogram source's value into, [lo, hi).
  struct CellCache {
    int64_t lo = 1;
    int64_t hi = 0;
  };
  using CellCaches = boost::container::small_vector<CellCache, 4>;

  // One component of the after-tuple. A string absent from the index sits
  // just before `value`, the ord of the next indexed term (exact false).
  struct Bound {
    bool present = false;
    bool exact = true;
    int64_t value = 0;
    std::string term;  // string sources: resolved to `value` by bindAfter
  };

  using Tuple = boost::container::small_vector<CollapseKey::Component, 4>;

  CollapsePlan& plan;
  std::vector<Source> sources;
  std::optional<std::vector<Bound>> after;

  CompositeFacetReq(SearchRequest& req, const std::shared_ptr<IndexReader>& view,
                    std::string_view facetName, int64_t limit, int64_t minCount,
                    CollapsePlan& plan, std::vector<Source> sources,
                    std::optional<std::vector<Bound>> after)
      : FacetReq(req, view, "", facetName, limit, minCount, false),
        plan(plan), sources(std::move(sources)), after(std::move(after)) {}

  // String after-components become positions in the global ord order.
  void bindAfter() {
    if (!after) return;
    auto poolGuard = MemPool::threadLocalPoolGuard();
    for (size_t i = 0; i < sources.size(); i++) {
      auto& bound = (*after)[i];
      if (!bound.present || !plan.fields[i].ordinal()) continue;
      OrdMapStr lookup(poolGuard.pool(), plan.fields[i].ords.get(), reader, plan.fields[i].segments);
      bound.value = lookup.ceilOrd(bound.term);
      bound.exact = lookup.strToOrd(bound.term) == bound.value;
    }
  }

  bool canEmitAsBucketChild() const override { return true; }

  size_t facetBucketResidentBytes() const override {
    return saturatingAdd(sizeof(Calc), saturatingMultiply(reader.segments().size(),
        sizeof(DomainHandle) + sizeof(std::optional<std::pmr::vector<std::pair<Tuple, int64_t>>>)));
  }

  // <0, 0, >0 as a orders before, with, or after b. A null key orders first
  // ascending, so last descending.
  int compare(const Tuple& a, const Tuple& b) const {
    for (size_t i = 0; i < sources.size(); i++) {
      int c = 0;
      if (a[i].present != b[i].present) c = a[i].present ? 1 : -1;
      else if (a[i].present && a[i].value != b[i].value) c = a[i].value < b[i].value ? -1 : 1;
      if (c != 0) return sources[i].descending ? -c : c;
    }
    return 0;
  }

  bool afterStart(const Tuple& tuple) const {
    if (!after) return true;
    for (size_t i = 0; i < sources.size(); i++) {
      const auto& bound = (*after)[i];
      int c = 0;
      if (tuple[i].present != bound.present) c = tuple[i].present ? 1 : -1;
      else if (tuple[i].present) {
        if (tuple[i].value < bound.value) c = -1;
        else if (tuple[i].value > bound.value || !bound.exact) c = 1;
      }
      if (c != 0) return sources[i].descending ? c < 0 : c > 0;
    }
    return false;
  }

  // The histogram key of an encoded value, or nullopt when the value has no
  // cell: NaN or infinity, or a DATE or INT outside what the grid can floor.
  static std::optional<int64_t> cellKey(const Source& source, int64_t value, CellCache& cache) {
    if (value >= cache.lo && value < cache.hi) return cache.lo;
    RangeFacetGrid::Cell cell{};
    if (source.floating) {
      double decoded = source.type == FieldType::FLOAT
          ? (double)sortableInt32ToFloat((int32_t)value) : sortableInt64ToDouble(value);
      if (!std::isfinite(decoded)) return std::nullopt;
      // Fences that a gap too small for the values cannot separate fail the
      // request, as in a range facet.
      cell = source.grid->floor(value);
    } else {
      try {
        cell = source.grid->floor(value);
      } catch (const RequestError&) {
        return std::nullopt;
      }
    }
    if (source.cached) {
      // A cell whose end cannot be formed is not remembered.
      try {
        cache = {cell.key, source.grid->next(cell).key};
      } catch (const RequestError&) {
        cache = {};
      }
    }
    return cell.key;
  }

  // The tuple of a document's collapse key, or false when the document has
  // no bucket (a source without missing_bucket has no value, or a histogram
  // source's value has no cell).
  bool tupleOf(const CollapseKey& key, Tuple& tuple, CellCaches& caches) const {
    tuple.resize(sources.size());
    caches.resize(sources.size());
    for (size_t i = 0; i < sources.size(); i++) {
      const auto& source = sources[i];
      auto component = key.components[i];
      if (!component.present) {
        if (!source.missingBucket) return false;
      } else if (source.grid) {
        auto cell = cellKey(source, component.value, caches[i]);
        if (!cell) return false;
        component.value = *cell;
      }
      tuple[i] = component;
    }
    return true;
  }

  class Calc : public Calculator {
    struct Less {
      const CompositeFacetReq* facet;
      bool operator()(const Tuple& a, const Tuple& b) const { return facet->compare(a, b) < 0; }
    };
    struct Hash {
      size_t operator()(const Tuple& tuple) const {
        size_t hash = 0;
        for (auto component : tuple) {
          boost::hash_combine(hash, component.present);
          boost::hash_combine(hash, component.value);
        }
        return hash;
      }
    };
    struct Equal {
      bool operator()(const Tuple& a, const Tuple& b) const {
        return std::equal(a.begin(), a.end(), b.begin(), b.end());
      }
    };
    using Page = std::pmr::map<Tuple, int64_t, Less>;
    using Entries = std::pmr::vector<std::pair<Tuple, int64_t>>;
    using Counts = boost::unordered_flat_map<Tuple, int64_t, Hash, Equal,
        std::pmr::polymorphic_allocator<std::pair<const Tuple, int64_t>>>;

    std::vector<DomainHandle> input;
    RequestMemResource resource;
    // mincount <= 1: each segment's own page, selected on the segment's
    // thread as its domain arrives; selectPage merges them.
    std::vector<std::optional<Entries>> segmentPages;
    std::atomic<int32_t> gathered{0};

    CompositeFacetReq& facet() { return (CompositeFacetReq&)getOp(); }

    // Calls visit(doc, tuple) for every document of the segment's domain
    // that has a bucket.
    template <typename Visit>
    void forEachTuple(int32_t segnum, DocSet* domain, Visit&& visit) {
      auto& op = facet();
      CollapseKeyReader keys(op.plan);
      Tuple tuple;
      CellCaches caches;
      int32_t maxDoc = op.reader.segments()[(size_t)segnum].maxDoc();
      keys.withKeyWalk(segnum, domain, [&](auto read) {
        forEachDomainDoc(domain, maxDoc, [&](int32_t doc) {
          const CollapseKey* key = read(doc);
          if (key != nullptr && op.tupleOf(*key, tuple, caches)) visit(doc, tuple);
        });
      });
    }

    // The first `limit` tuples after the start among one segment's documents,
    // in order, with their counts in that segment. Only the page's tuples are
    // kept; see the class comment.
    Entries segmentPage(int32_t segnum) {
      auto& op = facet();
      int64_t limit = op.limit;
      Page kept(Less{&op}, &resource);
      forEachTuple(segnum, input[(size_t)segnum].get(), [&](int32_t, const Tuple& tuple) {
        if (limit >= 0 && (int64_t)kept.size() == limit
            && (limit == 0 || op.compare(tuple, std::prev(kept.end())->first) > 0)) return;
        if (!op.afterStart(tuple)) return;
        auto [it, inserted] = kept.try_emplace(tuple, 0);
        it->second++;
        if (inserted && limit >= 0 && (int64_t)kept.size() > limit) kept.erase(std::prev(kept.end()));
      });
      return Entries(kept.begin(), kept.end(), &resource);
    }

    std::vector<std::pair<Tuple, int64_t>> selectPage() {
      auto& op = facet();
      std::vector<std::pair<Tuple, int64_t>> page;
      int64_t limit = op.limit;
      if (op.minCount <= 1) {
        // Merging the segments' pages in key order is exact. Fewer than
        // `limit` tuples after the start order before a tuple of the page,
        // so the tuple is on the page of every segment that has it, with its
        // whole count there. A tuple that only some segments' pages hold
        // orders after `limit` merged ones and is left out.
        Page kept(Less{&op}, &resource);
        for (size_t segnum = 0; segnum < input.size(); segnum++) {
          auto& entries = segmentPages[segnum];
          if (!entries) entries = segmentPage((int32_t)segnum);
          for (const auto& [tuple, count] : *entries) {
            if (limit >= 0 && (int64_t)kept.size() == limit
                && (limit == 0 || op.compare(tuple, std::prev(kept.end())->first) > 0)) break;
            auto [it, inserted] = kept.try_emplace(tuple, 0);
            it->second += count;
            if (inserted && limit >= 0 && (int64_t)kept.size() > limit) kept.erase(std::prev(kept.end()));
          }
          entries.reset();
        }
        page.assign(kept.begin(), kept.end());
        return page;
      }
      // A larger mincount needs every tuple's total before any can be left
      // out, so one map counts them all, segment after segment.
      Counts counts(0, Hash{}, Equal{}, &resource);
      for (size_t segnum = 0; segnum < input.size(); segnum++) {
        forEachTuple((int32_t)segnum, input[segnum].get(), [&](int32_t, const Tuple& tuple) {
          if (op.afterStart(tuple)) counts[tuple]++;
        });
      }
      for (auto& [tuple, count] : counts) {
        if (count >= op.minCount) page.emplace_back(tuple, count);
      }
      auto better = [&](const auto& a, const auto& b) { return op.compare(a.first, b.first) < 0; };
      if (limit >= 0 && (size_t)limit < page.size()) {
        std::partial_sort(page.begin(), page.begin() + limit, page.end(), better);
        page.resize((size_t)limit);
      } else {
        std::sort(page.begin(), page.end(), better);
      }
      return page;
    }

    void emit(const std::vector<std::pair<Tuple, int64_t>>& page) {
      auto& op = facet();
      auto& mr = op.req.lastResponse->mr;
      auto& out = *slotArm<api::FacetResult>(nullptr);
      size_t n = page.size();
      auto& ids = out.bucket_ids.emplace().kind.emplace<api::ColVal>();
      api::Val* tuples = build::allocArray(ids.v, n, mr);
      int64_t* counts = build::allocArray(out.counts, n, mr);
      std::vector<api::Val*> components(n);
      for (size_t b = 0; b < n; b++) {
        auto& arr = tuples[b].kind.emplace<api::ArrVal>();
        components[b] = build::allocArray(arr.v, op.sources.size(), mr);
        counts[b] = page[b].second;
      }
      auto poolGuard = MemPool::threadLocalPoolGuard();
      for (size_t i = 0; i < op.sources.size(); i++) {
        const auto& source = op.sources[i];
        const auto& field = op.plan.fields[i];
        std::optional<OrdMapStr> strings;
        if (field.ordinal()) strings.emplace(poolGuard.pool(), field.ords.get(), op.reader, field.segments);
        for (size_t b = 0; b < n; b++) {
          auto component = page[b].first[i];
          auto& value = components[b][i];
          if (!component.present) value.kind = google::protobuf::NullValue::NULL_VALUE;
          else if (strings) value.kind = build::arenaStr(mr, strings->ordToStr(component.value));
          else if (source.type == FieldType::DOUBLE) value.kind = sortableInt64ToDouble(component.value);
          else if (source.type == FieldType::FLOAT) {
            value.kind = (double)sortableInt32ToFloat((int32_t)component.value);
          } else value.kind = component.value;
        }
        if (source.type == FieldType::FLOAT || source.type == FieldType::DOUBLE) continue;
        withNatureOutput(source.nature, op.flags, mr, [&] { return source.field; }, [&](auto output) {
          if constexpr (!std::is_same_v<decltype(output), NativeValueOutput>) {
            for (size_t b = 0; b < n; b++) renderValue(components[b][i], output);
          }
        });
      }
      // The last tuple resumes the walk as the next page's `after`; an empty
      // page ends it.
      if (n > 0) {
        auto* next = api::build::allocMessage<api::Val>(mr);
        *next = tuples[n - 1];
        out.next_after = next;
      }
      executeChildren(page);
    }

    void executeChildren(const std::vector<std::pair<Tuple, int64_t>>& page) {
      auto& op = facet();
      if (op.subOps.empty() || page.empty()) return;
      std::vector<SearchOp*> children;
      for (auto& [name, child] : op.subOps) children.push_back(child);
      std::vector<SelectedFacetBucket<int64_t>> buckets;
      buckets.reserve(page.size());
      for (size_t i = 0; i < page.size(); i++) {
        buckets.push_back({(int64_t)i, FacetBucketId{(int64_t)i}, page[i].second,
            FacetOwnerSlot{(int32_t)i}, FacetOutputSlot{(int32_t)i}});
      }
      // The documents of `domain` (null: the whole segment) whose tuples are
      // on the page, one domain per bucket of the block. Bucket domains read
      // the input; a reset rebuilds each tuple's identity on its base.
      auto feedTuples = [&](size_t segnum, std::span<const SelectedFacetBucket<int64_t>> block,
                            DocSet* domain, FacetBucketFeed feed) {
        auto& segment = op.reader.segments()[segnum];
        feedFacetBucketDomainChunks(segment.maxDoc(), block, FACET_BUCKET_DOMAIN_BYTES, feed,
            [&](auto chunk) {
              boost::unordered_flat_map<Tuple, int32_t, Hash, Equal> owner;
              for (size_t i = 0; i < chunk.size(); i++) {
                owner.emplace(page[(size_t)chunk[i].key].first, (int32_t)i);
              }
              return buildFacetBucketDomains(segment, chunk.size(), [&](auto&& accept) {
                forEachTuple((int32_t)segnum, domain, [&](int32_t doc, const Tuple& tuple) {
                  auto found = owner.find(tuple);
                  if (found != owner.end()) accept(doc, (int64_t)found->second);
                });
              }, [](int64_t bucket) { return (int32_t)bucket; });
            });
      };
      FacetBucketBlockExecutor::execute<int64_t>(*this, children, buckets, op.reader,
          FacetBucketProducer::JOINT,
          [&](size_t segnum, std::span<const SelectedFacetBucket<int64_t>> block, FacetBucketFeed feed) {
            feedTuples(segnum, block, input[segnum].get(), feed);
          },
          FacetBucketBlockExecutor::BINDING_BYTES, input,
          [&](size_t segnum, std::span<const SelectedFacetBucket<int64_t>> block,
              DomainHandle eligibility, FacetBucketFeed feed) {
            feedTuples(segnum, block, eligibility.get(), feed);
          });
    }

  public:
    Calc(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
         const StructuralConstraint* structural = nullptr)
        : Calculator(op, parent, slot, numSlots, structural),
          input(op.view->segments().size()),
          resource(((CompositeFacetReq&)op).req.memoryTracker, ((CompositeFacetReq&)op).facetName,
                   "composite facet buckets"),
          segmentPages(op.view->segments().size()) {}

    void calc(FanoutScope* tg, int32_t segnum, DomainHandle domain) override {
      unused(tg);
      if (segnum >= 0) {
        input[(size_t)segnum] = std::move(domain);
        if (facet().minCount <= 1) segmentPages[(size_t)segnum] = segmentPage(segnum);
        if (gathered.fetch_add(1, std::memory_order_acq_rel) + 1 < (int32_t)input.size()) return;
      }
      emit(selectPage());
    }

    luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override {
      auto* ourVal = parent->getTargetForSub(resp, op);
      luxir::api::Val* target = nullptr;
      routeTarget<luxir::api::ArrVal>(*ourVal, resp->mr, [&](luxir::api::Val& val) { target = &val; });
      auto& result = oneofMut<luxir::api::FacetResult>(*target);
      return build::opsSlot(result.ops, facet().subOps.size(), sub.name, resp->mr);
    }
  };

  Calculator* createCalculator(Calculator* parent, int64_t slot, int64_t numSlots = -1,
                               const StructuralConstraint* structural = nullptr) override {
    return new Calc(*this, parent, slot, numSlots, structural);
  }
};

} // namespace luxir
