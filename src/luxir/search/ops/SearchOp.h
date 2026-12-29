// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/search/HitDecorator.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <memory>
#include <cstdlib>
#include <limits>
#include <new>
#include <string>
#include <type_traits>
#include <vector>
#if !defined(__APPLE__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#include <boost/unordered/unordered_flat_map.hpp>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/PointsReader.h"
#include "luxir/reader/SharedPartRound.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/DomainVariantPlan.h"
#include "luxir/search/RowRelation.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/util/BigBuffer.h"
#include "luxir/util/MajorityKey.h"
#include "luxir/util/thread.h"


namespace luxir {
class DocSet;
class TopDocsReq;
struct ExtraColumn;
struct FacetChildContext;
class FacetChildExecutor;

// The raw values of the bare numeric columns that inline calculators read for
// one batch of documents. Each column is decoded once per batch, on its first
// read, and every calculator and producer that reads it shares that decode:
// sibling metrics over one column cost one column read, not one each.
class InlineColumnBatch {
public:
  static constexpr size_t MAX_DOCS = 256;
  struct Column {
    std::string_view name;
    FieldType::Type type = FieldType::NONE;
    uint64_t generation = 0;
    // The batch docs with a value: their positions in the batch, their keys
    // (for a keyed batch) and their raw values. When every batch doc has a
    // value (dense), positions and keys are left unset: position j is j and
    // the keys are the batch's own.
    uint32_t size = 0;
    bool dense = false;
    std::array<uint16_t, MAX_DOCS> positions;
    std::array<int64_t, MAX_DOCS> keys;
    std::array<int64_t, MAX_DOCS> raw;

    size_t position(uint32_t j) const { return dense ? j : positions[j]; }
  };

private:
  std::vector<std::unique_ptr<Column>> columns;
  std::span<const int64_t> batchKeys;
  std::span<const int32_t> batchDocs;
  uint64_t generation = 0;

  // Out of line: one copy of the decode loop for every caller.
  LUXIR_NOINLINE void decode(Column& column, IntColReader::BulkIterator* iterator,
                             const IntColReader* reader) {
    const int32_t* docs = batchDocs.data();
    size_t n = batchDocs.size();
    bool contiguous = n != 0 && reader != nullptr && reader->leafBounded();
    for (size_t i = 1; contiguous && i < n; i++) contiguous = docs[i] == docs[0] + (int32_t)i;
    if (contiguous) {
      // Consecutive docs of a column with one value per doc (value rank is
      // doc): decode whole frames instead of stepping the iterator.
      int64_t frame[NumColumnFormat::BULK_SIZE];
      int64_t* raw = column.raw.data();
      int64_t rank = docs[0];
      int64_t end = rank + (int64_t)n;
      while (rank < end) {
        uint32_t count = 0;
        int64_t first = reader->decodeValueSubBlock(rank, frame, count);
        int64_t stop = std::min(end, first + (int64_t)count);
        std::copy(frame + (rank - first), frame + (stop - first), raw + (rank - docs[0]));
        rank = stop;
      }
      column.size = (uint32_t)n;
      column.dense = true;
      return;
    }
    // Staged in locals: stores into the column could alias the iterator.
    uint16_t positions[MAX_DOCS];
    int64_t raw[MAX_DOCS];
    uint32_t size = 0;
    auto stage = [&]<bool Ranked>(IntColReader::BulkIterator& values) {
      for (size_t i = 0; i < n; i++) {
        int32_t doc = docs[i];
        if (values.docId() < doc) values.advance(doc);
        if (values.docId() == doc) {
          positions[size] = (uint16_t)i;
          raw[size++] = values.value<Ranked>();
        }
      }
    };
    if (iterator != nullptr) {
      if (reader->multiValued()) stage.template operator()<true>(*iterator);
      else stage.template operator()<false>(*iterator);
    }
    column.size = size;
    column.dense = size == n;
    std::copy(raw, raw + size, column.raw.begin());
    if (column.dense) return;
    std::copy(positions, positions + size, column.positions.begin());
    if (!batchKeys.empty()) {
      for (uint32_t j = 0; j < size; j++) column.keys[j] = batchKeys[positions[j]];
    }
  }

public:
  // A batch of docs (in doc order) and, for a keyed batch, their keys.
  void start(std::span<const int64_t> keys, std::span<const int32_t> docs) {
    assert(docs.size() <= MAX_DOCS);
    assert(keys.empty() || keys.size() == docs.size());
    batchKeys = keys;
    batchDocs = docs;
    generation++;
  }

  std::span<const int32_t> docs() const { return batchDocs; }

  // The batch's values of a column, read through `reader` and `iterator`
  // (null when the segment lacks the column) by the first request for it in
  // this batch.
  const Column& read(std::string_view name, FieldType::Type type,
                     const IntColReader* reader, IntColReader::BulkIterator* iterator) {
    Column* column = nullptr;
    for (auto& candidate : columns) {
      if (candidate->name == name && candidate->type == type) {
        column = candidate.get();
        break;
      }
    }
    if (column == nullptr) {
      column = columns.emplace_back(std::make_unique<Column>()).get();
      column->name = name;
      column->type = type;
    }
    if (column->generation != generation) {
      decode(*column, iterator, reader);
      column->generation = generation;
    }
    return *column;
  }
};

// --- Request-side (non-owning) proto message views ---
// Sub-messages of the request proto (ReqProto = SearchRequest<non_owning_traits>),
// borrowed from the kept-alive request bytes.  Ops hold const refs/views to these;
// the parser hands them in.  Spelled once here so the ops don't repeat the traits.
using ReqTopDocs = luxir::api::TopDocs;
using ReqFusion = luxir::api::Fusion;
using ReqFieldFacet = luxir::api::FieldFacet;
using ReqQueryFacet = luxir::api::QueryFacet;
using ReqSortList = std::span<const luxir::api::SortSpec>;

// Byte estimates compose across calculator trees; saturate instead of wrapping.
inline size_t saturatingAdd(size_t a, size_t b) {
  return a > std::numeric_limits<size_t>::max() - b
      ? std::numeric_limits<size_t>::max() : a + b;
}

inline size_t saturatingMultiply(size_t a, size_t b) {
  return b != 0 && a > std::numeric_limits<size_t>::max() / b
      ? std::numeric_limits<size_t>::max() : a * b;
}

// Relative segment work from already-known domain facts. Never computes a
// cardinality just to size a fan-out.
inline uint64_t fanoutDomainUnits(IndexReader::Segment& segment, const DomainHandle& domain) {
  DocSet* docs = domain.get();
  int32_t card = docs ? docs->cachedCard() : segment.maxDoc();
  return (uint64_t)(card >= 0 ? card : segment.numLive());
}

// Reads the numeric columns that execution reads whole in each segment (a
// field sort's keys, a numeric facet's values) in one round over the segments
// with a domain, so that the per-segment readers find them held instead of
// waiting on them one after another. Skipped under a request pin limit, where
// holding every segment's columns at once could refuse a read that would fit
// on its own. Best effort: a reader still reads and reports on demand.
inline void readColumnsAhead(SearchRequest& req, IndexReader& reader,
    std::span<const IndexReader::FieldSegments> fields, std::span<const DomainHandle> domains) {
  if (fields.empty() || !reader.hasCachedBaseImages() || req.hasReadPinLimit()) return;
  auto* scope = currentReadScope();
  if (!scope) return;
  try {
    SharedPartRound round(*scope);
    for (size_t i = 0; i < domains.size(); i++) {
      auto& segment = reader.segments()[i];
      if (fanoutDomainUnits(segment, domains[i]) == 0) continue;
      auto& core = segment.postingsReader().core();
      for (const auto& field : fields) {
        const auto* info = field.at(i);
        const auto* column = info ? info->numberColumn() : nullptr;
        if (!column) continue;
        if (info->docsWithField != segment.maxDoc()) round.add(core, info->docsBitmap(), PartKind::DOCS_BITMAP);
        round.add(core, column->blocks(), PartKind::COLUMN);
        round.add(core, column->index(), PartKind::COLUMN_INDEX);
        if (auto ranks = info->endValueRanks()) round.add(core, ranks, PartKind::COLUMN_INDEX);
      }
    }
    round.finish();
  } catch (const RequestInterrupted&) {
    throw;
  } catch (...) {
  }
}

struct CollectionRequirements {
  bool needRankedDocs = false;
  int64_t countLimit = 0; // 0: none; -1: exact; positive: at least this many.
  bool needExactDomain = false;

  bool needsCount() const { return countLimit != 0; }
  bool isBounded() const { return countLimit > 0; }
};

// --- Response-side (owning) oneof / optional mutators ---
// hpp-proto translation of protobuf's mutable_<oneof_arm>() / mutable_<message>():
// "return the active arm/value, creating a default one if not already present"
// (get-or-create).  Unlike a bare kind.emplace<Arm>(), this never clobbers an arm
// a sibling op/bucket already set - the response tree is assembled concurrently
// under req.mutex and multiple sub-ops share a parent Val's docs/facet arm.
template <typename Arm, typename Msg>
Arm& oneofMut(Msg& msg) {
  if (auto* p = std::get_if<Arm>(&msg.kind)) {
    return *p;
  }
  return msg.kind.template emplace<Arm>();
}
template <typename T>
T& optMut(std::optional<T>& opt) {
  if (!opt.has_value()) {
    opt.emplace();
  }
  return *opt;
}

// Recoverable bucket identities, separate from materialized matches. Nodes
// borrow their producer/selected keys during synchronous bucket execution;
// descendants borrow the path until their synchronous calculations complete.
struct StructuralConstraint {
  struct Producer {
    RequestMemResource resource;

    using Feed = std::function_ref<void(size_t, DomainHandle)>;
    SearchRequest& req;
    const std::shared_ptr<IndexReader>& view;
    const StructuralConstraint* ancestor;
    size_t bucketCount;
    std::pmr::vector<std::pmr::vector<DomainHandle>> memo;
    // 0 = not produced, 1 = retained, 2 = streaming segment released.
    std::pmr::vector<uint8_t> ready;

    Producer(SearchRequest& req, const std::shared_ptr<IndexReader>& view, const StructuralConstraint* ancestor, size_t bucketCount);
    void releaseSegment(int32_t segment);

    DomainHandle prefix(int32_t segment, size_t bucket);
    DomainHandle recover(int32_t segment, size_t bucket, DomainHandle eligibility);
    virtual void produce(size_t segment, size_t begin, size_t count,
                         DomainHandle base, Feed feed) = 0;
    virtual ~Producer() = default;
  };
  using Finish = std::function<std::vector<DomainHandle>(std::vector<DomainHandle>)>;

  const StructuralConstraint* parent;
  Producer* producer;
  size_t bucket;
  Query::Weight* selection = nullptr;
  const RowRelation::Mapping* mapping = nullptr;

  bool hasSelection() const;
  bool hasBucket() const {
    for (auto* node = this; node; node = node->parent) {
      if (node->producer || node->selection) return true;
    }
    return false;
  }

  DomainHandle prefix(int32_t segment, DomainHandle eligibility) const;

  std::vector<DomainHandle> finish(IndexReader& reader, std::vector<DomainHandle> domains,
                                  ExecutionWarnings* warnings, RequestMemTracker& tracker) const;
};

struct BucketDomainPlan {
private:
  // Request arena that owns the execution context.
  google::protobuf::Arena& arena;

public:
  DomainVariantPlan variants;
  Query::PlanningContext* planning = nullptr;

  explicit BucketDomainPlan(google::protobuf::Arena& arena) : arena(arena) {}

  void declareReads(ReadDeclarer& reads) const;
  // Build the context, weights and filter uses for the bucket domain variants.
  void materialize();
};

// How a parallel facet bucket executor (FacetBucketBlockExecutor) may feed
// result-stage bucket bindings, or call a parent's bucket domain producer.
// The flags combine with &: a block runs the route every child and the
// producer allow.
enum class FacetBucketConcurrency : uint8_t {
  // One binding at a time, segments in order.
  SERIAL = 0,
  // A binding may be fed distinct segments from concurrent tasks, one binding
  // of the op per segment at a time (the top-level calcAll contract), and
  // its merged result does not depend on which task fed which segment. A
  // producer may be called for distinct segments at once.
  SEGMENTS = 1,
  // Distinct bindings of the op may run on the same segment at once, each
  // fed its segments in order by one task. A producer may be called for
  // disjoint buckets of the same segment at once.
  BUCKETS = 2,
  ANY = 3
};

constexpr FacetBucketConcurrency operator&(FacetBucketConcurrency a, FacetBucketConcurrency b) {
  return (FacetBucketConcurrency)((uint8_t)a & (uint8_t)b);
}

constexpr bool allows(FacetBucketConcurrency set, FacetBucketConcurrency flag) {
  return (set & flag) == flag && flag != FacetBucketConcurrency::SERIAL;
}

struct InputDomainPlan {
private:
  // Request arena that owns the execution context.
  google::protobuf::Arena& arena;

public:
  RowRelation::Mapping mapping;
  DomainVariantPlan variants;
  Query::PlanningContext* planning = nullptr;
  bool applyParentFilters = false;

  explicit InputDomainPlan(google::protobuf::Arena& arena) : arena(arena) {}

  void declareReads(ReadDeclarer& reads) const;
  // Build the context, weights and filter uses for the mapped input variants.
  void materialize();
};

class SearchOp {
  std::vector<uint32_t> segmentStateRetentions;

public:
  std::vector<HitDecoratorPlan> decorators;
  // Operations run per emitted row (row_ops), and their result columns.
  std::vector<TopDocsReq*> rowOps;
  std::vector<ExtraColumn> rowColumns();
  SearchRequest& req;
  OpRecord& record;  // of the operation at the root that this one belongs to
  const std::shared_ptr<IndexReader>& view;
  std::string_view name;
  uint64_t flags = 0; // effective packed options, set by the parser
  SearchOp* parent = nullptr;  // set by parser after construction.
  boost::unordered_flat_map<std::string_view, SearchOp*> subOps;  // set by parser after construction.
  ExecutionProfileOpState* executionProfile = nullptr;
  BucketDomainPlan* bucketDomain = nullptr;
  InputDomainPlan* inputDomain = nullptr;
  bool needsStructuralScope = false;

  // We can't pass both the parent and children to constructors (and have them fully formed)
  // one has to come before the other.  The parser currently sets subOps and parent
  // after construction, so do not inspect these fields in the constructor.
  SearchOp(SearchRequest& req, const std::shared_ptr<IndexReader>& view, std::string_view name)
    : segmentStateRetentions(view->segments().size()), req(req), record(*req.record), view(view), name(name) {
  }

  // Runs once, serially, after construction from parsed, validated inputs and
  // before init(). Create query contexts and weights and make weight-dependent
  // choices here. The caller orders materialization for each op.
  virtual void materialize() {}

  // Choose sources that make a weight unnecessary (resident filter-cache
  // entries) and keep the decision for materialize(). Runs at most once per
  // op, serially, before declareReads() and materialize(); materialize() runs
  // it if nobody did. It builds no context and no weight.
  virtual void selectSources(SourceSelectionTiming) {}

  // Project logical root modes after selectSources(), including while a
  // weight is being built. The default is opaque.
  virtual void declareReads(ReadDeclarer& reads) const;

  // Initialize the materialized op tree for execution.
  virtual void init() {
    for (auto& [name, subOp] : subOps) {
      subOp->init();
    }
  }

  // Segment tasks own distinct slots. A parallel bucket block changes a
  // segment's slot only from the coordinator around its fan-out, or from the
  // one task that feeds that segment. A retained ancestor also covers Fusion
  // sources and nested children.
  bool segmentStateRetained(IndexReader::Segment& segment) const noexcept {
    for (auto* owner = this; owner != nullptr; owner = owner->parent) {
      if (owner->segmentStateRetentions[(size_t)segment.ord] != 0) return true;
    }
    return false;
  }

  // Release any state present, including after incomplete materialization.
  virtual void releaseSegmentState(IndexReader::Segment& segment) noexcept {
    if (segmentStateRetained(segment)) return;
    if (inputDomain) inputDomain->variants.releaseSegmentState(view->segments()[(size_t)segment.ord]);
    for (auto& [name, child] : subOps) child->releaseSegmentState(child->view->segments()[(size_t)segment.ord]);
  }

  class SegmentStateRetention {
    std::span<SearchOp* const> ops;
    std::span<IndexReader::Segment> segments;

  public:
    SegmentStateRetention(std::span<SearchOp* const> ops,
                          std::span<IndexReader::Segment> segments)
      : ops(ops), segments(segments) {
      for (auto& segment : segments) {
        for (auto* op : ops) ++op->segmentStateRetentions[(size_t)segment.ord];
      }
    }
    SegmentStateRetention(const SegmentStateRetention&) = delete;
    SegmentStateRetention& operator=(const SegmentStateRetention&) = delete;
    ~SegmentStateRetention() {
      for (auto& segment : segments) {
        for (auto* op : ops) --op->segmentStateRetentions[(size_t)segment.ord];
        for (auto* op : ops) op->releaseSegmentState(op->view->segments()[(size_t)segment.ord]);
      }
    }
  };

  // A segment domain that is exactly the documents with a value of a numeric
  // column in [values.lo, values.hi], known without materializing them.
  struct ColumnRange {
    std::string_view field;
    PointsReader::ValueRange values;
  };

  class Calculator;
  class InlineCalculator;
  virtual Calculator* createCalculator(
      Calculator* parent, int64_t slot = -1, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) = 0;
  virtual InlineCalculator* createInlineCalculator(Calculator* parent, int64_t slot = -1, int64_t numSlots = -1) {
    return nullptr;
  }
  virtual bool canInline() {
    return false;
  }

  bool canInlineInBucket() { return inputDomain == nullptr && bucketDomain == nullptr && canInline(); }

  // Whether this op's inline calculator accumulates keyed batches
  // (InlineCalculator::updateKeyedBatch) from bare column reads alone, so a
  // low-cardinality facet can fold it into its single ord pass.
  virtual bool inlinesAsColumnBatch() const { return false; }

  // Whether this op's inline calculator takes keyed batches in the segments
  // whose columns hold one value per document, and folds per document in the
  // others, with a result that does not depend on the order segments merge
  // in: a count pass may fold the op without knowing what the segments hold.
  virtual bool inlinesAsSegmentColumnBatch() const { return false; }

  // Packed state size belongs to the resolved plan, so scheduling can budget
  // inline buckets without constructing their runtime calculators.
  virtual uint32_t inlineEntryBytes() const { return 0; }

  virtual bool canEmitAsBucketChild() const {
    return false;
  }

  // Whether a further round of the request may replace what this operation
  // and those beneath it found.
  virtual bool mayRunAgain() const { return false; }

  // Resident state retained by one ordinary per-bucket calculator while its
  // segments are fed. Stateless operations keep the default zero estimate.
  virtual size_t facetBucketResidentBytes() const {
    return 0;
  }

  // Unknown dimensions use observed binding bytes for subsequent blocks.
  virtual bool facetBucketGrows() const { return false; }

  // Whether this subtree runs query weights whose per-segment state is
  // released and rebuilt (Weight::hasReleasableSegmentState): bucket bindings
  // fed in one segment pass share it. Ops holding weights override this to
  // check the weights their releaseSegmentState releases.
  virtual bool facetBucketSharesSegmentState() const {
    return std::ranges::any_of(subOps, [](const auto& entry) {
      return entry.second->facetBucketSharesSegmentState();
    });
  }

  // How bindings of this op tolerate parallel result-stage delivery. SERIAL
  // is the safe default. An op with result children of its own runs nested
  // bindings over every segment when a binding completes, so it stays
  // SERIAL; so does one that gathers complete inputs. SEGMENTS needs the
  // op's shared state (query weights, multiterm expansions, filter uses) to
  // be safe for distinct segments at once, as at the top level, and a merge
  // that is exact in any order. BUCKETS needs bindings to touch only their
  // own state and immutable op state on a segment another binding reads.
  virtual FacetBucketConcurrency facetBucketConcurrency() const {
    return FacetBucketConcurrency::SERIAL;
  }

  // Whether a binding completes from its own segment feeds alone: no result
  // children, no gathered complete input, no structural scope.
  bool facetBucketSegmentLocal() const {
    return subOps.empty() && bucketDomain == nullptr && !needsStructuralScope
        && !needsCompleteBucketInput();
  }

  // A descendant that gathers segment inputs may ask for earlier structural
  // prefixes only after the last feed. Ordinary streaming bindings do not.
  virtual bool needsCompleteBucketInput() const {
    if (inputDomain && !inputDomain->variants.empty() && !inputDomain->variants.segmentLocal()) return true;
    if (bucketDomain && !bucketDomain->variants.segmentLocal()) return true;
    return std::ranges::any_of(subOps, [](const auto& entry) {
      return entry.second->needsCompleteBucketInput();
    });
  }

  // Result-stage facet children may bind to parent-produced sources. The
  // default operation has no specialized binding and uses BUCKET_DOMAINS.
  // The returned executor is owned by the parent coordinator.
  virtual FacetChildExecutor* bindFacetChild(
      const FacetChildContext& context) {
    unused(context);
    return nullptr;
  }

  virtual ~SearchOp() = default;

  // Opt an operation into request profiling. Other operations can adopt this
  // hook independently without changing request dispatch or response assembly.
  void enableExecutionProfile() {
    executionProfile = record.addExecutionProfileOp(name);
  }

  ExecutionProfileRun* addExecutionProfileRun() {
    return record.addExecutionProfileRun(executionProfile);
  }

  class Calculator {
  protected:
    struct InputDomains {
      RequestMemResource resource;
      std::pmr::vector<DomainHandle> domains;
      std::atomic<size_t> arrived{0};
      InputDomains(RequestMemTracker& memory, size_t leaves)
          : resource(memory, "mapped input domains", "domain variants"), domains(&resource) {
        domains.resize(leaves);
      }
    };
    std::unique_ptr<InputDomains> inputDomains;
    std::optional<StructuralConstraint> mappedStructural;
    SearchOp& op;
    Calculator* parent;
    int64_t slot; // the slot this calculator is for, or -1 if not applicable
    int64_t numSlots;


  public:
    class ExecutionProfileScope {
      ExecutionProfilePieceState* state;
      std::chrono::steady_clock::time_point started;

    public:
      ExecutionProfileScope(ExecutionProfilePieceState* state, int32_t segnum) : state(state) {
        if (state == nullptr) return;
        state->wire.kind = "segment";
        state->wire.segment = segnum;
#if defined(__APPLE__)
        uint64_t threadId = 0;
        (void)pthread_threadid_np(nullptr, &threadId);
        state->wire.thread_id = (int64_t)threadId;
#else
        state->wire.thread_id = (int64_t)::syscall(SYS_gettid);
#endif
        started = std::chrono::steady_clock::now();
      }
      ExecutionProfileScope(const ExecutionProfileScope&) = delete;
      ExecutionProfileScope& operator=(const ExecutionProfileScope&) = delete;
      ~ExecutionProfileScope() {
        if (state == nullptr) return;
        state->wire.elapsed_us = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now() - started).count();
        state->complete = true;
      }

      // Hand ops the full piece state: typed wire fields plus the owned
      // detail string for composed human-readable text.
      ExecutionProfilePieceState* get() {
        return state;
      }
    };

    const StructuralConstraint* structural;

    Calculator(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
        : op(op), parent(parent), slot(slot), numSlots(numSlots),
          structural(structural ? structural : parent ? parent->structural : nullptr) {
      if (op.inputDomain) {
        mappedStructural.emplace(StructuralConstraint{this->structural, nullptr, 0, nullptr,
            &op.inputDomain->mapping});
        this->structural = &*mappedStructural;
        if (!op.inputDomain->variants.empty()
            && !op.inputDomain->variants.segmentLocal(this->structural->hasSelection())) {
          inputDomains = std::make_unique<InputDomains>(op.req.memoryTracker, op.view->segments().size());
        }
      }
    }

    // Delivery binds the input domain before the operation sees it. The
    // calculators retain their ordinary per-leaf and whole-index contracts.
    void accept(FanoutScope* tg, int32_t segment, DomainHandle domain);
    void acceptAll(FanoutScope* tg, std::span<const DomainHandle> domains);

    const StructuralConstraint* structuralConstraint() const {
      return structural;
    }

    const StructuralConstraint* inputConstraint() const {
      return mappedStructural ? mappedStructural->parent : structural;
    }

    std::vector<DomainHandle> structuralDomains() const;
    std::vector<DomainHandle> structuralDomains(const std::shared_ptr<IndexReader>& view,
        const StructuralConstraint* path) const;

    StructuralConstraint::Finish structuralFinish() const;
    StructuralConstraint::Finish structuralFinish(const std::shared_ptr<IndexReader>& view,
        const StructuralConstraint* path) const;

    virtual size_t facetBucketObservedBytes() const { return op.facetBucketResidentBytes(); }

    virtual void releaseSegmentState(IndexReader::Segment& segment) noexcept {
      op.releaseSegmentState(segment);
    }

    // The Val this calculator fills: `val` itself for an ordinary op, or its
    // bucket slot in val's ArrayArm (created on first use, sized to numSlots).
    // Array creation runs under the response lock when this is called from
    // getTarget's visitor or from getTargetForSub.
    template <typename ArrayArm>
    luxir::api::Val& slotTarget(luxir::api::Val& val,
                                std::pmr::memory_resource& mr) {
      if (slot == -1) return val;
      assert(slot >= 0);
      assert(slot < numSlots);
      auto& arr = oneofMut<ArrayArm>(val);
      if (arr.v.empty()) {
        build::allocArray(arr.v, (size_t)numSlots, mr);
      }
      using Element = std::remove_const_t<typename decltype(arr.v)::element_type>;
      return const_cast<Element&>(arr.v[(size_t)slot]);
    }

    // Route an emitter to its ordinary Val or to its bucket slot.
    template <typename ArrayArm, typename Visitor>
    void routeTarget(luxir::api::Val& val, std::pmr::memory_resource& mr,
                     Visitor&& visitor) {
      visitor(slotTarget<ArrayArm>(val, mr));
    }

    // Whether this calculator's documents assemble into the final response
    // only. That holds in a facet bucket slot and beneath one: an intermediate
    // response would carry a skeletal path, and bucket bindings do not outlive
    // their bucket. It also holds beneath a list that may run again, even
    // when this step turns out to be enough: only the end of the list tells.
    bool onlyInFinalResponse() const {
      if (slot != -1) return true;
      for (const Calculator* c = parent; c != nullptr; c = c->parent) {
        if (c->slot != -1 || c->op.mayRunAgain()) return true;
      }
      return false;
    }

    ExecutionProfileScope profilePiece(ExecutionProfileRun* run, int32_t segnum) {
      ExecutionProfilePieceState* state =
          run == nullptr || segnum < 0 ? nullptr : &run->pieces[(size_t)segnum];
      return ExecutionProfileScope(state, segnum);
    }

    // --- Result assembly: getTarget() / getTargetForSub() ---
    // (1) BUBBLE-TO-ROOT slot resolution. A sub-op asks its PARENT for its spot
    //     (getTargetForSub bubbles up the Calculator chain to the root op, which owns the
    //     response). Each level builds its piece of the nesting path in the NON-OWNING
    //     response - sets the enclosing Val's variant arm and gets-or-creates the sub's
    //     entry in the ops map - and returns a stable Val* slot for this op to fill. The
    //     `resp` (SearchResponse, carrying both proto + arena `mr`) selects WHICH response
    //     object to build into (see (3)); when null, getTarget resolves it to the request's
    //     current/accumulating response (req.lastResponse) so getTargetForSub is non-null.
    // (2) POINTER STABILITY. The returned Val* must stay valid while the op fills it and
    //     while sibling ops add other slots concurrently. It holds because build::opsSlot
    //     pre-allocates the ops backing array once (sized to the parent op's subOps) and
    //     allocates each Val separately in `resp->mr` - so a Val's address never moves as
    //     siblings fill other slots - and ALL assembly happens under op.req.mutex.
    // (3) INCREMENTAL / STREAMING EMISSION. To emit an intermediate partial result, an op
    //     creates a FRESH SearchResponse, getTarget()s into IT (the same bubble builds the
    //     path into that object, backed by its own mr), fills the slot, the handler
    //     encode's it and respondRaw(..., more=true), then it is dropped (per-emit
    //     eager-drop). The accumulating/final response is untouched; multiple intermediates
    //     may precede the final, which goes out more=false.
    luxir::api::Val* getTarget(SearchResponse* resp, SearchOp& sub, auto&& visitor) {
      std::lock_guard<std::mutex> lock(op.req.mutex);
      resp = resp ? resp : op.req.lastResponse;
      auto* val = parent->getTargetForSub(resp, sub);
      visitor(*val); // call the visitor with the target Val with mutex held.
      return val;
    }
    luxir::api::Val* getTarget(SearchResponse* resp, auto&& visitor) {
      return getTarget(resp, op, std::forward<decltype(visitor)>(visitor));
    }
    luxir::api::Val* getTarget(SearchResponse* resp) {
      return getTarget(resp, [](luxir::api::Val&){});
    }

    // Resolve this calculator's result Val in `resp` (null: the request's
    // accumulating response), route it to the bucket slot when this
    // calculator fills one, and establish the Arm there, all under the
    // response lock. The returned pointer is stable; fill it afterwards.
    template <typename Arm>
    Arm* slotArm(SearchResponse* resp) {
      resp = resp ? resp : op.req.lastResponse;
      Arm* arm = nullptr;
      getTarget(resp, [&](luxir::api::Val& val) {
        arm = &oneofMut<Arm>(slotTarget<luxir::api::ArrVal>(val, resp->mr));
      });
      return arm;
    }

    // Resolve a named child, including when another child emits its result.
    // `resp` is non-null (getTarget resolves it). Do not call this without op.req.mutex
    // held to protect the response from concurrent modifications.
    virtual luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) = 0;

    SearchOp& getOp() {
      return op;
    }

    int64_t getSlot() const {
      return slot;
    }

    Calculator* getParent() const {
      return parent;
    }

    // calc and calcAll execute their own work synchronously. Only sibling
    // fan-outs through task_group_fanout publish work. Published tasks own
    // their captures or reference calculator members that outlive the
    // request group.
    // If domain.get()==nullptr, then the domain consists of all documents in
    // the segment. Non-null domains crossing this boundary carry their
    // lifetime with them.
    // if segnum == -1, then this is called not for a specific segment, but for the whole index.
    // segnum=-1 is also used for an empty index reader (no segments).
    virtual void calc(FanoutScope* tg, int32_t segnum,
                      DomainHandle domain) = 0;

    // Whether calcColumnRange may deliver this segment in place of calc: the
    // calculator answers from the column's index what the domain's documents
    // would give, and each of them holds one value of the column. Asked only
    // when the segment has no deleted documents.
    virtual bool takesColumnRange(int32_t segnum, const ColumnRange& range) {
      unused(segnum);
      unused(range);
      return false;
    }
    virtual void calcColumnRange(int32_t segnum, const ColumnRange& range) {
      unused(segnum);
      unused(range);
      assert(false);
      std::unreachable();
    }

    // Extra cost, in documents, for a share's private accumulator and merge.
    virtual uint64_t fanoutStealUnits(int32_t segnum, uint64_t docs) { return 0; }

    // Whole-index delivery. domains[i] is the domain for reader segment i;
    // an empty span represents an empty index. The default implementation
    // fans out the existing per-segment contract, while calculators that need
    // an index-wide view can plan directly from the complete input.
    //
    // The span storage is borrowed only for this call. Async work copies the
    // individual handles, never the span.
    // The numeric column this calculator reads whole in each segment with a
    // domain (readColumnsAhead), or an empty field.
    virtual IndexReader::FieldSegments wholeColumn() { return {}; }

    virtual void calcAll(FanoutScope* tg,
                         std::span<const DomainHandle> domains) {
      assert(structural == nullptr || !structural->hasBucket() || tg == nullptr);
      assert(domains.size() == op.view->segments().size());
      if (domains.empty()) {
        calc(tg, -1, {});
        return;
      }
      if (auto column = wholeColumn(); column.exists()) {
        readColumnsAhead(op.req, *op.view, {&column, 1}, domains);
      }
      // Index-order children let the caller probe the last, typically smaller
      // segment first, leaving larger segments available for front shares.
      task_group_fanout(tg, domains.size(), FanoutKind::EXHAUSTIVE, [&](size_t segnum) {
        uint64_t units = fanoutDomainUnits(op.req.reader->segments()[segnum], domains[segnum]);
        return FanoutSize{units, fanoutStealUnits((int32_t)segnum, units)};
      }, [&](size_t segnum) {
        return [this, tg, segnum, domain = domains[segnum]]() {
          assert(domain.isDeliverable());
          domain.assertScope(op.view->segments()[segnum]);
          calc(tg, (int32_t)segnum, domain);
        };
      });
    }

    virtual ~Calculator() = default;
  };


  class InlineCalculator : public Calculator {
  public:
    InlineCalculator(SearchOp& op, Calculator* parent, int64_t slot, int64_t numSlots)
      : Calculator(op, parent, slot, numSlots) {
    }

    luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override { return nullptr; }
    void calc(FanoutScope* tg, int32_t segnum,
              DomainHandle domain) override {};
    virtual void startSeg(int32_t segnum) {};
    virtual void endSeg(int32_t segnum) {};
    // Document ids restart: the next insert/update may name an earlier
    // document than the previous one in this segment.
    virtual void rewind() {}
    virtual void insert(void* entry, int32_t docid) = 0;
    virtual void update(void* entry, int32_t docid) = 0;
    // Keyed batches: the caller initializes a key's state (initEntry) before
    // its first batch; each update then adds the batch's docs
    // (columns.docs(), at most InlineColumnBatch::MAX_DOCS, in doc order) to
    // their states exactly as update() per document would, reading column
    // values through `columns`.
    virtual bool acceptsKeyedBatches() const { return false; }
    virtual void initEntry(void* entry) { unused(entry); }
    // A dense table: one entry per key, `states` pointing at key 0's state
    // for this calculator and `stride` apart; docs[i] goes to keys[i].
    virtual void updateKeyedBatch(char* states, size_t stride,
                                  std::span<const int64_t> keys,
                                  InlineColumnBatch& columns) {
      unused(states);
      unused(stride);
      unused(keys);
      unused(columns);
      assert(false);
    }
    // docs[i] goes to the state at entries[i] + offset.
    virtual void updateEntryBatch(std::span<char* const> entries, size_t offset,
                                  InlineColumnBatch& columns) {
      unused(entries);
      unused(offset);
      unused(columns);
      assert(false);
    }
    // Every doc goes to the one state at `entry`.
    virtual void updateRun(char* entry, InlineColumnBatch& columns) {
      unused(entry);
      unused(columns);
      assert(false);
    }
    virtual void merge(void* target, void* from) = 0;
    // mergeNew is called when entry did not exist for target
    virtual void mergeNew(void* target, void* from) = 0;
    virtual void beginFinalize(size_t entries) = 0;
    virtual void finalize(void* entry, int64_t count) = 0;
    // Finalizes the next slot as a bucket no document reached: the value
    // fillResult writes for a null entry.
    virtual void finalizeEmpty() = 0;
    virtual int compare(size_t a, size_t b) = 0;
    virtual bool isMissing(size_t entry) {
      unused(entry);
      return false;
    }
    virtual void fillResult(std::span<char*> entries,
                            std::span<const int64_t> counts) = 0;

  };

};

// Fixed-stride inline aggregate entries: int64 bucket keys for facets, exact
// group keys for metric-ordered collapse. With int64 keys, a positive dense
// key-space size permits keys in [0, size); zero permits arbitrary signed keys
// with sparse storage. Dense entries use one flat key-indexed allocation plus
// touched order; sparse entries use map
// iteration order. Each representation keeps one stable order from finalize
// through selection and result fill.
struct NoAggregatePayload {
  static constexpr size_t BYTES = 0;
};

// Key and payload policies are compile-time: the ordinal facet specialization
// retains its packed layout and direct dense indexing.
template <typename Key = int64_t, typename Hash = boost::hash<Key>,
          typename Payload = NoAggregatePayload>
class KeyedAggregateTable {
  using KeyArg = std::conditional_t<std::is_same_v<Key, int64_t>, int64_t, const Key&>;
  enum class Rep { UNINITIALIZED, SPARSE, DENSE };

  // Initial, refittable crossover constants. The 64 MiB entry-array cap admits
  // the target 2M-key average (25-byte stride = 50 MiB) per collector. Small
  // tables are dense unconditionally; above that, expected values must cover
  // at least one quarter of the key space before direct indexing repays
  // dense storage. Forced modes keep both sides measurable.
  static constexpr size_t DENSE_ENTRY_BYTES_CAP = 64 * 1024 * 1024;
  static constexpr int64_t DENSE_SMALL_KEYS = 4 * 1024;
  static constexpr uint32_t MAX_SPARSE_ENTRY_BYTES =
      MemPool::BYTE_BLOCK_SIZE - MemPool::HEADER_SIZE;
  // boost::unordered_flat_map's open-addressed slot array needs spare slots;
  // two value slots per touched key is a conservative budget reservation.
  static constexpr size_t SPARSE_HASH_BYTES_PER_ENTRY =
      2 * (sizeof(std::pair<Key, char*>) + 1);
  static constexpr std::string_view BREAKER = "facet aggregate state";

  BigFlatMap<Key, char*, Hash> sparseEntries;
  [[no_unique_address]] Payload payload;
  static constexpr size_t HEADER_BYTES = sizeof(int64_t) + Payload::BYTES;
  std::vector<int64_t> touchedKeys;
  std::vector<uint32_t> calcEntryBytes;
  MemPool entryPool;
  BigVector<char> denseEntries;
  // The column reads of the current keyed batch, shared by every calculator.
  InlineColumnBatch columns;
  std::span<SearchOp::InlineCalculator*> calcs;
  RequestMemTracker* tracker = nullptr;
  InlineFacetEntryStats* stats = nullptr;
  std::string chargeDetail;
  size_t sparseBytesCharged = 0;
  size_t touchedCapacityCharged = 0;
  size_t denseStorageBytesCharged = 0;
  size_t stride = HEADER_BYTES;
  int64_t keySpaceSize = 0;
  Rep rep = Rep::UNINITIALIZED;

  void charge(size_t bytes) {
    if (bytes != 0) tracker->charge(bytes, BREAKER, chargeDetail);
  }

  void releaseCharge(size_t bytes) {
    if (bytes != 0) tracker->release(bytes);
  }

  void reserveTouchedCapacity(size_t newCapacity) {
    if (newCapacity <= touchedKeys.capacity()) return;
    size_t oldCapacity = touchedKeys.capacity();
    if (newCapacity > std::numeric_limits<size_t>::max()
                          / sizeof(int64_t)) {
      tracker->chargeOverflow(BREAKER, chargeDetail);
    }
    size_t bytes = (newCapacity - oldCapacity) * sizeof(int64_t);
    charge(bytes);
    try {
      touchedKeys.reserve(newCapacity);
    } catch (...) {
      releaseCharge(bytes);
      throw;
    }
    touchedCapacityCharged += bytes;
  }

  void ensureTouchedCapacity() {
    if (touchedKeys.size() < touchedKeys.capacity()) return;
    reserveTouchedCapacity(std::max<size_t>(8, touchedKeys.capacity() * 2));
  }

  char* denseEntryForIndex(size_t index) {
    return denseEntries.data() + index * stride;
  }

  bool tryInitializeDense(size_t logicalBytes, size_t expectedTouched) {
    size_t storageBytes = bigBufferStorage(logicalBytes);
    if (expectedTouched > std::numeric_limits<size_t>::max()
                              / sizeof(int64_t)) {
      return false;
    }
    size_t touchedBytes = expectedTouched * sizeof(int64_t);
    if (storageBytes > std::numeric_limits<size_t>::max() - touchedBytes) {
      return false;
    }
    size_t reservation = storageBytes + touchedBytes;
    if (!tracker->tryCharge(reservation)) return false;
    try {
      if (expectedTouched != 0) touchedKeys.reserve(expectedTouched);
      denseEntries.resize(logicalBytes);
    } catch (...) {
      releaseCharge(reservation);
      std::vector<int64_t>().swap(touchedKeys);
      throw;
    }
    touchedCapacityCharged = touchedBytes;
    denseStorageBytesCharged = storageBytes;
    return true;
  }

  void selectSparseRep() {
    rep = Rep::SPARSE;
    if (stats != nullptr) {
      stats->sparseTables.fetch_add(1, std::memory_order_relaxed);
    }
  }

  char* sparseFirstTouch(KeyArg key) {
    size_t bytes = stride + SPARSE_HASH_BYTES_PER_ENTRY;
    if constexpr (requires { key.ramBytesUsed(); }) bytes += key.ramBytesUsed();
    charge(bytes);
    sparseBytesCharged += bytes;
    char* entry = entryPool.alloc(stride);
    auto [iter, inserted] = sparseEntries.emplace(key, entry);
    unused(iter);
    assert(inserted);
    return entry;
  }

  char* LUXIR_INLINE findEntry(KeyArg key) {
    if constexpr (std::is_same_v<Key, int64_t>) if (rep == Rep::DENSE) {
      assert(key >= 0 && key < keySpaceSize);
      char* entry = denseEntryForIndex((size_t)key);
      // Zero count is the absence sentinel: untouched keys have no entry.
      return loadUnaligned<int64_t>(entry) == 0 ? nullptr : entry;
    }
    auto iter = sparseEntries.find(key);
    return iter == sparseEntries.end() ? nullptr : iter->second;
  }

  char* firstTouch(KeyArg key) {
    if constexpr (std::is_same_v<Key, int64_t>) if (rep == Rep::DENSE) {
      assert(key >= 0 && key < keySpaceSize);
      ensureTouchedCapacity();
      touchedKeys.push_back(key);
      return denseEntryForIndex((size_t)key);
    }
    return sparseFirstTouch(key);
  }

  void LUXIR_INLINE insertEntry(char* entry, int32_t docid) {
    storeUnaligned<int64_t>(entry, 1);
    if constexpr (Payload::BYTES != 0) payload.insert(entry + sizeof(int64_t), docid);
    char* ptr = entry + HEADER_BYTES;
    if (calcs.size() == 1) {
      calcs.front()->insert(ptr, docid);
      assert(HEADER_BYTES + calcEntryBytes.front() == stride);
      return;
    }
    for (size_t i = 0; i < calcs.size(); i++) {
      calcs[i]->insert(ptr, docid);
      ptr += calcEntryBytes[i];
    }
    assert((size_t)(ptr - entry) == stride);
  }

  void LUXIR_INLINE updateEntry(char* entry, int32_t docid) {
    storeUnaligned<int64_t>(entry, loadUnaligned<int64_t>(entry) + 1);
    if constexpr (Payload::BYTES != 0) payload.update(entry + sizeof(int64_t), docid);
    char* ptr = entry + HEADER_BYTES;
    if (calcs.size() == 1) {
      calcs.front()->update(ptr, docid);
      return;
    }
    for (size_t i = 0; i < calcs.size(); i++) {
      calcs[i]->update(ptr, docid);
      ptr += calcEntryBytes[i];
    }
  }

  void mergeNewEntry(char* target, char* from, KeyedAggregateTable& other) {
    storeUnaligned<int64_t>(target, loadUnaligned<int64_t>(from));
    if constexpr (Payload::BYTES != 0) payload.mergeNew(target + sizeof(int64_t),
        from + sizeof(int64_t), other.payload);
    target += HEADER_BYTES;
    from += HEADER_BYTES;
    for (size_t i = 0; i < calcs.size(); i++) {
      calcs[i]->mergeNew(target, from);
      target += calcEntryBytes[i];
      from += calcEntryBytes[i];
    }
  }

  void mergeEntry(char* target, char* from, KeyedAggregateTable& other) {
    storeUnaligned<int64_t>(
        target, loadUnaligned<int64_t>(target) + loadUnaligned<int64_t>(from));
    if constexpr (Payload::BYTES != 0) payload.merge(target + sizeof(int64_t),
        from + sizeof(int64_t), other.payload);
    target += HEADER_BYTES;
    from += HEADER_BYTES;
    for (size_t i = 0; i < calcs.size(); i++) {
      calcs[i]->merge(target, from);
      target += calcEntryBytes[i];
      from += calcEntryBytes[i];
    }
  }

public:
  // Fixed allocation for a dense key space. Sparse entries and touched-key
  // lists depend on bucket content and cannot be priced per binding here.
  static size_t residentBytes(size_t stride, int64_t denseKeys) {
    return saturatingMultiply((size_t)denseKeys, stride);
  }

  explicit KeyedAggregateTable(Payload policy = {}) : payload(std::move(policy)) {}
  Payload& payloadPolicy() { return payload; }
  static char* metricState(char* entry) { return entry + HEADER_BYTES; }
  KeyedAggregateTable(const KeyedAggregateTable&) = delete;
  KeyedAggregateTable& operator=(const KeyedAggregateTable&) = delete;

  ~KeyedAggregateTable() {
    if (tracker != nullptr) {
      releaseCharge(denseStorageBytesCharged + sparseBytesCharged
                    + touchedCapacityCharged);
    }
  }

  void configure(std::span<SearchOp::InlineCalculator*> calculators,
                 RequestMemTracker& memoryTracker, int64_t denseKeySpaceSize,
                 std::string detail, InlineFacetEntryStats* entryStats) {
    assert(rep == Rep::UNINITIALIZED);
    calcs = calculators;
    tracker = &memoryTracker;
    stats = entryStats;
    assert(denseKeySpaceSize >= 0);
    keySpaceSize = denseKeySpaceSize;
    chargeDetail = std::move(detail);
    // Preserve the existing packed layout. Calculator state already uses
    // unaligned accessors, so padding 17-byte average state to 24/32 bytes
    // would spend bandwidth without buying legal aligned access.
    calcEntryBytes.reserve(calcs.size());
    for (auto* calc : calcs) {
      uint32_t bytes = calc->getOp().inlineEntryBytes();
      calcEntryBytes.push_back(bytes);
      if (bytes > std::numeric_limits<size_t>::max() - stride) {
        tracker->chargeOverflow(BREAKER, chargeDetail);
      }
      stride += bytes;
    }
    if (stride > MAX_SPARSE_ENTRY_BYTES) {
      throw std::length_error("inline facet entry exceeds MemPool chunk size");
    }
    if (stats != nullptr) {
      stats->entryStride.store(stride, std::memory_order_relaxed);
    }
  }

  void initialize(int64_t expectedValues, bool forceDense,
                  bool forceSparse) {
    if (rep != Rep::UNINITIALIZED) return;
    assert(!(forceDense && forceSparse));
    expectedValues = std::max<int64_t>(expectedValues, 0);
    size_t expectedTouched =
        (size_t)std::min<int64_t>(expectedValues, keySpaceSize);
    bool denseSizeValid = keySpaceSize >= 0 && stride != 0
        && (size_t)keySpaceSize <= std::numeric_limits<size_t>::max() / stride;
    size_t denseBytes = denseSizeValid ? (size_t)keySpaceSize * stride : 0;
    bool denseFitsCap = denseSizeValid
        && denseBytes <= DENSE_ENTRY_BYTES_CAP;
    int64_t quarterKeys = keySpaceSize / 4 + (keySpaceSize % 4 != 0);
    bool likelyDense = keySpaceSize <= DENSE_SMALL_KEYS
        || expectedValues >= quarterKeys;
    bool wantDense = std::is_same_v<Key, int64_t> && !forceSparse
        && (forceDense || (denseFitsCap && likelyDense));
    if (wantDense && keySpaceSize > 0) {
      if (denseSizeValid && tryInitializeDense(denseBytes, expectedTouched)) {
        rep = Rep::DENSE;
        if (stats != nullptr) {
          stats->denseTables.fetch_add(1, std::memory_order_relaxed);
        }
        return;
      }
      if (stats != nullptr) {
        stats->denseFallbacks.fetch_add(1, std::memory_order_relaxed);
      }
    }
    selectSparseRep();
  }

  // Resolve once when many documents share a key. The caller must touch a
  // new entry before resolving it again; zero marks uninitialized metric state.
  char* resolveEntry(KeyArg key) {
    assert(rep != Rep::UNINITIALIZED);
    char* entry = findEntry(key);
    if (entry == nullptr) {
      entry = firstTouch(key);
      storeUnaligned<int64_t>(entry, 0);
    }
    return entry;
  }

  void touchEntry(char* entry, int32_t docid) {
    if (loadUnaligned<int64_t>(entry) == 0) insertEntry(entry, docid);
    else updateEntry(entry, docid);
  }

  // The per-document path: one probe decides insert versus update, with no
  // zero-count store or reload in between. Deliberately one out-of-line
  // function with its helpers folded in: the column walks that call it are
  // instantiated per domain and column shape, and inlining add() into those
  // large bodies leaves the inliner no budget to fold the devirtualized
  // calculator update in here, turning it into a virtual call per document.
  void LUXIR_NOINLINE add(KeyArg key, int32_t docid) {
    assert(rep != Rep::UNINITIALIZED);
    char* entry = findEntry(key);
    if (entry == nullptr) {
      insertEntry(firstTouch(key), docid);
    } else {
      updateEntry(entry, docid);
    }
  }

  // Whether addKeyedBatch and addRun apply: an initialized table whose
  // calculators all take keyed batches.
  bool acceptsKeyedBatches() const {
    if constexpr (!std::is_same_v<Key, int64_t> || Payload::BYTES != 0) {
      return false;
    } else {
      return rep != Rep::UNINITIALIZED && !disableKeyedInlineBatchesForTests
          && std::ranges::all_of(calcs, [](auto* calc) {
               return calc->acceptsKeyedBatches();
             });
    }
  }

  void initCalcStates(char* entry) {
    char* ptr = entry + HEADER_BYTES;
    for (size_t c = 0; c < calcs.size(); c++) {
      calcs[c]->initEntry(ptr);
      ptr += calcEntryBytes[c];
    }
  }

  LUXIR_NOINLINE void firstKeyedTouch(int64_t key, char* entry) {
    ensureTouchedCapacity();
    touchedKeys.push_back(key);
    initCalcStates(entry);
  }

  // The entry of `key` for a keyed batch, created with initialized calculator
  // states and a zero count when absent.
  char* keyedEntry(int64_t key) {
    if (rep == Rep::DENSE) {
      assert(key >= 0 && key < keySpaceSize);
      char* entry = denseEntryForIndex((size_t)key);
      if (loadUnaligned<int64_t>(entry) == 0) firstKeyedTouch(key, entry);
      return entry;
    }
    auto found = sparseEntries.find(key);
    if (found != sparseEntries.end()) return found->second;
    char* entry = sparseFirstTouch(key);
    storeUnaligned<int64_t>(entry, 0);
    initCalcStates(entry);
    return entry;
  }

  // The counts of a batch mostly of one key; false, with nothing counted, for
  // any other. Out of line, so that its positions stay off the frame of the
  // batches that do not need them.
  LUXIR_NOINLINE bool addMajorityCounts(std::span<const int64_t> keys, size_t changes) {
    MajorityKey majority;
    if (!majority.find(keys, changes)) return false;
    auto count = [&](int64_t key, size_t added) {
      char* entry = keyedEntry(key);
      storeUnaligned<int64_t>(entry, loadUnaligned<int64_t>(entry) + (int64_t)added);
    };
    count(majority.key, keys.size() - majority.others().size());
    for (uint16_t other : majority.others()) count(keys[other], 1);
    return true;
  }

  // add(keys[i], docs[i]) for every i, in doc order (at most
  // InlineColumnBatch::MAX_DOCS): entry counts first, then one batch per
  // calculator instead of a call per document, every column it reads decoded
  // once for all of them. A caller that knows where the runs of equal keys
  // end passes `runEnds`, the last of them keys.size().
  void addKeyedBatch(std::span<const int64_t> keys, std::span<const int32_t> docs,
                     std::span<const uint16_t> runEnds = {}) {
    assert(acceptsKeyedBatches());
    assert(keys.size() == docs.size());
    columns.start(keys, docs);
    if (rep == Rep::SPARSE) {
      addSparseBatch(keys);
    } else {
      // Locals, not members: the unaligned entry stores below may alias any
      // member, which would otherwise be reloaded for every document.
      char* base = denseEntries.data();
      size_t entryStride = stride;
      // One update per run of equal keys when runs are long, or for the key
      // most of the batch shares, else one per document (a run-detection
      // branch mispredicts on interleaved keys).
      size_t n = keys.size();
      size_t changes = 0;
      if (runEnds.empty()) {
        for (size_t i = 1; i < n; i++) changes += keys[i] != keys[i - 1];
      }
      bool runs = 4 * changes < n;
      auto countDocs = [&](int64_t key, size_t added) LUXIR_INLINE {
        assert(key >= 0 && key < keySpaceSize);
        char* entry = base + (size_t)key * entryStride;
        int64_t count = loadUnaligned<int64_t>(entry);
        if (count == 0) [[unlikely]] firstKeyedTouch(key, entry);
        storeUnaligned<int64_t>(entry, count + (int64_t)added);
      };
      size_t i = 0;
      for (uint16_t end : runEnds) {
        countDocs(keys[i], end - i);
        i = end;
      }
      if (runEnds.empty() && MajorityKey::possible(n, changes) && addMajorityCounts(keys, changes)) i = n;
      while (i < n) {
        int64_t key = keys[i];
        size_t j = i + 1;
        if (runs) {
          while (j < n && keys[j] == key) j++;
        }
        countDocs(key, j - i);
        i = j;
      }
      char* states = denseEntries.data() + HEADER_BYTES;
      for (size_t c = 0; c < calcs.size(); c++) {
        calcs[c]->updateKeyedBatch(states, stride, keys, columns);
        states += calcEntryBytes[c];
      }
    }
    if (stats != nullptr) {
      stats->keyedBatches.fetch_add(1, std::memory_order_relaxed);
    }
  }

  // Sparse entries: one lookup per run of equal keys, then each calculator
  // folds the batch through the resolved entries.
  LUXIR_NOINLINE void addSparseBatch(std::span<const int64_t> keys) {
    std::array<char*, InlineColumnBatch::MAX_DOCS> entries;
    size_t n = keys.size();
    char* entry = nullptr;
    for (size_t i = 0; i < n;) {
      int64_t key = keys[i];
      size_t j = i + 1;
      while (j < n && keys[j] == key) j++;
      entry = keyedEntry(key);
      storeUnaligned<int64_t>(entry, loadUnaligned<int64_t>(entry) + (int64_t)(j - i));
      for (; i < j; i++) entries[i] = entry;
    }
    size_t offset = HEADER_BYTES;
    for (size_t c = 0; c < calcs.size(); c++) {
      calcs[c]->updateEntryBatch(std::span<char* const>(entries.data(), n), offset, columns);
      offset += calcEntryBytes[c];
    }
  }

  // add(key, docs[i]) for every i, in doc order (at most
  // InlineColumnBatch::MAX_DOCS): a run of docs that all share one key.
  void addRun(int64_t key, std::span<const int32_t> docs) {
    assert(acceptsKeyedBatches());
    if (docs.empty()) return;
    columns.start({}, docs);
    char* entry = keyedEntry(key);
    storeUnaligned<int64_t>(entry, loadUnaligned<int64_t>(entry) + (int64_t)docs.size());
    char* ptr = entry + HEADER_BYTES;
    for (size_t c = 0; c < calcs.size(); c++) {
      calcs[c]->updateRun(ptr, columns);
      ptr += calcEntryBytes[c];
    }
    if (stats != nullptr) {
      stats->keyedBatches.fetch_add(1, std::memory_order_relaxed);
    }
  }

  template <typename RemapKey>
  void merge(KeyedAggregateTable& other, RemapKey&& remapKey) {
    assert(rep != Rep::UNINITIALIZED || other.empty());
    if (rep == Rep::DENSE && !other.empty() && stats != nullptr) {
      stats->denseMerges.fetch_add(1, std::memory_order_relaxed);
      if (!other.dense()) {
        stats->mixedMerges.fetch_add(1, std::memory_order_relaxed);
      }
    }
    // Reserve for the union first: other's sparse iteration order is this
    // table's probe order, and inserting it into a table that grows during
    // the loop builds long overflow runs (IntFacetReq::MergeableIntFacet).
    if (rep == Rep::SPARSE) sparseEntries.reserve(sparseEntries.size() + other.size());
    other.forEachEntry([&](KeyArg key, char* from) {
      decltype(auto) targetKey = remapKey(key);
      char* target = findEntry(targetKey);
      if (target == nullptr) {
        target = firstTouch(targetKey);
        mergeNewEntry(target, from, other);
      } else {
        mergeEntry(target, from, other);
      }
    });
  }

  void merge(KeyedAggregateTable& other) {
    merge(other, [](KeyArg key) -> KeyArg { return key; });
  }

  // Finalizes every entry in forEachEntry order. With `emptySlot`, one more
  // slot, size(), holds the values of a bucket no document reached, which
  // every zero-count bucket shares.
  void finalize(bool emptySlot = false) {
    for (auto* calc : calcs) calc->beginFinalize(size() + (emptySlot ? 1 : 0));
    forEachEntry([&](KeyArg key, char* entry) {
      unused(key);
      int64_t count = loadUnaligned<int64_t>(entry);
      char* ptr = entry + HEADER_BYTES;
      for (size_t i = 0; i < calcs.size(); i++) {
        calcs[i]->finalize(ptr, count);
        ptr += calcEntryBytes[i];
      }
    });
    if (emptySlot) {
      for (auto* calc : calcs) calc->finalizeEmpty();
    }
  }

  bool contains(KeyArg key) {
    return rep != Rep::UNINITIALIZED && findEntry(key) != nullptr;
  }

  template<typename Accept>
  void forEachEntry(Accept&& accept) {
    if constexpr (std::is_same_v<Key, int64_t>) if (rep == Rep::DENSE) {
      for (int64_t key : touchedKeys) {
        size_t index = (size_t)key;
        accept(key, denseEntries.data() + index * stride);
      }
      return;
    }
    for (auto& [key, entry] : sparseEntries) accept(key, entry);
  }

  size_t size() const {
    return rep == Rep::SPARSE ? sparseEntries.size() : touchedKeys.size();
  }
  bool empty() const { return size() == 0; }
  bool dense() const { return rep == Rep::DENSE; }
};

using FacetEntryTable = KeyedAggregateTable<>;

}
