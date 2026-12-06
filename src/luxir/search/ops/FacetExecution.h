// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "SearchOp.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/OrdMap.h"
#include "luxir/search/SearchOverrides.h"

namespace luxir {

// These identities coincide for an ordinary top-N result, but are distinct in
// the execution model. Owner slots are reusable counter routes; output slots
// are positions in a materialized response; bucket ids are local to the
// reader/ordinal epoch.
struct FacetBucketId {
  int64_t value;
};

struct FacetOwnerSlot {
  int32_t value;
};

struct FacetOutputSlot {
  int32_t value;
};

enum class FacetBucketFlags : uint8_t {
  NONE = 0,
  PINNED = 1 << 0
};

enum class FacetFeedKind : uint8_t {
  BUCKET_DOMAINS,
  STRING_COLUMN_REPLAY
};

template <typename Key>
struct SelectedFacetBucket {
  // Borrowed keys are valid because post-selection execution is synchronous.
  // An asynchronous executor must own or otherwise pin them.
  Key key;
  std::optional<FacetBucketId> id;
  int64_t count;
  FacetOwnerSlot owner;
  FacetOutputSlot output;
  FacetBucketFlags flags = FacetBucketFlags::NONE;
};

// One concrete parent source offered to result children. The selected bucket
// ids are global ordinals for this OrdMap epoch; domains are the parent's
// incoming domains and remain pinned for synchronous binding execution.
struct StringFacetColumnSource {
  IndexReader::FieldSegments segInfos;
  const OrdMap& ordMap;
  std::span<const DomainHandle> domains;
  std::span<const SelectedFacetBucket<std::string_view>> buckets;
};

struct FacetChildContext {
  SearchOp::Calculator& parent;
  const StringFacetColumnSource* stringColumn = nullptr;
};

// Child-owned executable binding. The virtual call is at the whole binding
// boundary; concrete implementations own every per-document loop.
class FacetChildExecutor {
public:
  virtual FacetFeedKind feedKind() const = 0;
  // A true result is a measured dominance rule, not merely capability. AUTO
  // may select the binding without a cost race; false keeps the baseline.
  virtual bool dominatesBucketDomains() const { return false; }
  virtual void execute() = 0;
  virtual ~FacetChildExecutor() = default;
};

// A producer delivers one segment's domain for every bucket of a block, each
// exactly once, as feed(index in block, domain). Granularity is the
// producer's: an independent producer materializes, feeds and drops one domain
// at a time; a joint column producer builds byte-bounded chunks
// (feedFacetBucketDomainChunks) and hands each domain over as it feeds it.
using FacetBucketFeed = std::function_ref<void(size_t, DomainHandle)>;

// How a parent produces one segment's bucket domains for a block. A joint
// producer builds a chunk's domains in one column pass, so every block repeats
// that pass; an independent producer builds each domain on its own.
enum class FacetBucketProducer : uint8_t {
  INDEPENDENT,
  JOINT
};

// A producer and the concurrent calls it supports (FacetBucketConcurrency).
// A bare producer kind is called serially.
struct FacetBucketProducerSpec {
  FacetBucketProducer kind;
  FacetBucketConcurrency concurrency = FacetBucketConcurrency::SERIAL;

  FacetBucketProducerSpec(FacetBucketProducer kind,
      FacetBucketConcurrency concurrency = FacetBucketConcurrency::SERIAL)
      : kind(kind), concurrency(concurrency) {}
};

// Joint producers build every domain of a chunk in one column pass, so a
// chunk's builders are alive together. Chunks are bounded by worst-case
// builder bytes; a block wider than the budget rescans the column per chunk.
// A parallel block's tasks share this budget: their in-flight domains and
// builders together stay within it.
inline constexpr size_t FACET_BUCKET_DOMAIN_BYTES = 64 * 1024 * 1024;

// Worst-case bytes of one bucket domain of a segment: its builder's bitset.
inline size_t facetBucketDomainBytes(int32_t maxDoc) {
  constexpr size_t BUILDER_FIXED_BYTES = 128;
  return (size_t)(((uint64_t)maxDoc + 63) / 64) * 8 + BUILDER_FIXED_BYTES;
}

// Set by a parallel bucket task for the producer calls it makes on its own
// thread: the task's share of the joint builder budget.
class FacetBucketTaskScope {
  inline static thread_local FacetBucketTaskScope* current = nullptr;
  FacetBucketTaskScope* previous;

public:
  size_t domainBytes;

  explicit FacetBucketTaskScope(size_t domainBytes)
      : previous(std::exchange(current, this)), domainBytes(domainBytes) {}
  FacetBucketTaskScope(const FacetBucketTaskScope&) = delete;
  FacetBucketTaskScope& operator=(const FacetBucketTaskScope&) = delete;
  ~FacetBucketTaskScope() { current = previous; }

  static FacetBucketTaskScope* active() { return current; }
};

// Block bindings, then feed each segment's bucket domains to that bucket's
// children. A bucket's bindings open at its first feed and close after its
// last, so whatever a completed child holds does not accumulate across the
// block.
//
// The block width trades per-bucket locality for per-segment sharing. A
// segment pass cycles through the state of every binding in the block, while
// each extra block repeats the segment work its buckets share: a joint
// producer's column pass, and the per-segment query state children release
// after each segment (multiterm expansions). With shared work, only the
// binding byte budget bounds a block. Without it, the block keeps its
// bindings' state within CACHE_BYTES, so a heavy child (a nested facet's
// counts) runs a bucket at a time and keeps its state hot across segments.
class FacetBucketBlockExecutor {
public:
  static constexpr size_t BINDING_BYTES = 64 * 1024 * 1024;
  // A share of a 1 MiB L2: a segment pass also touches the bucket's domain
  // and the child's column and ord-map decoding.
  static constexpr size_t CACHE_BYTES = 256 * 1024;

  struct InputDomainBytes { size_t largestSegment = 0; size_t wholeReader = 0; };
  // Conservative retained-domain bound, shared by structural routing and
  // child plans that keep their input domains for result-stage execution.
  static InputDomainBytes inputDomainBytes(IndexReader& reader);

  struct StructuralRoute {
    bool scopeNeeded = false;
    bool overrides = false;
    bool selectionPath = false;
    bool wholeReaderPrefixes = false;
    bool complete = false;
    bool needInherited = false;
    size_t retainedBytesPerBucket = 0;
    const StructuralConstraint* ancestor = nullptr;
    std::vector<BucketDomainPlan*> plans;

    StructuralRoute(SearchOp::Calculator& parent, std::span<SearchOp* const> children,
                    IndexReader& reader, bool hasSelection);
  };

  using Bindings = std::span<std::unique_ptr<SearchOp::Calculator>>;
  using Feed = std::function_ref<void(size_t, DomainHandle)>;
  using BucketSource = std::function_ref<void(size_t, Feed)>;
  using BucketAction = std::function_ref<void(size_t)>;

  static void executeComplete(SearchOp::Calculator& parent,
      std::span<SearchOp* const> children, IndexReader& reader, size_t blockSize,
      std::span<BucketDomainPlan* const> plans, Bindings bindings, bool needInherited,
      BucketAction open, BucketAction close, BucketSource bucketDomains);
  static void deliverStructural(SearchOp::Calculator& parent,
      std::span<SearchOp* const> children, IndexReader& reader, int32_t segnum,
      Bindings bindings, const DomainHandle& domain);

  template <typename Key, typename DomainSource, typename IdentitySource = std::nullptr_t,
            typename SelectionSource = std::nullptr_t>
  static void execute(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> buckets,
      IndexReader& reader, FacetBucketProducerSpec producer,
      DomainSource&& bucketDomains, size_t bindingStateBytes,
      std::span<const DomainHandle> input = {}, IdentitySource&& identityDomains = nullptr,
      SelectionSource&& selection = nullptr) {
    if (children.empty() || buckets.empty()) return;
    bool structural = parent.structuralConstraint() != nullptr
        || std::ranges::any_of(children, [](auto* child) {
          return child->bucketDomain != nullptr || child->needsStructuralScope;
        });
    if (structural) executeRoute<true>(parent, children, buckets, reader, producer,
        bucketDomains, bindingStateBytes, input, identityDomains, selection);
    else executeRoute<false>(parent, children, buckets, reader, producer,
        bucketDomains, bindingStateBytes, input, identityDomains, selection);
  }

  // A parallel task should carry at least this much estimated child work
  // (document visits, tens of microseconds), so small blocks keep the
  // serial loop.
  static constexpr uint64_t TASK_WORK = 1 << 14;
  // Bucket ranges per worker when a range repeats no column pass: smaller
  // ranges balance skewed buckets.
  static constexpr size_t TASKS_PER_THREAD = 4;

  // Feeds one non-structural block over the request's task group. Every
  // binding opens before the fan-out and closes after the join.
  //  - BUCKETS: a task per contiguous bucket range, chunked by estimated
  //    work. It feeds its bindings every segment in order, as the serial
  //    loop does, so each binding sees the serial sequence of calls and
  //    keeps one accumulator. A joint producer repeats its column pass per
  //    range, so ranges are limited to one per worker.
  //  - SEGMENTS: a task per segment (or per group of segments) feeds the
  //    whole block in bucket order and holds that segment's state like a
  //    serial segment pass. A binding's merger keeps an accumulator per
  //    concurrent task; block sizing accounts for that.
  // The tasks' in-flight domains (one at a time, or a joint chunk) share
  // FACET_BUCKET_DOMAIN_BYTES and half of the request's memory left after
  // the block's binding state, and are charged to the request until the
  // join. Returns false, having done nothing, when the work or the budget
  // does not support two tasks.
  template <typename Key, typename DomainSource>
  static bool executeParallelBlock(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> block, IndexReader& reader,
      std::span<const DomainHandle> input, FacetBucketProducer producer,
      FacetBucketConcurrency route, size_t width, size_t blockStateBytes, FanoutScope& requestScope,
      Bindings bindings, BucketAction open, BucketAction close, DomainSource& bucketDomains) {
    auto segments = reader.segments();
    bool byBuckets = route == FacetBucketConcurrency::BUCKETS;
    bool joint = producer == FacetBucketProducer::JOINT;
    auto* stats = facetBucketFanoutStatsForTests;
    uint64_t blockWork = 0;
    for (const auto& bucket : block) blockWork += (uint64_t)std::max<int64_t>(1, bucket.count);
    blockWork = saturatingMultiply(blockWork, children.size());
    uint64_t taskWork = forcedFacetBucketTaskWork != 0 ? forcedFacetBucketTaskWork : TASK_WORK;
    size_t units = byBuckets ? block.size() : segments.size();
    size_t tasks = (size_t)std::min<uint64_t>(units, blockWork / taskWork);
    if (byBuckets) tasks = std::min(tasks, joint ? width : width * TASKS_PER_THREAD);
    if (tasks < 2) return false;

    // Concurrent tasks hold a domain each at least. Without room for two,
    // the block runs serially, as it would with no task group. The request
    // keeps room for the block's estimated binding state.
    auto& tracker = parent.getOp().req.memoryTracker;
    size_t domainBytes = 0;
    for (auto& segment : segments) {
      domainBytes = std::max(domainBytes, facetBucketDomainBytes(segment.maxDoc()));
    }
    size_t budget = forcedFacetBucketParallelBytes != 0
        ? forcedFacetBucketParallelBytes : FACET_BUCKET_DOMAIN_BYTES;
    if (tracker.ceiling() != 0) {
      size_t remaining = tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes());
      budget = std::min(budget, (remaining - std::min(remaining, blockStateBytes)) / 2);
    }
    size_t cap = budget / domainBytes;
    // A joint producer shares one column pass per segment across a chunk.
    // Its tasks must each fit their buckets in one chunk of their share, or
    // they would repeat passes the serial loop makes once: a bucket range
    // task holds about block / tasks buckets, a segment task the block.
    if (joint) {
      size_t jointBytes = saturatingMultiply(block.size(), domainBytes);
      cap = byBuckets ? (jointBytes <= budget ? cap : 0) : std::min(cap, budget / jointBytes);
    }
    if (cap < width) tasks = std::min(tasks, cap);
    if (tasks < 2) {
      if (stats) stats->overBudget.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    size_t concurrent = std::min(tasks, width);

    // Partition the units into tasks of similar estimated work: contiguous
    // bucket ranges, or segment groups by largest-first assignment.
    std::vector<uint64_t> unitWork(units);
    for (size_t i = 0; i < units; i++) {
      unitWork[i] = byBuckets ? (uint64_t)std::max<int64_t>(1, block[i].count)
          : std::max<uint64_t>(1, fanoutDomainUnits(segments[i],
                input.empty() ? DomainHandle() : input[i]));
    }
    std::vector<size_t> taskBegin, order;
    std::vector<uint64_t> sizes(tasks);
    size_t widest = 0;
    if (byBuckets) {
      uint64_t total = 0;
      for (uint64_t w : unitWork) total += w;
      taskBegin.push_back(0);
      uint64_t sum = 0;
      for (size_t i = 0; i < units && taskBegin.size() < tasks; i++) {
        sum += unitWork[i];
        // The tasks still to start need a bucket each.
        size_t left = units - i - 1, needed = tasks - taskBegin.size();
        if (left >= needed && (left == needed
            || (unsigned __int128)sum * tasks >= (unsigned __int128)total * taskBegin.size())) {
          taskBegin.push_back(i + 1);
        }
      }
      taskBegin.push_back(units);
      tasks = taskBegin.size() - 1;
      for (size_t t = 0; t < tasks; t++) {
        widest = std::max(widest, taskBegin[t + 1] - taskBegin[t]);
        for (size_t i = taskBegin[t]; i < taskBegin[t + 1]; i++) sizes[t] += unitWork[i];
      }
    } else {
      // order lists each task's segments contiguously, ascending within it.
      std::vector<size_t> bySize(units), owner(units);
      for (size_t i = 0; i < units; i++) bySize[i] = i;
      std::ranges::stable_sort(bySize, [&](size_t a, size_t b) { return unitWork[a] > unitWork[b]; });
      for (size_t i : bySize) {
        size_t t = (size_t)(std::ranges::min_element(sizes) - sizes.begin());
        owner[i] = t;
        sizes[t] += unitWork[i];
      }
      for (size_t t = 0; t < tasks; t++) {
        taskBegin.push_back(order.size());
        for (size_t i = 0; i < units; i++) if (owner[i] == t) order.push_back(i);
      }
      taskBegin.push_back(order.size());
      widest = block.size();
    }
    concurrent = std::min(tasks, width);

    // A joint producer's chunk is this task's share of the budget, priced at
    // a bitset per bucket; any other producer holds one domain at a time. A
    // builder grows a doc array before it promotes to a bitset, and a bucket
    // holds at most its count in any segment, so the charge prices each
    // bucket at the smaller of the two, over the task's widest range.
    size_t taskBytes = domainBytes;
    if (joint) {
      size_t chunk = std::max<size_t>(1, budget / concurrent / domainBytes);
      taskBytes = std::min(widest, chunk) * domainBytes;
    }
    auto bucketBytes = [&](const SelectedFacetBucket<Key>& bucket) {
      return std::min(domainBytes, saturatingAdd(
          saturatingMultiply((size_t)std::max<int64_t>(0, bucket.count), 8), 128));
    };
    size_t chargedBytes = 0;
    for (size_t t = 0; t < tasks; t++) {
      auto range = byBuckets ? block.subspan(taskBegin[t], taskBegin[t + 1] - taskBegin[t]) : block;
      size_t bytes = 0;
      for (const auto& bucket : range) {
        bytes = joint ? saturatingAdd(bytes, bucketBytes(bucket)) : std::max(bytes, bucketBytes(bucket));
      }
      chargedBytes = std::max(chargedBytes, std::min(taskBytes, bytes));
      if (!byBuckets) break;
    }
    size_t reserved = saturatingMultiply(chargedBytes, concurrent);
    if (!tracker.tryCharge(reserved)) {
      if (stats) stats->overBudget.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (stats) {
      (byBuckets ? stats->buckets : stats->segments).fetch_add(1, std::memory_order_relaxed);
      stats->reservedBytes.fetch_add(reserved, std::memory_order_relaxed);
    }

    auto deliver = [&](size_t bucket, size_t segnum, DomainHandle domain) {
      assert(domain.isDeliverable());
      domain = canonicalLiveDomain(std::move(domain));
      for (size_t child = 0; child < children.size(); child++) {
        bindings[bucket * children.size() + child]->accept(nullptr, (int32_t)segnum, domain);
      }
    };
    for (size_t bucket = 0; bucket < block.size(); bucket++) open(bucket);
    {
      auto unreserve = scope_guard([&]() noexcept { tracker.release(reserved); });
      // Bucket tasks share segments: only the coordinator changes their
      // retention, around the fan-out.
      std::optional<SearchOp::SegmentStateRetention> retain;
      if (byBuckets) retain.emplace(children, segments);
      // Declared last: an exception joins the published tasks before
      // anything they borrow is destroyed.
      FanoutScope scope = requestScope.child();
      task_group_fanout(&scope, tasks, FanoutKind::EXHAUSTIVE,
          [&](size_t t) { return FanoutSize{sizes[t], 0}; },
          [&](size_t t) {
            return [&, t] {
              FacetBucketTaskScope task(taskBytes);
              if (byBuckets) {
                size_t begin = taskBegin[t];
                auto range = block.subspan(begin, taskBegin[t + 1] - begin);
                for (size_t segnum = 0; segnum < segments.size() && !scope.canceled(); segnum++) {
                  [[maybe_unused]] size_t fed = 0;
                  bucketDomains(segnum, range, FacetBucketFeed([&](size_t bucket, DomainHandle domain) {
                    assert(bucket == fed++);
                    deliver(begin + bucket, segnum, std::move(domain));
                  }));
                  assert(fed == range.size());
                }
                return;
              }
              for (size_t k = taskBegin[t]; k < taskBegin[t + 1] && !scope.canceled(); k++) {
                size_t segnum = order[k];
                auto release = scope_guard([&]() noexcept {
                  for (auto& binding : bindings) binding->releaseSegmentState(segments[segnum]);
                });
                SearchOp::SegmentStateRetention retainSegment(children, segments.subspan(segnum, 1));
                [[maybe_unused]] size_t fed = 0;
                bucketDomains(segnum, block, FacetBucketFeed([&](size_t bucket, DomainHandle domain) {
                  assert(bucket == fed++);
                  deliver(bucket, segnum, std::move(domain));
                }));
                assert(fed == block.size());
              }
            };
          });
      scope.join();
    }
    for (size_t bucket = 0; bucket < block.size(); bucket++) close(bucket);
    return true;
  }

  template <bool Structural, typename Key, typename DomainSource, typename IdentitySource,
            typename SelectionSource>
  static void executeRoute(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> buckets,
      IndexReader& reader, FacetBucketProducerSpec producerSpec,
      DomainSource&& bucketDomains, size_t bindingStateBytes,
      std::span<const DomainHandle> input, IdentitySource&& identityDomains,
      SelectionSource&& selection) {
    if (children.empty() || buckets.empty()) return;
    FacetBucketProducer producer = producerSpec.kind;
    size_t residentBytesPerBucket = 0;
    bool sharedSegmentWork = producer == FacetBucketProducer::JOINT;
    bool adaptive = false;
    for (SearchOp* child : children) {
      adaptive = adaptive || child->facetBucketGrows();
      residentBytesPerBucket = saturatingAdd(
          residentBytesPerBucket, child->facetBucketResidentBytes());
      sharedSegmentWork = sharedSegmentWork
          || child->facetBucketSharesSegmentState();
    }
    auto segments = reader.segments();
    bool scopeNeeded = false;
    bool wholeReaderPrefixes = false, complete = false, needInherited = false;
    const StructuralConstraint* ancestor = nullptr;
    auto selectionAt = [&](const auto& bucket) -> Query::Weight* {
      if constexpr (std::is_same_v<std::remove_reference_t<SelectionSource>, std::nullptr_t>) return nullptr;
      else return selection(bucket);
    };
    auto routing = [&] {
      if constexpr (Structural) {
        bool hasSelection = (parent.structuralConstraint() && parent.structuralConstraint()->hasSelection())
            || std::ranges::any_of(buckets, [&](const auto& bucket) {
              return selectionAt(bucket) != nullptr;
            });
        return StructuralRoute(parent, children, reader, hasSelection);
      } else return nullptr;
    }();
    if constexpr (Structural) {
      scopeNeeded = routing.scopeNeeded;
      wholeReaderPrefixes = routing.wholeReaderPrefixes;
      complete = routing.complete;
      needInherited = routing.needInherited;
      ancestor = routing.ancestor;
      residentBytesPerBucket = saturatingAdd(residentBytesPerBucket, routing.retainedBytesPerBucket);
    }
    // Non-structural blocks may fan out over the request's task group, by
    // the route every child and the producer allow (see
    // executeParallelBlock). Structural blocks stay serial: their bindings
    // share prefix producers and plan sources across segments.
    FanoutScope* requestScope = nullptr;
    auto route = FacetBucketConcurrency::SERIAL;
    size_t width = 1;
    if constexpr (!Structural) {
      requestScope = parent.getOp().req.tg;
      if (requestScope != nullptr && fanoutCallerStartsAtBack(requestScope)
          && forcedFacetBucketFanout != FacetBucketFanout::SERIAL) {
        auto allowed = producerSpec.concurrency;
        for (SearchOp* child : children) allowed = allowed & child->facetBucketConcurrency();
        auto* arena = requestScope->getArena();
        width = (size_t)computeWidth(arena != nullptr
            ? arena->max_concurrency() : oneapi::tbb::this_task_arena::max_concurrency());
        if (width > 1) {
          route = allows(allowed, FacetBucketConcurrency::BUCKETS) ? FacetBucketConcurrency::BUCKETS
              : allows(allowed, FacetBucketConcurrency::SEGMENTS) ? FacetBucketConcurrency::SEGMENTS
              : FacetBucketConcurrency::SERIAL;
        }
      }
    }
    // Segment tasks feed a binding concurrently, and its merger keeps an
    // accumulator per concurrent task, so its state counts that many times.
    // A bucket task cycles through its own range's bindings only, so a block
    // of width cache budgets keeps each worker's share of a serial block.
    size_t contributors = route == FacetBucketConcurrency::SEGMENTS
        ? std::max<size_t>(1, std::min(segments.size(), width)) : 1;
    size_t cacheBytes = forcedFacetBucketCacheBytes != 0 ? forcedFacetBucketCacheBytes : CACHE_BYTES;
    if (route == FacetBucketConcurrency::BUCKETS) cacheBytes = saturatingMultiply(cacheBytes, width);
    size_t blockBytes = sharedSegmentWork ? std::max<size_t>(1, bindingStateBytes / contributors)
        : std::min(bindingStateBytes, cacheBytes);
    size_t bindingBlockSize = std::max<size_t>(
        1, blockBytes / std::max<size_t>(1, residentBytesPerBucket));
    size_t observedBytesPerBucket = residentBytesPerBucket;
    auto& tracker = parent.getOp().req.memoryTracker;
    for (size_t blockBegin = 0; blockBegin < buckets.size();) {
      if (adaptive) {
        size_t budget = blockBytes;
        if (tracker.ceiling() != 0) {
          size_t remaining = tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes());
          budget = std::min(budget, remaining / 2);
        }
        // Probe one binding before multiplying an unknown directory by the
        // fan-out. Then use the observed high-water mark directly: joint
        // producers rescan the parent column for each block. The extra factor
        // covers directory relocation overlap, and segment tasks multiply a
        // binding's accumulators.
        bindingBlockSize = blockBegin == 0 ? 1 : std::max<size_t>(1,
            budget / std::max<size_t>(1, saturatingMultiply(observedBytesPerBucket,
                saturatingMultiply(2, contributors))));
      }
      if (forcedFacetBucketBlockBuckets != 0) bindingBlockSize = forcedFacetBucketBlockBuckets;
      if (facetBucketBlockCounter != nullptr) (*facetBucketBlockCounter)++;
      size_t blockSize = std::min(
          bindingBlockSize, buckets.size() - blockBegin);
      auto block = std::span<const SelectedFacetBucket<Key>>(buckets)
                       .subspan(blockBegin, blockSize);
      blockBegin += blockSize;
      // Recoverable identities have their own predicate producer. MEMBERS
      // scheduling and cost rules remain independent of live-doc identity work.
      using Block = decltype(block);
      struct PrefixProducer final : StructuralConstraint::Producer {
        std::remove_reference_t<IdentitySource> source;
        RequestMemResource resource;
        std::pmr::vector<SelectedFacetBucket<Key>> selected;

        PrefixProducer(std::remove_reference_t<IdentitySource>& source, Block block,
                       SearchOp::Calculator& parent, size_t)
            : StructuralConstraint::Producer(parent.getOp().req, parent.getOp().view,
                  parent.structuralConstraint(), block.size()), source(source),
              resource(parent.getOp().req.memoryTracker, "bucket keys", "domain variants"),
              selected(block.begin(), block.end(), &resource) {}

        void produce(size_t segment, size_t begin, size_t count,
                     DomainHandle base, Feed feed) override {
          if constexpr (std::is_same_v<std::remove_reference_t<IdentitySource>, std::nullptr_t>) {
            throw std::logic_error("bucket identity source is required for a reset");
          } else {
            // execute and every child feed are synchronous (tg == nullptr).
            // The closure's borrowed column maps and group page outlive this call.
            source(segment, Block(selected).subspan(begin, count), std::move(base), feed);
          }
        }
      };
      auto prefixes = [&] {
        if constexpr (Structural) return std::unique_ptr<PrefixProducer>{};
        else return nullptr;
      }();
      auto paths = [&] {
        if constexpr (Structural) return std::vector<std::optional<StructuralConstraint>>(blockSize);
        else return nullptr;
      }();
      if constexpr (Structural) if (scopeNeeded) {
        // Own the closure and bucket span. Borrowed key payloads still follow
        // the executor's synchronous result-stage lifetime.
        prefixes = std::make_unique<PrefixProducer>(identityDomains, block, parent, segments.size());
      }
      std::vector<std::unique_ptr<SearchOp::Calculator>> bindings(blockSize * children.size());
      auto open = [&](size_t bucket) {
        assert(block[bucket].output.value >= 0);
        assert(block[bucket].output.value < (int32_t)buckets.size());
        const StructuralConstraint* path = nullptr;
        if constexpr (Structural) if (scopeNeeded) {
          paths[bucket].emplace(StructuralConstraint{
              ancestor, prefixes.get(), bucket, selectionAt(block[bucket])});
          path = &*paths[bucket];
        }
        for (size_t child = 0; child < children.size(); child++) {
          auto& binding = bindings[bucket * children.size() + child];
          assert(binding == nullptr);
          binding.reset(children[child]->createCalculator(&parent,
              block[bucket].output.value, (int64_t)buckets.size(), path));
        }
      };
      auto close = [&](size_t bucket) {
        if (adaptive) {
          size_t bytes = 0;
          for (size_t child = 0; child < children.size(); child++) bytes = saturatingAdd(
              bytes, bindings[bucket * children.size() + child]->facetBucketObservedBytes());
          if constexpr (Structural) bytes = saturatingAdd(bytes, routing.retainedBytesPerBucket);
          observedBytesPerBucket = std::max(observedBytesPerBucket, bytes);
        }
        for (size_t child = 0; child < children.size(); child++) {
          bindings[bucket * children.size() + child].reset();
        }
      };
      if (segments.empty()) {
        std::span<const DomainHandle> noDomains;
        for (size_t bucket = 0; bucket < blockSize; bucket++) {
          open(bucket);
          for (size_t child = 0; child < children.size(); child++) {
            bindings[bucket * children.size() + child]->acceptAll(nullptr, noDomains);
          }
          close(bucket);
        }
        continue;
      }
      if constexpr (Structural) if (complete) {
        auto ordinary = [&](size_t segnum, auto&& deliver, bool retained = false) {
          [[maybe_unused]] size_t fed = 0;
          auto feed = [&](size_t bucket, DomainHandle domain) {
            assert(bucket == fed++);
            assert(bucket < blockSize);
            assert(domain.isDeliverable());
            assert(input.empty() || !input[segnum].get() || domain.get());
            domain = canonicalLiveDomain(std::move(domain));
            if (retained && domain.ownsStorage()
                && (input.empty() || domain.get() != input[segnum].get())) {
              domain = DomainVariantPlan::account(std::move(domain), tracker, "retained bucket inputs");
            }
            deliver(bucket, std::move(domain));
          };
          bucketDomains(segnum, block, FacetBucketFeed(feed));
          assert(fed == blockSize);
        };

        executeComplete(parent, children, reader, blockSize, routing.plans, bindings,
            needInherited, open, close, [&](size_t segment, FacetBucketFeed feed) {
              ordinary(segment, feed, needInherited);
            });
        continue;
      }

      if constexpr (!Structural) {
        if (route != FacetBucketConcurrency::SERIAL
            && executeParallelBlock<Key>(parent, children, block, reader, input,
                producer, route, width, saturatingMultiply(blockSize,
                    saturatingMultiply(observedBytesPerBucket, contributors)), *requestScope, bindings,
                open, close, bucketDomains)) {
          continue;
        }
      }

      for (size_t segnum = 0; segnum < segments.size(); segnum++) {
        bool first = segnum == 0;
        bool last = segnum + 1 == segments.size();
        // Final delivery can synchronously execute all segments of a prepared
        // binding or its result children. Retain those refills across bindings.
        auto retained = last ? segments : segments.subspan(segnum, 1);
        auto release = scope_guard([&]() noexcept {
          for (auto& segment : retained) {
            for (auto& binding : bindings) {
              if (binding != nullptr) binding->releaseSegmentState(segment);
            }
          }
        });
        [[maybe_unused]] auto releasePlans = [&] {
          if constexpr (Structural) {
            return scope_guard([&]() noexcept {
              // Release after this block's last bucket in the segment.
              // Rebuilding next block bounds expansions to one segment.
              for (auto* plan : routing.plans) {
                if (std::ranges::none_of(children, [&](auto* child) {
                      return child->bucketDomain == plan
                          && child->segmentStateRetained(segments[segnum]);
                    })) plan->variants.releaseSegmentState(segments[segnum]);
              }
            });
          } else return nullptr;
        }();
        SearchOp::SegmentStateRetention retain(children, retained);
        [[maybe_unused]] size_t fed = 0;
        auto deliver = [&](size_t bucket, DomainHandle domain) {
          assert(bucket < blockSize);
          assert(domain.isDeliverable());
          domain = canonicalLiveDomain(std::move(domain));
          if (first) open(bucket);
          if constexpr (!Structural) {
            for (size_t child = 0; child < children.size(); child++) {
              bindings[bucket * children.size() + child]
                  ->accept(nullptr, (int32_t)segnum, domain);
            }
          } else {
            deliverStructural(parent, children, reader, (int32_t)segnum,
                std::span(bindings).subspan(bucket * children.size(), children.size()),
                domain);
          }
          if (last) close(bucket);
          fed++;
        };
        bucketDomains(segnum, block, FacetBucketFeed(deliver));
        assert(fed == blockSize);
        if constexpr (Structural) {
          if (prefixes && !wholeReaderPrefixes) prefixes->releaseSegment((int32_t)segnum);
        }
      }
    }
  }
};

template <typename Key, typename BuildChunk>
void feedFacetBucketDomainChunks(
    int32_t maxDoc, std::span<const SelectedFacetBucket<Key>> block,
    size_t domainBytes, FacetBucketFeed feed, BuildChunk&& buildChunk) {
  if (auto* task = FacetBucketTaskScope::active()) domainBytes = std::min(domainBytes, task->domainBytes);
  size_t chunkBuckets = std::max<size_t>(1, domainBytes / facetBucketDomainBytes(maxDoc));
  for (size_t chunkBegin = 0; chunkBegin < block.size();
       chunkBegin += chunkBuckets) {
    auto chunk = block.subspan(
        chunkBegin, std::min(chunkBuckets, block.size() - chunkBegin));
    auto domains = buildChunk(chunk);
    assert(domains.size() == chunk.size());
    for (size_t i = 0; i < chunk.size(); i++) {
      feed(chunkBegin + i, std::move(domains[i]));
    }
  }
}

// Values arrive in document order, but a multi-valued column may route the
// same document to a bucket more than once. Domains contain each document once.
template <typename VisitValues, typename BucketOf>
std::vector<DomainHandle> buildFacetBucketDomains(
    Segment& segment, size_t numBuckets, VisitValues&& visitValues,
    BucketOf&& bucketOf) {
  std::vector<DocSetBuilder> builders;
  builders.reserve(numBuckets);
  for (size_t i = 0; i < numBuckets; i++) builders.emplace_back(segment.maxDoc());
  std::vector<int32_t> lastAdded(numBuckets, -1);
  visitValues([&](int32_t docid, int64_t value) LUXIR_INLINE {
    int32_t bucket = bucketOf(value);
    if (bucket < 0 || lastAdded[(size_t)bucket] == docid) return;
    lastAdded[(size_t)bucket] = docid;
    builders[(size_t)bucket].add(docid);
  });
  std::vector<DomainHandle> domains;
  domains.reserve(numBuckets);
  for (auto& builder : builders) domains.push_back(DomainHandle(builder.build()).scoped(segment));
  return domains;
}

} // namespace luxir
