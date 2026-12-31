// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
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
  STRING_COLUMN_REPLAY,
  NUMERIC_COLUMN_REPLAY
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
  // False when count is not of documents (distinct groups): the bucket may
  // then hold any number of them.
  bool countBoundsDocs = true;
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

// The same for a numeric field facet: a bucket holds the in-domain documents
// with a value of the field's column equal to its key (keys are the
// column's stored values; a pinned value absent from the index holds none).
struct NumericFacetColumnSource {
  IndexReader::FieldSegments segInfos;
  std::span<const DomainHandle> domains;
  std::span<const SelectedFacetBucket<int64_t>> buckets;
};

struct FacetChildContext {
  SearchOp::Calculator& parent;
  const StringFacetColumnSource* stringColumn = nullptr;
  const NumericFacetColumnSource* numericColumn = nullptr;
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
// A parallel block's segment tasks share this budget: their in-flight domains
// and builders together stay within it.
inline constexpr size_t FACET_BUCKET_DOMAIN_BYTES = 64 * 1024 * 1024;
// The in-flight domains of a joint producer's block fed by bucket ranges
// (FacetBucketBlockExecutor::executeJointBlock): the wave being fed and the
// wave being built, reserved from the request before anything is built.
inline constexpr size_t FACET_BUCKET_PARALLEL_DOMAIN_BYTES = 4 * FACET_BUCKET_DOMAIN_BYTES;

// Worst-case bytes of one bucket domain of a segment: its builder's bitset.
inline size_t facetBucketDomainBytes(int32_t maxDoc) {
  constexpr size_t BUILDER_FIXED_BYTES = 128;
  return (size_t)(((uint64_t)maxDoc + 63) / 64) * 8 + BUILDER_FIXED_BYTES;
}

// The same for a selected bucket, which holds at most its count in documents
// unless that counts groups. A builder grows a doc array before it promotes to
// a bitset (domainBytes, the above).
template <typename Key>
size_t facetBucketDomainBytes(size_t domainBytes, const SelectedFacetBucket<Key>& bucket) {
  if (!bucket.countBoundsDocs) return domainBytes;
  return std::min(domainBytes, saturatingAdd(
      saturatingMultiply((size_t)std::max<int64_t>(0, bucket.count), 8), 128));
}

// Set by a parallel bucket task for the producer calls it makes on its own
// thread: the task's share of the joint builder budget. A reserved share was
// charged to the request by the executor, which sized the call's buckets to
// fit it: a producer at its default budget builds them in one chunk, even
// past FACET_BUCKET_DOMAIN_BYTES.
class FacetBucketTaskScope {
  inline static thread_local FacetBucketTaskScope* current = nullptr;
  FacetBucketTaskScope* previous;

public:
  size_t domainBytes;
  bool reserved;

  explicit FacetBucketTaskScope(size_t domainBytes, bool reserved = false)
      : previous(std::exchange(current, this)), domainBytes(domainBytes), reserved(reserved) {}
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
  // The same for tasks that may split a bucket, and the bucket range, in
  // minimum tasks, from which a block is worth splitting.
  static constexpr size_t SPLIT_TASKS_PER_THREAD = 32;
  static constexpr uint64_t SPLIT_WORK = 8;
  // Binding budgets a block may use to feed its segments at once, as its
  // domains may use FACET_BUCKET_PARALLEL_DOMAIN_BYTES. The estimate is the
  // worst case: every state of every segment held until the first one merges.
  static constexpr size_t PARALLEL_STATE_FACTOR =
      FACET_BUCKET_PARALLEL_DOMAIN_BYTES / FACET_BUCKET_DOMAIN_BYTES;
  // Room per concurrent state of a growing child before its probe block has
  // measured one: a large cardinality sketch or exact set.
  static constexpr size_t PROBE_STATE_BYTES = 1024 * 1024;

  // Feeds one non-structural block over the request's task group. Every
  // binding opens before the fan-out and closes after the join.
  //  - BUCKETS, an independent producer: a task per contiguous bucket range,
  //    chunked by estimated work. It feeds its bindings every segment in
  //    order, as the serial loop does, so each binding sees the serial
  //    sequence of calls and keeps one accumulator. With splitBuckets (the
  //    children and the producer take segments at once too) a task is a run of
  //    buckets in one segment instead. Those are finer: a large bucket does not
  //    set the block's time, and an adaptive fan-out, which publishes nothing
  //    before its caller's first task ends, starts early. (A joint producer's
  //    ranges would each repeat its column pass: executeJointBlock.)
  //  - SEGMENTS: a task per segment (or per group of segments) feeds the
  //    whole block in bucket order and holds that segment's state like a
  //    serial segment pass. A binding's merger keeps an accumulator per
  //    concurrent task; block sizing accounts for that.
  // The tasks' in-flight domains (one at a time, or a joint chunk) share
  // FACET_BUCKET_DOMAIN_BYTES (FACET_BUCKET_PARALLEL_DOMAIN_BYTES for a joint
  // producer, whose tasks each hold up to a serial chunk) and half of the request's memory left after
  // the block's binding state, and are charged to the request until the
  // join. Returns false, having done nothing, when the work or the budget
  // does not support two tasks.
  template <typename Key, typename DomainSource>
  static bool executeParallelBlock(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> block, IndexReader& reader,
      std::span<const DomainHandle> input, FacetBucketProducer producer,
      FacetBucketConcurrency route, bool splitBuckets, size_t width, size_t blockStateBytes, FanoutScope& requestScope,
      Bindings bindings, BucketAction open, BucketAction close, DomainSource& bucketDomains) {
    auto segments = reader.segments();
    bool byBuckets = route == FacetBucketConcurrency::BUCKETS;
    bool joint = producer == FacetBucketProducer::JOINT;
    assert(!(joint && byBuckets));
    auto* stats = facetBucketFanoutStatsForTests;
    uint64_t blockWork = 0;
    for (const auto& bucket : block) blockWork += (uint64_t)std::max<int64_t>(1, bucket.count);
    blockWork = saturatingMultiply(blockWork, children.size());
    uint64_t taskWork = forcedFacetBucketTaskWork != 0 ? forcedFacetBucketTaskWork : TASK_WORK;
    // A BUCKETS unit is a bucket, or with splitBuckets a bucket of a segment,
    // in segment order.
    // Not for a small block: its bucket ranges are short already, and
    // splitting them only adds states to merge.
    splitBuckets = splitBuckets && byBuckets
        && blockWork / (width * TASKS_PER_THREAD) >= saturatingMultiply(SPLIT_WORK, taskWork);
    size_t units = !byBuckets ? segments.size()
        : splitBuckets ? saturatingMultiply(segments.size(), block.size()) : block.size();
    size_t tasks = (size_t)std::min<uint64_t>(units, blockWork / taskWork);
    if (byBuckets) {
      tasks = std::min(tasks, width * (splitBuckets ? SPLIT_TASKS_PER_THREAD : TASKS_PER_THREAD));
    }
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
        ? forcedFacetBucketParallelBytes
        : joint ? FACET_BUCKET_PARALLEL_DOMAIN_BYTES : FACET_BUCKET_DOMAIN_BYTES;
    if (tracker.ceiling() != 0) {
      size_t remaining = tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes());
      budget = std::min(budget, (remaining - std::min(remaining, blockStateBytes)) / 2);
    }
    size_t cap = budget / domainBytes;
    size_t serialChunk = std::max(domainBytes,
        std::min(FACET_BUCKET_DOMAIN_BYTES, saturatingMultiply(block.size(), domainBytes)));
    // A joint producer shares one column pass per segment across a chunk.
    // Its segment tasks must each hold the chunk the serial loop would, or
    // they would repeat passes it makes once.
    if (joint) cap = std::min(cap, budget / serialChunk);
    if (cap < width) tasks = std::min(tasks, cap);
    if (tasks < 2) {
      if (stats) stats->overBudget.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    size_t concurrent = std::min(tasks, width);

    // Partition the units into tasks of similar estimated work: contiguous
    // bucket ranges, or segment groups by largest-first assignment.
    std::vector<uint64_t> segmentWork(segments.size());
    uint64_t segmentTotal = 0;
    for (size_t i = 0; i < segments.size(); i++) {
      segmentWork[i] = std::max<uint64_t>(1, fanoutDomainUnits(segments[i],
          input.empty() ? DomainHandle() : input[i]));
      segmentTotal += segmentWork[i];
    }
    std::vector<uint64_t> unitWork(units);
    for (size_t i = 0; i < units; i++) {
      if (!byBuckets) {
        unitWork[i] = segmentWork[i];
        continue;
      }
      unitWork[i] = (uint64_t)std::max<int64_t>(1, block[i % block.size()].count);
      if (splitBuckets) {
        unitWork[i] = std::max<uint64_t>(1, (uint64_t)((unsigned __int128)unitWork[i]
            * segmentWork[i / block.size()] / segmentTotal));
      }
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
        // The tasks still to start need a unit each.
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
    // builder grows a doc array before it promotes to a bitset, so the charge
    // prices each bucket at what it can hold (facetBucketDomainBytes), over
    // the task's widest range.
    size_t taskBytes = domainBytes;
    if (joint) {
      size_t chunk = std::max<size_t>(1, std::min(budget / concurrent, serialChunk) / domainBytes);
      taskBytes = std::min(widest, chunk) * domainBytes;
    }
    auto bucketBytes = [&](const SelectedFacetBucket<Key>& bucket) {
      return facetBucketDomainBytes(domainBytes, bucket);
    };
    size_t chargedBytes = 0;
    for (size_t t = 0; t < tasks; t++) {
      auto range = byBuckets && !splitBuckets
          ? block.subspan(taskBegin[t], taskBegin[t + 1] - taskBegin[t]) : block;
      size_t bytes = 0;
      for (const auto& bucket : range) {
        bytes = joint ? saturatingAdd(bytes, bucketBytes(bucket)) : std::max(bytes, bucketBytes(bucket));
      }
      chargedBytes = std::max(chargedBytes, std::min(taskBytes, bytes));
      if (!byBuckets || splitBuckets) break;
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
    // Released once the fan-out below has joined, or by this guard if opening
    // the bindings or planning the fan-out throws first.
    auto unreserve = scope_guard([&]() noexcept { tracker.release(std::exchange(reserved, 0)); });

    auto deliver = [&](size_t bucket, size_t segnum, DomainHandle domain) {
      assert(domain.isDeliverable());
      domain = canonicalLiveDomain(std::move(domain));
      for (size_t child = 0; child < children.size(); child++) {
        bindings[bucket * children.size() + child]->accept(nullptr, (int32_t)segnum, domain);
      }
    };
    for (size_t bucket = 0; bucket < block.size(); bucket++) open(bucket);
    {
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
                auto feed = [&](size_t segnum, size_t begin, size_t end) {
                  [[maybe_unused]] size_t fed = 0;
                  bucketDomains(segnum, block.subspan(begin, end - begin),
                      FacetBucketFeed([&](size_t bucket, DomainHandle domain) {
                        assert(bucket == fed++);
                        deliver(begin + bucket, segnum, std::move(domain));
                      }));
                  assert(fed == end - begin);
                };
                size_t unit = taskBegin[t], end = taskBegin[t + 1];
                if (!splitBuckets) {
                  for (size_t segnum = 0; segnum < segments.size() && !scope.canceled(); segnum++) {
                    feed(segnum, unit, end);
                  }
                  return;
                }
                while (unit < end && !scope.canceled()) {
                  size_t segnum = unit / block.size(), bucket = unit % block.size();
                  size_t count = std::min(end - unit, block.size() - bucket);
                  feed(segnum, bucket, bucket + count);
                  unit += count;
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
    tracker.release(std::exchange(reserved, 0));
    for (size_t bucket = 0; bucket < block.size(); bucket++) close(bucket);
    return true;
  }

  // The end of the run of buckets from begin that one pass of a segment
  // builds within limit, at least one bucket; bytes is the run's price.
  template <typename Key>
  static size_t facetBucketPassEnd(std::span<const SelectedFacetBucket<Key>> block,
      size_t begin, size_t domainBytes, size_t limit, size_t& bytes) {
    size_t end = begin;
    bytes = 0;
    while (end < block.size()) {
      size_t next = facetBucketDomainBytes(domainBytes, block[end]);
      if (end != begin && bytes + next > limit) break;
      bytes += next;
      end++;
    }
    return end;
  }

  // Feeds one non-structural block of a joint producer whose children take any
  // schedule. A task per segment (or group of segments) builds the block's
  // domains in as few column passes as its share of the domain budget allows,
  // and fans the built domains out by bucket range. Segments build side by
  // side, and a bucket that holds much of the documents is split across them,
  // which neither bucket ranges nor whole-segment tasks achieve alone.
  //
  // A task joins a pass's feeds before it builds the next, so it holds one
  // pass at a time and the tasks together stay within the reserved bytes. A
  // pass is priced by its buckets' counts (facetBucketDomainBytes). A share
  // fits the serial loop's chunk, so a segment takes no more passes than it
  // would serially.
  // Returns false, having done nothing, without work or room for two tasks.
  template <typename Key, typename DomainSource>
  static bool executeJointSegments(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> block, IndexReader& reader,
      std::span<const DomainHandle> input, size_t width, size_t blockStateBytes,
      FanoutScope& requestScope, Bindings bindings, BucketAction open, BucketAction close,
      DomainSource& bucketDomains) {
    auto segments = reader.segments();
    auto* stats = facetBucketFanoutStatsForTests;
    size_t buckets = block.size();
    uint64_t blockWork = 0;
    for (const auto& bucket : block) {
      blockWork = saturatingAdd(blockWork, (uint64_t)std::max<int64_t>(1, bucket.count));
    }
    uint64_t taskWork = forcedFacetBucketTaskWork != 0 ? forcedFacetBucketTaskWork : TASK_WORK;
    if (segments.size() < 2 || saturatingMultiply(blockWork, children.size()) / taskWork < 2) {
      return false;
    }

    auto& tracker = parent.getOp().req.memoryTracker;
    size_t available = forcedFacetBucketParallelBytes != 0
        ? forcedFacetBucketParallelBytes : FACET_BUCKET_PARALLEL_DOMAIN_BYTES;
    if (tracker.ceiling() != 0) {
      size_t remaining = tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes());
      available = std::min(available, (remaining - std::min(remaining, blockStateBytes)) / 2);
    }
    size_t largest = 0;
    for (auto& segment : segments) {
      largest = std::max(largest, facetBucketDomainBytes(segment.maxDoc()));
    }
    size_t blockBytes = 0;
    for (const auto& bucket : block) {
      blockBytes = saturatingAdd(blockBytes, facetBucketDomainBytes(largest, bucket));
    }
    size_t need = std::min(blockBytes, std::max(largest, FACET_BUCKET_DOMAIN_BYTES));
    size_t tasks = std::min(segments.size(), available / need);
    if (tasks < 2) return false;
    size_t share = available / tasks;

    // Largest first onto the least loaded task; a task takes its segments in
    // ascending order.
    auto units = [&](size_t segnum) {
      return std::max<uint64_t>(1, fanoutDomainUnits(segments[segnum],
          input.empty() ? DomainHandle() : input[segnum]));
    };
    std::vector<size_t> bySize(segments.size());
    for (size_t i = 0; i < bySize.size(); i++) bySize[i] = i;
    std::ranges::stable_sort(bySize, [&](size_t a, size_t b) { return units(a) > units(b); });
    std::vector<std::vector<size_t>> groups(tasks);
    std::vector<uint64_t> sizes(tasks);
    for (size_t segnum : bySize) {
      size_t t = (size_t)(std::ranges::min_element(sizes) - sizes.begin());
      groups[t].push_back(segnum);
      sizes[t] = saturatingAdd(sizes[t], units(segnum));
    }
    for (auto& group : groups) std::ranges::sort(group);

    // With many buckets a share may take more passes than executeJointBlock,
    // whose waves hold half of the available bytes each. A wave of one piece
    // builds while the one before is fed, so two passes run at a time there,
    // and one per task here: keep to the waves unless that makes up for it.
    auto countPasses = [&](size_t limit) {
      size_t passes = 0, bytes;
      for (size_t begin = 0; begin < buckets; passes++) {
        begin = facetBucketPassEnd(block, begin, largest, limit, bytes);
      }
      return passes;
    };
    size_t passes = countPasses(share), wavePasses = countPasses(available / 2);
    if (passes > wavePasses && passes * 2 >= wavePasses * std::min(tasks, width)) return false;
    size_t reserved = 0;
    for (const auto& group : groups) {
      size_t widest = 0;
      for (size_t segnum : group) {
        size_t domainBytes = facetBucketDomainBytes(segments[segnum].maxDoc()), bytes;
        for (size_t begin = 0; begin < buckets;) {
          begin = facetBucketPassEnd(block, begin, domainBytes, share, bytes);
          widest = std::max(widest, bytes);
        }
      }
      reserved = saturatingAdd(reserved, widest);
    }
    if (!tracker.tryCharge(reserved)) return false;
    if (stats) {
      stats->segments.fetch_add(1, std::memory_order_relaxed);
      stats->reservedBytes.fetch_add(reserved, std::memory_order_relaxed);
    }
    // Released once the fan-out below has joined, or by this guard if opening
    // the bindings or planning the fan-out throws first.
    auto unreserve = scope_guard([&]() noexcept { tracker.release(std::exchange(reserved, 0)); });

    auto feedRange = [&](size_t segnum, size_t first, std::span<DomainHandle> domains) {
      for (size_t i = 0; i < domains.size(); i++) {
        DomainHandle domain = std::move(domains[i]);
        for (size_t child = 0; child < children.size(); child++) {
          bindings[(first + i) * children.size() + child]->accept(nullptr, (int32_t)segnum, domain);
        }
      }
    };
    // Builds one pass and joins its feeds. False once the request is canceled.
    auto runPass = [&](size_t segnum, size_t begin, size_t end) {
      std::vector<DomainHandle> domains(end - begin);
      {
        // Off before the fan-out: a join may run unrelated tasks here.
        FacetBucketTaskScope task(domains.size() * facetBucketDomainBytes(segments[segnum].maxDoc()), true);
        [[maybe_unused]] size_t fed = 0;
        bucketDomains(segnum, block.subspan(begin, end - begin),
            FacetBucketFeed([&](size_t bucket, DomainHandle domain) {
              assert(bucket == fed++);
              assert(domain.isDeliverable());
              domains[bucket] = canonicalLiveDomain(std::move(domain));
            }));
        assert(fed == domains.size());
      }
      // Contiguous ranges of similar work, by the documents actually built.
      std::vector<uint64_t> work(domains.size());
      uint64_t total = 0;
      for (size_t i = 0; i < domains.size(); i++) {
        work[i] = std::max<uint64_t>(1, saturatingMultiply(
            fanoutDomainUnits(segments[segnum], domains[i]), children.size()));
        total = saturatingAdd(total, work[i]);
      }
      uint64_t target = std::max<uint64_t>(taskWork, total / (width * TASKS_PER_THREAD));
      std::vector<size_t> rangeBegin{0};
      std::vector<uint64_t> rangeWork{0};
      for (size_t i = 0; i < domains.size(); i++) {
        if (rangeWork.back() != 0 && saturatingAdd(rangeWork.back(), work[i]) > target) {
          rangeBegin.push_back(i);
          rangeWork.push_back(0);
        }
        rangeWork.back() = saturatingAdd(rangeWork.back(), work[i]);
      }
      rangeBegin.push_back(domains.size());
      // Declared after what its tasks borrow.
      FanoutScope feeds = requestScope.child();
      task_group_fanout(&feeds, rangeWork.size(), FanoutKind::EXHAUSTIVE,
          [&](size_t r) { return FanoutSize{rangeWork[r], 0}; },
          [&](size_t r) {
            auto range = std::span(domains).subspan(rangeBegin[r], rangeBegin[r + 1] - rangeBegin[r]);
            return [&feedRange, segnum, first = begin + rangeBegin[r], range] {
              feedRange(segnum, first, range);
            };
          });
      bool canceled = feeds.canceled();
      feeds.join();
      return !canceled;
    };

    for (size_t bucket = 0; bucket < buckets; bucket++) open(bucket);
    {
      // Bindings share segments: only the coordinator changes their retention,
      // around the fan-out.
      SearchOp::SegmentStateRetention retain(children, segments);
      // Declared last: an exception joins the published tasks before
      // anything they borrow is destroyed.
      FanoutScope scope = requestScope.child();
      task_group_fanout(&scope, tasks, FanoutKind::EXHAUSTIVE,
          [&](size_t t) { return FanoutSize{sizes[t], 0}; },
          [&](size_t t) {
            return [&, t] {
              for (size_t segnum : groups[t]) {
                size_t domainBytes = facetBucketDomainBytes(segments[segnum].maxDoc()), bytes;
                for (size_t begin = 0; begin < buckets;) {
                  if (scope.canceled()) return;
                  size_t end = facetBucketPassEnd(block, begin, domainBytes, share, bytes);
                  if (!runPass(segnum, begin, end)) return;
                  begin = end;
                }
              }
            };
          });
      scope.join();
    }
    tracker.release(std::exchange(reserved, 0));
    for (size_t bucket = 0; bucket < buckets; bucket++) close(bucket);
    return true;
  }

  // Feeds one non-structural block of a joint producer by bucket ranges
  // without repeating its column passes. The block is cut into pieces, one
  // producer call each: a segment and a run of buckets whose domains fit one
  // chunk. Pieces are taken in serial order (segments ascending, buckets
  // ascending within a segment) and grouped into consecutive waves. A wave's
  // pieces are built by concurrent tasks, then bucket range tasks feed its
  // domains to the bindings while the next wave is built.
  //
  // A binding is fed by one task at a time, wave after wave, and each wave's
  // pieces in order: it sees its segments once each, ascending, exactly the
  // serial sequence of calls, so it keeps one accumulator and double sums
  // round as in a serial run whatever the schedule. The producer is called
  // for distinct segments and for disjoint buckets of a segment at once, and
  // distinct bindings run on the same segment at once, as BUCKETS allows.
  //
  // The waves in flight (two when building overlaps feeding, else one) are
  // priced by their buckets' counts (facetBucketDomainBytes) and reserved
  // from the request before anything is built, within
  // FACET_BUCKET_PARALLEL_DOMAIN_BYTES and half of the request's memory left
  // after the block's binding state. A piece is never narrower than the serial
  // loop's chunk, so the block makes no more column passes than the serial
  // loop; a wider reservation or smaller buckets make fewer.
  // Returns false, having done nothing, when the work does not support two
  // tasks or the request has no room for the serial loop's chunk.
  template <typename Key, typename DomainSource>
  static bool executeJointBlock(
      SearchOp::Calculator& parent, std::span<SearchOp* const> children,
      std::span<const SelectedFacetBucket<Key>> block, IndexReader& reader,
      std::span<const DomainHandle> input, size_t width, size_t blockStateBytes,
      FanoutScope& requestScope, Bindings bindings, BucketAction open, BucketAction close,
      DomainSource& bucketDomains) {
    auto segments = reader.segments();
    auto* stats = facetBucketFanoutStatsForTests;
    size_t buckets = block.size();
    std::vector<uint64_t> bucketWork(buckets);
    uint64_t blockWork = 0;
    for (size_t i = 0; i < buckets; i++) {
      bucketWork[i] = (uint64_t)std::max<int64_t>(1, block[i].count);
      blockWork = saturatingAdd(blockWork, bucketWork[i]);
    }
    uint64_t taskWork = forcedFacetBucketTaskWork != 0 ? forcedFacetBucketTaskWork : TASK_WORK;
    size_t ranges = (size_t)std::min<uint64_t>(std::min(buckets, width * TASKS_PER_THREAD),
        saturatingMultiply(blockWork, children.size()) / taskWork);
    if (ranges < 2) return false;

    auto& tracker = parent.getOp().req.memoryTracker;
    size_t available = forcedFacetBucketParallelBytes != 0
        ? forcedFacetBucketParallelBytes : FACET_BUCKET_PARALLEL_DOMAIN_BYTES;
    if (tracker.ceiling() != 0) {
      size_t remaining = tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes());
      available = std::min(available, (remaining - std::min(remaining, blockStateBytes)) / 2);
    }
    size_t largest = 0;
    for (auto& segment : segments) {
      largest = std::max(largest, facetBucketDomainBytes(segment.maxDoc()));
    }
    // The serial loop's widest chunk. A wave holds at least that, so a piece
    // never splits what the serial loop builds in one pass.
    size_t serialChunk = std::max(largest,
        std::min(FACET_BUCKET_DOMAIN_BYTES, saturatingMultiply(buckets, largest)));
    bool overlap = available / 2 >= serialChunk;
    size_t waveBytes = overlap ? available / 2 : available;
    if (waveBytes < serialChunk) {
      if (stats) stats->overBudget.fetch_add(1, std::memory_order_relaxed);
      return false;
    }

    struct Piece {
      size_t segnum;
      size_t begin;
      size_t end;
      size_t bytes;
      uint64_t docs;
    };
    std::vector<Piece> pieces;
    uint64_t blockDocs = 0;
    for (size_t segnum = 0; segnum < segments.size(); segnum++) {
      size_t domainBytes = facetBucketDomainBytes(segments[segnum].maxDoc());
      uint64_t docs = std::max<uint64_t>(1, fanoutDomainUnits(segments[segnum],
          input.empty() ? DomainHandle() : input[segnum]));
      blockDocs = saturatingAdd(blockDocs, docs);
      // As few passes as fit a wave.
      for (size_t begin = 0; begin < buckets;) {
        size_t bytes;
        size_t end = facetBucketPassEnd(block, begin, domainBytes, waveBytes, bytes);
        pieces.push_back({segnum, begin, end, bytes, docs});
        begin = end;
      }
    }
    // Consecutive pieces within the wave bytes, and no more than build at
    // once: a wider wave would hold domains no task is ready to feed.
    std::vector<size_t> waveBegin{0};
    std::vector<size_t> waveSize;
    size_t held = 0;
    for (size_t p = 0; p < pieces.size(); p++) {
      if (p != waveBegin.back()
          && (held + pieces[p].bytes > waveBytes || p - waveBegin.back() == width)) {
        waveSize.push_back(held);
        waveBegin.push_back(p);
        held = 0;
      }
      held += pieces[p].bytes;
    }
    waveSize.push_back(held);
    waveBegin.push_back(pieces.size());
    size_t waves = waveSize.size();
    size_t reserved = 0;
    for (size_t w = 0; w < waves; w++) {
      reserved = std::max(reserved, waveSize[w] + (overlap && w + 1 < waves ? waveSize[w + 1] : 0));
    }
    if (!tracker.tryCharge(reserved)) {
      if (stats) stats->overBudget.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    if (stats) {
      stats->buckets.fetch_add(1, std::memory_order_relaxed);
      stats->reservedBytes.fetch_add(reserved, std::memory_order_relaxed);
    }
    // Released once the fan-out below has joined, or by this guard if opening
    // the bindings or planning the fan-out throws first.
    auto unreserve = scope_guard([&]() noexcept { tracker.release(std::exchange(reserved, 0)); });

    // Contiguous bucket ranges of similar estimated work.
    std::vector<size_t> rangeBegin{0};
    uint64_t sum = 0;
    for (size_t i = 0; i < buckets && rangeBegin.size() < ranges; i++) {
      sum = saturatingAdd(sum, bucketWork[i]);
      // The ranges still to start need a bucket each.
      size_t left = buckets - i - 1, needed = ranges - rangeBegin.size();
      if (left >= needed && (left == needed
          || (unsigned __int128)sum * ranges >= (unsigned __int128)blockWork * rangeBegin.size())) {
        rangeBegin.push_back(i + 1);
      }
    }
    rangeBegin.push_back(buckets);
    ranges = rangeBegin.size() - 1;
    std::vector<uint64_t> rangeWork(ranges);
    for (size_t range = 0; range < ranges; range++) {
      for (size_t i = rangeBegin[range]; i < rangeBegin[range + 1]; i++) {
        rangeWork[range] = saturatingAdd(rangeWork[range], bucketWork[i]);
      }
    }

    // built[p][i] is the domain of bucket pieces[p].begin + i. A build task
    // writes its own piece; a range task takes its own buckets out of the
    // pieces of the wave being fed.
    std::vector<std::vector<DomainHandle>> built(pieces.size());
    auto build = [&](size_t p) {
      const Piece& piece = pieces[p];
      auto& domains = built[p];
      domains.resize(piece.end - piece.begin);
      // The producer chunks by bitsets: admit the whole piece.
      FacetBucketTaskScope task(
          domains.size() * facetBucketDomainBytes(segments[piece.segnum].maxDoc()), true);
      [[maybe_unused]] size_t fed = 0;
      bucketDomains(piece.segnum, block.subspan(piece.begin, piece.end - piece.begin),
          FacetBucketFeed([&](size_t bucket, DomainHandle domain) {
            assert(bucket == fed++);
            assert(domain.isDeliverable());
            domains[bucket] = canonicalLiveDomain(std::move(domain));
          }));
      assert(fed == domains.size());
    };
    // Set once a task sees its group canceled. A join resets the group, so
    // later waves ask this flag: they must not feed pieces a canceled build
    // left empty.
    std::atomic<bool> stopped{false};
    auto halted = [&stopped](const FanoutScope& scope) {
      if (scope.canceled()) stopped.store(true, std::memory_order_relaxed);
      return stopped.load(std::memory_order_relaxed);
    };
    auto feed = [&](size_t wave, size_t range, const FanoutScope& scope) {
      for (size_t p = waveBegin[wave]; p < waveBegin[wave + 1] && !halted(scope); p++) {
        const Piece& piece = pieces[p];
        size_t begin = std::max(rangeBegin[range], piece.begin);
        size_t end = std::min(rangeBegin[range + 1], piece.end);
        for (size_t bucket = begin; bucket < end; bucket++) {
          DomainHandle domain = std::move(built[p][bucket - piece.begin]);
          for (size_t child = 0; child < children.size(); child++) {
            bindings[bucket * children.size() + child]->accept(nullptr, (int32_t)piece.segnum, domain);
          }
        }
      }
    };
    // Estimated work in document visits: a build scans its segment's domain,
    // a range feeds its share of the wave's documents to every child.
    auto feedUnits = [&](size_t wave, size_t range) {
      uint64_t docs = 0;
      for (size_t p = waveBegin[wave]; p < waveBegin[wave + 1]; p++) {
        docs = saturatingAdd(docs, pieces[p].docs);
      }
      uint64_t share = (uint64_t)std::min<unsigned __int128>(UINT64_MAX,
          (unsigned __int128)rangeWork[range] * std::min(docs, blockDocs) / blockDocs);
      return std::max<uint64_t>(1, saturatingMultiply(share, children.size()));
    };

    for (size_t bucket = 0; bucket < buckets; bucket++) open(bucket);
    {
      // Tasks share segments: only the coordinator changes their retention,
      // around the fan-out.
      SearchOp::SegmentStateRetention retain(children, segments);
      // Declared last: an exception joins the published tasks before
      // anything they borrow is destroyed.
      FanoutScope scope = requestScope.child();
      auto buildWave = [&](size_t wave) {
        size_t first = waveBegin[wave];
        task_group_fanout(&scope, waveBegin[wave + 1] - first, FanoutKind::EXHAUSTIVE,
            [&](size_t i) { return FanoutSize{pieces[first + i].docs, 0}; },
            [&, first](size_t i) {
              return [&build, &halted, &scope, piece = first + i] {
                if (!halted(scope)) build(piece);
              };
            });
        scope.join();
      };
      buildWave(0);
      for (size_t wave = 0; wave < waves && !stopped.load(std::memory_order_relaxed); wave++) {
        // The next wave's builds come first in the list, so the caller starts
        // on the feeds and the builds are the first shares published.
        size_t next = waveBegin[wave + 1];
        size_t builds = overlap && wave + 1 < waves ? waveBegin[wave + 2] - next : 0;
        task_group_fanout(&scope, builds + ranges, FanoutKind::EXHAUSTIVE,
            [&](size_t i) {
              return FanoutSize{i < builds ? pieces[next + i].docs : feedUnits(wave, i - builds), 0};
            },
            [&](size_t i) {
              // By value: a failed fan-out unwinds this iteration before the
              // scope joins what it published.
              return [&build, &feed, &halted, &scope, i, wave, next, builds] {
                if (halted(scope)) return;
                if (i < builds) build(next + i);
                else feed(wave, i - builds, scope);
              };
            });
        scope.join();
        if (builds == 0 && wave + 1 < waves && !stopped.load(std::memory_order_relaxed)) {
          buildWave(wave + 1);
        }
      }
    }
    tracker.release(std::exchange(reserved, 0));
    for (size_t bucket = 0; bucket < buckets; bucket++) close(bucket);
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
    auto allowed = FacetBucketConcurrency::SERIAL;
    size_t width = 1;
    if constexpr (!Structural) {
      requestScope = parent.getOp().req.tg;
      if (requestScope != nullptr && fanoutCallerStartsAtBack(requestScope)
          && forcedFacetBucketFanout != FacetBucketFanout::SERIAL) {
        allowed = producerSpec.concurrency;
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
      [[maybe_unused]] bool probe = adaptive && blockBegin == 0;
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
        size_t blockStateBytes = saturatingMultiply(blockSize,
            saturatingMultiply(observedBytesPerBucket, contributors));
        bool jointRanges = route == FacetBucketConcurrency::BUCKETS
            && producer == FacetBucketProducer::JOINT;
        // Segments at once need a state per bucket and segment at worst (a
        // merge driver holds segments that finish early). The probe of a
        // growing child has no estimate yet: near the request's ceiling it
        // stays serial, as does what would not fit its observed states.
        size_t segmentStateBytes = saturatingMultiply(blockStateBytes,
            saturatingMultiply(segments.size(), adaptive ? 2 : 1) / contributors);
        size_t segmentRoom = SIZE_MAX;
        if (adaptive && tracker.ceiling() != 0) {
          segmentRoom = (tracker.ceiling() - std::min(tracker.ceiling(), tracker.bytes())) / 2;
        }
        // Sizing already counted the states of a SEGMENTS route's later blocks.
        size_t segmentNeed = !probe ? (route == FacetBucketConcurrency::SEGMENTS ? 0 : segmentStateBytes)
            : saturatingMultiply(PROBE_STATE_BYTES,
            saturatingMultiply(std::min(segments.size(), width), children.size()));
        bool bySegment = allows(allowed, FacetBucketConcurrency::SEGMENTS) && segmentNeed <= segmentRoom;
        // A joint block whose states would not fit that way keeps one
        // accumulator per bucket: executeJointBlock.
        if (jointRanges && bySegment && forcedFacetBucketFanout != FacetBucketFanout::BUCKETS
            && segmentStateBytes <= saturatingMultiply(bindingStateBytes, PARALLEL_STATE_FACTOR)
            && executeJointSegments<Key>(parent, children, block, reader, input, width,
                segmentStateBytes, *requestScope, bindings, open, close, bucketDomains)) {
          continue;
        }
        if (jointRanges && executeJointBlock<Key>(parent, children, block, reader, input, width,
                blockStateBytes, *requestScope, bindings, open, close, bucketDomains)) {
          continue;
        }
        // One bucket (the probe, often the largest) has no ranges to split:
        // feed its segments at once.
        auto blockRoute = route;
        if (blockSize == 1 && bySegment) blockRoute = FacetBucketConcurrency::SEGMENTS;
        if (blockRoute == FacetBucketConcurrency::SEGMENTS) {
          if (!bySegment) blockRoute = FacetBucketConcurrency::SERIAL;
          else if (route != blockRoute) blockStateBytes = segmentStateBytes;
        }
        bool splitBuckets = blockRoute == FacetBucketConcurrency::BUCKETS && bySegment
            && segmentStateBytes <= saturatingMultiply(bindingStateBytes, PARALLEL_STATE_FACTOR);
        if (splitBuckets) blockStateBytes = segmentStateBytes;
        if (blockRoute != FacetBucketConcurrency::SERIAL
            && !(jointRanges && blockRoute == FacetBucketConcurrency::BUCKETS)
            && executeParallelBlock<Key>(parent, children, block, reader, input,
                producer, blockRoute, splitBuckets, width, blockStateBytes, *requestScope, bindings,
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
  if (auto* task = FacetBucketTaskScope::active()) {
    domainBytes = task->reserved && domainBytes == FACET_BUCKET_DOMAIN_BYTES
        ? task->domainBytes : std::min(domainBytes, task->domainBytes);
  }
  size_t chunkBuckets = std::max<size_t>(1, domainBytes / facetBucketDomainBytes(maxDoc));
  for (size_t chunkBegin = 0; chunkBegin < block.size();
       chunkBegin += chunkBuckets) {
    auto chunk = block.subspan(
        chunkBegin, std::min(chunkBuckets, block.size() - chunkBegin));
    if (auto* stats = facetBucketFanoutStatsForTests) {
      stats->columnPasses.fetch_add(1, std::memory_order_relaxed);
    }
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
