// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>

#include <oneapi/tbb/task_arena.h>

#include "luxir/search/IndexReader.h"
#include "luxir/util/Metrics.h"

namespace luxir {

struct SegmentTableSize {
  uint64_t ready;
  uint64_t peak;
};

template <class Policy> struct SegmentTableField;
template <class Policy> class SegmentTableFields;
template <class Policy> class SegmentTableSearch;

// One budget for a kind of immutable, disposable segment table. The policy
// supplies the encoding, the work saved by a hit, and the build.
template <class Policy>
class SegmentTableCache : public std::enable_shared_from_this<SegmentTableCache<Policy>>,
                          public Policy::Settings {
  friend struct SegmentTableField<Policy>;
  friend class SegmentTableFields<Policy>;
  friend class SegmentTableSearch<Policy>;
  using Field = SegmentTableField<Policy>;
  // Segment ID and its creator's epoch, valid across reader reopen.
  using SegmentId = std::pair<uint64_t, uint64_t>;

  // Queued work does not keep a collection or its segment alive.
  struct Build {
    std::weak_ptr<Field> field;
    std::weak_ptr<SegmentCore> core;
    SegmentId segment;
  };

  oneapi::tbb::task_arena& arena;
  const std::shared_ptr<Metrics> metrics;
  std::atomic<uint64_t> maxBytes = UNLIMITED;
  std::atomic<uint64_t> used = 0;  // Build reservations and live table charges.
  std::atomic<uint64_t> peak = 0, ready = 0;
  std::atomic<uint64_t> built = 0, buildNanos = 0;
  std::atomic<uint64_t> tables = 0;
  std::atomic<uint64_t> refused = 0, evicted = 0;
  std::atomic<uint64_t> lookupsWith = 0, lookupsWithout = 0;

  // Cache registry/budget before a field's mutex. A search or the collection's
  // registry can take a field mutex, but drops it before enqueueing. Releasing
  // a table's charge is lock-free, including under either mutex.
  std::mutex mutex;
  std::condition_variable changed;
  std::vector<Build> queue;
  std::unordered_set<Field*> fields;  // All registered collection fields.
  bool scheduled = false;  // The arena owns a task that will drain the queue.
  bool running = false;    // The drain task has started.
  std::atomic<bool> stopped = false;

  struct Share {
    std::shared_ptr<SegmentTableCache> cache;
    std::atomic<uint64_t>* total;
    uint64_t n;

    Share(SegmentTableCache&, std::atomic<uint64_t>&, uint64_t);
    Share(Share&&) noexcept;
    ~Share();
  };

  struct Table {
    const typename Policy::Data data;
    const Share bytes;
    const Share one;

    template <class Data>
    Table(Data&& built, Share&& bytes)
        : data(std::forward<Data>(built)), bytes(std::move(bytes)),
          one(*this->bytes.cache, this->bytes.cache->tables, 1) {
      this->bytes.cache->ready.fetch_add(this->bytes.n, std::memory_order_relaxed);
    }
    ~Table() { bytes.cache->ready.fetch_sub(bytes.n, std::memory_order_relaxed); }
  };

  void enqueue(const std::shared_ptr<Field>&, const std::shared_ptr<SegmentCore>&) noexcept;
  void drain() noexcept;
  void build(const Build&, int64_t width) noexcept;
  enum class Room { FIT, PINNED, TOO_LARGE, COLD };
  std::optional<Share> reserve(SegmentTableSize, double saving, Room& result);
  Room makeRoom(SegmentTableSize, double saving);
  bool fits(uint64_t bytes) const;

public:
  using Data = typename Policy::Data;
  static constexpr uint64_t UNLIMITED = INT64_MAX;

  struct Stats {
    uint64_t tables = 0;
    uint64_t bytes = 0;  // Includes builds and tables pinned by old readers.
    uint64_t maxBytes = 0;
    uint64_t refused = 0;
    uint64_t evicted = 0;
    uint64_t lookupsWith = 0;
    uint64_t lookupsWithout = 0;
    uint64_t peakBytes = 0;
    uint64_t readyBytes = 0;  // Includes complete tables pinned after eviction.
    uint64_t built = 0;
    uint64_t buildNanos = 0;
  };

  // Backoff for a builder that threw. Budget refusals use the remembered size.
  std::chrono::seconds retryAfter{10};

  explicit SegmentTableCache(oneapi::tbb::task_arena& arena, std::shared_ptr<Metrics> metrics = Metrics::detached())
      : arena(arena), metrics(std::move(metrics)) {}

  void setMaxBytes(uint64_t bytes);
  uint64_t limit() const { return maxBytes.load(std::memory_order_relaxed); }
  Stats stats() const;
  void stop() noexcept;
  void waitIdle();

  class BuildContext {
    friend class SegmentTableCache;
    SegmentTableCache& cache;
    Field& field;
    SegmentId id;

    BuildContext(SegmentTableCache& cache, Field& field, SegmentId id) : cache(cache), field(field), id(id) {}

  public:
    using Result = std::shared_ptr<const Table>;
    static constexpr size_t tableOverhead = sizeof(Table);
    bool cancelled() const;
    std::optional<typename Policy::BuildInfo> previousSize() const;
    void remember(const typename Policy::BuildInfo&);
    std::optional<Share> reserve(SegmentTableSize size);
    // Raises the reservation to this many bytes if that much is free. Evicts nothing.
    bool grow(Share&, uint64_t bytes);
    // Builders keep one reservation through publication. Return its scratch
    // allowance on success, or remember a better estimate on an abandoned build.
    void shrink(Share&, uint64_t retained);
    void needs(SegmentTableSize);

    template <class Built>
    std::shared_ptr<const Table> finish(Built&& data, Share&& bytes) {
      return std::make_shared<const Table>(std::forward<Built>(data), std::move(bytes));
    }
  };
};

template <class Policy>
struct SegmentTableField {
  using Clock = std::chrono::steady_clock;
  using Cache = SegmentTableCache<Policy>;
  using SegmentId = typename Cache::SegmentId;
  using Table = typename Cache::Table;
  using Tables = std::vector<std::pair<SegmentId, std::shared_ptr<const Table>>>;
  static constexpr double WORK_BEFORE_BUILD = 2;

  class Demand {
    double sum = 0;
    Clock::time_point at = Clock::now();

  public:
    static constexpr std::chrono::minutes HALF_LIFE{10};
    double now(Clock::time_point time) const {
      return sum * std::exp2(-std::chrono::duration<double>(time - at) / std::chrono::duration<double>(HALF_LIFE));
    }
    void add(double searches, Clock::time_point time) {
      sum = now(time) + searches;
      at = time;
    }
  };

  struct Slot {
    std::shared_ptr<const Table> table;
    std::optional<typename Policy::BuildInfo> counted;  // Reused by builds that need exact counts.
    bool building = false;  // Queued or under way.
    Clock::time_point retryAt = {};  // Backoff after a builder error.
    std::optional<Demand> refused;   // Rate at the latest reservation refusal.
    typename Cache::Room refusal = Cache::Room::FIT;
    SegmentTableSize size = {};
    double work = 0;
    double buildCost = 0;
    double avoided = 0;  // Avoidable work observed on misses since the last successful build.
  };

  const std::shared_ptr<Cache> cache;
  const std::string space;
  const std::string name;

  std::mutex mutex;  // Guards the members below. Never held while walking the segment.
  Demand demand;  // Decayed field rate, normalized by a segment's work.
  bool primed = false;
  bool admitted = false;  // Some segment has met the build threshold.
  // Forecast a new segment using the cheapest break-even seen for the field.
  // Its own costs still decide admission after opening the field record.
  double openingDemand = std::numeric_limits<double>::infinity();
  std::map<SegmentId, Slot> slots;
  std::shared_ptr<const Tables> tables;  // Request snapshot, cleared when a slot changes.

  SegmentTableField(std::shared_ptr<Cache>, std::string_view space, std::string_view name);
  ~SegmentTableField();

  static SegmentId idOf(const SegmentCore& core) { return {core.id(), core.epoch()}; }
  // These operate under the field mutex.
  Slot* find(SegmentId);
  std::shared_ptr<const Tables> allTables();
  double saving(const Slot& slot, Clock::time_point now) const { return demand.now(now) * slot.work; }
  Slot& slotFor(SegmentId, const DecodedFieldRecord&);
  bool ask(Slot&, Clock::time_point);
};

// One collection's fields. Retains tables for surviving segments when the
// reader closes or refreshes.
template <class Policy>
class SegmentTableFields {
  friend class SegmentTableSearch<Policy>;
  using Cache = SegmentTableCache<Policy>;
  using Field = SegmentTableField<Policy>;
  using Clock = typename Field::Clock;

  const std::shared_ptr<Cache> cache;
  std::atomic<uint64_t> commit = 0;  // Last published generation.
  std::mutex mutex;
  std::map<std::pair<std::string_view, std::string_view>, std::shared_ptr<Field>> fields;

  std::shared_ptr<Field> field(std::string_view space, std::string_view name);
  std::vector<std::shared_ptr<Field>> all();
  bool isOld(const IndexReader& reader) const { return reader.commitId() < commit.load(std::memory_order_relaxed); }

public:
  explicit SegmentTableFields(std::shared_ptr<Cache> cache) : cache(std::move(cache)) {}

  const Cache& settings() const { return *cache; }
  // Register a physical field before opening the reader. Opening queues its
  // builds even without prior demand. Startup callers can wait outside traffic.
  void prime(std::string_view space, std::string_view name);
  void opened(IndexReader&) noexcept;
  void published(const CommitSnapshot&, Clock::time_point now = Clock::now()) noexcept;
  void clear();
};

// A request pins one snapshot of a field's tables and contributes at most
// the largest demand it saw for that field.
template <class Policy>
class SegmentTableSearch {
  using Fields = SegmentTableFields<Policy>;
  using Field = SegmentTableField<Policy>;
  struct Use {
    Fields* of;
    std::shared_ptr<Field> field;
    std::shared_ptr<const typename Field::Tables> tables;
    double demand = 0;
    // Per segment, count at most the largest avoided walk of this request.
    std::vector<std::pair<typename Field::SegmentId, double>> walks = {};
  };

  std::mutex mutex;
  std::vector<Use> uses;

public:
  const typename Policy::Data* find(Fields&, const IndexReader&, const Segment&,
                                    const DecodedFieldRecord&, double walk);
};

} // namespace luxir
