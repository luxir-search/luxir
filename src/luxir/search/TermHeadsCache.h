// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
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

#include "luxir/reader/TermHeads.h"
#include "luxir/search/IndexReader.h"
#include "luxir/util/Metrics.h"

namespace luxir {

struct TermHeadsField;

// The TermHeads tables of a node. A table is only in memory. It makes finding
// similar terms many times faster, and a search that finds none walks the
// dictionary and never waits for one.
//
// A table belongs to a segment and a field, and a collection keeps them by field
// (TermHeadsFields). This builds them in the arena where merges run, one at a
// time and more when BackgroundGate allows them, and bounds their memory.
class TermHeadsCache : public std::enable_shared_from_this<TermHeadsCache> {
  friend struct TermHeadsField;
  friend class TermHeadsSearch;
  friend class TermHeadsFields;
  struct Share;
  struct Table;

  // Which segment of a collection, open or not: its id and its creator's epoch.
  using SegmentId = std::pair<uint64_t, uint64_t>;

  // A build that was asked for. The segment may be closed until its turn comes.
  struct Build {
    std::weak_ptr<TermHeadsField> field;
    std::weak_ptr<SegmentCore> core;
    SegmentId segment;
  };

  oneapi::tbb::task_arena& arena;
  const std::shared_ptr<Metrics> metrics;
  std::atomic<uint64_t> maxBytes = UNLIMITED;
  std::atomic<uint64_t> used = 0;  // Bytes of the tables and of the builds under way.
  std::atomic<uint64_t> tables = 0;
  std::atomic<uint64_t> refused = 0, evicted = 0;
  std::atomic<uint64_t> lookupsWith = 0, lookupsWithout = 0;

  std::mutex mutex;  // Taken before a field's.
  std::condition_variable changed;
  std::vector<Build> queue;
  std::unordered_set<TermHeadsField*> fields;  // All there are.
  bool scheduled = false;  // A task in the arena will empty the queue, or does.
  bool running = false;    // It does.
  std::atomic<bool> stopped = false;

  void enqueue(const std::shared_ptr<TermHeadsField>& field, const std::shared_ptr<SegmentCore>& core) noexcept;
  void drain() noexcept;
  void build(const Build& next, int64_t width) noexcept;
  std::shared_ptr<const Table> make(TermHeadsField& field, SegmentCore& core, int64_t width);
  std::optional<Share> reserve(uint64_t bytes, double saving);
  bool makeRoom(uint64_t bytes, double saving);
  static uint64_t sizeOf(const TermHeads::Counter& counted);
  // Whether there is room for so many bytes without evicting anything.
  bool fits(uint64_t bytes) const;
  // Whether a dictionary is large enough for a table, and not too large.
  bool suits(int64_t terms) const { return terms >= minTerms && terms <= std::numeric_limits<int32_t>::max(); }

public:
  static constexpr uint64_t UNLIMITED = INT64_MAX;

  // The last four are totals since the start. Builds are in the node's Metrics.
  struct Stats {
    uint64_t tables = 0;
    uint64_t bytes = 0;  // Of the tables and of the builds under way.
    uint64_t maxBytes = 0;
    uint64_t refused = 0;  // Builds there was no room for.
    uint64_t evicted = 0;
    uint64_t lookupsWith = 0;
    uint64_t lookupsWithout = 0;  // Had to walk a dictionary that is large enough for a table.
  };

  // Fewer terms are walked, be it all of a dictionary or those with a pattern's
  // exact lead. That takes some 20 us, about as long as a build. Tests change it.
  int32_t minTerms = 256;
  // A build that failed is not tried again before. Tests change it.
  std::chrono::seconds retryAfter{10};

  explicit TermHeadsCache(oneapi::tbb::task_arena& arena, std::shared_ptr<Metrics> metrics = Metrics::detached())
      : arena(arena), metrics(std::move(metrics)) {}

  // Zero for no tables. Evicts what is over the limit.
  void setMaxBytes(uint64_t bytes);
  Stats stats() const;

  // Ends the builds under way and starts no other. The arena may go after this.
  void stop() noexcept;
  // Tests only: returns when no build is under way or going to be.
  void waitIdle();
};

// A field of a collection that is searched for similar terms, and the tables of
// its dictionaries, one in each segment.
struct TermHeadsField {
  using Clock = std::chrono::steady_clock;

  // How much the field was searched lately. A search with one edit is 1, less
  // behind an exact lead, and one with two edits is TWO_EDITS, which is how much
  // longer its walk takes. It halves in every HALF_LIFE.
  class Demand {
    double sum = 0;
    Clock::time_point at = Clock::now();

  public:
    static constexpr double TWO_EDITS = 10;
    static constexpr std::chrono::minutes HALF_LIFE{10};
    // The field gets tables: after a second search with two edits within the
    // half-life, or some with one.
    static constexpr double ENOUGH = 1.5 * TWO_EDITS;

    Clock::time_point last() const { return at; }
    double now(Clock::time_point time) const {
      return sum * std::exp2(-std::chrono::duration<double>(time - at) / std::chrono::duration<double>(HALF_LIFE));
    }
    void add(double searches, Clock::time_point time) {
      sum = now(time) + searches;
      at = time;
    }
  };

  using SegmentId = TermHeadsCache::SegmentId;
  static SegmentId idOf(const SegmentCore& core);

  using Table = TermHeadsCache::Table;
  using Tables = std::vector<std::pair<SegmentId, std::shared_ptr<const Table>>>;  // by segment

  struct Slot {
    std::shared_ptr<const Table> table;
    std::optional<TermHeads::Counter> counted;  // From the first build on.
    bool building = false;  // In the queue or under way.
    Clock::time_point retryAt = {};  // No build before, as the last one failed.
    std::optional<Demand> refused;   // What it was when there was no room for the table.
  };

  const std::shared_ptr<TermHeadsCache> cache;
  const std::string space;
  const std::string name;

  std::mutex mutex;  // Guards the members below. Never held for longer than it takes to look at them.
  Demand demand;
  std::map<SegmentId, Slot> slots;
  std::shared_ptr<const Tables> tables;  // Those of the slots, for searches. Null after one has changed.

  TermHeadsField(std::shared_ptr<TermHeadsCache> cache, std::string_view space, std::string_view name);
  ~TermHeadsField();

  // The functions below are for a field that is locked.
  Slot* find(SegmentId segment);
  std::shared_ptr<const Tables> allTables();
  // What a table for so many of its terms saves lately, compared with others. A
  // walk skips what cannot be similar, so it takes as long as the square root of
  // the terms.
  double saving(int64_t terms, Clock::time_point now) const;
  // Whether to build a slot's table now. If so, it counts as building. One that
  // was refused has to fit by now, or to be worth twice as much. The others lose
  // half of their worth in a half-life, unless they are searched.
  bool ask(Slot& slot, Clock::time_point now);
};

// The fields of one collection that are searched for similar terms. They keep
// demand and tables while segments are closed and opened again.
class TermHeadsFields {
  friend class TermHeadsSearch;
  using Clock = TermHeadsField::Clock;

  const std::shared_ptr<TermHeadsCache> cache;
  std::atomic<uint64_t> commit = 0;  // The last one that was published.
  std::mutex mutex;
  // By row space and name, which are the field's own.
  std::map<std::pair<std::string_view, std::string_view>, std::shared_ptr<TermHeadsField>> fields;

  std::shared_ptr<TermHeadsField> field(std::string_view space, std::string_view name);
  std::vector<std::shared_ptr<TermHeadsField>> all();
  // Whether a reader is older than the last commit. Then segments of it may be
  // gone, so it gets no slots and its searches do not count. To be asked while
  // the field is locked: published() drops slots after it knows of the commit.
  bool isOld(const IndexReader& reader) const { return reader.commitId() < commit.load(std::memory_order_relaxed); }

public:
  explicit TermHeadsFields(std::shared_ptr<TermHeadsCache> cache) : cache(std::move(cache)) {}

  // Has tables built for the segments of a new reader that no search has seen,
  // in the fields that were searched enough lately.
  void opened(IndexReader& reader) noexcept;
  // Drops the tables of segments that are not in the snapshot, and of fields
  // that were not searched for an hour.
  void published(const CommitSnapshot& snapshot, Clock::time_point now = Clock::now()) noexcept;
  void clear();
};

// The searches for similar terms of one request, in all of its queries. The first
// one of a field takes the tables that all segments have by then, so that others
// need no lock. A field counts once, as the longest of its walks.
class TermHeadsSearch {
  using Clock = TermHeadsField::Clock;
  struct Use {
    TermHeadsFields* of;
    std::shared_ptr<TermHeadsField> field;
    std::shared_ptr<const TermHeadsField::Tables> tables = {};
    double demand = 0;  // Counted so far.
  };

  std::mutex mutex;  // Taken before a field's.
  std::vector<Use> uses;

public:
  // The table for a dictionary, if there is one. It stays while the search lives.
  class Found {
    friend class TermHeadsSearch;
    std::optional<TermHeads> heads;

  public:
    // Null when the search has to walk.
    const TermHeads* get() const { return heads ? &*heads : nullptr; }
  };

  // Costs nothing for a pattern that no table helps with. Moves `te`, which is
  // over the dictionary, for a pattern with an exact lead.
  Found find(const IndexReader& reader, const Segment& segment, const DecodedFieldRecord& field, TermsEnum& te,
             const SimilarPattern& pattern);
};

} // namespace luxir
