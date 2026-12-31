// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include "luxir/util/Metrics.h"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stop_token>
#include "IndexReader.h"
#include "FilterCache.h"
#include "luxir/index/CommitSnapshot.h"
#include "luxir/store/SnapshotFreshness.h"

namespace luxir {

// A collection's search view, independent of who publishes its snapshots.
// A writer or follower serializes publish() after making a snapshot durable.
// Recreating a collection uses a new manager and cache for its new incarnation.
class ReaderManager {
public:
  using Clock = std::chrono::steady_clock;
  using Now = std::function<Clock::time_point()>;
  struct FreshnessStats {
    SnapshotFreshnessPolicy policy;
    bool observed = false;
    bool admissible = false;
    uint64_t ageMs = 0;
    uint64_t lagMs = 0;
    uint64_t observations = 0;
    uint64_t failures = 0;
    uint64_t rejections = 0;
  };
private:
  struct Freshness {
    SnapshotFreshnessPolicy policy;
    Now now;
    std::atomic<int64_t> observedAt = -1; // Steady-clock milliseconds at the start of the confirmed observation.
    std::atomic<uint64_t> observations = 0, failures = 0, rejections = 0;
    Freshness(SnapshotFreshnessPolicy policy, Now now) : policy(policy), now(std::move(now)) {}
    int64_t time() const { return std::chrono::duration_cast<std::chrono::milliseconds>(now().time_since_epoch()).count(); }
  };
  Directory& dir;
  // Guards storing indexReader, `opening`, `changes` and the open attempts. A
  // reader open reads storage, possibly a store round trip or more, so it never
  // holds this.
  std::mutex indexReaderMutex;
  // A reopen ended, a reader was stored, or close(); `_any` so a waiter also
  // wakes when its request is cancelled.
  std::condition_variable_any readerChanged;
  bool opening = false;                   // a search-side reopen is in progress
  uint64_t changes = 0;                   // indexReader stores under indexReaderMutex
  uint64_t openAttempts = 0;              // search-side reopens started
  uint64_t failedOpen = 0;                // the last of them that failed, 0 if none
  std::exception_ptr openFailure;         // and its failure, which its waiters share
  std::atomic<std::shared_ptr<const CommitSnapshot>> published;
  // These read-only query hints must not share the snapshot or reader lock bit.
  alignas(64) std::atomic<uint8_t> admission = 0; // 0: local open, 1: closed, 2: shared-store admission.
  std::atomic<uint64_t> publishedSchemaGen = 0;
  std::atomic<uint64_t> lastAdvertisedCommitTime = 0;
  // Steady-clock microseconds of the last search, stored at most once per
  // SEARCH_MARK_US so the search path rarely writes this line. Starts at
  // construction: a new manager counts as searched.
  alignas(64) std::atomic<uint64_t> lastSearchUs;
  FilterCacheConfig originalFilterCacheConfig;
  static constexpr uint64_t SEARCH_MARK_US = 1'000'000;
  static uint64_t steadyUs() {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
  }
public:
  // The node's service counters; set by the collection that owns this manager.
  std::shared_ptr<Metrics> metrics = Metrics::detached();
  // A publisher opens the reader of a new snapshot only when a search ran
  // this recently; otherwise the first search after it reopens. Tests lower it.
  uint64_t idleAfterUs = 60'000'000;
  std::string logName = "-";  // the collection's label in log lines
  std::shared_ptr<FilterCache> filterCache;
  // Null without a node; set as `metrics` is.
  std::shared_ptr<TermHeadsFields> termHeads;
  std::shared_ptr<WordRowsFields> wordRows;
  std::shared_ptr<ColumnCodesFields> columnCodes;
  // For each reader that this one opens.
  ReaderCaches caches() const { return {filterCache, termHeads, wordRows, columnCodes}; }
  alignas(64) std::atomic<std::shared_ptr<IndexReader>> indexReader;
private:
  std::unique_ptr<Freshness> freshness; // Cold shared-store state follows the unchanged local hot members.
public:

  struct AuxStats {
    std::string kind;
    std::string field;
    std::string name;
    uint64_t gen = 0;
    uint64_t commitTime = 0;
    uint64_t builtCoreGen = 0;
    uint64_t bytes = 0;
    std::vector<std::string> files;
  };

  struct RowSpaceStats {
    std::string path;
    int32_t maxDoc = 0;
    uint64_t endsBytes = 0;
    uint64_t ownersBytes = 0;
  };

  struct SegmentStats {
    uint64_t segId = 0;
    uint64_t creatorEpoch = 0;
    uint64_t liveGen = 0;
    uint64_t minUpdateVersion = 0;
    uint64_t maxUpdateVersion = 0;
    std::string indexSort;  // describe() of the order its docs are in; empty for none
    uint64_t firstCommitTime = 0;
    uint64_t schemaGen = 0;
    uint64_t bytes = 0;
    std::vector<AuxStats> overlays;
    std::vector<RowSpaceStats> spaces;
    int32_t maxDoc = 0;
    int32_t liveDocs = 0;
    bool committed = false;

    void readSpaces(const SegmentCore& core);
  };

  struct CacheStats {
    FilterCache::CounterValues filterCacheCounters;
    uint64_t filterCacheMaxBytes = 0;
    uint64_t filterCacheResidentBytes = 0;
    uint64_t filterCacheMetadataBytes = 0;
    bool filterCacheEnabled = false;
  };

  template<class Segment>
  struct SnapshotStats : CacheStats {
    uint64_t commitTime = 0;
    uint64_t indexGen = 0;
    uint64_t coreGen = 0;
    uint64_t updateVersion = 0;
    uint64_t schemaGen = 0;
    uint64_t segments = 0;
    uint64_t committedSegments = 0;
    uint64_t maxDocs = 0;
    uint64_t liveDocs = 0;
    uint64_t totalBytes = 0;
    std::vector<AuxStats> auxIndexes;
    std::vector<Segment> segmentStats;
  };

  using Stats = SnapshotStats<SegmentStats>;

private:
  [[noreturn]] static void throwClosed();
  void checkOpen() const {
    if (isClosed()) throwClosed();
  }
  void publishReader(std::shared_ptr<IndexReader> reader);
  bool stale(const IndexReader& reader, uint64_t freshness_us, bool checkPublished) const;
  bool schemaChanged(const IndexReader& reader) const;
  // Whether `reader` reads `snapshot` (commit and schema).
  static bool readsSnapshot(const IndexReader& reader, const std::shared_ptr<const CommitSnapshot>& snapshot) {
    return snapshot && reader.commitId() == snapshot->id.index_gen && reader.schema() == snapshot->schema;
  }
  std::shared_ptr<IndexReader> openReader(uint64_t freshness_us, Clock::time_point deadline,
                                         const std::stop_token& stop);
  std::shared_ptr<IndexReader> getFreshReader(Clock::time_point deadline, const std::stop_token& stop);
  void requireFresh();

public:
  // Configure once before publication; only authoritative observations renew this clock.
  void enableFreshness(SnapshotFreshnessPolicy policy, Now now = Clock::now);
  bool observed(const std::shared_ptr<const CommitSnapshot>& snapshot, Clock::time_point started);
  void observationFailed() { if (freshness) freshness->failures.fetch_add(1, std::memory_order_relaxed); }
  FreshnessStats freshnessStats() const;
  Stats stats(bool includeSegments, bool includeFiles = true);
  void cacheStats(CacheStats& out) const;
  explicit ReaderManager(Directory& dir, FilterCacheConfig config = {});
  // Searches take the published reader without a lock when it satisfies their
  // freshness and schema. Otherwise one thread reopens, outside
  // indexReaderMutex, and the others that need the new snapshot wait for it
  // (READER_WAIT) until it or a publish() provides it, the manager closes,
  // `deadline` passes or `stop` is requested (a search passes its request's).
  // Past either a waiter searches the published reader, counted as a
  // cancelled READER_WAIT, but fails UNAVAILABLE reader_opening when none is
  // published, the published one predates a schema change, or shared-store
  // admission requires the published snapshot. The opener waits for the open
  // it performs: every waiter shares it, so it runs under no request's read
  // scope, and a waiter it leaves unserved because the open failed rethrows
  // that failure rather than opening again; the next search retries. A caller
  // past its deadline with a reader and no open in progress takes the reader
  // without opening.
  std::shared_ptr<IndexReader> getReader(uint64_t freshness_us = 0, Clock::time_point deadline = Clock::time_point::max(),
                                         const std::stop_token& stop = {});
  std::shared_ptr<const CommitSnapshot> snapshot() const { return published.load(); }
  std::shared_ptr<Schema> getSchema() const { return snapshot()->schema; }
  // Whether a search ran within idleAfterUs, so a writer publication opens
  // its reader instead of leaving it to the next search.
  bool searchedRecently() const {
    auto now = steadyUs();
    auto last = lastSearchUs.load(std::memory_order_relaxed);
    return last > now || now - last < idleAfterUs;  // another thread may be ahead
  }
  // Opens a reader for a snapshot before it is published, on the publisher's
  // thread (writer commits and schema updates, follower installs). Takes no
  // lock: it only reuses the current reader's segments, and publish() swaps.
  std::shared_ptr<IndexReader> prepare(const CommitSnapshot& snapshot) { return prepare(snapshot, dir); }
  std::shared_ptr<IndexReader> prepare(const CommitSnapshot& snapshot, Directory& source);
  // Publishes a durable snapshot. With a reader from prepare() searches switch
  // to it before the snapshot is advertised, so none of them reopens; without
  // one (an idle collection, a writer reopening an existing index, a failed
  // prepare), the first search that needs it reopens. `idle`: the publisher
  // skipped prepare() because no search ran within idleAfterUs. The installed
  // reader is then released with the advertisement: kept, it would hold the
  // segments this and later snapshots retire, and their storage, until the
  // next search.
  void publish(std::shared_ptr<const CommitSnapshot> snapshot, std::shared_ptr<IndexReader> opened = {},
               bool idle = false);
  std::string resolvedSchema();
  void close() noexcept {
    {
      std::lock_guard lock(indexReaderMutex);  // a waiter then sees it before it sleeps
      admission.store(1, std::memory_order_release);
    }
    readerChanged.notify_all();
  }
  bool isClosed() const { return admission.load(std::memory_order_acquire) == 1; }
  // Tests only: the next search opens its reader with this cache.
  void testSetFilterCache(std::shared_ptr<FilterCache> cache);
  // Quiescent tests only: clear the physical namespace and cache together.
  void testReset();
};

}
