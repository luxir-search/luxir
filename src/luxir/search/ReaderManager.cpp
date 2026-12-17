// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ReaderManager.h"
#include "luxir/reader/OwnershipShape.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"

namespace luxir {

ReaderManager::ReaderManager(Directory& dir, FilterCacheConfig config)
    : dir(dir), lastSearchUs(steadyUs()), originalFilterCacheConfig(config),
      filterCache(std::make_shared<FilterCache>(config)) {}

void ReaderManager::throwClosed() {
  throw ApiError(ErrorKind::UNAVAILABLE, "reader_closed", "reader manager is closed");
}

std::shared_ptr<IndexReader> ReaderManager::prepare(const CommitSnapshot& snapshot, Directory& source) {
  ReadFrameBinding binding(ReadFrame::independent());
  MetricWork metric(*metrics, MetricStage::READER_REFRESH);
  auto started = std::chrono::steady_clock::now();
  checkOpen();
  // No lock: searches and a search-side reopen proceed while this opens. The
  // previous reader only lends its segments; publish() swaps under the lock.
  auto previous = indexReader.load(std::memory_order_acquire);
  Signal::emit("indexReaderPreparing", this);
  auto prepared = std::make_shared<IndexReader>(source, snapshot, previous.get(), filterCache);
  if (auto nanos = nanosSince(started); logs::slow(logs::settings().slowIndexMs, nanos)) {
    LOG_INFO("slow reader prepare: collection='{}' took={:.0f}ms segments={}", logName, logs::millis(nanos),
             prepared->segments().size());
  }
  return prepared;
}

void ReaderManager::publishReader(std::shared_ptr<IndexReader> reader) {
  auto previous = indexReader.load(std::memory_order_relaxed);
  if (!previous || reader->snapshot->core != previous->snapshot->core) filterCache->onReaderPublished(*reader);
  indexReader.store(std::move(reader), std::memory_order_release);
}

void ReaderManager::publish(std::shared_ptr<const CommitSnapshot> snapshot, std::shared_ptr<IndexReader> opened) {
  std::unique_lock lock(indexReaderMutex, std::defer_lock);
  if (opened) {
    // A durable snapshot still publishes after close(); a closed manager
    // serves no searches, so its reader is dropped rather than thrown on.
    lock.lock();
    assert(opened->commitId() == snapshot->id.index_gen && opened->schema() == snapshot->schema);
    if (!isClosed()) publishReader(std::move(opened));
  }
  // Hints precede the owning state: a fast-path miss may reopen early, but
  // satisfied searches acquire only the reader and plain scalar atomics.
  lastAdvertisedCommitTime.store(snapshot->commitTime, std::memory_order_relaxed);
  publishedSchemaGen.store(snapshot->schema->gen_, std::memory_order_relaxed);
  published.store(std::move(snapshot), std::memory_order_release);
}

void ReaderManager::testSetFilterCache(std::shared_ptr<FilterCache> cache) {
  std::lock_guard lock(indexReaderMutex);
  filterCache = std::move(cache);
  indexReader.store(nullptr, std::memory_order_release);
}

void ReaderManager::testReset() {
  std::lock_guard lock(indexReaderMutex);
  admission.store(freshness ? 2 : 0);
  if (freshness) freshness->observedAt.store(-1);
  published.store(nullptr);
  indexReader.store(nullptr, std::memory_order_release);
  filterCache = std::make_shared<FilterCache>(originalFilterCacheConfig);
}

// A newer commit exists and the caller wants it (freshness_us == 0: always the
// newest; otherwise only once the reader's commit is older than that). Under the
// reader lock, a newest-wanted reader is also stale behind the published snapshot.
bool ReaderManager::stale(const IndexReader& reader, uint64_t freshness_us, bool checkPublished) const {
  if (checkPublished && !freshness_us) {
    auto current = published.load(std::memory_order_acquire);
    if (current && current->id.index_gen != reader.commitId()) return true;
  }
  if (lastAdvertisedCommitTime.load(std::memory_order_relaxed) <= reader.commitTime()) return false;
  if (freshness_us == 0) return true;
  auto now = (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
  return now - reader.commitTime() > freshness_us;
}

bool ReaderManager::schemaChanged(const IndexReader& reader) const {
  return publishedSchemaGen.load(std::memory_order_relaxed) > reader.schema()->gen_;
}

std::shared_ptr<IndexReader> ReaderManager::getReader(uint64_t freshness_us) {
  // Mark the collection searched, writing the shared line at most once per
  // SEARCH_MARK_US.
  auto nowSteady = steadyUs();
  if (auto last = lastSearchUs.load(std::memory_order_relaxed); nowSteady >= last + SEARCH_MARK_US)
    lastSearchUs.store(nowSteady, std::memory_order_relaxed);

  // Same byte load and branch as the local closed check; no clock or policy load on local storage.
  if (admission.load(std::memory_order_acquire)) return getFreshReader();
  // Fast path, no lock. Publication opens the reader before it advertises the
  // snapshot, so this normally holds right after every commit.
  auto reader = indexReader.load(std::memory_order_acquire);
  if (reader && !stale(*reader, freshness_us, false) && !schemaChanged(*reader)) return reader;

  return openReader(freshness_us);
}

std::shared_ptr<IndexReader> ReaderManager::openReader(uint64_t freshness_us) {
  // The publication-time open was skipped (an idle collection, a writer
  // reopening an existing index) or failed. One thread reopens; the others
  // need the new snapshot (freshness or schema), so they wait, and are counted.
  std::unique_lock readerLock(indexReaderMutex, std::try_to_lock);
  if (!readerLock.owns_lock()) {
    MetricWork wait(*metrics, MetricStage::READER_WAIT);
    readerLock.lock();
  }
  auto reader = indexReader.load(std::memory_order_acquire);
  if (!reader || stale(*reader, freshness_us, true) || schemaChanged(*reader)) {
    ReadFrameBinding binding(ReadFrame::independent());
    MetricWork metric(*metrics, MetricStage::READER_REFRESH);
    auto started = std::chrono::steady_clock::now();
    auto openPublished = [&](IndexReader* previous) {
      for (;;) {
        checkOpen();
        auto snapshot = published.load();
        if (!snapshot) throw ApiError(ErrorKind::UNAVAILABLE, "snapshot_unavailable", "no snapshot installed");
        try {
          Signal::emit("indexReaderOpening", this);
          return std::make_shared<IndexReader>(dir, *snapshot, previous, filterCache);
        } catch (...) {
          if (snapshot == published.load()) throw;
        }
      }
    };
    auto opened = openPublished(reader.get());
    Signal::emit("indexReaderOpened", this);
    // Hints can run ahead of published; the reopen path follows owning state.
    while (published.load()->schema->gen_ > opened->schema()->gen_) opened = openPublished(opened.get());
    reader = std::move(opened);
    publishReader(reader);
    // Searches that need the new reader wait on this reopen.
    if (auto nanos = nanosSince(started); logs::slow(logs::settings().slowIndexMs, nanos)) {
      LOG_INFO("slow reader refresh: collection='{}' took={:.0f}ms segments={} (searches needing it waited)",
               logName, logs::millis(nanos), reader->segments().size());
    }
  }
  return reader;
}

void ReaderManager::enableFreshness(SnapshotFreshnessPolicy policy, Now now) {
  if (policy.poll.count() <= 0 || policy.poll >= policy.margin || policy.margin >= policy.retention) {
    throw std::invalid_argument("shared-store freshness requires 0 < poll < margin < retention");
  }
  freshness = std::make_unique<Freshness>(policy, std::move(now));
  admission.store(2, std::memory_order_release);
}

bool ReaderManager::observed(const std::shared_ptr<const CommitSnapshot>& snapshot, Clock::time_point started) {
  if (!freshness || isClosed() || published.load() != snapshot) return false;
  auto time = std::chrono::duration_cast<std::chrono::milliseconds>(started.time_since_epoch()).count();
  auto previous = freshness->observedAt.load(std::memory_order_relaxed);
  while (previous < time && !freshness->observedAt.compare_exchange_weak(previous, time, std::memory_order_release)) {}
  freshness->observations.fetch_add(1, std::memory_order_relaxed);
  return true;
}

ReaderManager::FreshnessStats ReaderManager::freshnessStats() const {
  FreshnessStats out;
  if (!freshness) return out;
  out.policy = freshness->policy;
  auto observed = freshness->observedAt.load(std::memory_order_acquire);
  out.observed = observed >= 0;
  out.ageMs = out.observed ? (uint64_t)std::max((int64_t)0, freshness->time() - observed) : 0;
  out.lagMs = out.ageMs > (uint64_t)out.policy.poll.count() ? out.ageMs - out.policy.poll.count() : 0;
  out.admissible = out.observed && !isClosed() && out.ageMs <= (uint64_t)out.policy.margin.count();
  out.observations = freshness->observations.load(std::memory_order_relaxed);
  out.failures = freshness->failures.load(std::memory_order_relaxed);
  out.rejections = freshness->rejections.load(std::memory_order_relaxed);
  return out;
}

void ReaderManager::requireFresh() {
  auto observed = freshness->observedAt.load(std::memory_order_acquire);
  auto age = observed >= 0 ? std::max((int64_t)0, freshness->time() - observed) : -1;
  if (age >= 0 && age <= freshness->policy.margin.count()) return;
  freshness->rejections.fetch_add(1, std::memory_order_relaxed);
  throw ApiError(ErrorKind::UNAVAILABLE, "storage_refresh_stale",
      "shared-store observation is stale: age_ms=" + std::to_string(age)
      + " admission_margin_ms=" + std::to_string(freshness->policy.margin.count()));
}

std::shared_ptr<IndexReader> ReaderManager::getFreshReader() {
  for (;;) {
    checkOpen();
    requireFresh();
    auto reader = indexReader.load(std::memory_order_acquire);
    auto current = published.load(std::memory_order_acquire);
    if (!reader || !current || reader->commitId() != current->id.index_gen
        || reader->schema() != current->schema) reader = openReader(0);
    // Opening may outlast the margin. A newer observation must not authorize an older candidate.
    checkOpen();
    requireFresh();
    current = published.load(std::memory_order_acquire);
    if (current && reader->commitId() == current->id.index_gen && reader->schema() == current->schema) return reader;
  }
}

void ReaderManager::SegmentStats::readSpaces(const SegmentCore& core) {
  for (size_t i = 1; i < core.spaces().size(); i++) {
    // From the catalog, so stats never build a shape.
    const auto& space = core.spaces()[i];
    spaces.push_back({std::string(space.path), space.maxDoc, space.ownership.ends.bytes, space.ownership.owners.bytes});
  }
}

ReaderManager::Stats ReaderManager::stats(bool includeSegments, bool includeFiles) {
  Stats out;
  auto current = snapshot();
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(current->bytes, arena);
  auto reader = includeSegments ? indexReader.load() : nullptr;
  out.commitTime = info.commit_time;
  out.indexGen = info.index_gen;
  out.coreGen = info.core_gen;
  out.updateVersion = info.update_version;
  out.schemaGen = info.schema->version.generation();
  out.segments = out.committedSegments = info.segments.size();
  if (includeFiles) out.totalBytes = dir.totalBytes();
  auto copyAux = [](const api::AuxIndexInfo& aux) {
    AuxStats result;
    result.kind = aux.kind;
    result.field = aux.field;
    result.name = aux.name;
    result.gen = aux.gen;
    result.commitTime = aux.commit_time;
    result.builtCoreGen = aux.built_core_gen;
    for (const auto& file : aux.files) {
      result.files.emplace_back(file.name);
      result.bytes += file.size;
    }
    return result;
  };
  for (const auto& aux : info.aux_indexes) out.auxIndexes.push_back(copyAux(aux));
  for (const auto& seg : info.segments) {
    out.maxDocs += seg.max_doc;
    out.liveDocs += seg.live_docs;
    if (!includeSegments) continue;
    SegmentStats result;
    result.segId = seg.seg_id;
    result.creatorEpoch = seg.creator_epoch;
    result.liveGen = seg.live_gen;
    result.minUpdateVersion = seg.min_version;
    result.maxUpdateVersion = seg.max_version;
    result.firstCommitTime = seg.commit_time;
    result.schemaGen = seg.schema.version.generation();
    result.indexSort = describe(indexSortFromManifest(seg.index_sort));
    result.maxDoc = seg.max_doc;
    result.liveDocs = seg.live_docs;
    result.committed = true;
    for (const auto& file : seg.files) result.bytes += file.size;
    for (const auto& aux : seg.overlays) {
      result.overlays.push_back(copyAux(aux));
      result.bytes += result.overlays.back().bytes;
    }
    std::shared_ptr<SegmentCore> core;
    if (reader) {
      if (auto* leaf = reader->findSegment(seg.seg_id)) core = leaf->segmentCoreShared();
    }
    if (!core) core = SegmentCore::create(dir, seg, true);
    if (core) result.readSpaces(*core);
    out.segmentStats.push_back(std::move(result));
  }
  cacheStats(out);
  return out;
}

void ReaderManager::cacheStats(CacheStats& out) const {
  auto cache = filterCache;
  if (!cache) return;
  auto config = cache->configuration();
  out.filterCacheEnabled = config.maxBytes != 0;
  out.filterCacheMaxBytes = config.maxBytes;
  out.filterCacheResidentBytes = cache->bytesUsed();
  out.filterCacheMetadataBytes = cache->metadataBytesUsed();
  out.filterCacheCounters = cache->counters();
}

}
