// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <chrono>
#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <functional>
#include <map>
#include <stop_token>
#include <unordered_map>
#include "luxir/search/ReaderManager.h"
#include "luxir/schema/SchemaCache.h"

namespace luxir {

struct Manifest;

class SnapshotExpiredError : public ApiError {
public:
  SnapshotExpiredError() : ApiError(ErrorKind::NOT_FOUND, "snapshot_expired", "snapshot pin expired") {}
};

// Per-collection snapshot owner. Publishers serialize publish(), then retire
// names no longer owned by the current snapshot or their mutable work.
class CommitSnapshotRegistry {
public:
  using Clock = std::chrono::steady_clock;
  using Now = std::function<Clock::time_point()>;
  struct Policy {
    std::chrono::milliseconds idleTimeout{60'000};
    uint64_t retainedBytes = 1024ULL * 1024 * 1024;
  };
  struct Stats {
    uint64_t pins = 0;
    uint64_t retainedBytes = 0;
    uint64_t idleDrops = 0;
    uint64_t budgetDrops = 0;
  };
private:
  struct Pin {
    std::shared_ptr<const CommitSnapshot> snapshot;
    // Views borrow the owning snapshot's descriptors.
    boost::unordered_flat_map<std::string_view, const FileDescriptor*> files;
    Clock::time_point created;
    Clock::time_point lastRead;
    std::stop_source cancellation;
    // File handles share this lease, even after registry/collection teardown.
    struct OpenFiles {};
    std::shared_ptr<OpenFiles> openFiles = std::make_shared<OpenFiles>();
  };
  struct FileRef {
    uint64_t size;
    uint64_t pins = 0;
    bool retired = false;
    // Latest expiry among superseded snapshots referencing this name. These
    // holds neither consume the follower-pin budget nor expire on pin idle.
    std::optional<Clock::time_point> until = {};
  };
  std::mutex mutex;
  std::mutex retirementMutex; // joins directory access before close returns
  Policy policy;
  Stats counters;
  Now now;
  const std::chrono::milliseconds retention;
  std::stop_source retirementOwner; // Cancels queued remote deletes on detach.
  // One deadline for all history imported from disk, set by the first sweep.
  std::optional<Clock::time_point> historyDeadline;
  std::optional<Clock::time_point> nextExpiry; // Lower bound on outstanding holds.
  // Names whose unlink failed, guarded by retirementMutex, each with the
  // order it was last tried in. A name stays until its unlink succeeds; each
  // retire() first retries the kUnlinkRetriesPerRetire least recently tried.
  // Bounded so a dead store cannot grow it; a writer's open sweep finds what
  // did not fit.
  static constexpr size_t kMaxUnlinkRetries = 4096;
  static constexpr size_t kUnlinkRetriesPerRetire = 64;
  boost::unordered_flat_map<std::string, uint64_t> unlinkFailures;
  uint64_t unlinkTries = 0;
  bool closed = false;
  std::map<CommitId, Pin> pins;
  // The current snapshot's descriptors by name, rebuilt once per publication
  // on the first lookup by identity.
  std::shared_ptr<const CommitSnapshot> indexed;
  boost::unordered_flat_map<std::string_view, const FileDescriptor*> indexedFiles;
  std::unordered_map<std::string, FileRef> files;
public:
  std::shared_ptr<SchemaCache> schemas;
  std::string schemaScope;
  Directory& dir;
  ReaderManager readers;
  // Set once by the collection owner before admitting requests. Runs after
  // each publication and after fail(); it must not throw.
  std::function<void()> onChange;
private:
  void releaseLocked(const CommitId& id, std::vector<std::string>& retired);
  void expireLocked(std::vector<std::string>& retired);
  void enforceBudgetLocked(std::vector<std::string>& retired);
  decltype(pins)::iterator oldestReclaimableLocked();
  void unlink(std::span<const std::string> names) noexcept;
  // The current snapshot's files by name. Caller holds mutex.
  auto currentFilesLocked() -> const decltype(indexedFiles)&;
  // A retirement's unlinks, after a bounded share of the recorded failures.
  void unlinkRetired(std::vector<std::string>& retired) noexcept;
  // Records failures for later retirements. Callers hold retirementMutex.
  void unlinkFiles(std::span<const std::string> names) noexcept;
  void notifyChange() noexcept;
  void sweepOrphans(std::vector<Directory::FileInfo> listing, uint64_t writerEpoch);
  void retireUnreferenced(std::span<const Directory::FileInfo> listing);
  Clock::time_point retentionDeadline();
  void retain(const CommitSnapshot& snapshot, Clock::time_point until);
  void holdLocked(const std::string& name, uint64_t size, Clock::time_point until);
  // The deadline for history imported from disk; empty once it has passed.
  std::optional<Clock::time_point> historyWindowLocked();
  // Holds every listed file the current snapshot does not use, if the listing
  // has older commits. Only for files no later commit can reference again.
  void retainListed(std::span<const Directory::FileInfo> listing, const CommitSnapshot& current);
  // Holds the files of each older commit in the listing, reading its root.
  void retainHistory(std::span<const Directory::FileInfo> listing, const CommitSnapshot& current);
  void requireHeld(const FileDescriptor& descriptor);
  auto openPinned(const CommitId& id, std::string_view name, std::stop_token* cancellation, auto&& open);
public:
  explicit CommitSnapshotRegistry(Directory& dir, FilterCacheConfig config = {}, Now now = Clock::now,
                                  std::shared_ptr<SchemaCache> schemas = {}, std::string schemaScope = "t0",
                                  std::chrono::milliseconds retention = {})
      : now(std::move(now)), retention(retention),
        schemas(schemas ? std::move(schemas) : std::make_shared<SchemaCache>()),
        schemaScope(std::move(schemaScope)), dir(dir), readers(dir, config) {
    if (retention.count() < 0 || retention.count() > INT64_MAX / 1000) throw std::invalid_argument("snapshot retention is out of range");
  }
  std::shared_ptr<const CommitSnapshot> resolve(CommitSnapshot::Bytes bytes, Directory& source);
  std::shared_ptr<const CommitSnapshot> resolve(CommitSnapshot::Bytes bytes) { return resolve(std::move(bytes), dir); }
  ~CommitSnapshotRegistry() { close(); }
  void close() noexcept;
  // The owning writer failed after durable publication: close and notify.
  void fail() noexcept;
  // Stop pins and join retirement while admitted searches retain readers.
  void detach() noexcept;
  // The snapshot's STATE tip must already be installed before publication.
  // `opened` and `idle` as for ReaderManager::publish.
  void publish(std::shared_ptr<const CommitSnapshot> snapshot, std::shared_ptr<IndexReader> opened = {},
               bool idle = false);
  // Installers other than the writer: make `snapshot`'s root durable, publish it
  // with the prepared reader, then retire the previous root and the files only
  // it referenced. Throws before publication if the root may not be durable,
  // without removing a root that already existed.
  void commit(std::shared_ptr<const CommitSnapshot> snapshot, std::shared_ptr<IndexReader> opened);
  std::shared_ptr<const CommitSnapshot> snapshot() const { return readers.snapshot(); }
  // Verifies held files before mapping them into a reader, then publishes.
  // With verify, checks all files; otherwise only marker-named files.
  // Only opening failures retry against a newer root, never hash failures.
  // Returns the marker names read by the attempt that published the reader.
  std::vector<std::string> openLocalSnapshot(bool verify = false);
  struct SharedObservation {
    std::shared_ptr<const CommitSnapshot> snapshot;
    std::shared_ptr<IndexReader> reader; // Empty when the installed tip still matches STATE.
    Clock::time_point started;
  };
  // A reader observation can be prepared concurrently with other collections.
  std::string readSharedTip();
  SharedObservation prepareShared(Clock::time_point started, std::string_view incarnation, std::string_view tip,
                                  bool localWriter = false, bool verify = false);
  bool publishShared(SharedObservation observation);
  // Control executor only: follow the exact STATE tip and confirm catalog selection before publication.
  bool refreshShared(Clock::time_point started, const std::function<bool()>& selected, bool localWriter);
  // Retires what writers before writerEpoch left unreferenced: with the
  // open's own listing, or with a fresh one at any time while the writer that
  // opened the given commit runs.
  void sweepOrphans(Manifest& manifest, uint64_t writerEpoch);
  void sweepOrphans(const CommitSnapshot& opened, uint64_t writerEpoch);
  void sweepOrphans();
  static std::vector<std::string> obsoleteFiles(const CommitSnapshot& previous,
      const CommitSnapshot& next, boost::unordered_flat_set<std::string> retained = {});
  // Pins outlive requests and are shared by all clients of a commit.
  // Stop callbacks run under the pin mutex: only schedule cancellation;
  // never re-enter the registry or perform I/O from a callback.
  std::shared_ptr<const CommitSnapshot> acquire(std::stop_token* cancellation = nullptr);
  std::shared_ptr<InputFile> openFile(const CommitId& id, std::string_view name, std::stop_token* cancellation = nullptr);
  std::shared_ptr<ReadSource> openSource(const CommitId& id, std::string_view name, std::stop_token* cancellation = nullptr);
  // A file by identity (name, size and digest) from the current or any pinned
  // snapshot, without pinning: peers serve verified copies this way.
  std::shared_ptr<InputFile> openFile(const FileDescriptor& descriptor);
  // As openFile(descriptor), for a checksum pass (the scrub): the handle
  // outlives a retirement, so a file retired mid-pass still hashes. Null when
  // the file is held but missing on disk (expected on a read-only node).
  std::shared_ptr<ChecksumReader> openChecksum(const FileDescriptor& descriptor, bool direct);
  bool touch(const CommitId& id, bool activity = true);
  std::chrono::milliseconds pinIdleTimeout();
  // Storage pressure skips current snapshots and open transfers. Retention
  // budget eviction can still revoke any pin to enforce its bound.
  std::optional<Clock::time_point> oldestReclaimablePin();
  bool reclaimOldestPin();
  // Tests only: revoke the oldest pin as budget enforcement would.
  bool testEvictOldest();
  void setPolicy(Policy value);
  Stats stats(bool expire = true);
  void expire();
  void retire(std::span<const std::string> names);
  // True while a pin or a time hold tracks this name.
  bool holds(std::string_view name);
  // Quiescent tests only; retains the owner's identity and joins all cleanup.
  void testReset();
};

}
