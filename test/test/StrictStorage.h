// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <set>

#include "luxir/store/DelegatingDirectory.h"

namespace luxir::test {

class StrictReadObserver;

enum class StrictWholeFiles { COUNT, DENY };

// Shared by the views of a factory. Parts and accesses are keyed by file name.
class StrictStorageCounters {
public:
  struct FileStats {
    uint64_t wholeFileAccesses = 0;
    uint64_t sizeRequests = 0;  // InputFile::size() calls on files opened without a size.
    uint64_t checks = 0;  // Logical scope asks, including resident pins and advisory ranges.
    std::set<std::pair<uint64_t, uint64_t>> parts;
    std::set<std::pair<uint64_t, uint64_t>> metadataParts;
  };

private:
  std::shared_ptr<AllocationAccount> allocations;
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<cache::CacheCore> engine; // Unwrapped engine, for quiescent borrower-lifetime checks.
  std::shared_ptr<StrictReadObserver> observer;
  mutable std::mutex mutex;
  std::map<std::string, FileStats, std::less<>> files;
  std::function<void(std::string_view, ReadExtent, PartKind)> checkObserver;
  uint64_t checks = 0;
  std::map<PartKind, uint64_t> checksByKind;
  std::atomic<uint64_t> injectedFailures{0};

public:
  struct ReadCounts {
    uint64_t virtualPins; // Production inline hits bypass the virtual seam.
    uint64_t rounds;
    uint64_t ledgers;
    uint64_t pendingDocsRounds;
  };
  // Selected before creating test nodes; explicit reference fixtures are unaffected.
  static inline bool productionEngine = false;
  // Headroom is off by default: the oracle exercises exact pin entitlement and forced reclamation.
  explicit StrictStorageCounters(uint64_t chunkBytes = 64ULL << 10, double mergeAmplification = 1.25,
                                 bool headroom = false, std::shared_ptr<AllocationAccount> account = {},
                                 std::shared_ptr<AllocationAccount> metadata = {});
  uint64_t sourceReads() const;
  uint64_t sourceCalls() const;
  uint64_t sourceBytes() const;
  ReadCounts readCounts() const;
  uint64_t discardUnpinned(); // Reference churn or a forced production eviction pass; returns bytes discarded.
  void observeRounds(std::function<void(std::span<const cache::CacheRead>)> observe);
  void observeAdvice(std::function<void(std::span<const cache::CacheRead>)> observe);
  void observeChecks(std::function<void(std::string_view, ReadExtent, PartKind)> observe);
  std::shared_ptr<InputFile> image(std::shared_ptr<ReadSource> source);
  FileStats fileStats(std::string_view name) const;
  uint64_t totalChecks() const;
  uint64_t checksOf(PartKind kind) const;
  void logSummary() const;

  // The next `count` scope checks throw
  // FileIOException instead of reaching the delegate, as a failed request would.
  void failNextRounds(uint64_t count) { injectedFailures.store(count); }
  bool takeInjectedFailure() noexcept {
    auto left = injectedFailures.load();
    while (left && !injectedFailures.compare_exchange_weak(left, left - 1)) {}
    return left != 0;
  }

  void wholeFile(std::string_view name);
  void sizeRequested(std::string_view name);
  void checked(std::string_view name, ReadExtent extent, PartKind kind, bool metadata);
};

class StrictDirectory : public DelegatingDirectory {
  std::shared_ptr<StrictStorageCounters> counters;
  StrictWholeFiles mode;

public:
  StrictDirectory(std::shared_ptr<Directory> inner, std::shared_ptr<StrictStorageCounters> counters,
                  StrictWholeFiles mode = StrictWholeFiles::COUNT)
      : DelegatingDirectory(std::move(inner)), counters(std::move(counters)), mode(mode) {}

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override;
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override;
  Capabilities capabilities() const override { return delegate->capabilities() & ~HARD_LINK; }
};

class StrictLayer : public DelegatingDirFactory {
  StrictWholeFiles mode;

public:
  const std::shared_ptr<StrictStorageCounters> counters = std::make_shared<StrictStorageCounters>();

  StrictLayer(std::unique_ptr<DirectoryFactory> inner, StrictWholeFiles mode)
      : DelegatingDirFactory(std::move(inner)), mode(mode) {}
  ~StrictLayer() override;

  bool exclusive() const override { return delegate->exclusive(); }
  std::shared_ptr<Directory> wrapDirectory(std::shared_ptr<Directory> dir) const {
    return std::make_shared<StrictDirectory>(std::move(dir), counters, mode);
  }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    return wrapDirectory(delegate->directory(root, path, std::move(options)));
  }
  std::string describe() const override { return "strict(" + delegate->describe() + ")"; }
};

// Borrows dir for a reader open using the test run's configured storage layer.
std::shared_ptr<Directory> strictReadDirectory(Directory& dir);

} // namespace luxir::test
