// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <set>

#include "luxir/store/DelegatingDirectory.h"

namespace luxir::test {

class BatchGate;
class StrictReadObserver;

enum class StrictWholeFiles { COUNT, DENY };

// Shared by the views of a factory. Parts and accesses are keyed by file name.
class StrictStorageCounters {
public:
  struct FileStats {
    uint64_t acquires = 0;
    uint64_t metadataAcquires = 0;
    uint64_t acquiredBytes = 0;
    uint64_t wholeFileAccesses = 0;
    uint64_t sizeRequests = 0;  // InputFile::size() calls on files opened without a size.
    uint64_t checks = 0;  // Logical scope asks, including resident pins and advisory ranges.
    // A submission is one single acquire or one batch, whatever its size,
    // numbered in issue order across all files. These legacy counters describe
    // logical asks, not the reference engine's physical source submissions.
    uint64_t batches = 0;
    uint64_t submissions = 0;
    uint64_t firstSubmission = 0;
    uint64_t lastSubmission = 0;
    std::set<std::pair<uint64_t, uint64_t>> parts;
    std::set<std::pair<uint64_t, uint64_t>> metadataParts;
  };

  struct LiveStats {
    uint64_t holds = 0;
    uint64_t bytes = 0;
    uint64_t peakHolds = 0;
    uint64_t peakBytes = 0;
  };

private:
  std::shared_ptr<AllocationAccount> allocations;
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<StrictReadObserver> observer;
  mutable std::mutex mutex;
  std::map<std::string, FileStats, std::less<>> files;
  std::map<std::string, std::shared_ptr<BatchGate>, std::less<>> batchGates;
  LiveStats live;
  uint64_t submissions = 0;
  uint64_t checks = 0;
  std::atomic<uint64_t> injectedFailures{0};

public:
  // Selected before creating test nodes; explicit reference fixtures are unaffected.
  static inline bool productionEngine = false;
  StrictStorageCounters();
  uint64_t sourceReads() const;
  void observeRounds(std::function<void(std::span<const cache::CacheRead>)> observe);
  std::shared_ptr<InputFile> image(std::shared_ptr<ReadSource> source);
  FileStats fileStats(std::string_view name) const;
  LiveStats liveStats() const;
  uint64_t totalSubmissions() const;
  uint64_t totalChecks() const;
  void logSummary() const;

  // The next `count` legacy rounds or scope checks throw
  // FileIOException instead of reaching the delegate, as a failed request would.
  void failNextRounds(uint64_t count) { injectedFailures.store(count); }
  bool takeInjectedFailure() noexcept {
    auto left = injectedFailures.load();
    while (left && !injectedFailures.compare_exchange_weak(left, left - 1)) {}
    return left != 0;
  }

  void wholeFile(std::string_view name);
  void sizeRequested(std::string_view name);
  // Gate future batches on a named file, including handles already open.
  void gateBatches(std::string name, std::shared_ptr<BatchGate> gate);
  std::shared_ptr<BatchGate> submitted(std::string_view name, bool batch);
  void acquired(std::string_view name, ByteRange range);
  void checked(std::string_view name, ByteRange range);
  void released(uint64_t length) noexcept;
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
