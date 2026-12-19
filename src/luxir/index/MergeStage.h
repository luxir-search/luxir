// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/api/luxir_types.hpp"
#include "luxir/reader/SegmentCore.h"

namespace luxir {

class FSDirectory;
class MergeReservations;

class MergeStagePool {
  friend class MergeStage;
  mutable std::mutex mutex;
  api::ObjectMergeStageStats counts;
  uint64_t stranded = 0; // Failed removals keep their charge until startup clears scratch.

public:
  const uint64_t limit;
  const uint64_t cacheBytes;

  MergeStagePool(uint64_t limit, uint64_t cacheBytes, const std::filesystem::path& scratch);
  api::ObjectMergeStageStats stats() const;
};

// Selection owns the charge. The worker must drop its private readers before
// this owner removes the directory and returns the charge.
class MergeStage {
  enum class Decision { DISABLED, READY, LIMIT, BUSY, SPACE, RAM };
  MergeStagePool* pool;
  Decision decision = Decision::DISABLED;
  uint64_t bytes = 0, reservedAtDecision = 0;
  std::optional<uint64_t> freeBytes;
  bool charged = false;
  std::filesystem::path tree;
  std::unique_ptr<FSDirectory> local;

  void clear() noexcept;
  void fallback(Decision reason);

public:
  struct Input {
    uint64_t id, epoch;
    SegmentCore::Source layout;
    std::span<const FileDescriptor> descriptors;
  };

  explicit MergeStage(MergeStagePool* pool);
  ~MergeStage();
  bool enabled() const { return pool && pool->limit; }
  bool ready() const { return decision == Decision::READY; }
  bool busy() const { return decision == Decision::BUSY; }
  void admit(uint64_t needed);
  void defer();
  void useCache();
  void handoff();
  void failed();
  std::string diagnostics() const;
  std::vector<std::shared_ptr<SegmentCore>> load(Directory& source, std::span<const Input> inputs,
                                                MergeReservations& ram, std::stop_token stop);
};

} // namespace luxir
