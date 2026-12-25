// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "RetrievalOrdinalArrays.h"

namespace luxir {

class RetrievalBatch::OrdinalArrayTile {
public:
  using Window = OrdinalArrayRun::Window;
  using Cursor = OrdinalArrayRun::Cursor;
  using DictionaryKey = std::pair<uintptr_t, uintptr_t>;
  using BlockKey = std::pair<DictionaryKey, int32_t>;

  struct Read {
    Window window;
    std::optional<Frontier::Probe> view;
    std::optional<retrieval::WholeRead<Frontier>> preload;
    uint64_t offset = 0; // Position in a coalesced record read.
  };

  struct Group {
    std::span<const TermKey> keys;
    BlockExtent extent;
    bool retry = false;
  };

  static DictionaryKey dictionaryKey(const TermKey& key) {
    return std::pair((uintptr_t)key.reader, (uintptr_t)key.field);
  }
  static BlockKey blockKey(const TermKey& key) { return {dictionaryKey(key), key.block}; }
  static auto key(const TermKey& key) { return std::pair(blockKey(key), key.ordinal); }

  explicit OrdinalArrayTile(RetrievalBatch& batch);
  bool retire(OrdinalArrayRuns& ready, bool blocksPending);
  bool active() const { return !planned.empty(); }
  bool hasKeys() const { return frozen && !keys.empty(); }
  bool pendingResiduals() const { return !residuals.empty(); }
  void plan(OrdinalArrayRuns& ready, ArrayReadBudget& budget);
  void planResiduals(ArrayReadBudget& budget);
  std::span<Read> wave() { return reads; }
  void prepare(ArrayReadBudget& budget, ReadScopeAccess& request, ReadScopeAccess& local, Frontier& frontier);
  void consume(const Frontier& frontier);
  void consume(Window window, ReadView bytes);
  void finishWave();
  std::span<Group> groups(bool blocksPending);
  void compactGroups();
  void checkGrouping(size_t count = 1);

private:
  RetrievalBatch& batch;
  std::pmr::vector<Read> reads;
  std::pmr::vector<std::pair<OrdinalArrayRun*, Cursor>> planned; // Committed together when keys freeze.
  std::pmr::vector<Window> residuals; // One copied record and remaining selection per entry.
  size_t nextResidual = 0;
  std::pmr::vector<TermKey> keys;
  std::pmr::map<BlockKey, BlockExtent> located;
  std::pmr::vector<Group> activeGroups; // At most one dictionary batch.
  size_t nextKey = 0;
  uint32_t grouped = 0;
  bool frozen = false;

  void decode(const Window& window, ReadView bytes, TermsEnum& terms);
  void consume(Window window, ReadView bytes, TermsEnum& terms);
  void sort(std::span<TermKey> selected);
};

} // namespace luxir
