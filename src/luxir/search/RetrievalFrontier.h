// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <tuple>
#include "RetrievalBatch.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"

namespace luxir {

class RetrievalBatch::Frontier {
  using Key = std::tuple<uintptr_t, PartKind, uint64_t, uint64_t>;
  ReadScope& scope;
  std::optional<ReadRound> round;
  std::pmr::map<Key, size_t> slots;

public:
  class Probe {
    ReadView resident; // Inline view protected by the scope.
    std::optional<size_t> slot; // Required range when the inline view was unavailable.

  public:
    Probe(ReadScopeAccess& pins, Frontier& frontier, const ReadRange& range, bool probe) {
      if (probe) {
        if (auto view = pins.tryPin(range)) {
          resident = *view;
          return;
        }
      }
      slot = frontier.require(range);
    }

    ReadView view(const Frontier& frontier) const { return slot ? frontier.view(*slot) : resident; }
  };

  Frontier(ReadScope& scope, std::pmr::memory_resource& scratch) : scope(scope), slots(&scratch) {}
  size_t require(ReadRange range);
  bool pending() const { return round.has_value(); }
  void submit();
  std::exception_ptr wait(bool retryPinLimit);
  ReadView view(size_t slot) const { return round->view(slot); }
  void adopt() { round->adopt(); }
};

} // namespace luxir
