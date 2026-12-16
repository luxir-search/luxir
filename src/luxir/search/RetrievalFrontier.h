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
  bool submitted = false; // A retained view can outlive the wave that filled it.
  std::pmr::map<Key, size_t> slots;

public:
  class Probe {
    ReadView resident; // Inline view protected by the scope.
    std::optional<size_t> slot; // Required range when the inline view was unavailable.

  public:
    Probe(std::optional<ReadView> view, Frontier& frontier, const ReadRange& range) {
      if (view) resident = *view;
      else slot = frontier.require(range);
    }

    Probe(ReadScopeAccess& pins, Frontier& frontier, const ReadRange& range, bool probe)
        : Probe(probe ? pins.tryPin(range) : std::nullopt, frontier, range) {}

    ReadView view(const Frontier& frontier) const { return slot ? frontier.view(*slot) : resident; }
  };

  Frontier(ReadScope& scope, std::pmr::memory_resource& scratch) : scope(scope), slots(&scratch) {}
  size_t require(ReadRange range);
  bool pending() const { return round && !submitted; }
  void submit();
  void discard() noexcept { if (round) round->discard(); }
  std::exception_ptr wait(bool retryPinLimit);
  ReadView view(size_t slot) const { return round->view(slot); }
  void adopt() { round->adopt(); }
};

// The frontier is gone before a refused attempt returns to its caller.
template<class Prepare, class Consume>
std::exception_ptr RetrievalBatch::readAttempt(ReadScope& scope, bool retryPinLimit,
                                                const Prepare& prepare, const Consume& consume) {
  checkCancelled();
  Frontier reads(scope, scratch);
  prepare(reads);
  if (auto refusal = settle(reads, nullptr, retryPinLimit)) return refusal;
  consume(reads);
  return {};
}

} // namespace luxir
