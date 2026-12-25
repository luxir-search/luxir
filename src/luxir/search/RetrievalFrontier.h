// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <tuple>
#include "RetrievalBatch.h"
#include "luxir/reader/OrdinalReadObserver.h"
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
};

namespace retrieval {

inline std::optional<ReadView> tryOrdinalPart(ReadScopeAccess& pins, const ReadRange& range) {
  auto view = pins.tryPin(range);
  if (view) observeOrdinalRead([&] { return range; });
  return view;
}

// Keep a resident part pinned and put just the missing parts in the same wave.
template <class Frontier>
class WholeRead {
  std::optional<typename Frontier::Probe> blocks;
  typename Frontier::Probe offsets;

  WholeRead(Frontier& wave, ReadRange blocks, ReadRange offsets, bool whole, auto&& probe)
      : blocks(whole ? std::optional<typename Frontier::Probe>(std::in_place, probe(blocks), wave, blocks)
                     : std::nullopt),
        offsets(probe(offsets), wave, offsets) {}

public:
  WholeRead(Frontier& wave, ReadRange blocks, ReadRange offsets, bool whole,
            std::optional<ReadView> blockView, std::optional<ReadView> offsetView)
      : blocks(whole ? std::optional<typename Frontier::Probe>(std::in_place, blockView, wave, blocks) : std::nullopt),
        offsets(offsetView, wave, offsets) {}

  WholeRead(Frontier& wave, ReadScopeAccess request, ReadScopeAccess stage,
            ReadRange blocks, ReadRange offsets, bool whole = true)
      : WholeRead(wave, blocks, offsets, whole, [&](const ReadRange& range) {
          if (auto view = request.tryHeld(range)) {
            observeOrdinalRead([&] { return range; });
            return view;
          }
          return tryOrdinalPart(stage, range);
        }) {}

  bool hasBlocks() const { return blocks.has_value(); }
  ReadView blockView(const Frontier& wave) const { return blocks->view(wave); }
  ReadView offsetView(const Frontier& wave) const { return offsets.view(wave); }
};

} // namespace retrieval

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

// Split only after the attempt has released its frontier and returned a pure pin refusal.
template<class Item, class Attempt, class Split, class Check>
void splitRefusedRead(std::span<Item> items, const Attempt& attempt, const Split& split, const Check& check) {
  if (items.empty()) return;
  auto refusal = attempt(items);
  if (!refusal) return;
  check();
  if (items.size() > 1) {
    auto middle = items.size() / 2;
    splitRefusedRead(items.first(middle), attempt, split, check);
    splitRefusedRead(items.subspan(middle), attempt, split, check);
  } else if (auto halves = split(items.front())) {
    auto pieces = std::span<Item>(*halves);
    splitRefusedRead(pieces.first(1), attempt, split, check);
    splitRefusedRead(pieces.last(1), attempt, split, check);
  } else {
    std::rethrow_exception(refusal);
  }
}

} // namespace luxir
