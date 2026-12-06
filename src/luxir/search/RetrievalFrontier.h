// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <tuple>
#include "RetrievalBatch.h"
#include "luxir/store/ReadRound.h"

namespace luxir {

class RetrievalBatch::Frontier {
  using Key = std::tuple<uintptr_t, PartKind, uint64_t, uint64_t>;
  ReadScope& scope;
  std::optional<ReadRound> round;
  std::pmr::map<Key, size_t> slots;

public:
  Frontier(ReadScope& scope, std::pmr::memory_resource& scratch) : scope(scope), slots(&scratch) {}
  size_t require(ReadRange range);
  bool pending() const { return round.has_value(); }
  void submit();
  std::exception_ptr wait(bool retryPinLimit);
  ReadView view(size_t slot) const { return round->view(slot); }
  void adopt() { round->adopt(); }
};

} // namespace luxir
