// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "IndexRamBudget.h"

namespace luxir {

// The worker owns these leases from placement through swap. A failed purchase
// costs everything this worker would need to buy again after rolling back.
// Other writers' reservations affect availability, never that minimum.
class MergeReservations {
public:
  using Guard = IndexRamBudget::Guard;
  IndexRamBudget& budget;
  Guard permutation, tape, lookup, children, output, workspace, credit, liveInputs;
  int64_t claimBytes = 0;

  explicit MergeReservations(IndexRamBudget& pool)
    : budget(pool), permutation(pool, 0), tape(pool, 0), lookup(pool, 0),
      children(pool, 0), output(pool, 0), workspace(pool, 0), credit(pool, 0), liveInputs(pool, 0) {}

  void resume(IndexRamBudget::MergeDemandRegistration& demand) {
    int64_t wanted = 0;
    auto claim = budget.claimCompletion(demand, wanted);
    if (!claim) throw MergeBudgetBusy(wanted, wanted);
    claimBytes = claim->size();
    credit = std::move(*claim);
  }

  int64_t available() const {
    auto cap = budget.totalBytes();
    return cap ? cap - budget.reservedBytes() + credit.size() : INT64_MAX;
  }
  bool resize(Guard& lease, int64_t wanted) {
    auto delta = wanted - lease.size();
    if (!claimBytes || !delta) return lease.tryResize(wanted);
    if (delta > 0) {
      auto fromClaim = std::min(delta, credit.size());
      if (!lease.tryResize(wanted - fromClaim)) return false;
      credit.transferWorkTo(lease, fromClaim);
    } else {
      lease.transferWorkTo(credit, std::min(-delta, claimBytes - credit.size()));
      lease.tryResize(wanted);
    }
    return true;
  }

  // Split workspace remains part of this merge's completion claim. Return
  // it before another phase tries to spend the same protected bytes.
  void returnWork(Guard& lease) {
    if (lease.size()) resize(lease, 0);
  }

  int64_t maps() const { return permutation.size() + tape.size() + lookup.size() + children.size(); }
  int64_t held() const { return maps() + output.size() + workspace.size() + liveInputs.size(); }
  int64_t minimum(const Guard& lease, int64_t wanted) const {
    return held() - lease.size() + wanted;
  }

  [[noreturn]] void refused(int64_t required, const char* code, std::string_view resource = "serial merge") const {
    int64_t cap = budget.totalBytes();
    if (cap && required > cap) throw MergeBudgetLimit(required, cap, code, resource);
    throw MergeBudgetBusy(required, required);
  }

  void reservePermutation(int32_t rows) {
    require(permutation, permutation.size() + (int64_t)rows * sizeof(int32_t));
  }

  void require(Guard& lease, int64_t wanted, const char* code = "index_sort_order_budget") {
    if (!resize(lease, wanted)) refused(minimum(lease, wanted), code);
  }
};

} // namespace luxir
