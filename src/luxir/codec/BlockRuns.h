// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <span>
#include <vector>

#include "luxir/util/luxir_util.h"

namespace luxir {

// The run structure of one column block: its values as maximal runs of equal
// values, independent of what a value is. Run r's value lives wherever the
// caller keeps it, indexed by r (the RUNS numeric block kind packs them
// after this layout); ordinal columns can keep ords the same way.
//
// Layout, all unaligned little-endian uint16:
//   frames(count) entries: the run that holds each FRAME-aligned rank, a skip
//     table that bounds a point read's search to the runs of one frame
//   runs entries: each run's end rank (exclusive), ascending, the last count
// so a block takes 2 * (frames + runs) bytes besides its run values.
class BlockRuns {
  const char* data = nullptr;
  uint32_t count = 0;
  uint32_t runs = 0;

  uint32_t first(uint32_t frame) const {
    return loadUnaligned<uint16_t>(data + frame * sizeof(uint16_t));
  }

public:
  static constexpr uint32_t FRAME = 128;
  static constexpr uint32_t MAX_COUNT = UINT16_MAX;

  static uint32_t frames(uint32_t count) { return (count + FRAME - 1) / FRAME; }

  static uint64_t bytes(uint32_t count, uint32_t runs) {
    return (uint64_t)(frames(count) + runs) * sizeof(uint16_t);
  }

  BlockRuns() = default;
  BlockRuns(const char* data, uint32_t count, uint32_t runs)
      : data(data), count(count), runs(runs) {
    assert(count > 0 && count <= MAX_COUNT && runs > 0 && runs <= count);
  }

  uint32_t size() const { return runs; }

  // Run r holds ranks [begin(r), end(r)).
  uint32_t end(uint32_t run) const {
    assert(run < runs);
    return loadUnaligned<uint16_t>(data + (frames(count) + run) * sizeof(uint16_t));
  }

  uint32_t begin(uint32_t run) const { return run == 0 ? 0 : end(run - 1); }

  // Whether the layout is one a writer produces: the ends strictly
  // ascending to count, and each frame's entry the run that holds its first
  // rank. Readers that check what they read (NumericPointBlock,
  // IntColReader::encodedBlock) call this once per block, at one pass over
  // the entries; runAt and forEach stay inside the layout for any bytes,
  // but only a valid one gives them the values.
  bool valid() const {
    uint32_t previous = 0;
    for (uint32_t run = 0; run < runs; run++) {
      uint32_t stop = end(run);
      if (stop <= previous) return false;
      previous = stop;
    }
    if (previous != count) return false;
    uint32_t run = 0;
    for (uint32_t frame = 0; frame < frames(count); frame++) {
      while (end(run) <= frame * FRAME) run++;
      if (first(frame) != run) return false;
    }
    return true;
  }

  // The run holding `rank`: a search among the runs of its frame only,
  // [first(frame), hi] where run hi holds the next frame's first rank (or
  // is the last run), so end(hi) > rank. The answer is first(frame) plus
  // the ends in [first(frame), hi) at or below rank: counted without a
  // data-dependent branch where the frame has at most three boundaries
  // (the common case), searched where it has more. The frame entries are
  // clamped to the runs, so damaged ones cannot steer a read past the
  // layout: the answer is then some run below runs, not the right one.
  uint32_t runAt(uint32_t rank) const {
    assert(rank < count);
    uint32_t frame = rank / FRAME;
    uint32_t hi = runs - 1;
    if (frame + 1 < frames(count)) hi = std::min(hi, first(frame + 1));
    uint32_t lo = std::min(first(frame), hi);
    if (hi - lo <= 3) [[likely]] {
      uint32_t run = lo;
      for (uint32_t i = 0; i < 3; i++) run += end(std::min(lo + i, hi)) <= rank;
      return std::min(run, hi);
    }
    while (hi - lo > 4) {
      uint32_t mid = lo + (hi - lo) / 2;
      if (end(mid) <= rank) lo = mid + 1;
      else hi = mid;
    }
    while (lo < hi && end(lo) <= rank) lo++;
    return lo;
  }

  // f(run, begin, end) for each run that meets [begin, end), clipped to it,
  // in rank order. Each call covers at least one rank and names a run below
  // runs, whatever the ends hold: the last run reaches `end`, and an end at
  // or below the rank it should pass is read as the next rank.
  template <class F>
  LUXIR_INLINE void forEach(uint32_t begin, uint32_t end, F&& f) const {
    assert(begin <= end && end <= count);
    if (begin == end) return;
    for (uint32_t run = runAt(begin), at = begin; at < end; run++) {
      uint32_t stop = end;
      if (run + 1 < runs) stop = std::clamp(this->end(run), at + 1, end);
      f(run, at, stop);
      at = stop;
    }
  }

  // Writer side.

  // Runs in `values`.
  template <class T>
  static uint32_t countRuns(std::span<const T> values) {
    uint32_t n = values.empty() ? 0 : 1;
    for (size_t i = 1; i < values.size(); i++) n += values[i] != values[i - 1];
    return n;
  }

  // Appends the layout of `values` to `out`, and each run's value to
  // `runValues`.
  template <class T>
  static void encode(std::span<const T> values, std::vector<char>& out,
                     std::vector<T>& runValues) {
    assert(!values.empty() && values.size() <= MAX_COUNT);
    uint32_t n = (uint32_t)values.size();
    runValues.clear();
    std::vector<uint16_t> ends;
    std::vector<uint16_t> firsts(frames(n));
    for (uint32_t i = 0; i < n; i++) {
      if (i == 0 || values[i] != values[i - 1]) {
        if (i > 0) ends.push_back((uint16_t)i);
        runValues.push_back(values[i]);
      }
      if (i % FRAME == 0) firsts[i / FRAME] = (uint16_t)(runValues.size() - 1);
    }
    ends.push_back((uint16_t)n);
    size_t at = out.size();
    out.resize(at + (firsts.size() + ends.size()) * sizeof(uint16_t));
    memcpy(out.data() + at, firsts.data(), firsts.size() * sizeof(uint16_t));
    memcpy(out.data() + at + firsts.size() * sizeof(uint16_t), ends.data(),
           ends.size() * sizeof(uint16_t));
  }
};

} // namespace luxir
