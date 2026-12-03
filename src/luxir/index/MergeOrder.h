// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <bit>
#include <functional>

#include "MergeReservations.h"
#include "IndexSortEligibility.h"
#include "MonotoneDestinations.h"
#include "luxir/search/IndexReader.h"

namespace luxir {

// The position in this span is the immutable concatenation ordinal.
struct MergeInput {
  std::shared_ptr<SegmentCore> core;
  std::shared_ptr<const LiveDocs> live = {};
  IndexSortPtr achieved = {};
  IndexSortEligibility eligibility = {};
};

class MergeOrder {
public:
  struct RunStats {
    int32_t chunkRows;
    size_t chunks;
    uint64_t spillBytes;
    int64_t workspaceBytes;
  };
  enum class Class { CONTIGUOUS, MONOTONE, ARBITRARY };

  struct Source {
    const FixedBitSet* live;
    int32_t maxDoc, numLive, base;
    Class kind = Class::CONTIGUOUS;
    std::vector<int32_t> blockRanks; // initial live count before each 64-local word
    std::vector<int32_t> destinations; // arbitrary local order only
    std::unique_ptr<MonotoneDestinations> monotone;

    size_t destinationBytes() const {
      return monotone ? monotone->bytes() : destinations.capacity() * sizeof(int32_t);
    }

    std::vector<int32_t> permutation; // forward locals, only for inverted runs

    int32_t nextLocal(int32_t local) const {
      return live ? live->nextSetBit(local + 1, maxDoc) : local + 1;
    }
    int32_t replayLocal(int32_t& position) const {
      return permutation.empty() ? (position = nextLocal(position)) : permutation[++position];
    }
    bool isLive(int32_t local) const { return !live || live->get(local); }
    int32_t rank(int32_t local) const {
      if (!live) return local;
      size_t index = (uint32_t)local >> 6;
      uint64_t word = live->words[index];
      uint64_t mask = uint64_t(1) << (local & 63);
      return word & mask ? blockRanks[index] + std::popcount(word & (mask - 1)) : -1;
    }
    int32_t mapLocal(int32_t local) const {
      int32_t r = rank(local);
      if (r < 0) return -1;
      if (kind == Class::CONTIGUOUS) return base + r;
      return kind == Class::MONOTONE ? monotone->select(r) : destinations[(size_t)r];
    }
  };

  // A piece is either one source run or an interleaved group. A single
  // source run may have a local permutation.
  struct Piece {
    uint32_t index;
    bool interleaved;
  };

  class Rows {
    const MergeOrder& order;
    size_t extent = 0;
    int32_t dest = 0;
    std::vector<int32_t> positions; // previous local or permutation index, by group slot
    int32_t local = -1;
  public:
    explicit Rows(const MergeOrder& order) : order(order) {}
    size_t scratchBytes() const { return positions.capacity() * sizeof(int32_t); }
    size_t size() const { return (size_t)order.count; }
    void rewind() { extent = 0; dest = 0; local = -1; positions.clear(); }
    uint64_t next();
  };

private:
  MergeReservations& ram;
  int64_t peakReservation = 0;
  std::vector<Source> sources;
  std::vector<Piece> placement;
  struct Group {
    int32_t begin, end;
    std::vector<uint32_t> members;
    std::vector<char> tape;
    uint8_t bits;
  };
  std::vector<Group> groups;
  std::vector<uint32_t> memberSlots; // placement-only, indexed by physical ordinal
  size_t tapeBytes = 0;
  int32_t placed = 0;
  int64_t headAdvances = 0, forwardOrdSteps = 0;
  int64_t rankBytes = 0, inverseBytes = 0;
  int32_t count = 0;
  std::optional<IndexSortEligibility> target;
  bool changed = false;

public:
  MergeOrder(std::span<const MergeInput> inputs, const IndexSortPtr& keys, MergeReservations& ram);
  void sort(std::span<const MergeInput> inputs, std::span<const IndexSortKey> keys,
            const std::filesystem::path& privateTemps);
  void observeReservation() { peakReservation = std::max(peakReservation, ram.held()); }
  int64_t peakChargedBytes() const { return peakReservation; }
  size_t commonBytes() const;
  size_t tapeLayoutBytes() const;
  void beginPlacement();
  void beginPermutation(uint32_t ordinal);
  void appendExtent(uint32_t ordinal);
  // Winners always name physical inputs. An arbitrary singleton consumes
  // its local winners just like an interleave, with no tape.
  void appendGroup(std::span<const uint32_t> members, std::function_ref<uint64_t()> nextRow);
  int64_t advances() const { return headAdvances; }
  int64_t ordinalSteps() const { return forwardOrdSteps; }
  void prepareLookup();
  void releaseReplay();
  int64_t rankDirectoryBytes() const { return rankBytes; }
  int64_t inverseMapBytes() const { return inverseBytes; }
  size_t sourceCount() const { return sources.size(); }
  Rows rows() const { return Rows(*this); }
  const Source& source(size_t ordinal) const { return sources[ordinal]; }
  int32_t mapLocal(size_t ordinal, int32_t local) const { return source(ordinal).mapLocal(local); }
  const std::optional<IndexSortEligibility>& evidence() const { return target; }
  bool reordered() const { return changed; }
  size_t sequenceBytes() const { return tapeBytes; }
  size_t retainedBytes() const { return ram.permutation.size() + ram.tape.size() + ram.lookup.size(); }
  std::span<const Piece> pieces() const { return placement; }
  static uint64_t pack(uint32_t source, int32_t local) { return ((uint64_t)source << 32) | (uint32_t)local; }
  static uint32_t sourceOf(uint64_t row) { return (uint32_t)(row >> 32); }
  static int32_t localOf(uint64_t row) { return (int32_t)(uint32_t)row; }
};

} // namespace luxir
