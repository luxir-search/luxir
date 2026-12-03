// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "MergeOrder.h"

#include <bit>
#include "luxir/util/ApiError.h"
#include "luxir/util/Signal.h"
#include "luxir/codec/LinearPack.h"

namespace luxir {

MergeOrder::MergeOrder(std::span<const MergeInput> inputs, const IndexSortPtr& keys, MergeReservations& ram)
    : ram(ram) {
  if (keys) target.emplace().prefix = keys->keys.size();
  sources.reserve(inputs.size());
  for (const auto& input : inputs) {
    auto maxDoc = input.core->rootReader().maxDoc();
    auto numLive = input.live ? input.live->numLive() : maxDoc;
    if (keys && numLive) {
      target->prefix = std::min(target->prefix, input.eligibility.prefix);
      target->populated |= input.eligibility.populated;
      target->survivingChildren |= input.eligibility.survivingChildren;
    }
    sources.emplace_back(numLive < maxDoc ? &input.live->bitset() : nullptr, maxDoc, numLive, count);
    if (numLive) placement.emplace_back((uint32_t)sources.size() - 1, false);
    count += numLive;
  }
  if (target) target->populated &= (1u << target->prefix) - 1;
}

size_t MergeOrder::commonBytes() const {
  size_t bytes = sizeof(*this) + sources.capacity() * sizeof(Source);
  for (const auto& src : sources)
    bytes += (src.permutation.capacity() + src.blockRanks.capacity()) * sizeof(int32_t) + src.destinationBytes();
  return bytes;
}

size_t MergeOrder::tapeLayoutBytes() const {
  size_t bytes = placement.capacity() * sizeof(Piece) + groups.capacity() * sizeof(Group);
  for (const auto& group : groups) bytes += group.members.capacity() * sizeof(uint32_t) + group.tape.capacity();
  return bytes;
}

void MergeOrder::beginPlacement() {
  placement.clear();
}

void MergeOrder::beginPermutation(uint32_t ordinal) {
  auto& src = sources[ordinal];
  ram.reservePermutation(src.numLive);
  src.permutation.reserve(src.numLive);
  src.kind = Class::ARBITRARY;
  changed = true;
  observeReservation();
}

void MergeOrder::appendExtent(uint32_t ordinal) {
  auto& src = sources[ordinal];
  changed |= src.base != placed;
  src.base = placed;
  placed += src.numLive;
  placement.emplace_back(ordinal, false);
}

void MergeOrder::appendGroup(std::span<const uint32_t> members, std::function_ref<uint64_t()> nextRow) {
  assert(!members.empty());
  if (members.size() == 1) {
    auto ordinal = members.front();
    auto& src = sources[ordinal];
    assert(src.kind == Class::ARBITRARY);
    appendExtent(ordinal);
    for (int32_t i = 0; i < src.numLive; ++i) {
      auto row = nextRow();
      assert(sourceOf(row) == ordinal);
      src.permutation.push_back(localOf(row));
    }
    return;
  }
  auto begin = placed;
  memberSlots.resize(sources.size());
  for (uint32_t slot = 0; slot < members.size(); ++slot) {
    auto& src = sources[members[slot]];
    memberSlots[members[slot]] = slot;
    placed += src.numLive;
  }
  changed = true;
  placement.emplace_back((uint32_t)groups.size(), true);
  auto bits = (uint8_t)std::bit_width(members.size() - 1);
  auto bytes = LinearPack::byteSize(placed - begin, bits);
  if ((int64_t)(tapeBytes + bytes) > ram.tape.size()) ram.require(ram.tape, tapeBytes + bytes);
  observeReservation();
  auto& group = groups.emplace_back(begin, placed, std::vector<uint32_t>(members.begin(), members.end()),
                                    std::vector<char>(bytes), bits);
  tapeBytes += group.tape.capacity();
  LinearPack::Writer writer(group.tape.data(), bits);
  std::vector<int32_t> last(members.size(), -1);
  for (int32_t dest = begin; dest < placed; ++dest) {
    uint64_t row = nextRow();
    auto& src = sources[sourceOf(row)];
    auto slot = memberSlots[sourceOf(row)];
    writer.append(slot);
    if (src.kind == Class::ARBITRARY) src.permutation.push_back(localOf(row));
    if (last[slot] == -1) src.base = dest;
    else if (last[slot] + 1 != dest && src.kind == Class::CONTIGUOUS) src.kind = Class::MONOTONE;
    last[slot] = dest;
  }
  writer.finish();
}

void MergeOrder::prepareLookup() {
  std::vector<uint32_t>().swap(memberSlots);
  for (auto& src : sources) {
    if (!src.live) continue;
    size_t words = FixedBitSet::sizeInWords(src.maxDoc);

    auto wanted = ram.lookup.size() + (int64_t)(words * sizeof(int32_t));
    ram.require(ram.lookup, wanted);
    rankBytes += (int64_t)words * sizeof(int32_t);
    src.blockRanks.reserve(words);
    int32_t n = 0;
    for (size_t w = 0; w < words; ++w) {
      src.blockRanks.push_back(n);
      n += std::popcount(src.live->words[w]);
    }
    assert(n == src.numLive);
  }
  Signal::emit("mergeLiveRanksBuilt", this);
  bool monotone = false;
  for (auto& src : sources) {
    if (src.kind == Class::CONTIGUOUS) continue;
    bool ordered = src.kind == Class::MONOTONE;
    size_t bytes = ordered ? MonotoneDestinations::directoryBytes(src.numLive) : src.numLive * sizeof(int32_t);
    ram.require(ram.lookup, ram.lookup.size() + (int64_t)bytes);
    inverseBytes += bytes;
    if (ordered) {
      src.monotone = std::make_unique<MonotoneDestinations>(src.numLive);
      monotone = true;
    } else {
      src.destinations.resize(src.numLive);
    }
  }
  if (!inverseBytes) return;
  for (const auto& piece : placement) {
    if (piece.interleaved) continue;
    auto& src = sources[piece.index];
    if (src.kind != Class::ARBITRARY) continue;
    for (int32_t rank = 0; rank < src.numLive; ++rank)
      src.destinations[src.rank(src.permutation[rank])] = src.base + rank;
  }
  // Group slots name physical sources. The occurrence number is already
  // the initial live rank on a monotone source; no local or live-bit read.
  size_t slots = 0;
  for (const auto& group : groups) slots = std::max(slots, group.members.size());
  ram.require(ram.workspace, (int64_t)slots * sizeof(int32_t));
  auto releaseRanks = scope_guard([&] { ram.resize(ram.workspace, 0); });
  std::vector<int32_t> ranks(slots);
  auto visit = [&](auto accept) {
    for (const auto& group : groups) {
      std::fill_n(ranks.begin(), group.members.size(), 0);
      for (int32_t dest = group.begin; dest < group.end; ++dest) {
        auto slot = LinearPack::select32(group.tape.data(), dest - group.begin, group.bits,
                                         LinearPack::mask32(group.bits));
        accept(sources[group.members[slot]], ranks[slot]++, dest);
      }
    }
  };
  if (monotone) {
    visit([](Source& src, int32_t rank, int32_t dest) {
      if (src.monotone) src.monotone->endpoints(rank, dest, src.numLive);
    });
    for (auto& src : sources) {
      if (!src.monotone) continue;
      size_t words = src.monotone->layout();
      auto bytes = words * sizeof(uint64_t);
      ram.require(ram.lookup, ram.lookup.size() + (int64_t)bytes);
      inverseBytes += bytes;
      src.monotone->allocate(words);
    }
  }
  visit([](Source& src, int32_t rank, int32_t dest) {
    if (src.monotone) src.monotone->add(rank, dest);
    else if (src.kind == Class::ARBITRARY) src.destinations[src.rank(src.permutation[rank])] = dest;
  });
  observeReservation();
}

void MergeOrder::releaseReplay() {
  if (!groups.empty()) std::vector<Group>().swap(groups);
  std::vector<Piece>().swap(placement);
  if (ram.permutation.size()) {
    for (auto& src : sources) std::vector<int32_t>().swap(src.permutation);
    ram.resize(ram.permutation, 0);
  }
  tapeBytes = 0;
  ram.resize(ram.tape, 0);
}

uint64_t MergeOrder::Rows::next() {
  assert(dest < order.count);
  auto piece = order.placement[extent];
  uint32_t ordinal;
  int32_t* position = &local;
  int32_t end;
  if (!piece.interleaved) {
    ordinal = piece.index;
    const auto& src = order.sources[ordinal];
    end = src.base + src.numLive;
  } else {
    const auto& group = order.groups[piece.index];
    auto slot = LinearPack::select32(group.tape.data(), dest - group.begin, group.bits, LinearPack::mask32(group.bits));
    if (dest == group.begin) positions.assign(group.members.size(), -1);
    position = &positions[slot];
    ordinal = group.members[slot];
    end = group.end;
  }
  const auto& src = order.sources[ordinal];
  int32_t physical = src.replayLocal(*position);
  if (++dest == end) {
    ++extent;
    local = -1;
  }
  return pack(ordinal, physical);
}

} // namespace luxir
