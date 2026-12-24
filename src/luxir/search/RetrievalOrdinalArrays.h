// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "RetrievalValueIntervals.h"
#include "luxir/util/Signal.h"

namespace luxir {

class RetrievalBatch::ArrayReadBudget {
  using Position = std::pair<uintptr_t, uint64_t>;
  static constexpr uint64_t limit = 8ULL << 20;
  std::pmr::map<Position, uint64_t> ranges; // Disjoint charged ranges by file and starting byte.
  uint64_t charged = 0;

public:
  explicit ArrayReadBudget(std::pmr::memory_resource& memory) : ranges(&memory) {}

  bool take(const ReadRange& range, bool alone = false) {
    auto extent = ReadScopeAccess::protectedRange(range);
    bool oneChunk = extent && extent->chunks == 1;
    if (!extent) {
      Signal::emit("retrievalUnverifiedPhysicalRange");
      auto length = range.extent().length();
      uint64_t end = std::min(range.extent().fileSize(), range.extent().end() + kReadViewSlack);
      extent = ReadScopeAccess::ProtectedRange{&range.file(), range.extent().offset(), end, (uint64_t)(length != 0)};
    }
    if (!extent->chunks) return true;
    auto file = (uintptr_t)extent->file;
    auto first = extent->first;
    auto past = extent->past;
    auto overlap = ranges.lower_bound({file, first});
    if (overlap != ranges.begin()) {
      auto previous = std::prev(overlap);
      if (previous->first.first == file && previous->second >= first) overlap = previous;
    }
    auto end = overlap;
    auto total = charged;
    while (end != ranges.end() && end->first.first == file && end->first.second <= past) {
      first = std::min(first, end->first.second);
      past = std::max(past, end->second);
      total -= end->second - end->first.second;
      ++end;
    }
    total += past - first;
    // A smaller ask in the same chunk costs as much, so a first chunk over the limit is allowed whole.
    if (total > limit && total != charged && (charged || !(alone || oneChunk))) return false;
    ranges.erase(overlap, end);
    ranges.emplace(Position(file, first), past);
    charged = total;
    return true;
  }
};

struct RetrievalBatch::OrdinalArrayRun {
  static constexpr uint32_t tileValues = 4096;
  static constexpr size_t tileWindows = 128;

  using Cursor = ValueIntervals::Cursor;
  IntervalInput input;
  OrdinalOutput output;
  OrdColReader::Points points;
  std::pmr::vector<uint32_t> ownedRows; // A stored fallback can supply a stack-local permutation.
  std::pmr::vector<std::string_view*> destinations; // Private spans indexed by interval.
  std::optional<ValueIntervals::EndProgress> progress;
  std::optional<ValueIntervals> plan; // Constructed only while the run's address is stable.
  std::optional<Miss> firstKey; // The one decoded key at the local dictionary hole.
  Cursor decoded;
  std::optional<OrdColReader::Points::CheckedBlock> previous; // Last copied prediction, including across handoffs.

  OrdinalArrayRun(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                 std::span<const segdoc> docs, OrdinalOutput output, std::pmr::memory_resource& memory);

  bool membershipPending() const { return input.field.docsBitmap() && !input.rows.empty(); }
  bool present() const { return !input.field.docsBitmap() || !input.ranked.empty(); }
  bool finished() const { return !firstKey && decoded.interval == input.intervals.size(); }
  PresenceInput presence() { return {input.reader, input.field, input.rows, input.docs, input.ranked}; }

  void openPlan(RetrievalBatch& batch);
  ValueIntervals::EndMode endMode(bool limited);
  void validate(RetrievalBatch& batch, size_t& totalBytes);
  void allocate(RetrievalBatch& batch);
  void publish(RetrievalBatch& batch);
  bool readLocal(RetrievalBatch& batch);
  void ownRows();

  struct Window {
    OrdinalArrayRun& run;
    Cursor start;
    uint64_t past;
    OrdColReader::Points::Value packed;
    std::optional<OrdColReader::Points::CheckedBlock> prediction;

    uint64_t firstBlock() const { return start.begin(run.input.intervals) / OrdColReader::BLOCK_SIZE; }
    bool needsRecord() const { return run.points.hasBlockRecords() && !prediction; }
    ReadRange range() const;
    void copyPrediction(ReadView record);
    std::array<Window, 2> split() const;

    bool decode(RetrievalBatch& batch, ReadView bytes, auto&& visit) const {
      assert(!needsRecord());
      auto walk = [&](auto&& ordinalAt) {
        uint32_t used = 0;
        auto slices = std::span(run.input.intervals);
        for (size_t group = start.interval; group < slices.size() && slices[group].begin < past; ++group) {
          const auto& interval = slices[group];
          for (auto rank = std::max(start.next, interval.begin); rank < std::min(past, interval.end); ++rank) {
            if (!(used++ & 127)) batch.checkCancelled();
            if (!visit(ordinalAt(rank), run.destination(group, rank))) return false;
          }
        }
        return true;
      };
      if (prediction) {
        auto base = prediction->block() * OrdColReader::BLOCK_SIZE;
        OrdColReader::Points::BlockOrds ords(run.points, *prediction, packed.window, bytes);
        return walk([&](uint64_t rank) { return ords.ordAt((uint32_t)(rank - base)); });
      }
      auto view = packed.window.bind(bytes);
      return walk([&](uint64_t rank) { return run.points.directOrd((int64_t)rank, view); });
    }
  };

  uint64_t blockAt(const Cursor& cursor) const {
    return cursor.begin(input.intervals) / OrdColReader::BLOCK_SIZE;
  }
  bool needsRecord(const Cursor& cursor) const {
    return points.hasBlockRecords() && (!previous || previous->block() != blockAt(cursor));
  }
  Window selectRecord(RetrievalBatch& batch, Cursor& cursor, uint32_t& remaining);
  Window nextWindow(RetrievalBatch& batch, Cursor& cursor, uint32_t& remaining,
                    const OrdColReader::Points::CheckedBlock* prediction, uint64_t limit = UINT64_MAX);
  Destination destination(size_t group, uint64_t rank);
  void advance();
};

struct RetrievalBatch::OrdinalArrayState {
  OrdinalArrayRuns runs;
  explicit OrdinalArrayState(std::pmr::memory_resource& memory) : runs(&memory) {}
};

template<class Item, class Range, class Consume, class Split, class Probe>
void RetrievalBatch::readArrayStage(std::span<const Item> items, const Range& range, const Consume& consume,
                                    const Split& split, const Probe& probe) {
  bool limited = req.hasReadPinLimit();
  auto read = [&](std::span<const Item> group) {
    auto temporary = req.makeReadScope();
    auto& scope = limited ? req.readScope : temporary;
    ReadScopeAccess pins(scope);
    std::pmr::vector<Frontier::Probe> probes(&scratch);
    probes.reserve(group.size());
    return readAttempt(scope, limited, [&](Frontier& frontier) {
      for (const auto& item : group) {
        checkCancelled();
        auto part = range(item);
        bool canProbe = true;
        if constexpr (!std::is_same_v<Probe, std::nullptr_t>) canProbe = probe(item);
        auto view = canProbe ? (limited ? pins.tryHeld(part) : pins.tryPin(part)) : std::nullopt;
        probes.emplace_back(view, frontier, part);
      }
    }, [&](const Frontier& frontier) {
      for (size_t i = 0; i < group.size(); ++i) {
        checkCancelled();
        auto part = range(group[i]);
        if (part.extent().length()) ValueIntervals::observe(*this, part);
        consume(group[i], probes[i].view(frontier));
      }
    });
  };
  auto visit = [&](std::span<const Item> group) {
    splitRefusedRead(group, read, split, [&] { checkCancelled(); });
  };
  auto fitSingle = [&](this auto&& fit, const Item& item) -> void {
    checkCancelled();
    ArrayReadBudget budget(scratch);
    if (!budget.take(range(item))) {
      if (auto halves = split(item)) {
        fit((*halves)[0]);
        fit((*halves)[1]);
        return;
      }
    }
    visit(std::span(&item, 1));
  };
  while (!items.empty()) {
    ArrayReadBudget budget(scratch);
    size_t count = 0;
    while (count < items.size() && budget.take(range(items[count]))) {
      if (!(++count & 127)) checkCancelled();
    }
    if (count) visit(items.first(count));
    else {
      fitSingle(items.front());
      count = 1;
    }
    items = items.subspan(count);
  }
}

} // namespace luxir
