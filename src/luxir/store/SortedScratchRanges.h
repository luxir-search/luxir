// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "ScratchBytes.h"
#include "luxir/util/heap.h"

namespace luxir {

// Each sealed range contains records with a fixed-width comparison head.
// Callers own the file and define the record order.
class SortedScratchRanges {
  struct Range {
    uint64_t offset, end;
    std::vector<char> buffer;
    size_t pos = 0, valid = 0;

    bool ensure(const ScratchBytes& file, size_t n) {
      size_t left = valid - pos;
      if (left >= n) return true;
      if (end == offset && left == 0) return false;
      if (end - offset < n - left) throw FileIOException("incomplete sorted scratch record");
      if (left) memmove(buffer.data(), head(), left);
      size_t fetch = (size_t)std::min<uint64_t>(end - offset, buffer.size() - left);
      file.read(offset, std::span(buffer).subspan(left, fetch));
      offset += fetch;
      valid = left + fetch;
      pos = 0;
      return true;
    }
    const char* head() const { return buffer.data() + pos; }
  };

  std::vector<Range> ranges;
  std::vector<Range*> heads;
  const ScratchBytes* file = nullptr;
  size_t width = 0;

  void openHeads(auto less) {
    heads.reserve(ranges.size());
    for (auto& range : ranges) {
      range.ensure(*file, width);
      heads.push_back(&range);
    }
    std::ranges::make_heap(heads, [&](Range* a, Range* b) { return less(b->head(), a->head()); });
  }

public:
  static constexpr size_t directoryBytes() { return sizeof(Range) + sizeof(Range*); }
  void reserve(size_t count) { ranges.reserve(count); }
  void writeRun(ScratchBytes& output, auto write) {
    auto begin = output.size();
    write();
    add(begin, output.size());
  }
  void add(uint64_t begin, uint64_t end) { ranges.push_back({begin, end, {}}); }
  size_t size() const { return ranges.size(); }
  bool empty() const { return heads.empty(); }
  const char* head() const { return heads.front()->head(); }

  void open(const ScratchBytes& sealed, size_t recordBytes, size_t bufferBytes, auto less) {
    file = &sealed;
    width = recordBytes;
    for (auto& range : ranges) {
      size_t bytes = (size_t)std::min<uint64_t>(bufferBytes / width * width, range.end - range.offset);
      assert(bytes >= width);
      range.buffer.resize(bytes);
    }
    openHeads(less);
  }

  // After consuming a file made entirely of consecutive runs, reconstruct
  // each start from the preceding end.
  void rewindContiguous(auto less) {
    assert(heads.empty());
    assert(!ranges.empty() && ranges.back().end == file->size());
    uint64_t begin = 0;
    for (auto& range : ranges) {
      assert(range.offset == range.end);
      range.offset = begin;
      range.pos = range.valid = 0;
      begin = range.end;
    }
    openHeads(less);
  }

  // Consume the payload while the winning range is still at the heap root.
  void pop(uint64_t payloadBytes, auto consume, auto less) {
    auto& winner = *heads.front();
    winner.pos += width;
    if (payloadBytes > winner.end - winner.offset + winner.valid - winner.pos)
      throw FileIOException("invalid sorted scratch payload length");
    while (payloadBytes) {
      winner.ensure(*file, 1);
      size_t take = (size_t)std::min<uint64_t>(payloadBytes, winner.valid - winner.pos);
      consume(std::span<const char>(winner.head(), take));
      winner.pos += take;
      payloadBytes -= take;
    }
    if (!winner.ensure(*file, width)) {
      // An exhausted range no longer has a comparable head.
      heads.front() = heads.back();
      heads.pop_back();
    }
    if (!heads.empty()) update_heap_top(heads.begin(), heads.end(),
        [&](Range* a, Range* b) { return less(b->head(), a->head()); });
  }
  void pop(auto less) { pop(0, [](auto) {}, less); }
};

} // namespace luxir
