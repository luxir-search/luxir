// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "IndexSortKeys.h"
#include "luxir/store/SortedScratchRanges.h"

namespace luxir {

// Fixed-width scratch records belong to one physical dictionary. Keys contain
// the selected, direction-normalized numbers or local ordinals.
class SortedKeyRuns {
  using Keys = std::span<const IndexSortKey>;
  using Record = std::array<char, 5 + 8 * IndexSortSpec::MAX_KEYS>;
  Keys keys;
  size_t width;
  // One resident chunk, or a directory of ranges in the shared sealed file.
  std::vector<char> records;
  std::vector<int32_t> indices;
  SortedScratchRanges ranges;
  ScratchBytes* file = nullptr;
  Record first{}, last{};
  size_t nextIndex = 0;

  template<class T>
  static T load(const char* data) {
    T value;
    memcpy(&value, data, sizeof(T));
    return value;
  }
  const char* at(int32_t i) const { return records.data() + (size_t)i * width; }
  bool less(const char* a, const char* b) const {
    for (size_t k = 0; k < keys.size(); ++k) {
      auto x = key(a, k), y = key(b, k);
      if (x != y) return x < y;
    }
    return local(a) < local(b);
  }
public:
  explicit SortedKeyRuns(Keys keys) : keys(keys), width(recordBytes(keys.size())) {}
  static constexpr size_t recordBytes(size_t keys) { return 5 + keys * sizeof(uint64_t); }
  static constexpr size_t rangeBytes() { return SortedScratchRanges::directoryBytes(); }
  static int32_t local(const char* record) { return load<int32_t>(record); }
  IndexKeyPosition key(const char* record, size_t k) const {
    if (!(record[4] & (1 << k))) return IndexKeyPosition::of({}, keys[k].missingFirst);
    return {1, load<uint64_t>(record + 5 + k * sizeof(uint64_t))};
  }
  const char* endpoint(bool upper) const { return upper ? last.data() : first.data(); }
  size_t chunks() const { return file ? ranges.size() : 1; }

  template<class Project>
  void build(int32_t rows, int32_t capacity, ScratchBytes* spill, Project project) {
    file = spill;
    int32_t n = std::min(rows, capacity);
    records.resize((size_t)n * width);
    indices.resize(n);
    if (file) ranges.reserve(1 + (rows - 1) / capacity);
    std::array<IndexKeyPosition, IndexSortSpec::MAX_KEYS> tuple;
    for (int32_t remain = rows; remain; remain -= n) {
      n = std::min(remain, capacity);
      for (int32_t i = 0; i < n; ++i) {
        char* row = records.data() + (size_t)i * width;
        int32_t doc = project(tuple);
        memcpy(row, &doc, sizeof(doc));
        uint8_t present = 0;
        for (size_t k = 0; k < keys.size(); ++k) {
          if (tuple[k].group == 1) present |= (uint8_t)(1u << k);
          memcpy(row + 5 + k * sizeof(uint64_t), &tuple[k].value, sizeof(uint64_t));
        }
        row[4] = (char)present;
        indices[i] = i;
      }
      auto batch = std::span(indices).first(n);
      std::ranges::sort(batch, [&](int32_t a, int32_t b) { return less(at(a), at(b)); });
      auto lo = at(batch.front()), hi = at(batch.back());
      if (remain == rows || less(lo, first.data())) memcpy(first.data(), lo, width);
      if (remain == rows || less(last.data(), hi)) memcpy(last.data(), hi, width);
      if (file) {
        ranges.writeRun(*file, [&] {
          for (auto i : batch) file->append({at(i), width});
        });
      }
    }
    if (file) {
      std::vector<char>().swap(records);
      std::vector<int32_t>().swap(indices);
    }
  }

  void openRanges(size_t bufferBytes) {
    if (file) ranges.open(*file, width, bufferBytes, [this](auto a, auto b) { return less(a, b); });
  }
  // Copy the local winner before refilling its range. No dictionary bytes
  // are required until this physical source competes with another one.
  void next(int32_t& doc, std::span<IndexKeyPosition> keysOut) {
    const char* row = file ? ranges.head() : at(indices[nextIndex++]);
    doc = local(row);
    for (size_t k = 0; k < keysOut.size(); ++k) keysOut[k] = key(row, k);
    if (file) ranges.pop([this](auto a, auto b) { return less(a, b); });
  }
};
} // namespace luxir
