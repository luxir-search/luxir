// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <memory_resource>
#include "luxir/store/SortedScratchRanges.h"

namespace luxir {

// Headers carry an ordering key and may hold an offset used only in the resident batch.
// A sealed range stores the projected header immediately followed by its body.
template<class Record, size_t width = sizeof(Record), auto key = &Record::dest, class Order = std::nullptr_t>
class DestinationRuns {
public:
  struct Plan {
    static constexpr size_t GROW_RESIDENT = SIZE_MAX;  // The record allocator admits each growth.
    size_t rows, bodyBytes, ranges, readWorkspace, writeBytes;

    static Plan make(size_t count, size_t bytes, size_t rowLimit, size_t byteLimit, bool resident,
                     size_t headLimit = 16u << 20, size_t writeLimit = 65536) {
      if (!count) return {};
      if (resident || (count <= rowLimit && bytes <= byteLimit)) return {count, bytes, 0, 0, 0};
      size_t rows = std::min(count, rowLimit);
      size_t pack = std::min(bytes, byteLimit);
      // Apart from row-limit flushes, adjacent full batches contain at least
      // one buffer between them. Oversized records each occupy a range.
      size_t ranges = bytes && !pack ? count :
          std::min(count, 1 + count / rows + (pack ? 2 * (bytes / pack + 1) : 0));
      ranges = std::min(ranges, headLimit / SortedScratchRanges::directoryBytes());
      return {rows, pack, ranges, std::min(headLimit, ranges * 4096), writeLimit};
    }
    size_t workspace() const {
      return ranges * SortedScratchRanges::directoryBytes()
          + std::max(rows * sizeof(Record) + bodyBytes + writeBytes, readWorkspace);
    }
  };

private:
  std::string_view consumer;
  Plan plan;
  std::pmr::vector<Record> records;
  std::vector<char> bodies;
  SortedScratchRanges ranges;
  ScratchBytes file;
  size_t index = 0;
  [[no_unique_address]] Order order;

  static Record load(const char* bytes) {
    Record record{};
    memcpy(&record, bytes, width);
    return record;
  }
  static bool less(const char* a, const char* b) {
    return std::invoke(key, load(a)) < std::invoke(key, load(b));
  }
  void sort() {
    if constexpr (std::is_same_v<Order, std::nullptr_t>) std::ranges::sort(records, {}, key);
    else order(records);
  }
  void writeRun(auto emit) {
    if (ranges.size() >= plan.ranges)
      throw ResourceExhaustedError(std::format("{} requires at least {} runs; permitted fan-in is {}",
          consumer, ranges.size() + 1, plan.ranges), "merge_run_fan_in");
    ranges.writeRun(file, emit);
  }
  void flush() {
    if (records.empty()) return;
    sort();
    writeRun([&] {
      if constexpr (!requires(Record r) { r.offset; }) {
        file.append({(const char*)records.data(), records.size() * width});
      } else {
        for (const auto& r : records) {
          file.append({(const char*)&r, width});
          if (auto n = r.payloadBytes()) file.append({bodies.data() + r.offset, n});
        }
      }
    });
    records.clear();
    bodies.clear();
  }

public:
  DestinationRuns(const std::filesystem::path& path, Plan plan, std::string_view consumer,
                  std::pmr::memory_resource* memory = std::pmr::new_delete_resource(), Order order = {})
      : consumer(consumer), plan(plan), records(memory), file(path, 0, plan.writeBytes), order(std::move(order)) {
    if (plan.rows != Plan::GROW_RESIDENT) records.reserve(plan.rows);
    bodies.reserve(plan.bodyBytes);
    ranges.reserve(plan.ranges);
  }
  void add(Record record, auto visit) {
    size_t bytes = record.payloadBytes();
    if (records.size() == plan.rows || bytes > plan.bodyBytes - bodies.size()) {
      if (!plan.ranges) throw FileIOException("destination run exceeds its resident bound");
      flush();
    }
    if (bytes > plan.bodyBytes) {
      writeRun([&] {
        file.append({(const char*)&record, width});
        visit([&](std::string_view chunk) { file.append(chunk); });
      });
    } else {
      if constexpr (requires { record.offset; }) {
        if (bytes) {
          record.offset = bodies.size();
          visit([&](std::string_view chunk) { bodies.insert(bodies.end(), chunk.begin(), chunk.end()); });
        }
      }
      records.push_back(record);
    }
  }
  void finish(auto sealed) {
    if (ranges.size()) {
      flush();
      std::pmr::vector<Record>(records.get_allocator()).swap(records);
      std::vector<char>().swap(bodies);
      file.finish();
      sealed(file);
      ranges.open(file, width, std::min<size_t>(4096, plan.readWorkspace / ranges.size()), less);
    } else sort();
  }
  void rewind() {
    if (ranges.size()) ranges.rewindContiguous(less);
    else index = 0;
  }
  Record head() const {
    return ranges.size() ? load(ranges.head()) : records.at(index);
  }
  bool empty() const { return ranges.size() ? ranges.empty() : index == records.size(); }
  size_t runCount() const { return ranges.size(); }
  uint64_t scratchBytes() const { return file.size(); }
  // Fixed-width records with no payloads.
  uint64_t fixedRecordCount() const { return ranges.size() ? file.size() / width : records.size(); }

  void pop(auto consume) {
    auto r = head();
    size_t length = r.payloadBytes();
    if (ranges.size()) ranges.pop(length, consume, less);
    else {
      if constexpr (requires { r.offset; })
        if (length) consume(std::span<const char>(bodies.data() + r.offset, length));
      ++index;
    }
  }
};
} // namespace luxir
