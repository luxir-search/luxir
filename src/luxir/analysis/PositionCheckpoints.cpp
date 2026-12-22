// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/analysis/PositionCheckpoints.h"

#include <algorithm>
#include <bit>
#include <cassert>
#include <tuple>

#include "luxir/util/encoding.h"

namespace luxir {
namespace {

uint64_t predict(uint64_t slope, uint32_t grid) {
  return (slope >> 8) * grid + (((slope & 255) * grid) >> 8);
}

uint32_t count(uint32_t length, uint8_t shift = PositionCheckpoints::SHIFT) {
  return length ? (length - 1) >> shift : 0;
}

uint8_t varSize(uint64_t value) {
  return (uint8_t)std::max(1u, ((unsigned)std::bit_width(value) + 6) / 7);
}

void appendVar(std::string& out, uint64_t value) {
  char bytes[MAX_VLONG_SIZE];
  out.append(bytes, writeVLong(bytes, value));
}

} // namespace

void PositionCheckpoints::encode(std::span<const uint32_t> lengths, std::span<const uint32_t> anchors,
                                 std::string& out, uint8_t shift, uint32_t gap) {
  assert(!lengths.empty() && shift < 16);
  out.clear();
  out.push_back((char)shift);
  appendVar(out, lengths.size());
  if (lengths.size() > 1) appendVar(out, gap);
  PackedList::append(out, lengths.size(), *std::ranges::max_element(lengths),
                     [&](auto&& add) { for (auto length : lengths) add(length); });
  if (anchors.empty()) return;

  // Use the last anchor of each value to estimate bytes per grid step.
  uint64_t total = 0;
  size_t base = 0;
  for (auto length : lengths) {
    auto n = count(length, shift);
    base += n;
    if (n) total += anchors[base - 1];
  }
  assert(base == anchors.size());
  uint64_t slope = (uint64_t)(((unsigned __int128)total << 8) / anchors.size());
  auto residuals = [&](uint64_t slope, auto&& emit) {
    size_t i = 0;
    for (auto length : lengths) {
      auto n = count(length, shift);
      for (uint32_t j = 1; j <= n; ++j, ++i) {
        emit((int64_t)anchors[i] - (int64_t)predict(slope, j));
      }
    }
  };
  auto limits = [&](uint64_t slope) {
    int64_t lo = INT64_MAX, hi = INT64_MIN;
    residuals(slope, [&](int64_t r) { lo = std::min(lo, r); hi = std::max(hi, r); });
    auto range = (uint64_t)(hi - lo);
    auto bytes = range > PackedList::MAX_VALUE ? UINT64_MAX :
        varSize(slope) + varSize(zigzagEncode(lo)) + PackedList::byteSize(anchors.size(), range);
    return std::tuple(lo, range, bytes);
  };
  auto [lo, range, bytes] = limits(slope);
  auto [flatLo, flatRange, flatBytes] = limits(0);
  if (flatBytes <= bytes) {
    slope = 0;
    lo = flatLo;
    range = flatRange;
  }
  appendVar(out, slope);
  appendVar(out, zigzagEncode(lo));
  PackedList::append(out, anchors.size(), range,
                     [&](auto&& add) { residuals(slope, [&](int64_t r) { add((uint64_t)(r - lo)); }); });
}

std::optional<PositionCheckpoints> PositionCheckpoints::open(
    std::string_view entry, std::span<const std::string_view> values, std::pmr::memory_resource& mr) {
  const char* p = entry.data();
  auto shift = (uint8_t)*p++;
  if (readVLong(p) != values.size()) return {};
  auto gap = values.size() > 1 ? (uint32_t)readVLong(p) : 0;
  PositionCheckpoints result(mr);
  result.values = values;
  result.shift = shift;
  auto lengths = PackedList::read(p, values.size());
  uint32_t start = 0, n = 0;
  result.index.reserve(values.size());
  for (size_t v = 0; v < values.size(); ++v) {
    auto length = (uint32_t)lengths[v];
    result.index.push_back({start, length, n});
    start += length + gap;
    n += count(length, shift);
  }
  if (n) {
    result.slope = readVLong(p);
    result.least = readZLong(p);
    result.offsets = PackedList::read(p, n);
  }
  assert(p == entry.data() + entry.size());
  return result;
}

uint32_t PositionCheckpoints::offset(const Value& v, uint32_t grid) const {
  return grid ? (uint32_t)((int64_t)predict(slope, grid) + least + (int64_t)offsets[v.base + grid - 1]) : 0;
}

std::optional<uint32_t> PositionCheckpoints::valueAt(int32_t position) const {
  if (position < 0) return {};
  auto v = (size_t)(std::ranges::upper_bound(index, (uint32_t)position, {},
      [](const Value& v) { return v.start + v.length; }) - index.begin());
  if (v == index.size() || index[v].start > (uint32_t)position) return {};
  return (uint32_t)v;
}

std::optional<PositionCheckpoints::Bucket> PositionCheckpoints::bucketAt(int32_t position) const {
  auto value = valueAt(position);
  if (!value) return {};
  const auto& v = index[*value];
  uint32_t grid = ((uint32_t)position - v.start) >> shift;
  bool interior = grid < count(v.length, shift);
  return Bucket{*value, (int32_t)(v.start + (grid << shift)),
                (int32_t)(v.start + (interior ? (grid + 1) << shift : v.length)), offset(v, grid),
                interior ? offset(v, grid + 1) : (uint32_t)values[*value].size()};
}

bool CheckpointRecorder::start(std::span<const std::string_view> values) {
  lengths.clear();
  anchors.clear();
  uint64_t bytes = 0;
  if (values.size() > 1 + INT32_MAX / TextPosition::GAP) return false;
  for (auto value : values) {
    if (value.size() > INT32_MAX) return false;
    bytes += value.size();
  }
  if (bytes < 16384 || bytes / values.size() < 128) return false;
  cap = bytes / 64;
  return true;
}

bool CheckpointRecorder::append(size_t end, uint32_t offset) {
  if (end > cap) return false;
  assert(end >= anchors.size());
  anchors.resize(end, offset);
  return true;
}

bool CheckpointRecorder::endValue(size_t base, int64_t length, uint32_t bytes) {
  // An empty value with positions (a plugin's trailing hole) has no entry form.
  if (length < 0 || length > INT32_MAX || (!bytes && length) || !append(base + count((uint32_t)length), bytes)) return false;
  lengths.push_back((uint32_t)length);
  return true;
}

void FieldTokenStream::analyze(std::string_view text) {
  chain.setValue(text);
  chain.reset();
  open = true;
}

void FieldTokenStream::start() {
  value = origin = 0;
  end = (uint32_t)values.size();
  walk.current = -1;
  open = pin = false;
}

void FieldTokenStream::seek(const PositionCheckpoints::Bucket& bucket) {
  assert(chain.tokenLocal);
  value = bucket.value;
  end = value + 1;
  origin = bucket.startOffset;
  walk.current = (int64_t)bucket.start - 1;
  pin = origin;  // At the start of a value the increment is known.
  analyze(values[value].substr(origin, bucket.endOffset - origin));
}

bool FieldTokenStream::next() {
  while (value < end) {
    if (!open) {
      if (value) walk.step(TextPosition::GAP);
      analyze(values[value]);
    }
    if (chain.tail->incrementToken()) {
      const auto& t = chain.getToken();
      position = (int32_t)walk.step(std::exchange(pin, false) ? 1 : t.positionIncrement);
      startOffset = (int)origin + chain.sourceOffset(t.startOffset, false);
      endOffset = (int)origin + chain.sourceOffset(t.endOffset, true);
      return true;
    }
    walk.step(chain.end());
    open = false;
    ++value;
  }
  return false;
}

} // namespace luxir
