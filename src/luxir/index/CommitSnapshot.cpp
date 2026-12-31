// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "CommitSnapshot.h"
#include <algorithm>
#include <charconv>
#include <format>
#include <atomic>
#include <chrono>
#include "luxir/api/index_files.h"
#include "luxir/store/Manifest.h"

namespace luxir {

std::string CommitId::token() const { return incarnation + ":" + std::to_string(index_gen); }

CommitId CommitId::parse(std::string_view token) {
  auto colon = token.find(':');
  uint64_t gen = 0;
  if (colon == std::string_view::npos || colon == 0) throw std::invalid_argument("expected commit=incarnation:gen");
  auto number = token.substr(colon + 1);
  auto [end, error] = std::from_chars(number.data(), number.data() + number.size(), gen);
  if (error != std::errc() || end != number.data() + number.size() || gen == 0) {
    throw std::invalid_argument("invalid commit generation");
  }
  return {std::string(token.substr(0, colon)), gen};
}


std::string CommitSnapshot::manifestName() const {
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(bytes, arena);
  return Manifest::name(info.index_gen, info.writer_epoch);
}

std::shared_ptr<const CommitSnapshot> CommitSnapshot::fromBytes(Bytes bytes, std::shared_ptr<Schema> schema) {
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(bytes, arena);
  auto digest = digestOf(*bytes);
  return std::make_shared<const CommitSnapshot>(std::move(bytes),
      std::move(schema),
      CommitId{std::string(info.incarnation), info.index_gen}, info.commit_time, filesOf(info), populatedOf(info),
      digest, std::vector<std::weak_ptr<SegmentCore>>{}, segmentKeysOf(info));
}

std::vector<CommitSnapshot::SegmentKey> CommitSnapshot::segmentKeysOf(const api::IndexInfo& info) {
  std::vector<SegmentKey> keys;
  keys.reserve(info.segments.size());
  for (const auto& segment : info.segments) keys.emplace_back(segment.seg_id, segment.creator_epoch);
  std::ranges::sort(keys);
  return keys;
}

std::string CommitId::newIncarnation() {
  static std::atomic<uint64_t> last{0};
  auto now = (uint64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::system_clock::now().time_since_epoch()).count();
  auto previous = last.load(std::memory_order_relaxed);
  uint64_t next;
  do { next = std::max(now, previous + 1); } while (!last.compare_exchange_weak(previous, next, std::memory_order_relaxed));
  return std::format("{:011x}", next);
}

bool CommitId::validIncarnation(std::string_view value) {
  return value.size() == 11 && std::ranges::all_of(value, [](char c) { return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'); });
}

std::string CommitSnapshot::digestText(uint64_t digest) { return std::format("{:016x}", digest); }

uint64_t CommitSnapshot::parseDigest(std::string_view text) {
  uint64_t result = 0;
  auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), result, 16);
  if (text.size() != 16 || error != std::errc() || end != text.data() + text.size()
      || std::ranges::any_of(text, [](char c) { return c >= 'A' && c <= 'F'; })) {
    throw std::invalid_argument("expected a 16-digit lowercase hexadecimal xxh3 digest");
  }
  return result;
}

uint64_t CommitSnapshot::digestOf(const std::vector<std::byte>& bytes) {
  return XXH3_64bits(bytes.data(), bytes.size());
}

bool CommitSnapshot::populatedOf(const api::IndexInfo& info) {
  return std::ranges::any_of(info.segments, [](const auto& segment) { return segment.live_docs != 0; });
}

}
