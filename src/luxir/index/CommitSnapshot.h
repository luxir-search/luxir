// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "luxir/schema/Schema.h"
#include "luxir/store/OutputStream.h"

namespace luxir {
namespace api { struct IndexInfo; }
class SegmentCore;

// Owning snapshot identity for asynchronous completion and synchronous commits.
struct CommitId {
  std::string incarnation;
  uint64_t index_gen = 0;
  std::string token() const;
  static CommitId parse(std::string_view token);
  // Standalone writers use a process-monotonic timestamp. Managed collections
  // allocate their 11-digit hex timestamp ids in the tenant catalog.
  static std::string newIncarnation();
  static bool validIncarnation(std::string_view value);
  auto operator<=>(const CommitId&) const = default;
};

// Immutable publication shared by the reader manager and transfer pins.
// The bytes are the wire manifest, without the local disk footer.
struct CommitSnapshot {
  using Bytes = std::shared_ptr<const std::vector<std::byte>>;
  using SegmentKey = std::pair<uint64_t, uint64_t>;
  Bytes bytes;
  std::shared_ptr<Schema> schema; // null only while a transport snapshot awaits its files
  CommitId id;
  uint64_t commitTime;
  std::vector<FileDescriptor> files;
  bool populated; // some segment has a live document
  uint64_t digest; // xxh3-64 of `bytes`: announcements bind a token to it
  // The publisher's open segment cores, by manifest segment order (null
  // where it has none): a reader opening this snapshot shares them rather
  // than mapping those segments again. Weak, so a pinned snapshot keeps no
  // segment mapped. Empty when the snapshot came from bytes (a replica's).
  std::vector<std::weak_ptr<SegmentCore>> openCores = {};
  // Sorted by segment ID and creator epoch for caches that survive a refresh.
  std::vector<SegmentKey> segmentKeys = {};

  std::string manifestName() const;
  // Transport can decode the inventory before the schema file has arrived.
  // Local publishers resolve the schema before opening readers.
  static std::shared_ptr<const CommitSnapshot> fromBytes(Bytes bytes, std::shared_ptr<Schema> schema = {});
  static uint64_t digestOf(const std::vector<std::byte>& bytes);
  // A digest's text form on the wire: 16 lowercase hex digits.
  static std::string digestText(uint64_t digest);
  static uint64_t parseDigest(std::string_view text);
  static bool populatedOf(const api::IndexInfo& info);
  static std::vector<SegmentKey> segmentKeysOf(const api::IndexInfo& info);
};

}
