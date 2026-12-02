// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Bytes read back from storage or a replication source: a commit snapshot and
// a segment file's catalog directory.  A follower decodes both from bytes a
// remote node sent.

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

#include "FuzzTarget.h"
#include "luxir/index/CommitSnapshot.h"
#include "luxir/reader/SegmentCatalog.h"

using namespace luxir;

LUXIR_FUZZ_TARGET(commit_snapshot) {
  auto bytes = std::make_shared<std::vector<std::byte>>((const std::byte*)data, (const std::byte*)data + size);
  (void)CommitSnapshot::fromBytes(std::move(bytes));
}

LUXIR_FUZZ_TARGET(segment_directory) {
  (void)SegmentCatalog::readDirectory(std::span<const char>((const char*)data, size));
}
