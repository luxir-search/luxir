// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/server/LuxirNode.h"
#include "luxir/search/SearchEngine.h"
#include "LocalReq.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/store/ReadScopeBinding.h"

namespace luxir::test {

// Unset keeps the existing benchmark fixture; selected modes reopen the same immutable snapshot.
std::string_view benchmarkReadMode();

// Persist the fixture's segment layout across writer reopen and benchmark cells.
void setBenchmarkSnapshotSchema(Collection& collection, api::SchemaDef schema = {});

class BenchmarkReadIndex {
  std::filesystem::path temporary;
  std::shared_ptr<StorageMemory> node;
  std::shared_ptr<Directory> directory;
  std::shared_ptr<CacheStorage> cache;
  std::vector<std::shared_ptr<InputFile>> files; // Retain identities after warming, but retain no warmup pins.
  std::shared_ptr<IndexReader> view;
  uint64_t warmFetches = 0;
public:
  explicit BenchmarkReadIndex(IndexWriter& writer, std::string_view mode = benchmarkReadMode(),
                              uint64_t chunkBytes = 64 * 1024, uint64_t capacityBytes = 0);
  ~BenchmarkReadIndex();
  const std::shared_ptr<IndexReader>& reader() const { return view; }
  uint64_t ledgerCreations() const { return cache ? cache->engine()->stats().ledgerCreations : 0; }
  bool stayedWarm(uint64_t excluded = 0) const {
    return !cache || cache->engine()->stats().fetches == warmFetches + excluded;
  }
  std::shared_ptr<cache::RangeCache> engine() const { return cache ? cache->engine() : nullptr; }
  void protectHot(ReadScope& scope) const {
    for (const auto& file : files) scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
  }
};

// Use the actual request entitlement, with fresh pins for each query, also in the direct baseline.
class BenchmarkReadRequest {
  std::optional<LocalReqHandle> request;
  std::optional<ReadFrameBinding> binding;
public:
  BenchmarkReadRequest() {
    if (!benchmarkReadMode().empty()) {
      request.emplace(localReq(LuxirTest::luxirNode->getSearchEngine()));
      binding.emplace(ReadFrame{&(*request)->readScope, &(*request)->control});
    }
  }
};

} // namespace luxir::test
