// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BenchmarkReadIndex.h"
#include "luxir/store/ReadRound.h"
#include <cstdlib>

namespace luxir::test {

std::string_view benchmarkReadMode() {
  static const char* mode = std::getenv("LUXIR_BENCH_READ");
  return mode ? std::string_view(mode) : std::string_view();
}

void setBenchmarkSnapshotSchema(Collection& collection, api::SchemaDef schema) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef policy;
  if (!api::read_json(policy, R"({"merge_policy":{"name":"log","params":{"merge_factor":1000}}})", arena)) {
    throw std::logic_error("invalid benchmark snapshot merge policy");
  }
  schema.merge_policy = policy.merge_policy;
  collection.updateSchema(schema, api::SchemaRequest_::Mode::SET);
}

BenchmarkReadIndex::BenchmarkReadIndex(IndexWriter& writer, std::string_view mode, uint64_t chunkBytes,
                                       uint64_t capacityBytes) {
  if (mode.empty()) { view = writer.snapshots.readers.getReader(); return; }
  if (mode != "ram" && mode != "mmap" && mode != "cache-ram" && mode != "cache-fs") {
    throw std::invalid_argument("LUXIR_BENCH_READ must be ram, mmap, cache-ram or cache-fs");
  }
  bool ready = false;
  auto cleanup = scope_guard([&] {
    if (!ready && !temporary.empty()) { std::error_code error; std::filesystem::remove_all(temporary, error); }
  });
  auto snapshot = *writer.snapshots.snapshot();
  snapshot.openCores.clear(); // Never reuse the writer's direct images in a cache measurement.
  uint64_t total = 0;
  for (const auto& file : snapshot.files) {
    if (file.size > (UINT64_MAX - (64ULL << 20)) / 2 - total) throw std::length_error("benchmark index too large");
    total += file.size;
  }
  uint64_t budget = 2 * total + (64ULL << 20);
  node = std::make_shared<StorageMemory>();
  bool fs = mode == "mmap" || mode == "cache-fs";
  if (fs) {
    std::string path = "/tmp/luxir-bench-cache-XXXXXX";
    if (!::mkdtemp(path.data())) throw std::system_error(errno, std::generic_category(), "benchmark directory");
    temporary = path;
    directory = std::make_shared<FSDirectory>(path);
  } else directory = std::make_shared<RAMDir>(node->child("source"));
  for (const auto& file : snapshot.files) directory->copyFile(writer.dir, file.name);
  if (mode.starts_with("cache-")) {
    cache::CacheOptions options;
    options.capacityBytes = capacityBytes ? capacityBytes : budget;
    options.chunkBytes = chunkBytes;
    const char* headroom = std::getenv("LUXIR_BENCH_HEADROOM");
    options.headroom = !headroom || std::string_view(headroom) != "0";
    options.reclaimReserveBytes = 0; // The threaded benchmark supplies its own reclaim.
    cache = std::make_shared<CacheStorage>(options, node);
    directory = std::make_shared<CacheDirectory>(directory, cache, node->child("benchmark")->child(snapshot.id.incarnation));
  }
  for (const auto& file : snapshot.files) files.push_back(directory->openFile(file.name, {.size = file.size}));
  if (!capacityBytes) {
    ReadScope warm(ReadRole::OPERATION, {});
    ReadRound round(warm);
    for (const auto& file : files) round.require(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
    round.submit(); round.wait();
    for (size_t i = 0; i < files.size(); ++i) {
      if (!round.ok(i)) std::rethrow_exception(round.error(i));
      auto bytes = round.view(i);
      // Fault in mmap pages as well as filling cached pages before measuring either path.
      volatile unsigned char touched = 0;
      for (size_t at = 0; at < bytes.size(); at += 4096) touched = (unsigned char)bytes[at];
      (void)touched;
    }
  }
  view = std::make_shared<IndexReader>(*directory, snapshot);
  if (cache) warmFetches = cache->engine()->stats().fetches;
  ready = true;
}

BenchmarkReadIndex::~BenchmarkReadIndex() {
  view.reset(); files.clear(); directory.reset(); cache.reset();
  if (!temporary.empty()) { std::error_code error; std::filesystem::remove_all(temporary, error); }
}

} // namespace luxir::test
