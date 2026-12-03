// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "test/CollectionHelper.h"
#include "test/SchemaBuilder.h"
#include "luxir/index/MergeOrder.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/util/Signal.h"
#include "luxir/store/Manifest.h"
#include "luxir/util/random.h"
#include "luxir/util/Uuid.h"

using namespace luxir;
using namespace luxir::test;

namespace {

enum class Holes { NONE, PERIODIC, RANDOM, CLUSTERED, DENSE, TWO_TERMS, COPYABLE };

int setting(const char* name, int fallback) {
  auto value = std::getenv(name);
  return value ? std::stoi(value) : fallback;
}

bool eraseRow(Holes holes, int local, SplitMix64& random) {
  switch (holes) {
    case Holes::COPYABLE:
    case Holes::NONE: return false;
    case Holes::TWO_TERMS:
    case Holes::PERIODIC: return local % 127 == 1;
    case Holes::RANDOM: return random.rint(128) == 0;
    case Holes::CLUSTERED: return (local + 7) % 2048 < 16;
    case Holes::DENSE: return local % 2 == 0;
  }
  std::unreachable();
}

LuxirConfig plainConfig(const std::filesystem::path& dir) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = dir.string();
  config.index.merge_factor = 10000;
  return config;
}

// Publish once. Every implementation opens its own copy of these exact files.
void createPlainFixture(const std::filesystem::path& dir, int sources, int rows, Holes holes) {
  auto staging = dir.parent_path() / newUuid();
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(staging); });
  {
    LuxirNode node(plainConfig(staging));
    CollectionHelper h(node);
    auto w = h.getIndexWriter();
    if (holes == Holes::COPYABLE) {
      SchemaBuilder schema;
      auto& payload = schema.field("raw");
      payload.type = api::FieldDef::FieldClass::TEXT;
      payload.index = api::FieldDef::IndexMode::NONE;
      payload.stored = true;
      schema.set(h.collection());
    }
    SplitMix64 terms(42);
    for (int s = 0; s < sources; ++s) {
      auto& inv = w->obtainInverter();
      auto& ids = inv.getIndexHandler("id");
      auto& body = inv.getIndexHandler("body_t");
      auto* numeric = holes == Holes::COPYABLE ? &inv.getIndexHandler("value_i") : nullptr;
      auto* raw = numeric ? &inv.getIndexHandler("raw") : nullptr;
      for (int local = 0; local < rows; ++local) {
        inv.startDoc();
        if (numeric) {
          numeric->index(inv, (int64_t)local * 13 - s);
          raw->index(inv, std::to_string(local));
        }
        ids.index(inv, std::to_string((int64_t)s * rows + local));
        std::string text = "common common";
        if (holes == Holes::TWO_TERMS) text += " next";
        else for (int t = 0; t < 32; ++t) text += " t" + std::to_string(terms.rint(1024));
        body.index(inv, text);
        inv.finishDoc();
      }
      w->releaseInverter(inv, true);
      w->testDrain();
    }
    h.commit();
    std::vector<std::string> deletes;
    auto flushDeletes = [&] {
      if (!deletes.empty() && !h.deleteByIds(deletes).success) throw std::runtime_error("fixture deletes failed");
      deletes.clear();
    };
    int64_t removed = 0;
    SplitMix64 random(13);
    for (int s = 0; s < sources; ++s) {
      for (int local = 0; local < rows; ++local) {
        if (eraseRow(holes, local, random)) {
          deletes.push_back(std::to_string((int64_t)s * rows + local));
          ++removed;
        }
        if (deletes.size() == 4096) flushDeletes();
      }
    }
    flushDeletes();
    h.commit();
    auto reader = w->snapshots.readers.getReader();
    if ((int)reader->segments().size() != sources || reader->liveDocs() != (int64_t)sources * rows - removed)
      throw std::runtime_error("fixture lost a source or delete");
  }
  std::filesystem::rename(staging, dir);
}

// Segment data files are immutable. Give each writer independent publication
// state without dirtying a corpus-sized copy immediately before the timed sync.
void clonePlainFixture(const std::filesystem::path& fixture, const std::filesystem::path& work) {
  std::filesystem::create_directory(work);
  for (const auto& file : std::filesystem::recursive_directory_iterator(fixture)) {
    auto dest = work / file.path().lexically_relative(fixture);
    if (file.is_directory()) std::filesystem::create_directory(dest);
    else if (Manifest::segmentDataFile(file.path().filename().string())) std::filesystem::create_hard_link(file.path(), dest);
    else std::filesystem::copy_file(file.path(), dest);
  }
}

void BM_PlainPostingsMerge(benchmark::State& state, Holes holes) {
  int sources = setting("LUXIR_PLAIN_SOURCES", 8);
  int rows = setting("LUXIR_PLAIN_ROWS_PER_SOURCE", 16384);
  if (sources < 2 || rows < 2 || (int64_t)sources * rows >= PostingsReader::MAX_SEGMENT_DOCS)
    throw std::invalid_argument("plain merge corpus exceeds the one-output limit");
  const char* configured = std::getenv("LUXIR_PLAIN_FIXTURES");
  auto root = configured ? std::filesystem::path(configured) : std::filesystem::temp_directory_path() / newUuid();
  std::filesystem::create_directories(root);
  auto cleanup = scope_guard([&] { if (!configured) std::filesystem::remove_all(root); });
  auto fixture = root / std::format("plain-{}-{}-{}", sources, rows, (int)holes);
  if (!std::filesystem::exists(fixture)) createPlainFixture(fixture, sources, rows, holes);
  for (auto _ : state) {
    auto work = root / newUuid();
    auto remove = scope_guard([&] { std::filesystem::remove_all(work); });
    clonePlainFixture(fixture, work);
    LuxirNode node(plainConfig(work));
    CollectionHelper h(node);
    auto w = h.getIndexWriter();
    auto reader = w->snapshots.readers.getReader();
    int64_t live = reader->liveDocs();
    if ((int)reader->segments().size() != sources ||
        !std::ranges::all_of(reader->segments(), [rows](const auto& seg) { return seg.maxDoc() == rows; }) ||
        ((holes == Holes::NONE || holes == Holes::COPYABLE) != (live == (int64_t)sources * rows)))
      throw std::runtime_error("unexpected plain merge inputs");
    if (holes == Holes::TWO_TERMS) {
      w->termPartitionMinBytes = INT64_MAX;
      // Both consecutive posting lists traverse every physical local in every
      // source. One hole per 127 leaves survivors in every rank-directory word.
      for (const auto& segment : reader->segments()) {
        MemPool pool;
        auto& p = segment.postingsReader();
        TermsEnum terms(pool, p, *p.fieldInfo("body_t"));
        for (std::string_view wanted : {"common", "next"}) {
          if (!terms.nextTerm() || (std::string_view)terms.term() != wanted || terms.docFreq() != rows)
            throw std::runtime_error("unexpected map working set");
        }
        if (terms.nextTerm()) throw std::runtime_error("unexpected third positional term");
      }
      state.counters["active_compact_map_bytes"] = (double)sources * FixedBitSet::sizeInWords(rows) * 12;
    }
    using Clock = std::chrono::steady_clock;
    Clock::time_point worker, diff;
    int workers = 0, diffs = 0;
    Signal::listen("mergeStart", [&](void*, void*, void*) -> void* {
      ++workers;
      worker = Clock::now();
      return nullptr;
    });
    Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
      diff = Clock::now();
      ++diffs;
      return nullptr;
    });
    size_t peakFields = 0;
    std::atomic<int> stagingRefusals = 0, physicalFiles = 0, admissionWaits = 0;
    std::mutex fieldMutex;
    std::map<std::thread::id, std::vector<std::pair<std::string, Clock::time_point>>> starts;
    std::map<std::string, double> fieldMs, rangeStartMs, rangeEncodeMs;
    Signal::listen("termRangeStreamsCheckedOut", [&](void*, void*, void*) -> void* {
      auto encoded = Clock::now();
      std::lock_guard lock(fieldMutex);
      const auto& [name, start] = starts.at(std::this_thread::get_id()).back();
      rangeStartMs[name] = std::chrono::duration<double, std::milli>(start - worker).count();
      rangeEncodeMs[name] = std::chrono::duration<double, std::milli>(encoded - start).count();
      return nullptr;
    });
    Signal::listen("mergeFieldLane", [&](void* a, void*, void*) -> void* {
      std::lock_guard lock(fieldMutex);
      starts[std::this_thread::get_id()].emplace_back(*(std::string*)a, Clock::now());
      peakFields = std::max(peakFields, starts.size());
      return nullptr;
    });
    Signal::listen("segmentMergeBody", [&](void*, void*, void*) -> void* {
      auto end = Clock::now();
      std::lock_guard lock(fieldMutex);
      auto it = starts.find(std::this_thread::get_id());
      if (it == starts.end()) throw std::runtime_error("missing field start");
      fieldMs[it->second.back().first] += std::chrono::duration<double, std::milli>(end - it->second.back().second).count();
      it->second.pop_back();
      if (it->second.empty()) starts.erase(it);
      return nullptr;
    });
    int placements = 0;
    int64_t maxRanks = 0, ranks = 0, inverse = 0, tape = 0, locals = 0, advances = 0;
    std::atomic<int> sorts = 0, sealedRuns = 0, streamTerms = 0, storedCopies = 0;
    Signal::listen("mergeOrderBuilt", [&](void* a, void*, void*) -> void* {
      const auto& placement = *(MergeOrder*)a;
      ++placements;
      for (size_t i = 0; i < placement.sourceCount(); ++i) {
        const auto& source = placement.source(i);
        size_t maxWords = source.numLive < source.maxDoc ? FixedBitSet::sizeInWords(source.maxDoc) : 0;
        if (source.blockRanks.capacity() > maxWords || source.kind != MergeOrder::Class::CONTIGUOUS)
          throw std::runtime_error("unexpected plain source placement");
        maxRanks += (int64_t)maxWords * sizeof(int32_t);
        ranks += (int64_t)source.blockRanks.capacity() * sizeof(int32_t);
        locals += (int64_t)source.permutation.capacity() * sizeof(int32_t);
        inverse += (int64_t)source.destinationBytes();
      }
      tape += placement.sequenceBytes();
      advances += placement.advances();
      return nullptr;
    });
    Signal::listen("indexSortOrder", [&](void*, void*, void*) -> void* { ++sorts; return nullptr; });
    for (auto name : {"mergeKeyRunsReady", "storedRangesSealed", "postingDescriptorsSealed"})
      Signal::listen(name, [&](void*, void*, void*) -> void* { ++sealedRuns; return nullptr; });
    Signal::listen("mergePostingStreams", [&](void*, void*, void*) -> void* { ++streamTerms; return nullptr; });
    Signal::listen("storedFieldsMergeSource", [&](void*, void*, void* copy) -> void* {
      if (*(bool*)copy) ++storedCopies;
      return nullptr;
    });
    std::atomic<int64_t> holeCheckedStreams = 0, positionBlocks = 0, numericBlocks = 0, storedChunks = 0;
    Signal::listen("storedExtentChunksCopied", [&](void* count, void*, void*) -> void* {
      storedChunks += *(int32_t*)count;
      return nullptr;
    });
    Signal::listen("mergePositionBlocksCopied", [&](void* count, void* checked, void*) -> void* {
      holeCheckedStreams += *(int64_t*)checked;
      positionBlocks += *(int64_t*)count;
      return nullptr;
    });
    Signal::listen("mergeNumericBlocksCopied", [&](void* count, void*, void*) -> void* {
      numericBlocks += *(int64_t*)count;
      return nullptr;
    });
    std::atomic<uint64_t> scratchReadBytes = 0, scratchWriteBytes = 0, scratchReads = 0;
    Signal::listen("scratchWrite", [&](void*, void* size, void*) -> void* {
      scratchWriteBytes += *(size_t*)size;
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void*, void* size, void*) -> void* {
      scratchReadBytes += *(size_t*)size;
      ++scratchReads;
      return nullptr;
    });
    Signal::listen("mergeStagingRefused", [&](void*, void*, void*) -> void* { ++stagingRefusals; return nullptr; });
    Signal::listen("stagedStreamToFile", [&](void*, void*, void*) -> void* { ++physicalFiles; return nullptr; });
    Signal::listen("mergeAdmissionDemand", [&](void* d, void*, void*) -> void* {
      if (*(int64_t*)d > 0) ++admissionWaits;
      return nullptr;
    });
    auto removeListeners = scope_guard([] {
      for (auto name : {"scratchRead", "scratchWrite", "termRangeStreamsCheckedOut", "mergeStagingRefused", "stagedStreamToFile", "mergeAdmissionDemand", "mergeStart", "mergeLiveDocsDiff", "mergeFieldLane", "segmentMergeBody",
                        "mergeOrderBuilt", "indexSortOrder", "mergeKeyRunsReady", "storedRangesSealed",
                        "postingDescriptorsSealed", "mergePostingStreams", "storedFieldsMergeSource",
                        "mergePositionBlocksCopied", "mergeNumericBlocksCopied", "storedExtentChunksCopied"})
        Signal::unlisten(name);
    });
    reader.reset();
    auto start = std::chrono::steady_clock::now();
    w->mergeSegments();
    auto end = Clock::now();
    state.SetIterationTime(std::chrono::duration<double>(end - start).count());
    if (workers != 1 || diffs != 1 || worker < start || diff <= worker || !starts.empty())
      throw std::runtime_error("missing plain merge worker boundary");
    state.counters["worker_ms"] = std::chrono::duration<double, std::milli>(diff - worker).count();
    state.counters["before_worker_ms"] = std::chrono::duration<double, std::milli>(worker - start).count();
    state.counters["after_worker_ms"] = std::chrono::duration<double, std::milli>(end - diff).count();
    for (auto& [name, ms] : rangeStartMs) state.counters["range_start_ms_" + name] = ms;
    for (auto& [name, ms] : rangeEncodeMs) state.counters["range_encode_ms_" + name] = ms;
    for (auto& [name, ms] : fieldMs) state.counters["field_ms_" + name] = ms;
    if (placements != 1 || ranks > maxRanks || inverse || tape || locals || advances || sorts || sealedRuns || streamTerms)
      throw std::runtime_error("unexpected sort structures in a plain merge");
    if (configured && (admissionWaits || stagingRefusals || scratchWriteBytes || scratchReads))
      throw std::runtime_error("plain replay constrained by merge RAM; check the node budget");
    state.counters["scratch_write_bytes"] = (double)scratchWriteBytes.load();
    state.counters["scratch_read_bytes"] = (double)scratchReadBytes.load();
    state.counters["scratch_reads"] = (double)scratchReads.load();
    state.counters["budget_bytes"] = node.getIndexRamBudget().totalBytes();
    state.counters["peak_field_workers"] = peakFields;
    state.counters["staging_refusals"] = stagingRefusals.load();
    state.counters["streams_to_output_file"] = physicalFiles.load();
    state.counters["admission_demands"] = admissionWaits.load();
    state.counters["rank_bytes"] = (double)ranks;
    state.counters["inverse_bytes"] = (double)inverse;
    state.counters["tape_bytes"] = (double)tape;
    state.counters["permutation_bytes"] = (double)locals;
    state.counters["head_advances"] = (double)advances;
    state.counters["sorts"] = sorts.load();
    state.counters["sealed_runs"] = sealedRuns.load();
    state.counters["posting_stream_groups"] = streamTerms.load();
    state.counters["stored_extent_copies"] = storedCopies.load();
    if ((live == (int64_t)rows * sources) != (holeCheckedStreams == 0))
      throw std::runtime_error("unexpected positional hole-check dispatch");
    state.counters["hole_checked_streams"] = (double)holeCheckedStreams.load();
    state.counters["positional_blocks"] = (double)positionBlocks.load();
    state.counters["numeric_blocks"] = (double)numericBlocks.load();
    state.counters["stored_chunks"] = (double)storedChunks.load();
    if (rows >= 16384) {
      // With this corpus, sparse holes leave complete positional and stored
      // blocks. Dense deletion and the two ubiquitous terms need not do so.
      if (holes != Holes::DENSE && holes != Holes::TWO_TERMS && (!positionBlocks || !storedChunks))
        throw std::runtime_error("plain merge skipped surviving block copies");
      if ((holes == Holes::NONE || holes == Holes::COPYABLE) && storedCopies != sources)
        throw std::runtime_error("clean stored extent was rebuilt");
    }
    if (holes == Holes::COPYABLE && rows >= (int)IntColReader::BLOCK_SIZE && !numericBlocks)
      throw std::runtime_error("aligned numeric blocks were rebuilt");
    reader = w->snapshots.readers.getReader();
    if (reader->segments().size() != 1 || reader->segments()[0].maxDoc() != live)
      throw std::runtime_error("plain merge did not compact the expected rows");
  }
}
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, all_live, Holes::NONE)->UseManualTime()->Iterations(1);
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, periodic, Holes::PERIODIC)->UseManualTime()->Iterations(1);
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, random, Holes::RANDOM)->UseManualTime()->Iterations(1);
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, clustered, Holes::CLUSTERED)->UseManualTime()->Iterations(1);
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, dense_delete, Holes::DENSE)->UseManualTime()->Iterations(1);
TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, two_terms, Holes::TWO_TERMS)->UseManualTime()->Iterations(1);

TUNING_BENCHMARK_CAPTURE(BM_PlainPostingsMerge, copyable, Holes::COPYABLE)->UseManualTime()->Iterations(1);

} // namespace
