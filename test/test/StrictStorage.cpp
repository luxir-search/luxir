// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "StrictStorage.h"
#include "GatedStorage.h"
#include "ReferenceCacheCore.h"
#include "luxir/store/cache/RangeCache.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <new>
#include <stdexcept>

#include "LuxirTest.h"
#include "luxir/store/Manifest.h"

namespace luxir::test {

class StrictReadObserver {
public:
  std::atomic<uint64_t> sourceReads = 0;
  std::mutex mutex;
  std::function<void(std::span<const cache::CacheRead>)> observe;
};

namespace {
class StrictAllocations final : public AllocationAccount {
public:
  bool tryReserve(uint64_t) noexcept override { return true; }
  void release(uint64_t) noexcept override {}
};

// Observes real rounds and source fills, including resident hits; no storage result is fabricated.
class ObservedCore final : public cache::CacheCore {
  std::shared_ptr<cache::CacheCore> inner;
  std::shared_ptr<StrictReadObserver> observer;
  class Source final : public ReadSource {
    std::shared_ptr<ReadSource> inner;
    std::shared_ptr<StrictReadObserver> observer;
  public:
    Source(std::shared_ptr<ReadSource> inner, std::shared_ptr<StrictReadObserver> observer)
        : inner(std::move(inner)), observer(std::move(observer)) {}
    uint64_t size() const override { return inner->size(); }
    const ReadIdentity& identity() const override { return inner->identity(); }
    Shape shape() const override { return inner->shape(); }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
      observer->sourceReads += ops.size();
      inner->read(ops, std::move(done));
    }
  };
public:
  ObservedCore(std::shared_ptr<cache::CacheCore> inner, std::shared_ptr<StrictReadObserver> observer)
      : inner(std::move(inner)), observer(std::move(observer)) {}
  std::shared_ptr<cache::FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    return inner->open(identity, size, std::make_shared<Source>(std::move(source), observer), std::move(account));
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<cache::Ledger> parent = {}) override {
    return inner->createLedger(role, std::move(account), std::move(parent));
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file, ReadExtent extent,
                                PartKind kind) override { return inner->tryPin(ledger, file, extent, kind); }
  void submit(cache::Ledger& ledger, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, cache::CacheDone done) noexcept override {
    try {
      std::lock_guard lock(observer->mutex);
      if (observer->observe) observer->observe(required);
    } catch (...) {
      auto error = std::current_exception();
      for (size_t i = 0; i < required.size(); ++i) done(i, {}, error);
      return;
    }
    inner->submit(ledger, required, advisory, std::move(done));
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { inner->adopt(parent, round); }
  void release(cache::Ledger& ledger) noexcept override { inner->release(ledger); }
};
}

StrictStorageCounters::StrictStorageCounters()
    : allocations(std::make_shared<StrictAllocations>()), observer(std::make_shared<StrictReadObserver>()) {
  constexpr uint64_t budget = 256ULL << 20;
  if (productionEngine) {
    cache::CacheOptions options;
    options.capacityBytes = budget;
    options.reclaimReserveBytes = 0;
    core = std::make_shared<cache::RangeCache>(options, allocations);
  } else core = makeReferenceCacheCore(budget, 64ULL << 10, allocations);
  core = std::make_shared<ObservedCore>(std::move(core), observer);
}
std::shared_ptr<InputFile> StrictStorageCounters::image(std::shared_ptr<ReadSource> source) {
  return std::make_shared<InputFile>(core, std::move(source), allocations);
}
uint64_t StrictStorageCounters::sourceReads() const { return observer->sourceReads.load(); }
void StrictStorageCounters::observeRounds(std::function<void(std::span<const cache::CacheRead>)> observe) {
  std::lock_guard lock(observer->mutex);
  observer->observe = std::move(observe);
}

StrictStorageCounters::FileStats StrictStorageCounters::fileStats(std::string_view name) const {
  std::lock_guard lock(mutex);
  auto it = files.find(name);
  return it == files.end() ? FileStats{} : it->second;
}

uint64_t StrictStorageCounters::totalSubmissions() const {
  std::lock_guard lock(mutex);
  return submissions;
}

uint64_t StrictStorageCounters::totalChecks() const {
  std::lock_guard lock(mutex);
  return checks;
}

StrictStorageCounters::LiveStats StrictStorageCounters::liveStats() const {
  std::lock_guard lock(mutex);
  return live;
}

void StrictStorageCounters::logSummary() const {
  std::lock_guard lock(mutex);
  uint64_t acquires = 0, metadata = 0, uniqueParts = 0, wholeFiles = 0, sizes = 0, batches = 0;
  for (const auto& [name, file] : files) {
    acquires += file.acquires;
    batches += file.batches;
    metadata += file.metadataAcquires;
    uniqueParts += file.parts.size();
    wholeFiles += file.wholeFileAccesses;
    sizes += file.sizeRequests;
  }
  LOG_INFO("strict: acquires={} (metadata={}), submissions={} (batches={}), unique parts={}, peak live holds={}, "
           "peak live bytes={}, whole-file accesses={}, size requests={}",
           acquires, metadata, submissions, batches, uniqueParts, live.peakHolds, live.peakBytes, wholeFiles, sizes);
}

StrictLayer::~StrictLayer() {
  counters->logSummary();
}

void StrictStorageCounters::wholeFile(std::string_view name) {
  std::lock_guard lock(mutex);
  ++files[std::string(name)].wholeFileAccesses;
}

void StrictStorageCounters::sizeRequested(std::string_view name) {
  std::lock_guard lock(mutex);
  ++files[std::string(name)].sizeRequests;
}

void StrictStorageCounters::gateBatches(std::string name, std::shared_ptr<BatchGate> gate) {
  std::lock_guard lock(mutex);
  batchGates.emplace(std::move(name), std::move(gate));
}

std::shared_ptr<BatchGate> StrictStorageCounters::submitted(std::string_view name, bool batch) {
  std::lock_guard lock(mutex);
  auto& file = files[std::string(name)];
  file.lastSubmission = ++submissions;
  if (!file.submissions++) file.firstSubmission = submissions;
  if (!batch) return {};
  ++file.batches;
  auto it = batchGates.find(name);
  return it == batchGates.end() ? nullptr : it->second;
}

void StrictStorageCounters::acquired(std::string_view name, ByteRange range) {
  std::lock_guard lock(mutex);
  auto& file = files[std::string(name)];
  file.parts.emplace(range.offset, range.length);
  ++file.acquires;
  if (range.readClass == ReadClass::METADATA) {
    file.metadataParts.emplace(range.offset, range.length);
    ++file.metadataAcquires;
  }
  file.acquiredBytes += range.length;
  ++live.holds;
  live.bytes += range.length;
  live.peakHolds = std::max(live.peakHolds, live.holds);
  live.peakBytes = std::max(live.peakBytes, live.bytes);
}

void StrictStorageCounters::checked(std::string_view name, ByteRange range) {
  std::lock_guard lock(mutex);
  auto& file = files[std::string(name)];
  ++checks;
  ++file.checks;
  file.parts.emplace(range.offset, range.length);
  if (range.readClass == ReadClass::METADATA) file.metadataParts.emplace(range.offset, range.length);
}

void StrictStorageCounters::released(uint64_t length) noexcept {
  std::lock_guard lock(mutex);
  --live.holds;
  live.bytes -= length;
}

namespace {

class StrictFileState : public HoldOwner {
  struct Retained {
    HeldRange hold;  // The bridge owns the scope; this wrapper counts legacy hold lifetimes only.
  };
  std::shared_ptr<StrictStorageCounters> counters;
  std::string name;
  std::optional<uint64_t> segmentFile;  // The number of a base segment data file.
  bool denyWhole;
  bool sized;  // Opened with a size, so size() makes no request.
  std::atomic<uint64_t> liveHolds{0};
  // Each part's class in this open file. Keyed per open file, not by name:
  // names repeat across incarnations, and every reader of one segment shares
  // its open files.
  std::mutex classesMutex;
  std::map<std::pair<uint64_t, uint64_t>, ReadClass> classes;

public:
  StrictFileState(std::shared_ptr<StrictStorageCounters> counters, std::string_view name, StrictWholeFiles mode,
                  bool sized)
      : counters(std::move(counters)), name(name), segmentFile(Manifest::segmentDataFileNumber(name)),
        denyWhole(mode == StrictWholeFiles::DENY && segmentFile), sized(sized) {}

  // A hold must not outlive its InputFile: its release would run on freed state.
  ~StrictFileState() {
    if (auto live = liveHolds.load()) {
      std::fprintf(stderr, "strict: %llu holds outlive their InputFile %s\n", (unsigned long long)live, name.c_str());
      std::abort();
    }
  }

  void sizeRequested() {
    if (!sized) counters->sizeRequested(name);
  }
  std::shared_ptr<BatchGate> submitted(bool batch) {
    if (counters->takeInjectedFailure()) throw FileIOException("strict: injected acquire failure on " + name);
    return counters->submitted(name, batch);
  }

  void checked(ByteRange range) {
    if (counters->takeInjectedFailure()) throw FileIOException("strict: injected scope failure on " + name);
    counters->checked(name, range);
  }

  // A part's bytes are metadata or data whoever reads them, so a cache hint
  // must not depend on which reader acquires the part first.
  void checkClass(ByteRange range) {
    std::lock_guard lock(classesMutex);
    auto [found, added] = classes.try_emplace({range.offset, range.length}, range.readClass);
    if (!added && found->second != range.readClass) {
      throw std::logic_error(std::format("strict: {} [{}, +{}) acquired as both METADATA and DATA", name,
                                         range.offset, range.length));
    }
  }

  // A whole-file read, or in a segment data file a read no part makes: one
  // from offset 0 past the header (no part starts at 0), or one to EOF outside
  // file 0 (the writer pads every other file after its last part).
  bool readsWholeFile(ByteRange range, uint64_t size) const {
    if (range.offset == 0 && range.length == size) return true;
    if (!segmentFile) return false;
    if (range.offset == 0 && range.length > Postings::LUXIR_HEADER.size()) return true;
    return *segmentFile != Postings::PRIMARY_FILE && range.length && range.offset + range.length == size;
  }

  void wholeFile() {
    counters->wholeFile(name);
    if (denyWhole) throw FileIOException("strict: whole-file access to segment data file " + name);
  }

  HeldRange retain(HeldRange source, ByteRange range) {
    if (!range.length) return source;
    auto retained = std::make_unique<Retained>(std::move(source));
    counters->acquired(name, range);
    liveHolds.fetch_add(1, std::memory_order_relaxed);
    auto data = retained->hold.getData();
    return {data, range.length, this, (uintptr_t)retained.release()};
  }

  void release(const HeldRange& hold) noexcept override {
    delete (Retained*)hold.getToken();
    counters->released(hold.getLength());
    liveHolds.fetch_sub(1, std::memory_order_relaxed);
  }

};

class StrictInputFile : public InputFile {
  // Preserve the shared_ptr as returned, including any aliasing lease.
  std::shared_ptr<InputFile> delegate;
  std::shared_ptr<StrictFileState> state;

  void checkRead(ReadExtent extent, PartKind kind) const override {
    ReadClass readClass = ReadClass::DATA;
    switch (kind) {
      case PartKind::HEADER: case PartKind::CATALOG: case PartKind::CONTROL:
      case PartKind::TERM_OFFSETS: case PartKind::TERM_TRIE: case PartKind::COLUMN_INDEX:
      case PartKind::POINTS_INDEX: case PartKind::STORED_INDEX: case PartKind::ID_FILTER:
      case PartKind::VERSIONS: readClass = ReadClass::METADATA; break;
      default: break;
    }
    ByteRange range{extent.offset(), extent.length(), readClass};
    state->checkClass(range);
    if (state->readsWholeFile(range, extent.fileSize())) state->wholeFile();
    state->checked(range);
  }

public:
  StrictInputFile(std::shared_ptr<InputFile> inner, std::shared_ptr<StrictFileState> state)
      : delegate(std::move(inner)), state(std::move(state)) { copyImage(*delegate); }

  size_t size() override {
    state->sizeRequested();
    return delegate->size();
  }
  bool holdsFree() const override { return false; }

  HeldRange acquire(ByteRange range) override {
    auto fileSize = delegate->size();
    checkRange(range, fileSize);
    state->checkClass(range);
    if (state->readsWholeFile(range, fileSize)) state->wholeFile();
    state->submitted(false);
    auto source = delegate->acquire(range);
    return state->retain(std::move(source), range);
  }

  // Logical checks precede chunk rounding, even on hits; successful bridge holds keep their scopes.
  void acquireBatch(std::span<const ByteRange> ranges, AcquireDone done) noexcept override {
    AcquireDone forward;
    try {
      auto fileSize = delegate->size();
      for (auto range : ranges) {
        checkRange(range, fileSize);
        state->checkClass(range);
        if (state->readsWholeFile(range, fileSize)) state->wholeFile();
      }
      // Copies `done`, so it is still ours to fail if building `forward` throws.
      forward = [state = state, requested = std::vector(ranges.begin(), ranges.end()), done](
                    std::vector<HeldRange>&& delivered, std::exception_ptr failure) noexcept {
        auto sources = std::move(delivered);
        std::vector<HeldRange> holds;
        if (!failure) {
          try {
            if (sources.size() != requested.size()) {
              throw FileIOException("strict: batch returned the wrong number of holds");
            }
            holds.reserve(sources.size());
            for (size_t i = 0; i < sources.size(); ++i) {
              holds.push_back(state->retain(std::move(sources[i]), requested[i]));
            }
          } catch (...) {
            holds.clear();
            failure = std::current_exception();
          }
        }
        sources.clear();
        done(std::move(holds), std::move(failure));
      };
      if (auto gate = state->submitted(true)) {
        GatedInputFile(delegate, *gate, false).acquireBatch(ranges, std::move(forward));
        return;
      }
    } catch (...) {
      done({}, std::current_exception());
      return;
    }
    delegate->acquireBatch(ranges, std::move(forward));
  }

  void prefetch(size_t offset, size_t length) override { delegate->prefetch(offset, length); }
};

class StrictChecksumReader : public ChecksumReader {
  std::shared_ptr<ChecksumReader> delegate;
  std::shared_ptr<StrictStorageCounters> counters;
  std::shared_ptr<StrictFileState> state;

public:
  StrictChecksumReader(std::shared_ptr<ChecksumReader> inner, std::shared_ptr<StrictStorageCounters> counters,
                       std::shared_ptr<StrictFileState> state)
      : delegate(std::move(inner)), counters(std::move(counters)), state(std::move(state)) {}

  uint64_t size() const override { return delegate->size(); }

  std::shared_ptr<ReadSource> source() override { return delegate->source(); }

  std::shared_ptr<InputFile> map() override {
    auto file = counters->image(delegate->source());
    if (!file) return {};
    return std::make_shared<StrictInputFile>(std::move(file), state);
  }

  FileCheck checksum(const std::function<void(size_t)>& progress) override {
    return delegate->checksum(progress);
  }
};

} // namespace

std::shared_ptr<InputFile> StrictDirectory::openFile(std::string_view name, OpenOptions options) {
  auto source = delegate->openSource(name, options);
  if (!source) return {};
  auto file = counters->image(std::move(source));
  if (options.size && options.size != file->size()) {
    throw FileIOException("strict: open size differs from file " + std::string(name));
  }
  auto state = std::make_shared<StrictFileState>(counters, name, mode, options.size != 0);
  return std::make_shared<StrictInputFile>(std::move(file), std::move(state));
}

std::shared_ptr<ChecksumReader> StrictDirectory::openChecksum(std::string_view name, bool direct) {
  auto reader = delegate->openChecksum(name, direct);
  if (!reader) return {};
  auto state = std::make_shared<StrictFileState>(counters, name, mode, false);
  return std::make_shared<StrictChecksumReader>(std::move(reader), counters, std::move(state));
}

} // namespace luxir::test
