// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "StrictStorage.h"
#include "ReferenceCacheCore.h"
#include "luxir/store/cache/RangeCache.h"

#include <atomic>
#include <format>
#include <stdexcept>

#include "LuxirTest.h"
#include "luxir/store/Manifest.h"

namespace luxir::test {

class StrictReadObserver {
public:
  std::atomic<uint64_t> sourceReads = 0, sourceCalls = 0, sourceBytes = 0;
  std::atomic<uint64_t> pins = 0, rounds = 0, ledgers = 0;
  std::atomic<uint64_t> pendingDocsRounds = 0;
  std::mutex mutex;
  std::function<void(std::span<const cache::CacheRead>)> observe;
  std::function<void(std::span<const cache::CacheRead>)> advice;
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
      ++observer->sourceCalls;
      uint64_t bytes = 0;
      for (const auto& op : ops) bytes += op.length;
      observer->sourceBytes += bytes;
      inner->read(ops, std::move(done));
    }
  };
public:
  ObservedCore(std::shared_ptr<cache::CacheCore> inner, std::shared_ptr<StrictReadObserver> observer)
      : inner(std::move(inner)), observer(std::move(observer)) {}
  uint64_t readThroughBytes(cache::FileState& file) const noexcept override { return inner->readThroughBytes(file); }
  uint64_t chunkBytes(cache::FileState& file) const noexcept override { return inner->chunkBytes(file); }
  cache::ScopeOwner* admit(const std::shared_ptr<cache::CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account) override {
    ++observer->ledgers;
    return inner->admit(self, role, account);
  }
  std::shared_ptr<cache::FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    return inner->open(identity, size, std::make_shared<Source>(std::move(source), observer), std::move(account));
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<cache::Ledger> parent = {}) override {
    ++observer->ledgers;
    return inner->createLedger(role, std::move(account), std::move(parent));
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file, ReadExtent extent,
                                PartKind kind) override {
    ++observer->pins;
    return inner->tryPin(ledger, file, extent, kind);
  }
  cache::SubmitResult submit(cache::Ledger& ledger, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, std::span<cache::CacheResult> results, RequestControl* caller,
      const ReadContextPtr& context) noexcept override {
    try {
      ++observer->rounds;
      std::lock_guard lock(observer->mutex);
      if (observer->observe) observer->observe(required);
      if (observer->advice && !advisory.empty()) observer->advice(advisory);
    } catch (const RequestInterrupted& stop) {
      if (!caller) return {{}, std::current_exception()};
      caller->taskFailed(stop);
      return {{}, {}, caller->latchedReason()};
    } catch (...) {
      return {{}, std::current_exception()};
    }
    auto result = inner->submit(ledger, required, advisory, results, caller, context);
    if (result.pending && std::ranges::any_of(required, [](const auto& read) {
          return read.kind == PartKind::DOCS;
        })) ++observer->pendingDocsRounds;
    return result;
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { inner->adopt(parent, round); }
  void release(cache::Ledger& ledger) noexcept override { inner->release(ledger); }
  void finishedReading(cache::FileState& file, ReadExtent extent) noexcept override { inner->finishedReading(file, extent); }
};
}

StrictStorageCounters::StrictStorageCounters(uint64_t chunkBytes, double mergeAmplification, bool headroom,
                                             std::shared_ptr<AllocationAccount> account,
                                             std::shared_ptr<AllocationAccount> metadata)
    : allocations(account ? std::move(account) : std::make_shared<StrictAllocations>()),
      observer(std::make_shared<StrictReadObserver>()) {
  constexpr uint64_t budget = 256ULL << 20;
  if (productionEngine) {
    cache::CacheOptions options;
    options.headroom = headroom;
    options.chunkBytes = chunkBytes;
    options.mergeAmplification = mergeAmplification;
    options.capacityBytes = budget;
    options.reclaimReserveBytes = 0;
    core = std::make_shared<cache::RangeCache>(options, metadata ? std::move(metadata) : allocations);
  } else core = makeReferenceCacheCore(budget, chunkBytes, allocations);
  engine = core;
  core = std::make_shared<ObservedCore>(std::move(core), observer);
}
std::shared_ptr<InputFile> StrictStorageCounters::image(std::shared_ptr<ReadSource> source) {
  return std::make_shared<InputFile>(core, std::move(source), allocations);
}
uint64_t StrictStorageCounters::sourceReads() const { return observer->sourceReads.load(); }
uint64_t StrictStorageCounters::sourceCalls() const { return observer->sourceCalls.load(); }
uint64_t StrictStorageCounters::sourceBytes() const { return observer->sourceBytes.load(); }
StrictStorageCounters::ReadCounts StrictStorageCounters::readCounts() const {
  return {observer->pins.load(), observer->rounds.load(), observer->ledgers.load(), observer->pendingDocsRounds.load()};
}
uint64_t StrictStorageCounters::discardUnpinned() {
  if (auto* production = dynamic_cast<cache::RangeCache*>(engine.get())) return production->reclaim(UINT64_MAX, true);
  uint64_t before = 0, after = 0;
  for (const auto& chunk : referenceResidentChunks(*engine)) before += chunk.length;
  discardReferenceUnpinned(*engine);
  for (const auto& chunk : referenceResidentChunks(*engine)) after += chunk.length;
  return before - after;
}
void StrictStorageCounters::observeRounds(std::function<void(std::span<const cache::CacheRead>)> observe) {
  std::lock_guard lock(observer->mutex);
  observer->observe = std::move(observe);
}

void StrictStorageCounters::observeAdvice(std::function<void(std::span<const cache::CacheRead>)> observe) {
  std::lock_guard lock(observer->mutex);
  observer->advice = std::move(observe);
}

StrictStorageCounters::FileStats StrictStorageCounters::fileStats(std::string_view name) const {
  std::lock_guard lock(mutex);
  auto it = files.find(name);
  return it == files.end() ? FileStats{} : it->second;
}

uint64_t StrictStorageCounters::checksOf(PartKind kind) const {
  std::lock_guard lock(mutex);
  auto it = checksByKind.find(kind);
  return it == checksByKind.end() ? 0 : it->second;
}

uint64_t StrictStorageCounters::totalChecks() const {
  std::lock_guard lock(mutex);
  return checks;
}

void StrictStorageCounters::logSummary() const {
  std::lock_guard lock(mutex);
  uint64_t uniqueParts = 0, metadataParts = 0, wholeFiles = 0, sizes = 0;
  for (const auto& [name, file] : files) {
    uniqueParts += file.parts.size();
    metadataParts += file.metadataParts.size();
    wholeFiles += file.wholeFileAccesses;
    sizes += file.sizeRequests;
  }
  LOG_INFO("strict: checks={}, source reads={}, unique parts={} (metadata={}), whole-file accesses={}, size requests={}",
           checks, sourceReads(), uniqueParts, metadataParts, wholeFiles, sizes);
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

void StrictStorageCounters::observeChecks(std::function<void(std::string_view, ReadExtent, PartKind)> observe) {
  std::lock_guard lock(mutex);
  checkObserver = std::move(observe);
}

void StrictStorageCounters::checked(std::string_view name, ReadExtent extent, PartKind kind, bool metadata) {
  std::lock_guard lock(mutex);
  auto& file = files[std::string(name)];
  ++checks;
  ++file.checks;
  ++checksByKind[kind];
  file.parts.emplace(extent.offset(), extent.length());
  if (metadata) file.metadataParts.emplace(extent.offset(), extent.length());
  if (checkObserver) checkObserver(name, extent, kind);
}

namespace {

class StrictFileState {
  std::shared_ptr<StrictStorageCounters> counters;
  std::string name;
  std::optional<uint64_t> segmentFile;  // The number of a base segment data file.
  bool denyWhole;
  bool sized;  // Opened with a size, so size() makes no request.
  // Each part's class in this open file. Keyed per open file, not by name:
  // names repeat across incarnations, and every reader of one segment shares
  // its open files.
  std::mutex classesMutex;
  std::map<std::pair<uint64_t, uint64_t>, bool> classes;

public:
  StrictFileState(std::shared_ptr<StrictStorageCounters> counters, std::string_view name, StrictWholeFiles mode,
                  bool sized)
      : counters(std::move(counters)), name(name), segmentFile(Manifest::segmentDataFileNumber(name)),
        denyWhole(mode == StrictWholeFiles::DENY && segmentFile), sized(sized) {}

  void sizeRequested() {
    if (!sized) counters->sizeRequested(name);
  }
  void checked(ReadExtent extent, PartKind kind, bool metadata) {
    if (counters->takeInjectedFailure()) throw FileIOException("strict: injected scope failure on " + name);
    counters->checked(name, extent, kind, metadata);
  }

  // A part's bytes are metadata or data whoever reads them, so a cache hint
  // must not depend on which reader pins the part first.
  void checkClass(uint64_t offset, uint64_t length, bool metadata) {
    std::lock_guard lock(classesMutex);
    auto [found, added] = classes.try_emplace({offset, length}, metadata);
    if (!added && found->second != metadata) {
      throw std::logic_error(std::format("strict: {} [{}, +{}) read as both METADATA and DATA", name,
                                         offset, length));
    }
  }

  // A whole-file read, or in a segment data file a read no part makes: one
  // from offset 0 past the header (no part starts at 0), or one to EOF outside
  // file 0 (the writer pads every other file after its last part).
  bool readsWholeFile(uint64_t offset, uint64_t length, uint64_t size) const {
    if (offset == 0 && length == size) return true;
    if (!segmentFile) return false;
    if (offset == 0 && length > Postings::LUXIR_HEADER.size()) return true;
    return *segmentFile != Postings::PRIMARY_FILE && length && offset + length == size;
  }

  void wholeFile() {
    counters->wholeFile(name);
    if (denyWhole) throw FileIOException("strict: whole-file access to segment data file " + name);
  }
};

class StrictInputFile : public InputFile {
  // Preserve the shared_ptr as returned, including any aliasing lease.
  std::shared_ptr<InputFile> delegate;
  std::shared_ptr<StrictFileState> state;

  void checkRead(ReadExtent extent, PartKind kind) const override {
    bool metadata = isMetadata(kind);
    state->checkClass(extent.offset(), extent.length(), metadata);
    if (state->readsWholeFile(extent.offset(), extent.length(), extent.fileSize())) state->wholeFile();
    state->checked(extent, kind, metadata);
  }

public:
  StrictInputFile(std::shared_ptr<InputFile> inner, std::shared_ptr<StrictFileState> state)
      : delegate(std::move(inner)), state(std::move(state)) { copyImage(*delegate); }

  size_t size() override {
    state->sizeRequested();
    return delegate->size();
  }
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
