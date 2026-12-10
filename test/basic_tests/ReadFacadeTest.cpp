// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/StorageReadError.h"
#include <future>
#include <barrier>
#include <latch>
#include <thread>
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/RowReadAhead.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/VerifiedDirectory.h"
#include "luxir/store/cache/RangeCache.h"
#include "test/LuxirTest.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/ReadSources.h"
#include "test/ReferenceCacheCore.h"
#include "test/StrictStorage.h"
#include "test/GatedStorage.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
const uint64_t CHUNK = minCacheChunk();

class Pins final : public PinAccount {
public:
  std::atomic<uint64_t> bytes = 0;
  std::atomic<uint64_t> charges = 0;
  std::atomic<uint64_t> released = 0;
  void charge(uint64_t n) override { bytes += n; ++charges; }
  void release(uint64_t n) noexcept override { bytes -= n; released += n; }
};
class Allocations final : public AllocationAccount {
public:
  std::atomic<uint64_t> bytes = 0;
  std::atomic<bool> admit = true;
  bool tryReserve(uint64_t n) noexcept override { if (!admit) return false; bytes += n; return true; }
  void release(uint64_t n) noexcept override { bytes -= n; }
};

std::shared_ptr<ReadSource> testSource(uint64_t bytes = 3 * CHUNK + 17) {
  auto dir = std::make_shared<RAMDir>();
  auto file = dir->createFile("f", {.expectedSize = bytes});
  OutputStream out(file.get());
  std::string data(bytes, 'x');
  for (size_t i = 0; i < data.size(); ++i) data[i] = (char)('a' + i % 26);
  out.writeBytes(data);
  out.close();
  dir->finishFile(*file);
  return dir->openSource("f");
}

struct Cached {
  std::shared_ptr<Allocations> allocations = std::make_shared<Allocations>();
  std::shared_ptr<cache::CacheCore> core = makeReferenceCacheCore(16ULL << 20, CHUNK, allocations);
  std::shared_ptr<Pins> pins = std::make_shared<Pins>();
  std::shared_ptr<CountingReadSource> counted;
  std::shared_ptr<InputFile> file;
  explicit Cached(std::shared_ptr<ReadSource> input = testSource()) : counted(std::make_shared<CountingReadSource>(input)),
      file(std::make_shared<InputFile>(core, counted, allocations)) {}
  ReadRange range(uint64_t offset, uint64_t length) { return ReadPart(*file, 0, file->size(), PartKind::DOCS).subrange(offset, length); }
};

// A real core decorator: native ledgers expose its inline path; opaque ones force virtual dispatch.
class CountedCore final : public cache::CacheCore {
  struct OpaqueLedger final : cache::Ledger {
    std::shared_ptr<cache::Ledger> inner;
    explicit OpaqueLedger(std::shared_ptr<cache::Ledger> inner) : inner(std::move(inner)) {}
  };
  std::shared_ptr<cache::CacheCore> inner;
  bool native;
public:
  uint64_t calls = 0;
  std::function<void()> creating; // Gates lazy initialization without replacing the real engine.
private:
  cache::Ledger& unwrap(cache::Ledger& ledger) const {
    return native ? ledger : *static_cast<OpaqueLedger&>(ledger).inner;
  }
public:
  CountedCore(std::shared_ptr<cache::CacheCore> inner, bool native) : inner(std::move(inner)), native(native) {}
  cache::ScopeOwner* admit(const std::shared_ptr<cache::CacheCore>& self, ReadRole role,
      const std::shared_ptr<PinAccount>& account) override {
    if (!native) return CacheCore::admit(self, role, account);
    if (creating) creating();
    return inner->admit(self, role, account);
  }
  std::shared_ptr<cache::FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    return inner->open(identity, size, std::move(source), std::move(account));
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<cache::Ledger> parent = {}) override {
    if (creating) creating();
    if (parent && !native) parent = static_cast<OpaqueLedger&>(*parent).inner;
    auto ledger = inner->createLedger(role, std::move(account), std::move(parent));
    if (!native) return std::make_shared<OpaqueLedger>(std::move(ledger));
    return ledger;
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file, ReadExtent extent,
      PartKind kind) override { ++calls; return inner->tryPin(unwrap(ledger), file, extent, kind); }
  void submit(cache::Ledger& ledger, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, cache::CacheDone done,
      const ReadContextPtr& context) noexcept override {
    inner->submit(unwrap(ledger), required, advisory, std::move(done), context);
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { inner->adopt(unwrap(parent), unwrap(round)); }
  void release(cache::Ledger& ledger) noexcept override { inner->release(unwrap(ledger)); }
};

std::shared_ptr<cache::RangeCache> productionCore(const std::shared_ptr<AllocationAccount>& allocations) {
  cache::CacheOptions options;
  options.headroom = false; // This factory exercises the recording protocol and exact entitlement.
  options.capacityBytes = 16ULL << 20;
  options.chunkBytes = CHUNK;
  options.reclaimReserveBytes = 0;
  options.evict = false;
  return std::make_shared<cache::RangeCache>(options, allocations);
}

class CheckedImage final : public InputFile {
public:
  mutable uint64_t checks = 0;
  bool deny = false;
  explicit CheckedImage(const InputFile& file) { copyImage(file); }
protected:
  void checkRead(ReadExtent, PartKind) const override {
    ++checks;
    if (deny) throw std::logic_error("denied image read");
  }
};

class ImageDirectory final : public DelegatingDirectory {
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<AllocationAccount> allocations;
public:
  ImageDirectory(std::shared_ptr<Directory> dir, std::shared_ptr<cache::CacheCore> core,
                 std::shared_ptr<AllocationAccount> allocations)
      : DelegatingDirectory(std::move(dir)), core(std::move(core)), allocations(std::move(allocations)) {}
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    return source ? std::make_shared<InputFile>(core, std::move(source), allocations) : nullptr;
  }
};

TEST(ReadFacadeTest, TransparentCoreAdmissionKeepsHeadroomAndTheOutermostOwner) {
  cache::CacheOptions options;
  options.capacityBytes = 16ULL << 20;
  options.chunkBytes = CHUNK;
  options.reclaimReserveBytes = 0;
  auto engine = std::make_shared<cache::RangeCache>(options);
  auto observed = std::make_shared<CountedCore>(engine, true);
  auto file = std::make_unique<InputFile>(observed, testSource(), nullptr);
  auto part = ReadPart::wholeFile(*file, PartKind::DOCS);
  { ReadScope warm(ReadRole::OPERATION, {}); warm.pin(part.whole()); }
  observed->calls = 0;
  auto pins = std::make_shared<Pins>();
  std::weak_ptr<CountedCore> lifetime = observed;
  {
    ReadScope request(ReadRole::REQUEST, pins);
    auto view = request.pin(part.whole());
    EXPECT_STREQ("headroom", request.protection());
    EXPECT_EQ(0u, observed->calls);
    EXPECT_EQ(0u, pins->charges.load());
    file.reset(); observed.reset(); engine.reset();
    EXPECT_FALSE(lifetime.expired());
    EXPECT_EQ('a', view[0]);
  }
  EXPECT_TRUE(lifetime.expired());
}

TEST(ReadFacadeTest, ProductionInlineAndVirtualFacadesReturnTheSameViewsAndCharges) {
  auto allocations = std::make_shared<Allocations>();
  auto core = productionCore(allocations);
  auto input = std::make_shared<CountingReadSource>(testSource());
  auto fast = std::make_shared<CountedCore>(core, true);
  auto seam = std::make_shared<CountedCore>(core, false);
  InputFile original(fast, input, allocations), b(seam, input, allocations);
  CheckedImage a(original);
  auto partA = ReadPart::wholeFile(a, PartKind::DOCS), partB = ReadPart::wholeFile(b, PartKind::DOCS);
  ReadScope warm(ReadRole::OPERATION, {});
  auto whole = warm.pin(partA.whole());
  auto ops = input->snapshot().ops;
  for (auto role : {ReadRole::REQUEST, ReadRole::OPERATION, ReadRole::PERSISTENT}) {
    auto pinsA = std::make_shared<Pins>(), pinsB = std::make_shared<Pins>();
    {
      ReadScope aScope(role, pinsA), bScope(role, pinsB);
      // First asks supply bookkeeping through the seam. New resident pins and repeats then stay inline.
      EXPECT_EQ(aScope.pin(partA.subrange(0, 1)).data(), bScope.pin(partB.subrange(0, 1)).data());
      fast->calls = seam->calls = 0;
      for (auto [offset, length] : {std::pair<uint64_t, uint64_t>{CHUNK + 3, 5}, {CHUNK + 4, 2},
           {CHUNK - 4, 2}, {0, a.size()}, {a.size() - 1, 1}, {a.size(), 0}}) {
        auto av = aScope.tryPin(partA.subrange(offset, length));
        auto bv = bScope.tryPin(partB.subrange(offset, length));
        ASSERT_TRUE(av); ASSERT_TRUE(bv);
        EXPECT_EQ(av->data(), bv->data());
        EXPECT_EQ(av->size(), bv->size());
        if (length) { EXPECT_EQ(whole.data() + offset, av->data()); }
        EXPECT_EQ(av->data(), aScope.pin(partA.subrange(offset, length)).data());
        EXPECT_EQ(bv->data(), bScope.pin(partB.subrange(offset, length)).data());
        EXPECT_EQ(pinsA->bytes.load(), pinsB->bytes.load());
        EXPECT_EQ(pinsA->charges.load(), pinsB->charges.load());
      }
      EXPECT_EQ(0u, fast->calls);
      EXPECT_GT(seam->calls, 0u);
    }
    EXPECT_EQ(0u, pinsA->bytes.load()); EXPECT_EQ(0u, pinsB->bytes.load());
    EXPECT_EQ(pinsA->released.load(), pinsB->released.load());
  }
  EXPECT_EQ(ops, input->snapshot().ops);
  EXPECT_GT(a.checks, 0u);
  a.deny = true;
  EXPECT_THROW(warm.tryPin(partA.whole()), std::logic_error);
  EXPECT_THROW(warm.pin(partA.whole()), std::logic_error);
}

TEST(ReadFacadeTest, ProductionInlinePinLimitFailurePreservesCoverage) {
  CollectionHelper helper;
  auto allocations = std::make_shared<Allocations>();
  auto core = productionCore(allocations);
  auto input = std::make_shared<CountingReadSource>(testSource());
  auto observed = std::make_shared<CountedCore>(core, true);
  InputFile file(observed, input, allocations);
  auto part = ReadPart::wholeFile(file, PartKind::NORMS);
  ReadScope warm(ReadRole::OPERATION, {});
  auto whole = warm.pin(part.whole());
  auto request = localReq(helper.getSearchEngine());
  request->setReadPinLimit(CHUNK);
  auto& scope = request->readScope;
  EXPECT_EQ(whole.data(), scope.pin(part.subrange(0, 1)).data());
  auto ops = input->snapshot().ops;
  observed->calls = 0;
  auto second = part.subrange(CHUNK, 1);
  EXPECT_THROW(scope.tryPin(second), ResourceExhaustedError);
  EXPECT_THROW(scope.pin(second), ResourceExhaustedError);
  EXPECT_EQ(CHUNK, request->readPinnedBytes());
  EXPECT_EQ(whole.data(), scope.pin(part.subrange(0, 1)).data());
  auto kept = scope.tryPin(part.subrange(3, 1));
  ASSERT_TRUE(kept);
  EXPECT_EQ(whole.data() + 3, kept->data());
  EXPECT_EQ(CHUNK, request->readPinnedBytes());
  EXPECT_EQ(ops, input->snapshot().ops);
  EXPECT_EQ(0u, observed->calls);
}

TEST(ReadFacadeTest, ProductionFacadePropagatesLedgerAndPinAdmissionFailuresAndRetries) {
  auto allocations = std::make_shared<Allocations>();
  auto core = productionCore(allocations);
  auto input = std::make_shared<CountingReadSource>(testSource(256 * CHUNK));
  InputFile file(core, input, allocations);
  auto part = ReadPart::wholeFile(file, PartKind::DOCS);
  auto pins = std::make_shared<Pins>();
  {
    ReadScope scope(ReadRole::REQUEST, pins);
    allocations->admit = false;
    EXPECT_THROW(scope.tryPin(part.subrange(0, 1)), CacheMemoryLimitError);
    EXPECT_THROW(scope.pin(part.subrange(0, 1)), CacheMemoryLimitError);
    EXPECT_EQ(0u, input->snapshot().ops);
    EXPECT_EQ(0u, pins->bytes.load());
    allocations->admit = true;
    ReadScope warm(ReadRole::OPERATION, {});
    auto whole = warm.pin(part.whole());
    EXPECT_EQ(whole.data(), scope.pin(part.subrange(0, 1)).data());
    auto ops = input->snapshot().ops;
    allocations->admit = false;
    uint64_t refused = 0;
    // Force bookkeeping growth without depending on the current node or index capacities.
    for (uint64_t offset = CHUNK; offset < file.size(); offset += CHUNK) {
      auto before = pins->bytes.load();
      try { ASSERT_TRUE(scope.tryPin(part.subrange(offset, 1))); }
      catch (const CacheMemoryLimitError&) {
        refused = offset;
        EXPECT_EQ(before, pins->bytes.load());
        break;
      }
    }
    ASSERT_NE(0u, refused);
    auto range = part.subrange(refused, 1);
    EXPECT_THROW(scope.pin(range), CacheMemoryLimitError);
    EXPECT_EQ(whole.data(), scope.pin(part.subrange(0, 1)).data());
    allocations->admit = true;
    EXPECT_EQ(whole.data() + refused, scope.pin(range).data());
    auto kept = scope.tryPin(range);
    ASSERT_TRUE(kept);
    EXPECT_EQ(whole.data() + refused, kept->data());
    EXPECT_EQ(ops, input->snapshot().ops);
  }
  EXPECT_EQ(0u, pins->bytes.load());
}

TEST(ReadFacadeTest, CachedSegmentSlicesReachTheInlinePinPath) {
  auto ram = std::make_shared<RAMDir>();
  PostingsWriter writer(*ram, 1, 1, 1);
  auto out = writer.getOutputStream();
  out->writeBytes(std::string(3 * CHUNK, 'x'));
  auto part = writer.finishStream(std::move(out));
  writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish());
  auto allocations = std::make_shared<Allocations>();
  auto engine = productionCore(allocations);
  auto observed = std::make_shared<CountedCore>(engine, true);
  ImageDirectory dir(ram, observed, allocations);
  auto core = SegmentCore::create(dir, 1, 1);
  ReadScope warm(ReadRole::OPERATION, {});
  auto whole = warm.pin(core->part(part, PartKind::COLUMN).whole());
  auto pins = std::make_shared<Pins>();
  {
    ReadScope request(ReadRole::REQUEST, pins);
    ReadScopeBinding binding(&request);
    EXPECT_EQ(whole.data(), core->slice(part.subSlice(0, 1), PartKind::COLUMN).data());
    observed->calls = 0;
    auto piece = part.subSlice(CHUNK + 3, 5);
    EXPECT_EQ(whole.data() + CHUNK + 3, core->slice(piece, PartKind::COLUMN).data());
    EXPECT_EQ(whole.data() + CHUNK + 3, core->slice(piece, PartKind::COLUMN).data());
    EXPECT_EQ(0u, observed->calls);
    EXPECT_EQ(2 * CHUNK, pins->bytes.load());
  }
  EXPECT_EQ(0u, pins->bytes.load());
}

void awaitPending(GatedReadSource& gate, size_t count) {
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (gate.pending().size() < count) {
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("source gate timeout");
    std::this_thread::sleep_for(1ms);
  }
}
struct Drain {
  std::shared_ptr<GatedReadSource> gate;
  ~Drain() {
    gate->setEnqueueLimit(0);
    for (auto ticket : gate->pending()) gate->complete(ticket, readSourceError(gate->identity(), ECANCELED));
  }
};

TEST(ReadFacadeTest, DirectPinsAllocateRegisterAndChargeNothing) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counting unavailable";
  RAMDir ram;
  auto output = ram.createFile("f");
  OutputStream out(output.get());
  out.writeBytes("0123456789abcdefghijklmnopqrstuvwxyz");
  out.close(); ram.finishFile(*output);
  std::string path = (std::filesystem::temp_directory_path() / "luxir-facade-XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirectory fs(path);
  fs.copyFile(ram, "f");
  auto pins = std::make_shared<Pins>();
  for (auto file : {ram.openFile("f"), fs.openFile("f")}) {
    auto range = ReadPart::wholeFile(*file, PartKind::CONTROL).subrange(3, 5);
    const char* pointer = nullptr;
    long allocated;
    {
      memtrack::AllocScope allocations;
      ReadScope scope(ReadRole::REQUEST, pins);
      for (int i = 0; i < 100; ++i) {
        pointer = scope.pin(range).data();
        if (scope.tryPin(range)->data() != pointer) std::terminate();
      }
      allocated = allocations.bytes();
    }
    EXPECT_EQ(0, allocated); // No scope implementation or registered ledger is constructed.
    EXPECT_EQ(0u, pins->charges.load());
    EXPECT_EQ(0u, pins->released.load());
    EXPECT_EQ("34567", std::string_view(pointer, 5));
  }
}

TEST(ReadFacadeTest, TinyRAMImagesKeepFileAlignment) {
  RAMDir ram;
  for (size_t size = 0; size < 32; ++size) {
    std::string bytes(size, 'x');
    for (int mode = 0; mode < 3; ++mode) {
      if (mode == 2) ASSERT_TRUE(ram.publishFile("f", std::as_bytes(std::span(bytes)), Directory::PublishMode::CREATE_ONLY));
      else {
        auto file = mode ? ram.createFile("f", {.expectedSize = size}) : ram.createFile("f");
        OutputStream out(file.get()); out.writeBytes(bytes); out.close(); ram.finishFile(*file);
      }
      auto file = ram.openFile("f");
      OperationReadScope reads;
      auto hold = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
      EXPECT_EQ(0u, (uintptr_t)hold.data() % kReadViewAlign);
      EXPECT_EQ(size, hold.size());
      ASSERT_TRUE(ram.deleteFile("f"));
    }
  }
}

TEST(ReadFacadeTest, CachedRolesStableCoverageAndScopedRelease) {
  for (auto role : {ReadRole::REQUEST, ReadRole::OPERATION, ReadRole::PERSISTENT}) {
    Cached h;
    {
      ReadScope scope(role, h.pins);
      EXPECT_FALSE(scope.tryPin(h.range(3, 5)));
      EXPECT_EQ(0u, h.counted->snapshot().ops);
      auto piece = scope.pin(h.range(3, 5));
      EXPECT_EQ(piece.data(), scope.pin(h.range(3, 5)).data());
      EXPECT_EQ(piece.data() + 1, scope.pin(h.range(4, 3)).data());
      auto whole = scope.pin(h.range(0, h.file->size()));
      EXPECT_EQ(whole.data() + 3, piece.data());
      EXPECT_EQ(3u, (uintptr_t)piece.data() % kReadViewAlign);
      EXPECT_EQ("defgh", std::string_view(piece));
      EXPECT_GE(h.pins->bytes.load(), h.file->size());
    }
    EXPECT_EQ(0u, h.pins->bytes.load());
    EXPECT_GT(h.pins->released.load(), 0u);
  }
}

TEST(ReadFacadeTest, ScopeOwnerCanTransferAndReleaseOnAnotherThread) {
  Cached h;
  auto scope = std::make_unique<ReadScope>(ReadRole::OPERATION, h.pins);
  auto kept = scope->pin(h.range(3, 5));
  EXPECT_EQ(kept.data(), scope->pin(h.range(3, 5)).data());
  auto charged = h.pins->bytes.load();
  EXPECT_GT(charged, 0u);
  {
    std::jthread thread([owner = std::move(scope), kept, &h, charged]() mutable {
      EXPECT_EQ("defgh", std::string_view(kept));
      owner.reset();
      EXPECT_EQ(0u, h.pins->bytes.load());
      EXPECT_EQ(charged, h.pins->released.load());
    });
  }
  EXPECT_EQ(0u, h.pins->bytes.load());
  EXPECT_EQ(charged, h.pins->released.load());
}

TEST(ReadFacadeTest, RequestPinsDoNotUseTheHeapBreaker) {
  CollectionHelper helper;
  auto guard = SearchOverridesGuard(forcedRequestMemoryMaxBytes);
  forcedRequestMemoryMaxBytes = 1;
  auto ram = std::make_shared<RAMDir>();
  ram->publishFile("f", std::as_bytes(std::span("whole-part", 10)), Directory::PublishMode::CREATE_ONLY);
  StrictDirectory dir(ram, std::make_shared<StrictStorageCounters>());
  auto file = dir.openFile("f");
  auto req = localReq(helper.getSearchEngine());
  req->profile();
  auto range = ReadPart::wholeFile(*file, PartKind::COLUMN).whole();
  auto view = req->readScope.pin(range);
  EXPECT_EQ("whole-part", std::string_view(view));
  auto pinned = req->readPinnedBytes();
  EXPECT_GE(pinned, file->size());
  EXPECT_EQ(view.data(), req->readScope.pin(range).data());
  EXPECT_EQ(pinned, req->readPinnedBytes());
  EXPECT_EQ(pinned, req->readPinnedPeak());
  EXPECT_EQ(1, req->memoryTracker.ceiling());
  EXPECT_EQ(0, req->memoryTracker.bytes());
  EXPECT_EQ(0, req->memoryTracker.peak());
  SearchResponse response(*req, req->arena, true);
  req->fillExecutionProfile(response);
  ASSERT_TRUE(response.proto.profile);
  EXPECT_EQ(0, response.proto.profile->heap_bytes);
  EXPECT_EQ(0, response.proto.profile->heap_peak_bytes);
  EXPECT_EQ(pinned, response.proto.profile->pinned_bytes);
  EXPECT_EQ(pinned, response.proto.profile->pinned_peak_bytes);
}

TEST(ReadFacadeTest, RootIntegerSumPinsOnlyTheColumnIndex) {
  LuxirNode node;
  CollectionHelper helper(node);
  std::vector<Doc> docs;
  for (int i = 0; i < 1030; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "n_i", i % 2 ? INT64_MIN : INT64_MAX));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto counts = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counts, StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(dir);
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments()[0].postingsReader();
  auto* field = postings.fieldInfo("n_i");
  ASSERT_TRUE(field && field->numberColumn());
  auto& col = *field->numberColumn();
  auto blocks = col.blocks();
  ASSERT_GT(blocks.bytes, 0u);
  auto name = Postings::getIndexFileName(postings.core().segmentName(), blocks.location.filenum());
  SearchOverridesGuard guard(disableColumnSummaryAggregatesForTests);
  for (bool walk : {false, true}) {
    disableColumnSummaryAggregatesForTests = walk;
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").expr("s", "sum(n_i)");
    req->execute(reader, false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(-515, req->scalar<int64_t>("s"));
    auto stats = counts->fileStats(name);
    EXPECT_TRUE(stats.parts.contains({col.index().location.offset(), col.index().bytes}));
    EXPECT_EQ(walk, std::ranges::any_of(stats.parts, [&](auto part) {
      auto [offset, bytes] = part;
      return bytes && offset < blocks.location.offset() + blocks.bytes && offset + bytes > blocks.location.offset();
    }));
  }
}

TEST(ReadFacadeTest, RequestPinCeilingNamesThePinLimit) {
  CollectionHelper helper;
  auto ram = std::make_shared<RAMDir>();
  ram->publishFile("f", std::as_bytes(std::span("whole-part", 10)), Directory::PublishMode::CREATE_ONLY);
  StrictDirectory dir(ram, std::make_shared<StrictStorageCounters>());
  auto file = dir.openFile("f");
  auto req = localReq(helper.getSearchEngine());
  req->setReadPinLimit(1);
  try {
    req->readScope.pin(ReadPart::wholeFile(*file, PartKind::COLUMN).whole());
    FAIL() << "whole-part pin exceeded the request's pin ceiling";
  } catch (const ResourceExhaustedError& error) {
    EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, error.kind);
    EXPECT_EQ("request_pin_limit_exceeded", error.code);
    EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find("pin limit"));
    EXPECT_EQ(std::string_view::npos, std::string_view(error.what()).find("heap"));
  }
  EXPECT_EQ(0, req->readPinnedBytes());
  EXPECT_EQ(0, req->readPinnedPeak());
  EXPECT_EQ(0, req->memoryTracker.bytes());
}

TEST(ReadFacadeTest, ScopesHandTheirContextToTheSourcesOfTheirFills) {
  Cached h;
  auto context = std::make_shared<ReadContext>();
  auto ops = [&](size_t expected) {
    for (int i = 0; i < 5000 && h.counted->snapshot().submissions.size() < expected; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return h.counted->snapshot().submissions;
  };
  {
    ReadScope scope(ReadRole::REQUEST, h.pins, context);
    EXPECT_EQ(context, scope.context());
    scope.pin(h.range(0, 1));
    {
      ReadRound round(scope);
      round.require(h.range(CHUNK, 1));
      round.submit(); round.wait(); round.adopt();
    }
    {
      ReadRound round(scope);  // Advice alone takes the scope owner's path, not a round's.
      round.advise(h.range(2 * CHUNK, 1));
      round.submit();
    }
    ASSERT_EQ(3u, ops(3).size());
  }
  OperationReadScope operation(context);
  operation.scope.pin(h.range(3 * CHUNK, 1));
  auto seen = ops(4);
  ASSERT_EQ(4u, seen.size());
  for (const auto& op : seen) EXPECT_EQ(context.get(), op.context) << "op at " << op.offset;
  ReadScope plain(ReadRole::OPERATION, h.pins);
  EXPECT_EQ(nullptr, plain.context());
}

TEST(ReadFacadeTest, EmptyCachedExtentsDoNotConstructALedger) {
  Cached h;
  auto empty = h.range(h.file->size(), 0);
  auto before = h.allocations->bytes.load();
  ReadScope scope(ReadRole::OPERATION, h.pins);
  EXPECT_TRUE(scope.pin(empty).empty());
  EXPECT_TRUE(scope.tryPin(empty)->empty());
  {
    ReadRound round(scope);
    auto slot = round.require(empty);
    round.advise(empty);
    round.submit(); round.wait(); round.adopt();
    EXPECT_TRUE(round.ok(slot));
    EXPECT_TRUE(round.view(slot).empty());
  }
  EXPECT_EQ(before, h.allocations->bytes.load());
  EXPECT_EQ(0u, h.counted->snapshot().ops);
  EXPECT_EQ(0u, h.pins->charges.load());
}

TEST(ReadFacadeTest, RoundsIssueAcrossEnginesAndKeepIndependentResults) {
  auto gateA = std::make_shared<GatedReadSource>(testSource());
  auto gateB = std::make_shared<GatedReadSource>(testSource());
  Cached a(gateA), b(gateB);
  ReadScope scope(ReadRole::REQUEST, a.pins);
  ReadView kept;
  {
    ReadRound round(scope);
    auto first = round.require(a.range(4, 3));
    auto failed = round.require(b.range(9, 7));
    EXPECT_THROW(round.ok(first), std::logic_error);
    round.submit();
    Drain drainA{gateA}, drainB{gateB};
    awaitPending(*gateA, 1); awaitPending(*gateB, 1);
    gateB->complete(gateB->pending().front(), readSourceError(gateB->identity(), EIO));
    gateA->complete(gateA->pending().front());
    round.wait(); round.wait();
    EXPECT_TRUE(round.ok(first)); EXPECT_FALSE(round.ok(failed));
    EXPECT_NE(nullptr, round.error(failed));
    EXPECT_THROW(round.view(failed), std::logic_error);
    EXPECT_THROW(round.require(a.range(0, 1)), std::logic_error);
    kept = round.view(first);
    round.adopt();
  }
  EXPECT_EQ("efg", std::string_view(kept));
  EXPECT_EQ(kept.data(), scope.tryPin(a.range(4, 3))->data());
  auto charged = a.pins->charges.load();
  auto metadata = a.allocations->bytes.load();
  for (int i = 0; i < 50; ++i) {
    ReadRound round(scope);
    round.require(a.range(4, 3)); round.submit(); round.wait(); round.adopt();
  }
  EXPECT_EQ(charged, a.pins->charges.load());
  EXPECT_EQ(metadata, a.allocations->bytes.load());
}

TEST(ReadFacadeTest, AdviceOutlivesRoundAndDemandJoinsItsFetch) {
  auto gate = std::make_shared<GatedReadSource>(testSource());
  Cached h(gate);
  ReadScope scope(ReadRole::OPERATION, h.pins);
  {
    ReadRound round(scope);
    round.advise(h.range(4, 3)); round.submit(); round.wait();
  }
  Drain drain{gate};
  awaitPending(*gate, 1);
  EXPECT_EQ(0u, h.pins->charges.load());
  ReadRound demand(scope);
  auto slot = demand.require(h.range(4, 3)); demand.submit();
  EXPECT_EQ(1u, h.counted->snapshot().ops);
  gate->complete(gate->pending().front());
  demand.wait();
  EXPECT_EQ("efg", std::string_view(demand.view(slot)));
}

TEST(ReadFacadeTest, AdvisoryLedgerAdmissionDropsWhileRequiredAdmissionFails) {
  Cached h;
  ReadScope scope(ReadRole::REQUEST, h.pins);
  h.allocations->admit = false;
  ReadRound advice(scope);
  EXPECT_NO_THROW(advice.advise(h.range(4, 3)));
  advice.submit(); advice.wait();
  EXPECT_EQ(0u, h.counted->snapshot().ops);
  EXPECT_EQ(0u, h.pins->charges.load());
  EXPECT_THROW(scope.pin(h.range(4, 3)), std::runtime_error);
  h.allocations->admit = true;
  EXPECT_EQ("efg", std::string_view(scope.pin(h.range(4, 3))));
}

TEST(ReadFacadeTest, DestroyedRoundDrainsAndReleasesUnadoptedPins) {
  for (bool unwind : {false, true}) {
    auto gate = std::make_shared<GatedReadSource>(testSource());
    Cached h(gate);
    ReadScope scope(ReadRole::PERSISTENT, h.pins);
    auto finished = std::async(std::launch::async, [&] {
      ReadRound round(scope);
      round.require(h.range(0, 1)); round.submit();
      if (unwind) throw std::runtime_error("consumer failed after submission");
    });
    Drain drain{gate};
    awaitPending(*gate, 1);
    EXPECT_EQ(std::future_status::timeout, finished.wait_for(1ms));
    gate->complete(gate->pending().front());
    if (unwind) { EXPECT_THROW(finished.get(), std::runtime_error); }
    else finished.get();
    EXPECT_EQ(0u, h.pins->bytes.load());
  }
}

TEST(ReadFacadeTest, StrictChecksApplyToTypedWarmReadsAndVerifiedImages) {
  auto ram = std::make_shared<RAMDir>();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory strict(ram, counters, StrictWholeFiles::DENY);
  std::string name = "s01.1_00";
  auto file = strict.createFile(name);
  OutputStream out(file.get()); out.writeBytes("0123456789abcdefghijklmnopqrstuvwxyz"); out.close(); strict.finishFile(*file);
  auto image = strict.openFile(name);
  auto pins = std::make_shared<Pins>();
  ReadScope scope(ReadRole::REQUEST, pins);
  auto piece = ReadPart(*image, 3, 5, PartKind::DOCS).whole();
  EXPECT_EQ("34567", std::string_view(scope.pin(piece)));
  EXPECT_THROW(scope.pin(ReadPart::wholeFile(*image, PartKind::DOCS).whole()), FileIOException);
  EXPECT_THROW(scope.tryPin(ReadPart(*image, 3, 5, PartKind::CATALOG).whole()), std::logic_error);
  auto descriptor = file->descriptor();
  FileVerification verification;
  verification.open(strict, std::span(&descriptor, 1), true, {}); verification.run();
  VerifiedDirectory verified(strict, verification);
  ASSERT_TRUE(strict.deleteFile(name));
  auto held = verified.openFile(name);
  auto same = scope.pin(ReadPart(*held, 3, 5, PartKind::DOCS).whole());
  EXPECT_EQ(scope.pin(piece).data(), same.data());
  EXPECT_FALSE(ReadAdvice::isDirect(*held));
}

TEST(ReadFacadeTest, WorkersShareOneScopeAndOnePinEntitlement) {
  Cached h;
  {
    ReadScope scope(ReadRole::REQUEST, h.pins);
    std::array<const char*, 8> views = {};
    std::array<std::exception_ptr, 8> errors = {};
    std::vector<std::jthread> threads;
    for (size_t i = 0; i < views.size(); ++i) {
      threads.emplace_back([&, i] {
        try {
          auto range = h.range(3, 5);
          views[i] = scope.pin(range).data();
          for (int j = 0; j < 100; ++j) {
            if (scope.tryPin(range)->data() != views[i]) throw std::logic_error("pin changed address");
          }
        } catch (...) { errors[i] = std::current_exception(); }
      });
    }
    threads.clear();
    for (size_t i = 0; i < views.size(); ++i) {
      EXPECT_EQ(nullptr, errors[i]);
      EXPECT_EQ(views[0], views[i]);
    }
    EXPECT_EQ(1u, h.counted->snapshot().ops);
    EXPECT_EQ(1u, h.pins->charges.load());
    EXPECT_EQ(CHUNK, h.pins->bytes.load());
  }
  EXPECT_EQ(0u, h.pins->bytes.load());
}

TEST(ReadFacadeTest, GatedDirectDelegateAndVerifiedOpenBecomeReferenceImages) {
  auto ram = std::make_shared<RAMDir>();
  auto output = ram->createFile("f");
  OutputStream out(output.get()); out.writeBytes("bytes"); out.close(); ram->finishFile(*output);
  GatedDirectory gated(ram, 1, 5s);
  auto file = gated.openFile("f");
  ASSERT_FALSE(ReadAdvice::isDirect(*file));
  auto pins = std::make_shared<Pins>();
  ReadScope scope(ReadRole::OPERATION, pins);
  auto typed = scope.pin(ReadPart(*file, 1, 3, PartKind::CONTROL).whole());
  EXPECT_FALSE(gated.gate->timedOut());
  EXPECT_EQ(1u, gated.gate->deliveries());
  EXPECT_EQ(typed.data(), scope.pin(ReadPart(*file, 1, 3, PartKind::CONTROL).whole()).data());
  auto descriptor = output->descriptor();
  FileVerification verification;
  verification.open(gated, std::span(&descriptor, 1), true, {}); verification.run();
  VerifiedDirectory verified(gated, verification);
  ASSERT_TRUE(gated.deleteFile("f"));
  auto checked = verified.openFile("f");
  ASSERT_FALSE(ReadAdvice::isDirect(*checked));
  EXPECT_EQ(typed.data(), scope.pin(ReadPart(*checked, 1, 3, PartKind::CONTROL).whole()).data());
}

} // namespace

TEST(ReadFacadeTest, CachedRowAdviceSurvivesItsBatchWithoutPinning) {
  auto gate = std::make_shared<GatedReadSource>(testSource());
  Cached h(gate);
  Drain drain{gate};
  {
    RowReadAhead::Gate policy;
    RowReadAhead ahead(policy, h.file.get(), 0, 1, h.file->size());
    ahead.sparseAt(0, 2, [&](int64_t k) { ahead.queueRows(k * 2 * CHUNK, k * 2 * CHUNK + 1); });
  }
  // The batch has returned and its scope is gone while every source completion is held.
  // The page-rounded windows protect their 16-byte overread into the following chunks.
  for (int i = 0; i < 4; ++i) {
    awaitPending(*gate, 1);
    gate->complete(gate->pending().front());
  }
  for (const auto& chunk : referenceResidentChunks(*h.core)) EXPECT_EQ(0u, chunk.pins);
  ReadScope reads(ReadRole::OPERATION, h.pins);
  auto before = h.counted->snapshot().ops;
  ASSERT_TRUE(reads.tryPin(h.range(0, 1)));
  ASSERT_TRUE(reads.tryPin(h.range(2 * CHUNK, 1)));
  EXPECT_EQ(before, h.counted->snapshot().ops);
}

TEST(ReadFacadeTest, AdjacentResidentPartsTakeOneChargeAndPreserveIdentity) {
  auto ram = std::make_shared<RAMDir>();
  PostingsWriter writer(*ram, 1, 1, 1);
  auto out = writer.getOutputStream();
  out->writeBytes(std::string(3 * CHUNK, 'x'));
  auto part = writer.finishStream(std::move(out));
  writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish());
  auto allocations = std::make_shared<Allocations>();
  auto engine = productionCore(allocations);
  auto observed = std::make_shared<CountedCore>(engine, true);
  ImageDirectory dir(ram, observed, allocations);
  auto core = SegmentCore::create(dir, 1, 1);
  ReadScope warm(ReadRole::OPERATION, {});
  auto whole = warm.pin(core->part(part, PartKind::COLUMN).whole());
  auto pins = std::make_shared<Pins>();
  {
    ReadScope request(ReadRole::REQUEST, pins);
    ReadScopeBinding binding(&request);
    std::array parts{
        SegmentCore::TypedSlice{part.subSlice(0, CHUNK), PartKind::TERM_OFFSETS},
        SegmentCore::TypedSlice{part.subSlice(CHUNK, CHUNK), PartKind::TERM_TRIE},
        SegmentCore::TypedSlice{part.subSlice(2 * CHUNK, 0), PartKind::TERM_TRIE}};
    auto views = core->adjacentSlices(parts);
    EXPECT_EQ(whole.data(), views[0].data());
    EXPECT_EQ(whole.data() + CHUNK, views[1].data());
    EXPECT_TRUE(views[2].empty());
    EXPECT_EQ(1u, pins->charges.load());
    auto kept = pins->bytes.load();
    observed->calls = 0;
    EXPECT_EQ(views[1].data(), core->adjacentSlices(parts)[1].data());
    EXPECT_EQ(0u, observed->calls);
    EXPECT_EQ(1u, pins->charges.load());
    EXPECT_EQ(kept, pins->bytes.load());
  }
  EXPECT_EQ(0u, pins->bytes.load());
}

TEST(ReadFacadeTest, RequestPeakSurvivesConcurrentRoundReleasesAcrossEngines) {
  CollectionHelper helper;
  constexpr int workers = 4;
  std::array<std::shared_ptr<InputFile>, workers> files;
  for (auto& file : files) {
    auto allocations = std::make_shared<Allocations>();
    file = std::make_shared<InputFile>(productionCore(allocations), testSource(2 * CHUNK), allocations);
    ReadScope warm(ReadRole::OPERATION, {});
    warm.pin(ReadPart::wholeFile(*file, PartKind::DOCS).whole());
  }
  auto req = localReq(helper.getSearchEngine());
  std::barrier barrier(workers);
  std::vector<std::jthread> threads;
  std::array<std::exception_ptr, workers> errors;
  for (int i = 0; i < workers; ++i) threads.emplace_back([&, i] {
    try {
      auto part = ReadPart::wholeFile(*files[i], PartKind::DOCS);
      req->readScope.pin(part.subrange(0, 1));
      for (int n = 0; n < 16; ++n) {
        {
          ReadRound round(req->readScope);
          round.require(part.subrange(CHUNK, 1));
          round.submit(); round.wait();
          if (!round.ok(0)) std::rethrow_exception(round.error(0));
          barrier.arrive_and_wait();
        }
        barrier.arrive_and_wait();
      }
    } catch (...) { errors[i] = std::current_exception(); barrier.arrive_and_drop(); }
  });
  threads.clear();
  for (auto error : errors) EXPECT_EQ(nullptr, error);
  EXPECT_EQ(workers * CHUNK, req->readPinnedBytes());
  EXPECT_EQ(2 * workers * CHUNK, req->readPinnedPeak());
  SearchResponse response(*req, req->arena, true);
  req->profile();
  req->fillExecutionProfile(response);
  ASSERT_TRUE(response.proto.profile);
  EXPECT_EQ(2 * workers * CHUNK, response.proto.profile->pinned_peak_bytes);
}

TEST(ReadFacadeTest, ConcurrentFirstPinsWaitForOneInitializerAndRetryAfterFailure) {
  for (bool fail : {false, true}) {
    auto allocations = std::make_shared<Allocations>();
    auto core = productionCore(allocations);
    auto observed = std::make_shared<CountedCore>(core, true);
    InputFile file(observed, testSource(), allocations);
    auto part = ReadPart::wholeFile(file, PartKind::DOCS);
    { ReadScope warm(ReadRole::OPERATION, {}); warm.pin(part.whole()); }
    auto pins = std::make_shared<Pins>();
    ReadScope scope(ReadRole::REQUEST, pins);
    std::latch entered(1), unblock(1), started(4);
    std::atomic<int> initializations = 0;
    observed->creating = [&] {
      if (++initializations == 1) {
        entered.count_down();
        unblock.wait();
        if (fail) throw std::runtime_error("first ledger initialization failed");
      }
    };
    auto pin = [&] { return scope.pin(part.subrange(0, 1)); };
    auto first = std::async(std::launch::async, pin);
    std::vector<std::future<ReadView>> waiters;
    bool unblocked = false;
    auto cleanup = scope_guard([&] { if (!unblocked) unblock.count_down(); });
    entered.wait();
    for (int i = 0; i < 4; ++i) waiters.push_back(std::async(std::launch::async, [&] {
      started.count_down();
      return pin();
    }));
    started.wait();
    for (auto& waiter : waiters) EXPECT_EQ(std::future_status::timeout, waiter.wait_for(1ms));
    unblock.count_down();
    unblocked = true;
    if (fail) { EXPECT_THROW(first.get(), std::runtime_error); }
    else EXPECT_EQ(1u, first.get().size());
    auto view = scope.pin(part.subrange(0, 1));
    for (auto& waiter : waiters) EXPECT_EQ(view.data(), waiter.get().data());
    EXPECT_EQ(fail ? 2 : 1, initializations.load());
    EXPECT_EQ(1u, pins->charges.load());
    EXPECT_EQ(CHUNK, pins->bytes.load());
  }
}

namespace {
// A cold file on the production cache over `source`, its ops counted.
struct ColdFile {
  std::shared_ptr<Allocations> allocations = std::make_shared<Allocations>();
  std::shared_ptr<cache::RangeCache> core = productionCore(allocations);
  std::shared_ptr<Pins> pins = std::make_shared<Pins>();
  std::shared_ptr<CountingReadSource> counted;
  std::shared_ptr<InputFile> file;
  explicit ColdFile(std::shared_ptr<ReadSource> source)
      : counted(std::make_shared<CountingReadSource>(std::move(source))),
        file(std::make_shared<InputFile>(core, counted, allocations)) {}
  ReadRange at(uint64_t offset) { return ReadPart(*file, 0, file->size(), PartKind::DOCS).subrange(offset, 1); }
};
char byteAt(uint64_t offset) { return (char)('a' + offset % 26); }
std::shared_ptr<ReadSource> slowSource(std::chrono::milliseconds latency) {
  return std::make_shared<DelayingReadSource>(testSource(), ReadDelay{.latency = latency});
}
std::shared_ptr<ReadContext> readContext(std::chrono::steady_clock::time_point deadline, std::stop_token stop = {}) {
  auto context = std::make_shared<ReadContext>();
  context->deadline = deadline;
  context->stop = std::move(stop);
  return context;
}
std::string errorCode(std::exception_ptr error) {
  try { std::rethrow_exception(error); }
  catch (const ApiError& e) { return e.code; }
  catch (...) {}
  return "unclassified";
}
} // namespace

TEST(ReadFacadeTest, ADeadlineEndsAColdRoundWaitingOnASlowSource) {
  ColdFile h(slowSource(500ms));
  auto started = std::chrono::steady_clock::now();
  {
    ReadScope scope(ReadRole::REQUEST, h.pins, readContext(started + 20ms));
    ReadRound round(scope);
    auto slot = round.require(h.at(CHUNK));
    round.submit(); round.wait();
    ASSERT_FALSE(round.ok(slot));
    EXPECT_EQ("deadline_exceeded", errorCode(round.error(slot)));
    EXPECT_LT(std::chrono::steady_clock::now() - started, 400ms);
  }
  EXPECT_EQ(0u, h.pins->bytes.load());
  ReadScope later(ReadRole::REQUEST, h.pins);  // The abandoned fill gave its chunk back.
  EXPECT_EQ(byteAt(CHUNK), later.pin(h.at(CHUNK)).data()[0]);
}

TEST(ReadFacadeTest, ACancelEndsAColdPinWaitingOnASlowSource) {
  ColdFile h(slowSource(10s));
  std::stop_source stop;
  ReadScope scope(ReadRole::REQUEST, h.pins, readContext(std::chrono::steady_clock::time_point::max(), stop.get_token()));
  std::jthread cancel([&] { std::this_thread::sleep_for(20ms); stop.request_stop(); });
  try { scope.pin(h.at(0)); FAIL() << "pin outlived its cancel"; }
  catch (const RequestError& e) { EXPECT_STREQ("request cancelled", e.what()); }
}

TEST(ReadFacadeTest, AReadJoiningAnAbandonedFillReadsTheRangeAgain) {
  ColdFile h(slowSource(200ms));
  auto context = readContext(std::chrono::steady_clock::now() + 20ms);
  ReadScope expiring(ReadRole::REQUEST, h.pins, context), patient(ReadRole::REQUEST, h.pins);
  ReadRound first(expiring), second(patient);
  auto a = first.require(h.at(CHUNK)), b = second.require(h.at(CHUNK));
  first.submit(); second.submit();
  first.wait(); second.wait();
  EXPECT_FALSE(first.ok(a));
  ASSERT_TRUE(second.ok(b));
  EXPECT_EQ(byteAt(CHUNK), second.view(b).data()[0]);
  auto ops = h.counted->snapshot().submissions;  // One shared fill, then the patient reader's own.
  ASSERT_EQ(2u, ops.size());
  EXPECT_EQ(context.get(), ops[0].context);
  EXPECT_EQ(nullptr, ops[1].context);
}

TEST(ReadFacadeTest, PreadSourcesNeverStartOpsPastTheirDeadlineOrCancel) {
  std::string path = (std::filesystem::temp_directory_path() / "luxir-deadline-XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirectory fs(path);
  auto output = fs.createFile("f");
  OutputStream out(output.get());
  std::string data(2 * CHUNK, 0);
  for (uint64_t i = 0; i < data.size(); ++i) data[i] = byteAt(i);
  out.writeBytes(data);
  out.close(); fs.finishFile(*output);
  ColdFile h(fs.openSource("f"));
  std::stop_source stop;
  stop.request_stop();
  for (auto context : {readContext(std::chrono::steady_clock::now()), readContext(std::chrono::steady_clock::time_point::max(), stop.get_token())}) {
    ReadScope scope(ReadRole::REQUEST, h.pins, context);
    ReadRound round(scope);
    auto slot = round.require(h.at(CHUNK));
    round.submit(); round.wait();
    ASSERT_FALSE(round.ok(slot));
    EXPECT_EQ(context->stop.stop_requested() ? "invalid_request" : "deadline_exceeded", errorCode(round.error(slot)));
  }
  ReadScope later(ReadRole::REQUEST, h.pins);
  EXPECT_EQ(byteAt(CHUNK), later.pin(h.at(CHUNK)).data()[0]);
}

TEST(ReadFacadeTest, ASearchHandsItsDeadlineAndCancellationToEveryReadScope) {
  CollectionHelper helper;
  auto req = localReq(helper.getSearchEngine());
  EXPECT_EQ(std::chrono::steady_clock::time_point::max(), req->deadline());
  std::stop_source stop;
  auto deadline = std::chrono::steady_clock::now() + 1h;
  req->bindCancellation(stop, deadline);
  auto& context = req->readScope.context();
  ASSERT_NE(nullptr, context);
  EXPECT_EQ(deadline, req->deadline());
  EXPECT_EQ(deadline, context->deadline);
  EXPECT_EQ(context, req->makeReadScope().context());
  EXPECT_FALSE(context->expired());
  stop.request_stop();
  EXPECT_TRUE(req->waitCancellation.stop_requested());
  EXPECT_TRUE(context->expired());
}
