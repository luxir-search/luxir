// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/ReadAdvice.h"
#include <future>
#include "luxir/reader/RowReadAhead.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/VerifiedDirectory.h"
#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/ReadSources.h"
#include "test/ReferenceCacheCore.h"
#include "test/StrictStorage.h"
#include "test/GatedStorage.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
constexpr uint64_t CHUNK = 4096;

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

std::shared_ptr<ReadSource> source(uint64_t bytes = 3 * CHUNK + 17) {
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
  explicit Cached(std::shared_ptr<ReadSource> input = source()) : counted(std::make_shared<CountingReadSource>(input)),
      file(std::make_shared<InputFile>(core, counted, allocations)) {}
  ReadRange range(uint64_t offset, uint64_t length) { return ReadPart(*file, 0, file->size(), PartKind::DOCS).subrange(offset, length); }
};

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
  auto gateA = std::make_shared<GatedReadSource>(source());
  auto gateB = std::make_shared<GatedReadSource>(source());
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
  auto gate = std::make_shared<GatedReadSource>(source());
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
  auto gate = std::make_shared<GatedReadSource>(source());
  Cached h(gate);
  ReadScope scope(ReadRole::PERSISTENT, h.pins);
  auto finished = std::async(std::launch::async, [&] {
    ReadRound round(scope);
    round.require(h.range(0, 1)); round.submit();
  });
  Drain drain{gate};
  awaitPending(*gate, 1);
  EXPECT_EQ(std::future_status::timeout, finished.wait_for(1ms));
  gate->complete(gate->pending().front());
  finished.get();
  EXPECT_EQ(0u, h.pins->bytes.load());
}

TEST(LegacyReadBridgeTest, BatchSettlesAllSlotsBeforeFailingAndKeepsStableViews) {
  auto gate = std::make_shared<GatedReadSource>(source());
  gate->setEnqueueLimit(1);
  Cached h(gate);
  ByteRange ranges[] = {{3, 5}, {2 * CHUNK, 3}};
  auto result = std::make_shared<std::promise<std::exception_ptr>>();
  auto future = result->get_future();
  h.file->acquireBatch(ranges, [result](std::vector<HeldRange>&& holds, std::exception_ptr error) noexcept {
    EXPECT_TRUE(holds.empty()); result->set_value(error);
  });
  Drain drain{gate};
  awaitPending(*gate, 1);
  EXPECT_EQ(std::future_status::timeout, future.wait_for(1ms));
  gate->complete(gate->pending().front());
  awaitPending(*gate, 1);
  EXPECT_EQ(std::future_status::timeout, future.wait_for(1ms));
  gate->complete(gate->pending().front(), readSourceError(gate->identity(), EIO));
  EXPECT_NE(nullptr, future.get());
  auto first = h.file->acquire({3, 5});
  auto overlap = h.file->acquire({4, 3});
  EXPECT_EQ(first.getData() + 1, overlap.getData());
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
  auto gate = std::make_shared<GatedReadSource>(source());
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
