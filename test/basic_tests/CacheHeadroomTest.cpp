// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/cache/CachedInputFile.h"
#include "luxir/store/cache/Headroom.h"
#include "luxir/store/cache/PinPath.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "test/CollectionHelper.h"
#include "test/CacheTestUtils.h"
#include "test/LocalReq.h"
#include "test/ReadSources.h"
#include <future>

using namespace luxir;
using namespace luxir::test;
namespace {
const uint64_t CHUNK = minCacheChunk();

class Pins final : public PinAccount {
public:
  uint64_t bytes = 0;
  uint64_t charges = 0;
  uint64_t releases = 0;
  bool allowsResidentRead() const noexcept override { return true; }
  void charge(uint64_t n) override { bytes += n; ++charges; }
  void release(uint64_t n) noexcept override { EXPECT_GE(bytes, n); bytes -= n; ++releases; }
};

cache::CacheOptions options(bool headroom = true, uint64_t bytes = 8ULL << 20) {
  cache::CacheOptions result;
  result.headroom = headroom;
  result.chunkBytes = CHUNK;
  result.capacityBytes = bytes;
  result.reclaimReserveBytes = 0;
  return result;
}

std::shared_ptr<ReadSource> source(uint64_t bytes = 4 * CHUNK, std::string version = "one") {
  auto data = std::shared_ptr<char[]>(new char[(size_t)bytes]);
  for (uint64_t i = 0; i < bytes; ++i) data[i] = (char)(i % 113);
  return std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"test", "headroom", "one", version});
}

ReadRange range(InputFile& file, uint64_t offset = 0, uint64_t bytes = 1) {
  return ReadPart::wholeFile(file, PartKind::DOCS).subrange(offset, bytes);
}
void warm(InputFile& file) {
  ReadScope owner(ReadRole::OPERATION, {});
  owner.pin(ReadPart::wholeFile(file, PartKind::DOCS).whole());
}

class CacheHeadroomModes : public ::testing::TestWithParam<bool> {};
TEST_P(CacheHeadroomModes, WarmViewsHaveTheSameIdentityWithNoHeadroomLedgerOrCharge) {
  auto core = std::make_shared<cache::RangeCache>(options(GetParam()));
  auto count = std::make_shared<CountingReadSource>(source());
  CachedInputFile file(core, count, {});
  warm(file);
  auto before = core->stats();
  auto pins = std::make_shared<Pins>();
  {
    ReadScope reads(ReadRole::REQUEST, pins);
    EXPECT_TRUE(reads.tryPin(range(file, 0, 0)));
    EXPECT_STREQ("none", reads.protection());
    const char* first = nullptr;
    for (int i = 0; i < 8; ++i) {
      auto view = reads.tryPin(range(file, CHUNK - 1, 1));
      ASSERT_TRUE(view);
      if (!first) first = view->data();
      EXPECT_EQ(first, view->data());
      for (uint64_t j = 0; j <= 16; ++j) EXPECT_EQ((char)((CHUNK - 1 + j) % 113), view->data()[j]);
      auto whole = reads.pin(ReadPart::wholeFile(file, PartKind::DOCS).whole());
      EXPECT_EQ(first, whole.data() + CHUNK - 1);
      EXPECT_EQ(whole.data() + file.size() - 16, reads.pin(range(file, file.size() - 16, 16)).data());
    }
    EXPECT_STREQ(GetParam() ? "headroom" : "recorded", reads.protection());
#ifndef NDEBUG
    EXPECT_EQ(GetParam() ? 0u : 1u, core->stats().ledgerCreations - before.ledgerCreations);
#endif
    EXPECT_EQ(GetParam() ? 0u : 4 * CHUNK, pins->bytes);
    if (GetParam()) { EXPECT_EQ(0u, pins->charges); EXPECT_EQ(before.ledgerNodes, core->stats().ledgerNodes); }
  }
  EXPECT_EQ(0u, pins->bytes);
  EXPECT_EQ(0u, core->stats().headroomRequests);
  EXPECT_EQ(before.fetches, core->stats().fetches);
}
INSTANTIATE_TEST_SUITE_P(Protection, CacheHeadroomModes, ::testing::Bool());

TEST(CacheHeadroomTest, AStageBorrowsItsRequestsEnrollment) {
  auto core = std::make_shared<cache::RangeCache>(options());
  CachedInputFile file(core, source(), {});
  warm(file);
  auto pins = std::make_shared<Pins>();
  ReadScope request(ReadRole::REQUEST, pins);
  {
    ReadScope early(ReadScope::Stage{}, request); // Nothing to borrow yet.
    ASSERT_TRUE(early.tryPin(range(file)));
    EXPECT_EQ(1u, core->stats().headroomRequests);
  }
  ASSERT_TRUE(request.tryPin(range(file)));
  ReadScope stage(ReadScope::Stage{}, request);
  auto view = stage.tryPin(range(file, CHUNK, 4));
  ASSERT_TRUE(view);
  EXPECT_EQ(request.pin(range(file, CHUNK, 4)).data(), view->data());
  EXPECT_STREQ("headroom", stage.protection());
  EXPECT_EQ(1u, core->stats().headroomRequests);
  EXPECT_EQ(0u, pins->charges);
}

TEST(CacheHeadroomTest, ColdMaterializationAfterSwitchKeepsTheOriginalTicket) {
  auto core = std::make_shared<cache::RangeCache>(options());
  CachedInputFile file(core, source(), {});
  std::optional<CachedInputFile> other;
  { ReadScope warmup(ReadRole::OPERATION, {}); warmup.pin(range(file)); }
  auto pins = std::make_shared<Pins>();
  [[maybe_unused]] auto before = core->stats();
  {
    ReadScope reads(ReadRole::REQUEST, pins);
    ASSERT_TRUE(reads.tryPin(range(file)));
    ReadScopeAccess access(reads);
    ReadScopeAccess::ItemRead firstProbe(access, file, 1);
    ASSERT_TRUE(firstProbe);
    ReadPart first(file, 0, CHUNK, PartKind::DOCS);
    ASSERT_NE(nullptr, firstProbe.tryBindScratch(first, 0, 1));
    other.emplace(core, source(4 * CHUNK, "two"), nullptr);
    ReadScopeAccess::ItemRead secondProbe(access, *other, 1);
    ASSERT_TRUE(secondProbe);
    ReadPart second(*other, 2 * CHUNK, 19, PartKind::DOCS);
    EXPECT_EQ(nullptr, secondProbe.tryBindScratch(second, 0, 19));
    EXPECT_EQ(0u, core->reclaim(CHUNK, true));
    EXPECT_TRUE(core->stats().draining);
    auto view = reads.pin(second.whole());
    EXPECT_EQ((char)((2 * CHUNK) % 113), view[0]);
    EXPECT_EQ(0u, core->reclaim(2 * CHUNK, true));
    auto* firstData = firstProbe.tryBindScratch(first, 0, 1);
    ASSERT_TRUE(firstData);
    EXPECT_EQ((char)0, *firstData);
    EXPECT_EQ(view.data(), secondProbe.tryBindScratch(second, 0, 19));
    EXPECT_STREQ("headroom", reads.protection());
    EXPECT_EQ(0u, pins->charges);
#ifndef NDEBUG
    EXPECT_EQ(2u, core->stats().ledgerCreations - before.ledgerCreations);
#endif
    EXPECT_EQ(1u, core->stats().headroomRequests);
  }
  ASSERT_TRUE(waitForCache([&] { return !core->stats().draining; }));
  EXPECT_EQ(2 * CHUNK, core->reclaim(2 * CHUNK, true));
  EXPECT_EQ(0u, pins->releases);
}

TEST(CacheHeadroomTest, AClosedIdentityWaitsForItsOldGenerationNotForNewArrivals) {
  auto opts = options(); opts.evict = false;
  auto core = std::make_shared<cache::RangeCache>(opts);
  auto firstSource = source();
  auto first = std::make_unique<CachedInputFile>(core, firstSource, nullptr);
  CachedInputFile other(core, source(CHUNK, "other"), {});
  warm(*first); warm(other);
  auto old = std::make_unique<ReadScope>(ReadRole::REQUEST, nullptr);
  auto saved = old->pin(range(*first));
  first.reset();
  core->settle();
  EXPECT_EQ(2u, core->stats().files);
  EXPECT_GT(core->stats().closedGraceBytes, 0u);
  EXPECT_EQ((char)0, saved[0]);
  ReadScope newer(ReadRole::REQUEST, {});
  newer.pin(range(other));
  old.reset();
  ASSERT_TRUE(waitForCache([&] { core->settle(); return core->stats().files == 1; }));
  EXPECT_EQ(1u, core->stats().headroomRequests);
  EXPECT_TRUE(core->stats().headroom);
  EXPECT_EQ(0u, core->reclaim(CHUNK, true));
  EXPECT_TRUE(core->stats().headroom);
}

TEST(CacheHeadroomTest, ReopenAndRecloseCannotReuseTheEarlierGrace) {
  auto core = std::make_shared<cache::RangeCache>(options());
  auto bytes = source();
  auto file = std::make_unique<CachedInputFile>(core, bytes, nullptr);
  warm(*file);
  auto old = std::make_unique<ReadScope>(ReadRole::REQUEST, nullptr);
  auto view = old->pin(range(*file));
  file.reset(); core->settle();
  file = std::make_unique<CachedInputFile>(core, bytes, nullptr);
  auto newer = std::make_unique<ReadScope>(ReadRole::REQUEST, nullptr);
  EXPECT_EQ(view.data(), newer->pin(range(*file)).data());
  file.reset(); core->settle();
  old.reset(); core->settle();
  EXPECT_EQ(1u, core->stats().files);
  EXPECT_EQ((char)0, view[0]); // The newer request still owns this address.
  newer.reset();
  ASSERT_TRUE(waitForCache([&] { core->settle(); return core->stats().files == 0; }));
}

TEST(CacheHeadroomTest, DrainExhaustionFailsBothModesWithoutWaitingOrOvershooting) {
  auto core = std::make_shared<cache::RangeCache>(options(true, 2ULL << 20));
  CachedInputFile file(core, source(4ULL << 20), {});
  { ReadScope warmup(ReadRole::OPERATION, {}); warmup.pin(range(file)); }
  ReadScope old(ReadRole::REQUEST, {});
  auto retained = old.pin(range(file));
  auto fail = [&](ReadScope& reads) {
    try { reads.pin(ReadPart::wholeFile(file, PartKind::DOCS).whole()); FAIL() << "whole file cannot fit"; }
    catch (const CacheMemoryLimitError& e) {
      EXPECT_FALSE(e.details().scanned());
      EXPECT_TRUE(e.details().draining());
      EXPECT_NE(std::string::npos, std::string(e.what()).find("headroom drain"));
    }
  };
  fail(old);
  ReadScope recorded(ReadRole::REQUEST, {});
  fail(recorded);
  EXPECT_STREQ("recorded", recorded.protection());
  EXPECT_GE(core->stats().drainAdmissionFailures, 2u);
  EXPECT_LE(core->stats().chargedBytes, 2ULL << 20);
  EXPECT_EQ((char)0, retained[0]);
}

TEST(CacheHeadroomTest, HeadroomDemandJoiningARecordedFillDoesNotWaitForTheDrain) {
  auto opts = options(); opts.maxReadBytes = CHUNK;
  auto core = std::make_shared<cache::RangeCache>(opts);
  auto memory = std::make_shared<StorageMemory>(1ULL << 20);
  auto gate = std::make_shared<GatedReadSource>(source());
  CachedInputFile file(core, gate, std::make_shared<StorageAllocationAccount>(memory));
  ReadScope old(ReadRole::REQUEST, {});
  {
    ReadRound seed(old);
    seed.require(range(file)); seed.submit();
    ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 1; }));
    gate->complete(gate->pending()[0]); seed.wait(); ASSERT_TRUE(seed.ok(0)); seed.adopt();
  }
  core->reclaim(CHUNK, true);
  StorageCharge other(memory, memory->limitBytes() - memory->bytes() - CHUNK);
  ReadScope recorded(ReadRole::REQUEST, {});
  ReadRound large(recorded), join(old);
  large.require(range(file, CHUNK, 2 * CHUNK)); large.submit();
  join.require(range(file, CHUNK)); join.submit();
  ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 1; }));
  gate->complete(gate->pending()[0]); large.wait(); join.wait();
  EXPECT_FALSE(large.ok(0)); EXPECT_TRUE(join.ok(0));
  EXPECT_GT(core->stats().joins, 0u);
  EXPECT_GT(core->stats().drainAdmissionFailures, 0u);
  EXPECT_TRUE(core->stats().draining); // Both slots settled while the old request still held the drain.
  EXPECT_EQ((char)(CHUNK % 113), join.view(0)[0]);
}

TEST(CacheHeadroomTest, RequiredAndAdvisoryRoundsShareTheTicketAndDrainTheirFailures) {
  auto core = std::make_shared<cache::RangeCache>(options());
  auto gate = std::make_shared<GatedReadSource>(source());
  auto counted = std::make_shared<CountingReadSource>(gate);
  CachedInputFile file(core, counted, {});
  auto pins = std::make_shared<Pins>();
  ReadScope reads(ReadRole::REQUEST, pins);
  { ReadRound advice(reads); advice.advise(range(file)); advice.submit(); }
  ReadRound demand(reads);
  auto ok = demand.require(range(file)), failed = demand.require(range(file, 2 * CHUNK));
  demand.submit();
  // The advice holds the file's one slot, so the demand's own read goes out beside it.
  ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 2; }));
  EXPECT_EQ(0u, core->reclaim(CHUNK, true));
  auto pending = gate->pending();
  gate->complete(pending[0]);
  gate->complete(pending[1], readSourceError(gate->identity(), EIO));
  demand.wait();
  ASSERT_TRUE(demand.ok(ok)); EXPECT_FALSE(demand.ok(failed));
  demand.adopt();
  EXPECT_EQ((char)0, demand.view(ok)[0]);
  EXPECT_EQ(2u, counted->snapshot().ops); // Demand joined the advisory's fetch.
  EXPECT_EQ(0u, pins->charges);
}

TEST(CacheHeadroomTest, RequestProfileLabelsUnchargedHeadroomAndMixedEngines) {
  CollectionHelper helper;
  auto core = std::make_shared<cache::RangeCache>(options());
  auto recorded = std::make_shared<cache::RangeCache>(options(false));
  CachedInputFile file(core, source(), {}), second(recorded, source(), {});
  warm(file); warm(second);
  auto req = localReq(helper.getSearchEngine());
  req->profile();
  req->setReadPinLimit(1);
  req->readScope.pin(range(file));
  EXPECT_EQ(0u, req->readPinnedBytes()); EXPECT_EQ(0u, req->readPinnedPeak());
  SearchResponse response(*req, req->arena, true);
  req->fillExecutionProfile(response);
  EXPECT_EQ("headroom", response.proto.profile->pin_protection);
  req->setReadPinLimit(0);
  req->readScope.pin(range(second));
  req->fillExecutionProfile(response);
  EXPECT_EQ("mixed", response.proto.profile->pin_protection);
  EXPECT_GT(req->readPinnedPeak(), 0u);
}

TEST(CacheHeadroomTest, FailedMaterializationKeepsTheTicketAndRetriesAfterAccountPressure) {
  auto memory = std::make_shared<StorageMemory>(8ULL << 20);
  auto account = std::make_shared<StorageAllocationAccount>(memory);
  auto core = std::make_shared<cache::RangeCache>(options(), account);
  CachedInputFile file(core, source(), {});
  auto pins = std::make_shared<Pins>();
  ReadScope reads(ReadRole::REQUEST, pins);
  EXPECT_FALSE(reads.tryPin(range(file)));
  {
    StorageCharge other(memory, memory->limitBytes() - memory->bytes());
    ReadRound advice(reads);
    advice.advise(range(file)); advice.submit(); advice.wait();
    EXPECT_EQ(1u, core->stats().advisoryDropped);
    EXPECT_EQ(0u, core->stats().drainAdmissionFailures);
    EXPECT_TRUE(core->stats().headroom);
    EXPECT_THROW(reads.pin(range(file)), CacheMemoryLimitError);
    EXPECT_EQ(1u, core->stats().headroomRequests);
    EXPECT_EQ(0u, core->stats().fetches);
    EXPECT_TRUE(core->stats().draining);
  }
  EXPECT_EQ((char)0, reads.pin(range(file))[0]);
  EXPECT_EQ(1u, core->stats().headroomRequests);
  EXPECT_EQ(0u, pins->charges);
  EXPECT_STREQ("headroom", reads.protection());
}

TEST(CacheHeadroomTest, ConcurrentFirstUseAndMaterializationShareOneTicket) {
  auto core = std::make_shared<cache::RangeCache>(options());
  ReadDelay delay;
  delay.latency = std::chrono::milliseconds(5);
  CachedInputFile file(core, std::make_shared<DelayingReadSource>(source(), delay), {});
  auto pins = std::make_shared<Pins>();
  {
    ReadScope reads(ReadRole::REQUEST, pins);
    std::vector<std::future<ReadView>> work;
    for (int i = 0; i < 8; ++i) work.push_back(std::async(std::launch::async, [&] { return reads.pin(range(file)); }));
    const char* first = nullptr;
    for (auto& task : work) {
      auto view = task.get();
      if (!first) first = view.data();
      EXPECT_EQ(first, view.data());
      EXPECT_EQ((char)0, view[0]);
    }
    EXPECT_EQ(1u, core->stats().headroomRequests);
    EXPECT_EQ(1u, core->stats().fetches);
#ifndef NDEBUG
    EXPECT_GE(core->stats().ledgerCreations, 2u); // One root and at least one child round.
#endif
#ifndef NDEBUG
    EXPECT_LE(core->stats().ledgerCreations, 9u);
#endif
    EXPECT_EQ(0u, core->stats().ledgerNodes);
    EXPECT_EQ(0u, pins->charges);
  }
  EXPECT_EQ(0u, core->stats().headroomRequests);
}

TEST(CacheHeadroomTest, AdviceOutlivesItsRequestWithoutMaterializingOrRetainingATicket) {
  auto core = std::make_shared<cache::RangeCache>(options());
  auto gate = std::make_shared<GatedReadSource>(source());
  CachedInputFile file(core, gate, {});
  {
    ReadScope reads(ReadRole::REQUEST, {});
    ReadRound advice(reads);
    advice.advise(range(file)); advice.submit();
    EXPECT_EQ(1u, core->stats().headroomRequests);
#ifndef NDEBUG
    EXPECT_EQ(0u, core->stats().ledgerCreations);
#endif
  }
  EXPECT_EQ(0u, core->stats().headroomRequests);
  ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 1; }));
  gate->complete(gate->pending()[0]);
  ASSERT_TRUE(waitForCache([&] { return core->stats().fetches == 1; }));
  ReadScope reads(ReadRole::REQUEST, {});
  ASSERT_TRUE(reads.tryPin(range(file)));
#ifndef NDEBUG
  EXPECT_EQ(0u, core->stats().ledgerCreations);
#endif
}

TEST(CacheHeadroomTest, ExpiryFailsColdDemandButLeavesHeadroomViewsReadable) {
  auto core = std::make_shared<cache::RangeCache>(options());
  auto gate = std::make_shared<GatedReadSource>(source());
  CachedInputFile file(core, gate, {});
  ReadScope reads(ReadRole::REQUEST, {});
  auto task = std::async(std::launch::async, [&] { return reads.pin(range(file)); });
  ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 1; }));
  gate->complete(gate->pending()[0]);
  auto retained = task.get();
  auto fail = std::async(std::launch::async, [&] { return reads.pin(range(file, 2 * CHUNK)); });
  ASSERT_TRUE(waitForCache([&] { return gate->pending().size() == 1; }));
  gate->complete(gate->pending()[0], readSourceError(gate->identity(), ESTALE));
  EXPECT_THROW(fail.get(), StorageReadExpiredError);
  EXPECT_THROW(reads.pin(range(file, 3 * CHUNK)), StorageReadExpiredError);
  auto hit = reads.tryPin(range(file));
  ASSERT_TRUE(hit);
  EXPECT_EQ(retained.data(), hit->data());
  EXPECT_EQ((char)0, retained[0]);
}
} // namespace
