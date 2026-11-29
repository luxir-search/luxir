// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CacheCoreConformance.h"

#include <array>
#include <atomic>
#include <barrier>
#include <condition_variable>
#include <fstream>
#include <future>
#include <limits>
#include <mutex>
#include <thread>
#include "luxir/store/CacheRound.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/RAMReadSource.h"
#include "test/ReadSources.h"

namespace luxir::test {
namespace {
using namespace cache;
using namespace std::chrono_literals;
constexpr uint64_t CHUNK = 64 * 1024;

class Allocations final : public AllocationAccount {
  mutable std::mutex mutex;
  std::condition_variable changed;
  uint64_t used = 0;
  uint64_t accepted = 0;
  uint64_t released = 0;
  uint64_t ceiling = UINT64_MAX;
  uint64_t largeAllowance = UINT64_MAX;
  bool badRelease = false;
public:
  bool tryReserve(uint64_t bytes) noexcept override {
    std::lock_guard lock(mutex);
    if (used > ceiling || bytes > ceiling - used || (bytes >= CHUNK && bytes > largeAllowance)) return false;
    if (bytes >= CHUNK && largeAllowance != UINT64_MAX) largeAllowance -= bytes;
    used += bytes; accepted += bytes;
    return true;
  }
  void release(uint64_t bytes) noexcept override {
    std::lock_guard lock(mutex);
    if (bytes > used) { badRelease = true; return; }
    used -= bytes; released += bytes;
    changed.notify_all();
  }
  uint64_t bytes() const { std::lock_guard lock(mutex); return used; }
  void limit(uint64_t bytes) { std::lock_guard lock(mutex); ceiling = bytes; }
  void allowLarge(uint64_t bytes) { std::lock_guard lock(mutex); largeAllowance = bytes; }
  void checkDrained() {
    std::unique_lock lock(mutex);
    EXPECT_TRUE(changed.wait_for(lock, 5s, [&] { return used == 0; })) << "allocated bytes remaining: " << used;
    EXPECT_FALSE(badRelease);
    EXPECT_EQ(accepted, released);
  }
};

class Pins final : public PinAccount {
  mutable std::mutex mutex;
  uint64_t used = 0;
  uint64_t accepted = 0;
  uint64_t released = 0;
  uint64_t ceiling = UINT64_MAX;
public:
  ~Pins() override { checkDrained(); }
  void charge(uint64_t bytes) override {
    std::lock_guard lock(mutex);
    if (used > ceiling || bytes > ceiling - used) throw std::runtime_error("pin entitlement exhausted");
    used += bytes; accepted += bytes;
  }
  void release(uint64_t bytes) noexcept override {
    std::lock_guard lock(mutex);
    if (bytes > used) std::terminate();
    used -= bytes; released += bytes;
  }
  uint64_t bytes() const { std::lock_guard lock(mutex); return used; }
  void limit(uint64_t bytes) { std::lock_guard lock(mutex); ceiling = bytes; }
  void checkDrained() const {
    std::lock_guard lock(mutex);
    EXPECT_EQ(0, used); EXPECT_EQ(accepted, released);
  }
};

struct Scope {
  std::shared_ptr<CacheCore> core;
  std::shared_ptr<Pins> account;
  std::shared_ptr<Ledger> ledger;
  ReadRole role;
  Scope(std::shared_ptr<CacheCore> core, std::shared_ptr<Pins> account = std::make_shared<Pins>(),
        ReadRole role = ReadRole::REQUEST)
      : core(std::move(core)), account(std::move(account)),
        ledger(this->core->createLedger(role, this->account)), role(role) {}
  ~Scope() { close(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  void close() { if (ledger) { core->release(*ledger); ledger.reset(); } }
  Round round() { return Round(core, ledger, role, account); }
  ReadView pin(CacheRead read) {
    auto round = this->round();
    auto slot = round.require(std::move(read));
    round.submit(); round.wait();
    if (!round.ok(slot)) std::rethrow_exception(round.error(slot));
    auto view = round.view(slot);
    round.adopt();
    return view;
  }
};

char expected(uint64_t offset) { return (char)((offset * 37 + offset / CHUNK * 19 + 7) % 251); }

struct Harness {
  std::shared_ptr<Allocations> allocations = std::make_shared<Allocations>();
  std::shared_ptr<CacheCore> core;
  uint64_t nextFile = 0;
  std::filesystem::path temp;
  explicit Harness(const CacheCoreFactory& factory, uint64_t budget = 16 * 1024 * 1024)
      : core(factory.create(budget, CHUNK, allocations)) {}
  ~Harness() {
    core.reset();
    allocations->checkDrained();
    if (!temp.empty()) std::filesystem::remove_all(temp);
  }
  std::shared_ptr<RAMReadSource> ram(uint64_t size) {
    auto data = std::shared_ptr<char[]>(new char[(size_t)size]);
    for (uint64_t i = 0; i < size; ++i) data[i] = expected(i);
    return std::make_shared<RAMReadSource>(std::move(data), size,
        ReadIdentity{"conformance", "files", "incarnation", std::to_string(nextFile++)});
  }
  std::shared_ptr<PreadReadSource> pread(uint64_t size) {
    if (temp.empty()) {
      std::string pattern = (std::filesystem::temp_directory_path() / "luxir-cache-XXXXXX").string();
      if (!::mkdtemp(pattern.data())) throw std::runtime_error("cache test temporary directory");
      temp = pattern;
    }
    auto path = temp / std::to_string(nextFile++);
    std::ofstream out(path, std::ios::binary);
    for (uint64_t i = 0; i < size; ++i) out.put(expected(i));
    out.close();
    if (!out) throw std::runtime_error("cache test file write");
    return std::make_shared<PreadReadSource>(path, std::make_shared<ReadIOPool>(4, 16),
        ReadIdentity{"conformance", temp.string(), "incarnation", ""});
  }
  std::shared_ptr<FileState> open(const std::shared_ptr<ReadSource>& source) {
    return core->open(source->identity(), source->size(), source, allocations);
  }
};

CacheRead range(std::shared_ptr<FileState> file, uint64_t size, uint64_t offset, uint64_t length,
                PartKind kind = PartKind::DOCS) {
  return {std::move(file), ReadExtent(size, offset, length), kind};
}

void checkBytes(ReadView view, uint64_t offset) {
  for (size_t i = 0; i < view.size(); ++i) { ASSERT_EQ(expected(offset + i), view[i]) << "offset " << offset + i; }
}

template<class Predicate> void await(Predicate&& predicate) {
  auto deadline = std::chrono::steady_clock::now() + 5s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= deadline) throw std::runtime_error("cache conformance wait timed out");
    std::this_thread::sleep_for(1ms);
  }
}

// Declare after a pending round/future so failures drain gates before a waiting destructor runs.
struct DrainGate {
  std::shared_ptr<GatedReadSource> source;
  ~DrainGate() {
    source->setEnqueueLimit(0);
    for (auto ticket : source->pending()) source->complete(ticket, readSourceError(source->identity(), ECANCELED));
  }
};

class ExpiringSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  std::exception_ptr failure;
  std::atomic<bool> expired = false;
public:
  explicit ExpiringSource(std::shared_ptr<ReadSource> inner)
      : inner(std::move(inner)), failure(readSourceError(this->inner->identity(), ESTALE)) {}
  void expire() { expired = true; }
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    if (!expired) inner->read(ops, std::move(done));
    else for (size_t i = 0; i < ops.size(); ++i) done(i, failure);
  }
};

} // namespace

TEST_P(CacheCoreConformance, StableOverlappingRepeatedLargerAndWholeViews) {
  Harness h(GetParam());
  auto source = std::make_shared<CountingReadSource>(h.ram(3 * CHUNK + 17));
  auto file = h.open(source);
  Scope scope(h.core);
  auto piece = range(file, source->size(), CHUNK + 9, 33);
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, piece.extent, piece.kind));
  EXPECT_EQ(0, source->snapshot().calls);
  auto small = scope.pin(piece);
  auto repeated = scope.pin(piece);
  auto larger = scope.pin(range(file, source->size(), CHUNK - 8, CHUNK + 30));
  auto whole = scope.pin(range(file, source->size(), 0, source->size()));
  EXPECT_EQ(small.data(), repeated.data());
  EXPECT_EQ(small.data(), larger.data() + 17);
  EXPECT_EQ(small.data(), whole.data() + CHUNK + 9);
  EXPECT_EQ((uintptr_t)small.data() % kReadViewAlign, piece.extent.offset() % kReadViewAlign);
  checkBytes(whole, 0);
  EXPECT_EQ(source->size(), source->snapshot().bytes);
}

TEST_P(CacheCoreConformance, SlackCrossesChunksAndStopsAtEOF) {
  Harness h(GetParam());
  auto source = std::make_shared<CountingReadSource>(h.ram(2 * CHUNK + 7));
  auto file = h.open(source);
  Scope scope(h.core);
  auto read = range(file, source->size(), CHUNK - 1, 1);
  auto view = scope.pin(read);
  EXPECT_EQ(17, read.extent.protectedLength());
  EXPECT_EQ(2 * CHUNK, scope.account->bytes());
  checkBytes(ReadView(view.data(), (size_t)read.extent.protectedLength()), read.extent.offset());
  // The non-evicting reference proves slack coverage and charging; the pressure case below tests retirement.
  for (uint64_t offset = source->size() - 16; offset < source->size(); ++offset) {
    auto tail = range(file, source->size(), offset, 1);
    auto tailView = scope.pin(tail);
    EXPECT_EQ(source->size() - offset, tail.extent.protectedLength());
    checkBytes(ReadView(tailView.data(), (size_t)tail.extent.protectedLength()), offset);
  }
  EXPECT_EQ(source->size(), source->snapshot().bytes);
}

TEST_P(CacheCoreConformance, EmptyExtentsNeverReadOrPin) {
  Harness h(GetParam());
  Scope scope(h.core);
  for (uint64_t size : {(uint64_t)0, CHUNK}) {
    auto source = std::make_shared<CountingReadSource>(h.ram(size));
    auto file = h.open(source);
    auto read = range(file, size, size, 0);
    auto resident = h.core->tryPin(*scope.ledger, *file, read.extent, read.kind);
    ASSERT_TRUE(resident); EXPECT_TRUE(resident->empty());
    EXPECT_TRUE(scope.pin(read).empty());
    EXPECT_EQ(0, scope.account->bytes());
    EXPECT_EQ(0, source->snapshot().calls);
  }
}

TEST_P(CacheCoreConformance, RoundLifecycleAndIndependentOutcomes) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.pread(2 * CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h.core);
  auto first = range(file, count->size(), 0, 1);
  {
    auto unsubmitted = scope.round();
    unsubmitted.require(first); unsubmitted.advise(first);
    EXPECT_THROW(unsubmitted.view(0), std::logic_error);
  }
  EXPECT_EQ(0, count->snapshot().calls);
  ReadView kept;
  uint64_t keptOffset = 0;
  {
    auto round = scope.round();
    DrainGate drain{gate};
    round.require(first);
    round.require(range(file, count->size(), CHUNK, 1));
    round.require(range(file, count->size(), count->size(), 0));
    round.submit();
    EXPECT_THROW(round.require(first), std::logic_error);
    await([&] { return gate->pending().size() == 2; });
    auto tickets = gate->pending();
    gate->complete(tickets[1], readSourceError(count->identity(), EIO));
    gate->complete(tickets[0]);
    round.wait(); round.wait();
    ASSERT_NE(round.ok(0), round.ok(1)); EXPECT_TRUE(round.ok(2));
    size_t success = round.ok(0) ? 0 : 1;
    size_t failed = 1 - success;
    EXPECT_TRUE(round.view(2).empty());
    EXPECT_THROW(round.view(failed), std::logic_error);
    EXPECT_THROW(round.error(success), std::logic_error);
    EXPECT_THROW(std::rethrow_exception(round.error(failed)), std::system_error);
    kept = round.view(success);
    keptOffset = success * CHUNK;
    round.adopt();
  }
  EXPECT_EQ(expected(keptOffset), kept[0]);
  EXPECT_EQ(CHUNK, scope.account->bytes());
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, RoundDestructionDrainsRequiredAndDropsUnadoptedPins) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  Scope scope(h.core);
  auto round = std::make_unique<Round>(h.core, scope.ledger, scope.role, scope.account);
  round->require(range(file, CHUNK, 0, 1)); round->submit();
  auto destructor = std::async(std::launch::async, [round = std::move(round)]() mutable { round.reset(); });
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  EXPECT_EQ(std::future_status::timeout, destructor.wait_for(10ms));
  gate->complete(gate->pending()[0]);
  destructor.get();
  scope.account->checkDrained();
  // Release drops pins, not cache residency; the reference cannot prove that an evictor reclaims them.
  ASSERT_TRUE(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
  EXPECT_EQ(CHUNK, scope.account->bytes());
}

TEST_P(CacheCoreConformance, AdvisorySurvivesRoundAndDemandJoinsOneFetch) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h.core);
  auto read = range(file, CHUNK, 0, 1);
  { auto advice = scope.round(); advice.advise(read); advice.submit(); }
  auto demand = scope.round();
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  EXPECT_EQ(0, scope.account->bytes());
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, read.extent, read.kind));
  demand.require(read); demand.submit();
  gate->complete(gate->pending()[0]);
  demand.wait(); ASSERT_TRUE(demand.ok(0));
  EXPECT_EQ(1, count->snapshot().ops);
  EXPECT_EQ(CHUNK, count->snapshot().bytes);
  EXPECT_EQ(CHUNK, scope.account->bytes());
}

TEST_P(CacheCoreConformance, AdvisoryAloneNeverChargesPinsOrReportsFailure) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  Scope scope(h.core);
  DrainGate drain{gate};
  { auto round = scope.round(); round.advise(range(file, CHUNK, 0, 1)); round.submit(); round.wait(); }
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0], readSourceError(gate->identity(), EIO));
  EXPECT_EQ(0, scope.account->bytes());
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
  { auto round = scope.round(); round.advise(range(file, CHUNK, 0, 1)); round.submit(); }
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);
  EXPECT_EQ(0, scope.account->bytes());
  // A later tryPin is the first entitlement charge, even though the advisory populated the bytes.
  ASSERT_TRUE(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
  EXPECT_EQ(CHUNK, scope.account->bytes());
}

TEST_P(CacheCoreConformance, AdvisoryDoesNotRetainItsRequestAccount) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  DrainGate drain{gate};
  std::weak_ptr<Pins> account;
  {
    Scope scope(h.core);
    account = scope.account;
    auto round = scope.round();
    round.advise(range(file, CHUNK, 0, 1)); round.submit();
  }
  await([&] { return gate->pending().size() == 1; });
  EXPECT_TRUE(account.expired());
  gate->complete(gate->pending()[0]);
  Scope later(h.core);
  ASSERT_TRUE(h.core->tryPin(*later.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
}

TEST_P(CacheCoreConformance, PinAccountsChargeUnionAcrossLedgersAndRequests) {
  Harness h(GetParam());
  auto source = h.ram(3 * CHUNK);
  auto file = h.open(source);
  auto shared = std::make_shared<Pins>();
  Scope first(h.core, shared), second(h.core, shared), other(h.core);
  first.pin(range(file, source->size(), 0, CHUNK - 16));
  second.pin(range(file, source->size(), CHUNK - 8, 16));
  EXPECT_EQ(2 * CHUNK, shared->bytes());
  other.pin(range(file, source->size(), 0, 1));
  EXPECT_EQ(CHUNK, other.account->bytes());
  first.close(); EXPECT_EQ(2 * CHUNK, shared->bytes());
  second.close(); shared->checkDrained();
  EXPECT_EQ(CHUNK, other.account->bytes());
  other.close(); other.account->checkDrained();
}

TEST_P(CacheCoreConformance, PinAdmissionFailureRollsBackEveryNewChunk) {
  Harness h(GetParam());
  auto source = std::make_shared<CountingReadSource>(h.ram(2 * CHUNK));
  auto file = h.open(source);
  Scope warmer(h.core, std::make_shared<Pins>(), ReadRole::OPERATION), scope(h.core);
  warmer.pin(range(file, source->size(), 0, source->size()));
  auto calls = source->snapshot().calls;
  scope.account->limit(CHUNK);
  EXPECT_THROW(h.core->tryPin(*scope.ledger, *file, ReadExtent(source->size(), 0, source->size()), PartKind::DOCS), std::exception);
  EXPECT_EQ(0, scope.account->bytes());
  ASSERT_TRUE(h.core->tryPin(*scope.ledger, *file, ReadExtent(source->size(), 0, 1), PartKind::DOCS));
  EXPECT_EQ(CHUNK, scope.account->bytes());
  EXPECT_EQ(calls, source->snapshot().calls);
}

TEST_P(CacheCoreConformance, RepeatedAdoptionOfTheSameCoverageStaysBounded) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(CHUNK));
  auto file = h.open(count);
  Scope scope(h.core);
  auto read = range(file, CHUNK, 0, 1);
  auto initial = scope.pin(read);
  for (int i = 0; i < 32; ++i) scope.pin(read);
  h.allocations->limit(h.allocations->bytes() + 2 * CHUNK);
  for (int i = 0; i < 4096; ++i) ASSERT_EQ(initial.data(), scope.pin(read).data());
  EXPECT_EQ(CHUNK, scope.account->bytes());
  EXPECT_EQ(1, count->snapshot().ops);
  EXPECT_EQ(expected(0), initial[0]);
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, AdoptionNeedsNoAllocationAndPinsKeepTheFileAlive) {
  Harness h(GetParam());
  auto source = h.ram(CHUNK);
  auto file = h.open(source);
  Scope scope(h.core, std::make_shared<Pins>(), ReadRole::PERSISTENT);
  ReadView saved;
  {
    auto round = scope.round();
    round.require(range(file, CHUNK, 3, 17)); round.submit(); round.wait();
    ASSERT_TRUE(round.ok(0));
    saved = round.view(0);
    h.allocations->limit(0);
    round.adopt();
  }
  file.reset(); source.reset();
  checkBytes(saved, 3);
  EXPECT_EQ(CHUNK, scope.account->bytes());
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, AllocationFailureAndPartialReservationRecover) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(3 * CHUNK));
  auto denied = std::make_shared<Allocations>();
  denied->limit(0);
  bool failed = false;
  try {
    auto core = GetParam().create(16 * 1024 * 1024, CHUNK, denied);
    auto file = core->open(count->identity(), count->size(), count, denied);
    Scope scope(core);
    auto round = scope.round();
    round.require(range(file, count->size(), 0, 1)); round.submit(); round.wait();
    failed = !round.ok(0);
  } catch (const std::exception&) { failed = true; }
  // An engine may preallocate metadata; refusal can surface at construction, open, or first fill.
  EXPECT_TRUE(failed);
  EXPECT_EQ(0, count->snapshot().calls);
  denied->checkDrained();
  auto file = h.open(count);
  Scope scope(h.core);
  h.allocations->allowLarge(CHUNK);
  {
    auto round = scope.round();
    round.require(range(file, count->size(), 0, count->size()));
    round.submit(); round.wait();
    EXPECT_FALSE(round.ok(0));
    EXPECT_EQ(0, scope.account->bytes());
  }
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, ReadExtent(count->size(), 0, count->size()), PartKind::DOCS));
  h.allocations->allowLarge(UINT64_MAX);
  checkBytes(scope.pin(range(file, count->size(), 0, count->size())), 0);
  scope.close(); scope.account->checkDrained();
  // An engine may retain successful partial fills; Harness checks exact allocation balance at teardown.
}

TEST_P(CacheCoreConformance, HardCapDropsAdviceAndFailsDemandWithAllDataPinned) {
  constexpr uint64_t budget = 4 * 1024 * 1024;
  Harness h(GetParam(), budget);
  auto count = std::make_shared<CountingReadSource>(h.ram(2 * budget));
  auto file = h.open(count);
  Scope scope(h.core), advice(h.core);
  auto pending = scope.round();
  uint64_t offset = 0;
  std::exception_ptr failure;
  ReadView first;
  for (; offset < count->size(); offset += CHUNK) {
    try {
      auto view = scope.pin(range(file, count->size(), offset, 1));
      if (offset == 0) first = view;
    } catch (...) { failure = std::current_exception(); break; }
  }
  ASSERT_TRUE(failure); ASSERT_FALSE(first.empty());
  EXPECT_LE(h.allocations->bytes(), budget);
  auto calls = count->snapshot().calls;
  CacheRead missing = range(file, count->size(), offset, 1);
  h.core->submit(*advice.ledger, {}, std::span(&missing, 1), [](size_t, ReadView, std::exception_ptr) noexcept { ADD_FAILURE(); });
  pending.require(missing); pending.submit(); pending.wait();
  ASSERT_FALSE(pending.ok(0));
  EXPECT_EQ(calls, count->snapshot().calls);
  EXPECT_EQ(expected(0), first[0]);
  try { std::rethrow_exception(pending.error(0)); }
  catch (const std::exception& error) {
    std::string message = error.what();
    for (auto field : {"needed", "budget", "loading", "pinned"}) EXPECT_NE(std::string::npos, message.find(field));
  }
}

TEST_P(CacheCoreConformance, PartialSourceEnqueueFailureSettlesEverySlot) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.pread(2 * CHUNK));
  gate->setEnqueueLimit(1);
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h.core);
  auto round = scope.round();
  DrainGate drain{gate};
  round.require(range(file, count->size(), 0, 1));
  round.require(range(file, count->size(), CHUNK, 1));
  round.submit();
  await([&] { return !gate->pending().empty(); });
  gate->complete(gate->pending()[0], readSourceError(count->identity(), EIO));
  await([&] { return !gate->pending().empty(); });
  gate->complete(gate->pending()[0]);
  round.wait();
  EXPECT_NE(round.ok(0), round.ok(1));
  EXPECT_GE(count->snapshot().ops, 2);
  // A batching engine retries the rejected op; a serial engine legitimately never fills the gate's queue.
  EXPECT_LE(count->snapshot().bytes, 5 * CHUNK);
}

TEST_P(CacheCoreConformance, ExpiredSourceIsTerminalButResidentBytesRemainUsable) {
  Harness h(GetParam());
  auto source = std::make_shared<ExpiringSource>(h.ram(2 * CHUNK));
  auto count = std::make_shared<CountingReadSource>(source);
  auto file = h.open(count);
  Scope scope(h.core);
  auto saved = scope.pin(range(file, count->size(), 0, 1));
  source->expire();
  for (int i = 0; i < 2; ++i) {
    auto before = count->snapshot().ops;
    auto round = scope.round();
    round.require(range(file, count->size(), CHUNK, 1));
    round.submit(); round.wait();
    ASSERT_FALSE(round.ok(0));
    try { std::rethrow_exception(round.error(0)); }
    catch (const ReadExpiredError& error) { EXPECT_EQ(source->identity(), error.identity()); EXPECT_EQ(ESTALE, error.code().value()); }
    EXPECT_LE(count->snapshot().ops - before, 1);  // Remembering terminal expiry is optional; retrying it is not.
    auto view = h.core->tryPin(*scope.ledger, *file, ReadExtent(count->size(), 0, 1), PartKind::DOCS);
    ASSERT_TRUE(view); EXPECT_EQ(saved.data(), view->data()); EXPECT_EQ(expected(0), (*view)[0]);
  }
}

TEST_P(CacheCoreConformance, ConcurrentPinsOnOneLedgerAndRealDelayedFills) {
  Harness h(GetParam());
  auto delay = std::make_shared<DelayingReadSource>(h.ram(3 * CHUNK), ReadDelay{.latency = 2ms});
  auto count = std::make_shared<CountingReadSource>(delay);
  auto file = h.open(count);
  Scope warmer(h.core), scope(h.core);
  auto begin = std::chrono::steady_clock::now();
  auto whole = warmer.pin(range(file, count->size(), 0, count->size()));
  EXPECT_GE(std::chrono::steady_clock::now() - begin, 2ms);
  auto calls = count->snapshot().calls;
  std::barrier start(8);
  std::vector<std::future<void>> workers;
  for (int t = 0; t < 8; ++t) workers.push_back(std::async(std::launch::async, [&, t] {
    start.arrive_and_wait();
    for (int i = 0; i < 100; ++i) {
      uint64_t offset = (uint64_t)((i + t) % 3) * CHUNK + 3;
      auto view = h.core->tryPin(*scope.ledger, *file, ReadExtent(count->size(), offset, 7), PartKind::DOCS);
      ASSERT_TRUE(view); EXPECT_EQ(whole.data() + offset, view->data());
    }
  }));
  for (auto& worker : workers) worker.get();
  EXPECT_EQ(3 * CHUNK, scope.account->bytes());
  EXPECT_EQ(calls, count->snapshot().calls);
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, IdentityConflictsAndExtentValidation) {
  Harness h(GetParam());
  auto source = h.ram(CHUNK);
  auto file = h.open(source);
  auto wrapper = std::make_shared<CountingReadSource>(source);
  EXPECT_EQ(file, h.open(wrapper));
  auto wrong = source->identity(); wrong.version += "different";
  EXPECT_THROW(h.core->open(wrong, CHUNK, source, h.allocations), std::exception);
  EXPECT_THROW(h.core->open(source->identity(), CHUNK - 1, source, h.allocations), std::exception);
  auto larger = std::make_shared<RAMReadSource>(std::shared_ptr<char[]>(new char[2 * CHUNK]), 2 * CHUNK, source->identity());
  EXPECT_THROW(h.open(larger), std::exception);
  Scope scope(h.core);
  EXPECT_THROW(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK + 1, 0, 1), PartKind::DOCS), std::exception);
}

TEST_P(CacheCoreConformance, CompletionCanReenterTheEngine) {
  Harness h(GetParam());
  auto file = h.open(h.ram(CHUNK));
  Scope scope(h.core);
  auto read = range(file, CHUNK, 0, 1);
  std::promise<void> complete;
  auto done = complete.get_future();
  h.core->submit(*scope.ledger, std::span(&read, 1), {}, [&](size_t slot, ReadView view, std::exception_ptr error) noexcept {
    EXPECT_EQ(0, slot); EXPECT_FALSE(error);
    auto again = h.core->tryPin(*scope.ledger, *file, read.extent, read.kind);
    EXPECT_TRUE(again); if (again) { EXPECT_EQ(view.data(), again->data()); }
    complete.set_value();
  });
  done.get();
}

TEST_P(CacheCoreConformance, EvictionReclaimsReleasedDataButProtectsSlack) {
  // The reference has no evictor. It cannot demonstrate retirement or reclamation after release.
  // Production runs this unchanged with evicts=true; the assertions are not relaxed for the oracle.
  if (!GetParam().evicts) { GTEST_SKIP() << "non-evicting reference engine"; }
  Harness h(GetParam(), 4 * 1024 * 1024);
  auto source = h.ram(8 * 1024 * 1024);
  auto file = h.open(source);
  Scope keeper(h.core);
  auto view = keeper.pin(range(file, source->size(), CHUNK - 1, 1));
  for (uint64_t offset = 2 * CHUNK; offset < source->size(); offset += CHUNK) {
    Scope temporary(h.core);
    temporary.pin(range(file, source->size(), offset, 1));
  }
  checkBytes(ReadView(view.data(), 17), CHUNK - 1);
  EXPECT_EQ(2 * CHUNK, keeper.account->bytes());
}

} // namespace luxir::test
