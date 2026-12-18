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
#include <semaphore>
#include <thread>
#include "luxir/store/CacheRound.h"
#include "luxir/store/FetchOutcome.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/RAMReadSource.h"
#include "test/ReadSources.h"
#include "test/ReferenceCacheCore.h"
#include "luxir/store/cache/PinPath.h"
#include "luxir/store/cache/RangeCache.h"

namespace luxir::test {

void CacheCoreConformance::SetUp() {
  LuxirTest::SetUp();
  std::string_view name = ::testing::UnitTest::GetInstance()->current_test_info()->name();
  name = name.substr(0, name.find('/'));
  for (const auto& entry : GetParam().knownFailures) {
    if (entry.test != name) continue;
    known = &entry;
    reporter = std::make_unique<::testing::ScopedFakeTestPartResultReporter>(
        ::testing::ScopedFakeTestPartResultReporter::INTERCEPT_ONLY_CURRENT_THREAD, &results);
    break;
  }
}

void CacheCoreConformance::TearDown() {
  reporter.reset();
  LuxirTest::TearDown();
  if (!known) return;
  std::string failures;
  bool unexpected = false;
  for (int i = 0; i < results.size(); ++i) {
    const auto& part = results.GetTestPartResult(i);
    if (part.skipped()) { GTEST_SKIP() << part.message(); }
    if (!part.failed()) continue;
    if (std::string_view(part.message()).find("[cache contract]") == std::string_view::npos) {
      ADD_FAILURE_AT(part.file_name(), part.line_number()) << part.message();
      unexpected = true;
    } else failures += std::string(part.message()) + '\n';
  }
  if (unexpected) return;
  ASSERT_FALSE(failures.empty()) << "Unexpected pass: remove known failure " << known->test;
  GTEST_SKIP() << "KNOWN FAILURE " << GetParam().name << '.' << known->test << ": " << known->reason << '\n' << failures;
}

namespace {
using namespace cache;
using namespace std::chrono_literals;
constexpr uint64_t CHUNK = 64 * 1024;

std::optional<int64_t> threadRetainedBytes() {
  auto deallocated = threadDeallocatedBytes();
  if (deallocated) return (int64_t)*threadAllocatedBytes() - (int64_t)*deallocated;
  return std::nullopt;
}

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
  uint64_t totalAccepted() const { std::lock_guard lock(mutex); return accepted; }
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

struct Harness;

struct Scope {
  bool recorded = true;
  std::shared_ptr<CacheCore> core;
  std::shared_ptr<Pins> account;
  std::shared_ptr<Ledger> ledger;
  ReadRole role;
  ReadContextPtr context;
  Scope(std::shared_ptr<CacheCore> core, std::shared_ptr<Pins> account = std::make_shared<Pins>(),
        ReadRole role = ReadRole::REQUEST)
      : core(std::move(core)), account(std::move(account)),
        ledger(this->core->createLedger(role, this->account)), role(role) {}
  Scope(Harness& harness, std::shared_ptr<Pins> account = std::make_shared<Pins>(),
        ReadRole role = ReadRole::REQUEST);
  uint64_t expected(uint64_t bytes) const { return recorded ? bytes : 0; }
  ~Scope() { close(); }
  Scope(const Scope&) = delete;
  Scope& operator=(const Scope&) = delete;
  void close() { if (ledger) { core->release(*ledger); ledger.reset(); } }
  Round round() { return Round(core, ledger, role, account, nullptr, context); }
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
  const CacheCoreFactory& factory;
  std::shared_ptr<Allocations> allocations = std::make_shared<Allocations>();
  std::shared_ptr<CacheCore> core;
  uint64_t nextFile = 0;
  std::filesystem::path temp;
  explicit Harness(const CacheCoreFactory& factory, uint64_t budget = 16 * 1024 * 1024)
      : factory(factory), core(factory.create(budget, CHUNK, allocations)) {}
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
    return std::make_shared<PreadReadSource>(path, std::make_shared<ReadIOPool>(4),
        ReadIdentity{"conformance", temp.string(), "incarnation", ""});
  }
  std::shared_ptr<FileState> open(const std::shared_ptr<ReadSource>& source) {
    return core->open(source->identity(), source->size(), source, allocations);
  }
};

Scope::Scope(Harness& harness, std::shared_ptr<Pins> account, ReadRole role)
    : Scope(harness.core, std::move(account), role) {
  recorded = !harness.factory.records || harness.factory.records(*ledger);
}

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

// Declare after a waiting future so failures release the gate before joining it.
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

// Enforces an actual source limit, independently of the cache's physical chunk size.
class LimitedSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  uint64_t maximum;
  uint32_t concurrency;  // Upper bound on issued ops for gated tests.
  mutable std::atomic<unsigned> shapeCalls = 0;
  std::exception_ptr tooLarge = std::make_exception_ptr(std::length_error("source op exceeds maximum"));
public:
  LimitedSource(std::shared_ptr<ReadSource> inner, uint64_t maximum, uint32_t concurrency = UINT32_MAX)
      : inner(std::move(inner)), maximum(maximum), concurrency(concurrency) {}
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  unsigned shapeQueries() const { return shapeCalls.load(std::memory_order_relaxed); }
  Shape shape() const override {
    shapeCalls.fetch_add(1, std::memory_order_relaxed);
    auto shape = inner->shape();
    shape.maxBytes = shape.maxBytes ? std::min(shape.maxBytes, maximum) : maximum;
    shape.concurrency = std::min(shape.concurrency, concurrency);
    return shape;
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    for (const auto& op : ops) {
      if (op.length <= maximum) continue;
      for (size_t i = 0; i < ops.size(); ++i) done(i, tooLarge);
      return;
    }
    inner->read(ops, std::move(done));
  }
};

struct OpenRendezvous {
  std::mutex mutex;
  std::condition_variable changed;
  unsigned arrived = 0;
  void meet() {
    std::unique_lock lock(mutex);
    ++arrived;
    changed.notify_all();
    // A core may serialize opens across shape(); that legal ordering must not deadlock this test.
    changed.wait_for(lock, 250ms, [&] { return arrived == 2; });
  }
};

class RacingOpenSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  std::shared_ptr<OpenRendezvous> rendezvous;
  mutable std::atomic<bool> arrived = false;
public:
  RacingOpenSource(std::shared_ptr<ReadSource> inner, std::shared_ptr<OpenRendezvous> rendezvous)
      : inner(std::move(inner)), rendezvous(std::move(rendezvous)) {}
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override {
    if (!arrived.exchange(true)) rendezvous->meet();
    return inner->shape();
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override { inner->read(ops, std::move(done)); }
};

} // namespace

TEST_P(CacheCoreConformance, StableOverlappingRepeatedLargerAndWholeViews) {
  Harness h(GetParam());
  auto source = std::make_shared<CountingReadSource>(h.ram(3 * CHUNK + 17));
  auto file = h.open(source);
  Scope scope(h);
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
  Scope scope(h);
  auto read = range(file, source->size(), CHUNK - 1, 1);
  auto view = scope.pin(read);
  EXPECT_EQ(17, read.extent.protectedLength());
  EXPECT_EQ(scope.expected(2 * CHUNK), scope.account->bytes());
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
  Scope scope(h);
  for (uint64_t size : {(uint64_t)0, CHUNK}) {
    auto source = std::make_shared<CountingReadSource>(h.ram(size));
    auto file = h.open(source);
    auto read = range(file, size, size, 0);
    auto resident = h.core->tryPin(*scope.ledger, *file, read.extent, read.kind);
    ASSERT_TRUE(resident); EXPECT_TRUE(resident->empty());
    EXPECT_TRUE(scope.pin(read).empty());
    EXPECT_EQ(scope.expected(0), scope.account->bytes());
    EXPECT_EQ(0, source->snapshot().calls);
  }
}

TEST_P(CacheCoreConformance, ReclaimWhileTheSecondChunkIsFilling) {
  Harness h(GetParam());
  if (h.factory.startRecording) h.factory.startRecording(*h.core);
  auto gate = std::make_shared<GatedReadSource>(h.ram(2 * CHUNK));
  auto file = h.open(gate);
  Scope previous(h), reader(h);
  auto warm = previous.round();
  warm.require(range(file, gate->size(), 0, 1));
  warm.submit();
  await([&] { return !gate->pending().empty(); });
  gate->complete(gate->pending().front());
  warm.wait();
  warm.adopt();

  auto both = reader.round();
  both.require(range(file, gate->size(), CHUNK - 1, 2));
  both.submit();
  await([&] { return !gate->pending().empty(); });
  previous.close();
  if (auto* engine = dynamic_cast<RangeCache*>(h.core.get())) engine->reclaim(UINT64_MAX, true);
  else EXPECT_EQ(0u, discardReferenceUnpinned(*h.core));
  gate->complete(gate->pending().front());
  both.wait();
  ASSERT_TRUE(both.ok(0));
  checkBytes(both.view(0), CHUNK - 1);
}

TEST_P(CacheCoreConformance, RoundLifecycleAndIndependentOutcomes) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.pread(2 * CHUNK), CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h);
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
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, ColdSlotsCommitInDeclarationOrder) {
  Harness h(GetParam());
  std::array gates{std::make_shared<GatedReadSource>(h.ram(CHUNK)),
                   std::make_shared<GatedReadSource>(h.ram(CHUNK)),
                   std::make_shared<GatedReadSource>(h.ram(CHUNK))};
  Scope scope(h);
  scope.account->limit(2 * CHUNK);
  auto round = scope.round();
  for (size_t i = 0; i < gates.size(); ++i) round.require(range(h.open(gates[i]), CHUNK, i, 1));
  round.submit();
  std::array drains{DrainGate{gates[0]}, DrainGate{gates[1]}, DrainGate{gates[2]}};
  for (auto it = gates.rbegin(); it != gates.rend(); ++it) {
    await([&] { return (*it)->pending().size() == 1; });
    (*it)->complete((*it)->pending()[0]);
  }
  EXPECT_EQ(0u, scope.account->bytes());
  round.wait();
  for (size_t i = 0; i < 2; ++i) {
    ASSERT_TRUE(round.ok(i));
    checkBytes(round.view(i), i);
  }
  EXPECT_EQ(!scope.recorded, round.ok(2));
  EXPECT_EQ(scope.expected(2 * CHUNK), scope.account->bytes());
}

static void discardAndCheck(Harness& h, Scope& scope, std::span<const CacheRead> reads,
                            RequestControl* caller = nullptr) {
  auto child = h.core->createLedger(scope.role, scope.account, scope.ledger);
  std::vector<CacheResult> results(reads.size());
  auto submitted = h.core->submit(*child, reads, {}, results, caller);
  ASSERT_FALSE(submitted.error);
  ASSERT_TRUE(submitted.pending);
  auto* core = dynamic_cast<RangeCache*>(h.core.get());
  if (core) {
#ifndef NDEBUG
    EXPECT_EQ(1u, ledgerLiveSubmissions(*child));
#endif
    if (scope.recorded) {
      EXPECT_EQ(reads.size(), core->ledgerRecords(*scope.ledger));
    }
  } else {
    auto pending = referencePending(*reads.front().file);
    EXPECT_EQ(1u, pending.submissions);
    EXPECT_EQ(reads.size(), pending.references);
  }
  if (caller) { EXPECT_THROW(submitted.pending->finish(0, results[0], caller), RequestInterrupted); }
  submitted.pending->dropPending();
  submitted.pending.reset();
  if (core) {
#ifndef NDEBUG
    EXPECT_EQ(0u, ledgerLiveSubmissions(*child));
#endif
    EXPECT_EQ(0u, core->ledgerRecords(*scope.ledger));
    EXPECT_EQ(0u, core->ledgerRecords(*child));
    if (auto* pins = pinLedger(*child)) {
      SpinGuard lock(pins->group->mu);
      EXPECT_EQ(0u, pins->index.reservations());
      EXPECT_EQ(0u, pins->host->index.reservations());
    }
  } else {
    auto pending = referencePending(*reads.front().file);
    EXPECT_EQ(0u, pending.submissions);
    EXPECT_EQ(0u, pending.references);
    EXPECT_EQ(0u, pending.sleepers);
  }
  h.core->release(*child);
}

TEST_P(CacheCoreConformance, DiscardedOwnersLeaveOneJoinableFill) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  auto read = range(file, CHUNK, 0, 1);
  // A starts the fill. Every owner below, including A, leaves before the gate opens.
  auto owners = std::async(std::launch::async, [&] {
    {
      Scope scope(h);
      auto round = scope.round();
      round.require(read);
      round.submit();
      round.discard();
      round.discard();
      EXPECT_THROW(round.view(0), std::logic_error);
    }
    auto joinAndDiscard = [&] {
      Pins account;
      auto pins = std::shared_ptr<Pins>(std::shared_ptr<Pins>(), &account);
      Scope scope(h, pins);
      discardAndCheck(h, scope, std::span(&read, 1));
    };
    await([&] { return gate->pending().size() == 1; });
    for (int i = 0; i < 16; ++i) joinAndDiscard();
    auto warm = h.allocations->bytes();
    for (int i = 0; i < 2048; ++i) joinAndDiscard();
    EXPECT_EQ(warm, h.allocations->bytes());
  });
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  ASSERT_EQ(std::future_status::ready, owners.wait_for(5s)) << "an owner needed source progress to exit";
  owners.get();
  EXPECT_EQ(1u, count->snapshot().ops);
  if (auto* core = dynamic_cast<RangeCache*>(h.core.get())) {
    auto stats = core->stats();
    EXPECT_EQ(CHUNK, stats.loadingBytes);
    EXPECT_EQ(0u, stats.headroomRequests);
    EXPECT_EQ(2064u, stats.joins);
  }

  Scope late(h);
  auto round = late.round();
  round.require(read); round.submit();
  gate->complete(gate->pending()[0]);
  round.wait();
  ASSERT_TRUE(round.ok(0));
  checkBytes(round.view(0), 0);
  EXPECT_EQ(1u, count->snapshot().ops);
  round.discard();
  if (!dynamic_cast<RangeCache*>(h.core.get())) {
    EXPECT_EQ(1u, discardReferenceUnpinned(*h.core));
  }
}

TEST_P(CacheCoreConformance, DepartedSleepersLeaveOneJoinableFill) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto source = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(source);
  auto read = range(file, CHUNK, 0, 1);
  auto* native = dynamic_cast<RangeCache*>(h.core.get());
  auto sleepers = [&] {
    if (native) return native->parkedWaitersForTests(*file);
    return referencePending(*file).sleepers;
  };
  std::array<std::stop_source, 2> both;
  std::array<std::future<void>, 2> work;
  std::future<void> fresh;
  DrainGate drain{gate};
  for (int i : {0, 1}) {
    work[i] = std::async(std::launch::async, [&, i] {
      RequestControl control;
      control.bindCancellation(both[i].get_token());
      Scope scope(h);
      Round round(scope.core, scope.ledger, scope.role, scope.account, &control);
      round.require(read);
      round.submit();
      EXPECT_THROW(round.wait(), RequestInterrupted);
      scope.account->checkDrained();
    });
    await([&] { return sleepers() == (size_t)i + 1; });
  }
  await([&] { return gate->pending().size() == 1; });
  for (auto& stop : both) stop.request_stop();
  for (auto& owner : work) {
    ASSERT_EQ(std::future_status::ready, owner.wait_for(5s)) << "wait needed producer progress to leave";
    owner.get();
  }
  ASSERT_EQ(0u, sleepers());
  ASSERT_EQ(1u, gate->pending().size());

  std::binary_semaphore starting(0), done(0);
  std::counting_semaphore<> resume(0), next(0);
  std::atomic<bool> exit = false;
  std::vector<std::stop_source> stops(16 + 2048);
  auto finish = scope_guard([&] {
    exit = true;
    for (auto& stop : stops) stop.request_stop();
    resume.release();
    next.release();
    if (fresh.valid()) {
      gate->setEnqueueLimit(0);
      for (auto ticket : gate->pending()) gate->complete(ticket, readSourceError(gate->identity(), ECANCELED));
      fresh.wait();
    }
  });
  fresh = std::async(std::launch::async, [&] {
    using Outcome = FetchOutcome;
    struct Registration {
      std::binary_semaphore& starting;
      std::counting_semaphore<>& resume;
    } registration{starting, resume};
    Outcome::WaitProbe probe = {&registration, [](void* context, Outcome::WaitPoint point) noexcept {
      if (point != Outcome::WaitPoint::REGISTERED) return;
      auto& gate = *static_cast<Registration*>(context);
      gate.starting.release();
      gate.resume.acquire();
    }};
    Outcome::waitProbeForTests = &probe;
    auto unprobe = scope_guard([] { Outcome::waitProbeForTests = nullptr; });
    for (auto& stop : stops) {
      if (exit) break;
      RequestControl control;
      control.bindCancellation(stop.get_token());
      Pins account;
      auto pins = std::shared_ptr<Pins>(std::shared_ptr<Pins>(), &account);
      {
        Scope scope(h, pins);
        discardAndCheck(h, scope, std::span(&read, 1), &control);
      }
      account.checkDrained();
      done.release();
      next.acquire();
    }
  });
  uint64_t warm = 0;
  for (size_t i = 0; i < stops.size(); ++i) {
    ASSERT_TRUE(starting.try_acquire_for(5s));
    EXPECT_EQ(1u, sleepers());
    stops[i].request_stop();
    resume.release();
    ASSERT_TRUE(done.try_acquire_for(5s)) << "a fresh owner needed the producer to leave";
    EXPECT_EQ(0u, sleepers());
    if (native) {
      auto stats = native->stats();
      EXPECT_EQ(CHUNK, stats.loadingBytes);
      EXPECT_EQ(0u, stats.headroomRequests);
    }
    if (i == 15) warm = h.allocations->bytes();
    if (i > 15) { EXPECT_EQ(warm, h.allocations->bytes()); }
    next.release();
  }
  fresh.get();
  Scope late(h);
  auto round = late.round();
  round.require(read);
  round.submit();
  ASSERT_EQ(1u, gate->pending().size());
  gate->complete(gate->pending().front());
  round.wait();
  ASSERT_TRUE(round.ok(0));
  checkBytes(round.view(0), 0);
  EXPECT_EQ(1u, source->snapshot().ops);
}

TEST_P(CacheCoreConformance, RepeatedDiscardReusesTheRetainedHostsNodes) {
  Harness h(GetParam());
  auto* core = dynamic_cast<RangeCache*>(h.core.get());
  Scope host(h);
  if (!core || !host.recorded) GTEST_SKIP() << "requires a recorded host with nodes";
  Scope keeper(h);
  auto anchor = h.ram(CHUNK);
  keeper.pin(range(h.open(anchor), CHUNK, 0, 1));
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto read = range(h.open(count), CHUNK, 0, 1);
  std::vector<CacheRead> reads(kNodeRecs + 1, read);
  auto owners = std::async(std::launch::async, [&] {
    for (int i = 0; i < 16; ++i) discardAndCheck(h, host, reads);
    auto scan = [&] {
      auto before = core->stats();
      EXPECT_EQ(0u, core->reclaim(CHUNK, true));
      auto after = core->stats();
      return std::pair(after.scannedNodes - before.scannedNodes, after.scannedRecords - before.scannedRecords);
    };
    auto work = scan();
    auto warm = core->stats();
    EXPECT_EQ(2u, core->ledgerNodes(*host.ledger));
    EXPECT_GE(work.second, reads.size());
    for (int i = 0; i < 2048; ++i) discardAndCheck(h, host, reads);
    EXPECT_EQ(work, scan());
    EXPECT_EQ(2u, core->ledgerNodes(*host.ledger));
    EXPECT_EQ(warm.ledgerNodes, core->stats().ledgerNodes);
    EXPECT_EQ(warm.chargedBytes, core->stats().chargedBytes);
    host.account->checkDrained();
  });
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  ASSERT_EQ(std::future_status::ready, owners.wait_for(5s)) << "discard needed source progress";
  owners.get();
  auto round = host.round();
  round.require(read); round.submit();
  gate->complete(gate->pending()[0]);
  round.wait();
  ASSERT_TRUE(round.ok(0));
  checkBytes(round.view(0), 0);
  EXPECT_EQ(1u, count->snapshot().ops);
}

TEST_P(CacheCoreConformance, ProducerProgressWithAnUnfinishedOwner) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.ram(2 * CHUNK), CHUNK));
  auto file = h.open(gate);
  Scope stalled(h), active(h);
  auto first = stalled.round();
  first.require(range(file, gate->size(), 0, 1)); first.submit();
  std::future<void> next;
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);

  next = std::async(std::launch::async, [&] {
    checkBytes(active.pin(range(file, gate->size(), CHUNK, 1)), CHUNK);
  });
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);
  ASSERT_EQ(std::future_status::ready, next.wait_for(5s));
  next.get();
  EXPECT_EQ(0u, stalled.account->bytes());
  first.wait();
  ASSERT_TRUE(first.ok(0));
  checkBytes(first.view(0), 0);
}

TEST_P(CacheCoreConformance, ExplicitWaitDrainsRequiredWork) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  Scope scope(h);
  auto draining = std::async(std::launch::async, [&] {
    auto round = scope.round();
    round.require(range(file, CHUNK, 0, 1)); round.submit(); round.wait();
    ASSERT_TRUE(round.ok(0));
    checkBytes(round.view(0), 0);
  });
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  EXPECT_EQ(std::future_status::timeout, draining.wait_for(10ms));
  gate->complete(gate->pending()[0]);
  draining.get();
  scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, AdvisorySurvivesRoundAndDemandJoinsOneFetch) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h);
  auto read = range(file, CHUNK, 0, 1);
  { auto advice = scope.round(); advice.advise(read); advice.submit(); }
  auto demand = scope.round();
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  EXPECT_EQ(scope.expected(0), scope.account->bytes());
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, read.extent, read.kind));
  demand.require(read); demand.submit();
  gate->complete(gate->pending()[0]);
  demand.wait(); ASSERT_TRUE(demand.ok(0));
  EXPECT_EQ(1, count->snapshot().ops);
  EXPECT_EQ(CHUNK, count->snapshot().bytes);
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
}

TEST_P(CacheCoreConformance, OpsSayWhetherTheyAreAdvisoryAndHoldMetadata) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(4 * CHUNK));
  auto file = h.open(count);
  Scope scope(h);
  auto issued = [&](size_t ops) {
    await([&] { return count->snapshot().submissions.size() == ops; });
    return count->snapshot().submissions.back();
  };
  scope.pin(range(file, count->size(), 0, 1, PartKind::DOCS));
  auto data = issued(1);
  EXPECT_FALSE(data.advisory) << "[cache contract] a required read is not advisory";
  EXPECT_FALSE(data.metadata) << "[cache contract] docs are data";
  scope.pin(range(file, count->size(), CHUNK, 1, PartKind::CATALOG));
  auto catalog = issued(2);
  EXPECT_FALSE(catalog.advisory) << "[cache contract] a required read is not advisory";
  EXPECT_TRUE(catalog.metadata) << "[cache contract] a catalog is metadata";
  { auto round = scope.round(); round.advise(range(file, count->size(), 2 * CHUNK, 1, PartKind::POSITIONS)); round.submit(); }
  auto advice = issued(3);
  EXPECT_TRUE(advice.advisory) << "[cache contract] advice alone is advisory";
  EXPECT_FALSE(advice.metadata) << "[cache contract] positions are data";
  { auto round = scope.round(); round.advise(range(file, count->size(), 3 * CHUNK, 1, PartKind::TERM_TRIE)); round.submit(); }
  auto trie = issued(4);
  EXPECT_TRUE(trie.advisory) << "[cache contract] advice alone is advisory";
  EXPECT_TRUE(trie.metadata) << "[cache contract] a term trie is metadata";
}

TEST_P(CacheCoreConformance, DemandJoiningQueuedAdviceIssuesARequiredOp) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(4 * CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  ASSERT_EQ(1u, count->shape().concurrency);
  Scope scope(h);
  auto first = scope.round();
  auto later = scope.round();
  DrainGate drain{gate};
  first.require(range(file, count->size(), 0, 1)); first.submit();
  await([&] { return gate->pending().size() == 1; });
  // Queued behind the op in flight: nothing has been issued for it yet.
  { auto advice = scope.round(); advice.advise(range(file, count->size(), 2 * CHUNK, 1)); advice.submit(); }
  later.require(range(file, count->size(), 2 * CHUNK, 1, PartKind::COLUMN_INDEX)); later.submit();
  gate->complete(gate->pending()[0]);
  first.wait(); ASSERT_TRUE(first.ok(0));
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);
  later.wait(); ASSERT_TRUE(later.ok(0));
  auto counts = count->snapshot();
  ASSERT_EQ(2u, counts.submissions.size());
  EXPECT_FALSE(counts.submissions[1].advisory) << "[cache contract] a demand that joins queued advice is required";
  EXPECT_TRUE(counts.submissions[1].metadata) << "[cache contract] the joining demand reads metadata";
}

TEST_P(CacheCoreConformance, OpsCarryTheContextOfTheFillTheyServe) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(3 * CHUNK));
  auto file = h.open(count);
  auto demand = std::make_shared<ReadContext>(), advice = std::make_shared<ReadContext>();
  Scope scope(h);
  auto issued = [&](size_t ops) {
    await([&] { return count->snapshot().submissions.size() == ops; });
    return count->snapshot().submissions.back();
  };
  scope.pin(range(file, count->size(), 0, 1));
  EXPECT_EQ(nullptr, issued(1).context) << "[cache contract] a scope without a context gives its ops none";
  scope.context = demand;
  scope.pin(range(file, count->size(), CHUNK, 1));
  EXPECT_EQ(demand.get(), issued(2).context) << "[cache contract] a required fill carries its round's context";
  scope.context = advice;
  { auto round = scope.round(); round.advise(range(file, count->size(), 2 * CHUNK, 1)); round.submit(); }
  EXPECT_EQ(advice.get(), issued(3).context) << "[cache contract] advice carries its round's context";
}

TEST_P(CacheCoreConformance, FirstDemandToJoinUnissuedAdviceTakesItsContext) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(4 * CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  ASSERT_EQ(1u, count->shape().concurrency);
  auto first = std::make_shared<ReadContext>(), advice = std::make_shared<ReadContext>();
  auto demand = std::make_shared<ReadContext>(), later = std::make_shared<ReadContext>();
  Scope scope(h);
  scope.context = first;
  auto blocking = scope.round();
  scope.context = demand;
  auto joining = scope.round();
  scope.context = later;
  auto joiningLater = scope.round();
  DrainGate drain{gate};
  blocking.require(range(file, count->size(), 0, 1)); blocking.submit();
  await([&] { return gate->pending().size() == 1; });
  scope.context = advice;
  { auto round = scope.round(); round.advise(range(file, count->size(), 2 * CHUNK, 1)); round.submit(); }
  joining.require(range(file, count->size(), 2 * CHUNK, 1)); joining.submit();
  joiningLater.require(range(file, count->size(), 2 * CHUNK, 1)); joiningLater.submit();
  gate->complete(gate->pending()[0]);
  blocking.wait(); ASSERT_TRUE(blocking.ok(0));
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);
  joining.wait(); ASSERT_TRUE(joining.ok(0));
  joiningLater.wait(); ASSERT_TRUE(joiningLater.ok(0));
  auto counts = count->snapshot();
  ASSERT_EQ(2u, counts.submissions.size());
  EXPECT_EQ(first.get(), counts.submissions[0].context);
  EXPECT_EQ(demand.get(), counts.submissions[1].context)
      << "[cache contract] the first demand to join unissued advice takes it over";
}

TEST_P(CacheCoreConformance, FillRetainsItsContextUntilItsOpsComplete) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  DrainGate drain{gate};
  std::weak_ptr<const ReadContext> lifetime;
  {
    Scope scope(h);
    auto context = std::make_shared<ReadContext>();
    lifetime = context;
    scope.context = std::move(context);
    auto round = scope.round();
    round.advise(range(file, CHUNK, 0, 1)); round.submit();
  }
  await([&] { return gate->pending().size() == 1; });
  EXPECT_FALSE(lifetime.expired()) << "[cache contract] an op in flight keeps its context";
  gate->complete(gate->pending()[0]);
  await([&] { return lifetime.expired(); });
}

TEST_P(CacheCoreConformance, AdvisoryAloneNeverChargesPinsOrReportsFailure) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  Scope scope(h);
  DrainGate drain{gate};
  { auto round = scope.round(); round.advise(range(file, CHUNK, 0, 1)); round.submit(); round.wait(); }
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0], readSourceError(gate->identity(), EIO));
  EXPECT_EQ(scope.expected(0), scope.account->bytes());
  EXPECT_FALSE(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
  { auto round = scope.round(); round.advise(range(file, CHUNK, 0, 1)); round.submit(); }
  await([&] { return gate->pending().size() == 1; });
  gate->complete(gate->pending()[0]);
  EXPECT_EQ(scope.expected(0), scope.account->bytes());
  // A later tryPin is the first entitlement charge, even though the advisory populated the bytes.
  ASSERT_TRUE(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
}

TEST_P(CacheCoreConformance, AdvisoryDoesNotRetainItsRequestAccount) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(h.ram(CHUNK));
  auto file = h.open(gate);
  DrainGate drain{gate};
  std::weak_ptr<Pins> account;
  {
    Scope scope(h);
    account = scope.account;
    auto round = scope.round();
    round.advise(range(file, CHUNK, 0, 1)); round.submit();
  }
  await([&] { return gate->pending().size() == 1; });
  EXPECT_TRUE(account.expired());
  gate->complete(gate->pending()[0]);
  Scope later(h);
  ASSERT_TRUE(h.core->tryPin(*later.ledger, *file, ReadExtent(CHUNK, 0, 1), PartKind::DOCS));
}

TEST_P(CacheCoreConformance, PinAccountsChargeUnionAcrossLedgersAndRequests) {
  Harness h(GetParam());
  auto source = h.ram(3 * CHUNK);
  auto file = h.open(source);
  auto shared = std::make_shared<Pins>();
  Scope first(h, shared), second(h, shared), other(h);
  first.pin(range(file, source->size(), 0, CHUNK - 16));
  second.pin(range(file, source->size(), CHUNK - 8, 16));
  EXPECT_EQ(first.expected(2 * CHUNK), shared->bytes());
  other.pin(range(file, source->size(), 0, 1));
  EXPECT_EQ(other.expected(CHUNK), other.account->bytes());
  first.close(); EXPECT_EQ(first.expected(2 * CHUNK), shared->bytes());
  second.close(); shared->checkDrained();
  EXPECT_EQ(other.expected(CHUNK), other.account->bytes());
  other.close(); other.account->checkDrained();
}

TEST_P(CacheCoreConformance, PinAdmissionFailureRollsBackEveryNewChunk) {
  Harness h(GetParam());
  auto source = std::make_shared<CountingReadSource>(h.ram(2 * CHUNK));
  auto file = h.open(source);
  Scope warmer(h, std::make_shared<Pins>(), ReadRole::OPERATION), scope(h, std::make_shared<Pins>(), ReadRole::OPERATION);
  warmer.pin(range(file, source->size(), 0, source->size()));
  auto calls = source->snapshot().calls;
  scope.account->limit(CHUNK);
  EXPECT_THROW(h.core->tryPin(*scope.ledger, *file, ReadExtent(source->size(), 0, source->size()), PartKind::DOCS), std::exception);
  EXPECT_EQ(scope.expected(0), scope.account->bytes());
  ASSERT_TRUE(h.core->tryPin(*scope.ledger, *file, ReadExtent(source->size(), 0, 1), PartKind::DOCS));
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
  EXPECT_EQ(calls, source->snapshot().calls);
}

TEST_P(CacheCoreConformance, RepeatedAdoptionOfTheSameCoverageStaysBounded) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(CHUNK));
  auto file = h.open(count);
  Scope scope(h);
  auto read = range(file, CHUNK, 0, 1);
  auto initial = scope.pin(read);
  for (int i = 0; i < 32; ++i) scope.pin(read);
  h.allocations->limit(h.allocations->bytes() + 2 * CHUNK);
  for (int i = 0; i < 4096; ++i) ASSERT_EQ(initial.data(), scope.pin(read).data());
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
  EXPECT_EQ(1, count->snapshot().ops);
  EXPECT_EQ(expected(0), initial[0]);
  scope.close(); scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, AdoptionNeedsNoAllocationAndPinsKeepTheFileAlive) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counter requires jemalloc or a sanitizer";
  Harness h(GetParam());
  constexpr uint64_t chunks = 128;
  auto source = h.ram(chunks * CHUNK);
  auto file = h.open(source);
  Scope scope(h, std::make_shared<Pins>(), ReadRole::PERSISTENT);
  ReadView saved;
  {
    auto round = scope.round();
    // Enough distinct starts to exercise adoption index growth, not just its inline capacity.
    for (uint64_t i = 0; i < chunks; ++i) round.require(range(file, source->size(), i * CHUNK + 3, 17));
    round.submit(); round.wait();
    for (size_t i = 0; i < chunks; ++i) ASSERT_TRUE(round.ok(i));
    saved = round.view(chunks - 1);
    h.allocations->limit(0);
    memtrack::AllocScope allocations;
    round.adopt();
    auto bytes = allocations.bytes();
    EXPECT_EQ(0, bytes) << "[cache contract] adoption must not allocate, even without an account reservation";
  }
  file.reset(); source.reset();
  checkBytes(saved, (chunks - 1) * CHUNK + 3);
  EXPECT_EQ(scope.expected(chunks * CHUNK), scope.account->bytes());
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
  Scope scope(h);
  h.allocations->allowLarge(CHUNK);
  {
    auto round = scope.round();
    round.require(range(file, count->size(), 0, count->size()));
    round.submit(); round.wait();
    EXPECT_FALSE(round.ok(0));
    EXPECT_EQ(scope.expected(0), scope.account->bytes());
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
  Scope scope(h), advice(h);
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
  EXPECT_FALSE(h.core->submit(*advice.ledger, {}, std::span(&missing, 1), {}).pending);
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
  auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.pread(2 * CHUNK), CHUNK));
  gate->setEnqueueLimit(1);
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h);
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
  Scope scope(h);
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

TEST_P(CacheCoreConformance, ExpiryPublishesEveryQueuedOutcome) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.ram(3 * CHUNK), CHUNK));
  auto count = std::make_shared<CountingReadSource>(gate);
  auto file = h.open(count);
  Scope scope(h);
  auto round = scope.round();
  for (size_t i = 0; i < 3; ++i) round.require(range(file, gate->size(), i * CHUNK, 1));
  round.submit();
  DrainGate drain{gate};
  await([&] { return gate->pending().size() == 1; });
  auto expiry = readSourceError(gate->identity(), ESTALE);
  gate->complete(gate->pending()[0], expiry);
  round.wait();
  for (size_t i = 0; i < 3; ++i) {
    ASSERT_FALSE(round.ok(i));
    EXPECT_EQ(expiry, round.error(i));
  }
  EXPECT_EQ(1u, count->snapshot().ops);
  scope.account->checkDrained();
}

TEST_P(CacheCoreConformance, IssuedResultsAfterExpiry) {
  Harness h(GetParam());
  for (int second : {EAGAIN, ENOENT, EIO, 0}) {
    SCOPED_TRACE(second);
    auto source = std::make_shared<LimitedSource>(h.pread(3 * CHUNK), CHUNK, 2);
    auto gate = std::make_shared<GatedReadSource>(source);
    auto count = std::make_shared<CountingReadSource>(gate);
    auto file = h.open(count);
    EXPECT_EQ(file, h.open(count));
    Scope scope(h);
    auto round = scope.round();
    for (size_t i = 0; i < 3; ++i) round.require(range(file, gate->size(), i * CHUNK, 1));
    DrainGate drain{gate};
    round.submit();
    await([&] { return gate->pending().size() == 2; });
    auto tickets = gate->pending();
    auto expiry = readSourceError(gate->identity(), ESTALE);
    auto later = second ? readSourceError(gate->identity(), second) : std::exception_ptr();
    gate->complete(tickets[0], expiry);
    gate->complete(tickets[1], later);
    round.wait();
    ASSERT_FALSE(round.ok(0));
    EXPECT_EQ(expiry, round.error(0));
    ASSERT_FALSE(round.ok(2));
    EXPECT_EQ(expiry, round.error(2));
    ASSERT_EQ(second == 0, round.ok(1));
    if (second) {
      EXPECT_EQ(second == EIO ? later : expiry, round.error(1));
    } else {
      checkBytes(round.view(1), CHUNK);
    }
    EXPECT_EQ(2u, count->snapshot().ops);
    EXPECT_EQ(1u, source->shapeQueries());
  }
}

TEST_P(CacheCoreConformance, SlotErrorFollowsExtentOrder) {
  Harness h(GetParam());
  for (bool upperFirst : {true, false}) {
    SCOPED_TRACE(upperFirst);
    auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.pread(2 * CHUNK), CHUNK, 2));
    Scope scope(h);
    auto round = scope.round();
    round.require(range(h.open(gate), gate->size(), 0, gate->size()));
    DrainGate drain{gate};
    round.submit();
    await([&] { return gate->pending().size() == 2; });
    auto tickets = gate->pending();
    std::array errors{readSourceError(gate->identity(), EIO), readSourceError(gate->identity(), ESTALE)};
    size_t first = upperFirst ? 1 : 0;
    gate->complete(tickets[first], errors[first]);
    gate->complete(tickets[1 - first], errors[1 - first]);
    round.wait();
    ASSERT_FALSE(round.ok(0));
    EXPECT_EQ(errors.front(), round.error(0));
  }
}

TEST_P(CacheCoreConformance, PlanningErrorWinsAfterDrainingAPublishedJoin) {
  Harness h(GetParam());
  auto gate = std::make_shared<GatedReadSource>(std::make_shared<LimitedSource>(h.ram(2 * CHUNK), CHUNK));
  auto file = h.open(gate);
  Scope scope(h);
  auto a = scope.round();
  auto b = scope.round();
  auto read = range(file, gate->size(), 0, 1);
  a.require(read);
  b.require(range(file, gate->size(), 0, gate->size()));
  std::future<std::exception_ptr> waiter;
  DrainGate drain{gate};
  a.submit();
  await([&] { return gate->pending().size() == 1; });
  h.allocations->allowLarge(0);
  b.submit();
  std::promise<void> started;
  auto starting = started.get_future();
  waiter = std::async(std::launch::async, [&] {
    started.set_value();
    b.wait();
    return b.ok(0) ? std::exception_ptr() : b.error(0);
  });
  starting.wait();
  EXPECT_EQ(std::future_status::timeout, waiter.wait_for(50ms));
  auto joinedError = readSourceError(gate->identity(), EIO);
  gate->complete(gate->pending()[0], joinedError);
  auto error = waiter.get();
  ASSERT_TRUE(error);
  EXPECT_NE(joinedError, error);
  try {
    std::rethrow_exception(error);
  } catch (const CacheFullError&) {
    EXPECT_TRUE(dynamic_cast<RangeCache*>(h.core.get()));
  } catch (const std::runtime_error& e) {
    EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find("cache resource exhausted"));
  }
  a.wait();
  ASSERT_FALSE(a.ok(0));
  EXPECT_EQ(joinedError, a.error(0));
}

TEST_P(CacheCoreConformance, ReferenceRollbackKeepsInterleavedPublishedJoins) {
  Harness h(GetParam());
  if (dynamic_cast<RangeCache*>(h.core.get())) GTEST_SKIP() << "reference-only private plan rollback";
  for (bool upperFirst : {false, true}) {
    SCOPED_TRACE(upperFirst);
    auto source = std::make_shared<CountingReadSource>(std::make_shared<LimitedSource>(h.pread(5 * CHUNK), CHUNK, 2));
    auto gate = std::make_shared<GatedReadSource>(source);
    auto file = h.open(gate);
    Scope scope(h);
    auto a = scope.round();
    auto b = scope.round();
    a.require(range(file, gate->size(), CHUNK, 1));
    a.require(range(file, gate->size(), 3 * CHUNK, 1));
    b.require(range(file, gate->size(), 0, gate->size()));
    std::future<std::exception_ptr> waiter;
    DrainGate drain{gate};
    a.submit();
    await([&] { return gate->pending().size() == 2; });
    h.allocations->allowLarge(2 * CHUNK);  // Private, live, private, live, then denied.
    b.submit();
    h.allocations->allowLarge(UINT64_MAX);
    auto tickets = gate->pending();
    ASSERT_EQ(2u, tickets.size());
    auto pending = referencePending(*file);
    EXPECT_EQ(2u, pending.submissions);
    EXPECT_EQ(7u, pending.references);
    std::promise<void> started;
    auto starting = started.get_future();
    waiter = std::async(std::launch::async, [&] {
      started.set_value();
      b.wait();
      return b.error(0);
    });
    starting.wait();
    size_t first = upperFirst ? 1 : 0;
    gate->complete(tickets[first]);
    EXPECT_EQ(std::future_status::timeout, waiter.wait_for(50ms));
    gate->complete(tickets[1 - first]);
    ASSERT_EQ(std::future_status::ready, waiter.wait_for(5s));
    auto error = waiter.get();
    ASSERT_TRUE(error);
    try {
      std::rethrow_exception(error);
    } catch (const std::runtime_error& e) {
      EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find("cache resource exhausted"));
    }
    a.wait();
    ASSERT_TRUE(a.ok(0) && a.ok(1));
    checkBytes(a.view(0), CHUNK);
    checkBytes(a.view(1), 3 * CHUNK);
    EXPECT_EQ(2u, source->snapshot().ops);
    pending = referencePending(*file);
    EXPECT_EQ(0u, pending.submissions);
    EXPECT_EQ(0u, pending.references);
  }
}

TEST_P(CacheCoreConformance, ConcurrentPinsOnOneLedgerAndRealDelayedFills) {
  Harness h(GetParam());
  auto delay = std::make_shared<DelayingReadSource>(h.ram(3 * CHUNK), ReadDelay{.latency = 2ms});
  auto count = std::make_shared<CountingReadSource>(delay);
  auto file = h.open(count);
  Scope warmer(h), scope(h);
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
  EXPECT_EQ(scope.expected(3 * CHUNK), scope.account->bytes());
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
  Scope scope(h);
  EXPECT_THROW(h.core->tryPin(*scope.ledger, *file, ReadExtent(CHUNK + 1, 0, 1), PartKind::DOCS), std::exception);
}

TEST_P(CacheCoreConformance, LivePinKeepsCanonicalIdentityAcrossReopen) {
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(CHUNK));
  Scope scope(h);
  auto file = h.open(count);
  auto saved = scope.pin(range(file, CHUNK, 3, 17));
  file.reset();
  auto reopened = h.open(count);
  auto hit = h.core->tryPin(*scope.ledger, *reopened, ReadExtent(CHUNK, 3, 17), PartKind::DOCS);
  EXPECT_TRUE(hit) << "[cache contract] a live pin retains canonical residency across reopen";
  if (hit) { EXPECT_EQ(saved.data(), hit->data()) << "[cache contract] one address per live identity"; }
  checkBytes(saved, 3);
  EXPECT_EQ(1, count->snapshot().ops);
  EXPECT_EQ(scope.expected(CHUNK), scope.account->bytes());
}

TEST_P(CacheCoreConformance, LastHandleCloseRacesReopen) {
  Harness h(GetParam());
  auto source = h.ram(CHUNK);
  auto openAndClose = [&] {
    for (int i = 0; i < 1000; ++i) {
      auto file = h.open(source);
      EXPECT_NE(nullptr, file);
      std::this_thread::yield();
    }
  };
  // Last-handle destruction need not take the cache's identity-map lock.
  auto other = std::async(std::launch::async, openAndClose);
  openAndClose();
  other.get();
}

TEST_P(CacheCoreConformance, ConcurrentOpensRejectConflictingSizes) {
  Harness h(GetParam());
  auto small = h.ram(CHUNK);
  auto large = std::make_shared<RAMReadSource>(std::shared_ptr<char[]>(new char[2 * CHUNK]), 2 * CHUNK, small->identity());
  auto rendezvous = std::make_shared<OpenRendezvous>();
  auto open = [&](std::shared_ptr<ReadSource> inner) -> std::shared_ptr<FileState> {
    auto source = std::make_shared<RacingOpenSource>(std::move(inner), rendezvous);
    try { return h.open(source); }
    catch (const std::invalid_argument&) { return {}; }
  };
  auto first = std::async(std::launch::async, open, small);
  auto second = std::async(std::launch::async, open, large);
  // Keep both results alive until both opens have finished, including the losing publication check.
  auto a = first.get();
  auto b = second.get();
  EXPECT_NE((bool)a, (bool)b) << "[cache contract] exactly one conflicting open must succeed";
}

TEST_P(CacheCoreConformance, MetadataAloneExhaustsTheCacheBudget) {
  constexpr uint64_t budget = CHUNK;
  auto allocations = std::make_shared<Allocations>();
  auto pins = std::make_shared<Pins>();
  std::shared_ptr<CacheCore> core;
  std::vector<std::shared_ptr<Ledger>> ledgers;
  bool refused = false;
  try {
    core = GetParam().create(budget, CHUNK, allocations);
    // Even the opaque Ledger objects exceed the cap at this count; no data file is opened.
    for (size_t i = 0; i <= budget / sizeof(Ledger); ++i) ledgers.push_back(core->createLedger(ReadRole::REQUEST, pins));
  } catch (const std::exception&) { refused = true; }
  EXPECT_TRUE(refused) << "[cache contract] metadata must face the cache cap without any data fills";
  EXPECT_LE(allocations->bytes(), budget);
  for (auto& ledger : ledgers) core->release(*ledger);
  ledgers.clear(); core.reset();
  allocations->checkDrained(); pins->checkDrained();
}

TEST_P(CacheCoreConformance, SourceMaximumSmallerThanChunkIsRespected) {
  Harness h(GetParam());
  constexpr uint64_t maximum = CHUNK / 3 + 1;
  auto count = std::make_shared<CountingReadSource>(std::make_shared<LimitedSource>(h.ram(CHUNK + 17), maximum));
  auto file = h.open(count);
  Scope scope(h);
  auto round = scope.round();
  round.require(range(file, count->size(), 0, count->size()));
  round.submit(); round.wait();
  EXPECT_TRUE(round.ok(0)) << "[cache contract] a chunk must fill through bounded source ops";
  if (round.ok(0)) checkBytes(round.view(0), 0);
  auto counts = count->snapshot();
  EXPECT_EQ(count->size(), counts.bytes);
  for (auto op : counts.submissions) {
    EXPECT_LE(op.length, maximum) << "[cache contract] source maximum is a limit, not a preference";
  }
}

TEST_P(CacheCoreConformance, IncreasingOverlapsKeepLedgerMemoryBounded) {
  if (!threadRetainedBytes()) GTEST_SKIP() << "retained heap counter requires jemalloc";
  Harness h(GetParam());
  constexpr uint64_t chunks = 128;
  constexpr uint64_t allowance = 512 * chunks;
  auto count = std::make_shared<CountingReadSource>(h.ram(chunks * CHUNK));
  auto file = h.open(count);
  Scope scope(h);
  auto whole = scope.pin(range(file, count->size(), 0, count->size()));
  auto calls = count->snapshot().calls;
  h.allocations->limit(h.allocations->bytes() + allowance);
  bool valid = true;
  auto before = *threadRetainedBytes();
  for (uint64_t first = 0; first < chunks; ++first) {
    for (uint64_t last = first; last < chunks; ++last) {
      auto view = h.core->tryPin(*scope.ledger, *file,
          ReadExtent(count->size(), first * CHUNK, (last - first + 1) * CHUNK - kReadViewSlack), PartKind::DOCS);
      valid &= view && view->data() == whole.data() + first * CHUNK;
    }
  }
  auto bytes = *threadRetainedBytes() - before;
  EXPECT_TRUE(valid);
  // All coverage is already owned: allow linear indexing space, never one record per interval.
  EXPECT_LE(bytes, (long)allowance) << "[cache contract] overlapping asks cannot accumulate quadratic ledger metadata";
  EXPECT_EQ(calls, count->snapshot().calls);
  EXPECT_EQ(scope.expected(chunks * CHUNK), scope.account->bytes());
}

TEST_P(CacheCoreConformance, ChildLedgerReusesParentCoverageWithoutAllocating) {
  if (!memtrack::counting_enabled) GTEST_SKIP() << "allocation counter requires jemalloc or a sanitizer";
  Harness h(GetParam());
  auto count = std::make_shared<CountingReadSource>(h.ram(2 * CHUNK));
  auto file = h.open(count);
  Scope parent(h);
  auto saved = parent.pin(range(file, count->size(), 3, 17));
  auto child = h.core->createLedger(parent.role, parent.account, parent.ledger);
  auto accepted = h.allocations->totalAccepted();
  auto calls = count->snapshot().calls;
  memtrack::AllocScope allocations;
  auto view = h.core->tryPin(*child, *file, ReadExtent(count->size(), 3, 17), PartKind::DOCS);
  auto bytes = allocations.bytes();
  EXPECT_EQ(0, bytes) << "[cache contract] borrowing parent coverage creates no child record";
  // Background releases cannot hide a new reservation in this cumulative counter.
  EXPECT_EQ(accepted, h.allocations->totalAccepted()) << "[cache contract] borrowing requires no ledger allocation";
  EXPECT_EQ(parent.expected(CHUNK), parent.account->bytes());
  EXPECT_EQ(calls, count->snapshot().calls);
  ASSERT_TRUE(view); EXPECT_EQ(saved.data(), view->data());
  h.core->release(*child); child.reset();
  checkBytes(saved, 3);
  // A real child frontier may add its own coverage; adoption keeps both inherited and new views.
  auto round = parent.round();
  round.require(range(file, count->size(), 3, 17));
  round.require(range(file, count->size(), CHUNK + 3, 17));
  round.submit(); round.wait();
  ASSERT_TRUE(round.ok(0)); ASSERT_TRUE(round.ok(1));
  auto added = round.view(1);
  round.adopt();
  EXPECT_EQ(parent.expected(2 * CHUNK), parent.account->bytes());
  checkBytes(added, CHUNK + 3);
}

TEST_P(CacheCoreConformance, ChildLedgerValidatesAndRetainsParent) {
  Harness h(GetParam()), other(GetParam());
  auto account = std::make_shared<Pins>();
  auto parent = h.core->createLedger(ReadRole::REQUEST, account);
  auto rejected = [&](const std::shared_ptr<CacheCore>& core, ReadRole role, const std::shared_ptr<Pins>& pins) {
    try {
      auto child = core->createLedger(role, pins, parent);
      core->release(*child);
      return false;
    } catch (const std::exception&) { return true; }
  };
  EXPECT_TRUE(rejected(h.core, ReadRole::OPERATION, account)) << "[cache contract] parent role must agree";
  EXPECT_TRUE(rejected(h.core, ReadRole::REQUEST, std::make_shared<Pins>())) << "[cache contract] parent account must agree";
  EXPECT_TRUE(rejected(other.core, ReadRole::REQUEST, account)) << "[cache contract] parent engine must agree";
  auto child = h.core->createLedger(ReadRole::REQUEST, account, parent);
  std::weak_ptr<Ledger> retained = parent;
  parent.reset();
  EXPECT_FALSE(retained.expired()) << "[cache contract] the child retains its parent's ownership";
  h.core->release(*child); child.reset();
  EXPECT_TRUE(retained.expired());
  parent = h.core->createLedger(ReadRole::REQUEST, account);
  h.core->release(*parent);
  EXPECT_TRUE(rejected(h.core, ReadRole::REQUEST, account)) << "[cache contract] a released parent cannot lend coverage";
}

TEST_P(CacheCoreConformance, OwnerCanReenterForResidentAndColdReads) {
  Harness h(GetParam());
  auto file = h.open(std::make_shared<LimitedSource>(h.ram(2 * CHUNK), CHUNK));
  Scope scope(h);
  auto read = range(file, 2 * CHUNK, 0, 1);
  auto kept = scope.pin(read);
  auto again = h.core->tryPin(*scope.ledger, *file, read.extent, read.kind);
  ASSERT_TRUE(again);
  EXPECT_EQ(kept.data(), again->data());
  checkBytes(scope.pin(range(file, 2 * CHUNK, CHUNK, 1)), CHUNK);
}

TEST_P(CacheCoreConformance, EvictionReclaimsReleasedDataButProtectsSlack) {
  // The reference has no evictor. It cannot demonstrate retirement or reclamation after release.
  // Production runs this unchanged with evicts=true; the assertions are not relaxed for the oracle.
  if (!GetParam().evicts) { GTEST_SKIP() << "non-evicting reference engine"; }
  Harness h(GetParam(), 4 * 1024 * 1024);
  auto source = h.ram(8 * 1024 * 1024);
  auto file = h.open(source);
  // This case tests recording eviction; the headroom drain has dedicated forced-switch cases.
  if (GetParam().startRecording) GetParam().startRecording(*h.core);
  Scope keeper(h);
  auto view = keeper.pin(range(file, source->size(), CHUNK - 1, 1));
  for (uint64_t offset = 2 * CHUNK; offset < source->size(); offset += CHUNK) {
    Scope temporary(h);
    temporary.pin(range(file, source->size(), offset, 1));
  }
  checkBytes(ReadView(view.data(), 17), CHUNK - 1);
  EXPECT_EQ(keeper.expected(2 * CHUNK), keeper.account->bytes());
}

} // namespace luxir::test
