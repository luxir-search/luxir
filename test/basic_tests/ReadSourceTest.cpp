// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstring>
#include <fstream>
#include <semaphore>
#include <unordered_set>
#include "luxir/store/OutputStream.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadTypes.h"
#include "test/LuxirTest.h"
#include "test/ReadSources.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

class Completions {
  std::mutex mutex;
  std::condition_variable changed;
  size_t settled = 0;
  size_t total = 0;
public:
  std::vector<int> calls;
  std::vector<std::exception_ptr> errors;
  std::vector<size_t> order;
  explicit Completions(size_t count) : calls(count), errors(count), order(count) {}
  ReadDone callback() {
    return [this](size_t slot, std::exception_ptr error) noexcept {
      std::lock_guard lock(mutex);
      if (!calls.at(slot)++) ++settled;
      errors[slot] = error;
      if (total < order.size()) order[total] = slot;
      ++total;
      changed.notify_all();
    };
  }
  void wait() {
    std::unique_lock lock(mutex);
    ASSERT_TRUE(changed.wait_for(lock, 5s, [&] { return settled == calls.size(); }));
    for (auto count : calls) EXPECT_EQ(1, count);
    EXPECT_EQ(calls.size(), total);
  }
};

class ReadSourceTest : public LuxirTest {
protected:
  std::filesystem::path dir;
  const std::string bytes = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ";

  void SetUp() override {
    std::string path = (std::filesystem::temp_directory_path() / "luxir-source-XXXXXX").string();
    ASSERT_NE(nullptr, ::mkdtemp(path.data()));
    dir = path;
  }
  void TearDown() override {
    if (!dir.empty()) std::filesystem::remove_all(dir);
  }
  void write(std::string_view name, std::string_view data) {
    std::ofstream out(dir / name, std::ios::binary);
    out.write(data.data(), (std::streamsize)data.size());
    out.close();
    ASSERT_TRUE(out);
  }
  ReadIdentity identity(std::string version = {}) {
    return {"test", dir.string(), "incarnation-1", std::move(version)};
  }
  std::shared_ptr<RAMReadSource> ram() {
    auto data = std::shared_ptr<char[]>(new char[bytes.size()]);
    std::memcpy(data.get(), bytes.data(), bytes.size());
    return std::make_shared<RAMReadSource>(std::move(data), bytes.size(), identity("ram-entry-1"));
  }
};

TEST_F(ReadSourceTest, InlineCountingAndInvalidOps) {
  CountingReadSource source(ram());
  std::array<char, 4> dest;
  std::array ops = {ReadOp{2, dest.size(), dest.data()}, ReadOp{source.size(), 0, nullptr},
      ReadOp{source.size() - 1, 2, dest.data()}, ReadOp{0, 1, nullptr}};
  Completions result(ops.size());
  source.read(ops, result.callback());
  result.wait();
  EXPECT_EQ(bytes.substr(2, 4), std::string(dest.data(), dest.size()));
  EXPECT_FALSE(result.errors[0]);
  EXPECT_FALSE(result.errors[1]);
  EXPECT_TRUE(result.errors[2]);
  EXPECT_TRUE(result.errors[3]);
  source.read({}, [](size_t, std::exception_ptr) noexcept { ADD_FAILURE(); });
  auto count = source.snapshot();
  EXPECT_EQ(2, count.calls);
  EXPECT_EQ(4, count.ops);
  EXPECT_EQ(7, count.bytes);
  for (auto op : count.submissions) EXPECT_EQ(0, op.round);
}

TEST_F(ReadSourceTest, ReversedFailuresAndPartialEnqueueCompleteOnce) {
  auto gate = std::make_shared<GatedReadSource>(ram());
  CountingReadSource source(gate);
  gate->setEnqueueLimit(3);
  std::array<char, 5> dest;
  std::vector<ReadOp> ops;
  for (size_t i = 0; i < dest.size(); ++i) ops.push_back({i, 1, &dest[i]});
  Completions result(ops.size());
  source.read(ops, result.callback());
  auto pending = gate->pending();
  ASSERT_EQ(3, pending.size());
  gate->complete(pending[2]);
  gate->complete(pending[1], readSourceError(source.identity(), EIO));
  gate->complete(pending[0]);
  result.wait();
  EXPECT_EQ((std::vector<size_t>{3, 4, 2, 1, 0}), result.order);
  EXPECT_FALSE(result.errors[0]);
  EXPECT_TRUE(result.errors[1]);
  EXPECT_FALSE(result.errors[2]);
  EXPECT_TRUE(result.errors[3]);
  EXPECT_TRUE(result.errors[4]);
  EXPECT_EQ(bytes.substr(0, 3), std::string(dest.data(), 3));
  EXPECT_TRUE(gate->pending().empty());
  ReadOp zero = {source.size(), 0, nullptr};
  Completions second(1);
  source.read(std::span(&zero, 1), second.callback());
  gate->complete(gate->pending().at(0));
  second.wait();
  EXPECT_EQ(1, source.snapshot().submissions.back().round);
}

TEST_F(ReadSourceTest, RAMAndPreadAgreeIncludingBufferedFallback) {
  write("data", bytes);
  auto pool = std::make_shared<ReadIOPool>(2);
  auto memory = ram();
  EXPECT_EQ(0u, memory->shape().queuedBytes);
  for (bool direct : {false, true}) {
    PreadReadSource source(dir / "data", pool, identity(), {.direct = direct});
    std::array<char, 80> disk;
    std::array<char, 80> resident;
    std::array ops = {ReadOp{1, 7, disk.data() + 1}, ReadOp{source.size() - 16, 16, disk.data()},
        ReadOp{0, source.size(), disk.data()}, ReadOp{source.size(), 0, nullptr}};
    for (const auto& op : ops) {
      ReadOp ramOp = {op.offset, op.length, op.length ? resident.data() : nullptr};
      Completions a(1), b(1);
      memory->read(std::span(&ramOp, 1), a.callback());
      source.read(std::span(&op, 1), b.callback());
      a.wait(); b.wait();
      ASSERT_FALSE(a.errors[0]); ASSERT_FALSE(b.errors[0]);
      if (op.length) { EXPECT_EQ(0, std::memcmp(op.dest, resident.data(), (size_t)op.length)); }
    }
    EXPECT_EQ(2, source.shape().concurrency);
    EXPECT_GT(source.shape().queuedBytes, 0u);
  }
}

TEST_F(ReadSourceTest, ShortReadThenEOFAndRangeFailures) {
  write("data", bytes);
  auto pool = std::make_shared<ReadIOPool>(1);
  PreadReadSource source(dir / "data", pool, identity());
  std::filesystem::resize_file(dir / "data", 7);
  std::string dest(bytes.size(), '?');
  std::array ops = {ReadOp{0, source.size(), dest.data()}, ReadOp{source.size(), 0, nullptr},
      ReadOp{source.size(), 1, dest.data()}, ReadOp{UINT64_MAX, 2, dest.data()}};
  Completions result(ops.size());
  source.read(ops, result.callback());
  result.wait();
  EXPECT_TRUE(result.errors[0]);
  EXPECT_FALSE(result.errors[1]);
  EXPECT_TRUE(result.errors[2]);
  EXPECT_TRUE(result.errors[3]);
  EXPECT_EQ(bytes.substr(0, 7), dest.substr(0, 7));
  EXPECT_EQ('?', dest[7]);
  EXPECT_THROW(std::rethrow_exception(result.errors[0]), std::runtime_error);
  for (size_t i = 0; i < ops.size(); ++i) {
    Completions single(1);
    source.read(std::span(&ops[i], 1), single.callback());
    single.wait();
    EXPECT_EQ(i != 1, (bool)single.errors[0]);
    if (i == 0) {
      ASSERT_TRUE(single.errors[0]);
      try { std::rethrow_exception(single.errors[0]); }
      catch (const std::runtime_error& error) { EXPECT_STREQ("premature EOF in immutable read source", error.what()); }
    }
  }
}

TEST_F(ReadSourceTest, PoolQueuesBeyondItsThreadsAndRetainsTheCompletion) {
  write("data", bytes);
  auto pool = std::make_shared<ReadIOPool>(1);
  auto source = std::make_shared<PreadReadSource>(dir / "data", pool, identity());
  std::binary_semaphore started(0), resume(0);
  ASSERT_TRUE(pool->enqueue([&]() noexcept { started.release(); resume.acquire(); }));
  started.acquire();
  auto dest = std::make_shared<std::array<char, 4>>();
  std::weak_ptr<std::array<char, 4>> weak = dest;
  Completions result(4);
  Completions single(1);
  char byte = '?';
  {
    std::array ops = {ReadOp{0, 1, &(*dest)[0]}, ReadOp{1, 1, &(*dest)[1]},
        ReadOp{2, 1, &(*dest)[2]}, ReadOp{3, 1, &(*dest)[3]}};
    source->read(ops, [dest, done = result.callback()](size_t slot, std::exception_ptr error) noexcept {
      done(slot, error);
    });
  }
  ReadOp op = {4, 1, &byte};
  source->read(std::span(&op, 1), single.callback());
  dest.reset();
  EXPECT_FALSE(weak.expired());
  resume.release();
  result.wait();
  single.wait();
  source.reset();
  pool.reset();
  EXPECT_TRUE(weak.expired());
  for (auto error : result.errors) EXPECT_FALSE(error);  // Queued behind the busy thread, not refused.
  EXPECT_FALSE(single.errors[0]);
  EXPECT_EQ(bytes[4], byte);
}

TEST_F(ReadSourceTest, DescriptorAndIdentitySurviveNameReplacement) {
  write("data", "old");
  auto pool = std::make_shared<ReadIOPool>(2);
  auto original = std::make_shared<PreadReadSource>(dir / "data", pool, identity());
  PreadReadSource same(dir / "data", pool, identity());
  EXPECT_EQ(original->identity(), same.identity());
  write("replacement", "new");
  std::filesystem::rename(dir / "replacement", dir / "data");
  PreadReadSource replacement(dir / "data", pool, identity());
  EXPECT_NE(original->identity(), replacement.identity());
  auto counting = std::make_shared<CountingReadSource>(original);
  auto gated = std::make_shared<GatedReadSource>(counting);
  DelayingReadSource delayed(gated, {});
  EXPECT_EQ(original->identity(), delayed.identity());
  EXPECT_EQ(original->size(), delayed.size());
  std::array<char, 3> old, fresh;
  ReadOp a = {0, 3, old.data()}, b = {0, 3, fresh.data()};
  Completions first(1), second(1);
  original->read(std::span(&a, 1), first.callback());
  replacement.read(std::span(&b, 1), second.callback());
  first.wait(); second.wait();
  ASSERT_FALSE(first.errors[0]); ASSERT_FALSE(second.errors[0]);
  EXPECT_EQ("old", std::string(old.data(), old.size()));
  EXPECT_EQ("new", std::string(fresh.data(), fresh.size()));
  std::unordered_set<ReadIdentity, ReadIdentityHash> identities;
  identities.insert(original->identity());
  identities.insert(same.identity());
  identities.insert(replacement.identity());
  EXPECT_EQ(2, identities.size());
  for (int field = 0; field < 4; ++field) {
    auto changed = original->identity();
    std::array fields = {&changed.backend, &changed.nameSpace, &changed.incarnation, &changed.version};
    *fields[field] += "different";
    EXPECT_NE(original->identity(), changed);
  }
}

TEST_F(ReadSourceTest, ExpiryIsDistinctFromAnOpenFailure) {
  for (int code : {ESTALE, ENOENT}) {
    try { std::rethrow_exception(readSourceError(identity("version"), code)); }
    catch (const ReadExpiredError& error) {
      EXPECT_EQ(code, error.code().value());
      EXPECT_EQ(identity("version"), error.identity());
    }
  }
  auto pool = std::make_shared<ReadIOPool>(1);
  try {
    PreadReadSource source(dir / "missing", pool, identity());
    FAIL() << "missing source opened";
  } catch (const ReadExpiredError&) { FAIL() << "open is not snapshot expiry"; }
  catch (const std::system_error& error) { EXPECT_EQ(ENOENT, error.code().value()); }
}

TEST_F(ReadSourceTest, DelaysBandwidthConcurrencyAndThrottling) {
  auto inner = std::make_shared<CountingReadSource>(ram());
  DelayingReadSource source(inner, {.latency = 10ms, .bytesPerSecond = 1000, .concurrency = 2, .throttleEvery = 2});
  std::array<char, 60> dest;
  std::array ops = {ReadOp{0, 20, dest.data()}, ReadOp{20, 20, dest.data() + 20}, ReadOp{40, 20, dest.data() + 40}};
  Completions result(ops.size());
  auto start = std::chrono::steady_clock::now();
  source.read(ops, result.callback());
  result.wait();
  EXPECT_GE(std::chrono::steady_clock::now() - start, 65ms);
  EXPECT_GE(source.peakConcurrency(), 1);
  EXPECT_LE(source.peakConcurrency(), 2);
  EXPECT_FALSE(result.errors[0]);
  EXPECT_TRUE(result.errors[1]);
  EXPECT_FALSE(result.errors[2]);
  EXPECT_EQ(2, inner->snapshot().ops);
  EXPECT_EQ(bytes.substr(40, 20), std::string(dest.data() + 40, 20));
}

TEST_F(ReadSourceTest, GateDestructionCompletesPendingOps) {
  char dest;
  Completions result(1);
  {
    GatedReadSource gate(ram());
    ReadOp op = {0, 1, &dest};
    gate.read(std::span(&op, 1), result.callback());
  }
  result.wait();
  EXPECT_TRUE(result.errors[0]);
}

TEST_F(ReadSourceTest, RetainsAllocationAndItsSingleCharge) {
  struct Allocation {
    StorageCharge charge;
    std::unique_ptr<char[]> data;
    explicit Allocation(std::shared_ptr<StorageMemory> memory)
        : charge(memory, 32), data(std::make_unique<char[]>(32)) {}
  };
  auto memory = std::make_shared<StorageMemory>(32);
  auto allocation = std::make_shared<Allocation>(memory);
  allocation->data[0] = 'x';
  std::shared_ptr<const char[]> alias(allocation, allocation->data.get());
  auto source = std::make_unique<RAMReadSource>(alias, 32, identity("entry"));
  allocation.reset(); alias.reset();
  EXPECT_EQ(32, memory->bytes());
  char dest;
  ReadOp op = {0, 1, &dest};
  Completions result(1);
  source->read(std::span(&op, 1), result.callback());
  result.wait();
  EXPECT_EQ('x', dest);
  source.reset();
  EXPECT_EQ(0, memory->bytes());
}

TEST_F(ReadSourceTest, PartsRangesAndSlackAreChecked) {
  RAMInputFile file(std::make_unique<char[]>(64), 64);
  ReadPart part(file, 8, 40, PartKind::POSITIONS);
  EXPECT_EQ(&file, &part.whole().file());
  EXPECT_EQ(PartKind::POSITIONS, part.whole().kind());
  EXPECT_EQ(64, part.whole().extent().fileSize());
  EXPECT_EQ(56, part.whole().extent().protectedLength());
  EXPECT_EQ(48, part.subrange(40, 0).extent().offset());
  EXPECT_EQ(0, part.subrange(40, 0).extent().protectedLength());
  EXPECT_THROW(part.subrange(41, 0), std::out_of_range);
  EXPECT_THROW(part.subrange(39, 2), std::out_of_range);
  EXPECT_THROW(part.subrange(UINT64_MAX, 2), std::out_of_range);
  EXPECT_THROW(ReadPart(file, 65, 0, PartKind::DOCS), std::out_of_range);
  EXPECT_THROW(ReadPart(file, 1, UINT64_MAX, PartKind::DOCS), std::out_of_range);
  auto whole = ReadPart::wholeFile(file, PartKind::CONTROL);
  for (uint64_t start = 48; start <= 64; ++start) {
    auto range = whole.subrange(start, 64 - start);
    EXPECT_EQ(64 - start, range.extent().protectedLength());
    if (start < 64) { EXPECT_EQ(64 - start, whole.subrange(start, 1).extent().protectedLength()); }
  }
  EXPECT_EQ(UINT64_MAX, ReadExtent(UINT64_MAX, UINT64_MAX - 8, 8).end());
  EXPECT_EQ(8, ReadExtent(UINT64_MAX, UINT64_MAX - 8, 1).protectedLength());
  EXPECT_THROW(ReadExtent(UINT64_MAX, UINT64_MAX - 8, 9), std::out_of_range);
  EXPECT_THROW(ReadExtent(64, 1, UINT64_MAX), std::out_of_range);
  EXPECT_EQ(16u, kReadViewSlack);
  EXPECT_EQ(16u, kReadViewAlign);
}

TEST_F(ReadSourceTest, InvalidPoolAndSourceOptions) {
  EXPECT_THROW(ReadIOPool(0), std::invalid_argument);
  EXPECT_THROW(RAMReadSource(nullptr, 1, identity()), std::invalid_argument);
  EXPECT_THROW(PreadReadSource(dir / "data", nullptr, identity()), std::invalid_argument);
  EXPECT_THROW(DelayingReadSource(ram(), {.concurrency = 0}), std::invalid_argument);
}

TEST_F(ReadSourceTest, EmptyFilesAndPoolShutdownDrain) {
  write("empty", "");
  auto pool = std::make_shared<ReadIOPool>(1);
  auto disk = std::make_unique<PreadReadSource>(dir / "empty", pool, identity());
  RAMReadSource memory(nullptr, 0, identity("empty"));
  ReadOp zero = {0, 0, nullptr};
  Completions a(1), b(1);
  disk->read(std::span(&zero, 1), a.callback());
  memory.read(std::span(&zero, 1), b.callback());
  a.wait(); b.wait();
  EXPECT_FALSE(a.errors[0]); EXPECT_FALSE(b.errors[0]);
  write("data", bytes);
  disk = std::make_unique<PreadReadSource>(dir / "data", pool, identity());
  std::array<char, 4> dest;
  std::array ops = {ReadOp{0, 2, dest.data()}, ReadOp{2, 2, dest.data() + 2}};
  Completions result(ops.size());
  disk->read(ops, result.callback());
  disk.reset(); pool.reset();
  result.wait();
  EXPECT_EQ(bytes.substr(0, 4), std::string(dest.data(), dest.size()));
  for (auto error : result.errors) EXPECT_FALSE(error);
}

TEST_F(ReadSourceTest, LastOwnerOnWorkerDrainsAcceptedReads) {
  write("data", bytes);
  auto pool = std::make_shared<ReadIOPool>(1);
  auto source = std::make_shared<PreadReadSource>(dir / "data", pool, identity());
  auto gate = std::make_shared<std::binary_semaphore>(0);
  ASSERT_TRUE(pool->enqueue([gate] { gate->acquire(); }));
  std::weak_ptr<ReadIOPool> weak = pool;
  std::array<char, 2> dest;
  ReadOp first = {0, 1, &dest[0]}, second = {1, 1, &dest[1]};
  Completions result(2);
  ReadDone done = result.callback();
  source->read(std::span(&first, 1), [last = source, done](size_t, std::exception_ptr error) mutable noexcept {
    last.reset();
    done(0, std::move(error));
  });
  source->read(std::span(&second, 1), [done, weak](size_t, std::exception_ptr error) noexcept {
    EXPECT_TRUE(weak.expired());
    done(1, std::move(error));
  });
  source.reset();
  pool.reset();
  gate->release();
  result.wait();
  EXPECT_FALSE(result.errors[0]);
  EXPECT_FALSE(result.errors[1]);
  EXPECT_EQ(bytes.substr(0, 2), std::string(dest.data(), dest.size()));
}

} // namespace
