// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <latch>
#include <stop_token>
#include <thread>
#include <type_traits>
#include <gtest/gtest.h>

#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/cache/CachedInputFile.h"
#include "luxir/util/ApiError.h"
#include "test/CacheTestUtils.h"

namespace luxir::test {
namespace {

using cache::HookPoint;
const uint64_t chunk = minCacheChunk();
const uint32_t boundChunks = (uint32_t)(cache::kResidentReadBytes / chunk); // One bind's physical bound.

class Entitlement final : public PinAccount {
  bool unlimited;
public:
  explicit Entitlement(bool unlimited = true) : unlimited(unlimited) {}
  bool allowsResidentRead() const noexcept override { return unlimited; }
  void charge(uint64_t) override {}
  void release(uint64_t) noexcept override {}
};

struct CacheImage {
  std::shared_ptr<RAMReadSource> source;
  std::shared_ptr<cache::RangeCache> cache;
  std::unique_ptr<CachedInputFile> file;
  ReadScope request;
  ReadScopeAccess pins;

  explicit CacheImage(bool headroom = false, std::function<void(HookPoint)> hook = {}, uint32_t chunks = 4,
                      std::function<bool()> discard = {}, uint64_t trim = 0, uint64_t chunkBytes = chunk)
      : request(ReadRole::REQUEST, std::make_shared<Entitlement>()), pins(request) {
    uint64_t size = chunks * chunkBytes - trim;
    auto bytes = std::shared_ptr<char[]>(new char[size]);
    for (uint64_t i = 0; i < size; ++i) bytes[i] = expected(i);
    source = std::make_shared<RAMReadSource>(bytes, size, ReadIdentity{"test", "resident", "file", "1"});
    cache::CacheOptions opts;
    opts.headroom = headroom;
    opts.chunkBytes = chunkBytes;
    opts.capacityBytes = 8 * 1024 * 1024;
    opts.reclaimReserveBytes = 0;
    opts.testHook = std::move(hook);
    opts.testFailDiscard = std::move(discard);
    cache = std::make_shared<cache::RangeCache>(opts);
    file = std::make_unique<CachedInputFile>(cache, source, nullptr);
  }

  static char expected(uint64_t offset) { return (char)(offset % 127 + 1); }
  ReadRange range(uint64_t offset, uint64_t bytes = 1) const {
    return ReadPart(*file, offset, bytes, PartKind::STORED).whole();
  }
  void warm(uint64_t offset, uint64_t size) {
    ReadScope reads(ReadRole::OPERATION, {});
    reads.pin(range(offset, size));
  }
  void warm() { warm(0, file->size()); }
  uint8_t lane(uint32_t at) const {
    auto handle = cache->open(source->identity(), source->size(), source, {});
    return cache::stateAt(cache::pinFile(*handle)->states, at);
  }
};

// Two real cache parts with an independently checked logical boundary.
class TypedDictionary final : public InputFile {
  void checkRead(ReadExtent extent, PartKind kind) const override {
    if (kind == PartKind::TERM_BLOCKS && extent.end() <= chunk) return;
    if (kind == PartKind::TERM_OFFSETS && extent.offset() >= chunk) return;
    throw std::invalid_argument("wrong dictionary part");
  }
public:
  explicit TypedDictionary(CacheImage& f) : InputFile(f.cache, f.source, {}) {}
  ReadRange range(uint64_t offset, uint64_t length, PartKind kind) {
    return ReadPart(*this, offset, length, kind).whole();
  }
};

TEST(ItemReadTest, AdjacentViewsKeepTheirTypedChecks) {
  using Item = ReadScopeAccess::ItemRead;
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    CacheImage f(headroom);
    f.warm();
    TypedDictionary file(f);
    auto block = file.range(chunk - 3, 3, PartKind::TERM_BLOCKS);
    auto offsets = file.range(chunk, 5, PartKind::TERM_OFFSETS);
    Item both;
    auto views = both.openAndBindAdjacent(f.pins, block, offsets, 2);
    ASSERT_TRUE(views);
    EXPECT_EQ(3u, (*views)[0].size());
    EXPECT_EQ(5u, (*views)[1].size());
    for (uint32_t i = 0; i < 3; ++i) EXPECT_EQ(f.expected(chunk - 3 + i), (*views)[0][i]);
    for (uint32_t i = 0; i < 5; ++i) EXPECT_EQ(f.expected(chunk + i), (*views)[1][i]);
    Item different, gap, wrongKind, wrongExtent;
    auto otherFile = different.openAndBindAdjacent(f.pins, block, f.range(chunk, 5), 2);
    ASSERT_FALSE(otherFile);
    EXPECT_EQ(Item::AdjacentDecline::SKIPPED, otherFile.error());
    auto nonadjacent = gap.openAndBindAdjacent(f.pins, block, file.range(chunk + 1, 5, PartKind::TERM_OFFSETS), 2);
    ASSERT_FALSE(nonadjacent);
    EXPECT_EQ(Item::AdjacentDecline::SKIPPED, nonadjacent.error());
    EXPECT_THROW((void)wrongKind.openAndBindAdjacent(f.pins, block, file.range(chunk, 5, PartKind::TERM_BLOCKS), 2),
                 std::invalid_argument);
    EXPECT_THROW((void)wrongExtent.openAndBindAdjacent(f.pins, file.range(chunk - 3, 4, PartKind::TERM_BLOCKS),
                                                 file.range(chunk + 1, 5, PartKind::TERM_OFFSETS), 2),
                 std::invalid_argument);
    EXPECT_THROW(file.range(chunk, f.file->size(), PartKind::TERM_OFFSETS), std::out_of_range);
  }
}

TEST(ItemReadTest, RefusedCheckoutLeavesOrdinaryPinsAvailable) {
  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto metadata = std::make_shared<StorageMemory>(budget);
  cache::CacheOptions options;
  options.headroom = false;
  options.evict = true;
  options.chunkBytes = chunk;
  options.reclaimReserveBytes = 0;
  auto cache = std::make_shared<cache::RangeCache>(options, std::make_shared<StorageAllocationAccount>(metadata));
  auto bytes = std::make_shared<char[]>(2 * chunk);
  bytes[0] = 'a';
  bytes[chunk] = 'b';
  auto source = std::make_shared<RAMReadSource>(bytes, 2 * chunk, ReadIdentity{"test", "item", "file", "1"});
  CachedInputFile file(cache, source, nullptr);
  auto part = ReadPart::wholeFile(file, PartKind::TERM_BLOCKS);
  auto target = part.subrange(chunk, 1);
  {
    ReadScope warm(ReadRole::OPERATION, {});
    ASSERT_EQ('b', warm.pin(target)[0]);
  }
  ReadScope scope(ReadRole::REQUEST, std::make_shared<Entitlement>());
  ReadScopeAccess pins(scope);
  ASSERT_EQ('a', scope.pin(part.subrange(0, 1))[0]);
  auto before = cache->stats();
  ASSERT_EQ(1u, before.ledgerNodes);
  ASSERT_EQ(1u, cache->ledgerNodes(*pins.owner(file).ledger));
  auto reserve = StorageCharge(metadata, budget - metadata->bytes());
  ReadScopeAccess::ItemRead item(pins, file);
  EXPECT_FALSE(item);
  ReadScopeAccess::ItemRead adjacent;
  auto views = adjacent.openAndBindAdjacent(pins, target, part.subrange(chunk + 1, 0), 1);
  ASSERT_FALSE(views);
  EXPECT_EQ(ReadScopeAccess::ItemRead::AdjacentDecline::SKIPPED, views.error());
  auto declined = cache->stats();
  EXPECT_EQ(before.admissionAttempts, declined.admissionAttempts);
  EXPECT_EQ(before.discardedChunks, declined.discardedChunks);
  const char* data = item.tryBindScratch(part, chunk, 1, [&] { return scope.pin(target).data(); });
  ASSERT_NE(nullptr, data);
  EXPECT_EQ('b', *data);
  EXPECT_EQ(before.fetches, cache->stats().fetches);
}

TEST(ItemReadTest, ExhaustedCheckoutCannotPublishSlackAcrossTwoChunks) {
  constexpr uint64_t physical = cache::kResidentReadBytes;
  constexpr uint64_t budget = 8 * 1024 * 1024;
  auto metadata = std::make_shared<StorageMemory>(budget);
  cache::CacheOptions options;
  options.headroom = false;
  options.chunkBytes = physical;
  options.reclaimReserveBytes = 0;
  auto cache = std::make_shared<cache::RangeCache>(options, std::make_shared<StorageAllocationAccount>(metadata));
  auto bytes = std::make_shared<char[]>(3 * physical);
  auto account = std::make_shared<Entitlement>();
  auto source = std::make_shared<RAMReadSource>(bytes, 3 * physical, ReadIdentity{"test", "item", "record", "1"});
  CachedInputFile file(cache, source, nullptr);
  ReadPart part = ReadPart::wholeFile(file, PartKind::COLUMN_INDEX);
  auto crossing = part.subrange(2 * physical - 32, 32);
  ASSERT_FALSE(ReadScopeAccess::ItemRead::fitsSlot(crossing));
  ReadScope request(ReadRole::REQUEST, account);
  ReadScopeAccess pins(request);
  request.pin(part.subrange(0, 1));
  {
    ReadScope warm(ReadRole::OPERATION, {});
    warm.pin(crossing);
  }
  StorageCharge reserve(metadata, budget - metadata->bytes());
  std::vector<std::unique_ptr<ReadScopeAccess::ItemRead>> loans;
  for (;;) {
    auto loan = std::make_unique<ReadScopeAccess::ItemRead>(pins, file, 1);
    if (!*loan) break;
    loans.push_back(std::move(loan));
  }
  auto handle = cache->open(source->identity(), source->size(), source, {});
  auto& image = *cache::pinFile(*handle);
  {
    ReadScopeAccess::ScopedPin active;
    ASSERT_TRUE(active.tryPin(pins, part.subrange(physical, 32)));
    cache::ResidentBorrow crossingBorrow;
    // The host slot path cannot publish this record even though both chunks are resident.
    auto result = crossingBorrow.tryBind(*pins.owner(file).pin, image, crossing.extent(), true);
    ASSERT_FALSE(result);
    EXPECT_EQ(cache::ResidentBorrow::Decline::NEEDS_CHARGE, result.error());
    EXPECT_EQ(physical, cache->reclaim(3 * physical, true));
    EXPECT_EQ(cache::RESIDENT, cache::stateAt(image.states, 1));
    EXPECT_EQ(cache::ABSENT, cache::stateAt(image.states, 2));
  }
  EXPECT_EQ(physical, cache->reclaim(3 * physical, true));
  EXPECT_EQ(cache::RESIDENT, cache::stateAt(image.states, 0));
}

TEST(ItemReadTest, AdjacentViewsShareOneRecord) {
  CacheImage f;
  f.warm();
  TypedDictionary file(f);
  auto blocks = file.range(chunk - 3, 3, PartKind::TERM_BLOCKS);
  auto offsets = file.range(chunk, 5, PartKind::TERM_OFFSETS);
  {
    ReadScopeAccess::ItemRead item;
    auto views = item.openAndBindAdjacent(f.pins, blocks, offsets, 2);
    ASSERT_TRUE(views);
    EXPECT_EQ(f.expected(chunk - 3), (*views)[0].front());
    EXPECT_EQ(f.expected(chunk + 4), (*views)[1].back());
    EXPECT_EQ(2 * chunk, f.cache->reclaim(4 * chunk, true));
    EXPECT_EQ(cache::RESIDENT, f.lane(0));
    EXPECT_EQ(cache::RESIDENT, f.lane(1));
  }
  EXPECT_EQ(2 * chunk, f.cache->reclaim(4 * chunk, true));

  f.warm(0, chunk - kReadViewSlack);
  auto empty = file.range(chunk, 0, PartKind::TERM_OFFSETS);
  ASSERT_EQ(cache::ABSENT, f.lane(1));
  ReadScopeAccess::ItemRead missed;
  auto miss = missed.openAndBindAdjacent(f.pins, blocks, empty, 2);
  ASSERT_FALSE(miss);
  EXPECT_EQ(ReadScopeAccess::ItemRead::AdjacentDecline::CHECKED_MISS, miss.error());
  EXPECT_EQ(chunk, f.cache->reclaim(4 * chunk, true));
  f.warm(0, chunk + 1);
  ReadScopeAccess::ItemRead covered;
  auto hit = covered.openAndBindAdjacent(f.pins, blocks, empty, 2);
  ASSERT_TRUE(hit);
  EXPECT_TRUE((*hit)[1].empty());
  EXPECT_EQ(f.expected(chunk), (*hit)[0].data()[3]);
}

TEST(ItemReadTest, AdjacentTailFitsOnOversizedFile) {
  constexpr uint64_t large = 1024 * 1024;
  CacheImage f(false, {}, 2, {}, large - 53, large);
  f.warm(large, 53);
  ReadScopeAccess::ItemRead exact(f.pins, *f.file, 1);
  EXPECT_FALSE(exact);
  auto first = f.range(large, 16);
  auto second = f.range(large + 16, 37);
  ASSERT_TRUE(ReadScopeAccess::ItemRead::fitsAdjacent(first, second, 1));
  EXPECT_FALSE(ReadScopeAccess::ItemRead::fitsAdjacent(f.range(0, large), f.range(large, 53), 2));
  ReadScopeAccess::ItemRead cover;
  auto views = cover.openAndBindAdjacent(f.pins, first, second, 1);
  ASSERT_TRUE(views);
  EXPECT_EQ(0u, f.cache->reclaim(large, true));
  ASSERT_EQ(cache::RESIDENT, f.lane(1));
  EXPECT_EQ(f.expected(large), (*views)[0].front());
  EXPECT_EQ(f.expected(large + 52), (*views)[1].back());
}

TEST(ItemReadTest, ThirtyTwoAdjacentHoldersProtectOneChunk) {
  CacheImage f;
  f.warm(0, 16);
  auto first = f.range(0, 3);
  auto second = f.range(3, 5);
  std::array<std::optional<ReadScopeAccess::ItemRead>, 32> holders;
  std::optional<std::array<ReadView, 2>> view;
  for (auto& holder : holders) {
    holder.emplace();
    auto result = holder->openAndBindAdjacent(f.pins, first, second, 1);
    ASSERT_TRUE(result);
    view = *result;
  }
  for (size_t i = 0; i + 1 < holders.size(); ++i) holders[i].reset();
  EXPECT_EQ(0u, f.cache->reclaim(chunk, true));
  ASSERT_EQ(cache::RESIDENT, f.lane(0));
  EXPECT_EQ(f.expected(7), (*view)[1].back());
  holders.back().reset();
  EXPECT_EQ(chunk, f.cache->reclaim(chunk, true));
  EXPECT_EQ(cache::ABSENT, f.lane(0));
}

TEST(ItemReadTest, ThrowingScratchCheckReleasesOnlyTheScratchSlot) {
  CacheImage f;
  f.warm();
  TypedDictionary file(f);
  auto blocks = ReadPart(file, 0, chunk, PartKind::TERM_BLOCKS);
  auto offsets = ReadPart(file, chunk, chunk, PartKind::TERM_OFFSETS);
  auto wrong = ReadPart(file, chunk, chunk, PartKind::TERM_BLOCKS);
  ReadScopeAccess::ItemRead item(f.pins, file);
  ASSERT_TRUE(item);
  auto* current = item.tryBindCurrent(blocks, 0, 1);
  ASSERT_NE(nullptr, current);
  ASSERT_NE(nullptr, item.tryBindScratch(offsets, 0, 1));
  EXPECT_THROW(item.tryBindScratch(wrong, 0, 1), std::invalid_argument);
  EXPECT_EQ(3 * chunk, f.cache->reclaim(4 * chunk, true));
  ASSERT_EQ(cache::RESIDENT, f.lane(0));
  EXPECT_EQ(cache::ABSENT, f.lane(1));
  EXPECT_EQ(nullptr, item.tryBindScratch(offsets, 0, 1));
  EXPECT_EQ(f.expected(0), *current);
}

TEST(ItemReadTest, ScratchReleaseKeepsCurrentAndLoan) {
  CacheImage f;
  f.warm(0, 2 * chunk - kReadViewSlack);
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  ReadScopeAccess::ItemRead item(f.pins, *f.file);
  auto* current = item.tryBindCurrent(part, 0, 1);
  ASSERT_NE(nullptr, current);
  ASSERT_NE(nullptr, item.tryBindScratch(part, chunk, 1));
  item.resetScratch();
  EXPECT_EQ(chunk, f.cache->reclaim(2 * chunk, true));
  ASSERT_EQ(cache::RESIDENT, f.lane(0));
  EXPECT_EQ(f.expected(0), *current);
  EXPECT_EQ(nullptr, item.tryBindScratch(part, chunk, 1));
  f.warm(chunk, 1);
  auto* again = item.tryBindScratch(part, chunk, 1);
  ASSERT_NE(nullptr, again);
  EXPECT_EQ(f.expected(chunk), *again);
}

TEST(ItemReadTest, OnlyAnEntitledRequestCanBorrowAFile) {
  CacheImage f;
  ReadScope unknown(ReadRole::REQUEST, {});
  ReadScopeAccess pins(unknown);
  ReadScopeAccess::ItemRead empty(pins, *f.file);
  EXPECT_FALSE(empty);
  EXPECT_STREQ("none", unknown.protection());
  for (auto role : {ReadRole::REQUEST, ReadRole::OPERATION, ReadRole::PERSISTENT}) {
    ReadScope scope(role, std::make_shared<Entitlement>(role != ReadRole::REQUEST));
    ReadScopeAccess pins(scope);
    ReadScopeAccess::ItemRead item(pins, *f.file);
    EXPECT_FALSE(item);
    EXPECT_STREQ("none", scope.protection());
  }
}

TEST(ItemReadTest, HeadroomProbeChecksTheSlackAndTheLogicalPart) {
  CacheImage f(true, {}, 2, {}, 3);
  f.warm(0, chunk - kReadViewSlack);
  TypedDictionary file(f);
  ReadScopeAccess::ItemRead probe(f.pins, file, 1);
  ASSERT_TRUE(probe);
  ReadPart blocks(file, 0, chunk, PartKind::TERM_BLOCKS);
  ASSERT_NE(nullptr, probe.tryBindScratch(blocks, chunk - kReadViewSlack - 1, 1));
  EXPECT_EQ(nullptr, probe.tryBindScratch(blocks, chunk - kReadViewSlack, 1));
  EXPECT_THROW(probe.tryBindScratch(blocks, chunk, 1), std::out_of_range);
  ReadPart wrong(file, 0, chunk, PartKind::TERM_OFFSETS);
  EXPECT_THROW(probe.tryBindScratch(wrong, 0, 1), std::invalid_argument);
  f.warm(chunk, f.file->size() - chunk);
  auto* crossing = probe.tryBindScratch(blocks, chunk - 1, 1);
  ASSERT_TRUE(crossing);
  EXPECT_EQ(f.expected(chunk - 1), *crossing);
  ReadPart tail(file, f.file->size() - 1, 1, PartKind::TERM_OFFSETS);
  auto* last = probe.tryBindScratch(tail, 0, 1);
  ASSERT_TRUE(last);
  EXPECT_EQ(f.expected(f.file->size() - 1), *last);
}

// A real RAM source whose two half-chunk operations can be completed separately.
class HalfChunkSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  ReadOp pending{};
  ReadDone done;
public:
  explicit HalfChunkSource(std::shared_ptr<ReadSource> source) : inner(std::move(source)) {}
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  Shape shape() const override { return {0, chunk / 2, 1}; }
  void read(std::span<const ReadOp> ops, ReadDone completion) noexcept override {
    assert(ops.size() == 1 && !done);
    pending = ops.front();
    done = std::move(completion);
  }
  uint64_t pendingOffset() const { return pending.offset; }
  void complete() {
    assert(done);
    auto op = pending;
    inner->read(std::span(&op, 1), std::exchange(done, {}));
  }
};

TEST(ItemReadTest, LoadingSlackDeclinesUntilPublication) {
  std::latch publishing(1), resume(1);
  bool gate = false;
  CacheImage f(false, [&](HookPoint point) {
    if (gate && point == HookPoint::FILL_PUBLISHING) {
      publishing.count_down();
      resume.wait();
    }
  });
  f.file.reset();
  f.cache->settle();
  auto source = std::make_shared<HalfChunkSource>(f.source);
  f.file = std::make_unique<CachedInputFile>(f.cache, source, nullptr);
  {
    ReadScope warm(ReadRole::OPERATION, {});
    ReadRound round(warm);
    auto slot = round.require(f.range(0));
    round.submit();
    source->complete();
    source->complete();
    round.wait();
    ASSERT_TRUE(round.ok(slot));
  }
  ReadScopeAccess::ItemRead read(f.pins, *f.file, 1);
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  ReadScope loader(ReadRole::OPERATION, {});
  ReadRound round(loader);
  auto slot = round.require(f.range(chunk));
  round.submit();
  EXPECT_EQ(cache::LOADING, f.lane(1));
  EXPECT_EQ(nullptr, read.tryBindScratch(part, chunk - 1, 1));

  EXPECT_EQ(chunk, source->pendingOffset());
  source->complete();
  EXPECT_EQ(chunk + chunk / 2, source->pendingOffset());
  EXPECT_EQ(cache::LOADING, f.lane(1));
  EXPECT_EQ(nullptr, read.tryBindScratch(part, chunk - 1, 1));

  gate = true;
  auto complete = std::thread([&] { source->complete(); });
  publishing.wait();
  EXPECT_EQ(cache::LOADING, f.lane(1));
  EXPECT_EQ(nullptr, read.tryBindScratch(part, chunk - 1, 1));
  resume.count_down();
  complete.join();
  round.wait();
  ASSERT_TRUE(round.ok(slot));
  auto* data = read.tryBindScratch(part, chunk - 1, 1);
  ASSERT_NE(nullptr, data);
  for (uint64_t i = 0; i <= kReadViewSlack; ++i) EXPECT_EQ(f.expected(chunk - 1 + i), data[i]);
}

TEST(ItemReadTest, AdjacentLimitsIncludeReadableSlack) {
  using Item = ReadScopeAccess::ItemRead;
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    CacheImage f(headroom, {}, boundChunks + 1);
    uint64_t cap = boundChunks * chunk;
    auto fits = f.range(0, cap - kReadViewSlack);
    auto empty = f.range(fits.extent().end(), 0);
    auto crosses = f.range(0, cap);
    auto crossedEnd = f.range(cap, 0);
    EXPECT_FALSE(Item::fitsAdjacent(fits, empty, boundChunks - 1));
    EXPECT_TRUE(Item::fitsAdjacent(fits, empty, boundChunks));
    EXPECT_FALSE(Item::fitsAdjacent(crosses, crossedEnd, boundChunks + 1));
    EXPECT_TRUE(Item::fitsAdjacent(empty, empty, 0));
    Item vetoed;
    auto veto = vetoed.openAndBindAdjacent(f.pins, crosses, crossedEnd, boundChunks + 1);
    ASSERT_FALSE(veto);
    EXPECT_EQ(Item::AdjacentDecline::SKIPPED, veto.error());
    EXPECT_STREQ("none", f.request.protection());
    f.warm(0, fits.extent().length());
    Item accepted;
    ASSERT_TRUE(accepted.openAndBindAdjacent(f.pins, fits, empty, boundChunks));
  }
}

TEST(ItemReadTest, ThrowingDecodeAndCancellationRelease) {
  CacheImage f;
  f.warm();
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  auto decode = [&] {
    ReadScopeAccess::ItemRead read(f.pins, *f.file, 1);
    auto* frame = read.tryBindScratch(part, 0, 16);
    if (!frame) throw std::logic_error("expected warm frame");
    StoredChunkDecompressor decompressor(std::pmr::get_default_resource());
    std::vector<char> scratch;
    field_parts::Stored format{};
    format.numChunks = 1;
    format.maxChunkBytes = 64;
    DecodedStoredChunk::decode({frame, 16}, {0, 0, 1}, format, nullptr, decompressor, scratch);
  };
  EXPECT_THROW(decode(), std::out_of_range);
  std::stop_source cancellation;
  auto readUntilCancelled = [&] {
    ReadScopeAccess::ItemRead read(f.pins, *f.file, 1);
    auto* frame = read.tryBindScratch(part, chunk - 1, 1);
    if (!frame) throw std::logic_error("expected warm frame");
    cancellation.request_stop();
    if (cancellation.stop_requested()) throw RequestError("request cancelled");
  };
  EXPECT_THROW(readUntilCancelled(), RequestError);
  EXPECT_EQ(4 * chunk, f.cache->reclaim(4 * chunk, true));
}

TEST(ItemReadTest, FailedDiscardIsNotReadable) {
  bool fail = true;
  CacheImage f(false, {}, 1, [&] { return fail; });
  f.warm();
  EXPECT_EQ(0u, f.cache->reclaim(chunk, true));
  EXPECT_EQ(cache::STALE, f.lane(0));
  ReadScopeAccess::ItemRead read(f.pins, *f.file, 1);
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  EXPECT_EQ(nullptr, read.tryBindScratch(part, 0, 1));
  fail = false;
  f.warm();
  EXPECT_NE(nullptr, read.tryBindScratch(part, 0, 1));
}

TEST(ItemReadTest, IdentityAndSizeMismatchThrowAtOpen) {
  static_assert(!std::is_copy_constructible_v<InputFile> && !std::is_move_constructible_v<InputFile>);
  static_assert(!std::is_copy_assignable_v<InputFile> && !std::is_move_assignable_v<InputFile>);
  for (bool headroom : {false, true}) {
    SCOPED_TRACE(headroom);
    CacheImage first(headroom), second;
    auto h = first.cache->open(first.source->identity(), first.source->size(), first.source, {});
    auto wrong = second.cache->open(second.source->identity(), second.source->size(), second.source, {});
    auto& image = *cache::pinFile(*h);
    auto* nodes = image.nodes;
    image.nodes = cache::pinFile(*wrong)->nodes;
    EXPECT_THROW(ReadScopeAccess::ItemRead(first.pins, *first.file), std::invalid_argument);
    image.nodes = nodes;
    ++image.size;
    EXPECT_THROW(ReadScopeAccess::ItemRead(first.pins, *first.file), std::invalid_argument);
    --image.size;
    first.warm();
    auto part = ReadPart::wholeFile(*first.file, PartKind::STORED);
    ReadScopeAccess::ItemRead read(first.pins, *first.file, 1);
    EXPECT_NE(nullptr, read.tryBindScratch(part, 0, 1));
    EXPECT_STREQ(headroom ? "headroom" : "recorded", first.request.protection());
  }
}

TEST(ItemReadTest, BothSidesOfHeadroomDrain) {
  CacheImage f(true);
  f.warm(0, 2 * chunk - kReadViewSlack);
  ReadScope newRequest(ReadRole::REQUEST, std::make_shared<Entitlement>());
  ReadScopeAccess newPins(newRequest);
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  std::optional<ReadScopeAccess::ItemRead> recording;
  {
    ReadScope oldRequest(ReadRole::REQUEST, std::make_shared<Entitlement>());
    ReadScopeAccess oldPins(oldRequest);
    ReadScopeAccess::ItemRead headroom(oldPins, *f.file, 1);
    EXPECT_NE(nullptr, headroom.tryBindScratch(part, 0, 1));
    EXPECT_EQ(0u, f.cache->reclaim(chunk, true));
    ASSERT_TRUE(f.cache->stats().draining);
    oldRequest.pin(f.range(2 * chunk)); // Materializes the ledger and moves the original ticket.
    EXPECT_NE(nullptr, headroom.tryBindScratch(part, chunk, 1));
    recording.emplace(newPins, *f.file, 1);
    EXPECT_NE(nullptr, recording->tryBindScratch(part, 0, 1));
    EXPECT_EQ(0u, f.cache->reclaim(chunk, true));
  }
  EXPECT_EQ(2 * chunk, f.cache->reclaim(4 * chunk, true));
  EXPECT_EQ(cache::RESIDENT, f.lane(0));
  recording.reset();
  EXPECT_EQ(chunk, f.cache->reclaim(chunk, true));
}

TEST(ItemReadTest, StressAgainstDirect) {
  constexpr uint32_t chunks = 12;
  CacheImage f(false, {}, chunks);
  auto bytes = RAMInputFile::allocate(chunks * chunk);
  for (uint32_t i = 0; i < chunks * chunk; ++i) bytes[i] = f.expected(i);
  RAMInputFile direct(std::move(bytes), chunks * chunk);
  ReadScope noCache(ReadRole::OPERATION, {});
  auto expected = noCache.pin(ReadPart::wholeFile(direct, PartKind::STORED).whole());
  f.warm();
  auto part = ReadPart::wholeFile(*f.file, PartKind::STORED);
  std::latch start(7);
  std::atomic<uint32_t> failures = 0, hits = 0;
  std::atomic<bool> done = false;
  std::vector<std::thread> readers;
  for (uint32_t t = 0; t < 6; ++t) {
    readers.emplace_back([&, t] {
      ReadScope request(ReadRole::REQUEST, std::make_shared<Entitlement>());
      ReadScopeAccess pins(request);
      ReadScopeAccess::ItemRead read(pins, *f.file, 1);
      start.arrive_and_wait();
      for (uint32_t i = 0; i < 1500; ++i) {
        uint64_t at = ((i * 73 + t * 3) % (chunks - 1) + 1) * chunk - 31;
        if (auto* view = read.tryBindScratch(part, at, 24)) {
          if (memcmp(view, expected.data() + at, 24 + kReadViewSlack) != 0) ++failures;
          ++hits;
          read.resetScratch();
        } else {
          ReadScope refill(ReadRole::OPERATION, {});
          auto refilled = refill.pin(part.subrange(at, 24));
          if (memcmp(refilled.data(), expected.data() + at, 24 + kReadViewSlack) != 0) ++failures;
        }
      }
    });
  }
  auto reclaimer = std::thread([&] {
    start.arrive_and_wait();
    while (!done.load()) f.cache->reclaim(2 * chunk, true);
  });
  for (auto& reader : readers) reader.join();
  // The readers can be through before the reclaimer had its turn.
  EXPECT_TRUE(waitForCache([&] { return f.cache->stats().discardedChunks > 0; }));
  done.store(true);
  reclaimer.join();
  EXPECT_EQ(0u, failures.load());
  EXPECT_GT(hits.load(), 0u);
}

} // namespace
} // namespace luxir::test
