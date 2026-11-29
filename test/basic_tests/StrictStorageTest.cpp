// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <thread>

#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/VerifiedDirectory.h"
#include "test/GatedStorage.h"
#include "test/LuxirTest.h"
#include "test/StrictStorage.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr std::string_view payload = "0123456789abcdefghijklmnopqrstuvwxyz";

FileDescriptor put(Directory& dir, std::string_view name, std::string_view bytes = payload) {
  auto file = dir.createFile(name);
  OutputStream out(file.get());
  out.writeBytes(bytes);
  out.close();
  dir.finishFile(*file);
  return file->descriptor();
}

std::string_view contents(ReadView view) { return std::string_view(view); }

} // namespace

TEST(StrictStorageTest, stableOverlappingViewsAndFileAlignment) {
  auto ram = std::make_shared<RAMDir>();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(ram, counters);
  put(dir, "data");
  auto file = dir.openFile("data");
  auto original = ram->openFile("data");
  OperationReadScope reads;
  ASSERT_NE(nullptr, file);
  EXPECT_FALSE(ReadAdvice::isDirect(*file));
  auto first = reads.scope.pin(ReadPart(*file, 3, 5, PartKind::DOCS).whole());
  auto second = reads.scope.pin(ReadPart(*file, 3, 5, PartKind::DOCS).whole());
  EXPECT_EQ("34567", contents(first));
  EXPECT_EQ(contents(first), contents(second));
  auto originalPart = reads.scope.pin(ReadPart(*original, 3, 5, PartKind::DOCS).whole());
  EXPECT_NE(originalPart.data(), first.data());
  EXPECT_EQ(first.data(), second.data());
  EXPECT_EQ(3u, (uintptr_t)first.data() % kReadViewAlign);
  EXPECT_EQ(first.data()[5 + kReadViewSlack - 1], second.data()[5 + kReadViewSlack - 1]);
  auto overlap = reads.scope.pin(ReadPart(*file, 4, 3, PartKind::DOCS).whole());
  EXPECT_EQ(first.data() + 1, overlap.data());
  overlap = {};
  EXPECT_THROW(reads.scope.pin(ReadPart(*file, 1, UINT64_MAX, PartKind::DOCS).whole()), std::out_of_range);
  auto whole = reads.scope.pin(ReadPart(*file, 0, file->size(), PartKind::DOCS).whole());
  EXPECT_EQ(payload, contents(whole));

  auto stats = counters->fileStats("data");
  EXPECT_EQ(4u, stats.checks);
  EXPECT_EQ(1u, stats.wholeFileAccesses);
  ASSERT_EQ(3u, stats.parts.size());
  EXPECT_TRUE(stats.parts.contains({3, 5}));
  EXPECT_TRUE(stats.parts.contains({0, payload.size()}));
  EXPECT_EQ(0u, counters->fileStats("missing").acquires);
  EXPECT_EQ(0u, stats.acquires);  // Typed reads never enter the bridge.
}

TEST(StrictStorageTest, slackStopsAtEof) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters);
  put(dir, "data");
  auto file = dir.openFile("data");
  OperationReadScope reads;
  ASSERT_NE(nullptr, file);
  for (size_t slack = 0; slack <= kReadViewSlack; ++slack) {
    size_t offset = file->size() - slack - 1;
    auto hold = reads.scope.pin(ReadPart(*file, offset, 1, PartKind::DOCS).whole());
    const char* data = hold.data();
    EXPECT_EQ(payload[offset], data[0]);
    EXPECT_EQ(offset % kReadViewAlign, (uintptr_t)data % kReadViewAlign);
    // Stable chunk-backed views cannot poison another view's prefix or independently randomize slack.
    // The non-evicting reference engine does not expose release poisoning; its pin accounts verify release.
    for (size_t i = 0; i <= slack; ++i) EXPECT_EQ(payload[offset + i], data[i]);
  }
  auto empty = reads.scope.pin(ReadPart(*file, file->size(), 0, PartKind::DOCS).whole());
  EXPECT_TRUE(empty.empty());
  EXPECT_EQ(nullptr, empty.data());
}


TEST(StrictStorageTest, deniesWholeBaseSegmentFiles) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters, StrictWholeFiles::DENY);
  auto key = Postings::segmentKey(1, 1);
  auto name = Postings::getIndexFileName(key, 0u);
  put(dir, name);
  auto file = dir.openFile(name);
  OperationReadScope reads;
  ASSERT_NE(nullptr, file);
  EXPECT_THROW(reads.scope.pin(ReadPart(*file, 0, file->size(), PartKind::DOCS).whole()), FileIOException);
  auto part = reads.scope.pin(ReadPart(*file, 0, 2, PartKind::DOCS).whole());
  EXPECT_EQ("01", contents(part));
  EXPECT_EQ(1u, counters->fileStats(name).wholeFileAccesses);
  EXPECT_EQ(1u, counters->fileStats(name).checks);

  for (const auto& allowed : {Manifest::name(1, 1), Postings::getLiveDocsFileName(key, 1, 1),
                             Postings::getSegmentOverlayFileName(1, "vec.title", 1, 0, 1, 1), name + ".tmp"}) {
    put(dir, allowed);
    auto other = dir.openFile(allowed);
    ASSERT_NE(nullptr, other);
    OperationReadScope allowedReads;
    auto whole = allowedReads.scope.pin(ReadPart(*other, 0, other->size(), PartKind::DOCS).whole());
    EXPECT_EQ(payload, contents(whole));
  }
}

TEST(StrictStorageTest, rejectsAPartAcquiredUnderBothClasses) {
  StrictDirectory dir(std::make_shared<RAMDir>(), std::make_shared<StrictStorageCounters>());
  put(dir, "data");
  auto file = dir.openFile("data");
  OperationReadScope reads;
  EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, 4, 8, PartKind::CATALOG).whole()));
  EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, 4, 8, PartKind::CATALOG).whole()));
  EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, 4, 9, PartKind::DOCS).whole()));
  EXPECT_THROW(reads.scope.pin(ReadPart(*file, 4, 8, PartKind::DOCS).whole()), std::logic_error);
}

// Reads no part makes count as whole-file reads: from offset 0 past the
// header, and to EOF outside file 0, whose catalog runs to EOF.
TEST(StrictStorageTest, deniesReadsNoSegmentPartMakes) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters, StrictWholeFiles::DENY);
  auto header = Postings::LUXIR_HEADER.size();
  for (uint32_t number : {0u, 1u}) {
    auto name = Postings::getIndexFileName(Postings::segmentKey(1, 1), number);
    put(dir, name);
    auto file = dir.openFile(name);
    OperationReadScope reads;
    auto size = file->size();
    EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, 0, header, PartKind::DOCS).whole()));
    EXPECT_THROW(reads.scope.pin(ReadPart(*file, 0, header + 1, PartKind::DOCS).whole()), FileIOException);
    EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, header, size - header - 1, PartKind::DOCS).whole()));
    if (number == 0) EXPECT_NO_THROW(reads.scope.pin(ReadPart(*file, header, size - header, PartKind::DOCS).whole()));
    else EXPECT_THROW(reads.scope.pin(ReadPart(*file, header, size - header, PartKind::DOCS).whole()), FileIOException);
  }
}

// File 0's catalog runs to EOF and can start right after the header, so in
// file 0 a read from the end of the header to EOF is one a part makes.
TEST(StrictStorageTest, catalogOnlyPrimaryOpensUnderDeny) {
  auto ram = std::make_shared<RAMDir>();
  std::vector<FileDescriptor> files;
  PostingsWriter writer(*ram, 1, 1, 0);
  writer.addField(SpaceOrdinal::ROOT, "f");
  ASSERT_TRUE(writer.finish(nullptr, &files));
  auto range = writer.catalogRange();
  ASSERT_EQ(Postings::LUXIR_HEADER.size(), range.offset);
  ASSERT_EQ(files[0].size, range.offset + range.length);
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(ram, counters, StrictWholeFiles::DENY);
  EXPECT_NO_THROW(SegmentCore::create(dir, 1, 1, SegmentCore::source(1, 1, range, 0, files)));
  EXPECT_EQ(0u, counters->fileStats(files[0].name).wholeFileAccesses);
}

// Bounded pin lifetimes are checked against the reference core in DirectorySourceTest.
TEST(StrictStorageTest, copyUsesScopesWithoutTheLegacyBridge) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory source(std::make_shared<RAMDir>(), counters);
  RAMDir dest;
  std::string bytes(Directory::kCopyChunk + 1, 'a');
  bytes[Directory::kCopyChunk - 1] = 'y';
  bytes.back() = 'z';
  put(source, "data", bytes);
  dest.copyFile(source, "data");
  EXPECT_EQ(std::optional(bytes), dest.readAll("data"));
  EXPECT_EQ(0u, counters->fileStats("data").acquires);
  EXPECT_EQ(0u, counters->liveStats().holds);
}

TEST(StrictStorageTest, wrapsVerifiedMappingAfterDirectoryCloses) {
  OperationReadScope reads;
  auto counters = std::make_shared<StrictStorageCounters>();
  std::shared_ptr<InputFile> file;
  {
    StrictDirectory dir(std::make_shared<RAMDir>(), counters);
    auto desc = put(dir, "data");
    FileVerification verification;
    verification.open(dir, std::span(&desc, 1), true, {});
    verification.run();
    VerifiedDirectory verified(dir, verification);
    ASSERT_TRUE(dir.deleteFile(desc.name));
    file = verified.openFile(desc.name);
  }
  ASSERT_NE(nullptr, file);
  EXPECT_FALSE(ReadAdvice::isDirect(*file));
  auto hold = reads.scope.pin(ReadPart(*file, 0, 2, PartKind::DOCS).whole());
  EXPECT_EQ("01", contents(hold));
  EXPECT_EQ(1u, counters->fileStats("data").checks);
}

TEST(StrictStorageTest, reuseCopiesWrappedRamFiles) {
  OperationReadScope reads;
  auto counters = std::make_shared<StrictStorageCounters>();
  auto ram = std::make_shared<RAMDir>();
  StrictDirectory source(std::make_shared<RAMDir>(), counters), dest(ram, counters);
  auto files = std::array{put(source, "data")};
  EXPECT_EQ(ram->capabilities() & ~Directory::HARD_LINK, dest.capabilities());
  ASSERT_EQ(std::vector<FileDescriptor>(files.begin(), files.end()), dest.reuseFiles(source, files, files));
  auto copied = ram->openFile("data");
  ASSERT_NE(nullptr, copied);
  auto hold = reads.scope.pin(ReadPart(*copied, 0, copied->size(), PartKind::DOCS).whole());
  EXPECT_EQ(payload, contents(hold));
  EXPECT_EQ(1u, counters->fileStats("data").wholeFileAccesses);
}

TEST(StrictStorageTest, ramLinkSharesFileFromWrappedSource) {
  auto ram = std::make_shared<RAMDir>();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory source(ram, counters);
  put(source, "data");
  RAMDir dest;
  dest.linkFile(source, "data");
  auto linked = dest.openFile("data");
  ASSERT_NE(nullptr, linked);
  EXPECT_EQ(ram->openFile("data"), linked);
  EXPECT_EQ(0u, counters->fileStats("data").acquires);
}

TEST(StrictStorageTest, roundIssuesTogetherAndRejectsInvalidPlansBeforeIssue) {
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(std::make_shared<RAMDir>(), counters);
  put(dir, "data");
  auto file = dir.openFile("data");
  OperationReadScope reads;
  size_t submissions = 0;
  counters->observeRounds([&](auto required) { ++submissions; EXPECT_EQ(2u, required.size()); });
  auto reset = scope_guard([&] { counters->observeRounds({}); });
  ReadRound round(reads.scope);
  auto first = round.require(ReadPart(*file, 3, 5, PartKind::DOCS).whole());
  auto second = round.require(ReadPart(*file, 20, 4, PartKind::CATALOG).whole());
  EXPECT_THROW(round.require(ReadPart(*file, 1, UINT64_MAX, PartKind::DOCS).whole()), std::out_of_range);
  EXPECT_EQ(0u, submissions);
  round.submit();
  round.wait();
  ASSERT_TRUE(round.ok(first)); ASSERT_TRUE(round.ok(second));
  EXPECT_EQ("34567", contents(round.view(first)));
  EXPECT_EQ("klmn", contents(round.view(second)));
  EXPECT_EQ(20u % kReadViewAlign, (uintptr_t)round.view(second).data() % kReadViewAlign);
  round.adopt();
  EXPECT_EQ(round.view(first).data(), reads.scope.pin(ReadPart(*file, 3, 5, PartKind::DOCS).whole()).data());
  EXPECT_EQ(1u, submissions);
  EXPECT_EQ(0u, counters->totalSubmissions());
}

TEST(StrictStorageTest, sourceGateDrainsSuccessfulAndFailedSlotsBeforeRoundDestruction) {
  auto ram = std::make_shared<RAMDir>();
  put(*ram, "a"); put(*ram, "b");
  auto gated = std::make_shared<GatedDirectory>(ram, 2, std::chrono::seconds(5));
  gated->failing.insert("b");
  StrictDirectory dir(gated, std::make_shared<StrictStorageCounters>());
  auto a = dir.openFile("a"), b = dir.openFile("b");
  OperationReadScope reads;
  {
    ReadRound round(reads.scope);
    auto first = round.require(ReadPart(*a, 0, 2, PartKind::CONTROL).whole());
    auto second = round.require(ReadPart(*b, 10, 1, PartKind::CONTROL).whole());
    round.submit();
    round.wait();
    ASSERT_TRUE(round.ok(first)); EXPECT_FALSE(round.ok(second));
    EXPECT_NE(nullptr, round.error(second));
    EXPECT_EQ("01", contents(round.view(first)));
    round.adopt();
  }
  EXPECT_FALSE(gated->gate->timedOut());
  EXPECT_EQ(2u, gated->gate->submissions());
  EXPECT_EQ(2u, gated->gate->deliveries());
  auto hit = reads.scope.tryPin(ReadPart(*a, 0, 2, PartKind::CONTROL).whole());
  ASSERT_TRUE(hit); EXPECT_EQ("01", contents(*hit));
}
