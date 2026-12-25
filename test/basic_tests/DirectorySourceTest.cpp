// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "luxir/store/ReadAdvice.h"
#include <future>
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/VerifiedDirectory.h"
#include "plugins/example/CountingStorage.h"
#include "test/GatedStorage.h"
#include "test/LuxirTest.h"
#include "test/ReadSources.h"
#include "test/CacheTestUtils.h"
#include "test/ReferenceCacheCore.h"
#include "test/StrictStorage.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

constexpr uint64_t copyWidth = 8 << 20;

void put(Directory& dir, std::string_view name, std::string_view bytes) {
  auto file = dir.createFile(name, {.expectedSize = bytes.size()});
  OutputStream out(file.get());
  out.write(bytes.data(), bytes.size());
  out.close();
  dir.finishFile(*file);
}

std::string read(ReadSource& source) {
  std::string bytes(source.size(), '\0');
  ReadOp op{0, bytes.size(), bytes.data()};
  std::promise<std::exception_ptr> completion;
  auto result = completion.get_future();
  source.read(std::span(&op, 1), [&](size_t, std::exception_ptr error) noexcept { completion.set_value(error); });
  if (auto error = result.get()) std::rethrow_exception(error);
  return bytes;
}

class DirectoryVerifiedCopyTest : public ::testing::Test {
protected:
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-copy-" + newUuid());
  FSDirectory fs;
  std::shared_ptr<ReadContext> context = std::make_shared<ReadContext>();

  DirectoryVerifiedCopyTest() : fs(path / "files", path, std::make_shared<FSDirectory::ParentSync>(), path / "tmp") {}
  void TearDown() override { std::filesystem::remove_all(path); }

  static FileDescriptor descriptor(std::string_view bytes) {
    return {"source", bytes.size(), XXH3_64bits(bytes.data(), bytes.size())};
  }
};

TEST_F(DirectoryVerifiedCopyTest, LocalSourcesKeepTheirVersionAndReadExactRanges) {
  RAMDir ram;
  for (Directory* dir : {static_cast<Directory*>(&ram), static_cast<Directory*>(&fs)}) {
    for (uint64_t size : {(uint64_t)0, copyWidth - 1, copyWidth, copyWidth + 1, 2 * copyWidth, 4 * copyWidth + 1}) {
      SCOPED_TRACE(size);
      std::string bytes(size, 'r');
      for (uint64_t i = 0; i < size; i += copyWidth) bytes[i] = 'a' + (char)(i / copyWidth);
      auto expected = descriptor(bytes);
      put(*dir, expected.name, bytes);
      auto held = dir->openSource(expected.name);
      ASSERT_TRUE(held);
      ASSERT_TRUE(dir->deleteFile(expected.name));
      auto source = std::make_shared<CountingReadSource>(std::move(held));
      CopyStats stats;
      RAMDir dest;
      auto grant = Directory::copyGrant(*source, UINT64_MAX);
      if (!size) {
        EXPECT_EQ(File::NORMAL_WRITE_BUFFER, grant);
        EXPECT_EQ(0u, Directory::copyGrant(*source, grant - 1));
      }
      EXPECT_TRUE(dest.copyFile(source, expected, "copy", context, grant, stats).matches(expected));
      EXPECT_EQ(std::optional(bytes), dest.readAll("copy"));
      auto trace = source->snapshot();
      uint64_t ranges = (size + copyWidth - 1) / copyWidth;
      ASSERT_EQ(ranges, trace.calls);
      ASSERT_EQ(ranges, trace.submissions.size());
      EXPECT_EQ(ranges, stats.ranges);
      EXPECT_EQ(size, stats.readBytes);
      EXPECT_EQ(1u, stats.files);
      EXPECT_EQ(0u, stats.mismatches);
      for (uint64_t i = 0; i < ranges; ++i) {
        auto& op = trace.submissions[i];
        EXPECT_EQ(i * copyWidth, op.offset);
        EXPECT_EQ(std::min(copyWidth, size - op.offset), op.length);
        EXPECT_EQ(context.get(), op.context);
        EXPECT_FALSE(op.advisory);
        EXPECT_FALSE(op.metadata);
      }
    }
  }
}

TEST_F(DirectoryVerifiedCopyTest, GrantReducesDepthBeforeWidth) {
  std::string bytes(2 * copyWidth + 1, 'r');
  auto expected = descriptor(bytes);
  put(fs, expected.name, bytes);
  auto held = fs.openSource(expected.name);
  ASSERT_TRUE(held);
  ASSERT_GE(held->shape().concurrency, 3u);
  uint64_t queued = held->shape().queuedBytes;
  constexpr uint64_t fixed = File::NORMAL_WRITE_BUFFER;
  EXPECT_EQ(fixed + 3 * (copyWidth + queued), Directory::copyGrant(*held, UINT64_MAX));
  for (uint64_t width : {copyWidth, copyWidth / 2, (uint64_t)(64 << 10)}) {
    uint64_t available = fixed + (width == copyWidth ? 2 : 1) * (width + queued);
    auto source = std::make_shared<CountingReadSource>(held);
    CopyStats stats;
    RAMDir dest;
    EXPECT_EQ(available, Directory::copyGrant(*source, available));
    EXPECT_TRUE(dest.copyFile(source, expected, "copy", context, available, stats).matches(expected));
    EXPECT_EQ((bytes.size() + width - 1) / width, stats.ranges);
    EXPECT_EQ(width, source->snapshot().submissions.front().length);
  }
  uint64_t tooSmall = fixed + queued + (64 << 10) - 1;
  EXPECT_EQ(0u, Directory::copyGrant(*held, tooSmall));
  auto source = std::make_shared<CountingReadSource>(held);
  CopyStats stats;
  RAMDir dest;
  EXPECT_THROW(dest.copyFile(source, expected, "copy", context, tooSmall, stats), ResourceExhaustedError);
  EXPECT_EQ(0u, source->snapshot().calls);
  EXPECT_FALSE(dest.openFile("copy"));
}

TEST_F(DirectoryVerifiedCopyTest, InlineRefusalDrainsTheOtherSlot) {
  std::string bytes(2 * copyWidth + 1, 'r');
  auto expected = descriptor(bytes);
  put(fs, expected.name, bytes);
  auto gated = std::make_shared<GatedReadSource>(fs.openSource(expected.name));
  auto source = std::make_shared<CountingReadSource>(gated);
  auto grant = File::NORMAL_WRITE_BUFFER + 2 * (copyWidth + source->shape().queuedBytes);
  RAMDir dest;
  CopyStats stats;
  auto result = std::async(std::launch::async, [&] { return dest.copyFile(source, expected, "copy", context, grant, stats); });
  auto drain = scope_guard([&] {
    gated->setEnqueueLimit(0);
    for (auto ticket : gated->pending()) gated->complete(ticket);
  });
  ASSERT_TRUE(waitForCache([&] { return gated->pending().size() == 2; }));
  auto tickets = gated->pending();
  gated->setEnqueueLimit(0);
  gated->complete(tickets.front());
  ASSERT_TRUE(waitForCache([&] { return source->snapshot().calls == 3; }));
  EXPECT_EQ(std::future_status::timeout, result.wait_for(0s));
  gated->complete(tickets.back());
  try {
    result.get();
    ADD_FAILURE() << "inline refusal succeeded";
  } catch (const std::system_error& e) {
    EXPECT_EQ(std::errc::resource_unavailable_try_again, e.code());
  }
  EXPECT_EQ(3u, stats.ranges);
  EXPECT_EQ(2 * copyWidth, stats.readBytes);
  EXPECT_EQ(0u, stats.files);
  EXPECT_FALSE(dest.openFile("copy"));
}

TEST_F(DirectoryVerifiedCopyTest, MismatchAndCollisionKeepTheDestinationIntact) {
  RAMDir ram;
  auto expected = descriptor("source bytes");
  put(ram, expected.name, "source bytes");
  auto source = ram.openSource(expected.name);
  auto grant = Directory::copyGrant(*source, UINT64_MAX);
  CopyStats stats;
  for (auto wrong : {FileDescriptor{expected.name, expected.size + 1, expected.xxh3},
                     FileDescriptor{expected.name, expected.size, 0}}) {
    try {
      fs.copyFile(source, wrong, "copy", context, grant, stats);
      ADD_FAILURE() << "copy with the wrong descriptor succeeded";
    } catch (const FileIOException& e) {
      EXPECT_EQ("copy_mismatch", e.code);
    }
    EXPECT_FALSE(fs.openFile("copy"));
  }
  EXPECT_EQ(2u, stats.mismatches);
  EXPECT_EQ(1u, stats.ranges);
  EXPECT_EQ(expected.size, stats.readBytes);
  put(fs, "copy", "winner");
  EXPECT_THROW(fs.copyFile(source, expected, "copy", context, grant, stats), FileIOException);
  EXPECT_EQ(std::optional<std::string>("winner"), fs.readAll("copy"));
  EXPECT_EQ(0u, stats.files);
  EXPECT_EQ(2u, stats.ranges);
  EXPECT_EQ(2 * expected.size, stats.readBytes);
  EXPECT_TRUE(std::filesystem::is_empty(path / "tmp"));
}

// Instrument the real engine's operation entitlement without changing its reads or ledgers.
class CopyCore final : public cache::CacheCore {
  class Allocations final : public AllocationAccount {
  public:
    bool tryReserve(uint64_t) noexcept override { return true; }
    void release(uint64_t) noexcept override {}
  };
  class Pins final : public PinAccount {
  public:
    std::atomic<uint64_t> bytes = 0;
    std::atomic<uint64_t> peak = 0;
    void charge(uint64_t n) override {
      auto total = bytes.fetch_add(n) + n;
      peak.store(std::max(peak.load(), total));
    }
    void release(uint64_t n) noexcept override { bytes -= n; }
  };
public:
  static constexpr uint64_t CHUNK = 64 << 10;
  std::shared_ptr<AllocationAccount> allocations = std::make_shared<Allocations>();
  std::shared_ptr<Pins> pins = std::make_shared<Pins>();
  std::shared_ptr<cache::CacheCore> inner = makeReferenceCacheCore(32 << 20, CHUNK, allocations);
  uint64_t scopes = 0;

  std::shared_ptr<cache::FileState> open(const ReadIdentity& identity, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    return inner->open(identity, size, std::move(source), std::move(account));
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount>,
      std::shared_ptr<cache::Ledger> parent = {}) override {
    EXPECT_EQ(ReadRole::OPERATION, role);
    if (!parent) {
      EXPECT_EQ(0u, pins->bytes.load()); // The preceding chunk's scope must already have released its pins.
      ++scopes;
    }
    return inner->createLedger(role, pins, std::move(parent));
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file, ReadExtent extent, PartKind kind) override {
    return inner->tryPin(ledger, file, extent, kind);
  }
  cache::SubmitResult submit(cache::Ledger& round, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, std::span<cache::CacheResult> results, RequestControl* caller,
      const ReadContextPtr& context) noexcept override {
    return inner->submit(round, required, advisory, results, caller, context);
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { inner->adopt(parent, round); }
  void release(cache::Ledger& ledger) noexcept override { inner->release(ledger); }
  void finishedReading(cache::FileState& file, ReadExtent extent) noexcept override { inner->finishedReading(file, extent); }
};

class CopyDirectory final : public DelegatingDirectory {
  std::shared_ptr<CopyCore> core;
public:
  std::shared_ptr<CountingReadSource> lastSource;
  CopyDirectory(std::shared_ptr<Directory> dir, std::shared_ptr<CopyCore> core)
      : DelegatingDirectory(std::move(dir)), core(std::move(core)) {}
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return {};
    lastSource = std::make_shared<CountingReadSource>(std::move(source));
    return std::make_shared<InputFile>(core, lastSource, core->allocations);
  }
};

class DirectorySourceTest : public LuxirTest, public testing::WithParamInterface<int> {
protected:
  std::filesystem::path path;
  std::unique_ptr<DirectoryFactory> factory;
  std::shared_ptr<Directory> dir;
  static constexpr auto root = StorageRoot::AUTHORITATIVE;
  static constexpr std::string_view incarnation = "t/test/i/first";

  void SetUp() override {
    if (GetParam() == 0) {
      factory = std::make_unique<RAMDirFactory>();
    } else {
      std::string name = (std::filesystem::temp_directory_path() / "luxir-directory-source-XXXXXX").string();
      ASSERT_NE(nullptr, ::mkdtemp(name.data()));
      path = name;
      factory = std::make_unique<FSDirFactory>(path, false,
          GetParam() == 1 ? FSDirFactory::Mode::EXCLUSIVE : FSDirFactory::Mode::SHARED, "test-node");
    }
    dir = factory->directory(root, incarnation);
  }
  void TearDown() override {
    dir.reset();
    factory.reset();
    if (!path.empty()) std::filesystem::remove_all(path);
  }
};

TEST_P(DirectorySourceTest, WrappersPreserveBytesIdentityAndHeldVersion) {
  std::string bytes("old\0bytes", 9);
  put(*dir, "f", bytes);
  put(*dir, "empty", "");
  auto expected = dir->openSource("f")->identity();
  EXPECT_EQ(GetParam() == 0 ? "ram" : GetParam() == 1 ? "fs" : "shared_fs", expected.backend);
  EXPECT_EQ(incarnation, expected.incarnation);
  EXPECT_EQ(expected, factory->directory(root, incarnation)->openSource("f")->identity());

  auto counts = std::make_shared<example::StorageCounters>();
  auto strict = std::make_shared<StrictStorageCounters>();
  std::vector<std::shared_ptr<Directory>> views = {dir,
      std::make_shared<DelegatingDirectory>(dir), std::make_shared<ReadOnlyDirectory>(dir, "test"),
      std::make_shared<CheckedDirectory>(dir, CheckedDirMode::THROW),
      std::make_shared<StrictDirectory>(dir, strict), std::make_shared<GatedDirectory>(dir, 0, 5s),
      std::make_shared<example::CountingDirectory>(dir, counts, "test")};
  std::vector<std::shared_ptr<ReadSource>> held;
  for (auto& view : views) {
    auto source = view->openSource("f", {.expectSynced = true, .size = bytes.size()});
    ASSERT_TRUE(source);
    EXPECT_EQ(expected, source->identity());
    EXPECT_EQ(bytes, read(*source));
    auto file = view->openFile("f", {.expectSynced = true});
    OperationReadScope reads;
    auto image = reads.scope.pin(ReadPart::wholeFile(*file, PartKind::CONTROL).whole());
    EXPECT_EQ(bytes, std::string_view(image));
    EXPECT_EQ(std::optional(bytes), view->readAll("f"));
    EXPECT_EQ(std::optional(std::string()), view->readAll("empty"));
    EXPECT_EQ("", read(*view->openSource("empty")));
    EXPECT_FALSE(view->openSource("missing"));
    EXPECT_FALSE(view->readAll("missing"));
    EXPECT_THROW(view->openSource("f", {.size = bytes.size() + 1}), FileIOException);
    held.push_back(std::move(source));
  }
  EXPECT_EQ(8u, counts->count("open", "test"));
  // Identical replacement bytes must still get a new immutable version.
  ASSERT_TRUE(dir->publishFile("f", std::as_bytes(std::span(bytes)), Directory::PublishMode::REPLACE));
  EXPECT_NE(expected, dir->openSource("f")->identity());
  ASSERT_TRUE(dir->deleteFile("f"));
  for (auto& source : held) {
    EXPECT_EQ(expected, source->identity());
    EXPECT_EQ(bytes, read(*source));
  }
  for (auto& view : views) EXPECT_FALSE(view->readAll("f"));
}

TEST_P(DirectorySourceTest, CheckedOpenOptionsReachBothPaths) {
  auto checked = std::make_shared<CheckedDirectory>(dir, CheckedDirMode::THROW);
  put(*checked, "f", "unsynced");
  auto counts = std::make_shared<example::StorageCounters>();
  std::vector<std::shared_ptr<Directory>> views = {checked, std::make_shared<DelegatingDirectory>(checked),
      std::make_shared<ReadOnlyDirectory>(checked, "test"),
      std::make_shared<StrictDirectory>(checked, std::make_shared<StrictStorageCounters>()),
      std::make_shared<GatedDirectory>(checked, 0, 5s),
      std::make_shared<example::CountingDirectory>(checked, counts, "test")};
  for (auto& view : views) {
    EXPECT_THROW(view->openFile("f", {.expectSynced = true}), std::runtime_error);
    EXPECT_THROW(view->openSource("f", {.expectSynced = true}), std::runtime_error);
    EXPECT_THROW(view->readAll("f", {.expectSynced = true}), std::runtime_error);
    EXPECT_EQ("unsynced", read(*view->openSource("f")));
  }
  auto checksum = checked->checksum("f");
  FileDescriptor descriptor{"f", checksum->size, checksum->xxh3};
  FileVerification verification;
  verification.open(*checked, std::span(&descriptor, 1), true, {});
  verification.run();
  VerifiedDirectory verified(*checked, verification);
  EXPECT_THROW(verified.openFile("f", {.expectSynced = true}), std::runtime_error);
  EXPECT_THROW(verified.openSource("f", {.expectSynced = true}), std::runtime_error);
  EXPECT_EQ("unsynced", read(*verified.openSource("f")));
  std::array<std::string, 1> names = {"f"};
  checked->sync(names);
  for (auto& view : views) {
    EXPECT_TRUE(view->openFile("f", {.expectSynced = true}));
    EXPECT_EQ("unsynced", read(*view->openSource("f", {.expectSynced = true})));
  }
  EXPECT_EQ("unsynced", read(*verified.openSource("f", {.expectSynced = true})));
}

TEST_P(DirectorySourceTest, VerifiedSourcesUseTheCheckedHandleAfterReplaceAndUnlink) {
  put(*dir, "f", "original");
  auto original = dir->openSource("f")->identity();
  auto checksum = dir->checksum("f");
  FileDescriptor descriptor{"f", checksum->size, checksum->xxh3};
  std::shared_ptr<ReadSource> retained;
  {
    // Strict's checksum wrapper must hand off the delegate's verified source too.
    StrictDirectory strict(dir, std::make_shared<StrictStorageCounters>());
    FileVerification verification;
    verification.open(strict, std::span(&descriptor, 1), true, {});
    auto replacement = std::string_view("replaced");
    ASSERT_TRUE(dir->publishFile("f", std::as_bytes(std::span(replacement)), Directory::PublishMode::REPLACE));
    EXPECT_EQ(replacement, read(*dir->openSource("f")));
    verification.run();
    VerifiedDirectory verified(strict, verification);
    retained = verified.openSource("f");
    EXPECT_THROW(verified.openSource("f", {.size = descriptor.size + 1}), FileIOException);
    EXPECT_EQ(original, retained->identity());
    auto file = verified.openFile("f");
    OperationReadScope reads;
    auto part = ReadPart::wholeFile(*file, PartKind::CONTROL);
    EXPECT_EQ("original", std::string_view(reads.scope.pin(part.whole())));
    ASSERT_TRUE(dir->deleteFile("f"));
    EXPECT_EQ("original", std::string_view(reads.scope.pin(part.whole())));
    EXPECT_EQ(original, verified.openSource("f")->identity());
    EXPECT_EQ("original", read(*verified.openSource("f")));
    put(*dir, "other", "unchecked");
    EXPECT_EQ(dir->openSource("other")->identity(), verified.openSource("other")->identity());
    EXPECT_EQ("unchecked", read(*verified.openSource("other")));
    EXPECT_FALSE(verified.openSource("missing"));
  }
  EXPECT_EQ("original", read(*retained));
}

TEST_P(DirectorySourceTest, ChecksumHandoffSurvivesDirectFallbackAndReaderDestruction) {
  put(*dir, "f", "unaligned tail");
  auto identity = dir->openSource("f")->identity();
  auto checksum = dir->openChecksum("f", true);
  auto source = checksum->source();
  ASSERT_TRUE(dir->deleteFile("f"));
  // This unaligned source read may switch a direct descriptor to buffered I/O.
  EXPECT_EQ("unaligned tail", read(*source));
  EXPECT_EQ(identity, checksum->source()->identity());
  auto checked = checksum->checksum();
  EXPECT_EQ(14u, checked.size);
  EXPECT_EQ(XXH3_64bits("unaligned tail", 14), checked.xxh3);
  checksum.reset();
  EXPECT_EQ("unaligned tail", read(*source));
}

TEST_P(DirectorySourceTest, ReadAllCopiesThroughTheSelectedImageInBoundedChunks) {
  std::string bytes(Directory::kCopyChunk + 31, 'x');
  bytes.back() = '\0';
  put(*dir, "large", bytes);
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory strict(dir, counters, StrictWholeFiles::DENY);
  EXPECT_EQ(std::optional(bytes), strict.readAll("large"));
  EXPECT_EQ(2u, counters->fileStats("large").checks);
  ASSERT_TRUE(dir->deleteFile("large"));
}

TEST_P(DirectorySourceTest, CopyPinsReleasePerChunkAndLeaveOwnedBytes) {
  std::string bytes(2 * Directory::kCopyChunk + 31, 'x');
  bytes[Directory::kCopyChunk - 1] = 'y';
  bytes.back() = '\0';
  put(*dir, "large", bytes);
  for (bool copy : {false, true}) {
    auto core = std::make_shared<CopyCore>();
    CopyDirectory source(dir, core);
    auto held = source.openFile("large"); // Keep the image alive after both copying operations.
    auto counted = source.lastSource;
    ASSERT_FALSE(ReadAdvice::isDirect(*held));
    std::optional<std::string> owned;
    if (copy) {
      RAMDir dest;
      dest.copyFile(source, "large");
      owned = dest.readAll("large");
    } else owned = source.readAll("large");
    EXPECT_EQ(std::optional(bytes), owned);
    EXPECT_EQ(3u, core->scopes);
    EXPECT_EQ(bytes.size(), counted->snapshot().bytes);
    EXPECT_EQ(0u, core->pins->bytes.load());
    EXPECT_EQ(Directory::kCopyChunk + CopyCore::CHUNK, core->pins->peak.load()); // Protected slack enters the next chunk.
  }
}

TEST_P(DirectorySourceTest, PublishedBytesStayPairedWithTheirVersion) {
  EXPECT_FALSE(dir->readPublished("root"));
  auto first = dir->publishFile("root", {}, Directory::PublishMode::CREATE_ONLY);
  ASSERT_TRUE(first);
  std::map<Directory::PublicationVersion, std::string> versions = {{*first, ""}};
  auto reader = std::async(std::launch::async, [&] {
    std::vector<Directory::Publication> seen;
    for (int i = 0; i < 200; ++i) seen.push_back(dir->readPublished("root").value());
    return seen;
  });
  for (int i = 1; i <= 20; ++i) {
    std::string bytes(i * 103, (char)('a' + i));
    auto version = dir->publishFile("root", std::as_bytes(std::span(bytes)), Directory::PublishMode::REPLACE);
    ASSERT_TRUE(version);
    versions.emplace(*version, bytes);
  }
  for (const auto& publication : reader.get()) {
    ASSERT_TRUE(versions.contains(publication.version));
    EXPECT_EQ(versions.at(publication.version), publication.bytes);
  }
}

TEST_P(DirectorySourceTest, RootsAndIncarnationsAreDistinct) {
  put(*dir, "f", "bytes");
  auto first = dir->openSource("f")->identity();
  auto next = factory->directory(root, "t/test/i/second");
  next->linkFile(*dir, "f");
  auto second = next->openSource("f")->identity();
  EXPECT_EQ(first.backend, second.backend);
  EXPECT_EQ(first.nameSpace, second.nameSpace);
  EXPECT_NE(first.incarnation, second.incarnation);
  auto local = factory->directory(StorageRoot::NODE_PRIVATE, incarnation);
  local->linkFile(*dir, "f");
  EXPECT_NE(first.nameSpace, local->openSource("f")->identity().nameSpace);
}

INSTANTIATE_TEST_SUITE_P(Backends, DirectorySourceTest, testing::Values(0, 1, 2),
    [](const auto& info) { return info.param == 0 ? "RAM" : info.param == 1 ? "FS" : "SharedFS"; });

TEST(DirectorySourceRAMTest, SourcesRetainOneAllocationAndOneCharge) {
  auto memory = std::make_shared<StorageMemory>();
  RAMDir dir(memory);
  put(dir, "f", "bytes");
  EXPECT_EQ(5u, memory->bytes());
  auto source = dir.openSource("f");
  auto second = dir.openSource("f");
  EXPECT_EQ(5u, memory->bytes());
  EXPECT_EQ(source->identity(), second->identity());
  ASSERT_TRUE(dir.deleteFile("f"));
  EXPECT_EQ(5u, memory->bytes());
  EXPECT_EQ("bytes", read(*source));
  source.reset();
  EXPECT_EQ(5u, memory->bytes());
  second.reset();
  EXPECT_EQ(0u, memory->bytes());
  RAMDir other;
  put(dir, "f", "bytes");
  put(other, "f", "bytes");
  EXPECT_NE(dir.openSource("f")->identity().nameSpace, other.openSource("f")->identity().nameSpace);
}

TEST(DirectorySourceFSTest, StandaloneViewsKeepIdentityAfterMaterialization) {
  std::string path = (std::filesystem::temp_directory_path() / "luxir-source-view-XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  FSDirectory first(std::filesystem::path(path) / "new");
  put(first, "f", "bytes");
  FSDirectory reopened(std::filesystem::path(path) / "new");
  EXPECT_EQ(first.openSource("f")->identity(), reopened.openSource("f")->identity());
}

} // namespace
