// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/VerifiedDirectory.h"
#include "plugins/example/CountingStorage.h"
#include "test/GatedStorage.h"
#include "test/LuxirTest.h"
#include "test/StrictStorage.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {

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
    auto hold = file->acquire({0, file->size()});
    EXPECT_EQ(bytes, std::string_view(hold.bytes()));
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
    EXPECT_EQ(std::optional(std::string("original")), verified.readAll("f"));
    ASSERT_TRUE(dir->deleteFile("f"));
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
  EXPECT_EQ(2u, counters->fileStats("large").acquires);
  EXPECT_EQ(bytes.size(), counters->fileStats("large").acquiredBytes);
  EXPECT_EQ(0u, counters->liveStats().holds);
  ASSERT_TRUE(dir->deleteFile("large"));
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
