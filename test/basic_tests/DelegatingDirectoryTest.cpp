// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/store/OperationReadScope.h"
#include <filesystem>
#include <gtest/gtest.h>
#include <unistd.h>

#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/ScratchBytes.h"
#include "luxir/store/VerifiedDirectory.h"
#include "luxir/util/Uuid.h"

using namespace luxir;

namespace {

void put(Directory& dir, const std::string& name, const std::string& data) {
  auto file = dir.createFile(name);
  OutputStream out(file.get());
  out.write(data.data(), data.size());
  out.close();
  dir.finishFile(*file);
}

FileDescriptor describe(Directory& dir, const std::string& name) {
  auto check = dir.checksum(name);
  return {name, check->size, check->xxh3};
}

// A delegating directory that hides the hard link capability.
class NoLinkDirectory : public DelegatingDirectory {
public:
  using DelegatingDirectory::DelegatingDirectory;
  Capabilities capabilities() const override { return DelegatingDirectory::capabilities() & ~HARD_LINK; }
};

}  // namespace

TEST(DelegatingDirectoryTest, everyVirtualForwards) {
  auto ram = std::make_shared<RAMDir>();
  DelegatingDirectory dir(ram);
  put(dir, "a.bin", "hello");
  put(dir, "ab.bin", "world!");
  put(*ram, "direct.bin", "x");  // visible through the wrapper, and vice versa

  std::vector<Directory::FileInfo> listing;
  dir.listFiles(listing);
  ASSERT_EQ(3u, listing.size());
  EXPECT_EQ("a.bin", listing[0].name);
  EXPECT_EQ(5u, listing[0].size);
  dir.listPrefix("a", listing);  // appends
  ASSERT_EQ(5u, listing.size());
  EXPECT_EQ("a.bin", listing[3].name);
  EXPECT_EQ("ab.bin", listing[4].name);
  EXPECT_EQ(6u, listing[4].size);
  EXPECT_EQ(ram->openFile("a.bin"), dir.openFile("a.bin", {.expectSynced = true}));
  EXPECT_EQ(nullptr, dir.openFile("missing"));
  EXPECT_EQ(&*ram, &dir.underlying());

  // createFile with options reaches the delegate's overload (a sized RAM file).
  Directory::FileCreateOptions options;
  options.expectedSize = 3;
  auto sized = dir.createFile("sized.bin", options);
  OutputStream out(sized.get());
  out.write("abc", 3);
  out.close();
  dir.finishFile(*sized);
  EXPECT_EQ(3u, ram->openFile("sized.bin")->size());

  FileDescriptor desc = describe(dir, "a.bin");
  EXPECT_EQ(describe(*ram, "a.bin"), desc);
  EXPECT_NO_THROW(dir.expectSynced(std::span(&desc, 1)));
  EXPECT_EQ(ram->capabilities(), dir.capabilities());

  std::array<std::string, 1> names{"a.bin"};
  dir.sync(names);
  auto bytes = std::as_bytes(std::span("published", 9));
  auto version = dir.publishFile("a.bin", bytes, Directory::PublishMode::REPLACE);
  ASSERT_TRUE(version);
  auto published = dir.readPublished("a.bin");
  ASSERT_TRUE(published);
  EXPECT_EQ("published", published->bytes);
  EXPECT_EQ(*version, published->version);
  EXPECT_EQ(*version, ram->readPublished("a.bin")->version);
  EXPECT_FALSE(dir.readPublished("missing"));
  EXPECT_FALSE(dir.publishFile("a.bin", {}, Directory::PublishMode::CREATE_ONLY));
  EXPECT_TRUE(dir.publishFile("a.bin", bytes, Directory::PublishCondition::match(*version)));
  EXPECT_FALSE(dir.publishFile("a.bin", {}, Directory::PublishCondition::match(*version)));

  DelegatingDirectory other(std::make_shared<RAMDir>());
  other.linkFile(dir, "a.bin");
  EXPECT_EQ(ram->openFile("a.bin"), other.openFile("a.bin"));  // a link shares the buffer

  EXPECT_TRUE(dir.deleteFile("a.bin"));
  EXPECT_FALSE(dir.deleteFile("a.bin"));
  dir.deletePrefix("ab");
  EXPECT_EQ(nullptr, ram->openFile("ab.bin"));
  EXPECT_NE(nullptr, ram->openFile("direct.bin"));
  std::array<std::string, 2> removed{"sized.bin", "missing"};
  dir.deleteDurably(removed);
  EXPECT_FALSE(ram->openFile("sized.bin"));
  dir.clear();
  listing.clear();
  ram->listFiles(listing);
  EXPECT_TRUE(listing.empty());
}

TEST(DelegatingDirectoryTest, factoryForwardsEverything) {
  DelegatingDirFactory factory(std::make_unique<RAMDirFactory>(64 * 1024));
  EXPECT_EQ(factory.inner(), factory.find<RAMDirFactory>());
  EXPECT_EQ(nullptr, factory.inner()->inner());
  EXPECT_EQ(&factory, factory.find<DelegatingDirFactory>());
  EXPECT_EQ(nullptr, factory.find<FSDirFactory>());
  auto memory = factory.memory();
  ASSERT_TRUE(memory);
  EXPECT_EQ(64u * 1024, memory->limitBytes());
  auto account = memory->child("test");
  auto root = StorageRoot::AUTHORITATIVE;
  std::string path = "t/t0/i/00000000001";
  EXPECT_TRUE(factory.children(root, "").empty());
  auto dir = factory.directory(root, path, {account});
  EXPECT_TRUE(factory.children(root, "").empty()); // opening a view creates nothing
  put(*dir, "f", "bytes");
  EXPECT_EQ(dir, factory.directory(root, path));
  auto children = factory.children(root, "t/t0/i");
  ASSERT_EQ(1u, children.size());
  EXPECT_EQ("00000000001", children[0].name);
  EXPECT_TRUE(children[0].directory);
  EXPECT_GT(account->bytes(), 0u);
  EXPECT_EQ(account->bytes(), factory.storageBytes());
  EXPECT_EQ(factory.directory(StorageRoot::NODE_PRIVATE, ""), factory.directory(StorageRoot::NODE_PRIVATE, ""));
  EXPECT_EQ("ram", factory.describe());
  EXPECT_TRUE(factory.diskPath().empty());
  factory.removeTree(root, path);
  EXPECT_TRUE(factory.children(root, "").empty());
  EXPECT_EQ(0u, memory->bytes());
}

TEST(DelegatingDirectoryTest, publicationBudgetComesFromTheBackend) {
  class RetryRAM : public RAMDir {
  public:
    std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept override {
      if (rounds == 2) return std::chrono::milliseconds(10);
      return {};
    }
  };
  auto forwarding = std::make_shared<DelegatingDirectory>(std::make_shared<RetryRAM>());
  auto checked = std::make_shared<CheckedDirectory>(forwarding, CheckedDirMode::THROW);
  ReadOnlyDirectory readOnly(checked, "t");
  FileVerification verification;
  VerifiedDirectory verified(readOnly, verification);
  EXPECT_FALSE(verified.publicationRetryDelay(0));
  EXPECT_EQ(std::chrono::milliseconds(10), verified.publicationRetryDelay(2));
}

TEST(DelegatingDirectoryTest, readOnlyRejectsEveryMutatorIncludingSizedCreate) {
  auto ram = std::make_shared<RAMDir>();
  put(*ram, "f", "data");
  ReadOnlyDirectory dir(ram, "t");
  EXPECT_NE(nullptr, dir.openFile("f"));
  EXPECT_TRUE(dir.checksum("f"));
  EXPECT_THROW(dir.createFile("g"), ReadOnlyError);
  EXPECT_THROW(dir.createFile("g", {}), ReadOnlyError);
  EXPECT_THROW(dir.deleteFile("f"), ReadOnlyError);
  EXPECT_THROW(dir.deletePrefix("f"), ReadOnlyError);
  EXPECT_TRUE(dir.readPublished("f"));
  EXPECT_THROW(dir.publishFile("f", {}, Directory::PublishMode::REPLACE), ReadOnlyError);
  EXPECT_THROW(dir.publishFile("g", {}, Directory::PublishMode::CREATE_ONLY), ReadOnlyError);
  EXPECT_THROW(dir.publishFile("f", {}, Directory::PublishCondition::match(dir.readPublished("f")->version)), ReadOnlyError);
  EXPECT_THROW(dir.copyFile(*ram, "f"), ReadOnlyError);
  EXPECT_THROW(dir.clear(), ReadOnlyError);
  EXPECT_THROW(dir.linkFile(*ram, "f"), ReadOnlyError);
  std::array<std::string, 1> names{"f"};
  EXPECT_THROW(dir.sync(names), ReadOnlyError);
  EXPECT_THROW(dir.deleteDurably(names), ReadOnlyError);
  auto file = ram->createFile("h");
  EXPECT_THROW(dir.finishFile(*file), ReadOnlyError);
  EXPECT_NE(nullptr, ram->openFile("f"));
}

TEST(DelegatingDirectoryTest, capabilities) {
  RAMDir ram;
  EXPECT_EQ(Directory::HARD_LINK | Directory::ATOMIC_RENAME | Directory::MEMORY_MAPPED, ram.capabilities());
  std::string path = (std::filesystem::temp_directory_path() / "luxir_caps_XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  {
    FSDirectory fs(path);
    EXPECT_EQ(Directory::HARD_LINK | Directory::ATOMIC_RENAME | Directory::DURABLE_SYNC | Directory::MEMORY_MAPPED,
              fs.capabilities());
    EXPECT_EQ(0u, fs.capabilities() & Directory::REMOTE);
  }
  std::filesystem::remove_all(path);
  NoLinkDirectory masked(std::make_shared<RAMDir>());
  EXPECT_EQ(Directory::ATOMIC_RENAME | Directory::MEMORY_MAPPED, masked.capabilities());
}

TEST(DelegatingDirectoryTest, reuseFilesLinksOrCopiesByCapability) {
  RAMDir source;
  put(source, "one", "first file");
  put(source, "two", "second file");
  std::vector<FileDescriptor> files{describe(source, "one"), describe(source, "two")};

  RAMDir linked;
  EXPECT_EQ(files, linked.reuseFiles(source, files, files));
  EXPECT_EQ(source.openFile("one"), linked.openFile("one"));  // hard link: one shared buffer

  NoLinkDirectory copied(std::make_shared<RAMDir>());
  EXPECT_EQ(files, copied.reuseFiles(source, files, files));
  for (const auto& file : files) {
    auto copy = copied.openFile(file.name);
    ASSERT_NE(nullptr, copy);
    auto original = source.openFile(file.name);
    EXPECT_NE(original, copy);  // a distinct buffer with the same bytes
    OperationReadScope originalHoldReads;
    auto originalHold = originalHoldReads.scope.pin(ReadPart(*original, 0, original->size(), PartKind::CONTROL).whole());
    OperationReadScope copyHoldReads;
    auto copyHold = copyHoldReads.scope.pin(ReadPart(*copy, 0, copy->size(), PartKind::CONTROL).whole());
    EXPECT_EQ(std::string_view(originalHold), std::string_view(copyHold));
    EXPECT_EQ(file, describe(copied, file.name));
  }
  // Present files are left to the caller to verify, as before.
  EXPECT_TRUE(copied.reuseFiles(source, files, files).empty());
  EXPECT_THROW(copied.copyFile(source, "absent"), std::runtime_error);
}

static std::string scratchRead(const ScratchBytes& scratch, uint64_t offset, size_t length) {
  std::string result(length, 'x');
  scratch.read(offset, result);
  return result;
}

// Scratch spills where the backend has local disk; RAM and read-only
// directories keep it in RAM, wrappers forward.
TEST(DelegatingDirectoryTest, scratchPathAndScratchBytes) {
  auto ram = std::make_shared<RAMDir>();
  EXPECT_EQ("", ram->privateTemps);
  std::string path = (std::filesystem::temp_directory_path() / "luxir_scratch_XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  {
    auto fs = std::make_shared<FSDirectory>(path);
    EXPECT_EQ(std::filesystem::path(path) / "node/tmp", fs->privateTemps);
    EXPECT_EQ(fs->privateTemps, DelegatingDirectory(fs).privateTemps);
    EXPECT_EQ("", ReadOnlyDirectory(fs, "r").privateTemps);

    for (std::string dir : {std::string(), path}) {
      SCOPED_TRACE(dir);
      ScratchBytes scratch(dir, dir.empty() ? 4 << 20 : 100);
      std::vector<std::pair<uint64_t, std::string>> records;
      for (int i = 0; i < 2000; i++) {
        std::string record(1 + (size_t)(i * 37) % 3000, (char)('a' + i % 26));
        records.push_back({scratch.append(record), record});
      }
      scratch.finish();
      EXPECT_EQ(!dir.empty(), scratch.spilled());
      for (const auto& [offset, record] : records) ASSERT_EQ(record, scratchRead(scratch, offset, record.size()));
    }
    // RAM held stays within the spill limit (the write buffer once spilled);
    // without a scratch path it is every byte appended.
    for (std::string dir : {std::string(), path}) {
      SCOPED_TRACE(dir);
      constexpr size_t LIMIT = 10000;
      ScratchBytes scratch(dir, dir.empty() ? 40000 : LIMIT);
      size_t peak = 0;
      for (int i = 0; i < 400; i++) {
        scratch.append(std::string(97, 'x'));
        peak = std::max(peak, scratch.ramBytes());
      }
      if (dir.empty()) EXPECT_GE(peak, scratch.size());
      else EXPECT_LE(peak, std::max(LIMIT, ScratchBytes::WRITE_BUFFER_BYTES));
    }
    // The spill file has no name.
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
      EXPECT_FALSE(entry.path().filename().string().starts_with(".luxir-scratch")) << entry.path();
    }
  }
  std::filesystem::remove_all(path);
}

// Spill edges: the RAM to file transition mid-append, a single append at or
// over the write buffer, an empty spill, and an unusable directory.
TEST(ScratchBytesTest, refusedResidentGrowthUsesPrivateFile) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-growth-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  std::string a(8192, 'a'), b(4096, 'b');
  for (auto dir : {path, std::filesystem::path{}}) {
    ScratchBytes file(dir, 16384, 1024);
    auto admitted = [&](size_t bytes) { return bytes <= a.size(); };
    file.append(a, admitted);
    EXPECT_FALSE(file.spilled());
    if (dir.empty()) {
      try { file.append(b, admitted); FAIL() << "RAM growth should have been refused"; }
      catch (const ApiError& e) { EXPECT_EQ("index_sort_order_budget", e.code); }
    } else {
      file.append(b, admitted);
      file.finish();
      EXPECT_TRUE(file.spilled());
      EXPECT_EQ(a + b, scratchRead(file, 0, a.size() + b.size()));
    }
  }
}

TEST(ScratchBytesTest, spillTransitionsAndEdges) {
  std::string path = (std::filesystem::temp_directory_path() / "luxir_scratch_XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  {
    ScratchBytes scratch(path, 10);
    std::string small(8, 's'), big(ScratchBytes::WRITE_BUFFER_BYTES, 'b'), tail(5, 't');
    EXPECT_EQ(0u, scratch.append(small));
    EXPECT_FALSE(scratch.spilled());
    EXPECT_EQ(8u, scratch.append(std::string(5, 'x'))); // crosses the limit: RAM moves to the file
    EXPECT_TRUE(scratch.spilled());
    uint64_t bigOffset = scratch.append(big);
    uint64_t tailOffset = scratch.append(tail);
    scratch.finish();
    EXPECT_EQ(small, scratchRead(scratch, 0, 8));
    EXPECT_EQ(big, scratchRead(scratch, bigOffset, big.size()));
    EXPECT_EQ(tail, scratchRead(scratch, tailOffset, tail.size()));
  }
  {
    ScratchBytes empty(path, 0);
    empty.append("");
    empty.finish();
    EXPECT_EQ(0u, empty.size());
    EXPECT_EQ("", scratchRead(empty, 0, 0));
  }
  std::filesystem::remove_all(path);
  ScratchBytes missing("/dev/null/absent", 0);
  EXPECT_ANY_THROW(missing.append("x"));
}

TEST(ScratchBytesTest, boundedReadsShortTransfersAndCleanup) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-spill-" + newUuid());
  std::filesystem::create_directories(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  for (int failure = 0; failure < 7; ++failure) {
    SCOPED_TRACE(failure);
    if (failure == 2 && !std::filesystem::exists("/dev/full")) continue;
    int writes = 0, descriptor = -1;
    Signal::listen("scratchWrite", [&](void* fd, void* count, void*) -> void* {
      descriptor = *(int*)fd;
      if (++writes == 2 && failure == 5) throw std::runtime_error("cancelled during spill");
      if (failure == 2) {
        int full = ::open("/dev/full", O_WRONLY);
        if (full < 0 || ::dup2(full, *(int*)fd) < 0) throw std::system_error(errno, std::generic_category());
        ::close(full);
      }
      *(size_t*)count = failure == 1 ? 0 : 2;
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void*, void* count, void*) -> void* {
      *(size_t*)count = 1;
      return nullptr;
    });
    auto remove = scope_guard([] { Signal::unlisten("scratchWrite"); Signal::unlisten("scratchRead"); });
    auto run = [&] {
      ScratchBytes bytes(path, 0, 8);
      bytes.append("abcdefghijkl");
      bytes.finish();
      if (failure == 3 && ::ftruncate(descriptor,4) < 0) throw std::system_error(errno, std::generic_category());
      if (failure == 4) throw std::runtime_error("cancelled after seal");
      if (failure == 6) {
        int writeOnly = ::open("/dev/null", O_WRONLY);
        ASSERT_GE(writeOnly, 0);
        int installed = ::dup2(writeOnly, descriptor);
        ::close(writeOnly);
        ASSERT_EQ(descriptor, installed);
      }
      EXPECT_EQ("efgh", scratchRead(bytes, 4, 4));
      EXPECT_EQ("abcd", scratchRead(bytes, 0, 4));
      EXPECT_THROW(scratchRead(bytes, 12, 1), std::out_of_range);
    };
    if (failure == 2) {
      try { run(); FAIL() << "write to /dev/full succeeded"; }
      catch (const ResourceExhaustedError& e) { EXPECT_EQ("merge_scratch_full", e.code); }
    } else if (failure == 3 || failure == 6) {
      try { run(); FAIL() << "read of damaged scratch succeeded"; }
      catch (const ScratchReadError& e) {
        EXPECT_EQ(failure == 3 ? 0 : EBADF, e.error);
        EXPECT_EQ(failure == 3 ? ErrorKind::UNAVAILABLE : ErrorKind::INTERNAL, e.kind);
        EXPECT_EQ("merge_scratch_read", e.code);
      }
    } else if (failure) { EXPECT_THROW(run(), std::runtime_error); }
    else run();
    EXPECT_EQ(-1, ::fcntl(descriptor,F_GETFD));
    EXPECT_EQ(EBADF, errno);
    EXPECT_TRUE(std::filesystem::is_empty(path));
  }
  ScratchBytes ram({}, 2);
  EXPECT_THROW(ram.append("abc"), ResourceExhaustedError);
}

TEST(ScratchBytesTest, namedSpillUnlinksBeforeWritingPayload) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-spill-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  std::filesystem::path temporary, moved = path / "held";
  Signal::listen("scratchUseNamedFile", [](void*, void*, void*) -> void* { return (void*)1; });
  Signal::listen("scratchNamedFile", [&](void* name, void*, void*) -> void* {
    temporary = *(std::string*)name;
    std::filesystem::rename(temporary, moved); // The subsequent unlink gets ENOENT.
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("scratchUseNamedFile"); Signal::unlisten("scratchNamedFile"); });
  {
    ScratchBytes bytes(path, 0);
    EXPECT_THROW(bytes.append("payload"), FileIOException);
    ASSERT_TRUE(std::filesystem::exists(moved));
    EXPECT_EQ(0u, std::filesystem::file_size(moved));
    std::filesystem::rename(moved, temporary);
  }
  EXPECT_TRUE(std::filesystem::is_empty(path));
}
