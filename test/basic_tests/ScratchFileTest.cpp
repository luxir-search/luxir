// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/LuxirTest.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/ScratchFile.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"

#include <cstring>
#include <fcntl.h>
#include <unistd.h>
#include <filesystem>
#include <numeric>
#include <vector>

using namespace luxir;

class ScratchFileTest : public luxir::LuxirTest {};

namespace {
struct TempDir {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-scratch-test-" + newUuid());
  ~TempDir() { std::filesystem::remove_all(path); }
  size_t entries() const {
    return std::distance(std::filesystem::directory_iterator(path), std::filesystem::directory_iterator());
  }
};
}  // namespace

TEST_F(ScratchFileTest, appendsAcrossBuffersAndMaps) {
  TempDir dir;
  ScratchFile file(dir.path, 10);  // tiny buffer: appends straddle flushes
  EXPECT_EQ(0u, dir.entries());  // never named
  std::vector<uint32_t> values(1000);
  std::iota(values.begin(), values.end(), 7u);
  file.append(values.data(), 3);
  file.append((const char*)values.data() + 3, values.size() * sizeof(uint32_t) - 3);
  EXPECT_EQ(values.size() * sizeof(uint32_t), file.size());
  auto bytes = file.map();
  ASSERT_EQ(values.size() * sizeof(uint32_t), bytes.size());
  EXPECT_EQ(0, std::memcmp(values.data(), bytes.data(), bytes.size()));
  EXPECT_EQ(bytes.data(), file.map().data());
  EXPECT_THROW(file.append(values.data(), 1), std::logic_error);
}

TEST_F(ScratchFileTest, emptyMapsToNothing) {
  TempDir dir;
  ScratchFile file(dir.path);
  EXPECT_TRUE(file.map().empty());
}

TEST_F(ScratchFileTest, fullDiskIsRetryableScratchFull) {
  if (!std::filesystem::exists("/dev/full")) GTEST_SKIP() << "/dev/full is unavailable";
  TempDir dir;
  ScratchFile file(dir.path, 4);
  Signal::listen("scratchWrite", [](void* fd, void*, void*) -> void* {
    int full = ::open("/dev/full", O_WRONLY);
    ::dup2(full, *(int*)fd);
    ::close(full);
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("scratchWrite"); });
  try {
    file.append("abcdefgh", 8);
    ADD_FAILURE() << "the write did not fail";
  } catch (const ApiError& e) {
    EXPECT_EQ("merge_scratch_full", e.code);
  }
}
