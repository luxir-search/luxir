// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/LuxirTest.h"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <system_error>
#include <unistd.h>
#include <sys/resource.h>
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/cache/RangeCache.h"

namespace luxir::test {
namespace {
using cache::reservationLimits;
constexpr uint64_t unlimited = UINT64_MAX;
}  // namespace

TEST(CacheReservation, namesTheHostSettingsThatCountReservations) {
  EXPECT_EQ("", reservationLimits(0, unlimited));
  EXPECT_EQ("", reservationLimits(1, unlimited));
  EXPECT_EQ("", reservationLimits(-1, unlimited));
  auto strict = reservationLimits(2, unlimited);
  EXPECT_NE(std::string::npos, strict.find("vm.overcommit_memory=2")) << strict;
  EXPECT_EQ(std::string::npos, strict.find("RLIMIT_AS")) << strict;
  auto capped = reservationLimits(0, 8ull << 30);
  EXPECT_NE(std::string::npos, capped.find("RLIMIT_AS (ulimit -v) is 8589934592 bytes")) << capped;
  EXPECT_EQ(std::string::npos, capped.find("overcommit")) << capped;
  auto both = reservationLimits(2, 8ull << 30);
  EXPECT_NE(std::string::npos, both.find("vm.overcommit_memory=2")) << both;
  EXPECT_NE(std::string::npos, both.find("RLIMIT_AS")) << both;
}

// Under an address space limit below the file's size the open fails with ENOMEM, and the error says
// why. In a child process, since the limit is the whole process's.
TEST(CacheReservation, anAddressSpaceLimitFailsTheOpenWithItsReason) {
#ifdef LUXIR_ASAN
  GTEST_SKIP() << "ASan reserves its shadow memory against the same limit";
#endif
#ifndef __linux__
  GTEST_SKIP() << "RLIMIT_AS can be lowered, and /proc/self/statm read, on Linux only";
#endif
  GTEST_FLAG_SET(death_test_style, "threadsafe");
  EXPECT_EXIT({
    std::string pattern = (std::filesystem::temp_directory_path() / "luxir-reservation-XXXXXX").string();
    if (!::mkdtemp(pattern.data())) std::_Exit(2);
    std::filesystem::path dir = pattern;
    auto path = dir / "large";
    {
      FILE* f = std::fopen(path.c_str(), "w");  // Sparse: no disk, and far more than the limit leaves.
      if (!f || ::ftruncate(::fileno(f), (off_t)(64ull << 30)) != 0) std::_Exit(2);
      std::fclose(f);
    }
    auto source = std::make_shared<PreadReadSource>(path, std::make_shared<ReadIOPool>(1),
                                                    ReadIdentity{"fs", dir.string(), "1", ""});
    std::filesystem::remove_all(dir);  // The source holds the open file.
    cache::CacheOptions options;
    options.capacityBytes = 64 << 20;
    options.reclaimReserveBytes = 0;
    cache::RangeCache cache(options);
    // What the process uses now, and 1 GiB more.
    long pages = 0;
    if (FILE* statm = std::fopen("/proc/self/statm", "r")) {
      if (std::fscanf(statm, "%ld", &pages) != 1) pages = 0;
      std::fclose(statm);
    }
    struct rlimit limit;
    ::getrlimit(RLIMIT_AS, &limit);
    limit.rlim_cur = (rlim_t)pages * (rlim_t)::sysconf(_SC_PAGESIZE) + (1ull << 30);
    if (::setrlimit(RLIMIT_AS, &limit) != 0) std::_Exit(3);
    try {
      cache.open(source->identity(), source->size(), source, nullptr);
    } catch (const std::system_error& e) {
      std::fprintf(stderr, "%s\n", e.what());
      std::_Exit(e.code().value() == ENOMEM ? 0 : 4);
    }
    std::_Exit(5);
  }, ::testing::ExitedWithCode(0), "cache address reservation of 68719476736 bytes .*RLIMIT_AS \\(ulimit -v\\) is");
}

}  // namespace luxir::test
