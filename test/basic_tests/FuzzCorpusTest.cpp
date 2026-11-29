// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Replays every fuzz corpus file (fuzz/corpus/<target>/) through its target,
// so seeds and past findings stay regression tests in every build, sanitized
// or not.  The libFuzzer binaries (clang-fuzz preset) search for new inputs.

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <iterator>
#include <set>
#include <string>
#include <vector>

#include "FuzzTarget.h"

namespace fs = std::filesystem;

TEST(FuzzCorpusTest, everyTargetHasACorpusAndReplaysIt) {
  fs::path root(LUXIR_FUZZ_CORPUS_DIR);
  ASSERT_TRUE(fs::is_directory(root)) << root;
  std::set<std::string> corpora;
  for (const auto& entry : fs::directory_iterator(root)) {
    if (entry.is_directory()) corpora.insert(entry.path().filename().string());
  }
  ASSERT_FALSE(luxir::fuzz::registry().empty());
  for (const auto& target : luxir::fuzz::registry()) {
    SCOPED_TRACE(target.name);
    // A target without a corpus would get no libFuzzer binary either.
    ASSERT_TRUE(corpora.contains(target.name)) << "missing fuzz/corpus/" << target.name;
    size_t files = 0;
    for (const auto& entry : fs::directory_iterator(root / target.name)) {
      if (!entry.is_regular_file()) continue;
      SCOPED_TRACE(entry.path().filename().string());
      std::ifstream in(entry.path(), std::ios::binary);
      std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
      luxir::fuzz::run(target, bytes.data(), bytes.size());
      files++;
    }
    EXPECT_GT(files, 0u);
  }
  for (const auto& name : corpora) {
    EXPECT_NE(nullptr, luxir::fuzz::find(name)) << "fuzz/corpus/" << name << " has no target";
  }
}
