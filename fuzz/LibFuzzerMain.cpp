// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The libFuzzer entry point of bin/fuzz_<name>: LUXIR_FUZZ_TARGET_NAME picks
// the registered target.

#include <cstdio>
#include <cstdlib>

#include "FuzzTarget.h"
#include "luxir/util/log.h"

extern "C" int LLVMFuzzerInitialize(int*, char***) {
  // Rejected inputs log at warn; at fuzzing rates that is noise.
  spdlog::set_level(spdlog::level::off);
  return 0;
}

extern "C" int LLVMFuzzerTestOneInput(const uint8_t* data, size_t size) {
  static const luxir::fuzz::Target* target = [] {
    const auto* found = luxir::fuzz::find(LUXIR_FUZZ_TARGET_NAME);
    if (!found) {
      std::fprintf(stderr, "no fuzz target named %s\n", LUXIR_FUZZ_TARGET_NAME);
      std::abort();
    }
    return found;
  }();
  luxir::fuzz::run(*target, data, size);
  return 0;
}
