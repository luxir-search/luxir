// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
// Fuzz targets: functions from bytes to nothing that must never crash, leak,
// hang, or hit undefined behavior on any input.  A target throws (any
// std::exception) to reject input; that is not a finding.
//
// Each target registers itself by name.  The same target objects link into
// the libFuzzer binaries (bin/fuzz_<name>, clang-fuzz preset) and into
// luxir_test, which replays every corpus file (fuzz/corpus/<name>/) under
// whatever sanitizers the build has.

#include <cstddef>
#include <cstdint>
#include <string_view>
#include <vector>

namespace luxir::fuzz {

using Fn = void (*)(const uint8_t* data, size_t size);

struct Target {
  const char* name;
  Fn fn;
};

std::vector<Target>& registry();
const Target* find(std::string_view name);

struct Register {
  Register(const char* name, Fn fn) { registry().push_back({name, fn}); }
};

// Runs a target on one input: rejected input (a thrown std::exception) is the
// expected outcome for most inputs and is swallowed.
inline void run(const Target& target, const uint8_t* data, size_t size) {
  try {
    target.fn(data, size);
  } catch (const std::exception&) {
  }
}

inline std::string_view text(const uint8_t* data, size_t size) {
  return {(const char*)data, size};
}

}  // namespace luxir::fuzz

#define LUXIR_FUZZ_TARGET(name)                                                    \
  static void luxirFuzz_##name(const uint8_t* data, size_t size);                  \
  static ::luxir::fuzz::Register luxirFuzzRegister_##name(#name, &luxirFuzz_##name); \
  static void luxirFuzz_##name(const uint8_t* data, size_t size)
