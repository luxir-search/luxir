// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TextCeilingsKernel.h"

#include <algorithm>
#include <bit>
#include <cstring>
#include <utility>

#include "luxir/util/screaming.h"

namespace luxir::ceilings {
namespace {

#ifdef LUXIR_BYTES_NEON
// Every CPU of the target has it.
namespace neon {

using ByteBlock = NeonByteBlock;
#include "TextCeilingsKernelBody.inl"

} // namespace neon
#else
namespace portable {

using ByteBlock = PortableByteBlock;
#include "TextCeilingsKernelBody.inl"

} // namespace portable
#endif

#ifdef LUXIR_BYTES_X86
#pragma GCC push_options
#pragma GCC target("avx2")
namespace avx2 {

using ByteBlock = Avx2ByteBlock;
#include "TextCeilingsKernelBody.inl"

} // namespace avx2
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx2,avx512f,avx512bw,avx512vbmi,avx512vbmi2")
namespace vbmi {

using ByteBlock = VbmiByteBlock;
#include "TextCeilingsKernelBody.inl"

} // namespace vbmi
#pragma GCC pop_options
#endif

constexpr Kernel levels[] = {
#ifdef LUXIR_BYTES_NEON
  {"neon", neon::keep},
#else
  {"portable", portable::keep},
#endif
#ifdef LUXIR_BYTES_X86
  {"avx2", avx2::keep},
  {"vbmi", vbmi::keep},
#endif
};

} // namespace

std::span<const Kernel> supported() {
#ifdef LUXIR_BYTES_X86
  static const auto available = [] {
    __builtin_cpu_init();
    if (!__builtin_cpu_supports("avx2")) return std::span<const Kernel>(levels, 1);
    bool wide = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")
        && __builtin_cpu_supports("avx512vbmi") && __builtin_cpu_supports("avx512vbmi2");
    return std::span<const Kernel>(levels, wide ? 3 : 2);
  }();
  return available;
#else
  return levels;
#endif
}

} // namespace luxir::ceilings
