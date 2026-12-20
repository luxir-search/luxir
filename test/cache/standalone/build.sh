#!/bin/sh
# Builds the standalone cache core test and benchmark with plain g++: no cmake, no luxir build.
#   OUT=dir        where objects and binaries go (default /tmp/luxir-cache-standalone)
#   STD=c++26      language level (default c++20; the tree builds as c++26)
#   EXTRA=flags    for example "-fsanitize=thread" or "-fsanitize=address,undefined"
#   ONLY=test      build only cache_core_test (or ONLY=bench, ONLY=conformance)
#   SRC=dir        another source root to build the core and the store sources from (default: this tree's src)
#   GTEST=prefix   a googletest install (include/ and lib/libgtest.a): also builds cache_conformance,
#                  the tree's CacheCore conformance suite against RangeCache, without the luxir test binary
set -e
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../.." && pwd)
src=${SRC:-$root/src}
core=$src/luxir/store/cache
out=${OUT:-/tmp/luxir-cache-standalone}
cxx=${CXX:-g++}
# The tree's warning set, with the three GCC false-positive classes it also turns off in optimized builds.
flags="-std=${STD:-c++20} -O2 -g -Wall -Wextra -Wno-unused-parameter -Werror -Wno-array-bounds -Wno-stringop-overflow \
  -Wno-dangling-pointer -pthread -I$src $EXTRA"
mkdir -p "$out"
want() { [ -z "${ONLY:-}" ] || [ "$ONLY" = "$1" ]; }

objects=""
pids=""
for file in "$core"/CacheEngine.cpp "$core"/CacheLoad.cpp "$core"/CacheReclaim.cpp "$core"/CacheHeadroom.cpp "$core"/CoverSet.cpp \
    "$src"/luxir/store/ScopeOwner.cpp "$src"/luxir/store/CacheRound.cpp "$src"/luxir/store/ReadSource.cpp "$src"/luxir/store/RAMReadSource.cpp \
    "$src"/luxir/store/PreadReadSource.cpp "$src"/luxir/store/FSReadHandle.cpp "$src"/luxir/store/ReadIOPool.cpp \
    "$src"/luxir/store/ReadServiceQueue.cpp; do
  object="$out/$(basename "$file" .cpp).o"
  $cxx $flags -c "$file" -o "$object" &
  pids="$pids $!"
  objects="$objects $object"
done
if want test; then
  $cxx $flags -c "$here/cache_core_test.cpp" -o "$out/cache_core_test.o" &
  pids="$pids $!"
fi
if want bench; then
  $cxx $flags -c "$here/cache_core_bench.cpp" -o "$out/cache_core_bench.o" &
  pids="$pids $!"
fi
conformance=""
if [ -n "${GTEST:-}" ] && want conformance; then
  # The suite derives from LuxirTest, which drags in the engine. A stand-in with the names it needs:
  # scope_guard (the real header includes luxir_util.h, which needs xxhash),
  # the fixture, and the per-thread allocation counter its no-allocation cases read, fed here by
  # operator new, which is where every allocation of the core goes.
  mkdir -p "$out/shim/test"
  cat > "$out/shim/test/LuxirTest.h" <<'SHIM'
#pragma once
#include <cstdint>
#include <optional>
#include <utility>
#include <gtest/gtest.h>
namespace luxir {
template <typename F>
struct scope_guard {
  F func;
  scope_guard(F&& f) : func(std::forward<F>(f)) {}
  ~scope_guard() { func(); }
};
template <typename F> scope_guard(F&&) -> scope_guard<F>;
std::optional<uint64_t> threadAllocatedBytes();
std::optional<uint64_t> threadDeallocatedBytes();
namespace memtrack {
inline const bool counting_enabled = true;
struct AllocScope {
  uint64_t startBytes = threadAllocatedBytes().value_or(0);
  long bytes() const { return (long)(threadAllocatedBytes().value_or(0) - startBytes); }
};
}  // namespace memtrack
class LuxirTest : public ::testing::Test {};
}  // namespace luxir
SHIM
  cat > "$out/shim/main.cpp" <<'SHIM'
#include <cstdlib>
#include <malloc.h>
#include <new>
#include "test/LuxirTest.h"
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
static thread_local uint64_t allocatedBytes = 0;
static thread_local uint64_t deallocatedBytes = 0;
static void* counted(void* memory) noexcept {
  if (memory) allocatedBytes += malloc_usable_size(memory);
  return memory;
}
static void uncounted(void* memory) noexcept {
  if (memory) deallocatedBytes += malloc_usable_size(memory);
  std::free(memory);
}
static size_t rounded(std::size_t size, std::align_val_t align) { return (size + (size_t)align - 1) / (size_t)align * (size_t)align; }
void* operator new(std::size_t size) {
  if (void* memory = counted(std::malloc(size ? size : 1))) return memory;
  throw std::bad_alloc();
}
void* operator new(std::size_t size, const std::nothrow_t&) noexcept { return counted(std::malloc(size ? size : 1)); }
void* operator new(std::size_t size, std::align_val_t align) {
  if (void* memory = counted(std::aligned_alloc((size_t)align, rounded(size, align)))) return memory;
  throw std::bad_alloc();
}
void* operator new(std::size_t size, std::align_val_t align, const std::nothrow_t&) noexcept {
  return counted(std::aligned_alloc((size_t)align, rounded(size, align)));
}
void* operator new[](std::size_t size) { return operator new(size); }
void* operator new[](std::size_t size, const std::nothrow_t& tag) noexcept { return operator new(size, tag); }
void* operator new[](std::size_t size, std::align_val_t align) { return operator new(size, align); }
void* operator new[](std::size_t size, std::align_val_t align, const std::nothrow_t& tag) noexcept {
  return operator new(size, align, tag);
}
void operator delete[](void* memory) noexcept { uncounted(memory); }
void operator delete[](void* memory, std::size_t) noexcept { uncounted(memory); }
void operator delete[](void* memory, std::align_val_t) noexcept { uncounted(memory); }
void operator delete[](void* memory, std::size_t, std::align_val_t) noexcept { uncounted(memory); }
void operator delete[](void* memory, const std::nothrow_t&) noexcept { uncounted(memory); }
void operator delete[](void* memory, std::align_val_t, const std::nothrow_t&) noexcept { uncounted(memory); }
void operator delete(void* memory) noexcept { uncounted(memory); }
void operator delete(void* memory, std::size_t) noexcept { uncounted(memory); }
void operator delete(void* memory, std::align_val_t) noexcept { uncounted(memory); }
void operator delete(void* memory, std::size_t, std::align_val_t) noexcept { uncounted(memory); }
void operator delete(void* memory, const std::nothrow_t&) noexcept { uncounted(memory); }
void operator delete(void* memory, std::align_val_t, const std::nothrow_t&) noexcept { uncounted(memory); }
namespace luxir {
std::optional<uint64_t> threadAllocatedBytes() { return allocatedBytes; }
std::optional<uint64_t> threadDeallocatedBytes() { return deallocatedBytes; }
}  // namespace luxir
int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
SHIM
  # The suite is the tree's test code: built with the test build's leniency, not this script's -Werror.
  gflags="$flags -Wno-error -Wno-sign-compare -I$out/shim -I$root/test -I$GTEST/include"
  for file in "$root"/test/basic_tests/CacheCoreConformanceTest.cpp "$root"/test/basic_tests/RangeCacheConformanceTest.cpp \
      "$root"/test/test/ReadSources.cpp "$root"/test/test/ReferenceCacheCore.cpp "$out/shim/main.cpp"; do
    object="$out/conf-$(basename "$file" .cpp).o"
    $cxx $gflags -c "$file" -o "$object" &
    pids="$pids $!"
    conformance="$conformance $object"
  done
fi
status=0
for pid in $pids; do wait $pid || status=1; done
[ $status = 0 ] || exit 1
if want test; then $cxx $flags "$out/cache_core_test.o" $objects -o "$out/cache_core_test"; fi
if want bench; then $cxx $flags "$out/cache_core_bench.o" $objects -o "$out/cache_core_bench"; fi
if [ -n "$conformance" ]; then $cxx $flags $conformance $objects "$GTEST/lib/libgtest.a" -o "$out/cache_conformance"; fi
echo "built in $out"
