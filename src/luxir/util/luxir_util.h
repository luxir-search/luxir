// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <stddef.h>
#include <stdint.h>
#include <iostream>
#include <vector>
#include <memory.h>
#include <type_traits>

// Use memcpy loads. xxHash's typed unaligned loads can violate aliasing and
// cause optimized scalar hash inputs to be discarded (observed with GCC 16.2).
#define XXH_FORCE_MEMORY_ACCESS 0

// GCC -Og cannot compile xxHash's forced-inline AVX-512 dispatch path. Keep
// the existing header-inlined implementation for optimized builds, but use the
// linked implementation in Debug. The streaming-state layout is requested by
// the target definition without pulling in the implementation there.
#if LUXIR_XXHASH_INLINE
#define XXH_INLINE_ALL
#endif
#include <xxhash.h>


namespace luxir {

// This scope guard will call the function when it goes out of scope.
// lvalues are not copied/moved, rvalues are moved.
// Example:
//    auto cleaner = luxir::scope_guard([](){ luxir::Signal::unlisten("mergeStart");});  // lambda is moved
//    auto cb = [](){ luxir::Signal::unlisten("mergeStart");
//    auto cleaner2 = luxir::scope_guard(cb);  // lambda is not moved, only referenced.
// Make sure the callback doesn't throw!
template<typename F>
class scope_guard {
  public:
    F func;
  scope_guard(F&& f): func(std::forward<F>(f)) {}
    ~scope_guard() { func();  }
};
template<typename F> scope_guard(F&& frv) -> scope_guard<F>;



// Declares a struct with no internal padding whose objects may sit at any
// address: mapped-file bytes at an offset we do not control, an entry carved
// out of a MemPool, or an element of an array of the struct itself (packing
// away the tail padding is exactly what puts the next element off-alignment).
//
// This tells the compiler alignof == 1, so it emits member accesses that are
// safe for an unaligned object; plain field access then compiles to the same
// instructions a hand-written memcpy would, without materializing the struct.
// On gcc `packed` alone already implies alignof 1 and `aligned(1)` is
// redundant; it is spelled out because the alignment, not the layout, is the
// property callers depend on for correctness.  Layout is unchanged as long as
// members are already padded to their natural offsets (assert the size), so
// aligning these on disk later is a writer-side decision that needs no reader
// change.
//
// use LUXIR_UNALIGNED_START struct X{} LUXIR_UNALIGNED_END;
// gcc and msvc have different ways of spelling this :-(
#ifdef __GNUC__
#define LUXIR_UNALIGNED_START ;
#define LUXIR_UNALIGNED_END __attribute__((__packed__, __aligned__(1)))
#endif

#ifdef _MSC_VER
#define LUXIR_UNALIGNED_START __pragma(pack(push,1))
#define LUXIR_UNALIGNED_END __pragma(pack(pop))
#endif

#if defined(__GNUC__)
#  define LUXIR_INLINE __attribute__((always_inline))
#  define LUXIR_NOINLINE __attribute__((noinline))
#  define LUXIR_RESTRICT __restrict
#elif defined(_MSC_VER)
#  define LUXIR_INLINE __forceinline
#  define LUXIR_NOINLINE __declspec(noinline)
#  define LUXIR_RESTRICT __restrict
#else
#  define LUXIR_INLINE
#  define LUXIR_NOINLINE
#  define LUXIR_RESTRICT
#endif

// Opts a per-document or per-block function over index data out of
// -fstack-protector (see CMakeLists.txt). Its stack buffers must be bounded by
// the index format, never sized or filled from request bytes.
#if defined(__has_attribute)
#  if __has_attribute(no_stack_protector)
#    define LUXIR_NO_STACK_PROTECTOR __attribute__((no_stack_protector))
#  endif
#endif
#ifndef LUXIR_NO_STACK_PROTECTOR
#  define LUXIR_NO_STACK_PROTECTOR
#endif

// Load/store a scalar through bytes that may be unaligned - mapped file data at
// an offset we do not control, or a MemPool entry that starts wherever the
// previous entry ended.  A plain `*(T*)p` on such bytes is UB even on x86:
// nothing faults, but the compiler is entitled to assume alignof(T) and to
// vectorize accordingly, and -fsanitize=alignment flags it.
//
// The obvious `T v; memcpy(&v, p, sizeof v); return v;` compiles to the same
// single load once optimized, but it needs a local, and the local is not free
// in the builds we run tests in: at -O0 `-ftrivial-auto-var-init=pattern`
// stores a fill pattern into it before the copy overwrites it, and ASan gives
// it a shadow-checked fake stack slot (__asan_stack_malloc). Reading through a
// 1-aligned type has no local at all, so every build gets the plain load.
// always_inline, not just inline: at -O0 nothing is inlined by default, and a
// call here would cost more than the local it removes.
// The aligned(1) typedef only lowers the alignment of a scalar: on a struct
// the attribute can only raise it, so a struct goes through memcpy.
#if defined(__GNUC__)
template <class T>
[[gnu::always_inline]] inline T loadUnaligned(const void* p) {
  if constexpr (std::is_scalar_v<T>) {
    typedef T __attribute__((__aligned__(1))) unaligned_t;
    return *reinterpret_cast<const unaligned_t*>(p);
  } else {
    T value;
    memcpy((void*)&value, p, sizeof(value));
    return value;
  }
}
template <class T>
[[gnu::always_inline]] inline void storeUnaligned(void* p, T value) {
  if constexpr (std::is_scalar_v<T>) {
    typedef T __attribute__((__aligned__(1))) unaligned_t;
    *reinterpret_cast<unaligned_t*>(p) = value;
  } else {
    memcpy(p, (const void*)&value, sizeof(value));
  }
}
#else
template <class T>
LUXIR_INLINE inline T loadUnaligned(const void* p) {
  T value;
  memcpy(&value, p, sizeof(value));
  return value;
}
template <class T>
LUXIR_INLINE inline void storeUnaligned(void* p, T value) {
  memcpy(p, &value, sizeof(value));
}
#endif

template<typename... Args>
inline void unused(Args &&...) {}

// Grow a vector to exactly n elements.  A growing resize() alone allocates
// max(2*size, n) (libstdc++ _M_check_len), overshooting a deliberately capped
// growth schedule on its final step; reserving first makes the cap real.
template<typename T>
inline void resizeExact(std::vector<T>& v, size_t n) {
  v.reserve(n);
  v.resize(n);
}

// generic vector ostream
template<typename T>
std::ostream &operator<<(std::ostream &out, const std::vector<T> &v) {
  out << '[';
  for (size_t i = 0; i < v.size(); i++) {
    if (i != 0) out << ", ";
    out << v[i];
  }
  out << ']';

  /*** alternative
  out << '[';
  std::copy (v.begin(), v.end(), std::ostream_iterator<T>(out, ", "));
  out << ']';
  ***/

  return out;
}


class Hash {
private:
  static constexpr uint32_t FVN_Prime = 0x01000193; //   16777619
  static constexpr uint32_t FVN_Seed = 0x811C9DC5; // 2166136261

public:
  /// fnv1a hash, descent for hash tables with short keys.
  // We could do better if we knew it was safe to read up to 8 bytes before/after the data...
  // see wyhash (safety=0) and fvn1a-pippin
  static inline uint32_t fvn1a(const void *data, size_t numBytes, uint32_t hash = FVN_Seed) {
    auto ptr = (const unsigned char *) data;
    while (numBytes--)
      hash = (*ptr++ ^ hash) * FVN_Prime;
    return hash;
  }


//-----------------------------------------------------------------------------
// MurMurHash2 (MurmurHash64A), by Austin Appleby, originally in the public domain.
// https://github.com/aappleby/smhasher/blob/master/src/MurmurHash2.cpp
// This version has just been slightly modified to get rid of compiler / IDE warnings & suggestions.
// Does unaligned loads and produces different values on little/big endian.
  static constexpr uint64_t MurmurHash64A(const void * key, size_t len, uint64_t seed)
  {
    const uint64_t m = 0xc6a4a7935bd1e995;
    const int r = 47;

    uint64_t h = seed ^ (len * m);

    auto data = (const uint64_t *)key;
    auto end = data + (len/8);

    while(data != end)
    {
      uint64_t k = *data++;

      k *= m;
      k ^= k >> r;
      k *= m;

      h ^= k;
      h *= m;
    }

    auto data2 = (const unsigned char*)data;

    switch(len & 7)
    {
      case 7: h ^= uint64_t(data2[6]) << 48; [[fallthrough]];
      case 6: h ^= uint64_t(data2[5]) << 40; [[fallthrough]];
      case 5: h ^= uint64_t(data2[4]) << 32; [[fallthrough]];
      case 4: h ^= uint64_t(data2[3]) << 24; [[fallthrough]];
      case 3: h ^= uint64_t(data2[2]) << 16; [[fallthrough]];
      case 2: h ^= uint64_t(data2[1]) << 8; [[fallthrough]];
      case 1: h ^= uint64_t(data2[0]);
        h *= m;
    };

    h ^= h >> r;
    h *= m;
    h ^= h >> r;

    return h;
  }

  // General purpose fast hash for internal use in hash tables. Is not guaranteed to be
  // stable across releases, runs, or on different architectures, so do not use
  // in file formats / APIs that require it.
  static inline uint64_t hash(const void * key, size_t len, uint64_t seed = 0) {
    // return MurmurHash64A(key, len, seed);
    // return fvn1a(key, len, FVN_Seed+seed);
    // return XXH64(key, len, seed);
    return XXH3_64bits_withSeed(key, len, seed);
  }

};

}
