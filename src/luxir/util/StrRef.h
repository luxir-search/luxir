// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

//
// StrRef was the same speed as PackedTerm when all terms were length 16
// When length was changed to 4+(i&0xf) (i.e. between 4 and 19 bytes), things
// got slower for both (branch prediction on hashcode?), but StrRef was about
// 18% faster.  Is this because the length can be compared before any memory
// is fetched?  If so, that's not a realistic speedup due to the unrealistic distribution
// of term lengths.
//
// Another alternative: store upper bits of hash code (i.e. those not used to find bucket)
// in the pointer instead for a fast != (or store hash along with key in the table for faster rehashing?)
//  Do probes based on hash (in a separate column) until an equal hash code is found, then check key?
//  But from a cache perspective, having the hash next to the key pointer should be more efficient.
// or just decrease the average load factor in the hash table to reduce collisions???
//
// TODO: try a bigger string with a pointer, length, and hash?
// Making the load factor of the table much bigger (.875) only decreased performance by 3%... this
// is probably because collisions are unrealistically too cheap because of the
// unrealistic uniform distribution of lengths.  Need a more realistic test!
//
// It's also very possible that rehashing is taking up a lot of time.
// 1M keys starting at table size of 4, PackedTerm impl
//   build keys/sec=3.90999e+06 lookup keys/sec=7.60231e+06
// 1M keys starting at table size of 4, StrRef impl:
//   build keys/sec=4.47021e+06 lookup keys/sec=9.4353e+06
// 1M keys starting at table size of 1<<21 (no resize necessary)
//   build keys/sec=9.37673e+06 lookup keys/sec=9.18923e+06
//

#include <memory>
#include <array>
#include <optional>
#include <string.h>
#include <vector>
#include <tuple>
#include <algorithm>
#include <assert.h>
#include <concepts>
#include <type_traits>
#include "luxir_util.h"
#include "MemPool.h"

namespace luxir {

enum class TermPolicy { HASH128, TRUNCATE, REJECT };

// the general implementation to use for a non-owning Term references.
class PackedTerm;

using TermRef = PackedTerm;


// most x86_64 processors only use the lower 48 bits of pointers.  The upper bits (48 through 63) must all be 1 or 0
// and must match the sign of the 47th bit (the processor will throw an exception if this is not the case)
class StrRef {
  int64_t x;
public:
  static const uint32_t SIZE_BITS = 16;
  static const uint32_t MAX_SIZE = (1 << SIZE_BITS) - 1;

  static uint32_t getMaxSize(uint32_t size) { return size; }

  static uint32_t getExactSize(uint32_t size) { return size; }

  // returns the number of bytes written to the target
  static int write(char *target, const void *data, int sz) {
    memcpy(target, data, (size_t) sz);
    return sz;
  }

  StrRef() {}

  // expert: should already point to an instance of this type
  void init(void *data, uint32_t size) {
    assert((size & 0xffff0000) == 0);
    x = (reinterpret_cast<int64_t>(data) << SIZE_BITS) + size;
  }

  // expert: should already point to an instance of this type
  StrRef(void *data, uint32_t size) {
    init(data, size);
  }

  StrRef(MemPool &target, const void *data, uint32_t len) {
    assert((len & 0xffff0000) == 0);
    auto p = target.alloc(len);
    memcpy(p, data, len);
    init(p, len);
  }


  void *ptr() const {
    // Do a signed shift so we get the correct sign extension (all bits above the 48th bit
    // must match the 48th bit).  Most operating systems I know of use the "0" half of the address
    // space for user-space, but the signed extension is free anyway for our purposes here (unless
    // directly storing the top 16 bits is cheaper since no shift is needed?)
    return reinterpret_cast<void *>(x >> SIZE_BITS);
  }

  uint32_t size() const { return (uint16_t) x; }

  bool operator==(const StrRef &other) const {
    return size() == other.size() && memcmp(ptr(), other.ptr(), size());
  }

  bool isNull() const { return x == 0; }

  size_t hash_value() const {
    return Hash::hash(ptr(), size());
  }

  // compare to raw bytes
  bool equals(const void *data, int len) const {
    return (int) size() == len && memcmp(ptr(), data, (size_t) len) == 0;
  }

  int compare(const StrRef &other) const {
    auto sz1 = size();
    auto sz2 = other.size();

    int cmp = memcmp(ptr(), other.ptr(), (size_t) std::min(sz1, sz2));
    return cmp != 0 ? cmp : ((int) sz1 - (int) sz2); // IMPORTANT: cast sizes to signed values so we can get negatives
  }

  bool operator<(const StrRef &other) const {
    return compare(other) < 0;
  }


  friend std::ostream &operator<<(std::ostream &out, const StrRef &term) {
    if (term.isNull()) {
      out << "(null)";
    } else {
      out.write((const char *) term.ptr(), term.size());
    }
    return out;
  }
};


class PackedTerm;

/// A lazy PackedTerm like a string_view meant for heterogeneous lookup in containers via try_emplace.
/// This is a reference to data that can optionally be used to create a durable PackedTerm by copying the data into
/// the MemPool target.  The lifetime of "data" should outlive the LazyPackedTerm.
class LazyPackedTerm final {
  MemPool &target;
  const void* data_;
  uint32_t size_;
public:
  LazyPackedTerm(MemPool &target, const void *data, uint32_t size) : target(target), data_(data), size_(size) {}
  const char* data() const { return (const char*) data_; }
  uint32_t size() const { return size_; }
  MemPool& targetPool() const { return target; }

  operator std::string_view() const noexcept { return std::string_view(data(), size()); }
};

// A term has a byte of size (0-255) followed directly by the data.
// NOTE: if this is overlaid over zeroes, isNull() will return true.
// By default, *no* initialization is done.
class PackedTerm {
  char *ptr_;
public:
  static constexpr uint32_t MAX_LEN = 255;  // maximum length of the string bytes (not including the size byte)
  static constexpr uint32_t MAX_BYTES = MAX_LEN + 1; // the maximum number of bytes in the data, including the size byte
  static constexpr uint32_t HASH128_CHARS = 25;
  static constexpr uint32_t HASH128_PREFIX_LEN = MAX_LEN - HASH128_CHARS;
  using TermBuffer = std::array<char, MAX_LEN>;
  static constexpr uint32_t getMemSize(uint32_t size) noexcept { return size + 1; }
  static constexpr uint32_t getExactMemSize(uint32_t size) noexcept { return size + 1; }

  // Fitting a term over MAX_LEN (truncate or hashTail) never yields fewer than
  // MIN_FITTED_LEN bytes: truncate backs over at most the three continuation
  // bytes a UTF-8 sequence can have, and a hash tail is such a prefix plus
  // HASH128_CHARS.  So a term below MIN_FITTED_LEN is its source value, while
  // one at or above it may be a fitted term or a genuine value of that length;
  // consumers that need the source (stored retrieval) re-read those rows.
  static constexpr uint32_t MIN_FITTED_LEN = MAX_LEN - 3;
  static_assert(HASH128_PREFIX_LEN - 3 + HASH128_CHARS == MIN_FITTED_LEN);
  inline static bool mayBeFitted(std::string_view term) noexcept { return term.size() >= MIN_FITTED_LEN; }

  // Truncate term bytes to limit so they fit the one-byte length, backing up
  // over at most three UTF-8 continuation bytes so the cut cannot split a
  // valid multi-byte sequence (a longer, invalid continuation run is cut where
  // it stands).  The bound keeps the result at or above limit - 3 (see
  // MIN_FITTED_LEN).  Term consumers (index handlers, query building) apply
  // this at their boundary; producers (tokenizers, filters) never deal with
  // the limit.
  inline static std::string_view truncate(std::string_view term, uint32_t limit = MAX_LEN) noexcept {
    if (term.size() <= limit) return term;
    uint32_t len = limit;
    uint32_t floor = limit > 3 ? limit - 3 : 0;
    while (len > floor && ((unsigned char) term[len] & 0xC0) == 0x80) len--;
    return term.substr(0, len ? len : limit);
  }

  // The returned view borrows term or scratch. Rejection returns nullopt so
  // callers can report their field/operation context before appending anything.
  // Only the length check is inline; the hash path is rare and lives out of line.
  inline static std::optional<std::string_view> fitTerm(
      TermPolicy policy, std::string_view term, TermBuffer& scratch) noexcept {
    if (term.size() <= MAX_LEN) return term;
    if (policy == TermPolicy::REJECT) return std::nullopt;
    if (policy == TermPolicy::TRUNCATE) return truncate(term);
    assert(policy == TermPolicy::HASH128);
    return hashTail(term, scratch);
  }

  // Persisted format: unseeded XXH3_128bits of the WHOLE term, taken as one
  // 128-bit big-endian number (high64 then low64) and written as exactly 25
  // base36 digits (0-9a-z, zero padded, most significant first), appended to
  // the first HASH128_PREFIX_LEN bytes (UTF-8 boundary). Digits and lowercase
  // ASCII letters are fixed points of every normalizer and case fold, so a
  // returned term resubmitted through its field lands on the same term. Never
  // change this hash, byte order, alphabet, or prefix budget for HASH128.
  // Defined in StrRef.cpp and kept out of line: over-limit terms are rare and
  // the hash and encoding must not be inlined into every term consumer.
  [[gnu::noinline, gnu::cold]]
  static std::string_view hashTail(std::string_view term, TermBuffer& scratch) noexcept;

  // Patterns cannot reconstruct a hash suffix. Beyond the kept literal
  // prefix they conservatively match every term with that prefix.
  inline static std::string_view fitPrefix(TermPolicy policy, std::string_view prefix) noexcept {
    return truncate(prefix, policy == TermPolicy::HASH128 ? HASH128_PREFIX_LEN : MAX_LEN);
  }

  // returns the number of bytes written to the target... either sz+1 or sz+2
  inline static uint32_t write(char *target, const void *data, uint32_t sz) noexcept {
    // A longer value silently wraps the single length byte and corrupts whatever
    // structure the term lands in; callers must enforce the limit first.
    assert(sz <= MAX_LEN);
    target[0] = sz;
    memcpy(target + 1, data, (size_t) sz);
    return sz + 1;
  }

  inline static char *write(MemPool &targetPool, const void *data, uint32_t sz) {
    auto totalSz = getExactMemSize(sz);
    auto target = targetPool.alloc(totalSz);
    write(target, data, sz);
    return target;
  }

  // NOTE: default constructor of PackedTerm does not initialize object.
  PackedTerm() {}

  // these constructors copy data into the target pool
  PackedTerm(MemPool &target, const void *data, uint32_t len) {
    ptr_ = write(target, data, len);
  }
  PackedTerm(MemPool &target, std::string_view s) {
    ptr_ = write(target, s.data(), s.size());
  }
  // making this explicit didn't work for boost::unordered_flat_map try_emplace with heterogeneous lookup
  explicit PackedTerm(const LazyPackedTerm& lazy) {
    ptr_ = write(lazy.targetPool(), lazy.data(), lazy.size());
  }

  // Expert: Copies this PackedTerm to the target.  The target should have at least the same
  // memory size as this PackedTerm.  The target length is ignored and then overwritten.
  // The number of bytes written is returned.
  uint32_t copyTo(PackedTerm& target) const noexcept {
    auto nbytes = getMemSize(size());
    memcpy(target.ptr_, ptr_, nbytes);
    return nbytes;
  }

  // expert: should already point to an instance of this type
  void init(void *ptr, uint32_t size) noexcept {
    ptr_ = reinterpret_cast<char *>(ptr);
  }

  // expert: should already point to an instance of this type, and a copy of the data is *not* made.
  explicit PackedTerm(void *ptr) noexcept : ptr_(reinterpret_cast<char *>(ptr)) {}

  // expert: should already point to an instance of this type. The passed size is set for this term.
  explicit PackedTerm(void *ptr, uint32_t size) noexcept : ptr_(reinterpret_cast<char *>(ptr)) {
    *(unsigned char*)ptr_ = size;
  }

  // expert: a pointer to the start of the data... not to the first byte of the string!
  void *ptr() const noexcept { return (void *) ptr_; }

  // the number of bytes in the value, not including the bytes to encode the length
  uint32_t size() const noexcept {
    return *(unsigned char *) ptr_;
  }
  bool empty() const noexcept { return size() == 0; }

  char *data() const noexcept {
    return ptr_ + 1;
  }

  // returns the unpacked term as a pair of pointer,size
  std::tuple<const char *, uint32_t> unpack() const noexcept {
    return {ptr_ + 1, size()};
  };

  // expert: Up to you not to misuse this.
  void setSize(uint32_t sz) noexcept { ptr_[0] = (char) sz; }

// TODO: do this in a more standard way
  std::size_t hash_value() const noexcept {
    return Hash::hash(ptr_ + 1, size());
  }

  bool isNull() const noexcept { return ptr_ == nullptr; }

  // size of both the length and the data
  uint32_t memorySize() const noexcept {
    return size() + 1;
  }

  bool operator==(const PackedTerm &other) const noexcept {
    auto sz1 = size();
    auto sz2 = other.size();

    if (sz1 != sz2) {
      return false;
    }

    // TODO: make sure memcmp is faster/equal to a loop for likely small strings
    return memcmp(ptr_ + 1, other.ptr_ + 1, sz1) == 0;
  }

  explicit operator std::string_view() const noexcept { return std::string_view(data(), size()); }

  inline friend int operator<=>(const PackedTerm &a, const PackedTerm &b) noexcept {
    int datacmp = memcmp(a.data(), b.data(), std::min(a.size(), b.size()));
    return (datacmp != 0) ? datacmp : ((int) a.size() - (int) b.size());
  }

  inline unsigned char operator[](size_t offset) const noexcept {
    return ptr_[offset+1];
  }

    // functors for use with boost sort
  struct lessthan {
    inline bool operator()(const PackedTerm& x, const PackedTerm& y) const noexcept {
      return x < y;
    }
  };
  struct bracket {
    inline unsigned char operator()(const PackedTerm& x, size_t offset) const noexcept{
      return x.ptr_[offset+1];
    }
  };
  struct getsize {
    inline size_t operator()(const PackedTerm& x) const noexcept { return x.size(); }
  };

  friend std::ostream &operator<<(std::ostream &out, const PackedTerm &term) {
    if (term.isNull()) {
      out << "(null)";
    } else {
      // TODO: perhaps escape unprintable bytes?
      auto[p, sz] = term.unpack();
      out.write(p, sz);
    }
    return out;
  }

};

// NOTE: comparators with const char* are not supported as we are dealing with binary data
// which has explicit lengths (and accidental use would lead to bugs)
/*
inline int operator<=>(const PackedTerm &a, const PackedTerm &b) {
  int datacmp = memcmp(a.data(), b.data(), std::min(a.size(), b.size()));
  return (datacmp != 0) ? datacmp : ((int) a.size() - (int) b.size());
}
*/

template<typename StringType>
  requires (!std::is_base_of_v<PackedTerm, std::remove_cvref_t<StringType>>
            && !std::same_as<std::remove_cvref_t<StringType>, PackedTerm>)
// StringType just needs size() and data().... which std::string and std::string_view both have.
inline bool operator==(const PackedTerm &p, const StringType &s) noexcept {
  auto[data, sz] = p.unpack();
  if (sz != s.size()) return false;
  return memcmp(data, s.data(), sz) == 0;
}

template<typename StringType>
  requires (!std::is_base_of_v<PackedTerm, std::remove_cvref_t<StringType>>
            && !std::same_as<std::remove_cvref_t<StringType>, PackedTerm>)
inline bool operator==(const StringType &s, const PackedTerm &p) noexcept {
  return p == s;
}

template<typename StringType>
  requires (!std::is_base_of_v<PackedTerm, std::remove_cvref_t<StringType>>
            && !std::same_as<std::remove_cvref_t<StringType>, PackedTerm>)
inline int operator<=>(const PackedTerm &p, const StringType &s) noexcept {
  auto[data, sz] = p.unpack();
  int datacmp = memcmp(data, s.data(), std::min((int) sz, (int) s.size()));
  return (datacmp != 0) ? datacmp : ((int) sz - (int) s.size());
}

// Hashers and Comparators to use for heterogeneous lookup.
struct PackedTermHash {
  using is_transparent = void;
  size_t operator()(const char* data, size_t len) const noexcept {
    return Hash::hash(data, len);
  }
  size_t operator()(const PackedTerm& term) const noexcept {
    return (*this)(term.data(), term.size());
  }
  size_t operator()(const LazyPackedTerm& term) const noexcept {
    return (*this)(term.data(), term.size());
  }
  size_t operator()(const std::string& str) const noexcept {
    return (*this)(str.data(), str.size());
  }
  size_t operator()(std::string_view str) const noexcept {
    return (*this)(str.data(), str.size());
  }
  size_t operator()(const char* str) const noexcept {
    return (*this)((std::string_view)str);
  }
};

struct PackedTermEqual {
  using is_transparent = void;
  bool operator()(const PackedTerm& lhs, const PackedTerm& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(const PackedTerm& lhs, const LazyPackedTerm& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(const LazyPackedTerm& lhs, const PackedTerm& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(const PackedTerm& lhs, std::string_view rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(std::string_view lhs, const PackedTerm& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(const PackedTerm& lhs, const std::string& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(const std::string& lhs, const PackedTerm& rhs) const noexcept {
    return lhs == rhs;
  }
  bool operator()(std::string_view lhs, std::string_view rhs) const noexcept {
    return lhs == rhs;
  }
};


//
// TODO: experimental and in progress string_view with short string optimization (can store strings of length 15 inline)
// May result in better cache locality, esp when sorting a large list of strings, provided many are under length 15.
// Would hurt otherwise (like a uuid that is always over.)
// We could have a separate string pool to make it easier to keep the lifetime of a bunch of strings together.
// TODO: how to tell compiler that this is trivially relocatable?
//
class sso_stringview {
  // NOTE: this class
  struct remote_type {
    uint32_t size;
    uint32_t cached_hash;  // Should we do this? Eagerly?
    const char *ptr;  // little-endian, the last byte (high byte) will be 0 with normal addressing
  };

  union {
    remote_type remote;
    char local[sizeof(remote)];
  } u;

  static_assert(sizeof(u) <= 16);

  // Look at this byte to find the local size plus 1 (to enable storing a zero lengh string)
  // We could also support the idea of a null value (if remote.ptr is 0)
  constexpr static uint64_t size_idx = sizeof(remote_type) - 1;

  bool isLocal() const {
    return u.local[size_idx];
  }

public:

  uint32_t size() const {
    return u.local[size_idx] ? u.local[size_idx] + 1 : u.remote.size;
  }

  const char *data() const {
    return isLocal() ? u.local : u.remote.ptr;
  }

  // returns the pointer,size pair
  std::tuple<const char *, uint32_t> unpack() const {
    if (u.local[size_idx]) {
      return {u.local, u.local[size_idx] + 1};
    } else {
      return {u.remote.ptr, u.remote.size};
    }
  };

  bool operator==(const sso_stringview &other) const {
    // code if we had 64 bit size field
    // if (u.remote.size != other.u.remote.size) return false;

    // compare both size and hash code at once.
    if (loadUnaligned<uint64_t>(this) != loadUnaligned<uint64_t>(&other)) return false;

    // at this point, either remote sizes match, or first 8 bytes of local sizes match.
    if (u.remote.ptr == other.u.remote.ptr)
      return true;  // if true, either pointing at same remote string, or all bytes match of local strings.
    // only way for strings to match now is if they are both remote.
    if (isLocal() || other.isLocal()) return false;
    // if one of the pointers was null, then the size would not have matched (i.e. no null check needed)
    return memcmp(u.remote.ptr, other.u.remote.ptr, u.remote.size) == 0;
  }

  int operator<=>(const sso_stringview &other) const {
    auto[a, alen] = this->unpack();
    auto[b, blen] = other.unpack();
    int datacmp = memcmp(a, b, std::min(alen, blen));
    return (datacmp != 0) ? datacmp : ((int) alen - (int) blen);
  }


  // TODO: constructors that point to a pool, copy operators that point to a pool
  // and only copy if the string can't be inlined (isLocal==true).

};

// Another string alternative could inline up to 7 byte strings in the pointer

} // end namespace


namespace std {
template<>
struct hash<luxir::PackedTerm> {
  typedef luxir::PackedTerm argument_type;
  typedef std::size_t result_type;

  result_type operator()(const argument_type &val) const {
    return val.hash_value();
  }
};
}

namespace std {
template<>
struct hash<luxir::StrRef> {
  typedef luxir::StrRef argument_type;
  typedef std::size_t result_type;

  result_type operator()(const argument_type &val) const {
    return val.hash_value();
  }
};
}
