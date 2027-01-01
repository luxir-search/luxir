// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstdint>
#include <vector>
#include <span>
#include <bit>
#include <cstring>
#include <memory>
#include <memory_resource>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <assert.h>

#if defined(__BMI2__) || defined(__AVX2__)
#include <immintrin.h>
#endif

#include "luxir/util/BranchlessSearch.h"
#include "luxir/util/encoding.h"


namespace screaming {
// Screaming bitsets... a play on (and inspired by) Roaring Bitmaps

// Galloping (exponential) lower_bound over [lo, hi): probe lo[1], lo[2], lo[4]...
// until we bracket key, then binary-search the bracket.  Returns the first
// element >= key (== std::lower_bound), but adapts to how far ahead key sits:
// O(log distance) instead of O(log n).  This is what the SPARSE advance wants -
// a forward iterator skipping by small amounts finds the target right next to
// the cursor, touching only nearby (warm) lines.  ~3x faster than a full binary
// search for small skips (the common case, since small skips mean more advances).
template <typename T>
const T* gallopLowerBound(const T* lo, const T* hi, const T& key) noexcept {
  size_t n = (size_t)(hi - lo);
  if (n == 0) return lo;
  size_t bound = 1;
  while (bound < n && lo[bound] < key) bound <<= 1;
  size_t loIdx = bound >> 1;                  // last offset known < key (or 0)
  size_t hiIdx = bound < n ? bound + 1 : n;   // bracket end (exclusive)
  return std::lower_bound(lo + loIdx, lo + hiIdx, key);
}

// Index/projection form for monotonic encoded sources that do not expose a
// contiguous value array. The caller can carry the returned index forward for
// the next increasing key, preserving the same O(log distance) behavior.
template <typename T, typename ValueAt>
int64_t gallopLowerBound(int64_t lo, int64_t hi, const T& key,
                         ValueAt&& valueAt) {
  if (lo >= hi) return lo;
  if (valueAt(lo) >= key) return lo;

  int64_t lastLess = lo;
  int64_t distance = hi - lo;
  int64_t step = 1;
  while (step < distance) {
    int64_t probe = lo + step;
    if (valueAt(probe) >= key) break;
    lastLess = probe;
    if (step > distance / 2) {
      step = distance;
    } else {
      step <<= 1;
    }
  }

  int64_t first = lastLess + 1;
  int64_t end = step < distance ? lo + step + 1 : hi;
  while (first < end) {
    int64_t mid = first + ((end - first) >> 1);
    if (valueAt(mid) < key) first = mid + 1;
    else end = mid;
  }
  return first;
}

// Which of the count words from words on, at most 8, are not zero, as a mask.
// Reads no other word, and costs the same wherever the array starts.
inline uint32_t nonzeroWords(const uint64_t* words, int32_t count) {
  assert(count > 0 && count <= 8);
#if defined(__AVX512F__)
  auto valid = (__mmask8)(0xffu >> (8 - count));
  __m512i group = _mm512_maskz_loadu_epi64(valid, words);
  return _mm512_test_epi64_mask(group, group);
#else
#if defined(__AVX2__)
  if (count == 8) {
    auto zeros = [&](int32_t at) {
      __m256i half = _mm256_loadu_si256((const __m256i*)(words + at));
      return (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(
          _mm256_cmpeq_epi64(half, _mm256_setzero_si256())));
    };
    return 0xffu ^ (zeros(0) | zeros(4) << 4);
  }
#endif
  uint32_t found = 0;
  for (int32_t i = 0; i < count; i++) found |= (uint32_t)(words[i] != 0) << i;
  return found;
#endif
}

// The first of words [from, to) that is not zero, or to. A near one is found by
// branches, which the CPU mostly predicts, a far one by groups.
inline int32_t nextNonzeroWord(const uint64_t* words, int32_t from, int32_t to) {
  for (int32_t near = std::min(from + 4, to); from < near; from++) {
    if (words[from] != 0) return from;
  }
  for (; to - from >= 8; from += 8) {
    uint32_t found = nonzeroWords(words + from, 8);
    if (found != 0) return from + std::countr_zero(found);
  }
  if (from == to) return to;
  uint32_t found = nonzeroWords(words + from, to - from);
  return found != 0 ? from + std::countr_zero(found) : to;
}

// Design:
//   - Need ability to efficiently find the rank of a value (i.e. the number of values that come before it)
//     Motivation: bitsets are often used with parallel arrays (i.e. doc values, where each entry has a document id
//     represented by the bitset, and then a separate list of dense values.  We need to know the index into those
//     dense values.)
//   - Need to represent "mostly full" cases as efficiently as "mostly empty" cases.
//   - Minimal size for small sets since we could have many sparse fields, or many bitsets in a very small segment.


// Bucket descriptor:
//   2:[high 16 bits]  2:[cardinality-1] 4:[ byte offset to container ]
// if cardinality is max, store nothing (offset is meaningless)
// if cardinality is 1 or 2, we could inline those values in the offset. (set the pointer to the offset itself... no need to change nextValue code)
// if cardinality is 65536-(1 or 2) then we could inline the negative in the offset
// since offsets will always be even, we have a spare bit there if we need it.
//
// Idea: if the bucket list itself is very dense, we could go ahead and make it direct mapped so random lookups would be faster.
// We would just need an extra bucket to signify that it's an empty bucket.
// Provide or deduce size from the reader?


// As in Solr, we need a bitset that doesn't hide its implementation.
// size (number of bits) should be an exact multiple of word_type
// word_type must be an unsigned type.
// Example  OpenBitSet<65536, uint64_t, uint32_t> mySet;
//
// This can also be used as the basis for dynamically sized bitsets, just
// don't use methods that rely on size.
template <uint64_t size_, typename word_type_, typename index_type_>
class OpenBitSet {
public:
  using word_type = word_type_;
  using index_type = index_type_;
  static constexpr uint64_t fixedSize = size_;
  static constexpr index_type sizeInBytes = fixedSize / 8;
  static constexpr index_type fixedNumWords = sizeInBytes / sizeof(word_type);
  // number of bits to shift to get the word index. std::bit_width is 1+log2(x), so sub 1 to get back to log2(x)
  static constexpr uint8_t wordShift = std::bit_width(sizeof(word_type) * 8) - 1; // shift to get word of index
  static constexpr word_type wordMask = sizeof(word_type) * 8 - 1;     // mask to get the bit index within a word
  static constexpr word_type allBitsSet = ~((word_type)(0));
  static constexpr index_type MAX_INDEX = std::numeric_limits<index_type>::max();  // maximum value for the index type
  word_type* words;

  OpenBitSet() = default;  // trivial constructor so this can be part of a union
  OpenBitSet(const OpenBitSet& other) = default;
  OpenBitSet& operator=(const OpenBitSet& other) = default;

  // Create a bitset view over existing memory.
  explicit OpenBitSet(word_type* pointer) : words(pointer) {
  }


  void set(index_type val) {
    assert(val >= 0 && (uint64_t)val < fixedSize);
    index_type wordIdx = val >> wordShift;
    uint8_t bitIdx = val & wordMask;
    words[wordIdx] |= (word_type)1 << bitIdx;
  }

  bool get(index_type val) const {
    assert(val >= 0 && (uint64_t)val < fixedSize);
    index_type wordIdx = val >> wordShift;
    uint8_t bitIdx = val & wordMask;
    return words[wordIdx] & ((word_type)1 << bitIdx);
  }

  // returns 0 or 1
  int getInt(index_type val) const {
    assert(val >= 0 && (uint64_t)val < fixedSize);
    index_type wordIdx = val >> wordShift;
    uint8_t bitIdx = val & wordMask;
    return (words[wordIdx] >> bitIdx) & 0x01;
  }


  // Returns the next set bit or MAX_INDEX if none exists.
  // Assumes that any unused high bits in the last word are cleared.
  // If that is not the case, this can return a value >= size.
  index_type nextSetBit(index_type val, index_type numWords = fixedNumWords) const {
    assert(val >= 0 && (uint64_t)val < fixedSize);
    index_type wordIdx = val >> wordShift;
    uint8_t bitIdx = val & wordMask;
    word_type word = words[wordIdx] >> bitIdx;

    if (word != 0) {
      return  val + std::countr_zero(word);
    }

    for (auto i = wordIdx + 1; i < numWords; i++) {
      word = words[i];
      if (word != 0) {
        auto foundIdx = std::countr_zero(word);
        return (i << wordShift) + foundIdx;
      }
    }

    return MAX_INDEX;
  }


  void clear() {
    std::memset(words, 0, sizeInBytes);
  }

  void flip(index_type numWords = fixedNumWords) {
    for (index_type i = 0; i<numWords; i++) {
      words[i] = ~words[i];
    }
  }

  // These are static so they can be used more easily in other contexts, with different offsets, etc.
  // Clearing the lowest set bit compiles to BLSR (x86) and avoids shift-count
  // bookkeeping (a >>= 64 on a full word would be UB).
  template <class Callable>
  static void visitZeroes(const word_type* words, index_type numWords, Callable callable) {
    for (index_type i=0; i<numWords; i++) {
      word_type word = ~words[i];  // flip bits and find the ones
      index_type base = i * (index_type)(sizeof(word_type) * 8);
      while (word != 0) {
        auto foundIdx = std::countr_zero(word);
        word &= word - 1;  // clear the lowest set bit
        callable(base + (index_type)foundIdx);
      }
    }
  }

  template <class Callable>
  static void visitOnes(const word_type* words, index_type numWords, Callable callable) {
    for (index_type i=0; i<numWords; i++) {
      word_type word = words[i];
      index_type base = i * (index_type)(sizeof(word_type) * 8);
      while (word != 0) {
        auto foundIdx = std::countr_zero(word);
        word &= word - 1;  // clear the lowest set bit
        callable(base + (index_type)foundIdx);
      }
    }
  }

  template <class Callable>
  static void visitOnes(uint64_t word, Callable callable) {
    while (word != 0) {
      auto foundIdx = std::countr_zero(word);
      word = word & (word - 1); // clears the lowest bit
      callable(foundIdx);
    }
  }

};


/// A bitset with int32_t for indexes with a size that is given at runtime.
/// FixedBitSet is non-owning. It only creates a view over existing memory.
class FixedBitSet : public OpenBitSet<std::numeric_limits<int32_t>::max(), uint64_t, int32_t> {
  using OBS = OpenBitSet;
  const int32_t nbits;
  const uint32_t nwords;
public:
  FixedBitSet(uint64_t* ptr, int32_t nbits) : OpenBitSet(ptr), nbits(nbits), nwords(sizeInWords(nbits)) {
    assert(nbits >= 0 && (uint64_t)nbits <= OBS::fixedSize);
    assert(ptr != nullptr || nbits == 0); // if nbits is 0, we can have a null pointer
  }

  /// number of words needed to store nbit bits
  static size_t sizeInWords(int32_t nbits) {
    assert(nbits >= 0);
    // since we went from signed to unsigned, we can add to sz without overflow issues.
    uint32_t numWords = ((uint32_t)nbits + sizeof(uint64_t)*8 - 1) / (sizeof(uint64_t) * 8); // round up to nearest word
    return numWords;
  }

  /// Allocate and return a bitset initialized with initialVal
  static std::unique_ptr<uint64_t[]> allocate(int32_t nbits, bool initialVal=false) {
    if (initialVal == false) {
      // guaranteed value-initialized, so will be all zeroes
      return std::make_unique<uint64_t[]>(sizeInWords(nbits));
    } else {
      // want all 1 bits.
      auto numWords = sizeInWords(nbits);
      auto ptr = std::make_unique_for_overwrite<uint64_t[]>(numWords);
      std::memset(ptr.get(), 0xFF, numWords * sizeof(uint64_t));

      auto usedBits = nbits % (sizeof(uint64_t) * 8);
      // clear the high bits that are not used with a right shift
      if (usedBits > 0) {
        auto unusedBits = sizeof(uint64_t) * 8 - usedBits;
        ptr[numWords - 1] >>= unusedBits;
      }
      return ptr;
    }
  }

  int32_t size() const {
    return nbits;
  }

  int32_t card() const {
    int32_t count = 0;
    for (uint32_t i = 0; i < nwords; i++) {
      count += std::popcount(words[i]);
    }
    return count;
  }

  // OR [from, to) into destination with bit 0 corresponding to from.
  // The final partial word is masked; destination words beyond the range are
  // untouched.
  void orRange(std::span<uint64_t> destination, int32_t from,
               int32_t to) const {
    assert(from >= 0 && to >= from && to <= nbits);
    assert((int64_t) destination.size() * 64 >= to - from);
    if (from == to) return;
    if (((from | to) & 63) != 0) {
      orUnalignedRange(destination, from, to);
      return;
    }
    const uint64_t* source = words + (from >> 6);
    int32_t count = (to - from) >> 6;
    for (int32_t i = 0; i < count; i++) destination[(size_t) i] |= source[i];
  }

private:
  // Whole-word windows are the common path. Keep arbitrary shifts and the
  // tail mask out of their callers' register frame and inline budget.
  [[gnu::noinline]] void orUnalignedRange(std::span<uint64_t> destination,
                                        int32_t from, int32_t to) const {
    assert(from >= 0 && to >= from && to <= nbits);
    int32_t bitCount = to - from;
    assert((int64_t) destination.size() * 64 >= bitCount);
    if (bitCount == 0) return;

    int32_t fullWords = bitCount >> 6;
    int32_t sourceWord = from >> 6;
    int32_t shift = from & 63;
    const uint64_t* source = words + sourceWord;
    // Keep the tail mask out of the word loop. A conditional on the last
    // word makes vectorization depend on matching source/destination
    // alignment, which changes with unrelated arena allocations.
    if (shift == 0) {
      for (int32_t i = 0; i < fullWords; i++) {
        destination[(size_t) i] |= source[i];
      }
    } else {
      for (int32_t i = 0; i < fullWords; i++) {
        destination[(size_t) i] |= (source[i] >> shift)
            | (source[i + 1] << (64 - shift));
      }
    }
    int32_t tailBits = bitCount & 63;
    if (tailBits != 0) {
      uint64_t sourceBits = source[fullWords] >> shift;
      if (shift != 0 && sourceWord + fullWords + 1 < (int32_t) nwords) {
        sourceBits |= source[fullWords + 1] << (64 - shift);
      }
      destination[(size_t) fullWords] |= sourceBits & ((1ULL << tailBits) - 1);
    }
  }

public:

  // Flip the first numWords words. Bits past size() stay clear.
  void flip(int32_t numWords) {
    assert(numWords >= 0 && (uint32_t)numWords <= nwords);
    OBS::flip(numWords);
    if ((uint32_t)numWords == nwords && (nbits & 63) != 0) {
      words[nwords - 1] &= (1ULL << (nbits & 63)) - 1;
    }
  }

  void flip() {
    flip((int32_t)nwords);
  }

  void set(int32_t index) {
    assert(index < nbits);
    OBS::set(index);
  }

  bool get(int32_t index) const {
    assert(index < nbits);
    return OBS::get(index);
  }

  bool operator[](int32_t index) const {
    assert(index < nbits);
    return OBS::get(index);
  }

  bool operator[](size_t index) const {
    return OBS::get((int32_t)index);
  }

  // returns 0 or 1
  int getInt(int32_t index) const {
    assert(index < nbits);
    return OBS::getInt(index);
  }

  // Returns the next set bit starting at the given index, or MAX_INDEX if none exists.
  index_type nextSetBit(int32_t index) const {
    assert(index < nbits);
    return OBS::nextSetBit(index, nwords);
  }

  // Bounded navigation must not scan an empty suffix beyond the caller's
  // window. The last word may straddle the limit; mask its result logically.
  index_type nextSetBit(int32_t index, int32_t limit) const {
    assert(index >= 0 && limit <= nbits);
    if (index >= limit) return OBS::MAX_INDEX;
    index_type found = OBS::nextSetBit(index, ((int64_t)limit + 63) >> 6);
    return found < (index_type)limit ? found : OBS::MAX_INDEX;
  }

  // Clear a bit at the given index
  void clear(int32_t index) {
    assert(index >= 0 && index < nbits);
    index_type wordIdx = index >> OBS::wordShift;
    uint8_t bitIdx = index & OBS::wordMask;
    words[wordIdx] &= ~((word_type)1 << bitIdx);
  }

  // Returns the next clear bit starting at the given index, or MAX_INDEX if none exists.
  index_type nextClearBit(int32_t index) const {
    assert(index >= 0 && index <= nbits);
    if (index >= nbits) return MAX_INDEX;  // words[] may end at nbits
    index_type wordIdx = index >> OBS::wordShift;
    uint8_t bitIdx = index & OBS::wordMask;
    
    // Check the current word first, starting from the given bit
    word_type word = ~words[wordIdx];  // invert to find clear bits
    word &= ~((word_type(1) << bitIdx) - 1);  // mask off bits before index
    
    if (word != 0) {
      int32_t result = (wordIdx << OBS::wordShift) + std::countr_zero(word);
      if (result < nbits) {
        return result;
      }
    }
    
    // Check subsequent words
    for (auto i = wordIdx + 1; (uint32_t)i < nwords; i++) {
      word = ~words[i];  // invert to find clear bits
      if (word != 0) {
        int32_t result = (i << OBS::wordShift) + std::countr_zero(word);
        if (result < nbits) {
          return result;
        }
      }
    }
    
    return MAX_INDEX;
  }
};


/// An owning implementation of FixedBitSet that allocates its own memory.
class RAMFixedBitSet : public FixedBitSet {
  using OBS = OpenBitSet;
public:
  std::unique_ptr<uint64_t[]> ownedWords;

  RAMFixedBitSet(int32_t nbits, bool initialVal=false) : FixedBitSet(allocate(nbits, initialVal).release(), nbits),
  ownedWords(words) {}
};


// The Screaming Bitset read-only implementation.  Use screaming::Builder to build one.
// This is currently limited to int32 indexes, hence only supports 2^31-1 bits.
// The largest value is reserved for NO_VALUE.
// We use a signed integer here to avoid unsigned bugs and for code that is simpler when
// there is a value below the first "real" value (i.e. iterators can be started at -1)
// and when the sentinel for NO_VALUE is above all other values.
class BitSet {
public:
  static constexpr uint8_t  BUCKET_BITS = 16;
  static constexpr uint32_t BUCKET_SIZE = 1 << BUCKET_BITS; // buckets should be 65536 wide, with all vals sharing top 16 bits
  static constexpr uint32_t BUCKET_MASK_UPPERBITS = 0xFFFFFFFF << BUCKET_BITS; // 0xFFFF0000
  static constexpr uint32_t BUCKET_SPARSE_MAX = BUCKET_SIZE / 8 / sizeof(uint16_t);   // max cardinality to express as sparse bucket
  static constexpr uint32_t BUCKET_NEG_MIN = BUCKET_SIZE - BUCKET_SIZE / 8; // min cardinality to express as neg set
  using Bits = OpenBitSet<BUCKET_SIZE, uint64_t, uint32_t>; // type for the bits only of a bit bucket
  static constexpr int32_t END = std::numeric_limits<int32_t>::max();

  static constexpr uint32_t RANK_INDEX_SHIFT = 3; // for a dense (bitset) block, store a cumulative popcnt every 8 words
  static constexpr uint32_t RANK_INDEX_ENTRIES = Bits::fixedNumWords >> RANK_INDEX_SHIFT; // uint16 entries in a dense block's rank index
  static constexpr uint32_t RANK_INDEX_SIZE = RANK_INDEX_ENTRIES * sizeof(uint16_t);
  static constexpr uint32_t RANK_INDEX_OFFSET = Bits::sizeInBytes;
  static constexpr uint32_t SPARSE_CONTAINER_SIZE = Bits::sizeInBytes;
  static constexpr uint32_t DENSE_CONTAINER_SIZE = Bits::sizeInBytes + RANK_INDEX_SIZE;

  // Serialized-format alignment invariant: the set's first byte must sit at an
  // 8-aligned address (writers pad their stream/buffer before the builder's
  // first byte), and every bucket block occupies a multiple of 8 bytes (the
  // builder pads sparse blocks; dense blocks are 8448 bytes).  Dense-bucket
  // words are therefore always 8-aligned in memory, which the compiler is
  // entitled to assume when it vectorizes word scans: GCC's AVX-512 nextSetBit
  // loop derives its aligned vector loads from uint64_t alignment, and a
  // byte-misaligned words pointer faults (#GP) - not just a slow path.  The
  // descriptor array lands 8-aligned by the same block padding.
  static constexpr uint32_t BLOCK_ALIGN = 8;
  static_assert(DENSE_CONTAINER_SIZE % BLOCK_ALIGN == 0,
                "dense blocks must preserve the block alignment invariant");

  // A dense bucket stores its bitset words immediately followed by a
  // cumulative-popcount rank index (RANK_INDEX_ENTRIES uint16s; see
  // Builder::flushBucket).  This is the single source of where that index lives:
  // Iterator::rank(), selectInBucket(), and the writer all locate it through here.
  // A pure reinterpret_cast, so it inlines to nothing - no cost to the rank() hot path.
  static const uint16_t* denseRankIndex(const Bits::word_type* words) {
    return reinterpret_cast<const uint16_t*>((const char*)words + RANK_INDEX_OFFSET);
  }
  static uint16_t* denseRankIndex(Bits::word_type* words) {
    return reinterpret_cast<uint16_t*>((char*)words + RANK_INDEX_OFFSET);
  }


  typedef struct {
    uint16_t upperBits; // upper 16 bits of all values in this bucket
    uint16_t size;      // cardinality of this bucket minus 1
    uint32_t offset;    // location of the data for this bucket
  } BucketDescriptor;

  static bool validSize(uint64_t start, uint64_t bytes, uint32_t docs, uint32_t maxDoc) {
    constexpr auto footer = sizeof(uint16_t);
    constexpr auto descriptor = sizeof(BucketDescriptor);
    auto minBuckets = luxir::ceilDiv(docs, (uint32_t)BUCKET_SIZE);
    auto maxBuckets = std::min(docs, luxir::ceilDiv(maxDoc, (uint32_t)BUCKET_SIZE));
    // A bucket takes at least one aligned block. Full dense buckets minimize
    // the number of payload bytes per represented doc.
    auto minPayload = luxir::ceilDiv((uint64_t)docs * DENSE_CONTAINER_SIZE, (uint64_t)BUCKET_SIZE);
    auto minBytes = footer + minBuckets * descriptor
        + std::max(minPayload, (uint64_t)minBuckets * BLOCK_ALIGN);
    auto maxBytes = footer + maxBuckets * descriptor
        + std::min((uint64_t)maxBuckets * DENSE_CONTAINER_SIZE, (uint64_t)docs * BLOCK_ALIGN);
    if (maxBuckets == 1) {
      auto payload = docs <= BUCKET_SPARSE_MAX
          ? luxir::alignUp(docs * sizeof(uint16_t), BLOCK_ALIGN) : DENSE_CONTAINER_SIZE;
      minBytes = maxBytes = footer + descriptor + payload;
    }
    return start % BLOCK_ALIGN == 0 && bytes >= minBytes && bytes <= maxBytes
        && (bytes - footer) % BLOCK_ALIGN == 0;
  }

  const char* start;
  const BucketDescriptor* descriptors;
  uint16_t nBuckets;

  BitSet() {
    // if nBuckets==0, none of the other pointers are touched
    nBuckets = 0;
  }

  explicit BitSet(const void* pointerToEnd) {
    set(pointerToEnd);
    /*
    nBuckets = *((uint16_t*)pointerToEnd - 1);
    descriptors = (BucketDescriptor*)((char*)pointerToEnd - sizeof(uint16_t) - nBuckets * sizeof(BucketDescriptor));
    // the size of all the buckets is the offset of the last bucket plus the size of that bucket
    auto lastDescriptor = descriptors[nBuckets - 1];
    auto sizeOfAllBuckets = lastDescriptor.offset + blockBytes(lastDescriptor);
    start = ((char*)descriptors) - sizeOfAllBuckets;
     */
  }

  void set(const void* pointerToEnd) {
    nBuckets = *((uint16_t*)pointerToEnd - 1);
    descriptors = (BucketDescriptor*)((char*)pointerToEnd - sizeof(uint16_t) - nBuckets * sizeof(BucketDescriptor));
    if (nBuckets == 0) {
      start = (const char*)descriptors;
      return;
    }
    // the size of all the buckets is the offset of the last bucket plus the size of that bucket
    auto lastDescriptor = descriptors[nBuckets - 1];
    auto sizeOfAllBuckets = lastDescriptor.offset + blockBytes(lastDescriptor);
    start = ((char*)descriptors) - sizeOfAllBuckets;
    assert((reinterpret_cast<uintptr_t>(start) & (BLOCK_ALIGN - 1)) == 0);
  }

  bool set(std::span<const char> bytes) {
    if (bytes.size() < sizeof(uint16_t)) return false;
    const auto* end = bytes.data() + bytes.size();
    uint16_t count;
    memcpy(&count, end - sizeof(count), sizeof(count));
    size_t footer = sizeof(count) + count * sizeof(BucketDescriptor);
    if (footer > bytes.size()) return false;
    auto payload = bytes.size() - footer;
    if (count) {
      BucketDescriptor last;
      memcpy(&last, bytes.data() + payload + (count - 1) * sizeof(last), sizeof(last));
      if (last.offset > payload || (size_t)blockBytes(last) != payload - last.offset) return false;
    } else if (payload != 0) {
      return false;
    }
    set(end);
    return true;
  }

  // Pair with advanceBounded when a supplied view has no structural proof.
  // Like set(), requires the last container to end at the directory.
  bool setBounded(std::span<const char> bytes) {
    if (bytes.size() < sizeof(uint16_t)) return false;
    auto footer = bytes.size() - sizeof(uint16_t);
    uint16_t count;
    memcpy(&count, bytes.data() + footer, sizeof(count));
    size_t directoryBytes = count * sizeof(BucketDescriptor);
    if (directoryBytes > footer || count > (uint32_t)END / BUCKET_SIZE + 1 ||
        (((uintptr_t)bytes.data() | footer) & (BLOCK_ALIGN - 1))) return false;
    auto payload = footer - directoryBytes;
    auto* directory = (const BucketDescriptor*)(bytes.data() + payload);
    if (count) {
      auto last = directory[count - 1];
      if (last.offset > payload || (size_t)blockBytes(last) != payload - last.offset) return false;
    } else if (payload != 0) {
      return false;
    }
    start = bytes.data();
    descriptors = directory;
    nBuckets = count;
    return true;
  }

  bool empty() const {
    return nBuckets == 0;
  }

  class Selector;
  class RankCursor;
  class Iterator {
    friend class Selector;
    const BitSet *set;  // could also try making a direct copy so there's no indirection?
    int32_t curr = -1;
    int32_t bucketIdx = -1;
    int32_t bucketBase = -1;
    int32_t bucketSize = 0;
    int32_t bucketRank = 0; // number of values in all previous buckets
    uint16_t lowerBits;

    typedef struct {
      uint16_t *values;
      int32_t index;
    } SparseBucket;

    typedef struct {
      Bits obs;
      // future: try caching currentword
      // Bits::word_type currWord;
      // uint16_t wordIdx;
      // uint8_t wordShift;  // how much currWord as been right shifted already
    } DenseBucket;

    union Bucket {
      SparseBucket sparse;
      DenseBucket bits;

      Bucket() : sparse{nullptr, -1} {}

      void setSparse(uint16_t* values) {
        std::construct_at(&sparse, SparseBucket{values, -1});
      }

      void setDense(Bits::word_type* words) {
        std::construct_at(&bits, DenseBucket{Bits(words)});
      }
    } bucket;

    // enum that takes 16 bits
    enum BucketType : std::uint8_t {
      SPARSE,
      DENSE
    };

    BucketType bucketType;

  public:
    Iterator(const BitSet &set) : set(&set) {
      bucketType = SPARSE;
      bucket.sparse.index = -1;
    }

    [[gnu::cold]] void reset() {
      curr = bucketIdx = bucketBase = -1;
      bucketSize = bucketRank = 0;
      lowerBits = 0;
      bucketType = SPARSE;
      std::construct_at(&bucket.sparse, SparseBucket{nullptr, -1});
    }

    int32_t val() const {
      return curr;
    }

    int32_t next() { return nextImpl<false>(); }

    [[gnu::noinline]] int32_t advance(int32_t target) { return advanceImpl<false>(target); }
    [[gnu::noinline]] int32_t advanceBounded(int32_t target) { return advanceImpl<true>(target); }

  private:
    template<bool Bounded>
    int32_t nextImpl() {
      switch (bucketType) {
        case SPARSE:
          if (bucket.sparse.index + 1 >= bucketSize) {  // this will trigger on first call
            return nextBucket<Bounded>();
          }
          return sparseNext();
        case DENSE:
          return denseNextMaybe<Bounded>();
      }
      std::unreachable();
    }

    // Out of line: inlined into a caller's per-candidate loop, the bucket
    // advance and gallop crowd out the loop's registers, and whether GCC
    // inlines it there flips with unrelated code in the translation unit.
    template<bool Bounded>
    [[gnu::always_inline]] int32_t advanceImpl(int32_t target) {
      // If it would make it faster, we could also implement skipping-only iterators where we don't mix next() and advance()
      // We could also build a bucket index if the set will be used many times for skipping.
      // We could also try using interpolation to estimate where the value may lie.
      assert(target > curr);
      int32_t targetBase = target & BUCKET_MASK_UPPERBITS;
      if (targetBase != bucketBase) {
        if (!advanceBucket<Bounded>(targetBase)) {
          curr = END;
          return curr;
        }
        if (bucketBase > targetBase) {
          // the current block we advanced to is larger than the target, so just return first doc of that block.
          return nextImpl<Bounded>();
        }
      }

      // now we are in the current block, but need to advance to the specific target within the block
      switch (bucketType) {
        case SPARSE: {
          // Galloping search from the cursor: a forward iterator usually skips a
          // small distance, so the target sits next to startPtr and gallop finds
          // it in O(log skip) touching only warm nearby lines (see gallopLowerBound).
          int lowerIdx = bucket.sparse.index + 1;
          const auto* startPtr = bucket.sparse.values + lowerIdx;
          const auto* endPtr = bucket.sparse.values + bucketSize;
          uint16_t lowerBits = (uint16_t) target;
          auto lowerBound = [&] {
            if constexpr (Bounded) {
              // The bounded walk also accepts in-range, unordered containers.
              return startPtr + gallopLowerBound(0, endPtr - startPtr, lowerBits,
                  [&](int64_t i) { return startPtr[i]; });
            } else {
              return gallopLowerBound(startPtr, endPtr, lowerBits);
            }
          }();
          if (lowerBound == endPtr) {
            // not found, so return the next val in the next bucket.
            return nextBucket<Bounded>();
          }
          bucket.sparse.index = lowerIdx + (lowerBound - startPtr) - 1; // back up one so we can use sparseNext()
          return sparseNext();
        }
        case DENSE:
          curr = target - 1;
          return denseNextMaybe<Bounded>();
      }
      std::unreachable();
    }


  public:
    // only valid if we are in a sparse bucket and there are more values to read in that bucket
    int32_t sparseNext() {
      uint16_t nextInBucket = bucket.sparse.values[++bucket.sparse.index];
      curr = bucketBase + nextInBucket;
      return curr;
    }

    // only valid if we are within a bitset bucket and there are more values
    int32_t denseNext() {
      auto localIndex = uint16_t(curr + 1);
      auto localFound = bucket.bits.obs.nextSetBit(localIndex);
      curr = localFound + bucketBase;
      return curr;
    }

    // only valid if we are within a bitset bucket, but we don't know if there is another value in this bucket
    // and may have to advance to the next bucket to get it.
    template<bool Bounded = false>
    int32_t denseNextMaybe() {
      int next = curr + 1;
      if (next < (int64_t)bucketBase + (int64_t)Bits::fixedSize) {
        auto localIndex = uint16_t(next);
        // if localIndex==0 then we wrapped
        auto localFound = bucket.bits.obs.nextSetBit(localIndex);
        if (localFound != Bits::MAX_INDEX) {
          curr = bucketBase + localFound;
          return curr;
        }
      }

      return nextBucket<Bounded>();
    }

    // OR the members in [min, max) into words, bit i for min + i, leaving out
    // any before val(). Moves to the first member at or past max, unless val()
    // is already there.
    void fillWords(std::span<uint64_t> words, int32_t min, int32_t max) {
      assert(min >= 0 && (int64_t)words.size() * 64 >= (int64_t)max - min);
      if (min >= max) return;
      if (curr < min) advance(min);
      while (curr < max) {
        if (bucketType == SPARSE) {
          const uint16_t* values = bucket.sparse.values;
          int32_t index = bucket.sparse.index;
          int32_t doc = curr;
          do {
            int32_t bit = doc - min;
            uint64_t* word = words.data() + (bit >> 6);
            int32_t shift = bit & 63;
            if (index + 63 < bucketSize && values[index + 63] - values[index] == 63 && max - doc >= 64) {
              // 64 members in a row: clustered fields hold long runs.
              *word |= ~0ULL << shift;
              if (shift != 0) word[1] |= ~0ULL >> (64 - shift);
              index += 63;
            } else {
              *word |= 1ULL << shift;
            }
            if (++index == bucketSize) break;
            doc = bucketBase + values[index];
          } while (doc < max);
          if (index == bucketSize) {
            nextBucket();
          } else {
            bucket.sparse.index = index;
            curr = doc;
          }
        } else {
          int32_t end = (int32_t)std::min<int64_t>(max, (int64_t)bucketBase + BUCKET_SIZE);
          orDense(words.data(), min, end);
          curr = end - 1;
          denseNextMaybe();
        }
      }
    }

    // NOTE: if one is calling next() followed by rank(), it's more efficient to just increment the previous rank by 1.
    // This is only useful in conjunction with advance.
    int32_t rank() {
      // If we always want rank on every advance, we could do this more efficiently by updating the rank
      // in the advance method.

      switch (bucketType) {
        case SPARSE:
          return bucketRank + bucket.sparse.index;
        case DENSE:
          // if bit buckets were 64 byte aligned, then every miniblock of 8 words would be exactly a cache line.
          auto localIndex = uint16_t(curr);
          auto rankIdx = localIndex >> (Bits::wordShift + RANK_INDEX_SHIFT);
          uint16_t* rankIndexArr = denseRankIndex(bucket.bits.obs.words);
          auto rankBase = rankIndexArr[rankIdx];
          // Now find the rank of words before the current word in our mini-block
          auto wordIndex = localIndex >> Bits::wordShift;
          constexpr uint16_t miniBlockMask = (1 << RANK_INDEX_SHIFT) - 1;
          for (auto i = wordIndex & ~miniBlockMask; i < wordIndex; i++) {
            rankBase += std::popcount(bucket.bits.obs.words[i]);
          }
          uint8_t bitIdx = localIndex & Bits::wordMask;
          // shift off our bit and everything higher to get the bits to the right
          // auto bitsToTheRight = bitIdx == 0 ? 0 : (bucket.bits.obs.words[wordIndex] << (sizeof(Bits::word_type)*8 - bitIdx));

          // REPLACEMENT: mask off our bit and all bits higher. This doesn't need a test for 0 and
          // compiles down to a single BZHI instruction (Intel Haswell-2013, AMD Excavator-2015)
          // Another alternative is word & ~(-1 << bitIdx), but it appears that gcc and clang recognize
          // these as equivalent.
          auto bitsToTheRight = bucket.bits.obs.words[wordIndex] & ((Bits::word_type(1) << bitIdx)-1);

          rankBase += std::popcount(bitsToTheRight);
          return bucketRank + rankBase;
      }
      std::unreachable();
    }


  protected:
    // OR this dense bucket's members in [curr, end) into words, bit i for min + i.
    [[gnu::noinline]] void orDense(uint64_t* words, int32_t min, int32_t end) const {
      assert(curr >= min && curr >= bucketBase && end > curr);
      const uint64_t* source = bucket.bits.obs.words;
      int32_t origin = min - bucketBase;  // the bucket's bit for bit 0; may be negative
      int32_t shift = origin & 63;
      int32_t offset = origin >> 6;
      // A word at either edge can reach outside the bucket.
      auto edge = [&](int32_t w) {
        int32_t at = offset + w;
        uint64_t bits = at >= 0 ? source[at] >> shift : 0;
        if (shift != 0 && at + 1 < (int32_t)Bits::fixedNumWords) bits |= source[at + 1] << (64 - shift);
        return bits;
      };
      int32_t first = (curr - min) >> 6;
      int32_t last = (end - 1 - min) >> 6;
      uint64_t firstMask = ~0ULL << ((curr - min) & 63);
      uint64_t lastMask = ~0ULL >> (63 - ((end - 1 - min) & 63));
      if (first == last) {
        words[first] |= edge(first) & firstMask & lastMask;
        return;
      }
      words[first] |= edge(first) & firstMask;
      if (shift == 0) {
        for (int32_t w = first + 1; w < last; w++) words[w] |= source[offset + w];
      } else {
        for (int32_t w = first + 1; w < last; w++) {
          words[w] |= (source[offset + w] >> shift) | (source[offset + w + 1] << (64 - shift));
        }
      }
      words[last] |= edge(last) & lastMask;
    }

    template<bool Bounded = false>
    int32_t nextBucket() {
      if (bucketIdx+1 >= set->nBuckets) {
        curr = END;
        return curr;
      }
      bucketRank += bucketSize; // bucketSize is the size of the current bucket, before we advance to the next.

      bucketSetup<Bounded>(bucketIdx + 1);
      return bucketType == SPARSE ? sparseNext() : denseNext();
    }

    template<bool Bounded = false>
    bool advanceBucket(int32_t targetBase) {
      uint16_t upperBits = targetBase >> BUCKET_BITS;
      for (int i=bucketIdx+1; i<set->nBuckets; i++) {
        bucketRank += bucketSize;
        auto desc = set->descriptors[i];
        bucketSize = desc.size + 1;
        if (desc.upperBits >= upperBits) {
          bucketSetup<Bounded>(i);
          return true;
        }
      }
      return false;
    }

    template<bool Bounded = false>
    void bucketSetup(int bucketIndex) {
      bucketIdx = bucketIndex;
      const BucketDescriptor& desc = set->descriptors[bucketIdx];
      if constexpr (Bounded) {
        auto payload = (uint64_t)((const char*)set->descriptors - set->start);
        if ((uint32_t)desc.upperBits > (uint32_t)END / BUCKET_SIZE ||
            (desc.offset & (BLOCK_ALIGN - 1)) ||
            (uint64_t)desc.offset + blockBytes(desc) > payload) [[unlikely]] {
          throw std::out_of_range("bitmap bucket exceeds its view");
        }
      }
      bucketBase = desc.upperBits << BUCKET_BITS;
      bucketSize = desc.size + 1;
      if ((uint32_t)bucketSize <= BUCKET_SPARSE_MAX) {
        bucketType = SPARSE;
        bucket.setSparse((uint16_t*)(set->start + desc.offset));
      } else {
        bucketType = DENSE;
        assert((reinterpret_cast<uintptr_t>(set->start + desc.offset)
                & (BLOCK_ALIGN - 1)) == 0);
        bucket.setDense((Bits::word_type*)(set->start + desc.offset));
        curr = bucketBase - 1;
      }
    }

  }; // end Iterator

  // Count an intersection without expanding compressed buckets. Dense
  // buckets AND words; sparse buckets probe only their stored members.
  int32_t intersectionCardinality(const FixedBitSet& other) const {
    int32_t count = 0;
    for (int32_t i = 0; i < nBuckets; i++) {
      const auto& desc = descriptors[i];
      int32_t base = (int32_t)desc.upperBits << BUCKET_BITS;
      if (base >= other.size()) break;
      int32_t card = (int32_t)desc.size + 1;
      if (card <= (int32_t)BUCKET_SPARSE_MAX) {
        const auto* values = (const uint16_t*)(start + desc.offset);
        for (int32_t j = 0; j < card; j++) {
          int32_t doc = base + values[j];
          if (doc >= other.size()) break;
          count += other.get(doc) != 0;
        }
      } else {
        const auto* words = (const uint64_t*)(start + desc.offset);
        int32_t offset = base >> 6;
        int32_t end = std::min((int32_t)Bits::fixedNumWords, (int32_t)FixedBitSet::sizeInWords(other.size()) - offset);
        for (int32_t j = 0; j < end; j++) count += std::popcount(words[j] & other.words[offset + j]);
      }
    }
    return count;
  }

  // Total number of set bits in the whole set, by summing bucket cardinalities
  // (O(nBuckets); there is no stored count or fast path).  Test-only: production
  // never needs a set's cardinality because it is always redundant with other
  // recorded index data (e.g. a field's docsWithField count), which is why we
  // never persist it.
  int32_t cardinality() const {
    int32_t c = 0;
    for (int32_t i = 0; i < nBuckets; i++) c += (int32_t)descriptors[i].size + 1;
    return c;
  }

  // Value of the k-th set bit (0 <= k < cardinality()); the inverse of
  // Iterator::rank().  Stateless: linear-scans the (small, contiguous) bucket
  // descriptors to locate the owning bucket, then selects within it.  For many
  // repeated lookups against one set, use Selector, which amortizes the bucket
  // scan with a precomputed prefix + binary search.
  int32_t select(int32_t k) const {
    assert(k >= 0);
    int32_t cum = 0;
    for (int32_t bi = 0; bi < nBuckets; bi++) {
      int32_t card = (int32_t)descriptors[bi].size + 1;
      if (k < cum + card) return selectInBucket(bi, k - cum);
      cum += card;
    }
    assert(false && "screaming::BitSet::select: k out of range");
    return END;
  }

  // Amortized repeated select() over one set: owns a copy of the (lightweight)
  // BitSet view and a precomputed per-bucket cumulative cardinality prefix, so
  // each select() is a binary search over buckets plus an O(1)/few-word
  // within-bucket select.  Defined out-of-line below (needs a complete BitSet to
  // hold one by value).

protected:

  // Value of the localRank-th set bit (0-based) within bucket bi.  Implementation
  // detail of select() / Selector::select().
  int32_t selectInBucket(int32_t bi, int32_t localRank) const {
    const BucketDescriptor& desc = descriptors[bi];
    int32_t bucketBase = (int32_t)desc.upperBits << BUCKET_BITS;
    int32_t card = (int32_t)desc.size + 1;
    assert(localRank >= 0 && localRank < card);
    if (card <= (int32_t)BUCKET_SPARSE_MAX) {
      // Sparse bucket: a sorted uint16 array, so the localRank-th value is direct.
      const uint16_t* vals = (const uint16_t*)(start + desc.offset);
      return bucketBase + (int32_t)vals[localRank];
    }
    // Dense bucket: a bitset block followed by the cumulative-popcount rank index
    // (one uint16 per 1<<RANK_INDEX_SHIFT words; entry m == popcount of the words
    // before mini-block m, with the final mini-block intentionally uncounted).
    // Binary-search the index to the owning mini-block, scan its words to the
    // owning word, then select within that word.  Mirrors Iterator::rank().
    assert((reinterpret_cast<uintptr_t>(start + desc.offset) & (BLOCK_ALIGN - 1)) == 0);
    const Bits::word_type* words = (const Bits::word_type*)(start + desc.offset);
    const uint16_t* rankIndexArr = denseRankIndex(words);
    // largest m with rankIndexArr[m] <= localRank == (first m with rankIndexArr[m] > localRank) - 1
    auto* up = luxir::BranchlessIndex<uint16_t>::upperBound(rankIndexArr, RANK_INDEX_ENTRIES, localRank);
    int32_t lo = (int32_t)(up - rankIndexArr);
    int32_t wordIdx = (lo - 1) << RANK_INDEX_SHIFT;
    int32_t rankSoFar = (int32_t)rankIndexArr[lo - 1];
    for (;; wordIdx++) {
      int32_t pc = std::popcount(words[wordIdx]);
      if (rankSoFar + pc > localRank) break;
      rankSoFar += pc;
    }
    int32_t bitPos = selectInWord(words[wordIdx], localRank - rankSoFar);
    return bucketBase + (wordIdx << Bits::wordShift) + bitPos;
  }

public:
  // Position (0-based) of the r-th set bit within a 64-bit word.  Requires
  // r < popcount(word).  PDEP deposits a single bit into the r-th set position;
  // the scalar fallback clears the r lowest set bits.
  static int32_t selectInWord(uint64_t word, int32_t r) {
#if defined(__BMI2__)
    return (int32_t)std::countr_zero(_pdep_u64((uint64_t)1 << (unsigned)r, word));
#else
    for (int32_t i = 0; i < r; i++) word &= word - 1;
    return (int32_t)std::countr_zero(word);
#endif
  }

  // The low bits of `bits`, in order, moved to the set positions of mask.
  static uint64_t depositBits(uint64_t bits, uint64_t mask) {
#if defined(__BMI2__)
    return _pdep_u64(bits, mask);
#else
    uint64_t out = 0;
    for (; mask != 0; mask &= mask - 1, bits >>= 1) out |= (mask & -mask) & -(bits & 1);
    return out;
#endif
  }

  // The bits at the set positions of mask, moved to the lowest ones in order.
  static uint64_t extractBits(uint64_t bits, uint64_t mask) {
#if defined(__BMI2__)
    return _pext_u64(bits, mask);
#else
    uint64_t out = 0;
    for (int at = 0; mask != 0; mask &= mask - 1, at++) out |= (uint64_t)((bits & mask & -mask) != 0) << at;
    return out;
#endif
  }

  // The number of bytes taken up by a block, including its alignment padding
  // (every block occupies a multiple of BLOCK_ALIGN bytes - see the invariant
  // comment above; the builder's flushBucket writes matching padding).
  // NOTE: this requires knowing if a rank index is being used for dense blocks!
  static constexpr int blockBytes(const BucketDescriptor& desc) {
    int sz = (int)desc.size + 1;
    if ((uint32_t)sz <= BUCKET_SPARSE_MAX) {
      return (int)((sz * sizeof(uint16_t) + BLOCK_ALIGN - 1) & ~(size_t)(BLOCK_ALIGN - 1));
    } else {
      return DENSE_CONTAINER_SIZE;
    }
  }

  // The same size from a cardinality, branch-free so a directory scan can vectorize it.
  template<class UInt>
  static constexpr UInt blockBytes(UInt cardinality) {
    return cardinality <= BUCKET_SPARSE_MAX
        ? (cardinality * (UInt)sizeof(uint16_t) + BLOCK_ALIGN - 1) & ~(UInt)(BLOCK_ALIGN - 1)
        : DENSE_CONTAINER_SIZE;
  }

};

static_assert(BitSet::blockBytes(BitSet::BucketDescriptor{0, 0, 0}) == (int)BitSet::blockBytes(1u)
    && BitSet::blockBytes(BitSet::BucketDescriptor{0, 4094, 0}) == (int)BitSet::blockBytes(4095u)
    && BitSet::blockBytes(BitSet::BucketDescriptor{0, 4095, 0}) == (int)BitSet::blockBytes(4096u)
    && BitSet::blockBytes(BitSet::BucketDescriptor{0, 4096, 0}) == (int)BitSet::blockBytes(4097u)
    && BitSet::blockBytes(BitSet::BucketDescriptor{0, 65535, 0}) == (int)BitSet::blockBytes(65536u));


// Out-of-line so the by-value BitSet member has a complete type.  Still a nested
// class of BitSet, so it retains access to BitSet::selectInBucket.  The scratch
// must hold at least s.nBuckets + 1 int32_t's, and the underlying bitset data
// (not the BitSet object, which is copied) must outlive the Selector.
class BitSet::Selector {
  BitSet set;                          // a copy of the view (pointers into the bitset data)
  // bucketStartRank[i] = rank of bucket i's first set bit = set bits in buckets [0, i);
  // last entry is the total cardinality.  select() binary-searches it for the owning bucket.
  std::span<int32_t> bucketStartRank;
  // Precomputed monobound layout for bucketStartRank; select() is called
  // repeatedly against this one array, so remembering it beats recomputing.
  luxir::BranchlessIndex<int32_t> bucketIndex;
public:
  Selector(const BitSet& s, std::span<int32_t> scratch)
    : set(s), bucketStartRank(scratch.first((size_t)s.nBuckets + 1)),
      bucketIndex((size_t)s.nBuckets + 1) {
    bucketStartRank[0] = 0;
    for (int32_t i = 0; i < s.nBuckets; i++)
      bucketStartRank[i + 1] = bucketStartRank[i] + (int32_t)s.descriptors[i].size + 1;
  }

  // Test-only (see BitSet::cardinality); O(1) here since the prefix is prebuilt.
  int32_t cardinality() const { return bucketStartRank.back(); }

  int32_t rankOf(int32_t doc) const {
    if (!set.nBuckets) return -1;
    auto key = (uint16_t)(doc >> BUCKET_BITS);
    auto desc = std::lower_bound(set.descriptors, set.descriptors + set.nBuckets, key,
        [](const BucketDescriptor& entry, uint16_t target) { return entry.upperBits < target; });
    if (desc == set.descriptors + set.nBuckets || desc->upperBits != key) return -1;
    int32_t bucket = (int32_t)(&*desc - set.descriptors);
    Iterator it(set);
    it.bucketSetup(bucket);
    it.bucketRank = bucketStartRank[bucket];
    return it.advance(doc) == doc ? it.rank() : -1;
  }

  int32_t select(int32_t k) const {
    assert(k >= 0 && k < bucketStartRank.back());
    // largest bi with bucketStartRank[bi] <= k == (first bi with bucketStartRank[bi] > k) - 1
    auto* up = bucketIndex.upperBound(bucketStartRank.data(), k);
    int32_t bi = (int32_t)(up - bucketStartRank.data()) - 1;
    return set.selectInBucket(bi, k - bucketStartRank[bi]);
  }
};




// Maps bits held in rank order to the members they belong to, a word of a dense
// bucket at a time. Holds a pointer to the set.
class BitSet::RankCursor {
  const BitSet* set;
  const Bits::word_type* words = nullptr;  // null in a sparse bucket
  const uint16_t* values = nullptr;
  uint64_t rest = 0;     // dense: members of words[index] not yet passed
  int32_t bucket = -1;
  int32_t base = 0;
  int32_t index = 0;     // dense: a word; sparse: the next value
  int32_t size = 0;      // sparse: the bucket's cardinality

  void enter(int32_t b) {
    bucket = b;
    const BucketDescriptor& desc = set->descriptors[b];
    base = (int32_t)desc.upperBits << BUCKET_BITS;
    size = (int32_t)desc.size + 1;
    index = 0;
    const char* data = set->start + desc.offset;
    bool sparse = (uint32_t)size <= BUCKET_SPARSE_MAX;
    values = sparse ? (const uint16_t*)data : nullptr;
    words = sparse ? nullptr : (const Bits::word_type*)data;
    rest = sparse ? 0 : words[0];
  }

public:
  explicit RankCursor(const BitSet& set) : set(&set) {}

  // Position on doc, which must be a member.
  void seek(int32_t doc) {
    int32_t b = bucket >= 0 && base <= doc ? bucket : 0;
    while ((int32_t)set->descriptors[b].upperBits < doc >> BUCKET_BITS) b++;
    if (b != bucket) enter(b);
    assert(base == (int32_t)(doc & BUCKET_MASK_UPPERBITS));
    if (words != nullptr) {
      index = (doc - base) >> 6;
      rest = words[index] & (~0ULL << (doc & 63));
    } else {
      index = (int32_t)(std::lower_bound(values, values + size, (uint16_t)doc) - values);
    }
  }

  // Pass the next n members. False once a member at or past max is reached;
  // seek before going on.
  bool skip(int64_t n, int32_t max) {
    while (n != 0) {
      if (words == nullptr) {
        int64_t step = std::min<int64_t>(n, size - index);
        index += (int32_t)step;
        n -= step;
        if (index < size) return base + values[index] < max;
        if (n != 0) enter(bucket + 1);
        continue;
      }
      if (base + (index << 6) >= max) return false;
      int32_t count = std::popcount(rest);
      if (count > n) {
        rest ^= depositBits((1ULL << n) - 1, rest);
        return true;
      }
      n -= count;
      rest = 0;
      if (n == 0) return true;
      if (++index == (int32_t)Bits::fixedNumWords) enter(bucket + 1);
      else rest = words[index];
    }
    return true;
  }

  // Pass the next n <= 64 members, bit i of bits belonging to the i-th, and
  // call f(start, found) with those whose bit is set and that are below max:
  // bit j of found is member start + j, start a multiple of 64 below max.
  // False once a member at or past max is reached; seek before going on.
  template <class F>
  [[gnu::always_inline]] bool place(uint64_t bits, uint32_t n, int32_t max, F&& f) {
    while (n != 0) {
      if (words == nullptr) {
        for (; n != 0 && index < size; n--, index++, bits >>= 1) {
          int32_t doc = base + values[index];
          if (doc >= max) return false;
          f(doc & ~63, (bits & 1) << (doc & 63));
        }
        if (n != 0) enter(bucket + 1);
        continue;
      }
      if (rest == 0) {
        if (++index == (int32_t)Bits::fixedNumWords) enter(bucket + 1);
        else rest = words[index];
        continue;
      }
      int32_t start = base + (index << 6);
      if (start >= max) return false;
      uint64_t members = rest;
      uint32_t count = (uint32_t)std::popcount(members);
      if (count > n) {
        members = depositBits((1ULL << n) - 1, members);
        count = n;
      }
      uint64_t found = depositBits(bits, members);
      if (max - start < 64) found &= (1ULL << (max - start)) - 1;
      f(start, found);
      rest ^= members;
      n -= count;
      bits = count == 64 ? 0 : bits >> count;
    }
    return true;
  }
};

template <class Derived>
class Builder {
public:
  using Bits = BitSet::Bits;
  static constexpr uint32_t SCRATCH_SIZE = 1024;  // perhaps template on this, or just pass it in as a value... only consulted during flushing a bucket anyway.

protected:
  using BucketDescriptor = BitSet::BucketDescriptor;

  // number of bucket descriptors per scratch buffer

  uint16_t *values;
  Bits bits;
  uint64_t totalCard = 0;   // total cardinality of the set so far (all bits set is 1 bigger than supported in uint32_t)
  uint32_t currBucket = 0;
  uint32_t bucketSize = 0;  // number of values in the current bucket
  uint32_t numBuckets = 0;  // number of flushed buckets
  uint32_t bucketIdx = 0;   // index of the bucket descriptor within the current scratch space

  uint32_t bucketStart = 0;

  // The scratch buffers are only used to store bucket descriptors, not the actual buckets themselves.
  void* startScratch;    // the first scratch buffer
  void* scratch;         // the current scratch buffer
  uint32_t scratchSize;  // size of each scratch buffer
  const uint32_t maxDescriptors;
  // rankIndex was initially a runtime switch per Builder, but this requires the iterators to know if a set was built
  // with a rank index.  Given that the default is only 3% of dense blocks (and nothing otherwise), it doesn't currently
  // seem worth it to make it switchable.
  static constexpr bool rankIndex = true;        // store an index to speed up rank/ordinal calculations

public:
  // buf_sparseContainer and buf_denseContainer should be of size SPARSE_CONTAINER_SIZE and DENSE_CONTAINER_SIZE
  // SPARSE_CONTAINER_SIZE (max) is 8192 bytes, DENSE_CONTAINER_SIZE is 8448 (3.125% bigger) with RANK_INDEX_SHIFT==3
  Builder(void* buf_sparseContainer, void* buf_denseContainer, void* scratchBuf, uint32_t scratchSize) :
         values((uint16_t*)buf_sparseContainer),
         bits((Bits::word_type*)buf_denseContainer),
         startScratch(scratchBuf),
         scratch(scratchBuf),
         scratchSize(scratchSize),
         maxDescriptors((scratchSize - sizeof(char*)) / sizeof(BucketDescriptor))
         {
  }

  uint32_t cardinality() const {
    return totalCard;
  }

  void add(int32_t val) {
    auto bucket = (uint32_t)(val >> BitSet::BUCKET_BITS);
    if (bucket != currBucket) {
      assert(bucket > currBucket);
      flushBucket();
      currBucket = bucket;
      bucketSize = 0;
    }
    auto lowerBits = (uint16_t)val;
    if (bucketSize >= BitSet::BUCKET_SPARSE_MAX) {
      // start using bitmap instead
      if (bucketSize == BitSet::BUCKET_SPARSE_MAX) {
        bits.clear();
      }
      bits.set(lowerBits);
    } else {
      values[bucketSize] = lowerBits;
    }
    bucketSize++;
    totalCard++;
  }


  // flushes and returns the total size of the compressed bitset
  uint32_t flush() {
    flushBucket();

    uint32_t totalSize = bucketStart;

    // write bucket descriptors
    void* scratchBuf = startScratch;
    for (uint32_t nDescriptors = 0; nDescriptors < numBuckets; nDescriptors += maxDescriptors) {
      auto descriptorsInBuffer = std::min(maxDescriptors, numBuckets - nDescriptors);
      uint32_t writeSize = descriptorsInBuffer * sizeof(BucketDescriptor);
      write(scratchBuf, writeSize);
      totalSize += writeSize;
      void* tmp = scratchBuf;
      if (scratchBuf != scratch) {
        // not at the last buffer yet, so follow link at the end of this buffer
        scratchBuf = *(void**)((char*)scratchBuf + scratchSize - sizeof(char*));
      }
      if (tmp != startScratch) {
        // deallocate all but the first start scratch buffer
        static_cast<Derived*>(this)->deallocateScratch(tmp);
      }
    }

    // Last, write the number of buckets.  TODO: what about 65536 buckets?
    // Should this be coded as numBuckets-1 as well?  That means we can't represent 0 buckets.
    // We could also handle by using 65535 to represent both 65535 and 65536 and writing a dummy
    // bucket at the end to distinguish.  Or we could use the passed in cardinality and say that
    // 0 is not a valid set.
    uint16_t shortNumBuckets = numBuckets;
    write(&shortNumBuckets, sizeof(uint16_t));
    totalSize += sizeof(uint16_t);

    return totalSize;
  }


protected:
  void write(void *ptr, uint32_t nbytes) {
    static_cast<Derived*>(this)->writeBytes(ptr, nbytes);
  }

  void flushBucket() {
    if (bucketSize == 0) {
      // this can happen if nothing was added for the first bucket.
      return;
    }

    uint32_t writeSize = 0;

    // find space for our bucket descriptor
    if (bucketIdx >= maxDescriptors) {
      auto oldScratch = scratch;
      scratch = static_cast<Derived*>(this)->allocateScratch();
      *(void**)((char*)oldScratch + scratchSize - sizeof(char*)) = scratch;  // link old block to new block
      bucketIdx = 0;
    }
    BucketDescriptor& desc = ((BucketDescriptor*)scratch)[bucketIdx];
    bucketIdx++;
    desc.upperBits = currBucket;
    desc.size = bucketSize - 1;
    desc.offset = bucketStart;

    if (bucketSize <= BitSet::BUCKET_SPARSE_MAX) {
      // TODO: if (nVals <= 2) {}
      writeSize = bucketSize * sizeof(uint16_t);
      write((void *) values, writeSize);
      // Pad every block to BLOCK_ALIGN so dense-bucket words (and the trailing
      // descriptor array) stay 8-aligned; blockBytes() reports the padded size.
      static constexpr char zeros[BitSet::BLOCK_ALIGN] = {};
      uint32_t pad = (BitSet::BLOCK_ALIGN - (writeSize & (BitSet::BLOCK_ALIGN - 1)))
                     & (BitSet::BLOCK_ALIGN - 1);
      if (pad > 0) {
        write((void *) zeros, pad);
        writeSize += pad;
      }
    } else {
      // fill in the rest of the bits from the buffered values
      for (uint32_t i=0; i < BitSet::BUCKET_SPARSE_MAX; i++) {
        bits.set(values[i]);
      }

      // TODO: store as negative set if too big
      writeSize = Bits::sizeInBytes;

      if (rankIndex) {
        writeSize = BitSet::DENSE_CONTAINER_SIZE;
        uint16_t* rankIndexArr = BitSet::denseRankIndex(bits.words);
        uint16_t cumulativeRank = 0;
        constexpr uint32_t wordsPerCount = (1<<BitSet::RANK_INDEX_SHIFT);
        // The count represents the cumulative popcnt of the *previous* block, i.e. the first is 0.
        // We could get rid of that count, at the cost of extra logic.  For iterators, we could also calculate rank
        // from the nearest count (i.e. not always rounding down), but that logic would likely make things slower
        // rather than faster. POPCNT on modern processors is fast and the extra branch mispredictions
        // and code complexity prob wouldn't be worth it.
        rankIndexArr[0] = 0;
        // Don't count the last block... it would never be used in our current round-down scheme in the iterator.
        // This also prevents cumulativeRank from overflowing 16 bits.  The other way to prevent it is to
        // implement the all-bits-set optimization of skipping the block entirely.
        for (uint32_t i=0; i<bits.fixedNumWords - wordsPerCount; i += wordsPerCount) {
          int rank = 0;
          for (uint32_t j=i; j < i + wordsPerCount; j++) {
            rank += std::popcount(bits.words[j]);
          }
          cumulativeRank += rank;
          rankIndexArr[(i>>BitSet::RANK_INDEX_SHIFT) + 1] = cumulativeRank;
        }
      }

      write(bits.words, writeSize);
    }

    numBuckets++;
    bucketStart += writeSize;
    bucketSize = 0;
  }


  /* functions that need to be implemented by derived class
  void writeBytes(void* ptr, uint32_t nbytes) {
  }

  // return a new buffer of size scratchSize, used to keep track of bucket info
  // until flush() is called.
  void* allocateScratch() {
  }
  */
};

// Construct storage before the Builder view, and release every allocation even
// when construction or flush() throws. Descriptor blocks can outlive flush().
class StringStreamStorage {
protected:
  std::pmr::monotonic_buffer_resource storage;
  explicit StringStreamStorage(std::pmr::memory_resource* upstream) : storage(upstream) {}
};

class StringStreamBuilder : private StringStreamStorage, public Builder<StringStreamBuilder> {
  friend class screaming::Builder<StringStreamBuilder>;
  std::ostringstream& out;
public:
  explicit StringStreamBuilder(std::ostringstream& target, std::pmr::memory_resource* resource = std::pmr::get_default_resource()) :
          StringStreamStorage(resource),
          Builder(storage.allocate(BitSet::SPARSE_CONTAINER_SIZE), storage.allocate(BitSet::DENSE_CONTAINER_SIZE), storage.allocate(SCRATCH_SIZE), SCRATCH_SIZE),
          out(target)
  {
  }

protected:
  // only for use by base class
  void writeBytes(void *ptr, uint32_t nbytes) {
    out.write((char*)ptr, nbytes);
  }

  void *allocateScratch() {
    return storage.allocate(scratchSize);
  }

  // The storage owner reclaims these even if flush() never completes.
  void deallocateScratch(void*) {}

};




}
