// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>
#include <span>
#include <luxir/util/screaming.h>
#include <luxir/util/luxir_util.h>

using namespace screaming;
namespace luxir {

class DocSetBuilder;
class Segment;

class DocSet {
  friend DocSetBuilder;
protected:
  std::atomic<int32_t> card_{-1};
  virtual int32_t calcCard(){ return -1;};

public:
  enum Type {
    ARRAY = 0,
    BITSET = 1
  };
  const Type type;

  DocSet(Type type): type(type) {}

  /// returns the cardinality, which may involve calculating it first if it's not already known.
  int32_t card() {
    int32_t value = card_.load(std::memory_order_relaxed);
    if (value == -1) {
      value = calcCard();
      card_.store(value, std::memory_order_relaxed);
    }
    return value;
  }

  /// returns either -1 for unknown, or the cached cardinality.
  int32_t cachedCard() const {
    return card_.load(std::memory_order_relaxed);
  }

  void setCard(int32_t card) {
    card_.store(card, std::memory_order_relaxed);
  }

  virtual bool get(int32_t docid) const = 0; // returns true if the docid is in the set

  /// Visit members in ascending document order.
  template <typename Visitor> void forEach(Visitor&& visitor) const;

  // Heap bytes owned by this DocSet, including capacity rather than logical
  // cardinality. Cache accounting uses this after immutable publication.
  virtual size_t ramBytesUsed() const = 0;

  static std::unique_ptr<DocSet> intersect(std::span<DocSet*> sets);

  /// |a AND b| without building the intersection. Bitsets must share a size.
  static int64_t intersectionCard(DocSet* a, DocSet* b);

  // The shared immutable empty set: the domain of a segment an op's query
  // provably cannot match (QueryPruning).
  static DocSet& emptyInstance();

  /// Union two or more DocSets into a single new DocSet.  All BITSET inputs
  /// must share a size (caller's responsibility - typically all from the same
  /// segment's maxDoc).  Result is BITSET if any input is BITSET, otherwise
  /// ARRAY.
  static std::unique_ptr<DocSet> union_(std::span<DocSet*> sets);

  /// Base minus the union of exclusions. Null base means [0, maxDoc);
  /// exclusions must be non-null. All inputs must be within that range and
  /// bitsets must have size maxDoc. Always returns a new non-null set:
  /// array bases use DocSetBuilder's density rule, bitset/null bases stay bits.
  static std::unique_ptr<DocSet> andNot(
      DocSet* base, std::span<DocSet*> exclusions, int32_t maxDoc);

  virtual ~DocSet() = default;
};

// Copyable domain delivery handle. The DocSet view may be null to represent
// every document in a segment. A deliverable non-null view carries an erased
// ownership pin that keeps its storage alive. borrowed() creates a temporary
// non-deliverable result that must be promoted with pinnedWith().
class DomainHandle {
  struct RetainedLifetime {
    std::shared_ptr<const void> storage;
    std::shared_ptr<const void> retained;

    RetainedLifetime(
        std::shared_ptr<const void> storage,
        std::shared_ptr<const void> retained)
      : storage(std::move(storage)), retained(std::move(retained)) {}
  };

  static inline const char chargedLifetime = 0;

  DocSet* docs = nullptr;
  const Segment* leaf = nullptr;
  std::shared_ptr<const void> lifetime;

  DomainHandle(DocSet* docs, std::shared_ptr<const void> lifetime)
    : docs(docs), lifetime(std::move(lifetime)) {}

public:
  DomainHandle() = default;

  explicit DomainHandle(std::unique_ptr<DocSet> docs) {
    std::shared_ptr<DocSet> owner(std::move(docs));
    this->docs = owner.get();
    lifetime = std::move(owner);
  }

  static DomainHandle borrowed(DocSet* docs) {
    return DomainHandle(docs, nullptr);
  }

  template <typename T>
  static DomainHandle pinned(DocSet* docs, std::shared_ptr<T> lifetime) {
    if (docs == nullptr) return {};
    if (lifetime == nullptr) {
      throw std::invalid_argument("non-null domain requires a lifetime pin");
    }
    return DomainHandle(docs, std::move(lifetime));
  }

  // Attach an existing storage owner before a borrowed handle crosses an
  // async delivery boundary. Owned handles already have the more precise pin
  // and are left unchanged.
  template <typename T>
  DomainHandle pinnedWith(std::shared_ptr<T> owner) && {
    if (docs == nullptr || lifetime != nullptr) return std::move(*this);
    if (owner == nullptr) {
      throw std::invalid_argument("borrowed domain requires a lifetime pin");
    }
    lifetime = std::move(owner);
    return std::move(*this);
  }

  // Retain an additional owner under the same delivery lifetime. Unlike
  // pinnedWith(), this composes with an already-owned DocSet and also works
  // for the null identity domain. Domain-production reservations use this so
  // their charge follows the last async consumer without a parallel lifetime
  // mechanism.
  template <typename T>
  DomainHandle retainedWith(std::shared_ptr<T> retained) && {
    if (retained == nullptr) return std::move(*this);
    if (docs != nullptr && lifetime == nullptr) {
      throw std::invalid_argument(
          "borrowed domain requires its storage pin before retention");
    }
    bool charged = isCharged();
    auto combined = std::make_shared<RetainedLifetime>(
        std::move(lifetime), std::move(retained));
    lifetime = charged ? std::shared_ptr<const void>(std::move(combined), &chargedLifetime)
        : std::move(combined);
    return std::move(*this);
  }

  // The alias marks accounting ownership without enlarging every delivery
  // handle. Its control block still owns both storage and the charge.
  template <typename T>
  DomainHandle chargedWith(std::shared_ptr<T> charge) && {
    if (charge == nullptr) return std::move(*this);
    auto result = std::move(*this).retainedWith(std::move(charge));
    result.lifetime = std::shared_ptr<const void>(std::move(result.lifetime), &chargedLifetime);
    return result;
  }

  bool isCharged() const noexcept { return lifetime.get() == &chargedLifetime; }
  bool ownsStorage() const noexcept { return docs && lifetime.get() == docs; }

  // Scope borrows the request-pinned view; it never owns a reader or core.
  const Segment* scope() const noexcept { return leaf; }
  void assertScope(const Segment& segment) const { assert(leaf == &segment); }
  void assertSameScope(const DomainHandle& other) const {
    assert(leaf == other.leaf);
  }
  DomainHandle scoped(const Segment& segment) && {
    assert(leaf == nullptr || leaf == &segment);
    leaf = &segment;
    return std::move(*this);
  }
  DomainHandle scopedLike(const DomainHandle& other) && {
    assert(leaf == nullptr || leaf == other.leaf);
    leaf = other.leaf;
    return std::move(*this);
  }

  DocSet* get() const { return docs; }
  DocSet* get(const Segment& segment) const { assertScope(segment); return docs; }
  bool isDeliverable() const { return docs == nullptr || lifetime != nullptr; }

  // A deliverable handle on DocSet::emptyInstance(), which lives forever.
  static DomainHandle empty();

  // Null pieces are identities. A single restriction retains its storage pin.
  static DomainHandle intersect(std::span<DomainHandle> parts) {
    if (parts.empty()) return {};
    if (parts.size() == 1) return std::move(parts.front());
    std::vector<DocSet*> sets;
    sets.reserve(parts.size());
    DomainHandle* single = nullptr;
    for (auto& part : parts) {
      part.assertSameScope(parts.front());
      if (part.docs) {
        sets.push_back(part.docs);
        single = &part;
      }
    }
    if (sets.empty()) return std::move(parts.front());
    if (sets.size() == 1) return std::move(*single);
    return DomainHandle(DocSet::intersect(sets)).scopedLike(parts.front());
  }
};

// Reduce live-filtered eligibility to the segment identity when both counts are known.
DomainHandle canonicalLiveDomain(DomainHandle domain);

/// non-owning BitDocSet
/// Used for segment liveDocs.
class BitDocSet : public DocSet {
protected:
  FixedBitSet bits_; // non-owning bitset

  // Lazy popcount.  card() will call this once on first query and cache the
  // result in DocSet::card_; if the caller already knows the cardinality
  // (e.g. liveDocs), use the explicit-card ctor to skip the popcount entirely.
  int32_t calcCard() override {
    return bits_.card();
  }

public:
  BitDocSet(FixedBitSet bits) : DocSet(BITSET), bits_(bits) {
  }

  BitDocSet(FixedBitSet bits, int32_t card) : DocSet(BITSET), bits_(bits) {
    setCard(card);
  }

  bool get(int32_t docid) const override {
    return bits_.get(docid);
  }

  const FixedBitSet& bits() const {
    return bits_;
  };

  // temporary... remove this in the future.
  FixedBitSet& mutableBits() {
    return bits_;
  }

  size_t ramBytesUsed() const override {
    // The words are borrowed (liveDocs and other mapped views).
    return sizeof(BitDocSet);
  }
};


/// The words of the bitsets that own theirs. A request makes a set for each
/// segment and drops it soon after, and the heap takes a large one from an arena
/// under its lock. So a thread keeps the last few that it released, whoever made
/// them, and takes from those first.
class BitSetWords {
  // For all that a thread keeps. It is not trimmed when idle, so the bound is
  // low; a segment above it (8M docs) costs far more to clear than to allocate.
#ifdef __SANITIZE_ADDRESS__
  static constexpr size_t MAX_BYTES = 0;  // Only freed words show a use after their release.
#else
  static constexpr size_t MAX_BYTES = 1 << 20;
#endif

  struct Spare {
    uint64_t* data;
    size_t bytes;
  };
  // Oldest first. Its destruction with the thread is up to Cleaner, so that a
  // set released after that still finds it.
  struct Spares {
    std::array<Spare, 8> list;
    size_t size;
    size_t bytes;
    bool closed;

    uint64_t* remove(size_t i) {
      auto spare = list[i];
      bytes -= spare.bytes;
      for (size--; i < size; i++) list[i] = list[i + 1];
      return spare.data;
    }

    void dropOldest() {
      size_t size = list[0].bytes;
      ::operator delete(remove(0), size);
    }
  };
  static inline constinit thread_local Spares spares{};

  struct Cleaner {
    ~Cleaner() {
      while (spares.size > 0) spares.dropOldest();
      spares.closed = true;
    }
  };

  // Four sizes for each doubling, as the heap has them too: segments of about
  // the same size can use each other's.
  static size_t bytesFor(int32_t nbits) {
    size_t bytes = std::max<size_t>(FixedBitSet::sizeInWords(nbits) * sizeof(uint64_t), 64);
    size_t step = std::bit_floor(bytes) / 4;
    return (bytes + step - 1) & ~(step - 1);
  }

public:
  // Cleared.
  static uint64_t* take(int32_t nbits) {
    size_t bytes = bytesFor(nbits);
    uint64_t* data = nullptr;
    auto& kept = spares;
    for (size_t i = kept.size; i-- > 0;) {
      if (kept.list[i].bytes == bytes) {
        data = kept.remove(i);
        break;
      }
    }
    if (data == nullptr) data = (uint64_t*) ::operator new(bytes);
    std::memset(data, 0, FixedBitSet::sizeInWords(nbits) * sizeof(uint64_t));
    return data;
  }

  static void give(uint64_t* data, int32_t nbits) noexcept {
    if (data == nullptr) return;
    size_t bytes = bytesFor(nbits);
    auto& kept = spares;
    if (bytes > MAX_BYTES || kept.closed) {
      ::operator delete(data, bytes);
      return;
    }
    if (kept.size == 0) static thread_local Cleaner cleaner;
    while (kept.size == kept.list.size() || kept.bytes + bytes > MAX_BYTES) kept.dropOldest();
    kept.list[kept.size++] = {data, bytes};
    kept.bytes += bytes;
  }
};

/// BitDocSet owning the DocSet memory.
class RAMBitDocSet : public BitDocSet {
public:
  RAMBitDocSet(int32_t size) : BitDocSet(FixedBitSet(BitSetWords::take(size), size)) {}

  RAMBitDocSet(RAMBitDocSet&& other) noexcept : BitDocSet(std::move(other.bits_), other.cachedCard()) {
    other.bits_.words = nullptr;
  }

  RAMBitDocSet& operator=(RAMBitDocSet&& other) = delete;

  ~RAMBitDocSet() override {
    BitSetWords::give(bits_.words, bits_.size());
  }

  static size_t ramBytesForSize(int32_t size) {
    return sizeof(RAMBitDocSet)
        + FixedBitSet::sizeInWords(size) * sizeof(uint64_t);
  }

  size_t ramBytesUsed() const override {
    return ramBytesForSize(bits_.size());
  }
};

/// Sorted array of docs.
class ArrDocSet : public DocSet {
protected:
  std::vector<int32_t> docs_;

  int32_t calcCard() override {
    return static_cast<int32_t>(docs_.size());
  }

public:
  ArrDocSet(std::vector<int32_t>&& docs) : DocSet(ARRAY), docs_(std::move(docs)) {
    if (docs_.data() == nullptr) {
      // Normalize empty storage so docs().data() is never null: consumers may
      // use a null pointer to mean "no set at all" (e.g. DocSetProbe), which
      // must stay distinct from an empty set that rejects every doc.
      docs_.reserve(1);
    }
    setCard((int32_t)docs_.size());
  }

  std::span<int32_t> docs() {
    return docs_;
  }

  std::span<const int32_t> docs() const {
    return docs_;
  }

  bool get(int32_t docid) const override {
    // do a binary search for the docid
    return std::binary_search(docs_.begin(), docs_.end(), docid);
  }

  static size_t ramBytesForCapacity(size_t capacity) {
    return sizeof(ArrDocSet) + capacity * sizeof(int32_t);
  }

  size_t ramBytesUsed() const override {
    return ramBytesForCapacity(docs_.capacity());
  }

};

template <typename Visitor>
void DocSet::forEach(Visitor&& visitor) const {
  if (type == ARRAY) {
    for (int32_t doc : ((const ArrDocSet*)this)->docs()) visitor(doc);
  } else {
    const auto& bits = ((const BitDocSet*)this)->bits();
    FixedBitSet::visitOnes(bits.words, FixedBitSet::sizeInWords(bits.size()), std::forward<Visitor>(visitor));
  }
}

/// The set as an array of docs, or null: for no set and for a bitset.
inline const ArrDocSet* asArray(const DocSet* set) {
  return set != nullptr && set->type == DocSet::ARRAY ? (const ArrDocSet*) set : nullptr;
}

// AND a window-local bitset with a view whose bit 0 may have an earlier
// origin. Clear any unused tail of the destination.
inline void intersectWordWindow(std::span<uint64_t> windowWords,
                                int32_t windowStart, int32_t windowEnd,
                                std::span<const uint64_t> filter) {
  assert(windowStart >= 0);
  assert(windowEnd >= windowStart);
  assert(FixedBitSet::sizeInWords(windowEnd) <= filter.size());
  int32_t size = windowEnd - windowStart;
  size_t used = FixedBitSet::sizeInWords(size);
  assert(used <= windowWords.size());
  auto source = filter.subspan((size_t) (windowStart >> 6));
  int32_t shift = windowStart & 63;
  if (shift == 0) {
    for (size_t w = 0; w < used; w++) windowWords[w] &= source[w];
  } else {
    for (size_t w = 0; w < used; w++) {
      uint64_t word = source[w] >> shift;
      if (w + 1 < source.size()) word |= source[w + 1] << (64 - shift);
      windowWords[w] &= word;
    }
  }
  if ((size & 63) != 0) windowWords[used - 1] &= (1ULL << (size & 63)) - 1;
  std::ranges::fill(windowWords.subspan(used), 0);
}

inline void intersectBitSetWindow(std::span<uint64_t> windowWords,
                                  int32_t windowStart, int32_t windowEnd,
                                  const FixedBitSet& filter) {
  assert(windowEnd <= filter.size());
  intersectWordWindow(windowWords, windowStart, windowEnd,
                      {filter.words, FixedBitSet::sizeInWords(filter.size())});
}

/// Galloping membership cursor over a sorted doc array. Probes gallop from
/// the previous landing, so an ascending scan costs O(log gap) per probe on
/// warm lines instead of a full binary search; a descending probe restarts
/// from the array base - correct, just slower. An empty (or default) probe
/// rejects every doc. The cursor is private to one scan: the underlying set
/// stays shared and immutable, so never share a probe across concurrent
/// consumers. Use directly when the set type is statically known; DocSetProbe
/// wraps one for the dynamic case.
class ArrDocSetProbe {
  const int32_t* base = nullptr;
  const int32_t* lo = nullptr;
  const int32_t* hi = nullptr;

public:
  ArrDocSetProbe() = default;

  explicit ArrDocSetProbe(const ArrDocSet& set) {
    reset(set);
  }

  explicit ArrDocSetProbe(std::span<const int32_t> docs) {
    reset(docs);
  }

  void reset(const ArrDocSet& set) {
    reset(set.docs());
  }

  void reset(std::span<const int32_t> docs) {
    base = lo = docs.data();
    hi = base + docs.size();
  }

  /// Bound to an array? ArrDocSet storage is never null, so binding one
  /// always answers true - including an empty set, which rejects every doc.
  bool bound() const {
    return base != nullptr;
  }

  bool get(int32_t doc) {
    // lo[-1] < doc means lower_bound(doc) >= lo, so the cursor still applies
    // even when this probe is below the previous one.
    const int32_t* start = (lo == base || lo[-1] < doc) ? lo : base;
    lo = screaming::gallopLowerBound(start, hi, doc);
    return lo != hi && *lo == doc;
  }

  // intersect() strategy: with k array docs overlapping the span's range and
  // n span docs, drive the array below k < n/8, gallop the array above
  // k > 32n, merge linearly between. Two O(1) lookahead probes classify the
  // block; no exact k is computed. The window is asymmetric because the
  // merge's linear array walk is prefetch-friendly: measured 2026-07-29
  // (n=128 spans, desktop) merge still beat the gallop arm at k/n=8
  // (8.3ns vs 10.0ns per span doc) and only tied at k/n=64; the gallop arm's
  // job is staying O(n log k) when k/n is extreme. Spans below 16 docs skip
  // classification and take the always-safe gallop arm.
  static constexpr int32_t INTERSECT_SPARSE_RATIO = 8;
  static constexpr int32_t INTERSECT_DENSE_RATIO = 32;
  static constexpr int32_t INTERSECT_MIN_CLASSIFY = 16;

  /// Invoke callback(doc, index) for every element of the strictly-ascending
  /// span `docs` that is a member of the array, in span order. Equivalent to
  /// (but faster than) calling get() per element: whole-block misses return
  /// after one gallop, and the walk strategy is chosen per block. Mark the
  /// callback LUXIR_INLINE at the call site.
  template <class F>
  void intersect(std::span<const int32_t> docs, F&& callback) {
    #ifndef NDEBUG
    for (size_t j = 1; j < docs.size(); j++) {
      assert(docs[j] > docs[j - 1]);
    }
    #endif
    const int32_t n = (int32_t) docs.size();
    if (n == 0 || base == hi) {
      return;
    }
    const int32_t first = docs.front();
    const int32_t last = docs.back();
    const int32_t* start = (lo == base || lo[-1] < first) ? lo : base;
    const int32_t* p = screaming::gallopLowerBound(start, hi, first);
    if (p == hi || *p > last) {
      lo = p;  // whole block misses
      return;
    }

    const int64_t avail = hi - p;
    if (n >= INTERSECT_MIN_CLASSIFY) {
      const int64_t denseProbe = (int64_t) n * INTERSECT_DENSE_RATIO;
      const int64_t sparseProbe = n / INTERSECT_SPARSE_RATIO;
      if (avail <= sparseProbe || p[sparseProbe] > last) {
        // k << n: drive the array, galloping a cursor over the span.
        const int32_t* s = docs.data();
        const int32_t* sEnd = s + n;
        while (p != hi && *p <= last) {
          int32_t v = *p;
          s = screaming::gallopLowerBound(s, sEnd, v);
          assert(s != sEnd);  // v <= last, so an element >= v exists
          if (*s == v) {
            callback(v, (int32_t) (s - docs.data()));
          }
          p++;
        }
        lo = p;
        return;
      }
      if (!(avail > denseProbe && p[denseProbe] <= last)) {
        // Comparable densities (n/8 <= k <= 32n): linear merge, cost <= 33n.
        int32_t i = 0;
        for (;;) {
          if (*p < docs[(size_t) i]) {
            if (++p == hi) break;
          } else if (*p > docs[(size_t) i]) {
            if (++i == n) break;
          } else {
            callback(*p, i);
            ++p;
            ++i;
            if (p == hi || i == n) break;
          }
        }
        lo = p;
        return;
      }
      // else k >> n: fall through to the gallop arm.
    }

    // Drive the span, galloping the array from the cursor: get()-equivalent
    // per element, never linear in k. The default for unclassified spans.
    for (int32_t i = 0; i < n; i++) {
      int32_t d = docs[(size_t) i];
      if (*p < d) {
        p = screaming::gallopLowerBound(p, hi, d);
        if (p == hi) break;
      }
      if (*p == d) {
        callback(d, i);
      }
    }
    lo = p;
  }
};

/// Forward membership probe over a DocSet with the representation resolved
/// once, replacing per-doc virtual DocSet::get() in scan loops: BITSET
/// probes become stateless word tests, ARRAY probes go through an
/// ArrDocSetProbe cursor. A null set accepts every doc.
class DocSetProbe {
  const uint64_t* words = nullptr;
  int32_t wordOrigin = 0;
  ArrDocSetProbe arr;

public:
  DocSetProbe() = default;  // accepts everything, like a null DocSet

  explicit DocSetProbe(const DocSet* set) {
    reset(set);
  }

  // The producer bounds the candidates to this prepared window.
  DocSetProbe(std::span<const uint64_t> windowWords, int32_t origin)
      : words(windowWords.data()), wordOrigin(origin) {}

  void reset(const DocSet* set) {
    words = nullptr;
    wordOrigin = 0;
    arr = ArrDocSetProbe();
    if (set == nullptr) {
      return;
    }
    if (set->type == DocSet::BITSET) {
      words = ((const BitDocSet*) set)->bits().words;
    } else {
      arr.reset(*(const ArrDocSet*) set);
      assert(arr.bound());
    }
  }

  bool acceptsAll() const { return words == nullptr && !arr.bound(); }

  LUXIR_INLINE bool get(int32_t doc) {
    if (words != nullptr) {
      uint32_t index = (uint32_t) (doc - wordOrigin);
      return (words[index >> 6] >> (index & 63)) & 1;
    }
    if (!arr.bound()) {
      return true;  // no set
    }
    return arr.get(doc);
  }

  /// Invoke callback(doc, index) for every member of the strictly-ascending
  /// span, in span order; a null set matches every element. One representation
  /// dispatch per span instead of per doc. Mark the callback LUXIR_INLINE at
  /// the call site.
  template <class F>
  void intersect(std::span<const int32_t> docs, F&& callback) {
    // Batches of candidates benefit from amortizing the control of these loops.
    if (words != nullptr) {
      #pragma GCC unroll 2
      for (int32_t i = 0; i < (int32_t) docs.size(); i++) {
        int32_t doc = docs[(size_t) i];
        uint32_t index = (uint32_t) (doc - wordOrigin);
        if ((words[index >> 6] >> (index & 63)) & 1) {
          callback(doc, i);
        }
      }
      return;
    }
    if (!arr.bound()) {
      #pragma GCC unroll 2
      for (int32_t i = 0; i < (int32_t) docs.size(); i++) {
        callback(docs[(size_t) i], i);
      }
      return;
    }
    arr.intersect(docs, std::forward<F>(callback));
  }
};

// The cursor is already at or beyond windowStart. Fill until the first doc
// outside the window and return that position for the next fill.
inline const int32_t* orArrayWindow(std::span<uint64_t> windowWords,
                                    int32_t windowStart, int32_t windowEnd,
                                    const int32_t* doc, const int32_t* limit) {
  auto set = [&](int32_t member) LUXIR_INLINE {
    int32_t relative = member - windowStart;
    windowWords[(size_t) (relative >> 6)] |= 1ULL << (relative & 63);
  };
  // Runs are common: a time range, or docs that were loaded together.
  while (limit - doc >= 64 && doc[63] < windowEnd) {
    if (doc[63] - doc[0] == 63) {
      size_t word = (size_t) ((doc[0] - windowStart) >> 6);
      int32_t shift = (doc[0] - windowStart) & 63;
      windowWords[word] |= ~0ULL << shift;
      if (shift != 0) windowWords[word + 1] |= ~0ULL >> (64 - shift);
    } else {
      for (int32_t i = 0; i < 64; i++) set(doc[i]);
    }
    doc += 64;
  }
  while (doc != limit && *doc < windowEnd) set(*doc++);
  return doc;
}

// Keep the bits of a window (bit 0 == windowStart) whose docs are in the
// ascending list, which has no doc outside of the window.
inline void intersectArrayWindow(std::span<uint64_t> windowWords, int32_t windowStart,
                                 std::span<const int32_t> docs) {
  size_t word = 0;
  uint64_t kept = 0;
  for (int32_t doc : docs) {
    size_t index = (size_t) (doc - windowStart);
    assert(doc >= windowStart && (index >> 6) < windowWords.size());
    while (word < index >> 6) {
      windowWords[word++] &= kept;
      kept = 0;
    }
    kept |= 1ULL << (index & 63);
  }
  for (; word < windowWords.size(); word++) {
    windowWords[word] &= kept;
    kept = 0;
  }
}

// Forward position in an array filter.
class ArrayDocSetCursor {
  size_t next = 0;
  size_t past = 0;  // behind the last range, which may be asked for again in part

  // The first doc at or after min.  The indexes are only hints. The current
  // array may have different docs even when its storage and size are the same
  // as the previous array's.
  const int32_t* seek(std::span<const int32_t> docs, int32_t min) {
    auto passed = [&](size_t index) {
      return index == 0 || (index <= docs.size() && docs[index - 1] < min);
    };
    if (passed(past)) next = past;
    else if (!passed(next)) next = 0;
    const int32_t* first = docs.data() + next;
    const int32_t* limit = docs.data() + docs.size();
    if (first != limit && *first < min) first = screaming::gallopLowerBound(first + 1, limit, min);
    next = past = (size_t) (first - docs.data());
    return first;
  }

public:
  // The first doc of the filter at or after min, or INT_MAX (END).
  int32_t advance(const ArrDocSet& filter, int32_t min) {
    auto docs = filter.docs();
    const int32_t* first = seek(docs, min);
    return first == docs.data() + docs.size() ? std::numeric_limits<int32_t>::max() : *first;
  }

  // The filter's docs in [min, max).
  std::span<const int32_t> range(const ArrDocSet& filter, int32_t min, int32_t max) {
    auto docs = filter.docs();
    const int32_t* first = seek(docs, min);
    const int32_t* last = screaming::gallopLowerBound(first, docs.data() + docs.size(), max);
    past = (size_t) (last - docs.data());
    return {first, last};
  }

  // Fill fresh words only when the array has a member in [min, max).
  bool fillWindow(const ArrDocSet& filter, std::span<uint64_t> words, int32_t min, int32_t max) {
    auto docs = filter.docs();
    const int32_t* limit = docs.data() + docs.size();
    const int32_t* first = seek(docs, min);
    if (first == limit || *first >= max) return false;
    std::ranges::fill(words, 0);
    const int32_t* after = orArrayWindow(words, min, max, first, limit);
    past = (size_t) (after - docs.data());
    return true;
  }

  // Copy a bounded batch of ordered candidates.
  int32_t take(const ArrDocSet& filter, int32_t min, int32_t max,
               std::span<int32_t> outDocs, int32_t& end,
               int32_t maxWidth = std::numeric_limits<int32_t>::max()) {
    auto docs = filter.docs();
    assert(!outDocs.empty() && maxWidth > 0);
    end = max;
    const int32_t* limit = docs.data() + docs.size();
    const int32_t* first = seek(docs, min);
    if (first == limit || *first >= max) return 0;
    end = *first + std::min(maxWidth, max - *first);
    const int32_t* cap = first + std::min(outDocs.size(), (size_t) (limit - first));
    const int32_t* after = screaming::gallopLowerBound(first, cap, end);
    // A full batch with more candidates below max resumes after the last
    // copied candidate, regardless of how far the scorer seeks.
    if (after == cap && after != limit && *after < end) {
      end = after[-1] + 1;
    }
    next = past = (size_t) (after - docs.data());
    size_t count = (size_t) (after - first);
    std::copy_n(first, count, outDocs.begin());
    return (int32_t) count;
  }
};

// A producer can follow an array's docids or use membership words for a
// window it has chosen. The filter may change between windows.
class DomainWindow {
  ArrayDocSetCursor cursor;
  std::span<const int32_t> docs;

public:
  struct Mask {
    std::span<const uint64_t> words;
    int32_t origin = 0;

    bool acceptsAll() const { return words.empty(); }

    LUXIR_INLINE bool get(int32_t doc) const {
      if (acceptsAll()) return true;
      uint32_t index = (uint32_t) (doc - origin);
      assert((index >> 6) < words.size());
      return (words[index >> 6] >> (index & 63)) & 1;
    }

    void intersect(std::span<uint64_t> target, int32_t start, int32_t end) const {
      if (!acceptsAll()) intersectWordWindow(target, start - origin, end - origin, words);
    }
  };

  // An empty optional proves the window has no accepted doc. The mask borrows
  // either the bitmap's words or the producer's scratch until the next fill.
  std::optional<Mask> prepareMask(const DocSet* filter, std::span<uint64_t> scratch,
                                  int32_t start, int32_t end) {
    if (start >= end) return std::nullopt;
    if (filter == nullptr) return Mask{};
    if (const ArrDocSet* array = asArray(filter)) {
      auto words = scratch.first(FixedBitSet::sizeInWords(end - start));
      if (!cursor.fillWindow(*array, words, start, end)) return std::nullopt;
      return Mask{words, start};
    }
    const auto& bits = ((const BitDocSet*) filter)->bits();
    if (bits.nextSetBit(start, end) >= end) return std::nullopt;
    int32_t origin = start & ~63;
    return Mask{{bits.words + (origin >> 6), FixedBitSet::sizeInWords(end - origin)}, origin};
  }

  // The first member in [min, max), or max when there is none.
  int32_t nextMember(const DocSet& filter, int32_t min, int32_t max) {
    if (min >= max) return max;
    if (const ArrDocSet* array = asArray(&filter)) {
      return std::min(cursor.advance(*array, min), max);
    }
    return std::min(((const BitDocSet&) filter).bits().nextSetBit(min, max), max);
  }

  // The first doc from min on that the filter can accept, or INT_MAX (END).
  int32_t next(const DocSet* filter, int32_t min) {
    const ArrDocSet* array = asArray(filter);
    return array != nullptr ? cursor.advance(*array, min) : min;
  }

  // Where a window from start ends, up to limit.
  int32_t end(const DocSet* filter, int32_t start, int32_t limit) {
    const ArrDocSet* array = asArray(filter);
    if (array == nullptr) return limit;
    docs = cursor.range(*array, start, limit);
    return docs.empty() ? start : docs.back() + 1;
  }

  // The docs of an array filter in that window.
  std::span<const int32_t> arrayDocs() const { return docs; }

  // Clear the bits (bit 0 == start) of docs that the filter does not accept.
  void intersect(const DocSet* filter, std::span<uint64_t> words, int32_t start, int32_t end) const {
    if (filter == nullptr) return;
    if (filter->type == DocSet::BITSET) {
      intersectBitSetWindow(words, start, end, ((const BitDocSet*) filter)->bits());
    } else {
      intersectArrayWindow(words, start, docs);
    }
  }
};

// Part `index` of `count` consecutive parts of a segment's documents, so that
// several threads can walk one domain. The parts of a walk cover every document
// once, in document order. The default is the whole segment.
struct DomainPart {
  // Parts hold whole bitset words and whole numeric column blocks.
  static constexpr int64_t ALIGN = 4096;

  int32_t index = 0;
  int32_t count = 1;

  bool whole() const { return count == 1; }

  // This part of [0, size).
  std::pair<int64_t, int64_t> of(int64_t size) const {
    if (whole()) return {0, size};
    int64_t step = (size + count * ALIGN - 1) / (count * ALIGN) * ALIGN;
    return {std::min(size, index * step), std::min(size, (index + 1) * step)};
  }

  std::pair<int32_t, int32_t> docs(int32_t maxDoc) const {
    auto [begin, end] = of(maxDoc);
    return {(int32_t)begin, (int32_t)end};
  }

  // This part of an array domain's docs.
  std::span<int32_t> docs(ArrDocSet& domain, int32_t maxDoc) const {
    auto all = domain.docs();
    if (whole()) return all;
    auto [begin, end] = docs(maxDoc);
    auto first = std::ranges::lower_bound(all, begin);
    return {first, std::ranges::lower_bound(first, all.end(), end)};
  }
};

class DocSetBuilder {
  int32_t bitCard = 0;
  #ifndef NDEBUG
  int32_t lastDoc = -1;

  void checkMonotonic(int32_t docid) {
    assert(docid >= 0);
    assert(docid < max);
    assert(docid > lastDoc);
    lastDoc = docid;
  }

  void checkWindowWordsMonotonic(const uint64_t* words, int32_t windowStart,
                                 int32_t windowEnd) {
    assert(windowStart >= 0);
    assert(windowEnd >= windowStart);
    assert(windowEnd <= max);
    int32_t nbits = windowEnd - windowStart;
    int32_t nwords = (nbits + 63) >> 6;
    for (int32_t wordIdx = 0; wordIdx < nwords; wordIdx++) {
      uint64_t word = maskedWindowWord(words[wordIdx], wordIdx, nwords, nbits);
      while (word != 0) {
        int32_t bit = (int32_t) std::countr_zero(word);
        checkMonotonic(windowStart + (wordIdx << 6) + bit);
        word &= word - 1;
      }
    }
  }
  #endif

  static uint64_t lowBitsMask(int32_t bits) {
    assert(bits >= 0 && bits <= 64);
    if (bits == 0) return 0;
    if (bits == 64) return ~0ULL;
    return (1ULL << bits) - 1ULL;
  }

  static uint64_t maskedWindowWord(uint64_t word, int32_t wordIdx,
                                   int32_t nwords, int32_t nbits) {
    if (wordIdx + 1 == nwords) {
      int32_t validBits = nbits & 63;
      if (validBits != 0) {
        word &= lowBitsMask(validBits);
      }
    }
    return word;
  }

  void promoteToBits() {
    assert(!bits);
    bitDocs.emplace(max);
    bits = &bitDocs->mutableBits();
    for (auto d : docs) {
      bits->set(d);
    }
    bitCard = (int32_t)docs.size();
    docs.clear();
    docs.shrink_to_fit();
  }

  void appendWindowDocsToArray(const uint64_t* words, int32_t windowStart,
                               int32_t windowEnd, int32_t maxDocsToAppend) {
    if (maxDocsToAppend <= 0) {
      return;
    }
    int32_t nbits = windowEnd - windowStart;
    int32_t nwords = (nbits + 63) >> 6;
    size_t size = docs.size();
    docs.resize(size + (size_t) maxDocsToAppend);
    int32_t* out = docs.data() + size;
    int32_t* end = out + maxDocsToAppend;
    for (int32_t from = 0; from < nwords && out != end; from += 8) {
      uint32_t found = screaming::nonzeroWords(words + from, std::min(8, nwords - from));
      for (; found != 0; found &= found - 1) {
        int32_t wordIdx = from + std::countr_zero(found);
        uint64_t word = maskedWindowWord(words[wordIdx], wordIdx, nwords, nbits);
        int32_t wordStart = windowStart + (wordIdx << 6);
        for (; word != 0 && out != end; word &= word - 1) *out++ = wordStart + (int32_t) std::countr_zero(word);
      }
    }
    docs.resize((size_t) (out - docs.data()));
  }

  void orWindowWordsToBits(const uint64_t* words, int32_t windowStart,
                           int32_t windowEnd, int32_t wordCard) {
    assert(bits != nullptr);
    int32_t nbits = windowEnd - windowStart;
    int32_t nwords = (nbits + 63) >> 6;
    int32_t destWord = windowStart >> 6;
    int32_t shift = windowStart & 63;
    int32_t bitWordCount = (int32_t) FixedBitSet::sizeInWords(max);

    for (int32_t i = 0; i < nwords; i++) {
      uint64_t source = maskedWindowWord(words[i], i, nwords, nbits);
      if (source == 0) {
        continue;
      }

      int32_t lowWord = destWord + i;
      if (lowWord < bitWordCount) {
        uint64_t low = shift == 0 ? source : source << shift;
        bits->words[lowWord] |= low;
      }

      if (shift != 0) {
        int32_t highWord = lowWord + 1;
        if (highWord < bitWordCount) {
          uint64_t high = source >> (64 - shift);
          if (high != 0) {
            bits->words[highWord] |= high;
          }
        }
      }
    }
    bitCard += wordCard;
  }

public:
  const int32_t max;
  std::vector<int32_t> docs;
  std::optional<RAMBitDocSet> bitDocs;
  FixedBitSet* bits = nullptr;
  DocSetBuilder(int32_t max) : max(max) {}

  static int32_t arrayLimitFor(int32_t maxDoc) noexcept {
    return (maxDoc + 31) >> 5;
  }

  // build() compacts arrays; empty arrays retain one element of storage.
  static size_t estimateBytes(int32_t maxDoc, int32_t card) {
    assert(card >= 0 && card <= maxDoc);
    return card <= arrayLimitFor(maxDoc)
        ? ArrDocSet::ramBytesForCapacity((size_t)std::max(1, card))
        : RAMBitDocSet::ramBytesForSize(maxDoc);
  }

  int32_t arrayLimit() const noexcept {
    return arrayLimitFor(max);
  }

  // The members of a bitset, at most `most` and so few enough for build() to
  // make an array of them.
  static std::unique_ptr<DocSet> toArray(const FixedBitSet& bits, int32_t most) {
    int32_t maxDoc = bits.size();
    assert(most <= arrayLimitFor(maxDoc));
    DocSetBuilder builder(maxDoc);
    builder.docs.reserve((size_t) most);
    builder.addWindowWords(bits.words, 0, maxDoc, most);
    return builder.build();
  }

  void add(int32_t docid) LUXIR_INLINE {
    #ifndef NDEBUG
    checkMonotonic(docid);
    #endif
    if (bits) {
      bits->set(docid);
      bitCard++;
      return;
    }
    if (docs.size() < (size_t) arrayLimit()) {
      docs.emplace_back(docid);
      return;
    }
    promoteToBits();
    bits->set(docid);
    bitCard++;
  }

  void addSorted(std::span<const int32_t> sortedDocs) {
    if (sortedDocs.empty()) {
      return;
    }
#ifndef NDEBUG
    for (int32_t doc : sortedDocs) {
      checkMonotonic(doc);
    }
#endif
    if (bits) {
      for (int32_t doc : sortedDocs) {
        bits->set(doc);
      }
      bitCard += (int32_t) sortedDocs.size();
      return;
    }

    int32_t limit = arrayLimit();
    int32_t appendBeforePromotion = std::min(
        (int32_t) sortedDocs.size(),
        std::max<int32_t>(0, limit - (int32_t) docs.size()));
    docs.insert(docs.end(), sortedDocs.begin(),
                sortedDocs.begin() + appendBeforePromotion);
    if (appendBeforePromotion == (int32_t) sortedDocs.size()) {
      return;
    }

    promoteToBits();
    for (int32_t doc : sortedDocs.subspan((size_t) appendBeforePromotion)) {
      bits->set(doc);
    }
    bitCard += (int32_t) sortedDocs.size() - appendBeforePromotion;
  }

  int32_t card() const {
    return bits ? bitCard : (int32_t) docs.size();
  }

  // Every doc in [begin, end), all above the docs added so far.
  void addRange(int32_t begin, int32_t end) {
    assert(begin >= 0 && begin <= end && end <= max);
    if (begin == end) {
      return;
    }
    #ifndef NDEBUG
    assert(begin > lastDoc);
    lastDoc = end - 1;
    #endif
    int32_t n = end - begin;
    if (!bits) {
      if ((int32_t) docs.size() + n <= arrayLimit()) {
        for (int32_t doc = begin; doc < end; doc++) {
          docs.emplace_back(doc);
        }
        return;
      }
      promoteToBits();
    }
    int32_t firstWord = begin >> 6;
    int32_t lastWord = (end - 1) >> 6;
    uint64_t firstMask = ~0ULL << (begin & 63);
    uint64_t lastMask = ~0ULL >> (63 - ((end - 1) & 63));
    if (firstWord == lastWord) {
      bits->words[firstWord] |= firstMask & lastMask;
    } else {
      bits->words[firstWord] |= firstMask;
      std::fill(bits->words + firstWord + 1, bits->words + lastWord, ~0ULL);
      bits->words[lastWord] |= lastMask;
    }
    bitCard += n;
  }

  void addWindowWords(const uint64_t* words, int32_t windowStart,
                      int32_t windowEnd, int32_t wordCard) {
    assert(words != nullptr);
    assert(windowStart >= 0);
    assert(windowEnd >= windowStart);
    assert(windowEnd <= max);
    assert(wordCard >= 0);
    if (windowEnd <= windowStart) {
      assert(wordCard == 0);
      return;
    }

    if (wordCard == 0) {
      return;
    }

    #ifndef NDEBUG
    checkWindowWordsMonotonic(words, windowStart, windowEnd);
    #endif

    if (bits) {
      orWindowWordsToBits(words, windowStart, windowEnd, wordCard);
      return;
    }

    int32_t limit = arrayLimit();
    if ((int32_t) docs.size() + wordCard <= limit) {
      appendWindowDocsToArray(words, windowStart, windowEnd, wordCard);
      return;
    }

    int32_t appendBeforePromotion = std::max<int32_t>(0, limit - (int32_t) docs.size());
    appendWindowDocsToArray(words, windowStart, windowEnd, appendBeforePromotion);
    promoteToBits();
    orWindowWordsToBits(words, windowStart, windowEnd,
                        wordCard - appendBeforePromotion);
  }

  // Disjoint ranges of the set may be filled at once: beginRanges() on the
  // owner, then one range(builder) per filling thread, each
  // adding only docs of its own 64-aligned ranges (the first may go on in the
  // word where the owner was), then finishRanges() with
  // the number added by those threads. build() gives the same set as adding in order.
  void beginRanges() {
    if (!bits) promoteToBits();
    assert(bitDocs);
  }

  static DocSetBuilder range(DocSetBuilder& whole) {
    assert(whole.bitDocs);
    DocSetBuilder part(whole.max);
    part.bits = whole.bits;
    return part;
  }

  void finishRanges(int32_t added) {
    assert(bitDocs);
    bitCard += added;
    if (bitCard > arrayLimit()) return;
    docs.reserve((size_t)bitCard);
    for (size_t word = 0; word < FixedBitSet::sizeInWords(max); word++) {
      for (uint64_t left = bits->words[word]; left != 0; left &= left - 1) {
        docs.push_back((int32_t) (word * 64) + std::countr_zero(left));
      }
    }
    assert((int32_t)docs.size() == bitCard);
    bitDocs.reset();
    bits = nullptr;
  }

  std::unique_ptr<DocSet> build() {
    if (bitDocs.has_value()) {
      bitDocs->setCard(bitCard);
      return std::make_unique<RAMBitDocSet>(std::move(*bitDocs));
    }
    docs.shrink_to_fit();
    return std::make_unique<ArrDocSet>(std::move(docs));
  }
};

inline int64_t DocSet::intersectionCard(DocSet* a, DocSet* b) {
  if (a == b) return a->card();
  if (a->type == BITSET && b->type == BITSET) {
    const FixedBitSet& x = ((BitDocSet*) a)->bits();
    const FixedBitSet& y = ((BitDocSet*) b)->bits();
    if (x.size() != y.size()) {
      throw std::invalid_argument("DocSet bitset sizes differ");
    }
    size_t nWords = FixedBitSet::sizeInWords(x.size());
    int64_t count = 0;
    for (size_t word = 0; word < nWords; word++) {
      count += std::popcount(x.words[word] & y.words[word]);
    }
    return count;
  }
  // Drive an array (the smaller one when both are) and probe the other set.
  if (a->type != ARRAY || (b->type == ARRAY && b->card() < a->card())) {
    std::swap(a, b);
  }
  DocSetProbe probe(b);
  int64_t count = 0;
  probe.intersect(((ArrDocSet*) a)->docs(), [&](int32_t, auto) LUXIR_INLINE { count++; });
  return count;
}

/// Merge two or more DocSets into a single new DocSet.
inline std::unique_ptr<DocSet> DocSet::intersect(std::span<DocSet*> sets) {
  assert(sets.size() > 1);
  std::sort(sets.begin(), sets.end(), [](DocSet* a, DocSet* b) {
    return a->card() < b->card();
  });

  size_t firstBitset = sets.size();
  bool allBitsets = true;
  for (size_t i = 0; i < sets.size(); i++) {
    if (sets[i]->type == BITSET) {
      if (firstBitset == sets.size()) {
        firstBitset = i;
      }
    } else {
      allBitsets = false;
    }
  }

  int32_t nbits = -1;
  if (firstBitset != sets.size()) {
    nbits = ((BitDocSet*) sets[firstBitset])->bits().size();
    for (DocSet* set : sets) {
      if (set->type == BITSET) {
        if (((BitDocSet*) set)->bits().size() != nbits) {
          throw std::invalid_argument("DocSet bitset sizes differ");
        }
      } else {
        auto docs = ((ArrDocSet*) set)->docs();
        if (!docs.empty() && (docs.front() < 0 || docs.back() >= nbits)) {
          throw std::invalid_argument("DocSet array is outside bitset range");
        }
      }
    }
  }

  if (allBitsets) {
    auto& firstBits = ((BitDocSet*) sets[0])->bits();
    auto nWords = firstBits.sizeInWords(nbits);
    auto result = std::make_unique<RAMBitDocSet>(nbits);
    auto& bits = result->mutableBits();
    memcpy(bits.words, firstBits.words, nWords * sizeof(*bits.words));
    for (size_t i = 1; i + 1 < sets.size(); i++) {
      for (size_t word = 0; word < nWords; word++) {
        bits.words[word] &= ((BitDocSet*)sets[i])->bits().words[word];
      }
    }
    const auto& last = ((BitDocSet*)sets.back())->bits();
    int32_t card = 0;
    for (size_t word = 0; word < nWords; word++) {
      card += std::popcount(bits.words[word] &= last.words[word]);
    }
    result->setCard(card);
    return result;
  }

  // Mixed representations use the true smallest-cardinality set as the lead.
  // Iterating it and probing the rest is total for either lead representation.
  // Lead docs ascend, so each probe's array cursor only moves forward.
  std::vector<int32_t> outputDocs;
  outputDocs.reserve((size_t) sets[0]->card());
  std::vector<DocSetProbe> probes(sets.begin() + 1, sets.end());
  auto matchesRest = [&](int32_t doc) {
    for (auto& probe : probes) {
      if (!probe.get(doc)) {
        return false;
      }
    }
    return true;
  };

  if (sets[0]->type == ARRAY) {
    for (int32_t doc : ((ArrDocSet*) sets[0])->docs()) {
      if (matchesRest(doc)) {
        outputDocs.emplace_back(doc);
      }
    }
  } else {
    const FixedBitSet& bits = ((BitDocSet*) sets[0])->bits();
    size_t nWords = FixedBitSet::sizeInWords(bits.size());
    for (size_t wordIdx = 0; wordIdx < nWords; wordIdx++) {
      uint64_t word = bits.words[wordIdx];
      if (wordIdx + 1 == nWords && (bits.size() & 63) != 0) {
        word &= (1ULL << (bits.size() & 63)) - 1ULL;
      }
      while (word != 0) {
        int32_t doc = (int32_t) ((wordIdx << 6) + std::countr_zero(word));
        if (matchesRest(doc)) {
          outputDocs.emplace_back(doc);
        }
        word &= word - 1;
      }
    }
  }

  outputDocs.shrink_to_fit();
  return std::make_unique<ArrDocSet>(std::move(outputDocs));
}

inline std::unique_ptr<DocSet> DocSet::andNot(
    DocSet* base, std::span<DocSet*> exclusions, int32_t maxDoc) {
  auto validate = [maxDoc](DocSet* set) {
    if (set->type == BITSET) {
      if (((BitDocSet*) set)->bits().size() != maxDoc) {
        throw std::invalid_argument("DocSet bitset sizes differ");
      }
    } else {
      auto docs = ((ArrDocSet*) set)->docs();
      if (!docs.empty() && (docs.front() < 0 || docs.back() >= maxDoc)) {
        throw std::invalid_argument("DocSet array is outside bitset range");
      }
    }
  };
  if (base != nullptr) validate(base);
  for (DocSet* excluded : exclusions) validate(excluded);

  if (base != nullptr && base->type == ARRAY) {
    DocSetBuilder builder(maxDoc);
    // Ascending base docs let array probes gallop forward through exclusions.
    std::vector<DocSetProbe> probes(exclusions.begin(), exclusions.end());
    for (int32_t doc : ((ArrDocSet*) base)->docs()) {
      bool excluded = false;
      for (auto& probe : probes) {
        if (probe.get(doc)) {
          excluded = true;
          break;
        }
      }
      if (!excluded) builder.add(doc);
    }
    return builder.build();
  }

  auto result = std::make_unique<RAMBitDocSet>(maxDoc);
  auto& bits = result->mutableBits();
  size_t numWords = FixedBitSet::sizeInWords(maxDoc);
  if (base == nullptr) {
    std::fill(bits.words, bits.words + numWords, ~0ULL);
  } else {
    const auto& from = ((BitDocSet*) base)->bits();
    std::copy(from.words, from.words + FixedBitSet::sizeInWords(from.size()), bits.words);
  }
  for (DocSet* excluded : exclusions) {
    if (excluded->type == BITSET) {
      const auto& drop = ((BitDocSet*) excluded)->bits();
      for (size_t word = 0; word < numWords; word++) {
        bits.words[word] &= ~drop.words[word];
      }
    } else {
      for (int32_t doc : ((ArrDocSet*) excluded)->docs()) {
        bits.words[doc >> 6] &= ~(1ULL << (doc & 63));
      }
    }
  }
  if ((maxDoc & 63) != 0) {
    bits.words[numWords - 1] &= (1ULL << (maxDoc & 63)) - 1;
  }
  if (exclusions.empty()) result->setCard(base ? base->cachedCard() : maxDoc);
  return result;
}

inline std::unique_ptr<DocSet> DocSet::union_(std::span<DocSet*> sets) {
  assert(sets.size() > 1);

  // If any input is BITSET, the result is a BITSET sized to match. Invalid
  // mixed ranges and mismatched BITSET sizes are rejected in every build.
  size_t firstBitset = sets.size();
  for (size_t i = 0; i < sets.size(); i++) {
    if (sets[i]->type == BITSET) {
      firstBitset = i;
      break;
    }
  }

  if (firstBitset < sets.size()) {
    auto& firstBits = ((BitDocSet*)sets[firstBitset])->bits();
    int32_t nbits = firstBits.size();
    auto nWords = firstBits.sizeInWords(nbits);
    auto result = std::make_unique<RAMBitDocSet>(nbits);
    auto& bits = result->mutableBits();
    for (size_t i = 0; i < sets.size(); i++) {
      if (i == firstBitset) continue;
      if (sets[i]->type == BITSET) {
        auto& other = ((BitDocSet*)sets[i])->bits();
        if (other.size() != nbits) {
          throw std::invalid_argument("DocSet bitset sizes differ");
        }
        for (size_t w = 0; w < nWords; w++) {
          bits.words[w] |= other.words[w];
        }
      } else {
        for (auto doc : ((ArrDocSet*)sets[i])->docs()) {
          if (doc < 0 || doc >= nbits) {
            throw std::invalid_argument("DocSet array is outside bitset range");
          }
          bits.set(doc);
        }
      }
    }
    int32_t card = 0;
    for (size_t word = 0; word < nWords; word++) {
      card += std::popcount(bits.words[word] |= firstBits.words[word]);
    }
    result->setCard(card);
    return result;
  }

  // All ARRAYs -> N-way sort-merge using std::set_union with two scratch
  // buffers, ping-ponging the running output.
  std::vector<int32_t> buf0;
  std::vector<int32_t> buf1;
  std::span<int32_t> a = ((ArrDocSet*)sets[0])->docs();
  std::span<int32_t> b = ((ArrDocSet*)sets[1])->docs();
  std::vector<int32_t>* current = &buf0;
  current->reserve(a.size() + b.size());
  std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(*current));

  std::vector<int32_t>* scratch = &buf1;
  for (size_t i = 2; i < sets.size(); i++) {
    auto next = ((ArrDocSet*)sets[i])->docs();
    scratch->clear();
    scratch->reserve(current->size() + next.size());
    std::set_union(current->begin(), current->end(),
                   next.begin(), next.end(),
                   std::back_inserter(*scratch));
    std::swap(current, scratch);
  }
  current->shrink_to_fit();
  return std::make_unique<ArrDocSet>(std::move(*current));
}


inline DocSet& DocSet::emptyInstance() {
  static ArrDocSet instance(std::vector<int32_t>{});
  return instance;
}

inline DomainHandle DomainHandle::empty() {
  // A non-owning pin: the static set needs no lifetime, and the alias keeps
  // ownsStorage() false.
  static const char tag = 0;
  static const std::shared_ptr<const void> pin(std::shared_ptr<const void>{}, &tag);
  return DomainHandle(&DocSet::emptyInstance(), pin);
}

}
