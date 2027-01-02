// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <exception>
#include <functional>
#include <span>
#include <string_view>

#include "luxir/store/ReadTypes.h"
#include "luxir/reader/TermInterval.h"
#include "SegmentSet.h"

namespace luxir {

class Query;
class AutomatonQuery;
class ReadScope;
class RequestMemTracker;
class TermFactsCache;
class ReadDeclarer;
struct TermReadUse;
struct StreamUse;
struct CachedFieldInfo;
struct CachedTermInfo;
struct DictionaryBindings;

struct DictionaryScan {
  TermInterval interval;
  SegmentSet segments;
  const AutomatonQuery* automaton = nullptr;

  bool whole() const { return !automaton && interval.whole(); }
};

// Shared by the request's view caches during serial materialization.
struct TermReadBatch {
  struct Demand {
    TermFactsCache& cache;
    CachedFieldInfo& field;
    CachedTermInfo* term; // Null for a field-wide demand.
    SegmentSet segments;
    uint8_t products = 0; // A field-wide demand's FIELD_NORMS or TERM_DICTIONARY.
    TermInterval interval = {}; // A single-interval scan, independent of products.
    const AutomatonQuery* automaton = nullptr;
  };

  void* owner = nullptr;
  void (*onMiss)(void*, const Demand&) = nullptr;
  TermFactsCache* dictionaryKeyOwner = nullptr; // Shares retained bounds across request views.
#ifndef NDEBUG
  bool projecting = false;
#endif
};

class TermReadResolver {
  friend class TermFactsCache;
  class Driver;
  class Probe;

  enum class BindResult { Done, NeedsBatch };
  static BindResult bindTerm(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field,
                       std::string_view term, CachedTermInfo& info, uint8_t products, SegmentSet segments);
  static BindResult bindTerm(ReadScope& scope, TermFactsCache& cache, std::span<const StreamUse> products);
  static size_t tryProducts(ReadScope& scope, TermFactsCache& cache, std::span<const StreamUse> products);
  // A conjunction of exact terms reads by windows where its terms' whole docs
  // would not fit the pin ceiling, and publishes its matches there. A scored
  // lead is read and bound whole; only the other terms are windowed.
  static void bindWindows(ReadScope& scope, TermFactsCache& cache, std::span<const StreamUse> products,
                          const Query& owner, const CachedTermInfo* lead);
  static BindResult bindNorms(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field, SegmentSet segments);
  static BindResult bindDictionaries(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field,
                                     SegmentSet segments);
  static BindResult bindDictionaryScan(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field,
      DictionaryScan scan, DictionaryBindings& bindings);

public:
  struct Checkpoint {
    void* context = nullptr;
    void (*check)(void*) = nullptr;
    void operator()() const { if (check) check(context); }
  };

  struct FrontierEntry {
    ReadRange range;
    bool transient; // Dictionary bytes are released after decoding.
  };

  struct Recipient {
    size_t slot;
    const TermFactsCache* cache;
    size_t segment;
    std::string_view field;
    const std::string_view* term; // Null for field-wide norms.
  };

  struct SlotResult {
    ReadView view;
    std::exception_ptr error;
  };

  struct WaveEvent {
    enum class Phase { SEALED, SETTLED };
    Phase phase;
    std::span<const FrontierEntry> frontier;
    std::span<const Recipient> recipients;
    std::span<const SlotResult> results;
    size_t registered;
    size_t blocksDecoded;
  };

  using Observer = std::function_ref<void(const WaveEvent&)>;
  static constexpr uint64_t SMALL_DICTIONARY_BYTES = 64ULL << 10;
  static constexpr uint64_t SMALL_SCAN_DICTIONARY_BYTES = 256ULL << 10;
  // Leaves scanned dictionaries to the scans' on-demand reads, for comparisons.
  static inline bool disableDictionariesForTests = false;
  // Binds a conjunction's whole docs even when they exceed the pin ceiling, for comparisons.
  static inline bool disableWindowsForTests = false;
  // Leaves declared field parts to their suppliers' shared round, for comparisons.
  static inline bool disableFieldPartsForTests = false;
  // Trie plus block starts up to this size are read whole: about one request, and later lookups need no other.
  static constexpr uint64_t SMALL_ROUTING_BYTES = 1ULL << 20;

  // Scope protects the views of all consumers, including certified cache hits.
  // Pass each cache once. Distinct caches may refer to the same dictionary.
  static void resolveDeclared(ReadScope& scope, std::span<TermFactsCache* const> caches,
                              Checkpoint checkpoint = {nullptr, nullptr},
                              const TermReadBatch::Demand* initiating = nullptr,
                              const ReadDeclarer* projection = nullptr);
  static uint64_t setSmallDictionaryBytesForTests(uint64_t bytes);
  static uint64_t setSmallScanDictionaryBytesForTests(uint64_t bytes);
  static uint32_t setCoverFloorCallsForTests(uint32_t calls);
  static uint64_t setSmallRoutingBytesForTests(uint64_t bytes);
  static const Observer* setObserverForTests(const Observer* observer);
};

} // namespace luxir
