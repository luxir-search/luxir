// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermReadResolver.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <memory_resource>
#include <new>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "TermFactsCache.h"
#include "CatalogPredicates.h"
#include "QueryPruning.h"
#include "ReadDeclarer.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {
namespace {

std::atomic<uint64_t> smallDictionaryBytes = TermReadResolver::SMALL_DICTIONARY_BYTES;
thread_local const TermReadResolver::Observer* waveObserver = nullptr;

constexpr size_t NO_SLOT = SIZE_MAX;
constexpr size_t FAILED_SLOT = NO_SLOT - 1;
constexpr uint8_t NORMS_VALUES = 1, NORMS_BITMAP = 2, NORMS_READY = NORMS_VALUES | NORMS_BITMAP;
constexpr uint8_t DICTIONARY_OFFSETS = 1, DICTIONARY_TRIE = 2, DICTIONARY_BLOCKS = 4,
    DICTIONARY_READY = DICTIONARY_OFFSETS | DICTIONARY_TRIE | DICTIONARY_BLOCKS;

using Status = CachedTermInfo::SegmentFacts::Status;
using Navigation = std::array<ReadView, 2>;
using RoutingParts = std::array<SegmentCore::TypedSlice, 2>;

enum class RoutingPin { HIT, MISS, FAILED };

struct Target {
  std::string_view key;
  CachedTermInfo* info;
  ReadDemand demand;
  std::span<uint8_t> guarded = {}; // Released products per segment, filled at frontier boundaries.
};

struct Seed {
  TermFactsCache* cache;
  CachedFieldInfo* field;
  std::span<Target> terms;
  SegmentSet norms;
  std::span<uint8_t> guardedNorms = {}; // Released field-only norms per segment.
  SegmentSet dictionary = SegmentSet::empty(); // Segments whose whole dictionary is held.
};

struct FieldSegment {
  const Seed* seed;
  size_t segment;
  const DecodedFieldRecord* info;
  PostingsReader* reader;
};

struct Lookup {
  FieldSegment field;
  const Target* target;
  uint8_t products; // Only products needed by this segment.
  bool verifyAbsent = false; // Test-only validation runs through the same block probe.
};

// Most demand calls have only one target in each dictionary and block.
class Targets {
  Lookup first = {};
  std::pmr::vector<Lookup> many;
  bool any = false;
public:
  explicit Targets(std::pmr::memory_resource* memory) : many(memory) {}
  void add(Lookup lookup) {
    if (!any) {
      first = lookup;
      any = true;
    } else {
      if (many.empty()) many.push_back(first);
      many.push_back(lookup);
    }
  }
  std::span<Lookup> values() {
    if (!many.empty()) return many;
    return {&first, any ? 1u : 0u};
  }
  std::span<const Lookup> values() const {
    if (!many.empty()) return many;
    return {&first, any ? 1u : 0u};
  }
};

struct Ticket {
  ReadView view;
  size_t slot = NO_SLOT;
};

struct RouteJob {
  Targets targets;
  std::array<Ticket, 2> routing;
  RoutingParts parts;
  size_t whole;
};

struct BlockJob {
  Targets targets;
  Navigation navigation;
  TermsEnum::BlockPart part;
  size_t slot;
};

struct Install {
  FieldSegment field;
  const Target* target; // Null for norms and dictionaries.
  uint8_t product; // A stream product, or a norms or dictionary component.
  size_t slot;
  bool dictionary = false;
};

struct RangeKey {
  const InputFile* file;
  uint64_t offset;
  uint64_t length;
  PartKind kind;
  bool operator==(const RangeKey&) const = default;
};

struct RangeHash {
  size_t operator()(const RangeKey& key) const {
    size_t hash = std::hash<const InputFile*>()(key.file);
    hash = Hash::hash(&key.offset, sizeof(key.offset), hash);
    hash = Hash::hash(&key.length, sizeof(key.length), hash);
    return Hash::hash(&key.kind, sizeof(key.kind), hash);
  }
};

struct Wave {
  std::pmr::vector<TermReadResolver::FrontierEntry> frontier;
  std::pmr::unordered_map<RangeKey, size_t, RangeHash> slots;
  std::pmr::vector<RouteJob> routes;
  std::pmr::vector<BlockJob> blocks;
  std::pmr::vector<Install> installs;
  std::pmr::unordered_set<uintptr_t> normInstalls; // Readiness address and component, only for missed norms.

  explicit Wave(std::pmr::memory_resource* memory)
      : frontier(memory), slots(memory), routes(memory), blocks(memory), installs(memory), normInstalls(memory) {}

  static RangeKey key(ReadRange range) {
    return {&range.file(), range.extent().offset(), range.extent().length(), range.kind()};
  }

  size_t ask(ReadRange range, bool transient) {
    auto [it, fresh] = slots.try_emplace(key(range), frontier.size());
    if (fresh) frontier.push_back({range, transient});
    return it->second;
  }

  void clear() {
    frontier.clear();
    slots.clear();
    routes.clear();
    blocks.clear();
    installs.clear();
    normInstalls.clear();
  }
};

enum class FailureOrigin { SLOT, PROBE, CATALOG };

void checkFailure(std::exception_ptr error, FailureOrigin origin) {
  try {
    std::rethrow_exception(error);
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const std::logic_error&) {
    throw;
  } catch (const ResourceExhaustedError& e) {
    if (e.code == "request_memory_exceeded") throw;
    if (origin != FailureOrigin::SLOT && e.code != "request_pin_limit_exceeded"
        && e.code != "cache_memory_limit") throw;
  } catch (const SegmentCorruptError&) {
    // Decode failures can be deferred until a consumer needs these facts.
  } catch (const FileIOException&) {
  } catch (const StorageReadExpiredError&) {
  } catch (const RequestError& e) {
    if (origin != FailureOrigin::SLOT &&
        !(origin == FailureOrigin::CATALOG && e.code == "field_type_mismatch")) throw;
  } catch (...) {
    if (origin != FailureOrigin::SLOT) throw;
  }
}

struct Misses {
  Wave waves[2]; // The next frontier can fill while the previous one settles.
  unsigned next = 0;
  std::pmr::vector<RouteJob> retry;
  std::pmr::unordered_map<RangeKey, std::exception_ptr, RangeHash> failed;

  explicit Misses(std::pmr::memory_resource* memory)
      : waves{Wave(memory), Wave(memory)}, retry(memory), failed(memory) {}

  Wave& pending() { return waves[next]; }
};

} // namespace

class TermReadResolver::Probe {
public:
  class DriverSlot;

private:
  ReadScope& scope;
  ReadScopeAccess pins;
  DriverSlot& driver;
  TermFactsCache* cache; // Supplies the demand driver only when a probe needs it.
  char scratch[TermsEnum::TERM_BUFFER_BYTES]; // Reused by every exact cursor.

  Driver& missDriver();
  void fail(std::exception_ptr error, FailureOrigin origin = FailureOrigin::PROBE);
  void queueStream(const Lookup& lookup, uint8_t product, size_t slot);
  void queueNorm(const FieldSegment& field, uint8_t& ready, uint8_t component, size_t slot);
  void queueDictionary(const FieldSegment& field, uint8_t component, size_t slot);

public:
  Probe(ReadScope& scope, DriverSlot& driver, TermFactsCache* cache = nullptr)
      : scope(scope), pins(scope), driver(driver), cache(cache) {}

  ReadScopeAccess& readPins() { return pins; }
  char* termBuffer() { return scratch; }
  size_t acquire(const ReadRange& range, ReadView& view, bool transient = false);
  void exact(const Lookup& lookup);
  RoutingPin tryRouting(const FieldSegment& field, const RoutingParts& parts, Navigation& views);

  static RoutingParts routingParts(const FieldSegment& field) {
    auto offsets = field.info->termBlockOffsets();
    return {{{offsets, PartKind::TERM_OFFSETS},
             {field_parts::termTrie(offsets, field.info->terms()->trieBytes), PartKind::TERM_TRIE}}};
  }

  static void initTerm(const Seed& seed, CachedTermInfo& term) {
    auto& cache = *seed.cache;
    auto& cold = term.coldState(cache.pool);
    if (!cold.segments.empty()) return;
    auto size = cache.numSegments();
    using Facts = CachedTermInfo::SegmentFacts;
    using StatePtr = const TermsEnum::PostingsState*;
    static_assert(alignof(Facts) >= alignof(StatePtr));
    auto* storage = cache.allocRetained((sizeof(Facts) + 3 * sizeof(StatePtr)) * size, alignof(Facts));
    auto* facts = new (storage) Facts[size];
    auto* states = new (storage + sizeof(Facts) * size) StatePtr[3 * size]();
    cold.segments = {facts, size};
    cold.remaining = size;
    term.postingsStates = states;
    term.positionsStates = states + size;
    term.metadataStates = states + 2 * size;
    term.unresolved = size != 0;
  }

  static void commit(const Lookup& lookup, Status status) {
    auto& term = *lookup.target->info;
    auto& cold = *term.cold;
    auto& facts = cold.segments[lookup.field.segment];
    facts.status = status;
    if (status == Status::FOUND) term.metadataStates[lookup.field.segment] = &facts.facts.state;
    else cold.hasAbsence = true;
    if (--cold.remaining != 0) return;
    for (const auto& segment : cold.segments) {
      if (segment.status != Status::FOUND) continue;
      term.termStats.docFreq += segment.facts.state.docFreq;
      term.termStats.totalTermFreq += segment.facts.state.totalTermFreq;
    }
    term.unresolved = false;
  }

  static std::span<uint8_t> normBits(const Seed& seed) {
    auto& ready = seed.field->cold->normsReady;
    if (ready.empty()) ready = seed.cache->pool.make_span_zeroed<uint8_t>(seed.cache->numSegments());
    return ready;
  }

  static std::span<uint8_t> dictionaryBits(const Seed& seed) {
    auto& ready = seed.field->cold->dictionaryReady;
    if (ready.empty()) ready = seed.cache->pool.make_span_zeroed<uint8_t>(seed.cache->numSegments());
    return ready;
  }

  // The routing data and the term blocks a scan reads, retained in the scope.
  // A block an exact lookup asked for in the same wave is retained with them.
  void dictionary(const FieldSegment& field, uint8_t& ready) {
    auto* terms = field.info ? field.info->terms() : nullptr;
    if (!terms) {
      ready = DICTIONARY_READY;
      return;
    }
    auto offsets = field.info->termBlockOffsets();
    const std::array<std::tuple<field_parts::Slice, PartKind, uint8_t>, 3> parts{{
        {offsets, PartKind::TERM_OFFSETS, DICTIONARY_OFFSETS},
        {field_parts::termTrie(offsets, terms->trieBytes), PartKind::TERM_TRIE, DICTIONARY_TRIE},
        {terms->dictionaryBlocks(), PartKind::TERM_BLOCKS, DICTIONARY_BLOCKS}}};
    for (const auto& [part, kind, component] : parts) {
      if (ready & component) continue;
      if (!part.bytes) {
        ready |= component;
        continue;
      }
      ReadView view;
      size_t slot = acquire(field.reader->core().part(part, kind).whole(), view);
      if (slot == NO_SLOT) ready |= component;
      else if (slot != FAILED_SLOT) queueDictionary(field, component, slot);
    }
  }

  void dictionaries(const Seed& seed) {
    auto bits = dictionaryBits(seed);
    for (size_t i = 0; i < bits.size(); ++i) {
      if (bits[i] == DICTIONARY_READY || !seed.dictionary.test(i)) continue;
      if (auto field = fieldSegment(seed, i)) dictionary(*field, bits[i]);
    }
  }

  static void publishStream(CachedTermInfo& term, size_t segment,
                            CachedTermInfo::SegmentFacts& facts, uint8_t product) {
    facts.bound |= product;
    if (!(facts.bound & TERM_DOCS)) return;
    term.postingsStates[segment] = &facts.facts.state;
    if (!facts.facts.state.hasPositions || (facts.bound & TERM_POSITIONS)) {
      term.positionsStates[segment] = &facts.facts.state;
    }
  }

  template<bool Resident>
  size_t pin(const ReadRange& range, ReadView& view) {
    if constexpr (!Resident) return acquire(range, view);
    if (auto hit = pins.tryPin(range)) {
      view = *hit;
      return NO_SLOT;
    }
    return FAILED_SLOT;
  }

  template<uint8_t Product, bool Resident>
  bool stream(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts) {
    constexpr bool docs = Product == TERM_DOCS;
    auto part = docs ? facts.facts.docs : facts.facts.positions;
    if (part.bytes) {
      ReadView view;
      auto range = lookup.field.reader->core().part(part, docs ? PartKind::DOCS : PartKind::POSITIONS).whole();
      size_t slot = pin<Resident>(range, view);
      if (slot != NO_SLOT) {
        if constexpr (!Resident) {
          if (slot != FAILED_SLOT) queueStream(lookup, Product, slot);
        }
        return false;
      }
      if constexpr (docs) facts.facts.bindDocs(view);
      else facts.facts.bindPositions(view);
    }
    publishStream(*lookup.target->info, lookup.field.segment, facts, Product);
    return true;
  }

  template<bool Resident>
  bool pinNorm(const FieldSegment& field, uint8_t& ready, uint8_t component,
               field_parts::Slice part, PartKind kind) {
    if (!part.bytes) return true;
    ReadView view;
    size_t slot = pin<Resident>(field.reader->core().part(part, kind).whole(), view);
    if (slot == NO_SLOT) return true;
    if constexpr (!Resident) {
      if (slot != FAILED_SLOT) queueNorm(field, ready, component, slot);
    }
    return false;
  }

  template<bool Resident = false>
  bool norms(const FieldSegment& field, uint8_t& ready) {
    if (ready == NORMS_READY) return true;
    if (!field.info || field.info->type != FieldType::TEXT) {
      ready = NORMS_READY;
      return true;
    }
    auto maxDoc = field.reader->maxDoc();
    if (!(ready & NORMS_VALUES) &&
        pinNorm<Resident>(field, ready, NORMS_VALUES, field.info->normsValues(maxDoc), PartKind::NORMS)) {
      ready |= NORMS_VALUES;
    }
    if (!(ready & NORMS_BITMAP) &&
        (field.info->docsWithField == maxDoc ||
         pinNorm<Resident>(field, ready, NORMS_BITMAP, field.info->docsBitmap(), PartKind::DOCS_BITMAP))) {
      ready |= NORMS_BITMAP;
    }
    return ready == NORMS_READY;
  }

  template<bool Resident = false>
  bool norms(const Seed& seed) {
    auto bits = normBits(seed);
    for (size_t i = 0; i < bits.size(); ++i) {
      if (bits[i] == NORMS_READY || (!seed.norms.test(i)
          && (seed.guardedNorms.empty() || !seed.guardedNorms[i]))) continue;
      if (auto field = fieldSegment(seed, i)) {
        if (!norms<Resident>(*field, bits[i]) && Resident) return false;
      }
    }
    return true;
  }

  template<bool Resident = false>
  bool products(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts) {
    auto wanted = lookup.products;
    if constexpr (!Resident) {
      auto guarded = lookup.target->guarded;
      if (!guarded.empty()) wanted |= guarded[lookup.field.segment];
    }
    auto needed = wanted & ~facts.bound;
    if ((needed & TERM_DOCS) && !stream<TERM_DOCS, Resident>(lookup, facts) && Resident) return false;
    if ((needed & TERM_POSITIONS) && facts.facts.state.hasPositions
        && !stream<TERM_POSITIONS, Resident>(lookup, facts) && Resident) return false;
    // Term scoring uses the bitmap only to look up stored norm values.
    // Field-only length requests also need presence for fields without norms.
    if ((wanted & FIELD_NORMS) && lookup.field.info && lookup.field.info->norms()) {
      return norms<Resident>(lookup.field, normBits(*lookup.field.seed)[lookup.field.segment]);
    }
    return true;
  }

  std::optional<FieldSegment> fieldSegment(const Seed& seed, size_t segment) {
    const DecodedFieldRecord* info = nullptr;
    try {
      info = seed.field->segInfos.at(segment);
    } catch (...) {
      fail(std::current_exception(), FailureOrigin::CATALOG);
      return std::nullopt;
    }
    return FieldSegment{&seed, segment, info, info ? &seed.cache->reader.segments()[segment].postingsReader() : nullptr};
  }

  bool needsLookup(Lookup& lookup) {
    auto& facts = lookup.target->info->cold->segments[lookup.field.segment];
    if (facts.status != Status::UNRESOLVED) {
      if (facts.status == Status::FOUND && (lookup.products || !lookup.target->guarded.empty())) products(lookup, facts);
      return false;
    }
    auto* info = lookup.field.info;
    bool excluded = !QueryPruning::disableForTests && proof::recordExcludesTerm(info, lookup.target->key);
    if (!info || !info->terms() || (excluded && !QueryPruning::verifyTermAbsenceForTests)) {
      commit(lookup, Status::ABSENT);
      return false;
    }
    lookup.verifyAbsent = excluded;
    return true;
  }

  static void detach(TermsEnum::PostingsFacts& facts, ReadView block, TermFactsCache& owner) {
    auto& frontier = facts.state.termImpactFrontier;
    if (!frontier.len) return;
    constexpr uint32_t MAX_FRONTIER_BYTES = 2 + 256 * (1 + 5);
    size_t offset = (uintptr_t)frontier.ptr - (uintptr_t)block.data();
    if (frontier.len > MAX_FRONTIER_BYTES || offset > block.size() || frontier.len > block.size() - offset) {
      throw SegmentCorruptError("term impact frontier exceeds its block or format bound");
    }
    auto* copy = owner.allocRetained(frontier.len);
    std::memcpy(copy, frontier.ptr, frontier.len);
    frontier.ptr = copy;
  }

  void publishFound(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts,
                    ReadView block, bool transient) {
    if (transient) detach(facts.facts, block, *lookup.field.seed->cache);
    commit(lookup, Status::FOUND);
    if (lookup.products || !lookup.target->guarded.empty()) products(lookup, facts);
  }

  void decodeOne(TermsEnum& cursor, const Lookup& lookup, ReadView block, bool transient) {
    if (!cursor.seekInBlock(lookup.target->key)) {
      commit(lookup, Status::ABSENT);
      return;
    }
    if (lookup.verifyAbsent) throw std::logic_error("term found in segment proven to lack it");
    auto& facts = lookup.target->info->cold->segments[lookup.field.segment];
    cursor.postingsFacts(facts.facts);
    publishFound(lookup, facts, block, transient);
  }
};

class TermReadResolver::Driver {
  friend class Probe;
  Probe& probe;
  ReadScope& scope;
  Checkpoint checkpoint;
  bool speculative;
  std::exception_ptr requiredError;
  RequestMemTracker* tracker;
  std::optional<RequestMemResource> resource;
  std::optional<Misses> misses;
  std::span<const Seed> seeds;
  bool unconditionalPending = true;

  struct Guard {
    struct Binding {
      const StreamUse& use;
      Seed* seed;
      Target* target;
    };

    const ReadConsumer& consumer;
    std::pmr::vector<Binding> products;
    std::pmr::vector<uint8_t> waiting; // One unsettled verdict per included segment.
    bool needsConstruction = false; // A live verdict consulted facts outside the projection.

    Guard(const ReadConsumer& consumer, std::pmr::memory_resource* memory)
        : consumer(consumer), products(memory), waiting(consumer.planning.topReader.segments().size(), 1, memory) {}
  };
  std::span<Guard> guards;

  std::pmr::memory_resource* memory() {
    if (!tracker) return std::pmr::get_default_resource();
    if (!resource) resource.emplace(*tracker, "term reads", "term reads");
    return &*resource;
  }

  Misses& schedule() {
    if (!misses) misses.emplace(memory());
    return *misses;
  }

  void requireSuccess(std::exception_ptr error) {
    if (!speculative && !requiredError) requiredError = std::move(error);
  }

  void fail(std::exception_ptr error, FailureOrigin origin = FailureOrigin::PROBE) {
    checkFailure(error, origin);
    requireSuccess(std::move(error));
  }

  size_t pendingSlot(const ReadRange& range) {
    auto key = Wave::key(range);
    if (auto failed = misses->failed.find(key); failed != misses->failed.end()) {
      requireSuccess(failed->second);
      return FAILED_SLOT;
    }
    auto& slots = misses->pending().slots;
    auto match = slots.find(key);
    return match != slots.end() ? match->second : NO_SLOT;
  }

  void reject(const ReadRange& range, std::exception_ptr error) {
    checkFailure(error, FailureOrigin::PROBE);
    schedule().failed.try_emplace(Wave::key(range), error);
    requireSuccess(std::move(error));
  }

  static void install(const Install& product, ReadView view) {
    if (product.dictionary) {
      Probe::dictionaryBits(*product.field.seed)[product.field.segment] |= product.product;
      return;
    }
    if (!product.target) {
      Probe::normBits(*product.field.seed)[product.field.segment] |= product.product;
      return;
    }
    auto& term = *product.target->info;
    size_t segment = product.field.segment;
    auto& facts = term.cold->segments[segment];
    if (product.product == TERM_DOCS) facts.facts.bindDocs(view);
    else facts.facts.bindPositions(view);
    Probe::publishStream(term, segment, facts, product.product);
  }

  void collect(Targets& targets, const FieldSegment& field) {
    for (const auto& term : field.seed->terms) {
      size_t i = field.segment;
      uint8_t products = (term.demand.docs.test(i) ? TERM_DOCS : 0)
          | (term.demand.positions.test(i) ? TERM_POSITIONS : 0)
          | (term.demand.norms.test(i) ? FIELD_NORMS : 0);
      Lookup lookup{field, &term, products};
      if (probe.needsLookup(lookup)) targets.add(lookup);
    }
  }

  void decodeGroup(TermsEnum& cursor, std::span<const Lookup> lookups, ReadView block, bool transient) {
    const TermsEnum::PostingsFacts* previous = nullptr;
    TermsEnum::EncodedImpactFrontier encoded = {};
    std::string_view last;
    cursor.probeSortedBlock(lookups.size(), [&](size_t i) { return lookups[i].target->key; },
        [&](size_t i, bool found) {
      const auto& lookup = lookups[i];
      if (!found) {
        Probe::commit(lookup, Status::ABSENT);
        return;
      }
      if (lookup.verifyAbsent) throw std::logic_error("term found in segment proven to lack it");
      auto& facts = lookup.target->info->cold->segments[lookup.field.segment];
      if (i == 0 || last != lookup.target->key) {
        previous = nullptr;
        last = lookup.target->key;
        try {
          cursor.postingsFacts(facts.facts);
        } catch (const TermsEnum::InvalidPostingsExtent&) {
          fail(std::current_exception());
          return;
        }
        previous = &facts.facts;
        encoded = facts.facts.state.termImpactFrontier;
      } else {
        if (!previous) return;
        facts.facts = *previous;
        facts.facts.state.termImpactFrontier = encoded;
        facts.facts.state.docIS = InputStream();
        facts.facts.state.posIS = InputStream();
      }
      probe.publishFound(lookup, facts, block, transient);
    });
  }

  bool decode(TermsEnum& cursor, const TermsEnum::BlockPart& part, ReadView block, bool transient,
              std::span<const Lookup> lookups) {
    auto discard = scope_guard([&] { if (transient) cursor.discardBlock(); });
    bool decoded = false;
    try {
      cursor.bindBlock(part, block);
      decoded = true;
      if (lookups.size() == 1) probe.decodeOne(cursor, lookups.front(), block, transient);
      else decodeGroup(cursor, lookups, block, transient);
    } catch (...) {
      fail(std::current_exception());
    }
    return decoded;
  }

  Targets own(std::span<const Lookup> lookups) {
    Targets targets(memory());
    for (const auto& lookup : lookups) targets.add(lookup);
    return targets;
  }

  bool readBlock(TermsEnum& cursor, int32_t ordinal, const Navigation& navigation,
                 ReadView whole, std::span<const Lookup> group) {
    auto part = cursor.blockPart(ordinal);
    const auto& field = group.front().field;
    if (!whole.empty()) {
      auto base = field.info->terms()->dictionaryBlocks().location.offset();
      return decode(cursor, part, whole.subspan(part.slice.location.offset() - base, part.slice.bytes), true, group);
    }
    ReadView block;
    auto range = field.reader->core().part(part.slice, PartKind::TERM_BLOCKS).whole();
    size_t slot = probe.acquire(range, block, true);
    if (slot == NO_SLOT) return decode(cursor, part, block, false, group);
    if (slot != FAILED_SLOT) queueBlock(group, navigation, part, slot);
    return false;
  }

  void queueBlock(std::span<const Lookup> group, const Navigation& navigation,
                  const TermsEnum::BlockPart& part, size_t slot) {
    misses->pending().blocks.push_back({own(group), navigation, part, slot});
  }

  size_t route(std::span<const Lookup> all, const Navigation& navigation, ReadView whole = {}) {
    const auto& field = all.front().field;
    TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
    cursor.bindRouting(navigation[0], navigation[1]);
    auto ordinal = cursor.routeBlock(all.front().target->key);
    size_t decoded = 0;
    while (!all.empty()) {
      size_t count = 1;
      int32_t nextOrdinal = ordinal;
      while (count < all.size()) {
        nextOrdinal = cursor.routeBlock(all[count].target->key);
        if (nextOrdinal != ordinal) break;
        ++count;
      }
      try {
        decoded += readBlock(cursor, ordinal, navigation, whole, all.first(count));
      } catch (const SegmentCorruptError&) {
        fail(std::current_exception());
      }
      all = all.subspan(count);
      ordinal = nextOrdinal;
    }
    return decoded;
  }

  void open(std::span<const Lookup> lookups) {
    if (lookups.empty()) return;
    const auto& field = lookups.front().field;
    skipCount(SkipStats::termDictionarySeeks);
    auto parts = Probe::routingParts(field);
    Navigation navigation;
    auto pin = probe.tryRouting(field, parts, navigation);
    if (pin == RoutingPin::HIT) route(lookups, navigation);
    else if (pin == RoutingPin::MISS) openMissing(lookups, parts);
  }

  void openMissing(std::span<const Lookup> lookups, const RoutingParts& parts) {
    const auto& field = lookups.front().field;
    auto& core = field.reader->core();
    std::array<Ticket, 2> routing;
    bool missing = false;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (!parts[i].slice.bytes) continue;
      auto range = core.part(parts[i].slice, parts[i].kind).whole();
      auto& ticket = routing[i];
      ticket.slot = probe.acquire(range, ticket.view);
      missing |= ticket.slot < FAILED_SLOT;
    }
    if (!missing) {
      if (routing[0].slot == NO_SLOT && routing[1].slot == NO_SLOT) {
        route(lookups, {routing[0].view, routing[1].view});
      }
      return;
    }
    auto dictionary = field.info->terms()->dictionaryBlocks();
    size_t whole = NO_SLOT;
    auto exactOnly = field.seed->field->cold->exactBlockOnly;
    if (routing[0].slot != FAILED_SLOT && routing[1].slot != FAILED_SLOT
        && (exactOnly.empty() || !exactOnly[field.segment])
        && dictionary.bytes <= smallDictionaryBytes.load(std::memory_order_relaxed)) {
      auto range = core.part(dictionary, PartKind::TERM_BLOCKS).whole();
      if (!misses->failed.contains(Wave::key(range))) whole = misses->pending().ask(range, true);
    }
    misses->pending().routes.push_back({own(lookups), routing, parts, whole});
  }

  static void blockOnly(std::span<const Lookup> lookups) {
    for (const auto& lookup : lookups) {
      const auto& field = lookup.field;
      auto& bits = field.seed->field->cold->exactBlockOnly;
      if (bits.empty()) bits = field.seed->cache->pool.make_span_zeroed<uint8_t>(field.seed->cache->numSegments());
      bits[field.segment] = 1;
    }
  }

  void start() {
    for (const auto& seed : seeds) for (const auto& term : seed.terms) Probe::initTerm(seed, *term.info);
    // Aliased catalog records can serve more than one cache.
    std::pmr::vector<FieldSegment> dictionaries(memory());
    for (const auto& seed : seeds) {
      if (seed.terms.empty()) continue;
      for (size_t i = 0; i < seed.cache->numSegments(); ++i) {
        auto field = probe.fieldSegment(seed, i);
        if (!field) continue;
        if (!field->info || !field->info->terms()) {
          Targets empty(memory());
          collect(empty, *field);
        } else {
          dictionaries.push_back(*field);
        }
      }
    }
    auto key = [](const FieldSegment& field) { return std::pair{field.info, field.reader}; };
    std::ranges::sort(dictionaries, [](const FieldSegment& a, const FieldSegment& b) {
      if (a.info != b.info) return std::less<const DecodedFieldRecord*>()(a.info, b.info);
      return std::less<PostingsReader*>()(a.reader, b.reader);
    });
    for (size_t i = 0; i < dictionaries.size();) {
      size_t end = i + 1;
      Targets targets(memory());
      collect(targets, dictionaries[i]);
      while (end < dictionaries.size() && key(dictionaries[i]) == key(dictionaries[end])) {
        collect(targets, dictionaries[end++]);
      }
      if (end > i + 1) std::ranges::sort(targets.values(), {}, [](const Lookup& lookup) { return lookup.target->key; });
      open(targets.values());
      i = end;
    }
  }

  void unconditionalNorms() {
    if (!unconditionalPending) return;
    if (misses && (!misses->pending().routes.empty() || !misses->pending().blocks.empty())) return;
    unconditionalPending = false;
    for (const auto& seed : seeds) {
      if (!seed.norms.none() || !seed.guardedNorms.empty()) probe.norms(seed);
    }
  }

  void releaseProducts() {
    if (guards.empty()) return;
    bool privateEvidence = false;
    auto evidence = [&](const Query::PlanningContext& planning, size_t ord, std::string_view field,
                           std::string_view term) {
      using Evidence = QueryPruning::TermEvidence;
      if (!planning.sharedTermFacts || !*planning.sharedTermFacts) {
        privateEvidence = true;
        return Evidence::PENDING;
      }
      auto* facts = (**planning.sharedTermFacts).exactFacts(ord, field, term);
      if (!facts) return Evidence::POSSIBLE;
      if (facts->status == Status::ABSENT) return Evidence::ABSENT;
      return facts->status == Status::UNRESOLVED ? Evidence::PENDING : Evidence::POSSIBLE;
    };
    for (auto& guard : guards) {
      auto& consumer = guard.consumer;
      auto& mask = consumer.membership.mask;
      if (mask.proofFinal()) continue;
      for (size_t i = 0; i < guard.waiting.size(); ++i) {
        if (!guard.waiting[i]) continue;
        privateEvidence = false;
        using Verdict = QueryPruning::Verdict;
        auto verdict = consumer.planning.pruning->refine(consumer.query, consumer.planning, mask, i, evidence, true);
        if (verdict == Verdict::PENDING) continue;
        guard.waiting[i] = 0;
        if (verdict == Verdict::EMPTY) continue;
        guard.needsConstruction |= privateEvidence;
        for (const auto& product : guard.products) {
          if (!product.use.membership->test(i)) continue;
          if (!product.target) {
            product.seed->guardedNorms[i] = 1;
            continue;
          }
          auto& target = *product.target;
          auto& bits = target.guarded[i];
          uint8_t wanted = product.use.wanted & ~TERM_STATS;
          if (!(wanted & ~bits)) continue;
          bits |= wanted;
          auto& facts = target.info->cold->segments[i];
          if (facts.status == Status::FOUND) {
            if (auto field = probe.fieldSegment(*product.seed, i)) probe.products({*field, &target, 0}, facts);
          }
        }
      }
      if (!guard.needsConstruction && std::ranges::none_of(guard.waiting, [](uint8_t pending) { return pending; })) {
        mask.finishProof();
      }
    }
  }

  void certify() {
    for (const auto& seed : seeds) {
      auto& cache = *seed.cache;
      auto selected = [&](std::span<uint8_t> bits, uint8_t product) {
        return SegmentSet::select(TermFactsCache::RetainedWords{cache}, bits.size(),
                                  [&](size_t i) { return bits[i] & product; });
      };
      auto& fieldState = *seed.field->cold;
      if (!seed.guardedNorms.empty()) {
        cache.extendDemand(fieldState, FIELD_NORMS, selected(seed.guardedNorms, 1));
      }
      auto normBits = seed.field->cold->normsReady;
      auto hasNorms = [&](size_t i) { return !normBits.empty() && normBits[i] == NORMS_READY; };
      auto dictionaryBits = seed.field->cold->dictionaryReady;
      auto hasDictionary = [&](size_t i) { return !dictionaryBits.empty() && dictionaryBits[i] == DICTIONARY_READY; };
      if (seed.field->cold->requested && !seed.field->cold->requestedReady) {
        bool ready = true;
        for (size_t i = 0; i < seed.cache->numSegments() && ready; ++i) {
          ready = (!fieldState.requested->norms.test(i) || hasNorms(i))
              && (!fieldState.requested->dictionary.test(i) || hasDictionary(i));
        }
        seed.field->cold->requestedReady = ready;
      }
      for (const auto& term : seed.terms) {
        auto& cold = *term.info->cold;
        if (!term.guarded.empty()) {
          for (uint8_t product : {TERM_DOCS, TERM_POSITIONS, FIELD_NORMS}) {
            auto segments = selected(term.guarded, product);
            if (!segments.none()) cache.extendDemand(cold, product, segments);
          }
        }
        if (term.info->unresolved) continue;
        const auto& demand = *cold.requested;
        bool ready = true;
        for (size_t i = 0; i < cold.segments.size() && ready; ++i) {
          const auto& segment = cold.segments[i];
          if (segment.status != Status::FOUND) continue;
          ready = (!demand.docs.test(i) || (segment.bound & TERM_DOCS))
              && (!demand.positions.test(i) || !segment.facts.state.hasPositions || (segment.bound & TERM_POSITIONS))
              && (!demand.norms.test(i) || hasNorms(i) || !seed.field->segInfos.at(i)->norms());
        }
        cold.requestedReady = ready;
      }
    }
  }

  static std::pmr::vector<Recipient> recipients(const Wave& wave, std::pmr::memory_resource* memory) {
    std::pmr::vector<Recipient> result(memory);
    auto add = [&](const FieldSegment& field, const Target* target, size_t slot) {
      if (slot < FAILED_SLOT) result.push_back({slot, field.seed->cache, field.segment,
          field.seed->field->segInfos.name(), target ? &target->key : nullptr});
    };
    for (const auto& job : wave.routes) for (const auto& lookup : job.targets.values()) {
      for (const auto& part : job.routing) add(lookup.field, lookup.target, part.slot);
      add(lookup.field, lookup.target, job.whole);
    }
    for (const auto& job : wave.blocks) for (const auto& lookup : job.targets.values()) {
      add(lookup.field, lookup.target, job.slot);
    }
    for (const auto& job : wave.installs) add(job.field, job.target, job.slot);
    return result;
  }

  void retain(const Wave& wave, std::span<SlotResult> results) {
    // Empty views mark successful slots still awaiting a parent pin.
    for (const auto& job : wave.routes) {
      auto a = job.routing[0].slot;
      auto b = job.routing[1].slot;
      if (a >= FAILED_SLOT || b >= FAILED_SLOT || results[a].error || results[b].error
          || !results[a].view.empty() || !results[b].view.empty()) continue;
      const auto& field = job.targets.values().front().field;
      Navigation views;
      try {
        if (!field.reader->core().tryAdjacentSlices(probe.readPins(), job.parts, views)) {
          throw std::logic_error("settled adjacent term routing is not resident");
        }
        results[a].view = views[0];
        results[b].view = views[1];
      } catch (const ResourceExhaustedError& error) {
        if (error.code != "request_pin_limit_exceeded") {
          auto failure = std::current_exception();
          checkFailure(failure, FailureOrigin::PROBE);
          results[a].error = results[b].error = failure;
        }
        // Individual retention can still preserve a half below the request pin ceiling.
      } catch (...) {
        auto failure = std::current_exception();
        checkFailure(failure, FailureOrigin::PROBE);
        results[a].error = results[b].error = failure;
      }
    }
    for (size_t i = 0; i < results.size(); ++i) {
      auto& result = results[i];
      if (wave.frontier[i].transient || result.error || !result.view.empty()) continue;
      try {
        auto view = probe.readPins().tryPin(wave.frontier[i].range);
        if (!view) throw std::logic_error("settled exact read is not resident");
        result.view = *view;
      } catch (...) {
        auto failure = std::current_exception();
        checkFailure(failure, FailureOrigin::PROBE);
        result.error = failure;
      }
    }
  }

  size_t settle(Wave& wave, std::span<const SlotResult> results) {
    size_t decoded = 0;
    for (auto& job : wave.installs) {
      const auto& result = results[job.slot];
      if (result.error) requireSuccess(result.error);
      else install(job, result.view);
    }
    for (auto& job : wave.routes) {
      Navigation navigation;
      bool failed = false;
      bool wholeFailed = job.whole != NO_SLOT && results[job.whole].error;
      if (wholeFailed) blockOnly(job.targets.values());
      for (size_t i = 0; i < job.routing.size(); ++i) {
        auto& part = job.routing[i];
        if (part.slot < FAILED_SLOT) {
          const auto& result = results[part.slot];
          if (result.error) {
            requireSuccess(result.error);
            part.slot = FAILED_SLOT;
          } else {
            part.view = result.view;
          }
        }
        navigation[i] = part.view;
        failed |= part.slot == FAILED_SLOT;
      }
      if (failed) continue;
      if (wholeFailed) {
        if (!speculative) misses->retry.push_back(std::move(job));
        continue;
      }
      decoded += route(job.targets.values(), navigation, job.whole == NO_SLOT ? ReadView() : results[job.whole].view);
    }
    for (size_t i = 0; i < wave.blocks.size();) {
      const auto& field = wave.blocks[i].targets.values().front().field;
      TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
      auto& navigation = wave.blocks[i].navigation;
      cursor.bindRouting(navigation[0], navigation[1]);
      do {
        auto& job = wave.blocks[i++];
        const auto& result = results[job.slot];
        if (result.error) requireSuccess(result.error);
        else decoded += decode(cursor, job.part, result.view, true, job.targets.values());
      } while (i < wave.blocks.size() && wave.blocks[i].targets.values().front().field.info == field.info);
    }
    return decoded;
  }

  void runWave(Wave& wave) {
    checkpoint();
    skipCount(SkipStats::termReadRounds);
    ReadRound round(scope);
    auto* allocator = memory();
    std::pmr::vector<size_t> registrations(wave.frontier.size(), NO_SLOT, allocator);
    std::pmr::vector<SlotResult> results(wave.frontier.size(), allocator);
    bool mixed = false;
    size_t registered = 0;
    for (size_t i = 0; i < wave.frontier.size(); ++i) {
      auto& entry = wave.frontier[i];
      mixed |= entry.transient;
      try {
        registrations[i] = round.require(entry.range);
        ++registered;
      } catch (...) {
        results[i].error = std::current_exception();
      }
    }
    if (registered) checkpoint();
    auto submitAndSettle = [&] {
      if (registered) {
        round.submit();
        round.wait();
        checkpoint();
        if (!mixed) round.adopt();
        for (size_t i = 0; i < registrations.size(); ++i) {
          size_t slot = registrations[i];
          if (slot == NO_SLOT) continue;
          if (!round.ok(slot)) results[i].error = round.error(slot);
          else if (!mixed || wave.frontier[i].transient) results[i].view = round.view(slot);
        }
      }
      for (const auto& result : results) {
        if (result.error) checkFailure(result.error, FailureOrigin::SLOT);
      }
      if (registered && mixed) retain(wave, results);
      for (size_t i = 0; i < results.size(); ++i) {
        if (results[i].error) misses->failed.try_emplace(Wave::key(wave.frontier[i].range), results[i].error);
      }
      return settle(wave, results);
    };
    if (auto* observer = waveObserver) {
      auto owners = recipients(wave, allocator);
      (*observer)({WaveEvent::Phase::SEALED, wave.frontier, owners, {}, registered, 0});
      auto decoded = submitAndSettle();
      (*observer)({WaveEvent::Phase::SETTLED, wave.frontier, owners, results, registered, decoded});
    } else {
      submitAndSettle();
    }
  }

public:
  Driver(Probe& probe, ReadScope& scope, Checkpoint checkpoint, RequestMemTracker* tracker, bool speculative)
      : probe(probe), scope(scope), checkpoint(checkpoint), speculative(speculative), tracker(tracker) {}

  void drive(std::span<const Seed> input, const TermReadBatch::Demand* initiating) {
    seeds = input;
    start();
    releaseProducts();
    // Term demands already join start() with their unioned masks. Field-only
    // norms normally wait for routing, so queue the blocking subset now.
    Seed initialNorms = {};
    if (initiating && !initiating->term && (initiating->products & FIELD_NORMS)) {
      initialNorms = {&initiating->cache, &initiating->field, {}, initiating->segments};
      probe.norms(initialNorms);
    }
    // Dictionaries join the first wave, with the routing data of exact terms.
    Seed initialDictionaries = {};
    if (initiating && !initiating->term && (initiating->products & TERM_DICTIONARY)) {
      initialDictionaries = {&initiating->cache, &initiating->field, {}, SegmentSet::empty(), {}, initiating->segments};
      probe.dictionaries(initialDictionaries);
    }
    for (const auto& seed : seeds) {
      if (!seed.dictionary.none()) probe.dictionaries(seed);
    }
    unconditionalNorms();
    finish();
    certify();
  }

  BindResult finish(const TermReadBatch* batch = nullptr) {
    if (misses && !misses->pending().frontier.empty() && !requiredError && batch && batch->onMiss) {
      return BindResult::NeedsBatch;
    }
    while (misses && !misses->pending().frontier.empty()) {
      auto& wave = misses->pending();
      misses->next ^= 1;
      runWave(wave);
      wave.clear();
      if (requiredError) break;
      for (auto& job : misses->retry) route(job.targets.values(), {job.routing[0].view, job.routing[1].view});
      misses->retry.clear();
      if (speculative) {
        releaseProducts();
        unconditionalNorms();
      }
    }
    if (requiredError) std::rethrow_exception(requiredError);
    return BindResult::Done;
  }

  void declared(std::span<TermFactsCache* const> caches, const TermReadBatch::Demand* initiating,
                const ReadDeclarer* projection) {
    std::pmr::unordered_set<CachedFieldInfo*> guardedFields(memory());
    std::pmr::unordered_set<CachedTermInfo*> guardedTerms(memory());
    if (projection) {
      for (const auto& [key, consumer] : projection->guardedReads()) {
        for (const auto& product : consumer.products) {
          guardedFields.insert(product.field);
          if (product.term) guardedTerms.insert(product.term);
        }
      }
    }
    std::pmr::vector<std::pmr::vector<Target>> targets(memory());
    std::pmr::vector<Seed> input(memory());
    for (auto* cache : caches) {
      for (auto& [key, field] : cache->fieldInfoMap) {
        auto* state = field.cold;
        if (!state || (field.termInfos.empty() && (!state->requested || state->requestedReady)
                       && !guardedFields.contains(&field))) continue;
        try {
          if (field.unresolved()) cache->resolveField(field, key);
        } catch (...) {
          fail(std::current_exception(), FailureOrigin::CATALOG);
          continue;
        }
        if (!field.staged()) continue;
        auto& group = targets.emplace_back();
        for (auto& [term, info] : field.termInfos) {
          if (info.cold && info.cold->requested && (!info.cold->requestedReady || guardedTerms.contains(&info))) {
            group.push_back({term, &info, *info.cold->requested});
          }
        }
        bool pending = state->requested && !state->requestedReady;
        auto norms = pending ? state->requested->norms : SegmentSet::empty();
        auto dictionary = pending && !disableDictionariesForTests ? state->requested->dictionary : SegmentSet::empty();
        if (group.empty() && norms.none() && dictionary.none() && !guardedFields.contains(&field)) continue;
        std::ranges::sort(group, {}, &Target::key);
        input.push_back({cache, &field, group, norms, {}, dictionary});
      }
    }
    std::pmr::vector<Guard> activeGuards(memory());
    if (!guardedFields.empty()) {
      struct Binding {
        Seed* seed;
        Target* target;
      };
      std::pmr::unordered_map<const void*, Binding> bindings(memory());
      std::pmr::vector<std::pmr::vector<uint8_t>> masks(memory());
      for (auto& seed : input) {
        if (!guardedFields.contains(seed.field)) continue;
        bindings.try_emplace(seed.field, &seed, nullptr);
      }
      for (auto& seed : input) {
        for (auto& target : seed.terms) {
          if (guardedTerms.contains(target.info)) bindings.try_emplace(target.info, &seed, &target);
        }
      }
      for (const auto& [key, consumer] : projection->guardedReads()) {
        auto& guard = activeGuards.emplace_back(consumer, memory());
        for (const auto& product : consumer.products) {
          const void* owner = product.term ? (const void*)product.term : (const void*)product.field;
          auto entry = bindings.find(owner);
          if (entry == bindings.end()) continue; // Direct parts, or unusable catalog.
          auto [seed, target] = entry->second;
          auto& bits = target ? target->guarded : seed->guardedNorms;
          if (bits.empty()) bits = masks.emplace_back(seed->cache->numSegments(), 0);
          guard.products.push_back({product, seed, target});
        }
      }
      guards = activeGuards;
      if (!input.empty()) drive(input, initiating);
    } else if (!input.empty()) {
      drive(input, initiating);
    }
  }
};

// Reserve stack space without clearing it on a resident lookup.
class TermReadResolver::Probe::DriverSlot {
  alignas(Driver) std::byte storage[sizeof(Driver)];
  Driver* value = nullptr;
public:
  DriverSlot() = default;
  DriverSlot(const DriverSlot&) = delete;
  DriverSlot& operator=(const DriverSlot&) = delete;
  ~DriverSlot() { if (value) std::destroy_at(value); }

  void emplace(Probe& probe, ReadScope& scope, Checkpoint checkpoint, RequestMemTracker* tracker, bool speculative) {
    assert(!value);
    value = new (storage) Driver(probe, scope, checkpoint, tracker, speculative);
  }
  explicit operator bool() const { return value != nullptr; }
  Driver* operator->() const { return value; }
  Driver& operator*() const { return *value; }
};

[[gnu::cold]] TermReadResolver::Driver& TermReadResolver::Probe::missDriver() {
  if (!driver) {
    assert(cache);
    driver.emplace(*this, scope, cache->checkpoint, cache->memoryTracker, false);
  }
  return *driver;
}

[[gnu::cold]] void TermReadResolver::Probe::fail(std::exception_ptr error, FailureOrigin origin) {
  missDriver().fail(std::move(error), origin);
}

// A nonempty hit supplies the view. A miss supplies its pending slot.
size_t TermReadResolver::Probe::acquire(const ReadRange& range, ReadView& view, bool transient) {
  if (driver && driver->misses) {
    size_t slot = driver->pendingSlot(range);
    if (slot != NO_SLOT) return slot;
  }
  try {
    if (auto hit = pins.tryPin(range)) {
      view = *hit;
      return NO_SLOT;
    }
  } catch (...) {
    missDriver().reject(range, std::current_exception());
    return FAILED_SLOT;
  }
  return missDriver().schedule().pending().ask(range, transient);
}

void TermReadResolver::Probe::queueStream(const Lookup& lookup, uint8_t product, size_t slot) {
  driver->misses->pending().installs.push_back({lookup.field, lookup.target, product, slot});
}

void TermReadResolver::Probe::queueDictionary(const FieldSegment& field, uint8_t component, size_t slot) {
  auto& wave = driver->misses->pending();
  wave.frontier[slot].transient = false;
  wave.installs.push_back({field, nullptr, component, slot, true});
}

void TermReadResolver::Probe::queueNorm(
    const FieldSegment& field, uint8_t& ready, uint8_t component, size_t slot) {
  auto& wave = driver->misses->pending();
  auto key = (uintptr_t)&ready * 2 + (component == NORMS_BITMAP);
  if (wave.normInstalls.insert(key).second) wave.installs.push_back({field, nullptr, component, slot});
}

RoutingPin TermReadResolver::Probe::tryRouting(
    const FieldSegment& field, const RoutingParts& parts, Navigation& views) {
  try {
    return field.reader->core().tryAdjacentSlices(pins, parts, views) ? RoutingPin::HIT : RoutingPin::MISS;
  } catch (const ResourceExhaustedError& error) {
    // A covering pin can fail when one of its halves still fits.
    if (error.code == "request_pin_limit_exceeded") return RoutingPin::MISS;
    fail(std::current_exception());
  } catch (...) {
    fail(std::current_exception());
  }
  return RoutingPin::FAILED;
}

void TermReadResolver::Probe::exact(const Lookup& lookup) {
  const auto& field = lookup.field;
  skipCount(SkipStats::termDictionarySeeks);
  auto parts = routingParts(field);
  Navigation navigation;
  auto pin = tryRouting(field, parts, navigation);
  if (pin == RoutingPin::FAILED) return;
  if (pin == RoutingPin::MISS) {
    missDriver().openMissing(std::span(&lookup, 1), parts);
    return;
  }
  TermsEnum cursor(termBuffer(), *field.reader, *field.info);
  cursor.bindRouting(navigation[0], navigation[1]);
  auto ordinal = cursor.routeBlock(lookup.target->key);
  try {
    auto part = cursor.blockPart(ordinal);
    auto range = field.reader->core().part(part.slice, PartKind::TERM_BLOCKS).whole();
    ReadView block;
    size_t slot = acquire(range, block, true);
    if (slot == NO_SLOT) {
      cursor.bindBlock(part, block);
      decodeOne(cursor, lookup, block, false);
    } else if (slot != FAILED_SLOT) {
      driver->queueBlock(std::span(&lookup, 1), navigation, part, slot);
    }
  } catch (const SegmentCorruptError&) {
    fail(std::current_exception());
  }
}

void TermReadResolver::resolveDeclared(ReadScope& scope, std::span<TermFactsCache* const> caches, Checkpoint checkpoint,
                                      const TermReadBatch::Demand* initiating, const ReadDeclarer* projection) {
  skipCount(SkipStats::termReadBatches);
#ifndef NDEBUG
  for (size_t i = 0; i < caches.size(); ++i) {
    assert(std::ranges::find(caches.first(i), caches[i]) == caches.first(i).end());
  }
#endif
  if (!checkpoint.check && !caches.empty()) checkpoint = caches.front()->checkpoint;
  checkpoint();
  Probe::DriverSlot driver;
  Probe probe(scope, driver);
  driver.emplace(probe, scope, checkpoint, caches.empty() ? nullptr : caches.front()->memoryTracker, true);
  driver->declared(caches, initiating, projection);
}

TermReadResolver::BindResult TermReadResolver::bindTerm(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field,
                               std::string_view term, CachedTermInfo& info, uint8_t products, SegmentSet segments) {
  Target target{term, &info, {}};
  Seed seed{&cache, &field, {}, SegmentSet::empty()};
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  Probe::initTerm(seed, info);
  products &= ~TERM_STATS;
  for (size_t i = 0; i < info.cold->segments.size(); ++i) {
    if (info.cold->segments[i].status == Status::ABSENT) continue;
    if (auto segment = probe.fieldSegment(seed, i)) {
      Lookup lookup{*segment, &target, (uint8_t)(segments.test(i) ? products : 0)};
      if (probe.needsLookup(lookup)) probe.exact(lookup);
    }
  }
  return driver ? driver->finish(cache.batch) : BindResult::Done;
}

TermReadResolver::BindResult TermReadResolver::bindDictionaries(ReadScope& scope, TermFactsCache& cache,
                                                              CachedFieldInfo& field, SegmentSet segments) {
  Seed seed{&cache, &field, {}, SegmentSet::empty(), {}, segments};
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  probe.dictionaries(seed);
  return driver ? driver->finish(cache.batch) : BindResult::Done;
}

TermReadResolver::BindResult TermReadResolver::bindNorms(ReadScope& scope, TermFactsCache& cache,
                                                       CachedFieldInfo& field, SegmentSet segments) {
  Seed seed{&cache, &field, {}, segments};
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  probe.norms(seed);
  return driver ? driver->finish(cache.batch) : BindResult::Done;
}

size_t TermReadResolver::tryProducts(ReadScope& scope, TermFactsCache& cache, RootTermReads& root) {
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  auto readers = cache.reader.segments();
  size_t index = 0;
  try {
    for (const auto& product : root.products) {
      if (product.wanted) {
        auto segments = product.membership->consumers();
        Seed seed{&cache, product.field, {}, segments};
        if (!product.term) {
          if (!probe.norms<true>(seed) || driver) return index;
        } else {
          Target target{product.key, product.term, {}};
          auto facts = product.term->cold->segments;
          auto normBits = product.field->cold->normsReady;
          for (size_t i = 0; i < facts.size(); ++i) {
            if (facts[i].status != Status::FOUND || !segments.test(i)) continue;
            uint8_t wanted = product.wanted;
            if (!normBits.empty() && normBits[i] == NORMS_READY) wanted &= ~FIELD_NORMS;
            auto* field = wanted & FIELD_NORMS ? product.field->segInfos.at(i) : nullptr;
            if (!probe.products<true>({{&seed, i, field, &readers[i].postingsReader()}, &target, wanted},
                                      facts[i])) return index;
          }
        }
      }
      ++index;
    }
  } catch (...) {
    checkFailure(std::current_exception(), FailureOrigin::PROBE);
  }
  return index;
}

uint64_t TermReadResolver::setSmallDictionaryBytesForTests(uint64_t bytes) {
  return smallDictionaryBytes.exchange(bytes, std::memory_order_relaxed);
}

const TermReadResolver::Observer* TermReadResolver::setObserverForTests(const Observer* observer) {
  return std::exchange(waveObserver, observer);
}

} // namespace luxir
