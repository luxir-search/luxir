// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermReadResolver.h"
#include "luxir/store/RequestControl.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <memory>
#include <list>
#include <memory_resource>
#include <new>
#include <optional>
#include <unordered_map>
#include <map>
#include <unordered_set>
#include <vector>

#include "TermFactsCache.h"
#include "BooleanQuery.h"
#include "TermQuery.h"
#include "CatalogPredicates.h"
#include "QueryPruning.h"
#include "ReadDeclarer.h"
#include "luxir/reader/DocsGroupEntries.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {
namespace {

std::atomic<uint64_t> smallDictionaryBytes = TermReadResolver::SMALL_DICTIONARY_BYTES;
std::atomic<uint64_t> smallRoutingBytes = TermReadResolver::SMALL_ROUTING_BYTES;
thread_local const TermReadResolver::Observer* waveObserver = nullptr;

constexpr size_t NO_SLOT = SIZE_MAX;
constexpr size_t FAILED_SLOT = NO_SLOT - 1;
constexpr uint8_t NORMS_VALUES = 1, NORMS_BITMAP = 2, NORMS_READY = NORMS_VALUES | NORMS_BITMAP;
constexpr uint8_t DICTIONARY_OFFSETS = 1, DICTIONARY_TRIE = 2, DICTIONARY_BLOCKS = 4,
    DICTIONARY_READY = DICTIONARY_OFFSETS | DICTIONARY_TRIE | DICTIONARY_BLOCKS;
// Components of the FIELD_PARTS products, held per segment.
constexpr uint8_t PART_BITMAP = 1, PART_BLOCKS = 2, PART_INDEX = 4, PART_RANKS = 8, PART_LEAVES = 16,
    PART_POINTS_INDEX = 32;

constexpr uint8_t partComponents(uint8_t products) {
  return ((products & (FIELD_PRESENCE | FIELD_COLUMN)) ? PART_BITMAP : 0)
      | ((products & FIELD_COLUMN) ? PART_BLOCKS | PART_INDEX | PART_RANKS : 0)
      | ((products & FIELD_POINTS) ? PART_LEAVES | PART_POINTS_INDEX : 0);
}

using Status = CachedTermInfo::SegmentStatus::Status;
using SegmentStatus = CachedTermInfo::SegmentStatus;
using Navigation = std::array<ReadView, 2>;
using RoutingParts = std::array<SegmentCore::TypedSlice, 2>;

enum class RoutingPin { HIT, MISS, FAILED };

struct ReadMaskMemory {
  std::pmr::memory_resource& resource;
  template<class T> std::span<T> make_span(size_t n) const {
    return {(T*)resource.allocate(n * sizeof(T), alignof(T)), n};
  }
};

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
  const ReadDemand* parts = nullptr; // Unconditional field parts.
  std::span<uint8_t> guardedParts = {}; // Released field parts per segment.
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

struct RouteJob {
  Targets targets;
  std::array<size_t, 2> slots = {NO_SLOT, NO_SLOT};
  size_t whole = NO_SLOT;
  bool done = false;
  bool guide = false;
  std::pmr::vector<int32_t> ordinals; // Only materialized when the trie and offsets settle separately.

  RouteJob(Targets targets, std::pmr::memory_resource* memory)
      : targets(std::move(targets)), ordinals(memory) {}
};

struct RoutedBlock {
  TermsEnum::BlockPart part;
  std::span<const Lookup> lookups;
};

struct GuideSpan {
  int32_t blocks;
  std::pmr::string lower, upper;
};

struct BlockJob {
  Targets targets;
  TermsEnum::BlockPart part;
  size_t slot;
  std::optional<GuideSpan> guide = {};
};

struct Install {
  FieldSegment field;
  const Target* target; // Null for norms, dictionaries and field parts.
  uint8_t product; // A stream product, or a norms, dictionary or field part component.
  size_t slot;
  bool dictionary = false;
  bool parts = false;
};

// An unscored conjunction of exact terms in one segment whose whole docs do
// not fit what is left of the pin ceiling. The lead's docs and each
// follower's group entries are read first, then only the follower groups the
// lead's docs land in. Every read is transient; the matches are published.
struct Window {
  struct Term {
    FieldSegment field;
    const Target* target;
    std::optional<DocsGroupEntries> entries = {}; // Followers only.
  };
  struct Landing {
    size_t term;
    DocsGroupEntries::Landing landing;
  };
  const Query* owner;
  std::pmr::vector<Term> terms; // The lead first.
  std::pmr::vector<int32_t> lead; // The lead's raw doc ids.
  std::pmr::vector<uint8_t> hits; // Followers holding each lead doc.
  std::pmr::vector<Landing> landings;
  std::pmr::vector<int32_t> scratch;
  size_t pending = 0; // Reads asked and not yet settled.
  bool planned = false;
  bool done = false;

  Window(const Query* owner, std::pmr::memory_resource* memory)
      : owner(owner), terms(memory), lead(memory), hits(memory), landings(memory), scratch(memory) {}

  size_t segment() const { return terms.front().field.segment; }
  TermsEnum::PostingsFacts& facts(size_t term) const { return terms[term].target->info->foundFacts(segment()); }
};

struct WindowTerm {
  const Seed* seed;
  const Target* target;
};

struct WindowRead {
  Window* window;
  size_t term;
  size_t landing; // NO_SLOT for the lead's docs or a follower's entries.
  size_t slot;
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
  std::pmr::vector<WindowRead> windows;
  std::pmr::unordered_set<uintptr_t> normInstalls; // Readiness address and component, only for missed norms.

  explicit Wave(std::pmr::memory_resource* memory)
      : frontier(memory), slots(memory), routes(memory), blocks(memory), installs(memory), windows(memory),
        normInstalls(memory) {}

  static RangeKey key(ReadRange range) {
    return {&range.file(), range.extent().offset(), range.extent().length(), range.kind()};
  }

  size_t ask(ReadRange range, bool transient) {
    auto [it, fresh] = slots.try_emplace(key(range), frontier.size());
    if (fresh) frontier.push_back({range, transient});
    else if (!transient) frontier[it->second].transient = false; // A window's read of a range a product keeps.
    return it->second;
  }

  void clear() {
    frontier.clear();
    slots.clear();
    routes.clear();
    blocks.clear();
    installs.clear();
    windows.clear();
    normInstalls.clear();
  }
};

bool pinRefused(const std::exception_ptr& error) {
  if (!error) return false;
  try {
    std::rethrow_exception(error);
  } catch (const ResourceExhaustedError& exhaustion) {
    return exhaustion.code == "request_pin_limit_exceeded";
  } catch (...) {
    return false;
  }
}

enum class FailureOrigin { SLOT, PROBE, CATALOG };

void checkFailure(std::exception_ptr error, FailureOrigin origin) {
  try {
    std::rethrow_exception(error);
  } catch (const RequestInterrupted&) {
    throw;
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
  std::pmr::unordered_map<RangeKey, std::exception_ptr, RangeHash> failed;

  explicit Misses(std::pmr::memory_resource* memory)
      : waves{Wave(memory), Wave(memory)}, failed(memory) {}

  Wave& pending() { return waves[next]; }
};

} // namespace

class TermReadResolver::Probe {
  friend class Driver;
public:
  class DriverSlot;

private:
  ReadScope& scope;
  ReadScopeAccess pins;
  ReadScopeAccess::ScopedPin dictionaryPin;
  DriverSlot& driver;
  TermFactsCache* cache; // Supplies the demand driver only when a probe needs it.
  uint64_t ceiling;
  char scratch[TermsEnum::TERM_BUFFER_BYTES]; // Reused by every exact cursor.

  Driver& missDriver();
  void fail(std::exception_ptr error, FailureOrigin origin = FailureOrigin::PROBE);
  void queueStream(const Lookup& lookup, uint8_t product, size_t slot);
  void queueNorm(const FieldSegment& field, uint8_t& ready, uint8_t component, size_t slot);
  void queueDictionary(const FieldSegment& field, uint8_t component, size_t slot);
  void queuePart(const FieldSegment& field, uint8_t component, size_t slot);

public:
  Probe(ReadScope& scope, DriverSlot& driver, TermFactsCache* cache = nullptr)
      : scope(scope), pins(scope), driver(driver), cache(cache), ceiling(pins.pinCeiling()) {}

  bool recordingDictionary() const { return dictionaryPin.recorded(); }
  void releaseDictionary() { dictionaryPin.reset(); }
  uint64_t pinCeiling() const { return ceiling; }
  bool bounded(const ReadRange& range) { return pinCeiling() != UINT64_MAX && !pins.borrowsUnrecorded(range.file()); }
  char* termBuffer() { return scratch; }
  size_t acquire(const ReadRange& range, ReadView& view, bool transient = false);
  void exact(const Lookup& lookup);
  RoutingPin tryRouting(const FieldSegment& field, const RoutingParts& parts, Navigation& views);

  static RoutingParts routingParts(const FieldSegment& field) {
    auto offsets = field.info->termBlockOffsets();
    return {{{offsets, PartKind::TERM_OFFSETS},
             {field_parts::termTrie(offsets, field.info->terms()->trieBytes), PartKind::TERM_TRIE}}};
  }

  // Three state pointers and a status per segment. A segment's facts are
  // allocated only when the term is found there: a segment that lacks it,
  // proven by the catalog or by a block probe, takes no more.
  static void initTerm(const Seed& seed, CachedTermInfo& term) {
    auto& cache = *seed.cache;
    auto& cold = term.coldState(cache.pool);
    if (!cold.segments.empty()) return;
    auto size = cache.numSegments();
    using StatePtr = const TermsEnum::PostingsState*;
    static_assert(sizeof(SegmentStatus) == 2 && alignof(SegmentStatus) <= alignof(StatePtr));
    auto* storage = cache.allocRetained((3 * sizeof(StatePtr) + sizeof(SegmentStatus)) * size, alignof(StatePtr));
    auto* states = new (storage) StatePtr[3 * size]();
    auto* statuses = new (storage + 3 * sizeof(StatePtr) * size) SegmentStatus[size];
    cold.segments = {statuses, size};
    cold.remaining = size;
    term.postingsStates = states;
    term.positionsStates = states + size;
    term.metadataStates = states + 2 * size;
    term.unresolved = size != 0;
  }

  // Facts for a segment where the term was found, filled before commit publishes them.
  static TermsEnum::PostingsFacts& newFacts(const Lookup& lookup) {
    auto& cache = *lookup.field.seed->cache;
    using Facts = TermsEnum::PostingsFacts;
    return *new (cache.allocRetained(sizeof(Facts), alignof(Facts), "found term facts")) Facts();
  }

  static void commit(const Lookup& lookup, Status status, TermsEnum::PostingsFacts* facts = nullptr) {
    auto& term = *lookup.target->info;
    auto& cold = *term.cold;
    size_t segment = lookup.field.segment;
    cold.segments[segment].status = status;
    if (status == Status::FOUND) term.metadataStates[segment] = &facts->state;
    else cold.hasAbsence = true;
    if (--cold.remaining != 0) return;
    for (size_t i = 0; i < cold.segments.size(); ++i) {
      if (cold.segments[i].status != Status::FOUND) continue;
      const auto& state = *term.metadataStates[i];
      term.termStats.docFreq += state.docFreq;
      term.termStats.totalTermFreq += state.totalTermFreq;
      cold.hasNoPositions |= !state.hasPositions;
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

  static std::span<uint8_t> partBits(const Seed& seed) {
    auto& ready = seed.field->cold->partsReady;
    if (ready.empty()) ready = seed.cache->pool.make_span_zeroed<uint8_t>(seed.cache->numSegments());
    return ready;
  }

  static bool partsReady(std::span<const uint8_t> ready, size_t segment, uint8_t products) {
    auto wanted = partComponents(products);
    return !wanted || (!ready.empty() && (ready[segment] & wanted) == wanted);
  }

  // The parts a numeric range reads whole, retained in the scope like a
  // scanned dictionary, so its suppliers find them held.
  void fieldParts(const FieldSegment& field, uint8_t& ready, uint8_t products) {
    auto needed = partComponents(products) & ~ready;
    if (!needed) return;
    const auto* info = field.info;
    if (!info) {
      ready |= needed;
      return;
    }
    // Presence is wanted of any field; the other parts are a numeric column's.
    const auto* column = info->numberColumn();
    using field_parts::Slice;
    auto& core = field.reader->core();
    const auto* points = column ? info->points() : nullptr;
    bool sparse = info->docsWithField != field.reader->maxDoc();
    bool choosesLeaves = info->type == FieldType::GEO_POINT || info->type == FieldType::INTERVAL;
    const std::array<std::tuple<Slice, PartKind, uint8_t>, 6> parts{{
        {sparse ? info->docsBitmap() : Slice{}, PartKind::DOCS_BITMAP, PART_BITMAP},
        {column ? column->blocks() : Slice{}, PartKind::COLUMN, PART_BLOCKS},
        {column ? column->index() : Slice{}, PartKind::COLUMN_INDEX, PART_INDEX},
        {column ? info->endValueRanks() : Slice{}, PartKind::COLUMN_INDEX, PART_RANKS},
        {points && !choosesLeaves ? points->leaves() : Slice{}, PartKind::POINTS, PART_LEAVES},
        {points ? info->pointsDirectory() : Slice{}, PartKind::POINTS_INDEX, PART_POINTS_INDEX}}};
    for (const auto& [part, kind, component] : parts) {
      if (!(needed & component)) continue;
      if (!part.bytes || !core.isCached(part)) {
        ready |= component;
        continue;
      }
      ReadView view;
      size_t slot = acquire(core.part(part, kind).whole(), view);
      if (slot == NO_SLOT) ready |= component;
      else if (slot != FAILED_SLOT) queuePart(field, component, slot);
    }
  }

  void fieldParts(const Seed& seed) {
    auto bits = partBits(seed);
    for (size_t i = 0; i < bits.size(); ++i) {
      uint8_t wanted = (seed.parts ? seed.parts->fieldParts(i) : 0)
          | (seed.guardedParts.empty() ? 0 : seed.guardedParts[i]);
      if (!wanted || partsReady(bits, i, wanted)) continue;
      if (auto field = fieldSegment(seed, i)) fieldParts(*field, bits[i], wanted);
    }
  }

  static void publishStream(CachedTermInfo& term, size_t segment, uint8_t product) {
    auto& status = term.cold->segments[segment];
    status.bound |= product;
    if (!(status.bound & TERM_DOCS)) return;
    const auto* state = term.metadataStates[segment];
    term.postingsStates[segment] = state;
    if (!state->hasPositions || (status.bound & TERM_POSITIONS)) term.positionsStates[segment] = state;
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
  bool stream(const Lookup& lookup, TermsEnum::PostingsFacts& facts) {
    constexpr bool docs = Product == TERM_DOCS;
    auto part = docs ? facts.docs : facts.positions;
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
      if constexpr (docs) facts.bindDocs(view);
      else facts.bindPositions(view);
    }
    publishStream(*lookup.target->info, lookup.field.segment, Product);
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
  bool products(const Lookup& lookup) {
    auto& term = *lookup.target->info;
    size_t segment = lookup.field.segment;
    auto wanted = lookup.products;
    if constexpr (!Resident) {
      auto guarded = lookup.target->guarded;
      if (!guarded.empty()) wanted |= guarded[segment];
    }
    auto needed = wanted & ~term.cold->segments[segment].bound;
    auto& facts = term.foundFacts(segment);
    if ((needed & TERM_DOCS) && !stream<TERM_DOCS, Resident>(lookup, facts) && Resident) return false;
    if ((needed & TERM_POSITIONS) && facts.state.hasPositions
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
    auto status = lookup.target->info->cold->segments[lookup.field.segment].status;
    if (status != Status::UNRESOLVED) {
      if (status == Status::FOUND && (lookup.products || !lookup.target->guarded.empty())) products(lookup);
      return false;
    }
    auto* info = lookup.field.info;
    bool excluded = !QueryPruning::disableForTests && proof::recordExcludesTerm(info, lookup.target->key);
    // A membership overlay's proof reads the overlay's own bytes synchronously,
    // so a proven-absent segment declares no dictionary, block or postings reads.
    if (!excluded && info && info->terms()) {
      auto& seed = *lookup.field.seed;
      excluded = seed.cache->membershipAbsent(*seed.field, lookup.field.segment, lookup.target->key, lookup.target->info);
    }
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

  static void publishFound(const Lookup& lookup, TermsEnum::PostingsFacts& facts,
                           ReadView block, bool transient) {
    if (transient) {
      try {
        detach(facts, block, *lookup.field.seed->cache);
      } catch (...) {
        facts.state.termImpactFrontier = {};
        throw;
      }
    }
    commit(lookup, Status::FOUND, &facts);
  }

  void foundProducts(const Lookup& lookup) {
    if (lookup.products || !lookup.target->guarded.empty()) {
      if (lookup.target->info->cold->segments[lookup.field.segment].status == Status::FOUND) products(lookup);
    }
  }

  bool decodeOne(TermsEnum& cursor, const Lookup& lookup, ReadView block, bool transient) {
    if (!cursor.seekInBlock(lookup.target->key)) {
      commit(lookup, Status::ABSENT);
      return false;
    }
    if (lookup.verifyAbsent) throw std::logic_error("term found in segment proven to lack it");
    auto& facts = newFacts(lookup);
    cursor.postingsFacts(facts);
    publishFound(lookup, facts, block, transient);
    if (!transient && (lookup.products || !lookup.target->guarded.empty())) products(lookup);
    return true;
  }
};

class TermReadResolver::Driver {
  friend class Probe;
  friend class TermReadResolver;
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
    const Guard* parent; // Ancestors have verdicts before this guard releases products.
    std::pmr::vector<Binding> products;
    std::pmr::vector<QueryPruning::Verdict> verdicts;
    std::pmr::vector<uint8_t> released;
    bool needsConstruction = false; // A live verdict consulted facts outside the projection.
    bool window = false; // A conjunction of exact terms whose unscored terms only this consumer reads.
    const Target* windowLead = nullptr; // Its scored lead, bound whole.

    Guard(const ReadConsumer& consumer, const Guard* parent, std::pmr::memory_resource* memory)
        : consumer(consumer), parent(parent), products(memory),
          verdicts(consumer.planning.topReader.segments().size(), QueryPruning::Verdict::PENDING, memory),
          released(consumer.products.empty() ? 0 : verdicts.size(), 0, memory) {}

    bool ready(size_t ord) const {
      for (auto* guard = this; guard; guard = guard->parent) {
        if (guard->verdicts[ord] != QueryPruning::Verdict::POSSIBLE) return false;
      }
      return true;
    }
  };
  std::span<Guard> guards;
  std::optional<std::pmr::list<Window>> windows;
  std::map<std::pair<const Query*, size_t>, bool> windowDecisions; // Per owner and segment: read by windows.
  uint64_t releasedWhole = 0; // Whole docs released under a pin ceiling, not yet charged.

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
    if (product.parts) {
      Probe::partBits(*product.field.seed)[product.field.segment] |= product.product;
      return;
    }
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
    auto& facts = term.foundFacts(segment);
    if (product.product == TERM_DOCS) facts.bindDocs(view);
    else facts.bindPositions(view);
    Probe::publishStream(term, segment, product.product);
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
      if (i == 0 || last != lookup.target->key) {
        previous = nullptr;
        last = lookup.target->key;
      } else if (!previous) {
        return;
      }
      auto& facts = Probe::newFacts(lookup);
      if (!previous) {
        try {
          cursor.postingsFacts(facts);
        } catch (const TermsEnum::InvalidPostingsExtent&) {
          fail(std::current_exception());
          return;
        }
        previous = &facts;
        encoded = facts.state.termImpactFrontier;
      } else {
        facts = *previous;
        facts.state.termImpactFrontier = encoded;
        facts.state.docIS = InputStream();
        facts.state.posIS = InputStream();
      }
      probe.publishFound(lookup, facts, block, transient);
      if (!transient && (lookup.products || !lookup.target->guarded.empty())) probe.products(lookup);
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

  void queueBlock(std::span<const Lookup> group, const TermsEnum::BlockPart& part, size_t slot) {
    misses->pending().blocks.push_back({own(group), part, slot});
  }

  bool readBlock(TermsEnum& cursor, const RoutedBlock& job) {
    const auto& field = job.lookups.front().field;
    auto range = field.reader->core().part(job.part.slice, PartKind::TERM_BLOCKS).whole();
    ReadView block;
    auto release = scope_guard([&] { probe.releaseDictionary(); });
    size_t slot = probe.acquire(range, block, true);
    if (slot != NO_SLOT) {
      if (slot != FAILED_SLOT) queueBlock(job.lookups, job.part, slot);
      return false;
    }
    bool recorded = probe.recordingDictionary();
    bool decoded = decode(cursor, job.part, block, recorded, job.lookups);
    if (recorded) {
      probe.releaseDictionary();
      for (const auto& lookup : job.lookups) probe.foundProducts(lookup);
    }
    return decoded;
  }

  template<class Emit>
  void route(TermsEnum& cursor, std::span<const Lookup> all, std::span<const int32_t> ordinals, Emit emit) {
    auto ordinalAt = [&](size_t i) {
      return ordinals.empty() ? cursor.routeBlock(all[i].target->key) : ordinals[i];
    };
    auto ordinal = ordinalAt(0);
    for (size_t first = 0; first < all.size();) {
      size_t end = first + 1;
      int32_t next = ordinal;
      while (end < all.size() && (next = ordinalAt(end)) == ordinal) ++end;
      try {
        emit(RoutedBlock{cursor.blockPart(ordinal), all.subspan(first, end - first)});
      } catch (const SegmentCorruptError&) {
        fail(std::current_exception());
      }
      first = end;
      ordinal = next;
    }
  }

  void open(std::span<const Lookup> lookups) {
    if (lookups.empty()) return;
    const auto& field = lookups.front().field;
    skipCount(SkipStats::termDictionarySeeks);
    auto parts = Probe::routingParts(field);
    Navigation navigation;
    auto pin = probe.tryRouting(field, parts, navigation);
    auto release = scope_guard([&] { probe.releaseDictionary(); });
    if (pin == RoutingPin::HIT) {
      TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
      cursor.bindRouting(navigation[0], navigation[1]);
      if (!probe.recordingDictionary()) {
        route(cursor, lookups, {}, [&](RoutedBlock block) { readBlock(cursor, block); });
      } else {
        std::optional<RoutedBlock> first;
        std::pmr::vector<RoutedBlock> rest(memory());
        route(cursor, lookups, {}, [&](RoutedBlock block) {
          if (first) rest.push_back(block);
          else first = block;
        });
        cursor.discardRouting();
        probe.releaseDictionary();
        if (first) readBlock(cursor, *first);
        for (const auto& block : rest) readBlock(cursor, block);
      }
    } else if (pin == RoutingPin::MISS) {
      probe.releaseDictionary();
      openMissing(lookups, parts);
    }
  }

  bool wholeFits(SegmentCore& core, const RoutingParts& parts, ReadRange whole) {
    if (!probe.bounded(whole)) return true;
    ReadScopeAccess::PinAdmission admission(probe.pinCeiling(), memory());
    for (auto part : parts) {
      if (part.slice.bytes && !admission.add(core.part(part.slice, part.kind).whole())) return false;
    }
    return admission.add(whole);
  }

  void queueRouting(std::span<const Lookup> lookups, const RoutingParts& parts,
                    std::optional<ReadRange> whole = {}) {
    auto& core = lookups.front().field.reader->core();
    auto& wave = schedule().pending();
    auto& job = wave.routes.emplace_back(own(lookups), memory());
    for (size_t i : {1u, 0u}) {
      auto part = parts[i];
      if (part.slice.bytes) job.slots[i] = wave.ask(core.part(part.slice, part.kind).whole(), true);
    }
    if (whole) job.whole = wave.ask(*whole, true);
  }

  void openMissing(std::span<const Lookup> lookups, const RoutingParts& parts) {
    const auto& field = lookups.front().field;
    auto& core = field.reader->core();
    auto& state = schedule();
    const auto& terms = *field.info->terms();
    auto dictionary = terms.dictionaryBlocks();
    std::optional<ReadRange> whole;
    auto exactOnly = field.seed->field->cold->exactBlockOnly;
    if ((exactOnly.empty() || !exactOnly[field.segment])
        && dictionary.bytes <= smallDictionaryBytes.load(std::memory_order_relaxed)) {
      auto range = core.part(dictionary, PartKind::TERM_BLOCKS).whole();
      if (!state.failed.contains(Wave::key(range)) && wholeFits(core, parts, range)) whole = range;
    }
    // The directory serves the first lookups. Once they have chosen as many bytes as
    // the routing takes, the field is in use and its routing is worth keeping.
    auto routing = parts[0].slice.bytes + parts[1].slice.bytes;
    // A scan of this dictionary reads its routing too.
    auto* requested = field.seed->field->cold->requested;
    bool scanned = requested && requested->dictionary.test(field.segment);
    if (!whole && !scanned && terms.guideBytes && routing > smallRoutingBytes.load(std::memory_order_relaxed)
        && std::atomic_ref(terms.guidedBytes).load(std::memory_order_relaxed) < routing) {
      auto& wave = state.pending();
      auto& job = wave.routes.emplace_back(own(lookups), memory());
      job.guide = true;
      job.slots[1] = wave.ask(core.part(terms.guide(parts[1].slice), PartKind::TERM_GUIDE).whole(), true);
      return;
    }
    queueRouting(lookups, parts, whole);
  }

  void routeGuide(const RouteJob& job, ReadView view) {
    auto lookups = job.targets.values();
    const auto& field = lookups.front().field;
    const auto& terms = *field.info->terms();
    auto dictionary = terms.dictionaryBlocks();
    auto blocks = (uint32_t)field.info->termBlockCount();
    struct Group {
      uint64_t start;
      uint32_t ordinal, bytes, blocks;
      std::string_view separator;
    };
    struct Selected {
      Group group;
      std::string_view upper;
      std::span<const Lookup> lookups;
    };
    if (view.size() != terms.guideBytes) throw SegmentCorruptError("incomplete term directory read");
    std::pmr::vector<Selected> selected(memory());
    size_t first = 0;
    auto select = [&](Group group, std::string_view upper, size_t last) {
      if (last != first) selected.push_back({group, upper, lookups.subspan(first, last - first)});
      first = last;
    };
    auto key = [&](int64_t i) { return lookups[(size_t)i].target->key; };
    InputStream input(view.data(), view.data() + view.size());
    uint64_t start = 0;
    uint32_t ordinal = 0;
    Group previous{};
    while (input.left()) {
      auto separator = (std::string_view)input.checkedPackedTerm();
      input.require(sizeof(uint16_t));
      auto bytes = loadUnaligned<uint16_t>(input.ptr());
      input.skip(sizeof(uint16_t));
      auto count = input.checkedVint();
      if ((!ordinal ? !separator.empty() : separator <= previous.separator)
          || !bytes || bytes > Postings::TERM_GUIDE_SPAN_BYTES || bytes > dictionary.bytes - start
          || !count || count > blocks - ordinal || count > bytes) {
        throw SegmentCorruptError("invalid term directory entry");
      }
      if (ordinal && first < lookups.size()) {
        auto last = (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)lookups.size(), separator, key);
        select(previous, separator, last);
      }
      previous = {start, ordinal, bytes, count, separator};
      start += bytes;
      ordinal += count;
    }
    if (start != dictionary.bytes || ordinal != blocks) throw SegmentCorruptError("invalid term directory coverage");
    select(previous, {}, lookups.size());
    auto& wave = schedule().pending();
    uint64_t bytes = 0;
    for (const auto& match : selected) bytes += match.group.bytes;
    std::atomic_ref spent(terms.guidedBytes);
    auto before = spent.load(std::memory_order_relaxed);
    spent.store((uint32_t)std::min<uint64_t>(before + bytes, UINT32_MAX), std::memory_order_relaxed); // Approximate.
    for (const auto& match : selected) {
      const auto& group = match.group;
      auto slice = dictionary.subSlice(group.start, group.bytes);
      auto range = field.reader->core().part(slice, PartKind::TERM_BLOCKS).whole();
      auto slot = wave.ask(range, true);
      wave.blocks.push_back({own(match.lookups), {(int32_t)group.ordinal, slice}, slot,
          GuideSpan{(int32_t)group.blocks, std::pmr::string(group.separator, memory()),
                   std::pmr::string(match.upper, memory())}});
    }
  }

  size_t decodeGuideSpan(TermsEnum& cursor, const BlockJob& job, ReadView view, std::span<const Lookup> lookups) {
    const auto& guide = *job.guide;
    std::pmr::vector<RoutedBlock> candidates(memory());
    auto key = [&](int64_t i) { return lookups[(size_t)i].target->key; };
    auto lowerBound = [&](size_t first, std::string_view term) {
      return (size_t)screaming::gallopLowerBound((int64_t)first, (int64_t)lookups.size(), term, key);
    };
    if (view.size() != job.part.slice.bytes) throw SegmentCorruptError("incomplete term directory span read");
    uint64_t start = 0;
    size_t first = 0, below = 0;
    for (int32_t i = 0; i < guide.blocks; ++i) {
      auto ordinal = job.part.ordinal + i;
      auto bytes = cursor.bindGuideBlock(ordinal, view.subspan(start));
      auto end = start + bytes;
      bool lastBlock = i + 1 == guide.blocks;
      if ((end == view.size()) != lastBlock) throw SegmentCorruptError("invalid term directory span coverage");
      auto current = (std::string_view)cursor.term();
      std::string_view next = guide.upper;
      if (!lastBlock) {
        InputStream input(view.data() + end, view.data() + view.size());
        next = (std::string_view)input.checkedPackedTerm();
      }
      bool hasUpper = !lastBlock || !next.empty();
      if ((hasUpper && current >= next) || (i == 0 && current < guide.lower)
          || (!guide.upper.empty() && current >= guide.upper)) {
        throw SegmentCorruptError("invalid term directory span order");
      }
      if (i == 0) first = below = lowerBound(0, current);
      auto last = lastBlock || first == lookups.size() ? lookups.size() : lowerBound(first, next);
      if (first != last) candidates.push_back({{ordinal, job.part.slice.subSlice(start, bytes)},
                                              lookups.subspan(first, last - first)});
      first = last;
      start = end;
    }
    // Check coverage before accepting misses, even when the last probe landed early.
    for (const auto& lookup : lookups.first(below)) Probe::commit(lookup, Status::ABSENT);
    size_t decoded = 0;
    for (const auto& candidate : candidates) {
      auto slice = candidate.part.slice;
      auto block = view.subspan(slice.location.offset() - job.part.slice.location.offset(), slice.bytes);
      decoded += decode(cursor, candidate.part, block, true, candidate.lookups);
    }
    return decoded;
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

  // A conjunction's segment is read by windows when its terms' whole docs do
  // not fit what is left of the pin ceiling. Windows asks nothing that a whole
  // read would not, and binds none of the terms' streams in that segment.
  static uint64_t charged(const ReadRange& range) {
    auto extent = ReadScopeAccess::protectedRange(range);
    return extent && extent->file ? extent->past - extent->first : range.extent().length();
  }

  static ReadRange docsRange(const Window& window, size_t term, uint64_t offset, uint64_t length) {
    const auto& field = window.terms[term].field;
    return field.reader->core().part(window.facts(term).docs.subSlice(offset, length), PartKind::DOCS).whole();
  }

  void askWindow(Window& window, size_t term, size_t landing, const ReadRange& range) {
    auto& wave = schedule().pending();
    wave.windows.push_back({&window, term, landing, wave.ask(range, true)});
    ++window.pending;
  }

  // The whole norms a scored field keeps pinned.
  uint64_t normsCharge(const FieldSegment& field) {
    if (!field.info || field.info->type != FieldType::TEXT) return 0;
    auto maxDoc = field.reader->maxDoc();
    auto& core = field.reader->core();
    uint64_t bytes = charged(core.part(field.info->normsValues(maxDoc), PartKind::NORMS).whole());
    if (field.info->docsWithField != maxDoc) bytes += charged(core.part(field.info->docsBitmap(), PartKind::DOCS_BITMAP).whole());
    return bytes;
  }

  bool openWindow(const Guard& guard, size_t segment) {
    std::pmr::vector<WindowTerm> members(memory());
    bool leadNorms = false;
    for (const auto& product : guard.products) {
      if (product.target) members.push_back({product.seed, product.target});
      leadNorms |= (product.use.wanted & FIELD_NORMS) != 0;
    }
    return openWindow(guard.consumer.query, members, segment, guard.windowLead, leadNorms);
  }

  // A scored lead is read whole and stays bound with its field's norms; the
  // window intersects it with the other terms.
  bool openWindow(const Query& owner, std::span<const WindowTerm> members, size_t segment,
                  const Target* lead = nullptr, bool leadNorms = false) {
    // Another consumer of the owner already decided this segment.
    if (auto decided = windowDecisions.find({&owner, segment}); decided != windowDecisions.end()) return decided->second;
    bool windowed = openWindowOnce(owner, members, segment, lead, leadNorms);
    windowDecisions.emplace(std::pair{&owner, segment}, windowed);
    return windowed;
  }

  bool openWindowOnce(const Query& owner, std::span<const WindowTerm> members, size_t segment,
                      const Target* lead, bool leadNorms) {
    std::pmr::vector<Window::Term> terms(memory());
    uint64_t whole = 0, leadWhole = 0;
    bool leadBound = false;
    for (const auto& member : members) {
      const auto& status = member.target->info->cold->segments[segment];
      bool isLead = member.target == lead;
      if (status.status != Status::FOUND || (!isLead && (status.bound & TERM_DOCS))) return false;
      auto field = probe.fieldSegment(*member.seed, segment);
      if (!field || !field->info) return false;
      const auto& docs = member.target->info->foundFacts(segment).docs;
      uint64_t charge = docs.bytes ? charged(field->reader->core().part(docs, PartKind::DOCS).whole()) : 0;
      if (isLead) {
        if (leadNorms) charge += normsCharge(*field);
        leadWhole = charge;
        leadBound = status.bound & TERM_DOCS;
      }
      whole += charge;
      terms.push_back({*field, member.target});
    }
    auto ceiling = probe.pinCeiling();
    auto held = probe.pins.pinnedBytes() + releasedWhole;
    if (held <= ceiling && whole <= ceiling - held) {
      releasedWhole += whole;
      return false;
    }
    if (lead) {
      std::iter_swap(terms.begin(), std::ranges::find(terms, lead, &Window::Term::target));
    } else {
      auto docFreq = [&](const Window::Term& term) { return term.target->info->foundFacts(segment).state.docFreq; };
      std::iter_swap(terms.begin(), std::ranges::min_element(terms, {}, docFreq));
    }
    std::pmr::vector<std::optional<DocsGroupEntries::Range>> entries(memory());
    try {
      for (const auto& term : std::span(terms).subspan(1)) {
        entries.push_back(DocsGroupEntries::entryRange(term.target->info->foundFacts(segment),
                                                       term.field.reader->maxDoc()));
      }
    } catch (const SegmentCorruptError&) {
      return false;
    }
    if (!windows) windows.emplace(memory());
    auto& window = windows->emplace_back(&owner, memory());
    window.terms = std::move(terms);
    releasedWhole += leadWhole;
    skipCount(SkipStats::termWindowSegments);
    try {
      auto bytes = leadBound ? 0 : window.facts(0).docs.bytes;
      if (bytes) askWindow(window, 0, NO_SLOT, docsRange(window, 0, 0, bytes));
      else decodeLead(window, {});
      for (size_t i = 1; i < window.terms.size(); ++i) {
        if (auto range = entries[i - 1]) askWindow(window, i, NO_SLOT, docsRange(window, i, range->offset, range->length));
        else window.terms[i].entries.emplace(window.facts(i), window.terms[i].field.reader->maxDoc(), ReadView{});
      }
      progress(window);
    } catch (...) {
      window.done = true;
      fail(std::current_exception());
    }
    return true;
  }

  void decodeLead(Window& window, ReadView view) {
    auto facts = window.facts(0);
    if (!view.empty()) facts.bindDocs(view);
    DocsOnlyEnum docs(facts.state);
    window.lead.reserve((size_t)facts.state.docFreq);
    for (int32_t doc; (doc = docs.nextDoc()) != PostingsReader::END;) window.lead.push_back(doc);
    if (window.lead.size() != (size_t)facts.state.docFreq) throw SegmentCorruptError("windowed lead docs disagree with docFreq");
    window.hits.assign(window.lead.size(), 0);
  }

  void visit(Window& window, size_t index, ReadView body) {
    const auto& [term, landing] = window.landings[index];
    auto targets = landing.targets;
    window.scratch.resize(std::min(targets.size(), (size_t)landing.group.docCount()));
    size_t found = landing.group.visit(body, targets, window.scratch);
    auto* hits = window.hits.data() + (targets.data() - window.lead.data());
    for (size_t match = 0, k = 0; match < found; ++match, ++k) {
      while (targets[k] != window.scratch[match]) ++k;
      ++hits[k];
    }
  }

  // Plans the landing groups once the lead and every follower's entries are in.
  void progress(Window& window) {
    if (window.done || window.pending) return;
    if (!window.planned) {
      window.planned = true;
      for (size_t i = 1; i < window.terms.size(); ++i) {
        std::span<const int32_t> targets = window.lead;
        int32_t from = 0;
        while (auto landing = window.terms[i].entries->next(targets, from)) {
          size_t index = window.landings.size();
          window.landings.push_back({i, *landing});
          auto body = landing->group.bodyRange();
          if (body.length) askWindow(window, i, index, docsRange(window, i, body.offset, body.length));
          else visit(window, index, {});
        }
      }
      if (SkipStats::enabled) SkipStats::termWindowGroups += (int64_t)window.landings.size();
      if (window.pending) return;
    }
    window.done = true;
    std::vector<int32_t> matches;
    auto followers = window.terms.size() - 1;
    for (size_t k = 0; k < window.lead.size(); ++k) {
      if (window.hits[k] == followers) matches.push_back(window.lead[k]);
    }
    window.terms.front().field.seed->cache->publishWindow(*window.owner, window.segment(), std::move(matches));
  }

  void settleWindows(Wave& wave, const auto& results) {
    for (auto& read : wave.windows) {
      if (read.slot == NO_SLOT || !results[read.slot].ready) continue;
      const auto& result = results[read.slot];
      read.slot = NO_SLOT;
      auto& window = *read.window;
      --window.pending;
      if (window.done) continue;
      try {
        if (result.error) std::rethrow_exception(result.error);
        if (read.landing != NO_SLOT) {
          visit(window, read.landing, result.view);
        } else if (read.term == 0) {
          decodeLead(window, result.view);
        } else {
          auto& term = window.terms[read.term];
          term.entries.emplace(window.facts(read.term), term.field.reader->maxDoc(), result.view);
        }
        progress(window);
      } catch (...) {
        // The segment's terms are bound whole if a consumer still needs them.
        window.done = true;
        fail(std::current_exception());
      }
    }
  }

  // A conjunction of exact terms whose unscored terms no other query reads.
  // Consumers of one query (scored and counted, say) share its windows.
  void markWindows(std::span<Guard> all) {
    std::pmr::unordered_map<const Target*, const Query*> owners(memory());
    std::pmr::unordered_set<const Target*> shared(memory());
    for (const auto& guard : all) {
      for (const auto& product : guard.products) {
        auto [it, fresh] = owners.try_emplace(product.target, &guard.consumer.query);
        if (!fresh && it->second != &guard.consumer.query) shared.insert(product.target);
      }
    }
    for (auto& guard : all) {
      const auto& consumer = guard.consumer;
      if (consumer.parent || consumer.query.getKind() != QueryKind::BOOLEAN || guard.products.size() > 64
          || guard.products.size() != consumer.products.size()) continue;
      const auto& query = static_cast<const BooleanQuery&>(consumer.query);
      size_t terms = query.windowedTermCount(consumer.planning, consumer.scored);
      if (!terms) continue;
      const Target* lead = nullptr;
      if (consumer.scored) {
        const auto& leadQuery = static_cast<const TermQuery&>(*query.windowedScoredLead(consumer.planning));
        for (const auto& product : guard.products) {
          if (product.target && product.target->info
              == product.seed->cache->findTerm(leadQuery.getField(), leadQuery.getTerm())) lead = product.target;
        }
        if (!lead) continue;
      }
      size_t termProducts = 0;
      bool eligible = true;
      for (const auto& product : guard.products) {
        uint8_t wanted = product.use.wanted & ~TERM_STATS;
        if (!product.target) {
          eligible &= consumer.scored && wanted == FIELD_NORMS;
        } else if (product.target == lead) {
          ++termProducts;
          eligible &= (wanted & TERM_DOCS) && !(wanted & TERM_POSITIONS);
        } else {
          ++termProducts;
          eligible &= !shared.contains(product.target) && wanted == TERM_DOCS
              && product.target->demand.docs.none() && product.target->demand.positions.none();
        }
      }
      guard.window = eligible && termProducts == terms;
      guard.windowLead = lead;
    }
    // A segment's windows are decided once per query: a scored consumer's lead stays bound for all.
    for (auto& guard : all) {
      if (!guard.window || guard.windowLead) continue;
      for (const auto& other : all) {
        if (other.window && other.windowLead && &other.consumer.query == &guard.consumer.query) {
          guard.windowLead = other.windowLead;
        }
      }
    }
  }


  // A field-wide use wants norms unless it names only field parts.
  static bool fieldNorms(const StreamUse& use) {
    return (use.wanted & FIELD_NORMS) || !(use.wanted & FIELD_PARTS);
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
      using Verdict = QueryPruning::Verdict;
      for (size_t i = 0; i < guard.verdicts.size(); ++i) {
        if (guard.verdicts[i] != Verdict::PENDING) continue;
        privateEvidence = false;
        guard.verdicts[i] = mask.proofFinal() ? (mask.test(i) ? Verdict::POSSIBLE : Verdict::EMPTY)
            : consumer.planning.pruning->refine(consumer.query, consumer.planning, mask, i, evidence, true);
        if (guard.verdicts[i] == Verdict::POSSIBLE) guard.needsConstruction |= privateEvidence;
      }
      if (!mask.proofFinal() && !guard.needsConstruction &&
          std::ranges::find(guard.verdicts, Verdict::PENDING) == guard.verdicts.end()) {
        mask.finishProof();
      }
      for (size_t i = 0; i < guard.released.size(); ++i) {
        if (guard.released[i] || !guard.ready(i)) continue;
        guard.released[i] = 1;
        bool windowed = guard.window && openWindow(guard, i);
        if (windowed && !guard.windowLead) continue;
        for (const auto& product : guard.products) {
          if (windowed && product.target && product.target != guard.windowLead) continue;
          if (!product.target) {
            uint8_t parts = product.use.segments.test(i) ? product.use.wanted & FIELD_PARTS : 0;
            bool norms = fieldNorms(product.use);
            if (parts) product.seed->guardedParts[i] |= parts;
            if (norms) product.seed->guardedNorms[i] = 1;
            // Released parts join the next wave: the first when the proof needs no term facts.
            if ((!unconditionalPending && norms) || parts) {
              if (auto field = probe.fieldSegment(*product.seed, i)) {
                if (!unconditionalPending && norms) probe.norms(*field, Probe::normBits(*product.seed)[i]);
                if (parts) probe.fieldParts(*field, Probe::partBits(*product.seed)[i], parts);
              }
            }
            continue;
          }
          auto& target = *product.target;
          auto& bits = target.guarded[i];
          uint8_t wanted = product.use.wanted & ~TERM_STATS;
          if (!(wanted & ~bits)) continue;
          bits |= wanted;
          if (target.info->cold->segments[i].status == Status::FOUND) {
            if (auto field = probe.fieldSegment(*product.seed, i)) probe.products({*field, &target, 0});
          }
        }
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
      if (!seed.guardedParts.empty()) {
        for (uint8_t product : {FIELD_PRESENCE, FIELD_COLUMN, FIELD_POINTS}) {
          auto segments = selected(seed.guardedParts, product);
          if (!segments.none()) cache.extendDemand(fieldState, product, segments);
        }
      }
      auto normBits = seed.field->cold->normsReady;
      auto hasNorms = [&](size_t i) { return !normBits.empty() && normBits[i] == NORMS_READY; };
      auto dictionaryBits = seed.field->cold->dictionaryReady;
      auto hasDictionary = [&](size_t i) { return !dictionaryBits.empty() && dictionaryBits[i] == DICTIONARY_READY; };
      if (seed.field->cold->requested && !seed.field->cold->requestedReady) {
        bool ready = true;
        for (size_t i = 0; i < seed.cache->numSegments() && ready; ++i) {
          ready = (!fieldState.requested->norms.test(i) || hasNorms(i))
              && (!fieldState.requested->dictionary.test(i) || hasDictionary(i))
              && Probe::partsReady(fieldState.partsReady, i, fieldState.requested->fieldParts(i));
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
              && (!demand.positions.test(i) || !term.info->metadataStates[i]->hasPositions
                  || (segment.bound & TERM_POSITIONS))
              && (!demand.norms.test(i) || hasNorms(i) || !seed.field->segInfos.at(i)->norms());
        }
        cold.requestedReady = ready;
      }
    }
  }

  static std::pmr::vector<Recipient> recipients(const Wave& wave, std::span<const size_t> indices,
                                                 std::pmr::memory_resource* memory) {
    std::pmr::vector<Recipient> result(memory);
    auto add = [&](const FieldSegment& field, const Target* target, size_t slot) {
      if (slot < FAILED_SLOT && indices[slot] != NO_SLOT) result.push_back({indices[slot], field.seed->cache, field.segment,
          field.seed->field->segInfos.name(), target ? &target->key : nullptr});
    };
    for (const auto& job : wave.routes) for (const auto& lookup : job.targets.values()) {
      for (auto slot : job.slots) add(lookup.field, lookup.target, slot);
      add(lookup.field, lookup.target, job.whole);
    }
    for (const auto& job : wave.blocks) for (const auto& lookup : job.targets.values()) {
      add(lookup.field, lookup.target, job.slot);
    }
    for (const auto& job : wave.installs) add(job.field, job.target, job.slot);
    for (const auto& read : wave.windows) {
      const auto& term = read.window->terms[read.term];
      add(term.field, term.target, read.slot);
    }
    return result;
  }

  struct Result : SlotResult {
    bool ready = false;
    size_t registration = NO_SLOT;
  };

  size_t settleRoute(RouteJob& job, const auto& results, std::pmr::vector<RoutedBlock>& routed,
                     std::pmr::vector<std::span<const Lookup>>& found) {
    static const Result absent{{}, true};
    const auto& trie = job.slots[1] == NO_SLOT ? absent : results[job.slots[1]];
    if (job.guide) {
      if (!trie.ready) return 0;
      job.done = true;
      requireSuccess(trie.error);
      try {
        routeGuide(job, trie.view);
      } catch (const InputStream::DataError& error) {
        fail(std::make_exception_ptr(SegmentCorruptError(error.what())));
      } catch (...) {
        fail(std::current_exception());
      }
      return 0;
    }
    const auto& offsets = job.slots[0] == NO_SLOT ? absent : results[job.slots[0]];
    auto lookups = job.targets.values();
    ReadView whole;
    if (job.whole != NO_SLOT) {
      const auto& cover = results[job.whole];
      whole = cover.view;
      if (cover.error) {
        blockOnly(lookups);
        if (speculative && !pinRefused(cover.error)) job.done = true;
      }
      if (cover.ready || cover.error) job.whole = NO_SLOT;
    }
    for (auto* result : {&trie, &offsets}) if (result->ready && result->error) {
      requireSuccess(result->error);
      job.done = true;
    }
    if (job.done || !trie.ready) return 0;
    const auto& field = lookups.front().field;
    TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
    if (job.ordinals.empty()) cursor.bindTrie(trie.view);
    if (!offsets.ready) {
      if (job.ordinals.empty()) {
        for (const auto& lookup : lookups) job.ordinals.push_back(cursor.routeBlock(lookup.target->key));
      }
      job.slots[1] = NO_SLOT;
      return 0;
    }
    job.done = true;
    cursor.bindBlockOffsets(offsets.view);
    size_t decoded = 0;
    route(cursor, lookups, job.ordinals, [&](RoutedBlock block) {
      if (whole.empty()) routed.push_back(block);
      else {
        auto base = field.info->terms()->dictionaryBlocks().location.offset();
        auto bytes = whole.subspan(block.part.slice.location.offset() - base, block.part.slice.bytes);
        decoded += decode(cursor, block.part, bytes, true, block.lookups);
      }
    });
    if (!whole.empty()) found.push_back(lookups);
    return decoded;
  }

  // Postings of a term whose dictionary read failed would crowd out its demanded retry.
  bool parkedProduct(const Wave& wave, const Install& product) {
    return product.slot != NO_SLOT && product.target && product.target->info->unresolved
        && probe.bounded(wave.frontier[product.slot].range);
  }

  // Products in a mixed bounded wave can be fetched before they can be adopted.
  void settleProducts(Wave& wave, std::span<const Result> results, std::optional<ReadRound>& durable, bool defer) {
    if (!defer && speculative && probe.pinCeiling() != UINT64_MAX) std::erase_if(wave.installs, [&](const Install& product) {
      if (!parkedProduct(wave, product)) return false;
      defer |= results[product.slot].ready && !results[product.slot].error;
      return true;
    });
    if (durable && !defer) durable->adopt();
    for (auto& product : wave.installs) {
      if (product.slot == NO_SLOT) continue;
      const auto& result = results[product.slot];
      if (result.ready && result.error) requireSuccess(result.error);
      else if (defer) {
        auto& next = misses->pending();
        auto slot = next.ask(wave.frontier[product.slot].range, false);
        next.installs.push_back({product.field, product.target, product.product, slot, product.dictionary,
                                 product.parts});
      } else if (result.ready) install(product, result.view);
      else continue;
      product.slot = NO_SLOT;
    }
  }

  bool pendingReads(Wave& wave) {
    if (!wave.routes.empty() || !wave.blocks.empty() || !wave.windows.empty() || probe.pinCeiling() == UINT64_MAX)
      return !wave.frontier.empty();
    if (speculative) std::erase_if(wave.installs, [&](const Install& product) { return parkedProduct(wave, product); });
    if (wave.installs.empty()) return false;
    checkpoint();
    std::pmr::vector<Result> results(wave.frontier.size(), memory());
    for (auto& product : wave.installs) {
      auto& result = results[product.slot];
      if (!result.ready) {
        result.ready = true;
        const auto& range = wave.frontier[product.slot].range;
        try {
          if (auto hit = probe.pins.tryPin(range)) result.view = *hit;
        } catch (...) {
          result.error = std::current_exception();
          reject(range, result.error);
        }
      }
      if (!result.view.empty()) install(product, result.view);
      if (!result.view.empty() || result.error) product.slot = NO_SLOT;
    }
    return std::ranges::any_of(wave.installs, [](const Install& product) { return product.slot != NO_SLOT; });
  }

  void runWave(Wave& wave) {
    auto* allocator = memory();
    std::pmr::vector<size_t> queue(allocator), indices(wave.frontier.size(), NO_SLOT, allocator);
    std::pmr::vector<FrontierEntry> batch(allocator);
    std::pmr::vector<Result> results(wave.frontier.size(), allocator);
    size_t width = wave.frontier.size();
    bool bounded = std::ranges::any_of(wave.frontier, [&](const auto& entry) { return probe.bounded(entry.range); });
    do {
      auto enqueue = [&](size_t slot) {
        if (slot != NO_SLOT && indices[slot] == NO_SLOT) {
          indices[slot] = 0;
          queue.push_back(slot);
        }
      };
      for (const auto& job : wave.routes) if (!job.done) {
        enqueue(job.slots[1]);
        enqueue(job.slots[0]);
        enqueue(job.whole);
      }
      for (const auto& job : wave.blocks) enqueue(job.slot);
      size_t dictionary = queue.size();
      for (const auto& product : wave.installs) enqueue(product.slot);
      for (const auto& read : wave.windows) enqueue(read.slot);
      if (queue.empty()) return;
      if (!bounded) std::ranges::sort(queue);
      std::ranges::fill(indices, NO_SLOT);
      ReadScopeAccess::PinAdmission admission(probe.pinCeiling(), allocator);
      for (size_t slot : queue) {
        const auto& entry = wave.frontier[slot];
        if (batch.size() == width) break;
        bool fits = !bounded || !probe.bounded(entry.range) || admission.add(entry.range);
        if (!fits && !batch.empty()) break;
        indices[slot] = batch.size();
        batch.push_back(entry);
        if (!fits) break; // An indivisible over-cap range gets the store's named error.
      }
      checkpoint();
      skipCount(SkipStats::termReadRounds);
      std::optional<ReadRound> temporary, durable;
      size_t registered = 0;
      for (size_t slot : queue) {
        auto i = indices[slot];
        if (i == NO_SLOT) continue;
        auto& entry = batch[i];
        auto& result = results[slot];
        auto& round = entry.transient ? temporary : durable;
        try {
          if (!round) round.emplace(scope);
          result.registration = round->require(entry.range);
          ++registered;
        } catch (const RequestInterrupted&) {
          throw;
        } catch (...) {
          result.error = std::current_exception();
        }
      }
      checkpoint();
      std::pmr::vector<Recipient> owners(allocator);
      std::pmr::vector<SlotResult> observed(allocator);
      if (waveObserver) {
        owners = recipients(wave, indices, allocator);
        (*waveObserver)({WaveEvent::Phase::SEALED, batch, owners, {}, registered, 0});
        observed.resize(batch.size());
      }
      if (durable) durable->submit();
      if (temporary) temporary->submit();
      if (temporary) temporary->wait();
      if (durable) durable->wait();
      checkpoint();
      bool refused = false, pendingDictionary = bounded && batch.size() < dictionary;
      for (size_t slot : queue) {
        auto i = indices[slot];
        if (i == NO_SLOT) continue;
        auto& result = results[slot];
        if (auto reg = result.registration; reg != NO_SLOT) {
          auto& round = batch[i].transient ? *temporary : *durable;
          if (round.ok(reg)) result.view = round.view(reg);
          else result.error = round.error(reg);
        }
        result.ready = true;
        if (!result.error) continue;
        if (waveObserver) observed[i].error = result.error;
        checkFailure(result.error, FailureOrigin::SLOT);
        if (pinRefused(result.error) && batch.size() > 1) {
          result.ready = false;
          refused = true;
          pendingDictionary |= batch[i].transient;
        } else misses->failed.try_emplace(Wave::key(batch[i].range), result.error);
      }
      std::pmr::vector<RoutedBlock> routed(allocator);
      std::pmr::vector<std::span<const Lookup>> found(allocator);
      size_t decoded = 0;
      for (auto& job : wave.routes) if (!job.done) decoded += settleRoute(job, results, routed, found);
      for (auto& job : wave.blocks) {
        if (job.slot == NO_SLOT || !results[job.slot].ready) continue;
        auto& result = results[job.slot];
        job.slot = NO_SLOT;
        if (result.error) requireSuccess(result.error);
        else {
          auto lookups = job.targets.values();
          const auto& field = lookups.front().field;
          TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
          if (job.guide) {
            try {
              decoded += decodeGuideSpan(cursor, job, result.view, lookups);
            } catch (const InputStream::DataError& error) {
              fail(std::make_exception_ptr(SegmentCorruptError(error.what())));
            } catch (...) {
              fail(std::current_exception());
            }
          } else {
            decoded += decode(cursor, job.part, result.view, true, lookups);
          }
          found.push_back(lookups);
        }
      }

      bool defer = (bounded || refused) && (pendingDictionary || !routed.empty() ||
                   !misses->pending().routes.empty() || !misses->pending().blocks.empty());
      settleProducts(wave, results, durable, defer);
      if (!wave.windows.empty()) settleWindows(wave, results);
      std::ranges::fill(results, Result{});
      temporary.reset();
      durable.reset();
      for (const auto& block : routed) {
        const auto& field = block.lookups.front().field;
        TermsEnum cursor(probe.termBuffer(), *field.reader, *field.info);
        decoded += readBlock(cursor, block);
      }
      for (auto lookups : found) for (const auto& lookup : lookups) probe.foundProducts(lookup);
      if (waveObserver) (*waveObserver)({WaveEvent::Phase::SETTLED, batch, owners, observed, registered, decoded});
      width = refused ? std::max(size_t(1), batch.size() / 2) : wave.frontier.size();
      queue.clear();
      batch.clear();
      std::ranges::fill(indices, NO_SLOT);
    } while (!requiredError);
  }

public:
  Driver(Probe& probe, ReadScope& scope, Checkpoint checkpoint, RequestMemTracker* tracker, bool speculative)
      : probe(probe), scope(scope), checkpoint(checkpoint), speculative(speculative), tracker(tracker) {}

  BindResult bind(std::span<const Seed> input, const TermReadBatch* batch) {
    seeds = input;
    start();
    for (const auto& seed : seeds) if (!seed.norms.none()) probe.norms(seed);
    return finish(batch);
  }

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
      // Unconditional field parts join the first wave too.
      if (seed.parts) probe.fieldParts(seed);
    }
    unconditionalNorms();
    finish();
    certify();
  }

  BindResult finish(const TermReadBatch* batch = nullptr) {
    while (misses && pendingReads(misses->pending())) {
      if (!requiredError && batch && batch->onMiss) return BindResult::NeedsBatch;
      auto& wave = misses->pending();
      misses->next ^= 1;
      runWave(wave);
      wave.clear();
      if (requiredError) break;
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
      for (const auto& consumer : projection->guardedReads()) {
        for (const auto& product : consumer.products) {
          guardedFields.insert(product.field);
          if (product.term) guardedTerms.insert(product.term);
        }
      }
    }
    std::pmr::vector<std::pmr::vector<Target>> targets(memory());
    std::pmr::vector<Seed> input(memory());
    auto collect = [&](TermFactsCache* cache, auto& fields) {
      for (auto& [key, field] : fields) {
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
        auto* parts = pending && (state->requested->products & FIELD_PARTS) && !disableFieldPartsForTests
            ? state->requested : nullptr;
        if (group.empty() && norms.none() && dictionary.none() && !parts && !guardedFields.contains(&field)) continue;
        std::ranges::sort(group, {}, &Target::key);
        input.push_back({cache, &field, group, norms, {}, dictionary, parts});
      }
    };
    for (auto* cache : caches) collect(cache, cache->fieldInfoMap);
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
      activeGuards.reserve(projection->guardedReads().size());
      std::pmr::unordered_map<const ReadConsumer*, const Guard*> byConsumer(memory());
      for (const auto& consumer : projection->guardedReads()) {
        auto* parent = consumer.parent ? byConsumer.at(consumer.parent) : nullptr;
        auto& guard = activeGuards.emplace_back(consumer, parent, memory());
        byConsumer.emplace(&consumer, &guard);
        for (const auto& product : consumer.products) {
          const void* owner = product.term ? (const void*)product.term : (const void*)product.field;
          auto entry = bindings.find(owner);
          if (entry == bindings.end()) continue; // Direct parts, or unusable catalog.
          auto [seed, target] = entry->second;
          if (!target && (product.wanted & FIELD_PARTS) && disableFieldPartsForTests) continue;
          auto allocate = [&](std::span<uint8_t>& bits) {
            if (bits.empty()) bits = masks.emplace_back(seed->cache->numSegments(), 0);
          };
          if (target) allocate(target->guarded);
          if (!target && fieldNorms(product)) allocate(seed->guardedNorms);
          if (!target && (product.wanted & FIELD_PARTS)) allocate(seed->guardedParts);
          guard.products.push_back({product, seed, target});
        }
      }
      guards = activeGuards;
      if (probe.pinCeiling() != UINT64_MAX && !disableWindowsForTests) markWindows(guards);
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
    if (slot != NO_SLOT) {
      // A product keeps what a window only reads: the slot's pin must outlive the wave.
      if (!transient && slot != FAILED_SLOT) driver->misses->pending().frontier[slot].transient = false;
      return slot;
    }
  }
  try {
    if (transient || !bounded(range)) {
      if (auto hit = pins.tryPin(range, transient ? &dictionaryPin : nullptr)) {
        view = *hit;
        return NO_SLOT;
      }
    }
  } catch (...) {
    auto error = std::current_exception();
    if (!transient || !pinRefused(error)) {
      missDriver().reject(range, std::move(error));
      return FAILED_SLOT;
    }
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

void TermReadResolver::Probe::queuePart(const FieldSegment& field, uint8_t component, size_t slot) {
  auto& wave = driver->misses->pending();
  wave.frontier[slot].transient = false;
  Install install{field, nullptr, component, slot};
  install.parts = true;
  wave.installs.push_back(install);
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
    return field.reader->core().tryAdjacentSlices(pins, parts, views, &dictionaryPin)
        ? RoutingPin::HIT : RoutingPin::MISS;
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
  auto release = scope_guard([&] { releaseDictionary(); });
  auto lookups = std::span(&lookup, 1);
  if (pin != RoutingPin::HIT) {
    releaseDictionary();
    if (pin == RoutingPin::MISS) missDriver().openMissing(lookups, parts);
    return;
  }
  TermsEnum cursor(termBuffer(), *field.reader, *field.info);
  cursor.bindRouting(navigation[0], navigation[1]);
  auto ordinal = cursor.routeBlock(lookup.target->key);
  try {
    auto part = cursor.blockPart(ordinal);
    cursor.discardRouting();
    releaseDictionary();
    auto range = field.reader->core().part(part.slice, PartKind::TERM_BLOCKS).whole();
    ReadView block;
    size_t slot = acquire(range, block, true);
    if (slot == NO_SLOT) {
      cursor.bindBlock(part, block);
      bool recorded = recordingDictionary();
      bool found = decodeOne(cursor, lookup, block, recorded);
      if (recorded) {
        cursor.discardBlock();
        releaseDictionary();
        if (found) foundProducts(lookup);
      }
    } else if (slot != FAILED_SLOT) {
      driver->queueBlock(lookups, part, slot);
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
  auto result = driver ? driver->finish(cache.batch) : BindResult::Done;
  // A caller would read a forgotten segment as an absent term.
  if (result == BindResult::Done && info.unresolved) [[unlikely]] {
    throw std::logic_error("exact lookup finished with unresolved segments");
  }
  return result;
}

TermReadResolver::BindResult TermReadResolver::bindTerm(ReadScope& scope, TermFactsCache& cache,
                                                       std::span<const StreamUse> products) {
  std::optional<RequestMemResource> charge;
  if (cache.memoryTracker) charge.emplace(*cache.memoryTracker, "stream batch", "term reads");
  std::pmr::monotonic_buffer_resource scratch(charge ? &*charge : std::pmr::get_default_resource());
  ReadMaskMemory masks{scratch};
  std::pmr::vector<const StreamUse*> sorted(&scratch);
  sorted.reserve(products.size());
  for (const auto& product : products) sorted.push_back(&product);
  std::ranges::sort(sorted, [](auto* a, auto* b) {
    if (a->field != b->field) return std::less<CachedFieldInfo*>()(a->field, b->field);
    if (!a->term || !b->term) return a->term == nullptr && b->term != nullptr;
    return a->key < b->key;
  });
  std::pmr::vector<Seed> seeds(&scratch);
  std::pmr::vector<Target> targets(&scratch);
  size_t fields = 0;
  size_t terms = 0;
  const StreamUse* prior = nullptr;
  for (auto* product : sorted) {
    bool newField = !prior || prior->field != product->field;
    fields += newField;
    terms += product->term && (newField || prior->term != product->term);
    prior = product;
  }
  seeds.reserve(fields);
  targets.reserve(terms);
  for (size_t first = 0; first < sorted.size();) {
    auto* field = sorted[first]->field;
    auto offset = targets.size();
    SegmentSet norms = SegmentSet::empty();
    for (; first < sorted.size() && sorted[first]->field == field; ++first) {
      if (!(first % 256)) cache.checkpoint();
      const auto& product = *sorted[first];
      auto segments = product.membership ? product.membership->consumers(cache.pool).intersect(masks, product.segments)
                                         : product.segments;
      if (!product.term) norms = norms.unite(masks, segments);
      else {
        if (targets.size() == offset || targets.back().info != product.term)
          targets.push_back({product.key, product.term, {}});
        targets.back().demand.add(masks, product.wanted, segments);
      }
    }
    seeds.push_back({&cache, field, std::span(targets).subspan(offset), norms});
  }
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  driver.emplace(probe, scope, cache.checkpoint, cache.memoryTracker, false);
  auto result = driver->bind(seeds, cache.batch);
  if (result == BindResult::Done && std::ranges::any_of(targets, [](const auto& term) { return term.info->unresolved; }))
    throw std::logic_error("term batch finished with unresolved segments");
  return result;
}

void TermReadResolver::bindWindows(ReadScope& scope, TermFactsCache& cache, std::span<const StreamUse> products,
                                   const Query& owner, const CachedTermInfo* lead) {
  if (disableWindowsForTests || products.empty()) return;
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  if (probe.pinCeiling() == UINT64_MAX) return;
  std::vector<Seed> seeds;
  std::vector<Target> targets;
  std::vector<WindowTerm> members;
  seeds.reserve(products.size());
  targets.reserve(products.size());
  const SegmentUse* membership = nullptr;
  const Target* leadTarget = nullptr;
  bool leadNorms = false;
  for (const auto& product : products) {
    if (!product.segments.all()) return; // Windows need all terms on the same membership mask.
    uint8_t wanted = product.wanted & ~TERM_STATS;
    leadNorms |= (wanted & FIELD_NORMS) != 0;
    if (!product.term) {
      if (wanted != FIELD_NORMS) return;
      continue;
    }
    bool isLead = product.term == lead;
    if (!membership) membership = product.membership;
    if (product.term->unresolved || !product.term->cold || product.term->cold->segments.empty()
        || (isLead ? !(wanted & TERM_DOCS) || (wanted & TERM_POSITIONS) : wanted != TERM_DOCS)
        || product.membership != membership) return;
    seeds.push_back({&cache, product.field, {}, SegmentSet::empty()});
    targets.push_back({product.key, product.term, {}});
    members.push_back({&seeds.back(), &targets.back()});
    if (isLead) leadTarget = &targets.back();
  }
  if (!membership || (lead && !leadTarget)) return;
  driver.emplace(probe, scope, cache.checkpoint, cache.memoryTracker, false);
  auto segments = membership->consumers(cache.pool);
  for (size_t i = 0; i < cache.numSegments(); ++i) {
    if (segments.test(i) && !cache.windowedDocs(owner, i)) driver->openWindow(owner, members, i, leadTarget, leadNorms);
  }
  driver->finish();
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
  if (!driver) return BindResult::Done;
  auto result = driver->finish(cache.batch);
  if (result == BindResult::Done) {
    auto ready = field.cold->normsReady;
    for (size_t i = 0; i < ready.size(); ++i) {
      if (segments.test(i) && ready[i] != NORMS_READY) [[unlikely]]
        throw std::logic_error("norms lookup finished with unresolved components");
    }
  }
  return result;
}

size_t TermReadResolver::tryProducts(ReadScope& scope, TermFactsCache& cache, TermReadUse& root) {
  Probe::DriverSlot driver;
  Probe probe(scope, driver, &cache);
  auto readers = cache.reader.segments();
  size_t index = 0;
  try {
    for (const auto& product : root.products) {
      if (product.wanted) {
        auto segments = product.consumers(cache.pool);
        Seed seed{&cache, product.field, {}, segments};
        if (!product.term) {
          if (!probe.norms<true>(seed) || driver) return index;
        } else {
          Target target{product.key, product.term, {}};
          auto statuses = product.term->cold->segments;
          auto normBits = product.field->cold->normsReady;
          for (size_t i = 0; i < statuses.size(); ++i) {
            if (statuses[i].status != Status::FOUND || !segments.test(i)) continue;
            uint8_t wanted = product.wanted;
            if (!normBits.empty() && normBits[i] == NORMS_READY) wanted &= ~FIELD_NORMS;
            auto* field = wanted & FIELD_NORMS ? product.field->segInfos.at(i) : nullptr;
            if (!probe.products<true>({{&seed, i, field, &readers[i].postingsReader()}, &target, wanted})) return index;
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

uint64_t TermReadResolver::setSmallRoutingBytesForTests(uint64_t bytes) {
  return smallRoutingBytes.exchange(bytes, std::memory_order_relaxed);
}

const TermReadResolver::Observer* TermReadResolver::setObserverForTests(const Observer* observer) {
  return std::exchange(waveObserver, observer);
}

} // namespace luxir
