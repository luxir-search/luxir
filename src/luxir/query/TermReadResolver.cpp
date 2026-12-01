// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TermReadResolver.h"

#include <algorithm>
#include <atomic>
#include <memory_resource>
#include <optional>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "TermFactsCache.h"
#include "CatalogPredicates.h"
#include "QueryPruning.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/StorageReadError.h"

namespace luxir {
namespace {

std::atomic<uint64_t> smallDictionaryBytes = TermReadResolver::SMALL_DICTIONARY_BYTES;
thread_local const TermReadResolver::Observer* waveObserver = nullptr;

constexpr size_t NO_SLOT = SIZE_MAX;
constexpr size_t FAILED_SLOT = NO_SLOT - 1;
constexpr uint8_t NORMS_VALUES = 1, NORMS_BITMAP = 2, NORMS_READY = NORMS_VALUES | NORMS_BITMAP;

using Status = CachedTermInfo::SegmentFacts::Status;
using Navigation = std::array<ReadView, 2>;
using RoutingParts = std::array<SegmentCore::TypedSlice, 2>;

struct Target {
  std::string_view key;
  CachedTermInfo* info;
  ReadDemand demand;
};

struct Seed {
  TermFactsCache* cache;
  CachedFieldInfo* field;
  std::span<const Target> terms;
  SegmentSet norms;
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
  const Target* target; // Null for norms.
  uint8_t product;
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

class TermReadResolver::Driver {
  ReadScope& scope;
  Checkpoint checkpoint;
  bool speculative;
  std::exception_ptr requiredError;
  RequestMemTracker* tracker;
  std::optional<RequestMemResource> resource;
  std::optional<Misses> misses;
  std::span<const Seed> seeds;
  bool unconditionalPending = true;
  char termBuffer[TermsEnum::TERM_BUFFER_BYTES]; // Reused by every exact cursor.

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

  static RoutingParts routingParts(const FieldSegment& field) {
    auto offsets = field.info->termBlockOffsets();
    return {{{offsets, PartKind::TERM_OFFSETS},
             {field_parts::termTrie(offsets, field.info->terms()->trieBytes), PartKind::TERM_TRIE}}};
  }

  // A nonempty hit supplies the view. A miss supplies its pending slot.
  size_t acquire(ReadRange range, ReadView& view, bool transient = false) {
    if (misses) {
      auto key = Wave::key(range);
      if (auto failed = misses->failed.find(key); failed != misses->failed.end()) {
        requireSuccess(failed->second);
        return FAILED_SLOT;
      }
      auto& slots = misses->pending().slots;
      if (auto match = slots.find(key); match != slots.end()) return match->second;
    }
    try {
      if (auto resident = scope.tryPin(range)) {
        view = *resident;
        return NO_SLOT;
      }
    } catch (...) {
      auto error = std::current_exception();
      checkFailure(error, FailureOrigin::PROBE);
      schedule().failed.try_emplace(Wave::key(range), error);
      requireSuccess(std::move(error));
      return FAILED_SLOT;
    }
    return schedule().pending().ask(range, transient);
  }

  static void initTerm(const Seed& seed, CachedTermInfo& term) {
    auto& pool = seed.cache->pool;
    auto& cold = term.coldState(pool);
    if (!cold.segments.empty()) return;
    auto size = seed.cache->numSegments();
    auto facts = pool.make_span<CachedTermInfo::SegmentFacts>(size);
    auto states = pool.make_span_zeroed<const TermsEnum::PostingsState*>(3 * size);
    cold.segments = facts;
    cold.remaining = size;
    term.postingsStates = states.data();
    term.positionsStates = states.data() + size;
    term.metadataStates = states.data() + 2 * size;
    term.unresolved = size != 0;
  }

  static void commit(const Lookup& lookup, Status status) {
    auto& term = *lookup.target->info;
    auto& cold = *term.cold;
    auto& facts = cold.segments[lookup.field.segment];
    facts.status = status;
    if (status == Status::FOUND) term.metadataStates[lookup.field.segment] = &facts.facts.state;
    if (--cold.remaining != 0) return;
    for (const auto& segment : cold.segments) {
      if (segment.status != Status::FOUND) continue;
      term.termStats.docFreq += segment.facts.state.docFreq;
      term.termStats.totalTermFreq += segment.facts.state.totalTermFreq;
    }
    term.unresolved = false;
  }

  static uint8_t& normsReady(const FieldSegment& field) {
    auto& ready = field.seed->field->cold->normsReady;
    if (ready.empty()) ready = field.seed->cache->pool.make_span_zeroed<uint8_t>(field.seed->cache->numSegments());
    return ready[field.segment];
  }

  static void publishStreams(CachedTermInfo& term, size_t segment,
                             CachedTermInfo::SegmentFacts& facts) {
    if (!(facts.bound & TERM_DOCS)) return;
    term.postingsStates[segment] = &facts.facts.state;
    if (!facts.facts.state.hasPositions || (facts.bound & TERM_POSITIONS)) {
      term.positionsStates[segment] = &facts.facts.state;
    }
  }

  static void install(const Install& product, ReadView view) {
    if (!product.target) {
      normsReady(product.field) |= product.product;
      return;
    }
    auto& term = *product.target->info;
    size_t segment = product.field.segment;
    auto& facts = term.cold->segments[segment];
    if (product.product == TERM_DOCS) facts.facts.bindDocs(view);
    else facts.facts.bindPositions(view);
    facts.bound |= product.product;
    publishStreams(term, segment, facts);
  }

  template<uint8_t Product>
  void stream(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts) {
    constexpr bool docs = Product == TERM_DOCS;
    auto part = docs ? facts.facts.docs : facts.facts.positions;
    if (part.bytes) {
      ReadView view;
      auto range = lookup.field.reader->core().part(part, docs ? PartKind::DOCS : PartKind::POSITIONS).whole();
      size_t slot = acquire(range, view);
      if (slot != NO_SLOT) {
        if (slot != FAILED_SLOT) misses->pending().installs.push_back({lookup.field, lookup.target, Product, slot});
        return;
      }
      if constexpr (docs) facts.facts.bindDocs(view);
      else facts.facts.bindPositions(view);
    }
    facts.bound |= Product;
  }

  void normComponent(const FieldSegment& field, uint8_t& ready, uint8_t component,
                     field_parts::Slice part, PartKind kind) {
    ReadView view;
    size_t slot = acquire(field.reader->core().part(part, kind).whole(), view);
    if (slot == NO_SLOT) {
      ready |= component;
    } else if (slot != FAILED_SLOT) {
      auto& wave = misses->pending();
      auto key = (uintptr_t)&ready * 2 + (component == NORMS_BITMAP);
      if (wave.normInstalls.insert(key).second) wave.installs.push_back({field, nullptr, component, slot});
    }
  }

  void norms(const FieldSegment& field) {
    auto& ready = normsReady(field);
    if (ready == NORMS_READY) return;
    if (!field.info || !field.info->norms()) {
      ready = NORMS_READY;
      return;
    }
    auto maxDoc = field.reader->maxDoc();
    if (!(ready & NORMS_VALUES)) {
      auto part = field.info->normsValues(maxDoc);
      if (part.bytes) normComponent(field, ready, NORMS_VALUES, part, PartKind::NORMS);
      else ready |= NORMS_VALUES;
    }
    if (!(ready & NORMS_BITMAP)) {
      if (field.info->docsWithField != maxDoc) {
        normComponent(field, ready, NORMS_BITMAP, field.info->docsBitmap(), PartKind::DOCS_BITMAP);
      } else {
        ready |= NORMS_BITMAP;
      }
    }
  }

  void products(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts) {
    const auto& demand = lookup.target->demand;
    size_t segment = lookup.field.segment;
    auto old = facts.bound;
    if (!(old & TERM_DOCS) && demand.docs.test(segment)) stream<TERM_DOCS>(lookup, facts);
    if (!(old & TERM_POSITIONS) && facts.facts.state.hasPositions && demand.positions.test(segment)) {
      stream<TERM_POSITIONS>(lookup, facts);
    }
    if (facts.bound != old) publishStreams(*lookup.target->info, segment, facts);
    if (demand.norms.test(segment)) norms(lookup.field);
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
    if (facts.status == Status::FOUND) products(lookup, facts);
    if (facts.status != Status::UNRESOLVED) return false;
    auto* info = lookup.field.info;
    bool excluded = !QueryPruning::disableForTests && proof::recordExcludesTerm(info, lookup.target->key);
    if (!info || !info->terms() || (excluded && !QueryPruning::verifyTermAbsenceForTests)) {
      commit(lookup, Status::ABSENT);
      return false;
    }
    lookup.verifyAbsent = excluded;
    return true;
  }

  void collect(Targets& targets, const FieldSegment& field) {
    for (const auto& term : field.seed->terms) {
      Lookup lookup{field, &term};
      if (needsLookup(lookup)) targets.add(lookup);
    }
  }

  static void detach(TermsEnum::PostingsFacts& facts, ReadView block, MemPool& owner) {
    auto& frontier = facts.state.termImpactFrontier;
    if (!frontier.len) return;
    constexpr uint32_t MAX_FRONTIER_BYTES = 2 + 256 * (1 + 5);
    size_t offset = (uintptr_t)frontier.ptr - (uintptr_t)block.data();
    if (frontier.len > MAX_FRONTIER_BYTES || offset > block.size() || frontier.len > block.size() - offset) {
      throw SegmentCorruptError("term impact frontier exceeds its block or format bound");
    }
    auto* copy = owner.alloc(frontier.len);
    std::memcpy(copy, frontier.ptr, frontier.len);
    frontier.ptr = copy;
  }

  void publishFound(const Lookup& lookup, CachedTermInfo::SegmentFacts& facts,
                    ReadView block, bool transient) {
    if (transient) detach(facts.facts, block, lookup.field.seed->cache->pool);
    commit(lookup, Status::FOUND);
    products(lookup, facts);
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

  void decodeGroup(TermsEnum& cursor, std::span<const Lookup> lookups, ReadView block, bool transient) {
    const TermsEnum::PostingsFacts* previous = nullptr;
    TermsEnum::EncodedImpactFrontier encoded = {};
    std::string_view last;
    cursor.probeSortedBlock(lookups.size(), [&](size_t i) { return lookups[i].target->key; },
        [&](size_t i, bool found) {
      const auto& lookup = lookups[i];
      if (!found) {
        commit(lookup, Status::ABSENT);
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
      publishFound(lookup, facts, block, transient);
    });
  }

  template<bool Single = false>
  bool decode(TermsEnum& cursor, const TermsEnum::BlockPart& part, ReadView block, bool transient,
              std::span<const Lookup> lookups) {
    auto discard = scope_guard([&] { if (transient) cursor.discardBlock(); });
    bool decoded = false;
    try {
      cursor.bindBlock(part, block);
      decoded = true;
      if constexpr (Single) {
        decodeOne(cursor, lookups.front(), block, transient);
      } else {
        if (lookups.size() == 1) decodeOne(cursor, lookups.front(), block, transient);
        else decodeGroup(cursor, lookups, block, transient);
      }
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

  template<bool Single = false>
  bool readBlock(TermsEnum& cursor, int32_t ordinal, const Navigation& navigation,
                 ReadView whole, std::span<const Lookup> group) {
    auto part = cursor.blockPart(ordinal);
    const auto& field = group.front().field;
    if (!whole.empty()) {
      auto base = field.info->terms()->dictionaryBlocks().location.offset();
      return decode<Single>(cursor, part, whole.subspan(part.slice.location.offset() - base, part.slice.bytes), true, group);
    }
    ReadView block;
    auto range = field.reader->core().part(part.slice, PartKind::TERM_BLOCKS).whole();
    size_t slot = acquire(range, block, true);
    if (slot == NO_SLOT) return decode<Single>(cursor, part, block, false, group);
    if (slot != FAILED_SLOT) misses->pending().blocks.push_back({own(group), navigation, part, slot});
    return false;
  }

  template<bool Single = false>
  size_t route(std::span<const Lookup> all, const Navigation& navigation, ReadView whole = {}) {
    const auto& field = all.front().field;
    TermsEnum cursor(termBuffer, *field.reader, *field.info);
    cursor.bindRouting(navigation[0], navigation[1]);
    auto ordinal = cursor.routeBlock(all.front().target->key);
    if constexpr (Single) {
      try {
        return readBlock<true>(cursor, ordinal, navigation, whole, all);
      } catch (const SegmentCorruptError&) {
        fail(std::current_exception());
        return 0;
      }
    } else {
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
  }

  template<bool Single = false>
  void open(std::span<const Lookup> lookups) {
    if (lookups.empty()) return;
    const auto& field = lookups.front().field;
    skipCount(SkipStats::termDictionarySeeks);
    auto& core = field.reader->core();
    auto parts = routingParts(field);
    Navigation navigation;
    bool adjacent = false;
    try {
      adjacent = core.tryAdjacentSlices(scope, parts, navigation);
    } catch (const ResourceExhaustedError& error) {
      if (error.code != "request_pin_limit_exceeded") {
        fail(std::current_exception());
        return;
      }
      // A covering pin can fail when one of its halves still fits.
    } catch (...) {
      fail(std::current_exception());
      return;
    }
    if (adjacent) {
      route<Single>(lookups, navigation);
      return;
    }

    std::array<Ticket, 2> routing;
    bool missing = false;
    for (size_t i = 0; i < parts.size(); ++i) {
      if (!parts[i].slice.bytes) continue;
      auto range = core.part(parts[i].slice, parts[i].kind).whole();
      auto& ticket = routing[i];
      ticket.slot = acquire(range, ticket.view);
      missing |= ticket.slot < FAILED_SLOT;
    }
    if (!missing) {
      if (routing[0].slot == NO_SLOT && routing[1].slot == NO_SLOT) {
        route<Single>(lookups, {routing[0].view, routing[1].view});
      }
      return;
    }
    auto dictionary = field.info->terms()->dictionaryBlocks();
    size_t whole = NO_SLOT;
    auto exactOnly = field.seed->field->cold->exactBlockOnly;
    if ((exactOnly.empty() || !exactOnly[field.segment]) && dictionary.bytes <= smallDictionaryBytes.load(std::memory_order_relaxed)) {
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
    for (const auto& seed : seeds) for (const auto& term : seed.terms) initTerm(seed, *term.info);
    if (!speculative) {
      const auto& seed = seeds.front();
      if (seed.terms.empty()) return;
      for (size_t i = 0; i < seed.cache->numSegments(); ++i) {
        auto field = fieldSegment(seed, i);
        if (!field) continue;
        Lookup lookup{*field, &seed.terms.front()};
        if (needsLookup(lookup)) open<true>(std::span(&lookup, 1));
      }
      return;
    }

    // Aliased catalog records can serve more than one cache.
    std::pmr::vector<FieldSegment> dictionaries(memory());
    for (const auto& seed : seeds) {
      if (seed.terms.empty()) continue;
      for (size_t i = 0; i < seed.cache->numSegments(); ++i) {
        auto field = fieldSegment(seed, i);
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
      if (seed.norms.none()) continue;
      for (size_t i = 0; i < seed.cache->numSegments(); ++i) {
        if (seed.norms.test(i)) {
          if (auto field = fieldSegment(seed, i)) norms(*field);
        }
      }
    }
  }

  void certify() {
    for (const auto& seed : seeds) {
      auto normBits = seed.field->cold->normsReady;
      auto hasNorms = [&](size_t i) { return !normBits.empty() && normBits[i] == NORMS_READY; };
      if (seed.field->cold->requested && !seed.field->cold->requestedReady) {
        bool ready = true;
        for (size_t i = 0; i < seed.cache->numSegments() && ready; ++i) {
          ready = !seed.norms.test(i) || hasNorms(i);
        }
        seed.field->cold->requestedReady = ready;
      }
      for (const auto& term : seed.terms) {
        if (term.info->unresolved) continue;
        auto& cold = *term.info->cold;
        bool ready = true;
        for (size_t i = 0; i < cold.segments.size() && ready; ++i) {
          const auto& segment = cold.segments[i];
          if (segment.status != Status::FOUND) continue;
          ready = (!term.demand.docs.test(i) || (segment.bound & TERM_DOCS))
              && (!term.demand.positions.test(i) || !segment.facts.state.hasPositions || (segment.bound & TERM_POSITIONS))
              && (!term.demand.norms.test(i) || hasNorms(i));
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
        if (!field.reader->core().tryAdjacentSlices(scope, job.parts, views)) {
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
        auto view = scope.tryPin(wave.frontier[i].range);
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
      TermsEnum cursor(termBuffer, *field.reader, *field.info);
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
  Driver(ReadScope& scope, Checkpoint checkpoint, RequestMemTracker* tracker, bool speculative)
      : scope(scope), checkpoint(checkpoint), speculative(speculative), tracker(tracker) {}

  void drive(std::span<const Seed> input) {
    seeds = input;
    start();
    unconditionalNorms();
    while (misses && !misses->pending().frontier.empty()) {
      auto& wave = misses->pending();
      misses->next ^= 1;
      runWave(wave);
      wave.clear();
      if (requiredError) break;
      for (auto& job : misses->retry) route(job.targets.values(), {job.routing[0].view, job.routing[1].view});
      misses->retry.clear();
      unconditionalNorms();
    }
    if (requiredError) std::rethrow_exception(requiredError);
    if (speculative) certify();
  }

  void declared(std::span<TermFactsCache* const> caches) {
    std::pmr::vector<std::pmr::vector<Target>> targets(memory());
    std::pmr::vector<Seed> input(memory());
    for (auto* cache : caches) {
      for (auto& [key, field] : cache->fieldInfoMap) {
        auto* state = field.cold;
        if (!state || (field.termInfos.empty() && (!state->requested || state->requestedReady))) continue;
        try {
          if (field.unresolved()) cache->resolveField(field, key);
        } catch (...) {
          fail(std::current_exception(), FailureOrigin::CATALOG);
          continue;
        }
        if (!field.staged()) continue;
        auto& group = targets.emplace_back();
        for (auto& [term, info] : field.termInfos) {
          if (info.cold && info.cold->requested && !info.cold->requestedReady) {
            group.push_back({term, &info, *info.cold->requested});
          }
        }
        auto norms = state->requested && !state->requestedReady ? state->requested->norms : SegmentSet::empty();
        if (group.empty() && norms.none()) continue;
        std::ranges::sort(group, {}, &Target::key);
        input.push_back({cache, &field, group, norms});
      }
    }
    if (!input.empty()) drive(input);
  }
};

void TermReadResolver::resolveDeclared(ReadScope& scope, std::span<TermFactsCache* const> caches, Checkpoint checkpoint) {
#ifndef NDEBUG
  for (size_t i = 0; i < caches.size(); ++i) {
    assert(std::ranges::find(caches.first(i), caches[i]) == caches.first(i).end());
  }
#endif
  if (!checkpoint.check && !caches.empty()) checkpoint = caches.front()->checkpoint;
  checkpoint();
  Driver driver(scope, checkpoint, caches.empty() ? nullptr : caches.front()->memoryTracker, true);
  driver.declared(caches);
}

void TermReadResolver::bindTerm(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field,
                               std::string_view term, CachedTermInfo& info, uint8_t products, SegmentSet segments) {
  Target target{term, &info, {
      .products = products,
      .docs = products & TERM_DOCS ? segments : SegmentSet::empty(),
      .positions = products & TERM_POSITIONS ? segments : SegmentSet::empty(),
      .norms = products & FIELD_NORMS ? segments : SegmentSet::empty(),
  }};
  Seed seed{&cache, &field, std::span(&target, 1), SegmentSet::empty()};
  Driver driver(scope, cache.checkpoint, cache.memoryTracker, false);
  driver.drive(std::span(&seed, 1));
}

void TermReadResolver::bindNorms(ReadScope& scope, TermFactsCache& cache, CachedFieldInfo& field, SegmentSet segments) {
  Seed seed{&cache, &field, {}, segments};
  Driver driver(scope, cache.checkpoint, cache.memoryTracker, false);
  driver.drive(std::span(&seed, 1));
}

uint64_t TermReadResolver::setSmallDictionaryBytesForTests(uint64_t bytes) {
  return smallDictionaryBytes.exchange(bytes, std::memory_order_relaxed);
}

const TermReadResolver::Observer* TermReadResolver::setObserverForTests(const Observer* observer) {
  return std::exchange(waveObserver, observer);
}

} // namespace luxir
