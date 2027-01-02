// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstring>
#include <map>
#include <memory>
#include <list>
#include <new>
#include <set>
#include <span>
#include <string_view>
#include <type_traits>
#include <vector>
#ifndef NDEBUG
#include <thread>
#endif

#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_node_map.hpp>

#include "ReadDemand.h"
#include "SegmentMask.h"
#include "TermReadResolver.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/Similarity.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/StrRef.h"

namespace luxir {

struct CachedTermInfo {
  // Two bytes per segment; the facts of a found segment are allocated when it is found.
  struct SegmentStatus {
    enum class Status : uint8_t { UNRESOLVED, ABSENT, FOUND };
    Status status = Status::UNRESOLVED;
    uint8_t bound = 0; // Stream readiness, independent of physical hasPositions.
  };
  struct ColdState {
    std::span<SegmentStatus> segments = {}; // Retained staged state survives stream upgrades and retries.
    size_t remaining = 0; // Segments with unresolved dictionary facts.
    bool hasAbsence = false; // At least one segment has an exact miss.
    bool hasNoPositions = false; // A found term's segment uses a docs-only layout.
    bool requestedReady = false; // All dependencies of the declaration union are ready.
    ReadDemand* requested = nullptr; // Declaration union, distinct from each consumer's binding mask.
    // Direct lookups, per segment once asked: 1 a membership overlay proves the
    // term absent, 2 no proof. Empty until a segment with such an overlay is asked.
    std::span<uint8_t> membershipAbsence = {};
  };
  Similarity::TermStats termStats = {};
  // Scored ordinary terms can reuse this view-wide, unit-boost scorer.
  Similarity::BM25Scorer* simScorer = nullptr;
  const TermsEnum::PostingsState** postingsStates = nullptr; // Only states with bound docs are published here.
  const TermsEnum::PostingsState** positionsStates = nullptr; // Docs and physical positions must both be bound.
  const TermsEnum::PostingsState** metadataStates = nullptr; // All found facts; direct fields alias the stream arrays.
  ColdState* cold = nullptr; // Staged and declaration bookkeeping; direct demand allocates none.
  // True until dictionary resolution succeeds, including a successful miss.
  // A resolved absent field settles all its terms regardless of this bit.
  bool unresolved = false;

  ColdState& coldState(MemPool& pool) {
    if (!cold) cold = pool.make<ColdState>();
    return *cold;
  }

  // A found staged segment's facts: stable scalar state, whose stream views are
  // published only after binding. metadataStates points at their state.
  TermsEnum::PostingsFacts& foundFacts(size_t segment) const {
    static_assert(std::is_standard_layout_v<TermsEnum::PostingsFacts>);
    static_assert(offsetof(TermsEnum::PostingsFacts, state) == 0);
    assert(cold && cold->segments[segment].status == SegmentStatus::Status::FOUND);
    return *std::launder((TermsEnum::PostingsFacts*)const_cast<TermsEnum::PostingsState*>(metadataStates[segment]));
  }

  // Absence completes every stream request; found facts expose only bound products.
  uint8_t available(size_t segment) const {
    if (cold && !cold->segments.empty()) {
      const auto& facts = cold->segments[segment];
      return facts.status == SegmentStatus::Status::UNRESOLVED ? 0
          : facts.status == SegmentStatus::Status::ABSENT ? TERM_STATS | TERM_DOCS | TERM_POSITIONS
          : TERM_STATS | facts.bound;
    }
    if (unresolved) return 0;
    if (!postingsStates || postingsStates[segment] == nullptr) return TERM_STATS | TERM_DOCS | TERM_POSITIONS;
    return TERM_STATS | TERM_DOCS | (postingsStates[segment]->hasPositions ? TERM_POSITIONS : 0);
  }

  // After planning. Empty means unbound, null means known absent.
  std::optional<const TermsEnum::PostingsState*> boundPostings(size_t segment) const {
    if (!(available(segment) & TERM_STATS)) return {};
    if (!metadataStates || !metadataStates[segment]) return nullptr;
    if (auto* state = positionsStates[segment]) return state;
    return {};
  }

  /// Construct an independent tiered docs enum from the immutable state captured by the
  /// original term seek. No dictionary re-seek or shared mutable enum is involved.
  template<DocsEnumTier Tier>
  BasicDocsEnum<Tier>* useDocsEnum(MemPool& targetPool, IndexReader::Segment& segment) {
    auto* state = (Tier == DocsEnumTier::POSITIONS ? positionsStates : postingsStates)[segment.ord];
    if (state == nullptr) {
      checkAbsent((size_t)segment.ord, Tier);
      return nullptr;
    }
    return targetPool.make<BasicDocsEnum<Tier>>(*state);
  }

  // The docs of a segment, null if it lacks the term. Throws if they are not bound.
  const TermsEnum::PostingsState* docsState(size_t segment) const {
    auto* state = postingsStates[segment];
    if (state == nullptr) checkAbsent(segment, DocsEnumTier::DOCS);
    return state;
  }

  // Metadata only: a returned state may have no usable streams yet.
  const TermsEnum::PostingsState* statsState(size_t segment) const {
    return metadataStates[segment];
  }

  int32_t docFreq(int32_t segmentOrd) const {
    auto* state = statsState((size_t)segmentOrd);
    return state == nullptr ? 0 : state->docFreq;
  }

private:
  // Keep the null-state check out of the successful enum builder's inlining budget.
  [[gnu::cold, gnu::noinline]] void checkAbsent(size_t segment, DocsEnumTier tier) const;
};

// Outside covered, use the two words. Inside covered, a missing dictionary
// entry proves absence, including a field whose pair dictionary is empty.
struct CachedFieldInfo;
struct CommonGramLookup {
  SegmentSet covered = SegmentSet::empty();
  CachedTermInfo* term = nullptr;
  CachedFieldInfo* field = nullptr;
  std::string_view key = {};
};

struct CachedFieldInfo {
  struct WindowOrder {
    bool operator()(std::optional<std::string_view> a, std::optional<std::string_view> b) const;
  };
  using WindowTree = std::pmr::map<std::optional<std::string_view>, const TermsEnum::DictionaryView*, WindowOrder>;
  using CoverIndex = std::pmr::map<const AutomatonQuery*, const TermsEnum::DictionaryView*>;
  struct DictionaryWindows {
    const TermsEnum::DictionaryView* first = nullptr; // The single-window case needs no tree.
    WindowTree* tree = nullptr;

    const TermsEnum::DictionaryView* find(TermInterval interval) const;
  };

  struct ColdState {
    ReadDemand* requested = nullptr; // Field products independent of any term's presence.
    std::span<uint8_t> normsReady = {}; // Whole values and presence bitmap readiness per segment.
    std::span<uint8_t> exactBlockOnly = {}; // Whole-dictionary co-fetch previously failed.
    std::span<uint8_t> dictionaryReady = {}; // Routing data and term blocks held per segment.
    std::span<TermsEnum::DictionaryView> dictionaries = {}; // Whole views, in dictionaryReady order.
    std::span<DictionaryWindows> dictionaryWindows = {}; // Published windows by segment.
    std::span<CoverIndex*> dictionaryCovers = {};
    std::span<uint8_t> partsReady = {}; // Field parts held per segment.
    bool requestedReady = false; // Unconditional norms, dictionary and parts declarations are ready.
    bool unresolved = false; // Declared field metadata opens only on a weight lookup.
    bool staged = false; // At least one field image needs range-cache acquisition.
  };
  IndexReader::FieldSegments segInfos;
  Similarity::FieldStats fieldStats = {};
  Bm25Params bm25;  // from the reader's schema; defaults for fields it does not list
  // Mutable dictionary cursors used only by serial lookup.
  std::span<TermsEnum*> termsEnums = {};
  boost::unordered_node_map<std::string_view, CachedTermInfo, PackedTermHash, PackedTermEqual, MemPool::allocator<std::pair<const std::string_view, CachedTermInfo>>> termInfos;
  ColdState* cold = nullptr; // Direct resolved fields keep no cold state.

  explicit CachedFieldInfo(MemPool& pool, size_t initialMapSize=4) : termInfos(initialMapSize, pool.getAllocator()) {}

  static bool normFree(const DecodedFieldRecord& info) {
    return info.type == FieldType::TEXT && info.norms() == nullptr;
  }

  ColdState& coldState(MemPool& pool) {
    if (!cold) cold = pool.make<ColdState>();
    return *cold;
  }

  bool unresolved() const { return cold && cold->unresolved; }
  bool staged() const { return cold && cold->staged; }
  const TermsEnum::DictionaryView* dictionaryView(size_t segment, TermInterval interval,
                                                  const AutomatonQuery* automaton = nullptr) const;

#ifndef NDEBUG
  void assertNormsReady(size_t segment) const {
    assert(!staged() || (!cold->normsReady.empty() && cold->normsReady[segment] == 3));
  }
#endif
};

struct DictionaryBindings {
  std::span<const TermsEnum::DictionaryView*> views = {};

  const TermsEnum::DictionaryView* at(size_t ord) const { return views.empty() ? nullptr : views[ord]; }
};

class Query;
class DocSet;
class ArrDocSet;
class TermQuery;

// Intrusive construction state for the Boolean exclusion-routing phase.
struct ExclusionRouting {
  ExclusionRouting* next = nullptr;
};

// One consumer's stream use. The term and its key borrow the view cache's stable nodes.
struct StreamUse {
  CachedFieldInfo* field;
  CachedTermInfo* term; // Null for field-wide norms and parts.
  std::string_view key;
  const SegmentUse* membership;
  uint8_t wanted;
  SegmentSet segments = {}; // Also narrowed by the final membership proof, if any.
#ifndef NDEBUG
  const VerifiedRead* declaration = nullptr;
#endif

  bool sameTarget(const StreamUse& other) const noexcept {
#ifndef NDEBUG
    if (declaration != other.declaration) return false;
#endif
    return term == other.term && field == other.field && membership == other.membership
        && segments == other.segments;
  }
  SegmentSet consumers(MemPool& pool) const {
    return membership ? membership->consumers(pool).intersect(pool, segments) : segments;
  }
};

inline constexpr size_t inlineStreamUses = 4;

template<class Uses>
void addStreamUse(Uses& uses, StreamUse use) {
  // Coalesce the small case. Rebinding a repeated use is idempotent and preserves order.
  if (uses.size() <= inlineStreamUses) {
    for (auto& existing : uses) {
      if (existing.sameTarget(use)) {
        existing.wanted |= use.wanted;
        return;
      }
    }
  }
  uses.push_back(use);
}

// Serial construction keeps independent evidence separate from conditional product demand.
struct TermReadUse {
  using Uses = boost::container::small_vector<StreamUse, inlineStreamUses>;

  SegmentUse use;
  TermReadUse* proofParent;
  TermReadUse* bindingOwner; // Collector for one weight tree in this cache.
  SegmentUse* retained = nullptr; // Shared when products outlive this frame.
  bool defer;
  bool independent = false;
  size_t completedTermFacts = 0; // Completed required leaf lookups for a validated term conjunction.
  bool collectRequiredTerms = false;
  // A term conjunction whose streams wait for bindProducts, which may window them.
  const Query* windowOwner = nullptr;
  bool collectStreams = false;  // the query being built asks for many terms: bindProducts reads their streams together
  size_t windowTerms = 0;
  const TermQuery* windowLead = nullptr; // Its scored lead, bound whole where the filters are windowed.
  bool needsCatalog = false; // A phrase's local proof also depends on its stored source.
  bool phraseTermMissing = false; // A required phrase term is absent across the view.
  Uses products;
  boost::container::small_vector<CachedTermInfo*, 4> absences; // Terms this build saw missing from some segment.
  boost::container::small_vector<TermFactsCache*, 2> witnessCaches; // Distinct owners of those terms.
  boost::container::small_vector<const SegmentMask*, 2> childProofs; // Exact exclusions from independently built roots.
  ExclusionRouting* routeHead = nullptr;
  ExclusionRouting** routeTail = &routeHead;

  TermReadUse(const SegmentMask* mask, const SegmentUse* inherited, bool defer,
                TermReadUse* proofParent, TermReadUse* bindingOwner)
      : use{mask, inherited, mask == nullptr}, proofParent(proofParent),
        bindingOwner(bindingOwner ? bindingOwner : this), defer(defer) {}

  bool holdsProducts() const noexcept { return defer && !independent && !use.settled(); }
  bool collectsSettledProducts() const noexcept { return windowOwner || collectStreams; }
  const SegmentUse* retain(MemPool& pool) {
    if (use.ownProofFinal() && (!use.intrinsic || !use.intrinsic->prunesAny())) return use.inherited;
    if (!retained) {
      retained = pool.make<SegmentUse>(use);
      retained->settle(pool);
    }
    return retained;
  }
  void setIntrinsic(const SegmentMask* mask) noexcept {
    use.intrinsic = mask;
    use.awaitingFacts = false;
    if (retained) *retained = use;
  }
  void add(MemPool& pool, CachedFieldInfo& field, CachedTermInfo* term, std::string_view key, uint8_t wanted
#ifndef NDEBUG
           , const VerifiedRead* declaration = nullptr
#endif
           , SegmentSet segments = {}
           ) {
    auto* membership = retain(pool);
    if (!membership) {
      // A use settled before its products were collected: keep its own copy.
      if (!retained) {
        retained = pool.make<SegmentUse>(use);
        retained->settle(pool);
      }
      membership = retained;
    }
    StreamUse stream{&field, term, key, membership, wanted, segments};
#ifndef NDEBUG
    stream.declaration = declaration;
#endif
    addStreamUse(bindingOwner->products, stream);
  }
  void noteAbsence(TermFactsCache& cache, CachedTermInfo& term);
  void noteChildProof(const SegmentMask& child);
};

// Exact-term facts for one reader view. Weights read the captured postings
// states after planning, independently of the mutable dictionary cursors.
class TermFactsCache {
  friend class TermReadResolver;
  using FieldInfoMap = boost::unordered_node_map<std::string_view, CachedFieldInfo,
      PackedTermHash, PackedTermEqual,
      MemPool::allocator<std::pair<const std::string_view, CachedFieldInfo>>>;

  MemPool& pool;
  IndexReader& reader;
  FieldInfoMap fieldInfoMap;
  std::map<std::pair<const DecodedFieldRecord*, int64_t>, bool> livePostingWitnesses;
  RequestMemTracker* memoryTracker;
  TermReadResolver::Checkpoint checkpoint;
  // Borrowed request slot, armed only during serial materialization.
  TermReadBatch* batch;
  size_t retainedBytes = 0;
  class DictionaryMemory final : public std::pmr::memory_resource {
    TermFactsCache& cache;

    void* do_allocate(size_t bytes, size_t alignment) override {
      return cache.allocRetained(bytes, alignment, "dictionary scan state");
    }
    void do_deallocate(void*, size_t, size_t) override {}
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override { return this == &other; }
  public:
    explicit DictionaryMemory(TermFactsCache& cache) : cache(cache) {}
  } dictionaryMemory{*this};
  std::pmr::set<std::string_view, std::less<>> dictionaryKeys{&dictionaryMemory};
  std::pmr::list<CachedFieldInfo::WindowTree> dictionaryIndexes{&dictionaryMemory};
  std::pmr::list<CachedFieldInfo::CoverIndex> dictionaryCoverIndexes{&dictionaryMemory};
  // Unscored exact-term conjunctions intersected from postings group windows.
  // Their terms' streams are not bound in a segment that has a set here.
  struct Windowed {
    const Query* owner;
    std::span<DocSet*> docs; // Per segment; null where the terms' streams are bound.
  };
  boost::container::small_vector<Windowed, 1> windowed;
  std::vector<std::unique_ptr<ArrDocSet>> windowSets;
  FailedOverlays failedOverlays;
#ifndef NDEBUG
  // The planning thread of the request's round, set at first binding.
  std::thread::id owningThread;
#endif

  size_t numSegments() const noexcept { return reader.segments().size(); }
  char* allocRetained(size_t bytes, size_t alignment = 1, std::string_view detail = "retained term facts");
  template<class T>
  std::span<T> dictionaryArray() {
    size_t size = numSegments();
    auto* storage = allocRetained(size * sizeof(T), alignof(T), "dictionary scan state");
    return {new (storage) T[size](), size};
  }

  void publishDictionaryWindow(CachedFieldInfo& field, size_t segment, TermsEnum::DictionaryView view);
  void publishDictionaryCover(CachedFieldInfo& field, size_t segment, const AutomatonQuery& automaton,
                              std::span<const TermsEnum::DictionaryView> pieces);
public:
  // Charged facts and segment-set words that live as long as the cache.
  struct RetainedWords {
    TermFactsCache& cache;
    template<class T>
    std::span<T> make_span(size_t n) {
      return {(T*)cache.allocRetained(n * sizeof(T), alignof(T), "retained term masks"), n};
    }
  };

private:
  std::string_view ownKey(std::string_view key) {
    if (key.empty()) return {};
    auto* dest = pool.alloc(key.size());
    std::memcpy(dest, key.data(), key.size());
    return {dest, key.size()};
  }

  void extendDemand(auto& cold, uint8_t products, SegmentSet segments) {
    if (cold.requested && cold.requested->covers(products, segments)) return;
    auto updated = cold.requested ? *cold.requested : ReadDemand();
    updated.add(RetainedWords{*this}, products, segments);
    if (!cold.requested) cold.requested = pool.make<ReadDemand>();
    *cold.requested = updated;
    cold.requestedReady = false;
  }

public:
  TermFactsCache(MemPool& pool, IndexReader& reader, [[maybe_unused]] bool shared = false,
                 RequestMemTracker* memoryTracker = nullptr, TermReadResolver::Checkpoint checkpoint = {},
                 TermReadBatch* batch = nullptr)
      : pool(pool), reader(reader), fieldInfoMap(4, pool.getAllocator()),
        memoryTracker(memoryTracker), checkpoint(checkpoint), batch(batch) {
#ifndef NDEBUG
    if (shared) owningThread = std::this_thread::get_id();
#endif
  }
  TermFactsCache(const TermFactsCache&) = delete;
  ~TermFactsCache();
  // This thread plans the next round.
  void adopt() {
#ifndef NDEBUG
    owningThread = std::this_thread::get_id();
#endif
  }

#ifndef NDEBUG
  void assertOwner() const {
    assert(owningThread == std::thread::id() || owningThread == std::this_thread::get_id());
  }
#endif

  CachedFieldInfo& declareField(std::string_view field, uint8_t products = 0, SegmentSet segments = {}) {
    auto iter = fieldInfoMap.find(field);
    if (iter == fieldInfoMap.end()) {
      auto* cold = pool.make<CachedFieldInfo::ColdState>();
      cold->unresolved = true;
      iter = fieldInfoMap.try_emplace(ownKey(field), pool, 4).first;
      iter->second.cold = cold;
    }
    if (products) extendDemand(iter->second.coldState(pool), products, segments);
    return iter->second;
  }

  CachedTermInfo& declareTerm(std::string_view field, std::string_view term, uint8_t products, SegmentSet segments = {}) {
    auto& terms = declareField(field).termInfos;
    auto iter = terms.find(term);
    if (iter == terms.end()) {
      iter = terms.try_emplace(ownKey(term)).first;
      iter->second.unresolved = true;
    }
    if (products) extendDemand(iter->second.coldState(pool), products, segments);
    return iter->second;
  }

  const CachedTermInfo::SegmentStatus* exactFacts(size_t segment, std::string_view field,
                                                   std::string_view term) const;
  const CachedTermInfo* findTerm(std::string_view field, std::string_view term) const {
    auto f = fieldInfoMap.find(field);
    if (f == fieldInfoMap.end()) return nullptr;
    auto t = f->second.termInfos.find(term);
    return t == f->second.termInfos.end() ? nullptr : &t->second;
  }
  // A conjunction of exact terms (the owner) binds none of its unscored
  // terms' streams in the segments it reads by windows.
  void bindProducts(TermReadUse& root);
  void bindReadBatch(std::span<const StreamUse> products);
  // Sorted raw doc ids of the owner's conjunction in a windowed segment, or
  // null. With a scored lead, the lead's docs that every filter holds.
  DocSet* windowedDocs(const Query& owner, size_t segment) const {
    for (const auto& entry : windowed) {
      if (entry.owner == &owner) return entry.docs[segment];
    }
    return nullptr;
  }
  bool hasWindows() const noexcept { return !windowed.empty(); }
  void publishWindow(const Query& owner, size_t segment, std::vector<int32_t> docs);
  const IndexReader& ownerReader() const noexcept { return reader; }

  CachedFieldInfo* commonGramFacts(const CachedFieldInfo& parent, bool residentOnly);
  CommonGramLookup lookupCommonGramPair(CachedFieldInfo& field,
      std::string_view first, const CachedTermInfo& firstFacts,
      std::string_view second, const CachedTermInfo& secondFacts, SegmentSet consumers, bool residentOnly);

  /// Returns nullptr if the field is not found in any segment.
  CachedFieldInfo* getCachedFieldInfo(std::string_view field) {
    auto iter = fieldInfoMap.find(field);
    bool inserted = iter == fieldInfoMap.end();
    if (inserted) iter = fieldInfoMap.try_emplace(ownKey(field), pool, 4).first;
    CachedFieldInfo& result = iter->second;
    if (inserted || result.unresolved()) {
      try {
        resolveField(result, field);
      } catch (...) {
        if (inserted) fieldInfoMap.erase(iter);
        throw;
      }
    }
    return result.segInfos.exists() ? &result : nullptr;
  }

private:
  [[gnu::always_inline]] void resolveField(CachedFieldInfo& result, std::string_view field) {
    auto segments = reader.field(field);
    if (segments.exists()) initializeField(result, segments, reader.bm25(field));
    if (result.cold) result.cold->unresolved = false;
  }

  void initializeField(CachedFieldInfo& result, IndexReader::FieldSegments segments, Bm25Params bm25) {
    result.segInfos = segments;
    result.fieldStats = segments.stats();
    result.bm25 = bm25;
    if (hasCachedParts(result)) result.coldState(pool).staged = true;
    else result.termsEnums = pool.make_span_zeroed<TermsEnum*>(numSegments());
  }

  bool hasCachedParts(const CachedFieldInfo& field);
  CachedTermInfo* bindStaged(CachedFieldInfo& field, std::string_view term, uint8_t products,
                            SegmentSet segments, TermReadUse* root = nullptr, bool canWait = false
#ifndef NDEBUG
                            , const VerifiedRead* declaration = nullptr
#endif
                            );
  void bindKnown(CachedFieldInfo& field, std::string_view key, CachedTermInfo& term, uint8_t products,
                 SegmentSet segments);
  void bindNorms(CachedFieldInfo& field, SegmentSet segments);
  // The cached dictionary outlives temporary pool rewinds. Call only before
  // taking a savepoint that may be rewound, or outside any rewind scope.
  TermsEnum* getTermsEnum(CachedFieldInfo& field, size_t segnum) {
    auto*& terms = field.termsEnums[segnum];
    if (!terms) {
      if (auto* info = field.segInfos.at(segnum)) {
        terms = pool.make<TermsEnum>(pool, reader.segments()[segnum].postingsReader(), *info);
      }
    }
    return terms;
  }

  // A term outside this segment's catalog bounds contributes zero frequency.
  // `node`, the term's cache entry, memoizes the answer when given.
  bool termAbsent(CachedFieldInfo& field, size_t segnum, std::string_view term, CachedTermInfo* node = nullptr);

  // Whether a membership overlay of the segment proves `term` absent from the
  // field. Reads only the overlay's own bytes, synchronously. `node`, the
  // term's cache entry, memoizes the answer when given.
  bool membershipAbsent(CachedFieldInfo& field, size_t segnum, std::string_view term, CachedTermInfo* node);

public:
  // Whether every segment's catalog or membership overlay proves `term` absent,
  // so the term matches nothing and no segment need be opened for it. False
  // when no segment has a membership overlay: the term's own lookup then
  // applies the catalog bounds.
  bool termAbsentEverywhere(CachedFieldInfo& field, std::string_view term) {
    if (std::ranges::none_of(reader.segments(), &IndexReader::Segment::hasTermMembership)) return false;
    // The answers are kept on the term's entry, which resolves later as usual.
    auto iter = field.termInfos.find(term);
    if (iter == field.termInfos.end()) {
      iter = field.termInfos.try_emplace(ownKey(term)).first;
      iter->second.unresolved = true;
    }
    auto* node = &iter->second;
    for (size_t i = 0; i < numSegments(); ++i) {
      if (!termAbsent(field, i, term, node)) return false;
    }
    return true;
  }

  bool hasLivePosting(const IndexReader::Segment& segment, const DecodedFieldRecord& field,
                      TermsEnum& terms, int32_t deletes);

  // A shared staged bind can retain request-pool allocations for sibling weights.
  // Callers must not rewind the request pool across any staged bind.
  CachedTermInfo* getCachedTerminfo(CachedFieldInfo& cachedFieldInfo, std::string_view term,
      uint8_t products, const SegmentSet& segments = {}, TermReadUse* root = nullptr, bool canWait = false
#ifndef NDEBUG
      , const VerifiedRead* declaration = nullptr
#endif
      ) {
    if (cachedFieldInfo.staged()) return bindStaged(cachedFieldInfo, term, products, segments, root, canWait
#ifndef NDEBUG
                                                  , declaration
#endif
                                                  );
    if (root && root->use.awaitingFacts) root->needsCatalog = true;
    // Direct states bind every physical stream for free, so every product/mask upgrade is already covered.
    auto [iter, inserted] = cachedFieldInfo.termInfos.try_emplace(term);
    CachedTermInfo& result = iter->second;
    if (!inserted && !result.unresolved) {
      return result.postingsStates ? &result : nullptr;
    }

    try {
      auto numSegs = numSegments();
      // Keep the term node and dictionary cursors below the savepoint. Only
      // the temporary postings data is rewound when the term is absent.
      for (size_t i = 0; i < numSegs; i++) {
        if (!termAbsent(cachedFieldInfo, i, term, &result)) getTermsEnum(cachedFieldInfo, i);
      }
      auto savepoint = pool.getSavePoint();
      bool found = false;
      auto postingsStates = pool.make_span<const TermsEnum::PostingsState*>(numSegs);
      for (size_t i = 0; i < numSegs; ++i) {
        // Statistics cover the whole view. Only a proof about this term's
        // absence can skip a segment, regardless of the root's other predicates.
        auto* termsEnum = cachedFieldInfo.termsEnums[i];
        if (!termsEnum || termAbsent(cachedFieldInfo, i, term, &result) || !termsEnum->seek(term)) {
          postingsStates[i] = nullptr;
          continue;
        }
        found = true;
        auto* state = pool.make<TermsEnum::PostingsState>(termsEnum->postingsState());
        postingsStates[i] = state;
        result.termStats.docFreq += state->docFreq;
        result.termStats.totalTermFreq += state->totalTermFreq;
      }

      result.unresolved = false;
      if (!found) {
        pool.rewind(savepoint);
        return nullptr;
      }
      result.postingsStates = postingsStates.data();
      result.positionsStates = result.metadataStates = result.postingsStates;
      return &result;
    } catch (...) {
      if (!result.cold || !result.cold->requested) cachedFieldInfo.termInfos.erase(iter);
      else result.termStats = {};
      throw;
    }
  }

  bool lookupTermStats(CachedFieldInfo& cachedFieldInfo, std::string_view term, Similarity::TermStats& result) {
    if (cachedFieldInfo.staged()) {
      auto* info = bindStaged(cachedFieldInfo, term, TERM_STATS, SegmentSet::empty());
      result = info ? info->termStats : Similarity::TermStats{};
      return info != nullptr;
    }
    result = {};
    bool found = false;
    for (int i = 0; i < (int)numSegments(); ++i) {
      if (termAbsent(cachedFieldInfo, (size_t)i, term)) continue;
      auto* termsEnum = getTermsEnum(cachedFieldInfo, (size_t)i);
      if (!termsEnum || !termsEnum->seek(term)) continue;
      found = true;
      result.docFreq += termsEnum->docFreq();
      result.totalTermFreq += termsEnum->totalTermFreq();
    }
    return found;
  }

  void bindFieldNorms(CachedFieldInfo& field, SegmentSet segments = {});
  // Holds the routing data and every term block of a staged field in the
  // bound scope, so a dictionary scan in these segments reads nothing more.
  void bindDictionaries(CachedFieldInfo& field, SegmentSet segments = {});
  DictionaryBindings bindDictionaryScan(CachedFieldInfo& field, DictionaryScan scan);
  TermInterval retainDictionaryInterval(TermInterval interval);

  bool lookupTermStats(std::string_view field, std::string_view term, Similarity::TermStats& result) {
    CachedFieldInfo* cachedFieldInfo = getCachedFieldInfo(field);
    if (cachedFieldInfo == nullptr) {
      result = {};
      return false;
    }
    return lookupTermStats(*cachedFieldInfo, term, result);
  }
};

} // namespace luxir
