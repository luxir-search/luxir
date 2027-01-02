// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "TermFactsCache.h"
#include "SegmentMask.h"
#include "luxir/schema/GeneratedFieldName.h"
#include <algorithm>
#include <stdexcept>
#include <utility>
#include "TermQuery.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/ApiError.h"

namespace luxir {
bool TermFactsCache::hasLivePosting(const IndexReader::Segment& segment, const DecodedFieldRecord& field,
                                   TermsEnum& terms, int32_t deletes) {
  int32_t count = terms.docFreq();
  if (count > deletes) return true;
  if (deletes == segment.maxDoc()) return false;
  auto key = std::pair(&field, terms.ord());
  auto known = livePostingWitnesses.find(key);
  if (known != livePostingWitnesses.end()) return known->second;
  const auto& live = *segment.liveDocSet();
  std::optional<ReadScope> loan;
  DocsOnlyEnum docs(terms.singleDocsState(loan));
  int32_t examined = 0;
  for (int32_t doc; (doc = docs.nextDoc()) != PostingsReader::END;) {
    if (live.get(doc)) {
      livePostingWitnesses.emplace(key, true);
      return true;
    }
    if ((++examined & 4095) == 0) pollReadRequest();
  }
  livePostingWitnesses.emplace(key, false);
  return false;
}

namespace {

bool cachedParts(PostingsReader& reader, const DecodedFieldRecord& field) {
  auto* terms = field.terms();
  auto cached = [&](field_parts::Slice part) {
    return part.bytes && !ReadAdvice::isDirect(*reader.core().getFile(part.location.filenum()));
  };
  if (terms) {
    if (cached(terms->dictionaryBlocks())) return true;
    for (const auto& run : terms->runs) if (cached(run.docs) || cached(run.positions)) return true;
  }
  if (auto* norms = field.norms(); norms && (cached(field_parts::normsValues(*norms, reader.maxDoc(), field.docsWithField))
      || (field.docsWithField != reader.maxDoc() && cached(field.docsBitmap())))) return true;
  if (auto* column = field.numberColumn(); column && cached(column->blocks())) return true;
  // An exists query reads a sparse field's docs bitmap, whatever else it holds.
  if (field.docsWithField != reader.maxDoc() && cached(field.docsBitmap())) return true;
  return false;
}

} // namespace

void CachedTermInfo::checkAbsent(size_t segment, DocsEnumTier tier) const {
  if (cold && !cold->segments.empty() && cold->segments[segment].status != SegmentStatus::Status::ABSENT) {
    throw ApiError(ErrorKind::INTERNAL, "unbound_term_stream", tier == DocsEnumTier::POSITIONS
        ? "term positions consumed before binding" : "term docs consumed before binding");
  }
}

bool TermFactsCache::hasCachedParts(const CachedFieldInfo& field) {
  for (size_t i = 0; i < numSegments(); ++i) {
    if (auto* info = field.segInfos.at(i); info && cachedParts(reader.segments()[i].postingsReader(), *info)) return true;
  }
  return false;
}

CachedFieldInfo* TermFactsCache::commonGramFacts(const CachedFieldInfo& parent, bool residentOnly) {
  if (!parent.segInfos.hasCommonGrams()) return nullptr;
  auto name = commonGramName(parent.segInfos.name());
  if (residentOnly) {
    auto it = fieldInfoMap.find(name);
    return it != fieldInfoMap.end() && !it->second.unresolved() && it->second.segInfos.exists()
        ? &it->second : nullptr;
  }
  auto segments = reader.field(name);
  return segments.exists() ? getCachedFieldInfo(segments.name()) : nullptr;
}

CommonGramLookup TermFactsCache::lookupCommonGramPair(CachedFieldInfo& field,
    std::string_view first, const CachedTermInfo& firstFacts,
    std::string_view second, const CachedTermInfo& secondFacts, SegmentSet consumers, bool residentOnly) {
  using Grams = field_parts::CommonGrams;
  if (!Grams::eligible(first) || !Grams::eligible(second)) return {};
  auto covered = SegmentSet::select(RetainedWords{*this}, numSegments(), [&](size_t i) {
    if (!(i % 256)) checkpoint();
    if (!consumers.test(i)) return false;
    auto* record = field.segInfos.at(i);
    auto* part = record ? record->commonGrams() : nullptr;
    if (!part) return false;
    auto* left = firstFacts.statsState(i);
    auto* right = secondFacts.statsState(i);
    return left && right && Grams::covers(part, left->totalTermFreq, first)
        && Grams::covers(part, right->totalTermFreq, second);
  });
  if (covered.none()) return {};
  char buffer[PackedTerm::MAX_BYTES];
  auto key = (std::string_view)Grams::key(buffer, first, second);
  auto found = field.termInfos.find(key);
  if (residentOnly && (found == field.termInfos.end() || found->second.unresolved)) return {};
  if (found != field.termInfos.end()) {
    key = found->first;
  } else {
    auto* owned = allocRetained(key.size(), alignof(char), "common gram key");
    std::memcpy(owned, key.data(), key.size());
    key = {owned, key.size()};
  }
  // A direct query on the pair field can have declared the pair without looking it up yet.
  if (!field.staged()) return {covered, getCachedTerminfo(field, key, TERM_STATS), &field, key};
  auto [node, inserted] = field.termInfos.try_emplace(key);
  if (inserted) node->second.unresolved = true;
  return {covered, &node->second, &field, key};
}

TermFactsCache::~TermFactsCache() {
  if (retainedBytes) memoryTracker->release(retainedBytes);
}

char* TermFactsCache::allocRetained(size_t bytes, size_t alignment, std::string_view detail) {
  if (!memoryTracker) return pool.alloc(bytes, alignment);
  memoryTracker->charge(bytes, "term reads", detail);
  try {
    auto* result = pool.alloc(bytes, alignment);
    retainedBytes += bytes;
    return result;
  } catch (...) {
    memoryTracker->release(bytes);
    throw;
  }
}

void TermFactsCache::publishWindow(const Query& owner, size_t segment, std::vector<int32_t> docs) {
  auto entry = std::ranges::find(windowed, &owner, &Windowed::owner);
  if (entry == windowed.end()) {
    auto slots = std::span((DocSet**)allocRetained(numSegments() * sizeof(DocSet*), alignof(DocSet*), "windowed docs"),
                           numSegments());
    std::ranges::fill(slots, nullptr);
    entry = windowed.insert(windowed.end(), {&owner, slots});
  }
  if (entry->docs[segment]) throw std::logic_error("segment windowed twice");
  size_t bytes = ArrDocSet::ramBytesForCapacity(docs.capacity());
  if (memoryTracker) memoryTracker->charge(bytes, "term reads", "windowed docs");
  try {
    windowSets.push_back(std::make_unique<ArrDocSet>(std::move(docs)));
  } catch (...) {
    if (memoryTracker) memoryTracker->release(bytes);
    throw;
  }
  if (memoryTracker) retainedBytes += bytes;
  entry->docs[segment] = windowSets.back().get();
}

const CachedTermInfo::SegmentStatus* TermFactsCache::exactFacts(
    size_t segment, std::string_view field, std::string_view term) const {
  auto f = fieldInfoMap.find(field);
  if (f == fieldInfoMap.end()) return nullptr;
  auto t = f->second.termInfos.find(term);
  if (t == f->second.termInfos.end() || !t->second.cold || t->second.cold->segments.empty()) return nullptr;
  return &t->second.cold->segments[segment];
}

[[gnu::always_inline]] inline void TermFactsCache::bindKnown(
    CachedFieldInfo& field, std::string_view key, CachedTermInfo& term, uint8_t products, SegmentSet segments) {
  for (;;) {
    if (!term.unresolved && (!term.termStats.docFreq || !(products & (TERM_DOCS | TERM_POSITIONS | FIELD_NORMS))
        || segments.none() || (term.cold->requestedReady && term.cold->requested->covers(products, segments)))) return;
    auto* scope = currentReadScope();
    if (!scope) throw std::logic_error("cached exact lookup requires a bound ReadScope");
    if (TermReadResolver::bindTerm(*scope, *this, field, key, term, products, segments)
        == TermReadResolver::BindResult::Done) return;
    auto onMiss = std::exchange(batch->onMiss, nullptr);
    extendDemand(term.coldState(pool), products, segments);
    onMiss(batch->owner, {*this, field, &term, segments});
  }
}

CachedTermInfo* TermFactsCache::bindStaged(CachedFieldInfo& field, std::string_view term, uint8_t products,
                                         SegmentSet segments, TermReadUse* root, bool canWait
#ifndef NDEBUG
                                         , const VerifiedRead* declaration
#endif
                                         ) {
  assert(!batch || !batch->projecting);
  checkpoint();
  auto iter = field.termInfos.find(term);
  if (iter == field.termInfos.end()) {
    iter = field.termInfos.try_emplace(ownKey(term)).first;
    iter->second.unresolved = true;
  }
  // Projection can rehash termInfos. The node and its owned key stay valid.
  auto& info = iter->second;
  auto key = iter->first;
  const SegmentUse* use = canWait && root && root->defer && !root->independent ? &root->use : nullptr;
  bool collect = use && root->collectsSettledProducts();
  bool defer = use && (!use->settled() || collect);
  // Eager binds keep their entry view across a handoff. A deferred bind takes the final view.
  auto entry = use && !defer ? use->consumers(pool) : segments;
#ifndef NDEBUG
  if (declaration && canWait && !defer && (!root || !root->independent)) declaration->checkProducts(products, entry);
#endif
  bindKnown(field, key, info, defer ? (uint8_t)TERM_STATS : products, entry);
  if (root && info.cold->hasAbsence) root->noteAbsence(*this, info);
  if (use && use->awaitingFacts) {
    if (root->collectRequiredTerms) {
      if (!info.cold->segments.empty() && info.cold->remaining == 0) ++root->completedTermFacts;
    } else {
      root->needsCatalog |= info.cold->hasNoPositions;
      root->phraseTermMissing |= info.termStats.docFreq == 0;
    }
  }
  if (products == TERM_STATS) return info.termStats.docFreq ? &info : nullptr;
  if (defer) {
    if (use->settled() && !collect) {
      auto effective = use->consumers(pool);
#ifndef NDEBUG
      if (declaration) declaration->checkProducts(products, effective);
#endif
      bindKnown(field, key, info, products, effective);
      return info.termStats.docFreq ? &info : nullptr;
    }
    bool supplied = info.cold->requestedReady && info.cold->requested->covers(products, segments);
#ifndef NDEBUG
    // The final use still has to be checked against its declaration.
    if (declaration) supplied = false;
#endif
    if (info.termStats.docFreq && !supplied) {
      root->add(pool, field, &info, key, products
#ifndef NDEBUG
                , declaration
#endif
                );
    }
  }
  return info.termStats.docFreq ? &info : nullptr;
}

void TermReadUse::noteAbsence(TermFactsCache& cache, CachedTermInfo& term) {
  for (auto* frame = this; frame; frame = frame->proofParent) {
    if (frame->use.ownProofFinal()) continue;
    // Repeated witnesses are harmless. Bound the linear term search to the inline case.
    auto& absences = frame->absences;
    if (absences.size() <= 4 && std::ranges::find(absences, &term) != absences.end()) continue;
    // One cache per planning space with private facts, so this list stays tiny.
    auto& caches = frame->witnessCaches;
    if (std::ranges::find(caches, &cache) == caches.end()) caches.push_back(&cache);
    absences.push_back(&term);
  }
}

void TermReadUse::noteChildProof(const SegmentMask& child) {
  if (!child.hasExactExclusions()) return;
  for (auto* frame = this; frame && !frame->independent; frame = frame->proofParent) {
    if (!frame->use.ownProofFinal()) frame->childProofs.push_back(&child);
  }
}

void TermFactsCache::bindFieldNorms(CachedFieldInfo& field, SegmentSet segments) {
  if (field.staged()) bindNorms(field, segments);
}

void TermFactsCache::bindProducts(TermReadUse& root) {
  if (root.products.empty() || (root.use.intrinsic && root.use.intrinsic->none())) return;
  assert(root.use.settled());
  auto* scope = currentReadScope();
  if (!scope) throw std::logic_error("cached products require a bound ReadScope");
  auto products = std::span(root.products.data(), root.products.size());
#ifndef NDEBUG
  for (const auto& product : products) {
    if (product.declaration) product.declaration->checkProducts(product.wanted, product.consumers(pool));
  }
#endif
  std::span<DocSet*> windows;
  const CachedTermInfo* lead = nullptr;
  if (auto* owner = root.windowOwner) {
    if (root.windowLead) lead = findTerm(root.windowLead->getField(), root.windowLead->getTerm());
    // Distinct terms only: a repeated term shares one product. Besides them, a scored lead's field norms.
    size_t terms = std::ranges::count_if(products, [](const StreamUse& product) { return product.term != nullptr; });
    bool normsOnly = std::ranges::all_of(products, [](const StreamUse& product) {
      return product.term || (product.wanted & ~TERM_STATS) == FIELD_NORMS;
    });
    if (terms == root.windowTerms && normsOnly && (lead || !root.windowLead)) {
      TermReadResolver::bindWindows(*scope, *this, products, *owner, lead);
      for (const auto& entry : windowed) {
        if (entry.owner == owner) windows = entry.docs;
      }
    }
  }
  if (windows.empty()) return bindReadBatch(products);
  for (auto& product : products) {
    auto segments = product.consumers(pool);
    if (product.term && product.term != lead && !windows.empty()) {
      segments = SegmentSet::select(pool, numSegments(), [&](size_t i) { return segments.test(i) && !windows[i]; });
    }
    if (product.term) bindKnown(*product.field, product.key, *product.term, product.wanted, segments);
    else bindNorms(*product.field, segments);
  }
}

void TermFactsCache::bindReadBatch(std::span<const StreamUse> products) {
  if (products.empty()) return;
  if (products.size() == 1) {
    const auto& first = products.front();
    auto segments = first.consumers(pool);
    if (first.term) bindKnown(*first.field, first.key, *first.term, first.wanted, segments);
    else bindNorms(*first.field, segments);
    return;
  }
  auto* scope = currentReadScope();
  if (!scope) throw std::logic_error("cached products require a bound ReadScope");
  products = products.subspan(TermReadResolver::tryProducts(*scope, *this, products));
  if (products.empty()) return;
  if (products.size() == 1) return bindReadBatch(products);
  const auto& first = products.front();
  while (TermReadResolver::bindTerm(*scope, *this, products) == TermReadResolver::BindResult::NeedsBatch) {
    // The shared first miss reads all of them, and not only the one that names it.
    for (const auto& product : products) {
      if (product.term) extendDemand(product.term->coldState(pool), product.wanted, product.consumers(pool));
      else extendDemand(product.field->coldState(pool), product.wanted, product.consumers(pool));
    }
    auto onMiss = std::exchange(batch->onMiss, nullptr);
    onMiss(batch->owner, {*this, *first.field, first.term, first.consumers(pool), first.wanted});
  }
}

void TermFactsCache::bindNorms(CachedFieldInfo& field, SegmentSet segments) {
  assert(!batch || !batch->projecting);
  checkpoint();
  if (segments.none() || (field.cold->requestedReady && field.cold->requested->covers(FIELD_NORMS, segments))) return;
  auto* scope = currentReadScope();
  if (!scope) throw std::logic_error("cached field norms require a bound ReadScope");
  if (TermReadResolver::bindNorms(*scope, *this, field, segments) == TermReadResolver::BindResult::NeedsBatch) {
    auto onMiss = std::exchange(batch->onMiss, nullptr);
    extendDemand(*field.cold, FIELD_NORMS, segments);
    onMiss(batch->owner, {*this, field, nullptr, segments, FIELD_NORMS});
    bindNorms(field, segments);
  }
}

void TermFactsCache::bindDictionaries(CachedFieldInfo& field, SegmentSet segments) {
  assert(!batch || !batch->projecting);
  // An unbound scope reads on demand: holding the dictionary first only saves rounds.
  auto* scope = currentReadScope();
  if (!field.staged() || segments.none() || !scope || TermReadResolver::disableDictionariesForTests) return;
  checkpoint();
  if (field.cold->requestedReady && field.cold->requested->covers(TERM_DICTIONARY, segments)) return;
  if (TermReadResolver::bindDictionaries(*scope, *this, field, segments) == TermReadResolver::BindResult::NeedsBatch) {
    auto onMiss = std::exchange(batch->onMiss, nullptr);
    extendDemand(*field.cold, TERM_DICTIONARY, segments);
    onMiss(batch->owner, {*this, field, nullptr, segments, TERM_DICTIONARY});
    bindDictionaries(field, segments);
  }
}

bool CachedFieldInfo::WindowOrder::operator()(std::optional<std::string_view> a,
                                               std::optional<std::string_view> b) const {
  skipCount(SkipStats::termScanIntervalComparisons);
  return a < b;
}

const TermsEnum::DictionaryView* CachedFieldInfo::DictionaryWindows::find(TermInterval interval) const {
  const auto* candidate = first;
  if (tree) {
    auto i = tree->upper_bound(interval.lower);
    candidate = i == tree->begin() ? nullptr : std::prev(i)->second;
  }
  if (!candidate) return nullptr;
  skipCount(SkipStats::termScanIntervalComparisons);
  return candidate->interval.covers(interval) ? candidate : nullptr;
}

TermInterval TermFactsCache::retainDictionaryInterval(TermInterval interval) {
  if (batch) {
    if (!batch->dictionaryKeyOwner) batch->dictionaryKeyOwner = this;
    if (batch->dictionaryKeyOwner != this) return batch->dictionaryKeyOwner->retainDictionaryInterval(interval);
  }
  auto intern = [&](std::optional<std::string_view> key) -> std::optional<std::string_view> {
    if (!key) return std::nullopt;
    if (key->empty()) return std::string_view();
    auto i = dictionaryKeys.lower_bound(*key);
    if (i != dictionaryKeys.end() && *i == *key) return *i;
    auto* bytes = allocRetained(key->size(), 1, "dictionary interval key");
    std::memcpy(bytes, key->data(), key->size());
    return *dictionaryKeys.emplace_hint(i, bytes, key->size());
  };
  return {intern(interval.lower), intern(interval.upper)};
}

void TermFactsCache::publishDictionaryWindow(CachedFieldInfo& field, size_t segment, TermsEnum::DictionaryView view) {
  if (field.dictionaryView(segment, {})) return;
  auto& windows = field.cold->dictionaryWindows;
  if (windows.empty()) windows = dictionaryArray<CachedFieldInfo::DictionaryWindows>();
  auto& index = windows[segment];
  CachedFieldInfo::WindowTree::iterator at;
  auto* candidate = index.first;
  bool sameLower = false;
  if (index.tree) {
    at = index.tree->lower_bound(view.interval.lower);
    sameLower = at != index.tree->end() && at->first == view.interval.lower;
    if (sameLower) candidate = at->second;
    else if (at != index.tree->begin()) candidate = std::prev(at)->second;
  }
  if (candidate) {
    skipCount(SkipStats::termScanIntervalComparisons);
    if (candidate->interval.covers(view.interval)) return;
  }
  view.interval = retainDictionaryInterval(view.interval);
  auto* saved = new (allocRetained(sizeof(view), alignof(decltype(view)), "dictionary window"))
      TermsEnum::DictionaryView(view);
  if (!index.tree) {
    if (index.first) skipCount(SkipStats::termScanIntervalComparisons);
    if (!index.first || view.interval.covers(index.first->interval)) {
      index.first = saved;
      return;
    }
    auto& tree = dictionaryIndexes.emplace_back();
    tree.emplace(index.first->interval.lower, index.first);
    tree.emplace(view.interval.lower, saved);
    index.tree = &tree;
    index.first = nullptr;
    return;
  }
  // With increasing lower bounds the surviving ends increase strictly.
  // Remove index entries only: an earlier scan may still hold their views.
  if (sameLower) at->second = saved;
  else at = index.tree->emplace_hint(at, view.interval.lower, saved);
  auto i = std::next(at);
  while (i != index.tree->end()) {
    skipCount(SkipStats::termScanIntervalComparisons);
    if (!view.interval.covers(i->second->interval)) break;
    i = index.tree->erase(i);
  }
}

DictionaryBindings TermFactsCache::bindDictionaryScan(CachedFieldInfo& field, DictionaryScan scan) {
  assert(!batch || !batch->projecting);
  assert(!scan.whole());
  auto* scope = currentReadScope();
  if (!field.staged() || scan.segments.none() || !scope || TermReadResolver::disableDictionariesForTests) return {};
  skipCount(SkipStats::termScanBindings);
  checkpoint();
  DictionaryBindings bindings;
  if (TermReadResolver::bindDictionaryScan(*scope, *this, field, scan, bindings) == TermReadResolver::BindResult::NeedsBatch) {
    auto onMiss = std::exchange(batch->onMiss, nullptr);
    onMiss(batch->owner, {*this, field, nullptr, scan.segments, 0, scan.interval, scan.automaton});
    TermReadResolver::bindDictionaryScan(*scope, *this, field, scan, bindings);
  }
  return bindings;
}

void TermFactsCache::publishDictionaryCover(CachedFieldInfo& field, size_t segment, const AutomatonQuery& automaton,
                                            std::span<const TermsEnum::DictionaryView> pieces) {
  if (field.dictionaryView(segment, {}, &automaton)) return;
  auto& indexes = field.cold->dictionaryCovers;
  if (indexes.empty()) indexes = dictionaryArray<CachedFieldInfo::CoverIndex*>();
  auto& index = indexes[segment];
  if (!index) index = &dictionaryCoverIndexes.emplace_back();
  using View = TermsEnum::DictionaryView;
  auto* storage = (View*)allocRetained((pieces.size() + 1) * sizeof(View), alignof(View), "dictionary cover");
  std::ranges::uninitialized_copy(pieces, std::span(storage + 1, pieces.size()));
  auto* view = new (storage) View{.pieces = {storage + 1, pieces.size()}};
  index->try_emplace(&automaton, view);
}

} // namespace luxir
