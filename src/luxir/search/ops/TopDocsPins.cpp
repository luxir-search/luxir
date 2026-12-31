// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TopDocsPins.h"

#include <format>
#include <numeric>
#include <ranges>
#include <unordered_set>

#include "luxir/reader/DocsEnum.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/search/SearchRequest.h"
#include "TopDocsReq.h"
#include "luxir/util/ApiError.h"

namespace luxir {
namespace {

struct PinGroupHash {
  size_t operator()(const CollapseKey* key) const { return CollapseKeyHash{}(*key); }
};
struct PinGroupEqual {
  bool operator()(const CollapseKey* a, const CollapseKey* b) const { return *a == *b; }
};

} // namespace

TopDocsPins::TopDocsPins(SearchRequest& req, std::string_view list, std::span<const api::Pin> pins,
                         TermPolicy policy)
    : written(pins), retainedMemory(req.memoryTracker, "pin IDs", "result list"),
      terms(&retainedMemory), located(&retainedMemory) {
  terms.reserve(pins.size());
  RequestMemResource scratchMemory(req.memoryTracker, "pin validation", "result list");
  std::pmr::unordered_set<std::string_view> ids(&scratchMemory);
  std::pmr::unordered_set<int64_t> places(&scratchMemory);
  PackedTerm::TermBuffer scratch;
  for (size_t i = 0; i < pins.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    const auto& pin = pins[i];
    auto fail = [&](std::string_view why) {
      throw RequestError(std::format("top_docs '{}': pin {} ('{}'): {}", list, i + 1, pin.id, why));
    };
    if (pin.id.empty()) fail("id must not be empty");
    auto term = PackedTerm::fitTerm(policy, pin.id, scratch);
    if (!term) fail(std::format("id is {} bytes; maximum is {}", pin.id.size(), PackedTerm::MAX_LEN));
    if (!ids.insert(terms.emplace_back(*term)).second) fail("duplicate id");
    if (pin.at) {
      if (*pin.at < 1) fail("at must be at least 1");
      if (!places.insert(*pin.at).second) fail("duplicate place");
    }
    if (pin.ignore < api::Pin::Ignore::NONE || pin.ignore > api::Pin::Ignore::FILTERS)
      fail("ignore must be 'selections' or 'filters'");
  }
}

int64_t TopDocsPins::rankingDepth(std::span<const api::Pin> pins, int64_t pageEnd, int64_t maxDoc) {
  if (pageEnd == 0 || pageEnd == maxDoc) return pageEnd;
  int64_t depth = pageEnd;
  for (const auto& pin : pins) {
    if (pin.at && *pin.at > pageEnd && ++depth == maxDoc) break;
  }
  return depth;
}

TopDocsPins* TopDocsPinPlans::get(SearchRequest& req, const api::TopDocs& list, std::string_view name) {
  auto found = std::ranges::find(lists, &list, [](const auto& entry) { return entry.first; });
  if (found != lists.end()) return found->second;
  auto* type = req.schema->getFieldTypePtr("id");
  auto* plan = arenaCreate<TopDocsPins>(req.arena, req, name, list.pins, type ? type->longTerms : TermPolicy::REJECT);
  lists.emplace_back(&list, plan);
  return plan;
}

void TopDocsPins::resolve(SearchRequest& req, IndexReader& reader) {
  if (resolved) return;
  resolved = true;

  // Seek the ids in term order within each segment. Indexing has already
  // encoded ids as exact terms.
  RequestMemResource memory(req.memoryTracker, "pin ID lookup", "result list");
  std::pmr::vector<size_t> order(written.size(), &memory);
  std::iota(order.begin(), order.end(), 0);
  std::ranges::sort(order, {}, [&](size_t i) -> const auto& { return terms[i]; });
  std::pmr::vector<std::optional<segdoc>> docs(written.size(), &memory);
  auto fields = reader.field("id");
  for (auto& segment : reader.segments()) {
    req.control.check();
    auto* field = fields.at(segment);
    if (!field || !field->terms()) continue;
    auto pool = MemPool::threadLocalPoolGuard();
    TermsEnum dictionary(pool.pool(), segment.postingsReader(), *field);
    auto* live = segment.liveDocSet();
    for (size_t i : order) {
      req.control.check();
      if (docs[i] || !dictionary.seekForward(terms[i])) continue;
      DocsOnlyEnum postings(dictionary);
      for (int32_t doc = postings.next(); doc != DocsEnumMeta::END; doc = postings.next()) {
        if (!live || live->get(doc)) {
          docs[i] = segdoc(segment.ord, doc);
          break;
        }
      }
    }
  }

  std::pmr::unordered_set<int64_t> documents(&memory);
  for (size_t i = 0; i < written.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    // Missing and deleted pins keep the default UNAVAILABLE outcome.
    if (docs[i] && documents.insert(std::bit_cast<int64_t>(*docs[i])).second) {
      located.push_back({*docs[i], i});
    }
  }
  std::ranges::sort(located, {}, &Located::doc);
}

std::span<const TopDocsPins::Located> TopDocsPins::inSegment(int32_t segment) const {
  auto first = std::ranges::lower_bound(located, segment, {}, [](const auto& pin) { return pin.doc.segment(); });
  auto rest = std::span(first, located.end());
  auto end = std::ranges::find_if(rest, [&](const auto& pin) { return pin.doc.segment() != segment; });
  return rest.first((size_t)(end - rest.begin()));
}

DomainHandle TopDocsPins::include(int32_t segment, int32_t maxDoc, DomainHandle organic,
                                  std::span<const Hit> hits) const {
  auto* docs = organic.get();
  if (!docs) return organic;
  DocSetProbe seen(docs);
  std::optional<DocSetBuilder> builder;
  for (const auto& pin : inSegment(segment)) {
    if (!hits[pin.index].eligible() || seen.get(pin.doc.docId())) continue;
    if (!builder) builder.emplace(maxDoc);
    builder->add(pin.doc.docId());
  }
  if (!builder) return organic;
  auto extra = builder->build();
  DocSet* sets[] = {docs, extra.get()};
  return DomainHandle(DocSet::union_(sets)).scopedLike(organic);
}

TopDocsPins::Counts TopDocsPins::additions(std::span<const Hit> hits) {
  Counts result;
  for (const auto& hit : hits) {
    if (!hit.eligible() || hit.organicMatch()) continue;
    ++result.added;
    result.complete += hit.complete;
  }
  return result;
}

TopDocsPins::Row TopDocsPins::Splice::row(size_t rank, std::function_ref<Row(size_t)> organicRow) const {
  assert(rank < length);
  auto piece = std::ranges::upper_bound(pieces, rank, {}, &Piece::end);
  if (piece->pin) return *piece->pin;
  size_t start = piece == pieces.begin() ? 0 : (piece - 1)->end;
  return organicRow(piece->organic + rank - start);
}

std::pmr::map<uint64_t, size_t> TopDocsPins::place(std::span<const Hit> hits, SearchRequest& req,
                                                 std::pmr::memory_resource& memory) const {
  std::pmr::map<uint64_t, size_t> placed(&memory);
  // Explicit places are unique. Fill the gaps in written order.
  for (size_t i = 0; i < written.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    if (hits[i].eligible() && written[i].at) placed.emplace((uint64_t)*written[i].at, i);
  }
  uint64_t free = 1;
  for (size_t i = 0; i < written.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    if (!hits[i].eligible() || written[i].at) continue;
    while (placed.contains(free)) ++free;
    placed.emplace(free++, i);
  }
  return placed;
}

void TopDocsPins::reportPlaces(const std::pmr::map<uint64_t, size_t>& placed,
                               std::span<api::PinResult> results) {
  if (results.empty()) return;
  for (const auto& [at, i] : placed) results[i].reserved = (int64_t)at;
}

std::span<api::PinResult> TopDocsPins::results(SearchRequest& req, std::span<const Hit> hits,
                                               bool reservedOnly) const {
  assert(written.size() == hits.size());
  std::span<const api::PinResult> storage;
  auto* values = api::build::allocArray(storage, hits.size(), req.lastResponse->mr);
  for (size_t i = 0; i < hits.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    values[i].id = written[i].id;
    values[i].dropped = hits[i].dropped;
  }
  std::span results(values, hits.size());
  if (reservedOnly && std::ranges::any_of(hits, &Hit::eligible)) {
    RequestMemResource memory(req.memoryTracker, "pin places", "result list");
    reportPlaces(place(hits, req, memory), results);
  }
  return results;
}

TopDocsPins::Splice* TopDocsPins::splice(
    SearchRequest& req, std::span<const Hit> hits, size_t organicSize, size_t pageEnd,
    std::function_ref<Row(size_t)> organicRow, std::span<api::PinResult> results,
    std::span<const CollapseKey> keys) const {
  assert(keys.empty() || keys.size() == hits.size());
  if (pageEnd == 0 || std::ranges::none_of(hits, &Hit::eligible)) return nullptr;
  auto* result = arenaCreate<Splice>(req.arena, req.memoryTracker);
  RequestMemResource memory(req.memoryTracker, "pin places", "result list");
  auto placed = place(hits, req, memory);
  reportPlaces(placed, results);
  std::pmr::unordered_set<int64_t> pinnedDocs(&memory);
  std::pmr::unordered_set<const CollapseKey*, PinGroupHash, PinGroupEqual> pinnedGroups(&memory);
  std::pmr::vector<const Located*> ordered(written.size(), &memory);
  size_t examined = 0;
  for (const auto& pin : located) {
    if ((examined++ & 4095) == 0) req.control.check();
    ordered[pin.index] = &pin;
    if (!hits[pin.index].eligible()) continue;
    if (!keys.empty()) pinnedGroups.insert(&keys[pin.index]);
    else if (hits[pin.index].organicMatch()) {
      pinnedDocs.insert(std::bit_cast<int64_t>(pin.doc));
    }
  }

  auto pin = placed.begin();
  size_t next = 0;
  size_t work = 0;
  // A pin replaces at most one ranked row: its own, or the head of its group.
  size_t replacements = pinnedDocs.size() + pinnedGroups.size();
  auto replaced = [&](const Row& row) {
    if ((work++ & 4095) == 0) req.control.check();
    return row.key ? pinnedGroups.contains(row.key) : pinnedDocs.contains(std::bit_cast<int64_t>(row.doc));
  };
  bool extend = false;
  while (result->length < pageEnd) {
    if (replacements == 0 && next < organicSize) {
      size_t end = pin == placed.end() ? pageEnd : std::min<uint64_t>(pageEnd, pin->first - 1);
      size_t count = std::min(end - result->length, organicSize - next);
      if (count != 0) {
        result->length += count;
        if (extend) result->pieces.back().end = result->length;
        else result->pieces.push_back({result->length, next, {}});
        next += count;
        extend = true;
        continue;
      }
    }
    size_t before = next;
    while (replacements && next < organicSize && replaced(organicRow(next))) {
      ++next;
      --replacements;
    }
    if (pin != placed.end() && (pin->first == result->length + 1 || next == organicSize)) {
      req.control.check();
      size_t i = pin++->second;
      // The row emitter uses a present score for match-derived output even
      // on unscored lists. Eligibility and counts use the match flag.
      std::optional<float> score;
      if (hits[i].matches) score = hits[i].score.value_or(0.0f);
      result->pieces.push_back({++result->length, 0, Row{ordered[i]->doc, score, true,
                                                        keys.empty() ? nullptr : &keys[i]}});
      if (!results.empty()) {
        results[i].at = (int64_t)result->length;
        results[i].reserved.reset();
      }
      extend = false;
    } else if (next != organicSize) {
      ++result->length;
      if (extend && next == before) result->pieces.back().end = result->length;
      else result->pieces.push_back({result->length, next, {}});
      ++next;
      extend = true;
    } else break;
  }
  if (SkipStats::enabled) SkipStats::pinSpliceProbes += (int64_t)work;
  return result;
}

void TopDocsReq::selectPinGroupHeads(std::span<TopDocsPins::Hit> pinHits,
                                    std::span<CollapseKey> pinKeys, size_t& keyBytes) {
  assert(collapse && pins && pinHits.size() == pinKeys.size());
  CollapseKeyReader reader(*collapse);
  int32_t segment = -1;
  for (const auto& pin : pins->resolvedPins()) {
    req.control.check();
    if (!pinHits[pin.index].eligible()) continue;
    if (segment != pin.doc.segment()) {
      segment = pin.doc.segment();
      reader.setSegment(segment);
    }
    if (auto* key = reader.read(segment, pin.doc.docId())) {
      auto& copy = pinKeys[pin.index];
      copy = *key;
      size_t bytes = copy.ramBytesUsed();
      if (bytes) {
        req.memoryTracker.charge(bytes, "result list", "pin group key components");
        keyBytes += bytes;
      }
    } else pinHits[pin.index].dropped = TopDocsPins::DropReason::GROUP;
  }
  RequestMemResource memory(req.memoryTracker, "pin group heads", "result list");
  std::pmr::unordered_set<const CollapseKey*, PinGroupHash, PinGroupEqual> leaders(&memory);
  for (size_t i = 0; i < pinHits.size(); ++i) {
    if ((i & 4095) == 0) req.control.check();
    if (!pinHits[i].eligible()) continue;
    if (!leaders.insert(&pinKeys[i]).second) pinHits[i].dropped = TopDocsPins::DropReason::GROUP;
  }
}

void TopDocsReq::CalcBase::countPinnedGroups(CollapseAdmission& groups, bool completeOnly) const {
  for (size_t i = 0; i < pinHits.size(); ++i) {
    if ((i & 4095) == 0) op.req.control.check();
    const auto& hit = pinHits[i];
    if (!hit.eligible() || (completeOnly && !hit.complete)) continue;
    const auto& key = pinKeys[i];
    // Singleton tallies have no identity set. Only the pin itself can have
    // contributed this key during organic collection.
    if (key.singleton && hit.organicMatch()) continue;
    groups.count(key);
  }
}

void TopDocsReq::CalcBase::preparePinEligibility(IndexReader::Segment& segment,
                                                const DomainHandle& input) {
  thisOp().checkPinEligibility(segment, input, pinHits, preparedFilterSources);
}

void TopDocsReq::checkPinEligibility(IndexReader::Segment& segment, const DomainHandle& input,
                                    std::span<TopDocsPins::Hit> pinHits,
                                    std::span<const QueryPrep::PreparedSource> prepared) {
  auto located = pins->inSegment(segment.ord);
  if (located.empty()) return;
  auto* incoming = input.get(segment);
  DocSetProbe accepts(incoming);
  bool any = false;
  for (const auto& pin : located) {
    req.control.check();
    auto& hit = pinHits[pin.index];
    hit.passesFilters = accepts.get(pin.doc.docId());
    hit.dropped = hit.passesFilters ? TopDocsPins::DropReason::NONE : TopDocsPins::DropReason::UNAVAILABLE;
    any |= hit.passesFilters;
  }
  if (!any || filters.empty()) return;
  FilterCache::UseRegistry::SegmentScope cacheTiming(*planning.filterUses, (size_t)segment.ord);
  auto pool = MemPool::threadLocalPoolGuard();
  RequestMemResource memory(req.memoryTracker, "pin eligibility", "result list");
  std::pmr::vector<uint8_t> passed(located.size(), &memory);
  size_t source = 0;
  for (size_t i = 0; i < filters.size(); ++i) {
    req.control.check();
    std::ranges::fill(passed, 0);
    for (size_t end = source + filters[i].sourceCount(); source < end; ++source) {
      auto rewind = pool.pool().rewindScopeGuard();
      auto& membership = prepared.empty() ? *pinFilterWeights()[source] : prepared[source].segmentSource();
      auto* supplier = membership.scorerSupplier(pool.pool(), segment);
      if (!supplier) continue;
      DocSet* exact = supplier->exactDocSet();
      DocSetProbe contains(exact);
      auto* scorer = exact ? nullptr : CalcBase::buildPullScorer(pool.pool(), *supplier, (int64_t)located.size());
      for (size_t j = 0; j < located.size(); ++j) {
        if ((j & 4095) == 0) req.control.check();
        const auto& pin = located[j];
        if (passed[j] || !pinHits[pin.index].eligible()) continue;
        int32_t doc = pin.doc.docId();
        passed[j] = exact ? contains.get(doc) : scorer && scorer->advanceWindow(doc, doc + 1) == doc;
      }
    }
    for (size_t j = 0; j < located.size(); ++j) {
      if ((j & 4095) == 0) req.control.check();
      const auto& pin = located[j];
      auto& hit = pinHits[pin.index];
      if (!hit.eligible() || passed[j]) continue;
      hit.passesFilters = false;
      const auto& spec = pins->pins()[pin.index];
      if (spec.ignore == api::Pin::Ignore::FILTERS
          || (spec.ignore == api::Pin::Ignore::SELECTIONS && filters[i].selection)) continue;
      hit.dropped = filters[i].selection ? TopDocsPins::DropReason::SELECTION : TopDocsPins::DropReason::FILTER;
    }
  }
}

bool TopDocsReq::CalcBase::probePins(IndexReader::Segment& segment) {
  auto& op = thisOp();
  auto located = op.pins->inSegment(segment.ord);
  size_t probed = 0;
  if (std::ranges::none_of(located, [&](const auto& pin) {
        if ((probed++ & 4095) == 0) op.req.control.check();
        return pinHits[pin.index].eligible();
      })) return false;
  FilterCache::UseRegistry::SegmentScope cacheTiming(*op.planning.filterUses, (size_t)segment.ord);
  auto pool = MemPool::threadLocalPoolGuard();
  auto* supplier = mainScorerSupplier(pool.pool(), segment);
  auto* members = supplier ? buildPullScorer(pool.pool(), *supplier, (int64_t)located.size()) : nullptr;
  if (!members) return true;
  Query::Scorer* scores = nullptr;
  TypoQuery::Scorer* words = nullptr;
  bool needComplete = op.wordsWeight && op.reportCount;
  probed = 0;
  for (const auto& pin : located) {
    if ((probed++ & 4095) == 0) op.req.control.check();
    auto& hit = pinHits[pin.index];
    if (!hit.eligible()) continue;
    int32_t doc = pin.doc.docId();
    // Verifies this document only, where advance() goes on to the next match.
    // That leaves no score behind: a second scorer visits the pins that match.
    if (members->advanceWindow(doc, doc + 1) != doc) continue;
    hit.matches = true;
    if (op.requestNeedsScores) {
      if (!scores) {
        scores = buildPullScorer(pool.pool(), *mainScorerSupplier(pool.pool(), segment), (int64_t)located.size());
      }
      [[maybe_unused]] int32_t at = scores->advance(doc);
      assert(at == doc);
      hit.score = scores->score();
    }
    if (!hit.passesFilters && needComplete) {
      if (!words) words = (TypoQuery::Scorer*)op.wordsWeight->createScorer(pool.pool(), segment);
      needComplete = words != nullptr;
      if (words && (words->docId() < doc ? words->advance(doc) : words->docId()) == doc) {
        hit.complete = words->lacks() == 0;
      }
    }
  }
  return true;
}

DomainHandle TopDocsReq::CalcBase::withPins(IndexReader::Segment& segment, DomainHandle organic) {
  auto& op = thisOp();
  auto* before = organic.get();
  auto result = op.pins->include(segment.ord, segment.maxDoc(), std::move(organic), pinHits);
  if (result.get() != before) {
    result = DomainVariantPlan::account(std::move(result), op.req.memoryTracker, "pinned domain");
  }
  return result;
}

} // namespace luxir
