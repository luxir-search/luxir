// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "ListFront.h"

#include <boost/unordered/unordered_flat_map.hpp>
#include <boost/unordered/unordered_flat_set.hpp>
#include <format>

#include "TopDocsReq.h"
#include "luxir/query/TypoQuery.h"

namespace luxir {

// Whether a scorer has a document. They are asked for in ascending order.
static bool matches(Query::Scorer* scorer, int32_t doc) {
  return scorer != nullptr && (scorer->docId() < doc ? scorer->advance(doc) : scorer->docId()) == doc;
}

int64_t ListFront::found() const {
  return hits->withScoreArm([&](auto arm) -> int64_t {
    auto& collector = *(hits.get()->*arm);
    if constexpr (requires { collector.groups->seenKeys; }) return collector.groups->totalGroups();
    else return collector.totalHits();
  });
}

// The list has as many rows as the page. At most as many of them as stand in front are
// left out, so the others fill what remains.
ListFront::Rows& ListFront::pageOf(MergeableCollector& list, int64_t end) {
  hits->withScoreArm([&](auto arm) {
    auto& complete = *(hits.get()->*arm);
    auto& all = *(list.*arm);
    constexpr bool grouped = requires { all.groups->keyAt(0); };
    boost::unordered_flat_set<int64_t> docs;
    boost::unordered_flat_map<CollapseKey, size_t, CollapseKeyHash> groups;
    page.rows.clear();
    page.groups.reset();
    page.hits = all.totalHits();
    if constexpr (grouped) {
      page.groups = std::make_unique<Rows::Groups>();
      page.groups->total = all.groups->totalGroups();
    }
    auto add = [&](const auto& collector, const auto& hit) {
      docs.insert(std::bit_cast<int64_t>(hit.doc));
      if constexpr (grouped) {
        const CollapseKey& key = collector.groups->keyAt((size_t)hit.slot);
        groups[key]++;
        page.groups->keys.push_back(key);
      }
      page.rows.push_back({hit.score, hit.doc, page.rows.size()});
    };
    auto isFull = [&] { return (int64_t)page.rows.size() >= end; };
    for (const auto& hit : complete.sort()) {
      if (isFull()) return;
      if (!line || isBefore(*line, {hit.score, hit.doc, 0})) break;
      add(complete, hit);
    }
    for (const auto& hit : all.sort()) {
      if (isFull()) return;
      if (docs.contains(std::bit_cast<int64_t>(hit.doc))) continue;
      if constexpr (grouped) {
        auto same = groups.find(all.groups->keyAt((size_t)hit.slot));
        if (same != groups.end() && same->second >= all.groups->perKey()) continue;
      }
      add(all, hit);
    }
  });
  return page;
}

DomainHandle TopDocsReq::CalcBase::withFilters(IndexReader::Segment& segment, DomainHandle domain) {
  auto& op = thisOp();
  if (op.filterWeights.empty()) return domain;
  std::vector<DomainHandle> parts{std::move(domain)};
  for (size_t i = 0; i < op.filterWeights.size(); i++) {
    parts.push_back(QueryPrep::materializeEffectiveFilter(*op.filterWeights[i], op.filterUses[i], *op.view, segment, nullptr));
  }
  return memberReplay ? memberReplay->compose(std::move(parts), op.domainVariants.estimatedSetBytes(segment.maxDoc()))
                      : DomainVariantPlan::compose(std::move(parts));
}

int64_t TopDocsReq::CalcBase::collectFront(MemPool& pool, int32_t segnum, DocSet* eligible, FrontPass pass, std::optional<float> floor) {
  auto& op = thisOp();
  auto& segment = op.view->segments()[(size_t)segnum];
  auto guard = pool.rewindScopeGuard();
  auto* words = (TypoQuery::Scorer*)op.wordsWeight->createScorer(pool, segment);
  auto* supplier = words != nullptr ? mainScorerSupplier(pool, segment) : nullptr;
  if (supplier == nullptr) return 0;
  auto context = supplier->makePlanContext(Query::Demand::fromLeadCost(std::numeric_limits<int64_t>::max()));
  context.passesLacking = true;
  auto* scorer = supplier->resolve(pool, context)->build(pool);
  if (scorer == nullptr) return 0;
  words->onlyComplete();
  if (floor) scorer->setMinCompetitiveScore(*floor);
  int64_t count = 0;
  // With a floor the scorer passes over most documents, and else the words are cheaper.
  Query::Scorer& lead = floor ? *scorer : *words;
  Query::Scorer& other = floor ? *words : *scorer;
  auto forEach = [&](auto&& fn) {
    DocSetProbe accepts(eligible);
    for (int32_t doc = lead.next(); doc != PostingsReader::END;) {
      int32_t match = other.docId() < doc ? other.advance(doc) : other.docId();
      if (match == PostingsReader::END) break;
      if (match > doc) {
        doc = lead.advance(match);
        continue;
      }
      if (accepts.get(doc)) {
        count++;
        fn(doc);
      }
      doc = lead.next();
    }
  };
  if (pass == FrontPass::COUNT) {
    forEach([](int32_t) {});
    return count;
  }
  std::unique_ptr<ListFront> data(front->obtain());
  data->hits->withScoreArm([&](auto arm) {
    auto& collector = *(data->hits.get()->*arm);
    using Collector = std::decay_t<decltype(collector)>;
    bool scored = collector.topCount > 0;
    // With a floor the line is known.
    auto* source = scored && !floor ? op.step->firstSource : nullptr;
    auto release = scope_guard([&]() noexcept { if (source) source->releaseSegmentState(segment); });
    auto* firstSupplier = source ? source->scorerSupplier(pool, segment) : nullptr;
    auto* first = firstSupplier ? buildPullScorer(pool, *firstSupplier) : nullptr;
    if constexpr (Collector::isCollapsed) collector.setSegment(segnum);
    forEach([&](int32_t doc) {
      float score = scored ? scorer->score() : 0.0f;
      if (SkipStats::enabled) SkipStats::typoFrontDocsScored += scored;
      collector.collect(segnum, doc, score);
      bool guarded = first != nullptr && data->isBehind(score, segdoc(segnum, doc));
      // The list may leave out a document without a group.
      if constexpr (Collector::isCollapsed) guarded = guarded && collector.groups->read(segnum, doc) != nullptr;
      if (guarded && matches(first, doc)) data->addGuarded(score, segdoc(segnum, doc));
      if (floor) scorer->setMinCompetitiveScore(std::max(*floor, collector.minCompetitiveScoreForNextDoc(segnum, doc)));
    });
  });
  front->release(data.release());
  return count;
}

void TopDocsReq::CalcBase::collectFrontTo(float line) {
  auto& op = thisOp();
  assert(structural == nullptr);  // Only a list at the root has steps.
  for (auto& segment : op.view->segments()) {
    size_t ord = (size_t)segment.ord;
    auto release = scope_guard([&]() noexcept { releaseOwnState(segment); });
    auto poolGuard = MemPool::threadLocalPoolGuard();
    FilterCache::UseRegistry::SegmentScope cacheTiming(*op.planning.filterUses, ord);
    std::shared_ptr<DomainVariantPlan::Reservation> reservation;
    DomainHandle domain;
    if (!op.domainVariants.empty()) {
      const DomainHandle& input = requiresWholeIndexPrepare ? inputDomains[ord] : frontInput[ord];
      reservation = reserveProduction<false>(segment.maxDoc(), std::format("top_docs '{}' segment {}", op.name, ord));
      auto filters = materializeRoutedFilters<false>(segment.ord, input.get(), reservation, &input);
      domain = op.domainVariants.defaultDomain<false>(input, filters, nullptr);
    } else {
      domain = requiresWholeIndexPrepare ? effectiveDomains[ord] : withFilters(segment, frontInput[ord]);
    }
    collectFront(poolGuard.pool(), segment.ord, domain.get(), FrontPass::ROWS, line);
  }
}

void TopDocsReq::CalcBase::followFirstStep(MergeableCollector& list) {
  // Measured in documents that collectFrontTo passes over: what it costs to look at a row,
  // and to open a segment.
  constexpr int64_t ROW = 10;
  constexpr int64_t SEGMENT = 1000;
  constexpr size_t NO_ROW = std::numeric_limits<size_t>::max();
  struct Asked {
    segdoc doc;
    bool isRow;
    bool isGuarded;
    float score;
  };
  auto& op = thisOp();
  const auto& first = *op.step->first;
  auto rows = list.scoreCollector->sort();
  std::vector<size_t> rowOf(first.size(), NO_ROW);
  size_t inside = 0, last = 0;
  for (size_t i = 0; i < rows.size() && inside < first.size(); i++) {
    auto known = std::ranges::lower_bound(first, rows[i].doc);
    if (known == first.end() || *known != rows[i].doc) continue;
    rowOf[(size_t)(known - first.begin())] = i;
    inside++;
    last = i + 1;
  }
  // Nothing moves behind the last one of them, or if there is none but them before it.
  if (inside < first.size()) last = rows.size();
  if (last == inside) return;
  // Of a great many rows it is not asked what they have, if it is cheaper to collect the
  // documents with all words. Then the line is all there is to know.
  int64_t toCollect = SEGMENT * (int64_t)op.view->segments().size();
  if (ROW * (int64_t)last > toCollect) {
    for (auto& segment : op.view->segments()) toCollect += op.wordsWeight->countShortcut(segment, nullptr).maxMatches;
  }
  bool asksRows = ROW * (int64_t)last <= toCollect;
  RequestMemResource memory(op.req.memoryTracker, "documents of the first step", "result list");
  std::pmr::vector<Asked> asked(&memory);
  asked.reserve(asksRows ? last + first.size() - inside : first.size());
  if (asksRows) {
    for (const auto& row : rows.first(last)) asked.push_back({row.doc, true, false, row.score});
  }
  for (size_t i = 0; i < first.size(); i++) {
    if (asksRows && rowOf[i] != NO_ROW) asked[rowOf[i]].isGuarded = true;
    else asked.push_back({first[i], false, true, 0.0f});
  }

  // From `begin` on, only those stay that the scorer matches and fn wants: a step that ran
  // out of its allowance can have lost documents of the first one. No more of them are asked for.
  auto visit = [&](size_t begin, auto&& open, auto&& fn) {
    auto matched = asked.begin() + (ptrdiff_t)begin;
    for (auto next = matched; next != asked.end();) {
      auto& segment = op.view->segments()[(size_t)next->doc.segment()];
      auto release = scope_guard([&]() noexcept { releaseOwnState(segment); });
      auto poolGuard = MemPool::threadLocalPoolGuard();
      auto others = std::find_if(next, asked.end(), [&](const Asked& one) { return one.doc.segment() != segment.ord; });
      auto* supplier = open(poolGuard.pool(), segment);
      auto* scorer = supplier ? buildPullScorer(poolGuard.pool(), *supplier, others - next) : nullptr;
      for (; next != asked.end() && next->doc.segment() == segment.ord; ++next) {
        if (matches(scorer, next->doc.docId()) && fn(*scorer, *next)) *matched++ = *next;
      }
    }
    asked.erase(matched, asked.end());
  };
  std::ranges::sort(asked, {}, &Asked::doc);
  size_t before = asked.size();
  bool anyLacks = false;
  visit(0, [&](MemPool& pool, auto& segment) { return op.wordsWeight->scorerSupplier(pool, segment); },
        [&](Query::Scorer& words, Asked&) {
    bool lacks = static_cast<TypoQuery::Scorer&>(words).lacks() > 0;
    anyLacks |= lacks;
    return !lacks;
  });
  if (asksRows && !anyLacks && (!op.step->words->omitEntirely() || asked.size() == before)) return;

  auto beside = std::ranges::stable_partition(asked, std::identity(), &Asked::isRow);
  visit((size_t)(beside.begin() - asked.begin()), [&](MemPool& pool, auto& segment) { return mainScorerSupplier(pool, segment); },
        [](Query::Scorer& scorer, Asked& one) {
    if (SkipStats::enabled) SkipStats::typoFrontDocsScored++;
    one.score = scorer.score();
    return true;
  });
  bool behind = !asked.empty() && !asked.back().isRow;
  std::unique_ptr<ListFront> data(front->obtain());
  for (const Asked& one : asked) {
    if (one.isGuarded) data->addGuarded(one.score, one.doc);
  }
  // All of them may be known by their number.
  bool exact = op.reportCount && (!op.tallies || !list.scoreCollector->countIncomplete);
  float line = data->lastGuarded() ? data->lastGuarded()->score : 0.0f;
  if (behind && !(exact && data->counted == (int64_t)asked.size())) {
    front->release(data.release());
    collectFrontTo(line);
    return;
  }
  for (const Asked& one : asked) data->hits->scoreCollector->collect(one.doc.segment(), one.doc.docId(), one.score);
  front->release(data.release());
}

} // namespace luxir
