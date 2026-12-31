// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "TopDocsReq.h"
#include "CollapsedPage.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/PrefixPair.h"
#include "luxir/query/SimpleQueryLowering.h"

#include <array>

namespace luxir {
namespace {
template <typename OrganicRow>
struct PinRows {
  const TopDocsPins::Splice& splice;
  OrganicRow organicRow;

  size_t size() const { return splice.size(); }
  TopDocsPins::Row operator[](size_t i) const { return splice.row(i, organicRow); }
};

ExtraColumn pinColumn(auto rows) {
  return {"_pinned_", [rows](int64_t i, api::Val& out, std::pmr::memory_resource&) {
    if (rows[(size_t)i].pinned) out.kind = true;
  }};
}

void emitPinResults(api::DocList& list, SearchResponse& response, std::span<const api::PinResult> results) {
  if (results.empty()) return;
  if (response.last) list.pins = results;
  else std::ranges::copy(results, build::allocArray(list.pins, results.size(), response.mr));
}

// A ranked source supplies member rows and exact keys/totals. Selection is
// complete; enrichment and streaming preserve the same page/group protocol.
template <bool Pinned = false, typename RankedSource>
void emitPage(const CollapsedPageSettings& settings,
              SearchOp::Calculator& calc, RankedSource& collector,
              std::optional<int64_t> addedGroups = {}, int64_t addedDocs = 0,
              std::span<api::PinResult> pinResults = {}) {
  auto& qr = settings.owner;
  auto getDocList = [&calc, addedGroups, results = std::span<const api::PinResult>(pinResults)](
      SearchResponse* resp) mutable -> api::DocList& {
    auto& list = *calc.slotArm<api::DocList>(resp);
    list.found_pinned = addedGroups;
    emitPinResults(list, *resp, std::exchange(results, {}));
    return list;
  };
  DocEmission emission = calc.onlyInFinalResponse() ? DocEmission::FINAL_RESPONSE : DocEmission::STREAM;
  constexpr bool metricOrder = requires { collector.key((size_t)0); };
  auto keyOf = [&](const auto& row) -> const CollapseKey& {
    if constexpr (requires { row.key; }) return *row.key;
    else if constexpr (metricOrder) return collector.key((size_t)row.slot);
    else return collector.groups->keys[(size_t)row.slot];
  };
  auto ranked = collector.sort();
  auto scoreDocs = [&] {
    if constexpr (Pinned) {
      auto& pinCalc = static_cast<TopDocsReq::CalcBase&>(calc);
      auto organic = [ranked, keyOf](size_t i) -> TopDocsPins::Row {
        const auto& row = ranked[i];
        return {row.doc, (float)row.score, false, &keyOf(row)};
      };
      auto* splice = pinCalc.thisOp().pins->splice(qr.req, pinCalc.pinHits, ranked.size(),
          (size_t)settings.pageEnd, organic, pinResults, pinCalc.pinKeys);
      assert(splice);
      return PinRows{*splice, organic};
    } else return pageRows(ranked, settings.pageEnd);
  }();
  qr.noteWindow((int64_t)scoreDocs.size(), settings.pageEnd);
  int64_t groupCount;
  if constexpr (metricOrder) groupCount = collector.totalGroups();
  else groupCount = collector.groups->totalGroups();
  struct Page {
    RequestMemTracker& tracker;
    size_t tails = 0;
    RequestMemResource resource;
    std::pmr::vector<CollapseKey> keys;
    std::pmr::vector<segdoc> heads;
    std::pmr::vector<float> scores;
    std::pmr::vector<int64_t> counts;
    explicit Page(RequestMemTracker& tracker)
        : tracker(tracker), resource(tracker, "page heads", "collapse member state"),
          keys(&resource), heads(&resource), scores(&resource), counts(&resource) {}
    ~Page() { if (tails) tracker.release(tails); }
    void appendKey(const CollapseKey& key) {
      // Inline tuples allocate nothing. Reserve the out-of-line copy's
      // growth allowance before copying wider tuples, without changing
      // the identity representation used by ordinary collection.
      if (key.components.size() > 2) {
        if (key.components.size() > std::numeric_limits<size_t>::max()
            / (2 * sizeof(CollapseKey::Component))) {
          tracker.chargeOverflow("collapse member state", "page tuple components");
        }
        size_t bytes = 2 * key.components.size() * sizeof(CollapseKey::Component);
        tracker.charge(bytes, "collapse member state", "page tuple components");
        tails += bytes;
      }
      keys.push_back(key);
    }
  };
  std::shared_ptr<Page> page;
  int64_t offset = std::min<int64_t>(settings.offset, (int64_t)scoreDocs.size());
  if constexpr (!Pinned) if (settings.members && offset < (int64_t)scoreDocs.size()) {
    page = std::make_shared<Page>(qr.req.memoryTracker);
    size_t size = scoreDocs.size() - (size_t)offset;
    page->keys.reserve(size);
    page->heads.reserve(size);
    page->scores.reserve(size);
    page->counts.resize(size);
    for (size_t i = (size_t)offset; i < scoreDocs.size(); i++) {
      const auto& rank = scoreDocs[i];
      page->appendKey(keyOf(rank));
      page->heads.push_back(rank.doc);
      page->scores.push_back(rank.score);
    }
    std::unique_ptr<FieldSortCollector> headCollector;
    std::pmr::vector<std::optional<FieldSortCollector::SortDoc>> heads(&page->resource);
    if (settings.headSort) {
      auto clauses = settings.headSort->clauses;
      if (clauses.empty()) clauses.emplace_back(SortClause::SCORE, SortField::DESC);
      headCollector = std::make_unique<FieldSortCollector>(
          (int64_t)size, clauses, qr.view.get(),
          settings.getScores || settings.headSort->rankNeedsScores);
      heads.resize(size);
    }
    // Expand singletons are already complete, including their score.
    // They require neither a key lookup nor a member/scorer pass.
    bool ordinary = false;
    for (size_t slot = 0; slot < size; slot++) {
      if (page->keys[slot].singleton) page->counts[slot] = 1;
      else ordinary = true;
    }
    auto produce = [&]<bool Identity>(size_t segnum, std::span<const CollapseKey> keys,
                       size_t begin, DocSet* eligibility, auto&& accept) {
      auto& segment = qr.view->segments()[segnum];
      auto release = scope_guard([&]() noexcept {
        // Tasks of the list's operations may be using the state of their own queries.
        if constexpr (!Identity) {
          if (!qr.segmentStateRetained(segment)) settings.members->releaseSegmentState(segment);
        }
      });
      if constexpr (Identity) {
        CollapseMembers members(settings.collapse, keys, qr.req.memoryTracker);
        members.forKeys(segment.ord, eligibility,
            [&](size_t slot, int32_t doc, float) { accept(slot, doc); });
      } else {
        MemPool pool;
        std::optional<FieldSortCollector::ExpressionBindings> expressions;
        if (headCollector) {
          headCollector->setSegment(segment, &pool);
          expressions.emplace(*headCollector, pool, segment);
        }
        Query::SegmentSource& source = *settings.members;
        CollapseMembers members(settings.collapse, keys, qr.req.memoryTracker);
        members.forSegment(segment.ord, eligibility, source,
            headCollector && (settings.getScores || settings.headSort->rankNeedsScores),
            [&](size_t slot, int32_t doc, float score) {
              size_t pageSlot = begin + slot;
              page->counts[pageSlot]++;
              if (headCollector) headCollector->fold(
                  (int32_t)pageSlot, heads[pageSlot], segdoc(segment.ord, doc), score);
              accept(slot, doc);
            });
      }
    };
    if (settings.groupOps.empty()) {
      if (ordinary) for (size_t segnum = 0; segnum < qr.view->segments().size(); segnum++) {
        produce.template operator()<false>(segnum, page->keys, 0,
            settings.domains[segnum].get(), [](size_t, int32_t) {});
      }
    } else {
      settings.pageGroups = build::allocMessage<luxir::api::GroupTable>(qr.req.lastResponse->mr);
      std::vector<SearchOp*> children;
      for (auto& [name, child] : settings.groupOps) children.push_back(child);
      std::vector<SelectedFacetBucket<size_t>> buckets;
      for (size_t slot = 0; slot < size; slot++) buckets.push_back({
          .key = slot, .id = {}, .count = 0,
          .owner = FacetOwnerSlot{(int32_t)slot},
          .output = FacetOutputSlot{(int32_t)slot}});
      // Both strategies share one exact replay scorer per segment/chunk.
      // Treat them as JOINT: a domain-driven chunk must not be rescanned
      // once per child/bucket. The executor bounds binding and domain state.
      auto domains = [&]<bool Identity>(size_t segnum, auto block,
                         const DomainHandle& eligibility, FacetBucketFeed feed) {
        int32_t maxDoc = qr.view->segments()[segnum].maxDoc();
        feedFacetBucketDomainChunks(maxDoc, block,
            FACET_BUCKET_DOMAIN_BYTES, feed, [&](auto chunk) {
              std::pmr::vector<std::pmr::vector<int32_t>> docs(&page->resource);
              docs.resize(chunk.size());
              size_t begin = chunk.front().key;
              auto keys = std::span<const CollapseKey>(page->keys).subspan(begin, chunk.size());
              bool hasOrdinary = false;
              for (size_t slot = 0; slot < keys.size(); slot++) {
                if (!keys[slot].singleton) hasOrdinary = true;
                else if (page->heads[begin + slot].segment() == (int32_t)segnum) {
                  int32_t doc = page->heads[begin + slot].docId();
                  if constexpr (Identity) {
                    if (eligibility.get() && !eligibility.get()->get(doc)) continue;
                  }
                  docs[slot].push_back(doc);
                }
              }
              if (hasOrdinary) produce.template operator()<Identity>(
                  segnum, keys, begin, eligibility.get(),
                  [&](size_t slot, int32_t doc) { docs[slot].push_back(doc); });
              std::pmr::vector<DomainHandle> result(&page->resource);
              result.reserve(chunk.size());
              for (auto& members : docs) {
                if constexpr (Identity) {
                  DocSetBuilder builder(maxDoc);
                  for (int32_t doc : members) builder.add(doc);
                  result.push_back(DomainHandle(builder.build()).scoped(qr.view->segments()[segnum]));
                } else {
                  auto charge = std::make_shared<DomainVariantPlan::DomainCharge>(
                      qr.req.memoryTracker, sizeof(ArrDocSet) + members.size() * sizeof(int32_t),
                      "group bucket domain", "collapse member state");
                  result.push_back(DomainHandle(std::make_unique<ArrDocSet>(
                      std::vector<int32_t>(members.begin(), members.end())))
                      .scoped(qr.view->segments()[segnum]).chargedWith(std::move(charge)));
                }
              }
              return result;
            });
      };
      FacetBucketBlockExecutor::execute<size_t>(calc, children, buckets,
          *qr.view, FacetBucketProducer::JOINT,
          [&](size_t segnum, auto block, FacetBucketFeed feed) {
            domains.template operator()<false>(segnum, block,
                settings.domains[segnum], feed);
          }, FacetBucketBlockExecutor::BINDING_BYTES, settings.domains,
          [&](size_t segnum, auto block, DomainHandle eligibility, FacetBucketFeed feed) {
            domains.template operator()<true>(segnum, block, std::move(eligibility), feed);
          });
    }
    if (headCollector) {
      for (size_t slot = 0; slot < size; slot++) {
        if (!heads[slot]) continue; // singleton, already filled
        page->heads[slot] = heads[slot]->doc;
        page->scores[slot] = heads[slot]->score;
      }
    }
  }
  if (settings.releaseMembers) settings.releaseMembers(calc);
  auto metadata = [&collector, scoreDocs, page, offset, &qr, settings, addedDocs,
                   groupResults = settings.pageGroups, keyOf](
      luxir::api::DocList& list, int64_t begin, int64_t end, std::pmr::memory_resource& mr) {
    if (settings.emitCount) list.found_docs = collector.totalHits() + addedDocs;
    list.found_complete = settings.foundComplete;
    auto* groupTable = build::allocMessage<luxir::api::GroupTable>(mr);
    list.groups = groupTable;
    auto& table = *groupTable;
    if (groupResults) {
      for (auto& [name, column] : groupResults->ops) {
        auto* target = build::opsSlot(table.ops, groupResults->ops.size(), name, mr);
        target->kind = column->kind;
        std::visit([&](auto& array) {
          using T = std::decay_t<decltype(array)>;
          if constexpr (std::is_same_v<T, api::ArrVal> || std::is_same_v<T, api::ArrInt>
              || std::is_same_v<T, api::ArrFloat> || std::is_same_v<T, api::ArrDouble>
              || std::is_same_v<T, api::ArrStr> || std::is_same_v<T, api::ArrBin>
              || std::is_same_v<T, api::ArrVector>) {
            array.v = array.v.subspan((size_t)(begin - offset), (size_t)(end - begin));
          } else { assert(false); }
        }, target->kind);
      }
    }
    auto* keys = build::allocArray(table.keys, (size_t)(end - begin), mr);
    int64_t* counts = page && settings.spec.get_count
        ? build::allocArray(table.counts, (size_t)(end - begin), mr) : nullptr;
    luxir::api::ArrVal* ranks = settings.getScores
        && (metricOrder || settings.alwaysRank || (page && settings.headSort))
        ? build::allocArray(table.ranks, (size_t)(end - begin), mr) : nullptr;
    MemPool pool;
    for (int64_t i = begin; i < end; i++) {
      const auto& rank = scoreDocs[(size_t)i];
      settings.collapse.emit(keys[i - begin],
          keyOf(rank), mr, pool);
      size_t slot = (size_t)(i - offset);
      if (counts) counts[i - begin] = page->counts[slot];
      if constexpr (!metricOrder && !Pinned) {
        if (ranks && (settings.alwaysRank || page->heads[slot] != rank.doc)) {
          emitCollapseRank(ranks[i - begin], settings.sort,
              *qr.view, rank.doc, rank.score, mr);
        }
      }
    }
    settings.collapse.renderKeys(table.keys, qr.flags, mr);
    if (ranks) {
      if constexpr (metricOrder) collector.renderRanks(table.ranks, scoreDocs.subspan((size_t)begin, (size_t)(end - begin)), qr.flags, mr);
      else renderSortRanks(table.ranks, settings.sort, qr.flags, mr);
    }
  };
  auto columns = settings.rowColumns;
  std::vector<ExtraColumn> pinnedColumns;
  if constexpr (Pinned) {
    pinnedColumns.assign(columns.begin(), columns.end());
    pinnedColumns.push_back(pinColumn(scoreDocs));
    columns = pinnedColumns;
  }
  emitDocsResponse(qr.req, *qr.view, qr.flags, getDocList,
    (int64_t)scoreDocs.size(),
    [scoreDocs, page, offset](int64_t i) {
      return page ? page->heads[(size_t)(i - offset)] : scoreDocs[(size_t)i].doc;
    },
    [scoreDocs, page, offset](int64_t i) {
      if constexpr (Pinned) return scoreDocs[(size_t)i].score;
      else return page ? page->scores[(size_t)(i - offset)] : scoreDocs[(size_t)i].score;
    },
    groupCount, settings.fields,
    settings.batchSize, settings.offset,
    settings.emitCount, settings.getScores,
    settings.documentFormat, emission, std::move(metadata), false, false, columns, qr.decorators,
    &settings.sort);
}
CollapsedPageSettings pageSettings(TopDocsReq& op, TopDocsReq::CalcBase& calc) {
  return {op, *op.collapse, *op.topDocsProto.collapse, op.sortPlan,
      op.headSort, op.groupOps, op.topDocsProto.fields, op.topDocsProto.batch_size,
      op.topDocsProto.offset, op.pageEnd, op.reportCount, op.topDocsProto.get_scores,
      op.topDocsProto.document_format,
      calc.memberReplay ? (calc.preparedWeight
          ? static_cast<Query::SegmentSource*>(calc.preparedWeight.get()) : op.weight) : nullptr,
      calc.memberReplay ? std::span<const DomainHandle>(calc.memberReplay->domains)
                        : std::span<const DomainHandle>{}, calc.pageGroups, false,
      [](SearchOp::Calculator& base) { static_cast<TopDocsReq::CalcBase&>(base).memberReplay.reset(); }};
}
}  // namespace

void emitCollapsedPage(const CollapsedPageSettings& settings,
                       SearchOp::Calculator& calc, ScoreCollector<true>& collector) {
  emitPage(settings, calc, collector);
}

void TopDocsReq::fillQueryTopNResponse(TopDocsReq::CalcBase& calc) {
    auto& qr = *this;
    auto* mergeableCollector = calc.collectorMerger.getData();
    bool pagePins = pins && pageEnd > 0 && mergeableCollector
        && std::ranges::any_of(calc.pinHits, &TopDocsPins::Hit::eligible);
    std::span<api::PinResult> pinResults;
    if (pins && topDocsProto.explain_pins.value_or(false)) {
      pinResults = pins->results(req, calc.pinHits, !pagePins);
    }

    if (mergeableCollector == nullptr) {
      auto& docListProto = *calc.slotArm<luxir::api::DocList>(nullptr);
      docListProto.offset = qr.topDocsProto.offset;
      docListProto.pins = pinResults;
      // found is opt-in (see emitDocsResponse): only populate it when the
      // count was requested, so an empty index matches the non-empty contract.
      if (qr.reportCount) {
        docListProto.found = 0;
        if (pins) docListProto.found_pinned = 0;
        docListProto.found_complete = calc.foundComplete();
        if (qr.collapse != nullptr) docListProto.found_docs = 0;
        if (qr.diversify != nullptr) docListProto.found_groups = 0;
      }
      return;
    }

    // Resolve the DocList arm under the response lock: sub-op calculators
    // set the same arm through getTargetForSub while this emitter runs.
    std::optional<int64_t> added;
    int64_t addedDocs = 0;
    int64_t addedComplete = 0;
    if (pins && reportCount) {
      auto counts = TopDocsPins::additions(calc.pinHits);
      addedDocs = counts.added;
      if (collapse) {
        // Relaxation has already used the organic tallies. Add pin keys now,
        // while the merged admission still has its exact group membership.
        auto& groups = mergeableCollector->useFieldSort ? *mergeableCollector->groupFieldCollector->groups
                                                       : *mergeableCollector->groupScoreCollector->groups;
        int64_t organic = groups.totalGroups();
        calc.countPinnedGroups(groups, false);
        added = groups.totalGroups() - organic;
        if (auto* front = calc.front ? calc.front->getData() : nullptr) {
          calc.countPinnedGroups(*front->hits->groupScoreCollector->groups, true);
        }
      } else {
        added = addedDocs;
        addedComplete = counts.complete;
      }
    }
    auto complete = calc.foundComplete();
    if (complete) *complete += addedComplete;
    auto getDocList = [&calc, added, complete, results = std::span<const api::PinResult>(pinResults)](
        SearchResponse* resp) mutable -> luxir::api::DocList& {
      auto& list = *calc.slotArm<luxir::api::DocList>(resp);
      list.found_complete = complete;
      list.found_pinned = added;
      emitPinResults(list, *resp, std::exchange(results, {}));
      return list;
    };
    DocEmission emission = calc.onlyInFinalResponse()
        ? DocEmission::FINAL_RESPONSE : DocEmission::STREAM;
    auto extra = qr.extraColumns();
    if (!pagePins && std::ranges::contains(topDocsProto.fields, std::string_view("_pinned_"))) {
      extra.push_back({"_pinned_", [](int64_t, api::Val&, std::pmr::memory_resource&) {}});
    }
    auto emitDocs = [&](auto rows, int64_t found, bool foundGte, bool foundEstimated) {
      qr.noteWindow((int64_t)rows.size(), pageEnd);
      emitDocsResponse(qr.req, *qr.view, qr.flags, getDocList,
        (int64_t)rows.size(),
        [rows](int64_t i) { return rows[i].doc; },
        [rows](int64_t i) { return rows[i].score; },
        found,
        qr.topDocsProto.fields,
        qr.topDocsProto.batch_size,
        qr.topDocsProto.offset,
        qr.reportCount,
        qr.topDocsProto.get_scores,
        qr.topDocsProto.document_format,
        emission, {}, foundGte, foundEstimated, extra, qr.decorators, &qr.sortPlan);
    };
    auto emitRanking = [&](auto rows, int64_t found, bool foundGte, bool foundEstimated) {
      found += added.value_or(0);
      if (!pagePins) {
        auto docs = pageRows(rows, pageEnd);
        if constexpr (std::is_same_v<decltype(docs), std::span<TopDocsCollector::ScoreDoc>>) {
          if (SkipStats::enabled) Signal::emit("topDocsSorted", &docs);
        }
        emitDocs(docs, found, foundGte, foundEstimated);
        return;
      }
      auto organic = [rows](size_t i) -> TopDocsPins::Row { return {rows[i].doc, (float)rows[i].score, false}; };
      auto* splice = pins->splice(req, calc.pinHits, rows.size(), (size_t)pageEnd, organic, pinResults);
      assert(splice);
      PinRows pinned{*splice, organic};
      extra.push_back(pinColumn(pinned));
      emitDocs(pinned, found, foundGte, foundEstimated);
    };

    if (auto rows = qr.step ? qr.step->confirmedQuoteRows : std::nullopt) {
      std::ranges::sort(*rows, [](const auto& a, const auto& b) {
        return a.score == b.score ? a.doc < b.doc : a.score > b.score;
      });
      emitDocs(pageRows(*rows, qr.pageEnd), mergeableCollector->scoreCollector->totalHits(), false, false);
    } else if (qr.diversify != nullptr) {
      fillDiversifyResponse(calc, *mergeableCollector);
    } else if (qr.collapse != nullptr) {
      auto settings = pageSettings(qr, calc);
      settings.rowColumns = extra;
      settings.foundComplete = complete;
      auto emit = [&](auto& rows) {
        if (pagePins) emitPage<true>(settings, calc, rows, added, addedDocs, pinResults);
        else emitPage(settings, calc, rows, added, addedDocs, pinResults);
      };
      if (mergeableCollector->useFieldSort) calc.withRankedRows(*mergeableCollector, *mergeableCollector->groupFieldCollector, emit);
      else calc.withRankedRows(*mergeableCollector, *mergeableCollector->groupScoreCollector, emit);
    } else if (mergeableCollector->useFieldSort) {
      auto& collector = *mergeableCollector->fieldCollector;
      calc.withRankedRows(*mergeableCollector, collector, [&](auto& rows) {
        emitRanking(rows.sort(), collector.totalHits(), false, false);
      });
    } else {
      auto& collector = *mergeableCollector->scoreCollector;
      // Opening the threshold alone does not invalidate an exhaustive count.
      int64_t found = collector.totalHits();
      // The word-only try of an open quote counts nothing itself, but keeps to the same limit.
      bool estimates = qr.openQuote ? qr.quoteCountWeight != nullptr : qr.estimateCount;
      int64_t limit = qr.openQuote ? qr.topDocsProto.count_limit.value_or(0) : qr.requirements.countLimit;
      bool foundGte = (qr.boundedCount || qr.openQuote) && collector.countIncomplete;
      bool foundEstimated = false;
      if (foundGte && estimates) {
        // Ranking pruned somewhere, so the segments' shares are the answer. All
        // of them can still be exact, from metadata or a full count.
        found = std::max({collector.estimatedHits, limit, calc.foundComplete().value_or(0)});
        foundEstimated = collector.countEstimated;
        foundGte = !foundEstimated && collector.countFloored;
      } else if (foundGte) {
        found = std::max(limit, calc.foundComplete().value_or(0));
      }
      calc.withRankedRows(*mergeableCollector, collector, [&](auto& rows) {
        emitRanking(rows.sort(), found, foundGte, foundEstimated);
      });
    }
  }

void TopDocsReq::fillMetricGroupResponse(CalcBase& calc) {
  auto* data = calc.metricGroups->merger.getData();
  if (data) {
    auto extra = extraColumns();
    auto settings = pageSettings(*this, calc);
    settings.rowColumns = extra;
    emitPage(settings, calc, *data);
  } else {
    auto& list = *calc.slotArm<api::DocList>(nullptr);
    list.offset = topDocsProto.offset;
    if (reportCount) { list.found = 0; list.found_docs = 0; }
  }
}

bool TopDocsReq::fewerThan(CalcBase& calc, int64_t n) const {
  if (calc.metricGroups) {
    auto* groups = calc.metricGroups->merger.getData();
    return groups && groups->totalGroups() < n;
  }
  auto* data = calc.collectorMerger.getData();
  auto few = [&](auto& collector) {
    // A step-sized heap reaches the threshold before it can prune.
    if (topCount > 0 && !countsStepHits()) return (int64_t)collector.size() < n;
    if constexpr (requires { collector.groups->totalGroups(); }) {
      if (collapse) return collector.groups->totalGroups() < n;
    }
    return collector.totalHits() < n;
  };
  if (!data) return false;  // An empty index; no step finds more.
  if (diversify) return data->useFieldSort ? few(*data->diverseFieldCollector) : few(*data->diverseScoreCollector);
  if (collapse) return data->useFieldSort ? few(*data->groupFieldCollector) : few(*data->groupScoreCollector);
  return data->useFieldSort ? few(*data->fieldCollector) : few(*data->scoreCollector);
}

int64_t TopDocsReq::countWithoutSelections(std::span<const DomainHandle> domains, std::span<const DomainHandle> given) const {
  auto segments = view->segments();
  auto eligible = [&](const auto& seg) {
    DocSet* docs = given.empty() ? nullptr : given[(size_t)seg.ord].get(seg);
    return docs ? docs : seg.liveDocSet();
  };
  std::unique_ptr<Query::Weight::PreparedWeight> prepared;
  if (stepCountWeight && stepCountWeight->needsPrepare()) {
    std::vector<DocSet*> docs;
    docs.reserve(segments.size());
    for (auto& seg : segments) docs.push_back(eligible(seg));
    Query::Weight::PrepareContext context{*view, docs, req.tg, &record};
    prepared = stepCountWeight->prepare(context);
  }
  auto* keys = diversify ? &diversify->keys : collapse;
  std::optional<DiversifyPlan> cap;
  std::optional<DiversifyCounts> counts;
  std::optional<CollapseKeyReader> keyReader;
  if (keys) {
    cap.emplace(*keys, diversify ? diversify->perKey : 1, req.memoryTracker);
    counts.emplace(*cap);
    keyReader.emplace(*keys);
  }
  int64_t n = 0;
  for (auto& seg : segments) {
    req.control.check();
    DocSet* matches = domains.empty() ? nullptr : domains[(size_t)seg.ord].get(seg);
    if (!domains.empty() && !keys) {
      int32_t card = matches ? matches->cachedCard() : seg.numLive();
      if (card >= 0) {
        n += card;
        if (n >= step->enough) return n;
        continue;
      }
    }
    auto pool = MemPool::threadLocalPoolGuard();
    Query::Scorer* scorer;
    if (domains.empty()) {
      Query::SegmentSource& source = prepared ? static_cast<Query::SegmentSource&>(*prepared) : *stepCountWeight;
      auto* supplier = source.scorerSupplier(pool.pool(), seg);
      scorer = supplier ? CalcBase::buildPullScorer(pool.pool(), *supplier) : nullptr;
    } else if (matches) {
      if (matches->cachedCard() == 0) continue;
      scorer = pool.pool().make<QueryPrep::DocSetScorer>(matches, seg.maxDoc());
    } else scorer = pool.pool().make<AllQuery::Scorer>(seg);
    if (!scorer) continue;
    DocSet* live = domains.empty() ? eligible(seg) : seg.liveDocSet();
    if (keyReader) keyReader->setSegment(seg.ord);
    uint32_t visited = 0;
    for (int32_t doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
      if ((++visited & 4095) == 0) req.control.check();
      if (live && !live->get(doc)) continue;
      if (keyReader) {
        if (const auto* key = keyReader->read(seg.ord, doc)) counts->count(*key);
        n = counts->documents();
      } else ++n;
      if (n >= step->enough) return n;
    }
  }
  return n;
}

void TopDocsReq::handOnFirst(CalcBase& calc) {
  if (stepDocs.empty() || (forgetFirstDocsForTests && weight != nullptr)) {
    assert(weight != nullptr || countsDocuments());
    // The calculator does not stay.
    preparedFirst = std::move(calc.preparedWeight);
    if (preparedFirst) step->firstSource = preparedFirst.get();
    else step->firstSource = weight;
    return;
  }
  auto* data = calc.collectorMerger.getData();
  auto fromHeap = [&](auto& collector) {
    auto docs = stepDocs.first((size_t)collector.size());
    std::ranges::transform(collector.scoreDocs(), docs.begin(), [](const auto& row) { return row.doc; });
    return docs;
  };
  std::span<segdoc> docs;
  if (countsStepHits()) {
    int64_t hits = calc.scoreAccumulator.hitsCounted.load(std::memory_order_relaxed);
    assert(hits == data->scoreCollector->totalHits());
    docs = stepDocs.first((size_t)hits);
  } else {
    // The step-sized heap could hold every hit.
    docs = data->useFieldSort ? fromHeap(*data->fieldCollector) : fromHeap(*data->scoreCollector);
  }
  std::ranges::sort(docs);
  step->first = docs;
}

bool TopDocsReq::finishOpenQuote(CalcBase& calc) {
  constexpr auto depth = ListStep::OpenQuote::DEPTH;
  assert(step && step->step == 0 && !step->triedOpenQuote && topCount == depth);
  auto* merged = calc.collectorMerger.getData();
  assert(!merged || merged->scoreCollector);
  auto* collector = merged ? merged->scoreCollector.get() : nullptr;
  auto rows = collector ? collector->pq.release() : std::vector<TopDocsCollector::ScoreDoc>{};
  auto asked = (int64_t)rows.size();
  std::ranges::sort(rows, [](const auto& a, const auto& b) { return a.doc < b.doc; });

  int64_t confirmed = 0;
  std::array<bool, depth> matches{};
  std::array<int32_t, depth> docs{};
  for (size_t first = 0; first < rows.size();) {
    int32_t ord = rows[first].doc.segment();
    size_t end = first + 1;
    while (end < rows.size() && rows[end].doc.segment() == ord) ++end;
    auto& segment = view->segments()[(size_t)ord];
    for (const auto& target : openQuote->typed.fields) {
      size_t size = 0;
      for (size_t i = first; i < end; ++i) {
        if (!matches[i]) docs[size++] = rows[i].doc.docId();
      }
      if (size == 0) break;
      const auto* field = view->field(target.name).at(segment);
      if (!field) continue;
      const auto& phrase = openQuote->phrase[(size_t)target.group];
      size_t at = first;
      PrefixPair::checkQuote(*view, segment, *field, phrase.terms.first(phrase.terms.size() - 1),
          phrase.positions, phrase.terms.back(), std::span(docs).first(size), *req.wordRows, req.memoryTracker,
          [&](int32_t doc) {
            while (rows[at].doc.docId() < doc) ++at;
            matches[at] = true;
            ++confirmed;
          });
    }
    first = end;
  }

  int64_t countLimit = topDocsProto.count_limit.value_or(0);
  bool exactCount = countLimit == -1;
  int64_t bound = std::max<int64_t>(countLimit, 0);
  bool exhausted = asked < depth;
  bool hasChildren = !topDocsProto.ops.empty();
  // An exhausted heap has every phrase hit. With exact-count children it
  // can hand on the page once the hits also close every step gate.
  bool taken = exhausted ? (!hasChildren || confirmed >= (exactCount ? step->enough : asked))
                         : confirmed >= std::max({rowsToKeep, step->enough, bound});
  if (taken && !exhausted && quoteCountWeight
      && (quoteCountWeight->needsPrepare() || quoteCountWeight->consumesDomain())) taken = false;
  bool countPhrase = taken && exactCount && (!exhausted || hasChildren);
  if (quoteRun && !quoteRun->pieces.empty()) {
    auto& piece = quoteRun->pieces.front();
    piece.wire.kind = "open_quote";
    piece.details.push_back(std::format("tried with {} candidates, confirmed {}, {}",
        asked, confirmed, countPhrase ? "page taken, counting phrase" : taken ? "taken" : "retry with phrase"));
    piece.complete = true;
  }
  if (countPhrase) {
    auto* saved = arenaCreate<std::array<ListStep::QuoteRow, depth>>(req.arena);
    auto kept = std::span(*saved).first((size_t)confirmed);
    size_t next = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (matches[i]) kept[next++] = {rows[i].doc, rows[i].score};
    }
    step->confirmedQuoteRows = kept;
  }
  if (!taken || countPhrase) {
    step->triedOpenQuote = true;
    req.runAgain(*step);
    return true;
  }
  if (collector) {
    collector->reset();
    for (size_t i = 0; i < rows.size(); ++i) {
      if (matches[i]) collector->collect(rows[i].doc.segment(), rows[i].doc.docId(), rows[i].score);
    }
    collector->countIncomplete = !exhausted && (bound > 0 || quoteCountWeight);
    if (!exhausted && quoteCountWeight) {
      size_t next = 0;
      for (auto& segment : view->segments()) {
        int64_t seen = 0;
        while (next < rows.size() && rows[next].doc.segment() == segment.ord) {
          if (matches[next++]) ++seen;
        }
        req.control.check();
        auto release = scope_guard([&]() noexcept { quoteCountWeight->releaseSegmentState(segment); });
        FilterCache::UseRegistry::SegmentScope cacheTiming(*planning.filterUses, (size_t)segment.ord);
        auto pool = MemPool::threadLocalPoolGuard();
        calc.estimateSegmentCount(pool.pool(), segment, *quoteCountWeight, segment.liveDocSet(), *collector, seen);
      }
    }
  }
  return false;
}

bool TopDocsReq::endStep(CalcBase& calc) {
  if (openQuote) stepRun = step->record->addQueryProfile(name);
  bool few = step->enough > 0 && fewerThan(calc, step->enough);
  std::string_view reason;
  bool empty = false;
  std::optional<int64_t> beforeSelections;
  if (preparation.withoutSelections) {
    auto domains = std::move(calc.stepDomains);
    // Without a domain consumer, a selection can only remove results.
    empty = view->segments().empty() || fewerThan(calc, 1);
    if (empty) reason = "none with selections";
    else if (few || logicalConsumesDomain(*preparation.domainQuery)) {
      beforeSelections = countWithoutSelections(domains, calc.givenDomains());
      reason = "too few without selections";
    }
  }
  auto opens = [&](ListStep::Threshold threshold) {
    if (!threshold) return true;
    // The try has met the thresholds of a page it kept. An approximate filter may count fewer now.
    if (*threshold <= 0 || step->confirmedQuoteRows) return false;
    if (empty) return true;
    if (beforeSelections) return *beforeSelections < *threshold;
    if (preparation.withoutSelections) return false;
    return *threshold == step->enough ? few : fewerThan(calc, *threshold);
  };
  // A behind-first gate can stay closed once the organic prefix covers the
  // page and late pin positions, no count or domain is requested, and any
  // emitted pin evidence belongs to a match already protected by step 0.
  bool full = step->step == 0 && rowsToKeep > 0 && !sortPlan.useFieldSort && !collapse && !diversify
      && !requirements.needsCount() && !reportCount && !requirements.needExactDomain && !preparation.withoutSelections
      && !fewerThan(calc, rowsToKeep);
  if (full && pins && std::ranges::any_of(calc.pinHits, [](const auto& hit) {
        return hit.eligible() && !hit.organicMatch();
      })) {
    auto columns = extraColumns();
    if (sortValuesRequested(topDocsProto.fields)) columns.push_back(sortValuesColumn(&sortPlan, *view, flags));
    bool needsMatch = topDocsProto.get_scores || !decorators.empty()
        || std::ranges::contains(topDocsProto.fields, std::string_view("_score_"))
        || std::ranges::any_of(columns, &ExtraColumn::requiresMatch);
    full = !needsMatch;
  }
  bool again = false, counted = false;
  for (size_t gate = 0; gate < step->gates.size(); ++gate) {
    if (full && step->gates[gate].behindFirst) continue;
    auto below = step->gates[gate].below;
    if (!opens(below)) continue;
    ++step->advances[gate];
    again = true;
    counted |= below.has_value();
  }
  if (again && !counted && !empty) reason = "always";
  if (stepRun && !stepRun->pieces.empty()) {
    auto& piece = stepRun->pieces.front();
    piece.wire.kind = "step";
    std::string detail = std::format("step {}", step->step);
    if (again) detail += reason.empty()
        ? std::format(": fewer than {} {}", step->enough, collapse ? "groups" : "documents")
        : std::format(": {}", reason);
    piece.details.push_back(std::move(detail));
    piece.complete = true;
  }
  if (!again) return false;
  if (step->step == 0) {
    step->foundNone = fewerThan(calc, 1);
    if (!few) stepDocs = {};
    handOnFirst(calc);
  }
  ++step->step;
  req.runAgain(*step);
  return true;
}
}  // namespace luxir
