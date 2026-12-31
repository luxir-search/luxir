// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <atomic>
#include <memory>
#include <string>
#include <vector>

#include "ExampleNodeState.h"
#include "luxir/api/build.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/QueryRegistry.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/DocSet.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/SearchOpRegistry.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/search/ops/DomainIter.h"
#include "luxir/search/ops/FacetExecution.h"
#include "luxir/search/ops/SearchOp.h"
#include "luxir/util/thread.h"

namespace example {

// doc_ids: {"doc_ids": {"values": ["a", "b"], "within": <query>}} selects the
// documents with those ids, optionally restricted to a nested query. The
// expression form is doc_ids([a, b], within=cat_s:x).
inline luxir::Query* makeDocIds(luxir::PluginQueryContext& ctx) {
  namespace api = luxir::api;
  if (auto* node = ctx.node()) node->pluginState<NodeState>("example")->queries++;
  auto& pool = ctx.parse.pool;
  auto values = ctx.params.getStringList("values");
  const api::Val* within = ctx.params.get("within");
  ctx.params.rejectUnknown();
  auto ids = pool.make_span<std::string_view>(values.size());
  std::copy(values.begin(), values.end(), ids.begin());
  auto* val = pool.make<api::Val>();
  val->kind = api::ArrStr{ids};
  api::Query anyOf;
  anyOf.kind = api::AnyOfQuery{"id", val};
  luxir::Query* selected = ctx.parseQuery(anyOf);
  if (within == nullptr) return selected;
  auto mandatory = pool.make_span<luxir::Query*>(1);
  auto filter = pool.make_span<luxir::Query*>(1);
  mandatory[0] = selected;
  filter[0] = ctx.parseQuery(*within);
  return pool.make<luxir::BooleanQuery>(mandatory, std::span<luxir::Query*>{}, std::span<luxir::Query*>{}, filter);
}

inline luxir::PluginQueryDef docIdsDef() {
  using Kind = luxir::PluginQueryArg::Kind;
  return {makeDocIds, {{"values", Kind::STRING_LIST}, {"within", Kind::QUERY}}, "values"};
}

// sample_docs: {"sample_docs": {"ids": [...], "fields": [...], "ops": {...}}}
// returns the live documents with those ids in the order given, each with a
// synthetic _rank column, and runs its nested ops over exactly those
// documents. It exercises plugin ops, extra columns and op-owned domains.
class SampleDocsOp : public luxir::SearchOp {
public:
  std::vector<std::string_view> ids;
  std::vector<std::string_view> fields;
  std::vector<std::string_view> rankNames{"_rank"};

  SampleDocsOp(luxir::SearchRequest& req, const std::shared_ptr<luxir::IndexReader>& view, std::string_view name) : SearchOp(req, view, name) {}

  class Calc : public Calculator {
  public:
    // Per segment: (index into ids, doc).
    std::vector<std::vector<std::pair<size_t, int32_t>>> found;
    std::atomic<int32_t> pending;
    std::vector<std::unique_ptr<Calculator>> subCalcs;
    std::vector<luxir::segdoc> ranked;
    std::vector<int64_t> ranks;
    std::vector<luxir::DomainHandle> domains;
    luxir::FanoutScope* taskGroup = nullptr;

    Calc(SampleDocsOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
         const luxir::StructuralConstraint* structural)
      : Calculator(op, parent, slot, numSlots, structural),
        found(op.view->segments().size()),
        pending((int32_t)op.view->segments().size()) {
      for (auto& [key, sub] : op.subOps) subCalcs.emplace_back(sub->createCalculator(this, -1));
    }

    SampleDocsOp& sampleOp() { return static_cast<SampleDocsOp&>(op); }

    luxir::api::Val* getTargetForSub(luxir::SearchResponse* resp, SearchOp& sub) override {
      auto* ourVal = parent->getTargetForSub(resp, op);
      auto& target = slotTarget<luxir::api::ArrVal>(*ourVal, resp->mr);
      auto& docList = luxir::oneofMut<luxir::api::DocList>(target);
      return luxir::api::build::opsSlot(docList.ops, op.subOps.size(), sub.name, resp->mr);
    }

    void calc(luxir::FanoutScope* tg, int32_t segnum, luxir::DomainHandle domain) override {
      if (segnum < 0) {
        finish(tg);
        return;
      }
      if (segnum == 0) taskGroup = tg;
      auto& reader = *op.view;
      auto& segment = reader.segments()[(size_t)segnum];
      domain.assertScope(segment);
      if (const auto* info = reader.field("id").at(segment)) {
        auto poolGuard = luxir::MemPool::threadLocalPoolGuard();
        luxir::TermsEnum terms(poolGuard.pool(), segment.postingsReader(), *info);
        for (size_t i = 0; i < sampleOp().ids.size(); i++) {
          if (!terms.seek(sampleOp().ids[i])) continue;
          luxir::DocsOnlyEnum docs(terms);
          for (int32_t doc = docs.next(); doc != luxir::DocsEnumMeta::END; doc = docs.next()) {
            if (domain.get() == nullptr || domain.get()->get(doc)) found[(size_t)segnum].emplace_back(i, doc);
          }
        }
      }
      if (pending.fetch_sub(1, std::memory_order_acq_rel) == 1) finish(taskGroup);
    }

    void finish(luxir::FanoutScope* tg) {
      std::vector<std::pair<size_t, luxir::segdoc>> hits;
      for (size_t s = 0; s < found.size(); s++) {
        for (auto [i, doc] : found[s]) hits.emplace_back(i, luxir::segdoc((int32_t)s, doc));
      }
      std::ranges::sort(hits);
      for (auto& [i, doc] : hits) {
        ranked.push_back(doc);
        ranks.push_back((int64_t)ranked.size());
      }
      if (!subCalcs.empty()) {
        std::vector<luxir::segdoc> sorted = ranked;
        std::ranges::sort(sorted);
        auto doc = sorted.begin();
        for (int32_t s = 0; s < (int32_t)op.view->segments().size(); s++) {
          luxir::DocSetBuilder builder(op.view->segments()[(size_t)s].maxDoc());
          for (; doc != sorted.end() && doc->segment() == s; ++doc) builder.add(doc->docId());
          domains.push_back(luxir::DomainHandle(builder.build()).scoped(op.view->segments()[(size_t)s]));  // an empty set, never null (null = all docs)
        }
        luxir::task_group_fanout(domains.empty() ? nullptr : tg, subCalcs.size(), [&](size_t i) {
          auto* subCalc = subCalcs[i].get();
          return [this, subCalc, tg]() { subCalc->calcAll(tg, domains); };
        });
      }
      std::vector<luxir::ExtraColumn> extraColumns;
      auto& sop = sampleOp();
      for (auto name : sop.rankNames) {
        extraColumns.push_back({name, [this](int64_t i, luxir::api::Val& out, std::pmr::memory_resource&) {
          out.kind = ranks[(size_t)i];
        }});
      }
      luxir::emitDocsResponse(
          op.req, *op.view, op.flags, [this](luxir::SearchResponse* r) -> luxir::api::DocList& {
            return *slotArm<luxir::api::DocList>(r);
          },
          (int64_t)ranked.size(), [this](int64_t i) { return ranked[(size_t)i]; },
          [](int64_t) { return 0.0f; }, (int64_t)ranked.size(), sop.fields, 0, 0, true, false,
          luxir::api::DocFormat{}, onlyInFinalResponse() ? luxir::DocEmission::FINAL_RESPONSE : luxir::DocEmission::STREAM,
          {}, false, false, extraColumns);
    }
  };

  Calculator* createCalculator(Calculator* parent, int64_t slot, int64_t numSlots,
                               const luxir::StructuralConstraint* structural) override {
    return new Calc(*this, parent, slot, numSlots, structural);
  }
};

inline luxir::SearchOp* makeSampleDocs(luxir::PluginOpContext& ctx) {
  ctx.node().pluginState<NodeState>("example")->ops++;
  auto* op = luxir::arenaCreate<SampleDocsOp>(ctx.req.arena, ctx.req, ctx.view, ctx.name);
  op->ids = ctx.params.getStringList("ids");
  op->fields = ctx.params.getStringList("fields");
  if (ctx.params.has("rank_names")) op->rankNames = ctx.params.getStringList("rank_names");
  ctx.params.rejectUnknown();
  ctx.addSubs(*op);
  return op;
}

// query_count returns the number of matches within its input domain.
class QueryCountOp final : public luxir::SearchOp {
  luxir::Query& query;
  luxir::Query::PlanningContext& planning;
  // The unscored root weight, bound in materialize().
  luxir::Query::Weight* weight = nullptr;

public:
  QueryCountOp(luxir::SearchRequest& req, const std::shared_ptr<luxir::IndexReader>& view,
               std::string_view name, luxir::Query& query, luxir::Query::PlanningContext& planning)
    : SearchOp(req, view, name), query(query), planning(planning) {}

  void materialize() override {
    auto* context = luxir::Query::Context::create(&req.arena, planning);
    weight = context->createRootWeight(query, 0);
    if (weight->needsPrepare()) throw luxir::RequestError("query_count requires a segment-local query");
  }

  void releaseSegmentState(luxir::IndexReader::Segment& segment) noexcept override {
    if (segmentStateRetained(segment)) return;
    if (weight != nullptr) weight->releaseSegmentState(segment);
    SearchOp::releaseSegmentState(segment);
  }

  class Calc final : public Calculator {
    std::atomic<int64_t> total = 0;
    // The last segment emits the total after all segments have contributed.
    std::atomic<size_t> remaining;

  public:
    Calc(QueryCountOp& op, Calculator* parent, int64_t slot, int64_t numSlots,
         const luxir::StructuralConstraint* structural)
      : Calculator(op, parent, slot, numSlots, structural), remaining(op.view->segments().size()) {}

    luxir::api::Val* getTargetForSub(luxir::SearchResponse*, SearchOp&) override {
      std::unreachable();
    }

    void calc(luxir::FanoutScope*, int32_t segnum, luxir::DomainHandle domain) override {
      if (segnum >= 0) {
        auto& segment = op.view->segments()[(size_t)segnum];
        auto release = luxir::scope_guard([&]() noexcept { releaseSegmentState(segment); });
        auto guard = luxir::MemPool::threadLocalPoolGuard();
        auto& pool = guard.pool();
        auto* supplier = ((QueryCountOp&)op).weight->scorerSupplier(pool, segment);
        total.fetch_add(luxir::QueryPrep::countSegment(
            pool, supplier, domain.get(), segment.maxDoc()), std::memory_order_relaxed);
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
      }
      *slotArm<int64_t>(nullptr) = total.load(std::memory_order_relaxed);
    }
  };

  Calculator* createCalculator(Calculator* parent, int64_t slot, int64_t numSlots,
                               const luxir::StructuralConstraint* structural) override {
    return new Calc(*this, parent, slot, numSlots, structural);
  }
};

inline luxir::SearchOp* makeQueryCount(luxir::PluginOpContext& ctx) {
  const auto* param = ctx.params.get("query");
  if (param == nullptr) ctx.params.fail("query", "is required");
  ctx.params.rejectUnknown();
  if (!ctx.proto.ops.empty()) throw luxir::RequestError("query_count does not accept child operations");
  auto* query = ctx.parseQuery(*param);
  return luxir::arenaCreate<QueryCountOp>(
      ctx.req.arena, ctx.req, ctx.view, ctx.name, *query, ctx.planning());
}

// domain_count returns the number of documents in its input domain. Under a
// numeric field facet it binds to the facet's value column and counts every
// returned bucket in one pass (NumericFacetColumnSource).
class DomainCountOp final : public luxir::SearchOp {
public:
  // Column passes run, for tests.
  static inline std::atomic<int64_t> replays{0};

  DomainCountOp(luxir::SearchRequest& req, const std::shared_ptr<luxir::IndexReader>& view, std::string_view name)
    : SearchOp(req, view, name) {}

  class Calc final : public Calculator {
    std::atomic<int64_t> total = 0;
    std::atomic<size_t> remaining;

  public:
    Calc(DomainCountOp& op, Calculator* parent, int64_t slot, int64_t numSlots)
      : Calculator(op, parent, slot, numSlots), remaining(op.view->segments().size()) {}

    luxir::api::Val* getTargetForSub(luxir::SearchResponse*, SearchOp&) override { std::unreachable(); }

    void write(int64_t count) { *slotArm<int64_t>(nullptr) = count; }

    void calc(luxir::FanoutScope*, int32_t segnum, luxir::DomainHandle domain) override {
      if (segnum >= 0) {
        int32_t maxDoc = op.view->segments()[(size_t)segnum].maxDoc();
        total.fetch_add(domain.get() != nullptr ? domain.get()->card() : maxDoc, std::memory_order_relaxed);
        if (remaining.fetch_sub(1, std::memory_order_acq_rel) != 1) return;
      }
      write(total.load(std::memory_order_relaxed));
    }
  };

  // Counts each bucket's documents: a document with several values of one
  // bucket counts once.
  class Replay final : public luxir::FacetChildExecutor {
    DomainCountOp& op;
    Calculator& parent;
    luxir::NumericFacetColumnSource source;

  public:
    Replay(DomainCountOp& op, Calculator& parent, const luxir::NumericFacetColumnSource& source)
      : op(op), parent(parent), source(source) {}

    luxir::FacetFeedKind feedKind() const override { return luxir::FacetFeedKind::NUMERIC_COLUMN_REPLAY; }
    bool dominatesBucketDomains() const override { return true; }

    void execute() override {
      replays.fetch_add(1, std::memory_order_relaxed);
      boost::unordered_flat_map<int64_t, int32_t> ownerOf;
      for (const auto& bucket : source.buckets) ownerOf.emplace(bucket.key, bucket.owner.value);
      std::vector<int64_t> counts(source.buckets.size());
      std::vector<int32_t> owners;
      for (size_t segnum = 0; segnum < source.domains.size(); segnum++) {
        auto& segment = op.view->segments()[segnum];
        const auto* info = source.segInfos.at(segnum);
        if (info == nullptr || info->numberColumn() == nullptr) continue;
        luxir::IntColReader column(segment.postingsReader(), *info);
        int64_t missing = 0;
        int32_t current = -1;
        auto flush = [&] {
          std::ranges::sort(owners);
          owners.erase(std::unique(owners.begin(), owners.end()), owners.end());
          for (int32_t owner : owners) counts[(size_t)owner]++;
          owners.clear();
        };
        luxir::forEachIntColValue(source.domains[segnum].get(), column, segment.maxDoc(), missing,
                                  [&](int32_t doc, int64_t value) {
                                    if (doc != current) flush();
                                    current = doc;
                                    auto it = ownerOf.find(value);
                                    if (it != ownerOf.end()) owners.push_back(it->second);
                                  });
        flush();
      }
      for (const auto& bucket : source.buckets) {
        Calc calc(op, &parent, bucket.output.value, (int64_t)source.buckets.size());
        calc.write(counts[(size_t)bucket.owner.value]);
      }
    }
  };

  Calculator* createCalculator(Calculator* parent, int64_t slot, int64_t numSlots,
                               const luxir::StructuralConstraint*) override {
    return new Calc(*this, parent, slot, numSlots);
  }

  bool canEmitAsBucketChild() const override { return true; }

  luxir::FacetChildExecutor* bindFacetChild(const luxir::FacetChildContext& context) override {
    if (context.numericColumn == nullptr || inputDomain != nullptr || bucketDomain != nullptr) return nullptr;
    return new Replay(*this, context.parent, *context.numericColumn);
  }
};

inline luxir::SearchOp* makeDomainCount(luxir::PluginOpContext& ctx) {
  ctx.params.rejectUnknown();
  if (!ctx.proto.ops.empty()) throw luxir::RequestError("domain_count does not accept child operations");
  return luxir::arenaCreate<DomainCountOp>(ctx.req.arena, ctx.req, ctx.view, ctx.name);
}

}  // namespace example
