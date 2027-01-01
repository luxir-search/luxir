// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "SearchOp.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/search/DomainVariantPlan.h"
#include "luxir/util/Signal.h"

namespace luxir {

class RootOp : public SearchOp {
public:
  Query::PlanningContext* planning = nullptr;
  Query::Context* weightContext = nullptr;
  DomainVariantPlan domainVariants;

  RootOp(SearchRequest& req) : SearchOp(req, req.reader, "root") {
  }

  void declareReads(ReadDeclarer& reads) const override;
  // Build the context, weights and filter uses for the root domain variants.
  void materialize() override;

  void releaseSegmentState(IndexReader::Segment& segment) noexcept override {
    domainVariants.releaseSegmentState(segment);
    SearchOp::releaseSegmentState(segment);
  }

  class Calc final : public SearchOp::Calculator {
    std::vector<std::unique_ptr<Calculator>> subCalcs;
    std::vector<size_t> subCalcVariants;
    std::vector<DomainHandle> domains;

  public:
    // The calculators of earlier rounds, whose results are in the response.
    std::shared_ptr<void> earlier;

    Calc(RootOp& op, SearchOp::Calculator* parent, int64_t slot, int64_t numSlots,
        const StructuralConstraint* structural = nullptr)
      : SearchOp::Calculator(op, parent, slot, numSlots, structural) {}

    luxir::api::Val* getTargetForSub(SearchResponse* resp, SearchOp& sub) override {
      if (auto found = op.req.placed.find(sub.name); found != op.req.placed.end()) {
        assert(resp == op.req.lastResponse);
        return &found->second.result;
      }
      // Top-level ops map: one Val per op of the request, whatever this round runs.
      return build::opsSlot(resp->proto.ops, op.req.proto.ops.size(), sub.name, resp->mr);
    }

    // The list runs again in the next round, without what it holds from this one.
    void drop(std::string_view name) {
      for (auto& calc : subCalcs) {
        if (calc && calc->getOp().name == name) calc.reset();
      }
    }

    void calc(
        FanoutScope* tg, int32_t segnum,
        DomainHandle domain) override {
      unused(tg);
      unused(segnum);
      unused(domain);
      assert(false);
      std::unreachable();
    }

    void calcAll(
        FanoutScope* tg,
        std::span<const DomainHandle> domains) override {
      unused(tg);
      unused(domains);
      assert(false);
      std::unreachable();
    }

    void start(FanoutScope* tg) {
      auto& root = static_cast<RootOp&>(op);
      assert(subCalcs.empty());
      subCalcs.reserve(op.subOps.size());
      if (!root.domainVariants.empty()) {
        subCalcVariants.reserve(op.subOps.size());
      }
      for (auto [key, subOp] : op.subOps) {
        auto* subCalc = subOp->createCalculator(this, -1);
        subCalcs.emplace_back(subCalc);
        if (!root.domainVariants.empty()) {
          subCalcVariants.push_back(
              root.domainVariants.variantForChild(key));
        }
      }

      const auto& segs = op.view->segments();
      domains.reserve(segs.size());
      for (auto& seg : segs) {
        // Start each segment in its canonical live domain.
        domains.push_back(DomainHandle::pinned(seg.liveDocSet(), op.view).scoped(seg));
      }

      if (root.domainVariants.empty()) {
        task_group_fanout(domains.empty() ? nullptr : tg, subCalcs.size(), [&](size_t child) {
          auto* subCalc = subCalcs[child].get();
          return [this, subCalc, tg]() {
            Signal::emit("searchRootChildStart", subCalc);
            subCalc->acceptAll(tg, domains);
          };
        });
        return;
      }

      assert(root.planning != nullptr);
      auto& plan = root.domainVariants;
      std::vector<DocSet*> liveViews;
      liveViews.reserve(domains.size());
      for (const auto& domain : domains) liveViews.push_back(domain.get());
      Query::Weight::PrepareContext prepareContext{*op.view, liveViews, tg, &op.record};
      auto prepared = plan.preparePredicates(prepareContext);
      auto release = scope_guard([&]() noexcept {
        for (auto& segment : op.view->segments()) {
          for (const auto& source : prepared) source.releaseSegmentState(segment);
        }
      });
      auto reserve = [&](const IndexReader::Segment& segment) {
        return plan.reserveVariantPreparation(op.req.memoryTracker, segment.maxDoc(),
            "root domain source segment " + std::to_string(segment.ord));
      };
      DomainVariantPlan::ScopedSources scoped(plan, *op.view, tg, &op.record, op.req.memoryTracker, reserve, false);
      std::vector<std::span<const DomainHandle>> consumingExtras(plan.sourceCount());
      std::vector<size_t> resetExtraSources;
      for (size_t source = 0; source < plan.sourceCount(); source++) {
        if (plan.sourceIsExtra(source) && plan.sourceWeight(source)->consumesDomain()) {
          consumingExtras[source] = scoped.resolve(source, domains);
        }
        if (plan.sourceIsResetExtra(source)) resetExtraSources.push_back(source);
      }
      auto materialize = [&](size_t source, size_t segnum, DomainVariantPlan::Reservation& reservation) {
        if (!consumingExtras[source].empty()) return consumingExtras[source][segnum];
        auto& segment = op.view->segments()[segnum];
        auto set = QueryPrep::materializeEffectiveFilter(prepared[source], *op.view, segment, domains[segnum].get());
        if (set.get() != nullptr && set.isDeliverable()) reservation.grow(set.get()->ramBytesUsed());
        return std::move(set).pinnedWith(root.planning->filterUses);
      };

      std::vector<std::shared_ptr<DomainVariantPlan::Reservation>>
          reservations(domains.size());
      std::vector<std::vector<DomainHandle>> extraSets(
          domains.size(), std::vector<DomainHandle>(plan.sourceCount()));
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        auto& segment = op.view->segments()[segnum];
        std::string detail = "root segment " + std::to_string(segnum);
        reservations[segnum] = plan.reserveProduction(
            op.req.memoryTracker, segment.maxDoc(), detail);
        root.planning->filterUses->enableRoutedAccounting(
            segnum, op.req.memoryTracker, detail);
        for (size_t source : resetExtraSources) {
          extraSets[segnum][source] = materialize(source, segnum, *reservations[segnum]);
        }
      }

      size_t variantCount = plan.variantCount();
      std::vector<std::vector<DomainHandle>> eligibility(
          domains.size(), std::vector<DomainHandle>(variantCount));
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        for (size_t variant = 1; variant < variantCount; variant++) {
          if (plan.frame(variant)
              != DomainVariantPlan::Frame::RESET) {
            continue;
          }
          std::vector<DomainHandle> parts;
          parts.push_back(domains[segnum]);
          for (size_t source : plan.extraSources(variant)) {
            parts.push_back(extraSets[segnum][source]);
          }
          eligibility[segnum][variant] = DomainVariantPlan::compose(
              std::move(parts));
        }
      }

      auto preparedVariants = plan.prepareResetVariants(prepared, eligibility, scoped);

      std::vector<std::vector<DomainHandle>> produced;
      produced.reserve(domains.size());
      for (size_t segnum = 0; segnum < domains.size(); segnum++) {
        auto& segment = op.view->segments()[segnum];
        auto releaseSegment = scope_guard([&]() noexcept {
          for (const auto& source : prepared) source.releaseSegmentState(segment);
        });
        auto reservation = reservations[segnum];
        auto sourceSet = [&](size_t source) {
          if (plan.sourceIsResetExtra(source)) return extraSets[segnum][source];
          return materialize(source, segnum, *reservation);
        };

        std::vector<DomainHandle> variants(
            plan.variantCount());
        variants[0] = domains[segnum];
        for (size_t variant = 1; variant < variants.size(); variant++) {
          if (preparedVariants.ready[variant] != 0) {
            variants[variant] =
                preparedVariants.domains[segnum][variant];
            continue;
          }
          std::vector<DomainHandle> parts;
          if (plan.frame(variant)
              == DomainVariantPlan::Frame::INHERIT) {
            parts.push_back(domains[segnum]);
          } else {
            parts.push_back(sourceSet(plan.resetSource(variant)));
          }
          for (size_t source : plan.extraSources(variant)) {
            parts.push_back(sourceSet(source));
          }
          variants[variant] = DomainVariantPlan::compose(
              std::move(parts));
        }
        plan.retainReservation(variants, reservation);
        produced.push_back(std::move(variants));
      }

      assert(subCalcs.size() == subCalcVariants.size());
      task_group_fanout(domains.empty() ? nullptr : tg, subCalcs.size(), [&](size_t child) {
        std::vector<DomainHandle> childDomains(domains.size());
        size_t variant = subCalcVariants[child];
        for (size_t segnum = 0; segnum < domains.size(); segnum++) {
          childDomains[segnum] = produced[segnum][variant];
        }
        auto* subCalc = subCalcs[child].get();
        return [subCalc, tg, childDomains = std::move(childDomains)]() {
          Signal::emit("searchRootChildStart", subCalc);
          subCalc->acceptAll(tg, childDomains);
        };
      });
    }
  };

  Calc* createCalculator(
      Calculator* parent, int64_t slot = -1, int64_t numSlots = -1,
      const StructuralConstraint* structural = nullptr) override {
    assert(parent == nullptr);
    return new Calc(*this, nullptr, slot, numSlots, structural);
  }

};

}
