// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/ProtobufSearchParser.h"
#include "luxir/api/settings_merge.h"
#include "luxir/search/MatchKeys.h"
#include "luxir/search/NamedQueries.h"
#include "luxir/search/Highlighter.h"

#include "luxir/util/proto.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <ranges>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include "luxir/api/RequestFlags.h"
#include "luxir/search/SearchOpRegistry.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/RowVectorReplay.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/query/ParseContext.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/search/ops/SearchOp.h"
#include "luxir/search/ops/FacetOp.h"
#include "luxir/search/ops/StrFacetOp.h"
#include "luxir/search/ops/CompositeFacetOp.h"
#include "luxir/search/ops/ExprStatsOp.h"
#include "luxir/search/ops/FusionOp.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/query/AllQuery.h"
#include "luxir/query/ToParentQuery.h"
#include "luxir/query/BoostQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/FittedTerms.h"
#include "luxir/query/SimpleQueryLowering.h"
#include "luxir/search/RangeFacetGrid.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/query/ForcePrepareQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/ProtobufQueryParser.h"

#include "luxir/query/QueryBuilder.h"
#include "luxir/query/QueryShape.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/util/NumericUtils.h"
#include "luxir/util/Overloaded.h"
#include "luxir/value/ValueExprParser.h"
#include "luxir/value/AggregateExprParser.h"

namespace luxir {

// The whole parser body. It is file-local: it has to name every request type (all of ops/,
// query/ and value/), and nothing outside this TU needs any of it - callers construct a
// ProtobufSearchParser and call parse(). Keeping this in the header cost every including TU
// ~12s of frontend and ~2GB of peak RSS.
namespace {

struct FacetParsePlan {
  FacetReq* execution = nullptr;
  std::span<Query*> bucketQueries;
  std::span<const size_t> selectedBuckets;
  Query::PlanningContext* planning = nullptr;
  // Whether the selection's derived filter was planned. Selected bucket
  // queries are normally validated through that filter; when it is elided
  // (no consumer), the facet-side sweep must validate them instead.
  bool refinerPlanned = true;
};

// Prefix for every error about the fusion named `fusionName`.
std::string fusionPrefix(std::string_view fusionName) {
  return "fusion '" + std::string(fusionName) + "': ";
}

// Resolve Fusion.weights (named at the API boundary) into one weight per
// source, aligned with `sourceNames` (the source execution order), so no
// fusion method depends on map ordering. Shared by every fusion method.
// Unlisted sources get weight 1. Rejects names that are not sources,
// negative, non-finite, or out-of-float-range weights, and a configuration
// with no weight > 0.
// A zero entry means the caller should disable that source.
std::vector<double> resolveSourceWeights(
    std::string_view fusionName,
    const luxir::api::map_view<std::string_view, double>& weights,
    std::span<const std::string_view> sourceNames) {
  std::vector<double> resolved(sourceNames.size(), 1.0);
  for (const auto& [key, weight] : lastWins(weights)) {
    auto it = std::ranges::find(sourceNames, key);
    if (it == sourceNames.end()) {
      throw std::runtime_error(fusionPrefix(fusionName)
          + "weights names unknown source '" + std::string(key) + "'");
    }
    // Scores are float, so a weight must also be finite as a float.
    if (!std::isfinite(*weight) || *weight < 0
        || *weight > (double)std::numeric_limits<float>::max()) {
      throw std::runtime_error(fusionPrefix(fusionName) + "weight for source '"
          + std::string(key) + "' must be finite, >= 0, and within float range");
    }
    resolved[(size_t)(it - sourceNames.begin())] = *weight;
  }
  if (std::ranges::none_of(resolved, [](double w) { return w > 0; })) {
    throw std::runtime_error(fusionPrefix(fusionName)
        + "at least one source weight must be > 0");
  }
  return resolved;
}

// Validate one linear-fusion normalization spec (LinearFusion or a
// SourceNormalization entry; `what` names it in errors) into a Normalizer.
// Parameters belong to their normalization: min and max to fixed, which
// requires both, and scale and midpoint to sigmoid.
template <class Spec>
FusionOp::Normalizer resolveNormalizer(std::string_view fusionName, const std::string& what,
                                       const Spec& spec) {
  using Normalization = FusionOp::Normalization;
  auto fail = [&](const std::string& msg) {
    throw std::runtime_error(fusionPrefix(fusionName) + what + msg);
  };
  FusionOp::Normalizer n;
  n.kind = spec.normalization.value_or(api::LinearFusion::Normalization::MIN_MAX);
  if ((int)n.kind < (int)Normalization::MIN_MAX || (int)n.kind > (int)Normalization::SIGMOID) {
    fail(" has unsupported normalization " + std::to_string((int)n.kind));
  }
  bool fixed = n.kind == Normalization::FIXED;
  bool sigmoid = n.kind == Normalization::SIGMOID;
  if (!fixed && (spec.min.has_value() || spec.max.has_value())) {
    fail(": min and max apply only to fixed normalization");
  }
  if (!sigmoid && (spec.scale.has_value() || spec.midpoint.has_value())) {
    fail(": scale and midpoint apply only to sigmoid normalization");
  }
  auto inFloatRange = [](double x) {
    return std::isfinite(x) && std::abs(x) <= (double)std::numeric_limits<float>::max();
  };
  if (fixed) {
    if (!spec.min.has_value() || !spec.max.has_value()) {
      fail(": fixed normalization requires min and max");
    }
    n.min = *spec.min;
    n.max = *spec.max;
    if (!inFloatRange(n.min) || !inFloatRange(n.max) || !(n.max > n.min)) {
      fail(": fixed min and max must be finite, within float range, and max > min");
    }
  }
  if (sigmoid) {
    n.scale = spec.scale.value_or(1.0);
    n.midpoint = spec.midpoint.value_or(0.0);
    if (!std::isfinite(n.scale) || !(n.scale > 0)) {
      fail(": sigmoid scale must be finite and > 0");
    }
    if (!std::isfinite(n.midpoint)) fail(": sigmoid midpoint must be finite");
  }
  return n;
}

// One Normalizer per source, aligned with `sourceNames`: LinearFusion's own
// spec, replaced by a per_source entry where one names the source.
std::vector<FusionOp::Normalizer> resolveSourceNormalizers(
    std::string_view fusionName, const luxir::api::LinearFusion& linear,
    std::span<const std::string_view> sourceNames) {
  std::vector<FusionOp::Normalizer> resolved(
      sourceNames.size(), resolveNormalizer(fusionName, "linear", linear));
  for (const auto& [key, spec] : lastWins(linear.per_source)) {
    auto it = std::ranges::find(sourceNames, key);
    if (it == sourceNames.end()) {
      throw std::runtime_error(fusionPrefix(fusionName)
          + "linear.per_source names unknown source '" + std::string(key) + "'");
    }
    resolved[(size_t)(it - sourceNames.begin())] = resolveNormalizer(
        fusionName, "linear.per_source '" + std::string(key) + "'", **spec);
  }
  return resolved;
}

// LinearFusion's validated combination and missing-source policy.
struct LinearCombination {
  FusionOp::Combination combination = FusionOp::Combination::SUM;
  FusionOp::Missing missing = FusionOp::Missing::ZERO;
  double missingValue = 0;
};

// missing_value belongs to missing VALUE, which requires it.
LinearCombination resolveCombination(std::string_view fusionName,
                                     const luxir::api::LinearFusion& linear) {
  using Combination = FusionOp::Combination;
  using Missing = FusionOp::Missing;
  auto fail = [&](const std::string& msg) {
    throw std::runtime_error(fusionPrefix(fusionName) + "linear" + msg);
  };
  LinearCombination resolved{linear.combination.value_or(Combination::SUM), linear.missing.value_or(Missing::ZERO), 0};
  if ((int)resolved.combination < (int)Combination::SUM
      || (int)resolved.combination > (int)Combination::HARMONIC_MEAN) {
    fail(" has unsupported combination " + std::to_string((int)resolved.combination));
  }
  if ((int)resolved.missing < (int)Missing::ZERO || (int)resolved.missing > (int)Missing::VALUE) {
    fail(" has unsupported missing " + std::to_string((int)resolved.missing));
  }
  if (resolved.missing == Missing::VALUE) {
    if (!linear.missing_value.has_value()) fail(": missing value requires missing_value");
    resolved.missingValue = *linear.missing_value;
    if (!std::isfinite(resolved.missingValue)
        || std::abs(resolved.missingValue) > (double)std::numeric_limits<float>::max()) {
      fail(": missing_value must be finite and within float range");
    }
  } else if (linear.missing_value.has_value()) {
    fail(": missing_value applies only to missing value");
  }
  return resolved;
}

// Also used before ops are constructed: domains and selections belong to the
// child's options even though its parent pointer does not exist yet.
struct OpParseContext {
  uint64_t flags = 0;

  OpParseContext child(const api::SearchOp& op, std::string_view name) const {
    try {
      return {RequestFlags::resolve(flags, op.flags, op.flags_set, RequestFlags::Level::OP)};
    } catch (const RequestError& error) {
      throw RequestError("op '" + std::string(name) + "': " + error.what());
    }
  }
};

struct SearchParserImpl {
  SearchRequest& req;
  const std::span<ListStep* const> repeats;  // The lists of a later round; none in the first.
  ParseView parseView;
  OpParseContext options;
  TopDocsReq* firstQuery = nullptr;
  // Clause names: one scope per result list (a TopDocs, or a Fusion with its
  // sources), and the request's for names outside any list.
  NamedClauses requestNames;
  NamedClauses* names = &requestNames;
  std::unordered_map<const void*, const NamedClauses*> listNames;  // by TopDocs or Fusion
  size_t nonDefaultDomainVariants = 0;
  std::unordered_map<const api::SearchOp*, FacetParsePlan> preparedFacets;
  const CollapsePlan* enclosingCollapse = nullptr;
  const CollapsePlan* inheritedFacetMeasure = nullptr;
  std::span<ParsedFilter>* owningList = nullptr;
  std::string_view owningListChild;
  bool inBucket = false;
  std::vector<std::shared_ptr<const FacetGroupPlan>> facetGroupPlans;
  // Root-level ops are depth 1. Ops nested past the configured cap are rejected
  // in addSubs, the single funnel for op recursion.
  const int maxOpDepth;
  static constexpr size_t MAX_RANGE_BUCKETS = 100000;

  enum class OpsPlacement : uint8_t {
    REQUEST_ROOT,
    TOP_DOCS,
    FACET_BUCKET,
    GROUP_BUCKET,
    FUSION,
    PLUGIN,
  };

  struct ParsedFences {
    std::span<const int64_t> values;
    int64_t affineGap = 0;
    bool affine = false;
    std::span<const RangeFacetRun> runs;
  };

  struct ParsedDomain {
    Query* query = nullptr;
    bool applyParentFilters = false;
    std::vector<Query*> filters;
  };

  using ParsedDomains =
      std::unordered_map<std::string_view, ParsedDomain>;

  // The request's named-op maps (SearchRequest.ops, TopDocs.ops, FieldFacet.ops,
  // RangeFacet.ops) all share this non-owning type: a span of (name, SearchOp
  // view) pairs over the request bytes (luxir::api::map_view<sv, indirect_view<SearchOp>>).
  using OpsMap = decltype(ReqProto::ops);

  // A typed_facet, from when its list is parsed until all lists are.
  struct PendingMenu {
    std::string_view list;
    std::string_view name;
    const api::SearchOp* op;
    const api::InstantQuery* box;
    OpParseContext options;
    std::vector<Query*> filters = {};  // those of the list that hold for the menu
    std::span<FirstFoundQuery* const> choices = {};  // how the list reads the typed values
    Query::PlanningContext* listPlanning = nullptr;
  };

  struct ListChildren {
    OpsMap visible;  // the ops that run in the list
    std::string_view menuName;
    PendingMenu* menu = nullptr;  // in the first round only
  };

  std::vector<PendingMenu> menus;

  void warnOnce(std::string_view code, const std::string& message) {
    req.record->warnOnce(code, message);
  }

  static std::optional<CalendarUnit> calendarUnit(
      api::CalendarGap::Unit unit) {
    using Unit = api::CalendarGap::Unit;
    switch (unit) {
      case Unit::DAY: return CalendarUnit::DAY;
      case Unit::WEEK: return CalendarUnit::WEEK;
      case Unit::MONTH: return CalendarUnit::MONTH;
      case Unit::QUARTER: return CalendarUnit::QUARTER;
      case Unit::YEAR: return CalendarUnit::YEAR;
      case Unit::UNKNOWN: return std::nullopt;
    }
    return std::nullopt;
  }

  ParsedFences makeGridFences(std::string_view facetName,
                              const RangeFacetGrid& grid,
                              int64_t lo, int64_t hi, bool clip) {
    try {
      auto built = grid.fences(lo, hi, clip, MAX_RANGE_BUCKETS);
      for (int64_t civil : built.skippedCivil) {
        warnOnce("calendar_bucket_skipped",
            "facet '" + std::string(facetName) + "': calendar bucket "
            + formatEpochMillisIso8601(civil).substr(0, 10)
            + " skipped: no such local day in " + grid.timeZone().name());
      }
      auto fences = req.requestPool.make_span<int64_t>(built.values.size());
      std::copy(built.values.begin(), built.values.end(), fences.begin());
      std::span<RangeFacetRun> runs;
      if (!built.affineGap) {
        auto compressed = grid.runs(built.values);
        if (!compressed.empty()) {
          runs = req.requestPool.make_span<RangeFacetRun>(compressed.size());
          std::copy(compressed.begin(), compressed.end(), runs.begin());
        }
      }
      return {fences, built.affineGap, built.affineGap != 0, runs};
    } catch (const std::runtime_error& error) {
      throw std::runtime_error("facet '" + std::string(facetName) + "': " + error.what());
    }
  }

public:
  // The provided pool will be used to store the parsed query tree.
  // We need access to the schema to figure out what types of queries to produce?
  // Both the pool and any parsed protobuf objects must outlive the query tree.

  const std::shared_ptr<IndexReader>& view() const { return parseView.reader(); }

  SearchParserImpl(SearchRequest& req, std::span<ListStep* const> repeats)
    : req(req), repeats(repeats), parseView(*req.schema, req.resolvedFields, &req.reader, &req), maxOpDepth(req.searchConfig.max_op_depth) {
  }

  Query::PlanningContext* createPlanningContext(std::string_view opName) {
    auto* planning = req.createPlanningContext(*view());
    planning->opName = opName;
    return planning;
  }

  // A new name scope for one result list, the current one until restored.
  NamedClauses& openNames(const void* list) {
    auto* scope = luxir::arenaCreate<NamedClauses>(req.arena);
    names = scope;
    listNames[list] = scope;
    return *scope;
  }

  // The clause of `scope` a row operation or matched_queries names, which
  // must be part of the list's query or filters.
  static const NamedClause& listClause(const NamedClauses& scope, std::string_view name,
                                       std::string_view what) {
    auto found = scope.find(name);
    if (found == scope.end() || !found->second.inList) {
      throw RequestError(std::string(what) + " '" + std::string(name)
          + "': no clause of this list's query or filters has that name");
    }
    return found->second;
  }

  // The clauses `spec` asks one ranked list (its names `scope`) to report. A
  // clause that consumes its domain is tested within the filters that list
  // applies to it: `filters` of its own TopDocs and the fusion's `shared`.
  template <class FiltersOf>
  std::vector<NamedQueries::Clause> matchedClauses(const api::MatchedQueries& spec, const NamedClauses& scope,
                                                   FiltersOf&& filtersOf,
                                                   std::span<const ParsedFilter> shared) {
    std::vector<std::pair<std::string_view, const NamedClause*>> selected;
    if (spec.names.empty()) {
      for (const auto& [name, clause] : scope) {
        if (clause.inList && clause.path == view()->path()) selected.emplace_back(name, &clause);
      }
    } else {
      for (std::string_view name : spec.names) {
        const auto& clause = listClause(scope, name, "matched_queries");
        if (clause.path != view()->path()) {
          throw RequestError("matched_queries '" + std::string(name)
              + "': the clause selects rows of another view ('" + clause.path + "')");
        }
        if (std::ranges::find(selected, name, &decltype(selected)::value_type::first) == selected.end()) {
          selected.emplace_back(name, &clause);
        }
      }
    }
    std::vector<NamedQueries::Clause> out;
    for (auto [name, clause] : selected) {
      // A prohibited clause never matches a hit.
      if (clause->prohibited) continue;
      NamedQueries::Clause reported{name, clause->query, nullptr, 1.0f, std::nullopt};
      if (logicalConsumesDomain(*clause->query)) {
        // A filter is selected within the list's input domain, beside the
        // other filters; a query clause within all of them.
        std::vector<Query*> within;
        if (!clause->inFilter) {
          if (clause->list) for (const auto& filter : filtersOf(clause->list)) within.push_back(filter.query);
          for (const auto& filter : shared) within.push_back(filter.query);
        }
        if (!within.empty()) {
          std::array<Query*, 1> required{clause->query};
          reported.query = req.requestPool.make<BooleanQuery>(
              req.requestPool.copy_span(std::span<Query*>(required)), std::span<Query*>(), std::span<Query*>(),
              req.requestPool.copy_span(std::span<Query*>(within)));
        }
        Query* leaf = clause->query;
        for (;;) {
          if (leaf->getKind() == QueryKind::BOOST) {
            reported.boost *= ((BoostQuery*)leaf)->getBoost();
            leaf = ((BoostQuery*)leaf)->getChild();
          } else if (leaf->getKind() == QueryKind::CONSTANT_SCORE) {
            auto* constant = (ConstantScoreQuery*)leaf;
            if (!reported.constant) reported.constant = constant->getConstantScore() * reported.boost;
            leaf = constant->getChild();
          } else break;
        }
        if (leaf->getKind() == QueryKind::KNN) {
          auto& knn = *(KnnQuery*)leaf;
          if (!knn.selection) knn.selection = luxir::arenaCreate<KnnSelection>(req.arena);
          reported.selection = knn.selection;
        }
      }
      out.push_back(reported);
    }
    return out;
  }

  static void addDecorator(std::vector<HitDecoratorPlan>& decorators, std::string_view name,
                           std::shared_ptr<HitDecorator> added) {
    for (const auto& decorator : decorators) {
      if (decorator.decorator->columnName() == added->columnName()) {
        throw RequestError("a decorator already provides the " + std::string(added->columnName()) + " column");
      }
    }
    decorators.push_back({name, std::move(added), {}});
  }

  static void addNamedQueries(std::vector<HitDecoratorPlan>& decorators,
                              std::vector<NamedQueries::Clause> clauses, bool scores) {
    if (!clauses.empty()) {
      addDecorator(decorators, "matched_queries", std::make_shared<NamedQueries>(std::move(clauses), scores));
    }
  }

  void addHighlight(std::vector<HitDecoratorPlan>& decorators, const api::Highlight& spec,
                    Query::PlanningContext& planning, std::string_view name) {
    auto parse = createParseContext(name);
    parse.names = nullptr;
    Query* query = nullptr;
    if (spec.query) {
      query = ProtobufQueryParser(parse).parse(*spec.query);
      query->validateLogical(planning);
    }
    addDecorator(decorators, "highlight", makeHighlighter(req, parse.fields, spec, query));
  }

  ParseContext createParseContext(std::string_view name) {
    ParseContext parseContext{req.requestPool, *req.schema, req.arena,
        coerceContext(*req.timeZone), name, &req.record->warnings, &parseView, &req.engine.getNode()};
    parseContext.minLiteralPrefix = req.searchConfig.multiterm_min_prefix_length;
    parseContext.collapse = enclosingCollapse;
    parseContext.names = names;
    return parseContext;
  }

  CoerceContext coerceContext(const TimeZone& zone) const {
    return {req.dateMathNowEpochMillis, zone, RequestFlags::dateInputUnit(options.flags),
            (options.flags & RequestFlags::DECIMAL_SCALED) != 0};
  }

  RootOp* parse() {
    // A later round plans the domains of its lists once more. The request has
    // their charge and their report from the first, so these go into a record
    // that nobody reads. What this work examines is counted nowhere: in each
    // round at most what one request may.
    if (!repeats.empty()) req.record = luxir::arenaCreate<OpRecord>(req.arena, req, std::string_view{}, nullptr);
    auto parsed = scope_guard([&]() noexcept { req.record = req.records.front(); });
    req.flags = RequestFlags::resolve(0, req.proto.flags, req.proto.flags_set);
    options.flags = req.flags;
    RootOp& rootOp = *luxir::arenaCreate<RootOp>(req.arena, req);
    rootOp.parent = nullptr;
    rootOp.flags = options.flags;

    OpsMap ops = req.ops();
    if (!repeats.empty()) {
      auto again = req.requestPool.make_span<OpsMap::value_type>(repeats.size());
      size_t n = 0;
      for (const auto& entry : lastWins(ops)) {
        if (stepsOf(entry.first)) again[n++] = {entry.first, *entry.second};
      }
      assert(n == again.size());
      ops = OpsMap(again);
    }
    auto parseContext = createParseContext("root");
    ParsedDomains domains = parseChildDomains(ops, parseContext);
    if (!domains.empty()) {
      rootOp.planning = createPlanningContext("root");
      validateDomainQueries(domains, *rootOp.planning);
      rootOp.domainVariants.begin(0);
      addDomainVariants(
          ops, {}, domains, rootOp.planning,
          rootOp.domainVariants);
      req.addMaterializationStep(rootOp);
    }
    addSubs(rootOp, ops, 0, OpsPlacement::REQUEST_ROOT);
    for (const auto& menu : menus) addTypedFacet(rootOp, menu);
    return &rootOp;
  }

  // The steps of a list at the root of the request; null for an operation that
  // is not in this round.
  ListStep* stepsOf(std::string_view name) {
    if (repeats.empty()) return req.requestPool.make<ListStep>(name);
    auto found = std::ranges::find(repeats, name, &ListStep::name);
    return found == repeats.end() ? nullptr : *found;
  }

  // Op names appear in path-based addressing and URL overlays, so they are
  // restricted to path-safe characters.
  static void validateName(std::string_view name, const char* kind) {
    if (!api::validSearchName(name)) {
      throw std::runtime_error(std::string(kind) + " name '" + std::string(name) +
                               "' is invalid: names are restricted to [A-Za-z0-9_-]+");
    }
  }

  // Sibling metrics over one domain that read only bare columns, and share
  // one, run as their first op by name (ExprStatsOp::absorbColumnReader). An
  // op that joins no group and keeps only sketch states moves to `rest`,
  // which is left sorted by name.
  template <typename Candidate>
  static void fuseColumnReaders(std::span<const Candidate> candidates,
                                std::vector<Candidate>& rest) {
    struct Group {
      const Candidate* leader;
      std::vector<ExprStatsOp*> followers;
    };
    std::vector<Group> groups;
    for (const Candidate& candidate : candidates) {
      auto group = std::ranges::find_if(groups, [&](const Group& group) {
        return candidate.plan == group.leader->plan && candidate.variant == group.leader->variant
            && group.leader->op->canAbsorbColumnReader(*candidate.op);
      });
      if (group == groups.end()) {
        groups.push_back({&candidate, {}});
      } else {
        group->leader->op->absorbColumnReader(*candidate.op);
        group->followers.push_back(candidate.op);
      }
    }
    for (Group& group : groups) {
      if (group.followers.empty()) {
        if (group.leader->op->hasOnlyIndirectProducers()) rest.push_back(*group.leader);
        continue;
      }
      for (ExprStatsOp* follower : group.followers) follower->joinColumnReader(*group.leader->op);
    }
    std::ranges::sort(rest, {}, [](const Candidate& candidate) { return candidate.op->name; });
  }

  void groupExprStats(SearchOp& parent, OpsPlacement placement,
      const boost::unordered_flat_map<std::string_view, SearchOp*>& block) {
    if (disableAggregateSharingForTests || block.size() < 2) return;
    struct Candidate {
      ExprStatsOp* op;
      const DomainVariantPlan* plan;
      size_t variant;
    };
    const DomainVariantPlan* parentPlan = nullptr;
    if (placement == OpsPlacement::REQUEST_ROOT) {
      parentPlan = &static_cast<RootOp&>(parent).domainVariants;
    } else if (placement == OpsPlacement::TOP_DOCS) {
      parentPlan = &static_cast<TopDocsReq&>(parent).domainVariants;
    }
    // Column readers fuse only where every metric runs over a domain with its
    // own calculator. Field and range facets may instead fold their metrics
    // in the count pass (inline), which a fused leader cannot do for its
    // followers, so only query facets fuse below a facet.
    bool fuseColumns = placement == OpsPlacement::REQUEST_ROOT
        || placement == OpsPlacement::TOP_DOCS
        || (placement == OpsPlacement::FACET_BUCKET
            && dynamic_cast<QueryFacetReq*>(&parent) != nullptr);
    std::vector<Candidate> candidates;
    std::vector<Candidate> columnCandidates;
    for (auto& [name, child] : block) {
      auto* metric = dynamic_cast<ExprStatsOp*>(child);
      if (metric == nullptr) continue;
      bool columns = fuseColumns && metric->readsOnlyColumns();
      if (!columns && !metric->hasOnlyIndirectProducers()) continue;
      auto* plan = parentPlan ? parentPlan
          : child->bucketDomain ? &child->bucketDomain->variants : nullptr;
      size_t variant = plan ? plan->variantForChild(name) : 0;
      (columns ? columnCandidates : candidates).push_back(
          {metric, variant == 0 ? nullptr : plan, variant});
    }
    std::ranges::sort(columnCandidates, {}, [](const Candidate& candidate) {
      return candidate.op->name;
    });
    fuseColumnReaders<Candidate>(columnCandidates, candidates);
    std::vector<Candidate> leaders;
    for (const Candidate& candidate : candidates) {
      bool shared = false;
      for (const Candidate& leader : leaders) {
        if (candidate.plan == leader.plan && candidate.variant == leader.variant
            && candidate.op->shareProducersFrom(*leader.op)) {
          shared = true;
          break;
        }
      }
      if (!shared) leaders.push_back(candidate);
    }
  }

  void addSubs(SearchOp& currOp, OpsMap ops, int depth,
               OpsPlacement placement,
               boost::unordered_flat_map<std::string_view, SearchOp*>* destination = nullptr,
               std::span<ParsedFilter>* listFilters = nullptr) {
    if (ops.empty()) return;
    if (depth >= maxOpDepth) {
      throw std::runtime_error("search operation nesting exceeds the maximum depth of "
                               + std::to_string(maxOpDepth));
    }
    bool entersList = placement == OpsPlacement::TOP_DOCS || placement == OpsPlacement::GROUP_BUCKET;
    auto* currentList = entersList
        ? (listFilters ? listFilters : &static_cast<TopDocsReq&>(currOp).filters) : nullptr;
    BucketDomainPlan* bucketPlan = nullptr;
    if (placement == OpsPlacement::FACET_BUCKET || placement == OpsPlacement::GROUP_BUCKET) {
      auto context = createParseContext(currOp.name);
      auto domains = parseChildDomains(ops, context);
      if (!domains.empty()) {
        std::vector<Query*> filters;
        auto* owner = placement == OpsPlacement::GROUP_BUCKET ? currentList : owningList;
        if (owner) for (const auto& filter : *owner) {
          if (placement == OpsPlacement::GROUP_BUCKET
              || std::ranges::find(filter.exceptOps, owningListChild) == filter.exceptOps.end()) {
            filters.push_back(filter.query);
          }
        }
        bucketPlan = luxir::arenaCreate<BucketDomainPlan>(req.arena, req.arena);
        bucketPlan->planning = createPlanningContext(currOp.name);
        validateDomainQueries(domains, *bucketPlan->planning);
        bucketPlan->variants.begin(0);
        if (std::ranges::any_of(domains, [](const auto& entry) { return entry.second.applyParentFilters; })) {
          std::vector<DomainVariantPlan::QuerySpec> sources;
          for (auto* filter : filters) {
            filter->validateLogical(*bucketPlan->planning);
            sources.push_back({filter, bucketPlan->planning->filterKey(*filter)});
          }
          bucketPlan->variants.addBucketResetFilters(sources);
        }
        addDomainVariants(ops, {}, domains, bucketPlan->planning, bucketPlan->variants);
        req.addMaterializationStep<&BucketDomainPlan::materialize, &BucketDomainPlan::declareReads>(*bucketPlan);
      }
    }
    for (auto& [name, searchOp] : lastWins(ops)) {
      // map values are indirect views over the request bytes; deref to the SearchOp.
      // lastWins() collapses duplicate op names (protobuf map dedup semantics).
      validateName(name, "op");
      if ((placement == OpsPlacement::FACET_BUCKET || placement == OpsPlacement::GROUP_BUCKET)
          && (name == "val" || name == "count" || name == "rank"
              || name == "singleton" || name == "missing")) {
        throw RequestError("reserved bucket/group op name: " + std::string(name));
      }
      if (placement == OpsPlacement::REQUEST_ROOT) req.record = &req.openRecord(name);
      SearchOp* sub;
      auto* nextList = entersList ? currentList : owningList;
      if (nextList && nextList->empty()) nextList = nullptr;
      auto nextChild = !entersList ? owningListChild
          : nextList && placement == OpsPlacement::TOP_DOCS ? name : std::string_view{};
      if (nextList != owningList || (nextList && nextChild != owningListChild)) {
        auto* oldList = owningList;
        auto oldChild = owningListChild;
        auto restore = scope_guard([&]() noexcept {
          owningList = oldList;
          owningListChild = oldChild;
        });
        owningList = nextList;
        owningListChild = nextChild;
        sub = parseOp(name, **searchOp, depth + 1, placement);
      } else {
        sub = parseOp(name, **searchOp, depth + 1, placement);
      }
      if (sub == nullptr) {
        continue; // skip this op
      }
      (destination ? *destination : currOp.subOps)[name] = sub;
      sub->parent = &currOp;
      if (bucketPlan && (**searchOp).domain) sub->bucketDomain = bucketPlan;
      // Inheriting filters use the incoming domain; only a reset (here or
      // below) needs recoverable identities and their prefix memo.
      if (((**searchOp).domain && (**searchOp).domain->query) || sub->needsStructuralScope) {
        sub->needsStructuralScope = true;
        currOp.needsStructuralScope = true;
      }
    }
    groupExprStats(currOp, placement, destination ? *destination : currOp.subOps);
  }

  static bool upwardPath(std::string_view to) { return to == ".." || to.starts_with("../"); }

  // The ancestor of the current view that `to` (.., ../.., ...) names; `what`
  // names the request field in errors.
  std::string ancestorPath(std::string_view to, std::string_view what) {
    size_t levels = 0;
    for (;;) {
      auto slash = to.find('/');
      if (to.substr(0, slash) != "..") {
        throw RequestError(std::string(what)
            + " requires .. at every upward step; sibling paths such as '../name' are reserved");
      }
      ++levels;
      if (slash == std::string_view::npos) break;
      to.remove_prefix(slash + 1);
    }
    std::string path(view()->path());
    while (levels--) {
      if (path.empty()) throw RequestError(std::string(what) + " cannot move above the root view");
      auto dot = path.rfind('.');
      path.resize(dot == std::string::npos ? 0 : dot);
    }
    return path;
  }

  std::string domainPath(std::string_view to) {
    if (to == "/") return {};
    if (to.empty()) throw RequestError("domain.to requires a path, .., or /");
    if (upwardPath(to)) return ancestorPath(to, "domain.to");
    if (to.find('/') != std::string_view::npos) {
      throw RequestError("domain.to uses dots to descend; '/' only separates .. steps or names the root view");
    }
    return parseView.fields.resolvePath(to).physicalName;
  }

  bool movesView(const api::Domain& domain) {
    return domain.to && domainPath(*domain.to) != view()->path();
  }

  SearchOp* parseOp(std::string_view name, const luxir::api::SearchOp& searchOp,
                    int depth, OpsPlacement placement) {
    bool previousBucket = inBucket;
    inBucket |= placement == OpsPlacement::FACET_BUCKET || placement == OpsPlacement::GROUP_BUCKET;
    auto restoreBucket = scope_guard([&]() noexcept { inBucket = previousBucket; });
    auto inherited = options;
    options = inherited.child(searchOp, name);
    auto restoreOptions = scope_guard([&]() noexcept { options = inherited; });
    auto* previousCollapse = enclosingCollapse;
    auto* previousMeasure = inheritedFacetMeasure;
    auto* previousList = owningList;
    auto restoreScope = scope_guard([&]() noexcept {
      enclosingCollapse = previousCollapse;
      inheritedFacetMeasure = previousMeasure;
      owningList = previousList;
    });
    if (searchOp.domain && searchOp.domain->replay) {
      throw RequestError("domain.replay '" + std::string(*searchOp.domain->replay) + "' is only supported in row_ops");
    }
    InputDomainPlan* input = nullptr;
    std::optional<ParseView::Scope> viewScope;
    if (searchOp.domain && movesView(*searchOp.domain)) {
      const auto& domain = *searchOp.domain;
      const auto& destination = req.pinView(domainPath(*domain.to));
      bool descending = destination->path().size() > view()->path().size();
      input = arenaCreate<InputDomainPlan>(req.arena, req.arena);
      input->mapping = {&req.ownershipRelation(descending ? *destination : *view(),
          descending ? *view() : *destination),
          descending ? RowRelation::Direction::EXPAND : RowRelation::Direction::PROJECT};

      enclosingCollapse = nullptr;
      inheritedFacetMeasure = nullptr;
      owningList = nullptr;
      viewScope.emplace(parseView, destination->path());
      auto context = createParseContext(name);
      auto parsed = parseDomain(domain, name, context);
      input->applyParentFilters = parsed.applyParentFilters;
      parsed.applyParentFilters = false;
      if (parsed.query || !parsed.filters.empty()) {
        input->planning = createPlanningContext(name);
        ParsedDomains domains;
        domains.emplace(name, std::move(parsed));
        validateDomainQueries(domains, *input->planning);
        input->variants.begin(0);
        addDomainRoute(name, &domains.at(name), [](size_t) { return false; },
                       input->planning, input->variants);
        req.addMaterializationStep<&InputDomainPlan::materialize, &InputDomainPlan::declareReads>(*input);
      }
    }
    if (searchOp.domain && placement == OpsPlacement::FUSION) {
      throw RequestError("domain is not supported under Fusion.ops");
    }
    if (searchOp.domain && placement == OpsPlacement::PLUGIN) {
      throw RequestError("domain is not supported under a plugin operation's ops");
    }
    // Exhaustive dispatch over the SearchOp oneof: a new arm is a compile error until handled.
    SearchOp* op = std::visit(luxir::overloaded{
      [&](const luxir::api::TopDocs& topDocs) -> SearchOp* {
        auto* oldCollapse = enclosingCollapse;
        auto* oldMeasure = inheritedFacetMeasure;
        auto restore = scope_guard([&]() noexcept {
          enclosingCollapse = oldCollapse;
          inheritedFacetMeasure = oldMeasure;
        });
        // An explicit domain supplies external eligibility, as for nested lists.
        auto topDocsPlacement = depth == 1 && !searchOp.domain
            ? TopDocsPlacement::ROOT_OP : TopDocsPlacement::NESTED_OP;
        ListChildren children{topDocs.ops, {}};
        for (const auto& [key, childView] : lastWins(topDocs.ops)) {
          const auto& child = **childView;
          if (!std::holds_alternative<api::TypedFacet>(child.kind)) continue;
          validateName(key, "op");
          if (!children.menuName.empty()) throw RequestError("top_docs takes at most one typed_facet");
          const auto* box = topDocs.query ? std::get_if<api::InstantQuery>(&topDocs.query->kind) : nullptr;
          if (topDocsPlacement != TopDocsPlacement::ROOT_OP || maxOpDepth < 2 || !box || topDocs.min_score) {
            throw RequestError("typed_facet needs a root top_docs with a direct instant_query and without domain or min_score");
          }
          if (child.domain && (child.domain->replay || movesView(*child.domain))) {
            throw RequestError("typed_facet requires a local domain");
          }
          children.menuName = key;
          if (repeats.empty()) children.menu = &menus.emplace_back(name, key, &child, box, options);
        }
        if (!children.menuName.empty()) {
          auto visible = req.requestPool.make_span<OpsMap::value_type>(topDocs.ops.size());
          auto end = std::ranges::copy_if(topDocs.ops, visible.begin(), [&](const auto& entry) {
            return entry.first != children.menuName;
          }).out;
          children.visible = OpsMap(visible.first(end - visible.begin()));
        }
        auto* qr = parseTopDocs(name, topDocs, topDocsPlacement, nullptr,
            depth == 1 ? stepsOf(name) : nullptr, &children);
        parseRowOps(*qr, topDocs.row_ops, topDocs.fields, *listNames.at(&topDocs), depth);
        if (topDocs.collapse) {
          addSubs(*qr, children.visible, depth, OpsPlacement::TOP_DOCS);
          // Keep the nearest collapse for explicit group units, while a
          // group's facets default to document counts. Child queries still
          // establish their own scores; omitted queries select unscored members.
          inheritedFacetMeasure = nullptr;
          addSubs(*qr, topDocs.collapse->ops, depth, OpsPlacement::GROUP_BUCKET,
                  &qr->groupOps);
        } else if (qr->requirements.needExactDomain) {
          addSubs(*qr, children.visible, depth, OpsPlacement::TOP_DOCS);
        }
        return qr;
      },
      [&](const luxir::api::Fusion& fusion) -> SearchOp* {
        return parseFusion(name, fusion, depth);
      },
      [&](const luxir::api::FieldFacet& facetReq) -> SearchOp* {
        FacetReq* facet;
        auto prepared = preparedFacets.find(&searchOp);
        if (prepared != preparedFacets.end()) {
          facet = prepared->second.execution;
          assert(facet != nullptr && prepared->second.bucketQueries.empty());
          preparedFacets.erase(prepared);
        } else {
          facet = createFieldFacetReq(name, facetReq, placement);
        }
        auto* oldMeasure = inheritedFacetMeasure;
        inheritedFacetMeasure = facet->countDistinct;
        auto restore = scope_guard([&]() noexcept { inheritedFacetMeasure = oldMeasure; });
        addSubs(*facet, facetReq.ops, depth, OpsPlacement::FACET_BUCKET);
        return facet;
      },
      [&](const luxir::api::RangeFacet& facetReq) -> SearchOp* {
        FacetReq* facet;
        auto prepared = preparedFacets.find(&searchOp);
        if (prepared != preparedFacets.end()) {
          facet = prepared->second.execution;
          assert(facet != nullptr && prepared->second.bucketQueries.empty());
          preparedFacets.erase(prepared);
        } else {
          facet = createRangeFacetReq(name, facetReq, placement);
        }
        auto* oldMeasure = inheritedFacetMeasure;
        inheritedFacetMeasure = facet->countDistinct;
        auto restore = scope_guard([&]() noexcept { inheritedFacetMeasure = oldMeasure; });
        addSubs(*facet, facetReq.ops, depth, OpsPlacement::FACET_BUCKET);
        return facet;
      },
      [&](const luxir::api::QueryFacet& facetReq) -> SearchOp* {
        FacetParsePlan plan;
        auto prepared = preparedFacets.find(&searchOp);
        if (prepared != preparedFacets.end()) {
          assert(prepared->second.execution == nullptr
                 && !prepared->second.bucketQueries.empty());
          plan = prepared->second;
          preparedFacets.erase(prepared);
        } else {
          auto parseContext = createParseContext(name);
          ProtobufQueryParser parser(parseContext);
          plan = createQueryFacetPlan(
              name, facetReq, placement, parser);
          validateQueryFacetQueries(plan, name);
        }
        FacetReq* facet = createQueryFacetReq(
            name, facetReq, plan,
            placement == OpsPlacement::FACET_BUCKET || placement == OpsPlacement::GROUP_BUCKET);
        auto* oldMeasure = inheritedFacetMeasure;
        inheritedFacetMeasure = facet->countDistinct;
        auto restore = scope_guard([&]() noexcept { inheritedFacetMeasure = oldMeasure; });
        addSubs(*facet, facetReq.ops, depth, OpsPlacement::FACET_BUCKET);
        return facet;
      },
      [&](const luxir::api::CompositeFacet& facetReq) -> SearchOp* {
        FacetReq* facet = createCompositeFacetReq(name, facetReq);
        auto* oldMeasure = inheritedFacetMeasure;
        inheritedFacetMeasure = facet->countDistinct;
        auto restore = scope_guard([&]() noexcept { inheritedFacetMeasure = oldMeasure; });
        addSubs(*facet, facetReq.ops, depth, OpsPlacement::FACET_BUCKET);
        return facet;
      },
      // The menus of root lists were taken out of their ops before.
      [&](const api::TypedFacet&) -> SearchOp* {
        throw RequestError("typed_facet belongs directly in the ops of a root top_docs");
      },
      [&](const luxir::api::ExprOp& exprOp) -> SearchOp* {
        AggregateExprOptions options{req.schema.get(), req.proto.vars, name};
        options.fieldResolver = &parseView.fields;
        options.view = &parseView;
        options.shareProducers = !disableAggregateSharingForTests;
        options.memoryTracker = &req.memoryTracker;
        AggregateProgram* program =
            AggregateExprParser(options, req.arena).parse(exprOp.expr);
        auto fields = resolveAggregateFields(*program, req.requestPool, *view());
        auto* op = luxir::arenaCreate<ExprStatsOp>(req.arena, req, view(), name, *program, fields);
        req.addMaterializationStep<&ExprStatsOp::bindFields>(*op);
        return op;
      },
      [&](const luxir::api::PluginOp& pluginOp) -> SearchOp* {
        return parsePluginOp(name, pluginOp, depth);
      },
      [&](std::monostate) -> SearchOp* { throw std::runtime_error("search op oneof not set"); },
    }, searchOp.kind);
    if (op != nullptr) {
      op->flags = options.flags;
      op->inputDomain = input;
      if (std::holds_alternative<luxir::api::PluginOp>(searchOp.kind)) {
        req.addMaterializationStep(*op);
      }
    }
    return op;
  }

  template<typename Facet>
  bool validateSelectionEnvelope(std::string_view facetName,
                                 const Facet& facetReq,
                                 OpsPlacement placement) {
    auto selectionMode = facetReq.selection_mode.value_or(api::SelectionMode::ANY);
    if (selectionMode != api::SelectionMode::ANY && selectionMode != api::SelectionMode::ALL) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': selection_mode must be ANY or ALL");
    }
    std::string valueName = "facet '" + std::string(facetName)
        + "': selected";
    ValueSequence selected = facetReq.selected.has_value()
        ? ValueSequence(*facetReq.selected, valueName,
                        ValueSequence::NullError::MUST_NOT_BE_NULL)
        : ValueSequence();
    if (selected.empty()) return false;
    if (placement != OpsPlacement::TOP_DOCS) {
      std::string location = placement == OpsPlacement::REQUEST_ROOT
          ? "request root"
          : placement == OpsPlacement::FUSION ? "Fusion.ops"
          : placement == OpsPlacement::PLUGIN ? "a plugin operation's ops"
                                              : "nested facet bucket";
      throw std::runtime_error("facet '" + std::string(facetName) + "' at "
          + location
          + ": selected is only supported on facets directly inside TopDocs.ops");
    }
    return true;
  }

  static std::string selectionValueText(const api::Val& value) {
    return std::visit(luxir::overloaded{
      [](std::string_view text) { return "'" + std::string(text) + "'"; },
      [](int64_t number) { return std::to_string(number); },
      [](double number) { return std::to_string(number); },
      [](float number) { return std::to_string(number); },
      [](bool boolean) { return std::string(boolean ? "true" : "false"); },
      [](const auto&) { return std::string("<value>"); },
    }, value.kind);
  }

  CollapsePlan* resolveCollapse(const api::Collapse& spec, bool getNumber) {
    using Missing = luxir::api::Collapse_::MissingPolicy;
    auto missing = spec.missing.value_or(Missing::EXPAND);
    if (missing != Missing::EXPAND && missing != Missing::GROUP && missing != Missing::DROP) {
      throw RequestError("invalid collapse.missing");
    }
    if (spec.field.empty() && spec.owner.empty()) throw RequestError("collapse.field must not be empty");
    std::string ownerPath;
    if (!spec.owner.empty()) {
      if (view()->path().empty()) {
        throw RequestError("owner keys apply to the rows of a nested path (a domain.to child view)");
      }
      if (spec.owner != "/" && !upwardPath(spec.owner)) {
        throw RequestError("owner must be \"/\" (the root document) or an ancestor path such as \"..\"");
      }
      if (spec.owner != "/") ownerPath = ancestorPath(spec.owner, "owner");
    }
    auto* collapse = luxir::arenaCreate<CollapsePlan>(
        req.arena, *view(), missing, getNumber);
    std::unordered_set<std::string> resolved;
    for (std::string_view name : spec.field) {
      auto field = parseView.fields.resolveLocal(name, OpClass::VALUE);
      auto& type = *field.fieldType;
      if (type.multiValued() || !type.hasColumn()) {
        throw RequestError("collapse key must be single-valued with a column: " + std::string(name));
      }
      if (!resolved.insert(field.physicalName).second) {
        throw RequestError("duplicate resolved collapse field: " + std::string(name));
      }
      type.requireCapability(FieldType::COLLAPSE, "collapse", name);
      using Type = luxir::api::GroupComponent_::Type;
      Type wireType;
      switch (type.type()) {
        case FieldType::STRING: wireType = Type::STRING; break;
        case FieldType::ID: wireType = Type::ID; break;
        case FieldType::INT: wireType = Type::INT; break; // Luxir integers are signed int64.
        case FieldType::DATE: wireType = Type::DATE; break;
        case FieldType::BOOLEAN: wireType = Type::BOOLEAN; break;
        case FieldType::DECIMAL: wireType = Type::DECIMAL; break;
        case FieldType::IP: wireType = Type::IP; break;
        default: throw std::logic_error("Unhandled collapse key wire type");
      }
      auto storage = FieldType::storage(type.type());
      bool ordinal = storage == FieldType::Storage::TERMS;
      if (ordinal && !type.isSet(FieldType::INDEX_DOCS)) {
        throw RequestError("string collapse key must be indexed: " + std::string(name));
      }
      collapse->fields.push_back({field.physicalName, wireType, storage, {},
          view()->field(field.physicalName), type.valueNature()});
    }
    if (std::ranges::any_of(collapse->fields, &CollapsePlan::Field::ordinal)) {
      req.addMaterializationStep<&CollapsePlan::bindOrdinalMaps>(*collapse);
    }
    if (!spec.owner.empty()) collapse->addOwnerKey(*req.pinView(ownerPath));
    return collapse;
  }

  template <typename Facet>
  const CollapsePlan* resolveMeasure(const Facet& facetReq) {
    const CollapsePlan* measure = inheritedFacetMeasure;
    using Unit = api::FieldFacet_::CountUnit;
    if (facetReq.count_unit) {
      switch (*facetReq.count_unit) {
        case Unit::DOCS: measure = nullptr; break;
        case Unit::GROUPS:
          if (enclosingCollapse == nullptr) {
            throw RequestError("count_unit groups requires an enclosing collapse");
          }
          measure = enclosingCollapse;
          break;
        default: throw RequestError("invalid facet count_unit");
      }
    }
    if (facetReq.count_distinct) {
      if (facetReq.count_distinct->get_count.value_or(false) || !facetReq.count_distinct->head_sort.empty()
          || !facetReq.count_distinct->sort.empty()
          || !facetReq.count_distinct->ops.empty()) {
        throw RequestError("count_distinct accepts only field and missing");
      }
      auto* distinct = resolveCollapse(*facetReq.count_distinct, false);
      if (facetReq.count_unit) {
        bool same = measure != nullptr && measure->missing == distinct->missing
            && measure->fields.size() == distinct->fields.size();
        if (same) for (size_t i = 0; i < measure->fields.size(); i++) {
          same &= measure->fields[i].name == distinct->fields[i].name;
        }
        if (!same) throw RequestError("conflicting count_unit and count_distinct measures");
      }
      measure = distinct;
    }
    return measure;
  }

  void configureMeasure(FacetReq& facet, const CollapsePlan* measure) {
    facet.countDistinct = measure;
    if (measure == nullptr) return;
    for (auto& plan : facetGroupPlans) {
      const auto* spec = &plan->key;
      bool same = spec->fields.size() == measure->fields.size();
      if (same) for (size_t i = 0; i < spec->fields.size(); i++) same &= spec->fields[i].name == measure->fields[i].name;
      if (same) { facet.groupPlan = plan; return; }
    }
    auto plan = std::make_shared<FacetGroupPlan>(*measure);
    req.addMaterializationStep<&FacetGroupPlan::bindDimensions>(*plan);
    facet.groupPlan = std::move(plan);
    facetGroupPlans.push_back(facet.groupPlan);
  }

  // FieldFacet.term_filter with literals normalized as the field normalizes
  // query text: prefix as a prefix query, regex and exclude_regex as a regex
  // query, include and exclude as any_of values.
  FacetTermFilterSpec parseTermFilter(std::string_view facetName,
                                      const ResolvedFieldHandle& target,
                                      const luxir::api::TermFilter& termFilter) {
    std::string context = std::format("facet '{}': term_filter", facetName);
    auto partition = termFilter.partition.value_or(0);
    auto numPartitions = termFilter.num_partitions.value_or(0);
    if (numPartitions == 0 && partition != 0) {
      throw RequestError(context + ": partition requires num_partitions");
    }
    if (numPartitions != 0 && partition >= numPartitions) {
      throw RequestError(std::format("{}: partition {} must be less than num_partitions {}",
                                     context, partition, numPartitions));
    }
    QueryBuilder builder(req.requestPool, *req.schema, coerceContext(*req.timeZone),
                         facetName, &req.record->warnings, &parseView.fields);
    FacetTermFilterSpec spec;
    // Errors name the term_filter field they came from.
    auto within = [&](std::string_view name, auto&& build) {
      try {
        return build();
      } catch (const std::runtime_error& e) {
        throw RequestError(std::format("{} {}: {}", context, name, e.what()));
      }
    };
    // A positive regex whose literal outgrows fitted terms matches by the kept
    // prefix instead, as the regex query does, so only the others can warn.
    auto compile = [&](std::string_view pattern, bool positive) {
      TermPattern compiled = builder.compileRegexPattern(target, pattern);
      if (compiled.fittedPolicy && !(positive && compiled.fittedPrefix)) {
        warnIfFittedTermsReachable(*view(), &req.record->warnings, req.requestPool,
            target.physicalName, *compiled.fittedPolicy, [&] {
              return compiled.dfa.maxAcceptedLength() >= (int32_t)PackedTerm::MIN_FITTED_LEN;
            });
      }
      return compiled;
    };
    // A scalar or an array, coerced as selected values are. Unset for an
    // empty array.
    auto normalize = [&](const api::Val& value, std::string_view name)
        -> std::optional<std::vector<std::string>> {
      ValueSequence values(value, name, ValueSequence::NullError::MUST_NOT_BE_NULL);
      if (values.empty()) return std::nullopt;
      auto canonical = builder.canonicalizeFieldValues(target, values);
      auto terms = canonical.empty() ? std::span<const std::string_view>{} : canonical.terms();
      return std::vector<std::string>(terms.begin(), terms.end());
    };
    if (!termFilter.prefix.empty()) {
      spec.prefix = within("prefix", [&] {
        return std::string(builder.normalizePrefix(target, termFilter.prefix));
      });
    }
    if (!termFilter.regex.empty()) {
      spec.regex = within("regex", [&] { return compile(termFilter.regex, true); });
    }
    if (!termFilter.exclude_regex.empty()) {
      spec.excludeRegex = within("exclude_regex", [&] {
        return compile(termFilter.exclude_regex, false);
      });
    }
    if (termFilter.include) {
      spec.include = within("include", [&] { return normalize(*termFilter.include, "include"); });
    }
    if (termFilter.exclude) {
      auto exclude = within("exclude", [&] { return normalize(*termFilter.exclude, "exclude"); });
      if (exclude) spec.exclude = std::move(*exclude);
    }
    spec.partition = partition;
    spec.numPartitions = numPartitions;
    return spec;
  }

  // FieldFacet.term_filter on a numeric, date, or boolean field: only the
  // include and exclude lists, coerced as the field's query values.
  template <typename Canonical>
  FacetIntKeyFilter parseNumericTermFilter(std::string_view facetName,
                                           const luxir::api::TermFilter& termFilter,
                                           Canonical&& canonicalValues) {
    std::string context = std::format("facet '{}': term_filter", facetName);
    if (!termFilter.prefix.empty() || !termFilter.regex.empty()
        || !termFilter.exclude_regex.empty() || termFilter.num_partitions.value_or(0) != 0
        || termFilter.partition.value_or(0) != 0) {
      throw RequestError(context + ": numeric fields accept only include and exclude");
    }
    auto values = [&](const api::Val& value, std::string_view name) -> std::optional<std::vector<int64_t>> {
      std::string where = std::format("{} {}", context, name);
      try {
        ValueSequence sequence(value, where, ValueSequence::NullError::MUST_NOT_BE_NULL);
        if (sequence.empty()) return std::nullopt;
        auto canonical = canonicalValues(sequence);
        auto numerics = canonical.empty() ? std::span<const int64_t>{} : canonical.numerics();
        return std::vector<int64_t>(numerics.begin(), numerics.end());
      } catch (const RequestError&) {
        throw;
      } catch (const std::runtime_error& e) {
        throw RequestError(std::format("{}: {}", where, e.what()));
      }
    };
    FacetIntKeyFilter filter;
    // An empty include array is unset, so it cannot be used to match nothing.
    if (termFilter.include) {
      if (auto include = values(*termFilter.include, "include")) filter.keepOnly(std::move(*include));
    }
    if (termFilter.exclude) {
      if (auto exclude = values(*termFilter.exclude, "exclude")) filter.drop(std::move(*exclude));
    }
    return filter;
  }

  // A composite histogram source's grid, as a RangeFacet with DATA bounds
  // builds it: a fixed gap with its origin taken modulo the gap, a floating
  // gap and origin, or a calendar gap from the civil epoch, in the source's
  // zone.
  RangeFacetGrid compositeGrid(const api::CompositeSource& spec, FieldType& fieldType,
                               std::string_view field) {
    auto type = fieldType.type();
    if (type != FieldType::INT && type != FieldType::DATE && type != FieldType::FLOAT
        && type != FieldType::DOUBLE) {
      throw RequestError("a histogram needs an INT, DATE, FLOAT, or DOUBLE field");
    }
    bool calendar = std::holds_alternative<api::CalendarGap>(spec.gap_kind);
    if (type != FieldType::DATE && (calendar || !spec.time_zone.empty())) {
      throw RequestError("time_zone and calendar_gap are only valid for DATE fields");
    }
    if (calendar && spec.origin) throw RequestError("origin is not supported with calendar_gap");
    // A local date buckets in the UTC civil calendar it is stored in.
    TimeZone zone = TimeZone::utc();
    if (type == FieldType::DATE && !DateFieldType::isLocal(fieldType)) {
      if (spec.time_zone.empty()) {
        if (!req.timeZone) throw RequestError(req.timeZoneError);
        zone = *req.timeZone;
      } else {
        auto resolved = resolveTimeZone(spec.time_zone);
        if (!resolved) throw RequestError(timeZoneResolutionError(spec.time_zone));
        zone = *resolved;
      }
    }
    if (calendar) {
      const auto& gap = std::get<api::CalendarGap>(spec.gap_kind);
      auto unit = calendarUnit(gap.unit);
      if (gap.n <= 0 || !unit) {
        throw RequestError("calendar_gap requires n > 0 and a DAY/WEEK/MONTH/QUARTER/YEAR unit");
      }
      return RangeFacetGrid::calendar(*unit, gap.n, zone, std::nullopt, DateFieldType::unitOf(fieldType));
    }
    const auto& gap = std::get<api::Val>(spec.gap_kind);
    if (type == FieldType::FLOAT || type == FieldType::DOUBLE) {
      auto number = [&](const api::Val& value, std::string_view name) {
        double result = coerce::toDouble(value, field);
        if (!std::isfinite(result)) throw RequestError(std::format("{} must be finite", name));
        return result == 0.0 ? 0.0 : result;
      };
      double width = number(gap, "gap");
      if (width <= 0) throw RequestError("gap must be > 0");
      return RangeFacetGrid::floating(type, width, spec.origin ? number(*spec.origin, "origin") : 0.0);
    }
    CoerceContext context = coerceContext(zone);
    __int128 width = fieldType.coerceGridValue(gap, field, "fixed gap", context);
    if (width <= 0 || width > INT64_MAX) throw RequestError("gap must be > 0 and fit int64 in field units");
    int64_t origin = spec.origin
        ? (int64_t)(fieldType.coerceGridValue(*spec.origin, field, "origin", context) % width) : 0;
    return RangeFacetGrid::fixed(type, (int64_t)width, origin, zone,
        type == FieldType::DATE ? DateFieldType::unitOf(fieldType) : DateUnit::MILLIS);
  }

  // CompositeFacet: tuple buckets over single-valued columns, read as a
  // collapse key (CompositeFacetReq).
  FacetReq* createCompositeFacetReq(std::string_view facetName, const luxir::api::CompositeFacet& facetReq) {
    auto fail = [&](std::string_view what) {
      throw RequestError(std::format("facet '{}': {}", facetName, what));
    };
    // A composite facet counts documents. Group counts per tuple would need
    // every (tuple, group) pair across segments, beyond the page-only memory
    // bound, so an inherited group measure is an error rather than ignored.
    using Unit = api::FieldFacet_::CountUnit;
    if (facetReq.count_unit && *facetReq.count_unit != Unit::DOCS) {
      fail(*facetReq.count_unit == Unit::GROUPS
          ? "count_unit groups is not supported; a composite facet counts documents"
          : "invalid count_unit");
    }
    if (!facetReq.count_unit && inheritedFacetMeasure != nullptr) {
      fail("composite facets count documents; set count_unit: docs");
    }
    int64_t limit = facetReq.limit ? std::max<int64_t>(*facetReq.limit, -1) : 5;
    int64_t minCount = facetReq.mincount.value_or(1);
    if (minCount < 1) fail("mincount must be positive");
    using Missing = luxir::api::Collapse_::MissingPolicy;
    using Type = luxir::api::GroupComponent_::Type;
    auto* plan = luxir::arenaCreate<CollapsePlan>(req.arena, *view(), Missing::GROUP, false);
    std::vector<CompositeFacetReq::Source> sources;
    std::vector<const ResolvedFieldHandle*> targets;
    for (const auto& spec : facetReq.sources) {
      std::string where = std::format("source '{}'", spec.field);
      const auto& target = parseView.fields.resolveLocal(spec.field, OpClass::VALUE,
          std::format("facet '{}'", facetName));
      auto& type = *target.fieldType;
      type.requireCapability(FieldType::FIELD_FACET, "field_facet", spec.field);
      auto storage = FieldType::storage(type.type());
      if (type.multiValued() || !type.hasColumn() || storage == FieldType::Storage::TEXT) {
        fail(where + ": a composite source must be single-valued with a column");
      }
      if (storage == FieldType::Storage::TERMS && !type.indexed()) {
        fail(where + ": a string source must be indexed");
      }
      CompositeFacetReq::Source source;
      source.field = api::build::arenaStr(req.requestPool, target.physicalName);
      source.type = type.type();
      source.nature = type.valueNature();
      source.descending = spec.order == api::SortSpec_::SortDir::DESC;
      source.missingBucket = spec.missing_bucket;
      if (!std::holds_alternative<std::monostate>(spec.gap_kind)) {
        try {
          source.grid = compositeGrid(spec, type, target.physicalName);
        } catch (const RequestError& e) {
          throw RequestError(std::format("facet '{}': {}: {}", facetName, where, e.what()), e.code);
        }
        source.floating = type.type() == FieldType::FLOAT || type.type() == FieldType::DOUBLE;
        source.cached = source.floating || std::holds_alternative<api::CalendarGap>(spec.gap_kind)
            || source.grid->timeZone().isIana();
      } else if (spec.origin || !spec.time_zone.empty()) {
        fail(where + ": origin and time_zone require gap or calendar_gap");
      }
      Type wireType = Type::INT;
      if (type.type() == FieldType::STRING) wireType = Type::STRING;
      else if (type.type() == FieldType::ID) wireType = Type::ID;
      plan->fields.push_back({target.physicalName, wireType, storage, {},
          view()->field(target.physicalName), type.valueNature()});
      sources.push_back(source);
      targets.push_back(&target);
    }
    if (sources.empty()) fail("sources must not be empty");

    // after: one value per source, null for a missing key.
    std::optional<std::vector<CompositeFacetReq::Bound>> after;
    auto components = facetReq.after;
    if (!components.empty()) {
      std::string name = std::format("facet '{}': after", facetName);
      if (components.size() != sources.size()) {
        fail(std::format("after must hold one value per source ({}), not {}", sources.size(), components.size()));
      }
      after.emplace(sources.size());
      QueryBuilder builder(req.requestPool, *req.schema, coerceContext(*req.timeZone),
                           facetName, &req.record->warnings, &parseView.fields);
      for (size_t i = 0; i < sources.size(); i++) {
        if (coerce::isNull(components[i])) continue;
        auto& bound = (*after)[i];
        bound.present = true;
        ValueSequence key(components.subspan(i, 1), name);
        auto canonical = builder.canonicalizeFieldValues(*targets[i], key);
        if (canonical.size() != 1) {
          fail(std::format("after[{}] must be one value of field '{}'", i, sources[i].field));
        }
        if (plan->fields[i].ordinal()) {
          bound.term = std::string(canonical.terms()[0]);
        } else {
          bound.value = canonical.numerics()[0];
        }
      }
    }
    if (std::ranges::any_of(plan->fields, &CollapsePlan::Field::ordinal)) {
      req.addMaterializationStep<&CollapsePlan::bindOrdinalMaps>(*plan);
    }
    auto* facet = luxir::arenaCreate<CompositeFacetReq>(req.arena, req, view(), facetName,
        limit, minCount, *plan, std::move(sources), std::move(after));
    if (facet->after) req.addMaterializationStep<&CompositeFacetReq::bindAfter>(*facet);
    return facet;
  }

  FacetReq* createFieldFacetReq(
      std::string_view facetName, const luxir::api::FieldFacet& facetReq,
      OpsPlacement placement,
      const CanonicalValueSet* preparedSelected = nullptr,
      std::optional<FacetTermFilterSpec> termFilter = {}) {
    validateSelectionEnvelope(facetName, facetReq, placement);
    const CollapsePlan* measure = resolveMeasure(facetReq);
    const auto& target = parseView.fields.resolveLocal(facetReq.field, OpClass::VALUE, std::format("facet '{}'", facetName));
    auto facetField = api::build::arenaStr(req.requestPool, target.physicalName);
    int64_t limit = 5; // default limit
    if (facetReq.limit.has_value()) {
      // Any negative limit means all, as for top docs; facet ops test the
      // -1 sentinel exactly.
      limit = std::max<int64_t>(*facetReq.limit, -1);
    }
    int64_t minCount = -1;
    if (facetReq.mincount.has_value()) {
      minCount = *facetReq.mincount;
    }
    bool missing = facetReq.missing.value_or(false);

    // Resolve everything that could throw here in the parser and pass the
    // results into the op ctors (see TopDocsReq's ctor comment).
    auto* ftype = target.fieldType;
    ftype->requireCapability(FieldType::FIELD_FACET, "field_facet", facetField);
    bool numericKeys = FieldType::storage(ftype->type()) == FieldType::Storage::INT64;
    if (facetReq.term_filter.has_value() && !numericKeys) {
      ftype->requireCapability(FieldType::TERM_FILTER,
                               std::format("facet '{}': term_filter", facetName), facetField);
    }
    // One scalar or a list of values, coerced as the field's query values.
    auto canonicalValues = [&](const ValueSequence& values) {
      QueryBuilder builder(req.requestPool, *req.schema, coerceContext(*req.timeZone),
                           facetName, &req.record->warnings, &parseView.fields);
      return builder.canonicalizeFieldValues(target, values, true);
    };
    // FieldFacet.after: the start-after key of a page in value order. A TEXT
    // field takes it as an indexed term, as its buckets report terms: an
    // analysis chain that is not idempotent would move the start.
    std::optional<CanonicalValueSet> after;
    std::optional<std::string> afterTerm;
    bool afterDescending = false;
    if (facetReq.after.has_value()) {
      std::string name = std::format("facet '{}': after", facetName);
      if (facetReq.sort.empty() || facetReq.sort[0].expr != "val") {
        throw RequestError(name + " requires sort to begin with val");
      }
      afterDescending = facetReq.sort[0].dir == api::SortSpec_::SortDir::DESC;
      ValueSequence value(*facetReq.after, name, ValueSequence::NullError::MUST_NOT_BE_NULL);
      if (value.size() != 1) throw RequestError(name + " must be a single value");
      if (FieldType::storage(ftype->type()) == FieldType::Storage::TEXT) {
        const auto* term = std::get_if<std::string_view>(&facetReq.after->kind);
        if (term == nullptr) throw RequestError(name + " must be a string (an indexed term)");
        afterTerm = std::string(*term);
      } else {
        after = canonicalValues(value);
      }
      // A value with no position in the field's order (no term after
      // analysis, or several) cannot resume a page: ignoring it would hand a
      // paging client the first page again.
      if (after && after->size() != 1) {
        throw RequestError(name + " must be one value of field '" + std::string(facetField)
            + "'; it analyzes to " + std::to_string(after->size()) + " terms");
      }
    }

    std::span<const int64_t> selectedInts;
    std::span<const std::string_view> selectedStrings;
    std::string valueName = "facet '" + std::string(facetName)
        + "': selected";
    ValueSequence selectedValues = facetReq.selected.has_value()
        ? ValueSequence(*facetReq.selected, valueName,
                        ValueSequence::NullError::MUST_NOT_BE_NULL)
        : ValueSequence();
    CanonicalValueSet ownedSelected;
    if (preparedSelected == nullptr && !selectedValues.empty()) {
      CoerceContext selectionContext = coerceContext(*req.timeZone);
      QueryBuilder builder(req.requestPool, *req.schema,
                           selectionContext, facetName, &req.record->warnings, &parseView.fields);
      ownedSelected = builder.canonicalizeFieldValues(
          target, selectedValues, true);
      preparedSelected = &ownedSelected;
    }
    if (preparedSelected != nullptr && !preparedSelected->empty()) {
      if (FieldType::isNumericColumn(ftype->type())) {
        selectedInts = preparedSelected->numericsInInputOrder();
      } else {
        selectedStrings = preparedSelected->termsInInputOrder();
      }
    }

    FieldFacetReq* facet = nullptr;
    switch (FieldType::storage(ftype->type())) {
      // Numeric columns hold raw integers, date ticks, or sortable floating
      // bits. Field facets count distinct encoded values for all of them;
      // date-histogram bucketing is a range facet, not a terms facet.
      case FieldType::Storage::INT64: {
        if (facetReq.mincount.has_value() && *facetReq.mincount < 1) {
          throw std::runtime_error("facet '" + std::string(facetName) + "': mincount < 1 (zero-count buckets) is not supported for numeric field facets");
        }
        std::optional<FacetIntKeyFilter> keyFilter;
        if (facetReq.term_filter.has_value()) {
          keyFilter = parseNumericTermFilter(facetName, *facetReq.term_filter, canonicalValues);
        }
        if (after) {
          if (!keyFilter) keyFilter.emplace();
          keyFilter->startAfter(after->numerics()[0], afterDescending);
        }
        facet = luxir::arenaCreate<IntFacetReq>(req.arena, req, view(), facetReq,
            facetField, facetName, limit, minCount, missing, selectedInts,
            std::move(keyFilter));
        break;
      }
      case FieldType::Storage::TERMS: {
        // A string facet counts term ordinals, so it needs the term dictionary
        // the ord column indexes into. A column-only field (IndexMode::NONE)
        // stores values with nothing to take ordinals from; without this the
        // request reached StrFacetOp and sized its counter from an OrdMap over
        // a field with no terms - a length_error on debug builds and a
        // segfault on release. Faceting raw column bytes is a separate feature,
        // not a degraded form of this one.
        if (!ftype->indexed()) {
          throw std::runtime_error("facet '" + std::string(facetName) + "': field '"
              + std::string(facetField) + "' is column-only (not indexed); string facets "
              "require an indexed field");
        }
        if (!ftype->hasColumn()) {
          throw std::runtime_error("facet '" + std::string(facetName) + "': field '"
              + std::string(facetField) + "' has no column (column: false); string facets "
              "read the column");
        }
        bool flattened = !target.flatPrefix.empty();
        if (flattened) {
          // Distinct counts label their buckets apart from StrFacetOp, and a
          // key path's missing would need the documents without its terms.
          if (measure != nullptr) {
            throw RequestError("facet '" + std::string(facetName)
                + "': distinct counts are not supported on flattened fields");
          }
          if (missing && target.flatPrefix.size() > 1) {
            throw RequestError("facet '" + std::string(facetName)
                + "': missing is not supported on a flattened key path");
          }
        }
        if (facetReq.term_filter.has_value()) {
          if (flattened && (!facetReq.term_filter->regex.empty()
                            || !facetReq.term_filter->exclude_regex.empty())) {
            throw RequestError("facet '" + std::string(facetName)
                + "': term_filter regex and exclude_regex are not supported on flattened fields");
          }
          termFilter = parseTermFilter(facetName, target, *facetReq.term_filter);
        }
        if (after) {
          if (!termFilter) termFilter.emplace();
          termFilter->after = std::string(after->terms()[0]);
          termFilter->afterDescending = afterDescending;
        }
        // A flattened field's buckets are the terms below its key path (the
        // bare values for the root); a term_filter prefix already carries it.
        if (flattened) {
          if (!termFilter) termFilter.emplace();
          if (!termFilter->prefix) termFilter->prefix = target.flatPrefix;
        }
        auto* stringFacet = luxir::arenaCreate<StrFacetOp>(req.arena, req, view(), facetReq,
            facetField, facetName, limit, minCount, missing,
            selectedStrings, std::move(termFilter), target.flatPrefix.size());
        req.addMaterializationStep<&StrFacetOp::bindOrdinals, &StrFacetOp::declareOrdinalReads>(*stringFacet);
        facet = stringFacet;
        break;
      }
      case FieldType::Storage::TEXT:
        if (measure != nullptr) throw RequestError("TEXT field_facet distinct counts are not supported yet");
        facet = luxir::arenaCreate<FullTextFacetReq>(req.arena, req, view(), facetReq,
            facetField, facetName, limit, minCount, missing, selectedStrings,
            std::move(afterTerm), afterDescending);
        break;
      default: ;
    }
    if (facet == nullptr) {
      throw std::logic_error("Unhandled field facet storage");
    }
    configureMeasure(*facet, measure);
    return facet;
  }

  FacetReq* createRangeFacetReq(
      std::string_view facetName, const luxir::api::RangeFacet& facetReq,
      OpsPlacement placement) {
    bool hasSelection = validateSelectionEnvelope(facetName, facetReq, placement);
    const CollapsePlan* measure = resolveMeasure(facetReq);
    const auto& target = parseView.fields.resolveLocal(facetReq.field, OpClass::VALUE, std::format("facet '{}'", facetName));
    auto facetField = api::build::arenaStr(req.requestPool, target.physicalName);
    bool missing = facetReq.missing.value_or(false);
    using Bounds = api::RangeFacet_::Bounds;
    auto bounds = facetReq.bounds.value_or(Bounds::EXPLICIT);
    bool dataBounds = bounds == Bounds::DATA;
    if (!dataBounds && bounds != Bounds::EXPLICIT) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': bounds must be EXPLICIT or DATA");
    }
    if (dataBounds) {
      if (hasSelection) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': selected is not supported with bounds DATA");
      }
    } else {
      if (facetReq.origin.has_value()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': origin requires bounds DATA");
      }
      if (!facetReq.start.has_value() || !facetReq.end.has_value()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': range start and end are required unless bounds is DATA");
      }
    }
    if (std::holds_alternative<std::monostate>(facetReq.gap_kind)) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': range gap or calendar_gap is required");
    }
    auto* fieldType = target.fieldType;
    fieldType->requireCapability(FieldType::RANGE_FACET,
        "range_facet", facetField);

    bool calendar = std::holds_alternative<api::CalendarGap>(facetReq.gap_kind);
    if (fieldType->type() != FieldType::Type::DATE
        && (!facetReq.time_zone.empty() || calendar)) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': time_zone and calendar_gap are only valid for DATE fields");
    }

    std::optional<CalendarUnit> calendarGridUnit;
    if (calendar) {
      const auto& spec = std::get<api::CalendarGap>(facetReq.gap_kind);
      calendarGridUnit = calendarUnit(spec.unit);
      if (spec.n <= 0 || !calendarGridUnit) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': calendar_gap requires n > 0 and a DAY/WEEK/MONTH/QUARTER/YEAR unit");
      }
      if (facetReq.origin.has_value()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': origin is not supported with calendar_gap");
      }
    }

    int64_t minCount = facetReq.mincount.value_or(0);
    if (minCount < 0) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': mincount must be >= 0");
    }

    // A local date buckets in the UTC civil calendar it is stored in, so
    // time_zone is ignored and DAY/WEEK gaps stay affine.
    TimeZone zone = TimeZone::utc();
    if (fieldType->type() == FieldType::Type::DATE
        && !DateFieldType::isLocal(*fieldType)) {
      if (facetReq.time_zone.empty()) {
        if (!req.timeZone) {
          throw std::runtime_error(req.timeZoneError);
        }
        zone = *req.timeZone;
      } else {
        auto resolved = resolveTimeZone(facetReq.time_zone);
        if (!resolved) {
          throw std::runtime_error("facet '" + std::string(facetName)
              + "': " + timeZoneResolutionError(facetReq.time_zone));
        }
        zone = *resolved;
      }
    }
    CoerceContext context = coerceContext(zone);

    auto resolveSelectedBuckets = [&](const ParsedFences& parsed,
                                      auto&& encode) {
      std::span<size_t> selected;
      std::string valueName = "facet '" + std::string(facetName)
          + "': selected";
      ValueSequence selectedValues = facetReq.selected.has_value()
          ? ValueSequence(*facetReq.selected, valueName,
                          ValueSequence::NullError::MUST_NOT_BE_NULL)
          : ValueSequence();
      if (selectedValues.empty()) return selected;
      selected = req.requestPool.make_span<size_t>(selectedValues.size());
      std::unordered_set<size_t> seen;
      size_t i = 0;
      selectedValues.visit([&](const auto& viewed) {
        for (const auto& value : viewed) {
          const api::Val* val;
          api::Val scalar;
          if constexpr (std::is_same_v<std::decay_t<decltype(value)>, api::Val>) {
            val = &value;
          } else {
            scalar = coerce::scalarVal(value);
            val = &scalar;
          }
          int64_t fence = encode(*val);
          auto found = std::lower_bound(
              parsed.values.begin(), parsed.values.end() - 1, fence);
          if (found == parsed.values.end() - 1 || *found != fence) {
            throw std::runtime_error("facet '" + std::string(facetName)
                + "': selected value " + selectionValueText(*val)
                + " is not a generated range lower fence");
          }
          size_t bucket = (size_t)(found - parsed.values.begin());
          if (!seen.insert(bucket).second) {
            throw std::runtime_error("facet '" + std::string(facetName)
                + "': duplicate selected value after coercion: "
                + selectionValueText(*val));
          }
          selected[i++] = bucket;
        }
      });
      return selected;
    };

    auto boundFence = [&](const api::Val& value, FieldType::LiteralUse use) {
      auto range = fieldType->coerceIntWindow(value, use, facetField, context);
      if (range.granuleSkipped) {
        const auto* text = std::get_if<std::string_view>(&value.kind);
        if (text != nullptr) {
          warnOnce("date_granule_skipped",
              "facet '" + std::string(facetName) + "', DATE field '"
              + std::string(facetField) + "': date granule '" + std::string(*text)
              + "' skipped: no such local granule in " + zone.name());
        }
      }
      if (use == FieldType::LiteralUse::MEMBER) {
        if (range.empty()) throw RequestError(fmt::format("facet '{}': selected value is outside the field's value domain", facetName));
        if (range.lo != range.hi) throw std::logic_error("MEMBER coercion did not produce a point");
        return range.lo;
      }
      if (use == FieldType::LiteralUse::GTE) return range.empty() ? INT64_MAX : range.lo;
      // LT MIN is empty; otherwise undo the inclusive upper edge. A fence
      // beyond the encoded domain saturates rather than overflowing.
      if (range.empty()) return INT64_MIN;
      return range.hi == INT64_MAX ? INT64_MAX : range.hi + 1;
    };

    bool floating = fieldType->type() == FieldType::Type::FLOAT
                 || fieldType->type() == FieldType::Type::DOUBLE;
    if (floating) {
      auto floatingValue = [&](const api::Val& value, std::string_view name) {
        double result = coerce::toDouble(value, facetField);
        if (!std::isfinite(result)) {
          throw std::runtime_error("facet '" + std::string(facetName)
              + "': range " + std::string(name) + " must be finite");
        }
        return result == 0.0 ? 0.0 : result;
      };
      std::optional<double> givenStart, givenEnd;
      if (facetReq.start.has_value()) givenStart = floatingValue(*facetReq.start, "start");
      if (facetReq.end.has_value()) givenEnd = floatingValue(*facetReq.end, "end");
      if (givenStart && givenEnd && *givenStart >= *givenEnd) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': range start must be less than end");
      }
      const auto* gapValue = std::get_if<api::Val>(&facetReq.gap_kind);
      if (gapValue == nullptr) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': time_zone and calendar_gap are only valid for DATE fields");
      }
      double gap = floatingValue(*gapValue, "gap");
      if (gap <= 0.0) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': range gap must be > 0");
      }
      auto gridType = fieldType->type();
      double origin = dataBounds
          ? (facetReq.origin.has_value() ? floatingValue(*facetReq.origin, "origin") : 0.0)
          : *givenStart;
      auto grid = RangeFacetGrid::floating(gridType, gap, origin);
      auto encodedStart = givenStart ? std::optional<int64_t>(grid.encode(*givenStart)) : std::nullopt;
      auto encodedEnd = givenEnd ? std::optional<int64_t>(grid.encode(*givenEnd)) : std::nullopt;
      if (dataBounds) {
        auto* facet = luxir::arenaCreate<IntFacetRangeReq>(req.arena, req, view(),
            facetField, facetName, std::move(grid), encodedStart, encodedEnd,
            minCount, missing);
        configureMeasure(*facet, measure);
        return facet;
      }
      auto parsed = makeGridFences(facetName, grid, *encodedStart, *encodedEnd, true);
      auto selected = resolveSelectedBuckets(parsed, [&](const api::Val& value) {
        double canonical = floatingValue(value, "selected value");
        return fieldType->type() == FieldType::Type::FLOAT
            ? (int64_t)floatToSortableInt32((float)canonical)
            : doubleToSortableInt64(canonical);
      });
      auto* facet = luxir::arenaCreate<IntFacetRangeReq>(
          req.arena, req, view(), facetField, facetName, parsed.values,
          parsed.affine, parsed.affineGap, minCount,
          missing, selected, parsed.runs);
      configureMeasure(*facet, measure);
      return facet;
    }

    std::optional<int64_t> givenStart, givenEnd;
    if (facetReq.start.has_value()) givenStart = boundFence(*facetReq.start, FieldType::LiteralUse::GTE);
    if (facetReq.end.has_value()) givenEnd = boundFence(*facetReq.end, FieldType::LiteralUse::LT);
    if (givenStart && givenEnd && *givenStart >= *givenEnd) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': range start must be less than end");
    }
    bool date = fieldType->type() == FieldType::DATE;
    auto dateUnit = date ? DateFieldType::unitOf(*fieldType) : DateUnit::MILLIS;
    auto grid = [&]() {
      if (calendar) {
        const auto& spec = std::get<api::CalendarGap>(facetReq.gap_kind);
        return RangeFacetGrid::calendar(*calendarGridUnit, spec.n, zone,
            dataBounds ? std::nullopt : givenStart, dateUnit);
      }
      auto integer = [&](const api::Val& value, std::string_view name) -> __int128 {
        try {
          return fieldType->coerceGridValue(value, facetField, name, context);
        } catch (const RequestError& e) {
          throw RequestError(std::format("facet '{}': {}", facetName, e.what()), e.code);
        }
      };
      auto convertedGap = integer(std::get<api::Val>(facetReq.gap_kind), "fixed gap");
      if (convertedGap <= 0 || convertedGap > INT64_MAX) {
        throw RequestError(std::format("facet '{}': range gap must be > 0 and fit int64 in field units", facetName));
      }
      int64_t gap = (int64_t)convertedGap;
      int64_t origin = dataBounds && facetReq.origin.has_value()
          ? (int64_t)(integer(*facetReq.origin, "origin") % gap) : 0;
      return RangeFacetGrid::fixed(fieldType->type(), gap, origin, zone, dateUnit,
          dataBounds ? std::nullopt : givenStart);
    }();
    if (dataBounds) {
      auto* facet = luxir::arenaCreate<IntFacetRangeReq>(req.arena, req, view(),
          facetField, facetName, std::move(grid), givenStart, givenEnd,
          minCount, missing);
      configureMeasure(*facet, measure);
      return facet;
    }
    auto parsed = makeGridFences(facetName, grid, *givenStart, *givenEnd, true);

    auto selected = resolveSelectedBuckets(parsed, [&](const api::Val& value) {
      return boundFence(value, FieldType::LiteralUse::MEMBER);
    });

    auto* facet = luxir::arenaCreate<IntFacetRangeReq>(
        req.arena, req, view(), facetField, facetName, parsed.values,
        parsed.affine, parsed.affineGap, minCount,
        missing, selected, parsed.runs);
    configureMeasure(*facet, measure);
    return facet;
  }

  static std::string_view sortModeName(api::SortSpec_::SortMode mode) {
    using Mode = api::SortSpec_::SortMode;
    switch (mode) {
      case Mode::MIN: return "min";
      case Mode::MAX: return "max";
      case Mode::SUM: return "sum";
      case Mode::AVG: return "avg";
      case Mode::MEDIAN: return "median";
      case Mode::MODE_UNSET: break;
    }
    return "";
  }

  // Parse `expr` wrapped in the reducer `reducer`, e.g. sum(prices_is).
  ValueProgram* parseReduced(const ValueExprOptions& options, std::string_view reducer,
                             std::string_view expr) {
    size_t size = reducer.size() + expr.size() + 2;
    auto text = req.requestPool.make_span<char>(size);
    memcpy(text.data(), reducer.data(), reducer.size());
    text[reducer.size()] = '(';
    memcpy(text.data() + reducer.size() + 1, expr.data(), expr.size());
    text[size - 1] = ')';
    return ValueExprParser(options, req.arena).parse(std::string_view(text.data(), size));
  }

  // A sort clause's `missing`: "_first" or "_last" name an edge; anything
  // else is a literal of the sort value's type (nullopt edge).
  static std::optional<FieldComparator::MissingValue> missingEdge(const api::Val& missing) {
    const auto* text = std::get_if<std::string_view>(&missing.kind);
    if (text != nullptr && *text == "_first") return FieldComparator::MISSING_FIRST;
    if (text != nullptr && *text == "_last") return FieldComparator::MISSING_LAST;
    return std::nullopt;
  }

  // Build the copyable sort plan. Schema lookups that may throw are resolved
  // here before the plan is passed to TopDocsReq.
  //
  // Elasticsearch sort options: `missing` places docs without a value at an
  // edge or sorts them as a literal; `mode` picks the value of a multi-valued
  // field (min/max stay on the column path; sum/avg/median reduce through
  // the value-expression path, a bare field becoming e.g. sum(field)).
  //
  // `keys` are those of the list, where a sort may name them. What they leave
  // tied is up to the score. With `keysFirst` a sort that names none gets them in
  // front, if the list has an instant_query and no order of groups `byMetrics`.
  SortPlan parseSorts(std::span<const luxir::api::SortSpec> sorts, MatchKeys* keys = nullptr, bool keysFirst = false,
                      bool byMetrics = false) {
    using Mode = api::SortSpec_::SortMode;
    SortPlan out;
    if (sorts.empty()) return out;
    out.useFieldSort = true;
    out.rankNeedsScores = false;
    CoerceContext literalContext = coerceContext(*req.timeZone);
    std::vector<std::string> texts;  // by clause
    bool missingNamed = false;
    std::optional<size_t> firstKey;  // the clause that reads the first one
    auto keyValue = [&](MatchKey key) -> const PluginValueCall& {
      missingNamed |= key == MatchKey::MISSING;
      if (!firstKey) firstKey = out.clauses.size();
      return keys->valueOf(key);
    };
    auto insertKey = [&](size_t at, MatchKey key) {
      out.clauses.emplace(out.clauses.begin() + (ptrdiff_t)at, keys->orderBy(key), SortField::ASC);
      texts.insert(texts.begin() + (ptrdiff_t)at, std::string(nameOf(key)) + " asc");
    };
    for (const auto& sortSpec : sorts) {
      ValueExprOptions options{req.schema.get(), req.proto.vars};
      options.fieldResolver = &parseView.fields;
      options.opName = "sort";
      options.view = &parseView;
      options.fieldOp = OpClass::SORT;
      // A plugin function call sorted on directly takes min and max as its
      // mode (ValueCallMode), the pick FieldComparator::MultiPick makes for a
      // column.
      if (sortSpec.mode == Mode::MIN) options.pluginMode = ValueCallMode::MIN;
      if (sortSpec.mode == Mode::MAX) options.pluginMode = ValueCallMode::MAX;
      if (keys) options.matchKey = keyValue;
      ValueProgram* program = ValueExprParser(options, req.arena).parse(sortSpec.expr);
      const ValueNode* root = &program->root();
      bool scoreRoot = root->kind == ValueNodeKind::SCORE;
      bool defaultDesc = sortSpec.dir == luxir::api::SortSpec_::SortDir::UNKNOWN
        && scoreRoot;
      SortField::SortOrder order =
        sortSpec.dir == luxir::api::SortSpec_::SortDir::DESC || defaultDesc
          ? SortField::DESC : SortField::ASC;
      texts.push_back(std::format("{} {}", sortSpec.expr, order == SortField::DESC ? "desc" : "asc"));

      if (root->source && (valueArray(root->type) || root->type == ValueType::COLUMN_ONLY)) {
        throw std::runtime_error(fmt::format(
            "sort expression '{}' reads descendant field '{}'; choose an explicit reducer such as {}",
            sortSpec.expr, root->text, ValueFunctionRegistry::arrayReducerNames()));
      }

      Mode mode = sortSpec.mode;
      std::string_view modeName = sortModeName(mode);
      bool reducing = mode == Mode::SUM || mode == Mode::AVG || mode == Mode::MEDIAN;
      bool matchKey = root->function == &engineValueFunction();
      if (reducing && root->plugin != nullptr && !matchKey) {
        throw std::runtime_error(fmt::format(
            "sort '{}': mode '{}' cannot reduce plugin function {}(), which picks one value; "
            "use mode min or max", sortSpec.expr, modeName, root->text));
      }
      const api::Val* missing = sortSpec.missing.has_value() ? &*sortSpec.missing : nullptr;
      std::optional<FieldComparator::MissingValue> edge =
          missing != nullptr ? missingEdge(*missing) : FieldComparator::MISSING_LAST;
      bool literal = missing != nullptr && !edge.has_value();

      if (root->kind == ValueNodeKind::SCORE || root->kind == ValueNodeKind::DOCID || matchKey) {
        if (mode != Mode::MODE_UNSET || missing != nullptr) {
          throw std::runtime_error(fmt::format(
              "sort '{}': mode and missing apply to field values; '{}' has exactly one "
              "value per document", sortSpec.expr, sortSpec.expr));
        }
      }

      // The bare field a clause sorts on, when it reduces through an
      // expression: a literal then coerces to that field's column value.
      FieldType* reducedField = nullptr;
      if (root->kind == ValueNodeKind::COLUMN) {
        auto* fieldType = req.schema->physical(root->text);
        FieldType::Type type = fieldType->type();
        if (reducing && !FieldType::isNumericColumn(type)) {
          throw std::runtime_error(fmt::format(
              "sort '{}': mode '{}' requires a numeric or date field; '{}' is not numeric",
              sortSpec.expr, modeName, sortSpec.expr));
        }
        if (mode == Mode::SUM && type == FieldType::DATE) {
          throw std::runtime_error(fmt::format(
              "sort '{}': mode 'sum' cannot reduce DATE field '{}'",
              sortSpec.expr, sortSpec.expr));
        }
        if (reducing && fieldType->multiValued()) {
          reducedField = fieldType;
          program = parseReduced(options, modeName, sortSpec.expr);
          root = &program->root();
        } else {
          SortField field(root->text, *fieldType, order, edge.value_or(FieldComparator::MISSING_LAST));
          if (mode == Mode::MIN) field.setPick(FieldComparator::MultiPick::MIN);
          if (mode == Mode::MAX) field.setPick(FieldComparator::MultiPick::MAX);
          if (literal) {
            if (FieldType::isNumericColumn(type)) {
              field.setMissingNumber(fieldType->coerceColInt64(*missing, root->text, literalContext));
            } else {
              char buf[coerce::TEXT_BUF_SIZE];
              field.setMissingString(fieldType->coerceTerm(*missing, root->text, buf));
            }
          }
          out.clauses.emplace_back(std::move(field));
          continue;
        }
      } else if (mode != Mode::MODE_UNSET && valueArray(root->type)) {
        program = parseReduced(options, modeName, sortSpec.expr);
        root = &program->root();
      }

      if (root->kind == ValueNodeKind::SCORE) {
        out.clauses.emplace_back(SortClause::SCORE, order);
        out.rankNeedsScores = true;
      } else if (root->kind == ValueNodeKind::DOCID) {
        out.clauses.emplace_back(SortClause::DOC, order);
      } else if (matchKey) {
        out.clauses.emplace_back(keys->orderBy(*matchKeyNamed(root->text)), order);
      } else if (root->kind == ValueNodeKind::CONSTANT) {
        throw std::runtime_error(fmt::format(
            "sort expression '{}' reads as the numeric constant {}; to sort a numeric-looking "
            "field name, write col(\"{}\")",
            sortSpec.expr, root->text, root->text));
      } else {
        if (valueArray(root->type)) {
          throw std::runtime_error(fmt::format(
              "sort expression '{}' produces a {}; set a sort mode or choose an explicit "
              "reducer such as {}",
              sortSpec.expr, valueTypeName(root->type),
              ValueFunctionRegistry::arrayReducerNames()));
        }
        SortClause::ExprMissing exprMissing;
        exprMissing.edge = edge.value_or(FieldComparator::MISSING_LAST);
        if (literal) {
          exprMissing.hasLiteral = true;
          bool isDouble = root->type == ValueType::DOUBLE;
          FieldType::Type reducedType =
              reducedField != nullptr ? reducedField->type() : FieldType::NONE;
          if (reducedField != nullptr && reducedType != FieldType::FLOAT
              && reducedType != FieldType::DOUBLE) {
            // The reducer reads the column's raw values (DATE units, DECIMAL
            // scaled integers, BOOLEAN 0/1), so the literal takes that form.
            int64_t raw = reducedField->coerceColInt64(*missing, sortSpec.expr, literalContext);
            exprMissing.intValue = raw;
            exprMissing.doubleValue = (double)raw;
          } else if (root->nature != ValueNature::NUMBER) {
            // DATE results are in the expression's unit and DECIMAL results
            // are scaled integers, so a plain number would sort out of place.
            throw std::runtime_error(fmt::format(
                "sort '{}': a missing literal requires a plain numeric expression; '{}' "
                "produces a {} value, use \"_first\" or \"_last\"",
                sortSpec.expr, sortSpec.expr, valueNatureName(root->nature)));
          } else if (isDouble) {
            exprMissing.doubleValue = coerce::toDouble(*missing, sortSpec.expr);
            if (!std::isfinite(exprMissing.doubleValue)) {
              throw std::runtime_error(fmt::format(
                  "sort '{}': missing value must be finite", sortSpec.expr));
            }
          } else {
            exprMissing.intValue = coerce::toInt64(*missing, sortSpec.expr);
          }
        }
        out.clauses.emplace_back(*program, order, exprMissing);
        out.rankNeedsScores |= program->needsScore;
      }
    }

    const SortClause& leading = out.clauses[0];
    bool scoreDesc = leading.getKind() == SortClause::SCORE && leading.getOrder() == SortField::DESC;
    bool canonicalScore = out.clauses.size() == 1 && scoreDesc;
    bool canonicalScoreDoc = out.clauses.size() == 2 && scoreDesc
      && out.clauses[1].getKind() == SortClause::DOC
      && out.clauses[1].getOrder() == SortField::ASC;
    // Explicit doc asc is the implicit tie for both documents and groups.
    if (canonicalScore || canonicalScoreDoc) out.useFieldSort = false;

    bool named = firstKey.has_value();
    if (named && !missingNamed && keys->hasMissing()) {
      // One that lacks a word and has the others as typed is not better than one that
      // has all with a correction.
      insertKey(*firstKey, MatchKey::MISSING);
    } else if (!named && keysFirst && out.useFieldSort && keys->comeFirst(byMetrics)) {
      // Scores tell of corrections already.
      bool byScore = leading.getKind() == SortClause::SCORE
          || (leading.getKind() == SortClause::EXPR && leading.getValueProgram().needsScore);
      if (!byScore) insertKey(0, MatchKey::TYPOS);
      insertKey(0, MatchKey::MISSING);
    }
    if (out.clauses.back().getKind() == SortClause::MATCH) {
      out.clauses.emplace_back(SortClause::SCORE, SortField::DESC);
      texts.push_back("score desc");
      out.rankNeedsScores = true;
    }
    if (texts.size() > sorts.size()) {
      std::string all = "sort";
      for (const auto& text : texts) all += (&text == &texts.front() ? " " : ", ") + text;
      if (!named) all += "; name a match key to write another order";
      keys->note(all);
    }
    return out;
  }

  ParsedDomain parseDomain(const api::Domain& domain, std::string_view key, ParseContext& parseContext) {
    ProtobufQueryParser parser(parseContext);
    std::string path = "op '" + std::string(key) + "'.domain";
    if (domain.apply_parent_filters.has_value()
        && !domain.query.has_value()) {
      throw std::runtime_error(
          path + ".apply_parent_filters requires domain.query");
    }

    ParsedDomain parsed;
    parsed.applyParentFilters =
        domain.apply_parent_filters.value_or(false);
    if (domain.query.has_value()) {
      if (std::holds_alternative<std::monostate>(domain.query->kind)) {
        throw std::runtime_error(path + ".query requires a query kind");
      }
      parsed.query = parser.parse(*domain.query);
    }
    parsed.filters.reserve(domain.filter.size());
    for (size_t i = 0; i < domain.filter.size(); i++) {
      if (std::holds_alternative<std::monostate>(
              domain.filter[i].kind)) {
        throw std::runtime_error(
            path + ".filter[" + std::to_string(i)
            + "] requires a query kind");
      }
      parsed.filters.push_back(parser.parse(domain.filter[i]));
    }
    return parsed;
  }

  ParsedDomains parseChildDomains(
      OpsMap ops, ParseContext& parseContext) {
    ParsedDomains out;
    for (const auto& [key, childView] : lastWins(ops)) {
      const api::SearchOp& child = **childView;
      if (std::holds_alternative<api::TypedFacet>(child.kind)) continue;
      auto childOptions = options.child(child, key);
      if (!child.domain.has_value()) continue;
      auto inheritedCoercion = parseContext.coerceContext;
      parseContext.coerceContext.dateInputUnit = RequestFlags::dateInputUnit(childOptions.flags);
      parseContext.coerceContext.decimalScaled = (childOptions.flags & RequestFlags::DECIMAL_SCALED) != 0;
      auto restoreCoercion = scope_guard([&]() noexcept {
        parseContext.coerceContext = inheritedCoercion;
      });
      if (movesView(*child.domain)) {
        if (child.domain->apply_parent_filters.has_value() && !child.domain->query) {
          throw RequestError("domain.apply_parent_filters requires domain.query");
        }
        if (child.domain->query && child.domain->apply_parent_filters.value_or(false)) {
          ParsedDomain parsed;
          parsed.query = req.requestPool.make<AllQuery>();
          parsed.applyParentFilters = true;
          out.emplace(key, std::move(parsed));
        }
        continue;
      }
      auto parsed = parseDomain(*child.domain, key, parseContext);
      if (parsed.query == nullptr && parsed.filters.empty()) continue;
      out.emplace(key, std::move(parsed));
    }
    return out;
  }

  void validateDomainQuery(const ParsedDomain& domain, Query::PlanningContext& planning) {
    if (domain.query) domain.query->validateLogical(planning);
    for (auto* filter : domain.filters) filter->validateLogical(planning);
  }

  void validateDomainQueries(const ParsedDomains& domains, Query::PlanningContext& planning) {
    for (const auto& [key, domain] : domains) {
      unused(key);
      validateDomainQuery(domain, planning);
    }
  }

  void addDomainRoute(std::string_view key, const ParsedDomain* domain,
      std::function_ref<bool(size_t)> excluded, Query::PlanningContext* planning, DomainVariantPlan& plan) {
    std::optional<DomainVariantPlan::QuerySpec> reset;
    std::vector<DomainVariantPlan::QuerySpec> extras;
    if (domain != nullptr) {
      assert(planning != nullptr);
      if (domain->query != nullptr) {
        reset.emplace(DomainVariantPlan::QuerySpec{
            domain->query, planning->filterKey(*domain->query)});
      }
      extras.reserve(domain->filters.size());
      for (auto* filter : domain->filters) {
        extras.push_back({filter, planning->filterKey(*filter)});
      }
    }
    if (!plan.addChild(key, excluded, reset ? &*reset : nullptr,
                       domain != nullptr && domain->applyParentFilters, extras)) return;
    if (nonDefaultDomainVariants >= DomainVariantPlan::MAX_NON_DEFAULT_VARIANTS) {
      throw std::runtime_error(
          "op '" + std::string(key)
          + (domain ? "': domain variant cap 64 exceeded" : "': routed filter variant cap 64 exceeded"));
    }
    nonDefaultDomainVariants++;
  }

  void addDomainVariants(
      OpsMap ops, std::span<ParsedFilter> filters,
      const ParsedDomains& domains, Query::PlanningContext* planning, DomainVariantPlan& plan) {
    for (const auto& [key, childView] : lastWins(ops)) {
      unused(childView);
      auto found = domains.find(key);
      const ParsedDomain* domain = found == domains.end() ? nullptr : &found->second;
      addDomainRoute(key, domain, [&](size_t filter) {
        return std::ranges::find(filters[filter].exceptOps, key) != filters[filter].exceptOps.end();
      }, planning, plan);
    }
  }

  Query* combineAnySelectionPredicates(std::span<Query*> predicates) {
    assert(!predicates.empty());
    if (predicates.size() == 1) return predicates[0];
    return req.requestPool.make<BooleanQuery>(
        std::span<Query*>{}, predicates, std::span<Query*>{},
        std::span<Query*>{}, 1);
  }

  FacetParsePlan createQueryFacetPlan(
      std::string_view facetName, const api::QueryFacet& facetReq,
      OpsPlacement placement, ProtobufQueryParser& parser) {
    validateSelectionEnvelope(facetName, facetReq, placement);
    if (facetReq.buckets.empty()) {
      throw std::runtime_error("facet '" + std::string(facetName)
          + "': query_facet buckets must be nonempty");
    }

    FacetParsePlan plan;
    plan.bucketQueries = req.requestPool.make_span<Query*>(
        facetReq.buckets.size());
    std::unordered_map<std::string_view, size_t> bucketIndexes;
    bucketIndexes.reserve(facetReq.buckets.size());
    for (size_t i = 0; i < facetReq.buckets.size(); i++) {
      const api::QueryBucket& bucket = facetReq.buckets[i];
      if (bucket.name.empty()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': query_facet bucket names must be nonempty");
      }
      if (!bucketIndexes.emplace(bucket.name, i).second) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': duplicate query_facet bucket name '"
            + std::string(bucket.name) + "'");
      }
      if (!bucket.query.has_value()) {
        throw std::runtime_error("facet '" + std::string(facetName)
            + "': query_facet bucket '" + std::string(bucket.name)
            + "' requires a query");
      }
      try {
        plan.bucketQueries[i] = parser.parse(*bucket.query);
      } catch (const std::runtime_error& error) {
        auto info = classifyException(error, ErrorKind::INVALID_REQUEST);
        throw ApiError(info.kind, info.code, "facet '" + std::string(facetName)
            + "': query_facet bucket '" + std::string(bucket.name)
            + "': " + error.what());
      }
    }

    std::string valueName = "facet '" + std::string(facetName)
        + "': selected";
    ValueSequence selected = facetReq.selected.has_value()
        ? ValueSequence(*facetReq.selected, valueName,
                        ValueSequence::NullError::MUST_NOT_BE_NULL)
        : ValueSequence();
    if (selected.empty()) return plan;

    auto indexes = req.requestPool.make_span<size_t>(selected.size());
    std::unordered_set<std::string_view> seen;
    size_t out = 0;
    selected.visit([&](const auto& viewed) {
      for (const auto& value : viewed) {
        std::string_view selectedName;
        using Value = std::decay_t<decltype(value)>;
        if constexpr (std::is_same_v<Value, api::Val>) {
          const auto* text = std::get_if<std::string_view>(&value.kind);
          if (text == nullptr) {
            throw std::runtime_error(valueName + " values must be strings");
          }
          selectedName = *text;
        } else if constexpr (std::is_same_v<Value, std::string_view>) {
          selectedName = value;
        } else {
          throw std::runtime_error(valueName + " values must be strings");
        }
        auto found = bucketIndexes.find(selectedName);
        if (found == bucketIndexes.end()) {
          throw std::runtime_error("facet '" + std::string(facetName)
              + "': selected bucket name '" + std::string(selectedName)
              + "' does not match any query_facet bucket");
        }
        if (!seen.insert(selectedName).second) {
          throw std::runtime_error("facet '" + std::string(facetName)
              + "': duplicate selected bucket name '"
              + std::string(selectedName) + "'");
        }
        indexes[out++] = found->second;
      }
    });
    plan.selectedBuckets = indexes;
    return plan;
  }

  void validateQueryFacetQueries(FacetParsePlan& plan, std::string_view name) {
    plan.planning = createPlanningContext(name);
    for (Query* query : plan.bucketQueries) {
      query->validateLogical(*plan.planning);
    }
  }

  void validateUnselectedQueryFacetQueries(
      OpsMap ops, Query::PlanningContext& planning) {
    for (const auto& [key, childView] : lastWins(ops)) {
      unused(key);
      const api::SearchOp& child = **childView;
      auto prepared = preparedFacets.find(&child);
      if (prepared == preparedFacets.end()
          || prepared->second.bucketQueries.empty()) {
        continue;
      }
      FacetParsePlan& plan = prepared->second;
      plan.planning = &planning;
      std::unordered_set<size_t> selected;
      if (plan.refinerPlanned) {
        selected.insert(plan.selectedBuckets.begin(),
                        plan.selectedBuckets.end());
      }
      for (size_t i = 0; i < plan.bucketQueries.size(); i++) {
        if (!selected.contains(i)) {
          plan.bucketQueries[i]->validateLogical(planning);
        }
      }
    }
  }

  FacetReq* createQueryFacetReq(
      std::string_view facetName, const api::QueryFacet& facetReq,
      const FacetParsePlan& plan, bool bucketChild) {
    assert(plan.planning != nullptr);
    auto* facet = luxir::arenaCreate<QueryFacetReq>(
        req.arena, req, view(), facetReq, facetName, plan.bucketQueries,
        *plan.planning, bucketChild);
    req.addMaterializationStep(*facet);
    configureMeasure(*facet, resolveMeasure(facetReq));
    return facet;
  }

  std::vector<ParsedFilter> prepareFacetSelections(
      OpsMap ops,
      ParseContext& parseContext,
      ProtobufQueryParser& parser,
      bool refinedResultRequested, std::vector<Query*>* menuFilters) {
    auto children = lastWins(ops);
    std::sort(children.begin(), children.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    auto selectionHasConsumer = [&](
        std::span<const std::string_view> exceptOps) {
      if (refinedResultRequested) return true;
      return std::ranges::any_of(children, [&](const auto& child) {
        return std::ranges::find(exceptOps, child.first) == exceptOps.end();
      });
    };

    std::vector<ParsedFilter> derived;
    auto add = [&](std::span<Query*> clauses, std::span<const std::string_view> exceptOps,
                   bool visible, bool combine) {
      auto append = [&](ParsedFilter filter) {
        if (menuFilters) menuFilters->push_back(filter.query);
        if (visible) {
          filter.selection = true;
          derived.push_back(filter);
          skipCount(SkipStats::selectionLogicalFiltersPlanned);
        }
      };
      if (combine) {
        append({combineAnySelectionPredicates(clauses), exceptOps,
                clauses.size() == 1 ? std::span<Query* const>{} : clauses});
      } else {
        for (auto* clause : clauses) append({clause, exceptOps});
      }
    };
    for (const auto& [key, childView] : children) {
      const api::SearchOp& child = **childView;
      const auto* fieldProto = std::get_if<api::FieldFacet>(&child.kind);
      const auto* rangeProto = std::get_if<api::RangeFacet>(&child.kind);
      const auto* queryProto = std::get_if<api::QueryFacet>(&child.kind);
      if (fieldProto == nullptr && rangeProto == nullptr
          && queryProto == nullptr) continue;
      if (child.domain && movesView(*child.domain)) {
        const auto& selected = fieldProto ? fieldProto->selected
            : rangeProto ? rangeProto->selected : queryProto->selected;
        if (selected && !ValueSequence(*selected, "facet '" + std::string(key) + "': selected").empty()) {
          throw RequestError("facet '" + std::string(key)
              + "': selected requires a TopDocs owner in the same space; transform the owning list's domain");
        }
        continue;
      }

      auto inherited = options;
      options = inherited.child(child, key);
      auto inheritedCoercion = parseContext.coerceContext;
      parseContext.coerceContext.dateInputUnit = RequestFlags::dateInputUnit(options.flags);
      parseContext.coerceContext.decimalScaled = (options.flags & RequestFlags::DECIMAL_SCALED) != 0;
      auto restoreOptions = scope_guard([&]() noexcept {
        options = inherited;
        parseContext.coerceContext = inheritedCoercion;
      });
      constexpr auto placement = OpsPlacement::TOP_DOCS;
      if (fieldProto != nullptr) {
        validateSelectionEnvelope(key, *fieldProto, placement);
        std::string valueName = "facet '" + std::string(key)
            + "': selected";
        ValueSequence selected = fieldProto->selected.has_value()
            ? ValueSequence(*fieldProto->selected, valueName,
                            ValueSequence::NullError::MUST_NOT_BE_NULL)
            : ValueSequence();
        if (selected.empty()) continue;

        QueryBuilder builder(req.requestPool, *req.schema,
                             parseContext.coerceContext, key, &req.record->warnings, &parseView.fields);
        CanonicalValueSet canonical = builder.canonicalizeFieldValues(
            parseView.fields.resolveLocal(fieldProto->field, OpClass::VALUE), selected, true);
        FacetReq* facet = createFieldFacetReq(
            key, *fieldProto, OpsPlacement::TOP_DOCS, &canonical);
        preparedFacets.emplace(
            &child, FacetParsePlan{
                .execution = facet,
                .bucketQueries = {},
                .selectedBuckets = {}});

        std::span<const std::string_view> exceptOps;
        bool anySelection = fieldProto->selection_mode.value_or(api::SelectionMode::ANY) == api::SelectionMode::ANY;
        if (anySelection) {
          auto except = req.requestPool.make_span<std::string_view>(1);
          except[0] = key;
          exceptOps = except;
        }
        bool visible = selectionHasConsumer(exceptOps);
        if (!visible) {
          skipCount(SkipStats::selectionRefinersElided);
          if (!menuFilters) continue;
        }

        auto clauses = req.requestPool.make_span<Query*>(canonical.size());
        for (size_t i = 0; i < clauses.size(); i++) {
          clauses[i] = builder.createAnyOfQuery(canonical.element(i));
          if (visible) skipCount(SkipStats::selectionValueFiltersPlanned);
        }
        add(clauses, exceptOps, visible, anySelection);
        continue;
      }

      if (rangeProto != nullptr) {
        validateSelectionEnvelope(key, *rangeProto, placement);
        std::string valueName = "facet '" + std::string(key)
            + "': selected";
        ValueSequence selected = rangeProto->selected.has_value()
            ? ValueSequence(*rangeProto->selected, valueName,
                            ValueSequence::NullError::MUST_NOT_BE_NULL)
            : ValueSequence();
        if (selected.empty()) continue;
        FacetReq* facet = createRangeFacetReq(
            key, *rangeProto, OpsPlacement::TOP_DOCS);
        preparedFacets.emplace(
            &child, FacetParsePlan{
                .execution = facet,
                .bucketQueries = {},
                .selectedBuckets = {}});
        auto& range = static_cast<IntFacetRangeReq&>(*facet);
        auto indexes = range.selectedBucketIndexes();
        auto fences = range.bucketFences();
        std::span<const std::string_view> exceptOps;
        bool anySelection = rangeProto->selection_mode.value_or(api::SelectionMode::ANY) == api::SelectionMode::ANY;
        if (anySelection) {
          auto except = req.requestPool.make_span<std::string_view>(1);
          except[0] = key;
          exceptOps = except;
        }
        bool visible = selectionHasConsumer(exceptOps);
        if (!visible) {
          skipCount(SkipStats::selectionRefinersElided);
          if (!menuFilters) continue;
        }

        auto clauses = req.requestPool.make_span<Query*>(indexes.size());
        for (size_t i = 0; i < indexes.size(); i++) {
          size_t bucket = indexes[i];
          clauses[i] = req.requestPool.make<NumericPredicateQuery>(
              range.fieldName, fences[bucket], fences[bucket + 1] - 1);
          if (visible) skipCount(SkipStats::selectionValueFiltersPlanned);
        }
        add(clauses, exceptOps, visible, anySelection);
        continue;
      }

      FacetParsePlan plan = createQueryFacetPlan(
          key, *queryProto, placement, parser);
      auto [prepared, inserted] = preparedFacets.emplace(&child, plan);
      assert(inserted);
      if (plan.selectedBuckets.empty()) continue;
      std::span<const std::string_view> exceptOps;
      bool anySelection = queryProto->selection_mode.value_or(api::SelectionMode::ANY) == api::SelectionMode::ANY;
      if (anySelection) {
        auto except = req.requestPool.make_span<std::string_view>(1);
        except[0] = key;
        exceptOps = except;
      }
      bool visible = selectionHasConsumer(exceptOps);
      prepared->second.refinerPlanned = visible;
      if (!visible) {
        skipCount(SkipStats::selectionRefinersElided);
        if (!menuFilters) continue;
      }
      auto clauses = req.requestPool.make_span<Query*>(
          plan.selectedBuckets.size());
      for (size_t i = 0; i < clauses.size(); i++) {
        clauses[i] = plan.bucketQueries[plan.selectedBuckets[i]];
        if (visible) skipCount(SkipStats::selectionValueFiltersPlanned);
      }
      add(clauses, exceptOps, visible, anySelection);
    }
    return derived;
  }

  bool facetChildrenOnly(const OpsMap& ops, int depth = 1) const {
    if (depth >= maxOpDepth) return ops.empty();
    for (const auto& [name, child] : ops) {
      if (!std::visit([&](const auto& op) {
        using Op = std::decay_t<decltype(op)>;
        if constexpr (std::is_same_v<Op, api::TypedFacet>) return true;
        if constexpr (std::is_same_v<Op, api::FieldFacet> || std::is_same_v<Op, api::RangeFacet>
            || std::is_same_v<Op, api::QueryFacet> || std::is_same_v<Op, api::CompositeFacet>) {
          return facetChildrenOnly(op.ops, depth + 1);
        }
        return false;
      }, child->kind)) return false;
    }
    return true;
  }

  Query* foldListFilters(Query* query, std::span<Query*> filters) {
    if (filters.empty()) return query;
    auto mandatory = req.requestPool.make_span<Query*>(1);
    mandatory[0] = query;
    return req.requestPool.make<BooleanQuery>(
        mandatory, std::span<Query*>{}, std::span<Query*>{}, filters);
  }

  std::span<Query*> quoteLeadQueries(const SimpleQueryWords& quote) {
    if (req.flags & RequestFlags::NO_COMMON_GRAMS) return {};
    auto& reader = *view();
    bool hasPairs = false;
    for (const auto& target : quote.typed.fields) {
      const auto& phrase = quote.phrase[(size_t)target.group];
      if (phrase.terms.size() < 3) return {};
      if (hasPairs) continue;
      auto finished = phrase.positions.first(phrase.terms.size() - 1);
      if (std::ranges::adjacent_find(finished, [](int32_t a, int32_t b) { return (int64_t)b - a == 1; })
          == finished.end()) continue;
      hasPairs = reader.field(target.name).hasCommonGrams();
    }
    if (!hasPairs) return {};
    auto leads = req.requestPool.make_span<Query*>(quote.typed.fields.size());
    for (size_t i = 0; i < leads.size(); ++i) {
      const auto& target = quote.typed.fields[i];
      const auto& phrase = quote.phrase[(size_t)target.group];
      size_t finished = phrase.terms.size() - 1;
      leads[i] = req.requestPool.make<PhraseQuery>(target.name, req.requestPool.copy_span(phrase.terms.first(finished)),
                                                  phrase.positions.first(finished));
    }
    return leads;
  }

  TopDocsReq::StepDomain stepDomain(Query* query, std::span<ParsedFilter> filters,
                                  const DomainVariantPlan& variants) {
    auto selection = [&](size_t i) { return filters[i].selection; };
    auto indexes = std::views::iota(size_t{0}, filters.size());
    if (std::ranges::none_of(indexes, selection)) return {};
    for (size_t v = 1; v < variants.variantCount(); ++v) {
      // A facet can share its match set only if its route drops every selection
      // and keeps every other filter, with no query reset or added predicates.
      if (variants.frame(v) == DomainVariantPlan::Frame::INHERIT && variants.extraSources(v).empty()
          && std::ranges::all_of(indexes, [&](size_t i) { return variants.includesFilter(v, i) != selection(i); })) {
        return {.variant = v};
      }
    }
    auto kept = req.requestPool.make_span<Query*>(filters.size());
    size_t n = 0;
    for (size_t i : indexes) if (!selection(i)) kept[n++] = filters[i].query;
    return {.query = foldListFilters(query, kept.first(n))};
  }

  std::span<ParsedFilter> appendDerivedFilters(
      std::span<ParsedFilter> explicitFilters,
      std::vector<ParsedFilter> derived) {
    if (derived.empty()) return explicitFilters;
    auto filters = req.requestPool.make_span<ParsedFilter>(
        explicitFilters.size() + derived.size());
    std::copy(explicitFilters.begin(), explicitFilters.end(), filters.begin());
    std::move(derived.begin(), derived.end(),
              filters.begin() + explicitFilters.size());
    return filters;
  }

  Query* descendantClause(Query* query, std::string& path) {
    if (query->getKind() == QueryKind::KNN) {
      path = ((KnnQuery*)query)->getSourcePath();
      return query;
    }
    if (query->getKind() == QueryKind::TO_PARENT) {
      auto& join = *(ToParentQuery*)query;
      path = join.sourcePath();
      return join.getChild();
    }
    if (query->getKind() == QueryKind::BOOST) {
      auto& boost = *(BoostQuery*)query;
      auto* child = descendantClause(boost.getChild(), path);
      return req.requestPool.make<BoostQuery>(child, boost.getBoost());
    }
    if (query->getKind() == QueryKind::CONSTANT_SCORE) {
      auto& constant = *(ConstantScoreQuery*)query;
      auto* child = descendantClause(constant.getChild(), path);
      return req.requestPool.make<ConstantScoreQuery>(child, constant.getScoreProfile());
    }
    return query;
  }

  // Row operations of a list (owner). replay names a clause of the list's
  // query or filters (`scope`); a fusion's are those of its sources and its
  // own filters.
  void parseRowOps(SearchOp& owner, const decltype(api::TopDocs::row_ops)& rowOps,
                   std::span<const std::string_view> fields,
                   const NamedClauses& scope, int depth, std::span<const ExtraColumn> extras = {}) {
    if (rowOps.empty()) {
      if (req.checkingSettings) {
        resolveReturnFields(req, *view(), fields, extras, false, owner.decorators);
        return;
      }
      // Only ends need coverage validated even when there will be no hits.
      for (auto field : fields) {
        if (!field.contains("__")) continue;
        auto leaf = field;
        auto path = view()->path();
        if (leaf.starts_with('/')) {
          leaf.remove_prefix(1);
          path = {};
        }
        while (leaf.starts_with("../") && !path.empty()) {
          leaf.remove_prefix(3);
          path = spaceParentPath(path);
        }
        if (leaf.contains('*') || dynamic_cast<ValueEndsFieldType*>(
                req.schema->getFieldTypePtr(Schema::qualify(path, leaf)))) {
          resolveReturnFields(req, *view(), std::span(&field, 1), {}, false, owner.decorators);
        }
      }
      return;
    }
    if (depth >= maxOpDepth) throw RequestError("row_ops exceeds the operation nesting limit");
    // Explicit names can be validated now. The emitter checks discovered fields
    // against the row operation's extra column when there are rows to return.
    auto returned = resolveReturnFields(req, *view(), fields, extras, false, owner.decorators);
    for (auto& [name, wire] : lastWins(rowOps)) {
      validateName(name, "row operation");
      if (name.starts_with('_')) throw RequestError("reserved row operation name '" + std::string(name) + "'");
      for (const auto& decorator : owner.decorators) if (decorator.decorator->columnName() == name) {
        throw RequestError("row operation '" + std::string(name) + "' conflicts with a decorator");
      }
      for (const auto& field : returned) if (field.outputKey == name) {
        throw RequestError("row operation '" + std::string(name) + "' conflicts with a returned field");
      }
      const auto& spec = **wire;
      auto* top = std::get_if<api::TopDocs>(&spec.kind);
      if (!top) throw RequestError("row operation '" + std::string(name) + "': this operation kind is not supported yet");
      if (!top->row_ops.empty() || !top->ops.empty() || top->collapse || top->diversify || !top->decorate.empty()) {
        throw RequestError("row operation '" + std::string(name) + "': nested operations, collapse, diversify and decorators are not supported yet");
      }
      auto inherited = options;
      options = options.child(spec, name);
      auto restore = scope_guard([&]() noexcept { options = inherited; });
      std::string path(view()->path());
      Query* selectedRows = nullptr;
      RowVectorReplay* replay = nullptr;
      if (spec.domain) {
        const auto& domain = *spec.domain;
        if (domain.query) throw RequestError("row operation '" + std::string(name) + "': domain.query is not supported yet");
        if (domain.apply_parent_filters) throw RequestError("row operation '" + std::string(name) + "': apply_parent_filters requires domain.query");
        if (domain.replay) {
          auto clauseName = *domain.replay;
          auto fail = [&](std::string_view why) {
            throw RequestError("domain.replay '" + std::string(clauseName) + "': " + std::string(why));
          };
          if (domain.to) fail("cannot be combined with domain.to");
          const auto& clause = listClause(scope, clauseName, "domain.replay");
          if (clause.prohibited) fail("a prohibited clause has no matched rows");
          path = clause.path;
          selectedRows = descendantClause(clause.query, path);
          auto base = view()->path();
          if (path.empty() || path == base || (!base.empty() && !path.starts_with(std::string(base) + '.'))) {
            fail("the clause does not select descendant rows");
          }
          if (logicalConsumesDomain(*selectedRows)) {
            // A kNN leaf, under boosts or a constant score, replays as the
            // rows with a vector, scored exactly by RowVectorReplay.
            float boost = 1.0f;
            ConstantScoreQuery* constant = nullptr;
            Query* leaf = selectedRows;
            for (;;) {
              if (leaf->getKind() == QueryKind::BOOST) {
                boost *= ((BoostQuery*)leaf)->getBoost();
                leaf = ((BoostQuery*)leaf)->getChild();
              } else if (leaf->getKind() == QueryKind::CONSTANT_SCORE) {
                constant = (ConstantScoreQuery*)leaf;
                leaf = constant->getChild();
              } else break;
            }
            if (leaf->getKind() != QueryKind::KNN) {
              fail("a kNN inside a compound clause cannot be replayed per row; name the kNN clause itself");
            }
            replay = luxir::arenaCreate<RowVectorReplay>(req.arena, *(KnnQuery*)leaf, boost, constant == nullptr);
            selectedRows = req.requestPool.make<ExistsQuery>(replay->field);
            if (constant) {
              selectedRows = req.requestPool.make<ConstantScoreQuery>(selectedRows, constant->getScoreProfile());
            }
          }
        } else if (domain.to) path = domainPath(*domain.to);
      }
      auto scope = parseView.scoped(path);
      auto* copy = arenaCreate<api::TopDocs>(req.arena, *top);
      if (spec.domain && !spec.domain->filter.empty()) {
        auto filters = req.requestPool.make_span<api::Filter>(top->filter.size() + spec.domain->filter.size());
        std::copy(top->filter.begin(), top->filter.end(), filters.begin());
        for (size_t i = 0; i < spec.domain->filter.size(); i++) {
          auto* query = arenaCreate<api::Query>(req.arena, spec.domain->filter[i]);
          filters[top->filter.size() + i].query = query;
        }
        copy->filter = filters;
      }
      auto* row = parseTopDocs(name, *copy, TopDocsPlacement::ROW_OP, selectedRows);
      req.addMaterializationStep<&TopDocsReq::validateRowExecution>(*row);
      row->emptyRowFields = resolveReturnFields(req, *row->view, top->fields, {}, false);
      row->vectorReplay = replay;
      row->parent = &owner;
      owner.rowOps.push_back(row);
    }
  }

  bool prepareTypedFacet(std::string_view name, const TypedFacetQuery& menu,
                         FacetTermFilterSpec& filter, MultiTermQuery*& admission) {
    if (!menu.typed) return false;
    try {
      const auto& target = parseView.fields.resolveLocal(menu.field, OpClass::VALUE, name);
      filter.typeable = true;
      filter.rejectFitted = target.fieldType->longTerms != TermPolicy::REJECT;
      if (menu.prefix.empty()) return true;
      if (!canQuoteTypedValue(menu.prefix)) return false;
      QueryBuilder builder(req.requestPool, *req.schema, coerceContext(*req.timeZone), name, nullptr,
                           &parseView.fields, view().get(), req.searchConfig.multiterm_min_prefix_length);
      filter.regex = builder.compileCaselessPrefix(target, menu.prefix);
      if (!filter.regex || filter.regex->fittedPrefix || filter.regex->kind == automaton::ByteDfaKind::NONE) return false;
      if (req.record->budget.getLimits().limited()) {
        auto* prefix = builder.createPrefixQuery(target, menu.prefix, 0, true);
        if (prefix->getKind() != QueryKind::NONE) admission = static_cast<MultiTermQuery*>(prefix);
      }
      return true;
    } catch (const RequestError&) {
      return false;
    } catch (const ResourceExhaustedError& error) {
      if (!MultiTermBudget::isLimit(error)) throw;
      return false;
    }
  }

  void addTypedFacet(RootOp& root, const PendingMenu& pending) {
    auto key = build::arenaStr(req.requestPool, std::format("{}/{}", pending.list, pending.name));
    auto& entry = req.placed.try_emplace(key, pending.list, pending.name, api::Val{}).first->second;
    auto& results = entry.result.kind.emplace<api::DocList>().ops;
    ArenaResource output(&req.arena);
    build::opsSlot(results, 1, pending.name, output)->kind.emplace<api::FacetResult>();

    auto* previousRecord = req.record;
    auto previousOptions = options;
    auto* previousNames = names;
    auto restore = scope_guard([&]() noexcept {
      req.record = previousRecord;
      options = previousOptions;
      names = previousNames;
    });
    auto* record = arenaCreate<OpRecord>(req.arena, req, key, nullptr);
    req.records.push_back(record);
    req.record = record;
    names = nullptr;
    options = pending.options;
    auto boxContext = createParseContext(pending.name);
    boxContext.warnings = nullptr;  // As in the list, what somebody types adds no warning.

    options = pending.options.child(*pending.op, pending.name);
    auto context = createParseContext(pending.name);
    ParsedDomain domain;
    if (pending.op->domain) domain = parseDomain(*pending.op->domain, pending.name, context);
    auto menu = ProtobufQueryParser(boxContext).parseTypedFacet(*pending.box);
    FacetTermFilterSpec filter;
    MultiTermQuery* admission = nullptr;
    if (!prepareTypedFacet(pending.name, menu, filter, admission)) {
      if (domain.query || !domain.filters.empty()) validateDomainQuery(domain, *createPlanningContext(pending.name));
      return;
    }

    if (req.resolvedFields) {
      req.resolvedFields->push_back(std::format("op {}: typed_facet suggests values of '{}'", pending.name, menu.field));
    }
    auto* child = req.requestPool.make<api::SearchOp>();
    auto& proto = child->kind.emplace<api::FieldFacet>();
    proto.field = menu.field;
    proto.limit = std::get<api::TypedFacet>(pending.op->kind).limit;
    proto.mincount = 1;
    proto.count_unit = api::FieldFacet_::CountUnit::DOCS;
    auto* hidden = req.requestPool.make<api::TopDocs>();
    hidden->limit = 0;
    hidden->count_limit = 0;
    auto ops = req.requestPool.make_span<OpsMap::value_type>(1);
    ops[0] = {pending.name, {child}};
    hidden->ops = OpsMap(ops);

    auto* query = domain.query ? domain.query : menu.query;
    bool all = query->getKind() == QueryKind::ALL;
    if (!all || !domain.filters.empty() || !pending.filters.empty()) {
      auto predicates = req.requestPool.make_span<Query*>(1 + domain.filters.size() + pending.filters.size());
      auto end = predicates.begin();
      if (!all) *end++ = query;
      end = std::ranges::copy(domain.filters, end).out;
      end = std::ranges::copy(pending.filters, end).out;
      query = req.requestPool.make<BooleanQuery>(std::span<Query*>{}, std::span<Query*>{}, std::span<Query*>{},
                                                predicates.first(end - predicates.begin()));
    }
    auto* list = parseTopDocs(pending.name, *hidden, TopDocsPlacement::ROOT_OP, query);
    list->name = key;
    list->flags = options.flags;
    // Spellings take one allowance in planning. Collection and prefix admission
    // start another after the hidden list's weights are made.
    req.addMaterializationStep<&MultiTermBudget::refund>(record->budget);
    auto* facet = static_cast<StrFacetOp*>(
        createFieldFacetReq(pending.name, proto, OpsPlacement::TOP_DOCS, nullptr, std::move(filter)));
    facet->typed = menu.typed;
    if (admission) facet->prefixAdmission.emplace(admission, createPlanningContext(pending.name), pending.choices, pending.listPlanning);
    preparedFacets.emplace(child, FacetParsePlan{.execution = facet, .bucketQueries = {}, .selectedBuckets = {}});
    addSubs(*list, hidden->ops, 1, OpsPlacement::TOP_DOCS);
    root.subOps.emplace(key, list);
    list->parent = &root;
  }

  // Only a visible list at the root of the request has steps.
  TopDocsReq* parseTopDocs(std::string_view name,
                           const luxir::api::TopDocs& topDocsReq,
                           TopDocsPlacement placement, Query* selectedRows = nullptr,
                           ListStep* list = nullptr, const ListChildren* children = nullptr) {
    if (!topDocsReq.settings.empty() || !topDocsReq.unset.empty()) {
      throw ApiError(ErrorKind::INTERNAL, "internal", std::format("top_docs '{}': settings were not resolved", name));
    }
    OpsMap ops = children ? children->visible : topDocsReq.ops;
    TopDocsPins* pins = nullptr;
    if (!topDocsReq.pins.empty()) {
      std::string_view unsupported;
      if (placement == TopDocsPlacement::FUSION_SOURCE) unsupported = "pins are not supported on fusion sources";
      else if (placement == TopDocsPlacement::ROW_OP) unsupported = "pins are not supported on row_ops lists";
      else if (inBucket) unsupported = "pins are not supported in buckets";
      else if (topDocsReq.diversify) unsupported = "pins are not supported with diversify";
      else if (topDocsReq.collapse) {
        const auto& collapse = *topDocsReq.collapse;
        if (!collapse.head_sort.empty()) unsupported = "pins are not supported with collapse.head_sort";
        else if (!collapse.sort.empty()) unsupported = "pins are not supported with collapse.sort";
        else if (collapse.get_count.value_or(false) || !collapse.ops.empty())
          unsupported = "pins are not supported with collapse member replay (get_count or ops)";
      }
      if (!unsupported.empty()) throw RequestError(std::format("top_docs '{}': {}", name, unsupported));
      if (!req.pinPlans) req.pinPlans = arenaCreate<TopDocsPinPlans>(req.arena);
      pins = req.pinPlans->get(req, topDocsReq, name);
    }
    if (topDocsReq.highlight) {
      if (placement == TopDocsPlacement::FUSION_SOURCE) {
        throw RequestError("fusion sources cannot highlight; put highlight on fusion");
      }
      if (placement == TopDocsPlacement::ROW_OP) {
        throw RequestError("highlight is not supported on row_ops lists");
      }
    }
    int64_t countLimit = topDocsReq.count_limit.value_or(0);
    if (countLimit < -2) {
      throw std::runtime_error(
          "top_docs '" + std::string(name) + "': count_limit must be >= -2");
    }
    // An estimate is a bounded count with an estimator behind it. N = 1 holds
    // pruning only until the first hit, and the bounded routes bring the rest:
    // exact when free or when ranking never pruned, and exact on any list that
    // cannot bound its count. Fusion sources report no count of their own.
    bool estimateCount = placement != TopDocsPlacement::FUSION_SOURCE
        && (countLimit == -2
            || ((options.flags & RequestFlags::ESTIMATE_COUNT) != 0
                && (!topDocsReq.count_limit.has_value() || countLimit > 0)));
    if (countLimit == -2 || (estimateCount && countLimit == 0)) countLimit = 1;
    bool reportCount = countLimit != 0;
    // Place the Query in the requestPool since it uses things like string_view that directly reference
    // the request.
    CollapsePlan* groupKeys = nullptr;
    DiversifyPlan* diversify = nullptr;
    if (topDocsReq.diversify) {
      auto keys = diversifyKeySpec(topDocsReq);
      groupKeys = resolveCollapse(keys,
          placement != TopDocsPlacement::FUSION_SOURCE && countLimit != 0);
      diversify = luxir::arenaCreate<DiversifyPlan>(req.arena,
          *groupKeys, (size_t)*topDocsReq.diversify->max_per_key, req.memoryTracker);
    }
    CollapsePlan* collapse = nullptr;
    if (topDocsReq.collapse) {
      if (placement == TopDocsPlacement::FUSION_SOURCE) {
        const auto& spec = *topDocsReq.collapse;
        if (!spec.head_sort.empty() || !spec.sort.empty() || spec.get_count.value_or(false) || !spec.ops.empty()) {
          throw RequestError("fusion source '" + std::string(name)
              + "': collapse supports only field and missing; head_sort, sort, get_count and ops"
                " require source finalization");
        }
      }
      collapse = groupKeys = resolveCollapse(*topDocsReq.collapse,
          placement != TopDocsPlacement::FUSION_SOURCE && countLimit != 0);
      enclosingCollapse = collapse;
      // Facets under a collapsed list count groups unless they say otherwise.
      inheritedFacetMeasure = collapse;
    }
    // A fusion source shares the fusion's names.
    auto* outerNames = names;
    auto restoreNames = scope_guard([&]() noexcept { names = outerNames; });
    if (placement != TopDocsPlacement::FUSION_SOURCE) openNames(&topDocsReq);
    auto parseContext = createParseContext(name);
    parseContext.list = &topDocsReq;
    ProtobufQueryParser parser(parseContext);
    // An absent query selects all documents: the domain is then whatever the
    // filters carve out (browse / filter-only search). Boolean normalization
    // eliminates the match-all when filters fold in beside it.
    if (list) list->startParse();
    std::vector<TypedBox> boxes;
    parseContext.boxes = &boxes;
    StepSlot steps = list ? StepSlot{.list = list, .required = true}
        : StepSlot{.fixed = placement == TopDocsPlacement::FUSION_SOURCE
              ? "the list is a source of a fusion" : "the list is not at the root of the request", .required = true};
    auto& warnings = req.record->warnings;
    size_t warned = warnings.size(), noted = req.resolvedFields ? req.resolvedFields->size() : 0;
    Query* query = topDocsReq.query.has_value()
      ? parser.parse(*topDocsReq.query, steps)
      : selectedRows ? selectedRows : req.requestPool.make<AllQuery>();
    if (list && list->takers > 1) {
      // Which of them would have to find more is not known, so each gets its
      // fixed form, which need not be its step 0. Names, warnings and notes are
      // all that a parse leaves behind; weights charge the budget.
      assert(list->step == 0);
      list->startParse();
      names->clear();
      boxes.clear();
      warnings.resize(warned);
      if (req.resolvedFields) req.resolvedFields->resize(noted);
      query = parser.parse(*topDocsReq.query, {.fixed = "the list requires more than one query with steps", .required = true});
    }
    parseContext.boxes = nullptr;
    if (list) list->addsUp(scoresAdded(*query));
    const auto* quote = list && list->openQuote.words ? &list->openQuote : nullptr;
    auto* matchKeys = luxir::arenaCreate<MatchKeys>(req.arena, req, name, boxes);
    auto hasCaretValue = [](const TypedBox& box) { return box.required && box.caretValue.has_value(); };
    if (list && boxes.size() == 1 && hasCaretValue(boxes.front()) && list->step == 0
        && !list->caretBeginning && view()->liveDocs() > 0) {
      assert(!quote);
      list->caretRetry = true;
      if (!list->record) list->record = &req.openRecord(name);
      matchKeys->note("an empty list can try the caret value as a beginning");
    } else if (list && boxes.size() > 1 && std::ranges::any_of(boxes, hasCaretValue)) {
      matchKeys->note("the caret value uses the index-wide reading: the list has more than one box");
    }
    if (placement == TopDocsPlacement::ROW_OP) refuseMatchKeys(topDocsReq.fields, "row_ops lists");
    else if (placement != TopDocsPlacement::FUSION_SOURCE) matchKeys->useIn(topDocsReq.fields);
    Query* resultQuery = topDocsReq.query || selectedRows ? query : nullptr;
    int64_t offset = topDocsReq.offset.value_or(0);
    if (offset < 0) {
      throw std::runtime_error(
          "top_docs '" + std::string(name) + "': offset must be >= 0");
    }
    int64_t specifiedLimit = topDocsReq.limit.has_value() ? *topDocsReq.limit : 10;
    // limit to actual number of docs in the index (or all if limit == -1)
    int64_t maxDoc = view()->maxDoc();
    int64_t limit = specifiedLimit < 0 ? maxDoc : std::min(specifiedLimit, maxDoc);
    // Keep limit as the page size for request-shape decisions. Fusion source
    // offsets are response-shape fields and do not enlarge candidate pools.
    int64_t pageEnd = limit;
    if (limit > 0 && placement != TopDocsPlacement::FUSION_SOURCE) {
      pageEnd = offset >= maxDoc ? maxDoc : offset + std::min(limit, maxDoc - offset);
    }
    // The keys are read by the documents of the list, and rows are lists of others.
    bool takesKeys = placement != TopDocsPlacement::ROW_OP && placement != TopDocsPlacement::FUSION_SOURCE;
    auto parsedSorts = parseSorts(topDocsReq.sort, takesKeys ? matchKeys : nullptr,
        takesKeys && (topDocsReq.collapse || limit > 0),
        topDocsReq.collapse && !topDocsReq.collapse->sort.empty());
    std::optional<SortPlan> headSort;
    if (topDocsReq.collapse && !topDocsReq.collapse->head_sort.empty()) {
      headSort = parseSorts(topDocsReq.collapse->head_sort);
    }

    const int64_t rowsToKeep = pins ? TopDocsPins::rankingDepth(topDocsReq.pins, pageEnd, maxDoc) : pageEnd;
    // The heap can also certify the step threshold. Materialization can drop
    // that extra capacity when the ranking stream can tally matches directly.
    // With no ranked rows, a count certifies it. Always-open gates need none.
    int64_t topCount = rowsToKeep;
    if (list && list->enough > 0) {
      if (rowsToKeep > 0) {
        topCount = std::max(rowsToKeep, std::min(list->enough, maxDoc));
      } else if (countLimit == 0) {
        countLimit = -1;
        if (groupKeys) groupKeys->getNumber = true;
      }
    }
    // One organic hit settles the reading even when no rows or count are requested.
    if (list && list->caretRetry && topCount == 0 && countLimit == 0) topCount = 1;

    if (placement == TopDocsPlacement::FUSION_SOURCE) {
      if (!topDocsReq.row_ops.empty()) throw RequestError("row_ops on fusion sources are not supported yet");
      if (!topDocsReq.ops.empty()) {
        throw std::runtime_error(
            "fusion source '" + std::string(name)
            + "': ops are not executed under Fusion; put them in Fusion.ops");
      }
      for (size_t i = 0; i < topDocsReq.filter.size(); i++) {
        if (!topDocsReq.filter[i].except_ops.empty()) {
          throw std::runtime_error(
              "fusion source '" + std::string(name) + "'.filter["
              + std::to_string(i)
              + "].except_ops: filter routing has no target on a fusion source");
        }
      }
    }
    parseContext.inFilter = true;
    auto explicitFilters = parseFilters(
        parser, topDocsReq.filter, &topDocsReq.ops, "top_docs.filter");
    parseContext.inFilter = false;
    if (selectedRows && topDocsReq.query) {
      auto all = req.requestPool.make_span<ParsedFilter>(explicitFilters.size() + 1);
      std::copy(explicitFilters.begin(), explicitFilters.end(), all.begin());
      all.back() = {selectedRows, {}};
      explicitFilters = all;
    }
    auto* pending = children ? children->menu : nullptr;
    std::vector<Query*>* menuFilters = nullptr;
    if (pending) {
      if (!pending->op->domain || !pending->op->domain->query
          || pending->op->domain->apply_parent_filters.value_or(false)) menuFilters = &pending->filters;
      if (!boxes.empty()) pending->choices = boxes.front().choices;
    }
    if (children && !children->menuName.empty()) {
      for (auto& filter : explicitFilters) {
        auto excluded = std::ranges::find(filter.exceptOps, children->menuName);
        if (excluded == filter.exceptOps.end()) {
          if (menuFilters) menuFilters->push_back(filter.query);
          continue;
        }
        auto kept = req.requestPool.make_span<std::string_view>(filter.exceptOps.size() - 1);
        std::ranges::copy(std::ranges::subrange(excluded + 1, filter.exceptOps.end()),
                          std::ranges::copy(filter.exceptOps.begin(), excluded, kept.begin()).out);
        filter.exceptOps = kept;
      }
    }
    parseContext.list = nullptr;
    auto filters = appendDerivedFilters(
        explicitFilters, prepareFacetSelections(ops, parseContext, parser,
            pins || specifiedLimit != 0 || countLimit != 0
                || (list && (list->caretRetry || list->caretBeginning)), menuFilters));
    ParsedDomains parsedDomains = parseChildDomains(ops, parseContext);

    DomainVariantPlan domainVariants;
    bool routedFilterSyntax = std::any_of(
        filters.begin(), filters.end(), [](const ParsedFilter& filter) {
          return !filter.exceptOps.empty();
        });
    bool routedFilters = routedFilterSyntax || !parsedDomains.empty();
    if (routedFilterSyntax && parsedDomains.empty()) {
      domainVariants.begin(filters.size());
      addDomainVariants(
          ops, filters, parsedDomains, nullptr,
          domainVariants);
    }

    bool hasSelections = std::ranges::any_of(filters, &ParsedFilter::selection);
    constexpr int64_t quoteDepth = ListStep::OpenQuote::DEPTH;
    // The try has no count of the phrase without the selections.
    bool tryQuote = !pins && quote && placement == TopDocsPlacement::ROOT_OP && list->step == 0
        && list->quoteDepth > 0 && limit > 0
        && countLimit <= quoteDepth && !collapse && !diversify
        && !req.resolvedFields && !req.testForcePrepare && !routedFilters && !hasSelections
        && !parsedSorts.useFieldSort && rowsToKeep <= quoteDepth && list->enough <= quoteDepth
        && offset <= quoteDepth && offset < maxDoc
        && (specifiedLimit < 0 || specifiedLimit <= quoteDepth - offset)
        && !TopDocsReq::disableOpenQuoteTryForTests && !TopDocsReq::forgetFirstDocsForTests
        && std::ranges::all_of(quote->analyzed->phrase, &TypedText::Phrase::unfinished)
        && facetChildrenOnly(ops) && topDocsReq.row_ops.empty()
        && std::ranges::none_of(list->gates, [](const auto& gate) { return !gate.below; })
        && (countLimit >= 0 || !topDocsReq.min_score);
    bool exactQuoteTry = tryQuote && countLimit == -1;
    auto withMinScore = [&](Query* child) -> Query* {
      if (!topDocsReq.min_score) return child;
      if (!std::isfinite(*topDocsReq.min_score)) {
        throw std::runtime_error("top_docs '" + std::string(name) + "': min_score must be finite");
      }
      return req.requestPool.make<MinScoreQuery>(child, *topDocsReq.min_score);
    };
    query = withMinScore(tryQuote ? quote->words : query);
    Query* domainQuery = query;
    if (tryQuote) topCount = list->quoteDepth;
    else if (list && list->confirmedQuoteRows) topCount = 0;

    // By default TopDocs filters are ordinary Boolean filter clauses, so one
    // query tree owns both matching and preparation. Keep the routed filter
    // metadata on TopDocsReq; the toggle preserves the former passive domain
    // path as the benchmark baseline.
    CollectionRequirements requirements{
      .needRankedDocs = topCount > 0,
      .countLimit = tryQuote ? 0 : countLimit,
      .needExactDomain = !exactQuoteTry && !ops.empty()
    };
    bool countClauseDisabled =
        BooleanQuery::disableFilterClauseCountForTests
        && !requirements.needRankedDocs && requirements.needsCount();
    bool stepSelections = hasSelections && list && list->enough > 0;
    bool pinBypassesListFilters = pins && !filters.empty()
        && std::ranges::any_of(topDocsReq.pins, [hasSelections](const auto& pin) {
          return pin.ignore == api::Pin::Ignore::FILTERS
              || (hasSelections && pin.ignore == api::Pin::Ignore::SELECTIONS);
        });
    bool foldFilters = !pinBypassesListFilters && !routedFilters && !filters.empty()
        && !disableTopDocsFilterFold
        && !countClauseDisabled;
    bool ranksApart = foldFilters && requirements.needRankedDocs && topDocsReq.sort.empty()
        && collapse == nullptr && diversify == nullptr && !estimateCount
        && query->prefersExternalFiltersForTally();
    if (ranksApart && (requirements.needsCount() || requirements.needExactDomain)) foldFilters = false;
    auto* planningContext = createPlanningContext(name);
    auto visitFilterSources = [&](auto&& visit) {
      for (const auto& filter : filters) {
        for (size_t i = 0; i < filter.sourceCount(); i++) visit(*filter.source(i));
      }
    };
    // Separate prepared filters give ranking and pins the same selection.
    bool validatedFilters = foldFilters && (pins || ranksApart);
    if (validatedFilters) {
      bool prepared = false;
      visitFilterSources([&](const Query& filter) {
        filter.validateLogical(*planningContext);
        prepared |= filter.mayRequirePreparation() || logicalConsumesDomain(filter);
      });
      if (prepared) {
        foldFilters = !pins;
      } else if (ranksApart && std::ranges::none_of(filters, &ParsedFilter::composesUnion)) {
        // Without a count either way ranks the same. Apart is faster, on several threads too, if
        // the cache has the sets of all filters. Sets to be built first cost more than they save.
        auto sources = req.requestPool.make_span<Query*>(filters.size());
        std::ranges::transform(filters, sources.begin(), &ParsedFilter::query);
        foldFilters = planningContext->acceptExistingFilterUses(
            sources, false, FilterCache::AdmissionLane::CLAUSE).empty();
      }
    }
    if (foldFilters) {
      auto filterClauses = req.requestPool.make_span<Query*>(filters.size());
      for (size_t i = 0; i < filters.size(); i++) {
        filterClauses[i] = filters[i].query;
      }
      query = foldListFilters(query, filterClauses);
    }
    // The test-only wrapper must cover the complete effective query. This
    // also leaves the Boolean tree visible to normalization before wrapping.
    if (req.testForcePrepare) {
      query = req.requestPool.make<ForcePrepareQuery>(query);
      domainQuery = req.requestPool.make<ForcePrepareQuery>(domainQuery);
    }

    Query* quoteCountQuery = nullptr;
    if (tryQuote && estimateCount) {
      auto clauses = req.requestPool.make_span<Query*>(filters.size());
      std::ranges::transform(filters, clauses.begin(), &ParsedFilter::query);
      quoteCountQuery = foldListFilters(withMinScore(resultQuery), clauses);
    }
    // Facets that can count the word domain do so on the first try. Exact
    // facets come from the later phrase pass.
    auto quoteLeads = tryQuote && (exactQuoteTry || topDocsReq.ops.empty())
        ? quoteLeadQueries(*quote->analyzed) : std::span<Query*>{};
    // One unconditional serial pass validates the complete effective query,
    // including score decorations that an unscored Weight would not consume.
    // Folded filters are already children of query; passive filters remain
    // separate roots and must be visited explicitly.
    query->validateLogical(*planningContext);
    if (quoteCountQuery) quoteCountQuery->validateLogical(*planningContext);
    else if (tryQuote) resultQuery->validateLogical(*planningContext);
    for (auto* lead : quoteLeads) lead->validateLogical(*planningContext);
    if (domainQuery != query && req.testForcePrepare) {
      // The test-only domain product has its own ForcePrepareQuery root. Its
      // child is already in the effective tree, but the wrapper itself is a
      // separate createWeight root and must make the same explicit visit.
      domainQuery->validateLogical(*planningContext);
    }
    if (!foldFilters && !validatedFilters)
      visitFilterSources([&](const Query& filter) { filter.validateLogical(*planningContext); });
    validateUnselectedQueryFacetQueries(ops, *planningContext);
    validateDomainQueries(parsedDomains, *planningContext);
    if (!parsedDomains.empty()) {
      domainVariants.begin(filters.size());
      addDomainVariants(ops, filters, parsedDomains, planningContext, domainVariants);
      routedFilters = !domainVariants.empty();
    }

    auto withoutSelections = stepSelections ? stepDomain(domainQuery, filters, domainVariants)
                                            : TopDocsReq::StepDomain{};
    if (withoutSelections.query && withoutSelections.query != query)
      withoutSelections.query->validateLogical(*planningContext);

    // Flags for this request's main query. Filters inherit these after
    // buildFilterWeights clears NEED_SCORES.
    //
    // NEED_SCORES is purely computational (fuzzy match semantics no longer
    // hang off it - the expansion cap is a property of the query).  A
    // count-/domain-only request (limit 0) reads no score, so
    // it skips norms/impacts/BM25 and lets boolean prep pick non-scoring
    // iterators. Ranked requests need scores only when their normalized sort
    // plan consumes score (default ranking, SCORE, or a score-dependent EXPR).
    int32_t requestFlags = 0;
    if (requirements.needRankedDocs && (placement != TopDocsPlacement::ROW_OP || topDocsReq.query || selectedRows)
        && (topDocsReq.get_scores.value_or(false) || parsedSorts.rankNeedsScores
            || (headSort && headSort->rankNeedsScores)
            || (pins && std::ranges::contains(topDocsReq.fields, std::string_view("_score_"))))) {
      requestFlags |= Query::NEED_SCORES;
    }
    // Document cardinality is not a distinct-group count; collapse totals
    // read every eligible key through the normal exhaustive driver.
    bool exactCountTopKShape = collapse == nullptr && diversify == nullptr
        && requirements.needRankedDocs
        && requirements.needsCount() && !requirements.needExactDomain
        && !parsedSorts.useFieldSort
        && parsedSorts.rankNeedsScores;
    // A bounded root list uses an exact count when the whole-membership plan
    // supplies it from metadata or a resident entry. Otherwise collection
    // holds the competitive threshold at lowest until countLimit hits.
    bool boundedCount = exactCountTopKShape
        && placement == TopDocsPlacement::ROOT_OP && requirements.isBounded();
    bool splitPositionalRanking = requirements.needRankedDocs
        && (requirements.countLimit < 0 || requirements.needExactDomain)
        && collapse == nullptr && diversify == nullptr && !parsedSorts.useFieldSort
        && !topDocsReq.min_score && !estimateCount && !routedFilters
        && !TypoQuery::exhaustiveProximityForTests
        && topCount < maxDoc && query->hasPositionalPrices();
    // Competitive-score pruning requires a score-ranked heap. Sub-ops permit
    // pruning because a separate exhaustive windowed pass produces their
    // complete match domain and exact count before the ranking pass. Match-all
    // reuses the incoming domain and its cardinality instead.
    bool allowPruning = requirements.needRankedDocs
        && !parsedSorts.useFieldSort
        && (!requirements.needsCount() || requirements.needExactDomain || boundedCount);
    if (allowPruning && !(diversify && requirements.needsCount())
        && !(collapse && !topDocsReq.collapse->sort.empty())) {
      requestFlags |= Query::ALLOW_PRUNING;
    }
    Query::ScoreProfile scoreProfile = luxir::scoreProfile(*query);
    bool pureCountShape = placement != TopDocsPlacement::ROW_OP
        && collapse == nullptr && diversify == nullptr
        && !QueryPrep::disableWholeMembershipPlanForTests
        && !requirements.needRankedDocs && requirements.needsCount()
        && !requirements.needExactDomain && !parsedSorts.useFieldSort
        && (foldFilters || filters.empty());
    const auto* executionProto = &topDocsReq;
    if (children && !children->menuName.empty()) {
      auto* visible = req.requestPool.make<api::TopDocs>(topDocsReq);
      visible->ops = ops;
      executionProto = visible;
    }
    auto* qr = luxir::arenaCreate<TopDocsReq>(
        req.arena, req, view(), name, *executionProto, *planningContext,
        query, resultQuery, filters, std::move(domainVariants), requirements,
        pageEnd, rowsToKeep, topCount, reportCount, list,
        std::move(parsedSorts), collapse, diversify, std::move(headSort),
        scoreProfile, (requestFlags & Query::NEED_SCORES) != 0,
        TopDocsReq::Preparation{
            .domainQuery = domainQuery,
            .withoutSelections = withoutSelections,
            .weightFlags = requestFlags & ~Query::NEED_SCORES,
            .placement = placement,
            .foldFilters = foldFilters,
            .routedFilters = routedFilters,
            .allowPruning = allowPruning,
            .exactCountTopKShape = exactCountTopKShape,
            .splitPositionalRanking = splitPositionalRanking,
            .boundedCount = boundedCount,
            .pureCountShape = pureCountShape,
            .estimateCount = estimateCount && !tryQuote,
            .quoteCountQuery = quoteCountQuery,
            .quoteLeads = quoteLeads,
        });
    qr->pins = pins;
    if (pending) pending->listPlanning = planningContext;
    matchKeys->plan(*planningContext);
    qr->matchKeys = matchKeys;
    if (tryQuote) {
      qr->openQuote = quote->analyzed;
      if (!list->record) list->record = &req.openRecord(name);
      qr->quoteRun = list->record->addQueryProfile(name);
    }
    req.addMaterializationStep(*qr);
    if (list && list->any()) {
      if (!tryQuote) qr->stepRun = list->record->addQueryProfile(name);
      if (ListStep::mayOpen(list->gates) && req.resolvedFields) {
        std::string when;
        for (const auto& gate : list->gates) {
          if (!gate.mayOpen()) continue;
          when += when.empty() ? " " : ", ";
          when += gate.below ? std::format("for fewer than {} {}", *gate.below, collapse ? "groups" : "documents") : "always";
          if (!gate.setting.empty()) when += std::format(" ({})", gate.setting);
        }
        req.resolvedFields->push_back(std::format("op {}: step {} of the query; the next one runs{}{}", name, list->step, when,
            withoutSelections ? " without selections, or none with them" : ""));
      }
    }
    if (placement != TopDocsPlacement::FUSION_SOURCE) {
      if (!topDocsReq.decorate.empty()) {
        DecoratorContext::QuerySource source{qr->resultQuery, qr->planning};
        DecoratorContext dc{req, parseContext, {&source, 1}};
        qr->decorators = HitDecoratorRegistry::global().make(topDocsReq.decorate, dc);
      }
      if (topDocsReq.matched_queries) {
        addNamedQueries(qr->decorators,
            matchedClauses(*topDocsReq.matched_queries, *names,
                [&](const api::TopDocs*) { return std::span<const ParsedFilter>(filters); }, {}),
            topDocsReq.matched_queries->scores.value_or(false));
      }
      if (topDocsReq.highlight) addHighlight(qr->decorators, *topDocsReq.highlight, qr->planning, name);
      if (!qr->decorators.empty()) req.addMaterializationStep<&TopDocsReq::bindDecorators>(*qr);
    } else if (!topDocsReq.decorate.empty()) {
      throw RequestError("fusion sources cannot decorate; put decorate on fusion");
    }
    if (req.checkingSettings && placement == TopDocsPlacement::FUSION_SOURCE) {
      resolveReturnFields(req, *view(), topDocsReq.fields, {}, false);
    }
    if (firstQuery == nullptr) {
      firstQuery = qr;
    }
    return qr;
  }

  static void refuseMatchKeys(std::span<const std::string_view> fields, std::string_view where) {
    for (auto field : fields) {
      if (matchKeyNamed(field)) {
        throw RequestError(std::format("fields '{}' is not available in {}. Use it in the sort or fields of a list.", field, where));
      }
    }
  }

  std::span<ParsedFilter> parseFilters(
      ProtobufQueryParser& parser,
      std::span<const luxir::api::Filter> filtersProto,
      const OpsMap* siblingOps, std::string_view pathPrefix) {
    std::span<ParsedFilter> out;
    if (!filtersProto.empty()) {
      out = req.requestPool.make_span<ParsedFilter>(filtersProto.size());
      for (size_t i = 0; i < filtersProto.size(); i++) {
        auto& f = filtersProto[i];
        std::string path = std::string(pathPrefix) + "[" + std::to_string(i) + "]";
        if (!f.query.has_value()
            || std::holds_alternative<std::monostate>(f.query->kind)) {
          throw std::runtime_error(path + ".query requires a query kind");
        }
        if (siblingOps == nullptr && !f.except_ops.empty()) {
          throw std::runtime_error(path
              + ".except_ops is not supported on Fusion filters");
        }
        for (size_t j = 0; j < f.except_ops.size(); j++) {
          std::string_view key = f.except_ops[j];
          if (key.find('/') != std::string_view::npos) {
            throw std::runtime_error(path + ".except_ops[" + std::to_string(j)
                + "] contains '/'; deeper paths are reserved");
          }
          if (!siblingOps->contains(key)) {
            throw std::runtime_error(path + ".except_ops contains unknown sibling op key '"
                + std::string(key) + "'");
          }
          auto prior = f.except_ops.first(j);
          if (std::ranges::find(prior, key) != prior.end()) {
            throw std::runtime_error(path + ".except_ops contains duplicate op key '"
                + std::string(key) + "'");
          }
        }
        out[i] = {.query = parser.parse(*f.query), .exceptOps = f.except_ops, .selection = f.selection};
      }
    }
    return out;
  }

  // The parser side of a plugin op: query parsing, a planning context of its
  // own, TopDocs sources and nested ops, all bound to this request.
  class PluginOpContextImpl final : public PluginOpContext {
    SearchParserImpl& parser;
    int depth;
    ParseContext context;
    Query::PlanningContext* planningContext = nullptr;

  public:
    PluginOpContextImpl(SearchParserImpl& parser, std::string_view name, const luxir::api::PluginOp& proto, int depth)
      : PluginOpContext(parser.req, parser.view(), name, proto,
                        ParamReader("op '" + std::string(name) + "': " + std::string(proto.name), proto.params)),
        parser(parser), depth(depth),
        context(parser.createParseContext(name)) {
    }

    ParseContext& parseContext() override { return context; }

    Query::PlanningContext& planning() override {
      if (planningContext == nullptr) {
        planningContext = parser.createPlanningContext(name);
      }
      return *planningContext;
    }

    Query* parseQuery(const luxir::api::Query& query) override {
      ProtobufQueryParser queryParser(context);
      Query* parsed = queryParser.parse(query);
      parsed->validateLogical(planning());
      return parsed;
    }

    Query* parseQuery(const luxir::api::Val& value) override {
      return parseQuery(*readMessage<luxir::api::Query>(value, "query"));
    }

    TopDocsReq* parseSource(std::string_view sourceName, const luxir::api::Val& topDocs) override {
      auto* proto = readMessage<luxir::api::TopDocs>(topDocs, "top_docs source");
      auto* oldCollapse = parser.enclosingCollapse;
      auto* oldMeasure = parser.inheritedFacetMeasure;
      auto restore = scope_guard([&]() noexcept {
        parser.enclosingCollapse = oldCollapse;
        parser.inheritedFacetMeasure = oldMeasure;
      });
      auto* source = parser.parseTopDocs(sourceName, *proto, TopDocsPlacement::FUSION_SOURCE);
      source->flags = parser.options.flags;
      return source;
    }

    void addSubs(SearchOp& op) override {
      parser.addSubs(op, proto.ops, depth, OpsPlacement::PLUGIN);
    }

  private:
    // A param value read as a request message: the same JSON the message's
    // own field accepts. The text and the views it yields live in the arena.
    template <typename M>
    M* readMessage(const luxir::api::Val& value, std::string_view what) {
      std::string json;
      if (!luxir::api::write_json(value, json)) {
        throw RequestError(params.owner + ": cannot serialize a " + std::string(what) + " param");
      }
      ArenaResource mr(&req.arena);
      std::string_view text = luxir::api::build::arenaStr(mr, json);
      auto* message = new (mr.allocate(sizeof(M), alignof(M))) M();
      std::string error;
      if (!luxir::api::read_json(*message, text, mr, &error)) {
        throw RequestError(params.owner + ": invalid " + std::string(what) + ": " + error);
      }
      return message;
    }
  };

  SearchOp* parsePluginOp(std::string_view name, const luxir::api::PluginOp& pluginOp, int depth) {
    const auto& maker = SearchOpRegistry::global().require(pluginOp.name);
    PluginOpContextImpl context(*this, name, pluginOp, depth);
    SearchOp* op;
    try {
      op = maker(context);
    } catch (const ParamError& e) {
      throw RequestError(e.what());
    }
    if (op == nullptr) throw std::logic_error("search op '" + std::string(pluginOp.name) + "' made no operation");
    return op;
  }

  SearchOp* parseFusion(std::string_view name, const luxir::api::Fusion& fusionProto, int depth) {
    int64_t countLimit = fusionProto.count_limit.value_or(0);
    if (countLimit < -2) {
      throw std::runtime_error(fusionPrefix(name) + "count_limit must be >= -2");
    }
    // Fusion cannot estimate, so a request for one counts exactly.
    if (!fusionProto.count_limit.has_value()
        && (options.flags & RequestFlags::ESTIMATE_COUNT) != 0) {
      countLimit = -1;
    }
    auto* oldCollapse = enclosingCollapse;
    auto* oldMeasure = inheritedFacetMeasure;
    auto restore = scope_guard([&]() noexcept {
      enclosingCollapse = oldCollapse;
      inheritedFacetMeasure = oldMeasure;
    });
    CollapsePlan* collapse = nullptr;
    if (fusionProto.collapse) {
      if (!fusionProto.collapse->sort.empty()) {
        throw RequestError("fusion.collapse.sort is not supported");
      }
      collapse = resolveCollapse(*fusionProto.collapse, countLimit != 0);
      enclosingCollapse = collapse;
      inheritedFacetMeasure = collapse;
    }
    int64_t offset = fusionProto.offset.value_or(0);
    if (offset < 0) {
      throw std::runtime_error(fusionPrefix(name) + "offset must be >= 0");
    }
    refuseMatchKeys(fusionProto.fields, "a fusion");
    if (fusionProto.sources.empty()) {
      throw std::runtime_error(fusionPrefix(name) + "requires at least one source");
    }
    FusionOp::Method method = FusionOp::Method::RRF;
    int32_t rrfK = 60;
    if (const auto* rrf = std::get_if<luxir::api::RrfFusion>(&fusionProto.method)) {
      if (rrf->k.has_value() && *rrf->k < 0) {
        throw std::runtime_error(fusionPrefix(name) + "RrfFusion.k must be >= 0");
      }
      rrfK = rrf->k.value_or(60);
    } else if (std::holds_alternative<luxir::api::LinearFusion>(fusionProto.method)) {
      method = FusionOp::Method::LINEAR;
    } else {
      throw std::runtime_error(fusionPrefix(name)
          + "requires a fusion method (rrf or linear)");
    }

    auto sourceEntries = lastWins(fusionProto.sources);  // dedup duplicate source names, last-wins
    std::vector<std::string_view> sourceNames;
    sourceNames.reserve(sourceEntries.size());
    for (const auto& entry : sourceEntries) sourceNames.push_back(entry.first);
    auto weights = resolveSourceWeights(name, fusionProto.weights, sourceNames);
    std::vector<FusionOp::Normalizer> normalizers;
    LinearCombination combination;
    if (const auto* linear = std::get_if<luxir::api::LinearFusion>(&fusionProto.method)) {
      normalizers = resolveSourceNormalizers(name, *linear, sourceNames);
      combination = resolveCombination(name, *linear);
    }
    if (fusionProto.explain_sources.value_or(false) && fusionProto.row_ops.contains(FusionOp::SOURCES_COLUMN)) {
      throw std::runtime_error(fusionPrefix(name) + "row_ops '"
          + std::string(FusionOp::SOURCES_COLUMN) + "' conflicts with explain_sources");
    }

    // Build each source as a full TopDocsReq, wired to deliver its merged
    // collector back to the FusionOp::Calc instead of self-emitting.  The
    // sink closure captures nothing at parse time; it resolves the parent
    // FusionOp::Calc at runtime via the source Calc's parent pointer.
    // Fusion.sources is a map whose values are TopDocs directly (not
    // indirect), so srcProto is the message itself.  A zero-weight source is
    // disabled: it is neither parsed nor executed, so its documents never
    // reach the fused list, found, or the ops domain.
    // The sources and the fusion filters share one name scope.
    auto* outerNames = names;
    auto restoreNames = scope_guard([&]() noexcept { names = outerNames; });
    auto& fusionNames = openNames(&fusionProto);
    std::vector<TopDocsReq*> sources;
    std::vector<double> sourceWeights;
    std::vector<FusionOp::Normalizer> sourceNormalizers;
    sources.reserve(sourceEntries.size());
    sourceWeights.reserve(sourceEntries.size());
    for (size_t i = 0; i < sourceEntries.size(); i++) {
      if (weights[i] == 0) continue;
      auto& [srcName, srcProto] = sourceEntries[i];
      size_t idx = sources.size();
      auto* sourceCollapse = enclosingCollapse;
      auto* sourceMeasure = inheritedFacetMeasure;
      auto restoreSource = scope_guard([&]() noexcept {
        enclosingCollapse = sourceCollapse;
        inheritedFacetMeasure = sourceMeasure;
      });
      auto* src = parseTopDocs(
          srcName, *srcProto, TopDocsPlacement::FUSION_SOURCE);
      src->flags = options.flags;
      // Linear fusion normalizes relevance scores; a field-sorted source
      // ranks by something else and carries no score to normalize.
      if (method != FusionOp::Method::RRF && src->sortPlan.useFieldSort) {
        throw std::runtime_error(fusionPrefix(name) + "linear fusion source '"
            + std::string(srcName) + "' must rank by score; use rrf for sorted sources");
      }
      src->rankingSink = [idx](TopDocsReq::CalcBase& calc, MergeableCollector* mc) {
        static_cast<FusionOp::Calc*>(calc.getParent())->acceptSourceRanking(idx, mc);
      };
      sources.push_back(src);
      sourceWeights.push_back(weights[i]);
      if (!normalizers.empty()) sourceNormalizers.push_back(normalizers[i]);
    }

    auto parseContext = createParseContext(name);
    ProtobufQueryParser parser(parseContext);
    parseContext.fusionFilter = parseContext.inFilter = true;
    auto sharedFilters = parseFilters(
        parser, fusionProto.filter, nullptr, "fusion.filter");
    parseContext.fusionFilter = parseContext.inFilter = false;
    names = outerNames;
    for (const auto& filter : sharedFilters) {
      filter.query->validateLogical(sources.front()->planning);
    }

    int64_t specifiedLimit = fusionProto.limit.has_value() ? *fusionProto.limit : 10;
    int64_t maxDoc = view()->maxDoc();
    int64_t limit = specifiedLimit < 0 ? maxDoc : std::min(specifiedLimit, maxDoc);
    int64_t topCount = limit == 0 ? 0
        : offset >= maxDoc ? maxDoc : offset + std::min(limit, maxDoc - offset);

    auto* fusion = luxir::arenaCreate<FusionOp>(
      req.arena, req, view(), name, fusionProto, std::move(sources),
      std::move(sourceWeights), topCount, sharedFilters,
      method, rrfK);
    req.addMaterializationStep(*fusion);
    fusion->sourceNormalizers = std::move(sourceNormalizers);
    fusion->combination = combination.combination;
    fusion->missing = combination.missing;
    fusion->missingValue = combination.missingValue;

    fusion->collapse = collapse;
    if (collapse && !fusionProto.collapse->head_sort.empty()) {
      fusion->headSort = parseSorts(fusionProto.collapse->head_sort);
    }
    if (!fusionProto.decorate.empty()) {
      std::vector<DecoratorContext::QuerySource> resultQueries;
      for (auto* source : fusion->sources) {
        resultQueries.push_back({source->resultQuery, source->planning});
      }
      DecoratorContext dc{req, parseContext, resultQueries};
      fusion->decorators = HitDecoratorRegistry::global().make(fusionProto.decorate, dc);
    }
    if (fusionProto.matched_queries) {
      auto filtersOf = [&](const api::TopDocs* list) {
        auto source = std::ranges::find(fusion->sources, list, [](const TopDocsReq* source) {
          return &source->topDocsProto;
        });
        assert(source != fusion->sources.end());
        return std::span<const ParsedFilter>((*source)->filters);
      };
      addNamedQueries(fusion->decorators,
          matchedClauses(*fusionProto.matched_queries, fusionNames, filtersOf, sharedFilters),
          fusionProto.matched_queries->scores.value_or(false));
    }
    if (fusionProto.highlight) {
      addHighlight(fusion->decorators, *fusionProto.highlight, fusion->sources.front()->planning, name);
    }
    if (!fusion->decorators.empty()) req.addMaterializationStep<&FusionOp::bindDecorators>(*fusion);
    fusion->diverseSources = std::ranges::any_of(fusion->sources,
        [](const TopDocsReq* source) { return source->collapse != nullptr || source->diversify != nullptr; });

    // Sources are children of this FusionOp in the SearchOp tree but not
    // in `subOps` (different lifecycle - they deliver via rankingSink
    // rather than emit).  Set parent so any downstream code that walks up
    // the tree finds the right ancestor.
    for (auto* src : fusion->sources) {
      src->parent = fusion;
    }

    ExtraColumn sourcesColumn{.name = FusionOp::SOURCES_COLUMN, .value = {}};
    std::span<const ExtraColumn> extras;
    if (req.checkingSettings && fusionProto.explain_sources.value_or(false)) {
      extras = std::span(&sourcesColumn, 1);
    }
    parseRowOps(*fusion, fusionProto.row_ops, fusionProto.fields, fusionNames, depth, extras);
    addSubs(*fusion, fusionProto.ops, depth, OpsPlacement::FUSION);
    if (collapse) {
      inheritedFacetMeasure = nullptr;
      addSubs(*fusion, fusionProto.collapse->ops, depth, OpsPlacement::GROUP_BUCKET,
              &fusion->groupOps, &fusion->filters);
    }
    return fusion;
  }

};

} // anonymous

ProtobufSearchParser::ProtobufSearchParser(SearchRequest& req) : req(req) {
}

RootOp* ProtobufSearchParser::parse() {
  auto& round = req.round;
  assert(round.stage == SearchRequest::Stage::INACTIVE);
  round.stage = SearchRequest::Stage::LOGICAL;
  round.logicalRoot = SearchParserImpl(req, round.lists).parse();
  return round.logicalRoot;
}

} // luxir
