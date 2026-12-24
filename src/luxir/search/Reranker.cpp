// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/Reranker.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <set>

#include "luxir/api/build.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/search/EmitDocs.h"
#include "luxir/search/SearchRequest.h"

namespace luxir {

namespace {

// Kinds and options of RerankStage, which a plugin's name must not hide.
constexpr std::string_view RESERVED[] = {"vector", "query", "phrase", "expr", "plugin", "window",
                                         "combine", "vars", "on_error", "score_column"};
constexpr size_t MAX_STAGES = 16;
constexpr size_t MAX_SIGNALS = 16;

// A stage whose score is one signal.
class SignalReranker final : public Reranker {
  std::shared_ptr<CandidateSignal> signal;

public:
  explicit SignalReranker(std::shared_ptr<CandidateSignal> signal) : signal(std::move(signal)) {}
  void rerank(const RerankWindow& window, RerankOutput& out) const override { signal->eval(window, out.scores); }
};

class ExprReranker final : public Reranker {
  std::vector<std::shared_ptr<CandidateSignal>> signals;
  std::shared_ptr<const WindowProgram> program;

public:
  ExprReranker(const api::ExprRerank& spec, WindowProgram::Vars vars, RerankContext& context) {
    if (spec.signals.size() > MAX_SIGNALS) throw RequestError("rerank expr supports at most 16 signals");
    std::vector<std::string> names;
    for (const auto& [name, signal] : spec.signals) {
      if (const auto* vector = std::get_if<api::VectorRerank>(&signal->kind)) signals.push_back(vectorSignal(*vector, context));
      else if (const auto* query = std::get_if<api::Query>(&signal->kind)) signals.push_back(context.querySignal(*query));
      else if (const auto* phrase = std::get_if<api::PhraseRerank>(&signal->kind)) signals.push_back(context.phraseSignal(*phrase));
      else throw RequestError("rerank signal '" + std::string(name) + "' needs one of vector, query, phrase");
      names.emplace_back(name);
    }
    program = context.program(spec.expr, vars, names);
  }

  static std::shared_ptr<CandidateSignal> vectorSignal(const api::VectorRerank& spec, RerankContext& context) {
    bool set = spec.query && spec.query->f32;
    return context.vectorSignal(spec.field, set ? std::span<const float>(spec.query->f32->v) : std::span<const float>());
  }

  void rerank(const RerankWindow& window, RerankOutput& out) const override {
    RequestMemResource resource(window.memory, "rerank signals", "rerank");
    size_t n = window.hits.size();
    std::pmr::vector<float> values(n * signals.size(), &resource);
    std::vector<std::span<const float>> columns;
    for (size_t s = 0; s < signals.size(); s++) {
      auto column = std::span<float>(values).subspan(s * n, n);
      signals[s]->eval(window, column);
      columns.push_back(column);
    }
    program->eval(window, columns, out.scores);
  }
};

} // namespace

RerankerRegistry& RerankerRegistry::global() {
  static RerankerRegistry registry;
  return registry;
}

void RerankerRegistry::add(std::string name, Maker maker) {
  if (frozen) throw std::logic_error("reranker registry is frozen");
  if (name.empty() || name.find_first_not_of("abcdefghijklmnopqrstuvwxyz0123456789_") != std::string::npos
      || std::ranges::find(RESERVED, name) != std::end(RESERVED)) {
    throw std::invalid_argument("invalid reranker name: " + name);
  }
  if (!maker || !makers.emplace(name, std::move(maker)).second) {
    throw std::invalid_argument("invalid or duplicate reranker: " + name);
  }
}

const RerankerRegistry::Maker* RerankerRegistry::find(std::string_view name) const {
  auto found = makers.find(name);
  return found == makers.end() ? nullptr : &found->second;
}

RerankPlan RerankPlan::parse(std::span<const api::RerankStage> specs, RerankContext& context) {
  if (specs.size() > MAX_STAGES) throw RequestError("rerank supports at most 16 stages");
  RerankPlan plan;
  bool listwise = false;
  auto claimColumn = [&](std::string_view name) {
    if (name.empty() || name == "_score_" || name == "_version_" || plan.hasColumn(name)) {
      throw RequestError("invalid or duplicate rerank column '" + std::string(name) + "'");
    }
  };
  for (const auto& spec : specs) {
    Stage stage;
    context.signals.clear();
    bool needsCombine = false;
    if (const auto* vector = std::get_if<api::VectorRerank>(&spec.kind)) {
      stage.name = "vector";
      stage.reranker = std::make_shared<SignalReranker>(ExprReranker::vectorSignal(*vector, context));
    } else if (const auto* query = std::get_if<api::Query>(&spec.kind)) {
      stage.name = "query";
      needsCombine = true;
      stage.reranker = std::make_shared<SignalReranker>(context.querySignal(*query));
    } else if (const auto* phrase = std::get_if<api::PhraseRerank>(&spec.kind)) {
      stage.name = "phrase";
      needsCombine = true;
      stage.reranker = std::make_shared<SignalReranker>(context.phraseSignal(*phrase));
    } else if (const auto* expr = std::get_if<api::ExprRerank>(&spec.kind)) {
      stage.name = "expr";
      if (!spec.combine.empty()) throw RequestError("rerank expr takes no 'combine': its expression is the new score");
      stage.reranker = std::make_shared<ExprReranker>(*expr, spec.vars, context);
    } else if (const auto* plugin = std::get_if<api::PluginRerank>(&spec.kind)) {
      stage.name = plugin->name;
      const auto* maker = RerankerRegistry::global().find(plugin->name);
      if (maker == nullptr) throw RequestError("unknown reranker '" + stage.name + "'");
      ParamReader params("rerank " + stage.name, plugin->params);
      stage.reranker = (*maker)(context, params);
      params.rejectUnknown();
      if (!stage.reranker) throw std::logic_error("reranker '" + stage.name + "' made no stage");
    } else {
      throw RequestError("a rerank stage needs one of vector, query, phrase, expr or a registered reranker");
    }
    stage.signals = std::move(context.signals);

    stage.window = spec.window.value_or(std::min({100, stage.reranker->maxWindow(), plan.empty() ? 100 : plan.stages.back().window}));
    if (stage.window < 1 || stage.window > stage.reranker->maxWindow()) {
      throw RequestError(fmt::format("rerank {}: window must be in 1..{}", stage.name, stage.reranker->maxWindow()));
    }
    if (!plan.empty() && stage.window > plan.stages.back().window) {
      throw RequestError("rerank " + stage.name + ": window must not be larger than the previous stage's");
    }
    if (!spec.on_error.empty() && spec.on_error != "fail" && spec.on_error != "skip") {
      throw RequestError("rerank on_error must be fail or skip");
    }
    stage.skip = spec.on_error == "skip";
    if (stage.reranker->listwise()) {
      if (!spec.combine.empty()) throw RequestError("rerank " + stage.name + " returns an order and takes no 'combine'");
      listwise = true;
    } else if (listwise) {
      throw RequestError("rerank " + stage.name + " sorts by score and would undo the order of the stage before it");
    }
    if (!spec.combine.empty()) {
      std::string own[] = {"_rerank"};
      stage.combine = context.program(spec.combine, spec.vars, own);
    } else if (needsCombine) {
      throw RequestError("rerank " + stage.name
          + " requires 'combine', for example \"score + def(_rerank, 0)\" to add to the score or \"_rerank\" to replace it");
    } else if (!spec.vars.empty() && !std::holds_alternative<api::ExprRerank>(spec.kind)) {
      throw RequestError("rerank 'vars' are for 'combine' or 'expr'");
    }
    std::set<std::string_view> own;
    for (std::string_view name : stage.reranker->columnNames()) {
      claimColumn(name);
      if (!own.insert(name).second) throw RequestError("duplicate rerank column '" + std::string(name) + "'");
    }
    if (!spec.score_column.empty()) {
      claimColumn(spec.score_column);
      if (spec.score_column.front() == '_' || own.contains(spec.score_column)) {
        throw RequestError("invalid rerank score_column '" + std::string(spec.score_column) + "'");
      }
      stage.scoreColumn = spec.score_column;
    }
    plan.stages.push_back(std::move(stage));
  }
  return plan;
}

bool RerankPlan::hasColumn(std::string_view name) const {
  return std::ranges::any_of(stages, [&](const Stage& stage) {
    return stage.scoreColumn == name || std::ranges::find(stage.reranker->columnNames(), name) != stage.reranker->columnNames().end();
  });
}

void RerankPlan::declareReads(ReadDeclarer& reads) const {
  for (const auto& stage : stages) {
    for (const auto& signal : stage.signals) signal->declareReads(reads);
  }
}

size_t RerankPlan::residentBytes(int64_t depth, size_t sources) const {
  if (stages.empty()) return 0;
  // Per hit: its entry, its sources' numbers, and each stage's score and index.
  return sizeof(RerankedList)
      + (size_t)depth * (sizeof(RerankHit) + (sources * 3 + stages.size() * 2) * sizeof(float));
}

void RerankPlan::bind(std::span<const HitDecorator::QuerySource> sources, Query::PlanningContext& planning) const {
  // Their own context: they share no execution state with the list's weights.
  Query::Context* context = nullptr;
  for (const auto& stage : stages) {
    for (const auto& signal : stage.signals) {
      if (!context) context = Query::Context::create(&sources.front().context.arena(), planning);
      signal->bind(*context);
    }
    stage.reranker->bind(sources);
  }
}

RerankedList::RerankedList(SearchRequest& req)
    : resource(req.memoryTracker, "ranked list", "rerank"), hits(&resource) {}

RerankedList::~RerankedList() = default;

RerankSource& RerankedList::addSource(std::string_view name, size_t depth) {
  sources.push_back({name, std::pmr::vector<float>(depth, &resource), std::pmr::vector<float>(depth, &resource),
                     std::pmr::vector<float>(depth, &resource)});
  return sources.back();
}

void RerankedList::addColumn(std::string_view name,
                             std::function<void(size_t, api::Val&, std::pmr::memory_resource&)> value,
                             std::shared_ptr<const std::pmr::vector<uint32_t>> inputs) {
  columns.push_back({name, [this, value = std::move(value), inputs = std::move(inputs)](
      int64_t i, api::Val& out, std::pmr::memory_resource& mr) {
    uint32_t input = inputs ? (*inputs)[hits[(size_t)i].firstRank] : UINT32_MAX;
    if (input != UINT32_MAX) value(input, out, mr);
  }});
}

void RerankedList::run(SearchRequest& req, IndexReader& view, const RerankPlan& plan, int64_t offset) {
  for (const auto& stage : plan.stages) {
    size_t n = std::min(hits.size(), (size_t)stage.window);
    size_t before = columns.size();
    // A stage only reorders its window, so it cannot change a page below it.
    if (n > 0 && offset < (int64_t)stage.window) {
      try {
        runStage(req, view, stage, n);
        continue;
      } catch (const RequestInterrupted&) {
        throw;
      } catch (const std::exception& e) {
        if (!stage.skip) throw;
        columns.erase(columns.begin() + (ptrdiff_t)before, columns.end());
        req.warnOnce("rerank_skipped", "rerank " + stage.name + ": " + e.what());
      }
    }
    // The columns stay selectable, without values.
    for (std::string_view name : stage.reranker->columnNames()) addColumn(name, {}, {});
    if (!stage.scoreColumn.empty()) addColumn(stage.scoreColumn, {}, {});
  }
}

// Changes `hits` last, with operations that cannot throw.
void RerankedList::runStage(SearchRequest& req, IndexReader& view, const RerankPlan::Stage& stage, size_t n) {
  std::pmr::vector<uint32_t> byDoc(n, &resource);
  std::iota(byDoc.begin(), byDoc.end(), 0);
  std::ranges::sort(byDoc, {}, [&](uint32_t i) { return hits[i].doc; });
  std::pmr::vector<int32_t> docs(&resource);
  docs.reserve(n);
  for (uint32_t i : byDoc) docs.push_back(hits[i].doc.docId());
  std::pmr::vector<CandidateRun> runs(&resource);
  for (size_t begin = 0, end; begin < n; begin = end) {
    int32_t segment = hits[byDoc[begin]].doc.segment();
    for (end = begin + 1; end < n && hits[byDoc[end]].doc.segment() == segment;) end++;
    runs.push_back({segment, std::span(docs).subspan(begin, end - begin), std::span(byDoc).subspan(begin, end - begin)});
  }
  RerankWindow window{view, std::span<const RerankHit>(hits).first(n), runs, sources, req.control, req.memoryTracker};
  window.check();

  auto scores = std::make_shared<std::pmr::vector<float>>(n, std::numeric_limits<float>::quiet_NaN(), &resource);
  RerankOutput out{*scores, {}, {}};
  stage.reranker->rerank(window, out);
  window.check();
  if (std::ranges::any_of(*scores, [](float score) { return std::isinf(score); })) {
    throw RequestError("a score is infinite");
  }

  std::pmr::vector<RerankHit> head(&resource);
  head.reserve(n);
  if (stage.reranker->listwise()) {
    std::pmr::vector<uint8_t> seen(n, 0, &resource);
    if (out.order.size() != n || std::ranges::any_of(out.order, [&](uint32_t i) { return i >= n || seen[i]++; })) {
      throw RequestError("the order is not a permutation of the window");
    }
    for (uint32_t i : out.order) head.push_back(hits[i]);
  } else {
    std::pmr::vector<float> combined(&resource);
    std::span<const float> final = *scores;
    if (stage.combine) {
      combined.resize(n);
      std::span<const float> own[] = {*scores};
      stage.combine->eval(window, own, combined);
      final = combined;
    }
    for (size_t i = 0; i < n; i++) {
      head.push_back(hits[i]);
      head.back().scored = !std::isnan(final[i]);
      if (head.back().scored) head.back().score = final[i];
    }
    // Hits without a score follow the others, in their input order.
    std::ranges::stable_sort(head, [](const RerankHit& a, const RerankHit& b) {
      return a.scored != b.scored ? a.scored : a.scored && a.score > b.score;
    });
  }

  auto declared = stage.reranker->columnNames();
  for (const auto& column : out.columns) {
    if (!column.value || std::ranges::find(declared, column.name) == declared.end()
        || std::ranges::count(out.columns, column.name, &RerankOutput::Column::name) != 1) {
      throw RequestError("undeclared, duplicate or empty column '" + std::string(column.name) + "'");
    }
  }
  if (!declared.empty() || !stage.scoreColumn.empty()) {
    // The window position of each hit, by the rank that stays with it.
    auto inputs = std::make_shared<std::pmr::vector<uint32_t>>(hits.size(), UINT32_MAX, &resource);
    for (uint32_t i = 0; i < n; i++) (*inputs)[hits[i].firstRank] = i;
    for (std::string_view name : declared) {
      auto found = std::ranges::find(out.columns, name, &RerankOutput::Column::name);
      if (found == out.columns.end()) addColumn(name, {}, {});
      else addColumn(name, std::move(found->value), inputs);
    }
    if (!stage.scoreColumn.empty()) {
      addColumn(stage.scoreColumn, [scores](size_t i, api::Val& value, std::pmr::memory_resource&) {
        if (!std::isnan((*scores)[i])) value.kind = (*scores)[i];
      }, inputs);
    }
  }
  std::ranges::copy(head, hits.begin());
}

} // namespace luxir
