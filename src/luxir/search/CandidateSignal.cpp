// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/search/CandidateSignal.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <optional>

#include <faiss/utils/distances.h>
#include <oneapi/tbb/task_group.h>

#include "luxir/query/FieldResolver.h"
#include "luxir/query/KnnQuery.h"
#include "luxir/query/ParseContext.h"
#include "luxir/query/ProtobufQueryParser.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/VectorScorer.h"
#include "luxir/search/IndexReader.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/store/ShortReadScope.h"

namespace luxir {

namespace {

constexpr float MISSING = std::numeric_limits<float>::quiet_NaN();
constexpr size_t CHECK_INTERVAL = 256;

class QuerySignal final : public CandidateSignal {
  Query& query;
  Query::PlanningContext& planning;
  Query::Weight* weight = nullptr;

public:
  QuerySignal(Query& query, Query::PlanningContext& planning) : query(query), planning(planning) {}

  void declareReads(ReadDeclarer& reads) const override {
    reads.independentRoot(query, planning, Query::NEED_SCORES);
  }

  void bind(Query::Context& context) override {
    weight = context.createRootWeight(query, Query::NEED_SCORES, Query::ReadEdge());
    if (weight->needsPrepare()) {
      throw RequestError("rerank: a query that needs a pass over the whole index cannot score a window");
    }
  }

  void eval(const RerankWindow& window, std::span<float> out) const override {
    std::ranges::fill(out, MISSING);
    for (const auto& run : window.runs) {
      window.check();
      MemPool pool;
      auto* supplier = weight->scorerSupplier(pool, window.view.segments()[(size_t)run.segment]);
      if (supplier == nullptr) continue;
      auto demand = Query::Demand::fromLeadCost((int64_t)run.docs.size());
      auto* scorer = supplier->resolve(pool, supplier->makePlanContext(demand))->build(pool);
      if (scorer == nullptr) continue;
      for (size_t i = 0; i < run.docs.size(); i++) {
        if (i % CHECK_INTERVAL == CHECK_INTERVAL - 1) window.check();
        int32_t doc = run.docs[i];
        if (scorer->docId() < doc) scorer->advance(doc);
        if (scorer->docId() == doc) out[run.hits[i]] = scorer->score();
      }
    }
  }
};

class VectorSignal final : public CandidateSignal {
  std::string field;
  int32_t metric;
  std::vector<float> query;

public:
  VectorSignal(std::string field, int32_t metric, std::vector<float> query)
      : field(std::move(field)), metric(metric), query(std::move(query)) {}

  void eval(const RerankWindow& window, std::span<float> out) const override {
    std::ranges::fill(out, MISSING);
    std::optional<VectorScorer> scorer;
    readCandidateVectors(window, field,
        [&](const VectorReader& column) {
          if ((size_t)column.dims() != query.size()) {
            throw RequestError(fmt::format("rerank vector: query has {} dims and field '{}' has {}",
                                           query.size(), field, column.dims()));
          }
          VectorScorer::checkScorable(column.encoding(), metric, field);
          scorer.emplace(query.data(), column.dims(), metric, column.encoding(), column.unitLength());
        },
        [&](const VectorReader& column, uint32_t hit, int64_t first, int64_t last) {
          float best = scorer->score(column.rowAtRank(first), 0.0f);
          for (int64_t rank = first + 1; rank < last; rank++) {
            best = std::max(best, scorer->score(column.rowAtRank(rank), 0.0f));
          }
          out[hit] = best;
        });
  }
};

} // namespace

void RerankWindow::check() const {
  control.check();
  if (oneapi::tbb::is_current_task_group_canceling()) control.taskCancelled();
}

void readCandidateVectors(
    const RerankWindow& window, std::string_view field,
    const std::function<void(const VectorReader&)>& segment,
    const std::function<void(const VectorReader&, uint32_t hit, int64_t first, int64_t last)>& vectors) {
  constexpr size_t PREFETCH_DISTANCE = 8;
  constexpr int32_t PREFETCH_BYTES = 1024;
  struct Rows { uint32_t hit; int64_t first, last; };
  auto infos = window.view.field(field);
  for (const auto& run : window.runs) {
    window.check();
    const auto* info = infos.at((size_t)run.segment);
    if (info == nullptr || info->docsWithField == 0) continue;
    VectorReader column(window.view.segments()[(size_t)run.segment].postingsReader(), *info,
                        VectorReader::Values::DEFERRED);
    segment(column);
    std::vector<Rows> rows;
    VectorReader::Iterator docs(column.strColReader());
    for (size_t i = 0; i < run.docs.size(); i++) {
      if (docs.docId() < run.docs[i]) docs.advance(run.docs[i]);
      if (docs.docId() != run.docs[i]) continue;
      auto [first, last] = column.multiValued() ? docs.valueRange()
          : std::pair<int64_t, int64_t>(docs.rank(), docs.rank() + 1);
      if (first < last) rows.push_back({run.hits[i], first, last});
    }
    auto visit = [&](size_t begin, size_t end) {
      for (size_t i = begin; i < end; i++) {
        if (i % CHECK_INTERVAL == CHECK_INTERVAL - 1) window.check();
        if (i + PREFETCH_DISTANCE < end) column.prefetchRow(rows[i + PREFETCH_DISTANCE].first, PREFETCH_BYTES);
        vectors(column, rows[i].hit, rows[i].first, rows[i].last);
      }
    };
    if (!column.deferred()) {
      visit(0, rows.size());
      continue;
    }
    uint64_t cap = (uint64_t)std::max<int64_t>(KnnQuery::tuning.rescoreRoundBytes, 0);
    if (auto* request = currentReadScope()) cap = std::min(cap, ReadScopeAccess(*request).pinCeiling());
    for (size_t begin = 0, end; begin < rows.size(); begin = end) {
      window.check();
      ReadScopeAccess::PinAdmission admission(cap, std::pmr::get_default_resource());
      for (end = begin; end < rows.size(); end++) {
        if (!admission.add(column.rowRange(rows[end].first, rows[end].last)) && end > begin) break;
      }
      ShortReadScope pins;
      std::vector<std::pair<uint64_t, ReadView>> views;
      ReadRound round(pins.scope());
      std::vector<size_t> slots;
      for (size_t i = begin; i < end; i++) slots.push_back(round.require(column.rowRange(rows[i].first, rows[i].last)));
      round.submit();
      round.wait();
      for (size_t i = 0; i < slots.size(); i++) {
        if (round.ok(slots[i])) {
          const auto& row = rows[begin + i];
          views.emplace_back(column.rowRange(row.first, row.last).extent().offset(), round.view(slots[i]));
          continue;
        }
        // At the request's pin limit the reader pins the remaining rows one at
        // a time.
        try { std::rethrow_exception(round.error(slots[i])); }
        catch (const ResourceExhaustedError& e) { if (e.code != "request_pin_limit_exceeded") throw; }
      }
      round.adopt();
      column.bind(std::move(views));
      auto unbind = scope_guard([&]() noexcept { column.bind({}); });
      visit(begin, end);
    }
  }
}

WindowProgram::WindowProgram(std::string_view expression, Vars vars, std::span<const std::string> names,
                             std::span<const std::string_view> sources, ParseContext& parse) {
  if (expression.empty()) throw RequestError("rerank: an expression must not be empty");
  inputs.names = {"score", "_score", "_first", "_rank"};
  for (std::string_view source : sources) {
    inputs.names.push_back(std::string(source));
    inputs.names.push_back(fmt::format("raw({})", source));
    inputs.names.push_back(fmt::format("rank({})", source));
  }
  standard = inputs.names.size();
  for (const auto& name : names) {
    if (inputs.find(name)) throw RequestError("rerank: the name '" + name + "' is already used in expressions");
    inputs.names.push_back(name);
  }
  ValueExprOptions options;
  options.schema = &parse.schema;
  options.vars = vars;
  options.nestingBudget = &parse.nestingBudget;
  options.sortIntrinsics = false;
  options.fieldResolver = &parse.fields;
  options.opName = parse.opName;
  options.view = &parse.view;
  options.inputs = &inputs;
  program = ValueExprParser(options, parse.arena).parse(expression, NaturePolicy::NUMBER);
  if (valueArray(program->root().type) || program->root().type == ValueType::COLUMN_ONLY) {
    throw RequestError("rerank: an expression must produce a scalar number");
  }
}

void WindowProgram::evalOne(const ValueProgram& program, const RerankWindow& window,
                            std::span<const float> table, std::span<float> out) const {
  size_t slots = inputs.slots();
  for (const auto& run : window.runs) {
    window.check();
    MemPool pool;
    auto* bound = program.bind(pool, window.view.segments()[(size_t)run.segment],
                               program.resolveFields(pool, window.view));
    for (size_t i = 0; i < run.docs.size(); i++) {
      if (i % CHECK_INTERVAL == CHECK_INTERVAL - 1) window.check();
      uint32_t hit = run.hits[i];
      bound->inputs = table.subspan(hit * slots, slots);
      auto result = bound->evalPoint(run.docs[i], 0.0f);
      if (!result.valid) {
        out[hit] = MISSING;
        continue;
      }
      double value = result.type == ValueType::DOUBLE ? result.doubleValue : (double)result.intValue;
      if (std::abs(value) > (double)std::numeric_limits<float>::max()) {
        throw RequestError("rerank: an expression result is outside the float range");
      }
      out[hit] = (float)value;  // NaN is missing
    }
  }
}

void WindowProgram::eval(const RerankWindow& window, std::span<const std::span<const float>> columns,
                         std::span<float> out) const {
  assert(standard + columns.size() == inputs.names.size());
  size_t n = window.hits.size(), slots = inputs.slots();
  RequestMemResource resource(window.memory, "rerank expression", "rerank");
  std::pmr::vector<float> table(n * slots, MISSING, &resource);  // a row per hit
  for (size_t i = 0; i < n; i++) {
    const auto& hit = window.hits[i];
    float* row = &table[i * slots];
    if (hit.scored) row[0] = row[1] = hit.score;
    row[2] = hit.firstScore;
    row[3] = (float)(i + 1);
    size_t slot = 4;
    for (const auto& source : window.sources) {
      row[slot++] = source.normalized[hit.firstRank];
      row[slot++] = source.raw[hit.firstRank];
      row[slot++] = source.rank[hit.firstRank];
    }
    for (const auto& column : columns) row[slot++] = column[i];
  }
  // A window function can read only those before it.
  for (size_t w = 0; w < inputs.windows.size(); w++) {
    evalOne(*inputs.windows[w].argument, window, table, out);
    std::pmr::vector<uint32_t> order(&resource);
    for (uint32_t i = 0; i < n; i++) if (!std::isnan(out[i])) order.push_back(i);
    if (order.empty()) continue;
    std::ranges::stable_sort(order, std::greater<>(), [&](uint32_t i) { return out[i]; });
    double high = out[order.front()], low = out[order.back()];
    float rank = 1;
    for (size_t i = 0; i < order.size(); i++) {
      float value = out[order[i]];
      if (i > 0 && value != out[order[i - 1]]) rank = (float)(i + 1);
      table[order[i] * slots + inputs.names.size() + w] =
          inputs.windows[w].function == ValueInputs::WindowFunction::RANK ? rank
          : high > low ? (float)(((double)value - low) / (high - low)) : 1.0f;
    }
  }
  evalOne(*program, window, table, out);
}

std::shared_ptr<CandidateSignal> RerankContext::add(std::shared_ptr<CandidateSignal> signal) {
  signals.push_back(signal);
  return signal;
}

std::shared_ptr<CandidateSignal> RerankContext::querySignal(Query& query) {
  if (logicalConsumesDomain(query)) {
    throw RequestError("rerank: a kNN query selects its own hits and cannot score a window; use a 'vector' stage or signal");
  }
  query.validateLogical(planning);
  return add(std::make_shared<QuerySignal>(query, planning));
}

std::shared_ptr<CandidateSignal> RerankContext::querySignal(const api::Query& query) {
  if (query.kind.index() == 0) throw RequestError("rerank: a query must not be empty");
  return querySignal(*ProtobufQueryParser(parse).parse(query));
}

std::shared_ptr<CandidateSignal> RerankContext::phraseSignal(const api::PhraseRerank& phrase) {
  return querySignal(*ProtobufQueryParser(parse).parsePhraseRerank(phrase));
}

std::shared_ptr<CandidateSignal> RerankContext::vectorSignal(std::string_view name, std::span<const float> query) {
  if (name.empty()) throw RequestError("rerank vector requires 'field'");
  const auto& target = parse.fields.resolve(name, OpClass::SEARCH, parse.opName);
  auto fail = [&](std::string_view what) {
    throw RequestError(fmt::format("rerank vector: field '{}' {}", name, what));
  };
  if (target.fieldType->type() != FieldType::VECTOR) fail("is not a vector field");
  if (target.path != parse.fields.path()) fail("is in another nested path");
  const auto& type = (const VectorFieldType&)*target.fieldType;
  if (!type.knnSearchable()) fail("has no metric");
  if (query.empty()) throw RequestError("rerank vector requires a non-empty 'query' vector");
  // The same contract as an indexed vector, cut to the same stored prefix.
  if (std::string error = type.inputError(query); !error.empty()) {
    throw RequestError(fmt::format("rerank vector: query vector for field '{}': {}", name, error));
  }
  query = query.first(type.storedSize(query.size()));
  std::vector<float> stored(query.begin(), query.end());
  if (type.metric() == VectorFieldType::METRIC_COSINE) {
    double norm = 0;
    for (float x : stored) norm += (double)x * (double)x;
    if (norm <= VectorFieldType::MIN_COSINE_NORM_SQ) fail("uses cosine and the query vector has zero norm");
    faiss::fvec_renorm_L2(stored.size(), 1, stored.data());
  }
  return add(std::make_shared<VectorSignal>(std::string(target.physicalName), (int32_t)type.metric(), std::move(stored)));
}

std::shared_ptr<const WindowProgram> RerankContext::program(std::string_view expression, WindowProgram::Vars vars,
                                                            std::span<const std::string> names) {
  return std::make_shared<WindowProgram>(expression, vars, names, sources, parse);
}

} // namespace luxir
