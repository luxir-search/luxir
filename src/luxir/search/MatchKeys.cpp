// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "MatchKeys.h"
#include "luxir/query/FirstFoundQuery.h"

#include <algorithm>
#include <format>

#include "luxir/search/EmitDocs.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/search/SortField.h"
#include "luxir/value/PluginValueFunction.h"
#include "luxir/value/ValueExpr.h"

namespace luxir {

namespace {

// A query that relaxes decides how the hits of its list can match. Without one, the words of an
// instant_query say more than those of a simple_query.
const TypedBox* choose(std::span<const TypedBox> boxes) {
  auto only = [&](auto what) -> const TypedBox* {
    auto found = std::ranges::find_if(boxes, what);
    return std::ranges::count_if(boxes, what) == 1 ? &*found : nullptr;
  };
  if (const auto* box = only(&TypedBox::relaxes)) return box;
  bool instant = std::ranges::any_of(boxes, &TypedBox::instant);
  return instant ? only(&TypedBox::instant) : only([](const TypedBox&) { return true; });
}

class KeyBinding final : public PluginValueBinding {
  static constexpr size_t BATCH = 128;

  MatchCursor& cursor;
  MatchKey key;

public:
  KeyBinding(MatchCursor& cursor, MatchKey key) : cursor(cursor), key(key) {}

  ValueResult evalPoint(int32_t doc) override {
    int64_t cost;
    cursor.read({&doc, 1}, {&cost, 1});
    return ValueResult::integer(MatchCost::get(cost, key));
  }

  void evalBatch(std::span<const int32_t> docs, std::span<ValueResult> out) override {
    std::array<int64_t, BATCH> costs;
    for (size_t from = 0; from < docs.size(); from += BATCH) {
      auto batch = docs.subspan(from, std::min(BATCH, docs.size() - from));
      cursor.read(batch, costs);
      for (size_t i = 0; i < batch.size(); i++) out[from + i] = ValueResult::integer(MatchCost::get(costs[i], key));
    }
  }

  std::optional<ValueBounds> bounds() const override {
    auto range = cursor.getCounts().ranges()[(size_t)key];
    return ValueBounds::integerRange(range.least, range.most);
  }
};

class KeyValue final : public PluginValueCall {
  const MatchKeys& keys;
  MatchKey key;

public:
  KeyValue(const MatchKeys& keys, MatchKey key) : keys(keys), key(key) {}

  ValueType resolve() const override { return ValueType::INT64; }
  PluginValueBinding* bind(IndexReader::Segment& segment, MemPool& pool) const override {
    auto* cursor = pool.make_scoped<MatchCursor>(keys.getCounts(), key);
    cursor->setSegment(segment.ord);
    return pool.make<KeyBinding>(*cursor, key);
  }
};

} // namespace

MatchKeys::MatchKeys(SearchRequest& req, std::string_view list, std::span<TypedBox> boxes)
    : req(req), list(list), boxes(req.requestPool.copy_span(boxes)), box(choose(this->boxes)) {}

void MatchKeys::declareTypedValues(ReadDeclarer& reads) const {
  if (!box) return;
  for (const auto* choice : box->choices) if (choice) choice->declareReportReads(reads, *planning);
}

void MatchKeys::bindTypedValues() {
  if (!box) return;
  if (box->choices.empty()) {
    values = box->values;
    return;
  }
  auto resolved = req.requestPool.make_span<api::TypedValue>(box->values.size());
  size_t reported = 0;
  auto joined = box->joinedValues;
  for (size_t i = 0; i < box->values.size(); ++i) {
    auto value = box->values[i];
    if (const auto* choice = box->choices[i]) choice->readReport(value, *planning, req.arena);
    if (box->caretValue == i) caretReading = value.reading;
    bool keep = !joined.empty() && joined.front() == i;
    if (keep) joined = joined.subspan(1);
    if (keep || value.reading != api::TypedValue::Reading::AS_TYPED) resolved[reported++] = value;
  }
  values = resolved.first(reported);
}

void MatchKeys::note(std::string_view text) const {
  if (req.resolvedFields) req.resolvedFields->push_back(std::format("op {}: {}", list, text));
}

void MatchKeys::use(MatchKey key, std::string_view where) {
  if (!box) {
    std::string has = boxes.empty() ? std::string("none") : std::format("{}. Put the text into one of them", boxes.size());
    throw RequestError(std::format("{} '{}' needs one instant_query or simple_query in the list's query, and this list has {}.",
                                   where, nameOf(key), has));
  }
  if (key == MatchKey::MISSING && !hasMissing()) {
    throw RequestError(std::format("{} '{}' would be 0 for every result: a simple_query leaves out no words, and all have to match it. "
                                   "Use '{}' or '{}'.", where, nameOf(key), nameOf(MatchKey::TYPOS), nameOf(MatchKey::SPACING)));
  }
  used = true;
}

void MatchKeys::useIn(std::span<const std::string_view> fields) {
  for (auto field : fields) if (auto key = matchKeyNamed(field)) use(*key, "fields");
}

bool MatchKeys::comeFirst(bool byMetrics) const {
  auto instant = std::ranges::count_if(boxes, &TypedBox::instant);
  if (box ? !box->instant : instant == 0) return false;
  if (box && !byMetrics) return true;
  note("no match key is compared before the sort: " + (box
      ? std::format("with collapse.sort it only picks the best document of each group; name {} in it to have the closest one",
                    nameOf(MatchKey::MISSING))
      : std::format("the list has {} instant_query, and {} of them relax", instant, std::ranges::count_if(boxes, &TypedBox::relaxes))));
  return false;
}

MatchOrder MatchKeys::orderBy(MatchKey key) {
  use(key, "sort");
  return {this, MatchCost::mask(key), key};
}

const PluginValueCall& MatchKeys::valueOf(MatchKey key) {
  use(key, "sort");
  return *arenaCreate<KeyValue>(req.arena, *this, key);
}

void MatchKeys::simplify(SortPlan& sort) const {
  if (std::ranges::none_of(sort.clauses, [](const auto& clause) { return clause.getKind() == SortClause::MATCH; })) return;
  std::vector<SortClause> compared;
  for (const auto& clause : sort.clauses) {
    if (clause.getKind() != SortClause::MATCH) {
      compared.push_back(clause);
      continue;
    }
    auto order = clause.getMatchOrder();
    if (auto range = getCounts().ranges()[(size_t)order.finest]; range.constant()) {
      note(std::format("{} is {} for every result and not compared", nameOf(order.finest), range.least));
      continue;
    }
    if (!compared.empty() && compared.back().getKind() == SortClause::MATCH && compared.back().getOrder() == clause.getOrder()
        && compared.back().getMatchOrder().finest < order.finest) {
      order.mask |= compared.back().getMatchOrder().mask;
      compared.pop_back();
    }
    compared.emplace_back(order, clause.getOrder());
  }
  sort.written = std::move(sort.clauses);
  sort.clauses = std::move(compared);
}

void MatchKeys::plan(Query::PlanningContext& planning) {
  this->planning = &planning;
  if (!used) return;
  typed = box->query ? TypedPart::of(req.requestPool, *box->query) : TypedPart{.kind = TypedPart::Kind::ALL};
  req.addMaterializationStep<&MatchKeys::bind, &MatchKeys::declareReads>(*this);
}

void MatchKeys::declareReads(ReadDeclarer& reads) const {
  MatchCounts::declareReads(reads, *planning, typed, box->required);
}

void MatchKeys::bind() {
  counts = &MatchCounts::make(*Query::Context::create(&req.arena, *planning), typed, box->required || !box->query);
}

void MatchKeys::read(MatchKey key, IndexReader::Segment& segment, std::span<const int32_t> docs,
                     std::span<int64_t> numbers) const {
  if (auto range = getCounts().ranges()[(size_t)key]; range.constant()) {
    std::ranges::fill(numbers, range.least);
    return;
  }
  MemPool pool;
  counts->reader(pool, segment, key, Query::Demand::fromLeadCost((int64_t)docs.size())).read(docs, numbers);
  for (auto& number : numbers) number = MatchCost::get(number, key);
}

void MatchKeys::addColumns(std::span<const std::string_view> fields, std::vector<ExtraColumn>& columns) const {
  for (size_t k = 0; k < MATCH_KEY_NAMES.size(); k++) {
    if (std::ranges::find(fields, MATCH_KEY_NAMES[k]) == fields.end()) continue;
    auto key = (MatchKey)k;
    columns.push_back({MATCH_KEY_NAMES[k], {}, [this, key](SearchResponse&, std::span<const segdoc> docs, std::span<const uint32_t> rows,
                                                 std::span<const float>, std::span<api::Val> values, RequestMemResource&) {
      if (rows.empty()) return;
      std::vector<int32_t> asked(rows.size());
      std::vector<int64_t> numbers(rows.size());
      std::ranges::transform(rows, asked.begin(), [&](uint32_t row) { return docs[row].docId(); });
      read(key, planning->topReader.segments()[(size_t)docs[rows[0]].segment()], asked, numbers);
      for (size_t i = 0; i < rows.size(); i++) values[rows[i]].kind = numbers[i];
    }, true});
  }
}

} // namespace luxir
