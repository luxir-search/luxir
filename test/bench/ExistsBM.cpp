// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Exists filters alone and beside terms, as a request plans them without a
// filter cache. Every result is checked against pull iteration.
#include <algorithm>
#include <array>
#include <cstdlib>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/ExistsQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/QueryPrep.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/Collector.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int PRESENT[] = {1, 10, 30, 100, 500, 900};  // docs with a value, per thousand
constexpr int RUN = 512;                               // run length of the clustered fields

struct Lead { const char* term; int per100k; };
constexpr Lead LEADS[] = {{"l0_01", 10}, {"l0_1", 100}, {"l0_3", 300}, {"l1", 1000}, {"l10", 10000}};

enum class Shape {
  ALONE, MATERIALIZE, SMALL_DOMAIN, COVERED_RANGE,        // no lead
  OR_FILTER, OR_NOT, TOP_OR_FILTER, TOP_OR_NOT,      // l1 OR l10
  FILTER, NOT, FILTER_ONLY, TOP_FILTER, TOP_NOT,     // each lead
};

std::string fieldName(int present, bool clustered) {
  return fmt::format("{}{}_i", clustered ? "run" : "mix", present);
}

template <class T>
void shuffle(std::vector<T>& values, SplitMix64& rng) {
  for (size_t i = values.size(); i > 1; i--) {
    std::swap(values[i - 1], values[(size_t)rng.rint((int64_t)i)]);
  }
}

struct ExistsIndex {
  // Its own node: the index outlives the test node at exit.
  std::unique_ptr<LuxirNode> node = [] {
    LuxirConfig config;
    config.store.backend = "ram";
    return std::make_unique<LuxirNode>(config);
  }();
  CollectionHelper helper{*node, "main"};
  std::shared_ptr<IndexReader> reader;
  std::unique_ptr<ArrDocSet> smallDomain;
  int32_t size;

  ExistsIndex() {
    // LUXIR_BENCH_LOG2_DOCS sizes the corpus beyond the caches.
    const char* log2 = std::getenv("LUXIR_BENCH_LOG2_DOCS");
    size = unit_tests ? 8192 : 1 << (log2 ? std::atoi(log2) : 20);
    SchemaBuilder schema;
    std::vector<std::vector<uint8_t>> present;
    std::vector<std::string> names;
    names.reserve(2 * std::size(PRESENT));  // the schema views them
    SplitMix64 rng(0xe715);
    for (bool clustered : {false, true}) {
      int32_t run = clustered ? RUN : 1;
      for (int perMille : PRESENT) {
        std::vector<int32_t> order((size_t)(size / run));
        std::iota(order.begin(), order.end(), 0);
        shuffle(order, rng);
        order.resize(std::max<size_t>(1, order.size() * (size_t)perMille / 1000));
        auto& docs = present.emplace_back((size_t)size);
        for (int32_t first : order) std::fill_n(docs.begin() + first * run, run, 1);
        names.push_back(fieldName(perMille, clustered));
        auto& field = schema.field(names.back());
        field.type = api::FieldDef::FieldClass::INT;
        field.index = api::FieldDef::IndexMode::NONE;
        field.column = true;
      }
    }
    schema.set(helper.collection());
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(
        FilterCacheConfig{.maxBytes = 0});
    auto& inverter = writer->obtainInverter();
    auto& body = inverter.getIndexHandler("body_w");
    std::string text;
    for (int32_t doc = 0; doc < size; doc++) {
      inverter.startDoc();
      text = "all";
      for (const auto& lead : LEADS) {
        if (rng.rint((int64_t)100'000) >= lead.per100k) continue;
        // Varied scores: with equal ones a top 10 ends at its tenth match.
        for (int64_t n = rng.rint((int64_t)6); n >= 0; n--) text.append(" ").append(lead.term);
      }
      for (int64_t n = rng.rint((int64_t)30); n > 0; n--) text += " pad";
      body.index(inverter, std::string_view(text));
      for (size_t f = 0; f < names.size(); f++) {
        if (present[f][(size_t)doc]) inverter.getIndexHandler(names[f]).index(inverter, (int64_t)1);
      }
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter, true);
    helper.commit();
    reader = std::make_shared<IndexReader>(writer->dir);
    if (reader->segments().size() != 1 || reader->segments()[0].maxDoc() != size) {
      throw std::logic_error("exists bench requires one complete segment");
    }
    std::vector<int32_t> docs(100);
    for (size_t i = 0; i < docs.size(); i++) docs[i] = (int32_t)((int64_t)size * (int64_t)i / 100);
    smallDomain = std::make_unique<ArrDocSet>(std::move(docs));
  }
};

ExistsIndex& existsIndex() {
  static ExistsIndex index;
  return index;
}

void existsBench(benchmark::State& state, const std::string& field, Shape shape, const char* lead) {
  luxir::test::TestReadScope reads;
  auto& index = existsIndex();
  ExistsQuery exists(field);
  NumericPredicateQuery range(field, 0, 2);  // every value is 1: the same docs as exists
  TermQuery term("body_w", lead ? lead : "all"), a("body_w", "l1"), b("body_w", "l10");
  std::array<Query*, 1> required{&term}, tested{&exists};
  std::array<Query*, 2> either{&a, &b}, both{&term, &exists};
  std::span<Query*> none;
  std::optional<BooleanQuery> boolean;
  switch (shape) {
    case Shape::OR_FILTER: case Shape::TOP_OR_FILTER: boolean.emplace(none, either, none, tested, 1); break;
    case Shape::OR_NOT: case Shape::TOP_OR_NOT: boolean.emplace(none, either, tested, none, 1); break;
    case Shape::FILTER: case Shape::TOP_FILTER: boolean.emplace(required, none, none, tested); break;
    case Shape::NOT: case Shape::TOP_NOT: boolean.emplace(required, none, tested, none); break;
    case Shape::FILTER_ONLY: boolean.emplace(none, none, none, both); break;
    default: break;
  }
  Query& query = boolean ? (Query&)*boolean : shape == Shape::COVERED_RANGE ? (Query&)range : (Query&)exists;
  bool top = shape == Shape::TOP_FILTER || shape == Shape::TOP_NOT
      || shape == Shape::TOP_OR_FILTER || shape == Shape::TOP_OR_NOT;
  DocSet* domain = shape == Shape::SMALL_DOMAIN ? index.smallDomain.get() : nullptr;
  auto& segment = index.reader->segments()[0];
  int32_t maxDoc = segment.maxDoc();
  bool bulked = false;

  auto run = [&](bool reference) -> int64_t {
    MemPool pool;
    Query::Context context(pool, *index.reader);
    auto* weight = query.createWeight(context, top ? Query::NEED_SCORES | Query::ALLOW_PRUNING : 0);
    auto* supplier = weight->scorerSupplier(pool, segment);
    if (supplier == nullptr) return 0;
    auto plan = supplier->planBulk(top ? Query::ExecutionUse::SCORED_WINDOWS : Query::ExecutionUse::COUNT_WINDOWS, {});
    bulked = !reference && plan.available == Query::ScorerSupplier::BulkAnswer::YES;
    if (!reference && shape == Shape::MATERIALIZE) {
      return QueryPrep::materialize(supplier, pool, segment, nullptr)->card();
    }
    if (!reference && !top) return QueryPrep::countSegment(pool, *supplier, plan, domain, maxDoc);
    TopDocsCollector collector(10);
    if (bulked) {
      collectTopKWindowed(segment.ord, supplier->buildBulk(pool, plan), nullptr, collector, nullptr, maxDoc);
    } else {
      auto* scorer = supplier->resolve(pool, supplier->makePlanContext(
          Query::Demand::fromLeadCost(INT64_MAX)))->build(pool);
      if (scorer == nullptr) return 0;
      if (!top) return countMatchesInRange(scorer, domain, 0, maxDoc);
      collectTopK(segment.ord, scorer, nullptr, nullptr, collector, !reference);
    }
    int64_t result = 0;
    for (const auto& hit : collector.sort()) result += hit.doc.docId() + 1;
    return result;
  };

  int64_t expected = run(true);
  if (run(false) != expected) {
    state.SkipWithError("exists result differs from pull");
    return;
  }
  for (auto _ : state) benchmark::DoNotOptimize(run(false));
  state.counters["bulk"] = bulked;
  state.counters["result"] = (double)expected;
  state.counters["docs"] = (double)maxDoc;
}

[[maybe_unused]] bool registered = [] {
  auto add = [](int present, bool clustered, const char* name, Shape shape, const char* lead = nullptr) {
    auto full = fmt::format("BM_Exists/{}/p{}/{}{}", clustered ? "clustered" : "shuffled", present / 10.0,
                            name, lead ? fmt::format("/{}", lead) : "");
    benchmark::RegisterBenchmark(full.c_str(), [=](benchmark::State& state) {
      existsBench(state, fieldName(present, clustered), shape, lead);
    })->UseRealTime()->Unit(benchmark::kMicrosecond);
  };
  for (bool clustered : {false, true}) {
    for (int present : PRESENT) {
      add(present, clustered, "alone", Shape::ALONE);
      add(present, clustered, "domain", Shape::MATERIALIZE);
      add(present, clustered, "small_domain", Shape::SMALL_DOMAIN);
      add(present, clustered, "covered_range", Shape::COVERED_RANGE);
      add(present, clustered, "or_filter", Shape::OR_FILTER);
      add(present, clustered, "or_not", Shape::OR_NOT);
      add(present, clustered, "top_or_filter", Shape::TOP_OR_FILTER);
      add(present, clustered, "top_or_not", Shape::TOP_OR_NOT);
      for (const auto& lead : LEADS) {
        add(present, clustered, "filter", Shape::FILTER, lead.term);
        add(present, clustered, "not", Shape::NOT, lead.term);
        add(present, clustered, "filter_only", Shape::FILTER_ONLY, lead.term);
        add(present, clustered, "top_filter", Shape::TOP_FILTER, lead.term);
        add(present, clustered, "top_not", Shape::TOP_NOT, lead.term);
      }
    }
  }
  return true;
}();

} // namespace
