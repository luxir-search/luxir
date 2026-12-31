// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include <algorithm>
#include <array>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "test/TestIndex.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/query/TermRangeQuery.h"
#include "luxir/search/Collector.h"

// A/B matrix for the constant-score multiterm union scorers (eager bitset vs
// all-cursors windowed vs heap-gated windows), across term count, per-term
// docFreq mix, and consumption depth. Every term starts with "q" so one
// prefix query unions the whole field. The scorer build runs inside the
// timed loop: that is where eager pays the union and heap pays sniff+heapify.
//
// The retained-state byte-budget edge (~235k terms) is deliberately absent:
// probing it needs a corpus too large for a routine bench; measure it on the
// bench box against a real index.

using namespace luxir;
using namespace luxir::test;

namespace {

using ScorerMode = MultiTermQuery::Weight::ScorerMode;

// dist encoding for benchmark args
enum Dist : int64_t { DENSE = 0, SPARSE = 1, ZIPF = 2, PULSED = 3, COMPACT = 4 };
constexpr const char* kDistNames[] = {"dense", "sparse", "zipf", "pulsed",
                                      "compact"};
constexpr ScorerMode kModes[] = {ScorerMode::FORCE_EAGER,
                                 ScorerMode::FORCE_WINDOWED,
                                 ScorerMode::FORCE_HEAP};
constexpr const char* kModeNames[] = {"eager", "windowed", "heap"};

struct MTCorpus {
  TestIndex ti;
  TestField field{ti, "body_w"};
  int32_t docSpace = 0;
};

// Deterministic tiny LCG so corpora are stable across runs.
struct Lcg {
  uint64_t s;
  uint32_t next(uint32_t bound) {
    s = s * 6364136223846793005ULL + 1442695040888963407ULL;
    return (uint32_t) ((s >> 33) % bound);
  }
};

std::unique_ptr<MTCorpus> buildCorpus(Dist dist, int32_t termCount) {
  auto corpus = std::make_unique<MTCorpus>();
  Lcg rng{(uint64_t) (dist * 1000003 + termCount)};
  std::map<int32_t, std::string> docs;
  auto place = [&](int32_t doc, int32_t term) {
    auto& body = docs[doc];
    if (!body.empty()) body.push_back(' ');
    body.append("q").append(std::to_string(term));
  };

  int32_t docSpace;
  switch (dist) {
    case DENSE:
      // A few heavy multi-block terms carry the union to high density over a
      // doc space spanning many windows; the rest are small. Mirrors the
      // *ing-style dense-union shape.
      docSpace = std::max(16384, termCount * 4);
      for (int32_t t = 0; t < termCount; t++) {
        if (t < 8) {
          for (int32_t d = t; d < docSpace; d += 2) place(d, t);
        } else {
          int32_t f = 4 + (int32_t) rng.next(12);
          for (int32_t i = 0; i < f; i++) place((int32_t) rng.next((uint32_t) docSpace), t);
        }
      }
      break;
    case COMPACT:
      // Doc space barely larger than one window, union covering every doc:
      // every term is active in every window, the worst case for heap-gating
      // (pure churn bound over the flat cursor scan).
      docSpace = std::max(4096, termCount / 2);
      for (int32_t t = 0; t < termCount; t++) {
        if (t < 8) {
          for (int32_t d = t; d < docSpace; d += 2) place(d, t);
        } else {
          int32_t f = 4 + (int32_t) rng.next(12);
          for (int32_t i = 0; i < f; i++) place((int32_t) rng.next((uint32_t) docSpace), t);
        }
      }
      break;
    case SPARSE:
      docSpace = termCount * 8;
      for (int32_t t = 0; t < termCount; t++) {
        int32_t f = 1 + (int32_t) rng.next(4);
        for (int32_t i = 0; i < f; i++) place((int32_t) rng.next((uint32_t) docSpace), t);
      }
      break;
    case ZIPF:
      docSpace = termCount * 2;
      for (int32_t t = 0; t < termCount; t++) {
        int32_t f = std::max(1, docSpace / (8 * (1 + t % 997)));
        int32_t start = (int32_t) rng.next((uint32_t) docSpace);
        int32_t step = std::max(1, docSpace / (f + 1));
        for (int32_t i = 0; i < f; i++) place((start + i * step) % docSpace, t);
      }
      break;
    case PULSED:
    default:
      docSpace = termCount * 8;
      for (int32_t t = 0; t < termCount; t++) {
        place((int32_t) rng.next((uint32_t) docSpace), t);
      }
      break;
  }

  corpus->docSpace = docSpace;
  corpus->field.startIndexing();
  for (auto& [doc, body] : docs) corpus->field.add(doc, body);
  corpus->ti.flush();
  corpus->field.startReading();
  return corpus;
}

MTCorpus& corpusFor(Dist dist, int32_t termCount) {
  static std::map<std::pair<int64_t, int32_t>, std::unique_ptr<MTCorpus>> cache;
  auto& slot = cache[{dist, termCount}];
  if (!slot) slot = buildCorpus(dist, termCount);
  return *slot;
}

class ScorerModeGuard {
  ScorerMode saved;

public:
  explicit ScorerModeGuard(ScorerMode mode)
    : saved(MultiTermQuery::Weight::scorerModeForTests) {
    MultiTermQuery::Weight::scorerModeForTests = mode;
  }

  ~ScorerModeGuard() {
    MultiTermQuery::Weight::scorerModeForTests = saved;
  }
};

// depth > 0: consume depth docs, then signal min-competitive (the pruned
// TOP_k shape under a constant score). depth == 0: full exhaustion.
// depth == -1: strided advance() consumption (conjunction-driven shape).
int64_t consume(TestIndex& ti, ScorerMode mode, int64_t depth, int32_t docSpace) {
  ScorerModeGuard guard(mode);
  auto g = ti.pool.rewindScopeGuard();
  PrefixQuery pq("body_w", "q");
  Query::Context ctx(ti.pool, *ti.reader);
  auto* weight = pq.createWeight(ctx, Query::NEED_SCORES | Query::ALLOW_PRUNING);
  auto* scorer = weight->createScorer(ti.pool, ctx.topReader.segments()[0]);
  if (scorer == nullptr) return 0;
  int64_t produced = 0;
  if (depth == -1) {
    const int32_t stride = std::max(64, docSpace / 512);
    int32_t sinceAdvance = 0;
    for (int32_t d = scorer->next(); d != PostingsReader::END;) {
      produced++;
      if (++sinceAdvance >= 3) {
        sinceAdvance = 0;
        d = scorer->advance(d + stride);
      } else {
        d = scorer->next();
      }
    }
    return produced;
  }
  for (int32_t d = scorer->next(); d != PostingsReader::END; d = scorer->next()) {
    produced++;
    if (depth > 0 && produced >= depth) {
      scorer->setMinCompetitiveScore(
          std::nextafter(1.0f, std::numeric_limits<float>::infinity()));
      if (scorer->next() != PostingsReader::END) return -1;  // exit failed
      break;
    }
  }
  return produced;
}

void BM_MultiTermUnion(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  const Dist dist = (Dist) state.range(0);
  // Unit-test mode caps corpus size: same code paths, fast setup.
  const int32_t termCount = unit_tests
      ? std::min<int32_t>((int32_t) state.range(1), 512)
      : (int32_t) state.range(1);
  const ScorerMode mode = kModes[state.range(2)];
  const int64_t depth = state.range(3);

  auto& corpus = corpusFor(dist, termCount);
  state.SetLabel(std::string(kDistNames[dist]) + "/T" + std::to_string(termCount)
                 + "/" + kModeNames[state.range(2)] + "/"
                 + (depth == -1 ? std::string("strided")
                    : depth == 0 ? std::string("exhaust")
                                 : "top" + std::to_string(depth)));

  int64_t produced = 0;
  for (auto _ : state) {
    produced = consume(corpus.ti, mode, depth, corpus.docSpace);
    benchmark::DoNotOptimize(produced);
  }
  if (produced < 0) {
    state.SkipWithError("min-competitive exit failed");
    return;
  }
  state.counters["produced"] = (double) produced;

  if (unit_tests) {
    // Cheap oracle: all three modes agree on the produced count.
    for (ScorerMode other : kModes) {
      if (consume(corpus.ti, other, depth, corpus.docSpace) != produced) {
        state.SkipWithError("mode disagreement");
        return;
      }
    }
  }
}

// Filters over a single-valued string field, which has postings and an ordinal
// column, alone and under leads of fixed size. One iteration plans, builds and
// consumes the whole query, so it includes the dictionary expansion; "expand"
// times that part alone.
struct StringShape {
  const char* name;
  int32_t terms;        // dictionary size; 0 for one term per doc
  bool sorted = false;  // docs in term order, which the column stores as runs
  bool heavy = false;   // the first two terms take 45% of the docs each
  int32_t segments = 1;
};

constexpr StringShape HALF{"half", 12, false, true};
constexpr StringShape BROAD_TERMS{"df10pct", 10};
constexpr StringShape MEDIUM_TERMS{"df3pct", 32};
constexpr StringShape DENSE_TERMS{"df1pct", 100};
constexpr StringShape SPARSE_TERMS{"df100", 10000};
constexpr StringShape UNIQUE_TERMS{"unique", 0};
constexpr StringShape SORTED_TERMS{"sorted1pct", 100, true};
constexpr StringShape SPLIT_TERMS{"split1pct", 100, false, false, 16};

constexpr std::array<const char*, 5> kLeads{"l100", "l0.1pct", "l1pct", "l10pct", "alone"};
constexpr int ALONE = 4;
enum class Consumer { COUNT, TOP10, EXPAND };
constexpr std::array<const char*, 3> kConsumers{"count", "top10", "expand"};
struct StringArm { const char* name; ScorerMode mode; };
constexpr std::array<StringArm, 3> kStringArms{{{"auto", ScorerMode::AUTO}, {"eager", ScorerMode::FORCE_EAGER},
                                                {"verify", ScorerMode::FORCE_ORDINAL}}};

struct StringCorpus {
  TestIndex ti;
  std::shared_ptr<IndexReader> reader;
  std::vector<std::string> dictionary;
  std::vector<int32_t> values;  // term of each doc
  std::vector<uint8_t> leads;   // bit i: the doc is in kLeads[i]

  explicit StringCorpus(const StringShape& shape) {
    int32_t size = unit_tests ? 8192 : 1 << 20;
    int32_t terms = shape.terms == 0 ? size : std::min(shape.terms, size / 8);
    for (int32_t t = 0; t < terms; t++) dictionary.push_back(fmt::format("v{:07}", t));
    Lcg rng{(uint64_t) terms * 7919 + shape.sorted};
    auto shuffled = [&] {
      std::vector<int32_t> order((size_t) size);
      std::iota(order.begin(), order.end(), 0);
      for (size_t i = order.size(); i > 1; i--) std::swap(order[i - 1], order[rng.next((uint32_t) i)]);
      return order;
    };
    values = shuffled();
    for (int32_t doc = 0; doc < size; doc++) {
      int32_t slot = shape.sorted ? doc : values[(size_t) doc];
      int32_t percent = (int32_t) ((int64_t) slot * 100 / size);
      values[(size_t) doc] = !shape.heavy ? (int32_t) ((int64_t) slot * terms / size)
          : percent < 90 ? percent / 45 : 2 + percent % 10;
    }
    leads.resize((size_t) size);
    for (int lead = 0; lead < ALONE; lead++) {
      auto order = shuffled();
      int32_t count = lead == 0 ? 100 : size / (lead == 1 ? 1000 : lead == 2 ? 100 : 10);
      for (int32_t i = 0; i < count; i++) leads[(size_t) order[(size_t) i]] |= (uint8_t) (1 << lead);
    }

    ti.initWriter();
    ti.iw->setMergeFactor(1000);
    for (int32_t doc = 0; doc < size; doc++) {
      auto& inverter = ti.getInverter();
      auto& value = inverter.getIndexHandler("value_s");
      auto& body = inverter.getIndexHandler("body_w");
      std::string text = "pad";
      for (int lead = 0; lead < ALONE; lead++) {
        if (leads[(size_t) doc] & (1 << lead)) text.append(" ").append(kLeads[(size_t) lead]);
      }
      inverter.startDoc();
      value.index(inverter, std::string_view(dictionary[(size_t) values[(size_t) doc]]));
      body.index(inverter, std::string_view(text));
      inverter.finishDoc();
      if ((doc + 1) % (size / shape.segments) == 0) ti.flush();
    }
    // Not TestIndex's own reader: the tests' strict storage may not map its files.
    reader = std::make_shared<IndexReader>(ti.dir);
    if (reader->segments().size() != (size_t) shape.segments) {
      throw std::logic_error("string filter bench segments merged");
    }
  }
};

StringCorpus& stringCorpus(const StringShape& shape) {
  static std::map<std::string, std::unique_ptr<StringCorpus>> cache;
  auto& slot = cache[shape.name];
  if (!slot) slot = std::make_unique<StringCorpus>(shape);
  return *slot;
}

// `count` accepted terms: the first ones as a range, or a set spread evenly
// over the dictionary.
struct StringFilter {
  std::vector<std::string_view> terms;
  std::optional<TermInSetQuery> set;
  std::optional<TermRangeQuery> range;
  int64_t expected = 0;

  StringFilter(const StringCorpus& corpus, bool contiguous, int32_t count, int lead) {
    int32_t size = (int32_t) corpus.dictionary.size();
    count = std::min(count, size / 2);
    int32_t stride = contiguous ? 1 : size / count;
    std::vector<uint8_t> accepted((size_t) size);
    for (int32_t i = 0; i < count; i++) {
      accepted[(size_t) (i * stride)] = 1;
      terms.push_back(corpus.dictionary[(size_t) (i * stride)]);
    }
    if (contiguous) range.emplace("value_s", terms.front(), true, terms.back(), true);
    else set.emplace("value_s", terms);
    for (size_t doc = 0; doc < corpus.values.size(); doc++) {
      expected += accepted[(size_t) corpus.values[doc]]
          && (lead == ALONE || (corpus.leads[doc] & (1 << lead)) != 0);
    }
  }
  StringFilter(const StringFilter&) = delete;

  Query& query() { return set ? (Query&) *set : (Query&) *range; }
};

int64_t runStringFilter(StringCorpus& corpus, StringFilter& filter, int lead, Consumer consumer) {
  MemPool pool;
  Query::Context context(pool, *corpus.reader);
  TermQuery term("body_w", kLeads[(size_t) lead]);
  std::array<Query*, 1> required{&term}, filters{&filter.query()};
  BooleanQuery conjunction(required, {}, {}, filters);
  Query& query = lead == ALONE ? filter.query() : (Query&) conjunction;
  bool ranked = consumer == Consumer::TOP10;
  auto* weight = query.createWeight(context, ranked ? Query::NEED_SCORES | Query::ALLOW_PRUNING : 0);
  TopDocsCollector collector(10);
  int64_t count = 0;
  for (auto& segment : context.topReader.segments()) {
    auto* supplier = weight->scorerSupplier(pool, segment);
    if (supplier == nullptr) continue;
    if (consumer == Consumer::EXPAND) {
      supplier->fillExpansionMemo(supplier->makePlanContext(Query::Demand{}));
      continue;
    }
    auto plan = supplier->planBulk(ranked ? Query::ExecutionUse::SCORED_WINDOWS
                                          : Query::ExecutionUse::COUNT_WINDOWS, {});
    auto* bulk = plan.available == Query::ScorerSupplier::BulkAnswer::YES
        ? supplier->buildBulk(pool, plan) : nullptr;
    auto* scorer = bulk ? nullptr
        : supplier->resolve(pool, supplier->makePlanContext(Query::Demand{}))->build(pool);
    if (ranked) {
      if (bulk) collectTopKWindowed(segment.ord, bulk, nullptr, collector, nullptr, segment.maxDoc());
      else if (scorer) collectTopK(segment.ord, scorer, nullptr, nullptr, collector);
    } else if (bulk) {
      for (int32_t cursor = 0; cursor < segment.maxDoc();) {
        cursor = bulk->countNextWindow(count, nullptr, nullptr, cursor, segment.maxDoc());
      }
    } else {
      while (scorer && scorer->next() != PostingsReader::END) count++;
    }
  }
  if (consumer == Consumer::EXPAND) return filter.expected;
  return ranked ? (int64_t) collector.sort().size() : count;
}

void stringFilterBench(benchmark::State& state, const StringShape& shape, bool contiguous,
                       int32_t count, int lead, Consumer consumer, ScorerMode mode) {
  luxir::test::TestReadScope reads;
  ScorerModeGuard guard(mode);
  auto& corpus = stringCorpus(shape);
  StringFilter filter(corpus, contiguous, count, lead);
  int64_t expected = consumer == Consumer::TOP10 ? std::min<int64_t>(10, filter.expected) : filter.expected;
  if (runStringFilter(corpus, filter, lead, consumer) != expected) {
    state.SkipWithError("string filter differs from generated data");
    return;
  }
  for (auto _ : state) benchmark::DoNotOptimize(runStringFilter(corpus, filter, lead, consumer));
  SkipStatsScope stats;
  runStringFilter(corpus, filter, lead, consumer);
  state.counters["matches"] = (double) filter.expected;
  state.counters["terms"] = (double) filter.terms.size();
  state.counters["unions"] = (double) SkipStats::multitermUnionBuilds;
  state.counters["verifies"] = (double) SkipStats::multitermOrdinalVerifies;
}

// The arms differ only under a lead.
void registerStringFilter(const StringShape& shape, bool contiguous, int32_t count, int lead,
                          Consumer consumer) {
  for (auto [arm, mode] : kStringArms) {
    if (lead == ALONE && mode != ScorerMode::AUTO) continue;
    auto name = fmt::format("BM_StringFilter/{}/{}{}/{}/{}/{}", shape.name,
        contiguous ? "range" : "set", count, kLeads[(size_t) lead], kConsumers[(size_t) consumer], arm);
    benchmark::RegisterBenchmark(name.c_str(), [=](benchmark::State& state) {
      stringFilterBench(state, shape, contiguous, count, lead, consumer, mode);
    })->UseRealTime()->Unit(benchmark::kMicrosecond);
  }
}

[[maybe_unused]] bool registeredStringFilters = [] {
  struct Row { StringShape shape; std::vector<int32_t> counts; };
  for (const auto& [shape, counts] : {Row{HALF, {2}}, Row{BROAD_TERMS, {2, 5}}, Row{MEDIUM_TERMS, {10}},
                                      Row{DENSE_TERMS, {2, 10, 50}},
                                      Row{SPARSE_TERMS, {2, 10, 100, 1000}},
                                      Row{UNIQUE_TERMS, {100, 1000}}, Row{SORTED_TERMS, {10}},
                                      Row{SPLIT_TERMS, {2, 50}}}) {
    for (int32_t count : counts) {
      for (bool contiguous : {false, true}) {
        for (int lead = 0; lead <= ALONE; lead++) {
          registerStringFilter(shape, contiguous, count, lead, Consumer::COUNT);
        }
        for (int lead = 0; lead < ALONE; lead++) {
          registerStringFilter(shape, contiguous, count, lead, Consumer::TOP10);
        }
        registerStringFilter(shape, contiguous, count, ALONE, Consumer::EXPAND);
      }
    }
  }
  return true;
}();

}  // namespace

BENCHMARK(BM_MultiTermUnion)
    ->ArgsProduct({{DENSE, SPARSE, ZIPF, PULSED, COMPACT},
                   {256, 2048, 8192, 65536},
                   {0, 1, 2},
                   {10, 1000, 0, -1}})
    ->UseRealTime();
