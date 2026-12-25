// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Selected and forced arms share the planner and COUNT_WINDOWS execution.
// Ingest rows rebuild one field/mode at a time.
#include "test/TestReadScope.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/query/BooleanWeight.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr std::array<const char*, 3> MODES{"none", "range", "match"};
constexpr std::array<const char*, 10> LEADS{
  "alone", "l1", "l10", "l100", "count", "l50", "l90", "l01", "l05", "l2"};
// The bare predicate answered from metadata or block plans, without windows.
constexpr int COUNT = 4;
// Other filters denser than most flags, which then lead the conjunction.
constexpr int L50 = 5, L90 = 6;
// Leads of 0.1%, 0.5% and 2%, around where checking candidates beats a fill.
constexpr int L01 = 7, L05 = 8, L2 = 9;
constexpr int64_t EPOCH_MS = 1'700'000'000'000;

struct FieldSpec {
  bool date;
  bool shuffled;
  int32_t density;  // true values per thousand
  bool sorted = false;
  int32_t run = 0;  // clustered: the run length, by default one column block
  bool negated = false;
  int32_t missing = 0;  // percent of docs without a value

  std::string name() const {
    return fmt::format("{}/{}{}", date ? "date" : "bool",
        sorted ? "sorted" : shuffled ? "shuffled" : date ? "near"
            : run ? fmt::format("run{}", run) : "clustered",
        date ? "" : fmt::format("/d{}{}{}", density / 10.0, negated ? "_false" : "",
                                missing ? fmt::format("_missing{}", missing) : ""));
  }
};

template <class T>
void shuffle(std::span<T> values, SplitMix64& rng) {
  for (size_t i = values.size(); i > 1; i--) {
    std::swap(values[i - 1], values[(size_t)rng.rint((int64_t)i)]);
  }
}

const std::vector<uint16_t>& leadFlags() {
  static const auto flags = [] {
    // LUXIR_BENCH_LOG2_DOCS sizes the corpus beyond the caches.
    const char* log2 = std::getenv("LUXIR_BENCH_LOG2_DOCS");
    int32_t size = unit_tests ? 8192 : 1 << (log2 ? std::atoi(log2) : 20);
    std::vector<uint16_t> result((size_t)size);
    std::vector<int32_t> order((size_t)size);
    std::iota(order.begin(), order.end(), 0);
    SplitMix64 rng(0x1ead);
    for (int lead = 1; lead <= 3; lead++) {
      shuffle<int32_t>(order, rng);
      int32_t count = lead == 3 ? std::min(size, 100) : size / (lead == 1 ? 100 : 10);
      for (int32_t i = 0; i < count; i++) result[(size_t)order[(size_t)i]] |= 1 << (lead - 1);
    }
    for (auto [lead, perMille] : {std::pair{L50, 500}, {L90, 900}, {L01, 1}, {L05, 5}, {L2, 20}}) {
      for (auto& bits : result) {
        if (rng.rint(1000) < perMille) bits |= 1 << (lead - 1);
      }
    }
    return result;
  }();
  return flags;
}

struct Corpus {
  std::vector<int64_t> values;
  std::vector<uint8_t> present;
  int64_t equality;

  explicit Corpus(FieldSpec spec) : values(leadFlags().size()) {
    int32_t size = (int32_t)values.size();
    if (spec.date) {
      std::iota(values.begin(), values.end(), EPOCH_MS);
    } else {
      std::fill_n(values.begin(), (size_t)((int64_t)size * spec.density / 1000), 1);
    }
    SplitMix64 rng(0x5eed + (uint64_t)spec.density);
    if (spec.shuffled) {
      shuffle<int64_t>(values, rng);
    } else if (spec.date && !spec.sorted) {
      // Unique millisecond timestamps, displaced by at most 255 ingest slots.
      for (size_t begin = 0; begin < values.size(); begin += 256) {
        shuffle<int64_t>(std::span(values).subspan(
            begin, std::min((size_t)256, values.size() - begin)), rng);
      }
    } else if (!spec.date) {
      // Shuffle whole runs, retaining exact density and long constant zones.
      // Small runs still span a column leaf, so zone forcing is available.
      // A run length off the block size mixes both values in most blocks.
      int32_t run = spec.run ? spec.run : unit_tests ? 512 : 4096;
      std::vector<int32_t> order((size_t)(size / run));
      std::iota(order.begin(), order.end(), 0);
      shuffle<int32_t>(order, rng);
      auto original = values;
      for (size_t i = 0; i < order.size(); i++) {
        std::copy_n(original.begin() + order[i] * run, run, values.begin() + i * run);
      }
    }
    // Exercise a nonempty equality under both leads even on the small corpus.
    auto both = std::find_if(leadFlags().begin(), leadFlags().end(),
        [](uint16_t flags) { return (flags & 3) == 3; });
    if (both == leadFlags().end()) throw std::logic_error("numeric bench leads do not overlap");
    equality = spec.date ? values[(size_t)(both - leadFlags().begin())]
        : spec.negated ? 0 : 1;
    present.assign(values.size(), 1);
    if (spec.missing) for (auto& p : present) p = rng.rint(100) >= spec.missing;
  }
};

const Corpus& corpus(FieldSpec spec) {
  static std::map<std::string, std::unique_ptr<Corpus>> corpora;
  auto& slot = corpora[spec.name()];
  if (!slot) slot = std::make_unique<Corpus>(spec);
  return *slot;
}

struct NumericIndex {
  std::unique_ptr<LuxirNode> node;
  std::unique_ptr<CollectionHelper> helper;
  std::shared_ptr<IndexReader> reader;
  const Corpus& data;
  bool date;

  NumericIndex(FieldSpec spec, int mode) : data(corpus(spec)), date(spec.date) {
    LuxirConfig config;
    config.store.backend = "ram";
    node = std::make_unique<LuxirNode>(config);
    helper = std::make_unique<CollectionHelper>(*node, "main");
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = date ? api::FieldDef::FieldClass::DATE : api::FieldDef::FieldClass::BOOLEAN;
    field.index = mode == 0 ? api::FieldDef::IndexMode::NONE
        : mode == 1 ? api::FieldDef::IndexMode::RANGE : api::FieldDef::IndexMode::MATCH;
    field.column = true;
    field.multi = api::FieldDef::MultiMode::SINGLE;
    if (date) field.unit = api::FieldDef::DateUnit::MS;
    schema.set(helper->collection());
    auto writer = helper->getIndexWriter();
    writer->setMergeFactor(1000);
    writer->snapshots.readers.filterCache = std::make_shared<FilterCache>(
        FilterCacheConfig{.maxBytes = 0});
  }

  ~NumericIndex() {
    // The reader and helper must die before their own node, including at exit.
    reader.reset();
    helper.reset();
    node.reset();
  }

  double ingest() {
    std::array<std::string, 1 << LEADS.size()> text;
    for (size_t bits = 0; bits < text.size(); bits++) {
      text[bits] = "all";
      for (size_t lead = 1; lead < LEADS.size(); lead++) {
        if (bits >> (lead - 1) & 1) text[bits] += fmt::format(" {}", LEADS[lead]);
      }
    }
    auto writer = helper->getIndexWriter();
    auto start = std::chrono::steady_clock::now();
    auto& inverter = writer->obtainInverter();
    auto& value = inverter.getIndexHandler("value");
    auto& body = inverter.getIndexHandler("body_w");
    for (size_t doc = 0; doc < data.values.size(); doc++) {
      inverter.startDoc();
      if (!data.present[doc]) {
        // No value: the column is sparse.
      } else if (date) value.index(inverter, data.values[doc]);
      else value.index(inverter, coerce::scalarVal(data.values[doc] != 0));
      body.index(inverter, std::string_view(text[leadFlags()[doc]]));
      inverter.finishDoc();
    }
    writer->releaseInverter(inverter, true);
    helper->commit();
    double seconds = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - start).count();
    reader = std::make_shared<IndexReader>(writer->dir);
    if (reader->segments().size() != 1
        || reader->segments()[0].maxDoc() != (int32_t)data.values.size()) {
      throw std::logic_error("numeric bench requires one complete segment");
    }
    return seconds;
  }

  uint64_t bytes() const {
    // Count the committed inventory, independent of obsolete-file cleanup.
    auto root = Manifest::load(helper->getIndexWriter()->dir);
    std::pmr::monotonic_buffer_resource arena;
    auto info = Manifest::decode(root.bytes, arena);
    uint64_t total = root.bytes->size();
    for (const auto& file : manifestFiles(info)) total += file.size;
    return total;
  }
};

NumericIndex& indexFor(FieldSpec spec, int mode) {
  static std::map<std::string, std::unique_ptr<NumericIndex>> indexes;
  auto& slot = indexes[spec.name() + "/" + MODES[(size_t)mode]];
  if (!slot) {
    slot = std::make_unique<NumericIndex>(spec, mode);
    slot->ingest();
  }
  return *slot;
}

struct Predicate {
  int64_t lo;
  int64_t hi;
};

Predicate predicateFor(const Corpus& data, bool date, int perMille) {
  if (!date || perMille == 0) return {data.equality, data.equality};
  int64_t count = std::max<int64_t>(1, (int64_t)data.values.size() * perMille / 1000);
  int64_t lo = EPOCH_MS + ((int64_t)data.values.size() - count) / 2;
  return {lo, lo + count - 1};
}

int64_t expectedCount(const Corpus& data, Predicate predicate, int lead) {
  int64_t count = 0;
  for (size_t doc = 0; doc < data.values.size(); doc++) {
    if (data.present[doc] && (lead == 0 || lead == COUNT || (leadFlags()[doc] & (1 << (lead - 1))) != 0)
        && predicate.lo <= data.values[doc] && data.values[doc] <= predicate.hi) count++;
  }
  return count;
}

using Arm = NumericPredicateQuery::ScorerArm;

int64_t run(NumericIndex& index, Predicate bounds, int lead, std::optional<Arm> arm) {
  MemPool pool;
  Query::Context context(pool, *index.reader);
  NumericPredicateQuery predicate("value", bounds.lo, bounds.hi);
  predicate.forcedArm = arm;
  bool bare = lead == 0 || lead == COUNT;
  TermQuery term("body_w", LEADS[(size_t)(bare ? 0 : lead)]);
  std::array<Query*, 1> required{&term}, filters{&predicate};
  BooleanQuery filtered(required, {}, {}, filters);
  Query& query = bare ? (Query&)predicate : (Query&)filtered;
  auto& segment = index.reader->segments()[0];
  int64_t count = 0;
  auto* weight = query.createWeight(context, 0);
  auto* supplier = weight->scorerSupplier(pool, segment);
  if (!supplier) return 0;
  if (lead == COUNT) {
    Query::ScorerSupplier::BulkScorerContext constant;
    constant.requireConstantCount = true;
    auto counted = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, constant);
    if (!counted.hasConstantCount()) throw std::logic_error("numeric bench has no constant count");
    return counted.constantCount;
  }
  auto plan = supplier->planBulk(Query::ExecutionUse::COUNT_WINDOWS, {});
  if (plan.available == Query::ScorerSupplier::BulkAnswer::YES) {
    auto* bulk = supplier->buildBulk(pool, plan);
    for (int32_t cursor = 0; cursor < segment.maxDoc();) {
      cursor = bulk->countNextWindow(count, nullptr, nullptr, cursor, segment.maxDoc());
    }
    return count;
  }
  auto* scorer = supplier->resolve(pool, supplier->makePlanContext(
      Query::Demand::fromLeadCost(INT64_MAX)))->build(pool);
  while (scorer && scorer->next() != PostingsReader::END) count++;
  return count;
}

void queryBench(benchmark::State& state, FieldSpec spec, int perMille,
                int lead, int mode, std::optional<Arm> arm) {
  luxir::test::TestReadScope reads;
  auto& index = indexFor(spec, mode);
  auto bounds = predicateFor(index.data, spec.date, perMille);
  int64_t expected = expectedCount(index.data, bounds, lead);
  if (run(index, bounds, lead, arm) != expected) {
    state.SkipWithError("numeric predicate differs from generated data");
    return;
  }
  for (auto _ : state) benchmark::DoNotOptimize(run(index, bounds, lead, arm));
  SkipStatsScope stats;
  if (run(index, bounds, lead, arm) != expected) {
    state.SkipWithError("numeric predicate differs after timed iterations");
    return;
  }
  state.counters["terms"] = (double)SkipStats::numericPredicatePostingsTerms;
  state.counters["result"] = (double)expected;
  state.counters["docs"] = (double)index.data.values.size();
  struct Counter { Arm arm; const char* name; int64_t count; };
  const Counter counters[] = {
    {Arm::POINTS, "pts", SkipStats::numericPredicatePointsArms},
    {Arm::COMPLEMENT, "cmp", SkipStats::numericPredicateComplementArms},
    {Arm::POSTINGS, "post", SkipStats::numericPredicatePostingsArms},
    {Arm::SPARSE_VERIFY, "sv", SkipStats::numericPredicateSparseVerifyArms},
    {Arm::ZONE_MAP, "zone", SkipStats::numericPredicateZoneArms},
    {Arm::SCAN, "scan", SkipStats::numericPredicateScanArms},
  };
  for (const auto& counter : counters) {
    state.counters[counter.name] = (double)counter.count;
    if (arm && (counter.arm == *arm ? counter.count == 0 : counter.count != 0)) {
      state.SkipWithError("planner did not build the requested numeric arm");
    }
  }
}

void ingestBench(benchmark::State& state, FieldSpec spec, int mode) {
  luxir::test::TestReadScope reads;
  const auto& data = corpus(spec); // Generation and node/schema setup are untimed.
  double seconds = 0;
  uint64_t bytes = 0;
  for (auto _ : state) {
    NumericIndex index(spec, mode);
    double elapsed = index.ingest();
    state.SetIterationTime(elapsed);
    seconds += elapsed;
    bytes = index.bytes();
  }
  state.counters["ns_doc"] = seconds * 1e9 / ((double)state.iterations() * data.values.size());
  state.counters["bytes_doc"] = (double)bytes / data.values.size();
  state.counters["docs"] = (double)data.values.size();
}

void registerQuery(FieldSpec spec, int perMille, int lead, int mode, std::optional<Arm> arm) {
  const char* armName = arm == Arm::POINTS ? "points" : arm == Arm::COMPLEMENT ? "complement"
      : arm == Arm::SPARSE_VERIFY ? (mode == 2 ? "verify_match" : "verify")
      : arm == Arm::ZONE_MAP ? "zone" : arm == Arm::SCAN ? "scan" : "postings";
  std::string shape = spec.name();
  if (spec.date) shape += perMille == 0 ? "/eq" : fmt::format("/r{}", perMille == 1 ? "01"
      : perMille == 10 ? "1" : perMille == 100 ? "10" : "50");
  auto name = fmt::format("BM_Numeric{}/{}/{}/{}", arm == std::nullopt ? "Mode" : "Forced",
      shape, LEADS[(size_t)lead], arm == std::nullopt ? MODES[(size_t)mode] : armName);
  benchmark::RegisterBenchmark(name.c_str(), [=](benchmark::State& state) {
    queryBench(state, spec, perMille, lead, mode, arm);
  })->UseRealTime()->Unit(benchmark::kMicrosecond);
}

[[maybe_unused]] bool registered = [] {
  // Register the format-work gate first, independently runnable by its name.
  for (Arm arm : {Arm::POINTS, Arm::SPARSE_VERIFY}) {
    registerQuery({false, true, 500}, 0, 1, 1, arm);
  }
  // A fixed 100-doc lead makes the verify-side planning budget visible.
  for (int mode = 0; mode < 3; mode++) registerQuery({true, true, 0}, 500, 3, mode, std::nullopt);
  for (Arm arm : {Arm::POINTS, Arm::COMPLEMENT, Arm::SPARSE_VERIFY, Arm::SCAN}) {
    registerQuery({true, true, 0}, 500, 3, 1, arm);
  }
  // Shapes the sweep below leaves out: rare flags, whose blocks are runs, runs
  // that straddle blocks, the complement, documents without a value, COUNT.
  for (FieldSpec spec : {FieldSpec{false, true, 1}, FieldSpec{false, true, 5},
                         FieldSpec{false, true, 999},
                         FieldSpec{false, false, 500, false, 300},
                         FieldSpec{false, false, 500, false, 40},
                         FieldSpec{false, true, 500, false, 0, true},
                         FieldSpec{false, true, 500, false, 0, false, 10},
                         FieldSpec{false, true, 1, false, 0, false, 10},
                         FieldSpec{false, true, 500, false, 0, false, 97}}) {
    for (int lead = 0; lead < 3; lead++) {
      for (int mode = 0; mode < 3; mode++) registerQuery(spec, 0, lead, mode, std::nullopt);
    }
    for (int mode : {0, 2}) registerQuery(spec, 0, COUNT, mode, std::nullopt);
  }
  for (int density : {10, 500}) {
    for (int mode : {0, 2}) registerQuery({false, true, density}, 0, COUNT, mode, std::nullopt);
  }
  // A flag that leads the conjunction, and one that follows it.
  for (int density : {10, 50, 100, 200, 500, 900}) {
    for (bool shuffled : {true, false}) {
      for (int lead : {L50, L90}) {
        FieldSpec spec{false, shuffled, density};
        for (int mode : {0, 2}) registerQuery(spec, 0, lead, mode, std::nullopt);
        for (Arm arm : {Arm::POSTINGS, Arm::ZONE_MAP}) registerQuery(spec, 0, lead, 2, arm);
      }
    }
  }
  // Sparse leads, under which a flag is either checked or filled.
  for (int density : {100, 500, 900}) {
    for (int run : {-1, 0, 300, 40}) {
      for (int lead : {L01, L05, 1, L2, 2}) {
        FieldSpec spec{false, run < 0, density, false, std::max(run, 0)};
        bool swept = (run <= 0 || density == 500) && (lead == 1 || lead == 2);
        if (swept) continue;
        for (int mode : {0, 2}) registerQuery(spec, 0, lead, mode, std::nullopt);
        for (Arm arm : {Arm::SPARSE_VERIFY, Arm::ZONE_MAP}) registerQuery(spec, 0, lead, 2, arm);
      }
    }
  }
  for (bool date : {false, true}) {
    for (int layout = 0; layout < (date ? 3 : 2); layout++) {
      bool shuffled = layout == 0;
      for (int density : {10, 100, 500, 900}) {
        if (date && density != 10) continue;
        FieldSpec spec{date, shuffled, date ? 0 : density, layout == 2};
        for (int perMille : {0, 1, 10, 100, 500}) {
          if (!date && perMille != 0) continue;
          for (int lead = 0; lead < 3; lead++) {
            for (int mode = 0; mode < 3; mode++) {
              registerQuery(spec, perMille, lead, mode, std::nullopt);
            }
            for (Arm arm : {Arm::POINTS, Arm::SPARSE_VERIFY, Arm::POSTINGS, Arm::COMPLEMENT,
                            Arm::ZONE_MAP, Arm::SCAN}) {
              if (arm == Arm::POSTINGS && perMille != 0) continue;
              if (arm == Arm::ZONE_MAP && shuffled && date) continue;
              if (arm == Arm::COMPLEMENT && (date ? !spec.sorted : density != 900)) continue;
              if (!date && shuffled && density == 500 && lead == 1
                  && (arm == Arm::POINTS || arm == Arm::SPARSE_VERIFY)) continue;
              registerQuery(spec, perMille, lead, arm == Arm::POSTINGS ? 2 : 1, arm);
            }
            if (perMille == 0) registerQuery(spec, perMille, lead, 2, Arm::SPARSE_VERIFY);
          }
        }
        for (int mode = 0; mode < 3; mode++) {
          auto name = fmt::format("BM_NumericIngest/{}/{}", spec.name(), MODES[(size_t)mode]);
          benchmark::RegisterBenchmark(name.c_str(), [=](benchmark::State& state) {
            ingestBench(state, spec, mode);
          })->UseManualTime()->Unit(benchmark::kMillisecond);
        }
      }
    }
  }
  return true;
}();

} // namespace
