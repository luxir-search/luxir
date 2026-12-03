// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <latch>
#include <span>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "bench/ThreadPerf.h"
#include "luxir/store/RAMReadSource.h"
#include "test/ReadSources.h"
#include "luxir/index/OrdColWriter.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/Signal.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/util/random.h"
#include "test/BenchmarkReadIndex.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"

using namespace luxir;
using namespace luxir::test;

#ifdef __linux__
template<class Request>
static void runThreaded(benchmark::State& state, const BenchmarkReadIndex& index,
                        const Request& request, unsigned threads, bool withReclaimer) {
  constexpr uint64_t chunk = 64 * 1024;
  auto engine = index.engine();
  auto shared = engine && !engine->stats().headroom;
  ReadScope hot(ReadRole::OPERATION, {});
  std::shared_ptr<CountingReadSource> source;
  std::unique_ptr<CachedInputFile> churn;
  if (withReclaimer) {
    if (shared) {
      index.protectHot(hot);
    } else {
      // A separate cache supplies background reclaim in mmap and headroom.
      // Reclaim on an enrolled headroom cache would switch that arm to recording.
      cache::CacheOptions options;
      options.headroom = false;
      options.reclaimReserveBytes = 0;
      engine = std::make_shared<cache::RangeCache>(options);
    }
    auto bytes = std::make_shared<char[]>(chunk);
    source = std::make_shared<CountingReadSource>(
        std::make_shared<RAMReadSource>(bytes, chunk, ReadIdentity{"bench", "threaded", "victim", "1"}));
    churn = std::make_unique<CachedInputFile>(engine, source, nullptr);
  }
  auto passes = engine ? engine->stats().passes : 0;
  auto discarded = engine ? engine->stats().discardedChunks : 0;
  struct alignas(64) Sample {
    PerfCounts::Sample perf;
    bool ok = true;
  };
  std::array<Sample, 32> samples{};
  std::atomic<bool> done = false;
  std::latch start(threads + (unsigned)withReclaimer + 1);
  std::thread reclaimer;
  if (withReclaimer) reclaimer = std::thread([&] {
    auto range = ReadPart::wholeFile(*churn, PartKind::CONTROL).whole();
    start.arrive_and_wait();
    do {
      { ReadScope scope(ReadRole::OPERATION, {}); scope.pin(range); }
      engine->reclaim(chunk, true);
    } while (!done.load(std::memory_order_relaxed));
  });
  auto work = (uint64_t)state.max_iterations;
  std::vector<std::thread> workers;
  for (unsigned thread = 0; thread < threads; ++thread) {
    workers.emplace_back([&, thread] {
      PerfCounts counts;
      start.arrive_and_wait();
      bool active = counts.start();
      for (uint64_t i = 0; i < work; ++i) {
        auto req = request(index.reader());
        if (!req->ok()) samples[thread].ok = false;
        benchmark::DoNotOptimize(req->docList());
      }
      if (active) samples[thread].perf = counts.stop();
    });
  }
  auto begin = std::chrono::steady_clock::now();
  start.arrive_and_wait();
  for (auto& worker : workers) worker.join();
  auto elapsed = std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
  done.store(true, std::memory_order_relaxed);
  if (reclaimer.joinable()) reclaimer.join();
  double cycles = 0, instructions = 0;
  for (unsigned t = 0; t < threads; ++t) {
    auto& sample = samples[t];
    if (!sample.ok || !sample.perf.running) {
      state.SkipWithError(sample.ok ? "hardware counters unavailable" : "threaded request failed");
      return;
    }
    cycles += sample.perf.cycles * sample.perf.scale();
    instructions += sample.perf.instructions * sample.perf.scale();
    state.counters[std::format("cycles_t{}", t)] = sample.perf.cycles * sample.perf.scale() / work;
    state.counters[std::format("instructions_t{}", t)] = sample.perf.instructions * sample.perf.scale() / work;
  }
  uint64_t excluded = shared && withReclaimer ? source->snapshot().ops : 0;
  if (!index.stayedWarm(excluded)) {
    state.SkipWithError("source read from a hot page");
    return;
  }
  for (auto _ : state) state.SetIterationTime(elapsed / work);
  state.counters["cycles"] = cycles / (work * threads);
  state.counters["instructions"] = instructions / (work * threads);
  state.counters["requests_per_second"] = work * threads / elapsed;
  if (withReclaimer) {
    state.counters["passes"] = engine->stats().passes - passes;
    state.counters["discarded"] = engine->stats().discardedChunks - discarded;
  }
}
#endif

// Field-retrieval micro-benchmarks over the shared bench index:
//
//   BM_FieldLoad   - a top-100 page retrieval with a fixed, cheap query.
//                    The "none" variant (no fields) is the control: subtract
//                    it to isolate field-loading cost.  ROWS vs COLUMNS
//                    measures the scatter pass on top of the same loaders.
//
//   BM_JsonRender  - renderSearchResponseBody over an already-built
//                    response (built once, outside the timing loop): the
//                    columns->rows transpose vs the rows passthrough.

static constexpr int32_t benchDocs = 10'000'000;
static constexpr const char* shape = "9555";  // 9 segments, 555 docs per segment

static const std::vector<std::string> FIELDS_NONE = {};
static const std::vector<std::string> FIELDS_INT = {"u10k_i"};
static const std::vector<std::string> FIELDS_STR = {"med_u10k_s"};
static const std::vector<std::string> FIELDS_MIXED = {"id", "u10k_i", "short_u10k_s", "med_u10k_s"};

// Build or reuse the standard bench index; returns whether it was reused.
static bool setupIndex(CollectionHelper& helper, int64_t& nDocs) {
  nDocs = luxir::unit_tests ? LuxirTest::scaleTestWork(200) : benchDocs;
  std::vector<int32_t> docsPerSeg;
  CollectionHelper::calcSegSizes(nDocs, 10, shape, docsPerSeg);
  bool reuse = helper.indexMatchesShape(docsPerSeg);
  if (!reuse) buildBenchIndex(helper, nDocs, docsPerSeg);
  return reuse;
}

// Fixed page query.  At full scale short_u10k_s:"0" matches ~nDocs/10k docs
// (~1k), so collection stays cheap relative to loading; the tiny unit-test
// corpus needs the lower-cardinality field to match anything at all.
static const char* pageQueryField() {
  return luxir::unit_tests ? "short_u10_s" : "short_u10k_s";
}

// Order-sensitive value hash over both carriers of a DocList (columns and
// docs), for the per-iteration determinism assert.
static int64_t fingerprintDocList(const luxir::api::DocList& dl) {
  int64_t h = dl.row_count;
  for (const auto& [name, col] : dl.columns) {
    h = h * 31 + java_string_hashcode(name);
    if (const auto* c = std::get_if<luxir::api::ColStr>(&col.kind)) {
      for (size_t i = 0; i < c->v.size(); i++)
        if (c->v[i] != c->missing_val) h = h * 31 + java_string_hashcode(c->v[i]);
    } else if (const auto* c = std::get_if<luxir::api::ColInt>(&col.kind)) {
      for (size_t i = 0; i < c->v.size(); i++)
        if (c->v[i] != c->missing_val) h = h * 31 + c->v[i];
    }
  }
  for (const auto& row : dl.docs) {
    for (const auto& [name, val] : row.fields) {
      h = h * 31 + java_string_hashcode(name);
      if (const auto* s = std::get_if<std::string_view>(&val->kind)) {
        h = h * 31 + java_string_hashcode(*s);
      } else if (const auto* i = std::get_if<int64_t>(&val->kind)) {
        h = h * 31 + *i;
      }
    }
  }
  return h;
}

static void BM_FieldLoad(benchmark::State& state, const std::vector<std::string>& fields,
                         luxir::api::DocFormat format) {
  CollectionHelper helper;
  int64_t nDocs = 0;
  bool reuseIndex = setupIndex(helper, nDocs);
  BenchmarkReadIndex index(*helper.getIndexWriter());

  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->collection("main");
    req->topDocs("q")
        .matchQuery(pageQueryField(), "0")
        .fields(std::span<const std::string>(fields))
        .documentFormat(format)
        .limit(100);
    req->execute(false);
    return req;
  };

  auto direct = request(helper.getIndexWriter()->snapshots.readers.getReader());
  ASSERT_OK(direct);
  ASSERT_NE(direct->docList("q"), nullptr);
  int64_t fp = fingerprintDocList(*direct->docList("q"));
  for (auto _ : state) {
    auto req = request(index.reader());
    ASSERT_OK(req);
    const auto* dl = req->docList("q");
    ASSERT_NE(dl, nullptr);
    int64_t ret = fingerprintDocList(*dl);
    benchmark::DoNotOptimize(ret);
    ASSERT_EQ(fp, ret);
  }

  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
  state.counters["fp"] = fp;
  state.counters["reused"] = reuseIndex;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

// Separate corpus: the standard root benchmark index stays reusable. Each
// root has eight small children, or one root has a 4096-row family. The root
// twins retain comparable payloads as multi-valued fields without objects.
enum class NestedSelection { WHOLE, FIELD, DEEP, OWNER, FLAT };

static void BM_NestedFieldLoad(benchmark::State& state, NestedSelection selection,
                                luxir::api::DocFormat format) {
  int children = (int)state.range(0);
  bool large = children > 8;
  int roots = large ? 1 : (luxir::unit_tests ? LuxirTest::scaleTestWork(100) : 1000);
  CollectionHelper helper("retrieval_nested");
  helper.clear();
  SchemaBuilder schema;
  auto& notes = schema.field("notes_w");
  notes.type = api::FieldDef::FieldClass::TEXT;
  notes.multi = api::FieldDef::MultiMode::ARRAY;
  notes.stored = true;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder input;
  for (int root = 0; root < roots; root++) {
    std::string items, colors, texts, materials;
    for (int child = 0; child < children; child++) {
      auto color = "color" + std::to_string(child);
      auto material = "material" + std::to_string(child);
      std::string text = "a stored item description " + std::to_string(child);
      if (child) { items += ','; colors += ','; texts += ','; materials += ','; }
      items += "{\"color_s\":\"" + color + "\",\"text_w\":\"" + text
          + "\",\"parts_nested\":[{\"material_s\":\"" + material + "\"}]}";
      colors += "\"" + color + "\"";
      texts += "\"" + text + "\"";
      materials += "\"" + material + "\"";
    }
    std::string json = "{\"id\":\"" + std::to_string(root) + "\",\"items_nested\":[" + items
        + "],\"colors_ss\":[" + colors + "],\"notes_w\":[" + texts + "],\"materials_ss\":[" + materials + "]}";
    input.addRaw([&](auto& doc, auto& arena) { ASSERT_TRUE(api::read_json(doc, json, arena)); });
  }
  input.commit();
  ASSERT_TRUE(helper.submit(input).success);
  std::vector<std::string> fields;
  switch (selection) {
    case NestedSelection::WHOLE: fields = {"items_nested"}; break;
    case NestedSelection::FIELD: fields = {"items_nested.color_s"}; break;
    case NestedSelection::DEEP: fields = {"items_nested.parts_nested.material_s"}; break;
    case NestedSelection::OWNER: fields = {"color_s", "/id"}; break;
    case NestedSelection::FLAT: fields = {"colors_ss", "notes_w", "materials_ss"}; break;
  }
  // One response batch holds at most 256 rows.
  int limit = large ? (selection == NestedSelection::OWNER ? 256 : 1) : 100;
  std::optional<BenchmarkReadIndex> benchmarkReads;
  if (selection == NestedSelection::OWNER && !benchmarkReadMode().empty()) {
    benchmarkReads.emplace(*helper.getIndexWriter());
  }
  int64_t fp = -1;
  for (auto _ : state) {
    auto req = localReq(helper.getSearchEngine());
    if (benchmarkReads) req->reader = benchmarkReads->reader();
    auto& op = req->collection("retrieval_nested").topDocs("q").allQuery()
        .fields(std::span<const std::string>(fields)).documentFormat(format).limit(limit).batchSize(limit);
    if (selection == NestedSelection::OWNER) op.rawOp().domain.emplace().to = "items_nested";
    req->execute(false);
    ASSERT_OK(req);
    const auto* docs = req->docList("q");
    ASSERT_NE(nullptr, docs);
    ASSERT_EQ(std::min(limit, selection == NestedSelection::OWNER ? roots * children : roots), docs->row_count);
    auto value = fingerprintDocList(*docs);
    benchmark::DoNotOptimize(docs);
    if (fp != -1) { ASSERT_EQ(fp, value); }
    fp = value;
  }
  if (benchmarkReads && !benchmarkReads->stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
  state.counters["fp"] = fp;
  state.counters["children"] = children;
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

static void BM_IdPage(benchmark::State& state, int hits, int suffixBytes, bool clustered = false, bool directColumn = false,
                      bool residual = false, bool forcePoints = false,
                      unsigned threads = 0, bool reclaim = false) {
  CollectionHelper helper("retrieval_scattered");
  helper.clear();
  std::vector<Doc> docs;
  std::vector<std::string> expected;
  SplitMix64 rng(42);
  constexpr int blockSize = Postings::TERMS_BLOCK_SIZE;
  for (int i = 0; i < 3200; ++i) {
    // The numeric prefix determines ordinals even with an incompressible suffix.
    int key = residual && i % 4 < 2 ? i ^ 1 : i;
    auto id = std::format("id-{:05}", key);
    for (int left = suffixBytes; left > 0; left -= 16) {
      id += std::format("{:016x}", rng()).substr(0, std::min(left, 16));
    }
    int block = i / blockSize;
    bool hit = clustered ? block % 10 == 4 && i % blockSize < 10
                         : i % blockSize == 0 && block % (100 / hits) == 4 % (100 / hits);
    if (hit) expected.push_back(id);
    docs.push_back(flatdoc("id", id, "body_w", hit ? "needle" : "filler"));
  }
  {
    using Settings = OrdColWriterSettings;
    auto previous = Settings::setFormatOverrideForTests(
        directColumn ? Settings::FormatOverride::DIRECT
                     : residual ? Settings::FormatOverride::PREDICTED : Settings::FormatOverride::AUTO);
    auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  BenchmarkReadIndex index(*helper.getIndexWriter());
  ASSERT_EQ(1u, index.reader()->segments().size());
  const auto& idField = *index.reader()->segments().front().postingsReader().fieldInfo("id");
  ASSERT_EQ(directColumn ? field_parts::OrdMode::DIRECT : field_parts::OrdMode::PREDICTED,
            idField.ordColumn()->mode);
  if (!directColumn) {
    ASSERT_EQ(residual, idField.ordColumn()->valuesBytes != 0);
  }
  state.counters["ordinal_width"] = directColumn ? OrdColumnFormat::width(idField.indexedTotals().numTerms) : 0;
  auto dictionaryBytes = idField.terms()->dictionaryBytes + idField.termBlockOffsets().bytes;
  ASSERT_EQ(100, idField.termBlockCount());
  if (!suffixBytes) { ASSERT_LE(dictionaryBytes, 64 * 1024u); }
  if (suffixBytes == 24) { ASSERT_GT(dictionaryBytes, 64 * 1024u); ASSERT_LE(dictionaryBytes, 128 * 1024u); }
  if (suffixBytes == 56) { ASSERT_GT(dictionaryBytes, 128 * 1024u); ASSERT_LE(dictionaryBytes, 256 * 1024u); }
  if (suffixBytes == 96) { ASSERT_GT(dictionaryBytes, 256 * 1024u); }
  state.counters["id_dictionary_bytes"] = dictionaryBytes;
  state.counters["hit_blocks"] = clustered ? 10 : hits;
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->testForceOrdinalPoints = forcePoints;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(helper.getIndexWriter()->snapshots.readers.getReader());
  ASSERT_OK(direct);
  ASSERT_EQ((size_t)hits, expected.size());
  auto directIds = std::get<api::ColStr>(direct->docList()->columns.at("id").kind).v;
  ASSERT_TRUE(std::ranges::equal(expected, directIds));
  auto check = request(index.reader());
  ASSERT_OK(check);
  auto ids = std::get<api::ColStr>(check->docList()->columns.at("id").kind).v;
  ASSERT_TRUE(std::ranges::equal(directIds, ids));
#ifdef __linux__
  if (threads) {
    runThreaded(state, index, request, threads, reclaim);
    return;
  }
#endif
  for (auto _ : state) {
    auto req = request(index.reader());
    benchmark::DoNotOptimize(req->docList());
  }
  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
}

static void BM_ScatteredIds(benchmark::State& state) {
  BM_IdPage(state, 10, 0);
}
LUXIR_BENCHMARK(BM_ScatteredIds);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered10_large, 10, 96);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_small, 100, 0);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_medium128, 100, 24);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_medium256, 100, 56);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, scattered100_large, 100, 96);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, clustered100_small, 100, 0, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct10_large, 10, 96, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct100_small, 100, 0, false, true);
LUXIR_BENCHMARK_CAPTURE(BM_IdPage, direct100_large, 100, 96, false, true);

static void BM_OrdinalPoints(benchmark::State& state, bool direct, bool force) {
  BM_IdPage(state, 100, 0, false, direct, !direct, force);
}
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_whole, true, false);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, direct_points, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_whole, false, false);
LUXIR_BENCHMARK_CAPTURE(BM_OrdinalPoints, residual_points, false, true);

static bool indexLargeOrdinals(CollectionHelper& helper, bool predicted, int hits, bool clustered) {
  constexpr int docsCount = 270'000;
  using Settings = OrdColWriterSettings;
  auto previous = Settings::setFormatOverrideForTests(predicted ? Settings::FormatOverride::PREDICTED
                                                                 : Settings::FormatOverride::DIRECT);
  auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
  std::vector<Doc> docs;
  docs.reserve(docsCount);
  for (int i = 0; i < docsCount; ++i) {
    int key = predicted ? (int)((uint64_t)i * 7919 % docsCount) : i;
    auto value = std::to_string(key);
    bool hit = clustered ? i < hits : i % (docsCount / hits) == 0;
    docs.push_back(flatdoc("id", value, "value_s", value, "body_w", hit ? "needle" : "filler"));
  }
  return helper.indexAll(docs, UpdateMessage::COMMIT).success;
}

static void BM_OrdinalHotCover(benchmark::State& state, bool predicted, bool clustered) {
  int hits = (int)state.range(0);
  CollectionHelper helper("retrieval_hot_cover");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  ASSERT_TRUE(indexLargeOrdinals(helper, predicted, hits, clustered));
  BenchmarkReadIndex index(*writer, benchmarkReadMode(), 4096);
  ASSERT_EQ(1u, index.reader()->segments().size());
  auto& postings = index.reader()->segments().front().postingsReader();
  const auto& col = *postings.fieldInfo("id")->ordColumn();
  ASSERT_EQ(predicted ? field_parts::OrdMode::PREDICTED : field_parts::OrdMode::DIRECT, col.mode);
  ASSERT_GT(col.valuesBytes, 512u * 1024);
  state.counters["value_bytes"] = col.valuesBytes;
  auto request = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({"id"}).limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  auto hot = request(index.reader());
  ASSERT_OK(direct);
  ASSERT_OK(hot);
  ASSERT_EQ(hits, hot->docList()->row_count);
  ASSERT_EQ(fingerprintDocList(*direct->docList()), fingerprintDocList(*hot->docList()));
  for (auto _ : state) {
    auto req = request(index.reader());
    benchmark::DoNotOptimize(req->docList());
  }
  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
}
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_clustered, false, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, direct_scattered, false, false)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_clustered, true, true)->Arg(10)->Arg(100)->UseRealTime();
TUNING_BENCHMARK_CAPTURE(BM_OrdinalHotCover, predicted_scattered, true, false)->Arg(10)->Arg(100)->UseRealTime();

// Keep the last physical chunk of a large ordinal column cold. All ten hits
// use early points, so the cover is the only read that would visit the hole.
static void BM_OrdinalLateHole(benchmark::State& state) {
  CollectionHelper helper("retrieval_ordinal_late_hole");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->perInverterRamBytes = 512ULL << 20;
  {
    using Settings = OrdColWriterSettings;
    auto previous = Settings::setFormatOverrideForTests(Settings::FormatOverride::DIRECT);
    auto restore = scope_guard([&] { Settings::setFormatOverrideForTests(previous); });
    std::vector<Doc> docs;
    for (int i = 0; i < 270'000; ++i) {
      docs.push_back(flatdoc("id", std::to_string(i), "value_s", std::to_string(i),
                             "body_w", i < 1000 && i % 100 == 0 ? "needle" : "filler"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto direct = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, direct->segments().size());
  auto& postings = direct->segments().front().postingsReader();
  constexpr uint64_t chunk = 4096;
  const char* field = "id";
  auto values = postings.fieldInfo(field)->ordColumn()->values();
  auto catalog = postings.core().catalogRange();
  if (values.location.filenum() == Postings::PRIMARY_FILE &&
      (values.end().offset() + kReadViewSlack - 1) / chunk >= catalog.offset / chunk) {
    field = "value_s";
    values = postings.fieldInfo(field)->ordColumn()->values();
  }
  ASSERT_TRUE(values.location.filenum() != Postings::PRIMARY_FILE ||
              (values.end().offset() + kReadViewSlack - 1) / chunk < catalog.offset / chunk);
  ASSERT_GT(values.bytes, 512u * 1024);
  auto columnFile = Postings::getIndexFileName(postings.core().segmentName(), values.location.filenum());
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto memory = std::make_shared<StorageMemory>();
  cache::CacheOptions options;
  options.chunkBytes = chunk;
  options.capacityBytes = 128ULL << 20;
  options.reclaimReserveBytes = 0;
  options.headroom = false;
  options.mergeAmplification = 1.0;
  auto cache = std::make_shared<CacheStorage>(options, memory);
  CacheDirectory directory(std::shared_ptr<Directory>(writer, &writer->dir), cache);
  auto cached = std::make_shared<IndexReader>(directory, snapshot);
  auto& core = cached->segments().front().segmentCore();
  auto* file = core.getFile(values.location.filenum());
  uint64_t hole = (std::min<uint64_t>(file->size(), values.end().offset() + kReadViewSlack) - 1) / chunk * chunk;
  {
    ReadScope warm(ReadRole::OPERATION, {});
    for (const auto& entry : snapshot.files) {
      auto input = directory.openFile(entry.name, {.size = entry.size});
      if (entry.name != columnFile) {
        warm.pin(ReadPart::wholeFile(*input, PartKind::CONTROL).whole());
      } else {
        warm.pin(ReadPart(*input, 0, hole - kReadViewSlack, PartKind::CONTROL).whole());
        auto right = std::min(entry.size, hole + chunk);
        warm.pin(ReadPart(*input, right, entry.size - right, PartKind::CONTROL).whole());
        ASSERT_FALSE(warm.tryPin(ReadPart(*input, hole, 1, PartKind::CONTROL).whole()));
      }
    }
  }
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields({field}).limit(10).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto oracle = request(direct);
  ASSERT_OK(oracle);
  auto ids = [&](auto& req) { return std::get<api::ColStr>(req->docList()->columns.at(field).kind).v; };
  ASSERT_EQ(10u, ids(oracle).size());
  auto before = cache->engine()->stats();
  int misses = 0;
  {
    Signal::listen("ordinalCoverMiss", [&](void* input, void*, void*) -> void* {
      if (input == file) ++misses;
      return nullptr;
    });
    auto clear = scope_guard([] { Signal::unlisten("ordinalCoverMiss"); });
    auto sample = request(cached);
    ASSERT_OK(sample);
    ASSERT_TRUE(std::ranges::equal(ids(oracle), ids(sample)));
  }
  state.counters["cover_misses"] = misses;
  state.counters["cover_chunks"] = (hole - values.location.offset() / chunk * chunk) / chunk + 1;
  for (auto _ : state) {
    auto req = request(cached);
    benchmark::DoNotOptimize(req->docList());
  }
  auto after = cache->engine()->stats();
  ASSERT_EQ(before.fetches, after.fetches);
  ASSERT_EQ(before.rescues, after.rescues);
}
TUNING_BENCHMARK(BM_OrdinalLateHole)->UseRealTime();

static void BM_StoredPage(benchmark::State& state, int segments, bool scattered,
                          bool withId = false, bool withSecond = false,
                          unsigned threads = 0, bool reclaim = false) {
  CollectionHelper helper("retrieval_stored");
  helper.clear();
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(segments + 2);
  SchemaBuilder schema;
  for (const char* name : {"text", "other"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.index = api::FieldDef::IndexMode::NONE;
    field.stored = true;
  }
  schema.set(helper.collection());

  SplitMix64 rng(42);
  constexpr int hits = 10;
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 2560 / segments; ++doc) {
      bool hit = scattered ? doc % 256 == 128 : doc < hits / segments;
      std::string value;
      for (int i = 0; i < 8; ++i) std::format_to(std::back_inserter(value), "{:016x}", rng());
      auto row = flatdoc("id", std::format("{:02}-{:04}", segment, doc),
                         "body_w", hit ? "needle" : "filler", "text", value);
      if (withSecond) row.emplace_back("other", std::move(value));
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  BenchmarkReadIndex index(*writer);
  ASSERT_EQ((size_t)segments, index.reader()->segments().size());
  uint64_t directories = 0;
  for (const auto& segment : index.reader()->segments()) {
    const auto& part = *segment.postingsReader().fieldInfo(Postings::STORED_DEFAULT_RESOURCE)->stored();
    directories += part.firstDocs.bytes + part.chunkOffsets.bytes;
  }
  state.counters["directory_bytes"] = directories;
  state.counters["hit_chunks"] = scattered ? hits : segments;
  std::vector<std::string> fields{"text"};
  if (withId) fields.push_back("id");
  if (withSecond) fields.push_back("other");
  auto request = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs().matchQuery("body_w", "needle").fields(std::span<const std::string>(fields))
        .limit(hits).documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto direct = request(writer->snapshots.readers.getReader());
  auto check = request(index.reader());
  ASSERT_OK(direct);
  ASSERT_OK(check);
  ASSERT_EQ(hits, check->docList()->row_count);
  ASSERT_EQ(fingerprintDocList(*direct->docList()), fingerprintDocList(*check->docList()));
#ifdef __linux__
  if (threads) {
    runThreaded(state, index, request, threads, reclaim);
    return;
  }
#endif
  for (auto _ : state) {
    auto req = request(index.reader());
    benchmark::DoNotOptimize(req->docList());
  }
  if (!index.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
}

LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, clustered1, 1, false);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, scattered1, 1, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, clustered10, 10, false);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, scattered10, 10, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, id_text, 1, true, true);
LUXIR_BENCHMARK_CAPTURE(BM_StoredPage, two_fields, 1, true, false, true);

#ifdef __linux__
static void BM_ThreadedRetrieval(benchmark::State& state, const char* cell, bool reclaim) {
  unsigned threads = (unsigned)state.range(0);
  if (std::string_view(cell) == "ids") {
    BM_IdPage(state, 100, 96, false, false, false, false, threads, reclaim);
  } else {
    BM_StoredPage(state, 1, true, false, std::string_view(cell) == "two_fields", threads, reclaim);
  }
}
#define THREADED_CELL(name, cell, reclaim) \
  TUNING_BENCHMARK_CAPTURE(BM_ThreadedRetrieval, name, cell, reclaim) \
      ->Arg(1)->Arg(8)->Arg(32)->Iterations(1000)->UseManualTime()
THREADED_CELL(scattered1, "scattered1", false);
THREADED_CELL(two_fields, "two_fields", false);
THREADED_CELL(ids, "ids", false);
THREADED_CELL(scattered1_reclaim, "scattered1", true);
THREADED_CELL(two_fields_reclaim, "two_fields", true);
THREADED_CELL(ids_reclaim, "ids", true);
#undef THREADED_CELL
#endif

// JSON render corpus: its own tiny collection (one full response batch) so
// the shared bench index is never touched.  One string column followed by
// alternating int/float/double columns makes per-cell column-type branches
// unpredictable - the case that punishes re-dispatching the column variant
// for every cell instead of once per column.
static const std::vector<std::string> FIELDS_MIXED7 = {"id", "a_i", "a_f", "a_d",
                                                       "b_i", "b_f", "b_d"};
// id-sized strings only: per-value fixed costs (key prefix, quoting, short
// escape scans) with almost no payload bytes.
static const std::vector<std::string> FIELDS_ID = {"id"};

// Render an already-built response repeatedly; the request handle stays in
// the caller's scope so the response arena outlives the loop.
// bytes_per_second reports render throughput.
static void renderLoop(benchmark::State& state, const luxir::api::SearchResponse& proto) {
  int64_t fp = -1;
  for (auto _ : state) {
    std::string line = renderSearchResponseBody(proto);
    int64_t ret = (int64_t)line.size();
    benchmark::DoNotOptimize(line.data());
    if (fp != -1) {
      ASSERT_EQ(fp, ret);
    }
    fp = ret;
  }
  state.counters["bytes"] = fp;
  state.SetBytesProcessed(state.iterations() * fp);
  state.counters["rate"] = benchmark::Counter(state.iterations(), benchmark::Counter::kIsRate);
}

static void BM_JsonRender(benchmark::State& state, const std::vector<std::string>& fields,
                          luxir::api::DocFormat format) {
  CollectionHelper helper("jsonbm");
  helper.clear();  // idempotent across variants and repeated --bench runs
  std::vector<Doc> corpus;
  SplitMix64 r(42);
  for (int i = 0; i < 100; i++) {
    corpus.push_back(flatdoc("id", "doc" + std::to_string(i),
                             "a_i", r.rint(1'000'000),
                             "a_f", (float)r.rint(1'000'000) / 100.0f,
                             "a_d", (double)r.rint(1'000'000'000) / 1000.0,
                             "b_i", r.rint(1'000'000),
                             "b_f", (float)r.rint(1'000'000) / 100.0f,
                             "b_d", (double)r.rint(1'000'000'000) / 1000.0));
  }
  helper.indexAll(corpus, UpdateMessage::COMMIT);

  auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
  req->collection("jsonbm");
  req->topDocs("q")
      .allQuery()
      .fields(std::span<const std::string>(fields))
      .documentFormat(format)
      .limit(100);
  req->execute(false);
  ASSERT_NE(req->docList("q"), nullptr);
  ASSERT_EQ(100, req->docList("q")->row_count);
  renderLoop(state, req->responses[0]->proto);
}

// Really big strings: megabyte-scale stored text bodies, the case where the
// per-byte string-escape loop is the whole cost.  Mostly clean prose with
// newlines (escaped) and the occasional quote, so the escape path is
// exercised at a realistic density rather than being dead code.
static std::string makeBody(SplitMix64& r, size_t targetBytes) {
  static constexpr const char* words[] = {
      "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dogs",
      "search", "engine", "column", "stored", "field", "chunk", "postings"};
  std::string s;
  s.reserve(targetBytes + 16);
  int wordsInLine = 0;
  while (s.size() < targetBytes) {
    s += words[r.rint(std::size(words))];
    if (r.rint(97) == 0) s += '"';
    if (++wordsInLine >= 12) {
      s += '\n';
      wordsInLine = 0;
    } else {
      s += ' ';
    }
  }
  return s;
}

static void BM_JsonRenderBody(benchmark::State& state, luxir::api::DocFormat format) {
  size_t bodyBytes = luxir::unit_tests ? 32 * 1024 : 1024 * 1024;
  CollectionHelper helper("jsonbm_body");
  helper.clear();
  std::vector<Doc> corpus;
  SplitMix64 r(7);
  for (int i = 0; i < 10; i++) {
    corpus.push_back(flatdoc("id", "doc" + std::to_string(i),
                             "body_t", makeBody(r, bodyBytes)));
  }
  helper.indexAll(corpus, UpdateMessage::COMMIT);

  auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
  req->collection("jsonbm_body");
  req->topDocs("q")
      .allQuery()
      .fields({"id", "body_t"})
      .documentFormat(format)
      .limit(10);
  req->execute(false);
  ASSERT_NE(req->docList("q"), nullptr);
  ASSERT_EQ(10, req->docList("q")->row_count);
  renderLoop(state, req->responses[0]->proto);
}

static constexpr auto ROWS = luxir::api::DocFormat::ROWS;
static constexpr auto COLS = luxir::api::DocFormat::COLUMNS;

LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, none, FIELDS_NONE, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, int_cols, FIELDS_INT, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, int_rows, FIELDS_INT, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, str_cols, FIELDS_STR, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, str_rows, FIELDS_STR, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, mixed4_cols, FIELDS_MIXED, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_FieldLoad, mixed4_rows, FIELDS_MIXED, ROWS);

LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, whole_rows, NestedSelection::WHOLE, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, whole_cols, NestedSelection::WHOLE, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, field_rows, NestedSelection::FIELD, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, field_cols, NestedSelection::FIELD, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, deep_rows, NestedSelection::DEEP, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, deep_cols, NestedSelection::DEEP, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, owner_rows, NestedSelection::OWNER, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, owner_cols, NestedSelection::OWNER, COLS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, flat_rows, NestedSelection::FLAT, ROWS)->Arg(8)->Arg(4096);
LUXIR_BENCHMARK_CAPTURE(BM_NestedFieldLoad, flat_cols, NestedSelection::FLAT, COLS)->Arg(8)->Arg(4096);

LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, mixed7_cols, FIELDS_MIXED7, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, mixed7_rows, FIELDS_MIXED7, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, ids_cols, FIELDS_ID, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRender, ids_rows, FIELDS_ID, ROWS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRenderBody, body_cols, COLS);
LUXIR_BENCHMARK_CAPTURE(BM_JsonRenderBody, body_rows, ROWS);
