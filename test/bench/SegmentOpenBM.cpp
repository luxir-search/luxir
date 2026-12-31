// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/TestReadScope.h"
#include "test/BenchmarkReadIndex.h"
#include "test/PhrasePositionProbe.h"
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string>
#include <system_error>
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif

#include "bench/luxir_bench.h"
#include "luxir/LuxirConfig.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/index/CommitSnapshot.h"
#include "luxir/index/CommitSnapshotRegistry.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/ConstantScoreQuery.h"
#include "luxir/query/MinScoreQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/ReaderManager.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/QueryBuild.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// Counts the complete caller-thread loop, including scope cleanup outside the manual timer.
class InstructionCounter {
  int fd = -1;
public:
  InstructionCounter() {
#ifdef __linux__
    perf_event_attr attr{};
    attr.size = sizeof(attr);
    attr.type = PERF_TYPE_HARDWARE;
    attr.config = PERF_COUNT_HW_INSTRUCTIONS;
    attr.disabled = 1;
    attr.exclude_kernel = 1;
    attr.exclude_hv = 1;
    fd = (int)syscall(SYS_perf_event_open, &attr, 0, -1, -1, 0);
    if (fd >= 0 && ioctl(fd, PERF_EVENT_IOC_ENABLE, 0) != 0) { ::close(fd); fd = -1; }
#endif
  }
  ~InstructionCounter() { if (fd >= 0) ::close(fd); }
  uint64_t sample() const {
    uint64_t count = 0;
#ifdef __linux__
    if (fd >= 0 && ::read(fd, &count, sizeof(count)) != (ssize_t)sizeof(count)) return 0;
#endif
    return count;
  }
  void finish(benchmark::State& state) {
#ifdef __linux__
    if (fd < 0) return;
    ioctl(fd, PERF_EVENT_IOC_DISABLE, 0);
    uint64_t count = 0;
    if (::read(fd, &count, sizeof(count)) == (ssize_t)sizeof(count)) {
      state.counters["instructions/request"] = benchmark::Counter((double)count, benchmark::Counter::kAvgIterations);
    }
#endif
  }
};

// Separate diagnostic cells: samples include the small user-space cost of the counter reads.
class InstructionPhases {
  InstructionCounter& counter;
  uint64_t previous = 0;
  uint64_t totals[3] = {};
public:
  explicit InstructionPhases(InstructionCounter& counter) : counter(counter) {}
  void begin() { previous = counter.sample(); }
  void finishPhase(int phase) {
    uint64_t now = counter.sample();
    totals[phase] += now - previous;
    previous = now;
  }
  void finish(benchmark::State& state) {
    const char* names[] = {"instructions/setup", "instructions/lookup", "instructions/destruction"};
    for (int i = 0; i < 3; ++i) state.counters[names[i]] = benchmark::Counter(
        (double)totals[i], benchmark::Counter::kAvgIterations);
  }
};

void addSegments(CollectionHelper& helper, int segments, int docsPerSegment, int fields,
                 bool nested = false, int id = 0, std::string_view prefix = "needle") {
  for (int seg = 0; seg < segments; ++seg) {
    CollectionHelper::UpdateBuilder update;
    for (int doc = 0; doc < docsPerSegment; ++doc, ++id) {
      auto number = std::to_string(id);
      auto text = std::string(prefix) + " term" + number;
      std::string json = "{\"id\":\"" + number + '"';
      for (int field = 0; field < fields; ++field) {
        json += ",\"field" + std::to_string(field);
        if (field % 2 == 0) json += "_w\":\"" + text + '"';
        else json += "_i\":" + number;
      }
      if (nested) json += ",\"child_nested\":[{\"text_w\":\"" + text + "\",\"value_i\":" + number + "}]";
      json += '}';
      bool parsed = false;
      update.addRaw([&](auto& map, auto& arena) { parsed = api::read_json(map, json, arena); });
      ASSERT_TRUE(parsed);
    }
    auto result = helper.submit(update.commit());
    ASSERT_TRUE(result.success) << result.error_message;
    ASSERT_EQ(0, result.total_errors);
  }
}

void BM_SegmentOpen(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  int segments = (int)state.range(0);
  int fields = (int)state.range(1);
  bool nested = state.range(2) != 0;
  bool fs = state.range(3) != 0;
  int docsPerSegment = unit_tests ? 2 : 32;

  LuxirConfig config;
  config.index.merge_factor = segments + 1;
  if (fs) {
    config.store.backend = "fs";
    config.store.data_dir = "/tmp/luxir-segment-open-XXXXXX";
    ASSERT_NE(nullptr, ::mkdtemp(config.store.data_dir.data()));
  }
  auto cleanup = scope_guard([&] {
    if (fs) {
      std::error_code error;
      std::filesystem::remove_all(config.store.data_dir, error);
      EXPECT_FALSE(error) << error.message();
    }
  });
  LuxirNode node(config);
  CollectionHelper helper(node);
  ASSERT_NO_FATAL_FAILURE(addSegments(helper, segments, docsPerSegment, fields, nested));
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  ASSERT_EQ((size_t)segments, snapshot.openCores.size());
  snapshot.openCores.clear();

  for (auto _ : state) {
    BenchTimer timer(state);
    auto reader = std::make_shared<IndexReader>(writer->dir, snapshot);
    timer.stop();
    benchmark::DoNotOptimize(reader);
    if (unit_tests && nested) {
      EXPECT_EQ(segments * docsPerSegment, reader->view("child_nested")->liveDocs());
    }
  }
}

void BM_ReaderReopen(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  int segments = (int)state.range(0);
  int docsPerSegment = unit_tests ? 2 : 32;
  LuxirConfig config;
  config.index.merge_factor = segments + 2;
  LuxirNode node(config);
  CollectionHelper helper(node);
  ASSERT_NO_FATAL_FAILURE(addSegments(helper, segments, docsPerSegment, 8));
  auto writer = helper.getIndexWriter();
  auto previous = writer->snapshots.readers.getReader();
  ASSERT_EQ((size_t)segments, previous->segments().size());
  ASSERT_NO_FATAL_FAILURE(addSegments(helper, 1, 1, 8, false, segments * docsPerSegment));
  auto snapshot = writer->snapshots.snapshot();
  ASSERT_EQ((size_t)segments + 1, snapshot->openCores.size());
  ASSERT_TRUE(snapshot->openCores.back().expired());

  for (auto _ : state) {
    BenchTimer timer(state);
    auto reader = std::make_shared<IndexReader>(writer->dir, *snapshot, previous.get());
    timer.stop();
    benchmark::DoNotOptimize(reader);
    if (unit_tests) {
      ASSERT_EQ((size_t)segments + 1, reader->segments().size());
      for (int i = 0; i < segments; ++i) {
        EXPECT_EQ(previous->segments()[i].segmentCoreShared(), reader->segments()[i].segmentCoreShared());
      }
    }
  }
}

template<bool Phases>
void BM_TermsEnumConstruct(benchmark::State& state) {
  luxir::test::TestReadScope reads;
  int docs = unit_tests ? 256 : 131072;
  LuxirNode node;
  CollectionHelper helper(node);
  ASSERT_NO_FATAL_FAILURE(addSegments(helper, 1, docs, 1));
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex benchmarkReads(*writer);
  auto reader = benchmarkReads.reader();
  auto checkWarm = scope_guard([&] { if (!benchmarkReads.stayedWarm()) state.SkipWithError("cache fetched during warm measurement"); });
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments().front().postingsReader();
  auto* field = postings.fieldInfo("field0_w");
  ASSERT_NE(nullptr, field);

  MemPool pool;
  InstructionCounter instructions;
  InstructionPhases phases(instructions);
#ifndef NDEBUG
  auto ledgers = benchmarkReads.ledgerCreations();
#endif
  for (auto _ : state) {
    if constexpr (Phases) phases.begin();
    {
      BenchmarkReadRequest readRequest;
      MemPool::ScopeGuard rewind(pool);
      if constexpr (Phases) phases.finishPhase(0);
      BenchTimer timer(state);
      TermsEnum terms(pool, postings, *field);
      if (!terms.seek("needle")) {
        timer.stop();
        state.SkipWithError("Missing term 'needle'");
        FAIL() << "Missing term 'needle'";
      }
      auto postingsState = terms.postingsState();
      benchmark::DoNotOptimize(postingsState);
      timer.stop();
      if (unit_tests) {
        EXPECT_EQ(docs, postingsState.docFreq);
      }
      if constexpr (Phases) phases.finishPhase(1);
    }
    if constexpr (Phases) phases.finishPhase(2);
  }
  instructions.finish(state);
  if constexpr (Phases) phases.finish(state);
#ifndef NDEBUG
  state.counters["ledgers/request"] = benchmark::Counter(
      (double)(benchmarkReads.ledgerCreations() - ledgers), benchmark::Counter::kAvgIterations);
#endif
}

template<bool Staged, int Mode, bool Phases = false>
void BM_ExactTermRead(benchmark::State& state) {
  TestReadScope reads;
  LuxirNode node;
  CollectionHelper helper(node);
  ASSERT_NO_FATAL_FAILURE(addSegments(helper, 1, unit_tests ? 256 : 131072, 1));
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex benchmarkReads(*writer);
  auto reader = benchmarkReads.reader();
  auto checkWarm = scope_guard([&] { if (!benchmarkReads.stayedWarm()) state.SkipWithError("cache fetched during warm measurement"); });
  auto& postings = reader->segments().front().postingsReader();
  auto* field = postings.fieldInfo("field0_w");
  bool cached = !ReadAdvice::isDirect(*postings.core().getFile(field->terms()->location.filenum()));
  MemPool pool;
  InstructionCounter instructions;
  InstructionPhases phases(instructions);
#ifndef NDEBUG
  auto ledgers = benchmarkReads.ledgerCreations();
#endif
  for (auto _ : state) {
    if constexpr (Phases) phases.begin();
    {
      BenchmarkReadRequest request;
      MemPool::ScopeGuard rewind(pool);
      if constexpr (Phases) phases.finishPhase(0);
      BenchTimer timer(state);
      auto run = [&](auto&& lookup) {
        auto first = lookup(Mode == 1 ? "needle!" : "needle");
        if constexpr (Mode == 1) {
          benchmark::DoNotOptimize(first);
          if (unit_tests) { EXPECT_FALSE(first); }
        } else {
          benchmark::DoNotOptimize(first);
          if (unit_tests) { ASSERT_TRUE(first); }
          if constexpr (Mode == 2) {
            auto second = lookup("term123");
            if (unit_tests) { ASSERT_TRUE(second); }
            bool match = matchesAdjacentFirstPositions(*first, *second);
            benchmark::DoNotOptimize(match);
            if (unit_tests) { EXPECT_TRUE(match); }
          }
        }
      };
      if (Staged && cached) {
        TermFactsCache cache(pool, *reader);
        auto& cachedField = *cache.getCachedFieldInfo("field0_w");
        run([&](std::string_view term) -> std::optional<TermsEnum::PostingsState> {
          auto* facts = cache.getCachedTerminfo(cachedField, term, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
          if (!facts) return std::nullopt;
          return *facts->statsState(0);
        });
      } else {
        TermsEnum terms(pool, postings, *field);
        run([&](std::string_view term) -> std::optional<TermsEnum::PostingsState> {
          if (!terms.seek(term)) return std::nullopt;
          return terms.postingsState();
        });
      }
      timer.stop();
      if constexpr (Phases) phases.finishPhase(1);
    }
    if constexpr (Phases) phases.finishPhase(2);
  }
  instructions.finish(state);
  if constexpr (Phases) phases.finish(state);
#ifndef NDEBUG
  state.counters["ledgers/request"] = benchmark::Counter(
      (double)(benchmarkReads.ledgerCreations() - ledgers), benchmark::Counter::kAvgIterations);
#endif
}

// Times weight/pool cleanup; instruction counts also include read-scope cleanup.
void BM_ExactWeight(benchmark::State& state, int mode) {
  TestReadScope reads;
  int docsPerSegment = unit_tests ? 128 : 4096;
  CollectionHelper helper(std::format("bench_exact_v2_s2_d{}", docsPerSegment));
  if (!helper.indexMatchesShape(std::vector<int32_t>(2, docsPerSegment))) {
    setBenchmarkSnapshotSchema(helper.collection());
    ASSERT_NO_FATAL_FAILURE(addSegments(helper, 2, docsPerSegment, 3, false, 0, "needle neighbor"));
  }
  auto writer = helper.getIndexWriter();
  BenchmarkReadIndex benchmarkReads(*writer);
  auto reader = benchmarkReads.reader();
  auto checkWarm = scope_guard([&] { if (!benchmarkReads.stayedWarm()) state.SkipWithError("cache fetched during warm measurement"); });
  TermQuery term("field0_w", "needle");
  std::string_view words[] = {"needle", "neighbor"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("field0_w", words, positions);
  NumericPredicateQuery first("field1_i", 0, docsPerSegment - 1);
  Query* termClauses[] = {&term};
  Query* phraseClauses[] = {&phrase};
  Query* filters[] = {&first};
  BooleanQuery filteredTerm(termClauses, {}, {}, filters), filteredPhrase(phraseClauses, {}, {}, filters);
  std::string_view fields[] = {"field0_w", "field2_w"};
  float weights[] = {1, 1};
  CombinedFieldQuery::Term terms[] = {{0, "needle"}, {1, "needle"}};
  CombinedFieldQuery combined(fields, weights, terms);
  Query* queries[] = {&term, &term, &phrase, &filteredTerm, &filteredPhrase, &combined, &combined};
  int flags = mode == 1 || mode == 6 ? 0 : Query::NEED_SCORES;
  InstructionCounter instructions;
  for (auto _ : state) {
    BenchmarkReadRequest request;
    BenchTimer timer(state);
    {
      MemPool pool;
      Query::Context context(pool, *reader);
      auto& query = *queries[mode];
      query.validateLogical(context.planningContext());
      auto* weight = context.createRootWeight(query, flags);
      for (auto& segment : reader->segments()) {
        auto* scorer = weight->createScorer(pool, segment);
        if (scorer && scorer->next() != PostingsReader::END && flags) benchmark::DoNotOptimize(scorer->score());
      }
      benchmark::DoNotOptimize(weight);
    }
    timer.stop();
  }
  instructions.finish(state);
}

BENCHMARK_CAPTURE(BM_ExactWeight, term_score, 0)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, term_filter, 1)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, phrase_score, 2)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, term_pruned, 3)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, phrase_pruned, 4)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, combined_score, 5)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactWeight, combined_filter, 6)->UseManualTime();

void BM_NestedWeight(benchmark::State& state, int shape) {
  int segments = (int)state.range(0);
  int wrappers = shape == 0 ? (int)state.range(1) : 0;
  constexpr int rows = 8;
  constexpr int width = 32;
  CollectionHelper helper(std::format("bench_nested_weight_s{}", segments));
  if (!helper.indexMatchesShape(std::vector<int32_t>(segments, rows))) {
    setBenchmarkSnapshotSchema(helper.collection());
    std::string terms = "aaa needle live bridge zzz";
    for (int term = 0; term < width; ++term) terms += std::format(" term{}", term);
    for (int segment = 0; segment < segments; ++segment) {
      auto body = terms;
      if (segment % 3 != 2) body += " fencea";
      if (segment % 3 != 1) body += " fenceb";
      std::vector<Doc> docs;
      for (int row = 0; row < rows; ++row)
        docs.push_back(flatdoc("id", std::format("{}:{}", segment, row), "body_w", body));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }
  BenchmarkReadIndex images(*helper.getIndexWriter());
  auto reader = images.reader();
  ASSERT_EQ((size_t)segments, reader->segments().size());
  MemPool queryPool;
  TermQuery needle("body_w", "needle"), live("body_w", "live"), bridge("body_w", "bridge");
  TermQuery a("body_w", "fencea"), b("body_w", "fenceb");
  Query* root = &needle;
  std::vector<std::string> words;
  std::vector<Query*> terms, alternatives;
  Query* options[] = {nullptr, &bridge};
  Query* required[] = {&a};
  Query* outer[] = {nullptr, &live};
  words.reserve(width);
  for (int i = 0; i < width; ++i) words.push_back(std::format("term{}", i));
  for (auto& word : words) terms.push_back(queryPool.make<TermQuery>("body_w", word));
  if (shape == 0) {
    for (int i = 0; i < wrappers; ++i) {
      if (i % 2) root = queryPool.make<MinScoreQuery>(root, 0.5f);
      else root = queryPool.make<ConstantScoreQuery>(root, 1.0f);
    }
  } else if (shape == 1) {
    for (auto* term : terms) {
      auto pair = queryPool.make_span<Query*>(2);
      pair[0] = &needle;
      pair[1] = term;
      alternatives.push_back(queryPool.make<BooleanQuery>(pair, std::span<Query*>(), std::span<Query*>(), std::span<Query*>()));
    }
    root = queryPool.make<BooleanQuery>(std::span<Query*>(), std::span(alternatives),
                                        std::span<Query*>(), std::span<Query*>());
  } else {
    terms.push_back(&b);
    auto* child = queryPool.make<BooleanQuery>(std::span(terms), std::span<Query*>(),
                                               std::span<Query*>(), std::span<Query*>());
    options[0] = child;
    auto* inner = queryPool.make<BooleanQuery>(std::span(required), std::span(options),
                                               std::span<Query*>(), std::span<Query*>(), 1);
    outer[0] = inner;
    root = queryPool.make<BooleanQuery>(std::span<Query*>(), std::span(outer),
                                        std::span<Query*>(), std::span<Query*>());
  }
  auto build = [&](Query::Context& context) {
    return context.createRootWeight(*root, Query::NEED_SCORES);
  };
  {
    BenchmarkReadRequest request;
    MemPool pool;
    Query::Context context(pool, *reader);
    root->validateLogical(context.planningContext());
    for (std::string phase : {"first", "subsequent"}) {
      SkipStatsScope stats;
      auto* weight = build(context);
      ASSERT_FALSE(weight->provenEmpty(reader->segments().front()));
      state.counters[phase + "_catalog_visits"] = SkipStats::catalogVisits;
      state.counters[phase + "_retained_words"] = SkipStats::segmentMaskWords;
      state.counters[phase + "_proof_memo_entries"] = SkipStats::proofMemoEntries;
      state.counters[phase + "_proof_frames"] = SkipStats::proofFrames;
    }
    if (!benchmarkReadMode().empty()) {
      auto* scope = currentReadScope();
      ASSERT_NE(nullptr, scope);
      const char* headroom = std::getenv("LUXIR_BENCH_HEADROOM");
      std::string_view expected = !images.engine() ? "none"
          : headroom && std::string_view(headroom) == "0" ? "recorded" : "headroom";
      ASSERT_EQ(expected, scope->protection());
    }
  }
  InstructionCounter instructions;
  uint64_t first = 0, subsequent = 0;
  for (auto _ : state) {
    BenchmarkReadRequest request;
    MemPool pool;
    Query::Context context(pool, *reader);
    root->validateLogical(context.planningContext());
    BenchTimer timer(state);
    uint64_t start = instructions.sample();
    benchmark::DoNotOptimize(build(context));
    uint64_t between = instructions.sample();
    benchmark::DoNotOptimize(build(context));
    subsequent += instructions.sample() - between;
    first += between - start;
    timer.stop();
  }
  instructions.finish(state);
  state.counters["first_instructions"] = benchmark::Counter((double)first, benchmark::Counter::kAvgIterations);
  state.counters["subsequent_instructions"] = benchmark::Counter((double)subsequent, benchmark::Counter::kAvgIterations);
  if (!images.stayedWarm()) state.SkipWithError("cache fetched during nested weight measurement");
}

BENCHMARK_CAPTURE(BM_NestedWeight, wrappers, 0)->ArgsProduct({{1, 10, 96}, {0, 1, 8, 64}})->UseManualTime();
BENCHMARK_CAPTURE(BM_NestedWeight, optional_compounds, 1)->Arg(1)->Arg(10)->Arg(96)->UseManualTime();
BENCHMARK_CAPTURE(BM_NestedWeight, incomparable_masks, 2)->Arg(1)->Arg(10)->Arg(96)->UseManualTime();

void BM_ForwardedRequest(benchmark::State& state) {
  int wrappers = (int)state.range(0);
  int docs = unit_tests ? 128 : 4096;
  CollectionHelper helper(std::format("bench_forwarded_request_d{}", docs));
  int32_t shape[] = {docs};
  if (!helper.indexMatchesShape(shape)) {
    setBenchmarkSnapshotSchema(helper.collection());
    ASSERT_NO_FATAL_FAILURE(addSegments(helper, 1, docs, 3, false, 0, "needle"));
  }
  BenchmarkReadIndex images(*helper.getIndexWriter());
  auto request = [&] {
    auto req = localReq(helper.getSearchEngine());
    req->reader = images.reader();
    api::Query query = qb::match(req->mr, "field0_w", "needle");
    for (int i = 0; i < wrappers; ++i) query = qb::constantScore(req->mr, query, 1.0f);
    req->topDocs().getScores().fields({"_score_"}).limit(5).rawQuery() = query;
    req->execute(-2);
    return req;
  };
  {
    auto probe = request();
    ASSERT_TRUE(probe->ok()) << probe->errorMsg();
    ASSERT_NE(nullptr, probe->docList());
    ASSERT_GT(probe->docList()->row_count, 0);
  }
  InstructionCounter instructions;
  bool failed = false;
  for (auto _ : state) {
    BenchTimer timer(state);
    auto req = request();
    failed |= !req->ok();
    benchmark::DoNotOptimize(req->docList());
  }
  instructions.finish(state);
  if (failed || !images.stayedWarm()) state.SkipWithError("forwarded request failed or fetched source bytes");
}

BENCHMARK(BM_ForwardedRequest)->Arg(0)->Arg(1)->Arg(8)->Arg(64)->UseManualTime();

void BM_ExactRequest(benchmark::State& state, int mode) {
  TestReadScope reads;
  int segments = mode == 4 ? 10 : 2;
  int docsPerSegment = unit_tests ? 128 : 4096;
  CollectionHelper helper(std::format("bench_exact_v2_s{}_d{}", segments, docsPerSegment));
  if (!helper.indexMatchesShape(std::vector<int32_t>(segments, docsPerSegment))) {
    setBenchmarkSnapshotSchema(helper.collection());
    ASSERT_NO_FATAL_FAILURE(addSegments(helper, segments, docsPerSegment, 3, false, 0, "needle neighbor"));
  }
  BenchmarkReadIndex benchmarkReads(*helper.getIndexWriter());
  ASSERT_EQ((size_t)segments, benchmarkReads.reader()->segments().size());
  InstructionCounter instructions;
  for (auto _ : state) {
    BenchTimer timer(state);
    {
      auto request = localReq(helper.getSearchEngine());
      request->reader = benchmarkReads.reader();
      if (mode == 3) request->topDocs("term").matchQuery("field0_w", "needle").fields({"id", "_score_"}).limit(5).getScores();
      else if (mode == 0 || mode == 2) request->topDocs("term").matchQuery("field0_w", "needle").fields({"_score_"}).limit(5).getScores();
      if (mode == 1 || mode == 2 || mode == 4) request->topDocs("phrase").phraseTerms("field0_w", {"needle", "neighbor"})
          .fields({"_score_"}).limit(5).getScores();
      if (mode == 4) {
        auto& mr = request->mr;
        auto& top = request->topDocs("and").fields({"_score_"}).limit(5).getScores();
        top.rawQuery() = qb::boolean(mr, {qb::match(mr, "field0_w", "needle"),
                                        qb::match(mr, "field0_w", "neighbor")});
      }
      if (mode == 5) {
        auto& mr = request->mr;
        auto word = [&](std::string_view text) {
          return qb::boolean(mr, {}, {qb::match(mr, "field0_w", text), qb::match(mr, "field2_w", text)});
        };
        auto& top = request->topDocs("and_fields").fields({"_score_"}).limit(5).getScores();
        top.rawQuery() = qb::boolean(mr, {word("needle"), word("neighbor")});
      }
      if (mode == 6) request->topDocs("term").simpleQuery("needle", {"field0_w"}).fields({"_score_"}).limit(5).getScores();
      if (mode == 7) {
        auto& top = request->topDocs("and_fields").simpleQuery("needle neighbor", {"field0_w", "field2_w"})
            .fields({"_score_"}).limit(5).getScores();
        std::get<api::SimpleQuery>(top.rawQuery().kind).operator_ = api::Match_::Operator::AND;
      }
      request->execute(-2);
      if (!request->ok()) {
        state.SkipWithError(request->errorMsg());
        break;
      }
    }
    timer.stop();
  }
  instructions.finish(state);
  if (!benchmarkReads.stayedWarm()) state.SkipWithError("cache fetched during warm measurement");
}

BENCHMARK_CAPTURE(BM_ExactRequest, term, 0)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, term_id, 3)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, phrase, 1)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, two_top_docs, 2)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, phrase_and_10, 4)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, and_fields, 5)->UseManualTime();
// The simple_query form of a cell above; the difference is its parse.
BENCHMARK_CAPTURE(BM_ExactRequest, simple_term, 6)->UseManualTime();
BENCHMARK_CAPTURE(BM_ExactRequest, simple_and_fields, 7)->UseManualTime();

BENCHMARK(BM_SegmentOpen)
    ->ArgNames({"segments", "fields", "nested", "fs"})
    ->ArgsProduct({{1, 16, 64}, {8, 64}, {0, 1}, {0, 1}})
    ->UseManualTime();
BENCHMARK(BM_ReaderReopen)->ArgName("segments")->Arg(16)->Arg(64)->UseManualTime();
BENCHMARK_TEMPLATE(BM_TermsEnumConstruct, false)->Name("BM_TermsEnumConstruct")->UseManualTime();
BENCHMARK_TEMPLATE(BM_TermsEnumConstruct, true)->Name("BM_ReadInstructionPhases/construct")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 0)->Name("BM_ExactTermRead/whole_hit")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 0)->Name("BM_ExactTermRead/resolver_hit")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 1)->Name("BM_ExactTermRead/whole_miss")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 1)->Name("BM_ExactTermRead/resolver_miss")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 2)->Name("BM_ExactTermRead/whole_phrase")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 2)->Name("BM_ExactTermRead/resolver_phrase")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 0, true)->Name("BM_ReadInstructionPhases/whole_hit")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 0, true)->Name("BM_ReadInstructionPhases/resolver_hit")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 1, true)->Name("BM_ReadInstructionPhases/whole_miss")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 1, true)->Name("BM_ReadInstructionPhases/resolver_miss")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, false, 2, true)->Name("BM_ReadInstructionPhases/whole_phrase")->UseManualTime();
BENCHMARK_TEMPLATE(BM_ExactTermRead, true, 2, true)->Name("BM_ReadInstructionPhases/resolver_phrase")->UseManualTime();

} // namespace
