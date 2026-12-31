// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Cold kNN requests over a fresh range cache per iteration, fed by a counting
// source behind a delayed source (LUXIR_BENCH_DELAY_US, LUXIR_BENCH_DELAY_CONCURRENCY and
// LUXIR_BENCH_DELAY_MB_PER_S, as BM_ColdRequest). Every answer, cold and warm, must match the RAM image.
//
// Counters cover the request after the reader is open: calls/ops/bytes reach the
// source, source_rounds counts cache submissions that issued source calls,
// pinned_peak is the request's recorded pin peak and warm_calls are source calls
// of a repeat on the same cache, whose median time is warm_ms. Request bytes split
// into overlay_bytes (IVF overlay files), vcol_bytes (the vector column's values)
// and other_bytes.
// open_bytes and open_vcol_bytes are what opening the reader fetched.
// LUXIR_BENCH_KNN_DOCS / _DIMS size each segment (50000 x 128; unit tests use
// 1200 x 16; ivf_deletes_small caps it at 5000, under the vector count that
// gives a segment its minimum lists), LUXIR_BENCH_KNN_CAP caps the cache (default ample) and
// LUXIR_BENCH_KNN_CHUNK sets its chunk size (default 64 KiB). LUXIR_BENCH_KNN_GAP
// sets the cache's merge gap in bytes (cache.merge-gap-bytes, default 0).
// LUXIR_BENCH_KNN_REFINE sets the kNN's refine_candidates (default 0, the engine's choice).

#include "bench/luxir_bench.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <numeric>

namespace luxir::test {
namespace {

constexpr const char* vectorField = "vec_v";
constexpr const char* body = "body_w";
constexpr const char* number = "number_i";

enum class Shape { IVF_RABITQ, IVF_PQ, IVF_DELETES, IVF_DELETES_SMALL, IVF_FILTERED, FLAT_SMALL, HYBRID, RETURN_VECTOR };
enum class Corpus { RABITQ, PQ, DELETES, DELETES_SMALL, FLAT };

Corpus corpusOf(Shape shape) {
  switch (shape) {
    case Shape::IVF_PQ: return Corpus::PQ;
    case Shape::IVF_DELETES: return Corpus::DELETES;
    case Shape::IVF_DELETES_SMALL: return Corpus::DELETES_SMALL;
    case Shape::FLAT_SMALL: return Corpus::FLAT;
    default: return Corpus::RABITQ;
  }
}

std::string_view env(const char* key, std::string_view fallback = {}) {
  const char* value = std::getenv(key);
  return value ? std::string_view(value) : fallback;
}

uint32_t envNumber(const char* key, std::string_view fallback) {
  auto value = env(key, fallback);
  uint32_t parsed = 0;
  auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), parsed);
  if (error != std::errc() || end != value.data() + value.size()) throw std::invalid_argument(key);
  return parsed;
}

void require(bool condition, std::string_view message) {
  if (!condition) throw std::runtime_error(std::string(message));
}

// One DelayingReadSource serves every file, so latency and the concurrency limit
// apply across the source. With neither latency nor a bandwidth limit, reads hit the RAM image inline.
struct Dispatch {
  class Mux final : public ReadSource {
    std::map<uint64_t, std::shared_ptr<ReadSource>> files;
    uint64_t end = 0;
    ReadIdentity id;
  public:
    uint64_t add(const std::shared_ptr<ReadSource>& file) {
      uint64_t offset = end;
      files.emplace(offset, file);
      end += file->size() + 1; // Keep zero-length EOF ops inside their own file slot.
      return offset;
    }
    uint64_t size() const override { return end; }
    const ReadIdentity& identity() const override { return id; }
    Shape shape() const override { return {0, 0, UINT32_MAX}; }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
      auto op = ops.front(); // DelayingReadSource dispatches one op at a time.
      auto file = std::prev(files.upper_bound(op.offset));
      op.offset -= file->first;
      file->second->read(std::span(&op, 1), std::move(done));
    }
  };
  std::shared_ptr<Mux> mux = std::make_shared<Mux>();
  std::unique_ptr<DelayingReadSource> delayed;
  ReadDelay delay;
  std::atomic<uint64_t> calls = 0;
  explicit Dispatch(ReadDelay delay) : delay(delay) {}
};

class DispatchedFile final : public ReadSource {
  std::shared_ptr<ReadSource> file;
  std::shared_ptr<Dispatch> dispatch;
  uint64_t offset;
public:
  DispatchedFile(std::shared_ptr<ReadSource> file, std::shared_ptr<Dispatch> dispatch)
      : file(std::move(file)), dispatch(std::move(dispatch)), offset(this->dispatch->mux->add(this->file)) {}
  uint64_t size() const override { return file->size(); }
  const ReadIdentity& identity() const override { return file->identity(); }
  Shape shape() const override {
    auto shape = file->shape();
    if (dispatch->delayed) shape.concurrency = dispatch->delay.concurrency;
    return shape;
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    ++dispatch->calls;
    if (!dispatch->delayed) return file->read(ops, std::move(done));
    for (size_t i = 0; i < ops.size(); ++i) {
      try {
        auto op = ops[i];
        checkReadOp(op, size());
        op.offset += offset;
        dispatch->delayed->read(std::span(&op, 1), [done, i](size_t, std::exception_ptr error) { done(i, error); });
      } catch (...) { done(i, std::current_exception()); }
    }
  }
};

class CountedDirectory final : public DelegatingDirectory {
public:
  using Mark = std::map<std::string, CountingReadSource::Counts, std::less<>>;
  std::shared_ptr<Dispatch> dispatch;
  std::map<std::string, std::shared_ptr<CountingReadSource>, std::less<>> files;

  CountedDirectory(std::shared_ptr<Directory> inner, std::span<const FileDescriptor> inventory, ReadDelay delay)
      : DelegatingDirectory(std::move(inner)), dispatch(std::make_shared<Dispatch>(delay)) {
    for (const auto& entry : inventory) {
      auto file = delegate->openSource(entry.name, {.size = entry.size});
      require(file != nullptr, "missing source file " + entry.name);
      files.emplace(entry.name, std::make_shared<CountingReadSource>(
          std::make_shared<DispatchedFile>(std::move(file), dispatch)));
    }
    if (delay.slows()) dispatch->delayed = std::make_unique<DelayingReadSource>(dispatch->mux, delay);
  }
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto entry = files.find(name);
    if (entry == files.end()) return nullptr;
    require(!options.size || options.size == entry->second->size(), "source size changed");
    return entry->second;
  }
  Mark mark() const {
    Mark result;
    for (const auto& [name, file] : files) result.emplace(name, file->snapshot());
    return result;
  }
};

// Counts cache submissions that reached the source. On the inline request path the
// cache issues its source calls before submit returns, also under the delayed source.
class RoundCountingCore final : public cache::CacheCore {
  std::shared_ptr<cache::RangeCache> core;
  std::shared_ptr<Dispatch> dispatch;
public:
  std::atomic<uint64_t> sourceRounds = 0;
  RoundCountingCore(std::shared_ptr<cache::RangeCache> core, std::shared_ptr<Dispatch> dispatch)
      : core(std::move(core)), dispatch(std::move(dispatch)) {}
  cache::ScopeOwner* admit(const std::shared_ptr<cache::CacheCore>& self, ReadRole role,
                           const std::shared_ptr<PinAccount>& account) override {
    return core->admit(self, role, account);
  }
  std::shared_ptr<cache::FileState> open(const ReadIdentity& id, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    return core->open(id, size, std::move(source), std::move(account));
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<cache::Ledger> parent) override {
    return core->createLedger(role, std::move(account), std::move(parent));
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file,
                                ReadExtent extent, PartKind kind) override {
    return core->tryPin(ledger, file, extent, kind);
  }
  uint64_t dataCapacity() const noexcept override { return core->dataCapacity(); }
  uint64_t readThroughBytes(cache::FileState& file) const noexcept override { return core->readThroughBytes(file); }
  cache::SubmitResult submit(cache::Ledger& ledger, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, std::span<cache::CacheResult> results,
      RequestControl* caller, const ReadContextPtr& context) noexcept override {
    uint64_t before = dispatch->calls.load();
    auto result = core->submit(ledger, required, advisory, results, caller, context);
    sourceRounds += dispatch->calls.load() != before;
    return result;
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { core->adopt(parent, round); }
  void release(cache::Ledger& ledger) noexcept override { core->release(ledger); }
  void finishedReading(cache::FileState& file, ReadExtent extent) noexcept override { core->finishedReading(file, extent); }
};

class RoundDirectory final : public DelegatingDirectory {
  std::shared_ptr<cache::CacheCore> core;
  std::shared_ptr<AllocationAccount> account;
public:
  RoundDirectory(std::shared_ptr<Directory> inner, std::shared_ptr<cache::CacheCore> core,
                 std::shared_ptr<StorageMemory> memory)
      : DelegatingDirectory(std::move(inner)), core(std::move(core)),
        account(std::make_shared<StorageAllocationAccount>(std::move(memory))) {}
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    return source ? std::make_shared<InputFile>(core, std::move(source), account) : nullptr;
  }
  Capabilities capabilities() const override { return (delegate->capabilities() & ~MEMORY_MAPPED) | CACHED; }
};

struct Layout {
  int docs;  // Per segment.
  int dims;
};

Layout layout(Corpus corpus) {
  Layout result{unit_tests ? 1200 : (int)envNumber("LUXIR_BENCH_KNN_DOCS", "50000"),
                unit_tests ? 16 : (int)envNumber("LUXIR_BENCH_KNN_DIMS", "128")};
  if (corpus == Corpus::FLAT) result.docs /= 10; // Below the IVF floors: the segment scans its column.
  // Under segmentMinListMaxVectors: each segment probes its minimum lists.
  if (corpus == Corpus::DELETES_SMALL) result.docs = std::min(result.docs, 5000);
  return result;
}

std::vector<float> randomVector(uint64_t seed, int dims) {
  SplitMix64 rng(seed * 0x9e3779b97f4a7c15ULL + 1);
  std::vector<float> vector((size_t)dims);
  for (auto& value : vector) value = (float)((int64_t)rng.rint(2001) - 1000) / 1000.0f;
  return vector;
}

void buildCorpus(CollectionHelper& helper, Corpus corpus, int segments) {
  auto [docs, dims] = layout(corpus);
  SchemaBuilder schema;
  auto& vector = schema.field(vectorField);
  vector.type = api::FieldDef::FieldClass::VECTOR;
  vector.column = true;
  vector.dims = dims;
  vector.metric = api::VectorMetric::L2;
  vector.ann = corpus == Corpus::PQ ? (unit_tests ? pqAnn(8, 4, 4) : pqAnn()) : rabitqAnn(unit_tests ? 8 : 0);
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& numeric = schema.field(number);
  numeric.type = api::FieldDef::FieldClass::INT;
  numeric.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());
  helper.getIndexWriter()->setMergeFactor(segments + 2);

  SplitMix64 rng(7);
  std::vector<std::string> deletes;
  for (int segment = 0; segment < segments; ++segment) {
    for (int start = 0; start < docs; start += 512) {
      std::vector<Doc> batch;
      for (int doc = start; doc < std::min(start + 512, docs); ++doc) {
        auto id = std::format("s{:02}d{:06}", segment, doc);
        auto words = std::format("common t{} t{}", rng() % 10, rng() % 10);
        batch.push_back(flatdoc("id", id, vectorField, randomVector((uint64_t)segment << 32 | (uint64_t)doc, dims),
                                body, std::move(words), number, (int64_t)(rng() & 65535)));
        bool deleted = corpus == Corpus::DELETES || corpus == Corpus::DELETES_SMALL;
        if (deleted && doc % 5 == 0) deletes.push_back(std::move(id));
      }
      auto result = helper.indexAll(batch);
      require(result.success && !result.total_errors, result.error_message);
    }
    helper.commit();
  }
  if (corpus != Corpus::FLAT) {
    SearchOverridesGuard saved(VectorIndexBuilder::ivfPqMinTrainingVectors,
        VectorIndexBuilder::ivfRaBitQMinTrainingVectors, VectorIndexBuilder::ivfBuildThresholdScanCost);
    if (unit_tests) {
      VectorIndexBuilder::ivfPqMinTrainingVectors = VectorIndexBuilder::ivfRaBitQMinTrainingVectors = 16;
      VectorIndexBuilder::ivfBuildThresholdScanCost = 0;
    }
    helper.commit({std::string("vec.") + vectorField});
  }
  if (!deletes.empty()) {
    auto result = helper.deleteByIds(deletes);
    require(result.success && !result.total_errors, result.error_message);
    helper.commit();
  }
}

LocalReqHandle request(SearchEngine& engine, const std::shared_ptr<IndexReader>& reader, Shape shape, int dims) {
  auto req = localReq(engine);
  req->reader = reader;
  auto& top = req->topDocs();
  auto& mr = top.mr();
  top.limit(10).getScores().documentFormat(api::DocFormat::COLUMNS);
  if (shape == Shape::RETURN_VECTOR) top.fields({"id", vectorField});
  else top.fields({"id"});
  auto query = randomVector(UINT64_MAX, dims);
  auto knn = qb::knn(mr, vectorField, query, 10, 0, false, (int)envNumber("LUXIR_BENCH_KNN_REFINE", "0"));
  if (shape == Shape::HYBRID) top.rawQuery() = qb::boolean(mr, {}, {qb::match(mr, body, "t3"), knn}, {}, {}, 1);
  else top.rawQuery() = knn;
  if (shape == Shape::IVF_FILTERED) {
    top.filter(qb::range(mr, number, qb::valI64(mr, 0), nullptr, nullptr, qb::valI64(mr, 16384)));
  }
  return req;
}

struct Answer {
  std::vector<std::string> ids;
  std::vector<float> scores;
  std::vector<std::vector<float>> vectors;
  bool operator==(const Answer&) const = default;
};

Answer answer(const LocalReq& req, Shape shape) {
  require(req.ok(), req.errorCode() + " " + req.errorMsg());
  Answer result;
  for (const auto* response : req.responses) {
    auto* value = response->proto.ops.find("q");
    auto* list = value ? (**value).docList() : nullptr;
    if (!list || !list->row_count) continue;
    for (auto id : std::get<api::ColStr>(list->columns.at("id").kind).v) result.ids.emplace_back(id);
    for (auto score : std::get<api::ColFloat>(list->columns.at("_score_").kind).v) result.scores.push_back(score);
    if (shape != Shape::RETURN_VECTOR) continue;
    for (const auto& value : std::get<api::ColVector>(list->columns.at(vectorField).kind).v) {
      require((bool)value.f32, "returned vector is not float32");
      result.vectors.emplace_back(value.f32->v.begin(), value.f32->v.end());
    }
  }
  require(result.ids.size() == 10 && result.scores.size() == 10, "short kNN answer");
  require(shape != Shape::RETURN_VECTOR || result.vectors.size() == 10, "vectors missing from the answer");
  return result;
}

struct Extent {
  uint64_t offset;
  uint64_t bytes;
};

struct Sample {
  double seconds = 0, warmSeconds = 0;
  uint64_t calls = 0, ops = 0, bytes = 0, rounds = 0, pinned = 0, warmCalls = 0;
  uint64_t overlay = 0, column = 0, other = 0, openBytes = 0, openColumn = 0;
};

void coldKnn(benchmark::State& state, Shape shape, int segments) {
  ReadDelay delay;
  delay.latency = std::chrono::microseconds(envNumber("LUXIR_BENCH_DELAY_US", "0"));
  delay.bytesPerSecond = (uint64_t)envNumber("LUXIR_BENCH_DELAY_MB_PER_S", "0") * 1'000'000;
  delay.concurrency = envNumber("LUXIR_BENCH_DELAY_CONCURRENCY", "64");
  require(delay.concurrency > 0, "LUXIR_BENCH_DELAY_CONCURRENCY must be positive");
  auto corpus = corpusOf(shape);
  auto dims = layout(corpus).dims;

  LuxirNode node;
  CollectionHelper helper(node);
  buildCorpus(helper, corpus, segments);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto ram = std::make_shared<RAMDir>();
  uint64_t indexBytes = 0, overlayFileBytes = 0;
  auto isOverlay = [](std::string_view file) { return file.find(std::string("__vec.") + vectorField) != file.npos; };
  for (const auto& file : snapshot.files) {
    ram->copyFile(writer->dir, file.name);
    indexBytes += file.size;
    if (isOverlay(file.name)) overlayFileBytes += file.size;
  }
  auto direct = std::make_shared<IndexReader>(*ram, snapshot);
  require(direct->segments().size() == (size_t)segments, "fixture lost its segment layout");
  std::map<std::string, std::vector<Extent>, std::less<>> columns;  // Vector values by data file.
  uint64_t columnBytes = 0;
  {
    TestReadScope scope;
    for (auto& segment : direct->segments()) {
      bool ivf = segment.getAuxReader(std::string("vec.") + vectorField) != nullptr;
      require(ivf == (corpus != Corpus::FLAT), ivf ? "flat fixture built an overlay" : "IVF fixture has no overlay");
      const auto* values = segment.postingsReader().fieldInfo(vectorField)->bytesColumn();
      require(values != nullptr, "vector field has no column");
      auto file = Postings::getIndexFileName(segment.segmentCore().segmentName(), values->values.location.filenum());
      columns[file].push_back({values->values.location.offset(), values->values.bytes});
      columnBytes += values->values.bytes;
    }
  }
  auto& engine = helper.getSearchEngine();
  auto expected = [&] {
    auto control = request(engine, direct, shape, dims);
    control->execute(-2);
    return answer(*control, shape);
  }();

  cache::CacheOptions options;
  options.capacityBytes = env("LUXIR_BENCH_KNN_CAP").empty() ? 2 * indexBytes + (64ULL << 20)
                                                              : envNumber("LUXIR_BENCH_KNN_CAP", "");
  options.chunkBytes = envNumber("LUXIR_BENCH_KNN_CHUNK", "65536");
  options.mergeGapBytes = envNumber("LUXIR_BENCH_KNN_GAP", "0");
  options.headroom = false; // Record pins, so pinned_peak is the request's own.
  options.reclaimReserveBytes = 0;
  // -2 runs inline; -1 fans segments out as the server does (source_rounds then counts per thread).
  int32_t parallel = env("LUXIR_BENCH_COLD_PARALLEL", "-2") == "-1" ? -1 : -2;
  std::vector<Sample> samples;
  for (auto _ : state) {
    auto counted = std::make_shared<CountedDirectory>(ram, snapshot.files, delay);
    auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
    auto core = std::make_shared<RoundCountingCore>(storage->engine(), counted->dispatch);
    RoundDirectory directory(counted, core, storage->memory());
    std::vector<std::shared_ptr<InputFile>> files;
    for (const auto& entry : snapshot.files) files.push_back(directory.openFile(entry.name, {.size = entry.size}));
    auto reader = std::make_shared<IndexReader>(directory, snapshot);
    auto open = counted->mark();
    core->sourceRounds = 0;
    Sample sample;
    {
      auto cold = request(engine, reader, shape, dims);
      auto start = std::chrono::steady_clock::now();
      cold->execute(parallel);
      sample.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      state.SetIterationTime(sample.seconds);
      if (!cold->ok()) {
        throw std::runtime_error(std::format("cold request failed at cap {}: {} {}", options.capacityBytes,
                                             cold->errorCode(), cold->errorMsg()));
      }
      require(answer(*cold, shape) == expected, "cold answer differs from the RAM image");
      sample.pinned = cold->readPinnedPeak();
      sample.rounds = core->sourceRounds;
    }
    auto coldMark = counted->mark();
    auto warm = request(engine, reader, shape, dims);
    auto warmStart = std::chrono::steady_clock::now();
    warm->execute(-2);
    sample.warmSeconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - warmStart).count();
    require(answer(*warm, shape) == expected, "warm answer differs from the RAM image");
    auto warmMark = counted->mark();
    for (const auto& [file, after] : coldMark) {
      const auto& before = open.at(file);
      sample.calls += after.calls - before.calls;
      sample.ops += after.ops - before.ops;
      sample.warmCalls += warmMark.at(file).calls - after.calls;
      auto found = columns.find(file);
      for (size_t i = 0; i < after.submissions.size(); ++i) {
        const auto& op = after.submissions[i];
        uint64_t inColumn = 0;
        if (found != columns.end()) {
          for (const auto& extent : found->second) {
            uint64_t start = std::max(op.offset, extent.offset);
            uint64_t end = std::min(op.offset + op.length, extent.offset + extent.bytes);
            if (start < end) inColumn += end - start;
          }
        }
        if (i < before.submissions.size()) {
          // Reader open: whole-file pins land here, before the request starts.
          sample.openBytes += op.length;
          sample.openColumn += inColumn;
          continue;
        }
        sample.bytes += op.length;
        (isOverlay(file) ? sample.overlay : sample.other) += op.length - inColumn;
        sample.column += inColumn;
      }
    }
    samples.push_back(sample);
  }
  if (samples.empty()) return;
  auto medianMs = [&](double Sample::*field) {
    std::ranges::sort(samples, {}, field);
    return 500 * (samples[(samples.size() - 1) / 2].*field + samples[samples.size() / 2].*field);
  };
  state.counters["median_ms"] = medianMs(&Sample::seconds);
  state.counters["warm_ms"] = medianMs(&Sample::warmSeconds);
  auto average = [&](uint64_t Sample::*field) {
    return std::accumulate(samples.begin(), samples.end(), 0.0,
        [field](double sum, const Sample& sample) { return sum + (double)(sample.*field); }) / (double)samples.size();
  };
  state.counters["calls"] = average(&Sample::calls);
  state.counters["ops"] = average(&Sample::ops);
  state.counters["bytes"] = average(&Sample::bytes);
  state.counters["source_rounds"] = average(&Sample::rounds);
  state.counters["pinned_peak"] = average(&Sample::pinned);
  state.counters["warm_calls"] = average(&Sample::warmCalls);
  state.counters["overlay_bytes"] = average(&Sample::overlay);
  state.counters["vcol_bytes"] = average(&Sample::column);
  state.counters["other_bytes"] = average(&Sample::other);
  state.counters["open_bytes"] = average(&Sample::openBytes);
  state.counters["open_vcol_bytes"] = average(&Sample::openColumn);
  state.counters["index_bytes"] = (double)indexBytes;
  state.counters["overlay_file_bytes"] = (double)overlayFileBytes;
  state.counters["vcol_file_bytes"] = (double)columnBytes;
  if (delay.bytesPerSecond) state.counters["mb_per_s"] = (double)delay.bytesPerSecond / 1e6;
}

const bool registered = [] {
  const std::pair<const char*, Shape> shapes[] = {
      {"ivf_rabitq", Shape::IVF_RABITQ}, {"ivf_pq", Shape::IVF_PQ}, {"ivf_deletes", Shape::IVF_DELETES},
      {"ivf_deletes_small", Shape::IVF_DELETES_SMALL},
      {"ivf_filtered", Shape::IVF_FILTERED}, {"flat_small", Shape::FLAT_SMALL},
      {"hybrid_term_knn", Shape::HYBRID}, {"return_vector", Shape::RETURN_VECTOR}};
  for (auto [name, shape] : shapes) {
    for (int segments : {1, 10}) {
      benchmark::RegisterBenchmark(std::format("BM_ColdKnn/{}/segs:{}", name, segments),
          [name, shape, segments](benchmark::State& state) {
        try {
          coldKnn(state, shape, segments);
        } catch (const std::exception& error) {
          state.SkipWithError(error.what());
          if (unit_tests) ADD_FAILURE() << name << ": " << error.what();
        }
      })->UseManualTime()->Unit(benchmark::kMillisecond);
    }
  }
  return true;
}();

} // namespace
} // namespace luxir::test
