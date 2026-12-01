// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/random.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"

#include <array>
#include <atomic>
#include <charconv>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <map>
#include <numeric>

namespace luxir::test {
namespace {

constexpr const char* body = "body_w";
constexpr const char* number = "number_i";
constexpr std::array targets = {"a_target", "g_target", "n_target", "z_target"};

enum class Shape { TERM, PHRASE, OR4, AND2, TWO_OPS, TERM_RANGE, COUNT };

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

class SourceDirectory {
  std::filesystem::path temporary;
public:
  std::shared_ptr<Directory> directory;
  SourceDirectory() {
    std::filesystem::path root(env("LUXIR_BENCH_COLD_DIR", "/tmp"));
    std::filesystem::create_directories(root);
    auto path = (root / "luxir-cold-request-XXXXXX").string();
    if (!::mkdtemp(path.data())) throw std::system_error(errno, std::generic_category(), path);
    temporary = path;
    try {
      directory = std::make_shared<FSDirectory>(path);
    } catch (...) {
      cleanup();
      throw;
    }
  }
  ~SourceDirectory() { cleanup(); }
private:
  void cleanup() noexcept {
    directory.reset();
    if (temporary.empty()) return;
    std::error_code error;
    std::filesystem::remove_all(temporary, error);
  }
};

// DelayingReadSource owns its worker pool. Route all files through one instance
// so the simulated latency and concurrency limit apply across the source.
class SourceMux final : public ReadSource {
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
    // DelayingReadSource dispatches one op at a time.
    auto op = ops.front();
    auto file = std::prev(files.upper_bound(op.offset));
    op.offset -= file->first;
    file->second->read(std::span(&op, 1), std::move(done));
  }
};

struct SourceDispatch {
  std::shared_ptr<SourceMux> mux = std::make_shared<SourceMux>();
  std::unique_ptr<DelayingReadSource> delayed;
  ReadDelay delay;
  std::atomic<uint32_t> active = 0;
  std::atomic<uint32_t> peak = 0;

  explicit SourceDispatch(ReadDelay delay) : delay(delay) {}
  void resetPeak() {
    peak = 0;
    if (delay.latency.count()) {
      delayed.reset();
      delayed = std::make_unique<DelayingReadSource>(mux, delay);
    }
  }
  uint32_t peakConcurrency() const { return delayed ? delayed->peakConcurrency() : peak.load(); }
};

class MeasuredFile final : public ReadSource {
  std::shared_ptr<ReadSource> file;
  std::shared_ptr<SourceDispatch> dispatch;
  uint64_t offset;
public:
  MeasuredFile(std::shared_ptr<ReadSource> file, std::shared_ptr<SourceDispatch> dispatch)
      : file(std::move(file)), dispatch(std::move(dispatch)), offset(this->dispatch->mux->add(this->file)) {}
  uint64_t size() const override { return file->size(); }
  const ReadIdentity& identity() const override { return file->identity(); }
  Shape shape() const override {
    auto shape = file->shape();
    // RAM reads complete inline. The delayed source accepts async submissions.
    if (dispatch->delay.latency.count()) shape.concurrency = dispatch->delay.concurrency;
    return shape;
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    if (dispatch->delayed) {
      for (size_t i = 0; i < ops.size(); ++i) {
        try {
          auto op = ops[i];
          checkReadOp(op, size());
          op.offset += offset;
          dispatch->delayed->read(std::span(&op, 1),
              [done, i](size_t, std::exception_ptr error) { done(i, error); });
        } catch (...) { done(i, std::current_exception()); }
      }
      return;
    }
    try {
      ReadDone completion = [source = dispatch, done](size_t i, std::exception_ptr error) {
        --source->active;
        done(i, error);
      };
      uint32_t inflight = dispatch->active.fetch_add((uint32_t)ops.size()) + (uint32_t)ops.size();
      auto peak = dispatch->peak.load();
      while (peak < inflight && !dispatch->peak.compare_exchange_weak(peak, inflight)) {}
      file->read(ops, std::move(completion));
    } catch (...) {
      for (size_t i = 0; i < ops.size(); ++i) done(i, std::current_exception());
    }
  }
};

class MeasuredDirectory final : public DelegatingDirectory {
public:
  using Counts = CountingReadSource::Counts;
  using Mark = std::map<std::string, Counts, std::less<>>;
  std::shared_ptr<SourceDispatch> dispatch;
  std::map<std::string, std::shared_ptr<CountingReadSource>, std::less<>> files;

  MeasuredDirectory(std::shared_ptr<Directory> inner, std::span<const FileDescriptor> inventory, ReadDelay delay)
      : DelegatingDirectory(std::move(inner)), dispatch(std::make_shared<SourceDispatch>(delay)) {
    for (const auto& entry : inventory) {
      auto file = delegate->openSource(entry.name, {.size = entry.size});
      require(file != nullptr, "missing source file " + entry.name);
      files.emplace(entry.name, std::make_shared<CountingReadSource>(
          std::make_shared<MeasuredFile>(std::move(file), dispatch)));
    }
    dispatch->resetPeak();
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

std::string docId(int segment, int doc) {
  return std::format("s{:02}d{:06}", segment, doc);
}

void buildIndex(CollectionHelper& helper, int segments, int docs, int vocabulary) {
  SchemaBuilder schema;
  auto& textField = schema.field(body);
  textField.type = api::FieldDef::FieldClass::TEXT;
  textField.stored = false;
  schema.analyzer(textField, "whitespace");
  auto& numeric = schema.field(number);
  numeric.type = api::FieldDef::FieldClass::INT;
  numeric.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());
  helper.getIndexWriter()->setMergeFactor(segments + 2);

  SplitMix64 words(0);
  std::vector<std::string> filler;
  for (int i = 0; i < vocabulary; ++i) {
    filler.emplace_back(std::format("{}{:016x}{:08x}", (char)('a' + i % 26), words(), i));
  }
  SplitMix64 rng(1);
  std::vector<std::string> deletes;
  for (int segment = 0; segment < segments; ++segment) {
    for (int start = 0; start < docs; start += 512) {
      std::vector<Doc> batch;
      for (int doc = start; doc < std::min(start + 512, docs); ++doc) {
        std::string text = filler[(size_t)doc % filler.size()];
        int bucket = (int)(rng() % 100);
        bool first = bucket < 10;
        bool second = bucket < 5 || (bucket >= 10 && bucket < 15);
        bool third = bucket >= 15 && bucket < 25;
        bool fourth = (bucket >= 15 && bucket < 20) || (bucket >= 25 && bucket < 30);
        for (int repeat = 0; repeat < doc % 4 + 2; ++repeat) {
          text += " pad";
          if (first) text += std::string(" ") + targets[0];
          if (second) text += std::string(" ") + targets[1];
          if (third) text += std::string(" ") + targets[2];
          if (fourth) text += std::string(" ") + targets[3];
        }
        batch.push_back(flatdoc("id", docId(segment, doc), body, std::move(text),
                                number, (int64_t)(rng() & 65535)));
      }
      auto result = helper.indexAll(batch);
      require(result.success && !result.total_errors,
          result.errors.empty() ? result.error_message : result.errors.front().error_message);
    }
    helper.commit();
    deletes.push_back(docId(segment, docs - 1));
  }
  auto result = helper.deleteByIds(deletes);
  require(result.success && !result.total_errors, result.error_message);
  helper.commit();
}

LocalReqHandle request(SearchEngine& engine, const std::shared_ptr<IndexReader>& reader, Shape shape) {
  auto req = localReq(engine);
  req->reader = reader;
  auto& top = req->topDocs();
  auto& mr = top.mr();
  auto scored = [](OpCursor& op) {
    op.limit(10).fields({"id"}).getScores().documentFormat(api::DocFormat::COLUMNS);
  };
  if (shape == Shape::COUNT) top.limit(0).countLimit();
  else scored(top);
  switch (shape) {
    case Shape::TERM:
    case Shape::TWO_OPS:
    case Shape::COUNT:
    case Shape::TERM_RANGE:
      top.matchQuery(body, targets[0]);
      break;
    case Shape::PHRASE:
      top.phraseTerms(body, {targets[0], targets[1]});
      break;
    case Shape::OR4:
      top.rawQuery() = qb::boolean(mr, {}, {qb::match(mr, body, targets[0]),
          qb::match(mr, body, targets[1]), qb::match(mr, body, targets[2]),
          qb::match(mr, body, targets[3])}, {}, {}, 1);
      break;
    case Shape::AND2:
      top.rawQuery() = qb::boolean(mr, {qb::match(mr, body, targets[0]),
          qb::match(mr, body, targets[1])}, {}, {}, {});
      break;
  }
  if (shape == Shape::TWO_OPS) {
    scored(req->topDocs("phrase").phraseTerms(body, {targets[2], targets[3]}));
  }
  if (shape == Shape::TERM_RANGE) {
    top.filter(qb::range(mr, number, qb::valI64(mr, 0), nullptr, nullptr, qb::valI64(mr, 16384)));
  }
  return req;
}

struct Answer {
  int64_t matches;
  std::vector<std::pair<std::string, float>> hits;
  bool operator==(const Answer&) const = default;
};

Answer answer(const LocalReq& req, std::string_view op) {
  require(req.ok(), req.errorMsg());
  require(req.docList(op) != nullptr, "missing top-docs result");
  Answer result{req.getMatchCount(op), {}};
  for (const auto* response : req.responses) {
    auto* value = response->proto.ops.find(op);
    auto* list = value ? (**value).docList() : nullptr;
    if (!list || !list->row_count) continue;
    auto ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
    auto scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
    require(ids.size() == (size_t)list->row_count && scores.size() == ids.size(), "bad id or score column");
    for (size_t i = 0; i < ids.size(); ++i) result.hits.emplace_back(ids[i], scores[i]);
  }
  return result;
}

std::vector<Answer> answers(const LocalReq& req, Shape shape) {
  std::vector<Answer> results = {answer(req, "q")};
  if (shape == Shape::TWO_OPS) results.push_back(answer(req, "phrase"));
  return results;
}

void describeIndex(IndexReader& reader, bool large, bool trace, std::string_view cell) {
  TestReadScope scope;
  for (auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    auto& core = segment.segmentCore();
    auto part = [&](const char* name, field_parts::Slice slice) {
      if (!trace || !slice.bytes) return;
      auto file = Postings::getIndexFileName(core.segmentName(), slice.location.filenum());
      std::fprintf(stderr, "cold_part %.*s %s %s %llu %llu\n", (int)cell.size(), cell.data(),
          file.c_str(), name, (unsigned long long)slice.location.offset(), (unsigned long long)slice.bytes);
    };
    auto& text = *postings.fieldInfo(body);
    auto dict = text.terms()->dictionaryBlocks();
    require(text.norms() != nullptr, "fixture has no norms");
    if (!unit_tests) require(large ? dict.bytes >= 256 * 1024 : dict.bytes <= 64 * 1024,
                             "wrong dictionary size: " + std::to_string(dict.bytes));
    part("term_blocks", dict);
    part("term_trie", text.termTrie());
    part("term_offsets", text.termBlockOffsets());
    part("norms", text.normsValues(segment.maxDoc()));
    part("text_bitmap", text.docsBitmap());
    MemPool pool;
    TermsEnum terms(pool, postings, text);
    const auto& run = text.terms()->runs.front();
    for (auto target : targets) {
      require(terms.seek(target), "target missing from fixture");
      auto state = terms.postingsState();
      auto [start, end] = terms.positionsExtent();
      require(unit_tests || (state.docFreq > segment.maxDoc() * 8 / 100 && state.docFreq < segment.maxDoc() * 12 / 100),
              "target frequency outside 8-12 percent");
      if (!unit_tests) require(state.docsEnd - state.docsStart >= 3072 && end - start >= 3072,
                               "fixture needs multi-KiB docs and positions per target");
      part("target_docs", run.docs.subSlice(state.docsStart, state.docsEnd - state.docsStart));
      part("target_positions", run.positions.subSlice(start, end - start));
    }
    part("all_docs", run.docs);
    part("all_positions", run.positions);
    auto& numeric = *postings.fieldInfo(number);
    part("points_directory", numeric.pointsDirectory());
    part("points_leaves", numeric.points()->leaves());
    part("number_blocks", numeric.numberColumn()->blocks());
    part("number_index", numeric.numberColumn()->index());
    auto& id = *postings.fieldInfo("id");
    part("id_blocks", id.terms()->dictionaryBlocks());
    part("id_trie", id.termTrie());
    part("id_offsets", id.termBlockOffsets());
    part("id_ordinals", id.ordColumn()->values());
    part("id_ord_metadata", id.ordBlockMetadata(segment.maxDoc()));
    part("version_runs", core.versionRunsPart());
  }
}

struct Sample {
  double seconds = 0;
  uint64_t calls = 0;
  uint64_t ops = 0;
  uint64_t bytes = 0;
  uint32_t peak = 0;
  uint64_t warmCalls = 0;
};

void collect(Sample& sample, const MeasuredDirectory::Mark& open, const MeasuredDirectory::Mark& cold,
             const MeasuredDirectory::Mark& warm, std::string_view cell, bool trace) {
  for (const auto& [file, after] : cold) {
    const auto& before = open.at(file);
    sample.calls += after.calls - before.calls;
    sample.ops += after.ops - before.ops;
    sample.bytes += after.bytes - before.bytes;
    sample.warmCalls += warm.at(file).calls - after.calls;
    if (!trace) continue;
    for (size_t i = 0; i < after.submissions.size(); ++i) {
      const auto& op = after.submissions[i];
      std::fprintf(stderr, "cold_read %.*s %s %s %llu %llu\n", (int)cell.size(), cell.data(),
          i < before.submissions.size() ? "open" : "request", file.c_str(),
          (unsigned long long)op.offset, (unsigned long long)op.length);
    }
  }
}

void coldRequest(benchmark::State& state, Shape shape, const char* name, int segments, bool large) {
  auto mode = env("LUXIR_BENCH_COLD_SOURCE", "ram");
  require(mode == "ram" || mode == "fs" || mode == "direct", "invalid LUXIR_BENCH_COLD_SOURCE");
  ReadDelay delay;
  delay.latency = std::chrono::microseconds(envNumber("LUXIR_BENCH_DELAY_US", "0"));
  delay.concurrency = envNumber("LUXIR_BENCH_DELAY_CONCURRENCY", "64");
  require(delay.concurrency > 0, "LUXIR_BENCH_DELAY_CONCURRENCY must be positive");
  auto hook = env("LUXIR_BENCH_COLD_HOOK");
  bool trace = env("LUXIR_BENCH_COLD_TRACE") == "1";
  auto cell = std::format("{}/{}/{}", name, segments, large ? "large" : "small");
  int docs = unit_tests ? 200 : 65536;
  int vocabulary = unit_tests ? (large ? 200 : 64) : (large ? 16384 : 1024);

  LuxirNode node;
  CollectionHelper helper(node);
  buildIndex(helper, segments, docs, vocabulary);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();

  std::shared_ptr<Directory> ram = std::make_shared<RAMDir>();
  std::optional<SourceDirectory> fs;
  if (mode == "fs") fs.emplace();
  auto belowCache = fs ? fs->directory : ram;
  std::vector<std::string> copiedFiles;
  uint64_t indexBytes = 0;
  for (const auto& file : snapshot.files) {
    ram->copyFile(writer->dir, file.name);
    if (fs) {
      belowCache->copyFile(*ram, file.name);
      copiedFiles.push_back(file.name);
    }
    indexBytes += file.size;
    if (trace) std::fprintf(stderr, "cold_file %s %s %llu\n", cell.c_str(), file.name.c_str(),
                            (unsigned long long)file.size);
  }
  if (fs) belowCache->sync(copiedFiles);
  auto direct = std::make_shared<IndexReader>(*ram, snapshot);
  require(direct->segments().size() == (size_t)segments && direct->liveDocs() == (int64_t)segments * (docs - 1),
          "fixture lost its segment or deletion layout");
  describeIndex(*direct, large, trace, cell);
  auto& engine = helper.getSearchEngine();
  auto expected = [&] {
    auto control = request(engine, direct, shape);
    control->execute(-2);
    auto result = answers(*control, shape);
    for (const auto& op : result) {
      require(shape == Shape::COUNT ? op.matches > 0 && op.hits.empty() : !op.hits.empty(),
              "empty or invalid direct answer");
    }
    return result;
  }();

  cache::CacheOptions options;
  options.capacityBytes = 2 * indexBytes + (64ULL << 20);
  options.chunkBytes = 4096;
  options.reclaimReserveBytes = 0;
  std::vector<Sample> samples;
  for (auto _ : state) {
    require(hook.empty() || std::system(hook.data()) == 0, "LUXIR_BENCH_COLD_HOOK failed");
    auto reader = direct;
    std::shared_ptr<MeasuredDirectory> counted;
    std::unique_ptr<CacheDirectory> directory;
    std::vector<std::shared_ptr<InputFile>> files;
    MeasuredDirectory::Mark open;
    if (mode != "direct") {
      counted = std::make_shared<MeasuredDirectory>(belowCache, snapshot.files, delay);
      auto cache = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
      directory = std::make_unique<CacheDirectory>(counted, cache);
      for (const auto& entry : snapshot.files) {
        files.push_back(directory->openFile(entry.name, {.size = entry.size}));
      }
      reader = std::make_shared<IndexReader>(*directory, snapshot);
      open = counted->mark();
      counted->dispatch->resetPeak();
    }
    Sample sample;
    {
      // -2 runs inline; -1 fans segments out as the server does.
      static const int32_t parallel = env("LUXIR_BENCH_COLD_PARALLEL", "-2") == "-1" ? -1 : -2;
      auto cold = request(engine, reader, shape);
      auto start = std::chrono::steady_clock::now();
      cold->execute(parallel);
      auto elapsed = std::chrono::steady_clock::now() - start;
      sample.seconds = std::chrono::duration<double>(elapsed).count();
      state.SetIterationTime(sample.seconds);
      require(answers(*cold, shape) == expected, "cold answer differs from direct");
    }
    auto coldMark = counted ? counted->mark() : MeasuredDirectory::Mark();
    if (counted) sample.peak = counted->dispatch->peakConcurrency();
    auto warm = request(engine, reader, shape);
    warm->execute(-2);
    require(answers(*warm, shape) == expected, "warm answer differs from direct");
    size_t iteration = samples.size();
    if (counted) collect(sample, open, coldMark, counted->mark(), cell, trace && !iteration);
    require(!sample.warmCalls, "warm request fetched from source");
    if (trace) std::fprintf(stderr, "cold_sample %s %zu %.9f %llu %llu %llu %u %llu\n",
        cell.c_str(), iteration, sample.seconds * 1000, (unsigned long long)sample.calls,
        (unsigned long long)sample.ops, (unsigned long long)sample.bytes, sample.peak,
        (unsigned long long)sample.warmCalls);
    samples.push_back(sample);
  }
  if (samples.empty()) return;
  std::ranges::sort(samples, {}, &Sample::seconds);
  size_t mid = samples.size() / 2;
  state.counters["median_ms"] = 500 * (samples[(samples.size() - 1) / 2].seconds + samples[mid].seconds);
  auto average = [&](auto field) {
    return std::accumulate(samples.begin(), samples.end(), 0.0,
        [field](double sum, const Sample& sample) { return sum + (double)(sample.*field); }) / (double)samples.size();
  };
  state.counters["calls"] = average(&Sample::calls);
  state.counters["ops"] = average(&Sample::ops);
  state.counters["bytes"] = average(&Sample::bytes);
  state.counters["peak"] = average(&Sample::peak);
  state.counters["warm_calls"] = average(&Sample::warmCalls);
}

void BM_ColdRequest(benchmark::State& state, Shape shape, const char* name, int segments, bool large) {
  try {
    coldRequest(state, shape, name, segments, large);
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
    if (unit_tests) ADD_FAILURE() << name << ": " << error.what();
  }
}

const bool registered = [] {
  const std::pair<const char*, Shape> shapes[] = {
      {"term", Shape::TERM}, {"phrase", Shape::PHRASE}, {"or4", Shape::OR4}, {"and2", Shape::AND2},
      {"two_ops", Shape::TWO_OPS}, {"term_range", Shape::TERM_RANGE}, {"count", Shape::COUNT}};
  for (auto [name, shape] : shapes) {
    for (bool large : {false, true}) {
      for (int n : {1, 2, 10}) {
        auto label = std::format("BM_ColdRequest/{}/segments:{}/dict:{}", name, n, large ? "large" : "small");
        benchmark::RegisterBenchmark(label, [shape, name, n, large](benchmark::State& state) {
          BM_ColdRequest(state, shape, name, n, large);
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  }
  return true;
}();

} // namespace
} // namespace luxir::test
