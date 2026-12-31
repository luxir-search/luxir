// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "bench/ColdReadTrace.h"
#include "bench/ThreadPerf.h"
#include "luxir/codec/OrdColumnFormat.h"
#include "luxir/index/OrdColWriter.h"
#include "luxir/reader/OrdinalReadObserver.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/TermInSetQuery.h"
#include "luxir/search/Collector.h"
#include "luxir/store/CacheRound.h"
#include "luxir/store/FSDirectory.h"
#include "luxir/store/FSReadHandle.h"
#include "luxir/store/PreadReadSource.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/StorageAllocationAccount.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/random.h"
#include "luxir/util/Signal.h"
#include "test/BenchmarkReadIndex.h"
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
#include <cstring>
#include <filesystem>
#include <iostream>
#include <map>
#include <mutex>
#include <numbers>
#include <numeric>
#include <semaphore>
#include <set>
#include <thread>

namespace luxir::test {
namespace {

constexpr const char* body = "body_w";
constexpr const char* number = "number_i";
constexpr std::array targets = {"a_target", "g_target", "n_target", "z_target"};
constexpr const char* driver = "driver_w";
constexpr const char* payload = "payload";
constexpr const char* witness = "m_witness";
constexpr std::array siblings = {"a_common", "z_common"};

enum class Shape { TERM, PHRASE, OR4, AND2, TWO_OPS, TERM_RANGE, COUNT,
                   ABSENT_PHRASE, RARE_AND, FAR_SEEK, SMALL_PAGE, OR_ABSENT_PHRASE };
using OrdFormat = OrdColWriterSettings::FormatOverride;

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

// A slow source: LUXIR_BENCH_DELAY_US per read, LUXIR_BENCH_DELAY_CONCURRENCY reads at once, and
// LUXIR_BENCH_DELAY_MB_PER_S of aggregate bandwidth in units of 10^6 bytes (0 for unlimited).
ReadDelay sourceDelay() {
  ReadDelay delay;
  delay.latency = std::chrono::microseconds(envNumber("LUXIR_BENCH_DELAY_US", "0"));
  delay.bytesPerSecond = (uint64_t)envNumber("LUXIR_BENCH_DELAY_MB_PER_S", "0") * 1'000'000;
  delay.concurrency = envNumber("LUXIR_BENCH_DELAY_CONCURRENCY", "64");
  require(delay.concurrency > 0, "LUXIR_BENCH_DELAY_CONCURRENCY must be positive");
  return delay;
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
  const std::filesystem::path& path() const { return temporary; }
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
  std::atomic<uint64_t> calls = 0;
  std::atomic<uint64_t> waves = 0; // Delayed reads that found the source idle: dependent round trips.

  explicit SourceDispatch(ReadDelay delay) : delay(delay) {}
  void resetPeak() {
    peak = 0;
    waves = 0;
    if (delay.slows()) {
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
    if (dispatch->delay.slows()) shape.concurrency = dispatch->delay.concurrency;
    return shape;
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    ++dispatch->calls;
    if (dispatch->delayed) {
      for (size_t i = 0; i < ops.size(); ++i) {
        try {
          auto op = ops[i];
          checkReadOp(op, size());
          op.offset += offset;
          if (!dispatch->active.fetch_add(1)) ++dispatch->waves;
          dispatch->delayed->read(std::span(&op, 1), [source = dispatch, done, i](size_t, std::exception_ptr error) {
            --source->active;
            done(i, error);
          });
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

LocalReqHandle request(SearchEngine& engine, const std::shared_ptr<IndexReader>& reader, Shape shape, bool ids,
                       bool commonFirst = false, bool stored = false) {
  auto req = localReq(engine);
  req->reader = reader;
  auto& top = req->topDocs();
  auto& mr = top.mr();
  auto scored = [ids, stored](OpCursor& op) {
    op.limit(10).getScores().documentFormat(api::DocFormat::COLUMNS);
    if (ids) op.fields({"id"});
    else if (stored) op.fields({payload});
    else op.fields({"_score_"});
  };
  if (shape == Shape::COUNT) top.limit(0).countLimit();
  else scored(top);
  if (shape >= Shape::ABSENT_PHRASE) top.countLimit();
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
    case Shape::ABSENT_PHRASE:
      top.phraseTerms(body, {witness, siblings[0], siblings[1]});
      break;
    case Shape::OR_ABSENT_PHRASE:
      top.rawQuery() = qb::boolean(mr, {}, {qb::phraseWords(mr, body, {witness, siblings[0], siblings[1]}),
          qb::match(mr, driver, witness)}, {}, {}, 1);
      break;
    case Shape::RARE_AND: {
      auto rare = qb::match(mr, body, witness);
      auto first = qb::match(mr, body, siblings[0]);
      auto second = qb::match(mr, body, siblings[1]);
      top.rawQuery() = commonFirst ? qb::boolean(mr, {first, second, rare}, {}, {}, {})
                                   : qb::boolean(mr, {rare, first, second}, {}, {}, {});
      break;
    }
    case Shape::FAR_SEEK:
      top.matchQuery(driver, witness).filter(qb::match(mr, body, siblings[0]));
      break;
    case Shape::SMALL_PAGE:
      top.matchQuery(body, witness);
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

Answer answer(const LocalReq& req, std::string_view op, bool ids, bool stored = false) {
  require(req.ok(), req.errorMsg());
  require(req.docList(op) != nullptr, "missing top-docs result");
  Answer result{req.getMatchCount(op), {}};
  for (const auto* response : req.responses) {
    auto* value = response->proto.ops.find(op);
    auto* list = value ? (**value).docList() : nullptr;
    if (!list || !list->row_count) continue;
    auto scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
    require(scores.size() == (size_t)list->row_count, "bad score column");
    std::span<const std::string_view> idColumn;
    if (ids || stored) {
      idColumn = std::get<api::ColStr>(list->columns.at(ids ? "id" : payload).kind).v;
      require(idColumn.size() == scores.size(), "bad returned column");
    } else {
      require(!list->columns.find("id"), "id returned for score-only projection");
    }
    for (size_t i = 0; i < scores.size(); ++i) result.hits.emplace_back(ids || stored ? idColumn[i] : "", scores[i]);
  }
  return result;
}

std::vector<Answer> answers(const LocalReq& req, Shape shape, bool ids) {
  std::vector<Answer> results = {answer(req, "q", ids)};
  if (shape == Shape::TWO_OPS) results.push_back(answer(req, "phrase", ids));
  return results;
}

struct LogicalPart {
  const char* name;
  uint64_t offset;
  uint64_t bytes;
};
using LogicalParts = std::map<std::string, std::vector<LogicalPart>, std::less<>>;

LogicalParts describeIndex(IndexReader& reader, bool large, bool smallId, bool trace, std::string_view cell) {
  LogicalParts parts;
  TestReadScope scope;
  for (auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    auto& core = segment.segmentCore();
    auto part = [&](const char* name, field_parts::Slice slice) {
      if (!trace || !slice.bytes) return;
      auto file = Postings::getIndexFileName(core.segmentName(), slice.location.filenum());
      std::fprintf(stderr, "cold_part %.*s %s %s %llu %llu\n", (int)cell.size(), cell.data(),
          file.c_str(), name, (unsigned long long)slice.location.offset(), (unsigned long long)slice.bytes);
      parts[std::move(file)].push_back({name, slice.location.offset(), slice.bytes});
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
      if (!unit_tests && !smallId) require(state.docsEnd - state.docsStart >= 3072 && end - start >= 3072,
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
  return parts;
}

struct Sample {
  double seconds = 0;
  uint64_t calls = 0;
  uint64_t ops = 0;
  uint64_t bytes = 0;
  uint32_t peak = 0;
  uint64_t warmCalls = 0;
  uint32_t retrievalWaves = 0;
  uint64_t sourceWaves = 0;
};

void collect(Sample& sample, const MeasuredDirectory::Mark& open, const MeasuredDirectory::Mark& cold,
             const MeasuredDirectory::Mark& warm, std::string_view cell, bool trace,
             const LogicalParts& parts, std::map<std::string_view, uint64_t>& logicalBytes) {
  for (const auto& [file, after] : cold) {
    const auto& before = open.at(file);
    sample.calls += after.calls - before.calls;
    sample.ops += after.ops - before.ops;
    sample.bytes += after.bytes - before.bytes;
    sample.warmCalls += warm.at(file).calls - after.calls;
    if (auto found = parts.find(file); found != parts.end()) {
      // The source-byte intersection can include decoder slack and chunk neighbors.
      for (const auto& part : found->second) {
        auto& bytes = logicalBytes[part.name];
        for (size_t i = before.submissions.size(); i < after.submissions.size(); ++i) {
          const auto& op = after.submissions[i];
          uint64_t start = std::max(op.offset, part.offset);
          uint64_t end = std::min(op.offset + op.length, part.offset + part.bytes);
          if (start < end) bytes += end - start;
        }
      }
    }
    if (!trace) continue;
    for (size_t i = 0; i < after.submissions.size(); ++i) {
      const auto& op = after.submissions[i];
      std::fprintf(stderr, "cold_read %.*s %s %s %llu %llu\n", (int)cell.size(), cell.data(),
          i < before.submissions.size() ? "open" : "request", file.c_str(),
          (unsigned long long)op.offset, (unsigned long long)op.length);
    }
  }
}

void coldRequest(benchmark::State& state, Shape shape, const char* name, int segments, bool large, bool ids,
                 OrdFormat idFormat) {
  auto mode = env("LUXIR_BENCH_COLD_SOURCE", "ram");
  require(mode == "ram" || mode == "fs" || mode == "direct", "invalid LUXIR_BENCH_COLD_SOURCE");
  auto delay = sourceDelay();
  auto hook = env("LUXIR_BENCH_COLD_HOOK");
  bool trace = env("LUXIR_BENCH_COLD_TRACE") == "1";
  auto cell = std::format("{}/{}/{}", name, segments, large ? "large" : "small");
  bool smallId = idFormat != OrdFormat::AUTO;
  if (smallId) cell += idFormat == OrdFormat::DIRECT ? "/id_small/direct" : "/id_small/predicted";
  int docs = unit_tests ? 200 : smallId ? 8192 : 65536;
  int vocabulary = unit_tests ? (large ? 200 : 64) : (large ? 16384 : 1024);

  LuxirNode node;
  CollectionHelper helper(node);
  {
    auto saved = OrdColWriterSettings::setFormatOverrideForTests(idFormat);
    auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
    buildIndex(helper, segments, docs, vocabulary);
  }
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
  const auto& segment = direct->segments().front();
  const auto& id = *segment.postingsReader().fieldInfo("id");
  uint64_t idDictionaryBytes = id.terms()->dictionaryBytes + id.termBlockOffsets().bytes;
  if (smallId) {
    auto expected = idFormat == OrdFormat::DIRECT ? field_parts::OrdMode::DIRECT : field_parts::OrdMode::PREDICTED;
    require(idDictionaryBytes <= 64 * 1024, "ID dictionary exceeds whole-read bound");
    require(id.ordColumn()->mode == expected && id.docsWithField == segment.maxDoc(), "wrong dense ID layout");
    require(expected != field_parts::OrdMode::PREDICTED || !id.ordColumn()->values().bytes,
            "predicted fixture has residuals");
  }
  state.counters["id_dictionary_bytes"] = idDictionaryBytes;
  auto parts = describeIndex(*direct, large, smallId, trace, cell);
  auto& engine = helper.getSearchEngine();
  auto expected = [&] {
    auto control = request(engine, direct, shape, ids);
    control->execute(-2);
    auto result = answers(*control, shape, ids);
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
  // The cache's merge gap in bytes (cache.merge-gap-bytes), standing in for a remote source's declared gap.
  options.mergeGapBytes = envNumber("LUXIR_BENCH_COLD_GAP", "0");
  std::vector<Sample> samples;
  std::map<std::string_view, uint64_t> logicalBytes;
  std::array<uint64_t, logicalKindNames.size()> askedBytes{};
  uint64_t idTrieAsked = 0;
  for (auto _ : state) {
    require(hook.empty() || std::system(hook.data()) == 0, "LUXIR_BENCH_COLD_HOOK failed");
    auto reader = direct;
    std::shared_ptr<MeasuredDirectory> counted;
    std::shared_ptr<Directory> directory;
    std::shared_ptr<LogicalTrace> logical;
    std::vector<std::shared_ptr<InputFile>> files;
    MeasuredDirectory::Mark open;
    if (mode != "direct") {
      counted = std::make_shared<MeasuredDirectory>(belowCache, snapshot.files, delay);
      auto cache = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
      directory = std::make_shared<CacheDirectory>(counted, cache);
      if (trace) {
        logical = std::make_shared<LogicalTrace>();
        directory = std::make_shared<TracedCacheDirectory>(std::move(directory), logical);
      }
      for (const auto& entry : snapshot.files) {
        files.push_back(directory->openFile(entry.name, {.size = entry.size}));
      }
      reader = std::make_shared<IndexReader>(*directory, snapshot);
      open = counted->mark();
      counted->dispatch->resetPeak();
      if (logical) logical->clear();
    }
    Sample sample;
    {
      // -2 runs inline; -1 fans segments out as the server does.
      static const int32_t parallel = env("LUXIR_BENCH_COLD_PARALLEL", "-2") == "-1" ? -1 : -2;
      auto cold = request(engine, reader, shape, ids);
      std::atomic<uint32_t> waves = 0;
      if (trace) Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
        ++waves;
        return nullptr;
      });
      auto clearTrace = scope_guard([&] { if (trace) Signal::unlisten("retrievalReadWave"); });
      auto start = std::chrono::steady_clock::now();
      cold->execute(parallel);
      auto elapsed = std::chrono::steady_clock::now() - start;
      sample.retrievalWaves = waves.load();
      sample.seconds = std::chrono::duration<double>(elapsed).count();
      state.SetIterationTime(sample.seconds);
      require(answers(*cold, shape, ids) == expected, "cold answer differs from direct");
    }
    auto coldMark = counted ? counted->mark() : MeasuredDirectory::Mark();
    if (logical) {
      for (const auto& [file, extent, kind, input] : logical->entries()) {
        askedBytes[(size_t)kind] += extent.length();
        if (samples.empty()) {
          std::fprintf(stderr, "cold_ask %s %.*s %s %llu %llu\n", cell.c_str(), (int)file.size(), file.data(),
              logicalKindNames[(size_t)kind], (unsigned long long)extent.offset(), (unsigned long long)extent.length());
        }
        auto matching = parts.find(file);
        if (matching == parts.end()) continue;
        for (const auto& part : matching->second) if (std::string_view(part.name) == "id_trie") {
          uint64_t begin = std::max(part.offset, extent.offset());
          uint64_t end = std::min(part.offset + part.bytes, extent.end());
          if (end > begin) idTrieAsked += end - begin;
        }
      }
    }
    if (counted) {
      sample.peak = counted->dispatch->peakConcurrency();
      sample.sourceWaves = counted->dispatch->waves;
    }
    auto warm = request(engine, reader, shape, ids);
    warm->execute(-2);
    require(answers(*warm, shape, ids) == expected, "warm answer differs from direct");
    size_t iteration = samples.size();
    if (counted) collect(sample, open, coldMark, counted->mark(), cell, trace && !iteration, parts, logicalBytes);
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
  if (delay.slows()) state.counters["source_waves"] = average(&Sample::sourceWaves);
  if (delay.bytesPerSecond) state.counters["mb_per_s"] = (double)delay.bytesPerSecond / 1e6;
  if (trace) {
    state.counters["retrieval_waves"] = average(&Sample::retrievalWaves);
    state.counters["id_trie_asked_bytes"] = (double)idTrieAsked / samples.size();
    for (size_t i = 0; i < askedBytes.size(); i++) {
      if (askedBytes[i]) state.counters[std::string(logicalKindNames[i]) + "_asked_bytes"] = (double)askedBytes[i] / samples.size();
    }
    for (auto [kind, bytes] : logicalBytes) {
      state.counters[std::string(kind) + "_source_bytes"] = (double)bytes / (double)samples.size();
    }
  }
}

struct BaselineCell {
  Shape shape;
  const char* name;
  int segments;
  bool large = false;
  bool present = false;
  bool commonFirst = false;
  bool stored = false;
  bool scattered = false;
  bool isolateStored = false;

  bool dead(int segment) const {
    return !present && (shape == Shape::ABSENT_PHRASE || (shape == Shape::RARE_AND && segment != 0));
  }
};

constexpr int witnessDocs = 16;
constexpr int pageHits = 10;

std::array<int32_t, 4> farLandings(int32_t docs) {
  return {docs / 10, 3 * docs / 10, 6 * docs / 10, 9 * docs / 10};
}

int baselineDocs(Shape shape) {
  if (unit_tests) return 512;
  if (shape == Shape::ABSENT_PHRASE || shape == Shape::OR_ABSENT_PHRASE) return 1 << 19;
  if (shape == Shape::RARE_AND) return 1 << 17;
  if (shape == Shape::FAR_SEEK) return 1 << 20;
  return 1 << 21;
}

std::vector<int32_t> storedHits(const BaselineCell& cell, int docs) {
  int count = pageHits / cell.segments;
  int spacing = cell.scattered ? std::min(docs, 8192) / pageHits : 1;
  std::vector<int32_t> hits;
  // Keep isolated bodies away from the header's first cache chunk.
  int start = cell.isolateStored ? (cell.scattered ? docs / 2 : docs / 3) : (cell.scattered ? spacing : 0);
  for (int i = 0; i < count; ++i) hits.push_back(start + i * spacing);
  return hits;
}

void buildBaseline(CollectionHelper& helper, const BaselineCell& cell, int docs) {
  SchemaBuilder schema;
  auto text = [&](const char* name) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.stored = false;
    schema.analyzer(field, "whitespace");
  };
  text(body);
  if (cell.shape == Shape::FAR_SEEK) text(driver);
  // Fields flush in name order after the stored resource. This unused field separates
  // the stored directories from the witness term at both cache chunk sizes.
  constexpr const char* spacer = "aaa_w";
  if (cell.isolateStored) text(spacer);
  if (cell.shape == Shape::SMALL_PAGE) {
    auto& field = schema.field(payload);
    field.type = api::FieldDef::FieldClass::TEXT;
    field.index = api::FieldDef::IndexMode::NONE;
    field.multi = api::FieldDef::MultiMode::SINGLE;
    field.stored = true;
  }
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(cell.segments + 2);
  writer->perInverterRamBytes = 512ULL << 20;

  SplitMix64 rng(7);
  std::vector<std::string> deletes;
  auto landings = farLandings(docs);
  auto hits = storedHits(cell, docs);
  for (int segment = 0; segment < cell.segments; ++segment) {
    for (int start = 0; start < docs; start += 1024) {
      std::vector<Doc> batch;
      for (int doc = start; doc < std::min(start + 1024, docs); ++doc) {
        bool hit = std::ranges::binary_search(hits, doc);
        auto id = cell.shape != Shape::SMALL_PAGE ? docId(segment, doc)
            : std::format("{}{:016x}", hit ? "z" : "", rng());
        if (cell.segments > 1 && cell.stored) id += std::to_string(segment);
        if (doc == docs - 1) deletes.push_back(id);
        auto row = flatdoc("id", std::move(id));
        if (cell.shape == Shape::SMALL_PAGE) {
          if (hit) row.emplace_back(body, std::string(witness));
          if (cell.isolateStored) {
            std::string padding;
            for (int i = 0; i < 8; ++i) std::format_to(std::back_inserter(padding), "{:016x}", rng());
            row.emplace_back(spacer, std::move(padding));
          }
          if (doc < 8192) {
            std::string value;
            for (int i = 0; i < 8; ++i) std::format_to(std::back_inserter(value), "{:016x}", rng());
            row.emplace_back(payload, std::move(value));
          }
        } else if (cell.shape == Shape::FAR_SEEK) {
          bool landing = std::ranges::find(landings, doc) != landings.end();
          if (landing) row.emplace_back(driver, std::string(witness));
          if (landing || (rng() & 1)) {
            std::string value;
            for (int n = 1 + (int)(rng() % 8); n > 0; --n) value += " a_common";
            row.emplace_back(body, std::move(value));
          }
        } else if (doc < witnessDocs || doc % 5 != 4) {
          std::string value;
          if (doc < witnessDocs) {
            if (cell.shape == Shape::OR_ABSENT_PHRASE) row.emplace_back(driver, std::string(witness));
            value = (cell.dead(segment) || cell.shape == Shape::OR_ABSENT_PHRASE) ? "a_common z_common" : "m_witness a_common z_common";
          } else {
            if (rng() % 5 != 0) {
              for (int n = 1 + (int)(rng() % 8); n > 0; --n) value += " a_common pad";
            }
            if (rng() % 5 != 0) {
              for (int n = 1 + (int)(rng() % 8); n > 0; --n) value += " z_common pad";
            }
            if (cell.large && doc < 24576) {
              std::format_to(std::back_inserter(value), " t{:016x}{:016x}", rng(), rng());
            }
          }
          if (!value.empty()) row.emplace_back(body, std::move(value));
        }
        batch.push_back(std::move(row));
      }
      auto result = helper.indexAll(batch);
      require(result.success && !result.total_errors,
          result.errors.empty() ? result.error_message : result.errors.front().error_message);
    }
    helper.commit();
  }
  auto result = helper.deleteByIds(deletes);
  require(result.success && !result.total_errors, result.error_message);
  helper.commit();
}

// Counts source-bearing submissions on the inline request path. Cache submit
// issues the source calls before returning, including before the delayed source waits.
class RoundCountingCore final : public cache::CacheCore {
  std::shared_ptr<cache::RangeCache> core;
  std::shared_ptr<SourceDispatch> dispatch;
  const MeasuredDirectory* measured; // Names source files for the submitted intervals.
  std::map<cache::FileState*, std::string_view> names; // Stable source names for submitted slots.

public:
  struct Demand {
    std::string_view file;
    ReadExtent extent;
    PartKind kind;
    bool guarded = false; // Successful round result.
  };
private:
  struct TracedSubmission final : cache::CacheSubmission {
    cache::SubmissionHandle pending;
    std::shared_ptr<std::vector<Demand>> trace;
    explicit TracedSubmission(std::shared_ptr<std::vector<Demand>> trace) : trace(std::move(trace)) {}
    void finish(size_t slot, cache::CacheResult& result, RequestControl* caller) override {
      pending->finish(slot, result, caller);
      (*trace)[slot].guarded = !result.error;
    }
    void dropPending() noexcept override { pending->dropPending(); }
    void discard() noexcept override { delete this; }
  };
public:
  std::vector<std::shared_ptr<std::vector<Demand>>> demands; // Per-round storage also owned by completion.
  uint64_t rounds = 0;
  uint64_t sourceRounds = 0;
  uint64_t accountedCalls = 0;

  RoundCountingCore(std::shared_ptr<cache::RangeCache> core, std::shared_ptr<SourceDispatch> dispatch,
                    const MeasuredDirectory* measured = nullptr)
      : core(std::move(core)), dispatch(std::move(dispatch)), measured(measured) {}

  cache::ScopeOwner* admit(const std::shared_ptr<cache::CacheCore>& self, ReadRole role,
                           const std::shared_ptr<PinAccount>& account) override {
    return core->admit(self, role, account);
  }
  std::shared_ptr<cache::FileState> open(const ReadIdentity& id, uint64_t size,
      std::shared_ptr<ReadSource> source, std::shared_ptr<AllocationAccount> account) override {
    auto file = core->open(id, size, std::move(source), std::move(account));
    if (measured) {
      auto found = std::ranges::find_if(measured->files, [&](const auto& entry) {
        return entry.second->identity() == id;
      });
      require(found != measured->files.end(), "round trace file missing from source inventory");
      names.emplace(file.get(), found->first);
    }
    return file;
  }
  std::shared_ptr<cache::Ledger> createLedger(ReadRole role, std::shared_ptr<PinAccount> account,
      std::shared_ptr<cache::Ledger> parent) override {
    return core->createLedger(role, std::move(account), std::move(parent));
  }
  std::optional<ReadView> tryPin(cache::Ledger& ledger, cache::FileState& file,
                                ReadExtent extent, PartKind kind) override {
    return core->tryPin(ledger, file, extent, kind);
  }
  uint64_t readThroughBytes(cache::FileState& file) const noexcept override { return core->readThroughBytes(file); }
  cache::SubmitResult submit(cache::Ledger& ledger, std::span<const cache::CacheRead> required,
      std::span<const cache::CacheRead> advisory, std::span<cache::CacheResult> results, RequestControl* caller,
      const ReadContextPtr& context) noexcept override {
    std::unique_ptr<TracedSubmission> traced;
    try {
      if (measured && !required.empty()) {
        auto trace = std::make_shared<std::vector<Demand>>();
        trace->reserve(required.size());
        for (const auto& slot : required) trace->push_back({names.at(slot.file.get()), slot.extent, slot.kind});
        traced = std::make_unique<TracedSubmission>(trace);
        demands.push_back(std::move(trace));
      }
    } catch (...) { return {{}, std::current_exception()}; }
    uint64_t before = dispatch->calls.load();
    auto submitted = core->submit(ledger, required, advisory, results, caller, context);
    uint64_t calls = dispatch->calls.load() - before;
    ++rounds;
    sourceRounds += calls != 0;
    accountedCalls += calls;
    if (traced && !submitted.error && submitted.interruption == RequestControl::StopReason::NONE) {
      if (submitted.pending) {
        traced->pending = std::move(submitted.pending);
        submitted.pending.reset(traced.release());
      } else {
        for (size_t i = 0; i < results.size(); ++i) (*traced->trace)[i].guarded = !results[i].error;
      }
    }
    return submitted;
  }
  void adopt(cache::Ledger& parent, cache::Ledger& round) noexcept override { core->adopt(parent, round); }
  void release(cache::Ledger& ledger) noexcept override { core->release(ledger); }
  void finishedReading(cache::FileState& file, ReadExtent extent) noexcept override { core->finishedReading(file, extent); }
};

using Chunks = std::set<std::pair<std::string, uint64_t>>;
using FileSizes = std::map<std::string, uint64_t, std::less<>>;

void addChunks(Chunks& chunks, std::string_view file, uint64_t offset, uint64_t length, uint64_t chunk) {
  for (uint64_t start = offset / chunk * chunk; length && start < offset + length; start += chunk) {
    chunks.emplace(file, start);
  }
}

uint64_t chunkUnionBytes(const Chunks& chunks, const FileSizes& sizes, uint64_t chunk, bool charged = false) {
  uint64_t bytes = 0;
  for (const auto& [file, offset] : chunks) {
    uint64_t length = std::min(chunk, sizes.at(file) - offset);
    bytes += charged ? (length + 4095) / 4096 * 4096 : length;
  }
  return bytes;
}

struct BaselineExtents {
  std::map<std::string, int, std::less<>> segments;
  LogicalParts parts;
  std::vector<LogicalPart> landings; // Replacement ranges within the whole extent the request asks for.
  uint64_t idDictionary = 0;
  uint64_t idOrdinals = 0;
  std::map<std::string, std::vector<LogicalPart>, std::less<>> storedLandings;
  uint64_t directoryBytes = 0;
};

BaselineExtents baselineExtents(IndexReader& reader, const BaselineCell& cell, std::string_view label) {
  BaselineExtents result;
  TestReadScope scope;
  int index = 0;
  for (auto& seg : reader.segments()) {
    auto& postings = seg.postingsReader();
    auto& core = seg.segmentCore();
    core.forEachBaseFile([&](uint32_t filenum, uint64_t) {
      result.segments.emplace(Postings::getIndexFileName(core.segmentName(), filenum), index);
    });
    auto part = [&](const char* name, field_parts::Slice slice) {
      if (!slice.bytes) return;
      auto file = Postings::getIndexFileName(core.segmentName(), slice.location.filenum());
      result.parts[file].push_back({name, slice.location.offset(), slice.bytes});
      std::fprintf(stderr, "baseline_part %.*s %d %s %s %llu %llu\n", (int)label.size(), label.data(),
          index, file.c_str(), name, (unsigned long long)slice.location.offset(), (unsigned long long)slice.bytes);
    };
    auto& text = *postings.fieldInfo(body);
    part("term_blocks", text.terms()->dictionaryBlocks());
    part("term_offsets", text.termBlockOffsets());
    part("term_trie", text.termTrie());
    part("norms", text.normsValues(seg.maxDoc()));
    part("presence", text.docsBitmap());
    if (!unit_tests && cell.shape == Shape::RARE_AND) {
      auto bytes = text.terms()->dictionaryBlocks().bytes + text.termBlockOffsets().bytes;
      require(cell.large == (bytes > TermReadResolver::SMALL_DICTIONARY_BYTES), "wrong conjunction dictionary size");
    }

    MemPool pool;
    TermsEnum terms(pool, postings, text);
    std::array names = {witness, siblings[0], siblings[1]};
    for (auto name : names) {
      bool found = terms.seek(name);
      std::fprintf(stderr, "baseline_term %.*s %d %s %d %lld\n", (int)label.size(), label.data(), index, name,
          found ? terms.docFreq() : 0, found ? (long long)terms.totalTermFreq() : 0);
      if (!found) continue;
      TermsEnum::PostingsFacts facts;
      terms.postingsFacts(facts);
      part(name == witness ? "witness_docs" : name == siblings[0] ? "first_docs" : "second_docs", facts.docs);
      part(name == witness ? "witness_pos" : name == siblings[0] ? "first_pos" : "second_pos", facts.positions);
      if (!unit_tests && cell.shape == Shape::ABSENT_PHRASE && name != witness) {
        for (auto slice : {facts.docs, facts.positions}) {
          constexpr uint64_t largeChunk = 65536;
          uint64_t firstFull = (slice.location.offset() + largeChunk - 1) / largeChunk;
          uint64_t endFull = (slice.location.offset() + slice.bytes) / largeChunk;
          require(endFull >= firstFull + 2, "phrase sibling needs exclusive 64 KiB chunks");
        }
      }
      if (cell.shape != Shape::FAR_SEEK || name != siblings[0]) continue;
      auto state = terms.postingsState();
      DocsOnlyEnum iter(state);
      int64_t tableBytes = terms.groupMetadataBytes();
      auto docs = facts.docs;
      int64_t bodyEnd = docs.bytes - tableBytes;
      int32_t groups = PostingsGroupTable::groupCount(state.docFreq);
      require(groups > 0, "far-seek common term has no group table");
      auto add = [&](int64_t start, int64_t end) {
        result.landings.push_back({"far_read", docs.location.offset() + start, (uint64_t)(end - start)});
      };
      add(bodyEnd, docs.bytes);
      auto entryBytes = PostingsGroupTable::entryBytes(state.hasFreqs, state.hasPositions);
      const char* table = state.docIS.ptr(state.docsEnd - groups * entryBytes);
      auto offset = [&](int32_t g) {
        return g == groups ? bodyEnd : (int64_t)PostingsGroupTable::read<5>(table + g * entryBytes + 4);
      };
      int32_t from = 0;
      for (int32_t doc : farLandings(seg.maxDoc())) {
        require(iter.advance(doc) == doc, "far-seek landing does not match");
        from = iter.groupContainingFrom(from, doc);
        add(offset(from), offset(from + 1));
        std::fprintf(stderr, "baseline_landing %.*s %d %d %d\n", (int)label.size(), label.data(), doc, from, groups);
      }
    }
    if (cell.shape == Shape::ABSENT_PHRASE || cell.shape == Shape::RARE_AND) {
      require(terms.seek(siblings[0]) && terms.seek(siblings[1]) && terms.seek(witness) == !cell.dead(index),
              "witness missing/present in the wrong segment");
    }
    if (cell.shape == Shape::SMALL_PAGE) {
      auto& id = *postings.fieldInfo("id");
      const auto* storedField = postings.fieldInfo(Postings::STORED_DEFAULT_RESOURCE);
      require(storedField && storedField->stored(), "missing stored resource");
      auto& stored = *storedField->stored();
      auto values = id.ordColumn()->values();
      require(id.ordColumn()->mode == field_parts::OrdMode::DIRECT
          && id.ordColumn()->indexing == field_parts::OrdIndexing::DOC_ID, "expected a DIRECT id column");
      result.idDictionary = id.terms()->dictionaryBlocks().bytes;
      result.idOrdinals = values.bytes;
      part("id_blocks", id.terms()->dictionaryBlocks());
      part("id_offsets", id.termBlockOffsets());
      part("id_ordinals", values);
      part("stored_chunks", stored.chunks());
      part("stored_first_docs", stored.firstDocs);
      part("stored_offsets", stored.chunkOffsets);
      part("stored_dictionary", stored.dictionary());
      part("stored_names", stored.names());
      if (cell.stored) {
        StoredFieldsReader storedReader(postings, *storedField);
        std::vector<int64_t> firstDocs, offsets;
        storedReader.readChunkDirectory(firstDocs, offsets);
        offsets.push_back(stored.chunksBytes);
        auto file = Postings::getIndexFileName(core.segmentName(), stored.location.filenum());
        auto& hits = result.storedLandings[file];
        int chunk = 0;
        int previous = -1;
        for (int doc : storedHits(cell, seg.maxDoc())) {
          while (chunk + 1 < stored.numChunks && firstDocs[chunk + 1] <= doc) ++chunk;
          if (chunk == previous) continue;
          hits.push_back({"hit_chunks", stored.location.offset() + offsets[chunk],
                          (uint64_t)(offsets[chunk + 1] - offsets[chunk])});
          previous = chunk;
        }
        result.directoryBytes += stored.firstDocs.bytes + stored.chunkOffsets.bytes;
      } else {
        uint64_t width = std::bit_width((uint64_t)id.indexedTotals().numTerms);
        // Enumerate the required packed bytes independently of the reader.
        for (int doc : storedHits(cell, seg.maxDoc())) {
          uint64_t first = doc * width / 8;
          uint64_t end = ((doc + 1) * width + 7) / 8;
          result.landings.push_back({"hit_ordinals", values.location.offset() + first, end - first});
        }
      }
    }
    ++index;
  }
  return result;
}

struct BaselineSample {
  Sample source;
  uint64_t pins = 0;
  uint64_t charge = 0;
  uint64_t admissions = 0;
  uint64_t gap = 0;
  uint64_t repeat = 0;
  uint64_t termRounds = 0;
  uint64_t retrievalWaves = 0;
  uint64_t decodes = 0;
  uint64_t sourceRounds = 0;
  uint64_t rounds = 0;
  std::string error;
  std::string warmError;
};

struct Footprints {
  uint64_t consumed = 0;
  uint64_t projected = 0;
  uint64_t parentProjected = 0;
  uint64_t open = 0;
  uint64_t overhead = 0;
  uint64_t cap = 0;
};

Footprints baselineFootprints(const BaselineCell& cell, const BaselineExtents& extents, const LogicalTrace& trace,
                             const Chunks& opened, const FileSizes& sizes, uint64_t chunk, uint64_t overhead,
                             std::string_view label) {
  Chunks projected, consumed;
  bool replaced = false;
  using BodyRanges = std::map<std::string, std::vector<std::pair<uint64_t, uint64_t>>, std::less<>>;
  BodyRanges actualBodies, expectedBodies, actualOrdinals, expectedOrdinals;
  bool idPage = cell.shape == Shape::SMALL_PAGE && !cell.stored;
  for (const auto& [file, hits] : extents.storedLandings) {
    for (const auto& hit : hits) expectedBodies[file].emplace_back(hit.offset, hit.offset + hit.bytes);
  }
  for (const auto& [file, extent, kind, input] : trace.entries()) {
    int index = extents.segments.contains(file) ? extents.segments.at(file) : -1;
    bool deadPhrasePart = cell.shape == Shape::OR_ABSENT_PHRASE && extents.parts.contains(file)
        && std::ranges::any_of(extents.parts.at(file), [&](const LogicalPart& part) {
          auto name = std::string_view(part.name);
          return (name.starts_with("first_") || name.starts_with("second_") || name == "norms" || name == "presence")
              && extent.offset() == part.offset && extent.length() == part.bytes;
        });
    bool dead = (deadPhrasePart || (index >= 0 && cell.dead(index)))
        && (kind == PartKind::DOCS || kind == PartKind::POSITIONS || kind == PartKind::NORMS || kind == PartKind::DOCS_BITMAP);
    std::fprintf(stderr, "baseline_ask %.*s %d %s %s %llu %llu %d\n", (int)label.size(), label.data(),
        index, file.c_str(), logicalKindNames[(size_t)kind], (unsigned long long)extent.offset(),
        (unsigned long long)extent.length(), dead);
    addChunks(projected, file, extent.offset(), extent.protectedLength(), chunk);
    if (dead) continue;
    const char* windowed = nullptr;
    if (cell.shape == Shape::FAR_SEEK && kind == PartKind::DOCS) windowed = "first_docs";
    if (idPage && kind == PartKind::COLUMN && extents.parts.contains(file) &&
        std::ranges::any_of(extents.parts.at(file), [&](const LogicalPart& part) {
          return std::string_view(part.name) == "id_ordinals" && extent.offset() >= part.offset
              && extent.end() <= part.offset + part.bytes;
        })) {
      actualOrdinals[file].emplace_back(extent.offset(), extent.end());
      continue;
    }
    if (cell.stored && kind == PartKind::STORED && extents.parts.contains(file)) {
      bool body = std::ranges::any_of(extents.parts.at(file), [&](const LogicalPart& part) {
        return std::string_view(part.name) == "stored_chunks"
            && extent.offset() >= part.offset && extent.end() <= part.offset + part.bytes;
      });
      if (body) {
        actualBodies[file].emplace_back(extent.offset(), extent.end());
        continue;
      }
    }
    bool replace = windowed && extents.parts.contains(file)
        && std::ranges::any_of(extents.parts.at(file), [&](const LogicalPart& part) {
          return std::string_view(part.name) == windowed && extent.offset() == part.offset && extent.length() == part.bytes;
        });
    if (replace) {
      replaced = true;
      for (const auto& part : extents.landings) {
        std::fprintf(stderr, "baseline_needed %.*s %s %s %llu %llu\n", (int)label.size(), label.data(),
            file.c_str(), part.name, (unsigned long long)part.offset, (unsigned long long)part.bytes);
        ReadExtent need(extent.fileSize(), part.offset, part.bytes);
        addChunks(consumed, file, part.offset, need.protectedLength(), chunk);
      }
    } else {
      addChunks(consumed, file, extent.offset(), extent.protectedLength(), chunk);
    }
  }
  auto unite = [](BodyRanges& ranges) {
    for (auto& [file, parts] : ranges) {
      std::ranges::sort(parts);
      size_t out = 0;
      for (auto [start, end] : parts) {
        if (out && start <= parts[out - 1].second) parts[out - 1].second = std::max(parts[out - 1].second, end);
        else parts[out++] = {start, end};
      }
      parts.resize(out);
    }
  };
  unite(actualBodies);
  unite(expectedBodies);
  require(actualBodies == expectedBodies, "stored body asks differ from the hit chunk union");
  if (idPage) {
    for (const auto& [file, parts] : extents.parts) {
      if (!std::ranges::any_of(parts, [](const LogicalPart& part) {
        return std::string_view(part.name) == "id_ordinals";
      })) continue;
      for (const auto& point : extents.landings) {
        ReadExtent need(sizes.at(file), point.offset, point.bytes);
        addChunks(consumed, file, point.offset, need.protectedLength(), chunk);
        expectedOrdinals[file].emplace_back(point.offset, point.offset + point.bytes);
      }
    }
    unite(actualOrdinals);
    unite(expectedOrdinals);
    require(actualOrdinals == expectedOrdinals, "ordinal asks differ from the hit window union");
  }
  for (const auto& [file, hits] : extents.storedLandings) {
    for (const auto& hit : hits) {
      ReadExtent extent(sizes.at(file), hit.offset, hit.bytes);
      addChunks(consumed, file, hit.offset, extent.protectedLength(), chunk);
    }
  }
  // Reconstruct the parent's asks for sizing. The measured union still comes from the trace.
  Chunks parentProjected = projected;
  for (const auto& [file, parts] : extents.parts) {
    for (const auto& part : parts) {
      std::string_view name(part.name);
      bool oldStored = cell.stored && (name == "stored_chunks" || name == "stored_first_docs"
          || name == "stored_offsets" || name == "stored_names" || name == "stored_dictionary");
      bool oldId = idPage && name == "id_ordinals";
      bool deadTerm = (cell.dead(extents.segments.at(file)) || cell.shape == Shape::OR_ABSENT_PHRASE)
          && (name == "first_docs" || name == "second_docs" || name == "norms" || name == "presence"
              || ((cell.shape == Shape::ABSENT_PHRASE || cell.shape == Shape::OR_ABSENT_PHRASE)
                  && (name == "first_pos" || name == "second_pos")));
      if (oldStored || oldId || deadTerm) {
        ReadExtent extent(sizes.at(file), part.offset, part.bytes);
        addChunks(parentProjected, file, part.offset, extent.protectedLength(), chunk);
      }
      if (oldStored && name != "stored_chunks") {
        ReadExtent extent(sizes.at(file), part.offset, part.bytes);
        addChunks(consumed, file, part.offset, extent.protectedLength(), chunk);
      }
    }
  }
  require(extents.landings.empty() || replaced || idPage, "whole extent missing from ample trace");
  Footprints result;
  result.consumed = chunkUnionBytes(consumed, sizes, chunk);
  result.projected = chunkUnionBytes(projected, sizes, chunk);
  result.parentProjected = chunkUnionBytes(parentProjected, sizes, chunk);
  result.open = chunkUnionBytes(opened, sizes, chunk);
  result.overhead = overhead;
  require(std::ranges::includes(projected, consumed), "consumed union exceeds projected union");
  consumed.insert(opened.begin(), opened.end());
  parentProjected.insert(opened.begin(), opened.end());
  uint64_t low = overhead + chunkUnionBytes(consumed, sizes, chunk, true);
  uint64_t high = overhead + chunkUnionBytes(parentProjected, sizes, chunk, true);
  if (!unit_tests && !cell.present) require(high > low + chunk, "alignment erased the requested cache gap");
  result.cap = cell.present || high == low ? high + 2 * chunk : low + (high - low) / 2;
  if (!unit_tests && cell.stored && cell.segments == 1 && !cell.scattered) {
    require(result.projected <= (chunk == 4096 ? 36892 : 196636), "clustered stored union exceeds its budget");
  }
  if (!unit_tests && cell.shape == Shape::SMALL_PAGE && !cell.stored) {
    require(result.cap < std::min(extents.idDictionary, extents.idOrdinals),
            "small-page extent fits its constrained capacity: " + std::to_string(result.cap));
  }
  return result;
}

void constrainedBaseline(benchmark::State& state, BaselineCell cell, uint64_t chunk, bool constrained) {
  int docs = cell.stored && cell.segments > 1 ? 8192 : baselineDocs(cell.shape);
  if (unit_tests && cell.stored) docs = 2048;
  auto label = std::format("{}/segments:{}/dict:{}/chunk:{}/{}", cell.name, cell.segments,
      cell.large ? "large" : "small", chunk, constrained ? "constrained" : "ample");
  LuxirConfig config;
  config.index.max_ram_mb = 2048;
  LuxirNode node(config);
  CollectionHelper helper(node);
  {
    auto saved = OrdColWriterSettings::setFormatOverrideForTests(
        cell.shape == Shape::SMALL_PAGE ? OrdFormat::DIRECT : OrdFormat::AUTO);
    auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
    buildBaseline(helper, cell, docs);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto ram = std::make_shared<RAMDir>();
  FileSizes sizes;
  uint64_t indexBytes = 0;
  for (const auto& file : snapshot.files) {
    sizes.emplace(file.name, file.size);
    indexBytes += file.size;
    ram->copyFile(writer->dir, file.name);
  }
  auto direct = std::make_shared<IndexReader>(*ram, snapshot);
  require(direct->segments().size() == (size_t)cell.segments
      && direct->liveDocs() == (int64_t)cell.segments * (docs - 1), "wrong baseline segment or live layout");
  auto extents = baselineExtents(*direct, cell, label);
  for (const auto& segment : direct->segments()) {
    auto prefix = Postings::getIndexFileName(segment.segmentCore().segmentName(), "__L");
    for (const auto& [file, _] : sizes) {
      if (file.starts_with(prefix)) extents.segments.emplace(file, segment.ord);
    }
  }
  auto& engine = helper.getSearchEngine();
  require(engine.requestPinBytes() == 0, "baseline requires a zero request pin limit");
  bool ids = cell.shape == Shape::SMALL_PAGE && !cell.stored;
  auto run = [&](const std::shared_ptr<IndexReader>& reader, bool withIds, bool withStored) {
    auto req = request(engine, reader, cell.shape, withIds, cell.commonFirst, withStored);
    // At unit scale a 64 KiB scoring read can cover the entire ordinal column.
    req->testForceOrdinalPoints = unit_tests && ids;
    return req;
  };
  auto directRequest = run(direct, ids, cell.stored);
  {
    SkipStatsScope stats;
    directRequest->execute(-2);
    std::fprintf(stderr, "baseline_direct %s %lld %lld %lld\n", label.c_str(), (long long)SkipStats::l1GroupSteps,
        (long long)SkipStats::groupTableConsults, (long long)SkipStats::docBlocksDecoded);
  }
  auto expected = answer(*directRequest, "q", ids, cell.stored);
  auto identity = run(direct, true, false);
  identity->execute(-2);
  auto expectedIds = answer(*identity, "q", true);
  int64_t matches = cell.shape == Shape::ABSENT_PHRASE ? (cell.present ? witnessDocs : 0)
      : cell.shape == Shape::RARE_AND ? witnessDocs * (cell.present ? cell.segments : 1)
      : cell.shape == Shape::FAR_SEEK ? (int64_t)farLandings(docs).size()
      : cell.shape == Shape::OR_ABSENT_PHRASE ? witnessDocs : pageHits;
  require(expected.matches == matches && expectedIds.matches == matches
      && expected.hits.size() == (size_t)std::min<int64_t>(matches, pageHits),
      std::format("unexpected direct hit count: matches {} and {}, {} hits, expected {}",
                  expected.matches, expectedIds.matches, expected.hits.size(), matches));
  if (cell.shape == Shape::ABSENT_PHRASE && cell.present) {
    for (int i = 0; i < pageHits; ++i) require(expectedIds.hits[i].first == docId(0, i), "unexpected twin hit order");
  }

  cache::CacheOptions options;
  options.capacityBytes = 2 * indexBytes + (64ULL << 20);
  options.chunkBytes = chunk;
  options.headroom = false;
  options.evict = true;
  options.reclaimReserveBytes = 0;
  options.mergeGapBytes = envNumber("LUXIR_BENCH_COLD_GAP", "0");
  Footprints footprint;
  auto sample = [&](ReadDelay delay, bool probe, size_t iteration) {
    auto counted = std::make_shared<MeasuredDirectory>(ram, snapshot.files, delay);
    auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
    auto core = std::make_shared<RoundCountingCore>(storage->engine(), counted->dispatch);
    auto trace = probe ? std::make_shared<LogicalTrace>() : nullptr;
    TracedCacheDirectory directory(counted, trace, core, storage->memory());
    std::vector<std::shared_ptr<InputFile>> files;
    for (const auto& entry : snapshot.files) files.push_back(directory.openFile(entry.name, {.size = entry.size}));
    auto reader = std::make_shared<IndexReader>(directory, snapshot);
    auto beforeStats = storage->engine()->stats();
    auto open = counted->mark();
    counted->dispatch->resetPeak();
    core->rounds = core->sourceRounds = core->accountedCalls = 0;
    if (trace) trace->clear();
    std::map<const InputFile*, std::string> names;
    if (probe) {
      for (auto& segment : reader->segments()) {
        auto& seg = segment.segmentCore();
        seg.forEachBaseFile([&](uint32_t number, uint64_t) {
          names.emplace(seg.getFile(number), Postings::getIndexFileName(seg.segmentName(), number));
        });
      }
    }
    unsigned wave = 0;
    auto logWave = [&](const TermReadResolver::WaveEvent& event) {
      if (event.phase == TermReadResolver::WaveEvent::Phase::SEALED) {
        ++wave;
        for (const auto& recipient : event.recipients) {
          auto range = event.frontier[recipient.slot].range;
          auto term = recipient.term ? *recipient.term : "-";
          std::fprintf(stderr, "baseline_recipient %s %u %zu %.*s %.*s %s %s %llu %llu\n",
              label.c_str(), wave, recipient.segment, (int)recipient.field.size(), recipient.field.data(),
              (int)term.size(), term.data(), names.at(&range.file()).c_str(), logicalKindNames[(size_t)range.kind()],
              (unsigned long long)range.extent().offset(), (unsigned long long)range.extent().length());
        }
      }
    };
    TermReadResolver::Observer observer(logWave);
    std::optional<LocalReqHandle> coldOwner(run(reader, ids, cell.stored));
    auto& cold = *coldOwner;
    BaselineSample result;
    {
      if (cell.stored || ids) {
        Signal::listen("retrievalReadWave", [&](void*, void*, void*) -> void* {
          ++result.retrievalWaves;
          return nullptr;
        });
        Signal::listen("retrievalStoredChunkDecoded", [&](void*, void*, void*) -> void* {
          ++result.decodes;
          return nullptr;
        });
      }
      auto unlisten = scope_guard([&] {
        if (cell.stored || ids) {
          Signal::unlisten("retrievalReadWave");
          Signal::unlisten("retrievalStoredChunkDecoded");
        }
      });
      auto* previous = probe ? TermReadResolver::setObserverForTests(&observer) : nullptr;
      auto restore = scope_guard([&] { if (probe) TermReadResolver::setObserverForTests(previous); });
      SkipStatsScope stats;
      auto start = std::chrono::steady_clock::now();
      cold->execute(-2);
      result.source.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
      result.termRounds = SkipStats::termReadRounds;
    }
    require(!beforeStats.headroom && std::string_view(cold->readScope.protection()) == "recorded",
            "request did not use recording mode");
    result.pins = cold->readPinnedPeak();
    result.rounds = core->rounds;
    result.sourceRounds = core->sourceRounds;
    uint64_t accountedCalls = core->accountedCalls;
    auto coldStats = storage->engine()->stats();
    result.charge = coldStats.peakChargedBytes;
    result.admissions = coldStats.admissionFailures - beforeStats.admissionFailures;
    result.gap = coldStats.gapBytes - beforeStats.gapBytes;
    auto coldMark = counted->mark();
    result.source.peak = counted->dispatch->peakConcurrency();
    if (cell.stored) {
      require(cold->ok(), cold->errorMsg());
      require(result.admissions == 0, "stored retrieval failed cache admission");
      uint64_t hitChunks = 0;
      for (const auto& [file, hits] : extents.storedLandings) hitChunks += hits.size();
      require(result.decodes == hitChunks, "stored retrieval did not decode once per hit chunk");
      require(result.retrievalWaves <= 2, "stored retrieval exceeded two waits");
      if (cell.isolateStored) require(result.retrievalWaves == 2, "isolated stored retrieval did not take two waits");
    }
    if (ids) {
      require(cold->ok(), cold->errorMsg());
      require(result.admissions == 0, "ordinal retrieval failed cache admission");
    }
    if (cold->ok()) {
      require(answer(*cold, "q", ids, cell.stored) == expected, "baseline differs from direct");
    } else {
      result.error = cold->errorCode() + " " + cold->errorMsg();
      require(!probe && constrained && !cell.present, result.error);
    }
    Chunks opened, fetched;
    for (const auto& [file, after] : coldMark) {
      auto before = open.at(file).submissions.size();
      for (size_t i = 0; i < after.submissions.size(); ++i) {
        auto op = after.submissions[i];
        addChunks(i < before ? opened : fetched, file, op.offset, op.length, chunk);
      }
    }
    if (probe) {
      uint64_t overhead = std::max(beforeStats.peakChargedBytes - beforeStats.residentBytes,
                                  coldStats.peakChargedBytes - coldStats.residentBytes);
      footprint = baselineFootprints(cell, extents, *trace, opened, sizes, chunk, overhead, label);
    }
    // Release request pins before measuring the repeat on the same reader/cache.
    coldOwner.reset();
    auto warm = run(reader, ids, cell.stored);
    warm->execute(-2);
    if (warm->ok()) require(answer(*warm, "q", ids, cell.stored) == expected, "warm answer differs from direct");
    else result.warmError = warm->errorCode() + " " + warm->errorMsg();
    std::map<std::string_view, uint64_t> logicalBytes;
    collect(result.source, open, coldMark, counted->mark(), label, probe || !iteration, {}, logicalBytes);
    require(accountedCalls == result.source.calls, "source call escaped its submitting frontier");
    uint64_t unique = chunkUnionBytes(fetched, sizes, chunk);
    require(result.source.bytes >= unique, "source read was not cache chunk aligned");
    result.repeat = result.source.bytes - unique;
    if (probe) {
      require(warm->ok(), "ample warm request failed");
      auto cachedIds = run(reader, true, false);
      cachedIds->execute(-2);
      require(answer(*cachedIds, "q", true) == expectedIds, "ordered ids differ from direct");
    } else {
      std::fprintf(stderr, "baseline_sample %s %zu %.6f %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %s | %s\n",
          label.c_str(), iteration, result.source.seconds * 1000,
          (unsigned long long)result.source.bytes, (unsigned long long)result.source.calls,
          (unsigned long long)result.source.ops, (unsigned long long)result.termRounds,
          (unsigned long long)result.sourceRounds, (unsigned long long)result.rounds,
          (unsigned long long)result.pins, (unsigned long long)result.charge, (unsigned long long)result.admissions,
          (unsigned long long)result.repeat, (unsigned long long)result.gap,
          (unsigned long long)result.source.warmCalls, result.error.empty() ? "ok" : result.error.c_str(),
          result.warmError.empty() ? "ok" : result.warmError.c_str());
    }
    return result;
  };

  sample({}, true, 0);
  if (constrained) {
    options.capacityBytes = footprint.cap;
    // Allow an exact replay at the parent's cap, including its measured cache overhead.
    if (ids && !env("LUXIR_BENCH_ID_CAP").empty()) {
      options.capacityBytes = envNumber("LUXIR_BENCH_ID_CAP", "");
    }
    if (cell.stored && !env("LUXIR_BENCH_STORED_CAP").empty()) {
      options.capacityBytes = envNumber("LUXIR_BENCH_STORED_CAP", "");
    }
  }
  std::fprintf(stderr, "baseline_budget %s %d %llu %llu %llu %llu %llu %llu %llu\n", label.c_str(), docs,
      (unsigned long long)indexBytes, (unsigned long long)options.capacityBytes,
      (unsigned long long)footprint.consumed, (unsigned long long)footprint.projected,
      (unsigned long long)footprint.open, (unsigned long long)footprint.overhead, (unsigned long long)footprint.cap);
  auto delay = sourceDelay();
  std::vector<BaselineSample> samples;
  for (auto _ : state) {
    auto entry = sample(delay, false, samples.size());
    state.SetIterationTime(entry.source.seconds);
    samples.push_back(std::move(entry));
  }
  if (samples.empty()) return;
  std::ranges::sort(samples, {}, [](const BaselineSample& s) { return s.source.seconds; });
  const auto& med = samples[samples.size() / 2];
  state.counters["median_ms"] = 500 * (med.source.seconds + samples[(samples.size() - 1) / 2].source.seconds);
  state.counters["cap"] = options.capacityBytes;
  state.counters["C"] = footprint.consumed;
  if (cell.stored) {
    uint64_t bytes = 0, chunks = 0;
    for (const auto& [file, hits] : extents.storedLandings) {
      chunks += hits.size();
      for (const auto& hit : hits) bytes += hit.bytes;
    }
    state.counters["hit_body_bytes"] = bytes;
    state.counters["hit_chunks"] = chunks;
    state.counters["directory_bytes"] = extents.directoryBytes;
  }
  state.counters["U"] = footprint.projected;
  state.counters["parent_U"] = footprint.parentProjected;
  state.counters["calls"] = med.source.calls;
  state.counters["ops"] = med.source.ops;
  state.counters["bytes"] = med.source.bytes;
  state.counters["term_rounds"] = med.termRounds;
  state.counters["source_rounds"] = med.sourceRounds;
  if (cell.stored || ids) state.counters["retrieval_waves"] = med.retrievalWaves;
  if (cell.stored) state.counters["decodes"] = med.decodes;
  state.counters["submit_rounds"] = med.rounds;
  state.counters["pinned_peak"] = med.pins;
  state.counters["cache_peak"] = med.charge;
  state.counters["admission_failures"] = med.admissions;
  state.counters["repeat_bytes"] = med.repeat;
  state.counters["gap_bytes"] = med.gap;
  state.counters["warm_calls"] = med.source.warmCalls;
  state.counters["parity"] = med.error.empty();
}

enum class OrdinalWarm { NONE, OFFSETS, ALL };

// Count source-backed rounds from the start of retrieval, after ranking.
void ordinalPage(benchmark::State& state, int segments, bool large, OrdFormat format, bool residual, bool sparse,
                 OrdinalWarm warm = OrdinalWarm::NONE) {
  LuxirNode node;
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(segments + 2);
  auto saved = OrdColWriterSettings::setFormatOverrideForTests(format);
  {
    auto restore = scope_guard([&] { OrdColWriterSettings::setFormatOverrideForTests(saved); });
    SplitMix64 rng(73);
    int count = large ? 12288 : 2048;
    for (int seg = 0; seg < segments; ++seg) {
      std::vector<Doc> docs;
      int first = large ? 4601 : 901;
      for (int doc = 0; doc < count; ++doc) {
        int key = residual && doc % 4 < 2 ? doc ^ 1 : doc;
        auto value = std::format("{:02}-{:05}", seg, key);
        if (large) {
          for (int j = 0; j < 4; ++j) std::format_to(std::back_inserter(value), "{:016x}", rng());
        }
        // Two hits per segment, one missing in the sparse case.
        bool hit = doc == first || doc == first + 1;
        auto row = flatdoc("id", value, "body_w", hit ? "needle" : "filler", "tail_i", (int64_t)rng());
        if (sparse && doc % 4 != 2) row.emplace_back("label_s", value);
        docs.push_back(std::move(row));
      }
      require(helper.indexAll(docs, UpdateMessage::COMMIT).success, "ordinal page indexing failed");
    }
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  const char* name = sparse ? "label_s" : "id";
  using Ask = std::tuple<std::string, PartKind, uint64_t, uint64_t>;
  std::set<Ask> required, coldWhole, coldTable;
  std::set<std::array<Ask, 2>> warmCovers;
  std::optional<Ask> halfWarmOffsets;
  uint64_t chunk = envNumber("LUXIR_BENCH_ID_CHUNK", "4096");
  for (auto& seg : direct->segments()) {
    TestReadScope scope;
    auto& reader = seg.postingsReader();
    auto& field = *reader.fieldInfo(name);
    auto& column = *field.ordColumn();
    require(column.indexing == field_parts::OrdIndexing::DOC_ID && (field.docsWithField != seg.maxDoc()) == sparse,
            "wrong ordinal indexing");
    require((column.mode == field_parts::OrdMode::DIRECT) == (format == OrdFormat::DIRECT), "wrong ordinal codec");
    require(format == OrdFormat::DIRECT || (column.valuesBytes != 0) == residual, "wrong residual layout");
    auto blocks = field.terms()->dictionaryBlocks();
    auto offsets = field.termBlockOffsets();
    require((blocks.bytes + offsets.bytes > 65536) == large && offsets.bytes <= 8192, "wrong dictionary size");
    auto ask = [&](PartKind kind, field_parts::Slice slice) {
      return Ask(Postings::getIndexFileName(reader.core().segmentName(), slice.location.filenum()),
                 kind, slice.location.offset(), slice.bytes);
    };
    auto add = [&](std::set<Ask>& ranges, PartKind kind, field_parts::Slice slice) {
      if (slice.bytes) ranges.insert(ask(kind, slice));
    };
    if (warm == OrdinalWarm::OFFSETS && !halfWarmOffsets) {
      halfWarmOffsets = ask(PartKind::TERM_OFFSETS, offsets);
    }
    if (!large) {
      add(coldWhole, PartKind::TERM_BLOCKS, blocks);
      add(coldWhole, PartKind::TERM_OFFSETS, offsets);
    }
    if (offsets.bytes <= 8192) add(coldTable, PartKind::TERM_OFFSETS, offsets);
    if (blocks.end() == offsets.location) {
      auto tail = reader.core().part(offsets.bytes ? offsets : blocks, PartKind::CONTROL).whole().extent();
      auto begin = blocks.location.offset() / chunk * chunk;
      auto end = (tail.offset() + tail.protectedLength() + chunk - 1) / chunk * chunk;
      auto charge = std::min(end, (tail.fileSize() + 4095) / 4096 * 4096) - begin;
      uint64_t limit = 2 * std::min(2, field.termBlockCount());
      if ((end - begin) / chunk <= limit && charge <= 512 * 1024) {
        warmCovers.insert(std::array{ask(PartKind::TERM_BLOCKS, blocks), ask(PartKind::TERM_OFFSETS, offsets)});
      }
    }
    MemPool pool;
    TermsEnum terms(pool, reader, field);
    OrdColReader ords(reader, field);
    auto metadata = field.ordBlockMetadata(seg.maxDoc());
    add(required, PartKind::COLUMN_INDEX, metadata);
    int first = large ? 4601 : 901;
    for (int doc : {first, first + 1}) {
      auto values = column.values();
      uint64_t index = doc, width = std::bit_width((uint64_t)field.indexedTotals().numTerms), base = 0;
      if (format == OrdFormat::PREDICTED) {
        auto record = metadata.subSlice(doc / 4096 * 32, 32);
        OrdColumnFormat::PredictedBlockInfo info;
        memcpy(&info, reader.core().slice(record, PartKind::COLUMN_INDEX).data(), sizeof(info));
        base = info.payloadOffset;
        width = info.bits;
        index %= 4096;
      }
      if (width) {
        uint64_t start = index * width / 8;
        uint64_t end = ((index + 1) * width + 7) / 8;
        add(required, PartKind::COLUMN, values.subSlice(base + start, end - start));
      }
      int ord = ords.ordAt(doc);
      if (!ord) continue;
      int block = terms.blockForOrd(ord - 1).ordinal;
      add(required, PartKind::TERM_BLOCKS, terms.blockPart(block).slice);
      auto [start, bytes] = terms.offsetWindow(block, terms.offsetBit(block));
      add(required, PartKind::TERM_OFFSETS, offsets.subSlice(start, bytes));
    }
  }
  bool validate = warm != OrdinalWarm::NONE || env("LUXIR_BENCH_ORDINAL_VALIDATE") == "1";
  bool suppressInline = warm == OrdinalWarm::OFFSETS && env("LUXIR_BENCH_DROP_INLINE") == "1";
  auto run = [&](const auto& reader, bool project) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->testForceOrdinalPoints = validate;
    req->topDocs("q").matchQuery(body, "needle").withStats().fields({project ? name : "_score_"}).limit(2 * segments)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    require(req->ok(), req->errorMsg());
    require(req->getMatchCount("q") == 2 * segments, "wrong hit count");
    return req;
  };
  auto expected = run(direct, true);
  uint64_t waits = 0, fetchedBytes = 0, fetchedRanges = 0;
  uint64_t attempts = 0, demandedBytes = 0, guardedBytes = 0, guardedViews = 0;
  uint64_t inlineGuardedBytes = 0, inlineGuardedViews = 0;
  auto unite = [](const std::set<Ask>& ranges) {
    std::vector<Ask> merged;
    for (const auto& [file, kind, start, bytes] : ranges) {
      if (!merged.empty() && std::get<0>(merged.back()) == file && std::get<1>(merged.back()) == kind) {
        auto& [_, ignored, first, length] = merged.back();
        if (start <= first + length) {
          length = std::max(first + length, start + bytes) - first;
          continue;
        }
      }
      merged.emplace_back(file, kind, start, bytes);
    }
    return merged;
  };
  auto contains = [](const std::vector<Ask>& allow, const Ask& range) {
    const auto& [file, kind, start, length] = range;
    return std::ranges::any_of(allow, [&](const Ask& part) {
      const auto& [name, type, first, bytes] = part;
      return file == name && kind == type && start >= first && start + length <= first + bytes;
    });
  };
  auto needs = unite(required);
  auto describe = [](const Ask& range) {
    const auto& [file, kind, start, bytes] = range;
    return std::format("{} {} {} +{}", file, logicalKindNames[(size_t)kind], start, bytes);
  };
  auto delay = sourceDelay();
  for (auto _ : state) {
    auto counted = std::make_shared<MeasuredDirectory>(source, snapshot.files, delay);
    cache::CacheOptions options;
    options.capacityBytes = 128ULL << 20;
    options.chunkBytes = chunk;
    options.reclaimReserveBytes = 0;
    if (validate) options.headroom = false;
    auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
    auto core = std::make_shared<RoundCountingCore>(storage->engine(), counted->dispatch, counted.get());
    auto trace = std::make_shared<LogicalTrace>(true);
    TracedCacheDirectory directory(counted, trace, core, storage->memory());
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    run(cached, false);
    if (warm == OrdinalWarm::ALL) run(cached, true);
    if (warm == OrdinalWarm::OFFSETS) {
      TestReadScope scope;
      for (auto& segment : cached->segments()) {
        auto& reader = segment.postingsReader();
        reader.core().slice(reader.fieldInfo(name)->termBlockOffsets(), PartKind::TERM_OFFSETS);
      }
    }
    auto before = counted->mark();
    core->sourceRounds = 0;
    trace->clear();
    OrdinalReadObserver observer = [&](const ReadRange& range) { trace->recordGuards(std::span(&range, 1)); };
    auto clear = scope_guard([] {
      ordinalReadObserver.store(nullptr, std::memory_order_release);
      Signal::unlisten("retrievalBatch");
      Signal::unlisten("retrievalDictionaryGuarded");
    });
    Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* {
      trace->clear();
      core->demands.clear();
      core->sourceRounds = 0;
      before = counted->mark();
      return nullptr;
    });
    Signal::listen("retrievalDictionaryGuarded", [&](void* ranges, void*, void*) -> void* {
      trace->recordGuards(*(std::span<ReadRange>*)ranges, true);
      return nullptr;
    });
    ordinalReadObserver.store(&observer, std::memory_order_release);
    auto start = std::chrono::steady_clock::now();
    auto actual = run(cached, true);
    state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    auto values = [&](const LocalReq& req) {
      return std::get<api::ColStr>(req.docList("q")->columns.at(name).kind).v;
    };
    require(std::ranges::equal(values(*actual), values(*expected)), "ordinal page differs from direct");
    bool traceRanges = env("LUXIR_BENCH_COLD_TRACE") == "1";
    auto log = [&](const char* label, const Ask& range) {
      if (!traceRanges) return;
      const auto& [file, kind, start, bytes] = range;
      std::fprintf(stderr, "ordinal_%s %s %s %llu %llu\n", label, file.c_str(), logicalKindNames[(size_t)kind],
                   (unsigned long long)start, (unsigned long long)bytes);
    };
    for (const auto& [file, extent, kind, input] : trace->entries()) {
      if (!isOrdinalRead(kind)) continue;
      ++attempts;
      log("attempt", {file, kind, extent.offset(), extent.length()});
    }
    for (const auto& [file, extent, kind, input] : trace->unmatchedEntries()) {
      require(false, "successful ordinal view had no typed attempt for " +
                     describe({file, kind, extent.offset(), extent.length()}));
    }
    std::set<Ask> inlineGuards, allInline;
    bool suppressed = false;
    for (const auto& [file, extent, kind, input] : trace->guardedEntries()) {
      Ask range(file, kind, extent.offset(), extent.length());
      if (suppressInline && range == halfWarmOffsets) {
        suppressed = true;
        continue;
      }
      ++inlineGuardedViews;
      inlineGuards.insert(range);
      log("guarded_inline", range);
    }
    if (suppressInline) require(suppressed, "selected half-warm offset view was not seen");
    allInline = inlineGuards;
    for (const auto& event : trace->coverEntries()) {
      require(event.size() == 2, "warm cover did not publish both typed views");
      auto ask = [](const auto& view) {
        return Ask(view.file, view.kind, view.extent.offset(), view.extent.length());
      };
      std::array pair = {ask(event[0]), ask(event[1])};
      require(warmCovers.contains(pair), "invalid warm cover for " + describe(pair[0]) + " and " + describe(pair[1]));
      for (const auto& range : pair) {
        if (!std::get<3>(range)) continue;
        ++inlineGuardedViews;
        allInline.insert(range);
        log("guarded_cover", range);
      }
    }
    for (const auto& range : unite(allInline)) inlineGuardedBytes += std::get<3>(range);
    std::set<Ask> demanded, guarded;
    for (const auto& round : core->demands) {
      for (const auto& slot : *round) {
        if (!isOrdinalRead(slot.kind)) continue;
        Ask range(std::string(slot.file), slot.kind, slot.extent.offset(), slot.extent.length());
        demanded.insert(range);
        log("demand", range);
        if (slot.guarded) {
          ++guardedViews;
          guarded.insert(range);
          log("guarded_round", range);
        }
      }
    }
    for (const auto& range : needs) log("need", range);
    auto demandUnion = unite(demanded);
    auto guardUnion = unite(guarded);
    if (validate) {
      require(guardUnion == demandUnion, "ordinal round did not guard its demand");
      auto allowed = [&](const Ask& range) {
        return contains(needs, range) || coldWhole.contains(range) || coldTable.contains(range);
      };
      for (const auto& range : demanded) {
        require(allowed(range), "ordinal demand exceeded its byte policy for " + describe(range));
      }
      for (const auto& range : inlineGuards) {
        require(allowed(range), "inline view exceeded its byte policy for " + describe(range));
      }
      auto covered = allInline;
      covered.insert(guarded.begin(), guarded.end());
      auto coverage = unite(covered);
      for (const auto& range : needs) {
        require(contains(coverage, range), "required ordinal bytes had no successful view for " + describe(range));
      }
      if (warm == OrdinalWarm::OFFSETS) {
        require(std::ranges::any_of(needs, [&](const Ask& part) {
          return std::get<1>(part) == PartKind::TERM_OFFSETS && !contains(guardUnion, part);
        }), "half-warm fixture did not require inline evidence");
      }
      if (warm == OrdinalWarm::ALL) require(!core->sourceRounds, "warm ordinal fixture fetched bytes");
    }
    for (const auto& range : demandUnion) demandedBytes += std::get<3>(range);
    for (const auto& range : guardUnion) guardedBytes += std::get<3>(range);
    waits += core->sourceRounds;
    for (const auto& [file, after] : counted->mark()) {
      const auto& mark = before.at(file);
      fetchedBytes += after.bytes - mark.bytes;
      fetchedRanges += after.ops - mark.ops;
      if (traceRanges) {
        for (size_t i = mark.submissions.size(); i < after.submissions.size(); ++i) {
          const auto& op = after.submissions[i];
          std::fprintf(stderr, "ordinal_source %s %llu %llu\n", file.c_str(),
                       (unsigned long long)op.offset, (unsigned long long)op.length);
        }
      }
    }
  }
  state.counters["waits"] = (double)waits / state.iterations();
  state.counters["typed_attempts"] = (double)attempts / state.iterations();
  state.counters["round_demand_bytes"] = (double)demandedBytes / state.iterations();
  state.counters["guarded_inline_views"] = (double)inlineGuardedViews / state.iterations();
  state.counters["guarded_inline_bytes"] = (double)inlineGuardedBytes / state.iterations();
  state.counters["guarded_round_views"] = (double)guardedViews / state.iterations();
  state.counters["guarded_round_bytes"] = (double)guardedBytes / state.iterations();
  state.counters["source_ranges"] = (double)fetchedRanges / state.iterations();
  state.counters["bytes"] = (double)fetchedBytes / state.iterations();
}

// A ten-hit page returning one integer field (23 random bits, so 5.8 MiB per 2M docs).
// Each iteration opens a fresh cache; a constrained cache holds less than one column.
// Waits and bytes count from the start of retrieval, after ranking.
void numericPage(benchmark::State& state, int segments, bool sparse, bool constrained) {
  LuxirNode node;
  CollectionHelper helper(node);
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(segments + 2);
  writer->perInverterRamBytes = 512ULL << 20;
  int docs = unit_tests ? 2048 : segments == 1 ? 1 << 21 : 1 << 18;
  int perSegment = pageHits / segments;
  SplitMix64 rng(11);
  for (int seg = 0; seg < segments; ++seg) {
    for (int start = 0; start < docs; start += 4096) {
      std::vector<Doc> batch;
      for (int doc = start; doc < std::min(start + 4096, docs); ++doc) {
        bool hit = doc % (docs / (perSegment + 1)) == 0 && doc && doc / (docs / (perSegment + 1)) <= perSegment;
        auto row = flatdoc(body, hit ? "needle" : "filler");
        if (!sparse || doc % 4 != 2 || hit) row.emplace_back("value_i", (int64_t)(rng() & ((1 << 23) - 1)));
        batch.push_back(std::move(row));
      }
      require(helper.indexAll(batch).success, "numeric page indexing failed");
    }
    helper.commit();
  }
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  auto direct = std::make_shared<IndexReader>(*source, snapshot);
  require(direct->segments().size() == (size_t)segments, "wrong segment count");
  auto run = [&](const auto& reader) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    req->topDocs("q").matchQuery(body, "needle").withStats().fields({"value_i"}).limit(pageHits)
        .documentFormat(api::DocFormat::COLUMNS);
    req->execute(-2);
    return req;
  };
  auto values = [](const LocalReq& req) { return std::get<api::ColInt>(req.docList("q")->columns.at("value_i").kind).v; };
  auto expected = run(direct);
  require(expected->ok() && expected->getMatchCount("q") == pageHits, "wrong direct page");
  auto delay = sourceDelay();
  uint64_t waits = 0, calls = 0, bytes = 0, warmCalls = 0, failures = 0;
  for (auto _ : state) {
    auto counted = std::make_shared<MeasuredDirectory>(source, snapshot.files, delay);
    cache::CacheOptions options;
    options.capacityBytes = constrained ? envNumber("LUXIR_BENCH_NUMERIC_CAP", "4194304") : 256ULL << 20;
    options.chunkBytes = envNumber("LUXIR_BENCH_NUMERIC_CHUNK", "4096");
    options.reclaimReserveBytes = 0;
    auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
    auto core = std::make_shared<RoundCountingCore>(storage->engine(), counted->dispatch);
    TracedCacheDirectory directory(counted, nullptr, core, storage->memory());
    auto cached = std::make_shared<IndexReader>(directory, snapshot);
    auto before = counted->mark();
    Signal::listen("retrievalBatch", [&](void*, void*, void*) -> void* {
      core->sourceRounds = 0;
      before = counted->mark();
      return nullptr;
    });
    auto clear = scope_guard([] { Signal::unlisten("retrievalBatch"); });
    auto start = std::chrono::steady_clock::now();
    auto actual = run(cached);
    state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    if (!actual->ok()) {
      ++failures;
      continue;
    }
    require(std::ranges::equal(values(*actual), values(*expected)), "numeric page differs from direct");
    waits += core->sourceRounds;
    auto cold = counted->mark();
    for (const auto& [file, after] : cold) {
      calls += after.calls - before.at(file).calls;
      bytes += after.bytes - before.at(file).bytes;
    }
    auto warm = run(cached);
    require(warm->ok() && std::ranges::equal(values(*warm), values(*expected)), "warm numeric page differs from direct");
    for (const auto& [file, after] : counted->mark()) warmCalls += after.calls - cold.at(file).calls;
  }
  double ok = (double)std::max<uint64_t>(1, state.iterations() - failures);
  state.counters["waits"] = (double)waits / ok;
  state.counters["calls"] = (double)calls / ok;
  state.counters["warm_calls"] = (double)warmCalls / ok;
  state.counters["bytes"] = (double)bytes / ok;
  state.counters["failures"] = (double)failures;
}

// Geo and range field queries over points spread evenly: 90% of the locations in a region of 25 by 40
// degrees, the rest over the world, and intervals of up to 1e5 in 1e9.
struct PointsFixture {
  std::shared_ptr<RAMDir> dir = std::make_shared<RAMDir>();
  CommitSnapshot snapshot;
  uint64_t bytes = 0;
};

void pointsSchema(CollectionHelper& helper) {
  SchemaBuilder schema;
  auto& text = schema.field(body);
  text.type = api::FieldDef::FieldClass::TEXT;
  text.stored = false;
  schema.analyzer(text, "whitespace");
  auto& location = schema.field("location");
  location.type = api::FieldDef::FieldClass::GEO_POINT;
  location.index = api::FieldDef::IndexMode::RANGE;
  location.column = true;
  auto& span = schema.field("span");
  span.type = api::FieldDef::FieldClass::LONG_RANGE;
  span.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());
}

// The index of the last segment count asked for; every cell of a count shares it.
const PointsFixture& pointsFixture(int segments) {
  static int built = 0;
  static std::optional<PointsFixture> fixture;
  if (built == segments) return *fixture;
  fixture.emplace();
  built = segments;
  LuxirNode node;
  CollectionHelper helper(node);
  pointsSchema(helper);
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(segments + 2);
  writer->perInverterRamBytes = 512ULL << 20;
  int docs = (unit_tests ? 1 << 14 : 1 << 21) / segments;
  SplitMix64 rng(17);
  auto uniform = [&](double lo, double hi) { return lo + (hi - lo) * (double)(rng() >> 11) * 0x1p-53; };
  auto slot = [](api::Map& map, std::string_view name, auto& mr) -> auto& {
    return api::build::mapSlot<api::Val>(map.fields, 3, name, mr)->kind;
  };
  for (int segment = 0; segment < segments; ++segment) {
    for (int start = 0; start < docs; start += 4096) {
      CollectionHelper::UpdateBuilder batch;
      for (int doc = start; doc < std::min(start + 4096, docs); ++doc) {
        batch.addRaw([&](api::Map& map, std::pmr::memory_resource& mr) {
          slot(map, body, mr) = std::string_view(rng() % 100 ? "filler" : "needle");
          bool region = rng() % 10 != 0;
          auto& point = slot(map, "location", mr).template emplace<api::ArrDouble>();
          auto* lonLat = api::build::allocArray(point.v, 2, mr);
          lonLat[0] = region ? uniform(-10, 30) : uniform(-180, 180);
          lonLat[1] = region ? uniform(35, 60) : uniform(-90, 90);
          auto& interval = slot(map, "span", mr).template emplace<api::Map>();
          int64_t from = (int64_t)(rng() % 1'000'000'000);
          api::build::mapSlot<api::Val>(interval.fields, 2, "gte", mr)->kind = from;
          api::build::mapSlot<api::Val>(interval.fields, 2, "lte", mr)->kind = from + (int64_t)(rng() % 100'000);
        });
      }
      require(helper.submit(batch).success, "points indexing failed");
    }
    helper.commit();
  }
  fixture->snapshot = *writer->snapshots.snapshot();
  fixture->snapshot.openCores.clear();
  for (const auto& file : fixture->snapshot.files) {
    fixture->dir->copyFile(writer->dir, file.name);
    fixture->bytes += file.size;
  }
  return *fixture;
}

enum class PointsUse { COUNT, PAGE, TERM };
enum class PointsStore { COLD, REPEAT, CACHED, DIRECT };

// Each iteration of a cold cell opens a fresh cache over the delayed source. The others repeat one
// request: over a cache holding what it read the first time, or every point, or over direct images.
void pointsRequest(benchmark::State& state, std::string_view query, int segments, PointsUse use, PointsStore store) {
  const auto& fixture = pointsFixture(segments);
  LuxirNode node;
  CollectionHelper helper(node);
  pointsSchema(helper);
  auto direct = std::make_shared<IndexReader>(*fixture.dir, fixture.snapshot);
  require(direct->segments().size() == (size_t)segments, "wrong segment count");
  auto run = [&](const auto& reader, std::string_view query, PointsUse use) {
    auto req = localReq(helper.getSearchEngine());
    req->reader = reader;
    auto& top = req->topDocs("q").countLimit().getScores().documentFormat(api::DocFormat::COLUMNS).fields({"_score_"});
    auto& mr = top.mr();
    auto build = [&]() -> api::Query {
      if (query == "box_small") return qb::geoBox(mr, "location", 48.0, 48.5, 2.0, 2.5);
      if (query == "box_medium") return qb::geoBox(mr, "location", 45.0, 50.0, 2.0, 7.0);
      if (query == "box_half") return qb::geoBox(mr, "location", 34.0, 61.0, -11.0, 11.0);
      if (query == "box_most") return qb::geoBox(mr, "location", 34.0, 61.0, -11.0, 25.0);
      if (query == "box_global") return qb::geoBox(mr, "location", -89.0, 89.0, -179.0, 179.0);
      if (query == "distance") return qb::geoDistance(mr, "location", 48.0, 2.0, 20'000);
      if (query == "polygon") {
        qb::GeoRing ring;
        for (int i = 0; i < 64; ++i) {
          double angle = i * std::numbers::pi / 32, radius = i % 2 ? 1.0 : 1.5;
          ring.emplace_back(48 + radius * std::sin(angle), 10 + radius * std::cos(angle));
        }
        return qb::geoPolygon(mr, "location", {{ring}});
      }
      if (query == "range_all") return qb::range(mr, "span", qb::valI64(mr, 0), nullptr, {}, nullptr);
      return qb::range(mr, "span", qb::valI64(mr, 500'000'000), nullptr, qb::valI64(mr, 500'100'000), nullptr);
    };
    if (use == PointsUse::TERM) top.matchQuery(body, "needle").filter(build());
    else top.rawQuery() = build();
    top.limit(use == PointsUse::COUNT ? 0 : pageHits);
    req->execute(-2);
    require(req->ok(), req->ok() ? "" : req->errorMsg());
    return req;
  };
  auto expected = run(direct, query, use)->getMatchCount("q");
  auto delay = sourceDelay();
  cache::CacheOptions options;
  options.capacityBytes = 2 * fixture.bytes + (64ULL << 20);
  options.chunkBytes = envNumber("LUXIR_BENCH_POINTS_CHUNK", "65536");
  options.reclaimReserveBytes = 0;
  options.mergeGapBytes = envNumber("LUXIR_BENCH_COLD_GAP", "0");
  auto open = [&](const auto& counted) {
    auto cache = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
    auto directory = std::make_shared<CacheDirectory>(counted, cache);
    return std::pair(directory, std::make_shared<IndexReader>(*directory, fixture.snapshot));
  };
  auto timed = [&](const auto& reader) {
    auto start = std::chrono::steady_clock::now();
    auto matches = run(reader, query, use)->getMatchCount("q");
    state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    require(matches == expected, "answer differs from direct");
  };
  state.counters["matches"] = (double)expected;
  if (store == PointsStore::DIRECT) {
    for (auto _ : state) timed(direct);
    return;
  }
  if (store == PointsStore::REPEAT || store == PointsStore::CACHED) {
    auto [directory, reader] = open(std::make_shared<MeasuredDirectory>(fixture.dir, fixture.snapshot.files, ReadDelay()));
    if (store == PointsStore::CACHED) {
      // The first reads every leaf, the second every value.
      auto all = query == "range_field" ? "range_all" : "box_global";
      run(reader, all, PointsUse::PAGE);
      run(reader, all, PointsUse::TERM);
    }
    run(reader, query, use);
    for (auto _ : state) timed(reader);
    return;
  }
  uint64_t ops = 0, bytes = 0, waves = 0;
  for (auto _ : state) {
    auto counted = std::make_shared<MeasuredDirectory>(fixture.dir, fixture.snapshot.files, delay);
    auto [directory, reader] = open(counted);
    auto before = counted->mark();
    counted->dispatch->resetPeak();
    timed(reader);
    for (const auto& [file, after] : counted->mark()) {
      ops += after.ops - before.at(file).ops;
      bytes += after.bytes - before.at(file).bytes;
    }
    waves += counted->dispatch->waves;
  }
  state.counters["requests"] = (double)ops / state.iterations();
  state.counters["mb"] = (double)bytes / 1e6 / state.iterations();
  if (delay.slows()) state.counters["waves"] = (double)waves / state.iterations();
}

using ColdClock = std::chrono::steady_clock;
constexpr uint32_t coldWorkers = 4;
constexpr size_t coldFiles = 64;
constexpr size_t fetchesPerFile = 4;

cache::CacheOptions executorCacheOptions() {
  cache::CacheOptions options;
  options.capacityBytes = 64ULL << 20;
  options.chunkBytes = (uint64_t)::getpagesize();
  options.maxReadBytes = options.chunkBytes;
  options.headroom = false;
  options.reclaimReserveBytes = 0;
  options.transientRetries = 0;
  return options;
}

std::shared_ptr<FSReadHandle> coldPreadFile(const SourceDirectory& dir, std::string name,
                                          std::string_view contents) {
  auto path = dir.path() / name;
  std::ofstream out(path, std::ios::binary);
  out.write(contents.data(), (std::streamsize)contents.size());
  out.close();
  require((bool)out, "could not write cold read fixture");
  auto file = FSReadHandle::open(path, {"bench", "executor", std::move(name), ""});
  require(file != nullptr, "could not open cold read fixture");
  return file;
}

// Only the small request uses this probe. It reads through the same handle primitive and pool as pread.
class TimedPread final : public ReadSource {
  std::shared_ptr<FSReadHandle> file;
  ReadIOPool& pool;
  std::atomic<ColdClock::time_point>& started;
public:
  TimedPread(std::shared_ptr<FSReadHandle> file, ReadIOPool& pool, std::atomic<ColdClock::time_point>& started)
      : file(std::move(file)), pool(pool), started(started) {}
  uint64_t size() const override { return file->size(); }
  const ReadIdentity& identity() const override { return file->identity(); }
  Shape shape() const override { return {0, 0, 1}; }  // The benchmark owns its one probe allocation.
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    for (size_t i = 0; i < ops.size(); ++i) {
      try {
        ReadOp op = ops[i];
        checkReadOp(op, size());
        if (pool.enqueue([this, op, done, i]() noexcept {
          started = ColdClock::now();
          std::exception_ptr error;
          try { file->read(op, PreadOptions{}); } catch (...) { error = std::current_exception(); }
          done(i, error);
        }, &op)) continue;
        throw std::runtime_error("probe enqueue refused");
      } catch (...) { done(i, std::current_exception()); }
    }
  }
};

void checkCold(cache::Round& round, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    require(round.ok(i) && !round.view(i).empty() && round.view(i)[0] == 'x', "cold executor read failed");
  }
}

template <class Submit>
void withParkedReadWorkers(ReadIOPool& pool, Submit&& submit) {
  struct Gates {
    std::counting_semaphore<coldWorkers> parked;
    std::counting_semaphore<coldWorkers> resume;
    Gates() : parked(0), resume(0) {}
  };
  auto gates = std::make_shared<Gates>();
  uint32_t count = 0;
  auto resume = scope_guard([&] { gates->resume.release(count); });
  for (; count < pool.concurrency(); ++count) {
    require(pool.enqueue([gates] {
      gates->parked.release();
      gates->resume.acquire();
    }), "worker gate enqueue refused");
  }
  for (uint32_t i = 0; i < count; ++i) {
    require(gates->parked.try_acquire_for(std::chrono::seconds(10)), "worker gate timed out");
  }
  submit();
}

void BM_LateColdRead(benchmark::State& state, bool usePread, bool late) {
  try {
    auto options = executorCacheOptions();
    uint64_t bytes = fetchesPerFile * options.chunkBytes;
    std::atomic<ColdClock::time_point> first = ColdClock::time_point();
    std::shared_ptr<ReadIOPool> pool;
    std::shared_ptr<SourceDispatch> delayDispatch;
    std::vector<std::shared_ptr<ReadSource>> sources;
    std::unique_ptr<SourceDirectory> dir;
    std::string contents(bytes, 'x');
    if (usePread) {
      dir = std::make_unique<SourceDirectory>();
      pool = std::make_shared<ReadIOPool>(coldWorkers);
      sources.push_back(std::make_shared<TimedPread>(coldPreadFile(*dir, "small", contents), *pool, first));
      for (size_t i = 0; late && i < coldFiles; ++i) {
        auto file = coldPreadFile(*dir, std::to_string(i), contents);
        sources.push_back(std::make_shared<PreadReadSource>(std::move(file), pool));
      }
    } else {
      ReadDelay delay;
      delay.latency = std::chrono::milliseconds(25);
      delay.concurrency = coldWorkers;
      delay.onStart = [&](const ReadOp& op) { if (op.offset == 0) first = ColdClock::now(); };
      delayDispatch = std::make_shared<SourceDispatch>(std::move(delay));
      auto data = std::make_shared<char[]>(bytes);
      std::memcpy(data.get(), contents.data(), bytes);
      for (size_t i = 0; i <= (late ? coldFiles : 0); ++i) {
        auto ram = std::make_shared<RAMReadSource>(data, bytes, ReadIdentity{"bench", "executor", std::to_string(i), ""});
        sources.push_back(std::make_shared<MeasuredFile>(std::move(ram), delayDispatch));
      }
      delayDispatch->resetPeak();
    }

    double startMs = 0, smallMs = 0, largeMs = 0;
    auto millis = [](auto elapsed) { return std::chrono::duration<double, std::milli>(elapsed).count(); };
    for (auto _ : state) {
      auto cache = std::make_shared<cache::RangeCache>(options);
      auto smallLedger = cache->createLedger(ReadRole::REQUEST, {});
      auto largeLedger = cache->createLedger(ReadRole::REQUEST, {});
      // Two requests, so each has its own context: sources serve their reads by turns.
      cache::Round small(cache, smallLedger, ReadRole::REQUEST, {}, nullptr, std::make_shared<ReadContext>());
      cache::Round large(cache, largeLedger, ReadRole::REQUEST, {}, nullptr, std::make_shared<ReadContext>());
      auto open = [&](const auto& source) { return cache->open(source->identity(), source->size(), source, {}); };
      small.require({open(sources.front()), ReadExtent(bytes, 0, 1), PartKind::DOCS});
      for (size_t i = 1; i < sources.size(); ++i) {
        large.require({open(sources[i]), ReadExtent(bytes, 0, bytes), PartKind::DOCS});
      }
      ColdClock::time_point largeStart, smallStart, largeFinished;
      std::binary_semaphore finishLarge(0);
      bool largeSubmitted = false;
      std::jthread largeOwner;
      if (late) {
        largeOwner = std::jthread([&] {
          finishLarge.acquire();
          if (largeSubmitted) {
            large.wait();
            largeFinished = ColdClock::now();
          }
        });
      }
      auto wakeOwner = scope_guard([&] {
        if (late && !largeSubmitted) finishLarge.release();
      });
      bool allQueued = true;
      auto submit = [&] {
        if (late) {
          largeStart = ColdClock::now();
          large.submit();
          allQueued = cache->stats().loadingBytes == coldFiles * bytes;
        }
        smallStart = ColdClock::now();
        small.submit();
      };
      if (usePread && late) withParkedReadWorkers(*pool, submit);
      else submit();
      if (late) {
        largeSubmitted = true;
        finishLarge.release();
      }
      small.wait();
      auto smallFinished = ColdClock::now();
      if (late) {
        largeOwner.join();
        largeMs += millis(largeFinished - largeStart);
        checkCold(large, sources.size() - 1);
      }
      checkCold(small, 1);
      auto stats = cache->stats();
      require(allQueued && !stats.loadingBytes && stats.fetches == 1 + (late ? coldFiles * fetchesPerFile : 0),
              "unexpected cold executor fetch count");
      auto started = first.load();
      require(started >= smallStart && smallFinished >= started, "small read did not start on its worker");
      if (delayDispatch && late) require(delayDispatch->peakConcurrency() == coldWorkers, "delayed pool did not fill");
      startMs += millis(started - smallStart);
      smallMs += millis(smallFinished - smallStart);
      state.SetIterationTime(std::chrono::duration<double>(smallFinished - smallStart).count());
    }
    state.counters["small_start_ms"] = startMs / state.iterations();
    state.counters["small_done_ms"] = smallMs / state.iterations();
    if (late) state.counters["large_done_ms"] = largeMs / state.iterations();
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
  }
}

void BM_DeepColdQueue(benchmark::State& state) {
  try {
    auto options = executorCacheOptions();
    constexpr uint64_t deepFetches = 4096;
    uint64_t bytes = deepFetches * options.chunkBytes;
    options.capacityBytes = 2 * bytes;
    SourceDirectory dir;
    auto pool = std::make_shared<ReadIOPool>(coldWorkers);
    auto file = coldPreadFile(dir, "deep", std::string(bytes, 'x'));
    for (auto _ : state) {
      auto cache = std::make_shared<cache::RangeCache>(options);
      auto pread = std::make_shared<PreadReadSource>(file, pool);
      auto counted = std::make_shared<CountingReadSource>(pread);
      auto opened = cache->open(counted->identity(), bytes, counted, {});
      auto ledger = cache->createLedger(ReadRole::REQUEST, {});
      cache::Round round(cache, ledger, ReadRole::REQUEST, {});
      round.require({opened, ReadExtent(bytes, 0, bytes), PartKind::DOCS});
      uint64_t planned = 0, issued = 0;
      withParkedReadWorkers(*pool, [&] {
        round.submit();
        planned = cache->stats().loadingBytes / options.chunkBytes;
        issued = counted->snapshot().ops;
      });
      round.wait();
      checkCold(round, 1);
      auto stats = cache->stats();
      require(!stats.loadingBytes && stats.fetches == planned && planned == deepFetches
              && issued == coldWorkers, "unexpected deep pread plan");
      uint64_t nodeBytes = pread->shape().queuedBytes;
      // With all workers parked, each issued op has its node and each planned fetch keeps its charge.
      state.counters["reserved_node_bytes"] = planned * nodeBytes;
      state.counters["live_node_bytes"] = issued * nodeBytes;
    }
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
  }
}

constexpr int intersectionDocs = 1 << 18;
constexpr uint64_t intersectionChunk = 4096;
constexpr std::string_view intersectionBody = "postings_w";
constexpr std::string_view intersectionLead = "lead_w";
constexpr std::string_view commonA = "common_a";
constexpr std::string_view commonB = "common_b";
constexpr std::string_view missingPhrase = "phrase_missing";
constexpr std::string_view presentPhrase = "phrase_present";

enum class IntersectionShape { AND2, AND3, FILTER, FAR_DOCS, FAR, PHRASE, OR, DEAD_OR, PRESENT_OR };

struct IntersectionCell {
  IntersectionShape shape;
  const char* name;
  int df = 4;
  bool spread = true;

  bool scores() const { return shape >= IntersectionShape::FAR; }
  std::string lead() const { return std::format("lead_{}_{}", df, spread ? "spread" : "clustered"); }
};

constexpr IntersectionCell intersectionCells[] = {
    {IntersectionShape::AND2, "and2_docs"}, {IntersectionShape::AND3, "and3_docs"},
    {IntersectionShape::FILTER, "filter_docs", 4, false}, {IntersectionShape::FAR_DOCS, "far_seek_docs"},
    {IntersectionShape::FAR, "far_seek"}, {IntersectionShape::PHRASE, "phrase"},
    {IntersectionShape::OR, "or"}, {IntersectionShape::DEAD_OR, "or_absent_phrase"},
    {IntersectionShape::PRESENT_OR, "or_present_phrase"}};

std::vector<int32_t> leadDocs(int df, bool spread) {
  std::vector<int32_t> docs;
  for (int i = 0; i < df; ++i) {
    int band = spread ? i / (df / 4) : 0;
    docs.push_back(513 + band * (intersectionDocs / 4 + 1) + i % (spread ? df / 4 : df));
  }
  return docs;
}

bool containsA(int32_t doc) { return doc % 4 != 0; }
bool containsB(int32_t doc) { return doc % 4 == 1 || doc % 4 == 2; }

void buildIntersection(CollectionHelper& helper, int segments, bool large) {
  auto writer = helper.getIndexWriter();
  std::vector<int32_t> shape(segments, intersectionDocs);
  if (helper.indexMatchesShape(shape)) return;
  require(writer->snapshots.readers.getReader()->segments().empty(), "unexpected existing intersection snapshot");
  SchemaBuilder schema;
  for (auto name : {intersectionBody, intersectionLead}) {
    auto& field = schema.field(std::string(name));
    field.type = api::FieldDef::FieldClass::TEXT;
    field.stored = false;
    schema.analyzer(field, "whitespace");
  }
  setBenchmarkSnapshotSchema(helper.collection(), schema.def());
  writer->perInverterRamBytes = 256ULL << 20;

  std::vector<std::string> leads(intersectionDocs);
  for (int df : {4, 128, 1024}) {
    for (bool spread : {false, true}) {
      IntersectionCell geometry{IntersectionShape::AND2, "and2_docs", df, spread};
      auto term = geometry.lead();
      for (int doc : leadDocs(df, spread)) leads[doc] += term + " ";
    }
  }
  std::array<std::string, 64> text;
  for (int i = 0; i < (int)text.size(); ++i) {
    if (containsA(i)) for (int rep = 0; rep < 1 + i / 8; ++rep) text[i] += " common_a";
    if (containsB(i)) for (int rep = 0; rep < 1 + i / 16; ++rep) text[i] += " common_b";
  }
  std::vector<std::string> deletes;
  for (int segment = 0; segment < segments; ++segment) {
    SplitMix64 frequencies(17);
    SplitMix64 vocabulary(71);
    for (int start = 0; start < intersectionDocs; start += 1024) {
      std::vector<Doc> batch;
      batch.reserve(1024);
      for (int doc = start; doc < start + 1024; ++doc) {
        auto row = flatdoc("id", docId(segment, doc));
        auto bodyText = text[(doc % 8) + (frequencies() % 8) * 8];
        if (doc == 513 || doc == 514) {
          bodyText += " common_a phrase_present";
          // Keep the single-segment cell dead and give multi-segment cells a live twin.
          if (segment == segments - 1 && segments > 1) bodyText += " common_a phrase_missing";
        }
        if (doc < (large ? 8192 : 512)) {
          std::format_to(std::back_inserter(bodyText), " t{:016x}{:016x}", vocabulary(), vocabulary());
        }
        if (!bodyText.empty()) row.emplace_back(std::string(intersectionBody), std::move(bodyText));
        auto leadText = leads[doc];
        if (doc % 8 < 4) leadText += " aa_spacing aa_spacing aa_spacing";
        if (doc < (large ? 8192 : 512)) {
          std::format_to(std::back_inserter(leadText), " t{:016x}{:016x}", vocabulary(), vocabulary());
        }
        if (!leadText.empty()) row.emplace_back(std::string(intersectionLead), std::move(leadText));
        batch.push_back(std::move(row));
      }
      auto result = helper.indexAll(batch);
      require(result.success && !result.total_errors, "failed to write intersection fixture: " + result.error_message);
    }
    helper.commit();
    deletes.push_back(docId(segment, 513));
  }
  auto result = helper.deleteByIds(deletes);
  require(result.success && !result.total_errors, "failed to delete fixture matches: " + result.error_message);
  helper.commit();
}

LocalReqHandle intersectionRequest(SearchEngine& engine, const std::shared_ptr<IndexReader>& reader,
                                   const IntersectionCell& cell, bool ids = false) {
  auto req = localReq(engine);
  req->reader = reader;
  auto& top = req->topDocs().countLimit().documentFormat(api::DocFormat::COLUMNS);
  int64_t idLimit = (2 * cell.df + 4) * (int64_t)reader->segments().size();
  if (cell.scores()) {
    top.limit(ids ? idLimit : 10).getScores();
    if (ids) top.fields({"id", "_score_"});
    else top.fields({"_score_"});
  } else top.limit(ids ? idLimit : 0);
  if (ids && !cell.scores()) {
    top.fields({"id"});
    qb::sort(top, "id");
  }
  auto& mr = top.mr();
  auto lead = qb::match(mr, intersectionLead, cell.lead());
  auto a = qb::match(mr, intersectionBody, commonA);
  auto b = qb::match(mr, intersectionBody, commonB);
  auto phrase = qb::phraseWords(mr, intersectionBody,
      {commonA, cell.shape == IntersectionShape::DEAD_OR ? missingPhrase : presentPhrase});
  switch (cell.shape) {
    case IntersectionShape::AND2:
      top.rawQuery() = qb::boolean(mr, {lead, a});
      break;
    case IntersectionShape::AND3:
      top.rawQuery() = qb::boolean(mr, {a, b, lead});
      break;
    case IntersectionShape::FILTER:
    case IntersectionShape::FAR_DOCS:
    case IntersectionShape::FAR:
      top.rawQuery() = lead;
      top.filter(a);
      break;
    case IntersectionShape::PHRASE:
      top.rawQuery() = phrase;
      break;
    case IntersectionShape::OR:
      top.rawQuery() = qb::boolean(mr, {}, {lead, qb::match(mr, intersectionLead, "lead_4_clustered")}, {}, {}, 1);
      break;
    case IntersectionShape::DEAD_OR:
    case IntersectionShape::PRESENT_OR:
      top.rawQuery() = qb::boolean(mr, {}, {phrase, lead}, {}, {}, 1);
      break;
  }
  return req;
}

std::set<std::string> intersectionIds(const IntersectionCell& cell, int segments) {
  auto leads = leadDocs(cell.df, cell.spread);
  std::set<std::string> expected;
  for (int segment = 0; segment < segments; ++segment) {
    auto add = [&](int doc) {
      if (doc != 513) expected.insert(docId(segment, doc));
    };
    for (int doc : leads) {
      if (cell.shape == IntersectionShape::OR || cell.shape == IntersectionShape::DEAD_OR
          || cell.shape == IntersectionShape::PRESENT_OR) add(doc);
      else if (cell.shape != IntersectionShape::PHRASE && containsA(doc)
               && (cell.shape != IntersectionShape::AND3 || containsB(doc))) add(doc);
    }
    if (cell.shape == IntersectionShape::OR) {
      for (int doc : leadDocs(4, false)) add(doc);
    }
    if (cell.shape == IntersectionShape::PHRASE || cell.shape == IntersectionShape::PRESENT_OR
        || (cell.shape == IntersectionShape::DEAD_OR && segments > 1 && segment == segments - 1)) add(514);
  }
  return expected;
}

void checkIntersectionIds(LocalReq& request, const std::set<std::string>& expected) {
  require(request.ok(), request.errorMsg());
  std::set<std::string> ids;
  size_t rows = 0;
  for (const auto* response : request.responses) {
    auto* list = response->proto.ops.at("q")->docList();
    if (!list->row_count) continue;
    auto values = std::get<api::ColStr>(list->columns.at("id").kind).v;
    rows += values.size();
    ids.insert(values.begin(), values.end());
  }
  require(ids == expected && rows == expected.size() && request.getMatchCount("q") == (int64_t)expected.size(),
          "intersection answer differs from the writer's ids");
}

using IntersectionRange = std::tuple<std::string, PartKind, uint64_t, uint64_t>;
using IntersectionRanges = std::set<IntersectionRange>;

enum class IntersectionRole { DRIVER, FOLLOWER, PHRASE, DISJUNCT, SCORING_FIELD };

struct IntersectionAlternatives {
  IntersectionRanges whole;
  IntersectionRanges window;
  size_t landings = 0;
};

struct IntersectionOracle {
  using Use = std::tuple<int32_t, std::string_view, std::string, IntersectionRole>;
  std::map<Use, IntersectionAlternatives> uses;
  IntersectionRanges whole;
  IntersectionRanges window;
  uint64_t wholeBytes = 0;
  uint64_t windowBytes = 0;
  size_t landings = 0;
};

bool intersectionProduct(PartKind kind) {
  return kind == PartKind::DOCS || kind == PartKind::POSITIONS ||
      kind == PartKind::NORMS || kind == PartKind::DOCS_BITMAP;
}

// The first posting at or after a target determines the landing group, even
// in a gap. The ranks come from the fixture writer and never from a query cursor.
void intersectionGroups(IntersectionAlternatives& alternatives, const IntersectionRange& whole, const TermsEnum::PostingsState& state,
                        std::span<const int32_t> written, std::span<const int32_t> targets, bool spread) {
  require((size_t)state.docFreq == written.size(), "common term changed df");
  int groups = PostingsGroupTable::groupCount(state.docFreq);
  int width = PostingsGroupTable::entryBytes(state.hasFreqs, state.hasPositions);
  uint64_t entries = groups * width;
  const auto& [file, kind, start, size] = whole;
  require(groups >= 16 && entries < size, "common term needs at least 16 groups");
  const char* table = state.docIS.ptr(state.docsEnd - entries);
  uint64_t frontier = state.hasFreqs ? PostingsGroupTable::frontierEnd(table + entries) : 0;
  require(frontier < size - entries, "bad group frontier length");
  for (int group = 0; group < groups; ++group) {
    size_t rank = std::min((size_t)(group + 1) * PostingsGroupTable::DOCS_PER_GROUP, written.size()) - 1;
    require(PostingsGroupTable::read<4>(table + group * width) == (uint32_t)written[rank],
            "docs are not in writer rank order");
  }
  auto offset = [&](int group) {
    return group == groups ? size - entries - frontier : PostingsGroupTable::read<5>(table + group * width + 4);
  };
  alternatives.window.emplace(file, kind, start + size - entries, entries);
  int prevGroup = -1;
  uint64_t prevEndChunk = 0;
  const int32_t* rank = written.data();
  size_t landings = 0;
  for (int32_t target : targets) {
    rank = screaming::gallopLowerBound(rank, written.data() + written.size(), target);
    if (rank == written.data() + written.size()) break;
    int group = (int)(rank - written.data()) / PostingsGroupTable::DOCS_PER_GROUP;
    if (group == prevGroup) continue;
    uint64_t begin = start + offset(group);
    uint64_t end = start + offset(group + 1);
    require(begin < end && end <= start + size - entries - frontier, "group outside term body");
    require(prevGroup < 0 || begin / intersectionChunk > prevEndChunk + 1,
            "spread groups need at least one intervening cache chunk");
    alternatives.window.emplace(file, kind, begin, end - begin);
    prevGroup = group;
    prevEndChunk = (end + 15) / intersectionChunk;
    ++landings;
  }
  require(landings == (spread ? 4 : 1), "wrong number of distinct lead landing groups");
  alternatives.landings += landings;
}

IntersectionOracle intersectionOracle(IndexReader& reader, const IntersectionCell& cell, bool large) {
  TestReadScope scope;
  IntersectionOracle oracle;
  auto leads = leadDocs(cell.df, cell.spread);
  std::vector<int32_t> writtenA, writtenB;
  for (int32_t doc = 0; doc < intersectionDocs; ++doc) {
    if (containsA(doc)) writtenA.push_back(doc);
    if (containsB(doc)) writtenB.push_back(doc);
  }
  const auto lead = cell.lead();
  const bool phrase = cell.shape == IntersectionShape::PHRASE || cell.shape >= IntersectionShape::DEAD_OR;
  const bool hasA = cell.shape != IntersectionShape::OR;
  size_t phraseSegments = 0;
  for (auto& segment : reader.segments()) {
    require(segment.maxDoc() == intersectionDocs, "intersection segment size changed");
    auto& postings = segment.postingsReader();
    auto& core = segment.segmentCore();
    auto range = [&](PartKind kind, field_parts::Slice slice) {
      return IntersectionRange{Postings::getIndexFileName(core.segmentName(), slice.location.filenum()),
                               kind, slice.location.offset(), slice.bytes};
    };
    auto add = [&](IntersectionAlternatives& alternatives, PartKind kind, field_parts::Slice slice) {
      if (!slice.bytes) return;
      auto extent = range(kind, slice);
      alternatives.whole.insert(extent);
      alternatives.window.insert(std::move(extent));
    };
    for (auto name : {intersectionBody, intersectionLead}) {
      const auto* field = postings.fieldInfo(name);
      require(field && field->terms() && field->terms()->runs.size() == 1, "intersection field layout changed");
      require((field->terms()->dictionaryBlocks().bytes > TermReadResolver::SMALL_DICTIONARY_BYTES) == large,
              "intersection dictionary took the wrong routing branch");
      MemPool pool;
      TermsEnum terms(pool, postings, *field);
      auto use = [&](std::string_view word, IntersectionRole role) -> IntersectionAlternatives& {
        return oracle.uses[{segment.ord, name, std::string(word), role}];
      };
      auto term = [&](std::string_view word, IntersectionRole role) {
        auto& alternatives = use(word, role);
        if (!terms.seek(word)) {
          require(word == missingPhrase, "required intersection term missing");
          return false;
        }
        auto state = terms.postingsState();
        const auto& run = field->terms()->runs.front();
        auto docs = run.docs.subSlice(state.docsStart, state.docsEnd - state.docsStart);
        if (word == lead) require(state.docFreq == cell.df, "lead df changed");
        if (docs.bytes && role == IntersectionRole::FOLLOWER) {
          auto whole = range(PartKind::DOCS, docs);
          alternatives.whole.insert(whole);
          intersectionGroups(alternatives, whole, state, word == commonA ? writtenA : writtenB, leads, cell.spread);
        } else add(alternatives, PartKind::DOCS, docs);
        if (role == IntersectionRole::PHRASE) {
          auto [start, end] = terms.positionsExtent();
          add(alternatives, PartKind::POSITIONS, run.positions.subSlice(start, end - start));
        }
        return true;
      };
      if (name == intersectionBody && hasA) {
        if (cell.shape == IntersectionShape::DEAD_OR && !terms.seek(missingPhrase)) continue;
        term(commonA, phrase ? IntersectionRole::PHRASE : IntersectionRole::FOLLOWER);
        if (cell.shape == IntersectionShape::AND3) term(commonB, IntersectionRole::FOLLOWER);
        if (phrase) {
          bool found = term(cell.shape == IntersectionShape::DEAD_OR ? missingPhrase : presentPhrase, IntersectionRole::PHRASE);
          phraseSegments += found;
          auto& lengths = use({}, IntersectionRole::SCORING_FIELD);
          add(lengths, PartKind::NORMS, field->normsValues(segment.maxDoc()));
          if (field->docsWithField != segment.maxDoc()) add(lengths, PartKind::DOCS_BITMAP, field->docsBitmap());
        }
      }
      if (name == intersectionLead && cell.shape != IntersectionShape::PHRASE) {
        term(lead, cell.shape >= IntersectionShape::OR ? IntersectionRole::DISJUNCT : IntersectionRole::DRIVER);
        if (cell.shape == IntersectionShape::OR) term("lead_4_clustered", IntersectionRole::DISJUNCT);
        if (cell.scores()) {
          auto& lengths = use({}, IntersectionRole::SCORING_FIELD);
          add(lengths, PartKind::NORMS, field->normsValues(segment.maxDoc()));
          if (field->docsWithField != segment.maxDoc()) add(lengths, PartKind::DOCS_BITMAP, field->docsBitmap());
        }
      }
    }
  }
  if (phrase) {
    size_t expected = cell.shape == IntersectionShape::DEAD_OR ? reader.segments().size() > 1 : reader.segments().size();
    require(phraseSegments == expected, "missing/present phrase witness changed");
  }
  for (const auto& [use, alternatives] : oracle.uses) {
    oracle.whole.insert(alternatives.whole.begin(), alternatives.whole.end());
    oracle.window.insert(alternatives.window.begin(), alternatives.window.end());
    oracle.landings += alternatives.landings;
  }
  for (const auto& extent : oracle.whole) oracle.wholeBytes += std::get<3>(extent);
  for (const auto& extent : oracle.window) oracle.windowBytes += std::get<3>(extent);
  return oracle;
}

void intersectionGeometry(benchmark::State& state, const IntersectionOracle& oracle) {
  state.counters["whole_product_bytes"] = oracle.wholeBytes;
  state.counters["projected_product_bytes"] = oracle.windowBytes;
  state.counters["landing_groups"] = oracle.landings;
}

struct IntersectionRoute {
  struct Selection {
    SkipStats::CollectorSelection collector;
    std::optional<SkipStats::ConjunctionSelection> plan;
    std::vector<int32_t> probes;
    int64_t groupConsults = 0;
    int64_t phraseVerifies = 0;
    int64_t maxScoreWindows = 0;
    int64_t termLeadWindows = 0;
  };
  std::map<int32_t, std::unique_ptr<DocSetBuilder>> domains;
  std::map<int32_t, Selection> selections;
  std::vector<std::pair<void*, SkipStats::ConjunctionSelection>> plans;
  std::vector<std::pair<std::string, float>> ranked;
  bool previous = std::exchange(SkipStats::trackAdvanceDfs, true);

  explicit IntersectionRoute(bool captureCount = false) {
    Signal::listen("conjunctionSelection", [&](void* payload, void* scorer, void*) -> void* {
      plans.emplace_back(scorer, *static_cast<SkipStats::ConjunctionSelection*>(payload));
      return nullptr;
    });
    Signal::listen("topDocsCollector", [&, captureCount](void* payload, void* scorer, void* pullCount) -> void* {
      auto selected = *static_cast<SkipStats::CollectorSelection*>(payload);
      auto [pos, inserted] = selections.try_emplace(selected.segment);
      pos->second.collector = selected;
      require(inserted, "intersection collected a segment twice");
      for (const auto& [candidate, plan] : plans) {
        if (candidate == scorer && plan.segment == selected.segment) pos->second.plan = plan;
      }
      plans.clear();
      SkipStats::advanceDfCount = 0;
      pos->second.groupConsults = SkipStats::groupTableConsults;
      pos->second.phraseVerifies = SkipStats::phraseVerifies;
      pos->second.maxScoreWindows = SkipStats::maxScoreOuterWindows;
      pos->second.termLeadWindows = SkipStats::termPostingsLeadWindows;
      if (!captureCount || !(selected.collector == SkipStats::Collector::COUNT_WINDOWS ||
                            (pullCount && *static_cast<bool*>(pullCount)))) return nullptr;
      return domains.try_emplace(selected.segment, std::make_unique<DocSetBuilder>(selected.maxDoc)).first->second.get();
    });
    Signal::listen("topDocsCollectorDone", [&](void* payload, void*, void*) -> void* {
      if (auto pos = selections.find(*static_cast<int32_t*>(payload)); pos != selections.end()) {
        auto& selection = pos->second;
        auto probes = std::span(SkipStats::advanceDfs).first(SkipStats::advanceDfCount);
        selection.probes.assign(probes.begin(), probes.end());
        selection.groupConsults = SkipStats::groupTableConsults - selection.groupConsults;
        selection.phraseVerifies = SkipStats::phraseVerifies - selection.phraseVerifies;
        selection.maxScoreWindows = SkipStats::maxScoreOuterWindows - selection.maxScoreWindows;
        selection.termLeadWindows = SkipStats::termPostingsLeadWindows - selection.termLeadWindows;
      }
      return nullptr;
    });
    Signal::listen("topDocsSorted", [&](void* payload, void*, void*) -> void* {
      for (auto [score, doc] : *static_cast<std::span<ScoreCollector<>::DocScore>*>(payload))
        ranked.emplace_back(docId(doc.segment(), doc.docId()), (float)score);
      return nullptr;
    });
  }

  ~IntersectionRoute() {
    Signal::unlisten("topDocsSorted");
    Signal::unlisten("topDocsCollectorDone");
    Signal::unlisten("topDocsCollector");
    Signal::unlisten("conjunctionSelection");
    SkipStats::trackAdvanceDfs = previous;
  }

  void checkCountIds(const std::set<std::string>& expected, int segments) {
    require(domains.size() == (size_t)segments, "count consumer did not capture every segment");
    std::set<std::string> ids;
    for (auto& [segment, builder] : domains) {
      auto docs = builder->build();
      docs->forEach([&](int32_t doc) { ids.insert(docId(segment, doc)); });
    }
    require(ids == expected, "count windows emitted different ids from the writer");
  }

  void checkRankedIds(const Answer& expected) const {
    require(std::ranges::equal(ranked, std::span(expected.hits).first(std::min((size_t)10, expected.hits.size()))),
            "ranked rows differ from the direct id page");
  }

  void check(const LocalReq& request, const IntersectionCell& cell, int segments) const {
    require(request.ok(), request.errorMsg());
    require(selections.size() == (size_t)segments, "intersection escaped collector");
    using Collector = SkipStats::Collector;
    using Route = BooleanQuery::ConjunctionRoute;
    bool filteredPull = cell.shape == IntersectionShape::FILTER || cell.shape == IntersectionShape::FAR_DOCS;
    for (const auto& [ord, selection] : selections) {
      const auto& plan = selection.plan;
      auto details = std::format("{} segment {} collector {} route {}", cell.name, ord,
                                (int)selection.collector.collector, plan ? plan->route : -2);
      if (env("LUXIR_BENCH_INTERSECTION_TRACE") == "1") std::cerr << details << '\n';
      if (cell.shape <= IntersectionShape::FAR) {
        size_t clauses = cell.shape == IntersectionShape::AND3 ? 3 : 2;
        require(plan && plan->leadCost == cell.df && plan->clauses == clauses,
                "intersection selected the wrong lead: " + details);
        if (filteredPull) {
          require(selection.collector.collector == Collector::PULL && plan->route == -1 &&
                  cell.df < Postings::DOCS_BLOCK_SIZE && selection.groupConsults > 0,
                  "filtered pull never sought its common follower: " + details);
        } else {
          auto collector = cell.shape == IntersectionShape::FAR ? Collector::SCORE_WINDOWS : Collector::COUNT_WINDOWS;
          auto expected = cell.shape == IntersectionShape::FAR ? Route::CANDIDATE_SCORING_TERM : Route::GENERIC;
          require(selection.collector.collector == collector && plan->route == (int)expected,
                  "intersection used a different conjunction route: " + details);
          require(std::ranges::find(selection.probes, intersectionDocs * 3 / 4) != selection.probes.end(),
                  "intersection never probed common_a: " + details);
          if (cell.shape == IntersectionShape::AND3)
            require(std::ranges::find(selection.probes, intersectionDocs / 2) != selection.probes.end(),
                    "intersection never probed common_b: " + details);
        }
      } else if (cell.shape == IntersectionShape::PHRASE) {
        require(selection.collector.collector == Collector::PULL && selection.phraseVerifies > 0,
                "intersection used a different phrase route: " + details);
      } else {
        bool dead = cell.shape == IntersectionShape::DEAD_OR && (segments == 1 || ord != segments - 1);
        bool phrase = cell.shape != IntersectionShape::OR && !dead;
        require(selection.collector.collector == Collector::SCORE_WINDOWS &&
                    (selection.phraseVerifies > 0) == phrase &&
                    (dead ? selection.termLeadWindows > 0 : selection.maxScoreWindows > 0),
                "intersection used a different disjunction route: " + details);
      }
    }
  }
};

void warmIntersection(benchmark::State& state, IntersectionCell cell) {
  CollectionHelper helper("bench_docs_intersection_v2_s1_small");
  buildIntersection(helper, 1, false);
  auto& writer = *helper.getIndexWriter();
  BenchmarkReadIndex direct(writer, "mmap", intersectionChunk);
  auto oracle = intersectionOracle(*direct.reader(), cell, false);
  intersectionGeometry(state, oracle);
  auto mode = benchmarkReadMode();
  if (mode.empty()) mode = "mmap";
  BenchmarkReadIndex measured(writer, mode, intersectionChunk);
  auto expected = intersectionIds(cell, 1);
  auto& engine = helper.getSearchEngine();
  Answer ranked;
  {
    auto reference = intersectionRequest(engine, direct.reader(), cell, true);
    reference->execute(-2);
    checkIntersectionIds(*reference, expected);
    auto ids = intersectionRequest(engine, measured.reader(), cell, true);
    ids->execute(-2);
    checkIntersectionIds(*ids, expected);
    if (cell.scores()) {
      ranked = answer(*reference, "q", true);
      require(answer(*ids, "q", true) == ranked, "ordered scores differ");
    }
  }
  {
    SkipStatsScope stats;
    IntersectionRoute route;
    auto probe = intersectionRequest(engine, measured.reader(), cell);
    probe->execute(-2);
    route.check(*probe, cell, 1);
    if (cell.scores()) route.checkRankedIds(ranked);
    require(probe->getMatchCount("q") == (int64_t)expected.size(), "wrong measured count");
    auto protection = !measured.engine() ? "none" : env("LUXIR_BENCH_HEADROOM") == "0" ? "recorded" : "headroom";
    require(std::string_view(probe->readScope.protection()) == protection, "wrong warm read protection");
    state.counters["decoded_doc_blocks"] = SkipStats::docBlocksDecoded;
    state.counters["group_consults"] = SkipStats::groupTableConsults;
  }
#ifdef __linux__
  PerfCounts perf;
  bool counting = perf.start();
#endif
  bool failed = false;
  for (auto _ : state) {
    auto req = intersectionRequest(engine, measured.reader(), cell);
    req->execute(-2);
    failed |= !req->ok();
    benchmark::DoNotOptimize(req->docList());
  }
#ifdef __linux__
  if (counting) {
    auto sample = perf.stop();
    if (sample.running) state.counters["instructions/request"] = sample.instructions * sample.scale() / state.iterations();
  }
#endif
  require(!failed, "timed intersection request failed");
  require(measured.stayedWarm(), "measured reader fetched from source");
}

// Files pack several kinds. Charge each kind the overlap with its submitted
// ranges and count calls/ops that overlap it. The file totals include padding.
void collectIntersectionSourceKinds(const IntersectionRanges& submitted,
                                    const MeasuredDirectory::Mark& open, const MeasuredDirectory::Mark& cold,
                                    std::map<std::string, double>& totals) {
  using Extents = std::vector<std::pair<uint64_t, uint64_t>>;
  std::map<std::pair<std::string, PartKind>, Extents> byKind;
  for (const auto& [file, kind, offset, bytes] : submitted) byKind[{file, kind}].emplace_back(offset, offset + bytes);
  for (const auto& [key, extents] : byKind) {
    const auto& [file, kind] = key;
    const auto& after = cold.at(file);
    const auto& before = open.at(file);
    auto prefix = std::string(logicalKindNames[(size_t)kind]) + "_source_";
    std::set<uint64_t> calls;
    for (size_t i = before.submissions.size(); i < after.submissions.size(); ++i) {
      auto op = after.submissions[i];
      uint64_t next = op.offset;
      for (auto [start, end] : extents) {
        start = std::max(start, next);
        end = std::min(end, op.offset + op.length);
        if (start < end) {
          totals[prefix + "bytes"] += end - start;
          next = end;
        }
      }
      if (next != op.offset) {
        totals[prefix + "ops"]++;
        calls.insert(op.round);
      }
    }
    totals[prefix + "calls"] += calls.size();
  }
}

struct ColdIntersectionReader {
  std::shared_ptr<MeasuredDirectory> source;
  std::shared_ptr<StorageMemory> memory = std::make_shared<StorageMemory>();
  std::shared_ptr<CacheStorage> storage;
  std::shared_ptr<RoundCountingCore> core;
  std::shared_ptr<LogicalTrace> trace = std::make_shared<LogicalTrace>(true);
  TracedCacheDirectory directory;
  std::shared_ptr<IndexReader> reader;

  ColdIntersectionReader(const std::shared_ptr<Directory>& below, const CommitSnapshot& snapshot,
                         const ReadDelay& delay, const cache::CacheOptions& options, bool deletes = true)
      : source(std::make_shared<MeasuredDirectory>(below, snapshot.files, delay)),
        storage(std::make_shared<CacheStorage>(options, memory)),
        core(std::make_shared<RoundCountingCore>(storage->engine(), source->dispatch, source.get())),
        directory(source, trace, core, memory), reader(std::make_shared<IndexReader>(directory, snapshot)) {
    TestReadScope liveScope;
    for (const auto& segment : reader->segments()) {
      require(!deletes || segment.liveDocs() != nullptr, "missing fixture delete");
    }
  }
};

uint64_t intersectionChunks(const IntersectionRanges& ranges) {
  std::set<std::pair<std::string, uint64_t>> chunks;
  for (const auto& [file, kind, offset, bytes] : ranges) {
    for (uint64_t chunk = offset / intersectionChunk; chunk <= (offset + bytes + 15) / intersectionChunk; ++chunk) {
      chunks.emplace(file, chunk);
    }
  }
  return chunks.size();
}

// A pinned cell limits the request to the chunks of the widest segment's
// window ranges, below any segment's whole docs. The conjunction then reads
// the lead's docs and the followers' group entries, then the landing groups:
// the oracle's window ranges, at least one dependent wait more than whole
// reads. A scored lead and its norms are read whole and stay pinned.
void coldIntersection(benchmark::State& state, IntersectionCell cell, int segments, bool large, bool pinned = false) {
  CollectionHelper helper(std::format("bench_docs_intersection_v2_s{}_{}", segments, large ? "large" : "small"));
  buildIntersection(helper, segments, large);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto mode = env("LUXIR_BENCH_COLD_SOURCE", "ram");
  require(mode == "ram" || mode == "fs", "intersection cold source must be ram or fs");
  std::optional<SourceDirectory> fs;
  if (mode == "fs") fs.emplace();
  auto below = fs ? fs->directory : std::make_shared<RAMDir>();
  uint64_t indexBytes = 0;
  for (const auto& file : snapshot.files) {
    below->copyFile(writer->dir, file.name);
    indexBytes += file.size;
  }
  auto direct = std::make_shared<IndexReader>(*below, snapshot);
  require(direct->segments().size() == (size_t)segments &&
          direct->liveDocs() == (int64_t)segments * (intersectionDocs - 1), "lost segments or deletes");
  auto oracle = intersectionOracle(*direct, cell, large);
  intersectionGeometry(state, oracle);
  auto& engine = helper.getSearchEngine();
  auto ids = intersectionIds(cell, segments);
  auto identity = intersectionRequest(engine, direct, cell, true);
  identity->execute(-2);
  checkIntersectionIds(*identity, ids);
  auto reference = intersectionRequest(engine, direct, cell);
  reference->execute(-2);
  require(reference->ok() && reference->getMatchCount("q") == (int64_t)ids.size(), "unexpected direct count");
  const bool windows = pinned;
  uint64_t pins = 0;
  if (pinned) {
    std::map<int32_t, IntersectionRanges> windowed, whole;
    for (const auto& [use, alternatives] : oracle.uses) {
      windowed[std::get<0>(use)].insert(alternatives.window.begin(), alternatives.window.end());
      whole[std::get<0>(use)].insert(alternatives.whole.begin(), alternatives.whole.end());
    }
    uint64_t widest = 0, narrowest = UINT64_MAX;
    for (const auto& [segment, ranges] : windowed) widest = std::max(widest, intersectionChunks(ranges));
    for (const auto& [segment, ranges] : whole) narrowest = std::min(narrowest, intersectionChunks(ranges));
    require(widest < narrowest, "window ranges cover the whole docs");
    pins = widest * intersectionChunk;
  }
  state.counters["pin_limit"] = (double)pins;
  const auto& expectedAsks = windows ? oracle.window : oracle.whole;
  auto limit = [&](LocalReqHandle req) {
    if (pins) req->setReadPinLimit(pins);
    return req;
  };
  auto check = [&](const LocalReq& req) {
    require(req.ok(), req.errorMsg());
    require(req.getMatchCount("q") == (int64_t)ids.size(), "wrong intersection count");
    if (cell.scores()) require(answer(req, "q", false) == answer(*reference, "q", false), "scored answer changed");
  };

  auto delay = sourceDelay();
  cache::CacheOptions options;
  options.capacityBytes = 2 * indexBytes + (64ULL << 20);
  options.chunkBytes = intersectionChunk;
  options.headroom = false;
  options.reclaimReserveBytes = 0;
  {
    ColdIntersectionReader twin(below, snapshot, delay, options);
    auto openedCalls = twin.source->dispatch->calls.load();
    SkipStatsScope stats;
    IntersectionRoute route(!cell.scores());
    struct Probe { IntersectionRange range; bool hit; };
    std::vector<Probe> probes;
    Signal::listen("typedReadProbe", [&](void* payload, void* hit, void*) -> void* {
      const auto& range = *static_cast<const ReadRange*>(payload);
      if (!intersectionProduct(range.kind())) return nullptr;
      require(!twin.trace->entries().empty(), "probe outcome without a typed check");
      const auto& ask = twin.trace->entries().back();
      require(ask.input == &range.file() && ask.kind == range.kind() &&
                  ask.extent.offset() == range.extent().offset() && ask.extent.length() == range.extent().length(),
              "probe outcome differs from its typed check");
      probes.push_back({{std::string(ask.file), ask.kind, ask.extent.offset(), ask.extent.length()},
                        *static_cast<const bool*>(hit)});
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("typedReadProbe"); });
    auto req = limit(intersectionRequest(engine, twin.reader, cell));
    req->execute(-2);
    check(*req);
    if (windows) {
      require(SkipStats::termWindowSegments == segments, "pin-limited conjunction did not read windows");
      require(req->readPinnedPeak() <= pins, "pin-limited conjunction exceeded its limit");
    } else {
      route.check(*req, cell, segments);
    }
    if (cell.scores()) route.checkRankedIds(answer(*identity, "q", true));
    else if (!windows) route.checkCountIds(ids, segments);
    require(twin.source->dispatch->calls.load() > openedCalls, "intersection twin did not read cold source");
    require(std::string_view(req->readScope.protection()) == "recorded", "cold request escaped recording");
    for (const auto& probe : probes) {
      require(expectedAsks.contains(probe.range), "unexpected typed product probe");
      auto prefix = std::string(logicalKindNames[(size_t)std::get<1>(probe.range)]);
      state.counters[prefix + "_probes"] += 1;
      if (probe.hit) state.counters[prefix + "_resident_probes"] += 1;
    }
  }
  std::map<std::string, double> totals;
  for (auto _ : state) {
    ColdIntersectionReader measured(below, snapshot, delay, options);
    const auto& counted = measured.source;
    const auto& core = measured.core;
    const auto& trace = measured.trace;
    const auto& reader = measured.reader;
    auto open = counted->mark();
    core->demands.clear();
    core->rounds = core->sourceRounds = core->accountedCalls = 0;
    trace->clear();
    counted->dispatch->resetPeak();
    uint64_t waits = 0;
    uint64_t callsInWaves = 0;
    uint64_t waveStart = 0;
    auto onWave = [&](const TermReadResolver::WaveEvent& event) {
      uint64_t calls = counted->dispatch->calls.load();
      if (event.phase == TermReadResolver::WaveEvent::Phase::SEALED) waveStart = calls;
      else {
        callsInWaves += calls - waveStart;
        waits += calls != waveStart;
      }
    };
    TermReadResolver::Observer observer(onWave);
    uint64_t pinnedPeak = 0;
    {
      auto req = limit(intersectionRequest(engine, reader, cell));
      auto* old = TermReadResolver::setObserverForTests(&observer);
      auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
      auto start = std::chrono::steady_clock::now();
      req->execute(-2);
      state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
      check(*req);
      require(std::string_view(req->readScope.protection()) == "recorded", "cold request escaped recording");
      pinnedPeak = req->readPinnedPeak();
    }
    auto cold = counted->mark();
    uint64_t engineSubmits = core->rounds;
    IntersectionRanges asks, submitted, allSubmitted;
    for (const auto& ask : trace->entries()) {
      if (intersectionProduct(ask.kind) && ask.extent.length())
        asks.emplace(ask.file, ask.kind, ask.extent.offset(), ask.extent.length());
    }
    for (const auto& round : core->demands) {
      for (const auto& demand : *round) {
        allSubmitted.emplace(demand.file, demand.kind, demand.extent.offset(), demand.extent.length());
        if (intersectionProduct(demand.kind)) {
          require(demand.guarded, "failed intersection product read");
          submitted.emplace(demand.file, demand.kind, demand.extent.offset(), demand.extent.length());
        }
      }
    }
    require(asks == expectedAsks, "logical products differ from the independent oracle");
    require(std::ranges::includes(expectedAsks, submitted), "unexpected submitted product extent");
    for (const auto& [file, kind, offset, bytes] : submitted) {
      totals[std::string(logicalKindNames[(size_t)kind]) + "_submitted_bytes"] += bytes;
    }

    {
      auto req = limit(intersectionRequest(engine, reader, cell));
      req->execute(-2);
      check(*req);
    }
    Sample sample;
    std::map<std::string_view, uint64_t> unused;
    collect(sample, open, cold, counted->mark(), cell.name, false, {}, unused);
    require(sample.warmCalls == 0, "warm intersection made source reads");
    require(callsInWaves == sample.calls, "intersection source call escaped a resolver wave");
    uint64_t expectedWaits = (large ? 3 : 2) + windows;
    // A limit below a small dictionary's blocks also splits the dictionary wave.
    require(cell.shape == IntersectionShape::DEAD_OR ? waits > 0 && waits <= expectedWaits
            : windows ? waits >= expectedWaits : waits == expectedWaits, "unexpected cold dependency depth");
    auto cachedIds = limit(intersectionRequest(engine, reader, cell, true));
    cachedIds->execute(-2);
    checkIntersectionIds(*cachedIds, ids);
    if (cell.scores()) require(answer(*cachedIds, "q", true) == answer(*identity, "q", true), "ordered scores differ");
    collectIntersectionSourceKinds(allSubmitted, open, cold, totals);
    totals["dependent_waits"] += waits;
    totals["pinned_peak"] += pinnedPeak;
    totals["engine_submits"] += engineSubmits;
    totals["calls"] += sample.calls;
    totals["ops"] += sample.ops;
    totals["bytes"] += sample.bytes;
    totals["warm_calls"] += sample.warmCalls;
    for (const auto& [file, after] : cold) {
      auto suffix = file.substr(file.rfind('_') + 1);
      auto& before = open.at(file);
      totals["file_" + suffix + "_calls"] += after.calls - before.calls;
      totals["file_" + suffix + "_ops"] += after.ops - before.ops;
      totals["file_" + suffix + "_bytes"] += after.bytes - before.bytes;
    }
  }
  for (const auto& [name, value] : totals) state.counters[name] = value / state.iterations();
}

// Term sets over many segments: each named term bound as an exact lookup
// (declared) against one forward walk of each segment's dictionary, by set
// size. Every segment holds a random eighth of the vocabulary, so most lookups
// miss. Cold runs read through an empty cache, warm runs repeat on a filled one.
constexpr int termSetVocabulary = 32768;

std::string termSetTag(int tag) { return std::format("g{:05d}", tag); }

void buildTermSets(CollectionHelper& helper, int segments, int docs) {
  auto writer = helper.getIndexWriter();
  std::vector<int32_t> shape(segments, docs);
  if (helper.indexMatchesShape(shape)) return;
  require(writer->snapshots.readers.getReader()->segments().empty(), "unexpected existing term set snapshot");
  writer->setMergeFactor(segments + 2);
  SplitMix64 random(29);
  for (int segment = 0; segment < segments; ++segment) {
    std::vector<Doc> batch;
    batch.reserve(docs);
    for (int doc = 0; doc < docs; ++doc) {
      batch.push_back(flatdoc("id", docId(segment, doc), "tag_s", termSetTag((int)(random() % termSetVocabulary))));
    }
    auto result = helper.indexAll(batch, UpdateMessage::COMMIT);
    require(result.success && !result.total_errors, "failed to write term set fixture: " + result.error_message);
  }
}

LocalReqHandle termSetRequest(SearchEngine& engine, const std::shared_ptr<IndexReader>& reader,
                              std::span<const std::string> tags) {
  auto req = localReq(engine);
  req->reader = reader;
  auto& top = req->topDocs().countLimit().limit(10);
  top.rawQuery() = qb::anyOf(top.mr(), "tag_s", tags);
  return req;
}

void termSetLookup(benchmark::State& state, int terms, bool declared, bool warm) {
  int segments = unit_tests ? 4 : (int)envNumber("LUXIR_BENCH_TERMSET_SEGMENTS", "64");
  int docs = unit_tests ? 256 : 4096;
  // A second helper on the collection would restore the default merge factor and merge it.
  static std::map<int, std::unique_ptr<CollectionHelper>> helpers;
  auto& owned = helpers[segments];
  if (!owned) owned = std::make_unique<CollectionHelper>(std::format("bench_docs_term_sets_s{}_d{}", segments, docs));
  auto& helper = *owned;
  buildTermSets(helper, segments, docs);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto below = std::make_shared<RAMDir>();
  uint64_t indexBytes = 0;
  for (const auto& file : snapshot.files) {
    below->copyFile(writer->dir, file.name);
    indexBytes += file.size;
  }
  auto direct = std::make_shared<IndexReader>(*below, snapshot);
  require(direct->segments().size() == (size_t)segments, "lost term set segments");
  std::vector<std::string> tags;
  for (int i = 0; i < terms; ++i) tags.push_back(termSetTag((int)((int64_t)i * termSetVocabulary / terms)));
  auto& engine = helper.getSearchEngine();
  auto reference = termSetRequest(engine, direct, tags);
  reference->execute(-2);
  require(reference->ok(), reference->errorMsg());
  auto expected = reference->getMatchCount();
  state.counters["matches"] = (double)expected;

  auto cap = std::exchange(TermInSetQuery::maxDeclaredTermsForTests, declared ? SIZE_MAX : 0);
  auto restore = scope_guard([&] { TermInSetQuery::maxDeclaredTermsForTests = cap; });
  auto delay = sourceDelay();
  cache::CacheOptions options;
  options.capacityBytes = 2 * indexBytes + (64ULL << 20);
  options.headroom = false;
  options.reclaimReserveBytes = 0;
  std::optional<ColdIntersectionReader> shared;
  if (warm) {
    shared.emplace(below, snapshot, delay, options, false);
    auto req = termSetRequest(engine, shared->reader, tags);
    req->execute(-2);
    require(req->ok() && req->getMatchCount() == expected, "wrong warm-up term set count");
  }
  double calls = 0, waves = 0, peak = 0, batches = 0;
  for (auto _ : state) {
    std::optional<ColdIntersectionReader> fresh;
    if (!warm) fresh.emplace(below, snapshot, delay, options, false);
    auto& reader = warm ? *shared : *fresh;
    auto& dispatch = *reader.source->dispatch;
    auto before = dispatch.calls.load();
    auto wavesBefore = dispatch.waves.load();
    auto req = termSetRequest(engine, reader.reader, tags);
    SkipStatsScope stats;
    auto start = std::chrono::steady_clock::now();
    req->execute(-2);
    state.SetIterationTime(std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    require(req->ok(), req->errorMsg());
    require(req->getMatchCount() == expected, "wrong term set count");
    calls += (double)(dispatch.calls.load() - before);
    waves += (double)(dispatch.waves.load() - wavesBefore);
    peak += (double)req->memoryTracker.peak();
    batches += (double)SkipStats::termReadBatches;
  }
  state.counters["source_calls"] = calls / state.iterations();
  state.counters["source_waves"] = waves / state.iterations();
  state.counters["peak_request_bytes"] = peak / state.iterations();
  state.counters["term_read_batches"] = batches / state.iterations();
}

void registerIntersectionCells() {
  auto wrap = [](benchmark::State& state, auto run) {
    try {
      run();
    } catch (const std::exception& error) {
      state.SkipWithError(error.what());
      if (unit_tests) ADD_FAILURE() << error.what();
    }
  };
  auto warm = [=](IntersectionCell cell, std::string name) {
    benchmark::RegisterBenchmark("BM_DocsIntersection/" + name, [=](benchmark::State& state) {
      wrap(state, [&] { warmIntersection(state, cell); });
    })->UseRealTime();
  };
  auto cold = [=](IntersectionCell cell, std::string name) {
    for (int segments : {1, 2, 10}) {
      for (bool large : {false, true}) {
        auto label = std::format("BM_ColdRequest/{}/segments:{}/dict:{}/intersection",
            name, segments, large ? "large" : "small");
        benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
          wrap(state, [&] { coldIntersection(state, cell, segments, large); });
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  };
  for (auto cell : intersectionCells) {
    warm(cell, cell.name);
    cold(cell, cell.name);
  }
  // Term conjunctions under a pin limit below their whole docs: unscored, and
  // a scored lead with a term filter (far_seek).
  for (auto cell : {intersectionCells[0], intersectionCells[1], intersectionCells[2], intersectionCells[3],
                    intersectionCells[4]}) {
    for (bool large : {false, true}) {
      auto label = std::format("BM_ColdRequest/{}/segments:1/dict:{}/intersection/pinned", cell.name,
                               large ? "large" : "small");
      benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
        wrap(state, [&] { coldIntersection(state, cell, 1, large, true); });
      })->UseManualTime()->Unit(benchmark::kMillisecond);
    }
  }
  for (int df : {4, 128, 1024}) {
    for (bool spread : {true, false}) {
      if (df == 4 && spread) continue;
      IntersectionCell cell{IntersectionShape::AND2, "and2_docs", df, spread};
      auto name = std::format("{}/df:{}/{}", cell.name, df, spread ? "spread" : "clustered");
      warm(cell, name);
      cold(cell, name);
    }
  }
}

void BM_ColdRequest(benchmark::State& state, Shape shape, const char* name, int segments, bool large, bool ids,
                    OrdFormat idFormat = OrdFormat::AUTO) {
  try {
    coldRequest(state, shape, name, segments, large, ids, idFormat);
  } catch (const std::exception& error) {
    state.SkipWithError(error.what());
    if (unit_tests) ADD_FAILURE() << name << ": " << error.what();
  }
}

const bool registered = [] {
  // A delayed burst takes over a second per sample. Opt in with LUXIR_BENCH_COLD_EXECUTOR=1.
  if (env("LUXIR_BENCH_COLD_EXECUTOR") == "1") {
    for (bool pread : {true, false}) {
      for (bool late : {false, true}) {
        auto name = std::format("Tuning/BM_LateColdRead/{}_{}", pread ? "pread" : "delayed", late ? "late" : "alone");
        benchmark::RegisterBenchmark(name, [=](benchmark::State& state) {
          BM_LateColdRead(state, pread, late);
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
    benchmark::RegisterBenchmark("Tuning/BM_DeepColdQueue", BM_DeepColdQueue)->UseRealTime()->Unit(benchmark::kMillisecond);
  }
  registerIntersectionCells();
  for (bool warm : {false, true}) {
    for (int terms : {1024, 2048, 4096, 8192, 16384}) {
      for (bool declared : {true, false}) {
        auto label = std::format("BM_TermSetLookup/{}/terms:{}/{}", warm ? "warm" : "cold", terms,
                                 declared ? "declared" : "walk");
        benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
          try {
            termSetLookup(state, terms, declared, warm);
          } catch (const std::exception& error) {
            state.SkipWithError(error.what());
            if (unit_tests) ADD_FAILURE() << label << ": " << error.what();
          }
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  }
  const std::pair<const char*, Shape> shapes[] = {
      {"term", Shape::TERM}, {"phrase", Shape::PHRASE}, {"or4", Shape::OR4}, {"and2", Shape::AND2},
      {"two_ops", Shape::TWO_OPS}, {"term_range", Shape::TERM_RANGE}, {"count", Shape::COUNT}};
  for (auto [name, shape] : shapes) {
    for (bool large : {false, true}) {
      for (int n : {1, 2, 10}) {
        for (bool ids : {true, false}) {
          if (!ids && shape == Shape::COUNT) continue;
          auto shapeName = ids ? std::string(name) : std::string(name) + "_score";
          auto label = std::format("BM_ColdRequest/{}/segments:{}/dict:{}", shapeName, n, large ? "large" : "small");
          benchmark::RegisterBenchmark(label, [shape, shapeName, n, large, ids](benchmark::State& state) {
            BM_ColdRequest(state, shape, shapeName.c_str(), n, large, ids);
          })->UseManualTime()->Unit(benchmark::kMillisecond);
        }
      }
    }
  }
  for (int n : {1, 10}) {
    for (bool ids : {true, false}) {
      const char* name = ids ? "term" : "term_score";
      for (auto format : {OrdFormat::DIRECT, OrdFormat::PREDICTED}) {
        auto label = std::format("BM_ColdRequest/{}/segments:{}/dict:small/id_small/{}", name, n,
                                 format == OrdFormat::DIRECT ? "direct" : "predicted");
        benchmark::RegisterBenchmark(label, [name, n, ids, format](benchmark::State& state) {
          BM_ColdRequest(state, Shape::TERM, name, n, false, ids, format);
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  }
  for (int n : {1, 10}) {
    for (bool large : {false, true}) {
      for (auto shape : {0, 1, 2, 3}) {
        auto name = std::array{"direct", "predicted_zero", "predicted_residual", "sparse_docid"}[shape];
        auto label = std::format("BM_OrdinalPage/{}/segments:{}/dict:{}", name, n, large ? "large" : "small");
        benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
          try {
            ordinalPage(state, n, large, shape == 1 || shape == 2 ? OrdFormat::PREDICTED : OrdFormat::DIRECT,
                        shape == 2, shape == 3);
          } catch (const std::exception& error) {
            state.SkipWithError(error.what());
            if (unit_tests) ADD_FAILURE() << name << ": " << error.what();
          }
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  }
  for (int n : {1, 10}) {
    for (bool sparse : {false, true}) {
      for (bool constrained : {false, true}) {
        auto label = std::format("BM_NumericPage/{}/segments:{}/{}", sparse ? "sparse" : "dense", n,
                                 constrained ? "constrained" : "ample");
        benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
          try {
            numericPage(state, n, sparse, constrained);
          } catch (const std::exception& error) {
            state.SkipWithError(error.what());
            if (unit_tests) ADD_FAILURE() << label << ": " << error.what();
          }
        })->UseManualTime()->Unit(benchmark::kMillisecond);
      }
    }
  }
  for (int n : {1, 8}) {
    for (auto query : {"box_small", "box_medium", "box_half", "box_most", "box_global", "distance", "polygon",
                       "range_field"}) {
      for (auto [use, useName] : {std::pair(PointsUse::COUNT, "count"), std::pair(PointsUse::PAGE, "page"),
                                  std::pair(PointsUse::TERM, "term")}) {
        for (auto [store, storeName] : {std::pair(PointsStore::COLD, "cold"), std::pair(PointsStore::REPEAT, "repeat"),
                                        std::pair(PointsStore::CACHED, "cached"),
                                        std::pair(PointsStore::DIRECT, "direct")}) {
          auto label = std::format("BM_PointsRequest/{}/{}/segments:{}/{}", query, useName, n, storeName);
          benchmark::RegisterBenchmark(label, [=](benchmark::State& state) {
            try {
              pointsRequest(state, query, n, use, store);
            } catch (const std::exception& error) {
              state.SkipWithError(error.what());
              if (unit_tests) ADD_FAILURE() << label << ": " << error.what();
            }
          })->UseManualTime()->Unit(benchmark::kMillisecond);
        }
      }
    }
  }
  for (auto warm : {OrdinalWarm::OFFSETS, OrdinalWarm::ALL}) {
    auto label = warm == OrdinalWarm::OFFSETS ? "half_warm" : "warm";
    benchmark::RegisterBenchmark(std::format("BM_OrdinalPage/{}/segments:1", label), [=](benchmark::State& state) {
      try {
        ordinalPage(state, 1, warm == OrdinalWarm::OFFSETS, OrdFormat::DIRECT, false, false, warm);
      } catch (const std::exception& error) {
        state.SkipWithError(error.what());
        if (unit_tests) ADD_FAILURE() << label << ": " << error.what();
      }
    })->UseManualTime()->Unit(benchmark::kMillisecond);
  }
  for (auto cell : {
      BaselineCell{Shape::ABSENT_PHRASE, "absent_phrase", 1},
      BaselineCell{.shape = Shape::ABSENT_PHRASE, .name = "absent_phrase_present", .segments = 1, .present = true},
      BaselineCell{Shape::RARE_AND, "rare_and", 10},
      BaselineCell{.shape = Shape::RARE_AND, .name = "rare_and_common_first", .segments = 10, .commonFirst = true},
      BaselineCell{.shape = Shape::RARE_AND, .name = "rare_and_present", .segments = 10, .present = true},
      BaselineCell{Shape::OR_ABSENT_PHRASE, "or_absent_phrase", 1},
      BaselineCell{Shape::FAR_SEEK, "far_seek", 1},
      BaselineCell{Shape::SMALL_PAGE, "small_page", 1},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored", .segments = 1, .stored = true},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored", .segments = 10, .stored = true},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored_scattered", .segments = 1,
                   .stored = true, .scattered = true},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored_scattered", .segments = 10,
                   .stored = true, .scattered = true},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored_isolated_clustered", .segments = 10,
                   .stored = true, .isolateStored = true},
      BaselineCell{.shape = Shape::SMALL_PAGE, .name = "small_page_stored_isolated_scattered", .segments = 10,
                   .stored = true, .scattered = true, .isolateStored = true}}) {
    for (bool large : {false, true}) {
      if (large && cell.shape != Shape::RARE_AND) continue;
      cell.large = large;
      for (uint64_t chunk : {4096, 65536}) {
        for (bool constrained : {false, true}) {
          if (cell.isolateStored && constrained) continue;
          auto label = std::format("BM_ColdRequest/{}/segments:{}/dict:{}/chunk:{}/{}",
              cell.name, cell.segments, cell.large ? "large" : "small", chunk,
              constrained ? "constrained" : "ample");
          benchmark::RegisterBenchmark(label, [cell, chunk, constrained](benchmark::State& state) {
            try {
              constrainedBaseline(state, cell, chunk, constrained);
            } catch (const std::exception& error) {
              state.SkipWithError(error.what());
              if (unit_tests) ADD_FAILURE() << cell.name << ": " << error.what();
            }
          })->UseManualTime()->Unit(benchmark::kMillisecond);
        }
      }
    }
  }
  return true;
}();

} // namespace
} // namespace luxir::test
