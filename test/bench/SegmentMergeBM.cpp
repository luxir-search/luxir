// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "test/CollectionHelper.h"
#include "test/SchemaBuilder.h"
#include "test/TestData.h"
#include "luxir/codec/NumColumnFormat.h"
#include "luxir/index/VectorIndexBuilder.h"
#include "luxir/store/Manifest.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/random.h"

#include <cmath>
#include <ctime>

using namespace luxir;
using namespace luxir::test;

// CPU spent by one merge, in total and per field, and how much of the output
// was copied in encoded form instead of being encoded again.
//
// For numbers worth comparing, keep the files in memory, pin to one core type,
// and interleave repetitions:
//   TMPDIR=/dev/shm taskset -c 0-15 luxir_test --bench
//     --benchmark_filter=BM_SegmentMerge --benchmark_repetitions=5
//     --benchmark_enable_random_interleaving=true
// Compare cpu_ms, not the wall time: a merge uses every worker it can get.
namespace {

enum Fields : uint32_t {
  BODY = 1, STORED = 2, NUMBERS = 4, STRINGS = 8, VECTORS = 16, BOOK = 32,
  MIXED = BODY | STORED | NUMBERS | STRINGS
};

struct Shape {
  std::string name;
  uint32_t fields = MIXED;
  std::vector<int> rows = std::vector<int>(8, 32000);
  bool flipStored = false;  // every second segment stores its fields in the opposite order
  bool shuffled = false;    // timestamps and ids do not follow the document order
  int deleteOneIn = 0;  // at random
};

double cpuMs(clockid_t clock) {
  timespec t;
  clock_gettime(clock, &t);
  return (double)t.tv_sec * 1e3 + (double)t.tv_nsec / 1e6;
}

LuxirConfig mergeConfig(const std::filesystem::path& dir) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = dir.string();
  config.index.merge_factor = 10000;
  return config;
}

constexpr int DIMS = 384;

std::string docId(const Shape& shape, int64_t doc) {
  return shape.shuffled ? std::format("{:016x}", SplitMix64(doc + 7)()) : std::format("{:012}", doc);
}

void defineSchema(CollectionHelper& h, const Shape& shape) {
  using FC = api::FieldDef::FieldClass;
  using IM = api::FieldDef::IndexMode;
  SchemaBuilder schema;
  auto define = [&](const char* name, FC type, IM index) -> auto& {
    auto& field = schema.field(name);
    field.type = type;
    field.index = index;
    if (type == FC::TEXT) field.stored = true;
    else field.column = true;
    return field;
  };
  define("raw", FC::TEXT, IM::NONE);
  define("title", FC::TEXT, IM::NONE);
  define("ts", FC::DATE, IM::RANGE);
  define("num", FC::INT, IM::NONE);
  define("dbl", FC::DOUBLE, IM::NONE);
  define("status", FC::STRING, IM::MATCH);
  define("session", FC::STRING, IM::MATCH);
  define("path", FC::STRING, IM::NONE);
  if (shape.fields & VECTORS) {
    auto& field = define("v", FC::VECTOR, IM::NONE);
    field.dims = DIMS;
    field.metric = api::VectorMetric::L2;
    field.ann = rabitqAnn();
  }
  schema.set(h.collection());
}

void writeSegments(CollectionHelper& h, const Shape& shape) {
  auto w = h.getIndexWriter();
  SplitMix64 random(42);
  std::vector<double> cdf(300000);
  double sum = 0;
  for (size_t i = 0; i < cdf.size(); ++i) cdf[i] = sum += 1 / std::pow((double)i + 2, 1.05);
  auto words = [&] {
    std::string text;
    for (int t = 0; t < 60; ++t) {
      double u = (double)random.rint(1 << 30) / (1 << 30) * sum;
      auto rank = std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin();
      text += std::format("w{} ", rank * 7919 % 1000003);
    }
    return text;
  };
  std::ifstream book;
  if (shape.fields & BOOK) book.open(testDataPath("book.txt"));

  int64_t doc = 0;
  for (size_t segment = 0; segment < shape.rows.size(); ++segment) {
    auto& inv = w->obtainInverter();
    auto index = [&](const char* field, auto&& value) { inv.getIndexHandler(field).index(inv, value); };
    for (int i = 0; i < shape.rows[segment]; ++i, ++doc) {
      uint64_t mix = SplitMix64(doc + 7)();
      std::string text;
      if (shape.fields & BOOK) {
        while (text.empty() && std::getline(book, text)) if (text == "\r") text.clear();
      } else if (shape.fields & (BODY | STORED)) text = words();
      inv.startDoc();
      index("id", docId(shape, doc));
      if (shape.fields & BODY) index("body_t", text);
      if (shape.fields & STORED) {
        bool flip = shape.flipStored && segment % 2;
        auto title = std::format("title {}", doc);
        if (flip) index("title", title);
        index("raw", text);
        if (!flip) index("title", title);
      }
      if (shape.fields & NUMBERS) {
        int64_t tick = shape.shuffled ? (int64_t)random.rint(1 << 30) : doc;
        index("ts", (int64_t)(1700000000000LL + tick * 137 + random.rint(100)));
        index("num", (int64_t)random.rint(1000000));
        index("dbl", (double)random.rint(1000000) / 100);
      }
      if (shape.fields & STRINGS) {
        index("status", std::format("status{}", random.rint(40)));
        index("session", std::format("{:016x}", mix * 31));
        index("path", std::format("/path/{}/x", random.rint(100000)));
      }
      if (shape.fields & VECTORS) {
        std::vector<float> x(DIMS);
        SplitMix64 center(random.rint(2000) * 977 + 5);
        for (auto& v : x) v = (float)center.rint(2001) / 1000 - 1 + ((float)random.rint(1001) / 1000 - .5f);
        api::Val value;
        value.kind.emplace<api::Vector>().f32.emplace().v = std::span<const float>(x);
        index("v", value);
      }
      inv.finishDoc();
    }
    w->releaseInverter(inv, true);
    w->testDrain();
  }
  if (shape.fields & VECTORS) h.commit({"*"});
  else h.commit();
  if (shape.deleteOneIn) {
    std::vector<std::string> ids;
    for (int64_t d = 0; d < doc; ++d) if (!random.rint(shape.deleteOneIn)) ids.push_back(docId(shape, d));
    if (!h.deleteByIds(ids).success) throw std::runtime_error("fixture deletes failed");
    h.commit();
  }
}

bool dataFile(const std::filesystem::path& path) {
  auto name = path.filename().string();
  return Manifest::segmentDataFile(name) || name.contains(VectorIndexBuilder::NAME_PREFIX);
}

// Built once per shape and shared by its repetitions.
const std::filesystem::path& fixture(const Shape& shape) {
  static struct Fixtures {
    std::filesystem::path root = std::filesystem::temp_directory_path() / newUuid();
    std::map<std::string, std::filesystem::path> dirs;
    ~Fixtures() { std::error_code ignored; std::filesystem::remove_all(root, ignored); }
  } fixtures;
  auto& dir = fixtures.dirs[shape.name];
  if (dir.empty()) {
    auto path = fixtures.root / shape.name;
    std::filesystem::create_directories(path);
    LuxirNode node(mergeConfig(path));
    CollectionHelper h(node);
    defineSchema(h, shape);
    writeSegments(h, shape);
    dir = path;
  }
  return dir;
}

void BM_SegmentMerge(benchmark::State& state, Shape shape) {
  if (shape.fields & BOOK && skipBenchIfDataMissing(state,
      std::filesystem::exists(testDataPath("book.txt")), "book.txt")) return;
  if (unit_tests) for (auto& rows : shape.rows) rows /= 100;
  const auto& source = fixture(shape);
  for (auto _ : state) {
    // Data files are immutable, so each run links them and owns only its metadata.
    auto work = source.parent_path() / newUuid();
    auto remove = scope_guard([&] { std::filesystem::remove_all(work); });
    std::filesystem::create_directory(work);
    std::set<std::filesystem::path> inputs;
    double inputBytes = 0, outputBytes = 0;
    for (const auto& file : std::filesystem::recursive_directory_iterator(source)) {
      auto name = file.path().lexically_relative(source);
      if (file.is_directory()) {
        std::filesystem::create_directory(work / name);
      } else if (dataFile(file.path())) {
        std::filesystem::create_hard_link(file.path(), work / name);
        inputs.insert(name);
        inputBytes += (double)file.file_size();
      } else {
        std::filesystem::copy_file(file.path(), work / name);
      }
    }
    LuxirNode node(mergeConfig(work));
    CollectionHelper h(node);
    auto w = h.getIndexWriter();
    if (w->snapshots.readers.getReader()->segments().size() != shape.rows.size())
      throw std::runtime_error("unexpected merge inputs");

    // A field's lane can run another field while it waits. Charge each only
    // for its own time. Work a lane hands to other threads, such as the leaves
    // of large point indexes, and work outside the lanes is cpu_ms/other.
    struct Lane { std::string field; double start, nested = 0; };
    static thread_local std::vector<Lane> lanes;
    std::mutex mutex;
    std::map<std::string, double> fieldMs;
    int64_t chunks = 0, chunksCopied = 0, blocks = 0, blocksCopied = 0;
    double overlayStart = 0, overlayEnd = 0;
    Signal::listen("mergeFieldLane", [&](void* name, void*, void*) -> void* {
      auto& field = *(std::string*)name;
      lanes.push_back({field.substr(0, field.find('#')), cpuMs(CLOCK_THREAD_CPUTIME_ID)});
      return nullptr;
    });
    Signal::listen("segmentMergeBody", [&](void*, void*, void*) -> void* {
      auto lane = lanes.back();
      lanes.pop_back();
      double ms = cpuMs(CLOCK_THREAD_CPUTIME_ID) - lane.start;
      if (!lanes.empty()) lanes.back().nested += ms;
      std::lock_guard lock(mutex);
      fieldMs[lane.field] += ms - lane.nested;
      return nullptr;
    });
    Signal::listen("storedExtentChunksCopied", [&](void* copied, void* total, void*) -> void* {
      std::lock_guard lock(mutex);
      chunksCopied += *(int32_t*)copied;
      chunks += *(int32_t*)total;
      return nullptr;
    });
    Signal::listen("mergeNumericBlocksCopied", [&](void* copied, void* values, void*) -> void* {
      std::lock_guard lock(mutex);
      blocksCopied += *(int64_t*)copied;
      blocks += (*(int64_t*)values + NumColumnFormat::BLOCK_SIZE - 1) / NumColumnFormat::BLOCK_SIZE;
      return nullptr;
    });
    Signal::listen("mergeVectorOverlayPrepare", [&](void*, void*, void*) -> void* {
      if (!overlayStart) overlayStart = cpuMs(CLOCK_PROCESS_CPUTIME_ID);
      return nullptr;
    });
    Signal::listen("mergeLiveDocsDiff", [&](void*, void*, void*) -> void* {
      if (!overlayEnd) overlayEnd = cpuMs(CLOCK_PROCESS_CPUTIME_ID);
      return nullptr;
    });
    auto unlisten = scope_guard([] {
      for (auto name : {"mergeFieldLane", "segmentMergeBody", "storedExtentChunksCopied",
                        "mergeNumericBlocksCopied", "mergeVectorOverlayPrepare",
                        "mergeLiveDocsDiff"}) Signal::unlisten(name);
    });

    double cpu = cpuMs(CLOCK_PROCESS_CPUTIME_ID), wall = cpuMs(CLOCK_MONOTONIC);
    w->mergeSegments();
    double wallEnd = cpuMs(CLOCK_MONOTONIC), cpuEnd = cpuMs(CLOCK_PROCESS_CPUTIME_ID);

    state.SetIterationTime((wallEnd - wall) / 1e3);
    auto reader = w->snapshots.readers.getReader();
    if (reader->segments().size() != 1 || reader->segments()[0].maxDoc() != reader->liveDocs())
      throw std::runtime_error("merge did not leave one compact segment");
    for (const auto& file : std::filesystem::recursive_directory_iterator(work)) {
      if (file.is_regular_file() && dataFile(file.path())
          && !inputs.contains(file.path().lexically_relative(work))) outputBytes += (double)file.file_size();
    }
    state.counters["cpu_ms"] = cpuEnd - cpu;
    if (shape.fields & VECTORS) fieldMs["vector_overlay"] = overlayEnd - overlayStart;
    double other = cpuEnd - cpu;
    for (auto& [name, ms] : fieldMs) {
      state.counters["cpu_ms/" + name] = ms;
      other -= ms;
    }
    state.counters["cpu_ms/other"] = other;
    state.counters["input_mb"] = inputBytes / 1e6;
    state.counters["output_mb"] = outputBytes / 1e6;
    state.counters["stored_chunks"] = (double)chunks;
    state.counters["stored_chunks_copied"] = (double)chunksCopied;
    state.counters["numeric_blocks"] = (double)blocks;
    state.counters["numeric_blocks_copied"] = (double)blocksCopied;
  }
}

std::vector<int> equal(int rows) { return std::vector<int>(8, rows); }

std::vector<int> skewed() {
  auto rows = equal(8000);
  rows[0] = 200000;
  return rows;
}

// Named so that the usual -BM_Vector filter leaves the slow cases out.
constexpr auto BM_VectorSegmentMerge = BM_SegmentMerge;

#define SEGMENT_MERGE(id, ...) SEGMENT_MERGE_AS(BM_SegmentMerge, id, __VA_ARGS__)
#define SEGMENT_MERGE_AS(function, id, ...) \
  TUNING_BENCHMARK_CAPTURE(function, id, Shape{.name = #id, __VA_ARGS__}) \
      ->UseManualTime()->Iterations(1)->Unit(benchmark::kMillisecond)

SEGMENT_MERGE(mixed);
SEGMENT_MERGE(mixed_aligned, .rows = equal(32768));
SEGMENT_MERGE(mixed_shuffled, .shuffled = true);
SEGMENT_MERGE(mixed_skewed, .rows = skewed());
SEGMENT_MERGE(text, .fields = BODY, .rows = equal(60000));
// Real words. Each source ends in a partial chunk and has too few chunks to
// copy around it, so its stored fields are encoded again.
SEGMENT_MERGE(book, .fields = BODY | STORED | BOOK, .rows = equal(6000));
SEGMENT_MERGE(stored_same_order, .fields = STORED);
SEGMENT_MERGE(stored_flipped_order, .fields = STORED, .flipStored = true);
SEGMENT_MERGE(stored_deletes_1pct, .fields = STORED, .deleteOneIn = 100);
SEGMENT_MERGE(stored_deletes_5pct, .fields = STORED, .deleteOneIn = 20);
SEGMENT_MERGE_AS(BM_VectorSegmentMerge, vectors_80k, .fields = VECTORS, .rows = equal(10000));
SEGMENT_MERGE_AS(BM_VectorSegmentMerge, vectors_200k, .fields = VECTORS, .rows = equal(25000));

} // namespace
