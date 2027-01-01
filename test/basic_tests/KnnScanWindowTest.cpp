// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <format>
#include <map>
#include <set>
#include <atomic>
#include <chrono>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "luxir/query/KnnQuery.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/random.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/luxir_util.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/KnnTestUtils.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// What the sources under the cache read: each op by file name. Ops complete
// from another thread, and the files named in `failing` fail them.
struct SourceLog {
  struct Op {
    uint64_t offset, length;
  };
  std::mutex mutex;
  std::map<std::string, std::vector<Op>, std::less<>> ops;
  std::set<std::string, std::less<>> failing;
  // Dependent waves of the ops on `watched` files. An op issued on a thread
  // that is completing a watched op continues that op's wave; any other op is
  // one past the last wave completed. A watched op completes after `delay`, so the
  // ops a round issues together all start before any of them completes, unless
  // the issuing thread stalls for longer than `delay` between them: the delay
  // has to outlast the scheduling stalls of a loaded machine, or one round
  // counts as two waves.
  std::set<std::string, std::less<>> watched;
  std::chrono::milliseconds delay{0};
  int completedWave = 0, waves = 0;
  static inline thread_local int continuing = 0;

  void clear() {
    std::lock_guard lock(mutex);
    ops.clear();
    completedWave = waves = 0;
  }
  // The ops of `name` that overlap [offset, offset + length), sorted, clipped to it.
  std::vector<Op> within(std::string_view name, uint64_t offset, uint64_t length) {
    std::lock_guard lock(mutex);
    std::vector<Op> result;
    auto found = ops.find(name);
    if (found == ops.end()) return result;
    for (const auto& op : found->second) {
      uint64_t begin = std::max(op.offset, offset), end = std::min(op.offset + op.length, offset + length);
      if (begin < end) result.push_back({begin, end - begin});
    }
    std::ranges::sort(result, {}, &Op::offset);
    return result;
  }
  void fail(std::string_view name, bool on) {
    std::lock_guard lock(mutex);
    if (on) failing.emplace(name);
    else failing.erase(failing.find(name));
  }
};
SourceLog& sourceLog() {
  static SourceLog log;
  return log;
}

class LoggedSource final : public ReadSource {
  std::shared_ptr<ReadSource> inner;
  std::string name;
  std::vector<std::jthread> workers;
  std::mutex mutex;

public:
  LoggedSource(std::shared_ptr<ReadSource> inner, std::string name) : inner(std::move(inner)), name(std::move(name)) {}
  ~LoggedSource() override {
    std::lock_guard lock(mutex);
    workers.clear();
  }
  uint64_t size() const override { return inner->size(); }
  const ReadIdentity& identity() const override { return inner->identity(); }
  // No per-file limit: a queued fetch can be issued by whichever thread needs it first, the request's
  // own included, and its wave would be counted from that thread.
  Shape shape() const override {
    Shape shape = inner->shape();
    shape.concurrency = 1024;
    return shape;
  }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    bool failing, watched;
    int wave = 0;
    std::chrono::milliseconds delay{0};
    std::vector<ReadOp> copy(ops.begin(), ops.end());
    auto& log = sourceLog();
    {
      std::lock_guard lock(log.mutex);
      for (const auto& op : ops) log.ops[name].push_back({op.offset, op.length});
      failing = log.failing.contains(name);
      watched = log.watched.contains(name);
      if (watched) {
        wave = SourceLog::continuing ? SourceLog::continuing : log.completedWave + 1;
        log.waves = std::max(log.waves, wave);
        delay = log.delay;
      }
    }
    ReadDone finish = [&log, done = std::move(done), wave](size_t op, std::exception_ptr error) {
      if (wave) {
        std::lock_guard lock(log.mutex);
        log.completedWave = std::max(log.completedWave, wave);
      }
      int outer = std::exchange(SourceLog::continuing, wave);
      done(op, std::move(error));
      SourceLog::continuing = outer;
    };
    std::lock_guard lock(mutex);
    workers.emplace_back([this, copy = std::move(copy), finish = std::move(finish), failing, delay]() {
      std::this_thread::sleep_for(delay);
      if (!failing) {
        inner->read(copy, finish);
        return;
      }
      for (size_t i = 0; i < copy.size(); i++) {
        finish(i, std::make_exception_ptr(FileIOException("injected read failure")));
      }
    });
  }
};

class LoggedSourceDirectory : public DelegatingDirectory {
public:
  using DelegatingDirectory::DelegatingDirectory;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return source;
    return std::make_shared<LoggedSource>(std::move(source), std::string(name));
  }
};

class LoggedSourceLayer : public DelegatingDirFactory {
public:
  using DelegatingDirFactory::DelegatingDirFactory;
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    return std::make_shared<LoggedSourceDirectory>(delegate->directory(root, path, std::move(options)));
  }
  std::string describe() const override { return "knn_logged_source(" + delegate->describe() + ")"; }
};

// Registered before the registries freeze at test startup.
const bool loggedSourceLayerRegistered = [] {
  StorageRegistry::global().addLayer(
      "knn_logged_source", [](std::unique_ptr<DirectoryFactory> inner, const StorageContext&) -> std::unique_ptr<DirectoryFactory> {
        return std::make_unique<LoggedSourceLayer>(std::move(inner));
      });
  return true;
}();

// A file-backed node whose segment files are cached images over logged sources.
// Request pins are recorded, so a request's pinned peak shows what it held.
LuxirConfig cachedConfig(const std::filesystem::path& path, const std::string& chunkBytes = "64KiB") {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.layers = {"knn_logged_source", "cache"};
  config.store.options = {{"cache", {{"bytes", "256MiB"}, {"headroom", "false"}, {"chunk-bytes", chunkBytes}}}};
  return config;
}

// Large enough that each vector column spills to a physical file of its own,
// as a production one does.
constexpr int32_t kDims = 256;
constexpr int kDocs = 7000;
constexpr int64_t kVectorBytes = kDims * (int64_t)sizeof(float);
constexpr int64_t kWindowBytes = 128 * kVectorBytes;  // two cache chunks
constexpr int64_t kAheadBytes = 4 * kWindowBytes;
constexpr uint64_t kChunkBytes = 64 << 10;  // the cache's chunk

std::vector<float> vectorOf(int seed) {
  std::vector<float> v(kDims);
  for (int d = 0; d < kDims; d++) v[(size_t)d] = (float)(((uint64_t)seed * 2654435761u + (uint64_t)d * 40503u) % 1001) / 100.0f;
  return v;
}

// Every doc has dense_v; two docs in three have sparse_v; four in five have
// one to three multi_vs vectors. p_s selects most docs, c_s about one in seven,
// t_s one in three (more domain docs than a look-ahead batch holds), r_s one
// in 500 (few enough that their vectors touch few of the cache's chunks).
std::vector<Doc> corpus() {
  std::vector<Doc> docs;
  for (int i = 0; i < kDocs; i++) {
    int n = i;
    Doc doc = flatdoc("id", "d" + std::to_string(n), "dense_v", vectorOf(n),
                      "c_s", "c" + std::to_string(i % 7), "p_s", i % 10 == 0 ? "no" : "yes",
                      "t_s", i % 3 == 0 ? "y" : "n", "r_s", i % 500 == 1 ? "y" : "n");
    if (i % 3 != 0) appendFlat(doc, "sparse_v", vectorOf(n + 7));
    if (i % 5 != 0) {
      std::vector<std::vector<float>> multi;
      for (int k = 0; k <= i % 3; k++) multi.push_back(vectorOf(n * 3 + k));
      appendFlat(doc, "multi_vs", multi);
    }
    docs.push_back(std::move(doc));
  }
  return docs;
}

struct Hits {
  std::vector<std::string> ids;
  std::vector<float> scores;
  bool operator==(const Hits&) const = default;
};

Hits exactKnn(LuxirNode& node, std::string_view field, std::string_view filterField = {},
              std::string_view filterValue = {}, bool ok = true, uint64_t* pinnedPeak = nullptr,
              uint64_t pinLimit = 0) {
  auto req = localReq(node.getSearchEngine());
  req->setReadPinLimit(pinLimit);
  auto& cur = req->collection("main").topDocs("q");
  cur.getScores().countLimit().fields({"id"});
  cur.rawQuery() = qb::knn(cur.mr(), field, vectorOf(5), 12, 0, true, 0, 0.0f);
  if (!filterField.empty()) {
    auto& td = std::get<api::TopDocs>(cur.rawOp().kind);
    api::Filter* filter = build::allocArray(td.filter, 1, cur.mr());
    auto* q = (api::Query*)cur.mr().allocate(sizeof(api::Query), alignof(api::Query));
    new (q) api::Query(qb::match(cur.mr(), filterField, filterValue));
    filter[0].query = q;
  }
  req->execute(true);
  if (ok) {
    EXPECT_OK(req);
  } else {
    EXPECT_FALSE(req->ok());
  }
  if (pinnedPeak) *pinnedPeak = req->readPinnedPeak();
  Hits hits;
  const auto* list = req->docList("q");
  if (!list) return hits;
  if (const auto* ids = list->columns.find("id")) {
    for (const auto& id : std::get<api::ColStr>(ids->kind).v) hits.ids.emplace_back(id);
  }
  if (const auto* scores = list->columns.find("_score_")) {
    for (float s : std::get<api::ColFloat>(scores->kind).v) hits.scores.push_back(s);
  }
  return hits;
}

void indexCorpus(LuxirNode& node, bool defineSchema = true) {
  CollectionHelper h(node, "main");
  if (!defineSchema) {
    ASSERT_TRUE(h.indexAll(corpus(), UpdateMessage::COMMIT).success);
    return;
  }
  SchemaBuilder schema;
  for (const char* suffix : {"_v", "_vs"}) {
    auto& f = schema.templ(suffix);
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.metric = api::VectorMetric::L2;
    if (std::string_view(suffix) == "_vs") f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  schema.set(h.collection());
  ASSERT_TRUE(h.indexAll(corpus(), UpdateMessage::COMMIT).success);
}

// A field's value column in one segment, and the file holding it; for a
// variable-size column also its end offsets and their file.
struct Column {
  uint32_t filenum;
  std::string name;  // of the file
  uint64_t offset, length;
  InputFile* file;
  std::string offsetsName;  // of the end offsets' file; empty for a fixed-size column
};
std::vector<Column> columns(LuxirNode& node, std::string_view field) {
  CollectionHelper h(node, "main");
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  std::vector<Column> result;
  for (auto& segment : reader->segments()) {
    auto& postings = segment.postingsReader();
    const auto* info = postings.fieldInfo(field);
    if (!info || !info->bytesColumn()) continue;
    const auto& slice = info->bytesColumn()->values;
    auto filenum = slice.location.filenum();
    const auto& offsets = info->bytesColumn()->endOffsets;
    auto segName = postings.core().segmentName();
    result.push_back({filenum, Postings::getIndexFileName(segName, filenum),
                      slice.location.offset(), slice.bytes, postings.core().getFile(filenum),
                      offsets ? Postings::getIndexFileName(segName, offsets.location.filenum()) : std::string()});
  }
  return result;
}

std::vector<SourceLog::Op> readsOf(const Column& column) {
  return sourceLog().within(column.name, column.offset, column.length);
}

// Every byte was read once: sorted ops do not overlap.
void expectEachByteOnce(const std::vector<SourceLog::Op>& ops) {
  for (size_t i = 1; i < ops.size(); i++) {
    EXPECT_LE(ops[i - 1].offset + ops[i - 1].length, ops[i].offset) << "op " << i << " overlaps";
  }
}

uint64_t bytesOf(const std::vector<SourceLog::Op>& ops) {
  uint64_t bytes = 0;
  for (const auto& op : ops) bytes += op.length;
  return bytes;
}

}  // namespace

// An exact kNN scan over cached vector files returns what the in-memory path
// returns, and never pins the values whole into the request: a scan of most of
// the vectors pins bounded windows in turn and advises the next ones, a
// selective walk fills just the chunks of its vectors.
TEST(KnnScanWindowTest, cachedFlatScansReadBoundedWindows) {
  auto saved = KnnQuery::tuning;
  auto restore = scope_guard([&] { KnnQuery::tuning = saved; });
  KnnQuery::tuning.scanWindowBytes = kWindowBytes;
  KnnQuery::tuning.scanAheadBytes = kAheadBytes;

  LuxirNode memory;
  indexCorpus(memory);

  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  struct Case {
    std::string field, filterField, filterValue;
    bool windows;    // reads most of the vectors
    bool selective;  // reads few enough vectors to fill under a quarter of the column
  };
  std::vector<Case> cases = {
      {"dense_v", "", "", true, false},              // sequential
      {"dense_v", "p_s", "yes", true, false},        // filtered sequential
      {"dense_v", "c_s", "c3", false, false},        // domain walk
      {"dense_v", "r_s", "y", false, true},          // a selective domain walk
      {"sparse_v", "", "", true, false},             // sparse sequential
      {"sparse_v", "c_s", "c3", false, false},       // sparse walk
      {"sparse_v", "r_s", "y", false, true},         // a selective sparse walk
      {"multi_vs", "", "", true, false},             // multi-valued sequential
      {"multi_vs", "p_s", "yes", true, false},       // multi-valued walk of most documents
      {"multi_vs", "c_s", "c3", false, false},       // multi-valued walk
      {"multi_vs", "r_s", "y", false, true},         // a selective multi-valued walk
      {"dense_v", "id", "d1007", false, true},       // a walk of one document
      {"dense_v", "t_s", "y", false, false},         // more documents than a look-ahead batch
      {"multi_vs", "t_s", "y", false, false},        // multi-valued, the same
  };
  for (const auto& c : cases) {
    SCOPED_TRACE(c.field + " " + c.filterField + ":" + c.filterValue);
    LuxirNode node(config);  // reopened: nothing is resident
    auto cols = columns(node, c.field);
    ASSERT_FALSE(cols.empty());
    uint64_t columnBytes = 0;
    for (const auto& column : cols) columnBytes = std::max(columnBytes, column.length);
    auto expected = exactKnn(memory, c.field, c.filterField, c.filterValue);
    ASSERT_FALSE(expected.ids.empty());
    sourceLog().clear();
    uint64_t pinned = 0;
    EXPECT_EQ(expected, exactKnn(node, c.field, c.filterField, c.filterValue, true, &pinned));
    // The request never holds a column: its windows and batches pin apart and let go.
    EXPECT_LT(pinned, columnBytes);
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      for (const auto& op : ops) EXPECT_LT(op.length, column.length);
      if (c.windows) {
        // A window and the advice issued with it, rounded out to whole chunks.
        for (const auto& op : ops) EXPECT_LE(op.length, (uint64_t)(kWindowBytes + kAheadBytes) + 2 * kChunkBytes);
        EXPECT_GE(ops.size(), 5u);
      }
      if (c.selective) {
        EXPECT_LT(bytesOf(ops) * 4, column.length);
      }
    }
    // Again, now resident: the same hits, nothing read.
    sourceLog().clear();
    EXPECT_EQ(expected, exactKnn(node, c.field, c.filterField, c.filterValue));
    for (const auto& column : cols) EXPECT_TRUE(readsOf(column).empty());
  }
}

// A selective walk pins all vectors of a chunk at once. It reads the chunks of
// its own vectors and no others, whatever their size, and does without when the
// request's pin limit refuses them.
TEST(KnnScanWindowTest, selectiveWalksReadOnlyTheirChunks) {
  LuxirNode memory;
  indexCorpus(memory);
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  {
    LuxirNode node(cachedConfig(path));
    indexCorpus(node);
  }
  struct Case { const char *field, *filterField, *filterValue; };
  for (uint64_t chunk : {4u << 10, 16u << 10, 64u << 10}) {
    if (chunk < minCacheChunk()) continue;
    auto config = cachedConfig(path, std::to_string(chunk));
    for (auto c : {Case{"dense_v", "r_s", "y"}, Case{"dense_v", "c_s", "c3"}, Case{"sparse_v", "r_s", "y"},
                   Case{"sparse_v", "c_s", "c3"}, Case{"multi_vs", "c_s", "c3"}}) {
      SCOPED_TRACE(std::format("{} {}:{} chunk {}", c.field, c.filterField, c.filterValue, chunk));
      auto expected = exactKnn(memory, c.field, c.filterField, c.filterValue);
      ASSERT_FALSE(expected.ids.empty());
      {
        LuxirNode node(config);  // reopened: nothing is resident
        auto cols = columns(node, c.field);
        ASSERT_EQ(1u, cols.size());
        const auto& column = cols[0];
        // The chunks of the vectors the filter keeps, with a view's slack.
        std::set<uint64_t> wanted;
        std::string_view filter = c.filterField, field = c.field;
        for (int64_t i = 0, rank = 0; i < kDocs; i++) {
          int64_t vectors = field == "dense_v" ? 1 : field == "sparse_v" ? i % 3 != 0 : i % 5 == 0 ? 0 : i % 3 + 1;
          bool kept = filter == "r_s" ? i % 500 == 1 : i % 7 == 3;
          if (kept && vectors > 0) {
            uint64_t begin = column.offset + (uint64_t)(rank * kVectorBytes);
            uint64_t last = std::min<uint64_t>(begin + (uint64_t)(vectors * kVectorBytes) + kReadViewSlack, column.file->size()) - 1;
            for (uint64_t at = begin / chunk; at <= last / chunk; at++) wanted.insert(at);
          }
          rank += vectors;
        }
        sourceLog().clear();
        int64_t blocks = KnnQuery::scanBlocksForTests.load();
        EXPECT_EQ(expected, exactKnn(node, c.field, c.filterField, c.filterValue));
        // The cache may read through a short gap to reach the next chunk, never past the last one.
        // Ops on the file outside the column belong to other parts of it.
        for (const auto& op : readsOf(column)) {
          for (uint64_t at : {op.offset / chunk, (op.offset + op.length - 1) / chunk}) {
            bool edge = at == column.offset / chunk || at == (column.offset + column.length - 1) / chunk;
            EXPECT_TRUE(edge || wanted.contains(at)) << "chunk " << at;
          }
        }
        EXPECT_GT(KnnQuery::scanBlocksForTests.load(), blocks);
        // Refused: the blocks give way to single vectors. Smaller limits refuse other parts of the request.
        if (uint64_t limit = 5 * chunk; limit > 128 << 10) {
          uint64_t pinned = 0;
          int64_t refused = KnnQuery::scanBlocksRefusedForTests.load();
          EXPECT_EQ(expected, exactKnn(node, c.field, c.filterField, c.filterValue, true, &pinned, limit));
          EXPECT_LE(pinned, limit);
          EXPECT_GT(KnnQuery::scanBlocksRefusedForTests.load(), refused);
        }
      }
    }
  }
}

// A walk split into ranges reads windows or vector by vector as the whole
// walk does, and returns the same hits.
TEST(KnnScanWindowTest, splitWalksReadAsTheWholeWalk) {
  auto saved = KnnQuery::tuning;
  auto grains = std::pair{KnnQuery::scanTaskGrainVectors, KnnQuery::flatScanTaskGrainValues};
  auto restore = scope_guard([&] {
    KnnQuery::tuning = saved;
    std::tie(KnnQuery::scanTaskGrainVectors, KnnQuery::flatScanTaskGrainValues) = grains;
  });
  KnnQuery::tuning.scanWindowBytes = kWindowBytes;
  KnnQuery::tuning.scanAheadBytes = kAheadBytes;

  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  struct Case { const char *field, *filterField, *filterValue; bool perVector; };
  for (auto c : {Case{"multi_vs", "p_s", "yes", false}, Case{"sparse_v", "p_s", "yes", false},
                 Case{"multi_vs", "r_s", "y", true}}) {
    SCOPED_TRACE(std::string(c.field) + " " + c.filterField + ":" + c.filterValue);
    // Whether the search split, and whether it read vector by vector.
    auto scan = [&](int64_t grain, Hits& hits) {
      KnnQuery::scanTaskGrainVectors = KnnQuery::flatScanTaskGrainValues = grain;
      LuxirNode node(config);  // reopened: nothing is resident
      int64_t ranges = KnnQuery::flatRangeUnitsForTests.load(), perVector = KnnQuery::perVectorScansForTests.load();
      hits = exactKnn(node, c.field, c.filterField, c.filterValue);
      return std::pair{KnnQuery::flatRangeUnitsForTests.load() > ranges, KnnQuery::perVectorScansForTests.load() > perVector};
    };
    Hits whole, split;
    EXPECT_EQ(std::pair(false, c.perVector), scan((int64_t)1 << 40, whole));
    EXPECT_EQ(std::pair(true, c.perVector), scan(4, split));
    EXPECT_FALSE(whole.ids.empty());
    EXPECT_EQ(whole, split);
  }
}

// Whole scans of columns that together are far larger than the cache leave what another search reads resident:
// the cache takes the windows the scans are done with.
TEST(KnnScanWindowTest, scansLeaveOtherReadsResident) {
  auto saved = KnnQuery::tuning;
  auto restore = scope_guard([&] { KnnQuery::tuning = saved; });
  KnnQuery::tuning.scanWindowBytes = kWindowBytes;
  KnnQuery::tuning.scanAheadBytes = kAheadBytes;
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  {
    LuxirNode node(cachedConfig(path));
    indexCorpus(node);
  }
  auto config = cachedConfig(path);
  config.store.options = {{"cache", {{"bytes", "10MiB"}, {"headroom", "false"}}}};
  LuxirNode node(config);
  uint64_t scanned = 0;
  for (const char* field : {"dense_v", "multi_vs"}) {
    for (const auto& column : columns(node, field)) scanned += column.length;
  }
  ASSERT_GT(scanned, 15u << 20);
  auto hot = [&] { return exactKnn(node, "sparse_v", "r_s", "y"); };
  auto hotReads = [&] {
    uint64_t bytes = 0;
    for (const auto& column : columns(node, "sparse_v")) bytes += bytesOf(readsOf(column));
    return bytes;
  };
  sourceLog().clear();
  auto expected = hot();
  uint64_t cold = hotReads();
  ASSERT_GT(cold, 0u);
  EXPECT_EQ(expected, hot());
  auto dense = exactKnn(node, "dense_v"), multi = exactKnn(node, "multi_vs");
  sourceLog().clear();
  for (int i = 0; i < 3; i++) {
    EXPECT_EQ(dense, exactKnn(node, "dense_v"));
    EXPECT_EQ(multi, exactKnn(node, "multi_vs"));
  }
  uint64_t reread = 0;
  for (const auto& column : columns(node, "dense_v")) reread += bytesOf(readsOf(column));
  EXPECT_GT(reread, 0u);  // The scans did not fit.
  EXPECT_EQ(expected, hot());
  // A slow machine can need a chunk before a scan reports a window it is done with, so a few may go.
  EXPECT_LT(hotReads(), cold / 2);
}

// A failed read fails the search that needed it, and leaves later searches alone.
TEST(KnnScanWindowTest, failedReadsFailTheSearch) {
  auto saved = KnnQuery::tuning;
  auto restore = scope_guard([&] { KnnQuery::tuning = saved; });
  KnnQuery::tuning.scanWindowBytes = kWindowBytes;
  KnnQuery::tuning.scanAheadBytes = kAheadBytes;
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  LuxirNode node(config);
  auto cols = columns(node, "dense_v");
  ASSERT_FALSE(cols.empty());
  for (const auto& column : cols) sourceLog().fail(column.name, true);
  // Window scan and per-vector walk: a fill of the column fails.
  exactKnn(node, "dense_v", "", "", false);
  exactKnn(node, "dense_v", "c_s", "c3", false);
  for (const auto& column : cols) sourceLog().fail(column.name, false);
  LuxirNode memory;
  indexCorpus(memory);
  EXPECT_EQ(exactKnn(memory, "dense_v"), exactKnn(node, "dense_v"));
  EXPECT_EQ(exactKnn(memory, "dense_v", "c_s", "c3"), exactKnn(node, "dense_v", "c_s", "c3"));
}

namespace {

// Cold IVF rescoring. 4 KiB vectors, enough of them per segment that each
// segment's iv_v column spills to a file of its own, whose source ops are then
// all the rescore's.
constexpr int kRescoreDims = 1024, kRescoreDocs = 1100;  // docs per segment

std::vector<float> rescoreVector(int i) {
  std::vector<float> v(kRescoreDims);
  v[0] = (float)(i % 40);
  v[1] = (float)(i % kRescoreDocs / 40);  // every segment has neighbours of every vector
  for (int d = 2; d < kRescoreDims; d++) v[(size_t)d] = (float)((i * 7 + d) % 13) / 13.0f;
  return v;
}

std::string vectorJson(std::span<const float> vector) {
  std::string json = "[";
  for (float x : vector) json += (json.size() > 1 ? "," : "") + std::format("{}", x);
  return json + "]";
}

// Direct (mapped) files, or cached images over logged sources. Merges wait, so
// the segments stay apart.
LuxirConfig rescoreConfig(const std::filesystem::path& path, bool cached) {
  LuxirConfig config;
  if (cached) config = cachedConfig(path);
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.index.merge_factor = 100;
  return config;
}

void deleteNearQuery(LuxirNode& node) {
  CollectionHelper h(node, "main");
  ASSERT_TRUE(h.deleteByIds({"d123", "d164"}, UpdateMessage::COMMIT).success);
}

// `segments` segments: iv_v on every doc, two iv_vs vectors on one doc in four,
// g_s groups of three docs; IVF overlays of `ann` on both fields; then, with
// `deletes`, deletes of docs near the query.
void indexRescoreCorpus(const LuxirConfig& config, int segments, const api::VectorAnnDef& ann = rabitqAnn(4),
                        bool deletes = true) {
  LuxirNode node(config);
  CollectionHelper h(node, "main");
  SchemaBuilder schema;
  for (const char* suffix : {"_v", "_vs"}) {
    auto& f = schema.templ(suffix);
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = kRescoreDims;
    f.metric = api::VectorMetric::L2;
    f.ann = ann;
    if (std::string_view(suffix) == "_vs") f.multi = api::FieldDef::MultiMode::DEFAULT;
  }
  schema.set(h.collection());
  for (int segment = 0; segment < segments; segment++) {
    std::vector<Doc> docs;
    for (int i = segment * kRescoreDocs; i < (segment + 1) * kRescoreDocs; i++) {
      Doc doc = flatdoc("id", "d" + std::to_string(i), "iv_v", rescoreVector(i), "g_s", "g" + std::to_string(i / 3));
      if (i % 4 == 0) appendFlat(doc, "iv_vs", std::vector<std::vector<float>>{rescoreVector(i + 1), rescoreVector(i + 2)});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  h.commit({"vec.iv_v", "vec.iv_vs"});
  if (deletes) deleteNearQuery(node);
  ASSERT_EQ((size_t)segments, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());
}

struct RescoreRun {
  std::vector<std::pair<std::string, float>> rows;  // id, score
  bool ok = false;
  uint64_t pinnedPeak = 0;  // the request's
  bool operator==(const RescoreRun& other) const { return ok == other.ok && rows == other.rows; }
};

// A top-5 search of `field` near doc 123. Without refine_candidates a RaBitQ
// overlay rescores in two stages (seeds, then the bounds that reach the
// floor); with it, the candidates in one.
struct RescoreCase {
  std::string field, knn, request;  // extra knn and request members
  int k = 5;
  std::string ivf = R"({"min_scan_fraction":0.5})";
  int near = 123;  // the doc whose vector is the query
};
const std::vector<RescoreCase> kRescoreCases = {
    {"iv_v", "", ""},
    {"iv_v", R"(,"refine_candidates":40)", ""},
    {"iv_vs", "", ""},
    {"iv_v", "", R"(,"collapse":"g_s")"},
    {"iv_vs", R"(,"unit":"groups")", R"(,"collapse":"g_s")"},
    {"iv_v", "", R"(,"filter":["g_s:g41"])"},
    {"iv_v", "", "", 40}};

RescoreRun rescoreKnn(LuxirNode& node, const RescoreCase& c, uint64_t pinLimit = 0) {
  auto req = localReq(node.getSearchEngine());
  req->setReadPinLimit(pinLimit);
  std::string json = std::string(R"({"collection":"main","get_scores":true,"document_format":"rows","fields":["id"],)")
      + std::format(R"("limit":{},"query":{{"knn":{{"field":"{}","query":{},"k":{},"ivf":{})",
                    c.k, c.field, vectorJson(rescoreVector(c.near)), c.k, c.ivf)
      + c.knn + "}}" + c.request + "}";
  if (!api::read_json(req->rawRequest(), json, req->mr)) throw std::runtime_error(json);
  req->execute(true);
  RescoreRun run{{}, req->ok(), req->readPinnedPeak()};
  for (auto* response : req->responses) {
    auto* value = response->proto.ops.find("q");
    if (value == nullptr) continue;
    for (const auto& doc : (*value)->docList()->docs) {
      run.rows.emplace_back(std::string(doc.fields.at("id")->asString()), std::get<float>(doc.fields.at("_score_")->kind));
    }
  }
  return run;
}

// The mapped files' answers to `cases`.
std::vector<RescoreRun> directRescores(const std::filesystem::path& path,
                                       const std::vector<RescoreCase>& cases = kRescoreCases) {
  LuxirNode direct(rescoreConfig(path, false));
  std::vector<RescoreRun> runs;
  for (const auto& c : cases) {
    runs.push_back(rescoreKnn(direct, c));
    EXPECT_TRUE(runs.back().ok);
    EXPECT_FALSE(runs.back().rows.empty());
  }
  return runs;
}

// Waves of reads (see SourceLog) on the given columns' or other files while in scope.
struct WatchedColumns {
  explicit WatchedColumns(const std::vector<Column>& cols, const std::vector<std::string>& files = {}) {
    std::lock_guard lock(sourceLog().mutex);
    for (const auto& column : cols) sourceLog().watched.insert(column.name);
    for (const auto& file : files) sourceLog().watched.insert(file);
    sourceLog().delay = std::chrono::milliseconds(25);
  }
  ~WatchedColumns() {
    std::lock_guard lock(sourceLog().mutex);
    sourceLog().watched.clear();
    sourceLog().delay = {};
  }
  int waves() {
    std::lock_guard lock(sourceLog().mutex);
    return sourceLog().waves;
  }
};

}  // namespace

// Exact rescoring of approximate candidates over cached columns reads each
// stage's rows of every segment in one round: at most two dependent waves of
// column reads whatever the number of segments, one when the seed stage's
// advice covered the next stage. It reads only the chunks of the rows it
// scores and advises, and returns what the mapped files return.
TEST(KnnScanWindowTest, ivfRescoreReadsEverySegmentInSharedRounds) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  for (int segments : {1, 2, 10}) {
    SCOPED_TRACE(std::format("{} segments", segments));
    auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
    auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
    indexRescoreCorpus(rescoreConfig(path, false), segments);
    auto expected = directRescores(path);
    // Two stages, without the seed stage's advice beyond k rows, and one stage.
    for (auto [i, adviceRows] : std::vector<std::pair<size_t, int64_t>>{{0, 64}, {0, 0}, {1, 64}}) {
      SCOPED_TRACE(std::format("{} advice {}", kRescoreCases[i].knn, adviceRows));
      SearchOverridesGuard adviceGuard(KnnQuery::rescoreAdviceRows);
      KnnQuery::rescoreAdviceRows = adviceRows;
      LuxirNode node(rescoreConfig(path, true));  // nothing resident
      auto cols = columns(node, "iv_v");
      ASSERT_EQ((size_t)segments, cols.size());
      WatchedColumns watch(cols);
      KnnQuery::Stats stats;
      SearchOverridesGuard statsGuard(KnnQuery::statsForTests);
      KnnQuery::statsForTests = &stats;
      sourceLog().clear();
      int64_t rounds = KnnQuery::rescoreRoundsForTests.load();
      EXPECT_EQ(expected[i], rescoreKnn(node, kRescoreCases[i]));
      rounds = KnnQuery::rescoreRoundsForTests.load() - rounds;
      int64_t seedReads = stats.seedReads.load(), remainingReads = stats.remainingReads.load();
      EXPECT_EQ(remainingReads ? 2 : 1, rounds);  // one per stage, over every segment
      EXPECT_GE(watch.waves(), 1);
      EXPECT_LE(watch.waves(), rounds);
      // The advised rows cover a second stage of at most that many rows; the
      // k (5) rows advised without them do not cover a larger one.
      if (remainingReads <= adviceRows) { EXPECT_EQ(1, watch.waves()); }
      if (remainingReads > 5 && adviceRows == 0) { EXPECT_EQ(2, watch.waves()); }
      // Only the chunks of rows it scores (a 4 KiB row spans at most two) or advises.
      std::set<std::pair<std::string, uint64_t>> chunks;
      for (const auto& column : cols) {
        auto ops = sourceLog().within(column.name, 0, column.file->size());
        expectEachByteOnce(ops);
        EXPECT_LT(bytesOf(ops) * 2, column.length);
        for (const auto& op : ops) {
          EXPECT_EQ(0u, op.offset % kChunkBytes);
          for (uint64_t c = op.offset / kChunkBytes; c * kChunkBytes < op.offset + op.length; c++) chunks.emplace(column.name, c);
        }
      }
      EXPECT_LE((int64_t)chunks.size(), 2 * (seedReads + remainingReads + std::max<int64_t>(adviceRows, 5)));
      std::set<std::string> files;
      for (const auto& chunk : chunks) files.insert(chunk.first);
      EXPECT_EQ(std::min(segments, 2), std::min((int)files.size(), 2));  // the rows span the segments
      // Warm: the same rows, nothing read.
      sourceLog().clear();
      EXPECT_EQ(expected[i], rescoreKnn(node, kRescoreCases[i]));
      for (const auto& column : cols) EXPECT_TRUE(readsOf(column).empty());
    }
    LuxirNode node(rescoreConfig(path, true));
    for (size_t i = 0; i < kRescoreCases.size(); i++) {
      EXPECT_EQ(expected[i], rescoreKnn(node, kRescoreCases[i])) << kRescoreCases[i].knn << kRescoreCases[i].request;
    }
  }
}

// A tiny rescoreRoundBytes reads the rows in many bounded rounds and returns
// the same answers, and bounds what the rescore pins. A failed read of one
// segment's column fails the search, and the next search succeeds.
TEST(KnnScanWindowTest, ivfRescoreRoundsAreBoundedAndFailCleanly) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  auto saved = KnnQuery::tuning;
  auto restore = scope_guard([&] { KnnQuery::tuning = saved; });
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  indexRescoreCorpus(rescoreConfig(path, false), 10);
  auto expected = directRescores(path);
  {
    KnnQuery::tuning.rescoreRoundBytes = 1;  // a round per read
    LuxirNode node(rescoreConfig(path, true));
    int64_t rounds = KnnQuery::rescoreRoundsForTests.load();
    for (size_t i = 0; i < kRescoreCases.size(); i++) {
      EXPECT_EQ(expected[i], rescoreKnn(node, kRescoreCases[i])) << kRescoreCases[i].knn << kRescoreCases[i].request;
    }
    EXPECT_GT(KnnQuery::rescoreRoundsForTests.load() - rounds, 4 * (int64_t)kRescoreCases.size());
  }
  // A cache too small to pin the k=40 search's second stage at once
  // serves it in rounds of two chunks. Overlay lists are read in rounds of
  // two chunks too, so the rescore's rounds are what the cache bounds.
  const auto& wide = kRescoreCases.back();
  auto small = rescoreConfig(path, true);
  small.store.options["cache"]["bytes"] = "2MiB";
  small.store.options["cache"]["overflow-bytes"] = "1GiB";  // Also when the temporary directory is on tmpfs.
  KnnQuery::tuning.listRoundBytes = 2 * KnnQuery::LIST_ROUND_CHUNK;
  {
    KnnQuery::tuning.rescoreRoundBytes = 2 * kChunkBytes;
    LuxirNode node(small);
    EXPECT_EQ(expected.back(), rescoreKnn(node, wide));
  }
  KnnQuery::tuning.rescoreRoundBytes = saved.rescoreRoundBytes;
  {
    LuxirNode node(small);  // Pinned at once it does not fit: the rest is read past the cache.
    EXPECT_EQ(expected.back(), rescoreKnn(node, wide));
  }
  KnnQuery::tuning = saved;
  LuxirNode node(rescoreConfig(path, true));
  auto cols = columns(node, "iv_v");
  ASSERT_EQ(10u, cols.size());
  sourceLog().fail(cols[3].name, true);  // one segment's column
  EXPECT_FALSE(rescoreKnn(node, kRescoreCases[0]).ok);
  sourceLog().fail(cols[3].name, false);
  EXPECT_EQ(expected[0], rescoreKnn(node, kRescoreCases[0]));
}

namespace {

struct OverlayFile {
  std::string name;
  uint64_t size;
};

// The IVF overlay files of `field`, one per segment.
std::vector<OverlayFile> overlayFiles(LuxirNode& node, std::string_view field) {
  CollectionHelper h(node, "main");
  auto durable = readDurableIndexInfo(h.getIndexWriter()->dir);
  std::string name = "vec." + std::string(field);
  std::vector<OverlayFile> files;
  for (const auto& segment : durable->segments) {
    for (const auto& overlay : segment.overlays) {
      if (overlay.name == name) files.push_back({std::string(overlay.files[0].name), overlay.files[0].size});
    }
  }
  return files;
}

std::vector<std::string> namesOf(const std::vector<OverlayFile>& files) {
  std::vector<std::string> names;
  for (const auto& file : files) names.push_back(file.name);
  return names;
}

// The path of a file under `root`.
std::filesystem::path findFile(const std::filesystem::path& root, std::string_view name) {
  for (const auto& entry : std::filesystem::recursive_directory_iterator(root)) {
    if (entry.path().filename() == name) return entry.path();
  }
  throw std::runtime_error(std::format("no file {}", name));
}

std::string readFile(const std::filesystem::path& path) {
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

// A low-nprobe search: one breadth round over few lists.
const RescoreCase kNarrowCase{"iv_v", "", "", 5, R"({"nprobe":2})"};

// Loads every segment's iv_v overlay through the node's reader, as a search would.
void loadOverlays(LuxirNode& node) {
  CollectionHelper h(node, "main");
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  for (auto& segment : reader->segments()) {
    auto aux = segment.getAuxReader("vec.iv_v");
    ASSERT_NE(nullptr, dynamic_cast<VectorAuxReader*>(aux.get()));
    dynamic_cast<VectorAuxReader*>(aux.get())->getFaissIndex();
  }
}

}  // namespace

// An IVF search over cached overlays reads every overlay's FAISS header, list
// sizes and footer in one round, then the lists a breadth round scans, of
// every segment, in one round: without deletes, at most two waves of overlay reads
// whatever the number of segments, and at most four with the rescore's. It
// reads the probed lists rather than the files, nothing when warm, and
// returns what the mapped files return, deletes, filters, multi-valued fields
// and groups included.
TEST(KnnScanWindowTest, ivfOverlayReadsProbedListsInSharedRounds) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  std::vector<RescoreCase> cases = kRescoreCases;
  cases.push_back(kNarrowCase);
  struct Corpus {
    api::VectorAnnDef ann;
    int segments;
    bool deletes;  // on the corpus before it, which is otherwise the same
  };
  std::filesystem::path path;
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  for (const auto& corpus : std::vector<Corpus>{{rabitqAnn(16, 4), 1, false}, {rabitqAnn(16, 4), 2, false},
                                                {rabitqAnn(16, 4), 5, false}, {rabitqAnn(16, 4), 5, true},
                                                {pqAnn(16, 64, 4), 5, false}, {pqAnn(16, 64, 4), 5, true}}) {
    bool rabitq = corpus.ann.codec == api::VectorAnnDef::Codec::RABITQ;
    SCOPED_TRACE(std::format("{} {} segments deletes {}", rabitq ? "rabitq" : "pq", corpus.segments, corpus.deletes));
    if (corpus.deletes) {
      LuxirNode node(rescoreConfig(path, false));
      deleteNearQuery(node);
    } else {
      std::filesystem::remove_all(path);
      path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
      indexRescoreCorpus(rescoreConfig(path, false), corpus.segments, corpus.ann, false);
    }
    auto expected = directRescores(path, cases);
    std::vector<OverlayFile> files;
    std::vector<std::string> columnFiles;
    {
      LuxirNode node(rescoreConfig(path, false));
      files = overlayFiles(node, "iv_v");
      for (const auto& column : columns(node, "iv_v")) columnFiles.push_back(column.name);
    }
    ASSERT_EQ((size_t)corpus.segments, files.size());
    auto watchedFiles = namesOf(files);
    watchedFiles.insert(watchedFiles.end(), columnFiles.begin(), columnFiles.end());
    {
      // The whole request, overlays and columns: two waves of overlay reads
      // and at most two of the rescore's.
      LuxirNode cold(rescoreConfig(path, true));  // nothing resident
      WatchedColumns watch({}, watchedFiles);
      sourceLog().clear();
      EXPECT_EQ(expected.back(), rescoreKnn(cold, kNarrowCase));
      EXPECT_LE(watch.waves(), corpus.deletes ? 6 : 4);
    }
    {
      // The overlays alone: the open's round, then the breadth round's (under
      // deletes, its live-size passes too).
      LuxirNode cold(rescoreConfig(path, true));
      WatchedColumns watch({}, namesOf(files));
      KnnQuery::Stats stats;
      SearchOverridesGuard statsGuard(KnnQuery::statsForTests);
      KnnQuery::statsForTests = &stats;
      sourceLog().clear();
      EXPECT_EQ(expected.back(), rescoreKnn(cold, kNarrowCase));
      // A small file's lists can share the open's chunks: one wave.
      EXPECT_GE(watch.waves(), 1);
      EXPECT_LE(watch.waves(), corpus.deletes ? 4 : 2);
      // Each file's header, list sizes and footer chunks, plus the chunks of
      // the lists scanned; at low nprobe, under half of 4-bit RaBitQ files.
      uint64_t read = 0, size = 0, bound = 0, entryBytes = 0;
      for (const auto& file : files) {
        auto ops = sourceLog().within(file.name, 0, file.size);
        expectEachByteOnce(ops);
        read += bytesOf(ops);
        size += file.size;
        auto bytes = readFile(findFile(path, file.name));
        auto footer = VectorAuxListsFooter::fromFileTail(bytes.data(), bytes.size(), file.name);
        bound += (footer.listsOffset() / kChunkBytes + 2) * kChunkBytes;
        entryBytes = footer.listEnd(0, 1);
      }
      bound += (uint64_t)stats.codesVisited.load() * entryBytes + (uint64_t)stats.lists.load() * 2 * kChunkBytes;
      EXPECT_LE(read, bound);
      if (rabitq) { EXPECT_LT(read * 2, size); }
    }
    // Warm: nothing read.
    LuxirNode node(rescoreConfig(path, true));
    EXPECT_EQ(expected.back(), rescoreKnn(node, kNarrowCase));
    sourceLog().clear();
    EXPECT_EQ(expected.back(), rescoreKnn(node, kNarrowCase));
    for (const auto& file : files) EXPECT_TRUE(sourceLog().within(file.name, 0, file.size).empty());
    for (size_t i = 0; i < cases.size(); i++) {
      EXPECT_EQ(expected[i], rescoreKnn(node, cases[i])) << cases[i].knn << cases[i].request << cases[i].ivf;
    }
  }
}

// A tiny listRoundBytes reads the lists in many bounded rounds and returns the
// same answers. Overlays are never pinned past a round, so a cache smaller
// than all of them still serves searches. A failed overlay read, at load or of
// a list, fails the search, and the next search succeeds.
TEST(KnnScanWindowTest, ivfOverlayRoundsAreBoundedAndFailCleanly) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  auto saved = KnnQuery::tuning;
  auto restore = scope_guard([&] { KnnQuery::tuning = saved; });
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  indexRescoreCorpus(rescoreConfig(path, false), 10, rabitqAnn(16, 4));
  std::vector<RescoreCase> cases = kRescoreCases;
  cases.push_back(kNarrowCase);
  auto expected = directRescores(path, cases);
  uint64_t defaultPeak;
  {
    LuxirNode node(rescoreConfig(path, true));
    KnnQuery::listRoundPeakChunksForTests = 0;
    for (size_t i = 0; i < cases.size(); i++) EXPECT_EQ(expected[i], rescoreKnn(node, cases[i])) << i;
    defaultPeak = KnnQuery::listRoundPeakChunksForTests.load();
  }
  {
    // A round per list.
    KnnQuery::tuning.listRoundBytes = 1;
    SearchOverridesGuard grain(KnnQuery::scanTaskGrainVectors);
    KnnQuery::scanTaskGrainVectors = 1;
    LuxirNode node(rescoreConfig(path, true));
    KnnQuery::listRoundPeakChunksForTests = 0;
    int64_t rounds = KnnQuery::listRoundsForTests.load();
    for (size_t i = 0; i < cases.size(); i++) EXPECT_EQ(expected[i], rescoreKnn(node, cases[i])) << i;
    EXPECT_GT(KnnQuery::listRoundsForTests.load() - rounds, 4 * (int64_t)cases.size());
    EXPECT_LE(KnnQuery::listRoundPeakChunksForTests.load(), 4u);
    EXPECT_LT(KnnQuery::listRoundPeakChunksForTests.load(), defaultPeak);
  }
  KnnQuery::tuning = saved;
  auto small = rescoreConfig(path, true);
  small.store.options["cache"]["bytes"] = "4MiB";
  {
    LuxirNode node(small);
    uint64_t overlays = 0;
    for (const auto& file : overlayFiles(node, "iv_v")) overlays += file.size;
    EXPECT_GT(overlays, 4u << 20);
    EXPECT_EQ(expected.back(), rescoreKnn(node, kNarrowCase));
    KnnQuery::tuning.listRoundBytes = 1 << 20;
    KnnQuery::tuning.rescoreRoundBytes = 2 * kChunkBytes;
    EXPECT_EQ(expected[0], rescoreKnn(node, cases[0]));
    KnnQuery::tuning = saved;
  }
  std::vector<OverlayFile> files;
  auto failAll = [&](bool fail) { for (const auto& file : files) sourceLog().fail(file.name, fail); };
  {
    LuxirNode node(rescoreConfig(path, true));
    files = overlayFiles(node, "iv_v");
    failAll(true);
    EXPECT_FALSE(rescoreKnn(node, kNarrowCase).ok);  // the overlays' load
    failAll(false);
    EXPECT_EQ(expected.back(), rescoreKnn(node, kNarrowCase));
  }
  LuxirNode loaded(rescoreConfig(path, true));
  loadOverlays(loaded);
  failAll(true);
  EXPECT_FALSE(rescoreKnn(loaded, kNarrowCase).ok);  // the lists
  failAll(false);
  EXPECT_EQ(expected.back(), rescoreKnn(loaded, kNarrowCase));
}

// A list's RaBitQ amplitudes are validated on its first scan: a corrupt one
// fails every search that reaches its list, on mapped and cached files, and
// searches of other lists still succeed.
TEST(KnnScanWindowTest, corruptAmplitudeFailsOnlySearchesReachingItsList) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  indexRescoreCorpus(rescoreConfig(path, false), 1, rabitqAnn(16), /*deletes=*/false);
  std::filesystem::path file;
  {
    LuxirNode node(rescoreConfig(path, false));
    auto files = overlayFiles(node, "iv_v");
    ASSERT_EQ(1u, files.size());
    file = findFile(path, files[0].name);
  }
  // Doc 123 is rank 123. Corrupt the first amplitude of its list, and find a
  // doc in another list.
  auto bytes = readFile(file);
  auto footer = VectorAuxListsFooter::fromFileTail(bytes.data(), bytes.size(), "iv_v");
  const int64_t* sizes = (const int64_t*)(bytes.data() + footer.sizesOffset());
  uint64_t offset = footer.listsOffset(), corrupt = 0;
  int other = -1;
  for (int64_t list = 0; list < footer.nlist; list++) {
    auto n = (uint64_t)sizes[list];
    const uint32_t* ids = (const uint32_t*)(bytes.data() + offset);
    if (std::find(ids, ids + n, 123u) != ids + n) corrupt = offset + footer.amplitudesOffsetIn(n);
    else if (n > 0 && other < 0) other = (int)ids[0];
    offset = footer.listEnd(offset, n);
  }
  ASSERT_NE(0u, corrupt);
  ASSERT_GE(other, 0);
  float bad = -1;
  std::memcpy(bytes.data() + corrupt, &bad, sizeof(bad));
  {
    std::ofstream out(file, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), (std::streamsize)bytes.size());
  }
  const RescoreCase reaching{"iv_v", "", "", 5, R"({"nprobe":1})", 123};
  const RescoreCase elsewhere{"iv_v", "", "", 5, R"({"nprobe":1})", other};
  for (bool cached : {false, true}) {
    SCOPED_TRACE(cached ? "cached" : "mapped");
    LuxirNode node(rescoreConfig(path, cached));
    EXPECT_TRUE(rescoreKnn(node, elsewhere).ok);
    EXPECT_FALSE(rescoreKnn(node, reaching).ok);
    EXPECT_FALSE(rescoreKnn(node, reaching).ok);
    EXPECT_TRUE(rescoreKnn(node, elsewhere).ok);
  }
}

// The rescore's pins are the request's: they show in its peak and count against
// its pin limit, and a limit too small for a whole stage takes smaller rounds.
TEST(KnnScanWindowTest, ivfRescorePinsWithinTheRequestLimit) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  indexRescoreCorpus(rescoreConfig(path, false), 10);
  const auto& wide = kRescoreCases.back();
  auto expected = directRescores(path).back();
  LuxirNode node(rescoreConfig(path, true));
  auto whole = rescoreKnn(node, wide);
  EXPECT_EQ(expected, whole);
  EXPECT_GT(whole.pinnedPeak, 4 * kChunkBytes);
  uint64_t limit = 4 * kChunkBytes;
  int64_t rounds = KnnQuery::rescoreRoundsForTests.load();
  auto bounded = rescoreKnn(node, wide, limit);
  EXPECT_EQ(expected, bounded);
  EXPECT_LE(bounded.pinnedPeak, limit);
  EXPECT_GT(KnnQuery::rescoreRoundsForTests.load() - rounds, 2);
}

// Candidates that cover most of a column are read window by window, as a scan
// reads it: the source sees a few wide ops instead of one per candidate.
TEST(KnnScanWindowTest, ivfRescoreOfDenseCandidatesReadsWindows) {
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  indexRescoreCorpus(rescoreConfig(path, false), 1);
  RescoreCase dense{"iv_v", R"(,"refine_candidates":400)", ""};
  RescoreRun expected;
  {
    LuxirNode direct(rescoreConfig(path, false));
    expected = rescoreKnn(direct, dense);
    ASSERT_TRUE(expected.ok);
  }
  LuxirNode node(rescoreConfig(path, true));
  auto cols = columns(node, "iv_v");
  ASSERT_EQ(1u, cols.size());
  sourceLog().clear();
  EXPECT_EQ(expected, rescoreKnn(node, dense));
  auto ops = sourceLog().within(cols[0].name, cols[0].offset, cols[0].length);
  expectEachByteOnce(ops);
  EXPECT_GT(bytesOf(ops) * 2, cols[0].length);
  EXPECT_LE(ops.size(), cols[0].length / (256 << 10) + 2);  // the source takes 256 KiB at a time
}


// Returning a vector field from cached files reads only the returned docs'
// rows, single- and multi-valued, instead of filling the whole column.
TEST(KnnScanWindowTest, returnedVectorsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  for (std::string field : {"dense_v", "multi_vs"}) {
    SCOPED_TRACE(field);
    LuxirNode node(config);  // reopened: nothing is resident
    auto cols = columns(node, field);
    ASSERT_FALSE(cols.empty());
    sourceLog().clear();

    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(5).fields({"id", field});
    cur.rawQuery() = qb::match(cur.mr(), "c_s", "c3");
    req->execute(true);
    EXPECT_OK(req);
    const auto* list = req->docList("q");
    ASSERT_NE(nullptr, list);
    const auto& ids = std::get<api::ColStr>(list->columns.find("id")->kind).v;
    ASSERT_EQ(5u, ids.size());

    int64_t returned = 0;
    for (size_t i = 0; i < ids.size(); i++) {
      int n = std::stoi(std::string(ids[i].substr(1)));
      if (field == "dense_v") {
        const auto& vec = std::get<api::ColVector>(list->columns.find(field)->kind).v[i];
        ASSERT_TRUE(vec.f32);
        EXPECT_EQ(vectorOf(n), std::vector<float>(vec.f32->v.begin(), vec.f32->v.end())) << "doc " << n;
        returned++;
      } else {
        const auto& arr = std::get<api::MultiVector>(list->columns.find(field)->kind).v[i].v;
        std::vector<std::vector<float>> got, want;
        for (const auto& vec : arr) {
          ASSERT_TRUE(vec.f32);
          got.emplace_back(vec.f32->v.begin(), vec.f32->v.end());
        }
        if (n % 5 != 0) {
          for (int k = 0; k <= n % 3; k++) want.push_back(vectorOf(n * 3 + k));
        }
        EXPECT_EQ(want, got) << "doc " << n;
        returned += (int64_t)want.size();
      }
    }
    ASSERT_GT(returned, 0);

    uint64_t read = 0, columnBytes = 0;
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      read += bytesOf(ops);
      columnBytes += column.length;
    }
    EXPECT_GT(read, 0u);
    EXPECT_LT(read * 4, columnBytes);
  }
}

// Plain variable-size string columns, single- and multi-valued, return the
// same values from cached files as were written, and read only the returned
// docs' value bytes instead of the whole column.
TEST(KnnScanWindowTest, returnedStringsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  constexpr int kStrDocs = 20000;
  auto textOf = [](int n) { return std::string((size_t)(200 + n % 37), (char)('a' + n % 26)) + std::to_string(n); };
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    std::vector<Doc> docs;
    for (int i = 0; i < kStrDocs; i++) {
      Doc doc = flatdoc("id", "d" + std::to_string(i), "c_s", "c" + std::to_string(i % 7), "note_sc", textOf(i));
      if (i % 5 != 0) {
        std::vector<std::string> tags;
        for (int k = 0; k <= i % 3; k++) tags.push_back(textOf(i * 3 + k));
        doc.push_back({"tags_ssc", tags});
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  for (std::string field : {"note_sc", "tags_ssc"}) {
    SCOPED_TRACE(field);
    LuxirNode node(config);  // reopened: nothing is resident
    auto cols = columns(node, field);
    ASSERT_FALSE(cols.empty());
    sourceLog().clear();

    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.limit(5).fields({"id", field});
    cur.rawQuery() = qb::match(cur.mr(), "c_s", "c3");
    req->execute(true);
    EXPECT_OK(req);
    const auto* list = req->docList("q");
    ASSERT_NE(nullptr, list);
    const auto& ids = std::get<api::ColStr>(list->columns.find("id")->kind).v;
    ASSERT_EQ(5u, ids.size());

    for (size_t i = 0; i < ids.size(); i++) {
      int n = std::stoi(std::string(ids[i].substr(1)));
      std::vector<std::string> got, want;
      if (field == "note_sc") {
        got.emplace_back(std::get<api::ColStr>(list->columns.find(field)->kind).v[i]);
        want.push_back(textOf(n));
      } else {
        for (auto tag : std::get<api::ArrArrStr>(list->columns.find(field)->kind).v[i].v) got.emplace_back(tag);
        if (n % 5 != 0) {
          for (int k = 0; k <= n % 3; k++) want.push_back(textOf(n * 3 + k));
        }
      }
      std::ranges::sort(got);
      std::ranges::sort(want);
      EXPECT_EQ(want, got) << "doc " << n;
    }

    uint64_t read = 0, columnBytes = 0;
    for (const auto& column : cols) {
      ASSERT_FALSE(column.offsetsName.empty());
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      read += bytesOf(ops);
      columnBytes += column.length;
    }
    EXPECT_GT(read, 0u);
    EXPECT_LT(read * 4, columnBytes);
  }
}

// The deferred reads return what the resident reads return for docs whose
// value ranks cross an end-offset block, for empty values and for a repeated
// docid, single- and multi-valued, in order.
TEST(KnnScanWindowTest, deferredStringReadsMatchResident) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig resident;
  resident.store.backend = "fs";
  resident.store.data_dir = path.string();
  LuxirConfig lazy = resident;
  lazy.store = cachedConfig(path).store;

  // Three multi values per doc, so doc 1365 holds value ranks 4095..4097.
  constexpr int64_t kBlock = MonoReader::BLOCK_SIZE;
  constexpr int kMultiDocs = 5000;
  static_assert(3 * 1365 == kBlock - 1);
  {
    LuxirNode node(resident);
    CollectionHelper h(node, "main");
    std::vector<Doc> docs;
    for (int i = 0; i < kMultiDocs; i++) {
      bool empty = i % 4 == 0;
      Doc doc = flatdoc("id", "d" + std::to_string(i), "e_sc", empty ? std::string() : "v" + std::to_string(i));
      std::vector<std::string> multi;
      for (int k = 0; k < 3; k++) multi.push_back(empty && k == 1 ? std::string() : std::string((size_t)(i + k) % 9, 'x') + std::to_string(i * 3 + k));
      doc.push_back({"m_ssc", multi});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(h.submit(merge).success);
  }

  // Doc 0 and 4096 have an empty single value and an empty multi value; 1365
  // crosses the multi block and repeats; 4096 crosses the single block.
  std::vector<int32_t> docids = {0, 3, 1365, 1365, 4095, 4096, 4097, kMultiDocs - 1};
  auto read = [&](const LuxirConfig& config, bool deferred) {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(1u, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    auto poolGuard = MemPool::threadLocalPoolGuard();
    std::vector<std::string> out;
    for (const char* field : {"e_sc", "m_ssc"}) {
      const auto* info = postings.fieldInfo(field);
      EXPECT_TRUE(info && info->bytesColumn() && info->bytesColumn()->endOffsets) << field;
      if (!info) continue;
      StrColReader probe(postings, *info, nullptr, true, true);
      EXPECT_EQ(deferred, probe.deferredValues()) << field;
      if (std::string_view(field) == "e_sc") {
        StrColReader::getValues(poolGuard.pool(), postings, *info, docids, [&](size_t idx, int32_t doc, std::string_view value) {
          out.push_back(std::format("{} {} {} [{}]", field, idx, doc, value));
        });
      } else {
        StrColReader::getMultiValues(poolGuard.pool(), postings, *info, docids,
                                     [&](size_t idx, int32_t doc, std::string_view value, int64_t v, int64_t n) {
          out.push_back(std::format("{} {} {} {}/{} [{}]", field, idx, doc, v, n, value));
        });
      }
    }
    return out;
  };
  auto want = read(resident, false);
  auto got = read(lazy, true);
  EXPECT_EQ(4u * docids.size(), want.size());
  EXPECT_NE(want.end(), std::ranges::find(want, std::string("e_sc 5 4096 []")));
  EXPECT_NE(want.end(), std::ranges::find(want, std::string("m_ssc 5 4096 0/3 []")));
  EXPECT_EQ(want, got);
}

// A numeric sort and numeric facets over cold segments read every segment's
// column in one round, not segment by segment, and answer as resident files do.
TEST(KnnScanWindowTest, sortAndFacetColumnsShareOneRound) {
  constexpr int kSegments = 10, kPerSegment = 9000;
  auto run = [&](const std::vector<std::string>& layers, std::string_view shape, int* rounds) {
    LuxirConfig config;
    config.store.backend = "ram";
    config.store.layers = layers;
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    h.getIndexWriter()->setMergeFactor(1000);
    SplitMix64 random(7);
    for (int segment = 0; segment < kSegments; segment++) {
      std::vector<Doc> docs;
      for (int i = 0; i < kPerSegment; i++) {
        // z_i keeps the other columns out of the chunk opening the segment reads.
        docs.push_back(flatdoc("id", std::format("d{}_{}", segment, i), "n_i", (int64_t)random(),
                               "g_i", (int64_t)(random() % 5), "z_i", (int64_t)random()));
      }
      EXPECT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    EXPECT_EQ((size_t)kSegments, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());

    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    bool sorted = shape == "sort" || shape == "sortedFacet";
    cur.allQuery().limit(sorted ? 10 : 0).fields({"id"});
    if (sorted) {
      auto& top = std::get<api::TopDocs>(cur.rawOp().kind);
      auto& spec = api::build::allocArray(top.sort, 1, cur.mr())[0];
      spec.expr = "n_i";
      spec.dir = api::SortSpec::SortDir::DESC;
    }
    if (shape == "facet" || shape == "sortedFacet") req->collection("main").facet("f", "g_i");
    if (shape == "range") req->collection("main").rangeFacet("f", "g_i").range(0, 5, 1);

    std::atomic<int> columnRounds = 0;
    std::shared_ptr<StrictStorageCounters> counts;
    if (!layers.empty()) {
      counts = node.collections().storage().find<StrictLayer>()->counters;
      counts->discardUnpinned();
      counts->observeRounds([&](auto asks) {
        if (std::ranges::any_of(asks, [](const auto& ask) { return ask.kind == PartKind::COLUMN; })) columnRounds++;
      });
    }
    req->execute(true);
    if (counts) counts->observeRounds({});
    EXPECT_OK(req);
    if (rounds) *rounds = columnRounds;
    std::map<std::string, std::string> result;
    for (const auto* response : req->responses) {
      for (const auto& [name, value] : response->proto.ops) {
        std::string json;
        EXPECT_TRUE(api::write_json(*value, json));
        result[std::string(name)] += json;
      }
    }
    return result;
  };

  for (std::string_view shape : {"sort", "facet", "range", "sortedFacet"}) {
    SCOPED_TRACE(shape);
    auto want = run({}, shape, nullptr);
    int rounds = 0;
    EXPECT_EQ(want, run({"strict"}, shape, &rounds));
    // One for the sort's column, one for the facet's.
    EXPECT_EQ(shape == "sortedFacet" ? 2 : 1, rounds);
  }
}

// Sparse presence bitmaps of cold segments are read in one shared round, or
// with a term's reads when the query has one, and answer as resident files do.
TEST(KnnScanWindowTest, existsBitmapsShareOneRound) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  // Page-size chunks: with 4 KiB pages the bitmaps do not arrive with what opening reads.
  config.store.options["cache"]["chunk-bytes"] = std::to_string(minCacheChunk() >> 10) + "KiB";
  constexpr int kSegments = 4, kPerSegment = 40000;
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    h.getIndexWriter()->setMergeFactor(1000);
    for (int segment = 0; segment < kSegments; segment++) {
      std::vector<Doc> docs;
      for (int i = 0; i < kPerSegment; i++) {
        Doc doc = flatdoc("id", std::format("d{}_{}", segment, i), "c_s", "c" + std::to_string(i % 7));
        if (i % 3 == 0) doc.push_back({"note_sc", std::string("n")});
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  for (bool withTerm : {false, true}) {
    SCOPED_TRACE(withTerm);
    LuxirNode node(config);  // reopened: nothing is resident
    SkipStatsScope stats;
    auto req = localReq(node.getSearchEngine());
    auto& cur = req->collection("main").topDocs("q");
    cur.countLimit().limit(10).fields({"id"});
    if (withTerm) cur.matchQuery("c_s", "c3").filter(qb::exists(cur.mr(), "note_sc"));
    else cur.existsQuery("note_sc");
    req->execute(true);
    EXPECT_OK(req);
    if (fourKiBCacheChunks()) { EXPECT_EQ(withTerm ? 0 : 1, SkipStats::existsPartRounds); }
    int64_t want = 0;
    for (int i = 0; i < kPerSegment; i++) want += i % 3 == 0 && (!withTerm || i % 7 == 3);
    EXPECT_EQ(kSegments * want, req->getMatchCount("q"));
    ASSERT_NE(nullptr, req->docList("q"));
    for (auto id : std::get<api::ColStr>(req->docList("q")->columns.find("id")->kind).v) {
      int doc = std::stoi(std::string(id.substr(id.find('_') + 1)));
      EXPECT_EQ(0, doc % 3) << id;
      EXPECT_TRUE(!withTerm || doc % 7 == 3) << id;
    }
  }
}
