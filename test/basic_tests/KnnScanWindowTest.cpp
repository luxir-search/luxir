// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <filesystem>
#include <format>
#include <map>
#include <set>
#include <atomic>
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
#include "luxir/util/Uuid.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/KnnTestUtils.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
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

  void clear() {
    std::lock_guard lock(mutex);
    ops.clear();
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
  Shape shape() const override { return inner->shape(); }
  void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
    bool failing;
    std::vector<ReadOp> copy(ops.begin(), ops.end());
    {
      auto& log = sourceLog();
      std::lock_guard lock(log.mutex);
      for (const auto& op : ops) log.ops[name].push_back({op.offset, op.length});
      failing = log.failing.contains(name);
    }
    std::lock_guard lock(mutex);
    workers.emplace_back([this, copy = std::move(copy), done = std::move(done), failing]() {
      if (!failing) {
        inner->read(copy, done);
        return;
      }
      for (size_t i = 0; i < copy.size(); i++) {
        done(i, std::make_exception_ptr(FileIOException("injected read failure")));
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
LuxirConfig cachedConfig(const std::filesystem::path& path) {
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  config.store.layers = {"knn_logged_source", "cache"};
  config.store.options = {{"cache", {{"bytes", "256MiB"}, {"headroom", "false"}}}};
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
              std::string_view filterValue = {}, bool ok = true, uint64_t* pinnedPeak = nullptr) {
  auto req = localReq(node.getSearchEngine());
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

// No structure of another field shares the file of a large vector column.
void expectVectorColumnsApart(LuxirNode& node) {
  std::map<std::string, std::vector<uint32_t>> files;
  for (const char* field : {"dense_v", "sparse_v", "multi_vs"}) {
    for (const auto& column : columns(node, field)) {
      ASSERT_GE(column.length, (uint64_t)PostingsWriter::RAM_SPILL_BYTES);
      // The file holds the column and its header, nothing else.
      EXPECT_LE(column.file->size() - column.length, 64u) << field;
      files[field].push_back(column.filenum);
    }
  }
  EXPECT_NE(files["dense_v"], files["sparse_v"]);
  EXPECT_NE(files["dense_v"], files["multi_vs"]);
}

}  // namespace

// A large vector column has its segment file to itself, flushed and merged.
TEST(KnnScanWindowTest, largeVectorColumnsKeepTheirFiles) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  LuxirNode node(config);
  indexCorpus(node);
  expectVectorColumnsApart(node);
  indexCorpus(node, false);
  CollectionHelper h(node, "main");
  CollectionHelper::UpdateBuilder merge;
  merge.commit(true, 1);
  ASSERT_TRUE(h.submit(merge).success);
  ASSERT_EQ(1u, h.getIndexWriter()->snapshots.readers.getReader()->segments().size());
  expectVectorColumnsApart(node);
}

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

// Exact rescoring of approximate candidates pins them in one round per bucket,
// never the column into the request.
TEST(KnnScanWindowTest, ivfRescorePinsCandidatesInRounds) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  ForceIvfGuard forceIvf;
  IvfTestGuard ivf(/*minTraining=*/16);
  // 512-byte vectors: 6000 of them span 47 cache chunks, more than 40 candidates touch.
  constexpr int kIvfDims = 128, kIvfDocs = 6000;
  auto ivfVector = [](int i) {
    std::vector<float> v(kIvfDims, 0.0f);
    v[0] = (float)(i % 40);
    v[1] = (float)(i / 40);
    for (int d = 2; d < kIvfDims; d++) v[(size_t)d] = (float)((i * 7 + d) % 13) / 13.0f;
    return v;
  };
  {
    LuxirNode node(config);
    CollectionHelper h(node, "main");
    SchemaBuilder schema;
    auto& f = schema.templ("_v");
    f.type = api::FieldDef::FieldClass::VECTOR;
    f.column = true;
    f.dims = kIvfDims;
    f.metric = api::VectorMetric::L2;
    f.ann = pqAnn(4, 2, 2);
    schema.set(h.collection());
    std::vector<Doc> docs;
    for (int i = 0; i < kIvfDocs; i++) docs.push_back(flatdoc("id", "d" + std::to_string(i), "iv_v", ivfVector(i)));
    ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
    h.commit({"vec.iv_v"});
  }
  LuxirNode node(config);
  auto cols = columns(node, "iv_v");
  ASSERT_FALSE(cols.empty());
  uint64_t columnBytes = 0;
  for (const auto& column : cols) columnBytes = std::max(columnBytes, column.length);
  sourceLog().clear();
  auto req = localReq(node.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  cur.getScores().countLimit().fields({"id"});
  cur.rawQuery() = qb::knn(cur.mr(), "iv_v", ivfVector(123), 5, 0, false, 40, 1.0f);
  req->execute(true);
  EXPECT_OK(req);
  EXPECT_LT(req->readPinnedPeak(), columnBytes);
  for (const auto& column : cols) {
    auto ops = readsOf(column);
    ASSERT_FALSE(ops.empty());
    expectEachByteOnce(ops);
    EXPECT_LT(bytesOf(ops), column.length);  // the candidates' chunks, not the column
  }
}

// Returning a vector field from a cached file pins only the returned docs'
// vectors, single- and multi-valued, in one round per segment: the source
// fills their chunks, not the column.
TEST(KnnScanWindowTest, returnedVectorsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  {
    LuxirNode node(config);
    indexCorpus(node);
  }
  LuxirNode node(config);  // reopened: nothing is resident

  for (std::string field : {"dense_v", "multi_vs"}) {
    SCOPED_TRACE(field);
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
        EXPECT_EQ(vectorOf(n), std::vector<float>(vec.f32->v.begin(), vec.f32->v.end()));
        returned++;
      } else {
        const auto& arr = std::get<api::MultiVector>(list->columns.find(field)->kind).v[i].v;
        std::vector<std::vector<float>> got, want;
        for (const auto& vec : arr) got.emplace_back(vec.f32->v.begin(), vec.f32->v.end());
        if (n % 5 != 0) {
          for (int k = 0; k <= n % 3; k++) want.push_back(vectorOf(n * 3 + k));
        }
        EXPECT_EQ(want, got) << "doc " << n;
        returned += (int64_t)want.size();
      }
    }
    ASSERT_GT(returned, 0);

    uint64_t columnBytes = 0, readBytes = 0;
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      readBytes += bytesOf(ops);
      columnBytes = std::max(columnBytes, column.length);
    }
    EXPECT_LT(req->readPinnedPeak(), columnBytes);
    // At most the two chunks each returned vector can straddle.
    EXPECT_LE(readBytes, (uint64_t)returned * 2 * kChunkBytes);
    EXPECT_LT(readBytes * 4, columnBytes);
  }
}

// Returning a column-only string field from a cached file pins only the
// returned docs' value bytes and the end-offset blocks that delimit them,
// single- and multi-valued: the request never holds the column.
TEST(KnnScanWindowTest, returnedStringsReadOnlyTheirRows) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto config = cachedConfig(path);
  constexpr int kStrDocs = 30000;
  auto textOf = [](int n) { return std::string((size_t)(n % 37 + 1), (char)('a' + n % 26)) + std::to_string(n); };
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
    for (const auto& column : cols) ASSERT_FALSE(column.offsetsName.empty());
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

    uint64_t returned = 0;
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
      for (const auto& value : want) returned += value.size();
    }
    ASSERT_GT(returned, 0u);

    uint64_t valueBytes = 0, columnBytes = 0;
    for (const auto& column : cols) {
      auto ops = readsOf(column);
      expectEachByteOnce(ops);
      valueBytes += bytesOf(ops);
      columnBytes = std::max(columnBytes, column.length);
    }
    // Neither the values nor their end offsets went into the request whole.
    EXPECT_LT(req->readPinnedPeak(), columnBytes);
    // The chunks of the returned values (each within at most two), not the column.
    EXPECT_GE(valueBytes, returned);
    EXPECT_LE(valueBytes, (uint64_t)ids.size() * 2 * kChunkBytes);
    EXPECT_LT(valueBytes * 2, columnBytes);
  }
}

// The deferred reads return what the direct reads return for docs whose
// value ranks cross an end-offset block, for empty values and for a repeated
// docid, single- and multi-valued, in order.
TEST(KnnScanWindowTest, deferredStringReadsMatchResident) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-knnwin-" + newUuid());
  std::filesystem::remove_all(path);
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig resident;
  resident.store.backend = "fs";
  resident.store.data_dir = path.string();
  LuxirConfig cached = cachedConfig(path);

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
      StrColReader probe(postings, *info, nullptr, true);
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
  auto got = read(cached, true);
  EXPECT_EQ(4u * docids.size(), want.size());
  EXPECT_NE(want.end(), std::ranges::find(want, std::string("e_sc 5 4096 []")));
  EXPECT_NE(want.end(), std::ranges::find(want, std::string("m_ssc 5 4096 0/3 []")));
  EXPECT_EQ(want, got);
}
