// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Index sort: merges write their documents in the schema's index_sort order.
// One collection with the setting and one without index the same randomized
// documents, updates and deletes; every query, sort, facet, collapse, kNN and
// retrieval must answer the same by id, and a merged segment must be in key
// order.

#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <future>
#include <latch>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

#include "luxir/api/luxir_index.hpp"
#include "luxir/index/IndexSortKeys.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/MergeCostModel.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/index/SortedKeyRuns.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/search/IndexReader.h"
#include "luxir/server/Collection.h"
#include "luxir/server/HttpServer.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"
#include "luxir/source/SourceMap.h"
#include "luxir/store/SourceFiles.h"
#include "luxir/util/luxir_util.h"
#include "test/CollectionHelper.h"
#include "test/HttpReq.h"
#include "test/SignalGate.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/NestedTestData.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Json = glz::generic_i64;

constexpr const char* FIELDS = R"j("fields":{"r_i":{"type":"int","index":"range"},)j"
    R"j("kw_nc":{"type":"string","column":false},)j"
    R"j("tags_sa":{"type":"string","multi":"array"},"vec_v":{"type":"vector","dims":4,"metric":"l2"},)j"
    R"j("vecs_vs":{"type":"vector","dims":2,"metric":"l2","multi":true}})j";

// A collection with a durable home and a fresh node on each open.
class RestartCollection {
  std::filesystem::path path = std::filesystem::temp_directory_path() / ("luxir-sort-" + newUuid());
  LuxirConfig config;
  std::unique_ptr<LuxirNode> node;
public:
  std::unique_ptr<CollectionHelper> helper;
  RestartCollection() {
    config.store.backend = "fs";
    config.store.data_dir = path.string();
    config.index.merge_factor = 1000;
    reopen();
  }
  void reopen() {
    helper.reset();
    node.reset();
    node = std::make_unique<LuxirNode>(config);
    helper = std::make_unique<CollectionHelper>(*node);
  }
  ~RestartCollection() {
    helper.reset();
    node.reset();
    std::filesystem::remove_all(path);
  }
};

// Drops timings and the commit token.
void canonicalize(Json& node) {
  if (auto* object = node.get_if<Json::object_t>()) {
    for (auto it = object->begin(); it != object->end();) {
      if (it->first.starts_with("took") || it->first == "commit") {
        it = object->erase(it);
        continue;
      }
      canonicalize(it->second);
      ++it;
    }
  } else if (auto* array = node.get_if<Json::array_t>()) {
    for (auto& element : *array) canonicalize(element);
  }
}

class IndexSortTest : public LuxirTest {
protected:
  std::unique_ptr<HttpServer> server;
  int reorders = 0;
  int concatenations = 0;

  int64_t savedSortPassIdleMs = 0;

  void SetUp() override {
    // Merges happen only when a test forces them.
    savedSortPassIdleMs = IndexWriter::sortPassIdleMs.exchange(-1);
    server = std::make_unique<HttpServer>(*LuxirTest::luxirNode, 1, 0);
    server->start();
    Signal::listen("mergeReorder", [this](void* reordered, void*, void*) -> void* {
      (*(bool*)reordered ? reorders : concatenations)++;
      return nullptr;
    });
  }
  void TearDown() override {
    IndexWriter::sortPassIdleMs = savedSortPassIdleMs;
    Signal::unlisten("mergeReorder");
    server->shutdown();
  }

  static void setSchema(CollectionHelper& helper, const std::string& json) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error;
    helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }

  // A fresh collection that merges only when forced.
  static std::unique_ptr<CollectionHelper> collection(const std::string& name, const std::string& indexSort,
                                                      const std::string& extra = "") {
    auto helper = std::make_unique<CollectionHelper>(name);
    helper->clear();
    helper->getIndexWriter()->setMergeFactor(1000);
    setSchema(*helper, "{" + std::string(FIELDS) + (indexSort.empty() ? "" : "," + indexSort) + extra + "}");
    return helper;
  }

  static void forceMerge(CollectionHelper& helper) {
    CollectionHelper::UpdateBuilder request;
    request.commit(true, 1);
    ASSERT_TRUE(helper.submit(request).success);
    ASSERT_EQ(1u, helper.durableSegmentCount());
  }

  // A response's NDJSON lines (a limit of -1 streams its docs in batches).
  std::vector<Json> lines(const std::string& name, const std::string& body) {
    auto res = httpRequest(server->getPort(), http::verb::post, "/collections/" + name + "/_search", body);
    EXPECT_EQ(200, (int)res.result_int()) << body << "\n" << res.body().substr(0, 500);
    std::vector<Json> out;
    std::string_view rest = res.body();
    while (!rest.empty()) {
      size_t end = std::min(rest.find('\n'), rest.size());
      if (end > 0) {
        Json& line = out.emplace_back();
        EXPECT_FALSE(glz::read_json(line, rest.substr(0, end))) << rest.substr(0, end);
      }
      rest.remove_prefix(std::min(end + 1, rest.size()));
    }
    return out;
  }

  // The canonical response; unordered pools and sorts the docs of every line.
  std::string search(const std::string& name, const std::string& body, bool unordered) {
    std::string out;
    Json::array_t docs;
    for (Json& line : lines(name, body)) {
      canonicalize(line);
      if (unordered && line.contains("docs")) {
        for (auto& doc : line["docs"].get<Json::array_t>()) docs.push_back(std::move(doc));
        line.get<Json::object_t>().erase("docs");
      }
      out += glz::write_json(line).value_or("") + "\n";
    }
    std::vector<std::string> sorted;
    for (const auto& doc : docs) sorted.push_back(glz::write_json(doc).value_or(""));
    std::sort(sorted.begin(), sorted.end());
    for (const auto& doc : sorted) out += doc + "\n";
    return out;
  }

  // Each request answers the same on both collections.
  void expectSame(const std::string& expected, const std::string& actual,
                  const std::vector<std::pair<std::string, bool>>& requests) {
    for (const auto& [body, unordered] : requests) {
      EXPECT_EQ(search(expected, body, unordered), search(actual, body, unordered)) << body;
    }
  }

  // describe() of the order each segment's docs are recorded in, by segment id.
  static std::vector<std::string> recordedSorts(CollectionHelper& helper) {
    auto segments = helper.getIndexWriter()->stats(true, false).segmentStats;
    std::ranges::sort(segments, {}, [](const auto& seg) { return seg.segId; });
    std::vector<std::string> out;
    for (const auto& seg : segments) out.push_back(seg.indexSort);
    return out;
  }

  // Compare the recorded reader metadata. Physical rows are checked by ID.
  static void expectSortedSegments(CollectionHelper& helper, const std::string& spec) {
    TestReadScope scope;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    for (auto& segment : reader->segments()) {
      ASSERT_NE(nullptr, segment.segInfo.sort);
      EXPECT_EQ(spec, describe(segment.segInfo.sort));
    }
  }

  // The documents of `name` in index order.
  std::vector<Json> indexOrder(const std::string& name, const std::string& fields = R"j(["id","ts_i","ns_is"])j") {
    std::vector<Json> docs;
    for (Json& line : lines(name, R"j({"query":{"all":true},"sort":"_docid_","limit":-1,"fields":)j" + fields + "}")) {
      if (!line.contains("docs")) continue;
      for (auto& doc : line["docs"].get<Json::array_t>()) docs.push_back(std::move(doc));
    }
    return docs;
  }
  using IdValues = std::vector<std::pair<std::string, int64_t>>;
  IdValues idValues(const std::string& name, const std::string& field) {
    IdValues values;
    for (const auto& doc : indexOrder(name, std::format(R"(["id","{}"])", field))) {
      values.emplace_back(doc["id"].get<std::string>(), doc[field].get<int64_t>());
    }
    return values;
  }

};

std::string word(Rng& rng, int vocabulary) { return "w" + std::to_string(rng.rint(vocabulary)); }

std::string words(Rng& rng, int min, int max, int vocabulary) {
  std::string out;
  for (int n = min + (int)rng.rint(max - min + 1); n > 0; n--) {
    if (!out.empty()) out += ' ';
    out += word(rng, vocabulary);
  }
  return out;
}

std::vector<std::string> some(Rng& rng, const char* prefix, int distinct, int max) {
  std::vector<std::string> out;
  for (int n = (int)rng.rint(max + 1); n > 0; n--) out.push_back(prefix + std::to_string(rng.rint(distinct)));
  return out;
}

// Document i, version v: every field type the merger writes, each sometimes
// missing. ts_i takes few distinct values, so the sort has many ties.
Doc randomDoc(Rng& rng, int i) {
  auto maybe = [&]() { return rng.rint(100) < 85; };
  Doc doc = flatdoc("id", "d" + std::to_string(i), "seq_i", (int64_t)i);
  if (maybe()) doc.push_back({"ts_i", (int64_t)rng.rint(40) - 10});
  if (maybe()) {
    std::vector<int64_t> values;
    for (int n = 1 + (int)rng.rint(3); n > 0; n--) values.push_back((int64_t)rng.rint(1000) - 500);
    doc.push_back({"ns_is", values});
  }
  if (maybe()) doc.push_back({"r_i", (int64_t)rng.rint(10000)});
  if (maybe()) doc.push_back({"kw_nc", "k" + std::to_string(rng.rint(15))});
  if (maybe()) doc.push_back({"price_f", (float)rng.rint(1000) / 10.0f});
  if (maybe()) doc.push_back({"when_dt", (int64_t)1700000000000LL + (int64_t)rng.rint(1000000000)});
  if (maybe()) doc.push_back({"cat_s", "c" + std::to_string(rng.rint(12))});
  if (maybe()) doc.push_back({"tags_ss", some(rng, "t", 20, 3)});
  if (maybe()) doc.push_back({"tags_sa", some(rng, "a", 6, 4)});
  if (maybe()) doc.push_back({"note_sc", "n" + std::to_string(rng.rint(50))});
  if (maybe()) doc.push_back({"notes_ssc", some(rng, "m", 30, 3)});
  if (maybe()) doc.push_back({"body_t", words(rng, 2, 14, 30)});
  if (maybe()) doc.push_back({"title_w", words(rng, 1, 4, 12)});
  if (maybe()) doc.push_back({"loc_p", std::vector<double>{(double)rng.rint(8000) / 100.0 - 40,
                                                           (double)rng.rint(8000) / 100.0 - 40}});
  if (maybe()) {
    doc.push_back({"vec_v", std::vector<float>{(float)rng.rint(100) / 10, (float)rng.rint(100) / 10,
                                               (float)rng.rint(100) / 10, (float)rng.rint(100) / 10}});
  }
  if (maybe()) {
    std::vector<std::vector<float>> vectors;
    for (int n = (int)rng.rint(3); n > 0; n--) vectors.push_back({(float)rng.rint(50), (float)rng.rint(50)});
    doc.push_back({"vecs_vs", vectors});
  }
  return doc;
}

struct Request {
  std::string body;
  bool unordered;  // the full match set, in no defined order
};

// Every query type over every field kind. Relevance lists return every match
// (ties may order differently); sorted lists end in the unique seq_i, so they
// have one right order and are compared as pages.
std::vector<Request> battery() {
  std::vector<Request> out;
  auto all = [&](const std::string& query) {
    out.push_back({R"j({"query":)j" + query + R"j(,"limit":-1,"count_limit":-1,"get_scores":true,"fields":["id"]})j", true});
  };
  for (const char* q : {"body_t:w3", "body_t:(w1 OR w2) AND NOT body_t:w5", "body_t:\"w1 w2\"",
                        "body_t:\"w3 w4\"~3", "title_w:w7", "body_t:w1~1", "cat_s:c1*",
                        "wildcard(c?, field=cat_s)", "regex(t1[0-9], field=tags_ss)", "tags_sa:=(a1, a3)",
                        "tags_ss:t4 OR tags_sa:a2", "r_i:[1000 TO 4000]", "ts_i:[0 TO 9]", "price_f:>=50",
                        "ns_is:[-100 TO 100]", "ts_i:*", "*:* AND NOT ts_i:*", "note_sc:* AND NOT notes_ssc:*",
                        "when_dt:[1700100000000 TO 1700500000000]", "kw_nc:k3 OR kw_nc:k7", "kw_nc:* AND NOT ts_i:*", "id:[d1 TO d3]", "body_t:w2 AND r_i:<5000"}) {
    std::string quoted;
    (void)glz::write_json(std::string(q), quoted);
    all(quoted);
  }
  all(R"j({"geo_box":{"field":"loc_p","min_lat":-10,"max_lat":15,"min_lon":-20,"max_lon":5}})j");
  all(R"j({"geo_distance":{"field":"loc_p","lat":5,"lon":-3,"radius_meters":2000000}})j");
  all(R"j({"knn":{"field":"vec_v","query":[1,2,3,4],"k":100000,"exact":true}})j");
  all(R"j({"knn":{"field":"vecs_vs","query":[10,20],"k":100000,"exact":true}})j");
  all(R"j({"boolean":{"required":[{"match":{"body_t":"w4"}}],"optional":[{"match":{"title_w":"w2"}}],)j"
      R"j("filter":["ts_i:<15"],"prohibited":[{"exists":{"field":"note_sc"}}]}})j");

  for (const char* sort : {R"j(["ts_i desc","seq_i"])j", R"j(["ns_is","seq_i"])j", R"j(["ns_is desc","seq_i"])j",
                           R"j(["price_f desc","seq_i"])j", R"j(["cat_s","r_i desc","seq_i"])j",
                           R"j(["note_sc","seq_i"])j", R"j(["when_dt","seq_i"])j", R"j(["id"])j"}) {
    out.push_back({R"j({"query":{"all":true},"sort":)j" + std::string(sort)
                   + R"j(,"limit":40,"offset":7,"count_limit":-1})j", false});
  }
  // Every retrievable field of every document.
  out.push_back({R"j({"query":{"all":true},"sort":"seq_i","limit":-1})j", false});
  // Request-version runs follow the new doc order.
  out.push_back({R"j({"query":{"all":true},"sort":"seq_i","limit":-1,"fields":["id","_version_"]})j", false});
  out.push_back({R"j({"query":"body_t:w2","sort":["score desc","seq_i"],"limit":30,"get_scores":true,"fields":["id"]})j", false});
  out.push_back({R"j({"query":"body_t:w1 OR body_t:w6","collapse":"cat_s","sort":["r_i desc","seq_i"],)j"
                 R"j("limit":-1,"count_limit":-1,"fields":["id","r_i"]})j", false});

  for (const char* query : {R"j({"all":true})j", R"j("body_t:w3 OR ts_i:<5")j"}) {
    out.push_back({R"j({"query":)j" + std::string(query) + R"j(,"limit":0,"count_limit":-1,"ops":{)j"
                   R"j("cat":{"field_facet":{"field":"cat_s","limit":-1,"missing":true}},)j"
                   R"j("tags":{"field_facet":{"field":"tags_ss","limit":-1}},)j"
                   R"j("arr":{"field_facet":{"field":"tags_sa","limit":-1}},)j"
                   R"j("ts":{"field_facet":{"field":"ts_i","limit":-1,"missing":true}},)j"
                   R"j("r":{"range_facet":{"field":"r_i","start":0,"end":10000,"gap":1000,"missing":true}},)j"
                   R"j("sum_r":"sum(r_i)","min_p":"min(price_f)","max_ts":"max(ts_i)","min_n":"min(min(ns_is))","sum_n":"sum(max(ns_is))"}})j", false});
  }
  return out;
}

void expectKeyOrder(const std::vector<Json>& docs, const char* field, bool descending) {
  std::optional<int64_t> previous;
  bool missingSeen = false;
  for (const Json& doc : docs) {
    if (!doc.contains(field)) {
      missingSeen = true;
      continue;
    }
    ASSERT_FALSE(missingSeen) << "a document with " << field << " follows one without";
    const Json& value = doc[field];
    int64_t key;
    if (auto* array = value.get_if<Json::array_t>()) {
      key = (*array)[0].get<int64_t>();
      for (const Json& v : *array) key = descending ? std::max(key, v.get<int64_t>()) : std::min(key, v.get<int64_t>());
    } else {
      key = value.get<int64_t>();
    }
    if (previous) {
      ASSERT_TRUE(descending ? key <= *previous : key >= *previous) << field << " out of order";
    }
    previous = key;
  }
}

}  // namespace

// The equivalence run: ascending and descending on a single-valued field,
// descending on a multi-valued one (max key), two keys with a float and a
// missing-first key, the Hilbert order of a geo_point after an int key, and
// string keys (single-valued ascending, then a multi-valued set descending).
enum class Mode { SINGLE_ASC, SINGLE_DESC, MULTI_DESC, TWO_KEYS, HILBERT, STRINGS };

class IndexSortEquivalenceTest : public IndexSortTest, public ::testing::WithParamInterface<Mode> {};

TEST_P(IndexSortEquivalenceTest, randomizedResultsMatchUnsortedCollection) {
  Mode mode = GetParam();
  bool multi = mode == Mode::MULTI_DESC;
  bool descending = multi || mode == Mode::SINGLE_DESC;
  const char* field = multi ? "ns_is" : "ts_i";
  std::string spec = mode == Mode::MULTI_DESC ? R"j("index_sort":{"keys":[{"field":"ns_is","order":"desc"}]})j"
      : mode == Mode::SINGLE_DESC ? R"j("index_sort":{"keys":[{"field":"ts_i","order":"desc"}]})j"
      : mode == Mode::TWO_KEYS
          ? R"j("index_sort":{"keys":[{"field":"ts_i","missing":"first"},{"field":"price_f","order":"desc"}]})j"
      : mode == Mode::HILBERT
          ? R"j("index_sort":{"keys":[{"field":"ts_i"},{"field":"loc_p","order":"hilbert"}]})j"
      : mode == Mode::STRINGS
          ? R"j("index_sort":{"keys":[{"field":"cat_s"},{"field":"tags_ss","order":"desc"}]})j"
      : R"j("index_sort":{"keys":[{"field":"ts_i"}]})j";
  std::string described = mode == Mode::MULTI_DESC ? "ns_is:desc" : mode == Mode::SINGLE_DESC ? "ts_i:desc"
      : mode == Mode::TWO_KEYS ? "ts_i:missing_first,price_f:desc" : mode == Mode::HILBERT ? "ts_i,loc_p:hilbert"
      : mode == Mode::STRINGS ? "cat_s,tags_ss:desc" : "ts_i";
  // The single-key check below reads the leading key; missing-first is
  // covered by the recorded order and the explicit test further down.
  bool checkLeadingKey = mode != Mode::TWO_KEYS && mode != Mode::STRINGS;
  auto plain = collection("isort_plain", "");
  auto sorted = collection("isort_sorted", spec);
  std::vector<CollectionHelper*> both = {plain.get(), sorted.get()};
  // The multi-valued run also splits text merges into term ranges.
  for (auto* helper : both) {
    helper->getIndexWriter()->termPartitionMinBytes = multi ? 1 : INT64_MAX;
    helper->getIndexWriter()->termPartitionMinRangeBytes = multi ? 1 : MergeCostModel::MIN_TERM_RANGE_BYTES;
  }

  int docs = (int)scaleTestWork(1200);
  int batches = 6;
  int next = 0;
  auto ingest = [&](int count) {
    std::vector<Doc> batch;
    for (int n = 0; n < count; n++) {
      // A quarter of the batch updates an earlier document.
      int i = next > 0 && rng.rint(4) == 0 ? (int)rng.rint(next) : next++;
      batch.push_back(randomDoc(rng, i));
    }
    for (auto* helper : both) ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  auto deleteSome = [&](int count) {
    std::vector<std::string> ids;
    for (int n = 0; n < count; n++) ids.push_back("d" + std::to_string(rng.rint(next)));
    for (auto* helper : both) ASSERT_TRUE(helper->deleteByIds(ids, UpdateMessage::COMMIT).success);
  };
  auto forceMerge = [&]() {
    for (auto* helper : both) {
      CollectionHelper::UpdateBuilder request;
      request.commit(true, 1);
      ASSERT_TRUE(helper->submit(request).success);
      ASSERT_EQ(1u, helper->durableSegmentCount());
    }
  };
  auto compare = [&](const std::string& phase) {
    for (const auto& request : battery()) {
      std::string expected = search("isort_plain", request.body, request.unordered);
      std::string actual = search("isort_sorted", request.body, request.unordered);
      if (expected == actual) continue;
      size_t at = std::mismatch(expected.begin(), expected.end(), actual.begin(), actual.end()).first
          - expected.begin();
      size_t from = at < 200 ? 0 : at - 200;
      ADD_FAILURE() << phase << ": " << request.body << "\n  unsorted: ..." << expected.substr(from, 400)
                    << "\n  sorted:   ..." << actual.substr(from, 400);
    }
  };

  for (int b = 0; b < batches; b++) {
    ingest(docs / batches);
    if (b % 2 == 1) deleteSome(docs / 40);
  }
  compare("segments");
  forceMerge();
  EXPECT_EQ(1, reorders);
  if (checkLeadingKey) expectKeyOrder(indexOrder("isort_sorted"), field, descending);
  expectSortedSegments(*sorted, described);
  EXPECT_EQ(std::vector<std::string>{""}, recordedSorts(*plain));
  compare("merged");

  // Deletes and updates after the merge, then a merge of the sorted segment
  // with a new one.
  deleteSome(docs / 20);
  ingest(docs / 5);
  compare("merged plus segment");
  forceMerge();
  EXPECT_EQ(2, reorders);
  if (checkLeadingKey) expectKeyOrder(indexOrder("isort_sorted"), field, descending);
  expectSortedSegments(*sorted, described);
  compare("merged again");
}

INSTANTIATE_TEST_SUITE_P(IndexSort, IndexSortEquivalenceTest,
                         ::testing::Values(Mode::SINGLE_ASC, Mode::SINGLE_DESC, Mode::MULTI_DESC, Mode::TWO_KEYS,
                                           Mode::HILBERT, Mode::STRINGS),
                         [](const auto& info) {
                           return info.param == Mode::SINGLE_ASC ? "singleAsc"
                               : info.param == Mode::SINGLE_DESC ? "singleDesc"
                               : info.param == Mode::MULTI_DESC ? "multiDesc"
                               : info.param == Mode::TWO_KEYS ? "twoKeys"
                               : info.param == Mode::HILBERT ? "hilbert" : "strings";
                         });

TEST_F(IndexSortTest, manifestValidatesTheWholePhysicalOrder) {
  auto helper = collection("isort_certificate", "");
  setSchema(*helper, R"({"fields":{"when":{"type":"date","unit":"ns"}},
    "index_sort":{"keys":[{"field":"when"},{"field":"ts_i"}]}})");
  ASSERT_TRUE(helper->index(flatdoc("id", "one", "when", 42, "ts_i", 1), UpdateMessage::COMMIT).success);
  auto& dir = helper->getIndexWriter()->dir;
  auto manifest = readDurableIndexInfo(dir);
  ASSERT_EQ(1u, manifest->segments.size());
  auto segment = manifest->segments.front();
  ASSERT_EQ(2u, segment.index_sort.size());
  auto date = segment.index_sort.front(), number = segment.index_sort.back();
  EXPECT_EQ((uint32_t)FieldType::DATE, date.type);
  EXPECT_EQ(1u, date.type_parameters);
  IndexReader valid(dir);
  auto original = valid.segments().front().segInfo.sort;
  ASSERT_TRUE(original);
  EXPECT_EQ(1u, original->keys.front().typeParameters);

  // The same bytes a follower installs, with all files identical to its
  // previous reader. A bad suffix must also withdraw the good first key.
  auto reject = [&](std::initializer_list<api::IndexSortKey> keys) {
    segment.index_sort = keys;
    manifest.info.segments = {&segment, 1};
    auto bytes = std::make_shared<std::vector<std::byte>>();
    ASSERT_TRUE(api::encode(manifest.info, *bytes));
    auto snapshot = CommitSnapshot::fromBytes(bytes);
    for (auto* previous : {&valid, (IndexReader*)nullptr}) {
      IndexReader installed(dir, *snapshot, previous);
      EXPECT_FALSE(installed.segments().front().segInfo.sort);
    }
  };
  reject({});
  auto bad = number;
  bad.order = 256;
  reject({date, bad});
  bad = number;
  bad.type = UINT32_MAX;
  reject({date, bad});
  bad = date;
  bad.type_parameters = 2;
  reject({bad});
  reject({date, date});
  bad = number;
  bad.field = "items_nested.price_i";
  reject({date, bad});
  bad = number;
  bad.type = FieldType::TEXT;
  reject({date, bad});
  bad = date;
  bad.order = 2;
  reject({bad});
  bad.type = FieldType::GEO_POINT;
  bad.type_parameters = 0;
  reject({bad, number});
  reject({date, number, date, number, date});
}

TEST_F(IndexSortTest, postingsOnlyHistoricalKeyCannotCertifyAnOrder) {
  auto helper = collection("isort_old_postings", "");
  setSchema(*helper, R"({"templates":{"_tag":{"type":"string","column":false}}})");
  ASSERT_TRUE(helper->index(flatdoc("id", "old", "tenant_tag", "acme", "ts_i", 1), UpdateMessage::COMMIT).success);
  setSchema(*helper, R"({"fields":{"tenant_tag":{"type":"string","column":true}},
    "index_sort":{"keys":[{"field":"tenant_tag"},{"field":"ts_i"}]}})");
  ASSERT_TRUE(helper->index(flatdoc("id", "new", "tenant_tag", "acme", "ts_i", 9), UpdateMessage::COMMIT).success);
  forceMerge(*helper);
  EXPECT_EQ(std::vector<std::string>{""}, recordedSorts(*helper));
  auto req = localReq(helper->getSearchEngine());
  req->collection("isort_old_postings").topDocs("q").matchQuery("tenant_tag", "acme").fields({"id", "ts_i"});
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  auto rows = req->getDocs();
  ASSERT_EQ(2u, rows.size());
  EXPECT_CONTAINS_DOC(rows, flatdoc("id", "old", "ts_i", (int64_t)1));
  EXPECT_CONTAINS_DOC(rows, flatdoc("id", "new", "ts_i", (int64_t)9));
}

TEST_F(IndexSortTest, finishedRowsVerifyThePrefixBeforeSwap) {
  auto h = collection("isort_verify", R"("index_sort":{"keys":[{"field":"a_i"},{"field":"b_i"}]})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","hi","a_i",1,"b_i",9),flatdoc("id","lo","a_i",1,"b_i",2),
                           flatdoc("id","next","a_i",2,"b_i",0)}, UpdateMessage::COMMIT).success);
  auto& dir = h->getIndexWriter()->dir;
  auto original = readDurableIndexInfo(dir)->segments[0].seg_id;
  EXPECT_EQ(std::vector<std::string>{"a_i"}, recordedSorts(*h));
  {
    Signal::listen("indexSortOrder", [](void*, void*, void*) -> void* { return (void*)1; });
    auto remove = scope_guard([] { Signal::unlisten("indexSortOrder"); });
    CollectionHelper::UpdateBuilder force;
    auto result = h->submit(force.commit(true, 1));
    EXPECT_FALSE(result.success);
    EXPECT_NE(std::string::npos, result.error_message.find("violates planned index sort"));
    EXPECT_EQ(original, readDurableIndexInfo(dir)->segments[0].seg_id);
  }
  forceMerge(*h);
  EXPECT_EQ((IdValues{{"lo", 2}, {"hi", 9}, {"next", 0}}), idValues("isort_verify", "b_i"));
}

TEST_F(IndexSortTest, uniqueLeadingKeyCertifiesOnlyItsReadablePrefix) {
  auto h = collection("isort_prefix", "");
  setSchema(*h, R"({"templates":{"_tag":{"type":"string","column":false}}})");
  ASSERT_TRUE(h->index(flatdoc("id", "old", "tenant_tag", "acme", "ts_i", 9), UpdateMessage::COMMIT).success);
  setSchema(*h, R"({"fields":{"tenant_tag":{"type":"string","column":true}},
    "index_sort":{"keys":[{"field":"ts_i"},{"field":"tenant_tag"}]}})");
  ASSERT_TRUE(h->index(flatdoc("id", "new", "tenant_tag", "beta", "ts_i", 1), UpdateMessage::COMMIT).success);
  forceMerge(*h);
  auto w = h->getIndexWriter();
  auto first = readDurableIndexInfo(w->dir);
  ASSERT_EQ(1u, first->segments.size());
  auto id = first->segments.front().seg_id;
  EXPECT_EQ((IdValues{{"new", 1}, {"old", 9}}), idValues("isort_prefix", "ts_i"));
  for (auto [term, expected] : {std::pair{"acme", "old"}, {"beta", "new"}}) {
    auto req = localReq(h->getSearchEngine());
    req->collection("isort_prefix").topDocs().matchQuery("tenant_tag", term).fields({"id"});
    req->execute();
    ASSERT_TRUE(req->ok());
    auto docs = req->getDocs();
    ASSERT_EQ(1u, docs.size());
    EXPECT_CONTAINS_DOC(docs, flatdoc("id", expected));
  }
  IndexReader cold(w->dir);
  ASSERT_EQ(1u, cold.segments().size());
  EXPECT_EQ("ts_i", describe(cold.segments()[0].segInfo.sort));
  forceMerge(*h);
  EXPECT_EQ(id, readDurableIndexInfo(w->dir)->segments[0].seg_id);
}

TEST_F(IndexSortTest, expungingTheLastFamilySortsRootsOnTheFirstForce) {
  auto h = collection("isort_last_family", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
  CollectionHelper::UpdateBuilder input;
  nested_test::add(input, R"({"id":"owner","ts_i":3,"parts_nested":[{"tag_s":"x"}]})");
  input.add(flatdoc("id", "two", "ts_i", 2)).add(flatdoc("id", "one", "ts_i", 1));
  ASSERT_TRUE(h->submit(input.commit()).success);
  auto& dir = h->getIndexWriter()->dir;
  auto original = readDurableIndexInfo(dir)->segments[0].seg_id;
  forceMerge(*h);
  EXPECT_EQ(original, readDurableIndexInfo(dir)->segments[0].seg_id);
  ASSERT_TRUE(h->deleteById("owner", UpdateMessage::COMMIT).success);
  forceMerge(*h);
  auto compacted = readDurableIndexInfo(dir)->segments[0].seg_id;
  EXPECT_NE(original, compacted);
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(*h));
  EXPECT_EQ((IdValues{{"one", 1}, {"two", 2}}), idValues("isort_last_family", "ts_i"));
  forceMerge(*h);
  EXPECT_EQ(compacted, readDurableIndexInfo(dir)->segments[0].seg_id);
}

TEST_F(IndexSortTest, deletedPostingsOnlyValueLeavesReadableColumnIntact) {
  auto h = collection("isort_dead_value", "");
  setSchema(*h, R"({"templates":{"_tag":{"type":"string","column":false}}})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","dead","tenant_tag","old"), flatdoc("id","missing","ts_i",7),
                           flatdoc("id","gone","ts_i",8)}, UpdateMessage::COMMIT).success);
  setSchema(*h, R"({"fields":{"tenant_tag":{"type":"string","column":true}},
    "index_sort":{"keys":[{"field":"tenant_tag"},{"field":"ts_i"}]}})");
  ASSERT_TRUE(h->deleteById("gone", UpdateMessage::COMMIT).success);
  auto inspectCold = [&] {
    TestReadScope scope;
    IndexReader cold(h->getIndexWriter()->dir);
    const auto& segment = cold.segments().front();
    return classifyIndexSort(segment.segmentCore(), segment.liveDocsShared()->numLive(), *cold.schema()->indexSort,
                             [&]() -> const LiveDocs& { return *segment.liveDocsShared(); });
  };
  EXPECT_EQ(0u, inspectCold().prefix); // the sparse historical presence intersects the captured live rows
  forceMerge(*h); // Dirty singleton with an unattainable leading key still compacts.
  auto dirty = readDurableIndexInfo(h->getIndexWriter()->dir);
  ASSERT_EQ(2, dirty->segments[0].max_doc);
  EXPECT_TRUE(dirty->segments[0].index_sort.empty());
  ASSERT_TRUE(h->indexAll({flatdoc("id","z","tenant_tag","z","ts_i",2),
                           flatdoc("id","a","tenant_tag","a","ts_i",3)}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteById("dead", UpdateMessage::COMMIT).success);
  auto surviving = inspectCold();
  EXPECT_EQ(2u, surviving.prefix);
  EXPECT_EQ(2u, surviving.populated); // only ts_i still has a value in the oldest segment
  forceMerge(*h);
  EXPECT_EQ(std::vector<std::string>{"tenant_tag,ts_i"}, recordedSorts(*h));
  auto rows = indexOrder("isort_dead_value", R"(["id","ts_i","tenant_tag"])");
  ASSERT_EQ(3u, rows.size());
  EXPECT_EQ("a", rows[0]["id"].get<std::string>());
  EXPECT_EQ("a", rows[0]["tenant_tag"].get<std::string>());
  EXPECT_EQ(3, rows[0]["ts_i"].get<int64_t>());
  EXPECT_EQ("z", rows[1]["id"].get<std::string>());
  EXPECT_EQ("z", rows[1]["tenant_tag"].get<std::string>());
  EXPECT_EQ(2, rows[1]["ts_i"].get<int64_t>());
  EXPECT_EQ("missing", rows[2]["id"].get<std::string>());
  EXPECT_EQ(7, rows[2]["ts_i"].get<int64_t>());
}

TEST_F(IndexSortTest, changingKeysReleasesAStalledSingleton) {
  auto h = collection("isort_stall", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","three","ts_i",3), flatdoc("id","one","ts_i",1),
                           flatdoc("id","two","ts_i",2)}, UpdateMessage::COMMIT).success);
  auto w = h->getIndexWriter();
  auto original = readDurableIndexInfo(w->dir)->segments[0].seg_id;
  {
    Signal::listen("indexSortOrder", [](void*, void*, void*) -> void* { return (void*)1; });
    auto remove = scope_guard([] { Signal::unlisten("indexSortOrder"); });
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(99);
    w->testDrain();
    ASSERT_TRUE(w->lastMergeFailure);
    EXPECT_EQ("verify_index_sort", w->lastMergeFailure->phase);
    EXPECT_EQ(original, readDurableIndexInfo(w->dir)->segments[0].seg_id);
  }
  setSchema(*h, R"({"index_sort":{"keys":[{"field":"ts_i","order":"desc"}]}})");
  w->setMergeFactor(98);
  w->testDrain();
  EXPECT_NE(original, readDurableIndexInfo(w->dir)->segments[0].seg_id);
  EXPECT_EQ((IdValues{{"three", 3}, {"two", 2}, {"one", 1}}), idValues("isort_stall", "ts_i"));
  EXPECT_EQ(std::vector<std::string>{"ts_i:desc"}, recordedSorts(*h));
}

TEST_F(IndexSortTest, changingRequestedKeysReclassifiesTheSamePhysicalRows) {
  auto h = collection("isort_changed", "");
  setSchema(*h, R"({"templates":{"_tag":{"type":"string","column":false}}})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","old","tenant_tag","acme","ts_i",9),
                           flatdoc("id","low","ts_i",1)}, UpdateMessage::COMMIT).success);
  setSchema(*h, R"({"fields":{"tenant_tag":{"type":"string","column":true}},
    "index_sort":{"keys":[{"field":"tenant_tag"}]}})");
  auto& dir = h->getIndexWriter()->dir;
  auto original = readDurableIndexInfo(dir)->segments[0].seg_id;
  forceMerge(*h);
  EXPECT_EQ(original, readDurableIndexInfo(dir)->segments[0].seg_id);
  setSchema(*h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  forceMerge(*h);
  EXPECT_NE(original, readDurableIndexInfo(dir)->segments[0].seg_id);
  EXPECT_EQ((IdValues{{"low", 1}, {"old", 9}}), idValues("isort_changed", "ts_i"));
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(*h));
}

// Keys compare in turn: the second key orders only the docs the first leaves
// tied, each key has its own direction and its own place for docs without a
// value, and what is still tied keeps arrival order.
TEST_F(IndexSortTest, laterKeysBreakTiesAndMissingGoesFirstOrLast) {
  auto helper = collection("isort_keys",
      R"j("index_sort":{"keys":[{"field":"a_i","missing":"first"},{"field":"b_f","order":"desc"},{"field":"c_i"}]})j");
  struct Row { const char* id; std::optional<int64_t> a; std::optional<float> b; int64_t c; };
  const Row rows[] = {{"r0", 2, 1.5f, 0}, {"r1", 1, 0.5f, 0}, {"r2", {}, 9.0f, 0}, {"r3", 1, {}, 5},
                      {"r4", 1, 2.5f, 0}, {"r5", 2, 1.5f, -1}, {"r6", {}, {}, 0}, {"r7", 1, {}, 4},
                      {"r8", 2, 1.5f, 0}, {"r9", 1, 2.5f, 0}};
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> batch;
    for (int i = segment * 5; i < segment * 5 + 5; i++) {
      Doc doc = flatdoc("id", rows[i].id, "c_i", rows[i].c);
      if (rows[i].a) doc.push_back({"a_i", *rows[i].a});
      if (rows[i].b) doc.push_back({"b_f", *rows[i].b});
      batch.push_back(doc);
    }
    ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  }
  EXPECT_EQ((std::vector<std::string>{"", ""}), recordedSorts(*helper));
  forceMerge(*helper);
  std::vector<std::string> order;
  for (const Json& doc : indexOrder("isort_keys", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  // a missing first (b desc: 9.0, then none), a=1 (b 2.5 twice in arrival
  // order, 0.5, then no b by c), a=2 (b tied, c -1 first, then arrival order).
  EXPECT_EQ((std::vector<std::string>{"r2", "r6", "r4", "r9", "r1", "r7", "r3", "r5", "r0", "r8"}), order);
  expectSortedSegments(*helper, "a_i:missing_first,b_f:desc,c_i");
}

// A string key orders by term across sources whose dictionaries differ, so
// one source's ordinals mean nothing in another.
TEST_F(IndexSortTest, stringKeyOrdersByTermAcrossSources) {
  auto helper = collection("isort_string", R"j("index_sort":{"keys":[{"field":"name_s"},{"field":"n_i","order":"desc"}]})j");
  ASSERT_TRUE(helper->indexAll({flatdoc("id", "s0", "name_s", "pear", "n_i", (int64_t)1),
                                flatdoc("id", "s1", "name_s", "apple", "n_i", (int64_t)1),
                                flatdoc("id", "s2", "n_i", (int64_t)9)},
                               UpdateMessage::COMMIT, true).success);
  ASSERT_TRUE(helper->indexAll({flatdoc("id", "s3", "name_s", "banana", "n_i", (int64_t)1),
                                flatdoc("id", "s4", "name_s", "apple", "n_i", (int64_t)5),
                                flatdoc("id", "s5", "name_s", "zebra", "n_i", (int64_t)1)},
                               UpdateMessage::COMMIT, true).success);
  EXPECT_EQ((std::vector<std::string>{"", ""}), recordedSorts(*helper));
  forceMerge(*helper);
  std::vector<std::string> order;
  for (const Json& doc : indexOrder("isort_string", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  EXPECT_EQ((std::vector<std::string>{"s4", "s1", "s3", "s0", "s5", "s2"}), order);
  expectSortedSegments(*helper, "name_s,n_i:desc");

  // A flush already in term order is recorded as sorted.
  ASSERT_TRUE(helper->indexAll({flatdoc("id", "s6", "name_s", "ant", "n_i", (int64_t)2),
                                flatdoc("id", "s7", "name_s", "ant", "n_i", (int64_t)1),
                                flatdoc("id", "s8", "name_s", "bee", "n_i", (int64_t)7)},
                               UpdateMessage::COMMIT, true).success);
  EXPECT_EQ((std::vector<std::string>{"name_s,n_i:desc", "name_s,n_i:desc"}), recordedSorts(*helper));

  // One term of the leading key holds it to one value, so a sort by the
  // next key reads the first hits of each segment.
  bool savedStats = SkipStats::enabled;
  auto restore = scope_guard([&] { SkipStats::enabled = savedStats; });
  SkipStats::enabled = true;
  SkipStats::reset();
  auto top = lines("isort_string", R"j({"query":"name_s:apple","sort":["n_i desc"],"limit":1,"fields":["id"]})j");
  EXPECT_EQ(2, SkipStats::fieldSortIndexOrderSegments);
  ASSERT_FALSE(top.empty());
  EXPECT_EQ("s4", top[0]["docs"].get<Json::array_t>().at(0)["id"].get<std::string>());
}

// The Hilbert key walks the grid cell by cell: every cell once, and each
// step moves to an edge neighbor.
TEST(IndexSortHilbertTest, keyVisitsEveryCellThroughNeighbors) {
  const int bits = 4;
  const uint32_t side = 1u << bits;
  std::vector<std::pair<uint32_t, uint32_t>> cells(side * side, {UINT32_MAX, UINT32_MAX});
  for (uint32_t x = 0; x < side; x++) {
    for (uint32_t y = 0; y < side; y++) {
      uint64_t key = geo::hilbertKey(x, y, bits);
      ASSERT_LT(key, cells.size());
      ASSERT_EQ(UINT32_MAX, cells[key].first) << "key " << key << " twice";
      cells[key] = {x, y};
    }
  }
  for (size_t i = 1; i < cells.size(); i++) {
    int dx = std::abs((int)cells[i].first - (int)cells[i - 1].first);
    int dy = std::abs((int)cells[i].second - (int)cells[i - 1].second);
    ASSERT_EQ(1, dx + dy) << "step " << i;
  }
  // The packed-point overload orders by position, not by the sign bits.
  EXPECT_LT(geo::hilbertKey(geo::encodePoint(-80, -170)), geo::hilbertKey(geo::encodePoint(-80, 170)));
}

// A range on the leading key of a sorted segment runs as a docid window, and
// a field sort the segment's order already satisfies stops at the first hits.
// Both must answer exactly like the ordinary arms, on sorted and unsorted
// segments mixed, with missing values at either end and with deletes.
TEST_F(IndexSortTest, sortedSegmentRoutesAnswerLikeTheOrdinaryOnes) {
  // Requests place docs without a value last, so a missing-first index sort
  // serves windows but no sort.
  struct Variant { const char* name; const char* spec; const char* sort; const char* reverse; bool servesSort; };
  const Variant variants[] = {
      {"isort_route_asc", R"j("index_sort":{"keys":[{"field":"ts_i"},{"field":"r_i","order":"desc"}]})j",
       R"j(["ts_i","r_i desc"])j", R"j(["ts_i desc"])j", true},
      {"isort_route_desc", R"j("index_sort":{"keys":[{"field":"ts_i","order":"desc"}]})j",
       R"j(["ts_i desc"])j", R"j(["ts_i"])j", true},
      {"isort_route_first", R"j("index_sort":{"keys":[{"field":"ts_i","missing":"first"}]})j",
       R"j(["ts_i"])j", R"j(["ts_i desc"])j", false},
  };
  bool savedStats = SkipStats::enabled;
  auto restore = scope_guard([&] {
    SkipStats::enabled = savedStats;
    NumericPredicateQuery::disableSortedWindow = false;
    disableFieldSortIndexOrder = false;
  });
  for (const Variant& variant : variants) {
    SCOPED_TRACE(variant.name);
    auto helper = collection(variant.name, variant.spec);
    // Every request plans its own scorers: no filter of an earlier request
    // or of the other route answers for it.
    helper->getIndexWriter()->snapshots.readers.filterCache =
        std::make_shared<FilterCache>(FilterCacheConfig{.maxBytes = 0});
    int next = 0;
    auto ingest = [&](int count, bool inOrder) {
      std::vector<Doc> batch;
      for (int n = 0; n < count; n++) batch.push_back(randomDoc(rng, next++));
      if (inOrder) {
        // A flush whose arrival order is the index sort: recorded as sorted.
        bool descending = std::string_view(variant.name) == "isort_route_desc";
        bool missingFirst = std::string_view(variant.name) == "isort_route_first";
        for (int n = 0; n < count; n++) {
          auto& doc = batch[(size_t)n];
          std::erase_if(doc, [](const auto& field) { return field.name == "ts_i" || field.name == "r_i"; });
          doc.push_back({"r_i", (int64_t)42});
          // Three docs without the key at the end they belong to.
          if (missingFirst ? n < 3 : n >= count - 3) continue;
          doc.push_back({"ts_i", (int64_t)(descending ? (count - n) / 4 : n / 4)});
        }
      }
      ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
    };
    std::vector<std::string> requests;
    for (const char* range : {"ts_i:[0 TO 9]", "ts_i:[-10 TO 29]", "ts_i:{3 TO 7}", "ts_i:[7 TO 7]", "ts_i:<=-3",
                              "ts_i:>25", "ts_i:[100 TO 200]", "ts_i:[-50 TO -20]", "ts_i:[5 TO 4]"}) {
      std::string quoted;
      (void)glz::write_json(std::string(range), quoted);
      std::string term;
      (void)glz::write_json(std::string("body_t:w3 AND ") + range, term);
      requests.push_back(R"j({"query":)j" + quoted + R"j(,"limit":0,"count_limit":-1})j");
      requests.push_back(R"j({"query":)j" + quoted + R"j(,"sort":"seq_i","limit":-1,"count_limit":-1,"fields":["id"]})j");
      requests.push_back(R"j({"query":)j" + term + R"j(,"sort":["score desc","seq_i"],"limit":-1,"count_limit":-1,)j"
                         R"j("get_scores":true,"fields":["id"]})j");
      requests.push_back(R"j({"query":)j" + quoted + R"j(,"limit":0,"count_limit":-1,"ops":{"n":"sum(r_i)",)j"
                         R"j("cat":{"field_facet":{"field":"cat_s","limit":-1}}}})j");
    }
    // A sort by the second key under a query that holds the first to one
    // value follows the index order too.
    if (std::string_view(variant.name) == "isort_route_asc") {
      for (const char* query : {R"j("ts_i:[7 TO 7]")j", R"j("ts_i:7 AND body_t:w1")j", R"j("ts_i:[6 TO 7]")j"}) {
        requests.push_back(R"j({"query":)j" + std::string(query)
                           + R"j(,"sort":["r_i desc"],"limit":6,"fields":["id","ts_i","r_i"]})j");
      }
    }
    // Pruned lists: no exact count, so the pages alone must agree.
    for (const char* sort : {variant.sort, variant.reverse}) {
      for (const char* query : {R"j({"all":true})j", R"j("body_t:w3")j", R"j("ts_i:[0 TO 9] AND body_t:w1")j"}) {
        for (const char* page : {R"j("limit":5)j", R"j("limit":7,"offset":11)j", R"j("limit":3,"get_scores":true)j"}) {
          requests.push_back(R"j({"query":)j" + std::string(query) + R"j(,"sort":)j" + sort + "," + page
                             + R"j(,"fields":["id","ts_i","r_i"]})j");
        }
      }
    }
    auto docsOnly = [&](const std::string& body) {
      std::string out;
      for (Json& line : lines(variant.name, body)) {
        canonicalize(line);
        // An estimated total differs by route; an exact one is compared.
        if (body.find("count_limit") == std::string::npos) line.get<Json::object_t>().erase("found");
        out += glz::write_json(line).value_or("") + "\n";
      }
      return out;
    };
    auto compare = [&](const std::string& phase, bool expectRoutes) {
      SkipStats::enabled = true;
      SkipStats::reset();
      std::vector<std::string> fast;
      for (const auto& body : requests) fast.push_back(docsOnly(body));
      int64_t windows = SkipStats::numericPredicateSortedWindows;
      int64_t ordered = SkipStats::fieldSortIndexOrderSegments;
      NumericPredicateQuery::disableSortedWindow = true;
      disableFieldSortIndexOrder = true;
      SkipStats::reset();
      for (size_t i = 0; i < requests.size(); i++) {
        EXPECT_EQ(docsOnly(requests[i]), fast[i]) << phase << ": " << requests[i];
      }
      EXPECT_EQ(0, SkipStats::numericPredicateSortedWindows);
      EXPECT_EQ(0, SkipStats::fieldSortIndexOrderSegments);
      NumericPredicateQuery::disableSortedWindow = false;
      disableFieldSortIndexOrder = false;
      SkipStats::enabled = savedStats;
      EXPECT_EQ(expectRoutes, windows > 0) << phase;
      EXPECT_EQ(expectRoutes && variant.servesSort, ordered > 0) << phase;
    };
    ingest(200, false);
    ingest(150, false);
    compare("unsorted segments", false);
    ingest(40, true);
    compare("one sorted flush", true);
    std::vector<std::string> ids;
    for (int n = 0; n < 30; n++) ids.push_back("d" + std::to_string(rng.rint(next)));
    ASSERT_TRUE(helper->deleteByIds(ids, UpdateMessage::COMMIT).success);
    forceMerge(*helper);
    compare("merged", true);
    for (int n = 0; n < 30; n++) ids.push_back("d" + std::to_string(rng.rint(next)));
    ASSERT_TRUE(helper->deleteByIds(ids, UpdateMessage::COMMIT).success);
    ingest(60, false);
    compare("merged with deletes plus a segment", true);
  }
}

// A flushed segment is recorded as sorted exactly when its arrival order
// already is the schema's order; a merge records its output; and the record
// survives a restart of the writer.
TEST_F(IndexSortTest, sortednessIsRecordedAtFlushAndMerge) {
  RestartCollection restart;
  auto& helper = restart.helper;
  setSchema(*helper, R"({"index_sort":{"keys":[{"field":"ts_i","order":"desc"}]}})");
  int next = 0;
  auto flush = [&](std::vector<int64_t> keys) {
    std::vector<Doc> batch;
    for (int64_t key : keys) batch.push_back(flatdoc("id", "f" + std::to_string(next++), "ts_i", key));
    ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  flush({9, 7, 7, 3});
  flush({1, 5, 2});
  EXPECT_EQ((std::vector<std::string>{"ts_i:desc", ""}), recordedSorts(*helper));
  {
    auto reader = helper->getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(2u, reader->segments().size());
    EXPECT_EQ("ts_i:desc", describe(reader->segments()[0].segInfo.sort));
    EXPECT_EQ(nullptr, reader->segments()[1].segInfo.sort);
  }
  forceMerge(*helper);
  EXPECT_EQ(std::vector<std::string>{"ts_i:desc"}, recordedSorts(*helper));
  expectSortedSegments(*helper, "ts_i:desc");

  // A later schema order does not change what the segment is recorded as.
  setSchema(*helper, R"j({"index_sort":{"keys":[{"field":"ts_i"}]}})j");
  EXPECT_EQ(std::vector<std::string>{"ts_i:desc"}, recordedSorts(*helper));
  restart.reopen();
  auto& reopened = *helper->getIndexWriter();
  auto stats = reopened.stats(true, false);
  ASSERT_EQ(1u, stats.segmentStats.size());
  EXPECT_EQ("ts_i:desc", stats.segmentStats[0].indexSort);
}

TEST_F(IndexSortTest, compactionRetainsOnlyLiveStoredNames) {
  RestartCollection restart;
  auto& helper = *restart.helper;
  setSchema(helper, R"({"fields":{"keep":{"type":"string","index":"none","column":false,"stored":true},
                                 "gone":{"type":"string","index":"none","column":false,"stored":true}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id","k","keep","value"), flatdoc("id","g","gone","deleted")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("g", UpdateMessage::COMMIT, 1).success);
  restart.reopen();
  auto reader = restart.helper->getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments()[0].postingsReader();
  auto* field = postings.fieldInfo("_stored_");
  ASSERT_NE(nullptr, field);
  StoredFieldsReader stored(postings, *field);
  EXPECT_FALSE(stored.hasField("gone"));
  EXPECT_FALSE(std::ranges::contains(reader->projectableFields(), std::string_view("gone"), &IndexReader::ProjectableField::name));
  ASSERT_TRUE(stored.readField(0, "keep", [](auto values) {
    ASSERT_EQ(1u, values.size());
    EXPECT_EQ("value", values.front());
  }));
}

TEST_F(IndexSortTest, numericBlockCopyChecksInteriorDeletesAndOutputAlignment) {
  RestartCollection restart;
  auto& helper = *restart.helper;
  constexpr int block = IntColWriter::BLOCK_SIZE;
  constexpr int hole = block + block / 2;
  auto value = [](int row) { return (int64_t)row * (row + 17); };
  std::vector<Doc> batch;
  for (int row = 0; row < 3 * block; ++row)
    batch.push_back(flatdoc("id", std::to_string(row), "n_i", value(row)));
  ASSERT_TRUE(helper.indexAll(batch, UpdateMessage::COMMIT).success);
  int64_t copied = 0;
  Signal::listen("mergeNumericBlocksCopied", [&](void* count, void*, void*) -> void* {
    copied += *(int64_t*)count;
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeNumericBlocksCopied"); });
  ASSERT_TRUE(helper.deleteById(std::to_string(hole), UpdateMessage::COMMIT, 1).success);
  EXPECT_EQ(1, copied);
  restart.reopen();
  auto req = localReq(restart.helper->getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id","n_i"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getAllDocs();
  ASSERT_EQ(3 * block - 1, docs.size());
  std::vector<bool> seen(3 * block);
  for (const auto& doc : docs) {
    auto* id = find(doc, "id");
    auto* number = find(doc, "n_i");
    ASSERT_TRUE(id && number);
    int row = std::stoi(std::get<std::string>(*id));
    ASSERT_GE(row, 0);
    ASSERT_LT(row, 3 * block);
    ASSERT_NE(hole, row);
    ASSERT_FALSE(seen[row]);
    seen[row] = true;
    ASSERT_EQ(value(row), std::get<int64_t>(*number)) << row;
  }
}

TEST_F(IndexSortTest, fullScratchGetsOneIdleRecheckAndForceCanRetry) {
  using namespace std::chrono_literals;
  auto saved = std::exchange(SegmentMerger::storedRunBodyBytes, 0);
  auto delay = std::exchange(IndexWriter::scratchRecheckDelay, 40ms);
  auto restore = scope_guard([&] {
    SegmentMerger::storedRunBodyBytes = saved;
    IndexWriter::scratchRecheckDelay = delay;
  });
  for (bool persistent : {false, true}) {
    IndexWriter::sortPassIdleMs = -1;
    RestartCollection fs;
    auto& h = *fs.helper;
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    auto w = h.getIndexWriter();
    ASSERT_TRUE(h.indexAll({flatdoc("id","hi","ts_i",2,"body_t","higher"),
                            flatdoc("id","lo","ts_i",1,"body_t","lower")}, UpdateMessage::COMMIT, true).success);
    w->testDrain();
    std::atomic<int> failures = 0;
    bool recovered = false;
    Signal::listen("scratchWrite", [&](void* fd, void*, void*) -> void* {
      if (!recovered && (persistent || failures == 0)) {
        int full = ::open("/dev/full", O_WRONLY);
        if (full < 0 || ::dup2(full, *(int*)fd) < 0) throw std::system_error(errno, std::generic_category());
        ::close(full);
        ++failures;
      }
      return nullptr;
    });
    auto remove = scope_guard([] { Signal::unlisten("scratchWrite"); });
    SignalGate passes("sortPass"), wakes("sortWake", 0, 0, w.get());
    SignalGate parked("scratchRetryParked", 0, 0, w.get());
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(999);
    ASSERT_TRUE(passes.wait(2));
    w->testDrain();
    EXPECT_EQ(persistent ? 2 : 1, failures.load());
    if (persistent) {
      EXPECT_EQ(1u, parked.calls().size());
      size_t next = wakes.calls().size() + 1;
      DeadlineScheduler::global().arm(w->sortPassSlot, DeadlineScheduler::Clock::now());
      ASSERT_TRUE(wakes.wait(next));
      w->testDrain();
      EXPECT_EQ(2u, passes.calls().size());
      recovered = true;
      forceMerge(h);
    }
    EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
  }
}

// With ingest quiet and no policy merge due, the writer rewrites unsorted
// segments one at a time, largest first, each once; sorted ones are left
// alone, and a force merge of one unsorted segment sorts it too.
TEST_F(IndexSortTest, idleSortPassConvergesUnsortedSegments) {
  auto helper = collection("isort_pass", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  std::vector<int32_t> passes;
  Signal::listen("sortPass", [&](void* maxDoc, void*, void*) -> void* {
    passes.push_back((int32_t)(int64_t)maxDoc);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("sortPass"); });
  int next = 0;
  auto flush = [&](std::vector<int64_t> keys) {
    std::vector<Doc> batch;
    for (int64_t key : keys) batch.push_back(flatdoc("id", "p" + std::to_string(next++), "ts_i", key));
    ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  auto waitForMerges = [&] {
    CollectionHelper::UpdateBuilder request;
    request.commit(true);
    ASSERT_TRUE(helper->submit(request).success);
  };
  flush({3, 1, 2});
  flush({10, 11, 12, 13});
  flush({9, 8, 7, 6, 5});
  EXPECT_EQ((std::vector<std::string>{"", "ts_i", ""}), recordedSorts(*helper));
  EXPECT_TRUE(passes.empty());

  // Sort passes run once ingest has been quiet for the idle time.
  IndexWriter::sortPassIdleMs = 0;
  flush({20});
  auto converged = [&] {
    auto sorts = recordedSorts(*helper);
    return std::ranges::all_of(sorts, [](const std::string& s) { return s == "ts_i"; });
  };
  for (int i = 0; i < 400 && !converged(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  ASSERT_TRUE(converged());
  waitForMerges();
  EXPECT_EQ((std::vector<int32_t>{5, 3}), passes);
  EXPECT_EQ(4u, recordedSorts(*helper).size());
  EXPECT_EQ(2, reorders);
  expectSortedSegments(*helper, "ts_i");
  std::vector<std::string> ids;
  for (const Json& doc : lines("isort_pass", R"j({"query":{"all":true},"sort":["ts_i","id"],"limit":20,"fields":["id"]})j")[0]["docs"].get<Json::array_t>()) {
    ids.push_back(doc["id"].get<std::string>());
  }
  EXPECT_EQ((std::vector<std::string>{"p1", "p2", "p0", "p11", "p10", "p9", "p8", "p7", "p3", "p4", "p5", "p6", "p12"}), ids);

  // Nothing is left to sort, so no further pass runs.
  flush({30, 31});
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  waitForMerges();
  EXPECT_EQ(2u, passes.size());

  // One unsorted segment alone: the force merge rewrites it in order.
  IndexWriter::sortPassIdleMs = -1;
  auto single = collection("isort_single", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  ASSERT_TRUE(single->indexAll({flatdoc("id", "a", "ts_i", (int64_t)2), flatdoc("id", "b", "ts_i", (int64_t)1)},
                               UpdateMessage::COMMIT, true).success);
  EXPECT_EQ(std::vector<std::string>{""}, recordedSorts(*single));
  forceMerge(*single);
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(*single));
  expectSortedSegments(*single, "ts_i");
}

TEST_F(IndexSortTest, monotoneLookupAcrossShortBlocksAndWideGaps) {
  for (int count : {1, 31, 63, 64, 65, 127, 128, 513}) {
    MonotoneDestinations map(count);
    std::vector<int32_t> expected;
    int32_t dest = 123;
    for (int rank = 0; rank < count; ++rank) {
      dest += rank == 42 ? (1 << 29) : rank < 128 ? 1 : 1 + rank % 37;
      expected.push_back(dest);
      map.endpoints(rank, dest, count);
    }
    map.allocate(map.layout());
    for (int rank = 0; rank < count; ++rank) map.add(rank, expected[rank]);
    for (int rank = count - 1; rank >= 0; --rank) ASSERT_EQ(expected[rank], map.select(rank));
  }
}

TEST_F(IndexSortTest, mergeOrderMapsEveryInitialSurvivorInBothDirections) {
  auto h = collection("isort_maps", "");
  ASSERT_TRUE(h->indexAll({flatdoc("id","a0"), flatdoc("id","gone"), flatdoc("id","a2")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->indexAll({flatdoc("id","b0"), flatdoc("id","b1")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->index(flatdoc("id","c0"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteById("gone", UpdateMessage::COMMIT).success);
  auto reader = h->getIndexWriter()->snapshots.readers.getReader();
  std::vector<MergeInput> inputs;
  for (const auto& seg : reader->segments()) inputs.emplace_back(seg.segmentCoreShared(), seg.liveDocsShared());
  ASSERT_EQ(3u, inputs.size());
  const uint64_t b = uint64_t(1) << 32, c = uint64_t(2) << 32;
  std::vector<uint64_t> expected{0, 2, b, b+1, c};
  IndexRamBudget budget(1024);
  do {
    IndexRamBudget measured(1024);
    MergeReservations orderRam(measured);
    MergeOrder order(inputs, {}, orderRam);
    EXPECT_FALSE(order.evidence());
    order.beginPlacement();
    for (uint32_t source = 0; source < inputs.size(); ++source) {
      std::vector<int32_t> locals;
      for (auto row : expected) if (MergeOrder::sourceOf(row) == source) locals.push_back(MergeOrder::localOf(row));
      if (!std::ranges::is_sorted(locals)) {
        order.beginPermutation(source);
      }
    }
    size_t read = 0;
    order.appendGroup(std::array<uint32_t,3>{0,1,2}, [&] { return expected[read++]; });
    EXPECT_TRUE(order.source(0).blockRanks.empty());
    order.prepareLookup();
    auto rows = order.rows();
    auto second = order.rows();
    ASSERT_EQ(expected.size(), rows.size());
    for (size_t dest = 0; dest < expected.size(); ++dest) {
      EXPECT_EQ(expected[dest], rows.next());
      if (dest % 2 == 0) { EXPECT_EQ(expected[dest / 2], second.next()); }
      EXPECT_EQ((int32_t)dest, order.mapLocal(expected[dest] >> 32, (int32_t)(uint32_t)expected[dest]));
    }
    // Ordinal replay can rewind between its sizing and encoding passes.
    rows.rewind();
    for (auto row : expected) EXPECT_EQ(row, rows.next());
    EXPECT_EQ(-1, order.mapLocal(0, 1));
    for (uint32_t source = 0; source < inputs.size(); ++source) {
      std::vector<int> positions, locals;
      for (size_t i = 0; i < expected.size(); ++i) {
        if (expected[i] >> 32 != source) continue;
        positions.push_back((int)i);
        locals.push_back((int)(uint32_t)expected[i]);
      }
      auto kind = !std::ranges::is_sorted(locals) ? MergeOrder::Class::ARBITRARY :
          positions.back() - positions.front() + 1 == (int)positions.size() ? MergeOrder::Class::CONTIGUOUS :
          MergeOrder::Class::MONOTONE;
      EXPECT_EQ(kind, order.source(source).kind);
      if (kind == MergeOrder::Class::CONTIGUOUS) {
        EXPECT_TRUE(order.source(source).destinations.empty());
      }
    }
  } while (std::ranges::next_permutation(expected).found);
  auto keys = std::make_shared<IndexSortSpec>();
  keys->keys.push_back({"ts_i"});
  inputs[0].eligibility = {0, 0, false};
  inputs[1].eligibility = {1, 1, false};
  inputs[2].eligibility = {0, 0, true};
  MergeReservations noCommonPrefixRam(budget);
  MergeOrder noCommonPrefix(inputs, keys, noCommonPrefixRam);
  ASSERT_TRUE(noCommonPrefix.evidence());
  EXPECT_EQ(0u, noCommonPrefix.evidence()->prefix);
  EXPECT_EQ(0u, noCommonPrefix.evidence()->populated);
  EXPECT_TRUE(noCommonPrefix.evidence()->survivingChildren);
  for (int ordinal : {0, 2}) {
    int maxDoc = inputs[ordinal].core->rootReader().maxDoc();
    inputs[ordinal].live = std::make_shared<LiveDocs>(std::make_unique<uint64_t[]>(1), maxDoc, 0, liveDocsMemory.sparseRoots);
  }
  MergeReservations onlyMiddleRam(budget);
  MergeOrder onlyMiddle(inputs, keys, onlyMiddleRam);
  ASSERT_TRUE(onlyMiddle.evidence());
  EXPECT_EQ(1u, onlyMiddle.evidence()->prefix);
  EXPECT_EQ(1u, onlyMiddle.evidence()->populated);
  EXPECT_FALSE(onlyMiddle.evidence()->survivingChildren);
  auto live = onlyMiddle.rows();
  EXPECT_EQ(2u, live.size());
  EXPECT_EQ(b, live.next());
  EXPECT_EQ(b + 1, live.next());
}

TEST_F(IndexSortTest, fullTiesAtAScratchRunBoundaryUseThePhysicalLocal) {
  RestartCollection fs;
  const auto& temp = fs.helper->getIndexWriter()->dir.privateTemps;
  std::array<IndexSortKey, 1> keys{};
  constexpr int chunk = 32;
  for (int rows : {chunk - 1, chunk, chunk + 1}) {
    ScratchBytes file(temp, 0, 128);
    SortedKeyRuns runs(keys);
    int oldLocal = rows;
    runs.build(rows, chunk, &file, [&](auto& tuple) {
      tuple[0] = {1, 7};
      return --oldLocal;
    });
    file.finish();
    EXPECT_EQ((size_t)(1 + (rows - 1) / chunk), runs.chunks());
    runs.openRanges(64);
    for (int expected = 0; expected < rows; ++expected) {
      int32_t local;
      runs.next(local, {});
      ASSERT_EQ(expected, local);
    }
  }
}

// The competing rows are identified by original physical source and local.
TEST_F(IndexSortTest, sortedChunksPreservePhysicalIdentityAndBothLookups) {
  constexpr int middle = 512;
  for (bool mixed : {false, true}) {
    RestartCollection fs;
    auto& h = *fs.helper;
    setSchema(h, R"({"index_sort":{"keys":[{"field":"n_i"},{"field":"tag_s"},{"field":"a_i"},{"field":"b_i"}]}})");
    auto doc = [](std::string id, const char* term, int a = 1, int b = 9, int n = 0) {
      return flatdoc("id",id,"n_i",n,"tag_s",term,"a_i",a,"b_i",b);
    };
    for (int source = 0; source < (mixed ? 2 : 1); ++source) {
      auto prefix = std::to_string(source) + "-";
      std::vector<Doc> batch{doc(prefix+"high", source ? "y" : "z")};
      for (int i = 1; i <= middle; ++i) batch.push_back(doc(prefix+std::to_string(i), "m"));
      batch.push_back(doc(prefix+"low", source ? "c" : "a"));
      if (source == 1) {
        batch.push_back(doc("B-l","l"));
        batch.push_back(doc("B-m","m",-1));
      }
      ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
    }
    if (mixed) {
      ASSERT_TRUE(h.indexAll({doc("C-b","b"),doc("C-m","m",1,8),doc("C-z","z"),doc("C-last","a",1,9,1)}, UpdateMessage::COMMIT).success);
    }
    ASSERT_TRUE(h.deleteById("0-64", UpdateMessage::COMMIT).success);
    auto w = h.getIndexWriter();
    auto reader = w->snapshots.readers.getReader();
    auto spec = w->getSchema()->indexSort;
    std::vector<MergeInput> inputs;
    for (const auto& seg : reader->segments())
      inputs.emplace_back(seg.segmentCoreShared(), seg.liveDocsShared(), seg.segInfo.sort,
                          IndexSortEligibility{.prefix = 4, .populated = 15});
    ASSERT_EQ(mixed ? 3u : 1u, inputs.size());
    if (mixed) { ASSERT_TRUE(inputs[2].achieved); }
    auto row = MergeOrder::pack;
    std::vector<uint64_t> expected{row(0, middle+1)};
    if (mixed) expected.insert(expected.end(), {row(2,0), row(1,middle+1), row(1,middle+2), row(1,middle+3), row(2,1)});
    for (int i = 1; i <= middle; ++i) if (i != 64) expected.push_back(row(0,i));
    if (mixed) {
      for (int i = 1; i <= middle; ++i) expected.push_back(row(1,i));
      expected.push_back(row(1,0));
    }
    expected.push_back(row(0,0));
    if (mixed) expected.insert(expected.end(), {row(2,2), row(2,3)});

    IndexRamBudget budget(0);
    int64_t residentPeak = 0;
    bool failAfterSeal = false;
    MergeOrder::RunStats stats{};
    Signal::listen("mergeKeyRunsReady", [&](void*, void* value, void*) -> void* {
      stats = *(const MergeOrder::RunStats*)value;
      if (!residentPeak) residentPeak = budget.reservedBytes();
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void*, void* count, void*) -> void* {
      if (failAfterSeal) *(size_t*)count = 0;
      return nullptr;
    });
    int spilledFd = -1;
    Signal::listen("scratchWrite", [&](void* fd, void*, void*) -> void* { spilledFd = *(int*)fd; return nullptr; });
    auto remove = scope_guard([] { Signal::unlisten("mergeKeyRunsReady"); Signal::unlisten("scratchWrite"); Signal::unlisten("scratchRead"); });
    auto& temps = w->dir.privateTemps;
    TestReadScope reads;
    size_t forwardRows = middle + 1 + (mixed ? middle + 4 : 0);
    for (int attempt = 0; attempt < (mixed ? 5 : 6); ++attempt) {
      spilledFd = -1;
      if (attempt) budget.setTotalBytes(residentPeak + (attempt == 1 ? 1 : mixed ? -(middle * 41 + 1) : -1));
      if (attempt == 5) {
        int64_t tight = 331 + 27*41 + 19*(int64_t)SortedKeyRuns::rangeBytes();
        budget.setTotalBytes(residentPeak - (int64_t)forwardRows * 41 + tight);
      }
      bool disk = attempt >= 2;
      failAfterSeal = attempt == 4;
      {
        MergeReservations orderRam(budget);
        MergeOrder order(inputs, spec, orderRam);
        if (attempt == 3) {
          EXPECT_THROW(order.sort(inputs,spec->keys,{}), ResourceExhaustedError);
        } else if (failAfterSeal) {
          EXPECT_THROW(order.sort(inputs,spec->keys,temps), FileIOException);
        } else {
          order.sort(inputs,spec->keys,temps);
          EXPECT_EQ(disk, stats.spillBytes != 0);
          if (attempt == 5) { EXPECT_EQ(27, stats.chunkRows); }
          EXPECT_EQ(disk ? forwardRows * 37u : 0u, stats.spillBytes);
          if (disk) { EXPECT_GT(stats.chunks, mixed ? 2u : 1u); }
          EXPECT_EQ(mixed, order.sequenceBytes() != 0);
          EXPECT_EQ((int64_t)(4 * forwardRows + order.sequenceBytes()), budget.reservedBytes());
          order.prepareLookup();
          auto replay = order.rows();
          ASSERT_EQ(expected.size(), replay.size());
          for (size_t i = 0; i < expected.size(); ++i) {
            ASSERT_EQ(expected[i], replay.next()) << i;
            ASSERT_EQ((int32_t)i, order.mapLocal(MergeOrder::sourceOf(expected[i]), MergeOrder::localOf(expected[i])));
          }
          order.releaseReplay();
          EXPECT_EQ(-1, order.mapLocal(0,64));
          EXPECT_EQ(0, order.mapLocal(0,middle+1));
        }
      }
      EXPECT_EQ(0, budget.reservedBytes());
      if (spilledFd >= 0) { EXPECT_EQ(-1, fcntl(spilledFd,F_GETFD)); EXPECT_EQ(EBADF, errno); }
      EXPECT_TRUE(std::filesystem::is_empty(temps));
    }
  }
}

TEST_F(IndexSortTest, invertedExtentDoesNotReserveATapeForADisjointCertifiedSource) {
  auto h = collection("mixed_budget", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","hi","ts_i",201), flatdoc("id","lo","ts_i",200)}, UpdateMessage::COMMIT).success);
  auto w = h->getIndexWriter();
  constexpr int count = 1 << 17;
  auto& inverter = w->obtainInverter();
  auto& key = inverter.getIndexHandler("ts_i");
  for (int i = 0; i < count; ++i) {
    inverter.startDoc();
    key.index(inverter, (int64_t)i * 100 / count);
    inverter.finishDoc();
  }
  w->releaseInverter(inverter, true);
  CollectionHelper::UpdateBuilder commit;
  ASSERT_TRUE(h->submit(commit.commit(true)).success);
  auto reader = w->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  auto keys = w->getSchema()->indexSort;
  std::vector<MergeInput> inputs;
  for (auto& seg : reader->segments())
    inputs.emplace_back(seg.segmentCoreShared(), nullptr, seg.segInfo.sort, IndexSortEligibility{1,1,false});
  ASSERT_TRUE(inputs[1].achieved);
  IndexRamBudget budget(count / 8 - 1);
  MergeReservations orderRam(budget);
  MergeOrder order(inputs, keys, orderRam);
  TestReadScope reads;
  order.sort(inputs, keys->keys, {});
  EXPECT_EQ(0u, order.sequenceBytes());
  EXPECT_EQ(0, order.source(1).base);
  EXPECT_EQ(count, order.source(0).base);
  EXPECT_EQ((std::vector<int32_t>{1,0}), order.source(0).permutation);
}

TEST_F(IndexSortTest, invertedPlacementWaitsForCapacityOrForANewLimit) {
  for (bool hard : {false, true}) {
    RestartCollection fs;
    auto& h = *fs.helper;
    auto w = h.getIndexWriter();
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    ASSERT_TRUE(h.indexAll({flatdoc("id","two","ts_i",2), flatdoc("id","one","ts_i",1)},
                           UpdateMessage::COMMIT).success);
    w->testDrain();
    auto& budget = h.getNode().getIndexRamBudget();
    budget.setTotalBytes(32 << 20);
    std::optional<IndexRamBudget::Guard> other;
    int attempts = 0;
    Signal::listen("indexSortOrder", [&](void*,void*,void*) -> void* {
      if (++attempts == 1) {
        if (hard) budget.setTotalBytes(7);
        else other = budget.tryAcquireGuard(budget.totalBytes() - budget.reservedBytes() - 7);
      }
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("indexSortOrder"); });
    SignalGate parked("scratchRetryParked", 0, 0, w.get()), published("manifestDurable", 0, 0, w.get());
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(999);
    if (hard) { ASSERT_TRUE(parked.wait()); }
    w->testDrain();
    EXPECT_EQ(1, attempts);
    if (hard) budget.setTotalBytes(32 << 20);
    else {
      ASSERT_TRUE(other);
      EXPECT_GE(budget.pendingMergeDemandBytes(), 8);
      other.reset();
    }
    ASSERT_TRUE(published.wait());
    w->testDrain();
    EXPECT_EQ(2, attempts);
    EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
    IndexWriter::sortPassIdleMs = -1;
  }
}

TEST_F(IndexSortTest, parkedWritersClaimACompleteLaneAndBothPublish) {
  IvfTestGuard train;
  LuxirNode node;
  CollectionHelper a(node, "claim_a"), b(node, "claim_b");
  for (auto* h : {&a, &b}) {
    setSchema(*h, R"({"fields":{"v":{"type":"vector","dims":8,"metric":"l2","ann":{"codec":"rabitq","nlist":1}}},"index_sort":{"keys":[{"field":"ts_i"}]}})");
    ASSERT_TRUE(h->indexAll({flatdoc("id","two","ts_i",2,"v",std::vector<float>(8, 2.0f)),
                             flatdoc("id","one","ts_i",1,"v",std::vector<float>(8, 1.0f))},
                            UpdateMessage::COMMIT).success);
    h->commit({"vec.v"});
    h->getIndexWriter()->testDrain();
  }
  auto& budget = node.getIndexRamBudget();
  budget.setTotalBytes(2 << 20);
  auto holder = budget.tryAcquireGuard(budget.totalBytes() - budget.reservedBytes() - (128 << 10));
  ASSERT_TRUE(holder);
  std::atomic<int64_t> required = 0;
  Signal::listen("mergeSerialLane", [&](void* pool, void*, void* minimum) -> void* {
    if (pool == &budget) required = *(int64_t*)minimum;
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeSerialLane"); });
  SignalGate handoff("mergeOverlayMinimum", 1, 0, &budget);
  SignalGate denied("postingWorkspaceDenied"), published("manifestDurable");
  IndexWriter::sortPassIdleMs = 0;
  for (auto* h : {&a, &b}) h->getIndexWriter()->setMergeFactor(999);
  ASSERT_TRUE(denied.wait(2));
  for (auto* h : {&a, &b}) h->getIndexWriter()->testDrain();
  ASSERT_GT(required.load(), 128 << 10);
  budget.setTotalBytes(required.load());
  holder.reset();
  ASSERT_TRUE(handoff.wait());
  EXPECT_GE(budget.reservedBytes(), required.load());
  EXPECT_FALSE(budget.tryAcquireGuard(1));
  handoff.open();
  ASSERT_TRUE(published.wait(2));
  for (auto* h : {&a, &b}) {
    h->getIndexWriter()->testDrain();
    EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(*h));
    auto manifest = readDurableIndexInfo(h->getIndexWriter()->dir);
    ASSERT_EQ(1u, manifest->segments.size());
    ASSERT_EQ(1u, manifest->segments.front().overlays.size());
    EXPECT_EQ("vec.v", manifest->segments.front().overlays.front().name);
  }
  EXPECT_EQ(2u, denied.calls().size());
  EXPECT_EQ(0, budget.pendingMergeDemandBytes());
}

TEST_F(IndexSortTest, refinePostingBoundAgainstTheWholeSerialReservation) {
  RestartCollection fs;
  auto& h = *fs.helper;
  auto w = h.getIndexWriter();
  setSchema(h, R"({"fields":{"ka":{"type":"int","column":true,"index":"none","stored":false},
                                "body":{"type":"text","stored":false}},
                   "index_sort":{"keys":[{"field":"ka"}]}})");
  auto& inv = w->obtainInverter();
  auto& key = inv.getIndexHandler("ka");
  auto& text = inv.getIndexHandler("body");
  for (int i = 16383; i >= 0; --i) {
    inv.startDoc();
    key.index(inv, (int64_t)i);
    text.index(inv, std::format("t{} t{}", i % 128, (i + 1) % 128));
    inv.finishDoc();
  }
  w->releaseInverter(inv, true);
  h.commit();
  w->testDrain();
  auto& budget = h.getNode().getIndexRamBudget();
  Signal::listen("mergeHeaderLane", [&](void* pool, void* bytes, void*) -> void* {
    if (pool == &budget) budget.setTotalBytes(*(int64_t*)bytes - 1);
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeHeaderLane"); });
  SignalGate walks("mergePostingPriceWalk", 0, 0, &w->dir);
  CollectionHelper::UpdateBuilder force;
  auto result = h.submit(force.commit(true, 1));
  ASSERT_TRUE(result.success) << result.error_message;
  EXPECT_EQ(1u, walks.calls().size());
  EXPECT_EQ(std::vector<std::string>{"ka"}, recordedSorts(h));
}

TEST_F(IndexSortTest, capturedSourceMapPricesTheDestinationRunsBeforeSwap) {
  for (bool sorted : {false, true}) {
    SCOPED_TRACE(sorted);
    RestartCollection fs;
    auto& h = *fs.helper;
    auto w = h.getIndexWriter();
    setSchema(h, R"({"stored_resources":{"_source_":{"min_file_bytes":0}}})");
    if (sorted) setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    for (int parity : {0,1}) {
      CollectionHelper::UpdateBuilder input;
      for (int i = parity; i < 128; i += 2) input.add(flatdoc("id",std::to_string(i),"ts_i",i));
      ASSERT_TRUE(h.submit(input.commit(true)).success);
    }
    auto& budget = h.getNode().getIndexRamBudget();
    auto cap = budget.totalBytes();
    int64_t minimum = 0;
    Signal::listen("mergeSourceMapMinimum", [&](void* pool, void* bytes, void* pieces) -> void* {
      if (pool == &budget) {
        minimum = *(int64_t*)bytes;
        EXPECT_EQ(sorted ? 128u : 2u, *(size_t*)pieces);
        if (sorted) budget.setTotalBytes(minimum - 1);
      }
      return nullptr;
    });
    auto stop = scope_guard([&] { Signal::unlisten("mergeSourceMapMinimum"); budget.setTotalBytes(cap); });
    CollectionHelper::UpdateBuilder force;
    auto result = h.submit(force.commit(true, 1));
    EXPECT_GT(minimum, 0);
    EXPECT_EQ(!sorted, result.success);
    if (sorted) {
      EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, result.error_kind);
      EXPECT_EQ("merge_source_map_budget", result.error_code);
      EXPECT_NE(std::string::npos, result.error_message.find(std::to_string(minimum) + " bytes"));
    }
    auto info = readDurableIndexInfo(w->dir);
    ASSERT_EQ(sorted ? 2u : 1u, info->segments.size());
    if (sorted) { EXPECT_EQ(1u, info->segments[0].seg_id); EXPECT_EQ(2u, info->segments[1].seg_id); }
  }
}

TEST_F(IndexSortTest, ordinaryCompactionChargesOnlyOneSourceMapWireView) {
  RestartCollection fs;
  auto& h = *fs.helper;
  auto w = h.getIndexWriter();
  setSchema(h, R"({"stored_resources":{"_source_":{"min_file_bytes":0}}})");
  // Three times the combined wire size must also admit the ordinary field lane.
  constexpr int rows = 32768;
  CollectionHelper::UpdateBuilder deletes;
  for (auto prefix : {"a", "b"}) {
    CollectionHelper::UpdateBuilder input;
    for (int i = rows; i > 0; --i) {
      auto id = prefix + std::to_string(i);
      input.add(flatdoc("id",id,"ts_i",i));
      if (i != 1) deletes.remove(id);
    }
    ASSERT_TRUE(h.submit(input.commit(true)).success);
  }
  // Reversing each extent leaves one original-file run per document.
  IndexWriter::sortPassIdleMs = 0;
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  w->setMergeFactor(999);
  w->testDrain();
  setSchema(h, R"({"index_sort":{}})");
  ASSERT_TRUE(h.submit(deletes.commit(true)).success);
  auto info = readDurableIndexInfo(w->dir);
  ASSERT_EQ(2u, info->segments.size());
  int64_t wire = 0;
  for (const auto& seg : info->segments) {
    auto name = Postings::getSourceMapFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.source_gen);
    auto file = w->dir.openFile(name);
    ASSERT_TRUE(file);
    ASSERT_EQ(rows, SourceMap::read(*file, name, seg.max_doc).runs.size());
    ASSERT_EQ(1, seg.live_docs);
    wire += file->size();
  }
  auto cap = 3 * wire;
  h.getNode().getIndexRamBudget().setTotalBytes(cap);
  CollectionHelper::UpdateBuilder request;
  auto result = h.submit(request.commit(true, 1));
  ASSERT_TRUE(result.success) << result.error_message;
  EXPECT_EQ(1u, h.durableSegmentCount());
  EXPECT_EQ((std::vector<std::string>{"a1","b1"}), allIds(h));
}

TEST_F(IndexSortTest, childMinimumIncludesTheActiveOwnershipAndAllRemaps) {
  RestartCollection fs;
  auto& h = *fs.helper;
  auto w = h.getIndexWriter();
  for (auto id : {"a", "b"}) {
    CollectionHelper::UpdateBuilder input;
    nested_test::add(input, std::format(R"({{"id":"{}","parts_nested":[{{"tag_s":"x"}}]}})", id));
    nested_test::add(input, std::format(R"({{"id":"gone{}","parts_nested":[{{"tag_s":"y"}}]}})", id));
    ASSERT_TRUE(h.submit(input.commit(true)).success);
  }
  ASSERT_TRUE(h.deleteByIds({"gonea","goneb"}, UpdateMessage::COMMIT).success);
  w->testDrain();
  auto& budget = h.getNode().getIndexRamBudget();
  int plans = 0;
  Signal::listen("mergeChildMinimum", [&](void* pool, void* bytes, void*) -> void* {
    if (pool == &budget && ++plans == 1) budget.setTotalBytes(*(int64_t*)bytes - 1);
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("mergeChildMinimum"); });
  SignalGate parked("scratchRetryParked", 0, 0, w.get()), published("manifestDurable", 0, 0, w.get());
  w->setMergeFactor(2);
  ASSERT_TRUE(parked.wait());
  w->testDrain();
  EXPECT_EQ(1, plans);
  budget.setTotalBytes(32 << 20);
  ASSERT_TRUE(published.wait());
  w->testDrain();
  EXPECT_EQ(2, plans);
  ASSERT_EQ(1u, readDurableIndexInfo(w->dir)->segments.size());
}

TEST_F(IndexSortTest, forceReportsResidentRunRefusalOnRam) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper h(node, "resident_force");
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  std::vector<Doc> docs;
  for (int i = 4096; i; --i) docs.push_back(flatdoc("id",std::to_string(i),"ts_i",i));
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT, true).success);
  h.getIndexWriter()->testDrain();
  node.getIndexRamBudget().setTotalBytes(48000);
  CollectionHelper::UpdateBuilder req;
  auto result = h.submit(req.commit(true, 1));
  EXPECT_FALSE(result.success);
  EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, result.error_kind);
  EXPECT_EQ("index_sort_order_budget", result.error_code);
  EXPECT_NE(std::string::npos, result.error_message.find("RAM-only storage"));
  EXPECT_NE(std::string::npos, result.error_message.find("Data commit succeeded"));
}

TEST_F(IndexSortTest, reverseDisjointPlacementKeepsStableSourceOrdinals) {
  for (int count : {2, 65}) {
    auto h = collection("isort_reverse", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
    for (int source = 0; source < count; ++source) {
      int value = 100 * (count - source - 1);
      ASSERT_TRUE(h->indexAll({flatdoc("id",std::to_string(value),"ts_i",value),
                               flatdoc("id",std::to_string(value+1),"ts_i",value+1)}, UpdateMessage::COMMIT).success);
    }
    int plans = 0;
    Signal::listen("mergeOrderBuilt", [&](void* value, void*, void*) -> void* {
      const auto& order = *(const MergeOrder*)value;
      ++plans;
      EXPECT_EQ((size_t)count, order.pieces().size());
      for (size_t i = 0; i < order.pieces().size(); ++i) {
        EXPECT_FALSE(order.pieces()[i].interleaved);
        auto ordinal = order.pieces()[i].index;
        EXPECT_EQ((uint32_t)count - 1 - i, ordinal);
        EXPECT_EQ(MergeOrder::Class::CONTIGUOUS, order.source(ordinal).kind);
        EXPECT_TRUE(order.source(ordinal).destinations.empty());
        EXPECT_EQ((int32_t)i * 2, order.mapLocal(ordinal, 0));
      }
      EXPECT_EQ(0u, order.sequenceBytes());
      EXPECT_EQ(0, order.peakChargedBytes());
      EXPECT_EQ(0, order.advances());
      EXPECT_EQ(0, order.inverseMapBytes());
      return nullptr;
    });
    auto remove = scope_guard([] { Signal::unlisten("mergeOrderBuilt"); });
    forceMerge(*h);
    EXPECT_EQ(1, plans);
    auto rows = idValues("isort_reverse", "ts_i");
    ASSERT_EQ((size_t)count * 2, rows.size());
    for (int i = 0; i < count * 2; ++i) {
      int value = i/2 * 100 + i%2;
      EXPECT_EQ((IdValues::value_type{std::to_string(value), value}), rows[(size_t)i]);
    }
  }
}

TEST_F(IndexSortTest, liveDescendingEndpointsProveExtentsAcrossMissingRows) {
  auto h = collection("isort_edges", R"("index_sort":{"keys":[{"field":"ts_i","order":"desc","missing":"first"}]})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","goneA"),flatdoc("id","a","ts_i",5),flatdoc("id","x","ts_i",3)},
                          UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->indexAll({flatdoc("id","missing"),flatdoc("id","high","ts_i",7),flatdoc("id","goneB","ts_i",1)},
                          UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteByIds({"goneA","goneB"}, UpdateMessage::COMMIT).success);
  int proofs = 0;
  Signal::listen("mergeExtentsPlaced", [&](void* value, void*, void*) -> void* {
    auto& order = *(const MergeOrder*)value;
    ++proofs;
    EXPECT_TRUE(std::ranges::none_of(order.pieces(), &MergeOrder::Piece::interleaved));
    EXPECT_TRUE(std::ranges::equal(order.pieces(), std::array<uint32_t,2>{1,0}, {}, &MergeOrder::Piece::index));
    EXPECT_EQ(0, order.rankDirectoryBytes());
    EXPECT_EQ(0, order.advances());
    EXPECT_EQ(0u, order.sequenceBytes());
    return nullptr;
  });
  Signal::listen("mergeOrderBuilt", [](void* value, void*, void*) -> void* {
    auto& order = *(const MergeOrder*)value;
    EXPECT_EQ(8, order.rankDirectoryBytes());
    EXPECT_EQ(0, order.inverseMapBytes());
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergeExtentsPlaced"); Signal::unlisten("mergeOrderBuilt"); });
  forceMerge(*h);
  EXPECT_EQ(1, proofs);
  std::vector<std::string> ids;
  for (const auto& row : indexOrder("isort_edges", R"(["id"])")) ids.push_back(row["id"].get<std::string>());
  EXPECT_EQ((std::vector<std::string>{"missing","high","a","x"}), ids);
}

TEST_F(IndexSortTest, interleaveComparesSelectedBytesAcrossDictionaries) {
  auto h = collection("isort_terms", R"("index_sort":{"keys":[{"field":"key_i"},{"field":"tags_sa"}]})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","a","key_i",1,"tags_sa",std::vector<std::string>{"z","c"}),
                           flatdoc("id","b","key_i",1), flatdoc("id","c","key_i",2,"tags_sa",std::vector<std::string>{"bb","a"})},
                          UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->indexAll({flatdoc("id","d","key_i",1,"tags_sa",std::vector<std::string>{"q","b"}),
                           flatdoc("id","e","key_i",1,"tags_sa","c"), flatdoc("id","f","key_i",2)},
                          UpdateMessage::COMMIT).success);
  int plans = 0;
  Signal::listen("mergeOrderBuilt", [&](void* value, void*, void*) -> void* {
    const auto& order = *(const MergeOrder*)value;
    ++plans;
    EXPECT_EQ(6, order.advances());
    EXPECT_EQ(5, order.ordinalSteps());
    EXPECT_GT(order.sequenceBytes(), 0u);
    for (uint32_t s : {0, 1}) {
      EXPECT_TRUE(order.source(s).permutation.empty());
      EXPECT_EQ(MergeOrder::Class::MONOTONE, order.source(s).kind);
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergeOrderBuilt"); });
  forceMerge(*h);
  EXPECT_EQ(1, plans);
  EXPECT_EQ((IdValues{{"d",1},{"a",1},{"e",1},{"b",1},{"c",2},{"f",2}}), idValues("isort_terms", "key_i"));
}

TEST_F(IndexSortTest, descendingStringHeadsSeekSelectedBlocksInEachDictionary) {
  auto h = collection("isort_ord_blocks", R"("index_sort":{"keys":[{"field":"tags_sa","order":"desc"}]})");
  std::string prefix(160, 'x');
  auto high = [&](const char* id, const char* top) {
    std::vector<std::string> tags{prefix + top};
    for (int i = 0; i < 96; ++i) tags.push_back(prefix + "p" + id + std::to_string(i));
    return flatdoc("id", id, "tags_sa", tags);
  };
  auto low = [&](const char* id, const char* top) {
    return flatdoc("id", id, "tags_sa", std::vector<std::string>{prefix + "a", prefix + top});
  };
  ASSERT_TRUE(h->indexAll({high("A", "zz"), low("D", "gg")}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->indexAll({high("B", "yy"), low("C", "kk")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ((std::vector<std::string>{"tags_sa:desc","tags_sa:desc"}), recordedSorts(*h));
  forceMerge(*h);
  std::vector<std::string> ids;
  for (const auto& doc : indexOrder("isort_ord_blocks", R"(["id"])")) ids.push_back(doc["id"].get<std::string>());
  EXPECT_EQ((std::vector<std::string>{"A","B","C","D"}), ids);
}

TEST_F(IndexSortTest, equalPointsRegroupOnlyWithinAnArbitrarySource) {
  auto h = collection("isort_points", "");
  setSchema(*h, R"({"templates":{"_pp":{"type":"int","index":"none","multi":"array"}},
    "index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","two","ts_i",2,"v_pp",vec_i(-1,7)),
                           flatdoc("id","six","ts_i",6,"v_pp",vec_i(7,8))}, UpdateMessage::COMMIT).success);
  setSchema(*h, R"({"fields":{"v_pp":{"type":"int","index":"range","multi":"array"}},
    "index_sort":{"keys":[{"field":"ts_i"}]}})");
  std::vector<int64_t> values(514, 7); // Equal across a leaf boundary.
  values.insert(values.end(), 1024, INT64_MAX);
  ASSERT_TRUE(h->indexAll({flatdoc("id","five","ts_i",5,"v_pp",values),
                           flatdoc("id","gone","ts_i",0,"v_pp",vec_i(7)),
                           flatdoc("id","one","ts_i",1,"v_pp",vec_i(7,9)),
                           flatdoc("id","three","ts_i",3,"v_pp",vec_i(7,7))}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->indexAll({flatdoc("id","zero","ts_i",0,"v_pp",vec_i(7)),
                           flatdoc("id","four","ts_i",4,"v_pp",vec_i(7))}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteById("gone", UpdateMessage::COMMIT).success);
  std::vector<std::array<int64_t, 3>> runs;
  Signal::listen("mergePointRun", [&](void* field, void* ordinal, void* work) -> void* {
    if (*(std::string_view*)field == "v_pp") {
      EXPECT_EQ((int)runs.size(), *(int*)ordinal);
      runs.push_back(*(std::array<int64_t, 3>*)work);
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergePointRun"); });
  forceMerge(*h);
  ASSERT_EQ(3u, runs.size());
  EXPECT_EQ((std::array<int64_t, 3>{0,0,4}), runs[0]); // Column-only synthesis.
  EXPECT_EQ(4, runs[1][0]); // Each physical leaf decoded once.
  EXPECT_LE(runs[1][1], 1024); // Largest equal group, even with duplicates.
  EXPECT_EQ((std::array<int64_t, 3>{1,0,0}), runs[2]); // Direct mapped stream.
  EXPECT_EQ((IdValues{{"zero",0},{"one",1},{"two",2},{"three",3},{"four",4},{"five",5},{"six",6}}),
            idValues("isort_points", "ts_i"));

  TestReadScope scope;
  auto reader = h->getIndexWriter()->snapshots.readers.getReader();
  auto& root = reader->segments().front().postingsReader();
  auto field = root.fieldInfo("v_pp");
  ASSERT_TRUE(field && field->points());
  std::vector<PointsReader::Point> expected{{-1,2},{7,0},{7,1},{7,2},{7,3},{7,3},{7,4}};
  expected.insert(expected.end(), 514, {7,5});
  expected.insert(expected.end(), {{7,6},{8,6},{9,1}});
  expected.insert(expected.end(), 1024, {INT64_MAX,5});
  EXPECT_EQ(expected, PointsReader(root, *field).readAll());
}

TEST_F(IndexSortTest, deletedEqualPointsDoNotSizeTheMappedGroup) {
  auto h = collection("isort_deadpoints", "");
  setSchema(*h, R"({"fields":{"v":{"type":"int","multi":"array","index":"range"}},
                    "index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_TRUE(h->indexAll({flatdoc("id","later","ts_i",2,"v",vec_i(7)),
                           flatdoc("id","first","ts_i",1,"v",vec_i(7)),
                           flatdoc("id","gone","ts_i",3,"v",std::vector<int64_t>(65536, 7))},
                          UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteById("gone", UpdateMessage::COMMIT).success);
  int64_t slots = -1;
  Signal::listen("mergePointRun", [&](void* field, void*, void* work) -> void* {
    if (*(std::string_view*)field == "v") slots = (*(std::array<int64_t,3>*)work)[1];
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergePointRun"); });
  forceMerge(*h);
  EXPECT_GE(slots, 0);
  EXPECT_LE(slots, 2);
  EXPECT_EQ((IdValues{{"first",1},{"later",2}}), idValues("isort_deadpoints","ts_i"));
  TestReadScope scope;
  auto reader = h->getIndexWriter()->snapshots.readers.getReader();
  auto& root = reader->segments().front().postingsReader();
  EXPECT_EQ((std::vector<PointsReader::Point>{{7,0},{7,1}}), PointsReader(root, *root.fieldInfo("v")).readAll());
}

TEST_F(IndexSortTest, mixedRunsKeepSeparateExtentsAndOnlyPermuteTheInvertedSource) {
  auto h = collection("isort_mixed_runs", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
  for (const auto& [label, values] : std::vector<std::pair<std::string,std::vector<int>>>{
      {"a",{5}}, {"b",{1,5}}, {"c",{1,9,2}}, {"d",{80,81}}, {"e",{-12,-11}}, {"f",{7}}}) {
    std::vector<Doc> batch;
    for (int v : values) batch.push_back(flatdoc("id",label + std::to_string(v),"ts_i",v));
    ASSERT_TRUE(h->indexAll(batch, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(h->deleteById("f7", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(h->deleteById("e-12", UpdateMessage::COMMIT).success);
  Signal::listen("mergeOrderBuilt", [](void* value, void*, void*) -> void* {
    const auto& order = *(const MergeOrder*)value;
    EXPECT_EQ(6, order.advances());
    EXPECT_EQ((std::vector<int32_t>{0,2,1}), order.source(2).permutation);
    for (uint32_t s : {0,1,3,4}) EXPECT_TRUE(order.source(s).permutation.empty());
    for (uint32_t s : {3,4}) {
      EXPECT_TRUE(order.source(s).destinations.empty());
      EXPECT_EQ(MergeOrder::Class::CONTIGUOUS, order.source(s).kind);
    }
    EXPECT_EQ(-1, order.mapLocal(4,0));
    EXPECT_EQ(0, order.mapLocal(4,1));
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergeOrderBuilt"); });
  forceMerge(*h);
  EXPECT_EQ((IdValues{{"e-11",-11},{"b1",1},{"c1",1},{"c2",2},{"a5",5},{"b5",5},
                      {"c9",9},{"d80",80},{"d81",81}}), idValues("isort_mixed_runs", "ts_i"));
}

// Sources already in key order concatenate: the permutation is the identity.
TEST_F(IndexSortTest, monotonePermutationTakesConcatenatingMerge) {
  auto helper = collection("isort_mono", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  for (int s = 0; s < 3; s++) {
    std::vector<Doc> batch;
    for (int i = 0; i < 5; i++) batch.push_back(flatdoc("id", "m" + std::to_string(s * 5 + i), "ts_i", (int64_t)(s * 5 + i)));
    ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  }
  // Without a value: last, also after the merge.
  ASSERT_TRUE(helper->index(flatdoc("id", "none"), UpdateMessage::COMMIT, true).success);
  CollectionHelper::UpdateBuilder request;
  request.commit(true, 1);
  ASSERT_TRUE(helper->submit(request).success);
  EXPECT_EQ(0, reorders);
  EXPECT_EQ(1, concatenations);
  auto docs = indexOrder("isort_mono");
  ASSERT_EQ(16u, docs.size());
  EXPECT_EQ("none", docs.back()["id"].get<std::string>());
}

TEST_F(IndexSortTest, equalKeysKeepEachMergesConcatenationOrder) {
  auto helper = collection("isort_ties", R"j("index_sort":{"keys":[{"field":"k_i"}]})j");
  auto doc = [](const char* id, int64_t key) { return flatdoc("id", id, "k_i", key); };
  ASSERT_TRUE(helper->index(doc("A5", 5), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper->indexAll({doc("B1", 1), doc("B5", 5)}, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper->indexAll({doc("C5a", 5), doc("C5b", 5), doc("C5c", 5)}, UpdateMessage::COMMIT).success);

  // Force the two smallest sources together. B has the smaller minimum,
  // but A5 precedes B5. C's segment ID precedes the new output's ID.
  CollectionHelper::UpdateBuilder first;
  ASSERT_TRUE(helper->submit(first.commit(true, 2)).success);
  ASSERT_EQ(2u, helper->durableSegmentCount());
  auto ids = [&] {
    std::vector<std::string> out;
    for (const auto& row : indexOrder("isort_ties", R"j(["id"])j")) out.push_back(row["id"].get<std::string>());
    return out;
  };
  EXPECT_EQ((std::vector<std::string>{"C5a", "C5b", "C5c", "B1", "A5", "B5"}), ids());
  forceMerge(*helper);
  EXPECT_EQ((std::vector<std::string>{"B1", "C5a", "C5b", "C5c", "A5", "B5"}), ids());
}

TEST_F(IndexSortTest, deletesDuringReorderingMergeMapThroughPermutation) {
  using namespace std::chrono_literals;
  auto helper = collection("isort_late", R"j("index_sort":{"keys":[{"field":"ts_i","order":"desc"}]})j");
  auto writer = helper->getIndexWriter();
  auto doc = [](const char* id, int64_t key, const char* payload) {
    return flatdoc("id", id, "ts_i", key, "payload_t", payload);
  };
  std::vector<Doc> first;
  std::vector<std::string> holes;
  for (int local = 0; local < 519; ++local) {
    if (local == 0) first.push_back(doc("swap", 5, "old"));
    else if (local == 510) first.push_back(doc("dropA", 4, "dead"));
    else if (local == 513) first.push_back(doc("a", 3, "first"));
    else first.push_back(doc(holes.emplace_back("hole" + std::to_string(local)).c_str(), 1, "dead"));
  }
  auto a = helper->indexAll(first, UpdateMessage::COMMIT);
  auto b = helper->indexAll({doc("dropB", 9, "dead"), doc("b", 7, "second"), doc("b3", 3, "tie")},
                            UpdateMessage::COMMIT);
  ASSERT_TRUE(a.success && b.success);
  ASSERT_TRUE(helper->deleteByIds(holes, UpdateMessage::COMMIT).success);
  auto before = writer->snapshots.readers.getReader();
  ASSERT_EQ(2u, before->segments().size());
  ASSERT_GT(before->segments()[0].segInfo.live_gen, 0u);
  ASSERT_EQ(0u, before->segments()[1].segInfo.live_gen);

  Signal::listen("mergeOrderBuilt", [](void* p, void*, void*) -> void* {
    const auto& order = *(MergeOrder*)p;
    for (int hole : {63, 64, 511, 512, 518}) EXPECT_EQ(-1, order.mapLocal(0, hole));
    EXPECT_EQ(2, order.mapLocal(0, 0));
    EXPECT_EQ(3, order.mapLocal(0, 510));
    EXPECT_EQ(4, order.mapLocal(0, 513));
    EXPECT_EQ(0, order.mapLocal(1, 0));
    return nullptr;
  });
  auto removeMap = scope_guard([] { Signal::unlisten("mergeOrderBuilt"); });
  std::promise<void> atDiff[2];
  std::latch resume[]{std::latch(1), std::latch(1)};
  std::vector<std::pair<uint64_t, int>> diffs;
  Signal::listen("mergeLiveDocsDiff", [&](void* output, void*, void*) -> void* {
    size_t i = diffs.size();
    auto& seg = *(SegInfo*)output;
    diffs.emplace_back(seg.liveGen, seg.liveDocs);
    if (i < 2) {
      atDiff[i].set_value();
      resume[i].wait();
    }
    return nullptr;
  });
  std::future<IndexResult> merge, update;
  size_t released = 0;
  auto releaseNext = [&] { resume[released++].count_down(); };
  auto cleanup = scope_guard([&] {
    while (released < 2) releaseNext();
    if (update.valid()) update.wait();
    if (merge.valid()) merge.wait();
    writer->updateGraph->wait_for_all();
    Signal::unlisten("mergeLiveDocsDiff");
  });
  merge = std::async(std::launch::async, [&] {
    CollectionHelper::UpdateBuilder request;
    return helper->submit(request.commit(true, 1));
  });
  ASSERT_EQ(std::future_status::ready, atDiff[0].get_future().wait_for(10s));
  update = std::async(std::launch::async, [&] { return helper->deleteById("dropA", UpdateMessage::COMMIT); });
  ASSERT_EQ(std::future_status::ready, update.wait_for(10s));
  ASSERT_TRUE(update.get().success);
  releaseNext();

  ASSERT_EQ(std::future_status::ready, atDiff[1].get_future().wait_for(10s));
  update = std::async(std::launch::async, [&] {
    CollectionHelper::UpdateBuilder request;
    return helper->submit(request.add(doc("swap", 11, "replacement")).overwrite().remove("dropB").commit());
  });
  ASSERT_EQ(std::future_status::ready, update.wait_for(10s));
  auto replacement = update.get();
  ASSERT_TRUE(replacement.success);
  releaseNext();
  ASSERT_TRUE(merge.get().success);
  EXPECT_EQ(1, reorders);
  EXPECT_EQ((std::vector<std::pair<uint64_t, int>>{{0, 6}, {1, 5}, {2, 3}}), diffs);

  auto req = localReq(helper->getSearchEngine());
  req->collection("isort_late").topDocs("q").allQuery().fields({"id", "payload_t", "_version_"});
  req->execute();
  auto rows = req->getDocs();
  ASSERT_EQ(4u, rows.size());
  auto expect = [&](const char* id, const char* payload, uint64_t version) {
    EXPECT_CONTAINS_DOC(rows, flatdoc("id", id, "payload_t", payload, "_version_", (int64_t)version));
  };
  expect("a", "first", a.updateVersion);
  expect("b", "second", b.updateVersion);
  expect("b3", "tie", b.updateVersion);
  expect("swap", "replacement", replacement.updateVersion);
}

// Exercise phrase, slop and scored requests against a second physical order.
TEST_F(IndexSortTest, reorderingPreservesPhraseMatchesAndScores) {
  auto plain = collection("isort_wplain", "");
  auto sorted = collection("isort_wsorted", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  int next = 0;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> batch;
    for (int i = 0; i < 40; i++, next++) {
      // About 200 tokens, nine in ten of them w0.
      std::string body;
      for (int t = 0; t < 200; t++) body += rng.rint(10) == 0 ? word(rng, 6) + " " : "w0 ";
      batch.push_back(flatdoc("id", "d" + std::to_string(next), "seq_i", (int64_t)next,
                              "ts_i", (int64_t)rng.rint(50), "body_t", body));
    }
    for (auto* helper : {plain.get(), sorted.get()}) ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  }
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  expectKeyOrder(indexOrder("isort_wsorted"), "ts_i", false);
  expectSame("isort_wplain", "isort_wsorted", {
      {R"j({"query":"body_t:\"w0 w1\"","limit":-1,"count_limit":-1,"fields":["id"]})j", true},
      {R"j({"query":"body_t:\"w2 w0 w0 w3\"~4","limit":-1,"count_limit":-1,"fields":["id"]})j", true},
      {R"j({"query":"body_t:\"w0 w0 w0 w0 w0 w0 w0 w0 w0 w0\"","limit":-1,"count_limit":-1,"fields":["id"]})j", true},
      {R"j({"query":"body_t:w0 body_t:w4","sort":["score desc","seq_i"],"limit":-1,"get_scores":true,"fields":["id"]})j", false},
  });
}

static int commonFrequency(int key) { return key == 3 ? 2048 : 1 + key % 5; }

static void checkCommonPostings(CollectionHelper& h, int count) {
  TestReadScope reads;
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& source = reader->segments().front().postingsReader();
  MemPool pool;
  TermsEnum ids(pool, source, *source.fieldInfo("id"));
  std::vector<std::string> external(count);
  while (ids.nextTerm()) {
    DocsOnlyEnum docs(ids);
    int dest = docs.nextDoc();
    ASSERT_GE(dest, 0);
    ASSERT_LT(dest, count);
    external[dest] = (std::string_view)ids.term();
    ASSERT_EQ(INT_MAX, docs.nextDoc());
  }
  TermsEnum body(pool, source, *source.fieldInfo("body_t"));
  ASSERT_TRUE(body.seekCeil("needle"));
  ASSERT_EQ("needle", (std::string_view)body.term());
  DocsPosEnum docs(body);
  PosEnum positions(docs);
  for (int key = 0; key < count; ++key) {
    ASSERT_EQ(key, docs.nextDoc());
    ASSERT_EQ("row" + std::to_string(key), external[key]);
    ASSERT_EQ(commonFrequency(key), docs.termFreq());
    positions.startPositions();
    for (int i = 0; i < commonFrequency(key); ++i)
      ASSERT_EQ(key % 3 + 2*i, positions.nextPosition()) << external[key];
    ASSERT_EQ(PosEnum::END, positions.nextPosition());
  }
  EXPECT_EQ(INT_MAX, docs.nextDoc());
  DocsPosEnum skip(body);
  PosEnum skipped(skip);
  ASSERT_EQ(0, skip.nextDoc());
  ASSERT_EQ(130, skip.advance(130));
  skipped.startPositions();
  EXPECT_EQ(130 % 3, skipped.nextPosition());
  EXPECT_FALSE(body.seekCeil("vanished") && (std::string_view)body.term() == "vanished");
}

TEST_F(IndexSortTest, mappedPostingsMergeExtentsInterleavesAndArbitraryRuns) {
  for (int shape = 0; shape < 3; ++shape) {
    SCOPED_TRACE(shape);
    RestartCollection fs;
    auto& h = *fs.helper;
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    int sources = shape == 0 ? 2 : 10;
    constexpr int rows = 136;
    for (int src = 0; src < sources; ++src) {
      std::vector<Doc> batch;
      for (int local = 0; local < rows; ++local) {
        int key = shape == 0 ? (1-src)*rows + local :
            (shape == 2 && src == 3 ? rows-1-local : local)*sources + src;
        if (shape == 2 && src == 3 && local == 7)
          batch.push_back(flatdoc("id", "trash", "ts_i", -1, "body_t", "needle vanished"));
        std::string body;
        for (int i = 0; i < key % 3; ++i) body += "pad ";
        for (int i = 0; i < commonFrequency(key); ++i) body += "needle other ";
        batch.push_back(flatdoc("id", "row"+std::to_string(key), "ts_i", key, "body_t", body));
      }
      ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
    }
    if (shape == 2) { ASSERT_TRUE(h.deleteById("trash", UpdateMessage::COMMIT).success); }
    auto& dir = h.getIndexWriter()->dir;
    Signal::listen("mergePostingPlan", [&](void* owner, void* bytes, void*) -> void* {
      if (owner == &dir) *(size_t*)bytes = 128;
      return nullptr;
    });
    auto restore = scope_guard([] { Signal::unlisten("mergePostingPlan"); });
    MergePostingStats stats;
    int competed = 0;
    Signal::listen("mergePostingStreams", [&](void* name, void* term, void* data) -> void* {
      if (((MergePostingStats*)data)->directory == &dir && *(std::string_view*)name == "body_t" && *(std::string_view*)term == "needle") {
        stats = *(MergePostingStats*)data;
        ++competed;
      }
      return nullptr;
    });
    auto remove = scope_guard([] { Signal::unlisten("mergePostingStreams"); });
    forceMerge(h);
    checkCommonPostings(h, sources*rows);
    EXPECT_EQ(shape != 0, competed);
    EXPECT_EQ(shape ? sources*rows + (shape == 2) : 0, stats.visits);
    EXPECT_EQ(shape == 2 ? rows : 0, stats.gathered);
    if (shape == 2) { EXPECT_GE(stats.ranges, (size_t)(rows / 8)); }
    else { EXPECT_EQ(0u, stats.ranges); }
    EXPECT_EQ(shape == 2 ? rows*16u : 0u, stats.descriptorBytes);
    if (shape == 2) { EXPECT_GE(stats.payloadBytes, 2048u * 4); }
    else { EXPECT_EQ(0u, stats.payloadBytes); }
  }
}

TEST_F(IndexSortTest, mixedFieldChoosesPostingTierAndRoutePerTerm) {
  RestartCollection fs;
  auto& h = *fs.helper;
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  auto schema = Schema::createDefaultSchema();
  schema->indexSort = h.collection().getSchema()->indexSort;
  schema->fieldTypeMap["txt"] = std::make_shared<TextFieldType>(
      "txt", FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::MULTI_VALUED, "whitespace");
  schema->fieldTypeMap["kw"] = std::make_shared<StrFieldType>("kw", FieldType::INDEX_DOCS);
  schema->fieldTypeMap["kwfreq"] = std::make_shared<StrFieldType>(
      "kwfreq", FieldType::INDEX_DOCS_FREQS | FieldType::COLUMN_STORED);
  schema->fieldTypeMap["freq"] = std::make_shared<TextFieldType>("freq", FieldType::INDEX_DOCS_FREQS, "whitespace");
  h.collection().setSchema(schema);
  constexpr int n = 136;
  for (int s = 0; s < 3; ++s) {
    std::vector<Doc> batch;
    for (int i = 0; i < n; ++i) {
      int k = s == 0 ? i : n + (s == 1 ? 2*i : 2*(n-1-i)+1);
      std::vector<std::string> text{s == 0 ? "extent" : "shared", "gap"};
      if (k == n + 1) {
        // A singleton delta wider than 16 bits in an arbitrary source.
        text[0].reserve(140000);
        for (int pad = 0; pad < 65536; ++pad) text[0] += " p";
      }
      auto freq = k == 13 ? "f f solo solo solo" : "f f";
      batch.push_back(flatdoc("id", std::to_string(k), "ts_i", k, "txt", text, "freq", freq, "kw", "k",
                              "kwfreq", k % 2 ? "odd" : "even"));
    }
    ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
  }
  auto& dir = h.getIndexWriter()->dir;
  size_t runBytes = 16;
  Signal::listen("mergePostingPlan", [&](void* owner, void* limit, void*) -> void* {
    if (owner == &dir) *(size_t*)limit = runBytes;
    return nullptr;
  });
  auto restoreLimit = scope_guard([] { Signal::unlisten("mergePostingPlan"); });
  {
    // One descriptor per run exceeds the maximum number of buffered heads.
    CollectionHelper::UpdateBuilder force;
    auto refusal = h.submit(force.commit(true, 1));
    EXPECT_FALSE(refusal.success);
    EXPECT_EQ("merge_run_fan_in", refusal.error_code);
    EXPECT_NE(std::string::npos, refusal.error_message.find("postings requires at least"));
    ASSERT_EQ(3u, h.durableSegmentCount());
  }
  runBytes = 128;
  {
    std::atomic<void*> sealed = nullptr;
    std::atomic<bool> failed = false;
    Signal::listen("postingDescriptorsSealed", [&](void* path, void* file, void*) -> void* {
      void* first = nullptr;
      if (path == &dir.privateTemps) sealed.compare_exchange_strong(first, file);
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void* file, void*, void*) -> void* {
      if (file && file == sealed && !failed.exchange(true)) throw FileIOException("injected posting replay failure");
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("scratchRead"); Signal::unlisten("postingDescriptorsSealed"); });
    CollectionHelper::UpdateBuilder force;
    EXPECT_FALSE(h.submit(force.commit(true, 1)).success);
    ASSERT_TRUE(failed.load());
    EXPECT_EQ(3u, h.durableSegmentCount());
    auto reader = h.getIndexWriter()->snapshots.readers.getReader();
    TestReadScope reads;
    MemPool pool;
    for (auto& leaf : reader->segments()) {
      auto& src = leaf.postingsReader();
      TermsEnum keywords(pool, src, *src.fieldInfo("kw"));
      ASSERT_TRUE(keywords.seekCeil("k"));
      ASSERT_EQ(n, keywords.docFreq());
    }
  }
  int extent = 0, interleave = 0;
  uint64_t docsBytes = 0, freqBytes = 0;
  Signal::listen("mergePostingStreams", [&](void* name, void* term, void* data) -> void* {
    auto& stats = *(MergePostingStats*)data;
    if (stats.directory != &dir) return nullptr;
    auto field = *(std::string_view*)name, value = *(std::string_view*)term;
    if (field == "txt" && value == "extent") extent += stats.extents;
    if (field == "txt" && value == "shared") interleave += !stats.extents;
    if (field == "freq" && value == "f") freqBytes = stats.descriptorBytes;
    if (field == "kw") docsBytes = stats.descriptorBytes;
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergePostingStreams"); });
  forceMerge(h);
  EXPECT_EQ(1, extent);
  EXPECT_EQ(1, interleave);
  EXPECT_EQ(n*4, docsBytes);
  EXPECT_EQ(n*8, freqBytes);
  TestReadScope reads;
  auto reader = h.getIndexWriter()->snapshots.readers.getReader();
  auto& src = reader->segments()[0].postingsReader();
  MemPool pool;
  TermsEnum ids(pool, src, *src.fieldInfo("id")), terms(pool, src, *src.fieldInfo("txt"));
  TermsEnum kw(pool, src, *src.fieldInfo("kw")), freq(pool, src, *src.fieldInfo("freq"));
  ASSERT_TRUE(kw.seekCeil("k") && freq.seekCeil("f") && terms.seekCeil("gap"));
  DocsOnlyEnum keywords(kw);
  DocsFreqEnum frequencies(freq);
  DocsPosEnum docs(terms);
  PosEnum positions(docs);
  for (int i = 0; i < 3*n; ++i) {
    auto id = std::to_string(i);
    ASSERT_TRUE(ids.seekCeil(id) && (std::string_view)ids.term() == id);
    ASSERT_EQ(i, DocsOnlyEnum(ids).nextDoc());
    ASSERT_EQ(i, keywords.nextDoc());
    ASSERT_EQ(i, frequencies.nextDoc());
    ASSERT_EQ(2, frequencies.termFreq());
    ASSERT_EQ(i, docs.nextDoc());
    positions.startPositions();
    ASSERT_EQ(i == n + 1 ? 65637 : 101, positions.nextPosition());
  }
  ASSERT_TRUE(freq.seekCeil("solo") && (std::string_view)freq.term() == "solo");
  DocsFreqEnum solo(freq);
  ASSERT_EQ(13, solo.nextDoc());
  EXPECT_EQ(3, solo.termFreq());
  EXPECT_EQ(INT_MAX, solo.nextDoc());

  auto& field = *src.fieldInfo("kwfreq");
  OrdColReader ords(src, field);
  TermsEnum values(pool, src, field);
  for (int parity = 0; parity < 2; ++parity) {
    ASSERT_TRUE(values.seekCeil(parity ? "odd" : "even"));
    DocsFreqEnum matches(values);
    for (int doc = parity; doc < 3*n; doc += 2) {
      ASSERT_EQ(doc, matches.nextDoc());
      ASSERT_EQ(1, matches.termFreq());
      ASSERT_EQ(1 + parity, ords.ordAt(doc));
    }
    EXPECT_EQ(INT_MAX, matches.nextDoc());
  }
  for (auto word : {"extent", "shared"}) {
    ASSERT_TRUE(terms.seekCeil(word));
    DocsPosEnum postings(terms);
    PosEnum pos(postings);
    int first = std::string_view(word) == "extent" ? 0 : n;
    for (int doc = first; doc < (first == 0 ? n : 3*n); ++doc) {
      ASSERT_EQ(doc, postings.nextDoc());
      pos.startPositions();
      ASSERT_EQ(0, pos.nextPosition());
    }
    EXPECT_EQ(INT_MAX, postings.nextDoc());
  }
}

TEST_F(IndexSortTest, residentPostingLimitParksUntilThePlanChanges) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.index.merge_factor = 1000;
  LuxirNode node(config);
  CollectionHelper h(node);
  setSchema(h, R"({"fields":{"body":{"type":"text","stored":false}},"index_sort":{"keys":[{"field":"ts_i"}]}})");
  auto w = h.getIndexWriter();
  auto& budget = node.getIndexRamBudget();
  auto& inv = w->obtainInverter();
  auto& id = inv.getIndexHandler("id");
  auto& key = inv.getIndexHandler("ts_i");
  auto& body = inv.getIndexHandler("body");
  constexpr int rows = 65537;
  for (int i = 0; i < rows; ++i) {
    inv.startDoc();
    id.index(inv, std::to_string(i));
    key.index(inv, rows-i);
    body.index(inv, "only");
    inv.finishDoc();
  }
  w->releaseInverter(inv, true);
  h.commit();
  w->testDrain();
  // The field fits beside the inverse alone. Its forward permutation is
  // still needed for other fields and makes this resident plan impossible.
  budget.setTotalBytes(2688 << 10);
  SignalGate attempts("mergePostingPlan", 0, 0, &w->dir), parked("scratchRetryParked", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(999);
  ASSERT_TRUE(parked.wait());
  w->testDrain();
  EXPECT_EQ(1u, attempts.calls().size());
  CollectionHelper::UpdateBuilder force;
  auto result = h.submit(force.commit(true, 1));
  EXPECT_EQ(ErrorKind::RESOURCE_EXHAUSTED, result.error_kind);
  EXPECT_EQ("merge_posting_workspace_limit", result.error_code);
  EXPECT_NE(std::string::npos, result.error_message.find("Data commit succeeded"));
  SignalGate published("manifestDurable", 0, 0, w.get());
  budget.setTotalBytes(32 << 20);
  ASSERT_TRUE(published.wait());
  w->testDrain();
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
}

TEST_F(IndexSortTest, limitChangeBetweenSelectionAndParkingCannotLoseTheWake) {
  RestartCollection fs;
  auto& h = *fs.helper;
  auto w = h.getIndexWriter();
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_TRUE(h.indexAll({flatdoc("id","two","ts_i",2), flatdoc("id","one","ts_i",1)}, UpdateMessage::COMMIT).success);
  w->testDrain();
  auto& budget = h.getNode().getIndexRamBudget();
  budget.setTotalBytes(32 << 20);
  int selections = 0, refusals = 0;
  Signal::listen("mergeSerialLane", [&](void* owner, void*, void*) -> void* {
    if (owner == &budget && !selections++) budget.setTotalBytes(128 << 10);
    return nullptr;
  });
  Signal::listen("scratchRetryParked", [&](void* owner, void*, void*) -> void* {
    if (owner == w.get()) { ++refusals; budget.setTotalBytes(32 << 20); }
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("scratchRetryParked"); Signal::unlisten("mergeSerialLane"); });
  SignalGate published("manifestDurable", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(999);
  ASSERT_TRUE(published.wait());
  w->testDrain();
  EXPECT_EQ(1, refusals);
  EXPECT_EQ(2, selections);
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
}

TEST_F(IndexSortTest, postingFieldRetriesAfterCapacityReturns) {
  RestartCollection fs;
  auto& h = *fs.helper;
  auto w = h.getIndexWriter();
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  std::vector<Doc> batch;
  for (int i = 0; i < 256; ++i)
    batch.push_back(flatdoc("id",std::to_string(i),"ts_i",255-i,"body_t","shared"));
  ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
  w->testDrain();
  auto& budget = h.getNode().getIndexRamBudget();
  budget.setTotalBytes(32 << 20);
  std::optional<IndexRamBudget::Guard> held;
  int attempts = 0;
  Signal::listen("mergePostingPlan", [&](void* owner, void*, void*) -> void* {
    if (owner == &w->dir && ++attempts == 1)
      held = budget.tryAcquireGuard(budget.totalBytes() - budget.reservedBytes() - (512 << 10));
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("mergePostingPlan"); });
  SignalGate denied("postingWorkspaceDenied", 0, 0, &w->dir), published("manifestDurable", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  w->setMergeFactor(999);
  ASSERT_TRUE(denied.wait());
  held.reset();
  ASSERT_TRUE(published.wait());
  w->testDrain();
  EXPECT_GE(attempts, 2);
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
}

// Stored fields under a reorder: a source whose docs stay one increasing run
// is emitted in place (its compressed chunks copied when it has no deletes,
// re-added in order when it does), and out-of-order sources decode once into
// scratch. Here with the default group and a named ZSTD dictionary group.
TEST_F(IndexSortTest, storedFieldsCopyRunsAndScratchTheRest) {
  auto saved = SegmentMerger::storedRunBodyBytes;
  SegmentMerger::storedRunBodyBytes = 256;  // spills where the directory has a scratch path
  int copies = 0, inOrder = 0;
  Signal::listen("storedFieldsMergeSource", [&](void* resource, void*, void* copy) -> void* {
    if (*(std::string_view*)resource == "_stored_") (*(bool*)copy ? copies : inOrder)++;
    return nullptr;
  });
  auto restore = scope_guard([&] {
    SegmentMerger::storedRunBodyBytes = saved;
    Signal::unlisten("storedFieldsMergeSource");
  });
  // One doc per default chunk: every chunk is full, so a source without
  // deletes qualifies for a chunk copy.
  std::string group = R"j(,"stored_resources":{"_stored_":{"max_docs_per_chunk":1},)j"
                      R"j("_stored_notes_":{"codec":"zstd","zstd_dictionary":true}})j";
  auto plain = collection("isort_splain", "", group);
  auto sorted = collection("isort_ssorted", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j", group);
  for (auto* helper : {plain.get(), sorted.get()}) {
    setSchema(*helper, R"j({"fields":{"note_t":{"type":"text","stored_resource":"_stored_notes_"}}})j");
  }
  int next = 0;
  auto ingest = [&](std::vector<int64_t> keys) {
    std::vector<Doc> batch;
    for (int64_t key : keys) {
      batch.push_back(flatdoc("id", "d" + std::to_string(next), "seq_i", (int64_t)next, "ts_i", key,
                              "body_t", words(rng, 3, 30, 40), "tags_ss", some(rng, "t", 20, 3),
                              "note_t", "note " + words(rng, 10, 40, 25)));
      next++;
    }
    for (auto* helper : {plain.get(), sorted.get()}) ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  auto range = [](int64_t from, int64_t to, bool shuffled, Rng& rng) {
    std::vector<int64_t> keys;
    for (int64_t k = from; k < to; k++) keys.push_back(k);
    if (shuffled) {
      for (size_t i = keys.size(); i > 1; i--) std::swap(keys[i - 1], keys[(size_t)rng.rint((int64_t)i)]);
    }
    return keys;
  };
  // Two in-order segments concatenate into one sorted segment.
  ingest(range(0, 60, false, rng));
  ingest(range(60, 120, false, rng));
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(0, reorders);
  // Out-of-order key ranges, and an in-order one with a delete.
  ingest(range(200, 260, true, rng));
  ingest(range(130, 190, true, rng));
  ingest(range(300, 330, false, rng));
  for (auto* helper : {plain.get(), sorted.get()}) ASSERT_TRUE(helper->deleteByIds({"d245"}, UpdateMessage::COMMIT).success);
  forceMerge(*plain);
  copies = inOrder = 0;
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  EXPECT_EQ(1, copies);   // the merged 0..119 segment
  EXPECT_EQ(1, inOrder);  // 300..329, with a delete
  expectKeyOrder(indexOrder("isort_ssorted"), "ts_i", false);
  expectSame("isort_splain", "isort_ssorted", {
      {R"j({"query":{"all":true},"sort":"seq_i","limit":-1})j", false},
      {R"j({"query":"note_t:note","sort":"seq_i","limit":-1,"fields":["id","note_t"]})j", false},
  });
}

TEST_F(IndexSortTest, truncatedPrivateStoredRangesRetryWithFreshFiles) {
  auto saved = std::exchange(SegmentMerger::storedRunBodyBytes, 0);
  auto restore = scope_guard([&] { SegmentMerger::storedRunBodyBytes = saved; });
  for (bool persistent : {false, true}) {
    SCOPED_TRACE(persistent);
    IndexWriter::sortPassIdleMs = -1;
    RestartCollection fs;
    auto& h = *fs.helper;
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    ASSERT_TRUE(h.indexAll({flatdoc("id","hi","ts_i",2,"body_t","higher"),
                            flatdoc("id","lo","ts_i",1,"body_t","lower")}, UpdateMessage::COMMIT).success);
    auto w = h.getIndexWriter();
    w->testDrain();
    auto original = readDurableIndexInfo(w->dir)->segments.front().seg_id;
    auto& budget = h.getNode().getIndexRamBudget();
    auto baseline = budget.reservedBytes();
    std::atomic<void*> target = nullptr;
    std::atomic<int> truncations = 0;
    Signal::listen("storedRangesSealed", [&](void* path, void* runs, void*) -> void* {
      if (path == &w->dir.privateTemps) target = runs;
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void* file, void*, void* fd) -> void* {
      if (file == target && (truncations == 0 || (persistent && truncations == 1))) {
        ++truncations;
        EXPECT_EQ(0, ::ftruncate(*(int*)fd, 0));
      }
      return nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("storedRangesSealed"); Signal::unlisten("scratchRead"); });
    SignalGate attempts("mergeOrderStart", 2, 2, w.get());
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(999);
    ASSERT_TRUE(attempts.wait(2));
    EXPECT_EQ(1, truncations.load());
    auto failure = w->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_TRUE(failure->message.contains("premature EOF"));
    EXPECT_FALSE(failure->outputPublished);
    EXPECT_EQ(original, readDurableIndexInfo(w->dir)->segments.front().seg_id);
    EXPECT_EQ(baseline, budget.reservedBytes());
    EXPECT_TRUE(std::filesystem::is_empty(w->dir.privateTemps));
    attempts.open();
    w->testDrain();
    if (persistent) {
      EXPECT_EQ(2, truncations.load());
      EXPECT_EQ(original, readDurableIndexInfo(w->dir)->segments.front().seg_id);
      SignalGate wake("sortWake", 0, 0, w.get());
      DeadlineScheduler::global().arm(w->sortPassSlot, DeadlineScheduler::Clock::now());
      ASSERT_TRUE(wake.wait());
      w->testDrain();
      ASSERT_EQ(2u, attempts.calls().size());
      forceMerge(h);
    }
    EXPECT_NE(original, readDurableIndexInfo(w->dir)->segments.front().seg_id);
    EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
    EXPECT_EQ(persistent ? 3u : 2u, attempts.calls().size());
  }
}

TEST_F(IndexSortTest, failedKeyReplayAndStoredEmissionKeepTheSourceReusable) {
  RestartCollection fs;
  auto& h = *fs.helper;
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  std::vector<Doc> docs;
  for (int i = 8192; i > 0; --i)
    docs.push_back(flatdoc("id", std::to_string(i), "ts_i", i, "body_t", "payload"));
  ASSERT_TRUE(h.indexAll(docs, UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto original = readDurableIndexInfo(w->dir)->segments.front().seg_id;
  auto& budget = h.getNode().getIndexRamBudget();
  auto saved = budget.totalBytes();
  for (bool afterInverse : {false, true}) {
    bool reached = false, injected = false;
    Signal::listen("indexSortOrder", [&](void*, void*, void*) -> void* {
      if (!afterInverse) budget.setTotalBytes(budget.reservedBytes() + 90000);
      return nullptr;
    });
    Signal::listen("mergeKeyRunsReady", [&](void*, void* stats, void*) -> void* {
      if (!afterInverse) reached = ((MergeOrder::RunStats*)stats)->spillBytes != 0;
      return nullptr;
    });
    Signal::listen("scratchRead", [&](void*, void* bytes, void*) -> void* {
      if (!afterInverse && reached && !injected) {
        injected = true;
        *(size_t*)bytes = 0;
      }
      return nullptr;
    });
    Signal::listen("mergeOrderBuilt", [&](void* order, void*, void*) -> void* {
      if (afterInverse) reached = ((MergeOrder*)order)->inverseMapBytes() != 0;
      return nullptr;
    });
    Signal::listen("storedFieldsStaged", [&](void*, void*, void*) -> void* {
      if (afterInverse && reached && !injected) {
        injected = true;
        throw FileIOException("injected stored replay failure");
      }
      return nullptr;
    });
    auto restore = scope_guard([&] {
      for (auto hook : {"indexSortOrder", "mergeKeyRunsReady", "scratchRead", "mergeOrderBuilt", "storedFieldsStaged"})
        Signal::unlisten(hook);
      budget.setTotalBytes(saved);
    });
    CollectionHelper::UpdateBuilder req;
    auto result = h.submit(req.commit(true, 1));
    EXPECT_FALSE(result.success);
    EXPECT_TRUE(injected);
    auto info = readDurableIndexInfo(w->dir);
    ASSERT_EQ(1u, info->segments.size());
    EXPECT_EQ(original, info->segments.front().seg_id);
    EXPECT_EQ(8192, info->segments.front().live_docs);
    EXPECT_TRUE(std::filesystem::is_empty(w->dir.privateTemps));
  }
  forceMerge(h);
  EXPECT_NE(original, readDurableIndexInfo(w->dir)->segments.front().seg_id);
  EXPECT_EQ(std::vector<std::string>{"ts_i"}, recordedSorts(h));
}

TEST_F(IndexSortTest, storedBodiesFollowIdAndEachSourceChunkDecodesOnce) {
  RestartCollection fs;
  auto& h = *fs.helper;
  setSchema(h, R"({"fields":{"raw_t":{"type":"text","index":"none","stored":true,"stored_resource":"_stored_raw_"}},
                   "stored_resources":{"_stored_raw_":{"max_docs_per_chunk":3}},
                   "index_sort":{"keys":[{"field":"ts_i"}]}})");
  auto prev = std::exchange(SegmentMerger::storedRunBodyBytes, 32);
  auto restore = scope_guard([&] { SegmentMerger::storedRunBodyBytes = prev; });
  constexpr int sources = 4, rows = 11;
  std::vector<std::string> expected(sources * rows);
  uint32_t random = 19;
  for (int source = 0; source < sources; ++source) {
    std::vector<Doc> batch;
    for (int local = 0; local < rows; ++local) {
      int key = (source == 2 ? rows-1-local : local) * sources + source;
      auto id = std::to_string(key);
      if (source == 3 || key % 7 == 1) batch.push_back(flatdoc("id", id, "ts_i", key));
      else {
        auto& bytes = expected[key];
        for (int i = 0; i < 1531; ++i) {
          random ^= random << 13; random ^= random >> 17; random ^= random << 5;
          bytes.push_back((char)(32 + random % 95));
        }
        batch.push_back(flatdoc("id", id, "ts_i", key, "raw_t", bytes));
      }
    }
    ASSERT_TRUE(h.indexAll(batch, UpdateMessage::COMMIT).success);
  }
  TestReadScope reads;
  auto before = h.getIndexWriter()->snapshots.readers.getReader();
  std::map<const void*, std::vector<int>> decodes;
  for (auto& seg : before->segments()) {
    auto& reader = seg.postingsReader();
    if (auto info = reader.fieldInfo("_stored_raw_"))
      decodes[reader.openStoredMetadata(*info)].resize(info->stored()->numChunks);
  }
  ASSERT_EQ(3u, decodes.size());
  Signal::listen("storedChunkDecoded", [&](void*, void* metadata, void* chunk) -> void* {
    if (auto it = decodes.find(metadata); it != decodes.end()) ++it->second.at(*(int*)chunk);
    return nullptr;
  });
  uint64_t entries = 0, bytes = 0;
  Signal::listen("storedFieldsStaged", [&](void* name, void* descriptors, void* payload) -> void* {
    if (*(std::string_view*)name == "_stored_raw_") {
      entries = *(uint64_t*)descriptors; bytes = *(uint64_t*)payload;
    }
    return nullptr;
  });
  auto remove = scope_guard([] { Signal::unlisten("storedChunkDecoded"); Signal::unlisten("storedFieldsStaged"); });
  forceMerge(h);
  EXPECT_EQ(8u * rows, entries);
  EXPECT_GT(bytes, 1500u * (rows - 2));
  for (const auto& [metadata, chunks] : decodes)
    EXPECT_EQ(std::vector<int>(chunks.size(), 1), chunks);
  auto after = h.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, after->segments().size());
  auto& root = after->segments().front().postingsReader();
  StoredFieldsReader stored(root, *root.fieldInfo("_stored_raw_"));
  MemPool pool;
  TermsEnum ids(pool, root, *root.fieldInfo("id"));
  int checked = 0;
  while (ids.nextTerm()) {
    std::string id((std::string_view)ids.term());
    auto key = std::stoi(id);
    auto dest = DocsOnlyEnum(ids).nextDoc();
    ASSERT_EQ(key, dest) << id;
    bool found = stored.readField(dest, "raw_t", [&](auto values) {
      ASSERT_EQ(1u, values.size());
      EXPECT_EQ(expected.at(key), values.front()) << id;
    });
    EXPECT_EQ(!expected.at(key).empty(), found) << id;
    ++checked;
  }
  EXPECT_EQ(sources * rows, checked);
}

// An ARRAY field whose source column is single-valued and indexed by doc id
// (every doc has exactly one value) merges with multi-valued sources.
TEST_F(IndexSortTest, arrayOrdsFromSingleValuedDocIdIndexedSource) {
  auto plain = collection("isort_aplain", "");
  auto sorted = collection("isort_asorted", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  int next = 0;
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> batch;
    for (int i = 0; i < 30; i++, next++) {
      // Segment 0: exactly one value per doc; the others: zero to four.
      auto tags = segment == 0 ? std::vector<std::string>{"a" + std::to_string(rng.rint(6))} : some(rng, "a", 6, 4);
      Doc doc = flatdoc("id", "d" + std::to_string(next), "seq_i", (int64_t)next, "ts_i", (int64_t)rng.rint(100));
      if (!tags.empty()) doc.push_back({"tags_sa", tags});
      batch.push_back(doc);
    }
    for (auto* helper : {plain.get(), sorted.get()}) ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  }
  {
    auto reader = sorted->getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(3u, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    const auto* info = postings.fieldInfo("tags_sa");
    ASSERT_NE(nullptr, info);
    OrdColReader column(postings, *info);
    ASSERT_FALSE(column.multiValued());
    ASSERT_TRUE(column.docIdIndexed());
  }
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  expectSame("isort_aplain", "isort_asorted", {
      {R"j({"query":{"all":true},"sort":"seq_i","limit":-1,"fields":["id","tags_sa"]})j", false},
      {R"j({"query":"tags_sa:=(a1, a3)","limit":-1,"count_limit":-1,"fields":["id"]})j", true},
      {R"j({"query":{"all":true},"limit":0,"ops":{"arr":{"field_facet":{"field":"tags_sa","limit":-1,"missing":true}}}})j", false},
  });
}

// Sources where the sort field has no int column (never set) contribute
// docs without a key, which go last in concatenation order; so do docs of a
// keyed source that lack a value.
TEST_F(IndexSortTest, sourcesWithoutTheKeyColumnGoLast) {
  auto plain = collection("isort_kplain", "");
  auto sorted = collection("isort_ksorted", R"j("index_sort":{"keys":[{"field":"k_i"}]})j");
  auto ingest = [&](std::vector<Doc> batch) {
    for (auto* helper : {plain.get(), sorted.get()}) ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  ingest({flatdoc("id", "s0", "seq_i", (int64_t)0), flatdoc("id", "s1", "seq_i", (int64_t)1)});
  ingest({flatdoc("id", "n0", "seq_i", (int64_t)2), flatdoc("id", "n1", "seq_i", (int64_t)3)});
  ingest({flatdoc("id", "i0", "seq_i", (int64_t)4, "k_i", (int64_t)30), flatdoc("id", "i1", "seq_i", (int64_t)5, "k_i", (int64_t)10),
          flatdoc("id", "i3", "seq_i", (int64_t)6), flatdoc("id", "i2", "seq_i", (int64_t)7, "k_i", (int64_t)20)});
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  std::vector<std::string> order;
  for (const Json& doc : indexOrder("isort_ksorted", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  // Keyed docs by k_i, then all missing docs in the original concatenation order.
  EXPECT_EQ((std::vector<std::string>{"i1", "i2", "i0", "s0", "s1", "n0", "n1", "i3"}), order);
  expectSame("isort_kplain", "isort_ksorted", {
      {R"j({"query":{"all":true},"sort":"seq_i","limit":-1})j", false},
      {R"j({"query":"k_i:[15 TO 40]","limit":-1,"count_limit":-1,"fields":["id"]})j", true},
  });
}

// A new index_sort applies from the next merge on, which reorders the
// segment the old setting sorted.
TEST_F(IndexSortTest, changedIndexSortReordersTheNextMerge) {
  auto helper = collection("isort_change", R"j("index_sort":{"keys":[{"field":"ts_i"}]})j");
  int next = 0;
  auto ingest = [&]() {
    std::vector<Doc> batch;
    for (int i = 0; i < 20; i++, next++) {
      batch.push_back(flatdoc("id", "d" + std::to_string(next), "ts_i", (int64_t)rng.rint(1000),
                              "r_i", (int64_t)rng.rint(1000)));
    }
    ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
  };
  ingest();
  ingest();
  forceMerge(*helper);
  expectKeyOrder(indexOrder("isort_change", R"j(["id","ts_i","r_i"])j"), "ts_i", false);
  setSchema(*helper, R"j({"index_sort":{"keys":[{"field":"r_i","order":"desc"}]}})j");
  ingest();
  forceMerge(*helper);
  EXPECT_EQ(2, reorders);
  expectKeyOrder(indexOrder("isort_change", R"j(["id","ts_i","r_i"])j"), "r_i", true);
}

// The same documents ingested at random and reordered by the merge, or
// ingested in key order and concatenated, merge to the same order and the
// same bytes, except for request-version runs: under the reorder each doc's
// request is no longer implied by its position, so they hold about log2
// (requests) bits per doc, written one run per doc without start columns.
TEST_F(IndexSortTest, reorderedSegmentSizeMatchesPresortedIngest) {
  constexpr int DOCS = 40000, BATCH = 200, PER_SEGMENT = 10000;
  auto shuffled = collection("isort_zrand", "");
  auto presorted = collection("isort_zpre", "");
  for (auto* helper : {shuffled.get(), presorted.get()}) {
    setSchema(*helper, R"j({"index_sort":{"keys":[{"field":"k_i"}]}})j");
  }
  std::map<std::string, Doc> docs;
  std::vector<std::string> order;
  for (int i = 0; i < DOCS; i++) {
    std::string id = std::format("{:016x}", (uint64_t)rng.rint(INT64_MAX));
    docs[id] = flatdoc("id", id, "k_i", (int64_t)rng.rint(INT32_MAX), "price_i", (int64_t)rng.rint(100000),
                       "body_t", words(rng, 5, 40, 2000));
    order.push_back(id);
  }
  auto ingest = [&](CollectionHelper& helper) {
    for (int b = 0; b < DOCS; b += BATCH) {
      std::vector<Doc> batch;
      for (int i = b; i < b + BATCH; i++) batch.push_back(docs[order[i]]);
      bool last = (b + BATCH) % PER_SEGMENT == 0;
      ASSERT_TRUE(helper.indexAll(batch, last ? UpdateMessage::COMMIT : UpdateMessage::NO_COMMIT, true).success);
    }
    forceMerge(helper);
  };
  ingest(*shuffled);
  order.clear();
  for (const Json& doc : indexOrder("isort_zrand", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  ingest(*presorted);
  EXPECT_EQ(1, reorders);
  EXPECT_EQ(1, concatenations);
  std::vector<std::string> presortedOrder;
  for (const Json& doc : indexOrder("isort_zpre", R"j(["id"])j")) presortedOrder.push_back(doc["id"].get<std::string>());
  ASSERT_EQ(order, presortedOrder);

  struct Sizes {
    int64_t total, versions, runs, denseBlocks, blocks;
  };
  auto sizes = [](CollectionHelper& helper) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(1u, reader->segments().size());
    auto& postings = reader->segments()[0].postingsReader();
    const auto& runs = postings.core().versionRuns();
    Sizes out{(int64_t)postings.core().sizeInBytes(), (int64_t)runs.byteSize(), (int64_t)runs.size(), 0, runs.numBlocks()};
    for (uint32_t i = 0; i < runs.numBlocks(); i++) out.denseBlocks += runs.block(i).header().step == 1;
    return out;
  };
  Sizes reordered = sizes(*shuffled), concatenated = sizes(*presorted);
  // Everything but the version runs: within 0.2%.
  int64_t rest = reordered.total - reordered.versions, presortedRest = concatenated.total - concatenated.versions;
  EXPECT_LE(std::abs(rest - presortedRest), presortedRest / 500) << rest << " vs " << presortedRest;
  // One run per request in key order; one per doc, 8 bits for 200 requests
  // plus the block descriptors, after the reorder.
  EXPECT_EQ(DOCS / BATCH, concatenated.runs);
  EXPECT_EQ(DOCS, reordered.runs);
  EXPECT_EQ(reordered.blocks, reordered.denseBlocks);
  EXPECT_LE(reordered.versions, DOCS + reordered.blocks * 80);
}

// Range fields (column endpoints plus a rebuilt 2-D BKD) follow the reorder.
TEST_F(IndexSortTest, rangeFieldsFollowTheReorder) {
  std::string fields = R"j(,"fields":{"span_lr":{"type":"long_range","index":"range"},"col_lr":{"type":"long_range"}})j";
  auto plain = collection("isort_rplain", "", fields);
  auto sorted = collection("isort_rsorted", R"j("index_sort":{"keys":[{"field":"k_i"}]})j", fields);
  int seq = 0;
  for (int batch = 0; batch < 3; batch++) {
    CollectionHelper::UpdateBuilder input[2];
    for (int i = 0; i < 30; i++, seq++) {
      int64_t lo = (int64_t)rng.rint(1000), hi = lo + (int64_t)rng.rint(200);
      std::string range = R"j({"gte":)j" + std::to_string(lo) + R"j(,"lte":)j" + std::to_string(hi) + "}";
      std::string json = R"j({"id":"r)j" + std::to_string(seq) + R"j(","seq_i":)j" + std::to_string(seq)
          + R"j(,"k_i":)j" + std::to_string(rng.rint(50))
          + (rng.rint(5) ? R"j(,"span_lr":)j" + range : std::string()) + R"j(,"col_lr":)j" + range + "}";
      for (auto& builder : input) nested_test::add(builder, json);
    }
    for (auto& builder : input) builder.commit();
    ASSERT_TRUE(plain->submit(input[0]).success);
    ASSERT_TRUE(sorted->submit(input[1]).success);
  }
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  expectKeyOrder(indexOrder("isort_rsorted", R"j(["id","k_i"])j"), "k_i", false);
  std::vector<std::pair<std::string, bool>> requests;
  for (const char* field : {"span_lr", "col_lr"}) {
    for (const char* relation : {"intersects", "within", "contains"}) {
      requests.push_back({R"j({"query":{"range":{"field":")j" + std::string(field)
          + R"j(","gte":300,"lte":520,"relation":")j" + relation + R"j("}},"limit":-1,"count_limit":-1,"fields":["id"]})j", true});
    }
  }
  requests.push_back({R"j({"query":{"all":true},"sort":"seq_i","limit":-1})j", false});
  expectSame("isort_rplain", "isort_rsorted", requests);
}

// Child row spaces follow their owners as parent-major families, which a
// root reorder does not move, so a schema cannot declare both. Child rows
// that arrive through a nested template make their segment's merges
// concatenate, and the output is not recorded as sorted nor retried.
TEST_F(IndexSortTest, nestedRowsDoNotReorder) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(1000);
  nested_test::setSchema(helper.collection());
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"j({"index_sort":{"keys":[{"field":"rank_i"}]}})j", arena));
  EXPECT_THROW(helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET), SchemaError);

  auto templated = collection("isort_nested", R"j("index_sort":{"keys":[{"field":"rank_i"}]})j");
  std::vector<std::string> skipped;
  Signal::listen("mergeReorderSkipped", [&](void* reason, void*, void*) -> void* {
    skipped.emplace_back(*(std::string_view*)reason);
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("mergeReorderSkipped"); });
  const int ranks[] = {10, 9, 2, 1};
  for (int batch = 0; batch < 2; batch++) {
    CollectionHelper::UpdateBuilder input;
    for (int i = batch * 2; i < batch * 2 + 2; i++) {
      nested_test::add(input, R"j({"id":"n)j" + std::to_string(i) + R"j(","rank_i":)j" + std::to_string(ranks[i])
                                  + R"j(,"parts_nested":[{"color_s":"red"},{"color_s":"blue"}]})j");
    }
    input.commit();
    ASSERT_TRUE(templated->submit(input).success);
  }
  EXPECT_EQ((std::vector<std::string>{"", ""}), recordedSorts(*templated));
  forceMerge(*templated);
  EXPECT_EQ(0, reorders);
  EXPECT_EQ(1, concatenations);
  EXPECT_EQ(std::vector<std::string>{"child_spaces"}, skipped);
  EXPECT_EQ(std::vector<std::string>{""}, recordedSorts(*templated));
  // Nested sources concatenate in segment ID order, preserving both families.
  std::vector<std::string> order;
  for (const Json& doc : indexOrder("isort_nested", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  EXPECT_EQ((std::vector<std::string>{"n0", "n1", "n2", "n3"}), order);
  // A force merge of the lone unsorted segment does not rewrite it again.
  forceMerge(*templated);
  EXPECT_EQ(1, concatenations);
}

// A segment no merge can reorder (child rows through the nested template) is
// skipped while a child family survives, also after a restart; a
// segment beside it that can be sorted still is.
TEST_F(IndexSortTest, sortPassSkipsUnsortableSegmentsAcrossRestart) {
  RestartCollection restart;
  auto& helper = restart.helper;
  setSchema(*helper, R"({"index_sort":{"keys":[{"field":"rank_i"}]}})");
  std::atomic<int> passes = 0;
  Signal::listen("sortPass", [&](void*, void*, void*) -> void* {
    passes++;
    return nullptr;
  });
  auto unlisten = scope_guard([] { Signal::unlisten("sortPass"); });
  IndexWriter::sortPassIdleMs = 0;
  for (int batch = 0; batch < 2; batch++) {
    CollectionHelper::UpdateBuilder input;
    for (int i = 0; i < 2; i++) {
      nested_test::add(input, R"j({"id":"n)j" + std::to_string(batch * 2 + i) + R"j(","rank_i":)j"
                                  + std::to_string(9 - batch * 2 - i) + R"j(,"parts_nested":[{"color_s":"red"}]})j");
    }
    input.commit();
    ASSERT_TRUE(helper->submit(input).success);
  }
  ASSERT_TRUE(helper->indexAll({flatdoc("id", "p0", "rank_i", (int64_t)5), flatdoc("id", "p1", "rank_i", (int64_t)3)},
                               UpdateMessage::COMMIT, true).success);
  auto converged = [&] { return recordedSorts(*helper) == std::vector<std::string>{"", "", "rank_i"}; };
  for (int i = 0; i < 400 && !converged(); i++) std::this_thread::sleep_for(std::chrono::milliseconds(25));
  ASSERT_TRUE(converged());
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  CollectionHelper::UpdateBuilder wait;
  wait.commit(true);
  ASSERT_TRUE(helper->submit(wait).success);
  EXPECT_EQ(1, passes.load());

  auto before = readDurableIndexInfo(helper->getIndexWriter()->dir);

  restart.reopen();
  auto& reopened = *helper->getIndexWriter();
  reopened.setMergeFactor(999);  // asks the policy, and with it for a sort pass
  reopened.testDrain();
  EXPECT_EQ(1, passes.load());
  auto after = readDurableIndexInfo(helper->getIndexWriter()->dir);
  EXPECT_TRUE(std::ranges::equal(before->segments, after->segments, {}, &api::SegmentInfo::seg_id, &api::SegmentInfo::seg_id));
}

// Opening a writer counts as activity: the first sort pass waits the idle
// time from the open, not from the epoch.
TEST_F(IndexSortTest, reopenedWriterWaitsTheIdleTimeBeforeASortPass) {
  RestartCollection restart;
  auto& helper = restart.helper;
  setSchema(*helper, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_TRUE(helper->indexAll({flatdoc("id", "a", "ts_i", (int64_t)2), flatdoc("id", "b", "ts_i", (int64_t)1)},
                               UpdateMessage::COMMIT, true).success);
  auto original = readDurableIndexInfo(helper->getIndexWriter()->dir)->segments.front().seg_id;
  SignalGate publication("submitMergePublication", 0);
  IndexWriter::sortPassIdleMs = 40;
  auto opened = DeadlineScheduler::Clock::now();
  restart.reopen();
  ASSERT_TRUE(publication.wait());
  EXPECT_GE(DeadlineScheduler::Clock::now() - opened, std::chrono::milliseconds(40));
  auto writer = helper->getIndexWriter();
  writer->testDrain();
  auto manifest = readDurableIndexInfo(writer->dir);
  ASSERT_EQ(1u, manifest->segments.size());
  EXPECT_NE(original, manifest->segments.front().seg_id);
  ASSERT_EQ(1u, manifest->segments.front().index_sort.size());
  expectSortedSegments(*helper, "ts_i");
}

TEST_F(IndexSortTest, sortOnlySetPublishesLayoutWithAnUnflushedInverter) {
  auto h = collection("sort_enable_buffered", "");
  ASSERT_TRUE(h->indexAll({flatdoc("id","two","ts_i",2), flatdoc("id","one","ts_i",1)}, UpdateMessage::COMMIT).success);
  auto w = h->getIndexWriter();
  auto old = readDurableIndexInfo(w->dir)->segments.front().seg_id;
  ASSERT_TRUE(h->index(flatdoc("id","buffered","ts_i",0)).success);
  // Lose the first layout submission. No request follows SET to rescue it.
  std::atomic<int> submissions = 0;
  Signal::listen("submitMergePublication", [&](void* writer, void*, void*) -> void* {
    if (writer == w.get() && ++submissions == 1) throw std::runtime_error("one layout submission refused");
    return nullptr;
  });
  auto cleanup = scope_guard([] { Signal::unlisten("submitMergePublication"); });
  SignalGate durable("manifestDurable", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  auto response = httpRequest(server->getPort(), http::verb::post, "/collections/sort_enable_buffered/_schema",
                              R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_EQ(200, response.result_int()) << response.body();
  ASSERT_TRUE(durable.wait(2)); // schema publication and the successful layout retry
  w->testDrain();
  EXPECT_EQ(2, submissions);
  auto manifest = readDurableIndexInfo(w->dir);
  ASSERT_EQ(1u, manifest->segments.size());
  EXPECT_NE(old, manifest->segments.front().seg_id);
  EXPECT_EQ(2, manifest->segments.front().max_doc);
  ASSERT_EQ(1u, manifest->segments.front().index_sort.size());
  EXPECT_EQ("ts_i", manifest->segments.front().index_sort.front().field);
  EXPECT_EQ((IdValues{{"one",1},{"two",2}}), idValues("sort_enable_buffered","ts_i"));
  expectSortedSegments(*h, "ts_i");
}

TEST_F(IndexSortTest, idleManifestSyncsRelocatedOriginals) {
  RestartCollection restart;
  auto& h = *restart.helper;
  setSchema(h, R"({"stored_resources":{"_source_":{"min_file_bytes":1000000}}})");
  ASSERT_TRUE(h.indexAll({flatdoc("id","b","ts_i",2),flatdoc("id","a","ts_i",1)}, UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto original = w->segInfos.begin()->second->sharedFiles.at(0).name;
  std::vector<std::string> events;
  std::mutex mutex;
  Signal::listen("fsSynced", [&](void*, void* name, void*) -> void* {
    if (name) {
      std::lock_guard lock(mutex);
      events.push_back(*(const std::string*)name);
    }
    return nullptr;
  });
  Signal::listen("manifestDurable", [&](void* writer, void*, void*) -> void* {
    if (writer == w.get()) {
      std::lock_guard lock(mutex);
      events.emplace_back("manifest");
    }
    return nullptr;
  });
  auto stop = scope_guard([] { Signal::unlisten("fsSynced"); Signal::unlisten("manifestDurable"); });
  IndexWriter::sortPassIdleMs = 0;
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  w->testDrain();
  auto info = readDurableIndexInfo(w->dir);
  ASSERT_EQ(1u, info->segments.size());
  auto& files = info->segments.front().files;
  auto relocated = std::ranges::find_if(files, [](const auto& f) { return isSourceDataFile(f.name); });
  ASSERT_NE(files.end(), relocated);
  ASSERT_NE(original, relocated->name);
  std::lock_guard lock(mutex);
  auto synced = std::ranges::find(events, relocated->name);
  ASSERT_NE(events.end(), synced);
  EXPECT_NE(events.end(), std::find(synced + 1, events.end(), "manifest"));
}

TEST_F(IndexSortTest, queuedIdlePublicationFollowsBothSwaps) {
  RestartCollection restart;
  auto& h = *restart.helper;
  ASSERT_TRUE(h.indexAll({flatdoc("id","b","ts_i",2),flatdoc("id","a","ts_i",1)}, UpdateMessage::COMMIT).success);
  auto w = h.getIndexWriter();
  auto before = readDurableIndexInfo(w->dir);
  w->perInverterRamBytes = 1;
  SignalGate pass("deletePassStart", 1, 1, w.get()), queued("submitMergePublication", 0, 0, w.get()), swaps("mergeSwap");
  ASSERT_TRUE(h.deleteById("absent", UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(pass.wait());
  IndexWriter::sortPassIdleMs = 0;
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
  ASSERT_TRUE(queued.wait());
  setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i","order":"desc"}]}})");
  ASSERT_TRUE(swaps.wait(2));
  pass.open();
  w->testDrain();
  auto info = readDurableIndexInfo(w->dir);
  ASSERT_EQ(1u, info->segments.size());
  EXPECT_EQ(swaps.calls().back()[0], info->segments.front().seg_id);
  EXPECT_EQ(before->update_version, info->update_version);
  ASSERT_EQ(1u, info->segments.front().index_sort.size());
  EXPECT_EQ((uint32_t)api::SchemaDef::IndexSort::Order::DESC, info->segments.front().index_sort[0].order);
}

TEST_F(IndexSortTest, ordinaryAndIdleSwapsBothReachTheManifest) {
  for (bool failSync : {false, true}) {
    SCOPED_TRACE(failSync);
    IndexWriter::sortPassIdleMs = -1;
    RestartCollection fs;
    auto& h = *fs.helper;
    for (int count : {2,2,8}) {
      CollectionHelper::UpdateBuilder batch;
      auto prefix = std::to_string(h.durableSegmentCount());
      for (int i = count; i > 0; --i) batch.add(flatdoc("id",prefix+"_"+std::to_string(i),"ts_i",i));
      ASSERT_TRUE(h.submit(batch.commit(true)).success);
    }
    auto w = h.getIndexWriter();
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    w->testDrain();
    SignalGate swaps("mergeSwap"), durable("manifestDurable", 0, 0, w.get());
    auto hook = failSync ? "fsSynced" : "submitMergePublication";
    std::atomic<bool> failed = false;
    Signal::listen(hook, [&](void* subject, void* file, void*) -> void* {
      if ((failSync ? file != nullptr : subject == w.get()) && swaps.calls().size() == 2 && !failed.exchange(true))
        throw std::runtime_error("injected mixed publication failure");
      return nullptr;
    });
    auto stop = scope_guard([&] { Signal::unlisten(hook); });
    IndexWriter::sortPassIdleMs = 0;
    w->setMergeFactor(2);
    ASSERT_TRUE(durable.wait());
    w->testDrain();
    auto info = readDurableIndexInfo(w->dir);
    ASSERT_TRUE(failed);
    ASSERT_EQ(2u, swaps.calls().size());
    ASSERT_EQ(2u, info->segments.size());
    EXPECT_EQ(swaps.calls()[0][0], info->segments[0].seg_id);
    EXPECT_EQ(swaps.calls()[1][0], info->segments[1].seg_id);
    EXPECT_EQ(4, info->segments[0].live_docs);
    EXPECT_EQ(8, info->segments[1].live_docs);
  }
}

TEST_F(IndexSortTest, idleReplacementPreservesTheCommittedDataCut) {
  for (auto pending : std::array<std::string_view,3>{"flush", "delete", "installed"}) {
    SCOPED_TRACE(pending);
    IndexWriter::sortPassIdleMs = -1;
    RestartCollection restart;
    auto& h = *restart.helper;
    ASSERT_TRUE(h.indexAll({flatdoc("id","two","ts_i",2), flatdoc("id","one","ts_i",1),
                            flatdoc("id","three","ts_i",3)}, UpdateMessage::COMMIT).success);
    auto w = h.getIndexWriter();
    auto before = readDurableIndexInfo(w->dir);
    auto oldReader = w->snapshots.readers.getReader();
    w->perInverterMaxDocs = 1;
    w->perInverterRamBytes = 1;
    Signal::listen("rejectDeletePassSubmission", [&](void* writer, void*, void*) -> void* {
      return writer == w.get() && pending == "delete" ? writer : nullptr;
    });
    auto cleanup = scope_guard([] { Signal::unlisten("rejectDeletePassSubmission"); });
    if (pending == "flush") {
      ASSERT_TRUE(h.index(flatdoc("id","future","ts_i",4)).success);
    } else {
      ASSERT_TRUE(h.deleteById("three", UpdateMessage::NO_COMMIT).success);
    }
    w->testDrain();
    auto id = before->segments.front().seg_id;
    ASSERT_EQ(pending == "installed" ? 1u : 0u, w->segInfos.at(id)->liveGen);
    if (pending == "flush") { ASSERT_EQ(2u, w->segInfos.size()); }
    if (pending == "delete") { ASSERT_FALSE(w->pendingDeletes.empty()); }
    SignalGate publication("submitMergePublication", 0, 0, w.get());
    IndexWriter::sortPassIdleMs = 0;
    setSchema(h, R"({"index_sort":{"keys":[{"field":"ts_i"}]}})");
    ASSERT_TRUE(publication.wait());
    w->testDrain();
    auto verifyReader = [&](IndexReader& reader, bool replaced) {
      TestReadScope scope;
      ASSERT_EQ(1u, reader.segments().size());
      auto& segment = reader.segments().front();
      auto& pr = segment.postingsReader();
      MemPool pool;
      TermsEnum terms(pool, pr, *pr.fieldInfo("id"));
      std::array<std::string, 3> rows;
      while (terms.nextTerm()) {
        auto doc = DocsOnlyEnum(terms).nextDoc();
        ASSERT_LT((unsigned)doc, rows.size());
        rows[doc] = (std::string_view)terms.term();
      }
      EXPECT_EQ(3, segment.numLive());
      EXPECT_EQ((replaced ? std::array<std::string,3>{"one","two","three"}
                          : std::array<std::string,3>{"two","one","three"}), rows);
    };
    auto verify = [&](IndexWriter& writer) {
      auto manifest = readDurableIndexInfo(writer.dir);
      EXPECT_EQ(before->update_version, manifest->update_version);
      ASSERT_EQ(1u, manifest->segments.size());
      EXPECT_EQ(3, manifest->segments.front().live_docs);
      EXPECT_EQ(pending == "installed", id == manifest->segments.front().seg_id);
      verifyReader(*writer.snapshots.readers.getReader(), pending != "installed");
    };
    verify(*w);
    verifyReader(*oldReader, false);
    EXPECT_NE(nullptr, oldReader->findSegment(id));
    oldReader.reset();
    IndexWriter::sortPassIdleMs = -1;
    w.reset();
    restart.reopen();
    verify(*restart.helper->getIndexWriter());
  }
}

TEST_F(IndexSortTest, deleteOfTheLastFamilyWakesIdleSorting) {
  auto h = collection("idle_last_family", R"("index_sort":{"keys":[{"field":"ts_i"}]})");
  CollectionHelper::UpdateBuilder input;
  nested_test::add(input, R"({"id":"owner","parts_nested":[{"tag_s":"x"}]})");
  input.add(flatdoc("id","two","ts_i",2)).add(flatdoc("id","one","ts_i",1));
  ASSERT_TRUE(h->submit(input.commit(true)).success);
  auto w = h->getIndexWriter();
  SignalGate layout("submitMergePublication", 0, 0, w.get());
  IndexWriter::sortPassIdleMs = 0;
  ASSERT_TRUE(h->deleteById("owner", UpdateMessage::COMMIT).success);
  ASSERT_TRUE(layout.wait());
  w->testDrain();
  expectSortedSegments(*h, "ts_i");
  EXPECT_EQ((IdValues{{"one",1},{"two",2}}), idValues("idle_last_family","ts_i"));
}

// Double keys order by the column's own encoding: -0.0 before 0.0, NaN past
// +infinity. Sorts and ranges answer the same as on an unsorted collection.
TEST_F(IndexSortTest, doubleKeysWithNanAndSignedZeroMatchUnsortedCollection) {
  auto plain = collection("isort_plain", "");
  auto sorted = collection("isort_sorted",
                           R"j("index_sort":{"keys":[{"field":"w_d","order":"desc"},{"field":"seq_i"}]})j");
  double nan = std::numeric_limits<double>::quiet_NaN();
  double inf = std::numeric_limits<double>::infinity();
  const std::optional<double> values[] = {0.0, -0.0, nan, 1.5, -inf, {}, inf, -2.25, -0.0, 0.0, nan, {}, 1e-300, -1e-300};
  int next = 0;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> batch;
    for (int n = 0; n < 7; n++, next++) {
      Doc doc = flatdoc("id", "w" + std::to_string(next), "seq_i", (int64_t)next);
      if (values[next]) doc.push_back({"w_d", *values[next]});
      batch.push_back(doc);
    }
    for (auto* helper : {plain.get(), sorted.get()}) {
      ASSERT_TRUE(helper->indexAll(batch, UpdateMessage::COMMIT, true).success);
    }
  }
  auto requests = [] {
    std::vector<std::pair<std::string, bool>> out;
    for (const char* sort : {R"j(["w_d desc","seq_i"])j", R"j(["w_d","seq_i"])j", R"j(["w_d desc"])j"}) {
      for (int limit : {3, 5, 14}) {
        out.push_back({R"j({"query":{"all":true},"sort":)j" + std::string(sort) + R"j(,"limit":)j"
                       + std::to_string(limit) + R"j(,"count_limit":-1,"fields":["w_d"]})j", false});
      }
    }
    for (const char* query : {"w_d:[-1 TO 1]", "w_d:>=0", "w_d:<0", "w_d:>0", "w_d:[0 TO 0]", "w_d:*", "w_d:>1e308"}) {
      std::string quoted;
      (void)glz::write_json(std::string(query), quoted);
      out.push_back({R"j({"query":)j" + quoted + R"j(,"limit":-1,"count_limit":-1,"fields":["id"]})j", true});
    }
    return out;
  }();
  expectSame("isort_plain", "isort_sorted", requests);
  forceMerge(*plain);
  forceMerge(*sorted);
  EXPECT_EQ(1, reorders);
  expectSortedSegments(*sorted, "w_d:desc,seq_i");
  std::vector<std::string> order;
  for (const Json& doc : indexOrder("isort_sorted", R"j(["id"])j")) order.push_back(doc["id"].get<std::string>());
  // NaN, +inf, 1.5, 1e-300, 0.0, -0.0, -1e-300, -2.25, -inf, then no value.
  EXPECT_EQ((std::vector<std::string>{"w2", "w10", "w6", "w3", "w12", "w0", "w9", "w1", "w8", "w13", "w7", "w4",
                                       "w5", "w11"}), order);
  expectSame("isort_plain", "isort_sorted", requests);
}
