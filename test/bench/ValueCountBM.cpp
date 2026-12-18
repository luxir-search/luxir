// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <limits>
#include <string>
#include <string_view>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

// Value counts over every column shape: a dense and a sparse (1 in 16
// missing) double, a dense double holding NaN in 1 of 1000 documents, a
// dense int, and keyword (indexed and column-only), ip and int ARRAY columns of 1-5 values, about a
// third of the multi-valued documents holding a repeat. The deleted corpus
// is the same with 1 document in 64 deleted.
struct ValueCountFixture {
  static constexpr int32_t numSegments = 8;
  std::string collectionName;
  CollectionHelper helper;
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;

  explicit ValueCountFixture(bool deletes)
      : collectionName(deletes ? "value_count_bm_deleted" : "value_count_bm"), helper(collectionName) {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments - numDocs * segment / numSegments);
    }
    if (helper.indexMatchesShape(shape)) return;
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    helper.getIndexWriter()->setMergeFactor(1000);
    SchemaBuilder schema;
    using Class = api::FieldDef::FieldClass;
    for (auto [name, type] : {std::pair{"tags", Class::STRING}, {"ips", Class::IP}, {"nums", Class::INT}}) {
      auto& field = schema.field(name);
      field.type = type;
      field.multi = api::FieldDef::MultiMode::ARRAY;
    }
    // The keyword array again, as a column-only (not indexed) field.
    auto& raw = schema.field("raw_tags");
    raw.type = Class::STRING;
    raw.multi = api::FieldDef::MultiMode::ARRAY;
    raw.index = api::FieldDef::IndexMode::NONE;
    raw.column = true;
    schema.set(helper.collection());
    int64_t doc = 0;
    std::vector<std::string> deleted;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      std::vector<Doc> docs;
      docs.reserve((size_t)shape[segment]);
      for (int64_t end = doc + shape[segment]; doc < end; doc++) {
        int64_t size = 1 + doc % 5;
        bool repeat = size > 1 && doc % 3 == 0;
        std::vector<std::string> tags, ips;
        std::vector<int64_t> nums;
        for (int64_t i = 0; i < size; i++) {
          int64_t value = repeat && i == size - 1 ? (doc * 7) % 1000 : (doc * 7 + i * 13) % 1000;
          tags.push_back("t" + std::to_string(value));
          ips.push_back("10.0." + std::to_string(value / 256) + "." + std::to_string(value % 256));
          nums.push_back(value);
        }
        double number = (double)((doc * 7919) % 10007) / 7.0;
        Doc row = flatdoc("id", std::to_string(doc), "cat_s", "c" + std::to_string(doc % 20),
                          "half_s", doc % 2 ? "a" : "b", "tags", tags, "raw_tags", tags, "ips", ips, "nums", nums,
                          "dense_d", number, "n_i", doc % 6 + 1,
                          "nan_d", doc % 1000 == 0 ? std::numeric_limits<double>::quiet_NaN() : number);
        if (doc % 16 != 0) row.push_back({"sparse_d", number});
        docs.push_back(std::move(row));
        if (deletes && doc % 64 == 0) deleted.push_back(std::to_string(doc));
      }
      EXPECT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    if (deletes) {
      EXPECT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
    }
  }
};

// The five ops of an Elasticsearch stats aggregation over one field.
std::string stats(std::string_view field) {
  std::string f(field);
  return "\"n\":\"sum(count(" + f + "))\",\"lo\":\"min(" + f + ")\",\"hi\":\"max(" + f
      + ")\",\"mean\":\"avg(" + f + ")\",\"total\":\"sum(" + f + ")\"";
}

std::string count(std::string_view metric) {
  return "\"m\":\"" + std::string(metric) + "\"";
}

enum class Domain { ROOT, FILTERED, DELETED, TERMS };

void BM_ValueCount(benchmark::State& state, Domain domain, std::string ops) {
  // A function-local static would outlive the node and hang process exit;
  // each case reopens the corpus instead, which indexMatchesShape keeps.
  ValueCountFixture fixture(domain == Domain::DELETED);
  std::string json = domain == Domain::TERMS
      ? R"({"limit":0,"ops":{"f":{"field_facet":{"field":"cat_s","limit":-1,"ops":{)" + ops + "}}}}}"
      : domain == Domain::FILTERED
      ? R"({"ops":{"q":{"top_docs":{"limit":0,"query":"half_s:a","ops":{)" + ops + "}}}}}"
      : R"({"limit":0,"ops":{)" + ops + "}}";
  auto run = [&]() {
    auto req = localReq(fixture.helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection(fixture.collectionName);
    req->execute(false);
    return req;
  };
  {
    auto req = run();
    if (!req->ok()) {
      state.SkipWithError(req->errorMsg());
      return;
    }
  }
  for (auto _ : state) {
    auto req = run();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["docs"] = (double)fixture.numDocs;
}

} // namespace

LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_dense_d, Domain::ROOT, count("sum(count(dense_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_sparse_d, Domain::ROOT, count("sum(count(sparse_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_nan_d, Domain::ROOT, count("sum(count(nan_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_n_i, Domain::ROOT, count("sum(count(n_i))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_nums, Domain::ROOT, count("sum(count(nums))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_tags, Domain::ROOT, count("sum(count(tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_ips, Domain::ROOT, count("sum(count(ips))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_value_count_tags, Domain::ROOT, count("value_count(tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_sum_count_raw_tags, Domain::ROOT, count("sum(count(raw_tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_value_count_raw_tags, Domain::ROOT, count("value_count(raw_tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_stats_dense_d, Domain::ROOT, stats("dense_d"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, root_stats_sparse_d, Domain::ROOT, stats("sparse_d"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_sum_count_dense_d, Domain::FILTERED, count("sum(count(dense_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_sum_count_sparse_d, Domain::FILTERED, count("sum(count(sparse_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_sum_count_nan_d, Domain::FILTERED, count("sum(count(nan_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_sum_count_nums, Domain::FILTERED, count("sum(count(nums))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_sum_count_tags, Domain::FILTERED, count("sum(count(tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_value_count_tags, Domain::FILTERED, count("value_count(tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_value_count_raw_tags, Domain::FILTERED, count("value_count(raw_tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, filtered_stats_dense_d, Domain::FILTERED, stats("dense_d"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_sum_count_dense_d, Domain::DELETED, count("sum(count(dense_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_sum_count_sparse_d, Domain::DELETED, count("sum(count(sparse_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_sum_count_nums, Domain::DELETED, count("sum(count(nums))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_sum_count_tags, Domain::DELETED, count("sum(count(tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_value_count_tags, Domain::DELETED, count("value_count(tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, deleted_stats_dense_d, Domain::DELETED, stats("dense_d"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_sum_count_tags, Domain::TERMS, count("sum(count(tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_sum_count_ips, Domain::TERMS, count("sum(count(ips))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_sum_count_nums, Domain::TERMS, count("sum(count(nums))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_sum_count_dense_d, Domain::TERMS, count("sum(count(dense_d))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_value_count_tags, Domain::TERMS, count("value_count(tags)"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_sum_count_raw_tags, Domain::TERMS, count("sum(count(raw_tags))"));
LUXIR_BENCHMARK_CAPTURE(BM_ValueCount, terms_value_count_raw_tags, Domain::TERMS, count("value_count(raw_tags)"));
