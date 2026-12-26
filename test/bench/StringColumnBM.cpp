// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "bench/luxir_bench.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "luxir/index/IndexWriter.h"
#include "luxir/index/Inverter.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/util/random.h"
#include <format>

using namespace luxir;
using namespace luxir::test;

// Column-only strings (`_sc`, `_ssc`) in shapes taken from log and taxi
// corpora: a few hundred file paths, tens of thousands of client addresses,
// a unique id, a two-valued flag and a small tag set. `host_sc` holds a few
// hundred host names clustered by doc, as a time-ordered log has them, so
// predicted ordinals pack tight; `hosts_ssc` holds the same values, declared
// multi-valued. `mid_sc` holds 33-byte values, each in about
// 1.7 docs, whose dictionary would take about two thirds of the plain bytes:
// past the 1/2 budget, it stays plain. Cells index and flush, merge, sort by a
// column and fetch a column at scattered rows; each reports the column bytes
// per value of every field.
namespace {

constexpr int64_t STRCOL_DOCS = 2'000'000;
constexpr int32_t STRCOL_SEGMENTS = 4;
constexpr const char* FIELDS[] = {"path_sc", "ip_sc", "uuid_sc", "flag_sc", "tags_ssc", "host_sc", "hosts_ssc", "mid_sc"};

int64_t strColDocs() {
  return luxir::unit_tests ? LuxirTest::scaleTestWork(400) : STRCOL_DOCS;
}

void indexStrColDocs(CollectionHelper& helper, int64_t docs, int32_t segments) {
  helper.clear();
  auto iw = helper.getIndexWriter();
  std::string path, ip, uuid, host, mid;
  std::string_view tags[3];
  std::string tagText[3];
  for (int32_t s = 0; s < segments; s++) {
    Inverter& inv = iw->obtainInverter();
    auto& id = inv.getIndexHandler("id");
    auto& rnd = inv.getIndexHandler("rnd_i");
    auto& pathH = inv.getIndexHandler("path_sc");
    auto& ipH = inv.getIndexHandler("ip_sc");
    auto& uuidH = inv.getIndexHandler("uuid_sc");
    auto& flagH = inv.getIndexHandler("flag_sc");
    auto& tagsH = inv.getIndexHandler("tags_ssc");
    auto& hostH = inv.getIndexHandler("host_sc");
    auto& hostsH = inv.getIndexHandler("hosts_ssc");
    auto& midH = inv.getIndexHandler("mid_sc");
    int64_t begin = docs * s / segments, end = docs * (s + 1) / segments;
    for (int64_t doc = begin; doc < end; doc++) {
      SplitMix64 r((uint64_t)doc);
      inv.startDoc();
      id.index(inv, std::to_string(doc));
      rnd.index(inv, (int64_t)r.rint(1'000'000'000));
      path = std::format("/var/log/messages/host-{:03}-{}", r.rint(300), "frontend");
      pathH.index(inv, path);
      int64_t client = r.rint(20'000);
      ip = std::format("{}.{}.{}.{}", 10 + client % 200, client / 200 % 250, client % 7, client % 251);
      ipH.index(inv, ip);
      uuid = std::format("{:016x}-{:016x}", r(), r());
      uuidH.index(inv, uuid);
      flagH.index(inv, r.rint(10) ? std::string_view("N") : std::string_view("Y"));
      int64_t n = 1 + r.rint(3);
      for (int64_t t = 0; t < n; t++) {
        tagText[t] = std::format("tag{}", r.rint(50));
        tags[t] = tagText[t];
      }
      tagsH.index(inv, std::span<const std::string_view>(tags, (size_t)n));
      host = std::format("web-{:03}.dc1.example.internal", (doc / 5000 + r.rint(3)) % 300);
      hostH.index(inv, host);
      hostsH.index(inv, host);
      // 3 distinct values per 5 docs, in any segment.
      SplitMix64 m((uint64_t)(doc * 3 / 5) + 0x9e3779b97f4a7c15ull);
      mid = std::format("m{:016x}{:016x}", m(), m());
      midH.index(inv, mid);
      inv.finishDoc();
    }
    iw->releaseInverter(inv, true);
    iw->testDrain();
  }
  helper.commit();
}

// Bytes of a column's parts per stored value, summed over segments.
double columnBytesPerValue(CollectionHelper& helper, std::string_view field) {
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  int64_t bytes = 0, values = 0;
  for (const auto& seg : reader->segments()) {
    const auto* info = seg.postingsReader().fieldInfo(field);
    if (!info || !info->bytesColumn()) continue;
    const auto& column = *info->bytesColumn();
    bytes += (int64_t)(column.values.bytes + column.endOffsets.bytes + column.ordValues().bytes
                      + field_parts::ordBlockMetadata(column, info->numValues).bytes);
    values += info->numValues;
  }
  return values ? (double)bytes / (double)values : 0;
}

void reportColumnBytes(benchmark::State& state, CollectionHelper& helper) {
  for (const char* field : FIELDS) {
    std::string_view name(field);
    state.counters[std::string(name.substr(0, name.find('_'))) + "_B"] =
        columnBytesPerValue(helper, field);
  }
}

// The read cells share one index, built by the first of them.
void ensureSharedIndex(CollectionHelper& helper) {
  int64_t docs = strColDocs();
  std::vector<int32_t> shape;
  for (int32_t s = 0; s < STRCOL_SEGMENTS; s++)
    shape.push_back((int32_t)(docs * (s + 1) / STRCOL_SEGMENTS - docs * s / STRCOL_SEGMENTS));
  if (!helper.indexMatchesShape(shape)) indexStrColDocs(helper, docs, STRCOL_SEGMENTS);
}

}  // namespace

// Indexes and flushes one segment of every shape.
static void BM_StringColumnIndex(benchmark::State& state) {
  CollectionHelper helper("strcol_index_bm");
  int64_t docs = strColDocs();
  double secs = 0;
  for (auto _ : state) {
    auto t0 = std::chrono::steady_clock::now();
    indexStrColDocs(helper, docs, 1);
    double iterSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    secs += iterSecs;
    state.SetIterationTime(iterSecs);
  }
  reportColumnBytes(state, helper);
  state.counters["docs_rate"] = (double)docs * (double)state.iterations() / secs;
  helper.clear();
}
BENCHMARK(BM_StringColumnIndex)->UseManualTime()->Unit(benchmark::kMillisecond);

// Merges eight flushed segments into one.
static void BM_StringColumnMerge(benchmark::State& state) {
  CollectionHelper helper("strcol_merge_bm");
  int64_t docs = strColDocs();
  double secs = 0;
  for (auto _ : state) {
    state.PauseTiming();
    indexStrColDocs(helper, docs, 8);
    state.ResumeTiming();
    auto t0 = std::chrono::steady_clock::now();
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    if (!helper.submit(merge).success) {
      state.SkipWithError("merge failed");
      return;
    }
    double iterSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    secs += iterSecs;
    state.SetIterationTime(iterSecs);
  }
  reportColumnBytes(state, helper);
  state.counters["docs_rate"] = (double)docs * (double)state.iterations() / secs;
  helper.clear();
}
BENCHMARK(BM_StringColumnMerge)->UseManualTime()->Unit(benchmark::kMillisecond);

// Merges 16 small flushes, a quarter of the docs, into one. Each flush keeps
// ip_sc plain, as too few of its values repeat; merged they pay.
static void BM_StringColumnMergeFlushes(benchmark::State& state) {
  CollectionHelper helper("strcol_merge_flushes_bm");
  int64_t docs = strColDocs() / 4;
  double secs = 0;
  for (auto _ : state) {
    state.PauseTiming();
    indexStrColDocs(helper, docs, 16);
    state.ResumeTiming();
    auto t0 = std::chrono::steady_clock::now();
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    if (!helper.submit(merge).success) {
      state.SkipWithError("merge failed");
      return;
    }
    double iterSecs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    secs += iterSecs;
    state.SetIterationTime(iterSecs);
  }
  reportColumnBytes(state, helper);
  state.counters["docs_rate"] = (double)docs * (double)state.iterations() / secs;
  helper.clear();
}
BENCHMARK(BM_StringColumnMergeFlushes)->UseManualTime()->Unit(benchmark::kMillisecond);

// Sorts every document by a column (or by a random key, reading the column only
// for the hits) and fetches the column for the top `limit` rows.
static void BM_StringColumnRead(benchmark::State& state, const char* field, const char* sortField,
                                int32_t limit) {
  CollectionHelper helper("strcol_bm");
  ensureSharedIndex(helper);
  int64_t fingerprint = -1;
  for (auto _ : state) {
    auto req = localReq(LuxirTest::luxirNode->getSearchEngine());
    req->collection("strcol_bm");
    auto& top = req->topDocs("q").countLimit().allQuery().limit(limit).fields({"id", field});
    qb::sort(top, sortField, qb::ASC);
    req->execute(false);
    int64_t current = 0;
    for (const auto& batch : req->responses) {
      const auto* list = batch->proto.ops.at("q")->docList();
      const auto& ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
      for (const auto& id : ids) current = current * 31 + java_string_hashcode(id);
      const auto& column = list->columns.at(field).kind;
      if (const auto* values = std::get_if<api::ColStr>(&column)) {
        for (const auto& value : values->v) current = current * 31 + java_string_hashcode(value);
      }
    }
    benchmark::DoNotOptimize(current);
    if (fingerprint != -1 && fingerprint != current) {
      state.SkipWithError("results changed between iterations");
      return;
    }
    fingerprint = current;
  }
  state.counters["fp"] = (double)(fingerprint & 0xffffff);
  reportColumnBytes(state, helper);
}
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_path, "path_sc", "path_sc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_ip, "ip_sc", "ip_sc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_uuid, "uuid_sc", "uuid_sc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_flag, "flag_sc", "flag_sc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_tags, "tags_ssc", "tags_ssc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_host, "host_sc", "host_sc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, sort_hosts, "hosts_ssc", "hosts_ssc", 100);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_path, "path_sc", "rnd_i", 1000);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_ip, "ip_sc", "rnd_i", 1000);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_uuid, "uuid_sc", "rnd_i", 1000);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_tags, "tags_ssc", "rnd_i", 1000);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_host, "host_sc", "rnd_i", 1000);
LUXIR_BENCHMARK_CAPTURE(BM_StringColumnRead, fetch_hosts, "hosts_ssc", "rnd_i", 1000);
