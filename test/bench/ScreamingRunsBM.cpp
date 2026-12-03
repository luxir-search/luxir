// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Presence bitmaps (screaming::BitSet) over the shapes index sort and
// time-partitioned ingest produce, and the queries that read them.
//
// Micro cases build one bitmap per shape and time a bitmap operation; the
// "bytes" counter is its encoded size. Range operations (fill a FixedBitSet,
// walk the ranges) use the bitmap's range API where it has one and a doc walk
// otherwise, so the same file measures a build without it.
//
// End-to-end cases index three sparse int columns, each present on half the
// docs or so: clustered (alternating spans of a few thousand docs), sorted
// (the first 60% of each segment, as under an index sort that puts docs with
// the field first) and random (every other doc at random, the control), and
// run exists filters, facets and sums over them.

#include <random>
#include <string>
#include <vector>

#include "bench/luxir_bench.h"
#include "luxir/search/FilterCache.h"
#include "luxir/store/IndexFormat.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"

using namespace luxir;
using namespace luxir::test;

namespace {

enum class Shape { SPARSE, DENSE, CLUSTERED, SORTED, SHORT_RUNS };

std::vector<int32_t> shapeDocs(Shape shape, int32_t maxDoc) {
  std::mt19937_64 random(7);
  std::vector<int32_t> docs;
  switch (shape) {
    case Shape::SPARSE:  // 1 doc in 100: arrays
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        if (random() % 100 == 0) docs.push_back(doc);
      }
      break;
    case Shape::DENSE:  // half the docs at random: bitmaps
      for (int32_t doc = 0; doc < maxDoc; doc++) {
        if (random() & 1) docs.push_back(doc);
      }
      break;
    case Shape::CLUSTERED:  // alternating spans of 1 to 4000 docs: runs
    case Shape::SHORT_RUNS:  // alternating spans of 1 to 16 docs: too many runs, bitmaps
    {
      int32_t span = shape == Shape::CLUSTERED ? 4000 : 16;
      bool present = true;
      for (int32_t doc = 0; doc < maxDoc;) {
        int32_t len = 1 + (int32_t)(random() % (uint64_t)span);
        for (int32_t d = doc; d < std::min(maxDoc, doc + len); d++) {
          if (present) docs.push_back(d);
        }
        doc += len;
        present = !present;
      }
      break;
    }
    case Shape::SORTED:  // the first 60%: full buckets and one run
      for (int32_t doc = 0; doc < maxDoc * 3 / 5; doc++) docs.push_back(doc);
      break;
  }
  return docs;
}

struct ShapeSet {
  int32_t maxDoc;
  std::string bytes;
  screaming::BitSet set;
  int32_t card;

  ShapeSet(Shape shape, int32_t maxDoc) : maxDoc(maxDoc) {
    std::ostringstream out;
    screaming::StringStreamBuilder builder(out);
    auto docs = shapeDocs(shape, maxDoc);
    for (int32_t doc : docs) builder.add(doc);
    builder.flush();
    bytes = out.str();
    set = screaming::BitSet(bytes.data() + bytes.size());
    card = (int32_t)docs.size();
  }
};

// Fills the set into filled a window at a time, as a window consumer does:
// from the bitmap's containers where it can, else a doc walk that keeps its
// iterator across windows (what ExistsQuery's window fill did).
template <class S>
void fillWindows(const S& set, screaming::FixedBitSet& filled, int32_t window) {
  int32_t maxDoc = filled.size();
  typename S::Iterator it(set);
  if constexpr (requires { it.fillWindow(std::span<uint64_t>(), 0, 0); }) {
    for (int32_t min = 0; min < maxDoc; min += window) {
      int32_t max = std::min(maxDoc, min + window);
      it.fillWindow(std::span<uint64_t>(filled.words + min / 64, (size_t)(max - min + 63) / 64), min, max);
    }
  } else {
    for (int32_t min = 0; min < maxDoc; min += window) {
      int32_t max = std::min(maxDoc, min + window);
      int32_t doc = it.val();
      if (doc < min) doc = it.advance(min);
      for (; doc < max; doc = it.next()) filled.set(doc);
    }
  }
}

// Calls fn(begin, end) per maximal range of consecutive members.
template <class S, class F>
void ranges(const S& set, F&& fn) {
  if constexpr (requires { set.forEachRange(fn); }) {
    set.forEachRange(fn);
  } else {
    typename S::Iterator it(set);
    int32_t begin = -1, end = -1;
    for (int32_t doc = it.next(); doc != screaming::BitSet::END; doc = it.next()) {
      if (doc != end) {
        if (begin >= 0) fn(begin, end);
        begin = doc;
      }
      end = doc + 1;
    }
    if (begin >= 0) fn(begin, end);
  }
}

enum class Op { ITERATE, ADVANCE, INTERSECT, FILL, RANGES };

void BM_ScreamingOp(benchmark::State& state, Shape shape, Op op) {
  int32_t maxDoc = unit_tests ? 3 * 65536 + 1000 : 32 * 65536;
  ShapeSet s(shape, maxDoc);
  screaming::RAMFixedBitSet other(maxDoc);
  std::mt19937_64 random(11);
  for (int32_t doc = 0; doc < maxDoc; doc++) {
    if (random() & 1) other.set(doc);
  }
  std::vector<int32_t> strides(4096);
  for (auto& stride : strides) stride = 1 + (int32_t)(random() % 256);
  screaming::RAMFixedBitSet filled(maxDoc);
  constexpr int32_t WINDOW = 4096;

  int64_t check = 0;
  for (auto _ : state) {
    check = 0;
    switch (op) {
      case Op::ITERATE: {
        screaming::BitSet::Iterator it(s.set);
        for (int32_t doc = it.next(); doc != screaming::BitSet::END; doc = it.next()) check += doc;
        break;
      }
      case Op::ADVANCE: {
        screaming::BitSet::Iterator it(s.set);
        int32_t target = 0;
        for (size_t i = 0;; i++) {
          target += strides[i & (strides.size() - 1)];
          int32_t doc = it.advance(target);
          if (doc == screaming::BitSet::END) break;
          check += it.rank();
          target = doc;
        }
        break;
      }
      case Op::INTERSECT:
        check = s.set.intersectionCardinality(other);
        break;
      case Op::FILL: {
        std::memset(filled.words, 0, screaming::FixedBitSet::sizeInWords(maxDoc) * 8);
        fillWindows(s.set, filled, WINDOW);
        check = filled.card();
        break;
      }
      case Op::RANGES:
        ranges(s.set, [&](int32_t begin, int32_t end) { check += end - begin; });
        break;
    }
    benchmark::DoNotOptimize(check);
  }
  if (op == Op::FILL || op == Op::RANGES) {
    EXPECT_EQ(s.card, check);
  }
  state.counters["bytes"] = (double)s.bytes.size();
  state.counters["card"] = s.card;
  state.SetItemsProcessed((int64_t)state.iterations() * s.card);
}

#define SCREAMING_OPS(name, shape) \
  LUXIR_BENCHMARK_CAPTURE(BM_ScreamingOp, name##_iterate, shape, Op::ITERATE); \
  LUXIR_BENCHMARK_CAPTURE(BM_ScreamingOp, name##_advance, shape, Op::ADVANCE); \
  LUXIR_BENCHMARK_CAPTURE(BM_ScreamingOp, name##_intersect, shape, Op::INTERSECT); \
  LUXIR_BENCHMARK_CAPTURE(BM_ScreamingOp, name##_fill, shape, Op::FILL); \
  LUXIR_BENCHMARK_CAPTURE(BM_ScreamingOp, name##_ranges, shape, Op::RANGES)

SCREAMING_OPS(sparse, Shape::SPARSE);
SCREAMING_OPS(dense, Shape::DENSE);
SCREAMING_OPS(clustered, Shape::CLUSTERED);
SCREAMING_OPS(sorted, Shape::SORTED);
SCREAMING_OPS(short_runs, Shape::SHORT_RUNS);

// Sparse int columns clustered, sorted and random, plus dense cat_i (20
// values) and val_i. 1% of docs are deleted when deletes is set.
struct PresenceFixture {
  static constexpr int32_t numSegments = 4;
  std::string collectionName;
  CollectionHelper helper;
  int64_t numDocs = unit_tests ? LuxirTest::scaleTestWork(800) : 2000000;

  static std::string name(bool deletes) {
    return std::string(deletes ? "screaming_runs_deleted_bm_v" : "screaming_runs_bm_v")
        + std::to_string(IndexFormat::VERSION);
  }

  explicit PresenceFixture(bool deletes) : collectionName(name(deletes)), helper(collectionName) {
    std::array<int32_t, numSegments> shape;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      shape[segment] = (int32_t)(numDocs * (segment + 1) / numSegments - numDocs * segment / numSegments);
    }
    int64_t liveDocs = numDocs - (deletes ? (numDocs + 99) / 100 : 0);
    if (helper.indexMatchesShape(shape)) {
      auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
      if (reader->liveDocs() == liveDocs) {
        disableFilterCache();
        return;
      }
    }
    auto& node = helper.getNode();
    node.deleteCollection(collectionName);
    helper = CollectionHelper(node, collectionName);
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(1000);
    std::mt19937_64 random(23);
    int64_t doc = 0;
    for (int32_t segment = 0; segment < numSegments; segment++) {
      auto& inv = writer->obtainInverter();
      auto& id = inv.getIndexHandler("id");
      auto& clustered = inv.getIndexHandler("clustered_i");
      auto& sorted = inv.getIndexHandler("sorted_i");
      auto& rand = inv.getIndexHandler("random_i");
      auto& cat = inv.getIndexHandler("cat_i");
      auto& val = inv.getIndexHandler("val_i");
      int64_t start = doc, end = start + shape[segment];
      bool inSpan = true;
      int64_t spanEnd = start;
      for (; doc < end; doc++) {
        if (doc >= spanEnd) {
          inSpan = !inSpan;
          spanEnd = doc + 1000 + (int64_t)(random() % 5000);
        }
        inv.startDoc();
        id.index(inv, std::to_string(doc));
        if (inSpan) clustered.index(inv, (int64_t)(random() % 50));
        if (doc - start < shape[segment] * 3 / 5) sorted.index(inv, (int64_t)(random() % 50));
        if (random() & 1) rand.index(inv, (int64_t)(random() % 50));
        cat.index(inv, (int64_t)(random() % 20));
        val.index(inv, (int64_t)(random() % 1000));
        inv.finishDoc();
      }
      writer->releaseInverter(inv, true);
      helper.commit();
    }
    if (deletes) {
      std::vector<std::string> ids;
      for (int64_t i = 0; i < numDocs; i += 100) ids.push_back(std::to_string(i));
      auto result = helper.deleteByIds(ids, UpdateMessage::COMMIT);
      EXPECT_TRUE(result.success) << result.error_message;
    }
    EXPECT_EQ(liveDocs, writer->snapshots.readers.getReader()->liveDocs());
    disableFilterCache();
  }

  // Every iteration builds its filter domains rather than reusing cached ones.
  void disableFilterCache() {
    if (auto cache = helper.getIndexWriter()->snapshots.readers.filterCache) cache->resize(0);
  }
};

enum class PresenceCase { EXISTS_COUNT, EXISTS_AND_COUNT, EXISTS_FACET, FACET, FILTERED_FACET, FILTERED_SUM };

void BM_PresenceQuery(benchmark::State& state, std::string field, PresenceCase query, bool deletes) {
  PresenceFixture fixture(deletes);
  int64_t fingerprint = 0;
  for (auto _ : state) {
    auto req = localReq(fixture.helper.getSearchEngine());
    req->collection(fixture.collectionName);
    auto& docs = req->topDocs("q");
    docs.limit(0).countLimit();
    switch (query) {
      case PresenceCase::EXISTS_COUNT:
        docs.exprQuery(field + ":*");
        break;
      case PresenceCase::EXISTS_AND_COUNT:
        docs.exprQuery("+" + field + ":* +cat_i:[0 TO 9]");
        break;
      case PresenceCase::EXISTS_FACET:
        docs.exprQuery(field + ":*");
        docs.facet("f", "cat_i").limit(5);
        break;
      case PresenceCase::FACET:
        docs.allQuery();
        docs.facet("f", field).limit(5);
        break;
      case PresenceCase::FILTERED_FACET:
        docs.exprQuery("cat_i:[0 TO 9]");
        docs.facet("f", field).limit(5);
        break;
      case PresenceCase::FILTERED_SUM:
        docs.exprQuery("cat_i:[0 TO 9]");
        docs.sum("s", field);
        break;
    }
    req->execute(false);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    fingerprint = req->getMatchCount();
    benchmark::DoNotOptimize(req->responses[0]->proto);
  }
  state.counters["matches"] = (double)fingerprint;
  state.SetItemsProcessed((int64_t)state.iterations() * fixture.numDocs);
}

#define PRESENCE_QUERIES(field) \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_exists_count, #field "_i", PresenceCase::EXISTS_COUNT, true); \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_exists_and_count, #field "_i", PresenceCase::EXISTS_AND_COUNT, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_exists_facet, #field "_i", PresenceCase::EXISTS_FACET, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_facet, #field "_i", PresenceCase::FACET, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_filtered_facet, #field "_i", PresenceCase::FILTERED_FACET, false); \
  LUXIR_BENCHMARK_CAPTURE(BM_PresenceQuery, field##_filtered_sum, #field "_i", PresenceCase::FILTERED_SUM, false)

PRESENCE_QUERIES(clustered);
PRESENCE_QUERIES(sorted);
PRESENCE_QUERIES(random);

} // namespace
