// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <cstdio>
#include <random>
#include <regex>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "luxir/index/OrdColWriter.h"
#include "luxir/reader/OrdColReader.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Format = OrdColWriterSettings::FormatOverride;

class FormatGuard {
  Format saved;

public:
  explicit FormatGuard(Format value) : saved(OrdColWriterSettings::setFormatOverrideForTests(value)) {}
  ~FormatGuard() { OrdColWriterSettings::setFormatOverrideForTests(saved); }
};

std::string term(int32_t value) {
  char buf[16];
  snprintf(buf, sizeof(buf), "t%06d", value);
  return buf;
}

enum class Shape { SORTED, CLUSTERED, RANDOM, CONSTANT, SPARSE };

// The stored value (0 = none, else a term number + 1) of each doc.
std::vector<int32_t> shapeValues(Shape shape, int32_t count, uint32_t seed) {
  std::mt19937 random(seed);
  std::vector<int32_t> values((size_t)count);
  int32_t value = 0;
  int32_t left = 0;
  for (int32_t doc = 0; doc < count; doc++) {
    switch (shape) {
      case Shape::SORTED: values[(size_t)doc] = 1 + doc * 37 / count; break;
      case Shape::RANDOM: values[(size_t)doc] = 1 + (int32_t)(random() % 3000); break;
      case Shape::CONSTANT: values[(size_t)doc] = 1; break;
      case Shape::CLUSTERED:
      case Shape::SPARSE:
        if (left == 0) {
          left = 16 + (int32_t)(random() % 49);
          value = 1 + (int32_t)(random() % 200);
          // Sparse columns alternate runs of values with runs of missing docs.
          if (shape == Shape::SPARSE && random() % 2 == 0) value = 0;
        }
        values[(size_t)doc] = value;
        left--;
        break;
    }
  }
  return values;
}

// Indexes `values` as a single-valued column (multi = false) or as a
// two-valued set column, and checks every read path of the ord column
// against them.
void verifyRoundTrip(const std::vector<int32_t>& values, bool multi) {
  SCOPED_TRACE(multi ? "multi" : "single");
  FormatGuard guard(Format::RUNS);
  TestIndex index;
  TestField field(index, multi ? "runs_ss" : "runs_s");
  field.startIndexing();
  int32_t count = (int32_t)values.size();
  for (int32_t doc = 0; doc < count; doc++) {
    int32_t value = values[(size_t)doc];
    if (value == 0) continue;
    if (multi) field.addStrings(doc, {term(value), term(value + 5000)});
    else field.add(doc, term(value));
  }
  index.flush();
  field.startReading();
  ASSERT_NE(-1, field.nextDoc());
  ASSERT_EQ(field_parts::OrdMode::RUNS, field.fieldInfo().ordColumn()->mode);
  OrdColReader& reader = *field.ordReader;
  ASSERT_TRUE(reader.runEncoded());

  // Terms sort, so a term's ord is its rank among the distinct values.
  std::vector<int32_t> distinct;
  for (int32_t value : values) {
    if (value != 0) {
      distinct.push_back(value);
      if (multi) distinct.push_back(value + 5000);
    }
  }
  std::sort(distinct.begin(), distinct.end());
  distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
  auto ordOf = [&](int32_t value) {
    return value == 0 ? 0 : (int32_t)(std::lower_bound(distinct.begin(), distinct.end(), value)
                                      - distinct.begin()) + 1;
  };

  std::vector<std::vector<int32_t>> seen((size_t)count);
  OrdColReader::Iterator iter(reader);
  for (int32_t doc = iter.advance(0); doc < count; doc = iter.advance(doc + 1)) {
    auto [start, end] = reader.multiValued() ? reader.getStartEndValueRank(iter.rank()) : std::pair<int64_t, int64_t>(0, 1);
    for (int64_t rank = start; rank < end; rank++) {
      seen[(size_t)doc].push_back(reader.multiValued() ? iter.values().valueAt(rank) : iter.value());
    }
  }
  for (int32_t doc = 0; doc < count; doc++) {
    int32_t value = values[(size_t)doc];
    std::vector<int32_t> expected;
    if (value != 0) expected.push_back(ordOf(value));
    if (value != 0 && multi) expected.push_back(ordOf(value + 5000));
    ASSERT_EQ(expected, seen[(size_t)doc]) << doc;
  }
  if (multi) return;

  // Point reads in descending, ascending and strided order, through the
  // stateless read and through a run cursor. Trailing docs without a value
  // are past the segment's last doc.
  count = std::min(count, field.currentSegment()->maxDoc());
  OrdColReader::PointOrds points(reader);
  for (int32_t doc = count - 1; doc >= 0; doc--) {
    ASSERT_EQ(ordOf(values[(size_t)doc]), reader.ordAt(doc)) << doc;
  }
  for (int32_t step : {1, 7, 129, 4093}) {
    for (int32_t doc = 0; doc < count; doc += step) {
      ASSERT_EQ(ordOf(values[(size_t)doc]), points.ordAt(doc)) << doc << " step " << step;
    }
  }
  // Bulk frames of a docid-indexed column, including the tail.
  if (!reader.docIdIndexed()) return;
  ASSERT_EQ(count, reader.encodedValues());
  uint32_t frame[OrdColReader::BULK_SIZE];
  for (int64_t start = 0; start < count; start += OrdColReader::BULK_SIZE) {
    uint32_t n = (uint32_t)std::min<int64_t>(OrdColReader::BULK_SIZE, count - start);
    reader.unpack(start, n, frame);
    for (uint32_t i = 0; i < n; i++) {
      ASSERT_EQ((uint32_t)ordOf(values[(size_t)(start + i)]), frame[i]) << start + i;
    }
  }
}

} // namespace

class OrdColRunsTest : public LuxirTest {};

TEST_F(OrdColRunsTest, roundTripsEveryShape) {
  // 9001 docs: two full 4096-value blocks and a tail block that ends inside
  // a 128-value frame.
  for (Shape shape : {Shape::SORTED, Shape::CLUSTERED, Shape::RANDOM, Shape::CONSTANT, Shape::SPARSE}) {
    SCOPED_TRACE((int)shape);
    auto values = shapeValues(shape, 9001, 7);
    verifyRoundTrip(values, false);
    verifyRoundTrip(values, true);
  }
  verifyRoundTrip({5}, false);
  verifyRoundTrip({0, 3, 3, 0, 0, 0, 2}, false);
}

TEST_F(OrdColRunsTest, automaticSelectionPrefersLongRunsOnly) {
  auto modeOf = [](Shape shape) {
    TestIndex index;
    TestField field(index, "auto_s");
    field.startIndexing();
    auto values = shapeValues(shape, 20000, 3);
    for (int32_t doc = 0; doc < (int32_t)values.size(); doc++) {
      if (values[(size_t)doc] != 0) field.add(doc, term(values[(size_t)doc]));
    }
    index.flush();
    field.startReading();
    EXPECT_NE(-1, field.nextDoc());
    return field.fieldInfo().ordColumn()->mode;
  };
  EXPECT_EQ(field_parts::OrdMode::RUNS, modeOf(Shape::SORTED));
  EXPECT_EQ(field_parts::OrdMode::RUNS, modeOf(Shape::CLUSTERED));
  EXPECT_EQ(field_parts::OrdMode::DIRECT, modeOf(Shape::CONSTANT));  // no bytes
  EXPECT_EQ(field_parts::OrdMode::RUNS, modeOf(Shape::SPARSE));
  EXPECT_EQ(field_parts::OrdMode::DIRECT, modeOf(Shape::RANDOM));
  EXPECT_TRUE(OrdColumnFormat::preferRuns(4096, 256, 100, 200));
  EXPECT_FALSE(OrdColumnFormat::preferRuns(4096, 257, 100, 200));  // runs too short
  EXPECT_FALSE(OrdColumnFormat::preferRuns(4096, 33, 101, 200));   // saves too little
  EXPECT_TRUE(OrdColumnFormat::preferRuns(4096, 32, 328, 200));    // long runs may cost 1/4 bit a value more
  EXPECT_FALSE(OrdColumnFormat::preferRuns(4096, 32, 329, 200));
  EXPECT_FALSE(OrdColumnFormat::preferRuns(4096, 1, 32, 0));       // the other layout has no bytes
}

// A sorted column of few terms: most blocks are one run, which PREDICTED
// also stores in its descriptor alone.
TEST_F(OrdColRunsTest, sortedFewTermColumnsTakeRuns) {
  constexpr int32_t count = 49920;
  // 390 terms are batches of 128 docs, which fit 0-bit PREDICTED blocks.
  for (int32_t terms : {2, 8, 100, 390}) {
    SCOPED_TRACE(terms);
    auto value = [&](int64_t doc) { return (int32_t)(terms == 390 ? doc / 128 : doc * terms / count); };
    TestIndex index;
    TestField field(index, "few_s");
    field.startIndexing();
    for (int32_t doc = 0; doc < count; doc++) field.add(doc, term(value(doc)));
    index.flush();
    field.startReading();
    ASSERT_NE(-1, field.nextDoc());
    const auto& column = *field.fieldInfo().ordColumn();
    ASSERT_EQ(field_parts::OrdMode::RUNS, column.mode);
    // At most one block per term boundary has a payload: 32 frames, its run
    // ends and their residuals.
    if (terms <= 8) {
      EXPECT_LE(column.valuesBytes, (uint64_t)(terms - 1) * (64 + 2 * 2 + 1));
    }
    OrdColReader::RunCursor cursor(*field.ordReader);
    int32_t runs = 0, last = 0;
    for (int64_t at = 0; at < count; at = cursor.end) {
      cursor.seek(at);
      ASSERT_EQ((uint32_t)(value(at) + 1), cursor.value);
      ASSERT_EQ((uint32_t)(value(cursor.end - 1) + 1), cursor.value);
      runs += (int32_t)cursor.value != last;
      last = (int32_t)cursor.value;
    }
    EXPECT_EQ(terms, runs);
  }
}

// Every consumer of a run-encoded column answers as it does for a direct
// column, walking runs or values.
class OrdColRunsConsumerTest : public LuxirTest {
protected:
  CollectionHelper helper;

  // Three segments of clustered keyword values, some docs deleted.
  void index(Format format) {
    FormatGuard guard(format);
    helper.clear();
    auto cats = shapeValues(Shape::CLUSTERED, 6000, 11);
    auto sparse = shapeValues(Shape::SPARSE, 6000, 12);
    auto sorted = shapeValues(Shape::SORTED, 6000, 13);
    for (int32_t segment = 0; segment < 3; segment++) {
      std::vector<Doc> docs;
      for (int32_t doc = segment * 2000; doc < (segment + 1) * 2000; doc++) {
        Doc d = flatdoc("id", std::to_string(doc), "cat_s", term(cats[(size_t)doc]),
                        "sorted_s", term(sorted[(size_t)doc]), "n_i", (int64_t)(doc % 97),
                        "gate_s", doc % 10 < 3 ? "wide" : "other",
                        "tags_ss", std::vector<std::string>{term(cats[(size_t)doc]), term(sorted[(size_t)doc])});
        if (sparse[(size_t)doc] != 0) appendFlat(d, "sparse_s", term(sparse[(size_t)doc]));
        if (doc % 499 == 0) appendFlat(d, "rare_s", "yes");
        docs.push_back(std::move(d));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    std::vector<std::string> deleted;
    for (int32_t doc = 0; doc < 6000; doc += 41) deleted.push_back(std::to_string(doc));
    ASSERT_TRUE(helper.deleteByIds(deleted, UpdateMessage::COMMIT).success);
  }

  std::string run(const std::string& json) {
    auto req = localReq(luxirNode->getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(false);
    EXPECT_OK(req);
    return std::regex_replace(renderSearchResponseBody(req->responses.at(0)->proto),
                              std::regex("\"commit\":\"[^\"]*\",?"), "");
  }

  static std::vector<std::string> requests() {
    std::vector<std::string> out;
    auto top = [](const std::string& query, const std::string& rest) {
      return R"j({"ops":{"q":{"top_docs":{"query":")j" + query + "\"," + rest + "}}}}";
    };
    for (std::string query : {"*:*", "gate_s:wide", "rare_s:yes", "gate_s:other"}) {
      for (std::string field : {"cat_s", "sorted_s", "sparse_s", "tags_ss"}) {
        // Terms, terms + metric, nested terms, cardinality.
        out.push_back(top(query, R"j("limit":0,"ops":{"f":{"field_facet":{"field":")j" + field
                                  + R"j(","limit":-1,"missing":true}}})j"));
        out.push_back(top(query, R"j("limit":0,"ops":{"f":{"field_facet":{"field":")j" + field
                                  + R"j(","limit":-1,"ops":{"s":"sum(n_i)","m":"max(n_i)"}}}})j"));
        out.push_back(top(query, R"j("limit":0,"ops":{"f":{"field_facet":{"field":")j" + field
                                  + R"j(","limit":5,"ops":{"sub":{"field_facet":{"field":"sorted_s","limit":-1}}}}}})j"));
        out.push_back(top(query, R"j("limit":0,"ops":{"c":"cardinality()j" + field + R"j()","e":"cardinality()j"
                                  + field + R"j(,40000)"})j"));
      }
      for (std::string field : {"cat_s", "sparse_s", "sorted_s"}) {
        // Sort both ways, with values and a tie break, and collapse.
        for (std::string dir : {"asc", "desc"}) {
          out.push_back(top(query, R"j("limit":50,"sort":[")j" + field + " " + dir
                                    + R"j(","id asc"],"fields":["id",")j" + field + R"j("])j"));
        }
        // A lone key can skip a segment by its ordinal interval. Its ties
        // order by doc, which a merge changes, so only the values compare.
        for (std::string dir : {"asc", "desc"}) {
          out.push_back(top(query, R"j("limit":7,"sort":")j" + field + " " + dir
                                    + R"j(","fields":[")j" + field + R"j("])j"));
        }
        out.push_back(top(query, R"j("limit":20,"sort":"id asc","collapse":")j" + field
                                  + R"j(","fields":["id",")j" + field + R"j("])j"));
      }
    }
    return out;
  }

  // Each request's answer, and how many segment walks went by runs.
  std::vector<std::string> answers(int64_t* runWalks = nullptr) {
    std::atomic<int64_t> walks{0};
    SearchOverridesGuard count(ordRunWalksForTests);
    ordRunWalksForTests = &walks;
    std::vector<std::string> out;
    for (const auto& request : requests()) out.push_back(run(request));
    if (runWalks != nullptr) *runWalks = walks.load();
    return out;
  }
};

TEST_F(OrdColRunsConsumerTest, runsAnswerAsDirectAcrossStrategiesAndMerge) {
  index(Format::DIRECT);
  auto direct = answers();
  index(Format::RUNS);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (const auto& segment : reader->segments()) {
    ASSERT_EQ(field_parts::OrdMode::RUNS, segment.postingsReader().fieldInfo("cat_s")->ordColumn()->mode);
  }
  int64_t runWalks = 0;
  auto runs = answers(&runWalks);
  EXPECT_GT(runWalks, 0);
  std::vector<std::string> valueWalk;
  {
    SearchOverridesGuard walk(disableOrdRunWalksForTests);
    disableOrdRunWalksForTests = true;
    valueWalk = answers(&runWalks);
    EXPECT_EQ(0, runWalks);
  }
  auto requestList = requests();
  for (size_t i = 0; i < direct.size(); i++) {
    EXPECT_EQ(std::string::npos, direct[i].find("\"error\"")) << direct[i];
    EXPECT_EQ(direct[i], runs[i]) << requestList[i];
    EXPECT_EQ(direct[i], valueWalk[i]) << requestList[i];
  }

  // Each counting strategy and counter over the run walk.
  for (auto strategy : {FieldFacetStrategy::COLUMN_DOMAIN, FieldFacetStrategy::COLUMN_COMPLEMENT}) {
    for (auto counter : {FacetCounterMode::AUTO, FacetCounterMode::FORCE_VECTOR, FacetCounterMode::FORCE_HASH,
                         FacetCounterMode::SKINNY_LOCAL, FacetCounterMode::SPAN_GLOBAL, FacetCounterMode::SPAN_LOCAL}) {
      SearchOverridesGuard pin(forcedFieldFacetStrategy, forcedFacetCounterMode);
      forcedFieldFacetStrategy = strategy;
      forcedFacetCounterMode = counter;
      for (size_t i = 0; i < requestList.size(); i++) {
        if (requestList[i].find("field_facet") == std::string::npos) continue;
        EXPECT_EQ(direct[i], run(requestList[i])) << requestList[i] << " " << (int)strategy << " " << (int)counter;
      }
    }
  }

  // After a merge to one segment.
  {
    FormatGuard guard(Format::RUNS);
    CollectionHelper::UpdateBuilder request;
    request.commit(true, 1);
    ASSERT_TRUE(helper.submit(request).success);
  }
  auto merged = answers();
  for (size_t i = 0; i < direct.size(); i++) EXPECT_EQ(direct[i], merged[i]) << requestList[i];
}

// A merge that writes documents in index sort order reads its sources' run
// columns out of order.
TEST_F(OrdColRunsConsumerTest, indexSortedMergeAnswersAsDirect) {
  std::vector<std::string> expected;
  // Other suites share the collection.
  auto unsort = scope_guard([&] { helper.clear(); SchemaBuilder().set(helper.collection()); });
  for (auto format : {Format::DIRECT, Format::RUNS}) {
    index(format);
    SchemaBuilder schema;
    schema.indexSort("cat_s");
    schema.set(helper.collection());
    FormatGuard guard(format);
    CollectionHelper::UpdateBuilder request;
    request.commit(true, 1);
    ASSERT_TRUE(helper.submit(request).success);
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    ASSERT_NE("", helper.getIndexWriter()->stats(true, false).segmentStats.front().indexSort);
    if (format == Format::DIRECT) expected = answers();
    else EXPECT_EQ(expected, answers());
  }
}
