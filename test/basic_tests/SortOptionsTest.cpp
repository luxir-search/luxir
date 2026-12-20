// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Elasticsearch-style sort options: `missing` (_first, _last, or a literal)
// and multi-value `mode` (min, max, sum, avg, median).

#include <gtest/gtest.h>

#include <cmath>
#include <string>
#include <vector>

#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

class SortOptionsTest : public LuxirTest {
protected:
  // Run one top-docs request whose sort list is `sort` (JSON).
  LocalReqHandle search(CollectionHelper& helper, const std::string& sort,
                        int64_t limit = 10, bool parallel = true,
                        const std::string& extra = "") {
    auto req = localReq(helper.getSearchEngine());
    std::string body = R"({"limit":)" + std::to_string(limit)
        + R"(,"fields":["id"],"sort":)" + sort + extra + "}";
    parseQueryRequest(body, req->rawRequest(), req->mr);
    req->collection("main");
    req->execute(parallel);
    return req;
  }

  // The ranked ids, which the parallel lane (per-segment collectors merged)
  // and the serial lane (one collector across segments) must agree on.
  std::vector<std::string> ids(CollectionHelper& helper, const std::string& sort,
                               int64_t limit = 10) {
    std::vector<std::string> lanes[2];
    for (bool parallel : {true, false}) {
      auto req = search(helper, sort, limit, parallel);
      EXPECT_TRUE(req->ok()) << sort << ": " << req->errorMsg();
      const auto* docs = req->docList("q");
      const auto* col = docs == nullptr ? nullptr : docs->columns.find("id");
      if (col == nullptr) continue;
      for (auto id : std::get<api::ColStr>(col->kind).v) lanes[parallel].emplace_back(id);
    }
    EXPECT_EQ(lanes[1], lanes[0]) << sort;
    return lanes[1];
  }

  std::string error(CollectionHelper& helper, const std::string& sort,
                    const std::string& extra = "") {
    auto req = search(helper, sort, 10, true, extra);
    EXPECT_FALSE(req->ok()) << sort;
    EXPECT_EQ(ErrorKind::INVALID_REQUEST, req->errorKind()) << sort;
    return req->errorMsg();
  }

  void checkStringMissing(const std::string& field, bool segmented);

  // One doc per segment, so every comparison also crosses segments.
  static void indexSegments(CollectionHelper& helper, const std::vector<Doc>& docs) {
    for (const auto& doc : docs) helper.index(doc, UpdateMessage::COMMIT);
  }
};

using V = std::vector<std::string>;

TEST_F(SortOptionsTest, numericMissingEdgesAndLiteral) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "ten", "price_i", 10),
                         flatdoc("id", "five", "price_i", 5),
                         flatdoc("id", "none")});

  auto clause = [](std::string dir, std::string missing) {
    return R"({"field":"price_i","dir":")" + dir + R"(","missing":)" + missing + "}";
  };
  EXPECT_EQ((V{"five", "ten", "none"}), ids(helper, clause("asc", R"("_last")")));
  EXPECT_EQ((V{"ten", "five", "none"}), ids(helper, clause("desc", R"("_last")")));
  EXPECT_EQ((V{"none", "five", "ten"}), ids(helper, clause("asc", R"("_first")")));
  EXPECT_EQ((V{"none", "ten", "five"}), ids(helper, clause("desc", R"("_first")")));
  EXPECT_EQ((V{"five", "none", "ten"}), ids(helper, clause("asc", "7")));
  EXPECT_EQ((V{"ten", "none", "five"}), ids(helper, clause("desc", "7")));
  // A literal equal to a value ties with it; index order breaks the tie.
  EXPECT_EQ((V{"five", "none", "ten"}), ids(helper, clause("asc", "5")));
  EXPECT_EQ((V{"none", "five", "ten"}), ids(helper, clause("asc", "-1")));
  // Paging over the literal keeps one consistent order.
  EXPECT_EQ((V{"five"}), ids(helper, clause("asc", "7"), 1));
}

TEST_F(SortOptionsTest, dateAndDoubleLiterals) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "y2020", "when_dt", "2020-01-01", "x_d", 1.5),
                         flatdoc("id", "y2024", "when_dt", "2024-01-01", "x_d", 2.5),
                         flatdoc("id", "none")});
  EXPECT_EQ((V{"y2020", "none", "y2024"}),
            ids(helper, R"({"field":"when_dt","missing":"2022-06-01"})"));
  EXPECT_EQ((V{"y2020", "none", "y2024"}),
            ids(helper, R"({"field":"x_d","missing":2.0})"));
  EXPECT_EQ((V{"none", "y2024", "y2020"}),
            ids(helper, R"({"field":"x_d","dir":"desc","missing":9})"));
}

// Global ords cannot place a literal no segment holds, so string literals
// compare per segment; check both a single-segment and a multi-segment index,
// for an indexed field and a column-only one.
void SortOptionsTest::checkStringMissing(const std::string& field, bool segmented) {
  CollectionHelper helper;
  std::vector<Doc> docs{flatdoc("id", "pear", field, "pear"),
                        flatdoc("id", "apple", field, "apple"),
                        flatdoc("id", "none")};
  if (segmented) {
    indexSegments(helper, docs);
  } else {
    for (const auto& doc : docs) helper.index(doc, UpdateMessage::NO_COMMIT);
    helper.commit();
  }

  auto clause = [&](std::string dir, std::string missing) {
    return R"({"field":")" + field + R"(","dir":")" + dir + R"(","missing":)" + missing + "}";
  };
  EXPECT_EQ((V{"apple", "pear", "none"}), ids(helper, clause("asc", R"("_last")")));
  EXPECT_EQ((V{"none", "apple", "pear"}), ids(helper, clause("asc", R"("_first")")));
  EXPECT_EQ((V{"none", "pear", "apple"}), ids(helper, clause("desc", R"("_first")")));
  EXPECT_EQ((V{"apple", "none", "pear"}), ids(helper, clause("asc", R"("banana")")));
  EXPECT_EQ((V{"pear", "none", "apple"}), ids(helper, clause("desc", R"("banana")")));
  // A literal the index holds ties with that value.
  EXPECT_EQ((V{"apple", "pear", "none"}), ids(helper, clause("asc", R"("pear")")));
  EXPECT_EQ((V{"none", "apple", "pear"}), ids(helper, clause("asc", R"("aaa")")));
  EXPECT_EQ((V{"apple", "pear", "none"}), ids(helper, clause("asc", R"("zzz")")));
  EXPECT_EQ((V{"apple"}), ids(helper, clause("asc", R"("banana")"), 1));
}

TEST_F(SortOptionsTest, stringMissingAcrossSegments) { checkStringMissing("fruit_s", true); }

TEST_F(SortOptionsTest, stringMissingInOneSegment) { checkStringMissing("fruit_s", false); }

TEST_F(SortOptionsTest, columnStringMissingAcrossSegments) { checkStringMissing("fruit_sc", true); }

TEST_F(SortOptionsTest, columnStringMissingInOneSegment) { checkStringMissing("fruit_sc", false); }

TEST_F(SortOptionsTest, numericModes) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "a", "v_is", vec_i(9, 4)),
                         flatdoc("id", "b", "v_is", vec_i(8, 7)),
                         flatdoc("id", "c", "v_is", vec_i(1, 20)),
                         flatdoc("id", "e", "v_is", vec_i(7)),
                         flatdoc("id", "f", "v_is", vec_i(1, 2, 100)),
                         flatdoc("id", "none")});

  auto clause = [](std::string dir, std::string mode) {
    std::string out = R"({"field":"v_is","dir":")" + dir + "\"";
    if (!mode.empty()) out += R"(,"mode":")" + mode + "\"";
    return out + "}";
  };
  // Defaults: min ascending, max descending.
  EXPECT_EQ((V{"c", "f", "a", "b", "e", "none"}), ids(helper, clause("asc", "")));
  EXPECT_EQ((V{"c", "f", "a", "b", "e", "none"}), ids(helper, clause("asc", "min")));
  EXPECT_EQ((V{"f", "c", "a", "b", "e", "none"}), ids(helper, clause("desc", "")));
  EXPECT_EQ((V{"f", "c", "a", "b", "e", "none"}), ids(helper, clause("desc", "max")));
  EXPECT_EQ((V{"e", "b", "a", "c", "f", "none"}), ids(helper, clause("asc", "max")));
  EXPECT_EQ((V{"b", "e", "a", "c", "f", "none"}), ids(helper, clause("desc", "min")));
  // sum: a13 b15 c21 e7 f103; avg: a6.5 b7.5 c10.5 e7 f34.3; median: f2.
  EXPECT_EQ((V{"e", "a", "b", "c", "f", "none"}), ids(helper, clause("asc", "sum")));
  EXPECT_EQ((V{"f", "c", "b", "a", "e", "none"}), ids(helper, clause("desc", "sum")));
  EXPECT_EQ((V{"a", "e", "b", "c", "f", "none"}), ids(helper, clause("asc", "avg")));
  EXPECT_EQ((V{"f", "a", "e", "b", "c", "none"}), ids(helper, clause("asc", "median")));
  // Missing combines with reducing modes.
  EXPECT_EQ((V{"e", "a", "none", "b", "c", "f"}),
            ids(helper, R"({"field":"v_is","mode":"sum","missing":14})"));
  EXPECT_EQ((V{"none", "e", "a", "b", "c", "f"}),
            ids(helper, R"({"field":"v_is","mode":"sum","missing":"_first"})"));
  // An array-valued expression takes a mode like a bare field.
  EXPECT_EQ((V{"f", "c", "a", "b", "e", "none"}),
            ids(helper, R"({"expr":"v_is * 2","dir":"desc","mode":"max"})"));
}

TEST_F(SortOptionsTest, stringModes) {
  // Indexed (ords) and column-only (string column) multi-valued fields.
  for (std::string field : {"tags_ss", "tags_ssc"}) {
    CollectionHelper helper;
    indexSegments(helper, {flatdoc("id", "a", field, vecs("m", "x")),
                           flatdoc("id", "b", field, vecs("b", "y"))});
    auto clause = [&](std::string options) {
      return R"({"field":")" + field + "\"" + options + "}";
    };
    EXPECT_EQ((V{"b", "a"}), ids(helper, clause("")));
    EXPECT_EQ((V{"a", "b"}), ids(helper, clause(R"(,"mode":"max")")));
    EXPECT_EQ((V{"b", "a"}), ids(helper, clause(R"(,"dir":"desc")")));
    EXPECT_EQ((V{"a", "b"}), ids(helper, clause(R"(,"dir":"desc","mode":"min")")));
  }
}

TEST_F(SortOptionsTest, expressionMissing) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "ten", "price_i", 10),
                         flatdoc("id", "five", "price_i", 5),
                         flatdoc("id", "none")});
  EXPECT_EQ((V{"none", "five", "ten"}),
            ids(helper, R"({"expr":"price_i + 1","missing":"_first"})"));
  EXPECT_EQ((V{"none", "ten", "five"}),
            ids(helper, R"({"expr":"price_i + 1","dir":"desc","missing":"_first"})"));
  EXPECT_EQ((V{"five", "none", "ten"}),
            ids(helper, R"({"expr":"price_i + 1","missing":8})"));
  EXPECT_EQ((V{"five", "none", "ten"}),
            ids(helper, R"({"expr":"price_i / 1","missing":7.5})"));
}

TEST_F(SortOptionsTest, invalidCombinationsAreRequestErrors) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "a", "fruit_s", "pear", "v_is", vec_i(1, 2),
                                 "when_dt", "2020-01-01", "price_i", 3)});
  EXPECT_NE(std::string::npos,
            error(helper, R"({"field":"fruit_s","mode":"sum"})").find("requires a numeric"));
  EXPECT_NE(std::string::npos,
            error(helper, R"({"field":"fruit_s","mode":"avg"})").find("requires a numeric"));
  EXPECT_NE(std::string::npos,
            error(helper, R"({"field":"when_dt","mode":"sum"})").find("DATE"));
  EXPECT_NE(std::string::npos,
            error(helper, R"({"expr":"score","mode":"max"})").find("one value per document"));
  EXPECT_NE(std::string::npos,
            error(helper, R"({"expr":"_docid_","missing":"_first"})").find("one value"));
  error(helper, R"({"field":"price_i","missing":"cheap"})");
  error(helper, R"({"expr":"price_i + 1","missing":1.5})");
  // An unknown mode fails to parse.
  auto req = localReq(helper.getSearchEngine());
  EXPECT_ANY_THROW(parseQueryRequest(R"({"sort":{"field":"price_i","mode":"middle"}})",
                                     req->rawRequest(), req->mr));
}

TEST_F(SortOptionsTest, literalNeedsPlainNumberOrNoGroupTerms) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& money = schema.field("money");
  money.type = api::FieldDef::FieldClass::DECIMAL;
  money.scale = 2;
  schema.set(helper.collection());
  indexSegments(helper, {flatdoc("id", "a", "fruit_s", "pear", "cat_s", "x", "price_i", 3,
                                 "when_dt", "2020-01-01", "money", 1.25)});
  // DATE and DECIMAL expression values are not plain numbers.
  EXPECT_NE(std::string::npos,
            error(helper, R"({"expr":"when_dt + 1","missing":5})").find("plain numeric"));
  EXPECT_NE(std::string::npos,
            error(helper, R"J({"expr":"max(money, money)","missing":5})J").find("plain numeric"));
  EXPECT_EQ((V{"a"}), ids(helper, R"({"expr":"when_dt + 1","missing":"_first"})"));
  EXPECT_EQ((V{"a"}), ids(helper, R"({"field":"money","missing":2.5})"));
  // Group best members do not account a string literal's per-group terms.
  std::string collapse = R"J(,"collapse":{"field":"cat_s","sort":"m asc","ops":{"m":"min(price_i)"}})J";
  EXPECT_NE(std::string::npos,
            error(helper, R"({"field":"fruit_s","missing":"kiwi"})", collapse).find("collapse.sort"));
  for (std::string sort : {R"({"field":"fruit_s","missing":"_first"})",
                           R"({"field":"price_i","missing":7})"}) {
    auto req = search(helper, sort, 10, true, collapse);
    EXPECT_TRUE(req->ok()) << sort << ": " << req->errorMsg();
  }
}

// ARRAY-mode fields keep every value in insertion order, so min and max
// scan each document's values instead of reading a sorted edge.
TEST_F(SortOptionsTest, arrayModeMinMax) {
  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto [name, type] : {std::pair{"nums", api::FieldDef::FieldClass::INT},
                            {"tags", api::FieldDef::FieldClass::STRING}}) {
    auto& field = schema.field(name);
    field.type = type;
    field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.set(helper.collection());
  indexSegments(helper, {flatdoc("id", "a", "nums", vec_i(9, 4, 9), "tags", vecs("m", "d", "m")),
                         flatdoc("id", "b", "nums", vec_i(8, 7), "tags", vecs("h", "g")),
                         flatdoc("id", "c", "nums", vec_i(20, 1), "tags", vecs("z", "a")),
                         flatdoc("id", "none")});
  for (std::string field : {"nums", "tags"}) {
    auto clause = [&](std::string dir, std::string mode) {
      return R"({"field":")" + field + R"(","dir":")" + dir + R"(","mode":")" + mode + "\"}";
    };
    EXPECT_EQ((V{"c", "a", "b", "none"}), ids(helper, clause("asc", "min"))) << field;
    EXPECT_EQ((V{"b", "a", "c", "none"}), ids(helper, clause("asc", "max"))) << field;
    EXPECT_EQ((V{"c", "a", "b", "none"}), ids(helper, clause("desc", "max"))) << field;
    EXPECT_EQ((V{"b", "a", "c", "none"}), ids(helper, clause("desc", "min"))) << field;
  }
}

// Documents without the field share a segment (and so a sparse column) with
// documents that hold it.
TEST_F(SortOptionsTest, numericLiteralInSparseSegment) {
  CollectionHelper helper;
  for (const auto& doc : {flatdoc("id", "none"), flatdoc("id", "ten", "price_i", 10),
                          flatdoc("id", "none2"), flatdoc("id", "five", "price_i", 5)}) {
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  helper.commit();
  EXPECT_EQ((V{"five", "none", "none2", "ten"}),
            ids(helper, R"({"field":"price_i","missing":7})"));
  EXPECT_EQ((V{"ten", "none", "none2", "five"}),
            ids(helper, R"({"field":"price_i","dir":"desc","missing":7})"));
  EXPECT_EQ((V{"none", "none2", "five", "ten"}),
            ids(helper, R"({"field":"price_i","missing":-1})"));
}

TEST_F(SortOptionsTest, medianOddCountAndNonFinite) {
  CollectionHelper helper;
  indexSegments(helper, {flatdoc("id", "odd", "x_ds", std::vector<double>{30, 1, 2.5}),
                         flatdoc("id", "even", "x_ds", std::vector<double>{1, 4}),
                         flatdoc("id", "one", "x_ds", std::vector<double>{2})});
  // Medians: odd 2.5, even 2.5 (ties break by index order), one 2.
  EXPECT_EQ((V{"one", "odd", "even"}), ids(helper, R"({"field":"x_ds","mode":"median"})"));
  // An infinite value fails the sort whatever its position, as avg does.
  helper.index(flatdoc("id", "inf", "x_ds", std::vector<double>{1, INFINITY, 2}),
               UpdateMessage::COMMIT);
  EXPECT_NE(std::string::npos,
            error(helper, R"({"field":"x_ds","mode":"median"})").find("NaN or infinity"));
}
