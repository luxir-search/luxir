// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Tests for the Val <-> FieldType coercion contract: one implementation shared
// by ingest and query build, so a doc ingested via one rule is findable by
// querying the same literal (the findability invariant).

#include <gtest/gtest.h>

#include "luxir/schema/FieldType.h"
#include "luxir/schema/ValCoerce.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/NumericUtils.h"

#include "test/LuxirTest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/TestUtils.h"

using namespace std;
using namespace luxir;
using namespace luxir::test;

using LiteralUse = FieldType::LiteralUse;

using ResponseStatus = luxir::api::UpdateResponse_::Status;

class ValCoerceTest : public LuxirTest {
public:
  static api::Val sval(std::string_view s) { return coerce::scalarVal(s); }

  // docs matching a match query on (field, word)
  static std::vector<Doc> matchDocs(CollectionHelper& helper, std::string_view field,
                                    std::string_view word) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").matchQuery(field, word).fields({"id"}).limit(-1);
    req->execute();
    return req->getDocs();
  }
};

// ---- shared core: strict whole-token parses ----

TEST_F(ValCoerceTest, parseInt64Strict) {
  EXPECT_EQ(10, coerce::parseInt64("10"));
  EXPECT_EQ(-5, coerce::parseInt64("-5"));
  EXPECT_EQ(std::numeric_limits<int64_t>::max(), coerce::parseInt64("9223372036854775807"));
  EXPECT_EQ(std::numeric_limits<int64_t>::min(), coerce::parseInt64("-9223372036854775808"));

  EXPECT_FALSE(coerce::parseInt64(""));
  EXPECT_FALSE(coerce::parseInt64(" 10"));
  EXPECT_FALSE(coerce::parseInt64("10 "));
  EXPECT_FALSE(coerce::parseInt64("10x"));
  EXPECT_FALSE(coerce::parseInt64("1.5"));
  EXPECT_FALSE(coerce::parseInt64("1.0"));                     // strict: no float syntax
  EXPECT_FALSE(coerce::parseInt64("+5"));                      // from_chars takes no '+'
  EXPECT_FALSE(coerce::parseInt64("9223372036854775808"));     // overflow
}

TEST_F(ValCoerceTest, parseDoubleStrict) {
  EXPECT_EQ(1.5, coerce::parseDouble("1.5"));
  EXPECT_EQ(1000.0, coerce::parseDouble("1e3"));
  EXPECT_EQ(-0.25, coerce::parseDouble("-0.25"));
  EXPECT_FALSE(coerce::parseDouble(""));
  EXPECT_FALSE(coerce::parseDouble("abc"));
  EXPECT_FALSE(coerce::parseDouble("1.5x"));
  EXPECT_FALSE(coerce::parseDouble(" 1.5"));
}

TEST_F(ValCoerceTest, toInt64Arms) {
  EXPECT_EQ(7, coerce::toInt64(coerce::scalarVal((int64_t)7), "f"));
  EXPECT_EQ(42, coerce::toInt64(sval("42"), "f"));
  EXPECT_EQ(3, coerce::toInt64(coerce::scalarVal(3.0), "f"));    // integral double narrows
  EXPECT_EQ(2, coerce::toInt64(coerce::scalarVal(2.0f), "f"));
  // an integral decimal STRING narrows like the double arm would: the same
  // visible literal must not diverge between JSON numbers and string parsers
  EXPECT_EQ(3, coerce::toInt64(sval("3.0"), "f"));
  EXPECT_EQ(1000, coerce::toInt64(sval("1e3"), "f"));

  EXPECT_THROW(coerce::toInt64(coerce::scalarVal(3.5), "f"), std::runtime_error);
  EXPECT_THROW(coerce::toInt64(sval("3.5"), "f"), std::runtime_error);
  EXPECT_THROW(coerce::toInt64(coerce::scalarVal(std::nan("")), "f"), std::runtime_error);
  EXPECT_THROW(coerce::toInt64(coerce::scalarVal(1e19), "f"), std::runtime_error);  // out of range
  EXPECT_THROW(coerce::toInt64(coerce::scalarVal(true), "f"), std::runtime_error);
  EXPECT_THROW(coerce::toInt64(sval("abc"), "f"), std::runtime_error);
}

TEST_F(ValCoerceTest, toDoubleArms) {
  EXPECT_EQ(1.5, coerce::toDouble(coerce::scalarVal(1.5), "f"));
  EXPECT_EQ(2.5, coerce::toDouble(coerce::scalarVal(2.5f), "f"));
  EXPECT_EQ(10.0, coerce::toDouble(coerce::scalarVal((int64_t)10), "f"));  // widen
  EXPECT_EQ(0.5, coerce::toDouble(sval("0.5"), "f"));
  EXPECT_THROW(coerce::toDouble(sval("abc"), "f"), std::runtime_error);
  EXPECT_THROW(coerce::toDouble(coerce::scalarVal(true), "f"), std::runtime_error);
}

TEST_F(ValCoerceTest, toVectorsNarrowsDoubles) {
  std::vector<float> floats;
  std::vector<int32_t> lens;
  double ok[] = {0.5, -1e-3, 3.4e38, -0.0};
  api::Val v;
  v.kind.emplace<api::ArrDouble>().v = {ok, 4};
  EXPECT_FALSE(coerce::toVectors(v, "f", floats, lens));
  EXPECT_EQ(floats, (std::vector<float>{0.5f, (float)-1e-3, (float)3.4e38, -0.0f}));
  EXPECT_EQ(lens, (std::vector<int32_t>{4}));

  // past float32 range narrows to inf; the vector handler rejects non-finite elements
  double big[] = {1e39, -1e39};
  v.kind.emplace<api::ArrDouble>().v = {big, 2};
  EXPECT_FALSE(coerce::toVectors(v, "f", floats, lens));
  float inf = std::numeric_limits<float>::infinity();
  EXPECT_EQ(floats, (std::vector<float>{inf, -inf}));
}

TEST_F(ValCoerceTest, toTextRendersCanonically) {
  char buf[coerce::TEXT_BUF_SIZE];
  EXPECT_EQ("42", coerce::toText(coerce::scalarVal((int64_t)42), "f", buf));
  EXPECT_EQ("-7", coerce::toText(coerce::scalarVal((int64_t)-7), "f", buf));
  EXPECT_EQ("3", coerce::toText(coerce::scalarVal(3.0), "f", buf));    // canonical: "3.0" -> "3"
  EXPECT_EQ("1.5", coerce::toText(coerce::scalarVal(1.5), "f", buf));
  EXPECT_EQ("true", coerce::toText(coerce::scalarVal(true), "f", buf));

  // string arm passes through as a view of the ORIGINAL bytes, not buf
  std::string_view s = "hello";
  EXPECT_EQ(s.data(), coerce::toText(sval(s), "f", buf).data());

  EXPECT_THROW(coerce::toText(api::Val{}, "f", buf), std::runtime_error);
}

// ---- FieldType virtuals: the per-type encodings ----

TEST_F(ValCoerceTest, fieldValueNatures) {
  IntFieldType integer("_i");
  DateFieldType millis("_dt");
  DateFieldType nanos("ns", FieldType::COLUMN_STORED, DateUnit::NANOS);
  GeoPointFieldType geo("_p");
  EXPECT_EQ(ValueNature::NUMBER, integer.valueNature());
  EXPECT_EQ(ValueNature::DATE_MS, millis.valueNature());
  EXPECT_EQ(ValueNature::DATE_NS, nanos.valueNature());
  EXPECT_EQ(ValueNature::GEO_POINT, geo.valueNature());
}

TEST_F(ValCoerceTest, fieldTypeColInt64Encodings) {
  IntFieldType it("_i");
  FloatFieldType ft("_f");
  DoubleFieldType dt("_d");
  DateFieldType dat("_dt");

  EXPECT_EQ(10, it.coerceColInt64(sval("10"), "f"));
  EXPECT_EQ((int64_t)floatToSortableInt32(1.5f), ft.coerceColInt64(coerce::scalarVal(1.5), "f"));
  EXPECT_EQ(doubleToSortableInt64(2.5), dt.coerceColInt64(sval("2.5"), "f"));

  auto ms = parseDateToEpochMillis("2020-01-01T00:00:00Z");
  ASSERT_TRUE(ms.has_value());
  EXPECT_EQ(*ms, dat.coerceColInt64(sval("2020-01-01T00:00:00Z"), "f"));
  EXPECT_EQ(1234, dat.coerceColInt64(coerce::scalarVal((int64_t)1234), "f"));
  EXPECT_THROW(dat.coerceColInt64(coerce::scalarVal(1.5), "f"), std::runtime_error);
  EXPECT_THROW(dat.coerceColInt64(sval("not a date"), "f"), std::runtime_error);

  // A local date resolves in UTC whatever the zone and rejects a time of day.
  DateFieldType local("_ld", FieldType::COLUMN_STORED, DateUnit::MILLIS, true);
  FieldType::SignatureProps dateProps, localProps;
  dat.signatureProps(dateProps);
  local.signatureProps(localProps);
  EXPECT_NE(dateProps, localProps);
  CoerceContext denver{std::nullopt, *resolveTimeZone("America/Denver")};
  EXPECT_EQ(*ms, local.coerceColInt64(sval("2020-01-01"), "f", denver));
  using Use = FieldType::LiteralUse;
  EXPECT_EQ(*ms, local.coerceIntWindow(sval("2020-01-01"), Use::MATCH, "f", denver).lo);
  EXPECT_EQ(*ms, local.coerceIntWindow(sval("2020-01-01"), Use::MEMBER, "f", denver).lo);
  EXPECT_EQ(*ms + 7 * 3600000LL, dat.coerceColInt64(sval("2020-01-01"), "f", denver));
  EXPECT_THROW(local.coerceColInt64(sval("2020-01-01T01:00"), "f"), std::runtime_error);
  EXPECT_THROW(local.coerceColInt64(coerce::scalarVal(*ms - 1), "f"), std::runtime_error);
}

TEST_F(ValCoerceTest, baseTryColumnCoercion) {
  IntFieldType integer("int");
  EXPECT_EQ(7, integer.FieldType::tryCoerceColInt64(sval("7"), "f"));
  EXPECT_FALSE(integer.FieldType::tryCoerceColInt64(sval("dune"), "f"));
  FieldType unsupported("none", FieldType::NONE, 0);
  EXPECT_THROW(unsupported.tryCoerceColInt64(sval("7"), "f"), RequestError);
}

TEST_F(ValCoerceTest, intWindows) {
  IntFieldType integer("_i");
  FloatFieldType floating("_f");
  DoubleFieldType number("_d");
  DateFieldType date("_dt");
  struct Case {
    const FieldType* type;
    api::Val value;
    int64_t lo, hi;
  };
  for (const auto& c : {
      Case{&integer, sval("7"), 7, 7},
      Case{&floating, sval("1.5"), floatToSortableInt32(1.5f), floatToSortableInt32(1.5f)},
      Case{&number, sval("-2.5"), doubleToSortableInt64(-2.5), doubleToSortableInt64(-2.5)},
      Case{&date, sval("1970-01-01"), 0, 86400000 - 1}}) {
    SCOPED_TRACE(c.type->name_);
    auto check = [&](LiteralUse use, int64_t lo, int64_t hi) {
      auto window = c.type->coerceIntWindow(c.value, use, "f");
      EXPECT_EQ(lo, window.lo);
      EXPECT_EQ(hi, window.hi);
      auto probe = c.type->tryCoerceIntWindow(c.value, use, "f");
      ASSERT_TRUE(probe);
      EXPECT_EQ(lo, probe->lo);
      EXPECT_EQ(hi, probe->hi);
    };
    check(LiteralUse::MATCH, c.lo, c.hi);
    check(LiteralUse::MEMBER, c.lo, c.lo);
    check(LiteralUse::GTE, c.lo, INT64_MAX);
    check(LiteralUse::GT, c.hi + 1, INT64_MAX);
    check(LiteralUse::LTE, INT64_MIN, c.hi);
    check(LiteralUse::LT, INT64_MIN, c.lo - 1);
    EXPECT_FALSE(c.type->tryCoerceIntWindow(sval("bad"), LiteralUse::MATCH, "f"));
  }
  const FieldType* integral[] = {&integer, &date};
  for (const auto* type : integral) {
    EXPECT_TRUE(type->coerceIntWindow(coerce::scalarVal(INT64_MAX), LiteralUse::GT, "f").empty());
    EXPECT_TRUE(type->coerceIntWindow(coerce::scalarVal(INT64_MIN), LiteralUse::LT, "f").empty());
  }
  FieldType unsupported("none", FieldType::NONE, 0);
  EXPECT_THROW(unsupported.tryCoerceIntWindow(sval("7"), LiteralUse::MATCH, "f"), RequestError);
}

TEST_F(ValCoerceTest, dateWindowDiagnostics) {
  DateFieldType date("_dt");
  CoerceContext context;
  context.dateMathNowEpochMillis = 123;
  auto zone = resolveTimeZone("Pacific/Apia");
  ASSERT_TRUE(zone);
  context.timeZone = *zone;
  for (auto use : {LiteralUse::MATCH, LiteralUse::GTE, LiteralUse::GT, LiteralUse::LTE, LiteralUse::LT}) {
    EXPECT_TRUE(date.coerceIntWindow(sval("NOW"), use, "f", context).unroundedNow);
    EXPECT_FALSE(date.coerceIntWindow(sval("NOW/DAY"), use, "f", context).unroundedNow);
    EXPECT_TRUE(date.coerceIntWindow(sval("2011-12-30"), use, "f", context).granuleSkipped);
  }
}

TEST_F(ValCoerceTest, tryIntWindow) {
  IntFieldType integer("_i");
  FloatFieldType floating("_f");
  DoubleFieldType number("_d");
  DateFieldType date("_dt");
  EXPECT_FALSE(integer.tryCoerceColInt64(sval("dune"), "f"));
  EXPECT_FALSE(floating.tryCoerceColInt64(sval("dune"), "f"));
  EXPECT_FALSE(number.tryCoerceColInt64(sval("dune"), "f"));
  EXPECT_FALSE(date.tryCoerceIntWindow(sval("dune"), LiteralUse::MEMBER, "f"));
  const FieldType* types[] = {&integer, &floating, &number, &date};
  for (const auto* type : types) {
    EXPECT_FALSE(type->tryCoerceIntWindow(sval("dune"), LiteralUse::MATCH, "f"));
    for (auto text : {"7", "-7", "0"}) {
      auto window = type->tryCoerceIntWindow(sval(text), LiteralUse::MATCH, "f");
      ASSERT_TRUE(window);
      EXPECT_EQ(type->coerceColInt64(sval(text), "f"), window->lo);
    }
  }
  EXPECT_EQ(7, integer.coerceIntWindow(sval("7.0"), LiteralUse::MATCH, "f").lo);
  EXPECT_EQ(1000, integer.coerceIntWindow(sval("1e3"), LiteralUse::MATCH, "f").lo);
  for (auto text : {"1.5", "1e100", "nan", "inf"}) {
    EXPECT_FALSE(integer.tryCoerceIntWindow(sval(text), LiteralUse::MATCH, "f"));
  }
  StrFieldType string("_s");
  EXPECT_THROW(string.tryCoerceIntWindow(sval("7"), LiteralUse::MATCH, "f"), std::runtime_error);
}

TEST_F(ValCoerceTest, dateFractionsHaveTheSameIngestAndQueryPrecision) {
  DateFieldType date("_dt");
  CoerceContext context;
  context.dateMathNowEpochMillis = 0;
  for (const auto& [text, expected] : {
      std::pair{"1970-01-01T00:00:00.123456789123Z", (int64_t)123},
      std::pair{"1969-12-31T23:59:59.9999999999Z", (int64_t)-1},
      std::pair{"1969-12-31T23:59:59.9999999999Z||+1MILLI", (int64_t)0},
  }) {
    SCOPED_TRACE(text);
    api::Val value = sval(text);
    EXPECT_EQ(expected, date.coerceColInt64(value, "f", context));
    EXPECT_EQ(expected, date.coerceIntWindow(value, LiteralUse::MEMBER, "f", context).lo);
    auto range = date.tryCoerceIntWindow(value, LiteralUse::MATCH, "f", context);
    ASSERT_TRUE(range);
    EXPECT_EQ(expected, range->lo);
    EXPECT_EQ(expected, range->hi);
    EXPECT_EQ(range->hi, date.coerceIntWindow(value, LiteralUse::MATCH, "f", context).hi);
  }
  EXPECT_FALSE(date.tryCoerceIntWindow(sval("1970-01-01T00:00:00.Z"), LiteralUse::MATCH, "f", context));
  EXPECT_THROW(date.coerceIntWindow(sval("1970-01-01T00:00:00.Z"), LiteralUse::MATCH, "f", context), RequestError);
}

TEST_F(ValCoerceTest, dateQueryBoundsAndInputUnitConversion) {
  for (auto unit : {DateUnit::MILLIS, DateUnit::NANOS}) {
    DateFieldType date("date", FieldType::COLUMN_STORED, unit);
    for (int64_t value : {INT64_MIN, (int64_t)-1, (int64_t)0, INT64_MAX}) {
      auto text = std::to_string(value);
      for (const auto& literal : {coerce::scalarVal(value), sval(text)}) {
        auto range = date.coerceIntWindow(literal, LiteralUse::MATCH, "f");
        EXPECT_EQ(value, range.lo);
        EXPECT_EQ(value, range.hi);
      }
    }
    CoerceContext context;
    context.dateInputUnit = unit == DateUnit::MILLIS ? DateUnit::NANOS : DateUnit::MILLIS;
    auto range = date.coerceIntWindow(sval("-1"), LiteralUse::MATCH, "f", context);
    EXPECT_EQ(unit == DateUnit::MILLIS ? -1 : -1000000, range.lo);
    EXPECT_EQ(-1, range.hi);
    EXPECT_EQ(range.lo, date.coerceIntWindow(sval("-1"), LiteralUse::MEMBER, "f", context).lo);
  }
  DateFieldType ns("ns", FieldType::COLUMN_STORED, DateUnit::NANOS);
  auto math = ns.coerceIntWindow(sval("-1||+1MILLI"), LiteralUse::MATCH, "f");
  EXPECT_EQ(999999, math.lo);
  EXPECT_EQ(math.lo, math.hi);
  auto millisecond = ns.coerceIntWindow(sval("1970-01-01T00:00:00.001Z"), LiteralUse::MATCH, "f");
  EXPECT_EQ(1000000, millisecond.lo);
  EXPECT_EQ(1999999, millisecond.hi);
  for (auto text : {"1500-01-01", "3000-01-01", "-9223372036854775808", "9223372036854775807"}) {
    EXPECT_TRUE(ns.coerceIntWindow(sval(text), LiteralUse::MEMBER, "f").empty());
  }
  EXPECT_THROW(ns.coerceIntWindow(sval("bad"), LiteralUse::MEMBER, "f"), RequestError);
}

TEST_F(ValCoerceTest, nanosecondCoercionUsesNativeNumbersAndRejectsExtrema) {
  DateFieldType date("ns", FieldType::COLUMN_STORED, DateUnit::NANOS);
  CoerceContext context;
  context.dateMathNowEpochMillis = 0;
  for (const auto& [text, expected] : {
      std::pair{"+1", (int64_t)1}, std::pair{"-1", (int64_t)-1},
      std::pair{"-1||+1MILLI", (int64_t)999999},
      std::pair{"1970-01-01T00:00:00.123456789123Z", (int64_t)123456789},
      std::pair{"1677-09-21T00:12:43.145224193Z", INT64_MIN + 1},
      std::pair{"2262-04-11T23:47:16.854775806Z", INT64_MAX - 1}}) {
    SCOPED_TRACE(text);
    EXPECT_EQ(expected, date.coerceIntWindow(sval(text), LiteralUse::MEMBER, "f", context).lo);
    EXPECT_EQ(expected, date.coerceColInt64(sval(text), "f", context));
    EXPECT_EQ(expected, date.coerceColInt64(coerce::scalarVal(expected), "f", context));
  }
  for (auto text : {"1677-09-21T00:12:43.145224192Z", "2262-04-11T23:47:16.854775807Z",
      "1500-01-01", "3000-01-01", "9223372036854775807", "-9223372036854775808"}) {
    EXPECT_TRUE(date.coerceIntWindow(sval(text), LiteralUse::MEMBER, "f", context).empty());
    EXPECT_THROW(date.coerceColInt64(sval(text), "f", context), RequestError);
  }
  for (int64_t value : {INT64_MIN, INT64_MAX}) {
    EXPECT_TRUE(date.coerceIntWindow(coerce::scalarVal(value), LiteralUse::MEMBER, "f", context).empty());
    EXPECT_THROW(date.coerceColInt64(coerce::scalarVal(value), "f", context), RequestError);
  }
}

TEST_F(ValCoerceTest, dateCoercionErrorsDescribeParsingAndRanges) {
  auto error = [](const DateFieldType& date, const api::Val& value) -> std::string {
    try {
      date.coerceColInt64(value, "f");
      ADD_FAILURE() << "Expected a date coercion error";
    } catch (const RequestError& error) {
      return error.what();
    }
    return {};
  };
  for (auto unit : {DateUnit::MILLIS, DateUnit::NANOS}) {
    DateFieldType date("date", FieldType::COLUMN_STORED, unit);
    EXPECT_EQ(fmt::format(
        "DATE field 'f': cannot parse 'x' as a date (expected ISO-8601, epoch {}, or date math)",
        dateUnitName(unit)), error(date, sval("x")));
    EXPECT_EQ(std::string::npos, error(date, coerce::scalarVal(1.5)).find("date range"));
  }
  DateFieldType ns("date", FieldType::COLUMN_STORED, DateUnit::NANOS);
  for (const auto& value : {coerce::scalarVal(INT64_MIN), coerce::scalarVal(INT64_MAX),
      sval("1500-01-01"), sval("3000-01-01"), sval("9223372036854775807")}) {
    EXPECT_NE(std::string::npos, error(ns, value).find("outside the ns date range "
        "(1677-09-21T00:12:43.145224193Z to 2262-04-11T23:47:16.854775806Z)"));
  }
}

TEST_F(ValCoerceTest, fieldTypeDefaultsThrow) {
  IntFieldType it("_i");
  StrFieldType st("_s");
  char buf[coerce::TEXT_BUF_SIZE];
  EXPECT_THROW(it.coerceTerm(sval("x"), "f", buf), std::runtime_error);       // INT is not term-backed
  EXPECT_THROW(st.coerceColInt64(sval("1"), "f"), std::runtime_error);        // STRING has no int column
  EXPECT_EQ("42", st.coerceTerm(coerce::scalarVal((int64_t)42), "f", buf));
}

// ---- ingest: quoted numbers index (used to be silently dropped) ----

TEST_F(ValCoerceTest, ingestCoercesQuotedNumbers) {
  CollectionHelper helper("main");

  helper.index(flatdoc("id", "d1", "popularity_i", "10", "score_d", "2.5"),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery()
      .fields({"id", "popularity_i", "score_d"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "d1", "popularity_i", (int64_t)10,
                                        "score_d", 2.5)));
}

TEST_F(ValCoerceTest, ingestCoercesIntegralDoubleToIntCol) {
  CollectionHelper helper("main");

  helper.index(flatdoc("id", "d1", "popularity_i", 10.0), UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "popularity_i"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  EXPECT_TRUE(containsDoc(req->getDocs(), flatdoc("id", "d1", "popularity_i", (int64_t)10)));
}

TEST_F(ValCoerceTest, ingestCoercesElementWiseArrays) {
  CollectionHelper helper("main");

  helper.index(flatdoc("id", "d1", "nums_is", std::vector<std::string>{"1", "2"}),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "nums_is"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  EXPECT_TRUE(containsDoc(req->getDocs(),
                          flatdoc("id", "d1", "nums_is", std::vector<int64_t>{1, 2})));
}

TEST_F(ValCoerceTest, ingestBadValueFailsTheDocOnly) {
  CollectionHelper helper("main");

  CollectionHelper::UpdateBuilder b;
  b.add(flatdoc("id", "g1", "popularity_i", (int64_t)1));
  b.add(flatdoc("id", "b1", "popularity_i", "abc"));
  b.add(flatdoc("id", "b2", "popularity_i", 10.5));  // non-integral
  b.add(flatdoc("id", "g2", "popularity_i", "3"));
  b.commit();
  auto result = helper.submit(b);

  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);
  ASSERT_EQ(2u, result.errors.size());
  EXPECT_EQ("b1", result.errors[0].id);
  EXPECT_NE(std::string::npos, result.errors[0].error_message.find("cannot parse"));
  EXPECT_EQ("invalid_value", result.errors[0].code);
  EXPECT_EQ("b2", result.errors[1].id);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(2u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "g1")));
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "g2")));
}

TEST_F(ValCoerceTest, ingestBadArrayElementFailsBeforeAnyAppend) {
  CollectionHelper helper("main");

  CollectionHelper::UpdateBuilder b;
  b.add(flatdoc("id", "b1", "nums_is", std::vector<std::string>{"1", "x"}));
  b.add(flatdoc("id", "g1", "nums_is", std::vector<std::string>{"5"}));
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);

  // the good doc's column data must be intact after the failed doc
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "nums_is"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "g1", "nums_is", std::vector<int64_t>{5})));
}

TEST_F(ValCoerceTest, singleValuedStringRejectsArrays) {
  CollectionHelper helper("main");

  CollectionHelper::UpdateBuilder b;
  b.add(flatdoc("id", "b1", "tag_s", std::vector<std::string>{"a", "b"}));
  b.add(flatdoc("id", "g1", "tag_s", "solo"));
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ("b1", result.errors[0].id);
  EXPECT_NE(std::string::npos, result.errors[0].error_message.find("single-valued"));
  EXPECT_EQ("invalid_value", result.errors[0].code);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "tag_s"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "g1", "tag_s", "solo")));
}

// ---- the findability invariant, both directions ----

TEST_F(ValCoerceTest, numericIngestFindableByString) {
  CollectionHelper helper("main");

  // {"tag_s": 42} used to index an EMPTY term; {"body_w": 42} likewise
  helper.index(flatdoc("id", "d1", "tag_s", (int64_t)42, "body_w", (int64_t)42),
               UpdateMessage::COMMIT);

  EXPECT_EQ(1u, matchDocs(helper, "tag_s", "42").size());
  EXPECT_EQ(1u, matchDocs(helper, "body_w", "42").size());
}

TEST_F(ValCoerceTest, stringIngestFindableByNumericVal) {
  CollectionHelper helper("main");

  helper.index(flatdoc("id", "d1", "tag_s", "42"), UpdateMessage::COMMIT);

  // query with an int Val against the string field (proto client picking the arm)
  auto req = localReq(helper.getSearchEngine());
  auto& cur = req->collection("main").topDocs("q");
  api::Query q = qb::match(cur.mr(), "tag_s", "overwritten");
  auto& m = std::get<api::Match>(q.kind);
  auto* v = (api::Val*)cur.mr().allocate(sizeof(api::Val), alignof(api::Val));
  new (v) api::Val();
  v->kind = (int64_t)42;
  m.val = v;
  qb::setQuery(cur, q);
  cur.fields({"id"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  EXPECT_EQ(1u, req->getDocs().size());
}

TEST_F(ValCoerceTest, numericIdIndexesItsRendering) {
  CollectionHelper helper("main");

  // a numeric id used to index NOTHING (doc had no id, so not overwritable)
  helper.index(flatdoc("id", (int64_t)123, "body_w", "one"), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "123", "body_w", "two"), UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id"}).limit(-1);
  req->execute();
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());  // same id: second write overwrote the first
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "123")));
}

TEST_F(ValCoerceTest, storedFieldsKeepTheCanonicalRendering) {
  CollectionHelper helper("main");

  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["title"] = std::make_shared<TextFieldType>(
      "title", FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::STORED, "whitespace");
  helper.collection().setSchema(schema);

  // a numeric value into a STORED text field: searchable AND retrievable as
  // the same canonical bytes (it used to index "42" but store nothing)
  helper.index(flatdoc("id", "d1", "title", (int64_t)42), UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("title", "42")
      .fields({"id", "title"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "d1", "title", "42")));

  helper.collection().setSchema(Schema::createDefaultSchema());
}

TEST_F(ValCoerceTest, storedMultiValuedTextStoresCoercedArrays) {
  CollectionHelper helper("main");

  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["tags"] = std::make_shared<TextFieldType>(
      "tags",
      FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::MULTI_VALUED | FieldType::STORED,
      "whitespace");
  helper.collection().setSchema(schema);

  // a numeric array into a STORED multi-valued text field: each element's
  // rendering is searchable AND retrievable
  helper.index(flatdoc("id", "d1", "tags", std::vector<int64_t>{1, 2}),
               UpdateMessage::COMMIT);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("tags", "2").fields({"id", "tags"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "d1", "tags",
                                        std::vector<std::string>{"1", "2"})));

  helper.collection().setSchema(Schema::createDefaultSchema());
}

TEST_F(ValCoerceTest, storedFieldOfRejectedDocStaysInvisible) {
  CollectionHelper helper("main");

  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["tag"] = std::make_shared<StrFieldType>(
      "tag", FieldType::INDEX_DOCS | FieldType::COLUMN_STORED | FieldType::STORED);
  helper.collection().setSchema(schema);

  // The stored-field wrapper writes before the inner handler validates; the
  // per-doc failure contract makes that benign - the failed doc is marked
  // deleted and nothing of it (stored bytes included) is ever visible.
  CollectionHelper::UpdateBuilder b;
  b.add(flatdoc("id", "b1", "tag", std::vector<std::string>{"a", "b"}));  // single-valued: rejected
  b.add(flatdoc("id", "g1", "tag", "solo"));
  b.commit();
  auto result = helper.submit(b);
  ASSERT_EQ(ResponseStatus::PARTIAL, result.status);
  ASSERT_EQ(1u, result.errors.size());
  EXPECT_EQ("b1", result.errors[0].id);

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"id", "tag"}).limit(-1);
  req->execute();
  ASSERT_OK(req);
  auto docs = req->getDocs();
  ASSERT_EQ(1u, docs.size());
  EXPECT_TRUE(containsDoc(docs, flatdoc("id", "g1", "tag", "solo")));

  helper.collection().setSchema(Schema::createDefaultSchema());
}

// ---- multi-valued text: arrays are now analyzed and searchable ----

TEST_F(ValCoerceTest, multiValuedTextIsSearchable) {
  CollectionHelper helper("main");

  auto schema = Schema::createDefaultSchema();
  schema->fieldTypeMap["tags"] = std::make_shared<TextFieldType>(
      "tags", FieldType::INDEX_DOCS_FREQS_POSITIONS | FieldType::MULTI_VALUED, "whitespace");
  helper.collection().setSchema(schema);

  helper.index(flatdoc("id", "d1", "tags", std::vector<std::string>{"red fish", "blue fish"}),
               UpdateMessage::COMMIT);

  // terms from BOTH values match (they used to index an empty string)
  EXPECT_EQ(1u, matchDocs(helper, "tags", "red").size());
  EXPECT_EQ(1u, matchDocs(helper, "tags", "blue").size());

  // phrases match within a value but not across the value boundary
  auto phraseCount = [&](std::string_view text) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").phraseText("tags", text).withStats();
    req->execute();
    EXPECT_TRUE(req->ok());
    return req->getMatchCount();
  };
  EXPECT_EQ(1, phraseCount("red fish"));
  EXPECT_EQ(1, phraseCount("blue fish"));
  EXPECT_EQ(0, phraseCount("fish blue"));  // crosses the boundary: the gap forbids it

  helper.collection().setSchema(Schema::createDefaultSchema());
}
