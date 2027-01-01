// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Plugin value functions (PluginValueFunctionRegistry) through the example
// plugin's abs_diff(field, center): sorting, its pruner and seed windows,
// the sort's mode and missing options, _sort_, and use in facets.

#include <gtest/gtest.h>

#include <algorithm>
#include <memory_resource>
#include <optional>
#include <string>
#include <vector>

#include <glaze/glaze.hpp>

#include "ExampleValueFunction.h"
#include "luxir/plugin/Registries.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/FilterCache.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/server/Collection.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

constexpr int SEGMENTS = 3;
constexpr int PER_SEGMENT = 3000;
constexpr int64_t CENTER = 17;

// Doc i of the corpus, indexed in order of i.
struct Row {
  int i;
  std::optional<int64_t> x;  // x_i: missing on every 13th doc
  int64_t small;             // small_i: few distinct values, so ties
  std::vector<int64_t> n;    // n_is: two values, none on every 17th doc
  std::string group;         // g_s
};

Row row(int i) {
  Row r{i, std::nullopt, (i % 11) - 5, {}, "g" + std::to_string(i % 40)};
  if (i % 13 != 0) r.x = ((int64_t)i * 7919) % 20011 - 10005;
  if (i % 17 != 0) r.n = {((int64_t)i * 31) % 2003 - 1000, ((int64_t)i * 17) % 1999 - 1000};
  return r;
}

std::optional<int64_t> absDiff(std::optional<int64_t> x) {
  if (!x) return std::nullopt;
  return example::absDiff(*x, CENTER);
}

std::string docId(int i) { return "d" + std::to_string(i); }

using Key = std::optional<int64_t>;

// The ids sorted by key (missing last in both directions), then index order.
template <class KeyOf>
std::vector<std::string> bruteForce(const std::vector<Row>& rows, KeyOf&& key, bool descending, size_t offset,
                                    size_t limit) {
  std::vector<const Row*> order;
  for (const auto& r : rows) order.push_back(&r);
  std::stable_sort(order.begin(), order.end(), [&](const Row* a, const Row* b) {
    Key ka = key(*a), kb = key(*b);
    if (ka.has_value() != kb.has_value()) return ka.has_value();
    if (!ka) return false;
    return descending ? *ka > *kb : *ka < *kb;
  });
  std::vector<std::string> ids;
  for (size_t i = offset; i < order.size() && ids.size() < limit; i++) ids.push_back(docId(order[i]->i));
  return ids;
}

struct Result {
  bool ok = false;
  std::string error;
  std::string body;  // the rendered responses
  std::vector<std::string> ids;
  std::vector<std::string> sortValues;  // each returned doc's _sort_ as JSON
};

class PluginValueFunctionTest : public LuxirTest {
protected:
  static inline std::vector<Row> rows;
  CollectionHelper helper;
  bool savedDisableSeeding = disableFieldSortSeeding;

  void SetUp() override {
    LuxirTest::SetUp();
    initPlugins(addConfiguredPlugins);
    if (rows.empty()) {
      for (int i = 0; i < SEGMENTS * PER_SEGMENT; i++) rows.push_back(row(i));
    }
    reindex(rows, PER_SEGMENT);
  }

  void TearDown() override {
    example::AbsDiffStats::answer = example::AbsDiffStats::Answer::OWN;
    example::AbsDiffStats::seedAnswer = example::AbsDiffStats::SeedAnswer::OWN;
    disableFieldSortSeeding = savedDisableSeeding;
    LuxirTest::TearDown();
  }

  // Main holds `corpus`, `perSegment` docs to a segment. x_i and n_is have a
  // points index, which the abs_diff pruner reads. c_i copies small_i into a
  // column only: a range on it has no match-window product, so a query over
  // it runs through a pull scorer.
  void reindex(const std::vector<Row>& corpus, int perSegment) {
    helper.clear();
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    ASSERT_TRUE(api::read_json(def, R"j({"fields":{"x_i":{"type":"int","index":"range"},)j"
        R"j("n_is":{"type":"int","index":"range","multi":true},"small_i":{"type":"int","index":"range"},)j"
        R"j("c_i":{"type":"int"},"g_s":{"type":"string"}}})j", arena, &error)) << error;
    helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
    for (size_t start = 0; start < corpus.size(); start += (size_t)perSegment) {
      std::vector<Doc> docs;
      for (size_t i = start; i < std::min(corpus.size(), start + (size_t)perSegment); i++) {
        const Row& r = corpus[i];
        Doc doc = flatdoc("id", docId(r.i), "small_i", r.small, "c_i", r.small, "g_s", r.group);
        if (r.x) doc.push_back({"x_i", *r.x});
        if (!r.n.empty()) doc.push_back({"n_is", r.n});
        docs.push_back(std::move(doc));
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
  }

  using Json = glz::generic_i64;

  // Runs `body` (a search request without its collection) on main.
  Result search(const std::string& body) {
    auto req = localReq(helper.getSearchEngine());
    std::string request = R"j({"collection":"main",)j" + body.substr(1);
    Result out;
    if (!api::read_json(req->rawRequest(), request, req->mr)) {
      out.error = "bad request JSON: " + request;
      return out;
    }
    req->execute(-1);
    out.ok = req->ok();
    if (!out.ok) {
      out.error = req->errorMsg();
      return out;
    }
    for (auto* response : req->responses) {
      std::string rendered = renderSearchResponseBody(response->proto);
      out.body += rendered;
      Json json;
      if (glz::read_json(json, rendered) || !json.contains("ops") || !json["ops"].contains("q")) continue;
      if (!json["ops"]["q"].contains("docs")) continue;
      for (auto& doc : json["ops"]["q"]["docs"].get_array()) {
        if (doc.contains("id")) out.ids.push_back(doc["id"].get_string());
        if (doc.contains("_sort_")) out.sortValues.push_back(glz::write_json(doc["_sort_"]).value_or(""));
      }
    }
    return out;
  }

  // The ids of `sort` (one clause or a JSON list) over every document.
  std::vector<std::string> sorted(const std::string& sort, int64_t limit, int64_t offset = 0,
                                  const std::string& extra = "") {
    auto result = search(R"j({"query":{"all":true},"sort":)j" + sort + R"j(,"limit":)j" + std::to_string(limit)
                         + R"j(,"offset":)j" + std::to_string(offset) + R"j(,"fields":["id"])j" + extra + "}");
    EXPECT_TRUE(result.ok) << sort << extra << ": " << result.error;
    return result.ids;
  }

  std::string error(const std::string& sort, const std::string& extra = "") {
    auto result = search(R"j({"query":{"all":true},"sort":)j" + sort + R"j(,"limit":5)j" + extra + "}");
    EXPECT_FALSE(result.ok) << sort;
    return result.error;
  }

  // The filter cache off, so a filter is never a cached set the match-window
  // product can lead with.
  struct UncachedFilters {
    FilterCache& cache;
    size_t savedBytes;
    explicit UncachedFilters(CollectionHelper& helper)
        : cache(*helper.collection().getReaderManager().filterCache),
          savedBytes(cache.configuration().maxBytes) {
      cache.resize(0);
    }
    ~UncachedFilters() { cache.resize(savedBytes); }
  };
};

auto nearestKey = [](const Row& r) { return absDiff(r.x); };

}  // namespace

TEST(PluginValueFunctionRegistryTest, validatesNames) {
  struct Function : PluginValueFunction {
    const PluginValueCall* make(ValueCallContext&) const override { return nullptr; }
  };
  PluginValueFunctionRegistry r;
  r.add("my_key", std::make_unique<Function>());
  EXPECT_THROW(r.add("my_key", std::make_unique<Function>()), std::invalid_argument);
  for (std::string name : {"min", "col", "let", "geo_distance", "sum", "_score_", "Bad-Name", "1st", ""}) {
    EXPECT_THROW(r.add(name, std::make_unique<Function>()), std::invalid_argument) << name;
  }
  EXPECT_THROW(r.add("null_function", nullptr), std::invalid_argument);
  ASSERT_NE(nullptr, r.find("my_key"));
  EXPECT_NE(nullptr, r.find("my_key")->plugin);
  EXPECT_EQ("my_key", r.find("my_key")->name);
  EXPECT_EQ(nullptr, r.find("other"));
  r.freeze();
  EXPECT_THROW(r.add("later", std::make_unique<Function>()), std::logic_error);

  initPlugins(addConfiguredPlugins);
  EXPECT_TRUE(Registries::global().valueFunctions.frozen());
  const ValueFunction* registered = ValueFunctionRegistry::find("abs_diff");
  ASSERT_NE(nullptr, registered);
  EXPECT_NE(nullptr, registered->plugin);
  EXPECT_EQ(nullptr, ValueFunctionRegistry::find("geo_distance")->plugin);
}

TEST_F(PluginValueFunctionTest, sortsLikeBruteForceInBothDirections) {
  EXPECT_EQ(bruteForce(rows, nearestKey, false, 0, 40), sorted(R"j("abs_diff(x_i, 17)")j", 40));
  EXPECT_EQ(bruteForce(rows, nearestKey, true, 0, 40), sorted(R"j("abs_diff(x_i, 17) desc")j", 40));
  EXPECT_EQ(bruteForce(rows, nearestKey, false, 300, 25), sorted(R"j("abs_diff(x_i, 17)")j", 25, 300));
  EXPECT_EQ(bruteForce(rows, nearestKey, false, 0, 30),
            sorted(R"j({"expr":"abs_diff(x_i, $c)","vars":{"c":17}})j", 30));
  // Every doc: missing values last in both directions.
  for (bool descending : {false, true}) {
    EXPECT_EQ(bruteForce(rows, nearestKey, descending, 0, rows.size()),
              sorted(descending ? R"j("abs_diff(x_i, 17) desc")j" : R"j("abs_diff(x_i, 17)")j",
                     (int64_t)rows.size()));
  }
  // A call is a value: inside a larger expression, and as a later clause.
  EXPECT_EQ(sorted(R"j("abs(x_i - 17) * 2 + 1")j", 40), sorted(R"j("abs_diff(x_i, 17) * 2 + 1")j", 40));
  EXPECT_EQ(sorted(R"j(["small_i", "abs(x_i - 17)"])j", 60), sorted(R"j(["small_i", "abs_diff(x_i, 17)"])j", 60));
  EXPECT_EQ(sorted(R"j(["abs(small_i - 2)", "x_i desc"])j", 60), sorted(R"j(["abs_diff(small_i, 2)", "x_i desc"])j", 60));
}

TEST_F(PluginValueFunctionTest, modePicksTheValueOfAMultiValuedField) {
  auto nearest = [](const Row& r) -> Key {
    if (r.n.empty()) return std::nullopt;
    return std::min(example::absDiff(r.n[0], CENTER), example::absDiff(r.n[1], CENTER));
  };
  auto farthest = [](const Row& r) -> Key {
    if (r.n.empty()) return std::nullopt;
    return std::max(example::absDiff(r.n[0], CENTER), example::absDiff(r.n[1], CENTER));
  };
  EXPECT_EQ(bruteForce(rows, nearest, false, 0, 40), sorted(R"j("min(abs_diff(n_is, 17))")j", 40));
  EXPECT_EQ(bruteForce(rows, farthest, true, 0, 40), sorted(R"j("max(abs_diff(n_is, 17)) desc")j", 40));
  // The sort's mode reaches the function the same way.
  EXPECT_EQ(bruteForce(rows, nearest, false, 0, 40), sorted(R"j({"expr":"abs_diff(n_is, 17)","mode":"min"})j", 40));
  EXPECT_EQ(bruteForce(rows, farthest, true, 0, 40),
            sorted(R"j({"expr":"abs_diff(n_is, 17)","mode":"max","dir":"desc"})j", 40));
  EXPECT_EQ(bruteForce(rows, nearest, false, 0, 40),
            sorted(R"j({"expr":" min(abs_diff(n_is, 17)) ","mode":"min"})j", 40));
  // Inside a larger expression, the reducer still picks.
  EXPECT_EQ(sorted(R"j("min(abs(n_is - 17)) + 1")j", 40), sorted(R"j("min(abs_diff(n_is, 17)) + 1")j", 40));
}

TEST_F(PluginValueFunctionTest, badCallsAreRequestErrors) {
  auto has = [](const std::string& error, const std::string& part) {
    return error.find(part) != std::string::npos;
  };
  EXPECT_TRUE(has(error(R"j("abs_diff(x_i)")j"), "abs_diff() takes 2 arguments, got 1"));
  EXPECT_TRUE(has(error(R"j("abs_diff(x_i, 1.5)")j"), "argument 2 must be an integer"));
  EXPECT_TRUE(has(error(R"j("abs_diff(g_s, 1)")j"), "must be an INT field"));
  EXPECT_TRUE(has(error(R"j("abs_diff(x_i, x_i + 1)")j"), "argument 2 must be a field name, number"));
  EXPECT_TRUE(has(error(R"j("abs_diff(x_i, $nope)")j"), "undefined variable $nope"));
  EXPECT_TRUE(has(error(R"j("abs_diff(17, x_i)")j"), "argument 1 must be a field name"));
  EXPECT_TRUE(has(error(R"j({"expr":"abs_diff(x_i, $c)","vars":{"c":"far"}})j"), "must be an integer"));
  EXPECT_TRUE(has(error(R"j("abs_diff(nope_xyz, 17)")j"), "nope_xyz"));
  EXPECT_TRUE(has(error(R"j("abs_diff(n_is, 17)")j"), "needs min() or max()"));
  EXPECT_TRUE(has(error(R"j({"expr":"abs_diff(x_i, 17)","mode":"sum"})j"), "cannot reduce plugin function"));
  EXPECT_TRUE(has(error(R"j({"expr":"min(abs_diff(n_is, 17))","mode":"max"})j"), "picks another value"));
  EXPECT_TRUE(has(error(R"j("nope_function(x_i, 17)")j"), "unknown value function 'nope_function()'"));
  // A per-document function is not a bucket value.
  auto facet = search(R"j({"query":{"all":true},"limit":0,"ops":{"f":{"field_facet":{"field":"g_s",)j"
                      R"j("ops":{"m":"abs_diff(x_i, 17) + max(x_i)"}}}}})j");
  EXPECT_FALSE(facet.ok);
}

TEST_F(PluginValueFunctionTest, stringArguments) {
  auto plusFour = [](const Row& r) -> Key { return r.small + 4; };
  EXPECT_EQ(bruteForce(rows, plusFour, false, 0, 30), sorted(R"j(["label_len(small_i, 'abcd')", "_docid_"])j", 30));
  EXPECT_EQ(bruteForce(rows, plusFour, true, 0, 30),
            sorted(R"j([{"expr":"label_len(small_i, $s)","vars":{"s":"a\"bc"},"dir":"desc"}, "_docid_"])j", 30));
  EXPECT_EQ(bruteForce(rows, plusFour, false, 0, 30), sorted(R"j(["label_len(small_i, \"ab\\\"c\")", "_docid_"])j", 30));
  EXPECT_NE(std::string::npos, error(R"j("label_len(small_i, 3)")j").find("must be a quoted string"));
  // Strings are arguments of plugin calls only.
  EXPECT_NE(std::string::npos, error(R"j("small_i + 'a'")j").find("quoted string"));
}

// A field argument resolves as a bare name in the same expression does: in a
// sort, through the field's sort binding (defaults.sort).
TEST_F(PluginValueFunctionTest, fieldArgumentsFollowTheSortBinding) {
  helper.clear();
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string parseError;
  ASSERT_TRUE(api::read_json(def, R"j({"fields":{"name":{"type":"string","plugin_type":{"name":"example_length"},)j"
      R"j("defaults":{"sort":"len"}}}})j", arena, &parseError)) << parseError;
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  const char* names[] = {"a", "abcde", "abc", "abcdefgh", "ab"};
  std::vector<Doc> docs;
  for (int i = 0; i < 5; i++) docs.push_back(flatdoc("id", docId(i + 1), "name", names[i]));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  std::vector<std::string> expected = {"d3", "d5", "d1", "d2", "d4"};
  EXPECT_EQ(expected, sorted(R"j(["abs_diff(name, 3)", "_docid_"])j", 5));
  EXPECT_EQ(expected, sorted(R"j(["abs(name - 3)", "_docid_"])j", 5));
  EXPECT_EQ(expected, sorted(R"j(["abs_diff(name__len, 3)", "_docid_"])j", 5));
  // Outside a sort the bare name is the string field itself.
  auto facet = search(R"j({"query":{"all":true},"limit":0,"ops":{"f":{"field_facet":{"field":"id",)j"
                      R"j("ops":{"m":"min(abs_diff(name, 3))"}}}}})j");
  EXPECT_FALSE(facet.ok);
  EXPECT_NE(std::string::npos, facet.error.find("must be an INT field")) << facet.error;
}

TEST_F(PluginValueFunctionTest, missingOptionsFollowTheSortOptions) {
  // Docs without x_i first, or sorted as a literal; the pruner stays off for
  // both and the order is the value expression's.
  for (std::string options : {R"j("missing":"_first")j", R"j("missing":0)j", R"j("missing":5000)j",
                              R"j("missing":"_last","dir":"desc")j", R"j("missing":"_first","dir":"desc")j"}) {
    auto plugin = sorted(R"j([{"expr":"abs_diff(x_i, 17)",)j" + options + R"j(}, "_docid_"])j", 50, 0);
    auto expression = sorted(R"j([{"expr":"abs(x_i - 17)",)j" + options + R"j(}, "_docid_"])j", 50, 0);
    EXPECT_EQ(expression, plugin) << options;
  }
  auto first = sorted(R"j({"expr":"abs_diff(x_i, 17)","missing":"_first"})j", 3);
  EXPECT_EQ((std::vector<std::string>{"d0", "d13", "d26"}), first);
}

TEST_F(PluginValueFunctionTest, prunerSkipsDocsAndKeepsTheOrder) {
  example::AbsDiffStats::skippedDocs = 0;
  example::AbsDiffStats::builds = 0;
  disableFieldSortSeeding = true;
  auto pruned = sorted(R"j("abs_diff(x_i, 17)")j", 10);
  EXPECT_GT(example::AbsDiffStats::builds.load(), 0);
  EXPECT_GT(example::AbsDiffStats::skippedDocs.load(), PER_SEGMENT);
  // The value expression is the plain sweep.
  EXPECT_EQ(sorted(R"j("abs(x_i - 17)")j", 10), pruned);
  EXPECT_EQ(sorted(R"j("min(abs(n_is - 17))")j", 10), sorted(R"j("min(abs_diff(n_is, 17))")j", 10));
  std::string filter = R"j(,"filter":[{"range":{"field":"small_i","gte":0}}])j";
  EXPECT_EQ(sorted(R"j("abs(x_i - 17)")j", 10, 0, filter), sorted(R"j("abs_diff(x_i, 17)")j", 10, 0, filter));
  // With an exact count the prune cannot skip.
  auto counted = search(R"j({"query":{"all":true},"sort":"abs_diff(x_i, 17)","limit":10,"count_limit":-1,"fields":["id"]})j");
  EXPECT_EQ(pruned, counted.ids);
  EXPECT_NE(std::string::npos, counted.body.find(R"j("found":)j" + std::to_string(rows.size()))) << counted.body.substr(0, 300);
  // Under collapse the groups are the value expression's.
  std::string collapse = R"j(,"collapse":{"field":"g_s"})j";
  EXPECT_EQ(sorted(R"j("abs(x_i - 17)")j", 12, 0, collapse), sorted(R"j("abs_diff(x_i, 17)")j", 12, 0, collapse));
}

// Whatever competitiveDocs answers, every doc is collected once: a run before
// `from` or an empty one is clamped, and nothing for the segment collects.
TEST_F(PluginValueFunctionTest, aMisbehavingPrunerCannotStallOrRepeatDocs) {
  disableFieldSortSeeding = true;
  auto expected = sorted(R"j("abs(x_i - 17)")j", 30);
  auto expectedAll = sorted(R"j("abs(x_i - 17)")j", (int64_t)rows.size());
  using Answer = example::AbsDiffStats::Answer;
  for (auto answer : {Answer::MALFORMED, Answer::NO_HINT, Answer::LATER, Answer::UNSUPPORTED}) {
    example::AbsDiffStats::answer = answer;
    EXPECT_EQ(expected, sorted(R"j("abs_diff(x_i, 17)")j", 30)) << (int)answer;
    auto all = sorted(R"j("abs_diff(x_i, 17)")j", (int64_t)rows.size());
    EXPECT_EQ(expectedAll, all) << (int)answer;
    std::ranges::sort(all);
    EXPECT_EQ(all.end(), std::ranges::adjacent_find(all)) << (int)answer;
  }
}

// Seed windows change only the visit order: every form of query sorts as the
// unseeded path, the windows were run, and no doc is collected twice. The
// primary clause is an expression, whose programs are bound again between
// rounds.
TEST_F(PluginValueFunctionTest, seedWindowsKeepTheResults) {
  std::string filter = R"j(,"filter":[{"range":{"field":"small_i","gte":0}}])j";
  struct Case {
    std::string sort;
    int64_t limit;
    int64_t offset = 0;
    std::string extra = "";
    bool seeds = true;  // seeding is for the ascending nearest-value prune
  };
  std::vector<Case> cases = {
      {R"j("abs_diff(x_i, 17)")j", 10},
      {R"j("abs_diff(x_i, 17)")j", 25, 300},
      {R"j("abs_diff(x_i, 17) desc")j", 20, 0, "", false},
      {R"j("abs_diff(x_i, 17)")j", 15, 0, filter},
      {R"j("min(abs_diff(n_is, 17))")j", 30},
      {R"j(["abs_diff(x_i, 17)", "g_s desc"])j", 40},
      {R"j(["abs_diff(small_i, 2)", "abs(x_i - 3)"])j", 50},
      {R"j("abs_diff(small_i, 2)")j", 700, 100},
      {R"j("abs_diff(x_i, 17)")j", 12, 0, R"j(,"collapse":{"field":"g_s"})j"},
      {R"j("abs_diff(x_i, 17)")j", (int64_t)rows.size()},
  };
  for (const auto& c : cases) {
    disableFieldSortSeeding = true;
    auto unseeded = sorted(c.sort, c.limit, c.offset, c.extra);
    disableFieldSortSeeding = false;
    example::AbsDiffStats::seededSegments = 0;
    auto seeded = sorted(c.sort, c.limit, c.offset, c.extra);
    EXPECT_EQ(unseeded, seeded) << c.sort << c.extra;
    EXPECT_EQ(c.seeds ? SEGMENTS : 0, example::AbsDiffStats::seededSegments.load()) << c.sort << c.extra;
    std::ranges::sort(seeded);
    EXPECT_EQ(seeded.end(), std::ranges::adjacent_find(seeded)) << c.sort;
  }
  EXPECT_EQ(bruteForce(rows, nearestKey, false, 0, rows.size()), sorted(R"j("abs_diff(x_i, 17)")j", (int64_t)rows.size()));
}

// The best keys at the end of the segment: unseeded, the bottom only tightens
// as the scan reaches them, so the prune barely pays off; seeded, the heap
// holds them before the sweep and the first consult skips nearly everything.
// Whatever seedWindows answers (none, or windows unsorted, overlapping,
// empty, reversed and past the segment), each doc is collected once.
TEST_F(PluginValueFunctionTest, seedWindowsPruneFromTheFirstConsult) {
  constexpr int N = 8000;
  std::vector<Row> corpus;
  for (int i = 0; i < N; i++) {
    // Three docs share each distance, nearest last.
    corpus.push_back(Row{i, CENTER + (N - 1 - i) / 3, i % 7, {}, "g" + std::to_string(i % 5)});
  }
  reindex(corpus, N);
  std::string filter = R"j(,"filter":[{"range":{"field":"small_i","gte":2}}])j";
  for (const std::string& extra : {std::string(), filter}) {
    std::vector<Row> domain;
    for (const auto& r : corpus) if (extra.empty() || r.small >= 2) domain.push_back(r);
    disableFieldSortSeeding = true;
    example::AbsDiffStats::skippedDocs = 0;
    auto unseeded = sorted(R"j("abs_diff(x_i, 17)")j", 10, 0, extra);
    int64_t unseededSkips = example::AbsDiffStats::skippedDocs.load();
    disableFieldSortSeeding = false;
    example::AbsDiffStats::skippedDocs = 0;
    example::AbsDiffStats::seedWindows = 0;
    auto seeded = sorted(R"j("abs_diff(x_i, 17)")j", 10, 0, extra);
    int64_t seededSkips = example::AbsDiffStats::skippedDocs.load();
    EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, 10), seeded) << extra;
    EXPECT_EQ(unseeded, seeded) << extra;
    EXPECT_GT(example::AbsDiffStats::seedWindows.load(), 0) << extra;
    EXPECT_GT(seededSkips, N * 9 / 10) << extra;
    EXPECT_LT(unseededSkips, N / 10) << extra;
    EXPECT_EQ(bruteForce(domain, nearestKey, false, 40, 20), sorted(R"j("abs_diff(x_i, 17)")j", 20, 40, extra)) << extra;
    using SeedAnswer = example::AbsDiffStats::SeedAnswer;
    for (auto answer : {SeedAnswer::NONE, SeedAnswer::MALFORMED}) {
      example::AbsDiffStats::seedAnswer = answer;
      auto all = sorted(R"j("abs_diff(x_i, 17)")j", (int64_t)domain.size(), 0, extra);
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, domain.size()), all) << extra << (int)answer;
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, 10), sorted(R"j("abs_diff(x_i, 17)")j", 10, 0, extra));
    }
    example::AbsDiffStats::seedAnswer = SeedAnswer::OWN;
  }
}

// A filter much sparser near the center than overall: round 0, sized by the
// overall density, leaves the heap short, so later rounds widen the windows
// until it fills and the sweep prunes from its first consult. On the windowed
// and the pull path (a query over a column-only field has no match-window
// product), and with later rounds overlapping the earlier ones, the results
// are brute force's and each doc is collected once.
TEST_F(PluginValueFunctionTest, seedRoundsFillTheHeapUnderASparseFilter) {
  using SeedAnswer = example::AbsDiffStats::SeedAnswer;
  constexpr int N = 20000;
  std::vector<Row> corpus;
  for (int i = 0; i < N; i++) {
    // Nearest last; of the nearest quarter, only every 1000th doc passes.
    int64_t small = i >= N * 3 / 4 ? (i % 1000 == 0 ? 3 : 0) : i % 7;
    corpus.push_back(Row{i, CENTER + (N - 1 - i) / 3, small, {}, "g" + std::to_string(i % 5)});
  }
  reindex(corpus, N);
  UncachedFilters uncached(helper);
  SkipStatsScope stats;
  std::vector<Row> domain;
  for (const auto& r : corpus) if (r.small >= 2) domain.push_back(r);
  for (std::string field : {"small_i", "c_i"}) {
    std::string range = R"j({"range":{"field":")j" + field + R"j(","gte":2}})j";
    bool pull = field == "c_i";
    auto run = [&](int64_t limit, int64_t offset) {
      auto result = search(R"j({"sort":"abs_diff(x_i, 17)","limit":)j" + std::to_string(limit) + R"j(,"offset":)j"
                           + std::to_string(offset) + R"j(,"fields":["id"],)j"
                           + (pull ? R"j("query":)j" + range : R"j("query":{"all":true},"filter":[)j" + range + "]")
                           + "}");
      EXPECT_TRUE(result.ok) << result.error;
      return result.ids;
    };
    disableFieldSortSeeding = true;
    auto unseeded = run(10, 0);
    disableFieldSortSeeding = false;
    for (auto answer : {SeedAnswer::OWN, SeedAnswer::OVERLAP}) {
      example::AbsDiffStats::seedAnswer = answer;
      SkipStats::reset();
      example::AbsDiffStats::skippedDocs = 0;
      example::AbsDiffStats::seedRounds = 0;
      auto seeded = run(10, 0);
      std::string what = field + " " + std::to_string((int)answer);
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, 10), seeded) << what;
      EXPECT_EQ(unseeded, seeded) << what;
      EXPECT_EQ(1, SkipStats::fieldSortSeedWindowActivations) << what;
      EXPECT_EQ(pull ? 1 : 0, SkipStats::fieldSortSeedWindowPullActivations) << what;
      EXPECT_GT(SkipStats::fieldSortSeedWindowRounds, 0) << what;
      // The sparse quarter stays within the bottom's distance; the rest is
      // skipped. (On the pull path the column range's cost estimate keeps the
      // example's heuristic from building its candidates.)
      if (!pull) {
        EXPECT_GT(example::AbsDiffStats::skippedDocs.load(), N / 2) << what;
      }
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 30, 20), run(20, 30)) << what;
      auto all = run((int64_t)domain.size(), 0);
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, domain.size()), all) << what;
    }
  }
}

// Until the heap fills, the sweep asks again after steps that double, not every
// few docs: under a filter with about a page of matches, or a collapse with
// fewer groups than the page, the heap fills late or never. Matches spread over
// the segment or clustered at its end, the results are brute force's.
TEST_F(PluginValueFunctionTest, aShortHeapStepsFurtherEachTime) {
  constexpr int N = 20000;
  disableFieldSortSeeding = true;
  for (bool clustered : {false, true}) {
    std::vector<Row> corpus;
    std::vector<Row> domain;
    for (int i = 0; i < N; i++) {
      bool match = clustered ? i >= N - 10 : i % (N / 10) == 7;
      corpus.push_back(Row{i, CENTER + (i * 7919) % N, match ? 3 : 0, {}, "g" + std::to_string(i % 3)});
      if (match) domain.push_back(corpus.back());
    }
    reindex(corpus, N);
    UncachedFilters uncached(helper);
    SkipStatsScope stats;
    std::string filter = R"j(,"filter":[{"range":{"field":"small_i","gte":2}}])j";
    for (int64_t limit : {1, 5, 10, 11, 1000}) {
      std::string what = fmt::format("{} limit {}", clustered ? "clustered" : "spread", limit);
      SkipStats::reset();
      auto ids = sorted(R"j("abs_diff(x_i, 17)")j", limit, 0, filter);
      EXPECT_EQ(bruteForce(domain, nearestKey, false, 0, (size_t)limit), ids) << what;
      EXPECT_GT(SkipStats::fieldSortPrunerShortHeapRanges, 0) << what;
      EXPECT_LE(SkipStats::fieldSortPrunerShortHeapRanges, 20) << what;
    }
    // Three groups never fill a page of ten, however many docs match.
    for (const std::string& domainFilter : {filter, std::string()}) {
      std::string collapse = domainFilter + R"j(,"collapse":{"field":"g_s"})j";
      auto expected = sorted(R"j("abs(x_i - 17)")j", 10, 0, collapse);
      SkipStats::reset();
      EXPECT_EQ(expected, sorted(R"j("abs_diff(x_i, 17)")j", 10, 0, collapse));
      EXPECT_GT(SkipStats::fieldSortPrunerShortHeapRanges, 0);
      EXPECT_LE(SkipStats::fieldSortPrunerShortHeapRanges, 20);
    }
    // Every doc matches: the heap fills after about a page of them.
    SkipStats::reset();
    EXPECT_EQ(bruteForce(corpus, nearestKey, false, 0, 10), sorted(R"j("abs_diff(x_i, 17)")j", 10));
    EXPECT_EQ(1, SkipStats::fieldSortPrunerShortHeapRanges);
  }
}

TEST_F(PluginValueFunctionTest, sortValuesReturnTheKey) {
  auto result = search(R"j({"query":{"all":true},"sort":["abs_diff(x_i, 17)","small_i desc"],"limit":3,"fields":["id","_sort_"]})j");
  ASSERT_TRUE(result.ok) << result.error;
  ASSERT_EQ(3u, result.sortValues.size()) << result.body;
  for (size_t i = 0; i < 3; i++) {
    const Row& r = rows[(size_t)std::stoi(result.ids[i].substr(1))];
    EXPECT_EQ("[" + std::to_string(*absDiff(r.x)) + "," + std::to_string(r.small) + "]", result.sortValues[i]);
  }
  // A doc without the value has null there.
  result = search(R"j({"query":{"all":true},"sort":"abs_diff(x_i, 17) desc","limit":1,"offset":)j"
                  + std::to_string(rows.size() - 1) + R"j(,"fields":["_sort_"]})j");
  ASSERT_EQ(1u, result.sortValues.size()) << result.body;
  EXPECT_EQ("[null]", result.sortValues[0]);
  // The mode-picked value.
  result = search(R"j({"query":{"all":true},"sort":{"expr":"abs_diff(n_is, 17)","mode":"max","dir":"desc"},"limit":1,"fields":["id","_sort_"]})j");
  ASSERT_EQ(1u, result.sortValues.size()) << result.body;
  const Row& top = rows[(size_t)std::stoi(result.ids[0].substr(1))];
  EXPECT_EQ("[" + std::to_string(std::max(example::absDiff(top.n[0], CENTER), example::absDiff(top.n[1], CENTER))) + "]",
            result.sortValues[0]);
}

// The same function in an aggregate's per-document input, as in a sort.
TEST_F(PluginValueFunctionTest, facetsReadTheSameValues) {
  auto facet = [&](const std::string& expr) {
    auto result = search(R"j({"query":{"all":true},"limit":0,"ops":{"f":{"field_facet":{"field":"g_s","limit":5,)j"
                         R"j("sort":[{"expr":"low","dir":"asc"}],"ops":{"low":"min()j" + expr
                         + R"j()","sum":"sum()j" + expr + R"j()"}}}}})j");
    EXPECT_TRUE(result.ok) << result.error;
    auto at = result.body.find(R"j("f":)j");
    return at == std::string::npos ? result.body : result.body.substr(at);
  };
  auto plugin = facet("abs_diff(x_i, 17) * 2");
  EXPECT_NE(std::string::npos, plugin.find("low")) << plugin;
  EXPECT_EQ(facet("abs(x_i - 17) * 2"), plugin);
  EXPECT_EQ(facet("min(abs(n_is - 17))"), facet("min(abs_diff(n_is, 17))"));
}
