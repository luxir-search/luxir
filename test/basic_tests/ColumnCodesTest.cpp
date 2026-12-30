// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <map>
#include <optional>
#include <random>

#include "luxir/reader/IntColReader.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/ColumnCodes.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/query/TypoQuery.h"
#include "luxir/LuxirConfig.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TaskSpawnCounter.h"
#include "test/TestReadScope.h"

namespace luxir::test {
namespace {

class ColumnCodesTest : public LuxirTest {
protected:
  CollectionHelper helper{"column_codes"};
  ColumnCodesCache& cache = luxirNode->getColumnCodes();
  const uint64_t limit = cache.limit();
  const int32_t minDocs = cache.minDocs;
  std::mt19937 rng{testing::UnitTest::GetInstance()->random_seed() + 1u};

  void SetUp() override {
    cache.setMaxBytes(8 << 20);
    cache.minDocs = 1;
    helper.getIndexWriter()->setAutomaticMerges(false);
  }
  void TearDown() override {
    cache.setMaxBytes(limit);
    cache.minDocs = minDocs;
  }

  ReaderManager& readers() { return helper.getIndexWriter()->snapshots.readers; }

  void prime(std::initializer_list<std::string_view> columns) {
    for (auto column : columns) readers().columnCodes->prime("", column);
    readers().columnCodes->opened(*readers().getReader());
    cache.waitIdle();
  }

  auto instant(std::string_view q, std::string_view options, std::string_view more, int32_t maxParallel = 1) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}",{}}}}},"get_scores":true,"fields":["id"],"limit":10{}}})",
                                  q, options, more), req->rawRequest(), req->mr);
    req->collection("column_codes").execute(maxParallel);
    return req;
  }
};

TEST_F(ColumnCodesTest, codesBoundTheirValues) {
  std::vector<Doc> docs;
  for (int i = 0; i < 5000; i++) {
    Doc doc = flatdoc("id", std::to_string(i));
    int64_t skewed = (int64_t)std::exp2((double)(rng() % 6000) / 100.0);
    if (i % 7 != 0) doc.push_back({"skewed_i", i % 11 == 0 ? -skewed : skewed});
    if (i % 3 != 0) doc.push_back({"few_i", i % 5});
    if (i % 5 != 0) doc.push_back({"many_is", std::vector<int64_t>{skewed, -5, i}});
    doc.push_back({"real_d", i == 17 ? INFINITY : (double)skewed / 7 - 100});
    docs.push_back(std::move(doc));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  prime({"skewed_i", "few_i", "many_is", "real_d"});

  auto reader = readers().getReader();
  auto& segment = reader->segments().front();
  TestReadScope reads;
  for (std::string_view name : {"skewed_i", "few_i", "many_is", "real_d"}) {
    SCOPED_TRACE(name);
    const auto& field = *segment.postingsReader().fieldInfo(name);
    ColumnCodesSearch search;
    const auto* codes = search.find(*reader, segment, field, 1);
    ASSERT_NE(nullptr, codes);
    auto known = codes->known();
    ASSERT_LT(known.size(), ColumnCodes::MOST);
    int64_t before = INT64_MIN;
    size_t used = 0;
    for (const auto& values : known) {
      if (values.min > values.max) continue;
      used++;
      EXPECT_LT(before, values.max);
      before = values.max;
    }
    IntColReader column(segment.postingsReader(), field);
    IntColReader::SparseIterator docsWith(column);
    std::vector<int32_t> count(known.size());
    int32_t highest = 0;  // documents that have the largest value of all
    int32_t next = docsWith.next();
    for (int32_t doc = 0; doc < segment.maxDoc(); doc++) {
      uint8_t code = codes->byDoc()[doc];
      if (doc != next) {
        EXPECT_EQ(known.size(), code) << doc;
        continue;
      }
      ASSERT_LT(code, known.size()) << doc;
      count[code]++;
      auto [from, to] = column.multiValued() ? column.getStartEndValueRank(docsWith.rank())
          : std::pair<int64_t, int64_t>{docsWith.rank(), docsWith.rank() + 1};
      int64_t largest = INT64_MIN;
      for (int64_t rank = from; rank < to; rank++) {
        int64_t value = column.valueColumn().valueAt(rank);
        largest = std::max(largest, value);
        EXPECT_LE(known[code].min, value);
        EXPECT_GE(known[code].max, value);
      }
      highest += largest == known.back().max;
      next = docsWith.next();
    }
    // Nothing else shares the code of the largest value.
    EXPECT_EQ(highest, count.back());
    if (name == "few_i") EXPECT_EQ(5u, used);
    else EXPECT_GT(used, 100u);
    for (size_t code = 0; code < known.size(); code++) EXPECT_EQ(count[code] > 0, known[code].min <= known[code].max) << code;
  }
  EXPECT_EQ(4u, cache.stats().tables);
  EXPECT_GE(cache.stats().bytes, 4u * 5000u);
}

TEST_F(ColumnCodesTest, limitAndSmallColumns) {
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "n_i", 1), flatdoc("id", "b", "n_i", 2)}, UpdateMessage::COMMIT).success);
  auto reader = readers().getReader();
  auto& segment = reader->segments().front();
  const auto& field = *segment.postingsReader().fieldInfo("n_i");
  auto found = [&] {
    ColumnCodesSearch().find(*reader, segment, field, 1000);
    cache.waitIdle();
    ColumnCodesSearch search;
    return search.find(*reader, segment, field, 1000) != nullptr;
  };
  cache.setMaxBytes(0);
  EXPECT_FALSE(found());
  cache.setMaxBytes(8 << 20);
  cache.minDocs = 3;
  EXPECT_FALSE(found());
  EXPECT_EQ(0u, cache.stats().bytes);
  cache.minDocs = 2;
  EXPECT_TRUE(found()) << reader->segments().size() << " segments, " << field.docsWithField << " documents, "
                       << cache.stats().refused << " refused, " << cache.stats().built << " built";
  EXPECT_FALSE(cache.eligible(*segment.postingsReader().fieldInfo("id")));
}

TEST_F(ColumnCodesTest, limitFollowsTheMemoryOfTheNode) {
  for (int64_t mb : {0, 1600}) {
    LuxirConfig config;
    config.max_ram_mb = mb;
    config.resolveRamBudgets();
    EXPECT_EQ(mb == 0 ? INT64_MAX : 100 << 20, config.search.column_codes_max_bytes);
  }
}

// A list asks for codes by the documents that its filter leaves to score.
TEST_F(ColumnCodesTest, filteredListsAskForLess) {
  std::vector<Doc> docs;
  for (int i = 0; i < 4000; i++) docs.push_back(flatdoc("id", std::to_string(i), "title_un", "stone", "votes_i", i, "some_i", i % 500));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto built = [&](std::string_view more) {
    uint64_t before = cache.stats().built;
    for (int i = 0; i < 5; i++) {
      auto req = instant("s", R"("fields":["title_un"],"popularity":{"field":"votes_i","reference":1000})", more);
      EXPECT_TRUE(req->ok() && req->docList()->row_count > 0);
    }
    cache.waitIdle();
    return cache.stats().built - before;
  };
  EXPECT_EQ(0u, built(R"(,"count_limit":-1,"filter":["some_i:0"])"));
  EXPECT_EQ(1u, built(R"(,"count_limit":-1)"));
}

std::vector<std::pair<std::string, uint32_t>> hits(const api::DocList& list) {
  std::vector<std::pair<std::string, uint32_t>> out;
  if (list.row_count == 0) return out;
  auto ids = std::get<api::ColStr>(list.columns.at("id").kind).v;
  auto scores = std::get<api::ColFloat>(list.columns.at("_score_").kind).v;
  for (size_t i = 0; i < ids.size(); i++) out.emplace_back(ids[i], std::bit_cast<uint32_t>(scores[i]));
  return out;
}

// Inner parts of a window can be passed over before its postings are read. A document
// from any of the runs that are left can be a hit.
TEST_F(ColumnCodesTest, windowsReadInRuns) {
  std::vector<Doc> docs;
  for (int i = 0; i < 20000; i++) {
    // Parts with short titles are between others whose titles are too long for a hit,
    // and the first has none of the best. The words have some weight as half of the
    // documents lack them, but what begins with an s has little.
    const bool matches = i < 10000;
    const bool brief = i % 512 < 256;
    const bool best = brief && i > 1024 && rng() % 100 == 0;
    std::string title = matches ? "the season the sea" : "stone";
    for (size_t n = best ? 0 : brief ? 2 + rng() % 3 : 30; n > 0; n--) title += " far";
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", title, "votes_i", best || rng() % 4 == 0 ? 5000 : (int64_t)(rng() % 100)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  prime({"votes_i"});
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests, TypoQuery::exhaustiveProximityForTests, TypoQuery::checkDropsForTests);
  TypoQuery::lookAheadForTests = TypoQuery::checkDropsForTests = true;
  for (std::string_view q : {"thesea s", "theseas", "the sea s"}) {
    std::array<std::vector<std::pair<std::string, uint32_t>>, 2> found;
    for (bool exhaustive : {true, false}) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      auto req = instant(q, R"("fields":["title_un"],"popularity":{"field":"votes_i","reference":1000})", "");
      ASSERT_OK(req);
      found[exhaustive] = hits(*req->docList());
    }
    EXPECT_EQ(10u, found[true].size()) << q;
    EXPECT_EQ(found[true], found[false]) << q;
  }
}

// Documents are passed over by what all of their words can give together. The floor is that of 20 hits,
// as corrections are looked for if there are fewer. Each text has words of its own.
TEST_F(ColumnCodesTest, ceilingsOfTypedText) {
  std::vector<Doc> docs;
  auto add = [&](int times, const std::string& title, const std::string& body) {
    while (times-- > 0) docs.push_back(flatdoc("id", std::to_string(docs.size()), "title_un", title, "body_un", body));
  };
  // Where one word is a correction, the others count for less, too.
  add(10, "one ther two", "one two pen four five six");
  add(40, "the", "one two pen four five six");
  add(6000, "one two the four five six", "one two pen four five six");
  // Few documents have far more than the hits, and most have a little less.
  add(10, "stone sea", "one");
  add(40, "one two stone four five", "one two sea four five");
  add(6000, "one two stone four five six", "one two sea four five six");
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  SearchOverridesGuard guard(TypoQuery::lookAheadForTests, TypoQuery::exhaustiveProximityForTests);
  TypoQuery::lookAheadForTests = true;
  auto priced = [&](std::string_view q) {
    auto run = [&](bool exhaustive) {
      TypoQuery::exhaustiveProximityForTests = exhaustive;
      return instant(q, R"("fields":["title_un","body_un"])", R"(,"count_limit":-1)");
    };
    auto want = run(true);
    SkipStatsScope stats;
    auto got = run(false);
    EXPECT_TRUE(want->ok() && got->ok()) << q;
    EXPECT_EQ(10, want->docList()->row_count) << q;
    EXPECT_EQ(hits(*want->docList()), hits(*got->docList())) << q;
    return SkipStats::typoDocsScored;
  };
  EXPECT_LT(priced("ther pe"), 2000);
  EXPECT_LT(priced("stone se"), 2000);
}

// The hits, scores, their order and the counts of typed text do not depend on the codes,
// and most of its matches are passed over by them.
TEST_F(ColumnCodesTest, typedTextRankedByColumns) {
  FanoutGrainGuard grain(1);  // 0 hands out what it can
  const std::array words{"stone", "story", "stars", "sea", "the", "tale", "thorn", "ash", "arch", "night", "cs", "c", "s"};
  constexpr int64_t now = 1800000000000, day = 86400000;
  SearchOverridesGuard clock(forcedDateMathNowEpochMillis);
  forcedDateMathNowEpochMillis = now;
  // Titles know where they end, and so do the names, of which a book can have several.
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "title_un":{"type":"text","endpos":true,"analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}},
    "names_un":{"type":"text","endpos":true,"multi":"array","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}}
  }})", arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  int id = 0;
  auto make = [&](bool columns) {
    Doc doc = flatdoc("id", std::to_string(id++));
    auto text = [&](size_t most) {
      std::string out;
      for (size_t n = 1 + rng() % most; n > 0; n--) out.append(words[std::min(rng() % words.size(), rng() % words.size())]).append(n > 1 ? " " : "");
      return out;
    };
    doc.push_back({"title_un", text(5)});
    if (rng() % 3) doc.push_back({"body_un", text(20)});
    if (rng() % 3) doc.push_back({"names_un", std::vector<std::string>{text(2), text(3)}});
    doc.push_back({"keep_i", (int64_t)(rng() % 3)});
    if (!columns) return doc;
    doc.push_back({"same_dt", now});
    // Ties at the top, values below 0, and one far above the others.
    int64_t votes = rng() % 40 == 0 ? 90000 : (int64_t)std::exp2((double)(rng() % 1300) / 100.0) - 3;
    if (id == 40) votes = int64_t{1} << 60;
    if (rng() % 9) doc.push_back({"votes_i", votes});
    if (rng() % 9) doc.push_back({"votes_is", std::vector<int64_t>{votes, -7, 3}});
    if (rng() % 9) doc.push_back({"released_dt", now + ((int64_t)(rng() % 4000) - 3000) * day});
    return doc;
  };
  auto add = [&](int size, bool columns) {
    std::vector<Doc> docs;
    while (size-- > 0) docs.push_back(make(columns));
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  };
  ASSERT_NO_FATAL_FAILURE(add(4000, true));
  prime({"votes_i", "votes_is", "released_dt", "same_dt"});
  // New segments get codes, too. One has none of the columns.
  ASSERT_NO_FATAL_FAILURE(add(3000, true));
  ASSERT_NO_FATAL_FAILURE(add(1500, false));
  for (int i = 0; i < 300; i++) ASSERT_TRUE(helper.deleteById(std::to_string(rng() % 7000)).success);
  std::vector<Doc> updated;
  for (int i = 0; i < 200; i++) {
    updated.push_back(make(true));
    updated.back().front() = {"id", std::to_string(rng() % 7000)};
  }
  ASSERT_TRUE(helper.indexAll(updated, UpdateMessage::COMMIT).success);
  readers().getReader();
  cache.waitIdle();

  const std::string popular = R"("popularity":{"field":"votes_i","reference":20000})";
  const std::string recent = R"("recency":{"field":"released_dt","half_life":"90d"})";
  const std::string both = popular + "," + recent;
  const std::string several = R"("popularity":{"field":"votes_is","reference":100,"strength":0.3},"recency":[
      {"field":"released_dt","half_life":"1y","strength":3},{"field":"released_dt","half_life":"7d"}])";
  auto run = [&](std::string_view q, std::string_view factors, std::string_view box, std::string_view more, int32_t maxParallel) {
    std::string_view fields = box.contains("\"fields\"") ? "" : R"(,"fields":["title_un","names_un",{"field":"body_un","weight":0.5}])";
    return instant(q, std::format(R"({}{}{}{},"optional_between":["ash"])", fields, factors.empty() ? "" : ",", factors, box).substr(1),
                   more, maxParallel);
  };
  // What the ceilings of the text follow from, up to factors that hardly any float can have.
  const std::string always = R"(,"relax":{"typos_below":"always","missing_below":"always","max_missing":2})";
  const std::array<std::string, 13> boxes{
      "", R"(,"relax":{"typos_below":100000,"missing_below":100000,"max_missing":1})", R"(,"typos":true,"operator":"or")",
      R"(,"factors":{"typos":1,"spacing":1,"missing":1,"whole_word":1})" + always,
      R"(,"factors":{"typos":0.8,"spacing":0.9,"missing":0.7,"whole_word":40})" + always,
      R"(,"factors":{"typos":1e-44,"spacing":1e-38,"missing":3e-22,"whole_word":2})" + always,
      R"(,"factors":{"spacing":1e-42,"typos":1e-42,"whole_word":1e30})",
      R"(,"fields":[{"field":"title_un","weight":1e-44},{"field":"body_un","weight":3e-45}],"factors":{"whole_word":1e30})",
      R"(,"factors":{"whole_word":1000000},"prefix":{"typos":"whole"},"typos":[2,4])" + always,
      R"(,"factors":{"missing":1},"prefix":{"typos":false})" + always,
      R"(,"fields":[{"field":"title_un","typos":false},{"field":"body_un","weight":2,"spacing":false}],"factors":{"typos":1,"spacing":1})" + always,
      R"(,"fields":[{"field":"title_un","prefix":false},{"field":"body_un","typos":[1,3]}],"tie":0.4)" + always,
      R"(,"fields":["title_un"],"proximity":{"weight":3,"start":0.1,"whole":1})"};
  SearchOverridesGuard checks(TypoQuery::checkDropsForTests, TypoQuery::lookAheadForTests);
  TypoQuery::checkDropsForTests = true;
  std::map<std::string_view, std::array<size_t, 2>> asked;  // and how many of them were cut
  for (std::string_view q : {"s", "t", "th", "the", "sto", "the s", "a st", "stone t", "stone ", "st the a", "nigh storn",
                             "thesea s", "thestars", "ni ght s", "seastone t", "cs", "cs t", "tale cs", "s c s", "st -ash",
                             "stone ash sea", "the ash th", "stone ash sea ash", "s ash sea a", "sea ash stroy ash the"}) {
    for (std::string_view factors : {std::string(), popular, recent, both, several}) {
      for (std::string_view more : {"", R"(,"count_limit":-1)", R"(,"filter":["keep_i:1"],"count_limit":-1)",
                                    R"(,"filter":["votes_i:[5 TO *]"],"count_limit":50)", R"(,"filter":["votes_i:[5 TO *]"])",
                                    R"(,"filter":["-keep_i:1"])"}) {
        for (int n = 0; n < 2; n++) {
          const auto& box = boxes[rng() % boxes.size()];
          TypoQuery::lookAheadForTests = rng() % 2;
          SCOPED_TRACE(std::format("{} {} {} {}", q, factors, more, box));
          auto want = [&] {
            SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests);
            TypoQuery::exhaustiveProximityForTests = true;
            return run(q, factors, box, more, 1);
          }();
          ASSERT_OK(want);
          for (int32_t maxParallel : {1, 0, -1}) {
            SCOPED_TRACE(maxParallel);
            std::optional<SkipStatsScope> stats;  // with it, 0 is the same as 1
            if (maxParallel == 1) stats.emplace();
            auto got = run(q, factors, box, more, maxParallel);
            ASSERT_OK(got);
            EXPECT_EQ(hits(*want->docList()), hits(*got->docList()));
            if (more.find("count_limit\":-1") != more.npos) {
              EXPECT_EQ(want->docList()->found, got->docList()->found);
              EXPECT_EQ(want->docList()->found_complete, got->docList()->found_complete);
            }
            if (maxParallel != 1) continue;
            asked[more][0]++;
            asked[more][1] += SkipStats::typoCeilingCuts > 0;
          }
          if (HasFailure()) return;
        }
      }
    }
  }
  // Some requests have few matches, and others are scored in another way.
  for (const auto& [more, times] : asked) EXPECT_GT(times[1], times[0] / 4) << more << " of " << times[0];

  // Beside a filter nothing is left out that somebody has to see.
  auto facets = [](const api::DocList& list) {
    std::string json;
    if (const auto* op = list.ops.find("kept")) {
      EXPECT_TRUE(api::write_json(**op, json));
    }
    return json;
  };
  for (std::string_view more : {R"(,"ops":{"kept":{"field_facet":{"field":"keep_i"}}})", R"(,"min_score":0.1,"count_limit":-1)", R"(,"min_score":0.1)",
                                R"(,"collapse":"votes_i")", R"(,"collapse":"votes_i","count_limit":-1,"ops":{"kept":{"field_facet":{"field":"keep_i"}}})"}) {
    for (std::string_view q : {"s", "the s", "stone t"}) {
      for (std::string_view filter : {"votes_i:[5 TO *]", "-keep_i:1"}) {
        for (std::string_view box : {"", R"(,"relax":{"typos_below":3000,"missing_below":3000,"max_missing":1})"}) {
          SCOPED_TRACE(std::format("{} {} {} {}", q, filter, more, box));
          TypoQuery::lookAheadForTests = true;
          auto answer = [&](bool exhaustive) {
            SearchOverridesGuard guard(TypoQuery::exhaustiveProximityForTests);
            TypoQuery::exhaustiveProximityForTests = exhaustive;
            return run(q, popular, box, std::format(R"(,"filter":["{}"]{})", filter, more), 1);
          };
          auto exhaustive = answer(true), pruned = answer(false);
          ASSERT_OK(exhaustive);
          ASSERT_OK(pruned);
          const auto& want = *exhaustive->docList();
          const auto& got = *pruned->docList();
          EXPECT_GT(want.row_count, 0);
          EXPECT_EQ(hits(want), hits(got));
          EXPECT_EQ(facets(want), facets(got));
          EXPECT_TRUE(want.found == got.found || !more.contains("count_limit"));
        }
      }
    }
  }

  // A second factor, which is the same for all documents, does not blur the first.
  TypoQuery::lookAheadForTests = true;
  auto priced = [&](std::string_view factors) {
    SkipStatsScope stats;
    auto got = run("s", factors, "", R"(,"count_limit":-1)", 1);
    EXPECT_TRUE(got->ok());
    return got->docList()->found.value() - SkipStats::typoCeilingCuts;
  };
  int64_t one = priced(popular);
  int64_t two = priced(popular + R"(,"recency":{"field":"same_dt","half_life":"90d"})");
  EXPECT_LE(two, one + one / 10 + 20);
}

// Closeness does not need a word that may be missing between its neighbors. That must not raise
// the ceilings for the other words, which no answer would show, as it only costs work.
TEST_F(ColumnCodesTest, listedWordsRaiseNoOtherCeiling) {
  // Only titles that know where they end can be whole.
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  ASSERT_TRUE(api::read_json(def, R"({"fields":{
    "title_un":{"type":"text","endpos":true,"analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}}
  }})", arena));
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  std::vector<Doc> docs;
  for (int i = 0; i < 20000; i++) {
    // Every one has the listed word, and none has its neighbors side by side. Most have the last one elsewhere.
    std::string title = i % 4 == 0 ? "stone and sea" : "stone and";
    for (uint32_t n = i % 3 == 0 ? rng() % 6 : 0; n > 0; n--) title += " tale";
    docs.push_back(flatdoc("id", std::to_string(i), "title_un", title, "body_un", i % 4 == 0 ? "tale" : "sea",
                           "votes_i", (int64_t)std::exp2((double)(rng() % 1600) / 100.0)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  prime({"votes_i"});
  for (std::string_view q : {"stone and sea", "stone and se", "stone sea"}) {
    SCOPED_TRACE(q);
    std::array<int64_t, 2> cuts;
    std::array<std::vector<std::pair<std::string, uint32_t>>, 2> found;
    for (size_t listed = 0; listed < 2; listed++) {
      SkipStatsScope stats;
      auto got = instant(q, std::format(R"("fields":["title_un","body_un"],"popularity":{{"field":"votes_i","reference":20000}},"optional_between":[{}])",
                                        listed ? "\"and\"" : ""), R"(,"count_limit":-1)");
      ASSERT_OK(got);
      found[listed] = hits(*got->docList());
      cuts[listed] = SkipStats::typoCeilingCuts;
    }
    EXPECT_EQ(found[0], found[1]);
    EXPECT_GT(cuts[0], 1000);
    EXPECT_EQ(cuts[0], cuts[1]);
  }
}

} // namespace
} // namespace luxir::test
