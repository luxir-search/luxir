// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <random>

#include "luxir/query/PhraseQuery.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/StrictStorage.h"

namespace luxir::test {
namespace {

constexpr std::string_view schema = R"({
  "fields":{
    "title":{"type":"text","endpos":true,"stored":false,"analyzer":{
      "tokenizer":"whitespace","filters":[{"name":"stop","params":{"words":["the"]}},"example_stack_x"]},
      "variants":{"raw":{"type":"text","analyzer":"keyword","endpos":true}}},
    "lines":{"parent":"title","multi":"array"},
    "literal":{"type":"text","endpos":true,"analyzer":"keyword"},
    "plain":{"type":"text","analyzer":"whitespace"}
  }
})";

void setSchema(CollectionHelper& helper, std::string_view json) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error;
  helper.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
}

auto request(CollectionHelper& helper, std::string_view json) {
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(json, req->rawRequest(), req->mr);
  req->collection(helper.collection().getId().name);
  return req;
}

std::vector<std::string> ids(const LocalReq& req) {
  auto* list = req.docList();
  if (!list) return {};
  auto* column = list->columns.find("id");
  if (!column) return {};
  auto& values = std::get<api::ColStr>(column->kind).v;
  std::vector<std::string> result(values.begin(), values.end());
  std::ranges::sort(result);
  return result;
}

void expectIds(CollectionHelper& helper, std::string_view query, std::vector<std::string> expected) {
  std::string json = "{\"query\":" + std::string(query) + R"(,"limit":1000,"fields":["id"]})";
  auto req = request(helper, json);
  req->execute(-2);
  ASSERT_OK(req);
  EXPECT_EQ(expected, ids(*req)) << json;
}

TEST(MarkedPhraseTest, formsScoresAndValueSemantics) {
  CollectionHelper helper("phrase_marks");
  setSchema(helper, schema);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "x", "title", "x", "lines", std::vector<std::string>{"x", "y y"}),
      flatdoc("id", "leading", "title", "the x", "lines", std::vector<std::string>{"the x"}),
      flatdoc("id", "trailing", "title", "x the", "lines", std::vector<std::string>{"x the"}),
      flatdoc("id", "empty", "title", "", "lines", std::vector<std::string>{"z", ""}),
      flatdoc("id", "stop", "title", "the", "lines", std::vector<std::string>{"the", "the the"}),
      flatdoc("id", "pair", "title", "x z", "lines", std::vector<std::string>{"x z"}),
      flatdoc("id", "reverse", "lines", std::vector<std::string>{"z y"}),
      flatdoc("id", "separate", "lines", std::vector<std::string>{"x", "z z"}),
      flatdoc("id", "literal", "literal", "\x02"),
      flatdoc("id", "missing")}, UpdateMessage::COMMIT).success);

  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002x\u0003"}})", {"x"});
  expectIds(helper, R"({"phrase":{"field":"title","words":["\u0002","y","\u0003"]}})", {"x"});
  expectIds(helper, R"({"phrase":{"field":"title","words":["\u0002","x z","\u0003"],
                "positions":[0,0,1]}})", {"pair"});
  expectIds(helper, R"({"phrase":{"field":"title","terms":["\u0002","x","\u0003"],"positions":[0,0,1]}})", {"x"});
  expectIds(helper, R"("title:\"\u0002x\u0003\"")", {"x"});
  expectIds(helper, R"({"phrase":{"field":"title__raw","text":"\u0002x z\u0003"}})", {"pair"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002x"}})", {"pair", "trailing", "x"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"x\u0003"}})", {"leading", "x"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002the x\u0003"}})", {"leading"});
  // The stop word leaves a hole. A different word can occupy that same position.
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002x the\u0003"}})", {"pair", "trailing"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002the\u0003"}})", {});
  expectIds(helper, R"({"phrase":{"field":"lines","text":"\u0002\u0003"}})", {"empty"});
  expectIds(helper, R"({"phrase":{"field":"lines","text":"\u0003"}})",
            {"empty", "leading", "pair", "reverse", "separate", "stop", "trailing", "x"});
  expectIds(helper, R"({"phrase":{"field":"lines","terms":["\u0002","x","z","\u0003"],
                "positions":[0,0,101,103]}})", {});
  expectIds(helper, R"({"phrase":{"field":"lines","terms":["\u0002","y","z","\u0003"],"slop":1}})",
            {"pair"});
  expectIds(helper, R"({"phrase":{"field":"lines","terms":["\u0002","y","z","\u0003"],"slop":2}})",
            {"pair", "reverse"});
  expectIds(helper, R"({"phrase":{"field":"literal","terms_bin":["Ag=="]}})", {"literal"});

  auto bits = [&](std::string_view json) {
    auto req = request(helper, json);
    req->execute(-2);
    EXPECT_OK(req);
    std::map<std::string, uint32_t> result;
    auto* docs = req->docList();
    if (!docs || docs->row_count == 0) return result;
    const auto& names = std::get<api::ColStr>(docs->columns.at("id").kind).v;
    const auto& scores = std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
    for (size_t i = 0; i < names.size(); ++i) result.emplace(names[i], std::bit_cast<uint32_t>(scores[i]));
    return result;
  };
  constexpr auto query = R"({"query":{"phrase":{"field":"title","terms":["\u0002","x","\u0003"]}},
      "fields":["id"],"get_scores":true,"limit":9})";
  MarkedPhraseStats counters;
  MarkedPhraseStats::probe = &counters;
  auto restore = scope_guard([] { MarkedPhraseStats::probe = nullptr; });
  auto shortcut = bits(query);
  EXPECT_GT(counters.endsRead, 0);
  EXPECT_EQ(0, counters.positionsRead);
  ASSERT_TRUE(shortcut.contains("x"));
  {
    SearchOverridesGuard force(PhraseQuery::forceMarkedPositionsForTests);
    PhraseQuery::forceMarkedPositionsForTests = true;
    EXPECT_EQ(shortcut, bits(query));
    EXPECT_GT(counters.positionsRead, 0);
  }
  counters = {};
  auto ordinary = bits(R"({"query":{"phrase":{"field":"title","text":"x z"}},
      "fields":["id"],"get_scores":true,"limit":9})");
  EXPECT_EQ(0, counters.endsRead);
  EXPECT_EQ(ordinary, bits(R"({"query":{"phrase":{"field":"title","text":"\u0002x z\u0003"}},
      "fields":["id"],"get_scores":true,"limit":9})"));
  EXPECT_EQ((std::map<std::string, uint32_t>{{"empty", 0}}),
      bits(R"({"query":{"phrase":{"field":"lines","text":"\u0002\u0003"}},
              "fields":["id"],"get_scores":true,"limit":9})"));

  auto exactSuffix = bits(R"({"query":{"phrase":{"field":"title","terms":["x","\u0003"],"positions":[0,2]}},
      "fields":["id"],"get_scores":true})");
  auto sloppySuffix = bits(R"({"query":{"phrase":{"field":"title","terms":["x","\u0003"],"slop":1}},
      "fields":["id"],"get_scores":true})");
  ASSERT_TRUE(exactSuffix.contains("trailing") && sloppySuffix.contains("trailing"));
  EXPECT_LT(std::bit_cast<float>(sloppySuffix.at("trailing")), std::bit_cast<float>(exactSuffix.at("trailing")));

  auto windows = request(helper, R"({"query":{"all":true},
    "filter":[{"phrase":{"field":"title","text":"\u0002x\u0003"}}],
    "limit":0,"count_limit":-1,
    "ops":{"ids":{"field_facet":{"field":"id","limit":-1}}}})");
  windows->execute(-2);
  EXPECT_OK(windows);
  EXPECT_EQ(1, windows->getMatchCount());
  EXPECT_TRUE(renderSearchResponseBody(windows->responses.front()->proto).contains("\"val\":\"x\""));
  auto explain = request(helper, query);
  auto notes = helper.getSearchEngine().explain(explain->rawRequest(), "").notes;
  EXPECT_TRUE(std::ranges::any_of(notes, [](auto& note) { return note.contains("both boundaries"); }));
}

TEST(MarkedPhraseTest, validatesSyntaxAndCoverageBeforeRewrites) {
  CollectionHelper helper("phrase_mark_coverage");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace"}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "title", "x z z"), UpdateMessage::COMMIT).success);
  setSchema(helper, schema);
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "title", "x z z"), UpdateMessage::COMMIT).success);
  for (auto json : {
      R"({"query":{"phrase":{"field":"title","text":"\u0002absent\u0003"}},"limit":0})",
      R"({"query":{"phrase":{"field":"title","text":"\u0002the\u0003"}},"limit":0})",
      R"({"query":{"phrase":{"field":"title","text":"\u0002"}},"limit":0})",
      R"({"query":"title:\"\u0002absent\u0003\"","limit":0})"}) {
    auto req = request(helper, json);
    req->execute(-2);
    EXPECT_EQ("value_ends_incomplete", req->errorCode()) << req->errorMsg();
  }
  for (auto typed : {
      R"({"simple_query":{"fields":["title"],"q":"\u0002z\u0003"}})",
      R"({"simple_query":{"fields":["title"],"q":"\"\u0002z z\u0003\""}})",
      R"({"simple_query":{"fields":["title"],"q":"\"\\\u0002z z\\\u0003\""}})",
      R"({"simple_query":{"fields":["title"],"q":"\u0002title:\u0003\"z z\""}})"}) {
    expectIds(helper, typed, {"new", "old"});
  }
  auto disabled = request(helper, R"({"query":{"phrase":{"field":"plain","text":"\u0002z\u0003"}}})");
  disabled->execute(-2);
  EXPECT_EQ("value_ends_disabled", disabled->errorCode());
  for (auto json : {
      R"({"query":{"phrase":{"field":"title","text":"\u0003x\u0002"}}})",
      R"({"query":{"phrase":{"field":"title","text":"x\u0002 z"}}})",
      R"({"query":{"phrase":{"field":"title","text":"\u0002\u0002x"}}})",
      R"({"query":{"phrase":{"field":"title","words":["\u0002","x","\u0003"],"positions":[0,0,0]}}})",
      R"({"query":{"phrase":{"field":"title","text":"\u0002\u0003","slop":1}}})",
      R"({"query":{"match_phrase_prefix":{"field":"title","text":"x\u0002 z"}}})"}) {
    auto req = request(helper, json);
    req->execute(-2);
    EXPECT_FALSE(req->ok()) << json;
    EXPECT_NE("value_ends_incomplete", req->errorCode()) << json;
    EXPECT_NE("value_ends_disabled", req->errorCode()) << json;
  }
}

TEST(MarkedPhraseTest, matchUsesTheTokenizerForValueMarks) {
  CollectionHelper helper("mark_analysis");
  setSchema(helper, schema);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "literal", "literal", "a\x02\x03z", "title", "a\x02\x03z", "plain", "a\x02\x03z"),
      flatdoc("id", "spaced", "literal", "a z", "title", "a z", "plain", "a z")}, UpdateMessage::COMMIT).success);
  for (auto query : {
      R"({"match":{"field":"literal","val":"a\u0002\u0003z"}})",
      R"({"match":{"field":"title","val":"a\u0002\u0003z"}})",
      R"({"match":{"field":"plain","val":"a\u0002\u0003z"}})",
      R"({"multi_match":{"fields":["literal","title","plain"],"text":"a\u0002\u0003z"}})",
      R"({"multi_match":{"fields":["literal","title","plain"],"text":"a\u0002\u0003z","mode":"per_field"}})"}) {
    expectIds(helper, query, {"literal"});
  }
  auto prefix = request(helper, R"({"query":{"match_phrase_prefix":{"field":"plain","text":"x z\u0003"}}})");
  prefix->execute(-2);
  EXPECT_EQ("value_ends_disabled", prefix->errorCode());
}

TEST(MarkedPhraseTest, emptyOnlyAndLongRows) {
  CollectionHelper helper("phrase_mark_extents");
  setSchema(helper, schema);
  helper.getIndexWriter()->setMergeFactor(1000);
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "empty", "title", ""),
                               flatdoc("id", "missing")}, UpdateMessage::COMMIT).success);
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002\u0003"}})", {"empty"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0002"}})", {"empty"});
  expectIds(helper, R"({"phrase":{"field":"title","text":"\u0003"}})", {"empty"});

  std::vector<std::string> values(513, "y");
  values.back() = "z";
  ASSERT_TRUE(helper.index(flatdoc("id", "last", "lines", values), UpdateMessage::COMMIT).success);
  MarkedPhraseStats counters;
  MarkedPhraseStats::probe = &counters;
  auto restore = scope_guard([] { MarkedPhraseStats::probe = nullptr; });
  expectIds(helper, R"({"phrase":{"field":"lines","terms":["\u0002","z","\u0003"]}})", {"last"});
  EXPECT_LT(counters.endsRead, 40);
}

TEST(MarkedPhraseTest, ordinaryReadsLeaveEndsAlone) {
  CollectionHelper helper("phrase_mark_reads");
  setSchema(helper, schema);
  std::vector<Doc> rows;
  for (int i = 0; i < 1025; ++i) {
    rows.push_back(flatdoc("id", std::to_string(i), "title", i < 512 ? "z y" : "z"));
  }
  ASSERT_TRUE(helper.indexAll(rows, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory directory(std::shared_ptr<Directory>(writer, &writer->dir), counters, StrictWholeFiles::DENY);
  auto reader = std::make_shared<IndexReader>(directory, snapshot);
  ASSERT_TRUE(reader->hasCachedBaseImages());
  auto isEndsPart = [](const auto& part) {
    return part.field == "title" && (part.kind == PartKind::COLUMN || part.kind == PartKind::COLUMN_INDEX);
  };
  EXPECT_FALSE(std::ranges::any_of(reader->listParts(), isEndsPart));
  EXPECT_TRUE(std::ranges::any_of(reader->listParts({}, true), isEndsPart));
  EXPECT_EQ(0, counters->checksOf(PartKind::COLUMN_INDEX));
  auto run = [&](std::string_view json) {
    auto req = request(helper, json);
    req->reader = reader;
    req->execute(-2);
    EXPECT_OK(req);
    return req->getMatchCount();
  };
  EXPECT_EQ(1025, run(R"({"query":{"match":{"title":"z"}},"limit":0,"count_limit":-1})"));
  EXPECT_EQ(512, run(R"({"query":{"phrase":{"field":"title","text":"z y"}},"limit":0,"count_limit":-1})"));
  EXPECT_EQ(0, counters->checksOf(PartKind::COLUMN));
  EXPECT_EQ(0, counters->checksOf(PartKind::COLUMN_INDEX));
  auto positions = counters->checksOf(PartKind::POSITIONS);
  MarkedPhraseStats probe;
  MarkedPhraseStats::probe = &probe;
  auto restore = scope_guard([] { MarkedPhraseStats::probe = nullptr; });
  EXPECT_EQ(513, run(R"({"query":{"phrase":{"field":"title","text":"\u0002z\u0003"}},
                        "limit":0,"count_limit":-1})"));
  EXPECT_GT(counters->checksOf(PartKind::COLUMN), 0);
  EXPECT_GT(counters->checksOf(PartKind::COLUMN_INDEX), 0);
  EXPECT_EQ(positions, counters->checksOf(PartKind::POSITIONS));
  EXPECT_EQ(1, probe.zonesSkipped);
  EXPECT_EQ(513, probe.endsRead);
}

TEST(MarkedPhraseTest, prefixAndPerFieldPhrasesRespectMarks) {
  CollectionHelper helper("phrase_mark_expansions");
  setSchema(helper, schema);
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "foal", "title", "red foal"),
      flatdoc("id", "fox", "title", "red fox", "lines", std::vector<std::string>{"red fox"}),
      flatdoc("id", "hole", "title", "red fox the"),
      flatdoc("id", "lone", "title", "fox"),
      flatdoc("id", "split", "lines", std::vector<std::string>{"red", "fox"}),
      flatdoc("id", "twice", "title", "fox fox"),
      flatdoc("id", "over", "title", "great red fox"),
      flatdoc("id", "array", "lines", std::vector<std::string>{"extra red foal", "red fox"})
  }, UpdateMessage::COMMIT).success);

  expectIds(helper, R"({"match_phrase_prefix":{"field":"title","text":"\u0002red fo\u0003","max_expansions":1}})",
            {"foal"});
  expectIds(helper, R"({"match_phrase_prefix":{"field":"title","text":"\u0002red fo\u0003","max_expansions":2}})",
            {"foal", "fox"});
  expectIds(helper, R"({"match_phrase_prefix":{"field":"title","text":"\u0002red fo\u0003","slop":1}})",
            {"foal", "fox", "hole", "over"});
  expectIds(helper, R"({"match_phrase_prefix":{"field":"title","text":"\u0002fo\u0003"}})", {"lone"});
  expectIds(helper, R"({"match_phrase_prefix":{"field":"title","text":"\u0002fox fo\u0003","slop":1}})", {"twice"});
  expectIds(helper, R"({"match_phrase_prefix":{"field":"lines","text":"\u0002red fo\u0003","slop":0}})",
            {"array", "fox"});
  expectIds(helper, R"({"multi_match":{"fields":["title","lines"],"mode":"per_field","phrase":{},
                         "text":"\u0002red fox\u0003"}})", {"array", "fox"});
  auto unsupported = request(helper, R"({"query":{"multi_match":{"fields":["title","plain"],
                         "mode":"per_field","phrase":{},"text":"\u0002red fox\u0003"}}})");
  unsupported->execute(-2);
  EXPECT_EQ("value_ends_disabled", unsupported->errorCode());
}

bool bruteValue(std::span<const uint8_t> value, std::span<const int32_t> words,
                std::span<const int32_t> coords, PhraseAnchors anchors, int32_t slop) {
  std::vector<int32_t> chosen;
  int32_t min = INT_MAX, max = INT_MIN;
  auto include = [&](int32_t delta) {
    min = std::min(min, delta);
    max = std::max(max, delta);
  };
  if (anchors.hasStart()) include(-anchors.start);
  if (anchors.hasEnd()) include((int32_t)value.size() - anchors.end);
  auto walk = [&](auto&& self, size_t slot, int32_t lo, int32_t hi) -> bool {
    if (slot == words.size()) return (int64_t)hi - lo <= slop;
    for (int32_t pos = 0; pos < (int32_t)value.size(); ++pos) {
      if (!(value[(size_t)pos] & (1 << words[slot]))) continue;
      bool sameTermOutOfOrder = false;
      for (size_t j = 0; j < slot; ++j) sameTermOutOfOrder |= words[j] == words[slot] && pos <= chosen[j];
      if (sameTermOutOfOrder) continue;
      chosen.push_back(pos);
      auto delta = pos - coords[slot];
      auto found = self(self, slot + 1, std::min(lo, delta), std::max(hi, delta));
      chosen.pop_back();
      if (found) return true;
    }
    return false;
  };
  return walk(walk, 0, min, max);
}

TEST(MarkedPhraseTest, randomizedTinyStreamsAgreeWithExhaustiveMembership) {
  CollectionHelper helper("phrase_mark_random");
  setSchema(helper, schema);
  helper.getIndexWriter()->setMergeFactor(1000);
  std::mt19937 random(123);
  std::vector<std::vector<std::vector<uint8_t>>> docs(60);
  const std::string_view words[] = {"x", "y", "z", "the"};
  for (size_t first = 0; first < docs.size(); first += 10) {
    std::vector<Doc> rows;
    for (size_t doc = first; doc < first + 10; ++doc) {
      docs[doc].resize(random() % 4);
      std::vector<std::string> text;
      for (auto& value : docs[doc]) {
        value.resize(random() % 6);
        auto& line = text.emplace_back();
        for (auto& position : value) {
          auto word = random() % 4;
          if (!line.empty()) line += " ";
          line += words[word];
          position = (uint8_t)(word == 0 ? 3 : word == 3 ? 0 : 1 << word);
        }
      }
      rows.push_back(flatdoc("id", std::to_string(doc), "lines", text));
    }
    ASSERT_TRUE(helper.indexAll(rows, UpdateMessage::COMMIT).success);
  }
  ASSERT_TRUE(helper.deleteByIds({"2", "12", "21"}, UpdateMessage::COMMIT).success);
  const int slops[] = {0, 1, 2, 99, 100, 101};
  for (int trial = 0; trial < 140; ++trial) {
    size_t slots = 1 + random() % 3;
    std::vector<int32_t> tokens(slots), coords(slots);
    for (size_t i = 0; i < slots; ++i) {
      tokens[i] = (int32_t)(random() % 3);
      coords[i] = (i ? coords[i - 1] + 1 : 0) + (int32_t)(random() % 2);
    }
    PhraseAnchors anchors;
    if (trial % 3 != 1) anchors.start = 0;
    if (trial % 3 != 0) anchors.end = coords.back() + 1 + (int32_t)(random() % 2);
    int32_t slop = slops[trial % std::size(slops)];
    auto req = localReq(helper.getSearchEngine());
    auto& cursor = req->collection("phrase_mark_random").topDocs("q").limit(100).countLimit().fields({"id"});
    auto& phrase = cursor.rawQuery().kind.emplace<api::PhraseQuery>();
    phrase.field = "lines";
    phrase.slop = slop;
    std::vector<std::string_view> terms;
    std::vector<int32_t> positions;
    if (anchors.hasStart()) { terms.push_back("\x02"); positions.push_back(anchors.start); }
    for (size_t i = 0; i < slots; ++i) { terms.push_back(words[tokens[i]]); positions.push_back(coords[i]); }
    if (anchors.hasEnd()) { terms.push_back("\x03"); positions.push_back(anchors.end); }
    phrase.terms = terms;
    phrase.positions = positions;
    req->execute(-2);
    ASSERT_OK(req);
    std::vector<std::string> expected;
    for (size_t doc = 0; doc < docs.size(); ++doc) {
      if (doc == 2 || doc == 12 || doc == 21) continue;
      if (std::ranges::any_of(docs[doc], [&](const auto& value) {
        return bruteValue(value, tokens, coords, anchors, slop);
      })) expected.push_back(std::to_string(doc));
    }
    std::ranges::sort(expected);
    EXPECT_EQ(expected, ids(*req)) << trial;
    EXPECT_EQ((int64_t)expected.size(), req->getMatchCount()) << trial;
  }
}

} // namespace
} // namespace luxir::test
