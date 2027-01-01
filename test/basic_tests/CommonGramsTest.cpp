// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <bit>
#include <map>
#include <random>
#include <set>

#include <fmt/format.h>
#include <glaze/glaze.hpp>
#include <oneapi/tbb/task_group.h>

#include "luxir/api/padded_input.h"
#include "luxir/index/CommonGramsMerge.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/search/ops/TopDocsReq.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/JsonResponse.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/ScratchBytes.h"
#include "luxir/store/SortedScratchRanges.h"
#include "luxir/store/StorageReadError.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

void setSchema(CollectionHelper& helper, std::string_view json,
               api::SchemaRequest_::Mode mode = api::SchemaRequest_::Mode::SET) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error;
  helper.collection().updateSchema(def, mode);
}

using Hit = std::pair<int32_t, int32_t>;  // Doc and first position.

std::vector<Hit> positions(TermsEnum& terms) {
  std::vector<Hit> hits;
  DocsPosEnum docs(terms.postingsState());
  PosEnum pos(docs);
  int32_t df = 0;
  for (auto doc = docs.next(); doc != PostingsReader::END; doc = docs.next()) {
    ++df;
    pos.startPositions();
    for (auto n = docs.termFreq(); n > 0; --n) hits.emplace_back(doc, pos.nextPosition());
  }
  EXPECT_EQ(terms.docFreq(), df);
  EXPECT_EQ(terms.totalTermFreq(), hits.size());
  return hits;
}

std::string pairKey(std::string_view a, std::string_view b) {
  return std::string(a).append(" ").append(b);
}

void checkImpacts(PostingsReader& reader, const DecodedFieldRecord& parent, TermsEnum& terms,
                  std::span<const Hit> hits) {
  NormsReader norms(reader, parent);
  std::map<uint8_t, int32_t> maxByNorm;
  for (size_t i = 0; i < hits.size();) {
    auto doc = hits[i].first;
    size_t past = i + 1;
    while (past < hits.size() && hits[past].first == doc) ++past;
    auto& max = maxByNorm[parent.norms() ? norms.value(doc) : 0];
    max = std::max(max, (int32_t)(past - i));
    i = past;
  }
  int32_t best = 0;
  std::vector<int32_t> wantNorms, wantTfs, storedNorms, storedTfs;
  for (auto [norm, tf] : maxByNorm) {
    if (tf <= best) continue;
    wantNorms.push_back(norm);
    wantTfs.push_back(tf);
    best = tf;
  }
  terms.readTermImpactFrontier(storedNorms, storedTfs);
  EXPECT_EQ(wantNorms, storedNorms);
  EXPECT_EQ(wantTfs, storedTfs);
}

void checkField(PostingsReader& reader, const char* name, int n, int64_t expectedLimit = 0) {
  TestReadScope reads;
  auto* field = reader.fieldInfo(name);
  ASSERT_NE(nullptr, field);
  auto* projected = reader.fieldInfo(commonGramName(name));
  ASSERT_TRUE(projected && projected->commonGrams());
  EXPECT_EQ(field->docsWithField, projected->docsWithField);
  EXPECT_EQ(field->docsBitmap(), projected->docsBitmap());
  EXPECT_EQ(nullptr, projected->norms());
  MemPool pool;
  TermsEnum words(pool, reader, *field);
  const auto total = field->indexedTotals().sumTotalTermFreq;
  const int64_t b = ((int64_t)n * 4 + 2) / 3;
  const auto* grams = projected->commonGrams();
  if (!expectedLimit) expectedLimit = std::max((int64_t)1, (total + b - 1) / b);
  EXPECT_EQ(expectedLimit, grams->minTtf);
  std::vector<std::string> covered;
  std::map<Hit, std::vector<std::string>> byPosition;
  int64_t sum = 0;
  while (words.nextTerm()) {
    auto hits = positions(words);
    sum += (int64_t)hits.size();
    std::string word(std::string_view(words.term()));
    bool include = word.size() <= 127 && !word.contains(' ') && (int64_t)hits.size() >= grams->minTtf;
    EXPECT_EQ(include, field_parts::CommonGrams::covers(grams, (int64_t)hits.size(), word));
    if (!include) continue;
    covered.push_back(word);
    for (auto hit : hits) byPosition[hit].push_back(word);
  }
  EXPECT_EQ(total, sum);
  EXPECT_EQ(covered.size(), grams->numWords);

  std::map<std::string, std::vector<Hit>> expected;
  for (const auto& [hit, left] : byPosition) {
    auto next = byPosition.find({hit.first, hit.second + 1});
    if (next == byPosition.end()) continue;
    for (const auto& a : left) {
      for (const auto& b : next->second) expected[pairKey(a, b)].push_back(hit);
    }
  }

  TermsEnum pairs(pool, reader, *projected);
  std::map<std::string, std::vector<Hit>> actual;
  while (pairs.nextTerm()) {
    auto hits = positions(pairs);
    checkImpacts(reader, *field, pairs, hits);
    actual.emplace(std::string_view(pairs.term()), std::move(hits));
  }
  EXPECT_EQ(expected, actual);
  for (const auto& a : covered) {
    for (const auto& b : covered) {
      auto key = pairKey(a, b);
      EXPECT_EQ(expected.contains(key), pairs.seek(key)) << a << ", " << b;
    }
  }
}

void forceMerge(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder force;
  ASSERT_TRUE(helper.submit(force.commit(true, 1)).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());
}

constexpr std::string_view GRAM_SCHEMA =
    R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":3}}})";
constexpr std::string_view PLAIN_SCHEMA =
    R"({"fields":{"title":{"type":"text","analyzer":"whitespace"}}})";
constexpr auto SMALL = "b a b c d d d d";
constexpr auto LARGE = "a b a b a b a b b a a a a a c c c c c c";

void checkMerged(CollectionHelper& helper, int64_t limit) {
  IndexReader reader(helper.getIndexWriter()->dir);
  ASSERT_EQ(1u, reader.segments().size());
  checkField(reader.segments().front().postingsReader(), "title", 3, limit);
}

std::string phraseJson(std::string_view field, char first, char second) {
  return fmt::format(R"({{"phrase":{{"field":"{}","terms":["{}","{}"]}}}})", field, first, second);
}

std::string phraseJson(std::string_view field, std::string_view words, std::span<const int32_t> offsets = {}) {
  auto result = fmt::format(R"({{"phrase":{{"field":"{}","terms":[)", field);
  for (size_t i = 0; i < words.size(); ++i) {
    if (i) result += ',';
    result += fmt::format(R"("{}")", words[i]);
  }
  result += ']';
  if (!offsets.empty()) {
    result += R"(,"positions":[)";
    for (size_t i = 0; i < offsets.size(); ++i) {
      if (i) result += ',';
      result += std::to_string(offsets[i]);
    }
    result += ']';
  }
  return result + "}}";
}

auto searchPhrase(CollectionHelper& helper, std::string_view query, bool disabled, int limit,
                  bool wire = false, int countLimit = -1, bool profile = false) {
  auto req = localReq(helper.getSearchEngine());
  auto json = fmt::format(R"({{"flags":{},"query":{},"limit":{},"count_limit":{},
                              "get_scores":true,"document_format":"columns","fields":["id"]}})",
                          disabled ? R"(["no_common_grams"])" : "[]", query, limit, countLimit);
  parseQueryRequest(json, req->rawRequest(), req->mr);
  if (profile) req->rawRequest().profile = true;
  if (wire) {
    std::vector<std::byte> bytes;
    EXPECT_TRUE(api::encode(req->rawRequest(), bytes));
    api::SearchRequest decoded;
    EXPECT_TRUE(api::decode(decoded, api::copyToPaddedInput(bytes, req->mr), req->mr));
    req->rawRequest() = decoded;
  }
  req->collection(helper.collection().getId().name).execute(false);
  return req;
}

void comparePhraseResults(CollectionHelper& helper, LocalReq& pairs, LocalReq& words) {
  ASSERT_TRUE(pairs.ok()) << pairs.errorMsg();
  ASSERT_TRUE(words.ok()) << words.errorMsg();
  const auto& a = *pairs.docList();
  const auto& b = *words.docList();
  EXPECT_EQ(a.found, b.found);
  EXPECT_EQ(a.found_complete, b.found_complete);
  EXPECT_EQ(a.found_gte, b.found_gte);
  EXPECT_EQ(a.found_estimated, b.found_estimated);
  ASSERT_EQ(a.row_count, b.row_count);
  if (a.row_count > 0) {
    EXPECT_TRUE(std::ranges::equal(std::get<api::ColStr>(a.columns.at("id").kind).v,
                                  std::get<api::ColStr>(b.columns.at("id").kind).v));
    auto as = std::get<api::ColFloat>(a.columns.at("_score_").kind).v;
    auto bs = std::get<api::ColFloat>(b.columns.at("_score_").kind).v;
    ASSERT_EQ(as.size(), bs.size());
    for (size_t i = 0; i < as.size(); ++i) {
      EXPECT_EQ(std::bit_cast<uint32_t>(as[i]), std::bit_cast<uint32_t>(bs[i])) << i;
    }
  }
  auto& engine = helper.getSearchEngine();
  EXPECT_EQ(engine.explain(pairs.rawRequest(), {}).notes, engine.explain(words.rawRequest(), {}).notes);
}

void comparePhrase(CollectionHelper& helper, std::string_view query, int limit) {
  SCOPED_TRACE(query);
  auto pairs = searchPhrase(helper, query, false, limit);
  auto words = searchPhrase(helper, query, true, limit);
  comparePhraseResults(helper, *pairs, *words);
}

std::string openQuote(std::string_view field, std::string_view text) {
  return fmt::format(R"({{"instant_query":{{"q":"\"{}","fields":["{}"],"relax":false,"proximity":false}}}})",
                     text, field);
}

void checkOpenQuotePair(CollectionHelper& helper) {
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  TopDocsReq::disableOpenQuoteTryForTests = true;
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  std::string text = "a b wax ";
  for (int i = 0; i < 2 * Postings::POSITIONS_BLOCK_SIZE; ++i) text += "a ";
  text += "c ";
  for (int i = 0; i < 2 * Postings::POSITIONS_BLOCK_SIZE; ++i) text += "b ";
  text += "wax";
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "title", text), UpdateMessage::COMMIT).success);

  for (bool disabled : {false, true}) {
    SCOPED_TRACE(disabled);
    for (bool present : {true, false}) {
      SCOPED_TRACE(present);
      SkipStatsScope stats;
      auto req = searchPhrase(helper, openQuote("title", present ? "a b wa" : "b a wa"), disabled, present ? 10 : 0);
      ASSERT_OK(req);
      EXPECT_EQ(present ? 1 : 0, req->docList()->found);
      EXPECT_EQ(disabled, SkipStats::posBlocksDecoded > 0);
      if (!present && !disabled) {
        EXPECT_EQ(0, SkipStats::posSeeks);
        EXPECT_EQ(0, SkipStats::quoteListsRead);
      }
    }
  }
}

void checkPhraseBoundary(CollectionHelper& helper, bool cached) {
  helper.getIndexWriter()->setAutomaticMerges(false);
  setSchema(helper, GRAM_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "title", "b b b a a a c d"), UpdateMessage::COMMIT).success);
  IndexReader reader(helper.getIndexWriter()->dir);
  checkField(reader.segments().front().postingsReader(), "title", 3, 2);
  {
    TestReadScope reads;
    auto& postings = reader.segments().front().postingsReader();
    EXPECT_EQ(cached, postings.core().isCached(postings.fieldInfo("title")->terms()->dictionaryBlocks()));
  }
  auto count = [&](char a, char b, bool disabled, int expected, bool verify) {
    SCOPED_TRACE(phraseJson("title", a, b));
    SkipStatsScope stats;
    auto req = searchPhrase(helper, phraseJson("title", a, b), disabled, 0, true);
    ASSERT_OK(req);
    EXPECT_EQ(expected, req->getMatchCount());
    EXPECT_EQ(verify, SkipStats::phraseVerifies > 0);
    if (!verify) {
      EXPECT_EQ(0, SkipStats::posSeeks);
      EXPECT_EQ(0, SkipStats::posBlocksDecoded);
    }
  };
  count('a', 'b', false, 0, false); // Covered, but absent.
  count('a', 'b', true, 0, true);
  count('a', 'c', false, 1, true);  // c is one below the cutoff.
  count('a', 'a', false, 1, false);
  comparePhrase(helper, phraseJson("title", 'a', 'a'), 10); // Two overlapping matches in one document.
  ASSERT_TRUE(helper.index(flatdoc("id", "two", "title", "a a c c b b e e"), UpdateMessage::COMMIT).success);
  count('a', 'c', false, 2, true);  // c is covered in the second segment only.
  comparePhrase(helper, phraseJson("title", 'a', 'c'), 10);
  comparePhrase(helper, phraseJson("title", "aaa"), 10);
  comparePhrase(helper, phraseJson("title", "abb"), 0);
  setSchema(helper, PLAIN_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "uncovered", "title", "a b"), UpdateMessage::COMMIT).success);
  count('a', 'b', false, 1, true);  // The b-a segment's pair miss cannot exclude this hit.
}

} // namespace

TEST(CommonGramsTest, phraseCoverageAndOverlappingFrequency) {
  CollectionHelper helper;
  checkPhraseBoundary(helper, false);
}

TEST(CommonGramsTest, phraseOnCachedStore) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  LuxirNode node(config);
  CollectionHelper helper(node);
  checkPhraseBoundary(helper, true);
}

TEST(CommonGramsTest, coveredMissDoesNotExcludeUncoveredSegment) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-gram-miss-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  LuxirNode node(config);
  CollectionHelper helper(node);
  checkPhraseBoundary(helper, false);
}

TEST(CommonGramsTest, profileShowsSelectedSlotsAndProvenAbsence) {
  CollectionHelper helper;
  helper.getIndexWriter()->setAutomaticMerges(false);
  setSchema(helper, PLAIN_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "title", "a b c z"), UpdateMessage::COMMIT).success);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "present", "title", "a b c z a b c z c c c b b"),
                           UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "absent", "title", "a x b c z"), UpdateMessage::COMMIT).success);

  auto check = [&](std::string query, int limit, std::string_view present, bool disabled = false) {
    auto req = searchPhrase(helper, query, disabled, limit, false, -1, true);
    ASSERT_OK(req);
    const auto& profile = req->responses.back()->proto.profile;
    ASSERT_TRUE(profile);
    std::set<std::pair<int, std::string_view>> details;
    for (const auto& op : profile->ops) for (const auto& piece : op.pieces) {
      if (piece.kind != "common_grams") continue;
      ASSERT_EQ(1u, piece.details.size());
      details.emplace(piece.segment, piece.details.front());
    }
    if (disabled) EXPECT_TRUE(details.empty());
    else EXPECT_EQ((decltype(details){{1, present}, {2, "absent [a b]"}}), details);
  };
  check(phraseJson("title", 'a', 'b'), 0, "slots [a b]");
  check(phraseJson("title", "abc"), 10, "slots [a b, b c]");
  constexpr std::array<int32_t, 4> gapped{0, 1, 2, 7};
  check(phraseJson("title", "abcz", gapped), 10, "slots [a b, b c, z]");
  check(openQuote("title", "a b c z"), 0, "slots [a b, b c]");
  check(phraseJson("title", "abc"), 10, "", true);
}

TEST(CommonGramsTest, longerPhraseOpensOnlyTheCoverAndProvesAnAbsentMiddlePair) {
  CollectionHelper helper;
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  std::string text = "a b c a z c d c ";
  for (int i = 0; i < 2 * Postings::POSITIONS_BLOCK_SIZE; ++i) text += "b ";
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "title", text), UpdateMessage::COMMIT).success);

  auto abc = phraseJson("title", "abc");
  comparePhrase(helper, abc, 10);
  {
    IndexReader reader(helper.getIndexWriter()->dir);
    MemPool pool;
    Query::Context context(pool, reader);
    std::array<std::string_view, 3> terms{"a", "b", "c"};
    std::array<int32_t, 3> offsets{0, 1, 2};
    PhraseQuery phrase("title", terms, offsets);
    auto* weight = phrase.createWeight(context, 0);
    EXPECT_EQ(2u, weight->conjunctionOrderForTests(reader.segments()[0]).size());
  }
  for (bool disabled : {false, true}) {
    SCOPED_TRACE(disabled);
    {
      SkipStatsScope stats;
      auto req = searchPhrase(helper, abc, disabled, 10);
      ASSERT_OK(req);
      EXPECT_EQ(1, req->getMatchCount());
      EXPECT_GT(SkipStats::phraseVerifies, 0);
      // Only the middle word has full position blocks. Both pair lists have
      // one position and the cover reads those instead.
      EXPECT_EQ(disabled, SkipStats::posBlocksDecoded > 0);
    }
    {
      SkipStatsScope stats;
      auto req = searchPhrase(helper, phraseJson("title", "abdc"), disabled, 0);
      ASSERT_OK(req);
      EXPECT_EQ(0, req->getMatchCount());
      EXPECT_EQ(disabled, SkipStats::phraseVerifies > 0);
      if (!disabled) {
        EXPECT_EQ(0, SkipStats::posBlocksDecoded);
      }
    }
  }
}

TEST(CommonGramsTest, phraseParityAcrossSegmentsAndUses) {
  CollectionHelper helper;
  helper.getIndexWriter()->setAutomaticMerges(false);
  std::minstd_rand rng(82430);
  constexpr std::string_view vocabulary = "abcdxy";
  auto text = [&] {
    std::string result;
    int words = 3 + rng() % 34;
    for (int i = 0; i < words; ++i) {
      if (i) result += ' ';
      if (rng() % 7 == 0) result += "hole";
      else result += vocabulary[rng() % vocabulary.size()];
    }
    return result;
  };
  for (int segment = 0; segment < 3; ++segment) {
    auto part = segment == 0 ? "" : R"(,"common_grams":1500)";
    setSchema(helper, fmt::format(R"({{"fields":{{"order":"int",
      "title":{{"type":"text","multi":"array","k1":2.1,"b":0.48,"analyzer":{{"tokenizer":"whitespace",
        "filters":[{{"name":"stop","params":{{"words":["hole"]}}}},"example_stack_x","example_stack_x"]}}{}}},
      "plain":{{"type":"text","analyzer":"whitespace","norms":false{}}}}},
      "index_sort":{{"keys":[{{"field":"order"}}]}}}})", part, part));
    CollectionHelper::UpdateBuilder docs;
    constexpr int ROWS_PER_SEGMENT = 350;
    for (int row = 0; row < ROWS_PER_SEGMENT; ++row) {
      auto id = segment * ROWS_PER_SEGMENT + row;
      auto first = row == 0 ? "a b r c d" : text();
      auto second = row == 0 ? "a b hole c d" : text();
      auto plain = row == 0 ? "a b r c d a b hole c d" : text();
      auto json = fmt::format(R"({{"id":"{}","order":{},"title":["{}","{}"],"plain":"{}"}})",
                              id, 3 * ROWS_PER_SEGMENT - id, first, second, plain);
      docs.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
    }
    ASSERT_TRUE(helper.submit(docs.commit()).success);
  }
  ASSERT_TRUE(helper.deleteById("422", UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.durableSegmentCount());
  {
    IndexReader reader(helper.getIndexWriter()->dir);
    int covered = 0;
    for (const auto& segment : reader.segments()) {
      covered += segment.postingsReader().fieldInfo("title__cgram_") != nullptr;
    }
    EXPECT_EQ(2, covered);
  }
  auto compareUses = [&](const std::string& title, const std::string& plain) {
    comparePhrase(helper, title, 10);
    comparePhrase(helper, title, 0);
    comparePhrase(helper, fmt::format(R"({{"boolean":{{"filter":[{}],"required":[{}]}}}})", title, plain), 10);
    comparePhrase(helper, fmt::format(R"({{"boolean":{{"prohibited":[{}],"filter":[{{"all":true}}]}}}})", title), 0);
    comparePhrase(helper, fmt::format(R"({{"boolean":{{"optional":[{},{}]}}}})", title, plain), 10);
    comparePhrase(helper, fmt::format(R"({{"dis_max":{{"queries":[{},{{"boost":{{"query":{},"boost":1.3}}}}],"tie":0.2}}}})",
                                      title, plain), 10);
    comparePhrase(helper, fmt::format(R"json({{"rescore":{{"query":{},"expr":"score * (order / 31)"}}}})json", title), 10);
  };
  compareUses(phraseJson("title", "abrcd"), phraseJson("plain", "abrcd"));
  constexpr std::array<int32_t, 4> gap{0, 1, 3, 4};
  compareUses(phraseJson("title", "abcd", gap), phraseJson("plain", "abcd", gap));
  for (auto repeat : {"aaa", "abab"}) {
    compareUses(phraseJson("title", repeat), phraseJson("plain", repeat));
  }
  for (int i = 0; i < 24; ++i) {
    size_t length = 2 + (size_t)i % 5;
    std::string title(length, 'a');
    std::string plain(length, 'a');
    std::vector<int32_t> offsets(length);
    for (size_t j = 0; j < length; ++j) {
      title[j] = vocabulary[rng() % vocabulary.size()];
      plain[j] = vocabulary[rng() % vocabulary.size()];
      offsets[j] = (int32_t)j + (i % 3 == 0 && j >= 2);
    }
    compareUses(phraseJson("title", title, offsets), phraseJson("plain", plain, offsets));
  }
}

TEST(CommonGramsTest, phraseParityInChildRows) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  LuxirNode node(config);
  CollectionHelper helper(node);
  setSchema(helper, R"({"fields":{"items":"nested","items.title":{"type":"text","common_grams":1500,
                      "analyzer":"whitespace","multi":"array"}}})");
  CollectionHelper::UpdateBuilder docs;
  for (auto json : {R"({"id":"one","items":[{"title":["a a","b a b"]},{"title":["a b a b"]}]})",
                    R"({"id":"two","items":[{"title":["a","b"]},{},{"title":["b b a"]}]})",
                    R"({"id":"three","items":[{"title":["a b a b a b"]}]})"}) {
    docs.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
  }
  ASSERT_TRUE(helper.submit(docs.commit()).success);
  ASSERT_TRUE(helper.deleteById("three", UpdateMessage::COMMIT).success);
  for (auto words : {"ab", "aba", "abab"}) {
    auto join = fmt::format(R"({{"to_parent":{{"path":"items","score":"sum","query":{}}}}})", phraseJson("title", words));
    comparePhrase(helper, join, 10);
    auto hits = searchPhrase(helper, join, false, 10);
    ASSERT_OK(hits);
    EXPECT_EQ(1, hits->getMatchCount());
  }
}

TEST(CommonGramsTest, typedSplitWithAndWithoutCommonGrams) {
  CollectionHelper helper;
  helper.getIndexWriter()->setAutomaticMerges(false);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "twice", "title", "blade runner blade runner"),
                               flatdoc("id", "once", "title", "blade runner")},
                              UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "apart", "title", "blade the runner"), UpdateMessage::COMMIT).success);

  auto query = R"({"simple_query":{"q":"bladerunner","fields":["title"],"typos":false,"spacing":true}})";
  comparePhrase(helper, query, 10);
  comparePhrase(helper, query, 0);
  auto hits = searchPhrase(helper, query, false, 10);
  ASSERT_OK(hits);
  EXPECT_EQ(2, hits->getMatchCount());
  auto ids = std::get<api::ColStr>(hits->docList()->columns.at("id").kind).v;
  EXPECT_TRUE(std::ranges::equal(ids, std::array<std::string_view, 2>{"twice", "once"}));
}

TEST(CommonGramsTest, openQuoteReadsPairPositionsAndProvesAbsence) {
  CollectionHelper helper;
  checkOpenQuotePair(helper);
}

TEST(CommonGramsTest, openQuoteOnCachedStore) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  LuxirNode node(config);
  CollectionHelper helper(node);
  checkOpenQuotePair(helper);
  SkipStatsScope stats;
  auto req = searchPhrase(helper, openQuote("title", "a b wa"), false, 10);
  ASSERT_OK(req);
  EXPECT_EQ(1, req->getMatchCount());
  EXPECT_GT(SkipStats::quoteCheckLiteralLists, 0);

  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace"},
      "other":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  CollectionHelper::UpdateBuilder arms;
  arms.add(flatdoc("id", "title_lead", "title", "a b z water", "other", "a z b water"));
  arms.add(flatdoc("id", "other_hit", "title", "a z b water", "other", "a b water"));
  ASSERT_TRUE(helper.submit(arms.commit()).success);
  auto across = searchPhrase(helper, R"({"instant_query":{"q":"\"a b wa","fields":["title","other"],
                             "relax":false,"proximity":false}})", false, 10, false, 0);
  ASSERT_OK(across);
  auto ids = std::get<api::ColStr>(across->docList()->columns.at("id").kind).v;
  EXPECT_TRUE(std::ranges::contains(ids, std::string_view("other_hit")));
}

TEST(CommonGramsTest, openQuoteParityAcrossSegmentsAndUses) {
  CollectionHelper helper;
  helper.getIndexWriter()->setAutomaticMerges(false);
  SearchOverridesGuard restore(TopDocsReq::disableOpenQuoteTryForTests);
  std::minstd_rand rng(74193);
  const std::array vocabulary{"alpha", "beta", "gamma", "delta", "y"};
  std::vector<std::string> finished{"alpha", "alpha alpha", "alpha beta gamma",
                                    "alpha beta hole y delta", "y delta hole"};
  for (int i = 0; i < 20; ++i) {
    std::string pattern = vocabulary[rng() % vocabulary.size()];
    for (int j = 0; j < i % 4; ++j) {
      pattern += rng() % 4 == 0 ? " hole " : " ";
      pattern += vocabulary[rng() % vocabulary.size()];
    }
    finished.push_back(std::move(pattern));
  }
  for (auto option : {"", R"(,"common_grams":1500)", R"(,"common_grams":4)"}) {
    setSchema(helper, fmt::format(R"({{"fields":{{"order":"int","title":{{"type":"text","analyzer":{{
      "tokenizer":"whitespace","filters":[{{"name":"stop","params":{{"words":["hole"]}}}},"example_stack_x",
        "example_stack_x"]}}{}}}}},"index_sort":{{"keys":[{{"field":"order"}}]}}}})", option));
    CollectionHelper::UpdateBuilder docs;
    int segment = (int)helper.durableSegmentCount();
    for (int row = 0; row < 150; ++row) {
      auto matched = finished[(size_t)row % finished.size()];
      if (row % 2 == 0) std::ranges::replace(matched, 'y', 'x');
      auto text = fmt::format("{} {} {} other {}",
          matched, row % 3 == 0 ? "water" : "watch",
          finished[rng() % finished.size()], row % 3 == 0 ? "x" : "alpha beta");
      docs.add(flatdoc("id", fmt::format("{}-{}", segment, row), "order", 150 - row, "title", text));
    }
    ASSERT_TRUE(helper.submit(docs.commit()).success);
  }
  ASSERT_TRUE(helper.deleteById("1-3", UpdateMessage::COMMIT).success);
  ASSERT_EQ(3u, helper.durableSegmentCount());
  {
    IndexReader reader(helper.getIndexWriter()->dir);
    MemPool pool;
    std::vector<int> coverage;
    for (auto& segment : reader.segments()) {
      auto& postings = segment.postingsReader();
      const auto* record = postings.fieldInfo("title");
      ASSERT_NE(record, nullptr);
      auto* pairs = postings.fieldInfo("title__cgram_");
      TermsEnum terms(pool, postings, *record);
      int covered = 0;
      for (auto word : vocabulary) {
        ASSERT_TRUE(terms.seek(word));
        covered += field_parts::CommonGrams::covers(pairs ? pairs->commonGrams() : nullptr,
                                                     terms.postingsState().totalTermFreq,
                                                     std::string_view(word));
      }
      coverage.push_back(covered);
    }
    std::ranges::sort(coverage);
    EXPECT_EQ((std::vector{0, 2, 5}), coverage);
  }
  for (size_t i = 0; i < finished.size(); ++i) {
    auto prefix = std::string_view("wat").substr(0, 1 + i % 3);
    auto query = openQuote("title", fmt::format("{} {}", finished[i], prefix));
    SCOPED_TRACE(query);
    for (bool walk : {false, true}) {
      TopDocsReq::disableOpenQuoteTryForTests = walk;
      SCOPED_TRACE(walk);
      for (int count : {0, -1}) {
        auto search = [&](bool disabled) {
          SkipStatsScope stats;
          auto req = searchPhrase(helper, query, disabled, 10, false, count);
          EXPECT_EQ(!walk, SkipStats::quoteCheckLiteralLists > 0);
          return req;
        };
        auto pairs = search(false);
        auto words = search(true);
        comparePhraseResults(helper, *pairs, *words);
        if (count == -1) {
          EXPECT_GT(pairs->getMatchCount(), 0);
        }
      }
    }
    auto filter = fmt::format(R"({{"boolean":{{"filter":[{}]}}}})", query);
    comparePhrase(helper, filter, 10);
    comparePhrase(helper, filter, 0);
  }
}

TEST(CommonGramsTest, openQuoteParityInChildRows) {
  CollectionHelper helper;
  setSchema(helper, R"({"fields":{"items":"nested","items.title":{"type":"text","common_grams":1500,
                      "analyzer":"whitespace","multi":"array"}}})");
  CollectionHelper::UpdateBuilder docs;
  for (auto json : {R"({"id":"one","items":[{"title":["b a a water","a a watch"]},{"title":["a a water"]}]})",
                    R"({"id":"two","items":[{"title":["a a","water"]},{"title":["a b water"]}]})",
                    R"({"id":"three","items":[{"title":["a a watch"]}]})"}) {
    docs.addRaw([&](auto& doc, auto& mr) { ASSERT_TRUE(api::read_json(doc, json, mr)); });
  }
  ASSERT_TRUE(helper.submit(docs.commit()).success);
  ASSERT_TRUE(helper.deleteById("three", UpdateMessage::COMMIT).success);
  auto join = fmt::format(R"({{"to_parent":{{"path":"items","score":"sum","query":{}}}}})", openQuote("title", "a a wa"));
  comparePhrase(helper, join, 10);
  comparePhrase(helper, join, 0);
  auto hits = searchPhrase(helper, join, false, 10);
  ASSERT_OK(hits);
  EXPECT_EQ(1, hits->getMatchCount());
  forceMerge(helper);
  auto pair = R"({"to_parent":{"path":"items","query":{"match":{"title__cgram_":"a a"}}}})";
  auto stored = searchPhrase(helper, pair, false, 10);
  ASSERT_OK(stored);
  EXPECT_EQ(2, stored->getMatchCount());
  comparePhrase(helper, join, 10);
}

TEST(CommonGramsTest, schemaValidation) {
  CollectionHelper helper("gram_schema");
  for (auto field : {R"({"type":"int","common_grams":1})",
                     R"({"type":"text","index":"none","common_grams":1})",
                     R"({"type":"text","index_options":"freqs","common_grams":1})",
                     R"({"type":"text","common_grams":0})",
                     R"({"type":"text","common_grams":-1})"}) {
    try {
      setSchema(helper, std::string(R"({"fields":{"title":)") + field + "}}");
      ADD_FAILURE() << field;
    } catch (const SchemaError& e) {
      EXPECT_NE(std::string_view(e.what()).find("common_grams"), std::string_view::npos);
    }
  }
  setSchema(helper, R"({"templates":{"_pairs":{"type":"text","common_grams":1500}},
    "fields":{"title":{"parent":"_pairs"},"plain":"text"}})");
  auto schema = helper.collection().getSchema();
  EXPECT_EQ(1500, static_cast<const TextFieldType&>(*schema->getFieldTypePtr("title")).commonGrams);
  EXPECT_EQ(0, static_cast<const TextFieldType&>(*schema->getFieldTypePtr("plain")).commonGrams);
}

TEST(CommonGramsTest, flushAndReopenMatchWordPositions) {
  CollectionHelper helper("gram_positions");
  setSchema(helper, R"({"fields":{
    "mixed":{"type":"text","multi":"array","common_grams":1500,"endpos":true,
             "analyzer":{"tokenizer":"whitespace","filters":["example_stack_x","example_stack_x"]}},
    "one":{"type":"text","common_grams":1,"analyzer":"whitespace"},
    "tie":{"type":"text","common_grams":1,"analyzer":"whitespace"},
    "empty":{"type":"text","common_grams":1,"norms":false},
    "items":{"type":"nested"},"items.words":{"type":"text","common_grams":1500,"norms":false,"analyzer":"whitespace"}
  }})");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  std::mt19937 random((uint32_t)LuxirTest::rng_seed);
  std::string vocabulary[] = {"a", "bb", "c", "x", std::string(127, 'q'), std::string(128, 'q')};
  CollectionHelper::UpdateBuilder batch;
  batch.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"nested","mixed":["island"],"items":[
      {"words":"a a a x"},{},{"words":"bb c x"}]})", mr));
  });
  for (int i = 0; i < 170; ++i) {
    std::vector<std::string> values;
    for (int j = 0; j < 3; ++j) {
      std::string text;
      for (auto k = random() % 9; k > 0; --k) text += vocabulary[random() % std::size(vocabulary)] + " ";
      values.push_back(std::move(text));
    }
    batch.add(flatdoc("id", std::to_string(i), "mixed", values, "one", "aa z z z", "tie", "a bb", "empty", ""));
  }
  ASSERT_TRUE(helper.submit(batch.commit()).success);
  IndexReader reopened(writer->dir);
  ASSERT_EQ(1u, reopened.segments().size());
  EXPECT_EQ(1500, static_cast<const TextFieldType&>(*reopened.schema()->getFieldTypePtr("mixed")).commonGrams);
  auto& root = reopened.segments().front().postingsReader();
  checkField(root, "mixed", 1500);
  checkField(root, "one", 1);
  checkField(root, "tie", 1);
  checkField(root, "empty", 1);
  auto child = reopened.view("items");
  checkField(child->segments().front().postingsReader(), "items.words", 1500);
  EXPECT_NE(nullptr, root.fieldInfo("mixed")->valueEnds());

  ASSERT_TRUE(helper.index(flatdoc("id", "second", "mixed", std::vector<std::string>{"a a bb"}),
                           UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder force;
  ASSERT_TRUE(helper.submit(force.commit(true, 1)).success);
  IndexReader merged(writer->dir);
  ASSERT_EQ(1u, merged.segments().size());
  auto* field = merged.segments().front().postingsReader().fieldInfo("mixed");
  ASSERT_TRUE(field && field->terms() && field->valueEnds());
  checkField(merged.segments().front().postingsReader(), "mixed", 1500);
  checkField(merged.view("items")->segments().front().postingsReader(), "items.words", 1500);
}

TEST(CommonGramsTest, mergeRepairsOnlyMissingEndpoints) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-gram-merge-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  for (std::string_view backend : {"fs", "ram", "cached"}) {
    SCOPED_TRACE(backend);
    LuxirConfig config;
    config.store.backend = backend == "fs" ? "fs" : "ram";
    config.store.data_dir = path.string();
    if (backend == "cached") {
      config.store.layers = {"cache"};
      config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
    }
    LuxirNode node(config);
    for (bool deriveAll : {false, true}) {
      SCOPED_TRACE(deriveAll);
      CollectionHelper helper(node, deriveAll ? "derive" : "repair");
      setSchema(helper, GRAM_SCHEMA);
      auto writer = helper.getIndexWriter();
      auto& dir = writer->dir;
      writer->setAutomaticMerges(false);
      ASSERT_TRUE(helper.index(flatdoc("id", "first", "title", "b a b b c d d d"), UpdateMessage::COMMIT).success);
      ASSERT_TRUE(helper.index(flatdoc("id", "second", "title", LARGE), UpdateMessage::COMMIT).success);
      IndexReader input(dir);
      ASSERT_EQ(2u, input.segments().size());
      checkField(input.segments()[0].postingsReader(), "title", 3);
      checkField(input.segments()[1].postingsReader(), "title", 3);
      Signal::listen("deriveAllCommonGrams", [&](void* owner, void*, void*) -> void* {
        return owner == &dir && deriveAll ? owner : nullptr;
      });
      auto reset = scope_guard([] { Signal::unlisten("deriveAllCommonGrams"); });
      forceMerge(helper);
      // c raises the cutoff from 7 to 8. a needs repair and b stays covered.
      checkMerged(helper, 8);
      if (backend == "fs") {
        for (const auto& entry : std::filesystem::directory_iterator(dir.privateTemps))
          EXPECT_FALSE(entry.path().filename().string().starts_with("common-grams-"));
      }
    }
  }
}

TEST(CommonGramsTest, schemaChangesAndThreeMerges) {
  CollectionHelper helper("gram_schema_merge");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, PLAIN_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "before", "title", "a b b a"), UpdateMessage::COMMIT).success);
  {
    IndexReader reader(writer->dir);
    ASSERT_EQ(1u, reader.segments().size());
    auto* field = reader.segments().front().postingsReader().fieldInfo("title");
    ASSERT_TRUE(field);
    EXPECT_FALSE(reader.segments().front().postingsReader().fieldInfo("title__cgram_"));
  }
  setSchema(helper, GRAM_SCHEMA);
  for (int64_t limit : {2, 3, 4}) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(limit), "title", "a a b a"), UpdateMessage::COMMIT).success);
    forceMerge(helper);
    checkMerged(helper, limit);
  }
  setSchema(helper, PLAIN_SCHEMA);
  auto hidden = searchPhrase(helper, R"({"match":{"title__cgram_":"a a"}})", false, 10);
  EXPECT_EQ("unknown_field", hidden->errorCode());
  comparePhrase(helper, phraseJson("title", "ab"), 10);
  ASSERT_TRUE(helper.index(flatdoc("id", "after", "title", "a b b a"), UpdateMessage::COMMIT).success);
  forceMerge(helper);
  IndexReader reader(writer->dir);
  ASSERT_EQ(1u, reader.segments().size());
  auto* field = reader.segments().front().postingsReader().fieldInfo("title");
  ASSERT_TRUE(field && field->terms());
  EXPECT_FALSE(reader.segments().front().postingsReader().fieldInfo("title__cgram_"));
  comparePhrase(helper, phraseJson("title", "ab"), 10);
}

TEST(CommonGramsTest, namedPairFieldIsExplicitAndSearchable) {
  CollectionHelper helper("gram_inspect");
  setSchema(helper, R"({"fields":{"title":{"type":"text","common_grams":1500,"analyzer":"whitespace",
      "variants":{"s":{"type":"string","column":true},"w":{"type":"text","analyzer":"whitespace","common_grams":1500}}}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "title", "red fox"), flatdoc("id", "b", "title", "fox red"),
                              flatdoc("id", "c", "title", "solo")},
                              UpdateMessage::COMMIT).success);
  for (auto query : {R"({"any_of":{"field":"title__cgram_","values":["red fox"]}})",
                     R"({"match":{"title__cgram_":"red fox"}})", R"({"match":{"title__w__cgram_":"red fox"}})",
                     R"({"prefix":{"field":"title__cgram_","prefix":"red f"}})",
                     R"({"wildcard":{"field":"title__cgram_","pattern":"red *"}})",
                     R"({"fuzzy":{"field":"title__cgram_","term":"red foq","max_edits":1}})"}) {
    SCOPED_TRACE(query);
    auto req = searchPhrase(helper, query, false, 10);
    ASSERT_OK(req);
    ASSERT_EQ(1, req->getMatchCount());
    EXPECT_EQ("a", std::get<api::ColStr>(req->docList()->columns.at("id").kind).v.front());
  }
  auto marks = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"query":{"prefix":{"field":"title__cgram_","prefix":"red f"}},"fields":["id"],
      "highlight":{"fields":["title"]},"document_format":"rows"})", marks->rawRequest(), marks->mr);
  marks->collection(helper.collection().getId().name).execute(false);
  ASSERT_OK(marks);
  auto body = renderSearchResponseBody(marks->responses.front()->proto);
  EXPECT_TRUE(body.contains(R"("id":"a")")) << body;
  EXPECT_FALSE(body.contains("<em>")) << body;
  auto exists = searchPhrase(helper, R"({"exists":{"field":"title__cgram_"}})", false, 10);
  ASSERT_OK(exists);
  EXPECT_EQ(3, exists->getMatchCount());
  auto& readers = helper.getIndexWriter()->snapshots.readers;
  auto view = readers.getReader();
  EXPECT_FALSE(std::ranges::contains(view->searchableFields(), std::string("title__cgram_")));
  glz::generic_u64 resolved;
  ASSERT_FALSE(glz::read_json(resolved, readers.resolvedSchema()));
  auto& shown = resolved["fields"]["title"]["representations"];
  EXPECT_TRUE(shown["w"].contains("analysis_coverage"));
  EXPECT_TRUE(shown.contains("w__cgram_"));
  EXPECT_FALSE(shown["cgram_"].contains("analysis_coverage"));
  auto pattern = searchPhrase(helper, R"({"multi_match":{"text":"red fox","fields":["title__*"]}})", false, 10);
  auto word = searchPhrase(helper, R"({"multi_match":{"text":"red fox","fields":["title__s","title__w"]}})", false, 10);
  ASSERT_OK(pattern);
  ASSERT_OK(word);
  EXPECT_TRUE(std::ranges::equal(std::get<api::ColFloat>(pattern->docList()->columns.at("_score_").kind).v,
                                 std::get<api::ColFloat>(word->docList()->columns.at("_score_").kind).v));

  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(R"({"limit":2,"fields":["title__*"],"document_format":"columns",
      "ops":{"pairs":{"field_facet":{"field":"title__cgram_"}}}})", req->rawRequest(), req->mr);
  req->collection(helper.collection().getId().name).execute(false);
  ASSERT_OK(req);
  EXPECT_TRUE(req->docList()->columns.contains("title__s"));
  EXPECT_FALSE(req->docList()->columns.contains("title__cgram_"));
  ASSERT_TRUE(req->docList()->ops.contains("pairs"));
  const auto* facet = req->docList()->ops.at("pairs")->facetResult();
  ASSERT_TRUE(facet && facet->bucket_ids);
  const auto& buckets = std::get<api::ColStr>(facet->bucket_ids->kind).v;
  ASSERT_EQ(2u, buckets.size());
  EXPECT_EQ(1, facet->counts[0]);
  EXPECT_EQ(1, facet->counts[1]);
  EXPECT_TRUE(std::ranges::contains(buckets, std::string_view("red fox")));
  EXPECT_TRUE(std::ranges::contains(buckets, std::string_view("fox red")));
}

// A query on the pair field declares its pair before a phrase of the same request asks for it.
TEST(CommonGramsTest, declaredPairIsStillLookedUp) {
  CollectionHelper helper("gram_declared");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "red fox jumps"), UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<std::string_view> words{"red", "fox", "jumps"};
  std::vector<int32_t> positions{0, 1, 2};
  for (size_t length : {2, 3}) {
    SCOPED_TRACE(length);
    TestReadScope reads;
    MemPool pool;
    google::protobuf::Arena arena;
    std::optional<TermFactsCache> facts;
    Query::PlanningContext planning(pool, *reader);
    planning.sharedTermFacts = &facts;
    for (auto pair : {"red fox", "fox jumps", "jumps red"})
      planning.useSharedTermFacts().declareTerm("title__cgram_", pair, TERM_STATS);
    PhraseQuery phrase("title", std::span(words).first(length), std::span(positions).first(length));
    auto* weight = Query::Context::create(&arena, planning)->createRootWeight(phrase, 0);
    ASSERT_NE(nullptr, weight);
    auto* scorer = weight->createScorer(pool, reader->segments().front());
    ASSERT_NE(nullptr, scorer);
    EXPECT_EQ(0, scorer->next());
  }
}

TEST(CommonGramsTest, parentLosesPositionsOrIsRemoved) {
  for (std::string_view schema : {R"({"fields":{"title":{"type":"text","index_options":"freqs"}}})", "{}"}) {
    SCOPED_TRACE(schema);
    CollectionHelper helper("gram_parent");
    setSchema(helper, GRAM_SCHEMA);
    helper.getIndexWriter()->setAutomaticMerges(false);
    for (auto id : {"one", "two"})
      ASSERT_TRUE(helper.index(flatdoc("id", id, "title", "a b"), UpdateMessage::COMMIT).success);
    setSchema(helper, schema, api::SchemaRequest_::Mode::REPLACE_ALL);
    forceMerge(helper);
    IndexReader reader(helper.getIndexWriter()->dir);
    ASSERT_EQ(1u, reader.segments().size());
    EXPECT_FALSE(reader.segments().front().postingsReader().fieldInfo("title__cgram_"));
  }
}

TEST(CommonGramsTest, keywordTermsWithSpacesStayOutOfCoverage) {
  CollectionHelper helper("gram_keyword");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"keyword","multi":"array","common_grams":1500}}})");
  helper.getIndexWriter()->setAutomaticMerges(false);
  for (auto id : {"one", "two"})
    ASSERT_TRUE(helper.index(flatdoc("id", id, "title", std::vector<std::string>{"a b", "solo"}),
                             UpdateMessage::COMMIT).success);
  for (bool merge : {false, true}) {
    if (merge) forceMerge(helper);
    IndexReader reader(helper.getIndexWriter()->dir);
    for (auto& segment : reader.segments()) checkField(segment.postingsReader(), "title", 1500);
  }
}

TEST(CommonGramsTest, refusalFiltersEarlierRepairsAndStoredLists) {
  CollectionHelper helper("gram_repair_refusal");
  setSchema(helper, GRAM_SCHEMA);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  // Both small inputs lack b. Their repairs would emit ab, and the third
  // input stores ab and bb. A late refusal leaves only aa.
  for (auto id : {"first", "second"})
    ASSERT_TRUE(helper.index(flatdoc("id", id, "title", "a a a a a a a b"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "third", "title", "a a a a b b b b b b b b b b b b"),
                           UpdateMessage::COMMIT).success);
  auto& budget = helper.getNode().getIndexRamBudget();
  ASSERT_GT(budget.totalBytes(), 0);
  std::atomic<int> attempted = 0;
  Signal::listen("commonGramRepairBudget", [&](void* owner, void* bytes, void*) -> void* {
    if (owner == &writer->dir && ++attempted == 2) *(int64_t*)bytes = budget.totalBytes() + 1;
    return nullptr;
  });
  auto reset = scope_guard([] { Signal::unlisten("commonGramRepairBudget"); });
  auto& metrics = *helper.getNode().metrics;
  auto before = metrics.counts().counters[(size_t)MetricCounter::COMMON_GRAMS_INDEX_RAM];
  forceMerge(helper);
  EXPECT_EQ(2, attempted.load());
  checkMerged(helper, 15);
  EXPECT_EQ(before, metrics.counts().counters[(size_t)MetricCounter::COMMON_GRAMS_INDEX_RAM]);
}

TEST(CommonGramsTest, repairRefusalThatDropsAllWordsCountsAnOmission) {
  CollectionHelper helper;
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, PLAIN_SCHEMA);
  for (auto id : {"first", "second"}) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "title", "a b"), UpdateMessage::COMMIT).success);
  }
  setSchema(helper, GRAM_SCHEMA);
  auto& node = helper.getNode();
  auto limit = node.getIndexRamBudget().totalBytes();
  ASSERT_GT(limit, 0);
  Signal::listen("commonGramRepairBudget", [&](void* owner, void* bytes, void*) -> void* {
    if (owner == &writer->dir) *(int64_t*)bytes = limit + 1;
    return nullptr;
  });
  auto reset = scope_guard([] { Signal::unlisten("commonGramRepairBudget"); });
  auto metric = (size_t)MetricCounter::COMMON_GRAMS_INDEX_RAM;
  auto before = node.metrics->counts().counters[metric];
  forceMerge(helper);
  EXPECT_EQ(before + 1, node.metrics->counts().counters[metric]);
  auto req = searchPhrase(helper, phraseJson("title", 'a', 'b'), false, 0);
  ASSERT_OK(req);
  EXPECT_EQ(2, req->getMatchCount());
}

TEST(CommonGramsTest, capacityFailureBeforePairWriterOmitsThePart) {
  for (int failure : {0, 1, 2}) {
    SCOPED_TRACE(failure);
    CollectionHelper helper("gram_pair_pricing");
    setSchema(helper, GRAM_SCHEMA);
    auto writer = helper.getIndexWriter();
    writer->setAutomaticMerges(false);
    for (auto id : {"first", "second"})
      ASSERT_TRUE(helper.index(flatdoc("id", id, "title", "a a b b"), UpdateMessage::COMMIT).success);

    std::atomic<bool> attempted = false;
    Signal::listen("commonGramPairPricing", [&](void* owner, void*, void*) -> void* {
      if (owner != &writer->dir) return nullptr;
      attempted = true;
      cache::CacheFullError full(1, 1, 1, 0, 1, true);
      if (failure == 0) throw full;
      if (failure == 1) std::rethrow_exception(storageReadError(std::make_exception_ptr(full)));
      throw std::bad_alloc();
    });
    auto reset = scope_guard([] { Signal::unlisten("commonGramPairPricing"); });
    auto& metrics = *helper.getNode().metrics;
    auto before = metrics.counts().counters;
    forceMerge(helper);
    EXPECT_TRUE(attempted.load());
    auto after = metrics.counts().counters;
    auto expected = failure == 2 ? MetricCounter::COMMON_GRAMS_ALLOCATION : MetricCounter::COMMON_GRAMS_CACHE_PINS;
    for (const auto& [metric, reason] : commonGramOmissionCounters) {
      EXPECT_EQ(metric == expected ? 1u : 0u, after[(size_t)metric] - before[(size_t)metric]) << reason;
    }
    IndexReader reader(writer->dir);
    ASSERT_EQ(1u, reader.segments().size());
    auto* field = reader.segments().front().postingsReader().fieldInfo("title");
    ASSERT_NE(nullptr, field);
    EXPECT_EQ(8, field->indexedTotals().sumTotalTermFreq);
    EXPECT_FALSE(reader.segments().front().postingsReader().fieldInfo("title__cgram_"));
  }
}

TEST(CommonGramsTest, repairSpillUnwindsOnCancellationAndQuota) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-gram-quota-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","stored":false}}})");
  constexpr int repeats = 270000;
  std::string text;
  text.reserve(2 * repeats);
  for (int i = 0; i < repeats; ++i) text += "a ";
  ASSERT_TRUE(helper.index(flatdoc("id", "bare", "title", text), UpdateMessage::COMMIT).success);
  auto checkScratch = [&] {
    for (const auto& entry : std::filesystem::directory_iterator(writer->dir.privateTemps))
      EXPECT_FALSE(entry.path().filename().string().starts_with("common-grams-"));
  };
  {
    TestReadScope reads;
    IndexReader reader(writer->dir);
    auto& input = reader.segments().front().postingsReader();
    auto* field = input.fieldInfo("title");
    ASSERT_NE(nullptr, field);
    auto& budget = node.getIndexRamBudget();
    auto before = budget.reservedBytes();
    oneapi::tbb::task_group_context context;
    oneapi::tbb::task_group group(context);
    constexpr int cancelAtRead = 16;
    int readsFromRuns = 0;
    Signal::listen("scratchRead", [&](void*, void*, void*) -> void* {
      // Cancel during replay, after the initial run heads have been loaded.
      if (++readsFromRuns == cancelAtRead) context.cancel_group_execution();
      return nullptr;
    });
    auto reset = scope_guard([] { Signal::unlisten("scratchRead"); });
    std::exception_ptr cancelled;
    EXPECT_EQ(oneapi::tbb::canceled, group.run_and_wait([&] {
      try {
        const std::array<std::string_view, 1> words{"a"};
        const std::array terms{GramSourceTerm(0, false)};
        CommonGramRepair::build(budget, writer->dir, input, *field, {nullptr, {}}, words, terms,
                                [](int64_t) { return true; });
      } catch (...) {
        cancelled = std::current_exception();
      }
    }));
    ASSERT_TRUE(cancelled);
    try {
      std::rethrow_exception(cancelled);
    } catch (const std::runtime_error& error) {
      EXPECT_STREQ("common gram build cancelled", error.what());
    }
    EXPECT_GE(readsFromRuns, cancelAtRead);
    EXPECT_LT(readsFromRuns, 64);
    EXPECT_EQ(before, budget.reservedBytes());
    checkScratch();
  }

  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","stored":false,"common_grams":3}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "covered", "title", "a a"), UpdateMessage::COMMIT).success);

  int quotaError = EDQUOT;
  std::atomic<bool> injected = false;
  Signal::listen("scratchWrite", [&](void*, void*, void*) -> void* {
    return injected.exchange(true) ? nullptr : &quotaError;
  });
  auto reset = scope_guard([] { Signal::unlisten("scratchWrite"); });
  forceMerge(helper);
  EXPECT_TRUE(injected.load());
  checkMerged(helper, repeats + 3);
  checkScratch();
}

TEST(CommonGramsTest, cachedRepairSharesChunksAcrossWords) {
  LuxirConfig config;
  config.store.backend = "ram";
  config.store.layers = {"cache"};
  config.store.options = {{"cache", {{"bytes", "32MiB"}}}};
  LuxirNode node(config);
  CollectionHelper helper(node);
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  std::string text;
  for (int i = 0; i < 128; ++i) text += "w" + std::to_string(i) + " ";
  auto indexRows = [&](std::string prefix) {
    ASSERT_TRUE(helper.indexAll({flatdoc("id", prefix + "1", "title", text),
                                 flatdoc("id", prefix + "2", "title", text)}, UpdateMessage::COMMIT).success);
  };
  setSchema(helper, PLAIN_SCHEMA);
  indexRows("bare");
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  indexRows("covered");
  {
    TestReadScope reads;
    IndexReader reader(writer->dir);
    ASSERT_EQ(2u, reader.segments().size());
    auto& postings = reader.segments().front().postingsReader();
    auto* field = postings.fieldInfo("title");
    ASSERT_TRUE(field && field->terms());
    EXPECT_TRUE(postings.core().isCached(field->terms()->dictionaryBlocks()));
  }
  forceMerge(helper);
  IndexReader reader(writer->dir);
  ASSERT_EQ(1u, reader.segments().size());
  checkField(reader.segments().front().postingsReader(), "title", 1500);
}

TEST(CommonGramsTest, mergeCountsSurvivorsInChildRows) {
  CollectionHelper helper("gram_child_merge");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, R"({"fields":{"items":"nested","items.title":{"type":"text","analyzer":"whitespace",
                                  "multi":"array","common_grams":3}}})");
  CollectionHelper::UpdateBuilder first;
  first.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"deleted","items":[{"title":["e e e e e e e e e e e e e e e e"]}]})", mr));
  });
  first.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"left","items":[{},{"title":["a a b c","d d d d"]}]})", mr));
  });
  ASSERT_TRUE(helper.submit(first.commit()).success);
  CollectionHelper::UpdateBuilder second;
  second.addRaw([](auto& doc, auto& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"right","items":[{"title":["a b a b a b a b b a a a a a c c c c c c"]}]})", mr));
  });
  ASSERT_TRUE(helper.submit(second.commit()).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
  forceMerge(helper);
  IndexReader reader(writer->dir);
  auto child = reader.view("items");
  ASSERT_EQ(1u, child->segments().size());
  auto& postings = child->segments().front().postingsReader();
  EXPECT_EQ(3, postings.maxDoc());
  // The deleted row kept c out of the first input's W. The surviving 7 c
  // occurrences reach the margin only and still lack coverage in that input.
  checkField(postings, "items.title", 3, 8);
}

TEST(CommonGramsTest, deletedOnlyFieldDoesNotContributeCoverage) {
  CollectionHelper helper("gram_deleted_field");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, PLAIN_SCHEMA);
  std::vector<Doc> before{flatdoc("id", "deleted", "title", "c c"),
                          flatdoc("id", "live")};
  ASSERT_TRUE(helper.indexAll(before, UpdateMessage::COMMIT).success);
  setSchema(helper, GRAM_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "title", LARGE), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("deleted", UpdateMessage::COMMIT).success);
  forceMerge(helper);
  // All three words in the surviving input meet its original coverage limit.
  checkMerged(helper, 5);
}

TEST(CommonGramsTest, oneMissingMarginWordDropsItsEntireTie) {
  CollectionHelper helper("gram_margin_tie");
  setSchema(helper, GRAM_SCHEMA);
  helper.getIndexWriter()->setAutomaticMerges(false);
  ASSERT_TRUE(helper.index(flatdoc("id", "first", "title", SMALL), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "second", "title", LARGE), UpdateMessage::COMMIT).success);
  forceMerge(helper);
  // c lacks coverage once. Both b and c occur seven times.
  checkMerged(helper, 8);
}

TEST(CommonGramsTest, longWordAboveLimitIsNotCovered) {
  CollectionHelper helper("gram_long_word");
  setSchema(helper, GRAM_SCHEMA);
  helper.getIndexWriter()->setAutomaticMerges(false);
  const std::string word(128, 'q');
  const auto text = word + " a a " + word + " " + word + " b b " + word;
  ASSERT_TRUE(helper.index(flatdoc("id", "first", "title", text), UpdateMessage::COMMIT).success);
  checkMerged(helper, 2);
  ASSERT_TRUE(helper.index(flatdoc("id", "second", "title", text), UpdateMessage::COMMIT).success);
  forceMerge(helper);
  checkMerged(helper, 4);
}

TEST(CommonGramsTest, repairJumpsAcrossUnmarkedPostingBlocks) {
  CollectionHelper helper("gram_sparse_marks");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, GRAM_SCHEMA);
  std::vector<Doc> docs;
  for (int i = 0; i < 300; ++i) {
    const char* text = i == 4 || i == 271 ? "b a b" : "b b c";
    docs.push_back(flatdoc("id", std::to_string(i), "title", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  std::string large;
  for (int i = 0; i < 800; ++i) large += "a b ";
  for (int i = 0; i < 1400; ++i) large += "a ";
  ASSERT_TRUE(helper.index(flatdoc("id", "large", "title", large), UpdateMessage::COMMIT).success);
  forceMerge(helper);
  checkMerged(helper, 975);
}

TEST(CommonGramsTest, reorderedPartitionedMergeRepairsWithLocalRows) {
  CollectionHelper helper("gram_sorted_merge");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  setSchema(helper, R"({"fields":{"order":"int","title":{"type":"text","analyzer":"whitespace","common_grams":3}},
                        "index_sort":{"keys":[{"field":"order"}]}})");
  writer->termPartitionMinBytes = 1;
  writer->termPartitionMinRangeBytes = 1;
  std::string a, b, tailA, tailB;
  for (int i = 0; i < 80; ++i) {
    a += "a b ";
    b += "a b ";
    tailA += "px" + std::to_string(i) + " ";
    tailB += "qy" + std::to_string(i) + " ";
  }
  std::vector<Doc> first{flatdoc("id", "three", "order", 3, "title", "b a b " + tailA),
                         flatdoc("id", "one", "order", 1, "title", "b a b " + tailB)};
  std::vector<Doc> second{flatdoc("id", "four", "order", 4, "title", a),
                          flatdoc("id", "two", "order", 2, "title", b)};
  ASSERT_TRUE(helper.indexAll(first, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(second, UpdateMessage::COMMIT).success);
  std::atomic<bool> reordered = false;
  std::atomic<int> ranges = 0;
  Signal::listen("mergeReorder", [&](void* state, void*, void*) -> void* {
    reordered = *(bool*)state;
    return nullptr;
  });
  Signal::listen("termRangeStreamsCheckedOut", [&](void*, void*, void*) -> void* {
    ++ranges;
    return nullptr;
  });
  auto reset = scope_guard([] {
    Signal::unlisten("mergeReorder");
    Signal::unlisten("termRangeStreamsCheckedOut");
  });
  forceMerge(helper);
  EXPECT_TRUE(reordered.load());
  EXPECT_GT(ranges.load(), 1);
  checkMerged(helper, 122);
}

TEST(CommonGramsTest, minimumTtfAppliesAtFlushAndMerge) {
  CollectionHelper helper("gram_minimum_ttf");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  auto setMinimum = [](int64_t minimum) {
    Signal::listen("commonGramMinimumTtf", [=](void* value, void*, void*) -> void* {
      *(int64_t*)value = minimum;
      return nullptr;
    });
  };
  auto reset = scope_guard([] { Signal::unlisten("commonGramMinimumTtf"); });
  setMinimum(3);
  setSchema(helper, GRAM_SCHEMA);
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "title", "a a b b b"), UpdateMessage::COMMIT).success);
  checkMerged(helper, 3);
  ASSERT_TRUE(helper.index(flatdoc("id", "two", "title", "a a b b b"), UpdateMessage::COMMIT).success);
  Signal::unlisten("commonGramMinimumTtf");
  setMinimum(5);
  forceMerge(helper);
  checkMerged(helper, 5);
}

TEST(CommonGramsTest, spillsWithinSmallRunBudget) {
  auto path = std::filesystem::temp_directory_path() / ("luxir-grams-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  LuxirConfig config;
  config.store.backend = "fs";
  config.store.data_dir = path.string();
  LuxirNode node(config);
  CollectionHelper helper(node);
  setSchema(helper, R"({"fields":{"title":{"type":"text","analyzer":"whitespace","common_grams":1500}}})");
  auto writer = helper.getIndexWriter();
  auto& dir = writer->dir;
  std::atomic<bool> spilled = false;
  Signal::listen("commonGramRunBudget", [&](void* owner, void* bytes, void*) -> void* {
    if (owner == &dir) *(size_t*)bytes = 4096;
    return nullptr;
  });
  Signal::listen("commonGramRunsSealed", [&](void* file, void*, void*) -> void* {
    spilled = ((const ScratchBytes*)file)->spilled();
    return nullptr;
  });
  auto reset = scope_guard([] {
    Signal::unlisten("commonGramRunBudget");
    Signal::unlisten("commonGramRunsSealed");
  });
  std::vector<Doc> docs;
  for (int i = 0; i < 150; ++i) docs.push_back(flatdoc("id", std::to_string(i), "title", "a bb a a bb"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  EXPECT_TRUE(spilled.load());
  IndexReader reopened(dir);
  ASSERT_EQ(1u, reopened.segments().size());
  checkField(reopened.segments().front().postingsReader(), "title", 1500);

  docs.clear();
  for (int i = 0; i < 170; ++i) docs.push_back(flatdoc("id", std::to_string(150 + i), "title", "a bb a a bb"));
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  IndexReader limited(dir);
  ASSERT_EQ(2u, limited.segments().size());
  auto* field = limited.segments().back().postingsReader().fieldInfo("title");
  ASSERT_TRUE(field && field->terms());
  EXPECT_FALSE(limited.segments().back().postingsReader().fieldInfo("title__cgram_"));
}

TEST(CommonGramsTest, crossesWindowEdgesAndJumpsEmptyWindows) {
  CollectionHelper helper("gram_windows");
  setSchema(helper, R"({"fields":{
    "long":{"type":"text","common_grams":1500,"stored":false,
      "analyzer":{"tokenizer":"whitespace","filters":["example_stack_x",{"name":"stop","params":{"words":["hole"]}}]}},
    "short":{"type":"text","common_grams":1500,"analyzer":"whitespace"}
  }})");
  constexpr int window = 4096;
  std::string longText, shortText;
  for (int p = 0; p < 4 * window + 3; ++p) {
    std::string word = p >= 3 * window && p < 4 * window ? "hole" :
                       p == window - 1 || p == 2 * window || p % 32 == 10 ? "x" : "w" + std::to_string(p % 32);
    longText += word + " ";
    if (p < 80) shortText += word + " ";
  }
  ASSERT_TRUE(helper.index(flatdoc("id", "windows", "long", longText, "short", shortText),
                           UpdateMessage::COMMIT).success);
  IndexReader reopened(helper.getIndexWriter()->dir);
  ASSERT_EQ(1u, reopened.segments().size());
  auto& reader = reopened.segments().front().postingsReader();
  checkField(reader, "long", 1500);
  checkField(reader, "short", 1500);

  TestReadScope reads;
  MemPool pool;
  auto* projected = reader.fieldInfo("long__cgram_");
  ASSERT_TRUE(projected);
  TermsEnum pairs(pool, reader, *projected);
  ASSERT_TRUE(pairs.seek(pairKey("y", "w0")));
  EXPECT_EQ((std::vector<Hit>{{0, window - 1}}), positions(pairs));
  ASSERT_TRUE(pairs.seek(pairKey("w31", "y")));
  EXPECT_EQ((std::vector<Hit>{{0, 2 * window - 1}}), positions(pairs));
}

TEST(CommonGramsTest, residentRunGrowsPastSpillAllowance) {
  LuxirConfig config;
  config.store.backend = "ram";
  LuxirNode node(config);
  CollectionHelper helper(node);
  setSchema(helper, R"({"fields":{"title":{"type":"text","stored":false,"analyzer":"whitespace","common_grams":1}}})");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  constexpr int repeats = 265000;
  std::string text;
  text.reserve(repeats * 5);
  for (int i = 0; i < repeats; ++i) text += "a bb ";
  ASSERT_TRUE(helper.index(flatdoc("id", "resident", "title", text), UpdateMessage::COMMIT).success);

  TestReadScope reads;
  IndexReader reopened(writer->dir);
  ASSERT_EQ(1u, reopened.segments().size());
  auto& reader = reopened.segments().front().postingsReader();
  auto* projected = reader.fieldInfo("title__cgram_");
  ASSERT_TRUE(projected);
  MemPool pool;
  TermsEnum pairs(pool, reader, *projected);
  for (int parity = 0; parity < 2; ++parity) {
    ASSERT_TRUE(pairs.nextTerm());
    EXPECT_EQ(parity ? pairKey("bb", "a") : pairKey("a", "bb"), std::string_view(pairs.term()));
    auto hits = positions(pairs);
    ASSERT_EQ((size_t)(repeats - parity), hits.size());
    auto equal = std::ranges::equal(hits, std::views::iota(0, repeats - parity), {},
        [](const Hit& hit) { return hit; }, [=](int i) { return Hit(0, 2 * i + parity); });
    EXPECT_TRUE(equal);
  }
  EXPECT_FALSE(pairs.nextTerm());

  auto& ram = node.getIndexRamBudget();
  auto originalLimit = ram.totalBytes();
  Signal::listen("commonGramRunBudget", [&](void* owner, void*, void*) -> void* {
    if (owner == &writer->dir) ram.setTotalBytes(ram.reservedBytes() + (1 << 20));
    return nullptr;
  });
  auto reset = scope_guard([&] {
    Signal::unlisten("commonGramRunBudget");
    ram.setTotalBytes(originalLimit);
  });
  ASSERT_TRUE(helper.index(flatdoc("id", "denied", "title", text), UpdateMessage::COMMIT).success);
  IndexReader limited(writer->dir);
  ASSERT_EQ(2u, limited.segments().size());
  auto* denied = limited.segments().back().postingsReader().fieldInfo("title");
  ASSERT_TRUE(denied && denied->terms());
  EXPECT_FALSE(limited.segments().back().postingsReader().fieldInfo("title__cgram_"));
}

TEST(CommonGramsTest, canReplaySealedRunsForDictionarySizing) {
  ScratchBytes file({}, 16);
  SortedScratchRanges ranges;
  ranges.writeRun(file, [&] { file.append("ac"); });
  ranges.writeRun(file, [&] { file.append("bd"); });
  file.finish();
  auto less = [](auto a, auto b) { return *a < *b; };
  ranges.open(file, 1, 1, less);
  auto read = [&] {
    std::string keys;
    while (!ranges.empty()) {
      keys.push_back(*ranges.head());
      ranges.pop(less);
    }
    return keys;
  };
  EXPECT_EQ("abcd", read());
  ranges.rewindContiguous(less);
  EXPECT_EQ("abcd", read());
}

} // namespace luxir::test
