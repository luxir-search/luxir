// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <random>
#include <set>

#include "luxir/query/ClosenessSource.h"
#include "luxir/query/StoredWords.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/search/WordRows.h"
#include "luxir/server/JsonRequest.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/TestReadScope.h"
#include "test/TestUtils.h"

namespace luxir::test {
namespace {

using Words = std::multiset<std::string>;

void setSchema(CollectionHelper& helper, std::string_view json, api::SchemaRequest_::Mode mode = api::SchemaRequest_::Mode::SET) {
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef def;
  std::string error;
  ASSERT_TRUE(api::read_json(def, json, arena, &error)) << error;
  helper.collection().updateSchema(def, mode);
}

// Segments with the text in use. Each of their live documents has every word there as often as
// the postings have it.
size_t checkField(IndexReader& reader, std::string_view name) {
  size_t used = 0;
  for (auto& segment : reader.segments()) {
    if (!segment.hasSpace()) continue;
    TestReadScope reads;
    auto* field = segment.postingsReader().fieldInfo(name);
    if (!field) continue;
    auto text = StoredWords::open(reader, segment, *field, std::pmr::get_default_resource());
    if (!text) continue;
    ++used;
    std::vector<Words> expected((size_t)segment.maxDoc());
    MemPool pool;
    TermsEnum dictionary(pool, segment.postingsReader(), *field);
    while (dictionary.nextTerm()) {
      DocsPosEnum docs(dictionary.postingsState());
      for (auto doc = docs.next(); doc != PostingsReader::END; doc = docs.next()) {
        for (auto n = docs.termFreq(); n > 0; --n) expected[(size_t)doc].emplace(std::string_view(dictionary.term()));
      }
    }
    auto* live = segment.liveDocSet();
    for (int32_t doc = 0; doc < segment.maxDoc(); ++doc) {
      if (live && !live->get(doc)) continue;
      auto words = text->read(doc);
      EXPECT_EQ(expected[(size_t)doc], Words(words.begin(), words.end())) << name << ", segment " << segment.ord << ", document " << doc;
      EXPECT_GT(text->cost(doc), 0);
    }
  }
  return used;
}

std::shared_ptr<IndexReader> readerOf(CollectionHelper& helper) {
  return helper.getIndexWriter()->snapshots.readers.getReader();
}

} // namespace

TEST(StoredWordsTest, sameWordsAsThePostings) {
  CollectionHelper helper("stored_words");
  setSchema(helper, R"({"fields":{
      "plain":{"type":"text","analyzer":"whitespace","multi":"array"},
      "folded":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf","fold"]},"endpos":true,"multi":"array"},
      "stemmed":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf","fold",{"name":"stop","params":{"words":["the","of"]}},"kstem"]},"multi":"array"},
      "stacked":{"type":"text","analyzer":{"tokenizer":"whitespace","filters":["example_stack_x","example_stack_x"]},"endpos":true,"multi":"array"},
      "cut":{"type":"text","analyzer":"whitespace","long_terms":"truncate","multi":"array"},
      "lines":{"type":"string","stored":true,"multi":"array","variants":{"t":{"type":"text","analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf"]}}}},
      "bare":{"type":"text","stored":false},
      "items_nested":{"type":"nested"},"items_nested.name":{"type":"text","analyzer":"english"}}})");
  helper.getIndexWriter()->setAutomaticMerges(false);
  std::mt19937 random((uint32_t)LuxirTest::rng_seed);
  // The filter puts y beside x, twice here, and the postings have it once.
  const std::string WORDS[] = {"the", "of", "x", "Winter's", "Tale", "ponies", "caf\u00e9", "CAF\u00c9", "co\u00adoperate", "a-b", "3.14", "\u00ad",
                               "\u6771\u4eac\u90fd", "...", std::string(300, 'q'), std::string(299, 'q') + "z"};
  auto value = [&] {
    std::string text;
    for (auto n = random() % 9; n > 0; --n) text += WORDS[random() % std::size(WORDS)] + (random() % 5 ? " " : "\t\n");
    return text;
  };
  auto values = [&] {
    std::vector<std::string> list;
    for (auto n = random() % 4; n > 0; --n) list.push_back(value());
    return list;
  };
  int32_t next = 0;
  for (int32_t count : {DocsEnumMeta::L1_DOCS / 8 + 13, 40}) {
    std::vector<Doc> docs;
    for (int32_t i = 0; i < count; ++i) {
      auto id = random() % 9 == 0 && next > 0 ? random() % (uint32_t)next : (uint32_t)next++;  // some again
      auto doc = flatdoc("id", std::to_string(id), "bare", value());
      for (auto name : {"plain", "folded", "stemmed", "stacked", "cut", "lines"}) if (random() % 4) doc.push_back({name, values()});
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  CollectionHelper::UpdateBuilder nested;
  for (int i = 0; i < 5; ++i) {
    nested.addRaw([&](auto& doc, auto& arena) {
      ASSERT_TRUE(api::read_json(doc, R"({"id":"parent)" + std::to_string(i) + R"(","items_nested":[{"name":"The ponies"},{"name":"of winter"}]})", arena));
    });
  }
  ASSERT_TRUE(helper.submit(nested.commit()).success);
  for (size_t segments : {3, 1}) {
    if (segments == 1) {
      CollectionHelper::UpdateBuilder merge;
      ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
    }
    auto reader = readerOf(helper);
    ASSERT_EQ(segments, reader->segments().size());
    for (auto name : {"plain", "folded", "stemmed", "stacked", "cut", "lines__t"}) EXPECT_LT(0u, checkField(*reader, name)) << name;
    EXPECT_EQ(0u, checkField(*reader, "bare"));
    EXPECT_EQ(1u, checkField(*reader->view("items_nested"), "items_nested.name"));
  }
}

// The analyzer of a field can change without a change of the documents that have been
// indexed. A merge does not analyze them again either.
TEST(StoredWordsTest, onlyUnderTheDefinitionInForce) {
  CollectionHelper helper("stored_words_schema");
  helper.getIndexWriter()->setAutomaticMerges(false);
  auto define = [&](std::string_view filters) {
    setSchema(helper, std::format(R"({{"fields":{{"title":{{"type":"text","analyzer":{{"tokenizer":"whitespace","filters":[{}]}}}},
        "name":{{"type":"string","stored":true,"variants":{{"t":{{"type":"text","analyzer":{{"tokenizer":"whitespace","filters":[{}]}}}}}}}}}}}})", filters, filters));
  };
  auto index = [&](std::string id) {
    ASSERT_TRUE(helper.indexAll({flatdoc("id", id, "title", "The Tale", "name", "The Tale")}, UpdateMessage::COMMIT).success);
  };
  auto merge = [&] {
    CollectionHelper::UpdateBuilder input;
    ASSERT_TRUE(helper.submit(input.commit(true, 1)).success);
    ASSERT_EQ(1u, readerOf(helper)->segments().size());
  };
  auto expectUsed = [&](size_t segments) {
    for (auto name : {"title", "name__t"}) EXPECT_EQ(segments, checkField(*readerOf(helper), name)) << name;
  };
  define("");
  index("0");
  expectUsed(1);
  define(R"("lowercase")");
  expectUsed(0);
  index("1");
  expectUsed(1);
  define("");
  expectUsed(1);
  define(R"("lowercase")");
  expectUsed(1);
  merge();
  expectUsed(0);
  index("0");
  index("1");
  merge();
  expectUsed(1);
  setSchema(helper, R"({"fields":{"other":{"type":"int"}}})");
  expectUsed(1);
  // A field that is no longer declared has the definition of a template that may be older.
  constexpr std::string_view TEMPLATE = R"("templates":{"_t":{"type":"text","analyzer":"whitespace"}})";
  setSchema(helper, std::format(R"({{{},"fields":{{"tale_t":{{"type":"text","analyzer":"english"}}}}}})", TEMPLATE));
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "2", "tale_t", "The Tales", "other_t", "The Tales")}, UpdateMessage::COMMIT).success);
  EXPECT_EQ(1u, checkField(*readerOf(helper), "tale_t"));
  setSchema(helper, std::format("{{{}}}", TEMPLATE), api::SchemaRequest_::Mode::REPLACE_ALL);
  EXPECT_EQ(0u, checkField(*readerOf(helper), "tale_t"));
  EXPECT_EQ(1u, checkField(*readerOf(helper), "other_t"));
}

namespace {

using Route = ClosenessSource::Route;

std::vector<std::pair<std::string, float>> search(CollectionHelper& helper, std::string_view typed, Route route) {
  SearchOverridesGuard guard(ClosenessSource::routeForTests);
  ClosenessSource::routeForTests = route;
  auto req = localReq(helper.getSearchEngine());
  parseQueryRequest(std::format(R"({{"query":{{"instant_query":{{"q":"{}","fields":["title"],"proximity":true,"typos":false,"relax":false}}}},
      "limit":2000,"get_scores":true,"fields":["id"]}})", typed), req->rawRequest(), req->mr);
  req->collection("main").execute(-2);
  EXPECT_OK(req);
  std::vector<std::pair<std::string, float>> hits;
  auto ids = std::get<api::ColStr>(req->docList()->columns.at("id").kind).v;
  auto scores = std::get<api::ColFloat>(req->docList()->columns.at("_score_").kind).v;
  for (size_t i = 0; i < ids.size(); ++i) hits.emplace_back(std::string(ids[i]), scores[i]);
  return hits;
}

} // namespace

TEST(StoredWordsTest, mixedAnalysisSurvivesReopenAndUsesPostings) {
  CollectionHelper helper("main");
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  auto define = [&](std::string_view filters) {
    setSchema(helper, std::format(R"({{"fields":{{"title":{{"type":"text","endpos":true,
        "analyzer":{{"tokenizer":"whitespace","filters":[{}]}}}}}}}})", filters),
              api::SchemaRequest_::Mode::REPLACE_ALL);
  };
  define("");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "A Tale tale of ponies"), UpdateMessage::COMMIT).success);
  auto fingerprint = [](IndexReader& reader) {
    TestReadScope reads;
    auto& postings = reader.segments().front().postingsReader();
    int32_t ordinal = postings.findOrdinal("title");
    auto header = postings.fieldHeader(ordinal);
    EXPECT_EQ(header.analysisFingerprint, postings.fieldInfo(ordinal)->analysisFingerprint());
    return header.analysisFingerprint;
  };
  const auto original = fingerprint(*readerOf(helper));
  ASSERT_NE(0u, original);
  {
    TestReadScope reads;
    IndexReader reopened(helper.getIndexWriter()->dir);
    EXPECT_EQ(original, fingerprint(reopened));
    EXPECT_EQ(1u, checkField(reopened, "title"));
  }
  define(R"("lowercase")");
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "title", "A Tale of Ponies"), UpdateMessage::COMMIT).success);
  {
    SkipStatsScope stats;
    auto want = search(helper, "tale ponie", Route::CURSORS);
    ASSERT_EQ(2u, want.size());
    EXPECT_EQ(want, search(helper, "tale ponie", Route::TEXT));
    EXPECT_EQ(1, SkipStats::proximityAnalysisMismatch);
    EXPECT_EQ(1, SkipStats::proximityTexts);
  }
  CollectionHelper::UpdateBuilder input;
  ASSERT_TRUE(helper.submit(input.commit(true, 1)).success);
  ASSERT_EQ(1u, readerOf(helper)->segments().size());
  {
    TestReadScope reads;
    IndexReader reopened(helper.getIndexWriter()->dir);
    EXPECT_EQ(0u, fingerprint(reopened));
  }
  SkipStatsScope stats;
  auto want = search(helper, "tale ponie", Route::CURSORS);
  ASSERT_EQ(2u, want.size());
  EXPECT_EQ(want, search(helper, "tale ponie", Route::TEXT));
  EXPECT_EQ(0, SkipStats::proximityTexts);
  EXPECT_EQ(1, SkipStats::proximityAnalysisMismatch);
  EXPECT_EQ(0, SkipStats::proximityOtherTexts);
}

TEST(StoredWordsTest, unversionedPluginUsesPostings) {
  CollectionHelper helper("main");
  helper.clear();
  setSchema(helper, R"({"fields":{"title":{"type":"text","endpos":true,
      "analyzer":{"tokenizer":"whitespace","filters":["example_reject_bad"]}}}})",
      api::SchemaRequest_::Mode::REPLACE_ALL);
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "title", "a tale of ponies"), UpdateMessage::COMMIT).success);
  {
    TestReadScope reads;
    auto reader = readerOf(helper);
    auto& postings = reader->segments().front().postingsReader();
    ASSERT_EQ(0u, postings.fieldInfo("title")->analysisFingerprint());
  }
  auto want = search(helper, "tale ponie", Route::CURSORS);
  ASSERT_EQ(1u, want.size());
  SkipStatsScope stats;
  EXPECT_EQ(want, search(helper, "tale ponie", Route::TEXT));
  EXPECT_EQ(0, SkipStats::proximityTexts);
  EXPECT_EQ(1, SkipStats::proximityAnalysisMismatch);
}

TEST(StoredWordsTest, mergedFieldCanLackStoredText) {
  CollectionHelper helper("main");
  helper.clear();
  helper.getIndexWriter()->setAutomaticMerges(false);
  for (bool stored : {false, true}) {
    setSchema(helper, std::format(R"({{"fields":{{"title":{{"type":"text","endpos":true,
        "analyzer":"whitespace","stored":{}}}}}}})", stored), api::SchemaRequest_::Mode::REPLACE_ALL);
    ASSERT_TRUE(helper.index(flatdoc("id", stored ? "kept" : "missing", "title", "a tale of ponies"),
                             UpdateMessage::COMMIT).success);
  }
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  auto want = search(helper, "tale ponie", Route::CURSORS);
  ASSERT_EQ(2u, want.size());
  SkipStatsScope stats;
  EXPECT_EQ(want, search(helper, "tale ponie", Route::TEXT));
  EXPECT_EQ(1, SkipStats::proximityTexts);
  EXPECT_EQ(0, SkipStats::proximityAnalysisMismatch);
  EXPECT_EQ(0, SkipStats::proximityOtherTexts);
}

// What a document costs is known before it is read, also for the first one, and without norms.
TEST(StoredWordsTest, longDocumentsAreLeftToThePostings) {
  auto& tables = LuxirTest::luxirNode->getWordRows();
  auto restore = scope_guard([&, limit = tables.limit()] { tables.setMaxBytes(limit); });
  tables.setMaxBytes(0);
  for (auto norms : {"true", "false"}) {
    SCOPED_TRACE(norms);
    CollectionHelper helper("main");
    helper.clear();
    helper.getIndexWriter()->setAutomaticMerges(false);
    setSchema(helper, std::format(R"({{"fields":{{"title":{{"type":"text","endpos":true,"norms":{},"analyzer":"whitespace"}}}}}})", norms),
              api::SchemaRequest_::Mode::REPLACE_ALL);
    std::string text;
    for (int word = 0; word < 100000; ++word) text += std::format("w{} ", (uint32_t)word * 2654435761u);
    for (bool longer : {false, true}) {
      std::vector<Doc> docs;
      for (int word = 0; word < 3000; ++word) docs.push_back(flatdoc("id", std::format("{}-{}", longer, word), "title", std::format("s{}", word)));
      if (longer) for (int id : {2, 3}) docs.push_back(flatdoc("id", std::to_string(id), "title", text + "tale of s7"));
      docs.push_back(flatdoc("id", std::to_string(longer), "title", "tale of s7"));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
      SkipStatsScope stats;
      EXPECT_EQ(search(helper, "tale s", Route::CURSORS), search(helper, "tale s", Route::AUTO));
      EXPECT_EQ(longer ? 2 : 1, SkipStats::proximityTexts);  // The short one of each segment.
    }
  }
}

// Some documents have their words from the text and others from the lists, in one search.
TEST(StoredWordsTest, eachDocumentByItsPrice) {
  auto& tables = LuxirTest::luxirNode->getWordRows();
  auto restore = scope_guard([&, limit = tables.limit()] { tables.setMaxBytes(limit); });
  tables.setMaxBytes(0);
  std::mt19937 random((uint32_t)LuxirTest::rng_seed);
  for (uint32_t words : {40, 400, 4000}) {
    SCOPED_TRACE(words);
    CollectionHelper helper("main");
    helper.clear();
    setSchema(helper, R"({"fields":{"title":{"type":"text","endpos":true,"analyzer":"whitespace"}}})", api::SchemaRequest_::Mode::REPLACE_ALL);
    std::vector<Doc> docs;
    for (int id = 0; id < 9000; ++id) {
      std::string text = std::format("s{} s{}", random() % words, random() % words);
      if (random() % 9 == 0) {
        text += " tale";
        // Neighbours are alike in length, so that either way is taken for some time.
        for (auto n = id / 1000 % 2 ? random() % 4 : random() % 2000; n > 0; --n) text += std::format(" {}{}", random() % 40 ? "w" : "s", random() % words);
      }
      docs.push_back(flatdoc("id", std::to_string(id), "title", text));
    }
    docs.push_back(flatdoc("id", "all", "title", "s2 tale s1"));  // Chance alone may leave a text without any match.
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    for (auto typed : {"tale s", "tale s1", "s2 tale s"}) {
      SCOPED_TRACE(typed);
      auto want = search(helper, typed, Route::CURSORS);
      SkipStatsScope stats;
      EXPECT_EQ(want, search(helper, typed, Route::AUTO));
      EXPECT_EQ(0, SkipStats::proximityOtherTexts);
      if (words == 4000 && typed == std::string_view("tale s")) {
        EXPECT_LT(0, SkipStats::proximityTexts);
        EXPECT_LT(0, SkipStats::proximityUnionPostings);
      }
    }
  }
}

} // namespace luxir::test
