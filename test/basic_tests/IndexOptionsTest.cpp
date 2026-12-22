// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/util/Signal.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/SchemaBuilder.h"
#include "test/TestUtils.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <format>
#include <map>
#include <random>
#include <set>

namespace luxir::test {

// index_options and norms: what TEXT postings record, and how scoring and
// merges handle segments written under different definitions.
class IndexOptionsTest : public LuxirTest {
protected:
  CollectionHelper helper;

  static void put(CollectionHelper& target, std::string_view json) {
    std::pmr::monotonic_buffer_resource arena;
    api::SchemaDef def;
    std::string error;
    if (!api::read_json(def, json, arena, &error)) throw std::runtime_error(error);
    target.collection().updateSchema(def, api::SchemaRequest_::Mode::SET);
  }

  void put(std::string_view json) { put(helper, json); }

  // id -> score. Callers expecting a request error supply an error output.
  std::map<std::string, float> scores(std::string_view expr, std::string* error = nullptr) {
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(expr).withStats().fields({"id"}).limit(-1);
    req->execute();
    std::map<std::string, float> result;
    if (!req->ok()) {
      if (error) *error = req->errorMsg();
      else ADD_FAILURE() << expr << ": " << req->errorMsg();
      return result;
    }
    if (error) error->clear();
    const auto* list = req->docList();
    if (list == nullptr || list->row_count == 0) return result;
    const auto& col = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
    auto docs = req->getDocs();
    for (size_t i = 0; i < docs.size(); i++) {
      result[std::get<std::string>(*find(docs[i], "id"))] = col[i];
    }
    return result;
  }

  struct FieldSummary {
    int32_t flags;
    bool norms;  // the segment wrote a norms part
    int32_t docsWithField;
  };

  std::vector<FieldSummary> fieldInfos(std::string_view field) {
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    std::vector<FieldSummary> infos;
    for (auto& segment : reader->segments()) {
      if (auto* info = segment.postingsReader().fieldInfo(field)) {
        infos.push_back({info->flags, info->norms() != nullptr, info->docsWithField});
      }
    }
    return infos;
  }

  static void mergeAll(CollectionHelper& target) {
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(target.submit(merge).success);
  }

  void mergeAll() { mergeAll(helper); }

  // id -> score for an API query.
  std::map<std::string, float> scores(const api::Query& query) {
    auto req = localReq(helper.getSearchEngine());
    auto& cursor = req->collection("main").topDocs("q");
    cursor.rawQuery() = query;
    cursor.fields({"id"}).limit(-1).getScores();
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::map<std::string, float> result;
    const auto* docs = req->docList();
    if (!req->ok() || docs == nullptr || docs->row_count == 0) return result;
    const auto& ids = std::get<api::ColStr>(docs->columns.at("id").kind).v;
    const auto& col = std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
    for (size_t i = 0; i < ids.size(); i++) result[std::string(ids[i])] = col[i];
    return result;
  }
};

TEST_F(IndexOptionsTest, docsWithoutNormsScoresMatchesAlike) {
  put(R"({"fields":{"msg":{"type":"text","index_options":"docs","norms":false}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "msg", "disk full"),
                               flatdoc("id", "b", "msg", "disk disk disk on the long path of a long message"),
                               flatdoc("id", "c", "msg", "all good")}, UpdateMessage::COMMIT).success);
  auto info = fieldInfos("msg").at(0);
  EXPECT_FALSE(FieldType::hasFreqs(info.flags));
  EXPECT_FALSE(info.norms);
  EXPECT_EQ(3, info.docsWithField);

  auto hits = scores("msg:disk");
  ASSERT_EQ(2u, hits.size());
  EXPECT_GT(hits["a"], 0.0f);
  EXPECT_EQ(hits["a"], hits["b"]);
  EXPECT_EQ(1u, scores("msg:good").size());
  EXPECT_EQ(3u, scores("exists(msg)").size());
}

TEST_F(IndexOptionsTest, positionlessPhrasesVerifyAgainstStoredSource) {
  put(R"({"stored_resources":{"_stored_":{"max_docs_per_chunk":1}},
          "fields":{"msg":{"type":"text","index_options":"docs","norms":false,"stored_phrases":true},
                    "lines":{"type":"text","index_options":"freqs","multi":true,"stored_phrases":true},
                    "kind":"string"}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "msg", "disk full on host", "kind", "rare"),
                               flatdoc("id", "b", "msg", "full disk on host", "kind", "common"),
                               flatdoc("id", "c", "msg", "disk is nearly full", "kind", "common"),
                               flatdoc("id", "d", "msg", "disk disk", "lines", vecs("the disk", "full now"))},
                              UpdateMessage::COMMIT).success);
  auto ids = [&](std::string_view expr) {
    std::set<std::string> result;
    for (auto& [id, score] : scores(expr)) result.insert(id);
    return result;
  };
  using Ids = std::set<std::string>;
  EXPECT_EQ(Ids({"a"}), ids("msg:\"disk full\""));
  EXPECT_EQ(Ids({"a"}), ids("msg:\"disk full\"~1"));
  EXPECT_EQ(Ids({"a", "b", "c"}), ids("msg:\"disk full\"~2"));
  EXPECT_EQ(Ids({"d"}), ids("msg:\"disk disk\""));
  EXPECT_EQ(Ids({"a", "b"}), ids("msg:\"on host\""));
  EXPECT_FLOAT_EQ(scores(R"(msg:"disk full")").at("a"), scores("msg:disk AND msg:full").at("a"));
  EXPECT_FLOAT_EQ(scores(R"(msg:"disk disk")").at("d"), scores("msg:disk").at("d"));
  // Values sit 100 positions apart, as in an indexed phrase.
  EXPECT_EQ(Ids(), ids("lines:\"disk full\"~99"));
  EXPECT_EQ(Ids({"d"}), ids("lines:\"disk full\"~100"));

  // Verification runs only on candidates the cheaper clause accepts: a, not
  // all three docs holding both terms.
  std::atomic<uint32_t> decodedChunks = 0;
  {
    Signal::listen("storedChunkDecoded", [&](void*, void*, void* number) -> void* {
      decodedChunks.fetch_or(1u << *(int32_t*)number, std::memory_order_relaxed);
      return nullptr;
    });
    auto unlisten = scope_guard([] { Signal::unlisten("storedChunkDecoded"); });
    EXPECT_EQ(Ids({"a"}), ids(R"(kind:rare AND msg:"disk full"~2)"));
  }
  EXPECT_EQ(1u, decodedChunks.load());

  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").simpleQuery("\"full disk\"", {"msg"}).fields({"id"}).limit(-1);
  req->execute();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  ASSERT_EQ(1u, req->getDocs().size());
  EXPECT_EQ("b", std::get<std::string>(*find(req->getDocs()[0], "id")));
}

TEST_F(IndexOptionsTest, positionlessPhraseCapabilityCheckedAfterAnalysis) {
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs","stored":false,
    "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["the"]}}]}}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "msg", "disk full"), UpdateMessage::COMMIT).success);
  auto term = scores("msg:disk");
  ASSERT_EQ(1u, term.size());
  EXPECT_EQ(term, scores(R"(msg:"disk")"));
  EXPECT_EQ(term, scores(R"(msg:"the disk")"));
  EXPECT_TRUE(scores(R"(msg:"the")").empty());
  std::string error;
  EXPECT_TRUE(scores(R"(msg:"disk full")", &error).empty());
  EXPECT_NE(std::string::npos, error.find("field 'msg'")) << error;
  EXPECT_NE(std::string::npos, error.find("stored_phrases: true")) << error;
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs"}}})");
  EXPECT_TRUE(scores(R"(msg:"disk full")", &error).empty());
  EXPECT_NE(std::string::npos, error.find("stored_phrases: true")) << error;

  // So does a quoted filter of simple_query, which means the phrase.
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q");
  ASSERT_TRUE(api::read_json(top.rawQuery(), R"({"simple_query":{"q":"kind:\"disk full\"","fields":["id"],
      "qualifiers":{"kind":{"fields":["msg"],"filter":true}}}})", top.mr()));
  req->execute();
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("field 'msg'")) << req->errorMsg();
}

TEST_F(IndexOptionsTest, storedPhraseSlopMatchesIndexedPositionsAcrossValues) {
  put(R"({"templates":{"_tokens":{"type":"text","multi":true,
    "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["the"]}}]}}},
    "fields":{"pos":{"parent":"_tokens"},"frq":{"parent":"_tokens","index_options":"freqs","stored_phrases":true}}})");
  ASSERT_TRUE(helper.indexAll({
    flatdoc("id", "split", "pos", vecs("disk the", "full"), "frq", vecs("disk the", "full")),
    flatdoc("id", "exact", "pos", vecs("disk full", "the"), "frq", vecs("disk full", "the")),
  }, UpdateMessage::COMMIT).success);
  auto ids = [&](std::string_view field, int32_t slop) {
    std::set<std::string> result;
    for (const auto& [id, score] : scores(std::format(R"({}:"disk full"~{})", field, slop))) {
      result.insert(id);
    }
    return result;
  };
  for (int32_t slop : {0, 99, 100, 101}) {
    SCOPED_TRACE(slop);
    std::set<std::string> expected{"exact"};
    if (slop == 101) expected.insert("split");
    EXPECT_EQ(expected, ids("pos", slop));
    EXPECT_EQ(expected, ids("frq", slop));
  }
}

// Indexed positions and stored verification feed the same matchers from
// different position sources, so random phrases (repeated terms, stop-word
// holes, several values) must select the same documents.
TEST_F(IndexOptionsTest, storedPhraseMatchesIndexedPositionsOnRandomPhrases) {
  put(R"({"templates":{"_tokens":{"type":"text","multi":true,
    "analyzer":{"tokenizer":"unicode_word","filters":["nfkc_cf",{"name":"stop","params":{"words":["the"]}}]}}},
    "fields":{"pos":{"parent":"_tokens"},"frq":{"parent":"_tokens","index_options":"freqs","stored_phrases":true}}})");
  std::mt19937 rng(20);
  const std::array<std::string_view, 4> words{"a", "b", "c", "the"};
  auto text = [&](int maxWords) {
    std::string out;
    for (int n = 1 + (int)(rng() % maxWords); n > 0; --n) out += std::string(words[rng() % words.size()]) + " ";
    return out;
  };
  std::vector<Doc> docs;
  for (int i = 0; i < 200; ++i) {
    std::vector<std::string> values;
    for (int n = 1 + (int)(rng() % 3); n > 0; --n) values.push_back(text(8));
    docs.push_back(flatdoc("id", std::to_string(i), "pos", values, "frq", values));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto ids = [&](std::string_view field, const std::string& phrase, int slop) {
    // An unlimited request streams its ranks in batches; read all of them.
    auto req = localReq(helper.getSearchEngine());
    req->collection("main").topDocs("q").exprQuery(std::format(R"({}:"{}"~{})", field, phrase, slop))
        .fields({"id"}).limit(-1);
    req->execute();
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    std::set<std::string> result;
    if (req->ok()) for (const auto& doc : req->getAllDocs()) result.insert(std::get<std::string>(*find(doc, "id")));
    return result;
  };
  const std::array slops{0, 0, 1, 2, 3, 5, 100, 101, 250};
  size_t hits = 0;
  for (int i = 0; i < 300; ++i) {
    std::string phrase = text(4);
    int slop = slops[rng() % slops.size()];
    auto indexed = ids("pos", phrase, slop);
    hits += indexed.size();
    EXPECT_EQ(indexed, ids("frq", phrase, slop)) << '"' << phrase << "\"~" << slop;
  }
  EXPECT_GT(hits, 0u);
}

TEST_F(IndexOptionsTest, storedPhraseRejectsValueTheIndexerWouldReject) {
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs","stored_phrases":true}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "msg", "disk full " + std::string(256, 'x')),
                           UpdateMessage::COMMIT).success);
  ASSERT_EQ(1u, scores(R"(msg:"disk full")").size());
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs","stored_phrases":true,"long_terms":"reject"}}})");
  ASSERT_EQ(1u, scores("msg:disk AND msg:full").size());
  EXPECT_TRUE(scores(R"(msg:"disk full")").empty());
}

TEST_F(IndexOptionsTest, storedPhraseReadsSourceBackedValues) {
  put(R"({"stored_resources":{"_source_":{},"_stored_":{"stored_copy":false}},
    "fields":{"msg":{"type":"text","index_options":"freqs","stored_phrases":true}}})");
  CollectionHelper::UpdateBuilder batch;
  batch.addRaw([](api::Map& doc, std::pmr::memory_resource& mr) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"a","msg":"disk full"})", mr));
  }).commit();
  ASSERT_TRUE(helper.submit(batch).success);
  EXPECT_EQ(1u, scores(R"(msg:"disk full")").size());
}

TEST_F(IndexOptionsTest, repeatedFirstTermVerificationWalksForward) {
  constexpr int32_t repeats = 16384;
  std::string value;
  std::vector<int32_t> first;
  for (int32_t i = 0; i < repeats; ++i) {
    value += "a ";
    first.push_back(i);
  }
  value += "c b";
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs","stored_phrases":true}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "msg", value), UpdateMessage::COMMIT).success);
  EXPECT_TRUE(scores(R"(msg:"a b")").empty());
  ASSERT_EQ(1u, scores(R"(msg:"a b"~1)").size());

  struct Cursor {
    std::span<const int32_t> positions;
    size_t index = 0;
    size_t examined = 0;
    int32_t advancePosition(int32_t target) {
      for (; index < positions.size(); ++index) {
        ++examined;
        if (positions[index] >= target) return positions[index];
      }
      return PostingsReader::END;
    }
  };
  int32_t last = repeats + 1;
  Cursor a{first}, b{{&last, 1}};
  struct Slots {
    std::array<Cursor*, 2> slotPosEnums;
    std::array<int32_t, 2> positions{0, 1};
  } slots{{&a, &b}};
  PhraseQuery::ExactMatcher matcher(0);
  matcher.init(slots);
  EXPECT_FALSE(matcher.firstPositionMatch(slots));
  EXPECT_LE(a.examined + b.examined, (size_t)repeats + 2);
}

TEST_F(IndexOptionsTest, normsFalseIgnoresLengthButKeepsFreqsAndPhrases) {
  put(R"({"fields":{"pos":{"type":"text","norms":false},
                    "freq":{"type":"text","index_options":"freqs","norms":false}}})");
  for (auto field : {"pos", "freq"}) {
    const std::string k = std::string(field) == "pos" ? "" : "f";  // ids are unique per field
    ASSERT_TRUE(helper.indexAll({flatdoc("id", k + "short", field, "disk full"),
                                 flatdoc("id", k + "long", field, "disk full after a very long write of many words"),
                                 flatdoc("id", k + "twice", field, "disk disk full")}, UpdateMessage::COMMIT).success);
    auto hits = scores(std::string(field) + ":disk");
    ASSERT_EQ(3u, hits.size()) << field;
    EXPECT_EQ(hits[k + "short"], hits[k + "long"]) << field;
    EXPECT_GT(hits[k + "twice"], hits[k + "short"]) << field;
  }
  auto phrase = scores("pos:\"disk full\"");
  ASSERT_EQ(3u, phrase.size());
  EXPECT_EQ(phrase["short"], phrase["long"]);
  EXPECT_FALSE(fieldInfos("pos").at(0).norms);
}

TEST_F(IndexOptionsTest, mixedSegmentsQueryAndMergeDowngrades) {
  put(R"({"fields":{"msg":"text"}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "old1", "msg", "disk full"),
                               flatdoc("id", "old2", "msg", "disk full after a long write")},
                              UpdateMessage::COMMIT).success);
  put(R"({"fields":{"msg":{"type":"text","index_options":"docs","norms":false}}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "new1", "msg", "disk full"),
                               flatdoc("id", "new2", "msg", "disk full after a long write")},
                              UpdateMessage::COMMIT).success);
  auto before = fieldInfos("msg");
  ASSERT_EQ(2u, before.size());

  // The old segment still scores with norms, the new one without.
  auto hits = scores("msg:disk");
  ASSERT_EQ(4u, hits.size());
  EXPECT_GT(hits["old1"], hits["old2"]);
  EXPECT_EQ(hits["new1"], hits["new2"]);

  mergeAll();
  auto after = fieldInfos("msg");
  ASSERT_EQ(1u, after.size());
  EXPECT_FALSE(FieldType::hasFreqs(after[0].flags));
  EXPECT_FALSE(after[0].norms);
  EXPECT_EQ(4, after[0].docsWithField);
  EXPECT_EQ(4u, scores("exists(msg)").size());
  hits = scores("msg:disk");
  ASSERT_EQ(4u, hits.size());
  EXPECT_EQ(hits["old1"], hits["old2"]);
  EXPECT_EQ(hits["old1"], hits["new1"]);
}

TEST_F(IndexOptionsTest, upgradeSkipsPositionlessSegmentsForPhrases) {
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs"}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "msg", "disk full"), UpdateMessage::COMMIT).success);
  put(R"({"fields":{"msg":"text"}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "msg", "disk full"), UpdateMessage::COMMIT).success);
  EXPECT_EQ(2u, scores("msg:disk").size());
  auto phrase = scores("msg:\"disk full\"");
  ASSERT_EQ(1u, phrase.size());
  EXPECT_TRUE(phrase.contains("new"));

  // A merge keeps only what every source has: positions are gone, norms stay.
  mergeAll();
  auto info = fieldInfos("msg").at(0);
  EXPECT_TRUE(FieldType::hasFreqs(info.flags));
  EXPECT_FALSE(FieldType::hasPositions(info.flags));
  EXPECT_TRUE(info.norms);
  EXPECT_EQ(2u, scores("msg:disk").size());
  EXPECT_TRUE(scores("msg:\"disk full\"").empty());
}

TEST_F(IndexOptionsTest, phraseVerificationSurvivesLiveLevelChangesAndMerge) {
  for (bool upgrade : {true, false}) {
    SCOPED_TRACE(upgrade);
    const char* name = upgrade ? "phrase_upgrade" : "phrase_downgrade";
    CollectionHelper target(*luxirNode, name);
    target.clear();
    auto setLevel = [&](bool positions, bool storedPhrases) {
      SchemaBuilder schema;
      auto& field = schema.field("msg");
      field.type = api::FieldDef::FieldClass::TEXT;
      field.index_options = positions ? api::FieldDef::IndexOptions::POSITIONS : api::FieldDef::IndexOptions::FREQS;
      field.stored_phrases = storedPhrases;
      schema.set(target.collection());
    };
    auto ids = [&] {
      auto req = localReq(target.getSearchEngine());
      req->collection(name).topDocs().exprQuery(R"(msg:"disk full")")
          .fields({"id"}).limit(-1);
      req->execute();
      EXPECT_TRUE(req->ok()) << req->errorMsg();
      std::set<std::string> ids;
      if (req->ok()) for (const auto& doc : req->getDocs()) ids.insert(std::get<std::string>(*find(doc, "id")));
      return ids;
    };
    setLevel(!upgrade, true);
    ASSERT_TRUE(target.index(flatdoc("id", "old", "msg", "disk full"), UpdateMessage::COMMIT).success);
    EXPECT_EQ((std::set<std::string>{"old"}), ids());
    setLevel(upgrade, true);
    EXPECT_EQ((std::set<std::string>{"old"}), ids());
    ASSERT_TRUE(target.index(flatdoc("id", "new", "msg", "disk full"), UpdateMessage::COMMIT).success);
    EXPECT_EQ((std::set<std::string>{"old", "new"}), ids());
    CollectionHelper::UpdateBuilder merge;
    merge.commit(true, 1);
    ASSERT_TRUE(target.submit(merge).success);
    EXPECT_EQ((std::set<std::string>{"old", "new"}), ids());
    if (upgrade) {
      setLevel(true, false);
      EXPECT_TRUE(ids().empty());
      setLevel(true, true);
      EXPECT_EQ((std::set<std::string>{"old", "new"}), ids());
    }
  }
}

TEST_F(IndexOptionsTest, positionedSegmentsNeedNoStoredValuesAfterDowngrade) {
  put(R"({"fields":{"msg":{"type":"text","stored":false}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "msg", "disk full"), UpdateMessage::COMMIT).success);
  const auto original = scores(R"(msg:"disk full")");
  ASSERT_EQ(1u, original.size());
  put(R"({"fields":{"msg":{"type":"text","index_options":"freqs","stored_phrases":true}}})");
  EXPECT_EQ(original, scores(R"(msg:"disk full")"));
}

TEST_F(IndexOptionsTest, unindexedSourceKeepsMergedPositionsAndNorms) {
  put(R"({"fields":{"msg":{"type":"text","index":"none"}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "old", "msg", "disk full"), UpdateMessage::COMMIT).success);
  put(R"({"fields":{"msg":"text"}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "new1", "msg", "disk full"),
                               flatdoc("id", "new2", "msg", "disk full after a long write")},
                              UpdateMessage::COMMIT).success);
  mergeAll();
  auto info = fieldInfos("msg").at(0);
  EXPECT_TRUE(FieldType::hasPositions(info.flags));
  EXPECT_TRUE(info.norms);
  auto phrase = scores("msg:\"disk full\"");
  ASSERT_EQ(2u, phrase.size());
  EXPECT_GT(phrase["new1"], phrase["new2"]);
}

TEST_F(IndexOptionsTest, mergesWhenNoSourceIsIndexed) {
  put(R"({"fields":{"msg":{"type":"text","index":"none"}}})");
  for (auto id : {"a", "b", "c"}) {
    ASSERT_TRUE(helper.index(flatdoc("id", id, "msg", "disk full"), UpdateMessage::COMMIT).success);
    mergeAll();
  }
  auto infos = fieldInfos("msg");
  ASSERT_EQ(1u, infos.size());
  EXPECT_EQ(0, infos[0].flags & FieldType::INDEX_DOCS_FREQS_POSITIONS);
  EXPECT_EQ(3, infos[0].docsWithField);
}

TEST_F(IndexOptionsTest, partitionedMergeDowngrades) {
  auto writer = helper.getIndexWriter();
  writer->termPartitionMinBytes = 1;
  writer->termPartitionMinRangeBytes = 1;
  writer->termPartitionMaxRanges = 4;
  put(R"({"fields":{"msg":"text"}})");
  std::vector<Doc> docs;
  for (int i = 0; i < 300; i++) {
    docs.push_back(flatdoc("id", std::format("old{}", i), "msg",
                           std::format("disk w{} x{} w{} full", i, i, i % 7)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  put(R"({"fields":{"msg":{"type":"text","index_options":"docs","norms":false,"stored_phrases":true}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "msg", "disk full after a long write"),
                           UpdateMessage::COMMIT).success);
  std::atomic<int> ranges = 0;
  Signal::listen("termRangeStreamsCheckedOut", [&](void*, void*, void*) -> void* { ranges++; return nullptr; });
  auto unlisten = scope_guard([] { Signal::unlisten("termRangeStreamsCheckedOut"); });
  mergeAll();
  EXPECT_GT(ranges.load(), 1);
  auto info = fieldInfos("msg").at(0);
  EXPECT_FALSE(FieldType::hasFreqs(info.flags));
  EXPECT_FALSE(info.norms);
  auto hits = scores("msg:disk AND (id:old0 OR id:new)");
  ASSERT_EQ(2u, hits.size());
  EXPECT_EQ(hits["old0"], hits["new"]);
  EXPECT_EQ(1u, scores("msg:x33").size());
  EXPECT_EQ(1u, scores("msg:\"x5 w5 full\"").size());
}

TEST_F(IndexOptionsTest, segmentsWithoutNormsScoreAtAverageLength) {
  // Every value has 4 tokens, so the average length is 4 and a segment
  // without norms must score like a segment with norms.
  put(R"({"fields":{"msg":"text"}})");
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "a", "msg", "disk full now go"),
                               flatdoc("id", "c", "msg", "rain cold wind snow")},
                              UpdateMessage::COMMIT).success);
  put(R"({"fields":{"msg":{"type":"text","norms":false}}})");
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "msg", "disk full now go"), UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, fieldInfos("msg").size());

  auto term = scores("msg:disk");
  ASSERT_EQ(2u, term.size());
  EXPECT_FLOAT_EQ(term["a"], term["b"]);
  google::protobuf::Arena arena;
  ArenaResource mr{&arena};
  // A weight other than 1 builds a combined-field query even for one field.
  auto combined = scores(qb::multiMatch(mr, "disk", {{"msg", 2.0f}}));
  ASSERT_EQ(2u, combined.size());
  EXPECT_FLOAT_EQ(combined["a"], combined["b"]);
}

TEST_F(IndexOptionsTest, normsSettingChangesCombinedAndMembership) {
  put(R"({"fields":{"t1":"text","b1":"text",
                    "t2":"text","b2":{"type":"text","norms":false}}})");
  ASSERT_TRUE(helper.indexAll({
      flatdoc("id", "both", "t1", "quick", "b1", "fox", "t2", "quick", "b2", "fox"),
      flatdoc("id", "title", "t1", "quick", "t2", "quick"),
  }, UpdateMessage::COMMIT).success);
  google::protobuf::Arena arena;
  ArenaResource mr{&arena};
  for (auto text : {"quick fox", "quick"}) {
    SCOPED_TRACE(text);
    auto same = scores(qb::multiMatch(mr, text, {{"t1", 1.0f}, {"b1", 2.0f}},
                                     api::MultiMatchQuery_::Mode::COMBINED, qb::MatchOp::AND));
    auto mixed = scores(qb::multiMatch(mr, text, {{"t2", 1.0f}, {"b2", 2.0f}},
                                      api::MultiMatchQuery_::Mode::COMBINED, qb::MatchOp::AND));
    ASSERT_TRUE(same.contains("both"));
    EXPECT_EQ(same, mixed);
    EXPECT_EQ(std::string_view(text) == "quick", mixed.contains("title"));
  }

  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  MemPool pool;
  Query::Context context(pool, *reader);
  std::string_view fields[] = {"t2", "b2"};
  float weights[] = {1, 2};
  CombinedFieldQuery::Term terms[] = {{0, "quick"}};
  CombinedFieldQuery query(fields, weights, terms);
  auto* weight = query.createWeight(context, Query::NEED_SCORES);
  auto& segment = reader->segments()[0];
  auto* scalar = weight->createScorer(pool, segment);
  ASSERT_NE(nullptr, scalar);
  std::array<int32_t, 2> docs{};
  std::array<float, 2> expected{};
  for (size_t i = 0; i < docs.size(); ++i) {
    docs[i] = scalar->next();
    ASSERT_NE(PostingsReader::END, docs[i]);
    expected[i] = scalar->score();
  }
  EXPECT_NE(expected[0], expected[1]);

  auto* batch = weight->createScorer(pool, segment);
  std::array<int32_t, 2> batchDocs{};
  std::array<float, 2> batchScores{};
  ASSERT_EQ(2, batch->fillScoreBlock(batchDocs.data(), batchScores.data(), 2, PostingsReader::END));
  EXPECT_EQ(docs, batchDocs);
  EXPECT_EQ(expected, batchScores);

  auto* filtered = weight->createScorer(pool, segment);
  std::array<float, 2> filteredScores{};
  ASSERT_EQ(2, filtered->applyToCandidates(docs.data(), filteredScores.data(), 2, true));
  EXPECT_EQ(expected, filteredScores);

  for (size_t i = 0; i < docs.size(); i++) {
    RAMBitDocSet filter(segment.maxDoc());
    filter.mutableBits().set(docs[i]);
    DocSetProbe accepted(&filter);
    auto* window = weight->createScorer(pool, segment);
    ASSERT_EQ(1, window->fillAcceptedScoreBlock(batchDocs.data(), batchScores.data(), 2,
                                               PostingsReader::END, accepted));
    EXPECT_EQ(docs[i], batchDocs[0]);
    EXPECT_EQ(expected[i], batchScores[0]);
  }
}

TEST_F(IndexOptionsTest, freqsScoresLikePositions) {
  put(R"({"fields":{"pos":"text","freq":{"type":"text","index_options":"freqs"}}})");
  std::vector<Doc> docs;
  for (auto [id, text] : {std::pair{"a", "disk full"}, {"b", "disk disk full on a long running host"},
                          {"c", "the host is fine"}, {"d", "disk"}}) {
    docs.push_back(flatdoc("id", id, "pos", text, "freq", text));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  for (auto term : {"disk", "host", "full"}) {
    auto pos = scores(std::string("pos:") + term);
    EXPECT_FALSE(pos.empty()) << term;
    EXPECT_EQ(pos, scores(std::string("freq:") + term)) << term;
  }
}

TEST_F(IndexOptionsTest, postingsAndTopKAcrossLayoutsAndMerges) {
  constexpr int32_t total = 2 * PostingsGroupTable::DOCS_PER_GROUP + 11;
  const std::array words{std::pair{"common", total}, std::pair{"block", Postings::DOCS_BLOCK_SIZE},
                         std::pair{"tail", 9}, std::pair{"solo", 1}};
  using Field = std::pair<std::string_view, FieldType::flag_type>;
  constexpr auto pos = FieldType::INDEX_DOCS_FREQS_POSITIONS;
  constexpr auto freq = FieldType::INDEX_DOCS_FREQS;
  constexpr auto omit = FieldType::OMIT_NORMS;
  const std::array fields{Field{"d", FieldType::INDEX_DOCS}, Field{"f", freq}, Field{"fn", freq | omit},
                          Field{"p", pos}, Field{"pn", pos | omit}, Field{"lower", pos}, Field{"drop", pos}};
  auto tfAt = [](int32_t row) { return 2 + row % 4; };
  for (bool partitioned : {false, true}) {
    SCOPED_TRACE(partitioned);
    std::string name = partitioned ? "layout_sorted" : "layout_serial";
    CollectionHelper target(*luxirNode, name);
    target.clear();
    auto writer = target.getIndexWriter();
    writer->termPartitionMinBytes = partitioned ? 1 : INT64_MAX;
    writer->termPartitionMinRangeBytes = 1;
    writer->termPartitionMaxRanges = 4;
    SchemaBuilder schema;
    for (auto [field, flags] : fields) {
      auto& def = schema.field(field);
      def.type = api::FieldDef::FieldClass::TEXT;
      def.stored = false;
      using Options = api::FieldDef::IndexOptions;
      def.index_options = FieldType::hasPositions(flags) ? Options::POSITIONS
          : FieldType::hasFreqs(flags) ? Options::FREQS : Options::DOCS;
      def.norms = FieldType::hasNorms(FieldType::TEXT, flags);
    }
    if (partitioned) schema.indexSort("key_i");
    schema.set(target.collection());

    std::vector<Doc> batch;
    for (int32_t row = 0; row < total; ++row) {
      std::string body;
      for (auto [term, df] : words) {
        if (row < df) for (int j = 0; j < tfAt(row); ++j) body += std::string(term) + " ";
      }
      body += std::format("r{}", row);
      Doc doc = flatdoc("id", std::to_string(2 * row), "key_i", 2 * row);
      for (const auto& field : fields) doc.push_back({std::string(field.first), body});
      batch.push_back(std::move(doc));
    }
    ASSERT_TRUE(target.indexAll(batch, UpdateMessage::COMMIT).success);
    SchemaBuilder edit;
    auto& lower = edit.field("lower");
    lower.type = api::FieldDef::FieldClass::TEXT;
    lower.index_options = api::FieldDef::IndexOptions::FREQS;
    lower.stored = false;
    auto& drop = edit.field("drop");
    drop.type = api::FieldDef::FieldClass::TEXT;
    drop.norms = false;
    drop.stored = false;
    edit.set(target.collection());
    batch.clear();
    for (int32_t row = 0; row < 17; row++) {
      Doc doc = flatdoc("id", std::to_string(2 * row + 1), "key_i", 2 * row + 1);
      if (row % 2 == 0) {
        for (const auto& field : fields) doc.push_back({std::string(field.first), std::string("common common other")});
      }
      batch.push_back(std::move(doc));
    }
    ASSERT_TRUE(target.indexAll(batch, UpdateMessage::COMMIT).success);

    // The current definition asks for both capabilities again. The second
    // source still limits what the merge can write.
    schema.set(target.collection());
    auto verify = [&](bool merged) {
      SCOPED_TRACE(merged);
      auto reader = writer->snapshots.readers.getReader();
      ASSERT_EQ(merged ? 1u : 2u, reader->segments().size());
      int32_t maxDoc = total + (merged ? 17 : 0);
      auto leaf = std::ranges::find_if(reader->segments(), [maxDoc](const auto& segment) {
        return segment.maxDoc() == maxDoc;
      });
      ASSERT_NE(reader->segments().end(), leaf);
      auto& postings = leaf->postingsReader();
      IntColReader keys(postings, *postings.fieldInfo("key_i"));
      IntColReader::SparseValues rowKeys(keys);
      MemPool pool;
      for (auto [field, flags] : fields) {
        SCOPED_TRACE(field);
        if (merged && field == "lower") flags = freq;
        if (merged && field == "drop") flags = pos | omit;
        const auto* info = postings.fieldInfo(field);
        ASSERT_NE(nullptr, info);
        EXPECT_EQ(flags, info->flags & (pos | omit));
        EXPECT_EQ(FieldType::hasNorms(FieldType::TEXT, flags), info->norms() != nullptr);
        EXPECT_EQ(total + (merged ? 9 : 0), info->docsWithField);
        TermsEnum terms(pool, postings, *info);
        for (size_t t = 0; t < words.size(); ++t) {
          auto [term, df] = words[t];
          SCOPED_TRACE(term);
          ASSERT_TRUE(terms.seek(term));
          int32_t extra = t == 0 ? 9 : 0;
          int32_t leafDf = df + (merged ? extra : 0);
          ASSERT_EQ(leafDf, terms.docFreq());
          auto state = terms.postingsState();
          int32_t groups = PostingsGroupTable::groupCount(leafDf);
          uint32_t frontierBytes = groups && state.hasFreqs
              ? PostingsGroupTable::frontierEnd(state.docIS.ptr(state.docsEnd)) : 0;
          EXPECT_EQ((int64_t)groups * (9 + 6 * state.hasPositions + 4 * state.hasFreqs) + frontierBytes,
                    terms.groupMetadataBytes());

          DocsPosEnum docs(state);
          std::optional<PosEnum> positions;
          if (state.hasPositions) positions.emplace(docs);
          for (int32_t doc = 0; doc < postings.maxDoc(); ++doc) {
            int32_t key = (int32_t)rowKeys.valueAt(doc);
            int32_t row = key / 2;
            bool second = key % 2 != 0;
            if (second ? !(t == 0 && row % 2 == 0) : row >= df) continue;
            ASSERT_EQ(doc, docs.nextDoc());
            EXPECT_EQ(state.hasFreqs ? (second ? 2 : tfAt(row)) : 1, docs.termFreq());
            if (positions) {
              positions->startPositions();
              for (int32_t i = 0; i < docs.termFreq(); i++) {
                EXPECT_EQ((int32_t)t * tfAt(row) + i, positions->nextPosition());
              }
            }
          }
          EXPECT_EQ(PostingsReader::END, docs.nextDoc());

          auto all = localReq(target.getSearchEngine());
          all->collection(name).topDocs("q").matchQuery(field, term).fields({"id"})
              .limit(-1).withStats();
          all->execute();
          ASSERT_TRUE(all->ok()) << all->errorMsg();
          ASSERT_NE(nullptr, all->docList());
          // The unlimited request streams all ranks. The first batch
          // contains the prefix used for the top-k comparison.
          ASSERT_EQ((size_t)(df + extra), all->getAllDocs().size());
          auto top = localReq(target.getSearchEngine());
          top->collection(name).topDocs("q").matchQuery(field, term).fields({"id"}).limit(5).getScores();
          top->execute();
          ASSERT_TRUE(top->ok()) << top->errorMsg();
          ASSERT_NE(nullptr, top->docList());
          ASSERT_EQ(std::min(5, df), top->docList()->row_count);
          auto ids = [](const api::DocList& list) { return std::get<api::ColStr>(list.columns.at("id").kind).v; };
          auto scores = [](const api::DocList& list) { return std::get<api::ColFloat>(list.columns.at("_score_").kind).v; };
          auto topIds = ids(*top->docList());
          ASSERT_LE(topIds.size(), (size_t)all->docList()->row_count);
          EXPECT_TRUE(std::ranges::equal(topIds, ids(*all->docList()).first(topIds.size())));
          auto topScores = scores(*top->docList());
          auto allScores = scores(*all->docList());
          for (size_t i = 0; i < topScores.size(); i++) EXPECT_FLOAT_EQ(allScores[i], topScores[i]);
        }
      }
    };
    verify(false);

    std::atomic<int> ranges = 0;
    std::atomic<bool> reordered = false;
    Signal::listen("termRangeStreamsCheckedOut", [&](void*, void*, void*) -> void* { ++ranges; return nullptr; });
    Signal::listen("mergeReorder", [&](void* yes, void*, void*) -> void* {
      if (*(bool*)yes) reordered = true;
      return nullptr;
    });
    auto unlisten = scope_guard([] {
      Signal::unlisten("mergeReorder");
      Signal::unlisten("termRangeStreamsCheckedOut");
    });
    mergeAll(target);
    EXPECT_EQ(partitioned, ranges.load() > 1);
    EXPECT_EQ(partitioned, reordered.load());
    verify(true);
  }
}

TEST_F(IndexOptionsTest, lowerIndexOptionsAreSmaller) {
  // Whole-segment bytes after a merge to one segment, for one text field.
  auto segmentBytes = [](std::string_view name, std::string_view options, bool prose) {
    CollectionHelper target(*LuxirTest::luxirNode, name);
    put(target, std::format(R"({{"fields":{{"msg":{{"type":"text","stored":false{}}}}}}})", options));
    static constexpr std::string_view words[] = {
        "the", "disk", "of", "a", "server", "was", "full", "and", "every", "write",
        "failed", "until", "an", "operator", "cleared", "old", "logs", "from", "it", "today"};
    std::vector<Doc> docs;
    for (int i = 0; i < 2000; i++) {
      std::string msg;
      if (prose) {
        for (int w = 0; w < 30; w++) {
          if (w) msg += ' ';
          msg += words[(size_t) ((i * 7 + w * w * 3 + w) % 20)];
        }
      } else {
        msg = std::format("{} host-{} GET /api/items/{} status {} took {} ms", i % 7 == 0 ? "ERROR" : "INFO",
                          i % 13, i % 101, 200 + i % 5, i % 997);
      }
      docs.push_back(flatdoc("id", std::to_string(i), "msg", msg));
    }
    EXPECT_TRUE(target.indexAll(docs, UpdateMessage::COMMIT).success);
    mergeAll(target);
    auto reader = target.getIndexWriter()->snapshots.readers.getReader();
    EXPECT_EQ(1u, reader->segments().size());
    return (int64_t) reader->segments()[0].postingsReader().core().sizeInBytes();
  };
  for (bool prose : {false, true}) {
    std::string tag = prose ? "prose" : "log";
    int64_t positions = segmentBytes(tag + "_positions", "", prose);
    int64_t freqs = segmentBytes(tag + "_freqs", R"(,"index_options":"freqs")", prose);
    int64_t docsOnly = segmentBytes(tag + "_docs", R"(,"index_options":"docs","norms":false)", prose);
    EXPECT_LT(freqs, positions) << tag;
    EXPECT_LT(docsOnly, freqs) << tag;
    std::printf("%s corpus segment bytes: positions %lld, freqs %lld, docs without norms %lld\n",
                tag.c_str(), (long long) positions, (long long) freqs, (long long) docsOnly);
  }
}

} // namespace luxir::test
