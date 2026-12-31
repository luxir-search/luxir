// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <array>
#include <bit>
#include <format>
#include <limits>
#include <map>
#include <span>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

#include "gtest/gtest.h"
#include "luxir/index/NormsWriter.h"
#include "luxir/query/CombinedFieldQuery.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/FieldRecordCodec.h"
#include "test/CollectionHelper.h"
#include "test/FieldRecordTest.h"
#include "test/LocalReq.h"
#include "test/LuxirTest.h"
#include "test/QueryBuild.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"

using namespace luxir;
using namespace luxir::test;

namespace {

using Mode = field_parts::NormsMode;

struct NormDoc {
  int32_t doc;
  int32_t length;
};

struct ScoreHit {
  int32_t doc;
  int32_t tf;
  int32_t length;
};

const DecodedFieldRecord& readFieldInfo(TestIndex& testIndex, std::string_view field) {
  auto& seg = testIndex.reader->segments()[0];
  auto* fieldReader = seg.postingsReader().fieldInfo(field);
  EXPECT_TRUE((fieldReader != nullptr));
  const auto& fieldInfo = *fieldReader;
  return fieldInfo;
}

void assertNormDocs(PostingsReader& postingsReader, const DecodedFieldRecord& fieldInfo,
                    std::span<const NormDoc> expected) {
  NormsReader reader(postingsReader, fieldInfo);
  NormsReader::Iterator iter(reader);
  for (const auto& e : expected) {
    ASSERT_EQ(e.doc, iter.next());
    uint8_t encoded = SmallFloat::intToByte4(e.length);
    EXPECT_EQ(encoded, iter.value()) << "doc=" << e.doc;
    EXPECT_EQ(encoded, reader.value(e.doc)) << "doc=" << e.doc;
  }
  EXPECT_EQ(NormsReader::ENDDOC, iter.next());
}

void assertTermScores(TestIndex& testIndex, std::string_view field, std::string_view term,
                      std::span<const ScoreHit> expected) {
  auto& seg = testIndex.reader->segments()[0];

  MemPool expectedPool;
  auto* fieldReader = seg.postingsReader().fieldInfo(field);
  ASSERT_TRUE((fieldReader != nullptr));
  const auto& fieldInfo = *fieldReader;
  TermsEnum termsEnum(expectedPool, seg.postingsReader(), fieldInfo);
  ASSERT_TRUE(termsEnum.seek(term));
  DocsFreqEnum docsEnum(termsEnum);

  Similarity::FieldStats fieldStats;
  fieldStats.sumTotalTermFreq = termsEnum.sumTotalTermFreq();
  fieldStats.sumDocFreq = termsEnum.sumDocFreq();
  fieldStats.docsWithField = fieldInfo.docsWithField;
  fieldStats.maxDoc = seg.maxDoc();

  Similarity::TermStats termStats;
  termStats.docFreq = docsEnum.numDocs();
  termStats.totalTermFreq = docsEnum.totalTermFreq();

  Similarity sim;
  Similarity::BM25Scorer simScorer = sim.getScorer(1.0f, fieldStats, termStats);

  MemPool queryPool;
  Query::Context qContext(queryPool, *testIndex.reader);
  TermQuery query(field, term);
  auto* weight = query.createWeight(qContext, Query::NEED_SCORES);
  auto* scorer = weight->createScorer(queryPool, qContext.topReader.segments()[0]);
  ASSERT_NE(nullptr, scorer);

  for (const auto& e : expected) {
    ASSERT_EQ(e.doc, scorer->next());
    uint8_t encodedNorm = SmallFloat::intToByte4(e.length);
    float expectedScore = simScorer.score((float)e.tf, (int64_t)encodedNorm);
    float actualScore = scorer->score();
    EXPECT_EQ(std::bit_cast<uint32_t>(expectedScore),
              std::bit_cast<uint32_t>(actualScore)) << "doc=" << e.doc;
  }
  EXPECT_EQ(PostingsReader::END, scorer->next());
}

// "needle" followed by length - 1 filler tokens.
std::string textOfLength(int32_t length) {
  std::string text = "needle";
  for (int32_t i = 1; i < length; i++) text += " filler";
  return text;
}

// Adds one segment of docs "<prefix><i>-<length>" with body_w of that length.
void addSegment(CollectionHelper& helper, std::string_view prefix,
                std::span<const int32_t> lengths) {
  CollectionHelper::UpdateBuilder request;
  for (size_t i = 0; i < lengths.size(); i++) {
    request.add(flatdoc("id", std::string(prefix) + std::to_string(i) + "-"
                              + std::to_string(lengths[i]),
                        "body_w", textOfLength(lengths[i])));
  }
  request.commit();
  ASSERT_TRUE(helper.submit(request).success);
}

void forceMerge(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder request;
  request.commit(true, 1);
  ASSERT_TRUE(helper.submit(request).success);
  ASSERT_EQ(1u, helper.durableSegmentCount());
}

// The body_w norms format of each segment, sorted.
std::vector<Mode> segmentNormsFormats(CollectionHelper& helper) {
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<Mode> formats;
  for (auto& segment : reader->segments()) {
    auto* info = segment.postingsReader().fieldInfo("body_w");
    EXPECT_TRUE(info != nullptr && info->norms());
    if (info != nullptr && info->norms()) formats.push_back(info->norms()->mode);
  }
  std::sort(formats.begin(), formats.end());
  return formats;
}

// Every doc has tf 1 for "needle", so with index-wide BM25 stats a doc's
// score depends only on its length: equal lengths score equally and longer
// docs score strictly lower. Returns the number of hits.
size_t checkScoresFollowLengths(CollectionHelper& helper) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").matchQuery("body_w", "needle")
      .getScores().fields({"id"}).limit(-1);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  const auto* docs = req->docList("q");
  if (docs == nullptr) {
    ADD_FAILURE() << "no doc list";
    return 0;
  }
  const auto& ids = std::get<api::ColStr>(docs->columns.find("id")->kind).v;
  const auto& scores = std::get<api::ColFloat>(docs->columns.find("_score_")->kind).v;
  std::map<int32_t, float> scoreByLength;
  for (size_t i = 0; i < ids.size(); i++) {
    std::string_view id = ids[i];
    int32_t length = std::stoi(std::string(id.substr(id.rfind('-') + 1)));
    auto [it, inserted] = scoreByLength.emplace(length, scores[i]);
    EXPECT_EQ(it->second, scores[i]) << "id=" << id;
  }
  float previous = std::numeric_limits<float>::infinity();
  for (auto [length, score] : scoreByLength) {
    EXPECT_LT(score, previous) << "length=" << length;
    previous = score;
  }
  return ids.size();
}

} // namespace

class NormsFormatTest : public LuxirTest {
};

TEST_F(NormsFormatTest, minimumUnderDocMask) {
  constexpr int32_t maxDoc = 138;
  for (auto [layout, width, sparse] : {
           std::tuple{Mode::FLAT, 20, false}, std::tuple{Mode::SPARSE, 20, true},
           std::tuple{Mode::CONSTANT, 1, false}, std::tuple{Mode::CONSTANT, 1, true},
           std::tuple{Mode::PACKED, 2, false}, std::tuple{Mode::PACKED, 4, false},
           std::tuple{Mode::PACKED, 8, false}, std::tuple{Mode::PACKED, 4, true}}) {
    SCOPED_TRACE(std::format("layout={} width={} sparse={}", (int)layout, width, sparse));
    TestIndex index;
    TestField field(index, "body_w");
    TestField anchor(index, "title_w");
    field.startIndexing();
    anchor.startIndexing();
    std::array<int32_t, maxDoc> lengths{};
    for (int32_t doc = 0; doc < maxDoc; doc++) {
      anchor.add(doc, "row");
      if (sparse && doc % 4 != 1) continue;
      int32_t length = 1 + (sparse ? doc / 4 : doc) % width;
      lengths[(size_t)doc] = length;
      std::string text;
      for (int32_t n = 0; n < length; n++) text += "word ";
      field.add(doc, text);
    }
    index.flush();
    index.initReader();
    auto& postings = index.reader->segments()[0].postingsReader();
    const auto& info = readFieldInfo(index, "body_w");
    ASSERT_TRUE(info.norms());
    ASSERT_EQ(layout, info.norms()->mode);
    NormsReader norms(postings, info);
    EXPECT_EQ(!sparse, norms.isByDoc());
    for (int32_t doc = 0; doc < maxDoc; doc += 64) {
      for (uint64_t mask : {0ULL, ~0ULL, 0xAAAAAAAAAAAAAAAAULL, 0x81018001000100C0ULL, 1ULL, 2ULL, 1ULL << 63}) {
        int32_t expected = 256;
        for (int32_t bit = 0; bit < 64 && doc + bit < maxDoc; bit++) {
          if (!(mask & (1ULL << bit))) continue;
          int32_t length = lengths[(size_t)(doc + bit)];
          if (length || !sparse) expected = std::min(expected, (int32_t)SmallFloat::intToByte4(length));
        }
        EXPECT_EQ(expected, norms.minimum(doc, mask)) << "doc=" << doc << " mask=" << mask;
      }
    }
  }
}

TEST_F(NormsFormatTest, denseFieldUsesFlatNoBitset) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  f.add(0, "needle a");
  f.add(1, "needle needle a");
  f.add(2, "a needle");
  f.add(3, "needle");
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(4, postingsReader.maxDoc());
  EXPECT_EQ(4, info.docsWithField);
  ASSERT_TRUE(info.norms());
  EXPECT_EQ(Mode::FLAT, info.norms()->mode);
  EXPECT_EQ(4, info.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_FALSE(info.docsBitmap());
  auto raw = postingsReader.core().slice(info.normsValues(postingsReader.maxDoc()), PartKind::NORMS);
  const uint8_t expected[] = {2, 3, 2, 1};
  EXPECT_TRUE(std::ranges::equal(expected, raw));

  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isFlat());
  EXPECT_TRUE(reader.docsReader().allRows());
  const std::vector<NormDoc> norms = {{0, 2}, {1, 3}, {2, 2}, {3, 1}};
  assertNormDocs(postingsReader, info, norms);

  const std::vector<ScoreHit> hits = {{0, 1, 2}, {1, 2, 3}, {2, 1, 2}, {3, 1, 1}};
  assertTermScores(testIndex, "body_w", "needle", hits);
}

TEST_F(NormsFormatTest, partialPackedStoresPresenceButReadsByDoc) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  f.add(0, "needle");
  f.add(2, "needle needle filler");
  f.add(4, "filler filler");
  f.add(6, "needle filler filler filler");
  f.add(9, "needle filler");
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(10, postingsReader.maxDoc());
  EXPECT_EQ(5, info.docsWithField);
  ASSERT_TRUE(info.norms());
  // Norm bytes 1..4 plus 0 for the docs without the field: frame of
  // reference at 4 bits, one code per docid.
  EXPECT_EQ(Mode::PACKED, info.norms()->mode);
  EXPECT_EQ(4 + 5, info.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_TRUE(info.docsBitmap());

  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isPackedByDoc());
  EXPECT_TRUE(reader.isByDoc());
  EXPECT_NE(nullptr, reader.docsReader().bitset());
  EXPECT_EQ(0, (int)reader.byDocValue(1));
  const std::vector<NormDoc> norms = {{0, 1}, {2, 3}, {4, 2}, {6, 4}, {9, 2}};
  assertNormDocs(postingsReader, info, norms);

  const std::vector<ScoreHit> hits = {{0, 1, 1}, {2, 2, 3}, {6, 1, 4}, {9, 1, 2}};
  assertTermScores(testIndex, "body_w", "needle", hits);
}

TEST_F(NormsFormatTest, sparseFieldUsesBitsetRankOrdinal) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  f.add(1, "needle filler");
  f.add(4, "needle needle filler filler");
  f.add(7, "filler");
  f.add(9, "needle filler filler");
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(10, postingsReader.maxDoc());
  EXPECT_EQ(4, info.docsWithField);
  ASSERT_TRUE(info.norms());
  EXPECT_EQ(Mode::SPARSE, info.norms()->mode);
  EXPECT_EQ(4, info.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_TRUE(info.docsBitmap());

  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isSparse());
  EXPECT_NE(nullptr, reader.docsReader().bitset());
  const std::vector<NormDoc> norms = {{1, 2}, {4, 4}, {7, 1}, {9, 3}};
  assertNormDocs(postingsReader, info, norms);

  const std::vector<ScoreHit> hits = {{1, 1, 2}, {4, 2, 4}, {9, 1, 3}};
  assertTermScores(testIndex, "body_w", "needle", hits);
}

TEST_F(NormsFormatTest, sparseHighDocidsStayOrdinalSized) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  f.add(90000, "needle filler");
  f.add(95000, "needle needle filler filler");
  f.add(99000, "filler");
  f.add(99999, "needle filler filler");
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(100000, postingsReader.maxDoc());
  EXPECT_EQ(4, info.docsWithField);
  ASSERT_TRUE(info.norms());
  EXPECT_EQ(Mode::SPARSE, info.norms()->mode);
  EXPECT_EQ(4, info.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_LT(info.normsValues(postingsReader.maxDoc()).bytes * 1000, postingsReader.maxDoc());
  EXPECT_TRUE(info.docsBitmap());

  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isSparse());
  EXPECT_NE(nullptr, reader.docsReader().bitset());
  const std::vector<NormDoc> norms = {
      {90000, 2}, {95000, 4}, {99000, 1}, {99999, 3}};
  assertNormDocs(postingsReader, info, norms);

  const std::vector<ScoreHit> hits = {
      {90000, 1, 2}, {95000, 2, 4}, {99999, 1, 3}};
  assertTermScores(testIndex, "body_w", "needle", hits);
}

TEST_F(NormsFormatTest, multiFieldNormsStayIndependent) {
  TestIndex testIndex;
  TestField title(testIndex, "title_w");
  TestField body(testIndex, "body_w");
  title.startIndexing();
  body.startIndexing();
  for (int32_t doc = 0; doc < 6; doc++) {
    title.add(doc, doc == 3 ? "needle title title" : "needle title");
    if (doc == 0) {
      body.add(doc, "needle body body");
    } else if (doc == 5) {
      body.add(doc, "needle body");
    }
  }
  testIndex.flush();
  testIndex.initReader();

  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(6, postingsReader.maxDoc());

  const auto& titleInfo = readFieldInfo(testIndex, "title_w");
  EXPECT_EQ(6, titleInfo.docsWithField);
  ASSERT_TRUE(titleInfo.norms());
  // Two lengths: frame of reference at 1 bit.
  EXPECT_EQ(Mode::PACKED, titleInfo.norms()->mode);
  EXPECT_EQ(4 + 1, titleInfo.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_FALSE(titleInfo.docsBitmap());
  const std::vector<NormDoc> titleNorms = {
      {0, 2}, {1, 2}, {2, 2}, {3, 3}, {4, 2}, {5, 2}};
  assertNormDocs(postingsReader, titleInfo, titleNorms);

  const auto& bodyInfo = readFieldInfo(testIndex, "body_w");
  EXPECT_EQ(2, bodyInfo.docsWithField);
  ASSERT_TRUE(bodyInfo.norms());
  EXPECT_EQ(Mode::SPARSE, bodyInfo.norms()->mode);
  EXPECT_EQ(2, bodyInfo.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_TRUE(bodyInfo.docsBitmap());
  const std::vector<NormDoc> bodyNorms = {{0, 3}, {5, 2}};
  assertNormDocs(postingsReader, bodyInfo, bodyNorms);

  const std::vector<ScoreHit> titleHits = {
      {0, 1, 2}, {1, 1, 2}, {2, 1, 2}, {3, 1, 3}, {4, 1, 2}, {5, 1, 2}};
  assertTermScores(testIndex, "title_w", "needle", titleHits);
  const std::vector<ScoreHit> bodyHits = {{0, 1, 3}, {5, 1, 2}};
  assertTermScores(testIndex, "body_w", "needle", bodyHits);
}

TEST_F(NormsFormatTest, constantFieldStoresOneByte) {
  TestIndex testIndex;
  TestField body(testIndex, "body_w");
  TestField tag(testIndex, "tag_w");
  body.startIndexing();
  tag.startIndexing();
  for (int32_t doc = 0; doc < 8; doc++) {
    body.add(doc, doc % 3 == 0 ? "needle filler" : "filler filler");
    if (doc == 3 || doc == 7) tag.add(doc, "needle");
  }
  testIndex.flush();
  testIndex.initReader();
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();

  const auto& bodyInfo = readFieldInfo(testIndex, "body_w");
  EXPECT_EQ(Mode::CONSTANT, bodyInfo.norms()->mode);
  EXPECT_EQ(1, bodyInfo.normsValues(postingsReader.maxDoc()).bytes);
  NormsReader bodyReader(postingsReader, bodyInfo);
  EXPECT_TRUE(bodyReader.isConstant());
  EXPECT_TRUE(bodyReader.isByDoc());
  const std::vector<NormDoc> bodyNorms = {
      {0, 2}, {1, 2}, {2, 2}, {3, 2}, {4, 2}, {5, 2}, {6, 2}, {7, 2}};
  assertNormDocs(postingsReader, bodyInfo, bodyNorms);
  const std::vector<ScoreHit> bodyHits = {{0, 1, 2}, {3, 1, 2}, {6, 1, 2}};
  assertTermScores(testIndex, "body_w", "needle", bodyHits);

  // A sparse constant field keeps its presence set but still one norm byte.
  const auto& tagInfo = readFieldInfo(testIndex, "tag_w");
  EXPECT_EQ(Mode::CONSTANT, tagInfo.norms()->mode);
  EXPECT_EQ(1, tagInfo.normsValues(postingsReader.maxDoc()).bytes);
  EXPECT_TRUE(tagInfo.docsBitmap());
  const std::vector<NormDoc> tagNorms = {{3, 1}, {7, 1}};
  assertNormDocs(postingsReader, tagInfo, tagNorms);
  const std::vector<ScoreHit> tagHits = {{3, 1, 1}, {7, 1, 1}};
  assertTermScores(testIndex, "tag_w", "needle", tagHits);
}

TEST_F(NormsFormatTest, sparseWideRangePacksDictionaryByRank) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  const int32_t lengths[] = {1, 2, 60};
  std::vector<NormDoc> norms;
  std::vector<ScoreHit> hits;
  for (int32_t i = 0; i < 20; i++) {
    int32_t doc = i * 50;
    int32_t length = lengths[i % 3];
    f.add(doc, textOfLength(length));
    norms.push_back({doc, length});
    hits.push_back({doc, 1, length});
  }
  f.add(999, "filler");
  norms.push_back({999, 1});
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(1000, postingsReader.maxDoc());
  // Three distinct bytes too far apart for frame of reference: a 3-entry
  // dictionary at 2 bits, one code per doc with the field.
  EXPECT_EQ(Mode::PACKED, info.norms()->mode);
  EXPECT_EQ(3 + 3 + 6, info.normsValues(postingsReader.maxDoc()).bytes);
  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isPacked());
  EXPECT_FALSE(reader.isByDoc());
  EXPECT_TRUE(reader.docsReader().bitset() != nullptr);
  assertNormDocs(postingsReader, info, norms);
  assertTermScores(testIndex, "body_w", "needle", hits);
}

TEST_F(NormsFormatTest, manyDistinctNormsStayRawFlat) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  f.startIndexing();
  std::vector<NormDoc> norms;
  std::vector<ScoreHit> hits;
  for (int32_t length = 1; length <= 20; length++) {
    int32_t doc = (length - 1) * 2;
    f.add(doc, textOfLength(length));
    norms.push_back({doc, length});
    hits.push_back({doc, 1, length});
  }
  testIndex.flush();
  testIndex.initReader();

  const auto& info = readFieldInfo(testIndex, "body_w");
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  ASSERT_EQ(39, postingsReader.maxDoc());
  // 20 distinct bytes need more than 4 bits, so the bytes stay raw.
  EXPECT_EQ(Mode::FLAT, info.norms()->mode);
  EXPECT_EQ(39, info.normsValues(postingsReader.maxDoc()).bytes);
  NormsReader reader(postingsReader, info);
  EXPECT_TRUE(reader.isFlat());
  EXPECT_TRUE(reader.docsReader().bitset() != nullptr);
  EXPECT_EQ(0, (int)reader.value(1));
  assertNormDocs(postingsReader, info, norms);
  assertTermScores(testIndex, "body_w", "needle", hits);
}

// Each layout is chosen again at merge, from the live docs only.
TEST_F(NormsFormatTest, mergeRechoosesLayoutAfterDeletes) {
  CollectionHelper helper("main");
  helper.getIndexWriter()->setMergeFactor(100);
  std::vector<int32_t> constant(30, 3);
  std::vector<int32_t> cycling;
  for (int32_t i = 0; i < 32; i++) cycling.push_back(1 + i % 4);
  addSegment(helper, "c", constant);
  addSegment(helper, "p", cycling);
  EXPECT_EQ((std::vector<Mode>{Mode::CONSTANT, Mode::PACKED}),
            segmentNormsFormats(helper));
  EXPECT_EQ(62u, checkScoresFollowLengths(helper));

  forceMerge(helper);
  EXPECT_EQ((std::vector<Mode>{Mode::PACKED}), segmentNormsFormats(helper));
  EXPECT_EQ(62u, checkScoresFollowLengths(helper));

  // Delete every doc whose length is not 3; the merged output is constant.
  std::vector<std::string> deletes;
  for (size_t i = 0; i < cycling.size(); i++) {
    if (cycling[i] != 3) deletes.push_back("p" + std::to_string(i) + "-" + std::to_string(cycling[i]));
  }
  ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  addSegment(helper, "k", std::vector<int32_t>(4, 3));
  forceMerge(helper);
  EXPECT_EQ((std::vector<Mode>{Mode::CONSTANT}), segmentNormsFormats(helper));
  EXPECT_EQ(42u, checkScoresFollowLengths(helper));

  // A segment with many distinct lengths stays raw and merges back to raw.
  std::vector<int32_t> distinct;
  for (int32_t length = 1; length <= 20; length++) distinct.push_back(length);
  addSegment(helper, "f", distinct);
  EXPECT_EQ((std::vector<Mode>{Mode::FLAT, Mode::CONSTANT}),
            segmentNormsFormats(helper));
  EXPECT_EQ(62u, checkScoresFollowLengths(helper));
  forceMerge(helper);
  EXPECT_EQ((std::vector<Mode>{Mode::FLAT}), segmentNormsFormats(helper));
  EXPECT_EQ(62u, checkScoresFollowLengths(helper));
}

namespace {

using Scores = std::map<std::string, float>;

// id -> score for every hit of query.
Scores scoresById(CollectionHelper& helper, std::string_view collection, const api::Query& query) {
  auto req = localReq(helper.getSearchEngine());
  req->collection(collection).topDocs("q").rawQuery() = query;
  req->collection(collection).topDocs("q").getScores().fields({"id"}).limit(-1);
  req->execute(false);
  EXPECT_TRUE(req->ok()) << req->errorMsg();
  Scores out;
  const auto* docs = req->docList("q");
  if (docs == nullptr || docs->row_count == 0) return out;
  const auto& ids = std::get<api::ColStr>(docs->columns.find("id")->kind).v;
  const auto& scores = std::get<api::ColFloat>(docs->columns.find("_score_")->kind).v;
  for (size_t i = 0; i < ids.size(); i++) out[std::string(ids[i])] = scores[i];
  return out;
}

// The field's norms format in each segment, in segment order.
std::vector<Mode> fieldNormsFormats(CollectionHelper& helper, std::string_view field) {
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  std::vector<Mode> formats;
  for (auto& segment : reader->segments()) {
    auto* info = segment.postingsReader().fieldInfo(field);
    EXPECT_TRUE(info != nullptr && info->norms());
    if (info != nullptr && info->norms()) formats.push_back(info->norms()->mode);
  }
  return formats;
}

// Runs scenario once with the raw FLAT/SPARSE layouts forced and once with
// the layouts the writer picks; returns {raw, chosen} score lists.
template <typename Scenario>
std::pair<std::vector<Scores>, std::vector<Scores>> rawAndChosen(Scenario scenario) {
  auto restore = scope_guard([] { NormsWriter::rawLayoutsForTests = false; });
  std::vector<Scores> raw, chosen;
  for (bool forceRaw : {true, false}) {
    NormsWriter::rawLayoutsForTests = forceRaw;
    std::string_view name = forceRaw ? "raw" : "chosen";
    auto drop = scope_guard([name] { LuxirTest::luxirNode->deleteCollection(name); });
    CollectionHelper helper(name);
    scenario(helper, name, forceRaw ? raw : chosen);
  }
  return {std::move(raw), std::move(chosen)};
}

void expectSameScores(const std::vector<Scores>& raw, const std::vector<Scores>& chosen) {
  ASSERT_EQ(raw.size(), chosen.size());
  for (size_t i = 0; i < raw.size(); i++) {
    EXPECT_FALSE(raw[i].empty()) << "query " << i;
    EXPECT_EQ(raw[i].size(), chosen[i].size()) << "query " << i;
    int32_t reported = 0;
    for (const auto& [id, score] : raw[i]) {
      auto found = chosen[i].find(id);
      float other = found == chosen[i].end() ? -1.0f : found->second;
      if (other != score && reported++ < 5) {
        ADD_FAILURE() << std::format("query {} id {}: raw {} chosen {}", i, id, score, other);
      }
    }
  }
}

// 64 docs in one segment: title_w on 3 of every 4 docs with 3 lengths
// (docid-addressed PACKED with gaps), body_w on every doc with one length
// (CONSTANT, no bitset), tag_w on 1 of every 8 docs with one length (CONSTANT
// with a bitset, rank addressed).
void indexMixedLayouts(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder request;
  for (int32_t i = 0; i < 64; i++) {
    auto doc = flatdoc("id", "d" + std::to_string(i), "body_w", "needle filler filler");
    if (i % 4 != 3) appendFlat(doc, "title_w", textOfLength(1 + i % 3));
    if (i % 8 == 0) appendFlat(doc, "tag_w", "needle");
    request.add(std::move(doc));
  }
  request.commit();
  ASSERT_TRUE(helper.submit(request).success);
}

class NormsLayoutScoresTest : public LuxirTest {
public:
  google::protobuf::Arena protoArena;
  ArenaResource mr{&protoArena};
};

} // namespace

// Docid-addressed PACKED decodes a doc without the field to 0, like FLAT, so
// combined-field scoring reads it by docid; scores match the raw layouts.
TEST_F(NormsLayoutScoresTest, combinedFieldMatchesRawLayouts) {
  auto& pairThreshold = CombinedFieldQuery::pairTableMinEvaluationsForTests;
  auto restore = scope_guard([&pairThreshold, saved = pairThreshold] { pairThreshold = saved; });
  auto [raw, chosen] = rawAndChosen([&](CollectionHelper& helper, std::string_view name, std::vector<Scores>& out) {
    indexMixedLayouts(helper);
    if (!NormsWriter::rawLayoutsForTests) {
      EXPECT_EQ(std::vector<Mode>{Mode::PACKED}, fieldNormsFormats(helper, "title_w"));
      EXPECT_EQ(std::vector<Mode>{Mode::CONSTANT}, fieldNormsFormats(helper, "body_w"));
      EXPECT_EQ(std::vector<Mode>{Mode::CONSTANT}, fieldNormsFormats(helper, "tag_w"));
    }
    for (int64_t threshold : {std::numeric_limits<int64_t>::max(), (int64_t)0}) {
      pairThreshold = threshold;
      out.push_back(scoresById(helper, name, qb::multiMatch(mr, "needle", {{"title_w", 2.0f}, {"body_w", {}}})));
      out.push_back(scoresById(helper, name, qb::multiMatch(mr, "needle", {{"tag_w", 3.0f}, {"title_w", {}}})));
    }
    out.push_back(scoresById(
        helper, name, qb::multiMatch(mr, "needle", {{"title_w", 2.0f}, {"body_w", {}}, {"tag_w", 0.5f}})));
  });
  expectSameScores(raw, chosen);
}

TEST_F(NormsLayoutScoresTest, phraseMatchesRawLayouts) {
  auto [raw, chosen] = rawAndChosen([&](CollectionHelper& helper, std::string_view name, std::vector<Scores>& out) {
    indexMixedLayouts(helper);
    out.push_back(scoresById(helper, name, qb::phraseText(mr, "title_w", "needle filler")));
    out.push_back(scoresById(helper, name, qb::phraseText(mr, "body_w", "needle filler")));
  });
  expectSameScores(raw, chosen);
}

// Rank-addressed CONSTANT and PACKED segments merge with a SPARSE one and
// with deletes; every step scores like the raw layouts.
TEST_F(NormsLayoutScoresTest, rankAddressedMergesWithDeletesMatchRawLayouts) {
  std::vector<std::vector<Mode>> formats;
  auto [raw, chosen] = rawAndChosen([&](CollectionHelper& helper, std::string_view name, std::vector<Scores>& out) {
    helper.getIndexWriter()->setMergeFactor(100);
    // body_w on 1 of every 5 docs, so its norms are addressed by rank.
    auto addSparseSegment = [&](std::string_view prefix, std::span<const int32_t> lengths) {
      CollectionHelper::UpdateBuilder request;
      for (size_t i = 0; i < lengths.size() * 5; i++) {
        auto doc = flatdoc("id", std::string(prefix) + std::to_string(i), "other_w", "needle other");
        if (i % 5 == 0) appendFlat(doc, "body_w", textOfLength(lengths[i / 5]));
        request.add(std::move(doc));
      }
      request.commit();
      ASSERT_TRUE(helper.submit(request).success);
    };
    auto query = [&] {
      out.push_back(scoresById(helper, name, qb::multiMatch(mr, "needle", {{"body_w", 2.0f}, {"other_w", {}}})));
      out.push_back(scoresById(helper, name, qb::phraseText(mr, "body_w", "needle filler")));
      out.push_back(scoresById(helper, name, qb::multiMatch(mr, "needle", {{"body_w", {}}})));
    };
    std::vector<int32_t> constant(20, 2), packed, distinct;
    for (int32_t i = 0; i < 24; i++) packed.push_back(i % 3 == 0 ? 60 : 1 + i % 3);
    for (int32_t length = 1; length <= 20; length++) distinct.push_back(length);
    addSparseSegment("c", constant);
    addSparseSegment("p", packed);
    addSparseSegment("s", distinct);
    formats.push_back(fieldNormsFormats(helper, "body_w"));
    query();

    // Deletes in every segment, then one merged segment.
    std::vector<std::string> deletes = {"c0", "c5", "p10", "p15", "s0", "s95"};
    ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    query();
    forceMerge(helper);
    formats.push_back(fieldNormsFormats(helper, "body_w"));
    query();

    // Deleting every doc of the distinct segment leaves CONSTANT and PACKED
    // values; then only the constant ones.
    deletes.clear();
    for (int32_t i = 0; i < 100; i++) deletes.push_back("s" + std::to_string(i));
    ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    addSparseSegment("k", std::vector<int32_t>(4, 2));
    forceMerge(helper);
    formats.push_back(fieldNormsFormats(helper, "body_w"));
    query();
    deletes.clear();
    for (int32_t i = 0; i < 120; i++) deletes.push_back("p" + std::to_string(i));
    ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
    forceMerge(helper);
    formats.push_back(fieldNormsFormats(helper, "body_w"));
    query();
  });
  expectSameScores(raw, chosen);
  ASSERT_EQ(8u, formats.size());
  using F = std::vector<Mode>;
  EXPECT_EQ((F{Mode::SPARSE, Mode::SPARSE, Mode::SPARSE}), formats[0]);
  EXPECT_EQ((F{Mode::SPARSE}), formats[1]);
  EXPECT_EQ((F{Mode::SPARSE}), formats[2]);
  EXPECT_EQ((F{Mode::SPARSE}), formats[3]);
  EXPECT_EQ((F{Mode::CONSTANT, Mode::PACKED, Mode::SPARSE}),
            formats[4]);
  EXPECT_EQ((F{Mode::SPARSE}), formats[5]);
  EXPECT_EQ((F{Mode::PACKED}), formats[6]);
  EXPECT_EQ((F{Mode::CONSTANT}), formats[7]);
}


TEST_F(NormsFormatTest, corruptPackedNormsAreRejected) {
  TestIndex testIndex;
  TestField f(testIndex, "body_w");
  TestField dense(testIndex, "title_w");
  f.startIndexing();
  dense.startIndexing();
  for (int32_t doc = 0; doc < 19; doc++) {
    if (doc % 2 == 0) f.add(doc, textOfLength(1 + doc / 2 % 4));
    dense.add(doc, textOfLength(1 + doc % 2));
  }
  testIndex.flush();
  testIndex.initReader();
  auto& postingsReader = testIndex.reader->segments()[0].postingsReader();
  const auto& info = readFieldInfo(testIndex, "body_w");
  ASSERT_TRUE(info.norms());
  ASSERT_EQ(Mode::PACKED, info.norms()->mode);
  int32_t maxDoc = postingsReader.maxDoc();
  auto& core = postingsReader.core();
  auto files = segmentFileSizes(testIndex.dir, core.id(), core.epoch());

  // Re-encodes the field with mutated norms and opens them.
  auto open = [&](auto mutate) {
    EncodedFieldRecord record(info, maxDoc);
    mutate(record.field.norms);
    RAMFile encoded("");
    OutputStream out(&encoded);
    FieldRecordCodec::encode(out, record.field, maxDoc);
    out.close();
    std::vector<char> bytes(encoded.size());
    encoded.copyTo(bytes.data());
    auto decoded = FieldRecordCodec::decode(bytes, maxDoc, files, -1);
    NormsReader reader(postingsReader, *decoded);
    return reader.isPackedByDoc();
  };
  auto expectRejected = [&](auto mutate, std::string_view reason) {
    try {
      open(mutate);
      ADD_FAILURE() << "Expected corruption: " << reason;
    } catch (const std::exception& e) {
      EXPECT_TRUE(std::string_view(e.what()).contains(reason)) << e.what();
    }
  };
  EXPECT_TRUE(open([](field_parts::Norms&) {}));
  expectRejected([](field_parts::Norms& norms) { norms.packedBytes--; }, "packed norms size");
  expectRejected([](field_parts::Norms& norms) { norms.packedBytes++; }, "packed norms size");
  // The catalog checks this one, on encode as on decode.
  expectRejected([](field_parts::Norms& norms) { norms.packedBytes = NormsLayout::PACKED_HEADER_BYTES; },
                 "packed norms shorter than their header");
  // Starting one byte in reads the addressing byte (0) as the bit width.
  expectRejected([](field_parts::Norms& norms) {
    norms.location = seg_location(norms.location.filenum(), norms.location.offset() + 1);
    norms.packedBytes--;
  }, "packed norms header");

  // Header bytes patched in a copy of the segment files.
  auto openPatched = [&](std::string_view field, size_t at, char value) {
    const auto& patchedInfo = readFieldInfo(testIndex, field);
    auto location = patchedInfo.norms()->location;
    auto normsFile = Postings::getIndexFileName(core.segmentName(), location.filenum());
    RAMDir copy;
    std::vector<Directory::FileInfo> names;
    testIndex.dir.listFiles(names);
    for (const auto& name : names) {
      auto source = testIndex.dir.openFile(name.name);
      OperationReadScope reads;
      auto held = reads.scope.pin(ReadPart(*source, 0, source->size(), PartKind::CONTROL).whole());
      std::string bytes{std::string_view(held)};
      if (name.name == normsFile) bytes[location.offset() + at] = value;
      auto file = copy.createFile(name.name);
      OutputStream out(file.get());
      out.write(bytes.data(), bytes.size());
      out.close();
      copy.finishFile(*file);
    }
    SegmentCore patched(copy, core.id(), core.epoch());
    NormsReader reader(patched.rootReader(), *patched.rootReader().fieldInfo(field));
  };
  auto expectPatchRejected = [&](std::string_view field, size_t at, char value, std::string_view reason) {
    try {
      openPatched(field, at, value);
      ADD_FAILURE() << "Expected corruption: " << reason;
    } catch (const std::exception& e) {
      EXPECT_TRUE(std::string_view(e.what()).contains(reason)) << e.what();
    }
  };
  ASSERT_EQ(Mode::PACKED, readFieldInfo(testIndex, "title_w").norms()->mode);
  EXPECT_NO_THROW(openPatched("body_w", 0, 4));  // the bit width it has
  expectPatchRejected("body_w", 0, 3, "packed norms header");   // bit width
  expectPatchRejected("body_w", 1, 2, "packed norms header");   // addressing
  expectPatchRejected("body_w", 2, 17, "packed norms header");  // table longer than 2^bits
  // title_w has every doc, so no bitmap to rank by.
  expectPatchRejected("title_w", 1, (char)NormsLayout::BY_RANK,
                      "rank-addressed packed norms require a docs bitmap");
}
