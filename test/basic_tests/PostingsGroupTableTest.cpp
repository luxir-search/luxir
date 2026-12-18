// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/util/luxir_util.h"
#include "test/LuxirTest.h"
#include "test/TestUtils.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/query/TermQuery.h"

using namespace luxir;
using namespace luxir::test;

namespace {

class PostingsGroupTableTest : public LuxirTest {
protected:
  RAMDir dir;
  MemPool pool;
  // Real writer and segment reader, with an arithmetic posting model.
  void writeTerms(FieldType::flag_type flags, const std::vector<int32_t>& sizes, int32_t docStep = 3) {
    int32_t maxDoc = sizes.back() * docStep;
    std::vector<uint8_t> norms((size_t) maxDoc);
    for (int32_t d = 0; d < maxDoc; d++) {
      int32_t group = d / (docStep * 4096);
      int32_t base = 1 + group % 16;
      norms[(size_t) d] = (uint8_t) (base + ((d / docStep) % 3) * 20);
    }
    PostingsWriter postings(dir, 0, 1, maxDoc);
    {
      TextWriter writer(postings);
      auto& field = postings.addField(SpaceOrdinal::ROOT, "f");
      field.header.type = FieldType::TEXT;
      field.header.flags = flags;
      writer.startField(field.space, field);
      writer.setNorms(TextNormsView(norms, nullptr));
      for (int32_t n : sizes) {
        TermRef term(pool, std::format("t{:08}", n));
        writer.startTerm(term);
        for (int32_t i = 0; i < n; i++) {
          int32_t doc = i * docStep;
          int32_t tf = 1 + i % 3;
          if (FieldType::hasPositions(flags)) {
            writer.startDoc(doc);
            for (int32_t j = 0; j < tf; j++) writer.addPositionDelta(j == 0 ? 2 + i % 17 : 1);
            writer.endDoc(doc, tf);
          } else {
            writer.addDoc(doc, tf);
          }
        }
        writer.endTerm(term);
      }
      field.setPostings(writer.endField());
      writeTextFieldPresence(postings, field, std::views::iota(0, sizes.back())
          | std::views::transform([docStep](int32_t doc) { return doc * docStep; }), norms);
    }
    writeUnversionedRuns(postings);
    postings.finish();
  }

  static int32_t expected(int32_t target, int32_t count) {
    int32_t ord = (target + 2) / 3;
    return ord < count ? ord * 3 : DocsEnumMeta::END;
  }

  template <typename Cursor>
  void sweep(TermsEnum& terms, int32_t count, int32_t stride) {
    Cursor docs(terms);
    for (int32_t target = 0; target <= 3 * count; target += stride) {
      int32_t want = expected(target, count);
      int32_t got = docs.advance(target);
      ASSERT_EQ(want, got) << target << " stride=" << stride;
      if (got == DocsEnumMeta::END) return;
      target = std::max(target, got);
    }
    EXPECT_EQ(DocsEnumMeta::END, docs.advance(3 * count));
  }
};

TEST_F(PostingsGroupTableTest, boundariesAndAdvanceSweeps) {
  std::vector<int32_t> sizes;
  for (int32_t groups : {1, 2, 63, 64, 65}) {
    for (int32_t last : {77, 128, 205, 4096}) sizes.push_back((groups - 1) * 4096 + last);
  }
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    dir = RAMDir();
    writeTerms(flags, sizes);
    SegmentCore core(dir, 0, 1);
    TermsEnum terms(pool, core.rootReader(), *core.rootReader().fieldInfo("f"));
    for (int32_t count : sizes) {
      SCOPED_TRACE(std::format("flags={} count={}", flags, count));
      ASSERT_TRUE(terms.seek(std::format("t{:08}", count)));
      auto state = terms.postingsState();
      DocsOnlyEnum meta(state);
      EXPECT_EQ(count >= 128, meta.hasGroupTable());
      int32_t groups = PostingsGroupTable::groupCount(count);
      uint32_t frontierBytes = groups != 0 && state.hasFreqs
          ? PostingsGroupTable::frontierEnd(state.docIS.ptr(state.docsEnd))
          : 0;
      int64_t metadataBytes = terms.groupMetadataBytes();
      EXPECT_EQ((int64_t) groups * PostingsGroupTable::entryBytes(state.hasFreqs, state.hasPositions)
          + frontierBytes, metadataBytes);
      for (int32_t g = 0; g < groups; g++) {
        auto header = meta.groupImpactHeader(g);
        EXPECT_EQ((std::min((g + 1) * 4096, count) - 1) * 3, header.lastDoc);
        EXPECT_EQ(g == 0 ? 0 : (g * 4096 - 1) * 3, header.baseLastDoc);
        EXPECT_LT(header.groupOffset, state.docsEnd - state.docsStart - metadataBytes);
      }
      for (int32_t stride : {127, 4096 * 3 + 17, 17 * 4096 * 3 + 1}) {
        DocsOnlyEnum docs(state), linear(state);
        for (int32_t target = 0; target < count * 3 + stride; target += stride) {
          while (linear.docId() < target) linear.nextDoc();
          ASSERT_EQ(linear.docId(), docs.advance(target));
          if (docs.docId() == DocsEnumMeta::END) break;
        }
      }
      sweep<DocsFreqEnum>(terms, count, 4096 * 3 + 17);
    }
  }
}

TEST_F(PostingsGroupTableTest, sequentialIgnoresTableAndFrontiers) {
  constexpr int32_t count = 2 * 4096 + 77;
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    dir = RAMDir();
    writeTerms(flags, {count});
    SegmentCore core(dir, 0, 1);
    TermsEnum terms(pool, core.rootReader(), *core.rootReader().fieldInfo("f"));
    ASSERT_TRUE(terms.seek(std::format("t{:08}", count)));
    auto state = terms.postingsState();
    std::vector<char> bytes(state.docIS.ptr(state.docsStart), state.docIS.ptr(state.docsEnd));
    std::fill(bytes.end() - terms.groupMetadataBytes(), bytes.end(), (char) 0xff);
    state.docsStart = 0;
    state.docsEnd = (int64_t) bytes.size();
    state.docIS = InputStream(bytes.data(), bytes.data() + bytes.size());
    DocsFreqEnum docs(state);
    for (int32_t i = 0; i < count; i++) {
      ASSERT_EQ(i * 3, docs.nextDoc());
      ASSERT_EQ(state.hasFreqs ? 1 + i % 3 : 1, docs.termFreq());
    }
    EXPECT_EQ(DocsEnumMeta::END, docs.nextDoc());
  }
}

TEST_F(PostingsGroupTableTest, positionsAfterGroupSeeks) {
  constexpr int32_t count = 65 * 4096 + 77;
  constexpr auto positionsFlags = FieldType::INDEX_DOCS_FREQS_POSITIONS;
  for (auto flags : {positionsFlags, positionsFlags | FieldType::OMIT_NORMS}) {
    SCOPED_TRACE(flags);
    dir = RAMDir();
    writeTerms(flags, {count});
    SegmentCore core(dir, 0, 1);
    TermsEnum terms(pool, core.rootReader(), *core.rootReader().fieldInfo("f"));
    ASSERT_TRUE(terms.seek(std::format("t{:08}", count)));
    DocsPosEnum docs(terms);
    PosEnum positions(docs);
    for (int32_t target : {7, 4096 * 3, 4096 * 3 + 1001, 32 * 4096 * 3 + 7, 64 * 4096 * 3 + 101, (count - 3) * 3}) {
      ASSERT_EQ(expected(target, count), docs.advance(target));
      for (int32_t i = 0; i < 2; i++) {
        int32_t ordinal = docs.docId() / 3;
        ASSERT_EQ(1 + ordinal % 3, docs.termFreq());
        positions.startPositions();
        int32_t n = ordinal + 1;
        EXPECT_EQ(6LL * (n / 3) + (n % 3) * (n % 3 + 1) / 2,
                  docs.cumulativeTermFreqForTests());
        for (int32_t j = 0; j < docs.termFreq(); j++) EXPECT_EQ(1 + ordinal % 17 + j, positions.nextPosition());
        docs.nextDoc();
      }
    }
    EXPECT_EQ(DocsEnumMeta::END, docs.advance(DocsEnumMeta::END));
  }
}

TEST_F(PostingsGroupTableTest, tableOffsetsStayInTerm) {
  constexpr int32_t count = 65 * 4096 + 77;
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    dir = RAMDir();
    writeTerms(flags, {count});
    SegmentCore core(dir, 0, 1);
    TermsEnum terms(pool, core.rootReader(), *core.rootReader().fieldInfo("f"));
    ASSERT_TRUE(terms.seek(std::format("t{:08}", count)));
    auto original = terms.postingsState();
    int32_t width = PostingsGroupTable::entryBytes(original.hasFreqs, original.hasPositions);
    int32_t groups = PostingsGroupTable::groupCount(count);
    for (int32_t group : {0, 1, 64, 65}) {
      auto state = original;
      std::vector<char> bytes(state.docIS.ptr(state.docsStart), state.docIS.ptr(state.docsEnd));
      char* entries = bytes.data() + bytes.size() - (int64_t) groups * width;
      std::fill_n(entries + group * width + 4, 5, (char) 0xff);
      state.docsStart = 0; state.docsEnd = (int64_t) bytes.size();
      state.docIS = InputStream(bytes.data(), bytes.data() + bytes.size());
      EXPECT_THROW({ DocsOnlyEnum docs(state); docs.groupImpactHeader(group); }, SegmentCorruptError);
      if (group != 0) {
        EXPECT_THROW({ DocsOnlyEnum docs(state); docs.advance(group * 4096 * 3); }, SegmentCorruptError);
        EXPECT_THROW({ DocsFreqEnum docs(state); docs.advance(group * 4096 * 3); }, SegmentCorruptError);
        if (state.hasPositions) {
          DocsPosEnum docs(state);
          PosEnum positions(docs);
          EXPECT_THROW(docs.advance(group * 4096 * 3), SegmentCorruptError);
        }
      }
    }
    if (original.hasFreqs) {
      auto state = original;
      std::vector<char> bytes(state.docIS.ptr(state.docsStart), state.docIS.ptr(state.docsEnd));
      std::fill(bytes.end() - 4, bytes.end(), (char) 0xff);
      state.docIS = InputStream(bytes.data(), bytes.data() + bytes.size());
      state.docsStart = 0;
      state.docsEnd = (int64_t) bytes.size();
      EXPECT_THROW({ DocsOnlyEnum docs(state); docs.advance(4096 * 3); }, SegmentCorruptError);
    }
  }
}

TEST_F(PostingsGroupTableTest, checkpointOffsetStaysInSelectedGroup) {
  constexpr int32_t count = 3 * 4096;
  writeTerms(FieldType::INDEX_DOCS_FREQS, {count});
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
  ASSERT_TRUE(terms.nextTerm());
  auto state = terms.postingsState();
  std::vector<char> bytes(state.docIS.ptr(state.docsStart), state.docIS.ptr(state.docsEnd));
  DocsOnlyEnum meta(state);
  int64_t second = meta.groupImpactHeader(1).groupOffset;
  int64_t third = meta.groupImpactHeader(2).groupOffset;
  char* prefix = bytes.data() + second;
  uint32_t checkpoints = (uint8_t) *prefix;
  ASSERT_GT(checkpoints, 0u);
  uint32_t badOffset = (uint32_t) (third - second) - 1 - checkpoints * 8;
  for (int32_t i = 0; i < 3; i++) prefix[1 + i] = (char) (badOffset >> (i * 8));
  state.docIS = InputStream(bytes.data(), bytes.data() + bytes.size());
  state.docsStart = 0;
  state.docsEnd = (int64_t) bytes.size();
  constexpr int32_t target = (4096 + 8 * 128) * 3;
  for (bool warm : {false, true}) {
    DocsOnlyEnum docs(state);
    DocsFreqEnum freqs(state);
    if (warm) {
      ASSERT_EQ(4096 * 3, docs.advance(4096 * 3));
      ASSERT_EQ(4096 * 3, freqs.advance(4096 * 3));
    }
    EXPECT_THROW(docs.advance(target), SegmentCorruptError);
    EXPECT_THROW(freqs.advance(target), SegmentCorruptError);
  }
}

TEST_F(PostingsGroupTableTest, sequentialEntryKeepsLocalSeekOffTable) {
  writeTerms(FieldType::INDEX_DOCS_FREQS_POSITIONS, {3 * 4096});
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
  ASSERT_TRUE(terms.nextTerm());
  SkipStatsScope stats;
  auto check = [&](auto& docs) {
    SkipStats::reset();
    for (int32_t i = 0; i <= 4096; i++) ASSERT_EQ(i * 3, docs.nextDoc());
    ASSERT_EQ(4224 * 3, docs.advance(4224 * 3));
    EXPECT_EQ(0, SkipStats::groupTableConsults);
    ASSERT_EQ(8192 * 3, docs.advance(8192 * 3));
    EXPECT_GT(SkipStats::groupTableConsults, 0);
  };
  DocsOnlyEnum docs(terms);
  DocsFreqEnum freqs(terms);
  DocsPosEnum positional(terms);
  PosEnum positions(positional);
  check(docs);
  check(freqs);
  check(positional);
}

TEST_F(PostingsGroupTableTest, sequentialEntryUsesLocalCheckpoints) {
  SkipStatsScope stats;
  for (auto [step, target] : {std::pair{1, 7168}, std::pair{3, 18432}}) {
    SCOPED_TRACE(step);
    dir = RAMDir();
    writeTerms(FieldType::INDEX_DOCS_FREQS_POSITIONS, {3 * 4096}, step);
    SegmentCore core(dir, 0, 1);
    auto& reader = core.rootReader();
    TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
    ASSERT_TRUE(terms.nextTerm());
    auto check = [&](auto& docs) {
      for (int32_t i = 0; i <= 4096; i++) ASSERT_EQ(i * step, docs.nextDoc());
      SkipStats::reset();
      ASSERT_EQ(target, docs.advance(target));
      EXPECT_EQ(0, SkipStats::groupTableConsults);
      EXPECT_EQ(1, SkipStats::l0CheckpointJumps);
      EXPECT_EQ(1, SkipStats::l0HeaderSteps);
    };
    DocsOnlyEnum docs(terms);
    DocsFreqEnum freqs(terms);
    check(docs);
    check(freqs);
  }
}

TEST_F(PostingsGroupTableTest, oversizedDictionaryRunLength) {
  writeTerms(FieldType::INDEX_DOCS_FREQS_POSITIONS, {1});
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  auto& field = *reader.fieldInfo("f");
  auto bytes = core.slice(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
  InputStream input(bytes.data(), bytes.data() + bytes.size());
  input.readPackedTerm();
  input.readVlong();
  input.readVlong();
  input.readByte();
  ASSERT_EQ(Postings::PULSED_MASK_ALL, (uint8_t) input.readByte());
  ASSERT_EQ(0u, input.readVint()); // No term suffixes.
  input.skip(1); // One term hash.
  input.readVint(); // docsSize.
  input.readVint(); // packedBlocks.
  ASSERT_EQ(0, (uint8_t) *input.ptr());
  ASSERT_LT(input.left(), 63);
  *const_cast<char*>(input.ptr()) = 126; // 63-byte run in the real RAM dictionary.
  TermsEnum terms(pool, reader, field);
  ASSERT_TRUE(terms.nextTerm());
  EXPECT_THROW(terms.docFreq(), SegmentCorruptError);
}

TEST_F(PostingsGroupTableTest, warmedGroupsTightenSuffixBounds) {
  writeTerms(FieldType::INDEX_DOCS_FREQS_POSITIONS, {3 * 4096});
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
  ASSERT_TRUE(terms.nextTerm());
  DocsFreqEnum docs(terms);
  Similarity::BM25Scorer scorer(1.0f, 1.2f, 0.75f, 1.0f, 100.0f);
  ImpactsIndex index;
  index.build(pool, docs, scorer, 1.0f);
  float third = index.maxGroupImpactInRange(2, 2);
  float first = index.maxGroupImpactInRange(0, 0);
  EXPECT_EQ(first, index.maxGroupImpactFrom(1));
  float second = index.maxGroupImpactInRange(1, 1);
  ASSERT_GT(first, second);
  ASSERT_GT(first, third);
  EXPECT_EQ(std::max(second, third), index.maxGroupImpactFrom(1));
  EXPECT_LT(index.maxImpactFrom(32), first);
}

TEST_F(PostingsGroupTableTest, linearScoresAndImpacts) {
  constexpr int32_t blockSize = Postings::DOCS_BLOCK_SIZE;
  constexpr int32_t groupSize = DocsEnumMeta::L1_DOCS;
  constexpr int32_t count = 2 * groupSize + blockSize + 17;
  constexpr uint16_t codes[] = {0x0001, 0x03ff, 0x3c01, 0x4200, 0x7bff};
  constexpr float weights[] = {0x1p-24f, 0x1.ff8p-15f, 1.0009765625f, 3.0f, 65504.0f};
  constexpr float boost = 0.37f;
  auto weightIndex = [](int32_t doc) {
    return doc % blockSize == 1 ? 1 + (doc / blockSize) % 2 + doc / groupSize : 0;
  };

  PostingsWriter postings(dir, 0, 1, count);
  {
    TextWriter writer(postings);
    auto& field = postings.addField(SpaceOrdinal::ROOT, "f");
    field.header.type = FieldType::TEXT;
    field.header.flags = FieldType::INDEX_DOCS_FREQS | FieldType::OMIT_NORMS;
    writer.startField(field.space, field);
    TermRef term(pool, "weighted");
    writer.startTerm(term);
    for (int32_t doc = 0; doc < count; doc++) writer.addDoc(doc, codes[weightIndex(doc)]);
    writer.endTerm(term);
    field.setPostings(writer.endField());
    writeFieldPresence(postings, field, std::views::iota(0, count));
  }
  writeUnversionedRuns(postings);
  postings.finish();
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
  ASSERT_TRUE(terms.seek("weighted"));
  DocsFreqEnum scalarDocs(terms), blockDocs(terms);
  ASSERT_TRUE(scalarDocs.hasTermImpacts());
  Similarity::FeatureScorer linear;
  TermQuery::Scorer scalar(pool, scalarDocs, nullptr, &linear, boost);
  TermQuery::Scorer bulk(blockDocs, nullptr, &linear, boost);

  ASSERT_TRUE(scalar.hasImpacts());
  auto& impacts = scalar.impacts;
  std::vector<float> blockMax((size_t) impacts.blockCount());
  std::vector<float> groupMax((size_t) impacts.numGroups());
  int32_t docs[blockSize];
  float scores[blockSize];
  for (int32_t base = 0; base < count; base += blockSize) {
    int32_t size = std::min(blockSize, count - base);
    ASSERT_EQ(size, bulk.fillScoreBlock(docs, scores, blockSize, PostingsReader::END));
    for (int32_t i = 0; i < size; i++) {
      int32_t doc = base + i;
      float expected = boost * weights[weightIndex(doc)];
      ASSERT_EQ(doc, scalar.next());
      ASSERT_EQ(doc, docs[i]);
      ASSERT_EQ(expected, scalar.score()) << doc;
      ASSERT_EQ(expected, scores[i]) << doc;
      auto& blockBound = blockMax[(size_t) doc / blockSize];
      auto& groupBound = groupMax[(size_t) doc / groupSize];
      blockBound = std::max(blockBound, expected);
      groupBound = std::max(groupBound, expected);
    }
  }
  EXPECT_EQ(*std::max_element(groupMax.begin(), groupMax.end()),
            scalar.getMaxScore(PostingsReader::END));
  for (int32_t g = 0; g < impacts.numGroups(); g++) {
    EXPECT_FALSE(impacts.groupParsed(g));
    EXPECT_EQ(groupMax[(size_t) g], impacts.maxGroupImpactInRange(g, g));
  }
  for (int32_t b = 0; b < impacts.blockCount(); b++) {
    EXPECT_EQ(blockMax[(size_t) b], impacts.impact(b));
  }
}

TEST_F(PostingsGroupTableTest, positiveBinary16Codes) {
  EXPECT_EQ(0x0001, encodePositiveBinary16(0x1p-40));
  EXPECT_EQ(0x7bff, encodePositiveBinary16(MAX_BINARY16));
  EXPECT_EQ(1.0009765625f, decodeBinary16(encodePositiveBinary16(1.000488281251)));
  float previous = 0.0f;
  for (uint16_t code = 1; code <= 0x7bff; code++) {
    float decoded = decodeBinary16(code);
    ASSERT_GT(decoded, previous) << code;
    ASSERT_EQ(code, encodePositiveBinary16(decoded));
    previous = decoded;
  }
}

TEST_F(PostingsGroupTableTest, groupFrontiersAndCachedIntervals) {
  constexpr int32_t count = 65 * 4096 + 77;
  writeTerms(FieldType::INDEX_DOCS_FREQS_POSITIONS, {count});
  SegmentCore core(dir, 0, 1);
  TermsEnum terms(pool, core.rootReader(), *core.rootReader().fieldInfo("f"));
  ASSERT_TRUE(terms.seek(std::format("t{:08}", count)));
  DocsFreqEnum docs(terms);
  Similarity::BM25Scorer scorer(1.0f, 1.2f, 0.75f, 1.0f, 100.0f);
  ImpactsIndex lazy, eager;
  bool forced = ImpactsIndex::forceEagerForTests;
  auto restore = scope_guard([&] { ImpactsIndex::forceEagerForTests = forced; });
  ImpactsIndex::forceEagerForTests = false;
  lazy.build(pool, docs, scorer, 1.0f);
  ImpactsIndex::forceEagerForTests = true;
  eager.build(pool, docs, scorer, 1.0f);
  int32_t from = 0;
  constexpr int32_t lastDoc = (count - 1) * 3;
  for (auto [target, group] : {std::pair{0, 0}, std::pair{4095 * 3, 0}, std::pair{4095 * 3 + 1, 1},
                              std::pair{lastDoc, 65}, std::pair{lastDoc + 1, 66}, std::pair{0, 0}}) {
    from = lazy.groupContainingFrom(from, target);
    EXPECT_EQ(group, from) << target;
  }
  EXPECT_EQ(21, lazy.blockContainingFrom(20, 21 * 128 * 3));
  EXPECT_EQ(19, lazy.blockContainingFrom(20, (20 * 128 - 1) * 3));
  for (int32_t g = 0; g < lazy.numGroups(); g++) {
    float bound = lazy.maxGroupImpactInRange(g, g);
    EXPECT_FLOAT_EQ(eager.maxGroupImpactInRange(g, g), bound);
    float highest = 0.0f;
    for (int32_t i = g * 4096; i < std::min((g + 1) * 4096, count); i++) {
      highest = std::max(highest, scorer.score((float) (1 + i % 3), 1 + g % 16 + (i % 3) * 20));
    }
    EXPECT_GE(bound, highest);
    int32_t first = lazy.groupFirstBlock(g), last = lazy.groupLastBlock(g);
    auto raw = lazy.rawRangeInRange(first, last);
    EXPECT_EQ(3, raw.maxTf);
    EXPECT_EQ(1 + g % 16, raw.minNorm);
    for (int32_t block = first; block <= last; block++) EXPECT_FLOAT_EQ(eager.impact(block), lazy.impact(block));
  }
}

TEST_F(PostingsGroupTableTest, tfDeltaIsBoundedPerBlock) {
  constexpr int32_t count = 4096 + 128;
  constexpr int32_t tf = 1048577;
  PostingsWriter postings(dir, 0, 1, count);
  {
    TextWriter writer(postings);
    auto& field = postings.addField(SpaceOrdinal::ROOT, "f");
    field.header.type = FieldType::TEXT;
    field.header.flags = FieldType::INDEX_DOCS_FREQS_POSITIONS;
    writer.startField(field.space, field);
    std::vector<uint8_t> norms(count, 1);
    writer.setNorms(TextNormsView(norms, nullptr));
    TermRef term(pool, "wide");
    writer.startTerm(term);
    // Only the metadata and frequencies are consumed in this test.
    for (int32_t doc = 0; doc < count; doc++) writer.addDoc(doc, tf);
    writer.endTerm(term);
    field.setPostings(writer.endField());
    writeTextFieldPresence(postings, field, std::views::iota(0, count), norms);
  }
  writeUnversionedRuns(postings);
  postings.finish();
  SegmentCore core(dir, 0, 1);
  auto& reader = core.rootReader();
  TermsEnum terms(pool, reader, *reader.fieldInfo("f"));
  ASSERT_TRUE(terms.seek("wide"));
  DocsPosEnum docs(terms);
  PosEnum positions(docs);
  EXPECT_EQ((int64_t) count * tf, docs.totalTermFreq());
  ASSERT_EQ(4096, docs.advance(4096));
  EXPECT_EQ(tf, docs.termFreq());
  // The seek lands on a position-block boundary. No position bytes are needed.
  positions.startPositions();
  EXPECT_EQ(4097LL * tf, docs.cumulativeTermFreqForTests());
}

TEST_F(PostingsGroupTableTest, blockTfDeltaLimitNamesTermOnOverflow) {
  constexpr int32_t count = 128;
  constexpr int32_t tf = 33554433;
  auto writeBlock = [&](int32_t lastTf) {
    RAMDir blockDir;
    PostingsWriter postings(blockDir, 0, 1, count);
    TextWriter writer(postings);
    auto& field = postings.addField(SpaceOrdinal::ROOT, "f");
    field.header.type = FieldType::TEXT;
    field.header.flags = FieldType::INDEX_DOCS_FREQS_POSITIONS;
    writer.startField(field.space, field);
    std::vector<uint8_t> norms(count, 1);
    writer.setNorms(TextNormsView(norms, nullptr));
    TermRef term(pool, "wide");
    writer.startTerm(term);
    for (int32_t doc = 0; doc < count - 1; doc++) writer.addDoc(doc, tf);
    writer.addDoc(count - 1, lastTf);
    writer.endTerm(term);
  };
  EXPECT_NO_THROW(writeBlock(tf - 1)); // The sum of (tf - 1) is UINT32_MAX.
  try {
    writeBlock(tf);
    FAIL() << "accepted an overflowing block tf delta";
  } catch (const std::overflow_error& e) {
    EXPECT_NE(std::string_view::npos, std::string_view(e.what()).find("term 'wide'"));
  }
}

} // namespace
