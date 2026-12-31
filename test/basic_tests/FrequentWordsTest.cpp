// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/reader/FrequentTerms.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/OperationReadScope.h"
#include "test/CollectionHelper.h"
#include "test/DurableIndexInfo.h"
#include "test/SchemaBuilder.h"
#include "test/TestReadScope.h"
#include "test/TextValueEndsTest.h"

namespace luxir::test {
namespace {

std::shared_ptr<Schema> frequentWordsSchema(bool marked = true, bool sorted = false) {
  SchemaBuilder builder;
  auto& title = builder.field("title");
  title.type = api::FieldDef::FieldClass::TEXT;
  builder.analyzer(title, "whitespace");
  builder.field("sort_i").type = api::FieldDef::FieldClass::INT;
  if (sorted) builder.indexSort("sort_i");
  auto schema = builder.build();
  if (marked) enableValueEnds(*schema, "title");
  return schema;
}

void mergeFrequentWords(CollectionHelper& helper) {
  CollectionHelper::UpdateBuilder batch;
  auto result = helper.submit(batch.commit(true, 1));
  ASSERT_TRUE(result.success) << result.error_message;
}

void expectFrequentWords(IndexReader& reader) {
  using Hit = IndexReader::FrequentWords::Hit;
  TestReadScope reads;
  MemPool pool;
  int64_t count = 0;
  std::map<std::string, std::vector<Hit>, std::less<>> expected;
  for (const auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    auto* field = postings.fieldInfo("title");
    if (!field) continue;
    count += field->docsWithField;
    ASSERT_TRUE(field->frequentTerms());
    TermsEnum terms(pool, postings, *field);
    std::vector<field_parts::FrequentTerm> local;
    while (terms.nextTerm()) {
      auto df = (uint32_t)terms.docFreq();
      auto ord = (uint32_t)terms.ord();
      if (100 * (int64_t)df > field->docsWithField) local.push_back({ord, df});
      expected[std::string(std::string_view(terms.term()))].push_back({(uint32_t)segment.ord, ord, df});
    }
    std::vector<field_parts::FrequentTerm> summary;
    forEachFrequentTerm(postings, *field, [&](auto term) { summary.push_back(term); });
    EXPECT_EQ(local, summary);
    if (field->docsWithField < 100) {
      EXPECT_EQ((uint64_t)field->indexedTotals().numTerms, field->frequentTerms().bytes);
    }
  }

  auto words = reader.requireFrequentWords("title");
  ASSERT_TRUE(words);
  EXPECT_EQ(words, reader.requireFrequentWords("title"));
  EXPECT_EQ(words, reader.findFrequentWords("title"));
  EXPECT_EQ(count, words->valueCount);
  size_t i = 0;
  for (const auto& [term, hits] : expected) {
    int64_t df = 0;
    for (auto hit : hits) df += hit.df;
    if (count <= 1 || 50 * (df - 1) <= count - 1) continue;
    ASSERT_LT(i, words->words.size());
    const auto& word = words->words[i++];
    EXPECT_EQ(term, word.term);
    EXPECT_EQ(df, word.df);
    EXPECT_EQ(hits, word.hits);
  }
  EXPECT_EQ(i, words->words.size());
  for (const auto& segment : reader.segments()) {
    auto local = words->inSegment((size_t)segment.ord);
    EXPECT_TRUE(std::ranges::is_sorted(local, {}, &IndexReader::FrequentWords::LocalWord::ordinal));
    size_t entries = 0;
    for (const auto& word : words->words) {
      entries += std::ranges::any_of(word.hits, [&](const Hit& hit) { return hit.segment == (uint32_t)segment.ord; });
    }
    EXPECT_EQ(entries, local.size());
    for (auto entry : local) {
      ASSERT_LT(entry.word, words->words.size());
      EXPECT_TRUE(std::ranges::any_of(words->words[entry.word].hits, [&](const Hit& hit) {
        return hit.segment == (uint32_t)segment.ord && hit.ordinal == entry.ordinal;
      }));
    }
  }
}

TEST(FrequentWordsTest, FlushCutoffs) {
  for (int count : {1, 2, 50, 51, 99, 100}) {
    SCOPED_TRACE(count);
    CollectionHelper helper("frequent_cutoff_" + std::to_string(count));
    helper.collection().setSchema(frequentWordsSchema());
    std::vector<Doc> docs;
    for (int i = 0; i < count; ++i) {
      std::string title = "common";
      if (i < 1) title += " one";
      if (i < 2) title += " two";
      if (i < 3) title += " three";
      docs.push_back(flatdoc("id", std::to_string(i), "title", title));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    expectFrequentWords(*helper.getIndexWriter()->snapshots.readers.getReader());
  }
}

TEST(FrequentWordsTest, TinySegmentsAndBelowCutoffContributors) {
  CollectionHelper helper("frequent_tiny");
  helper.collection().setSchema(frequentWordsSchema());
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  for (int base : {0, 200}) {
    std::vector<Doc> docs;
    for (int i = 0; i < 200; ++i) {
      const char* title = i < (base == 0 ? 8 : 2) ? "lead common" : "common";
      docs.push_back(flatdoc("id", std::to_string(base + i), "title", title));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (int i = 0; i < 22; ++i) {
    ASSERT_TRUE(helper.index(flatdoc("id", std::to_string(400 + i), "title",
                                     i == 0 ? "" : "lead tiny" + std::to_string(i)),
                             UpdateMessage::COMMIT).success);
  }
  auto before = writer->snapshots.readers.getReader();
  ASSERT_EQ(24u, before->segments().size());
  expectFrequentWords(*before);
  ASSERT_TRUE(helper.deleteById("0", UpdateMessage::COMMIT).success);
  auto deleted = writer->snapshots.readers.getReader();
  EXPECT_EQ(before->requireFrequentWords("title"), deleted->requireFrequentWords("title"));
  mergeFrequentWords(helper);
  auto merged = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, merged->segments().size());
  EXPECT_NE(before->requireFrequentWords("title"), merged->requireFrequentWords("title"));
  expectFrequentWords(*merged);
}

TEST(FrequentWordsTest, UnlistedContributionReachesCutoff) {
  CollectionHelper helper("frequent_unlisted");
  helper.collection().setSchema(frequentWordsSchema());
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  for (int seg = 0; seg < 2; ++seg) {
    std::vector<Doc> docs;
    for (int i = 0; i < 1000; ++i) {
      std::string title = "common";
      if (i < (seg ? 10 : 31)) title += " exactly";
      if (i < (seg ? 9 : 31)) title += " below";
      docs.push_back(flatdoc("id", std::to_string(1000 * seg + i), "title", title));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(2u, reader->segments().size());
  expectFrequentWords(*reader);
  auto words = reader->requireFrequentWords("title");
  auto hit = std::ranges::find(words->words, std::string("exactly"), &IndexReader::FrequentWords::Word::term);
  ASSERT_NE(words->words.end(), hit);
  EXPECT_EQ(41, hit->df);
  ASSERT_EQ(2u, hit->hits.size());
  EXPECT_EQ(10u, hit->hits[1].df);
  EXPECT_EQ(words->words.end(), std::ranges::find(words->words, std::string("below"), &IndexReader::FrequentWords::Word::term));
}

TEST(FrequentWordsTest, FrequentWordsStillProbeSmallSegments) {
  CollectionHelper helper("frequent_small_segments");
  helper.collection().setSchema(frequentWordsSchema());
  helper.getIndexWriter()->setAutomaticMerges(false);
  std::vector<Doc> large;
  for (int i = 0; i < 401; ++i) {
    large.push_back(flatdoc("id", std::to_string(i), "title", i < 7 ? "lead close common" : "common"));
  }
  ASSERT_TRUE(helper.indexAll(large, UpdateMessage::COMMIT).success);
  const std::array first{
      flatdoc("id", "401", "title", "lead close unseen"),
      flatdoc("id", "402", "title", "lead close unseen")};
  const std::array second{
      flatdoc("id", "403", "title", "lead unseen"),
      flatdoc("id", "404", "title", "unseen")};
  ASSERT_TRUE(helper.indexAll(first, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.indexAll(second, UpdateMessage::COMMIT).success);
  expectFrequentWords(*helper.getIndexWriter()->snapshots.readers.getReader());
}

TEST(FrequentWordsTest, CorruptSummary) {
  CollectionHelper helper("frequent_corrupt");
  helper.collection().setSchema(frequentWordsSchema());
  auto writer = helper.getIndexWriter();
  ASSERT_TRUE(helper.index(flatdoc("id", "one", "title", "red"), UpdateMessage::COMMIT).success);
  auto durable = readDurableIndexInfo(writer->dir);
  const auto& meta = durable.info.segments.front();
  auto source = SegmentCore::create(writer->dir, meta);
  auto part = source->rootReader().fieldInfo("title")->frequentTerms();
  ASSERT_EQ(1u, part.bytes);
  auto damaged = Postings::getIndexFileName(Postings::segmentKey(meta.seg_id, meta.creator_epoch), part.location.filenum());
  RAMDir copy;
  for (const auto& file : meta.files) {
    auto input = writer->dir.openFile(file.name);
    OperationReadScope reads;
    auto view = reads.scope.pin(ReadPart(*input, 0, input->size(), PartKind::COLUMN).whole());
    std::string bytes(view.data(), view.size());
    if (file.name == damaged) bytes[(size_t)part.location.offset()] = 0;
    auto out = copy.createFile(file.name);
    OutputStream stream(out.get());
    stream.write(bytes.data(), bytes.size());
    stream.close();
    copy.finishFile(*out);
  }
  EXPECT_THROW({
    auto core = SegmentCore::create(copy, meta);
    auto& postings = core->rootReader();
    TestReadScope reads;
    forEachFrequentTerm(postings, *postings.fieldInfo("title"), [](auto) {});
  }, SegmentCorruptError);
}

TEST(FrequentWordsTest, SortedAndPartitionedMergesWithDeletes) {
  for (bool sorted : {false, true}) {
    for (bool partitioned : {false, true}) {
      SCOPED_TRACE(std::format("sorted={} partitioned={}", sorted, partitioned));
      CollectionHelper helper("frequent_merge");
      helper.collection().setSchema(frequentWordsSchema(true, sorted));
      auto writer = helper.getIndexWriter();
      writer->setAutomaticMerges(false);
      writer->termPartitionMinBytes = partitioned ? 1 : INT64_MAX;
      writer->termPartitionMinRangeBytes = 1;
      writer->termPartitionMaxRanges = 4;
      for (int seg = 0; seg < 2; ++seg) {
        std::vector<Doc> docs;
        for (int i = 0; i < 256; ++i) {
          int id = 256 * seg + i;
          auto title = "a" + std::to_string(i % 64) + " m" + std::to_string(i % 64)
              + " z" + std::to_string(i % 64);
          if (i < 3) title += " expunged";
          if (seg == 0 && i < 3) title += " gone";
          docs.push_back(flatdoc("id", std::to_string(id), "title", title, "sort_i", i * 2 + seg));
        }
        auto result = helper.indexAll(docs, UpdateMessage::COMMIT);
        ASSERT_TRUE(result.success) << result.error_message;
      }
      CollectionHelper::UpdateBuilder deletes;
      deletes.remove("0").remove("1").remove("2").commit();
      ASSERT_TRUE(helper.submit(deletes).success);
      auto before = writer->snapshots.readers.getReader();
      expectFrequentWords(*before);
      mergeFrequentWords(helper);
      auto after = writer->snapshots.readers.getReader();
      ASSERT_EQ(1u, after->segments().size());
      const auto& field = *after->segments().front().postingsReader().fieldInfo("title");
      EXPECT_EQ(509, field.docsWithField);
      EXPECT_EQ(partitioned, field.terms()->runs.size() > 1);
      expectFrequentWords(*after);
    }
  }
}

TEST(FrequentWordsTest, DeletedLegacyRowsStillCountInStatistics) {
  CollectionHelper helper("frequent_legacy");
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  helper.collection().setSchema(frequentWordsSchema(false));
  ASSERT_TRUE(helper.indexAll({flatdoc("id", "old", "title", "red"), flatdoc("id", "stay")},
                              UpdateMessage::COMMIT).success);
  helper.collection().setSchema(frequentWordsSchema());
  ASSERT_TRUE(helper.index(flatdoc("id", "new", "title", "blue"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.deleteById("old", UpdateMessage::COMMIT).success);
  auto before = writer->snapshots.readers.getReader();
  EXPECT_NO_THROW(before->requireValueEnds("title"));
  EXPECT_EQ(nullptr, before->findFrequentWords("title"));
  try {
    before->requireFrequentWords("title");
    ADD_FAILURE() << "legacy raw contributor accepted";
  } catch (const ApiError& error) {
    EXPECT_EQ("value_ends_incomplete", error.code);
  }
  mergeFrequentWords(helper);
  expectFrequentWords(*writer->snapshots.readers.getReader());
}

} // namespace
} // namespace luxir::test
