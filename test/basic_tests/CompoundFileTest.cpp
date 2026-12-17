// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>
#include "luxir/index/IndexWriter.h"
#include "luxir/index/PostingsWriter.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/IntColReader.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/FSDirectory.h"
#include "test/StorageTestUtils.h"
#include "test/TestUtils.h"

using namespace luxir;

namespace {

class CompoundFileTest : public ::testing::Test {
protected:
  std::string path = "/tmp/luxir-compound-XXXXXX";

  std::filesystem::path tempDirectory() const { return std::filesystem::path(path) / "node/tmp"; }

  void SetUp() override { ASSERT_NE(nullptr, ::mkdtemp(path.data())); }

  void TearDown() override {
    std::error_code error;
    std::filesystem::remove_all(path, error);
  }
};

} // namespace

TEST_F(CompoundFileTest, SmallAndEmptyCheckoutsUseFileZero) {
  FSDirectory dir(path);
  PostingsWriter writer(dir, 1, 1, 1);
  auto streams = writer.getOutputStreams<3>();
  streams[0]->writeBytes("first");
  streams[1]->writeBytes("second");
  EXPECT_TRUE(std::filesystem::is_empty(path));

  auto first = writer.finishStream(std::move(streams[0]));
  auto empty = writer.finishStream(std::move(streams[2]));
  auto second = writer.finishStream(std::move(streams[1]));
  EXPECT_EQ(5u, first.bytes);
  EXPECT_EQ(0u, empty.bytes);
  EXPECT_EQ(empty, empty.subSlice(0, 0));
  EXPECT_THROW(empty.subSlice(0, 1), std::out_of_range);
  EXPECT_EQ(6u, second.bytes);
  EXPECT_FALSE(empty.location.isNull());
  EXPECT_EQ(empty.location, second.location);
  EXPECT_LT(first.end().offset(), second.location.offset());

  std::vector<std::string> files;
  test::writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish(&files));
  ASSERT_EQ(1u, files.size());
  SegmentCore core(dir, 1, 1);
  for (const auto& slice : {first, empty, second}) {
    auto location = slice.location;
    EXPECT_EQ(0u, location.filenum());
    EXPECT_EQ(0u, location.offset() % MAX_ALIGN);
  }
  EXPECT_EQ("first", std::string_view(core.slice(first, PartKind::CONTROL).data(), first.bytes));
  EXPECT_EQ("second", std::string_view(core.slice(second, PartKind::CONTROL).data(), second.bytes));
}

TEST_F(CompoundFileTest, ReservationCrossingCapacitySpills) {
  FSDirectory dir(path);
  IndexRamBudget budget;
  auto staged = budget.forceAcquire(0);
  PostingsWriter writer(dir, 1, 1, 1);
  writer.setOutputAccounting([&](int64_t delta, bool) { staged.adjustSize(delta); return true; });
  auto out = writer.getOutputStream();
  std::string payload(PostingsWriter::RAM_SPILL_BYTES - 1, 'x');
  out->writeBytes(payload);
  EXPECT_TRUE(std::filesystem::is_empty(path));
  EXPECT_EQ((int64_t)PostingsWriter::RAM_SPILL_BYTES, budget.reservedBytes());

  auto* target = out->getFile();
  EXPECT_GE(out->reserve(2), 2u);
  EXPECT_EQ(target, out->getFile());
  EXPECT_EQ(payload.size(), out.pos());
  EXPECT_EQ(0, budget.reservedBytes());
  auto temp = std::filesystem::directory_iterator(tempDirectory());
  ASSERT_NE(temp, std::filesystem::directory_iterator());
  EXPECT_GT(temp->file_size(), 0u);
  out->unsafeWrite("yz", 2);
  auto spill = writer.finishStream(std::move(out));

  auto smallOut = writer.getOutputStream();
  smallOut->writeBytes("small");
  auto small = writer.finishStream(std::move(smallOut));
  EXPECT_EQ(payload.size() + 2, spill.bytes);
  EXPECT_EQ(5u, small.bytes);
  EXPECT_EQ(1u, spill.location.filenum());
  EXPECT_EQ(0u, small.location.filenum());

  std::vector<std::string> files;
  test::writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish(&files));
  ASSERT_EQ(2u, files.size());
  SegmentCore core(dir, 1, 1);
  auto bytes = core.slice(spill, PartKind::CONTROL);
  std::string_view contents(bytes.data(), bytes.size());
  EXPECT_EQ(payload, contents.substr(0, payload.size()));
  EXPECT_EQ("yz", contents.substr(payload.size()));
  EXPECT_EQ(spill.end().offset() + SVB_OVERREAD_PAD, core.getFile(spill.location.filenum())->size());
}

TEST_F(CompoundFileTest, TermIndexChargedUntilEndField) {
  FSDirectory dir(path);
  IndexRamBudget budget;
  auto staged = budget.forceAcquire(0);
  int64_t peak = 0;
  PostingsWriter postings(dir, 1, 1, 1);
  postings.setOutputAccounting([&](int64_t delta, bool) {
    staged.adjustSize(delta);
    peak = std::max(peak, staged.size());
    return true;
  });
  TextWriter writer(postings);
  writer.startField(SpaceOrdinal::ROOT, postings.copyTerm("body"), FieldType::INDEX_DOCS, FieldType::TEXT);
  constexpr int count = 100'000;
  char buffer[129] = {};
  PackedTerm term(buffer, sizeof(buffer) - 1);
  for (int i = 0; i < count; ++i) {
    // The long suffix spills the dictionary before halfway. Pulsed docs leave
    // only the term index in the staged budget for the rest of the write.
    if (i == count / 2) peak = staged.size();
    auto prefix = std::to_string(count + i);
    std::memcpy(term.data(), prefix.data(), prefix.size());
    writer.startTerm(term);
    writer.addDoc(0, 1);
    writer.endTerm(term);
  }
  auto written = writer.endField();
  ASSERT_GT(written.terms.dictionaryBytes, 2 * PostingsWriter::RAM_SPILL_BYTES);
  EXPECT_GE(peak, (int64_t)(written.terms.trieBytes + Postings::termBlockCount(count) * sizeof(uint64_t)));
  EXPECT_EQ(0, staged.size());
}

TEST_F(CompoundFileTest, FinishedSpillsAreReused) {
  FSDirectory dir(path);
  PostingsWriter writer(dir, 1, 1, 1);
  std::string payload(PostingsWriter::RAM_SPILL_BYTES + 1, 'x');
  auto firstOut = writer.getOutputStream();
  firstOut->writeBytes(payload);
  auto first = writer.finishStream(std::move(firstOut));

  auto secondOut = writer.getOutputStream();
  payload.front() = 'y';
  secondOut->writeBytes(payload);
  auto second = writer.finishStream(std::move(secondOut));
  EXPECT_EQ(payload.size(), first.bytes);
  EXPECT_EQ(payload.size(), second.bytes);
  EXPECT_EQ(1u, first.location.filenum());
  EXPECT_EQ(first.location.filenum(), second.location.filenum());
  EXPECT_GE(second.location.offset(), first.end().offset());
  EXPECT_EQ(0u, second.location.offset() % MAX_ALIGN);

  std::vector<std::string> files;
  test::writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish(&files));
  EXPECT_EQ(2u, files.size());
  SegmentCore core(dir, 1, 1);
  EXPECT_EQ('x', core.slice(first, PartKind::CONTROL).front());
  EXPECT_EQ(payload, std::string_view(core.slice(second, PartKind::CONTROL).data(), second.bytes));
}

TEST_F(CompoundFileTest, BusySpillsGetNewFilesAndShortestFinishedFileIsReused) {
  FSDirectory dir(path);
  PostingsWriter writer(dir, 1, 1, 1);
  auto streams = writer.getOutputStreams<2>();
  std::string payload(PostingsWriter::RAM_SPILL_BYTES + 1, 'x');
  streams[0]->writeBytes(payload);
  streams[0]->writeBytes(payload);
  streams[1]->writeBytes(payload);

  EXPECT_EQ(1u, writer.finishStream(std::move(streams[0])).location.filenum());
  EXPECT_EQ(2u, writer.finishStream(std::move(streams[1])).location.filenum());
  auto third = writer.getOutputStream();
  third->writeBytes(payload);
  EXPECT_EQ(2u, writer.finishStream(std::move(third)).location.filenum());
  std::vector<std::string> files;
  test::writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish(&files));
  EXPECT_EQ(3u, files.size());
}

TEST_F(CompoundFileTest, StagedBudgetReleasedOnFinishAndAbandon) {
  FSDirectory dir(path);
  IndexRamBudget budget;
  auto staged = budget.forceAcquire(0);
  PostingsWriter writer(dir, 1, 1, 1);
  writer.setOutputAccounting([&](int64_t delta, bool) { staged.adjustSize(delta); return true; });
  {
    auto abandoned = writer.getOutputStream();
    abandoned->writeBytes("discard");
    EXPECT_GT(budget.reservedBytes(), 0);
  }
  EXPECT_EQ(0, budget.reservedBytes());
  EXPECT_TRUE(std::filesystem::is_empty(path));

  auto kept = writer.getOutputStream();
  kept->writeBytes("keep");
  EXPECT_GT(budget.reservedBytes(), 0);
  writer.finishStream(std::move(kept));
  EXPECT_EQ(0, budget.reservedBytes());
  test::writeUnversionedRuns(writer);
  EXPECT_TRUE(writer.finish());
}

TEST_F(CompoundFileTest, AbandoningSpillLeavesSegmentUnfinishable) {
  FSDirectory dir(path);
  PostingsWriter writer(dir, 1, 1, 1);
  std::filesystem::path temp;
  uint64_t flushedSize;
  {
    auto out = writer.getOutputStream();
    out->writeBytes(std::string(PostingsWriter::RAM_SPILL_BYTES + 1, 'x'));
    ASSERT_GT(out->buffered(), 0u);
    auto entry = std::filesystem::directory_iterator(tempDirectory());
    ASSERT_NE(entry, std::filesystem::directory_iterator());
    temp = entry->path();
    flushedSize = entry->file_size();
  }
  EXPECT_GT(flushedSize, 0u);
  EXPECT_EQ(flushedSize, std::filesystem::file_size(temp));
  test::writeUnversionedRuns(writer);
  EXPECT_THROW(writer.finish(), std::logic_error);
}

TEST_F(CompoundFileTest, RefusedStagingGrowthStreamsALargeAppend) {
  FSDirectory dir(path);
  PostingsWriter writer(dir, 1, 1, 1);
  int64_t used = 0, peak = 0;
  writer.setOutputAccounting([&](int64_t delta, bool) {
    if (used + delta > 4096) return false;
    used += delta;
    peak = std::max(used, peak);
    return true;
  }, 4096);
  RAMFile source("payload");
  OutputStream fill(&source);
  std::string bytes(500000, 'p');
  fill.writeBytes(bytes);
  fill.flush(true);
  auto output = writer.getOutputStream();
  output->writeBytes("head");
  output->appendFile(source);
  auto part = writer.finishStream(std::move(output));
  EXPECT_EQ(0, used);
  EXPECT_LE(peak, 4096);
  EXPECT_NE(0u, part.location.filenum());
  test::writeUnversionedRuns(writer);
  ASSERT_TRUE(writer.finish());
  SegmentCore core(dir, 1, 1);
  EXPECT_EQ("head" + bytes, std::string_view(core.slice(part, PartKind::CONTROL).data(), part.bytes));
}

TEST_F(CompoundFileTest, ActiveChunkDirectoriesCountTowardFlush) {
  FSDirectory dir(path);
  Inverter inverter(dir, 1, 1, Schema::createDefaultSchema());
  auto initial = inverter.memSize();
  {
    StoredChunkFormat format;
    format.maxDocsPerChunk = 1;
    std::array<std::unique_ptr<StoredFieldsWriter>, 4> resources;
    size_t minimum = 0;
    for (auto& resource : resources) {
      resource = std::make_unique<StoredFieldsWriter>(inverter.getPostingsWriter(), format);
      resource->addValue(0, "body", "first");
      resource->addValue(1, "body", "second");
      minimum += 4 * NumColumnFormat::BLOCK_SIZE * sizeof(int64_t);
      EXPECT_GE(inverter.memSize() - initial, minimum);
    }
    for (auto& resource : resources) {
      // Force both columns past their first header block with the others open.
      for (int doc = 2; doc < 4100; ++doc) resource->addValue(doc, "body", "next");
    }
    auto beforeFinish = inverter.memSize();
    for (auto& resource : resources) {
      ASSERT_TRUE(resource->finish(4100));
      EXPECT_LT(inverter.memSize(), beforeFinish);
      beforeFinish = inverter.memSize();
    }
  }
  EXPECT_EQ(initial, inverter.memSize());
}

TEST_F(CompoundFileTest, InverterStagingCountsTowardFlushAndDraining) {
  FSDirectory dir(path);
  IndexRamBudget budget(PostingsWriter::RAM_SPILL_BYTES - 1);
  Inverter inverter(dir, 1, 1, std::make_shared<Schema>(), &budget);
  inverter.ramGuard.forceResize((int64_t)inverter.memSize());
  auto& writer = inverter.getPostingsWriter();
  size_t cap = inverter.memSize() + PostingsWriter::RAM_SPILL_BYTES - 1;
  EXPECT_FALSE(inverter.shouldFlush(cap, SIZE_MAX));
  auto out = writer.getOutputStream();
  out->writeBytes(std::string(PostingsWriter::RAM_SPILL_BYTES - 1, 'x'));
  EXPECT_TRUE(inverter.shouldFlush(cap, SIZE_MAX));
  ASSERT_TRUE(budget.pressureNeeded());
  EXPECT_EQ(inverter.ramGuard.size(), budget.reservedBytes());

  ASSERT_TRUE(inverter.ramGuard.tryMarkDrainingForPressure());
  EXPECT_FALSE(budget.pressureNeeded());
  EXPECT_EQ(budget.reservedBytes(), budget.drainingBytesCount());
  int64_t reserved = budget.reservedBytes();
  writer.finishStream(std::move(out));
  EXPECT_EQ(reserved - (int64_t)PostingsWriter::RAM_SPILL_BYTES, budget.reservedBytes());
  EXPECT_EQ(budget.reservedBytes(), budget.drainingBytesCount());
}

TEST_F(CompoundFileTest, FailedSegmentFileCreationAbortsAndCleansUp) {
  auto dir = std::make_shared<FSDirectory>(path);
  CheckedDirectory checked(dir, CheckedDirMode::THROW);
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["tag"] = std::make_shared<StrFieldType>("tag", FieldType::COLUMN_STORED);
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(checked));
  IndexRamBudget budget;
  IndexWriter writer(snapshots, schema, &budget);
  for (uint32_t failedFile : {0u, 1u}) {
    auto& inverter = writer.obtainInverter();
    auto& postings = inverter.getPostingsWriter();
    auto postingsSegId = postings.segId;
    auto epoch = postings.creatorEpoch;
    auto key = Postings::segmentKey(postingsSegId, epoch);
    auto failedName = Postings::getIndexFileName(key, failedFile);
    std::string payload(PostingsWriter::RAM_SPILL_BYTES + 1, 'x');
    if (failedFile == 0) {
      // A spill file already exists when file 0 fails; otherwise the flush's own spill fails.
      auto first = postings.getOutputStream();
      first->writeBytes(payload);
      ASSERT_EQ(1u, postings.finishStream(std::move(first)).location.filenum());
      ASSERT_FALSE(std::filesystem::is_empty(tempDirectory()));
    }
    inverter.startDoc();
    inverter.getIndexHandler("tag").index(inverter, std::string_view(payload));
    inverter.finishDoc();
    writer.releaseInverter(inverter);

    Signal::listen("checkedCreateFile", [&](void* source, void* name, void*) -> void* {
      return source == &checked && *(std::string_view*)name == failedName ? source : nullptr;
    });
    auto fault = scope_guard([] { Signal::unlisten("checkedCreateFile"); });
    ExpectLog quiet("Failed to create segment file");
    try {
      writer.commit();
      ADD_FAILURE() << "Expected FileIOException for " << failedName;
    } catch (const FileIOException& error) {
      EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find(failedName));
    }
    writer.updateGraph->wait_for_all();
    EXPECT_EQ(0, budget.reservedBytes());
    EXPECT_TRUE(std::filesystem::is_empty(tempDirectory()));
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
      EXPECT_FALSE(entry.path().filename().string().starts_with(Postings::getIndexFileNamePrefix(postingsSegId, epoch)));
    }
  }
}

TEST_F(CompoundFileTest, MergeWithDeletesOmitsDensePresenceBitmap) {
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["score"] = std::make_shared<IntFieldType>("score", FieldType::COLUMN_STORED);
  RAMDir sources, output;
  IndexRamBudget budget;
  StoredDictionaryRegistry dictionaries;
  // An eager bitmap writer would emit a complete bucket before discovering all rows are present.
  constexpr int32_t numDocs = screaming::BitSet::BUCKET_SIZE + 1;
  constexpr int32_t missing = numDocs / 2;
  auto words = screaming::FixedBitSet::allocate(numDocs + 1, true);
  screaming::FixedBitSet(words.get(), numDocs + 1).clear(missing);
  auto liveDocs = std::make_shared<LiveDocs>(std::move(words), numDocs + 1, numDocs, liveDocsMemory.sparseRoots);
  std::array<size_t, 2> sizes;

  for (bool sparse : {false, true}) {
    uint64_t segment = sparse ? 2 : 1;
    Inverter inverter(sources, segment, 1, schema);
    auto& score = inverter.getIndexHandler("score");
    for (int32_t doc = 0; doc <= numDocs; doc++) {
      if (doc == missing && !sparse) continue;
      inverter.startDoc();
      if (doc != missing) score.index(inverter, (int64_t)doc);
      inverter.finishDoc();
    }
    ASSERT_TRUE(inverter.flush());
    std::array inputs{MergeInput{std::make_shared<SegmentCore>(sources, segment, 1), sparse ? liveDocs : nullptr}};
    const auto* source = inputs[0].core->rootReader().fieldInfo("score");
    ASSERT_NE(nullptr, source);
    EXPECT_EQ(sparse, source->docsBitmap().has_value());

    PostingsWriter writer(output, segment, 1);
    MergeReservations reserves(budget);
    SegmentMerger merger(inputs, writer, reserves, INT64_MAX, 1, 4, *schema, dictionaries);
    merger.merge();
    std::vector<FileDescriptor> files;
    ASSERT_TRUE(writer.finish(nullptr, &files));
    ASSERT_EQ(1u, files.size());
    sizes[sparse] = files.front().size;
    SegmentCore merged(output, segment, 1);
    const auto* field = merged.rootReader().fieldInfo("score");
    ASSERT_NE(nullptr, field);
    EXPECT_EQ(numDocs, field->docsWithField);
    EXPECT_FALSE(field->docsBitmap());
  }
  EXPECT_EQ(sizes[0], sizes[1]);
}

TEST_F(CompoundFileTest, ReopensWithSpilledColumnAndSmallFields) {
  FSDirectory dir(path);
  auto schema = std::make_shared<Schema>();
  schema->fieldTypeMap["tag"] = std::make_shared<StrFieldType>("tag", FieldType::COLUMN_STORED);
  schema->fieldTypeMap["score"] = std::make_shared<IntFieldType>("score", FieldType::COLUMN_STORED);
  schema->fieldTypeMap["body"] = std::make_shared<TextFieldType>(
      "body", FieldType::INDEX_DOCS_FREQS_POSITIONS, "whitespace");
  CommitSnapshotRegistry snapshots(test::reserveIncarnation(dir));
  IndexWriter writer(snapshots, schema);

  auto& inverter = writer.obtainInverter();
  auto segId = inverter.getSegId();
  auto epoch = inverter.getPostingsWriter().creatorEpoch;
  std::string payload(PostingsWriter::RAM_SPILL_BYTES + 1, 'x');
  inverter.startDoc();
  inverter.getIndexHandler("tag").index(inverter, std::string_view(payload));
  inverter.getIndexHandler("score").index(inverter, (int64_t)17);
  inverter.getIndexHandler("body").index(inverter, std::string_view("alpha beta"));
  inverter.finishDoc();
  writer.releaseInverter(inverter, true);
  writer.commit();

  SegmentCore core(dir, segId, epoch);
  auto& postings = core.rootReader();
  const auto* tag = postings.fieldInfo("tag");
  const auto* score = postings.fieldInfo("score");
  const auto* body = postings.fieldInfo("body");
  ASSERT_TRUE(tag && score && body);
  EXPECT_EQ(1u, tag->bytesColumn()->values.location.filenum());
  EXPECT_EQ(0u, score->numberColumn()->location.filenum());
  EXPECT_EQ(0u, body->terms()->location.filenum());

  StrColReader tags(postings, *tag);
  StrColReader::Iterator tagIter(tags);
  ASSERT_EQ(0, tagIter.next());
  EXPECT_TRUE(tagIter.value() == payload);

  IntColReader scores(postings, *score);
  IntColReader::Iterator scoreIter(scores);
  ASSERT_EQ(0, scoreIter.next());
  EXPECT_EQ(17, scoreIter.value());

  MemPool pool;
  TermsEnum terms(pool, postings, *body);
  ASSERT_TRUE(terms.seek("beta"));
  DocsPosEnum docs(terms);
  ASSERT_EQ(0, docs.nextDoc());
  EXPECT_EQ(1, docs.termFreq());
}
