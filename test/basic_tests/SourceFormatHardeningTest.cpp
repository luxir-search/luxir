// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Untrusted-bytes checks of the source format, the lz4 codec and block caps,
// and the file-name rules the sweeps rely on.

#include <gtest/gtest.h>

#include <xxhash.h>

#include "luxir/reader/Postings.h"
#include "luxir/store/OutputStream.h"
#include "luxir/source/SourceFormat.h"
#include "luxir/source/SourceMap.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/SourceFiles.h"

namespace luxir::test {

using namespace luxir::source;

namespace {

struct StringSink : Sink {
  std::string bytes;
  void write(const char* data, size_t len) override { bytes.append(data, len); }
};

std::string varint(uint64_t v) {
  std::string out;
  while (v >= 0x80) {
    out.push_back((char)(v | 0x80));
    v >>= 7;
  }
  out.push_back((char)v);
  return out;
}

}  // namespace

TEST(SourceFormatHardening, claimedCountBeyondThePayloadIsRefused) {
  DecodedBlock block;
  // One record's worth of bytes claiming a billion records.
  std::string payload = varint(1'000'000'000) + varint(1) + varint(1) + varint(0) + std::string("\0ab", 3);
  EXPECT_FALSE(block.parse(payload, 0, 1'000'000'000));
  // A consistent single record parses.
  // Versions are zigzag deltas: 14 is +7 from 0.
  std::string one = varint(1) + varint(1) + varint(1) + varint(14) + std::string(1, (char)kFlagMinifiedJson) + "ab";
  ASSERT_TRUE(block.parse(one, 3, 1));
  auto record = block.record(0);
  EXPECT_EQ("a", record.id);
  EXPECT_EQ("b", record.body);
  EXPECT_EQ(7u, record.version);
}

TEST(SourceFormatHardening, tenByteVarintWithHighBitsIsRefused) {
  DecodedBlock block;
  std::string overflow(9, (char)0xff);
  overflow.push_back((char)0x7f);  // bits 63 and up set in the tenth byte
  std::string payload = varint(1) + varint(0) + varint(0) + overflow + std::string(1, 0);
  EXPECT_FALSE(block.parse(payload, 0, 1));
  std::string max(9, (char)0xff);
  max.push_back((char)0x01);  // exactly UINT64_MAX, the zigzag of -2^63
  std::string fine = varint(1) + varint(0) + varint(0) + max + std::string(1, 0);
  ASSERT_TRUE(block.parse(fine, 0, 1));
  EXPECT_EQ(1ULL << 63, block.record(0).version);
}

TEST(SourceFormatHardening, lz4BlocksRoundTripAndDocCapSealsBlocks) {
  WriterOptions options;
  options.codec = Codec::LZ4;
  options.blockBytes = 1 << 20;
  options.maxDocsPerBlock = 4;
  StringSink sink;
  FileWriter writer(sink, options, "lz4", 1);
  for (uint32_t i = 0; i < 10; i++) {
    writer.add({"id" + std::to_string(i), std::string(200, (char)('a' + i)), i, kFlagMinifiedJson});
  }
  writer.finish();
  auto file = FileReader::open(sink.bytes);
  ASSERT_TRUE(file.has_value());
  EXPECT_EQ(3u, file->blocks().size());  // 4 + 4 + 2 records
  EXPECT_EQ(10u, file->docCount());
  Codecs codecs;
  DecodedBlock block;
  FileReader::RawBlock raw;
  ASSERT_TRUE(file->rawBlock(0, raw));
  EXPECT_EQ(Codec::LZ4, raw.codec);
  for (uint32_t ord = 0; ord < 10; ord++) {
    auto index = file->blockFor(ord);
    ASSERT_GE(index, 0);
    ASSERT_TRUE(file->readBlock((size_t)index, codecs, block));
    EXPECT_EQ("id" + std::to_string(ord), block.record(ord - block.firstOrdinal).id);
  }
  // The hinted lookup agrees with the search.
  EXPECT_EQ(2, file->blockFor(9, 1));
  EXPECT_EQ(0, file->blockFor(1, 2));
}

TEST(SourceFormatHardening, pendingBytesFollowTheBuffers) {
  StringSink sink;
  FileWriter writer(sink, {}, "ram", 1);
  size_t empty = writer.pendingBytes();
  writer.add({"id", std::string(4000, 'x'), 1, kFlagMinifiedJson});
  EXPECT_GE(writer.pendingBytes(), empty + 4000);
}

// A file name longer than the bytes left once its length varint is read must
// be refused, though the checksum is valid.
TEST(SourceMapRead, fileNameLengthPastTheBodyIsRefused) {
  RAMDir dir;
  std::string out(Postings::LUXIR_HEADER);
  uint64_t format = 3;
  out.append((const char*)&format, sizeof(format));
  out += varint(1) + varint(0) + varint(1);  // one file, no runs, a name of one byte that is not there
  uint64_t sum = XXH3_64bits(out.data(), out.size());
  out.append((const char*)&sum, sizeof(sum));
  Directory::FileCreateOptions options;
  options.expectedSize = out.size();
  auto file = dir.createFile("s01.1__S01", options);
  ASSERT_TRUE(file);
  OutputStream stream(file.get());
  stream.write(out.data(), out.size());
  stream.close();
  dir.finishFile(*file);
  EXPECT_THROW(SourceMap::read(dir, "s01.1__S01", 4), std::runtime_error);
}

TEST(SourceMapRead, rejectsARunPastItsFilesRecords) {
  RAMDir dir;
  SourceMap ok, past;
  ok.addRun(0, 4, ok.fileIndex({"v01.1", 4, 100}), 0);
  past.addRun(0, 4, past.fileIndex({"v01.1", 4, 100}), 1);  // ordinals 1..4 of a 4-record file
  ok.write(dir, "s01.1__S01", nullptr, nullptr);
  past.write(dir, "s02.1__S01", nullptr, nullptr);
  EXPECT_EQ(1u, SourceMap::read(dir, "s01.1__S01", 4).runs.size());
  EXPECT_THROW(SourceMap::read(dir, "s02.1__S01", 4), std::runtime_error);
}

TEST(SourceMapRead, replaceSplitsRunsAndKeepsVersions) {
  RAMDir dir;
  SourceMap map;
  uint32_t base = map.fileIndex({"v01.1", 5, 100});
  map.addRun(0, 5, base, 0);
  uint32_t patch = map.fileIndex({"v02.1", 2, 100});
  map.replace(2, patch, 1, 9);
  map.replace(4, patch, 0, 8);
  map.replace(2, patch, 0, 10);  // again: the newest record and version win
  ASSERT_EQ(4u, map.runs.size());
  uint32_t file = 0, ordinal = 0;
  ASSERT_TRUE(map.locate(1, file, ordinal));
  EXPECT_EQ(base, file);
  EXPECT_EQ(1u, ordinal);
  ASSERT_TRUE(map.locate(3, file, ordinal));
  EXPECT_EQ(3u, ordinal);
  ASSERT_TRUE(map.locate(2, file, ordinal));
  EXPECT_EQ(patch, file);
  EXPECT_EQ(0u, ordinal);
  map.write(dir, "s01.1__S02", nullptr, nullptr);
  auto read = SourceMap::read(dir, "s01.1__S02", 5);
  EXPECT_EQ(10u, read.version(2));
  EXPECT_EQ(8u, read.version(4));
  EXPECT_EQ(0u, read.version(3));
  // Replacing every doc of the first file leaves it unreferenced.
  for (int32_t doc : {0, 1, 3}) read.replace(doc, 1, 0, 11);
  read.dropUnreferencedFiles();
  ASSERT_EQ(1u, read.files.size());
  EXPECT_EQ("v02.1", read.files[0].name);
  EXPECT_THROW(SourceMap::read(dir, "s01.1__S02", 2), std::runtime_error);  // a version past maxDoc
}

// Every other doc of a 10,000-doc segment patched once, across five commit
// files: the map round-trips, and its runs and versions take a few bytes each.
TEST(SourceMapRead, scatteredPatchesRoundTripCompactly) {
  RAMDir dir;
  constexpr int32_t kDocs = 10000;
  SourceMap map;
  map.addRun(0, kDocs, map.fileIndex({"v01.1", (uint32_t)kDocs, 1 << 20}), 0);
  std::vector<SourceReplacement> replaced;
  for (int32_t doc = 0, n = 0; doc < kDocs; doc += 2, n++) {
    uint32_t commit = (uint32_t)(n % 5);
    uint32_t file = map.fileIndex({"v0" + std::to_string(2 + commit) + ".1", kDocs / 10, 1 << 16});
    replaced.push_back({doc, file, (uint32_t)(n / 5), 1000 + commit});
  }
  map.replace(replaced);
  std::vector<FileDescriptor> descriptors;
  map.write(dir, "s01.1__S02", nullptr, &descriptors);
  // Under a quarter of fixed-width entries (16 bytes a run, 12 a version).
  EXPECT_LT(descriptors.front().size, (map.runs.size() * 16 + map.versions.size() * 12) / 4);
  auto read = SourceMap::read(dir, "s01.1__S02", kDocs);
  ASSERT_EQ(map.files.size(), read.files.size());
  ASSERT_EQ(map.runs.size(), read.runs.size());
  for (size_t i = 0; i < map.runs.size(); i++) {
    EXPECT_EQ(map.runs[i].docStart, read.runs[i].docStart);
    EXPECT_EQ(map.runs[i].count, read.runs[i].count);
    EXPECT_EQ(map.runs[i].file, read.runs[i].file);
    EXPECT_EQ(map.runs[i].ordinal, read.runs[i].ordinal);
  }
  EXPECT_EQ(map.versions, read.versions);
  EXPECT_EQ(1003u, read.version(6));
  EXPECT_EQ(0u, read.version(7));
}

TEST(SourceMapRead, replaceKeepsRunsOrderedAcrossGaps) {
  SourceMap map;
  uint32_t base = map.fileIndex({"v01.1", 6, 100});
  map.addRun(0, 2, base, 0);
  map.addRun(4, 2, base, 4);
  uint32_t patch = map.fileIndex({"v02.1", 3, 100});
  SourceReplacement replaced[] = {{1, patch, 0, 5}, {3, patch, 1, 5}, {7, patch, 2, 5}};
  map.replace(replaced);
  std::vector<int32_t> starts;
  for (const auto& run : map.runs) starts.push_back(run.docStart);
  EXPECT_EQ((std::vector<int32_t>{0, 1, 3, 4, 7}), starts);
  EXPECT_EQ(1, map.runs[1].count);  // docs 1 and 3 hold consecutive ordinals but are not adjacent
}

TEST(SourceFiles, namesAreStrict) {
  EXPECT_EQ("v01.3", Postings::getSourceFileName(1, 3));
  EXPECT_EQ("s02.3__S01", Postings::getSourceMapFileName(Postings::segmentKey(2, 3), 1));
  EXPECT_TRUE(isSourceFile("v00.1"));
  EXPECT_TRUE(isSourceFile("v0a.z"));
  EXPECT_TRUE(isSourceFile("v110.12"));
  EXPECT_TRUE(isSourceMapFile("s00.1__S01"));
  EXPECT_TRUE(isSourceFile("v01.1"));       // seq 1: length prefix 0, one digit
  EXPECT_FALSE(isSourceFile("v00"));        // no writer epoch
  EXPECT_FALSE(isSourceFile("v00.0"));      // epochs start at 1
  EXPECT_FALSE(isSourceFile("v100.1"));     // a leading zero digit
  EXPECT_FALSE(isSourceFile("v0.1"));
  EXPECT_FALSE(isSourceMapFile("s00__S01"));
  EXPECT_FALSE(isSourceFile("s00.1_01"));
  EXPECT_FALSE(isSourceFile("version"));
  // Source files are index files, so retirement and the startup sweep reach them,
  // and the epoch in their names is the one the sweep reads.
  EXPECT_TRUE(Manifest::indexFile("v00.1"));
  EXPECT_TRUE(Manifest::indexFile("s00.1__S01"));
  EXPECT_EQ(7u, Manifest::fileEpoch("v01.7"));
  EXPECT_EQ(7u, Manifest::fileEpoch("s03.7__S01"));
  EXPECT_FALSE(Manifest::indexFile("v00.1.tmp"));
  EXPECT_FALSE(Manifest::indexFile("notes.tmp"));
}

}  // namespace luxir::test
