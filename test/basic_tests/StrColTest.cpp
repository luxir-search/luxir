// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0


#include "gtest/gtest.h"
#include "test/LuxirTest.h"
#include "test/TestIndex.h"
#include "test/TestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/NestedTestData.h"
#include "test/SchemaBuilder.h"
#include "test/QueryBuild.h"
#include "luxir/codec/StringDictionary.h"
#include "luxir/index/handler/StrColHandler.h"
#include "luxir/reader/ColumnRange.h"
#include "luxir/reader/StrColReader.h"
#include "luxir/reader/PostingsReader.h"
#include "luxir/search/SortField.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/util/luxir_util.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <format>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

using namespace luxir;
using namespace luxir::test;

class StrColTest : public LuxirTest {
protected:

};


TEST_F(StrColTest, preparedTextBorrowsInput) {
  StrFieldType type("s");
  handler::StringValue<false> value(type);
  std::string longText(300, 'x');
  std::string_view strings[] = {"", "short", longText};
  auto prepared = value.prepareMany(strings, "s");
  EXPECT_EQ(strings, prepared.data());
  EXPECT_EQ(3, prepared.size());
  auto array = coerce::scalarVal(api::ArrStr{strings});
  EXPECT_EQ(strings, value.prepareMany(array, "s").data());
  EXPECT_EQ(longText.data(), value.prepare(strings[2], "s").data());
  ::hpp_proto::bytes_view bytes = std::as_bytes(std::span(longText));
  EXPECT_EQ(longText.data(), value.prepare(bytes, "s").data());
  EXPECT_EQ(longText.data(), value.prepare(coerce::scalarVal(bytes), "s").data());
  EXPECT_EQ(0, value.retainedBytes());

  handler::StringValue<true> packed(type);
  prepared = packed.prepareMany(strings, "s");
  EXPECT_EQ(strings[1].data(), prepared[1].data());
  EXPECT_EQ(PackedTerm::MAX_LEN, prepared[2].size());
  EXPECT_NE(longText.data(), prepared[2].data());
}


TEST_F(StrColTest, basic) {
  {
    // single doc
    TestIndex testIndex;
    TestField f(testIndex, "foo_s");
    f.startIndexing();
    f.add(0, "mystring");
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }

  {
    // multiple docs
    TestIndex testIndex;
    TestField f(testIndex, "foo_s");
    f.startIndexing();
    f.add(0, "ccc");  // ord 3
    f.add(1, "bbb");  // ord 2
    f.add(2, "aaa");  // ord 1
    f.add(3, "bbb");  // ord 2
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(3, f.ord());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(2, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(3, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }

  {
    // sparse docs
    TestIndex testIndex;
    TestField f(testIndex, "foo_s");
    f.startIndexing();
    f.add(5, "ccc");  // ord 3
    f.add(500, "bbb");  // ord 2
    f.add(500000, "aaa");  // ord 1
    f.add(5000000, "bbb");  // ord 2
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(5, f.nextDoc());
    ASSERT_EQ(3, f.ord());
    ASSERT_EQ(500, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(500000, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(5000000, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }
}


TEST_F(StrColTest, basicMerge) {
  // dense merge
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_s");
    f.startIndexing();
    f.add(0, "ccc");  // global ord 3
    f.add(1, "bbb");  // global ord 2
    testIndex.flush();
    f.startIndexing();
    f.add(0, "aaa");  // global ord 1
    f.add(1, "bbb");  // global ord 2
    testIndex.flush();

    // TODO: force reopen of IndexReader since that is what mergeSegments uses?
    testIndex.iw->mergeSegments();

    f.startReading();

    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(3, f.ord());
    ASSERT_EQ(1, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(2, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(3, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }


  // sparse merge
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_s");
    f.startIndexing();
    f.add(10, "ccc");      // global ord 3
    f.add(100000, "bbb");  // global ord 2
    testIndex.flush();
    f.startIndexing();
    f.add(7, "aaa");      // global ord 1
    f.add(70000, "bbb");  // global ord 2
    testIndex.flush();

    // TODO: force reopen of IndexReader since that is what mergeSegments uses?
    testIndex.iw->mergeSegments();

    f.startReading();

    ASSERT_EQ(10, f.nextDoc());
    ASSERT_EQ(3, f.ord());
    ASSERT_EQ(100000, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(100000+1+7, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(100000+1+70000, f.nextDoc());
    ASSERT_EQ(2, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }

}


// The merge queue orders sources by a 16-byte key before comparing whole
// terms; merged ords must still follow byte order for values that tie on that
// key, differ only past it, embed zero bytes, or prefix one another.
TEST_F(StrColTest, mergeOrdersKeyTiesAndZeroBytes) {
  using namespace std::string_literals;
  const std::vector<std::string> values = {
      "a"s, "a\0"s, "a\0\0"s, "a\x01"s, "a\xff"s, "\xff"s, "\xff\0"s,
      "0123456789abcde"s, "0123456789abcdef"s, "0123456789abcdef\0"s,
      "0123456789abcdef0"s, "0123456789abcdeg"s, "0123456789abcdefghij"s,
      "0123456789abcdefghi"s, "0123456789abcdef\xff"s};
  TestIndex testIndex;
  TestField f(testIndex, "foo_s");
  std::vector<size_t> valueOfDoc;
  for (int32_t segment = 0; segment < 3; segment++) {
    f.startIndexing();
    int32_t doc = 0;
    for (size_t i = 0; i < values.size(); i++) {
      if ((i + (size_t) segment) % 3 == 0) continue;
      f.add(doc++, values[i]);
      valueOfDoc.push_back(i);
    }
    testIndex.flush();
  }
  testIndex.iw->mergeSegments();

  std::vector<int64_t> ordOfValue(values.size(), -1);
  f.startReading();
  for (size_t expected = 0; expected < valueOfDoc.size(); expected++) {
    ASSERT_EQ((int64_t) expected, f.nextDoc());
    size_t value = valueOfDoc[expected];
    int64_t ord = f.ord();
    if (ordOfValue[value] < 0) ordOfValue[value] = ord;
    EXPECT_EQ(ordOfValue[value], ord) << "value " << value;
  }
  ASSERT_EQ(-1, f.nextDoc());

  std::vector<size_t> byBytes(values.size());
  std::iota(byBytes.begin(), byBytes.end(), 0);
  std::sort(byBytes.begin(), byBytes.end(),
            [&](size_t a, size_t b) { return values[a] < values[b]; });
  for (size_t i = 1; i < byBytes.size(); i++) {
    EXPECT_LT(ordOfValue[byBytes[i - 1]], ordOfValue[byBytes[i]])
        << "values " << byBytes[i - 1] << " and " << byBytes[i];
  }
}

TEST_F(StrColTest, multiValued) {

  {
    // single doc, single valued (but multi-valued field)
    TestIndex testIndex;
    TestField f(testIndex, "foo_ss");
    f.startIndexing();
    f.add(0, "mystring");
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    ASSERT_EQ(1, f.ord());
    ASSERT_EQ(-1, f.nextDoc());
  }

  {
    // single doc, multi-valued, dense
    TestIndex testIndex;
    TestField f(testIndex, "foo_ss");
    f.startIndexing();
    f.addStrings(0, {"b", "a"});
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(0, f.nextDoc());
    std::vector<int64_t> ords;
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1, 2));
    ASSERT_EQ(-1, f.nextDoc());
  }

  {
    // single doc, multi-valued, sparse (designed to trigger a bug
    // where inverter would think column was dense because numValues==numDocs
    TestIndex testIndex;
    TestField f(testIndex, "foo_ss");
    f.startIndexing();
    f.addStrings(1, {"b", "a"});
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(1, f.nextDoc());
    std::vector<int64_t> ords;
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1, 2));
    ASSERT_EQ(-1, f.nextDoc());
  }

  {
    // multiple docs, multi-valued
    TestIndex testIndex;
    TestField f(testIndex, "foo_ss");
    f.startIndexing();
    f.addStrings(5, {"b", "a"});
    f.addStrings(10, {"c", "c"});  // handle duplicates (or throw an error)
    f.addStrings(15, {"c", "b", "a"});
    testIndex.flush();
    f.startReading();
    ASSERT_EQ(5, f.nextDoc());
    std::vector<int64_t> ords;
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1, 2));
    ASSERT_EQ(10, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(3));
    ASSERT_EQ(15, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1, 2, 3));
    ASSERT_EQ(-1, f.nextDoc());
  }

  // multi-valued dense merge, with one segment being single-valued
  {
    TestIndex testIndex;
    TestField f(testIndex, "foo_ss");
    f.startIndexing();
    f.addStrings(0, {"a"});
    f.addStrings(1, {"c"});
    testIndex.flush();
    f.startIndexing();
    f.addStrings(0, {"c", "b", "a"});
    f.addStrings(1, {"b"});
    testIndex.flush();

    testIndex.iw->mergeSegments();
    f.startReading();
    std::vector<int64_t> ords;
    ASSERT_EQ(0, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1));
    ASSERT_EQ(1, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(3));
    ASSERT_EQ(2, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(1, 2, 3));
    ASSERT_EQ(3, f.nextDoc());
    f.ords(ords);
    ASSERT_EQ(ords, vec_i(2));
    ASSERT_EQ(-1, f.nextDoc());
  }
}

TEST_F(StrColTest, deleteAndMerge) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_s");
  
  // Add documents in first segment
  f.startIndexing();
  f.add(5, "hello");    // will be ord 1
  f.add(7, "world");    // will be ord 2  
  f.add(11, "test");    // will be ord 3
  testIndex.deleteDoc(7);  // delete the middle document
  testIndex.flush();
  
  // Add document in second segment
  f.startIndexing();
  f.add(0, "apple");    // will be doc10 after merge and term will be ord 1tes
  testIndex.flush();
  
  // Merge segments - this should trigger the merge bug
  testIndex.iw->mergeSegments();
  

  f.startReading();
  ASSERT_EQ(5, f.nextDoc());
  ASSERT_EQ(2, f.ord());  // "hello" 
  ASSERT_EQ(10, f.nextDoc());
  ASSERT_EQ(3, f.ord());  // "test"
  ASSERT_EQ(11, f.nextDoc());
  ASSERT_EQ(1, f.ord());  // "test"
  ASSERT_EQ(-1, f.nextDoc());
}

TEST_F(StrColTest, deleteAndMergeMultiValued) {
  TestIndex testIndex;
  TestField f(testIndex, "foo_ss");
  
  // Add documents in first segment
  f.startIndexing();
  f.addStrings(5, {"hello", "world"});    // hello=ord 2, world=ord 6
  f.addStrings(7, {"test", "data", "hello", "string", "banana"});  // both unique terms and terms in other docs.
  f.addStrings(11, {"final", "string"});  // final=ord 3, string=ord 4
  testIndex.deleteDoc(7);  // delete the middle document
  testIndex.flush();
  
  // Add document in second segment
  f.startIndexing();
  f.addStrings(0, {"apple", "banana"});   // apple=ord 1, banana=ord 2 (before global merge)
  testIndex.flush();
  
  testIndex.iw->mergeSegments();
  
  // After merge, global ordinals should be:
  // "apple"=1, "banana"=2, "final"=3, "hello"=4, "string"=5, "world"=6
  // (deleted terms "data" and "test" should not appear)
  
  f.startReading();
  std::vector<int64_t> ords;
  
  ASSERT_EQ(5, f.nextDoc());
  f.ords(ords);
  ASSERT_EQ(ords, vec_i(4, 6));  // "hello"=4, "world"=6
  
  ASSERT_EQ(10, f.nextDoc());  // renumbered from 11
  f.ords(ords);
  ASSERT_EQ(ords, vec_i(3, 5));  // "final"=3, "string"=5
  
  ASSERT_EQ(11, f.nextDoc());  // renumbered from 0 in second segment
  f.ords(ords);
  ASSERT_EQ(ords, vec_i(1, 2));  // "apple"=1, "banana"=2
  
  ASSERT_EQ(-1, f.nextDoc());
}


TEST_F(StrColTest, strColReaderBasic) {
  // Test StrColReader for column-only string storage
  TestIndex testIndex;
  TestField f(testIndex, "description_sc");
  
  // Add documents with some missing values
  f.startIndexing();
  f.add(0, "First document description");
  // Doc 1 has no value
  f.add(2, "Second doc with text");
  f.add(3, "");  // Empty string
  // Doc 4 has no value
  f.add(5, "Final document with a longer description text");
  
  testIndex.flush();
  
  // Now read using StrColReader
  testIndex.initReader();
  auto& segment = testIndex.reader->segments()[0];
  auto& postingsReader = segment.postingsReader();
  auto* fieldReader = postingsReader.fieldInfo("description_sc");
  bool found = (fieldReader != nullptr);
  ASSERT_TRUE(found);
  
  const auto& fieldInfo = *fieldReader;
  
  StrColReader strReader(postingsReader, fieldInfo);
  ASSERT_EQ(4, strReader.docsWithField());  // 4 docs have values (0, 2, 3, 5)
  
  // Iterate through docs with values
  StrColReader::Iterator iter(strReader);
  
  ASSERT_EQ(0, iter.advance(0));
  auto val = iter.value();
  
  ASSERT_EQ("First document description", val);
  
  ASSERT_EQ(2, iter.next());  // Skip doc 1 which has no value
  ASSERT_EQ("Second doc with text", iter.value());
  
  ASSERT_EQ(3, iter.next());
  ASSERT_EQ("", iter.value());  // Empty string
  
  ASSERT_EQ(5, iter.next());  // Skip doc 4
  ASSERT_EQ("Final document with a longer description text", iter.value());
  
  ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  
  // Test advance
  StrColReader::Iterator iter2(strReader);
  ASSERT_EQ(2, iter2.advance(2));
  ASSERT_EQ("Second doc with text", iter2.value());
  
  ASSERT_EQ(5, iter2.advance(4));  // Advance to 4, but doc 4 has no value, so we get doc 5
  ASSERT_EQ("Final document with a longer description text", iter2.value());
  
  // Test static getValues method
  std::vector<int32_t> docIds = {0, 1, 2, 3, 4, 5};
  std::vector<std::pair<int32_t, std::string>> results;
  
  StrColReader::getValues(MemPool::threadLocal(), postingsReader, fieldInfo, docIds,
    [&results](size_t idx, int32_t docid, std::string_view value) {
      results.emplace_back(docid, std::string(value));
    });
  
  ASSERT_EQ(4, results.size());
  ASSERT_EQ(0, results[0].first);
  ASSERT_EQ("First document description", results[0].second);
  ASSERT_EQ(2, results[1].first);
  ASSERT_EQ("Second doc with text", results[1].second);
  ASSERT_EQ(3, results[2].first);
  ASSERT_EQ("", results[2].second);
  ASSERT_EQ(5, results[3].first);
  ASSERT_EQ("Final document with a longer description text", results[3].second);
}


TEST_F(StrColTest, fixedSizeOptimization) {
  // Test that fixed-size strings skip the mono column
  {
    // All strings same size (10 chars)
    TestIndex testIndex;
    TestField f(testIndex, "fixed_sc");

    f.startIndexing();
    f.add(0, "0123456789");
    f.add(1, "abcdefghij");
    f.add(3, "!@#$%^&*()");

    testIndex.flush();

    // Read and verify values
    testIndex.initReader();
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("fixed_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found);

    const auto& fieldInfo = *fieldReader;

    // Test reading with StrColReader
    StrColReader strReader(postingsReader, fieldInfo);

    ASSERT_EQ(nullptr, strReader.getEndValueRankReader());  // No end rank reader for fixed-size strings

    StrColReader::Iterator iter(strReader);

    ASSERT_EQ(0, iter.advance(0));
    ASSERT_EQ("0123456789", iter.value());

    ASSERT_EQ(1, iter.next());
    ASSERT_EQ("abcdefghij", iter.value());

    ASSERT_EQ(3, iter.next());
    ASSERT_EQ("!@#$%^&*()", iter.value());

    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
}

TEST_F(StrColTest, mergeNonIndexedStrCol) {
  // Test merging of non-indexed string columns (column-only storage)
  
  // Simple test first - single doc per segment
  {
    TestIndex testIndex;
    TestField f(testIndex, "simple_sc");
    
    // First segment
    f.startIndexing();
    f.add(0, "First");
    testIndex.flush();
    
    // Verify first segment alone works
    testIndex.initReader();
    auto& seg1 = testIndex.reader->segments()[0];
    auto& pr1 = seg1.postingsReader();
    auto* fr1 = pr1.fieldInfo("simple_sc");
    ASSERT_TRUE((fr1 != nullptr));
    const auto& sfi1 = *fr1;
    // Check the field type and flags
    ASSERT_EQ(FieldType::Type::STRING, sfi1.type) << "Field type should be STRING";
    ASSERT_EQ(FieldType::COLUMN_STORED, sfi1.flags) << "Field flags should be COLUMN_STORED only";
    StrColReader sr1(pr1, sfi1);
    ASSERT_EQ(1, sr1.docsWithField());
    
    // Second segment
    f.startIndexing();
    f.add(0, "Second");
    testIndex.flush();
    
    // Merge segments
    testIndex.iw->mergeSegments();
    
    // Verify merged data
    testIndex.initReader();
    ASSERT_EQ(1, testIndex.reader->segments().size());  // Should have 1 merged segment
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("simple_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found) << "Field simple_sc not found after merge";
    
    const auto& fieldInfo = *fieldReader;
    
    StrColReader strReader(postingsReader, fieldInfo);
    ASSERT_EQ(2, strReader.docsWithField()) << "Expected 2 docs with values after merge";
    
    StrColReader::Iterator iter(strReader);
    
    ASSERT_EQ(0, iter.advance(0));
    ASSERT_EQ("First", iter.value());
    
    ASSERT_EQ(1, iter.next());
    ASSERT_EQ("Second", iter.value());
    
    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
  
  // Basic dense merge
  {
    TestIndex testIndex;
    TestField f(testIndex, "content_sc");
    
    // First segment
    f.startIndexing();
    f.add(0, "First document");
    f.add(1, "Second document with longer text");
    testIndex.flush();
    
    // Second segment
    f.startIndexing();
    f.add(0, "Third doc");
    f.add(1, "Fourth");
    testIndex.flush();
    
    // Merge segments
    testIndex.iw->mergeSegments();
    
    // Verify merged data
    testIndex.initReader();
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("content_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found);
    
    const auto& fieldInfo = *fieldReader;
    
    StrColReader strReader(postingsReader, fieldInfo);
    ASSERT_EQ(4, strReader.docsWithField());
    
    StrColReader::Iterator iter(strReader);
    
    ASSERT_EQ(0, iter.advance(0));
    ASSERT_EQ("First document", iter.value());
    
    ASSERT_EQ(1, iter.next());
    ASSERT_EQ("Second document with longer text", iter.value());
    
    ASSERT_EQ(2, iter.next());
    ASSERT_EQ("Third doc", iter.value());
    
    ASSERT_EQ(3, iter.next());
    ASSERT_EQ("Fourth", iter.value());
    
    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
  
  // Sparse merge
  {
    TestIndex testIndex;
    TestField f(testIndex, "sparse_sc");
    
    // First segment - sparse
    f.startIndexing();
    f.add(10, "Document at 10");
    f.add(100, "Document at 100");
    testIndex.flush();
    
    // Second segment - sparse
    f.startIndexing();
    f.add(5, "Document at 5");
    f.add(50, "Document at 50");
    testIndex.flush();
    
    // Merge segments
    testIndex.iw->mergeSegments();
    
    // Verify merged data
    testIndex.initReader();
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("sparse_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found);
    
    const auto& fieldInfo = *fieldReader;
    
    StrColReader strReader(postingsReader, fieldInfo);
    ASSERT_EQ(4, strReader.docsWithField());
    
    StrColReader::Iterator iter(strReader);
    
    ASSERT_EQ(10, iter.advance(0));
    ASSERT_EQ("Document at 10", iter.value());
    
    ASSERT_EQ(100, iter.next());
    ASSERT_EQ("Document at 100", iter.value());
    
    ASSERT_EQ(106, iter.next());  // 100 + 1 + 5
    ASSERT_EQ("Document at 5", iter.value());
    
    ASSERT_EQ(151, iter.next());  // 100 + 1 + 50
    ASSERT_EQ("Document at 50", iter.value());
    
    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
  
  // Merge with deletions
  {
    TestIndex testIndex;
    TestField f(testIndex, "delete_sc");
    
    // First segment
    f.startIndexing();
    f.add(0, "Keep this");
    f.add(1, "Delete this");
    f.add(2, "Also keep this");
    testIndex.deleteDoc(1);  // Delete middle document
    testIndex.flush();
    
    // Second segment
    f.startIndexing();
    f.add(0, "New document");
    testIndex.flush();
    
    // Merge segments
    testIndex.iw->mergeSegments();
    
    // Verify merged data - deleted doc should not appear
    testIndex.initReader();
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("delete_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found);
    
    const auto& fieldInfo = *fieldReader;
    
    StrColReader strReader(postingsReader, fieldInfo);
    ASSERT_EQ(3, strReader.docsWithField());  // Only 3 docs (deleted one excluded)
    
    StrColReader::Iterator iter(strReader);
    
    ASSERT_EQ(0, iter.advance(0));
    ASSERT_EQ("Keep this", iter.value());
    
    ASSERT_EQ(1, iter.next());  // Doc 2 becomes doc 1 after deletion
    ASSERT_EQ("Also keep this", iter.value());
    
    ASSERT_EQ(2, iter.next());  // New document from second segment
    ASSERT_EQ("New document", iter.value());
    
    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
  
  // Fixed-size optimization preserved during merge
  {
    TestIndex testIndex;
    TestField f(testIndex, "fixed_merge_sc");
    
    // First segment - all 5 chars
    f.startIndexing();
    f.add(0, "12345");
    f.add(1, "abcde");
    testIndex.flush();
    
    // Second segment - all 5 chars
    f.startIndexing();
    f.add(0, "fghij");
    f.add(1, "67890");
    testIndex.flush();
    
    // Merge segments
    testIndex.iw->mergeSegments();
    
    // Verify fixed-size optimization is preserved
    testIndex.initReader();
    auto& segment = testIndex.reader->segments()[0];
    auto& postingsReader = segment.postingsReader();
    auto* fieldReader = postingsReader.fieldInfo("fixed_merge_sc");
    bool found = (fieldReader != nullptr);
    ASSERT_TRUE(found);
    
    const auto& fieldInfo = *fieldReader;
    
    StrColReader strReader(postingsReader, fieldInfo);
    ASSERT_EQ(nullptr, strReader.getEndValueRankReader());  // Should still have no end rank reader
    
    StrColReader::Iterator iter(strReader);
    
    ASSERT_EQ(0, iter.advance(0));
    ASSERT_EQ("12345", iter.value());
    
    ASSERT_EQ(1, iter.next());
    ASSERT_EQ("abcde", iter.value());
    
    ASSERT_EQ(2, iter.next());
    ASSERT_EQ("fghij", iter.value());
    
    ASSERT_EQ(3, iter.next());
    ASSERT_EQ("67890", iter.value());
    
    ASSERT_EQ(StrColReader::Iterator::ENDDOC, iter.next());
  }
}

TEST_F(StrColTest, BasicMultiValuedColumnStoredStrings) {
  CollectionHelper helper;
  
  // Add documents with multi-valued column-stored-only string fields
  {
    auto doc = flatdoc("id_s", "doc1");
    // Add multi-valued _ssc field
    doc.push_back({"tags_ssc", std::vector<std::string>{"programming", "c++", "search"}});
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  {
    auto doc = flatdoc("id_s", "doc2");
    // Add different number of values
    doc.push_back({"tags_ssc", std::vector<std::string>{"java", "database"}});
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  {
    auto doc = flatdoc("id_s", "doc3");
    // Single value in multi-valued field
    doc.push_back({"tags_ssc", std::vector<std::string>{"python"}});
    helper.index(doc, UpdateMessage::COMMIT);
  }
  
  // Search and retrieve the _ssc field
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main").topDocs("q")
      .countLimit()
      .limit(10)
      .allQuery()
      // Request fields including the multi-valued column-stored field
      .fields({"id_s", "tags_ssc"});
  req->execute();
  ASSERT_OK(req);

  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr);
  ASSERT_EQ(3, docs->found.value_or(0));

  // Verify the returned multi-valued fields
  const auto& columns = docs->columns;
  ASSERT_TRUE(columns.contains("tags_ssc"));

  const auto& tagsCol = columns.at("tags_ssc");
  ASSERT_TRUE(std::holds_alternative<luxir::api::ArrArrStr>(tagsCol.kind));
  const auto& multiTags = std::get<luxir::api::ArrArrStr>(tagsCol.kind);

  ASSERT_EQ(3, multiTags.v.size());

  // Find doc1 and verify its tags
  const auto& idCol = std::get<luxir::api::ColStr>(columns.at("id_s").kind);
  for (int i = 0; i < 3; i++) {
    if (idCol.v[i] == "doc1") {
      auto& tags = multiTags.v[i].v;
      ASSERT_EQ(3, tags.size());
      ASSERT_EQ("c++", tags[0]);
      ASSERT_EQ("programming", tags[1]);
      ASSERT_EQ("search", tags[2]);
    } else if (idCol.v[i] == "doc2") {
      auto& tags = multiTags.v[i].v;
      ASSERT_EQ(2, tags.size());
      ASSERT_EQ("database", tags[0]);
      ASSERT_EQ("java", tags[1]);
    } else if (idCol.v[i] == "doc3") {
      auto& tags = multiTags.v[i].v;
      ASSERT_EQ(1, tags.size());
      ASSERT_EQ("python", tags[0]);
    }
  }
}

TEST_F(StrColTest, EmptyAndMissingValues) {
  CollectionHelper helper;
  
  // Document with empty array
  {
    auto doc = flatdoc("id_s", "doc1");
    // Empty array for _ssc field
    doc.push_back({"tags_ssc", std::vector<std::string>{}});
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  // Document with no _ssc field
  {
    auto doc = flatdoc("id_s", "doc2");
    // No tags_ssc field at all
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  // Document with values
  {
    auto doc = flatdoc("id_s", "doc3");
    doc.push_back({"tags_ssc", std::vector<std::string>{"test"}});
    helper.index(doc, UpdateMessage::COMMIT);
  }
  
  // Search and retrieve
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main").topDocs("q")
      .countLimit()
      .limit(10)
      .allQuery()
      .fields({"id_s", "tags_ssc"});
  req->execute();
  ASSERT_OK(req);

  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr);
  ASSERT_EQ(3, docs->found.value_or(0));

  // Verify handling of empty and missing values
  const auto& columns = docs->columns;
  const auto& idCol = std::get<luxir::api::ColStr>(columns.at("id_s").kind);

  if (columns.contains("tags_ssc")) {
    const auto& tagsCol = columns.at("tags_ssc");
    if (std::holds_alternative<luxir::api::ArrArrStr>(tagsCol.kind)) {
      const auto& multiTags = std::get<luxir::api::ArrArrStr>(tagsCol.kind);

      for (int i = 0; i < 3; i++) {
        if (idCol.v[i] == "doc1") {
          // Empty array should still be present but with 0 values
          ASSERT_EQ(0, multiTags.v[i].v.size());
        } else if (idCol.v[i] == "doc2") {
          // Missing field - implementation dependent
          // Either missing or empty array
        } else if (idCol.v[i] == "doc3") {
          ASSERT_EQ(1, multiTags.v[i].v.size());
          ASSERT_EQ("test", multiTags.v[i].v[0]);
        }
      }
    }
  }
}


TEST_F(StrColTest, MultiValuedFixedSizeOptimization) {
  // Test that multi-valued fields with uniform block sizes use fixed-size optimization
  CollectionHelper helper;
  
  // Add documents with multi-valued fields where all values are the same size (5 chars).
  // This exercises the fixed-size path where no endOffsetReader is needed; the per-doc
  // endValueRankReader is still present because it's a multi-valued field.
  {
    auto doc = flatdoc("id_s", "doc1");
    doc.push_back({"uniform_ssc", std::vector<std::string>{"aaaaa", "bbbbb"}});
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  {
    auto doc = flatdoc("id_s", "doc2");
    doc.push_back({"uniform_ssc", std::vector<std::string>{"ccccc", "ddddd"}});
    helper.index(doc, UpdateMessage::NO_COMMIT);
  }
  
  {
    auto doc = flatdoc("id_s", "doc3");
    doc.push_back({"uniform_ssc", std::vector<std::string>{"eeeee", "fffff"}});
    helper.index(doc, UpdateMessage::COMMIT);
  }
  
  // Verify the field was written with fixed-size optimization
  auto indexWriter = helper.getIndexWriter();
  auto reader = indexWriter->snapshots.readers.getReader();
  ASSERT_TRUE(reader != nullptr);
  ASSERT_GT(reader->segments().size(), 0);
  
  auto& segment = reader->segments()[0];
  auto& postingsReader = segment.postingsReader();
  auto* fieldReader = postingsReader.fieldInfo("uniform_ssc");
  bool found = (fieldReader != nullptr);
  ASSERT_TRUE(found);
  
  const auto& fieldInfo = *fieldReader;
  
  const auto* bytes = fieldInfo.bytesColumn();
  ASSERT_TRUE(bytes);
  EXPECT_EQ(5, fieldInfo.bytesStride());
  EXPECT_FALSE(bytes->endOffsets);
  EXPECT_TRUE(fieldInfo.endValueRanks());
  
  // Verify we can still read the values correctly
  auto req = localReq(luxirNode->getSearchEngine());
  req->collection("main").topDocs("q")
      .countLimit()
      .limit(10)
      .allQuery()
      .fields({"id_s", "uniform_ssc"});
  req->execute();
  ASSERT_OK(req);

  const auto* docs = req->docList("q");
  ASSERT_NE(docs, nullptr);
  ASSERT_EQ(3, docs->found.value_or(0));

  // Verify the values are correct
  const auto& columns = docs->columns;
  ASSERT_TRUE(columns.contains("uniform_ssc"));
  const auto& uniformCol = columns.at("uniform_ssc");
  ASSERT_TRUE(std::holds_alternative<luxir::api::ArrArrStr>(uniformCol.kind));
  const auto& multiUniform = std::get<luxir::api::ArrArrStr>(uniformCol.kind);

  ASSERT_EQ(3, multiUniform.v.size());

  // Check each document has the expected values
  for (int i = 0; i < 3; i++) {
    auto& vals = multiUniform.v[i].v;
    ASSERT_EQ(2, vals.size());
    ASSERT_EQ(5, vals[0].size());
    ASSERT_EQ(5, vals[1].size());
  }
}

TEST_F(StrColTest, DocValuesManyValuesPerDoc) {
  // Exercise StrColReader::DocValues on both the variable-size and fixed-size paths
  // with enough values per doc to cross MonoReader::BulkValues' 128-value sub-block
  // boundary, catching regressions in block cache management.
  constexpr int N = 300;

  CollectionHelper helper;
  SchemaBuilder schema;
  for (auto name : {"chunks_ssc", "uniform_ssc"}) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.index = api::FieldDef::IndexMode::NONE;
    field.column = true;
    field.multi = api::FieldDef::MultiMode::ARRAY;
  }
  schema.set(helper.collection());

  // Variable-size: every value has a different length (1..N).
  std::vector<std::string> varValues;
  varValues.reserve(N);
  for (int i = 0; i < N; i++) {
    varValues.emplace_back((size_t)(i + 1), (char)('a' + (i % 26)));
  }

  // Fixed-size: all values same size, different content.
  std::vector<std::string> fixValues;
  fixValues.reserve(N);
  for (int i = 0; i < N; i++) {
    std::string v(8, '\0');
    for (int j = 0; j < 8; j++) v[j] = (char)('a' + ((i + j) % 26));
    fixValues.emplace_back(std::move(v));
  }

  {
    auto doc = flatdoc("id_s", "doc1");
    doc.push_back({"chunks_ssc", varValues});
    doc.push_back({"uniform_ssc", fixValues});
    helper.index(doc, UpdateMessage::COMMIT);
  }

  auto indexWriter = helper.getIndexWriter();
  auto reader = indexWriter->snapshots.readers.getReader();
  ASSERT_TRUE(reader != nullptr);
  ASSERT_GT(reader->segments().size(), 0);
  auto& segment = reader->segments()[0];
  auto& postingsReader = segment.postingsReader();

  // Variable-size path: endOffsetReader present; BulkValues wraps MonoReader::BulkValues.
  {
    auto* fr = postingsReader.fieldInfo("chunks_ssc");
    ASSERT_TRUE((fr != nullptr));
    const auto& sfi = *fr;
    ASSERT_TRUE(sfi.bytesColumn()->endOffsets) << "expected endOffsetReader for variable-size";

    StrColReader strReader(postingsReader, sfi);
    ASSERT_EQ((int64_t)N, strReader.numValues());
    ASSERT_TRUE(strReader.multiValued());
    ASSERT_FALSE(strReader.isFixedSize());

    StrColReader::DocValues docValues(strReader);
    for (int i = 0; i < N; i++) {
      ASSERT_EQ(varValues[i], docValues.valueAt(i)) << "variable-size valueAt mismatch at " << i;
    }
    // Non-sequential access: skipping forward, jumping back, to exercise cache-miss paths.
    ASSERT_EQ(varValues[250], docValues.valueAt(250));
    ASSERT_EQ(varValues[50],  docValues.valueAt(50));
    ASSERT_EQ(varValues[251], docValues.valueAt(251));
  }

  // Fixed-size path: no endOffsetReader; BulkValues uses pointer arithmetic.
  {
    auto* fr = postingsReader.fieldInfo("uniform_ssc");
    ASSERT_TRUE((fr != nullptr));
    const auto& sfi = *fr;
    const auto* bytes = sfi.bytesColumn();
    ASSERT_TRUE(bytes);
    EXPECT_FALSE(bytes->endOffsets);
    EXPECT_EQ(8, sfi.bytesStride());

    StrColReader strReader(postingsReader, sfi);
    ASSERT_TRUE(strReader.isFixedSize());
    ASSERT_EQ(8, strReader.fixedValueSize());

    StrColReader::DocValues docValues(strReader);
    for (int i = 0; i < N; i++) {
      ASSERT_EQ(fixValues[i], docValues.valueAt(i)) << "fixed-size valueAt mismatch at " << i;
    }
  }
}


TEST_F(StrColTest, columnOnlyModesNormalizeAndMerge) {
  for (bool array : {false, true}) for (bool normalize : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = api::FieldDef::FieldClass::STRING;
    field.index = api::FieldDef::IndexMode::NONE;
    field.column = true;
    field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
    if (normalize) schema.normalizer(field, {"nfkc_cf"});
    schema.set(helper.collection());
    std::vector<std::string> expected{"z", "B", "b", "", "A", "B", "\xc3\x89", "\xc3\xa9"};
    ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", expected), UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", "Q"), UpdateMessage::NO_COMMIT).success);
    ASSERT_TRUE(helper.index(flatdoc("id", "c", "value", vecs()), UpdateMessage::NO_COMMIT).success);
    ASSERT_TRUE(helper.index(flatdoc("id", "d"), UpdateMessage::COMMIT).success);
    ASSERT_TRUE(helper.index(flatdoc("id", "e", "value", vec_i(2, 10, 2)), UpdateMessage::COMMIT).success);
    if (normalize) expected = {"z", "b", "b", "", "a", "b", "\xc3\xa9", "\xc3\xa9"};
    if (!array) {
      std::ranges::sort(expected);
      expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
    }
    for (int merge = 0; merge < 2; merge++) {
      auto req = localReq(helper.getSearchEngine());
      auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id", "value"});
      qb::sort(top, "id", qb::ASC);
      req->execute(false);
      ASSERT_OK(req);
      const auto& rows = std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v;
      ASSERT_EQ(5u, rows.size());
      EXPECT_EQ(expected, std::vector<std::string>(rows[0].v.begin(), rows[0].v.end()));
      EXPECT_EQ(normalize ? "q" : "Q", rows[1].v[0]);
      EXPECT_TRUE(rows[2].v.empty());
      EXPECT_TRUE(rows[3].v.empty());
      EXPECT_EQ(array ? (std::vector<std::string>{"2", "10", "2"})
          : (std::vector<std::string>{"10", "2"}),
          std::vector<std::string>(rows[4].v.begin(), rows[4].v.end()));
      auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
      for (auto& segment : reader->segments()) {
        auto* info = segment.postingsReader().fieldInfo("value");
        ASSERT_NE(nullptr, info);
        EXPECT_EQ(array, (info->flags & FieldType::MULTI_ARRAY) != 0);
      }
      if (!merge) {
        CollectionHelper::UpdateBuilder update;
        update.commit(true, 1);
        ASSERT_TRUE(helper.submit(update).success);
      }
    }
  }
}

TEST_F(StrColTest, columnOnlySortSelectsExtrema) {
  for (bool array : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = api::FieldDef::FieldClass::STRING;
    field.index = api::FieldDef::IndexMode::NONE;
    field.column = true;
    field.multi = array ? api::FieldDef::MultiMode::ARRAY : api::FieldDef::MultiMode::SET;
    schema.set(helper.collection());
    helper.index(flatdoc("id", "missing"), UpdateMessage::COMMIT);
    helper.index(flatdoc("id", "empty", "value", vecs(""), "ref_ss", vecs("")), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "left", "value", vecs("m", "z", "m"), "ref_ss", vecs("m", "z", "m")), UpdateMessage::COMMIT);
    helper.index(flatdoc("id", "right", "value", vecs("y", "a", "y"), "ref_ss", vecs("y", "a", "y")), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "single", "value", "b", "ref_ss", "b"), UpdateMessage::NO_COMMIT);
    helper.index(flatdoc("id", "emptyArray", "value", vecs()), UpdateMessage::COMMIT);
    for (int merge = 0; merge < 2; merge++) {
      for (bool parallel : {false, true}) for (auto dir : {qb::ASC, qb::DESC}) for (int limit : {2, -1}) {
        auto run = [&](std::string_view name) {
          auto req = localReq(helper.getSearchEngine());
          auto& top = req->collection("main").topDocs("q").allQuery().limit(limit).fields({"id"});
          qb::sort(top, name, dir);
          req->execute(parallel);
          EXPECT_TRUE(req->ok()) << req->errorMsg();
          auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
          return std::vector<std::string>(ids.begin(), ids.end());
        };
        EXPECT_EQ(run("ref_ss"), run("value"));
      }
      if (!merge) {
        CollectionHelper::UpdateBuilder update;
        update.commit(true, 1);
        ASSERT_TRUE(helper.submit(update).success);
      }
    }
  }
}

TEST_F(StrColTest, coercionFailureRetainsAccountedScratchWithoutAppending) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE;
  field.column = true;
  schema.normalizer(field, {"nfkc_cf"});
  schema.set(helper.collection());
  auto iw = helper.getIndexWriter();
  auto& inverter = iw->obtainInverter();
  // Exercise the physical handler's validation independently of the logical
  // input dispatcher, which rejects this shape before materialization.
  inverter.getIndexHandler("value");
  auto& input = *inverter.indexHandlers.at("value");
  std::string large(100000, 'A');
  std::array<api::Val, 2> elements;
  elements[0].kind = std::string_view(large);
  elements[1].kind = int64_t{2};
  api::Val value;
  value.kind = api::ArrVal{.v = elements};
  inverter.startDoc();
  size_t before = inverter.extraRamBytes;
  EXPECT_THROW(input.index(inverter, value), DocumentError);
  EXPECT_GE(inverter.extraRamBytes - before, large.size());
  inverter.deleteDoc(inverter.getDoc());
  inverter.finishDoc();
  inverter.startDoc();
  input.index(inverter, std::string_view("OK"));
  inverter.finishDoc();
  iw->releaseInverter(inverter, true);
  helper.commit();
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().fields({"value"});
  req->execute(false);
  ASSERT_OK(req);
  EXPECT_EQ("ok", std::get<api::ColStr>(req->docList("q")->columns.at("value").kind).v[0]);
}

TEST_F(StrColTest, materializationScratchIsAccountedAndReused) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE;
  field.column = true;
  field.multi = api::FieldDef::MultiMode::SET;
  schema.normalizer(field, {"nfkc_cf"});
  schema.set(helper.collection());
  auto iw = helper.getIndexWriter();
  auto& inverter = iw->obtainInverter();
  auto& input = inverter.getIndexHandler("value");
  std::string token(128, 'A');
  std::vector<std::string_view> values(1000, token);
  size_t before = inverter.extraRamBytes;
  inverter.startDoc();
  input.index(inverter, values);
  inverter.finishDoc();
  size_t retained = inverter.extraRamBytes;
  EXPECT_GE(retained - before, values.size() * (sizeof(std::string_view) + token.size()));
  inverter.startDoc();
  input.index(inverter, values);
  inverter.finishDoc();
  EXPECT_LE(inverter.extraRamBytes, retained + token.size()); // Only column bytes may grow.
  iw->releaseInverter(inverter, true);
  helper.commit();
}

TEST_F(StrColTest, scalarIndexingKeepsArrayScratchAccounted) {
  for (bool indexed : {false, true}) {
    CollectionHelper helper;
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = api::FieldDef::FieldClass::STRING;
    field.index = indexed ? api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
    field.column = true;
    field.multi = api::FieldDef::MultiMode::SET;
    schema.set(helper.collection());
    auto iw = helper.getIndexWriter();
    auto& inverter = iw->obtainInverter();
    auto& input = inverter.getIndexHandler("value");
    std::string token(300, 'a');
    std::vector<std::string_view> values(1000, token);
    inverter.startDoc();
    input.index(inverter, values);
    inverter.finishDoc();
    size_t retained = inverter.extraRamBytes;
    EXPECT_GE(retained, values.size() * sizeof(std::string_view));
    inverter.startDoc();
    input.index(inverter, coerce::scalarVal(std::string_view("scalar")));
    inverter.finishDoc();
    EXPECT_GE(inverter.extraRamBytes, retained);
    iw->releaseInverter(inverter, true);
    helper.commit();
  }
}

TEST_F(StrColTest, modeChangesUseSegmentModeBeforeAndAfterMerge) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE;
  field.column = true;
  field.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  helper.index(flatdoc("id", "a", "value", vecs("m", "z", "a", "m")), UpdateMessage::COMMIT);
  field.multi = api::FieldDef::MultiMode::SET;
  schema.set(helper.collection());
  helper.index(flatdoc("id", "b", "value", vecs("y", "b", "x")), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "c", "value", vecs("n", "c", "u")), UpdateMessage::COMMIT);
  for (int merge = 0; merge < 2; merge++) {
    for (auto dir : {qb::ASC, qb::DESC}) {
      auto req = localReq(helper.getSearchEngine());
      auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id", "value"});
      qb::sort(top, "value", dir);
      req->execute(false);
      ASSERT_OK(req);
      auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
      EXPECT_EQ((std::vector<std::string>{"a", "b", "c"}), std::vector<std::string>(ids.begin(), ids.end()));
      auto rows = std::get<api::ArrArrStr>(req->docList("q")->columns.at("value").kind).v;
      EXPECT_EQ((vecs("m", "z", "a", "m")), std::vector<std::string>(rows[0].v.begin(), rows[0].v.end()));
      EXPECT_EQ((vecs("b", "x", "y")), std::vector<std::string>(rows[1].v.begin(), rows[1].v.end()));
    }
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    ASSERT_EQ(merge ? 1u : 3u, reader->segments().size());
    for (size_t i = 0; i < reader->segments().size(); i++) {
      auto& segment = reader->segments()[i];
      const auto& columnInfo = *segment.postingsReader().fieldInfo("value");
      StrColReader column(segment.postingsReader(), columnInfo);
      EXPECT_EQ(i != 0, column.multiSet()); // A mixed merge conservatively carries ARRAY.
    }
    if (!merge) {
      CollectionHelper::UpdateBuilder update;
      update.commit(true, 1);
      ASSERT_TRUE(helper.submit(update).success);
    }
  }
}

TEST_F(StrColTest, mergeSingleAndMultiBytesColumn) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& field = schema.field("value");
  field.type = api::FieldDef::FieldClass::STRING;
  field.index = api::FieldDef::IndexMode::NONE;
  field.multi = api::FieldDef::MultiMode::SINGLE;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "value", "single"), UpdateMessage::COMMIT).success);
  field.multi = api::FieldDef::MultiMode::ARRAY;
  schema.set(helper.collection());
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "value", vecs("longer", "x", "longer")), UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  writer->mergeSegments();

  auto reader = writer->snapshots.readers.getReader();
  ASSERT_EQ(1u, reader->segments().size());
  auto& postings = reader->segments()[0].postingsReader();
  const auto& info = *postings.fieldInfo("value");
  std::array<std::vector<std::string>, 2> actual;
  StrColReader::getMultiValues(MemPool::threadLocal(), postings, info, std::array{0, 1},
      [&](size_t i, int32_t, std::string_view value, int64_t, int64_t) { actual[i].emplace_back(value); });
  EXPECT_EQ(vecs("single"), actual[0]);
  EXPECT_EQ(vecs("longer", "x", "longer"), actual[1]);
}

TEST_F(StrColTest, singleColumnEmptyStringSortsBeforeMissingDescending) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "missing"), UpdateMessage::COMMIT);
  helper.index(flatdoc("id", "empty", "value_sc", ""), UpdateMessage::NO_COMMIT);
  helper.index(flatdoc("id", "value", "value_sc", "x"), UpdateMessage::COMMIT);
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(-1).fields({"id"});
  qb::sort(top, "value_sc", qb::DESC);
  req->execute(true);
  ASSERT_OK(req);
  auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
  EXPECT_EQ((vecs("value", "empty", "missing")), std::vector<std::string>(ids.begin(), ids.end()));
}

namespace {

// Each segment's column of `field`.
std::vector<field_parts::BytesColumn> bytesColumns(CollectionHelper& helper, std::string_view field) {
  std::vector<field_parts::BytesColumn> columns;
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (const auto& segment : reader->segments()) {
    const auto* info = segment.postingsReader().fieldInfo(field);
    if (info && info->bytesColumn()) columns.push_back(*info->bytesColumn());
  }
  return columns;
}

// Every live doc's values of `field`, by id.
std::map<std::string, std::vector<std::string>> fetchValues(CollectionHelper& helper, std::string_view field) {
  auto req = localReq(helper.getSearchEngine());
  req->collection("main").topDocs("q").allQuery().limit(10000).fields({"id", std::string(field)});
  req->execute(false);
  EXPECT_OK(req);
  std::map<std::string, std::vector<std::string>> values;
  for (const auto& batch : req->responses) {
    const auto* list = batch->proto.ops.at("q")->docList();
    auto ids = std::get<api::ColStr>(list->columns.at("id").kind).v;
    const auto& column = list->columns.at(field).kind;
    for (size_t i = 0; i < ids.size(); i++) {
      auto& row = values[std::string(ids[i])];
      if (const auto* single = std::get_if<api::ColStr>(&column)) {
        row.emplace_back(single->v[i]);
      } else {
        for (auto value : std::get<api::ArrArrStr>(column).v[i].v) row.emplace_back(value);
      }
    }
  }
  return values;
}

}  // namespace

TEST_F(StrColTest, repeatedValuesWriteADictionaryThroughFlushAndMerge) {
  CollectionHelper helper;
  std::map<std::string, std::map<std::string, std::vector<std::string>>> expected;
  const std::vector<std::string> tags = vecs("t0", "t1", "t2", "t3", "t4", "t5", "t6", "t7", "t8", "t9");
  for (int segment = 0; segment < 3; segment++) {
    std::vector<Doc> docs;
    for (int i = segment * 2000; i < (segment + 1) * 2000; i++) {
      auto id = std::to_string(i);
      auto path = std::string((size_t)(i % 7 + 1), (char)('a' + i % 7));
      auto flag = std::string(1, (char)('x' + i % 3));
      auto unique = "u" + std::to_string(i * 7919);
      std::vector<std::string> set{tags[(size_t)i % 10], tags[(size_t)(i / 10) % 10]};
      std::ranges::sort(set);
      set.erase(std::unique(set.begin(), set.end()), set.end());
      auto doc = flatdoc("id", id, "path_sc", path, "flag_sc", flag, "same_sc", "same", "empty_sc", "",
                         "unique_sc", unique, "tags_ssc", set, "path_s", path, "tags_ss", set);
      if (i % 4) {
        auto optional = std::to_string(i % 3);
        appendFlat(doc, "opt_sc", optional, "opt_s", optional);
      }
      docs.push_back(std::move(doc));
      expected["path_sc"][id] = {path};
      expected["flag_sc"][id] = {flag};
      expected["same_sc"][id] = {"same"};
      expected["empty_sc"][id] = {""};
      expected["unique_sc"][id] = {unique};
      expected["tags_ssc"][id] = set;
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }

  auto check = [&](size_t segments) {
    for (const auto& column : bytesColumns(helper, "path_sc")) {
      EXPECT_EQ(7u, column.entries);
      EXPECT_TRUE(column.endOffsets);  // Entries of different sizes.
      EXPECT_GT(column.ords.valuesBytes, 0u);
    }
    for (const auto& column : bytesColumns(helper, "flag_sc")) {
      EXPECT_EQ(3u, column.entries);
      EXPECT_FALSE(column.endOffsets);  // One fixed stride.
    }
    for (const auto& column : bytesColumns(helper, "same_sc")) {
      EXPECT_EQ(1u, column.entries);
      EXPECT_EQ(0u, column.ords.valuesBytes);  // A single entry stores constant blocks: no payload.
    }
    for (const auto& column : bytesColumns(helper, "unique_sc")) EXPECT_FALSE(column.dictionary());
    for (const auto& column : bytesColumns(helper, "tags_ssc")) EXPECT_EQ(10u, column.entries);
    EXPECT_EQ(segments, bytesColumns(helper, "path_sc").size());
    for (const auto& [field, values] : expected) EXPECT_EQ(values, fetchValues(helper, field)) << field;
    // A full top-k compares candidates with its bottom by entry; the indexed
    // copies of the same values sort by term ordinal.
    for (auto [column, indexed] : {std::pair{"path_sc", "path_s"}, {"tags_ssc", "tags_ss"}, {"opt_sc", "opt_s"}}) {
      for (auto dir : {qb::ASC, qb::DESC}) {
        auto top = [&](const char* field) {
          auto req = localReq(helper.getSearchEngine());
          auto& q = req->collection("main").topDocs("q").allQuery().limit(25).fields({"id"});
          qb::sort(q, field, dir);
          req->execute(false);
          EXPECT_OK(req);
          auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
          return std::vector<std::string>(ids.begin(), ids.end());
        };
        EXPECT_EQ(top(indexed), top(column)) << column << (dir == qb::ASC ? " asc" : " desc");
      }
    }
  };
  check(3);

  std::vector<std::string> deletes;
  for (int i = 0; i < 6000; i += 5) {
    deletes.push_back(std::to_string(i));
    for (auto& [field, values] : expected) values.erase(std::to_string(i));
  }
  ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  check(1);

  // Sorting reads entries in their byte order.
  auto req = localReq(helper.getSearchEngine());
  auto& top = req->collection("main").topDocs("q").allQuery().limit(10000).fields({"path_sc"});
  qb::sort(top, "path_sc", qb::DESC);
  req->execute(false);
  ASSERT_OK(req);
  std::vector<std::string> sorted;
  for (const auto& batch : req->responses) {
    for (auto value : std::get<api::ColStr>(batch->proto.ops.at("q")->docList()->columns.at("path_sc").kind).v)
      sorted.emplace_back(value);
  }
  ASSERT_EQ(expected["path_sc"].size(), sorted.size());
  EXPECT_TRUE(std::ranges::is_sorted(sorted, std::greater<>()));
}

// Eight one-byte entries take bit_width(7) = 3 bits per value, so their
// dictionary fits half the plain bytes; four bits per value would not.
TEST_F(StrColTest, powerOfTwoEntriesWriteADictionaryThroughFlushAndMerge) {
  auto docsFrom = [](int first, int count, std::map<std::string, std::vector<std::string>>& expected) {
    std::vector<Doc> docs;
    for (int i = first; i < first + count; i++) {
      auto value = std::string(1, (char)('a' + i % 8));
      docs.push_back(flatdoc("id", std::to_string(i), "v_sc", value));
      expected[std::to_string(i)] = {value};
    }
    return docs;
  };
  auto check = [](CollectionHelper& helper, size_t segments, const auto& expected) {
    auto columns = bytesColumns(helper, "v_sc");
    ASSERT_EQ(segments, columns.size());
    for (const auto& column : columns) {
      EXPECT_EQ(8u, column.entries);
      EXPECT_LE(column.ords.valuesBytes, 1536u);
    }
    EXPECT_EQ(expected, fetchValues(helper, "v_sc"));
  };

  {
    CollectionHelper helper;
    std::map<std::string, std::vector<std::string>> expected;
    auto docs = docsFrom(0, 4096, expected);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    check(helper, 1, expected);
  }

  CollectionHelper helper;
  std::map<std::string, std::vector<std::string>> expected;
  for (int first : {0, 2048}) {
    auto docs = docsFrom(first, 2048, expected);
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  check(helper, 2, expected);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  check(helper, 1, expected);
}

// A damaged ordinal block descriptor fails the read rather than selecting a
// byte outside the payload or an entry outside the dictionary.
TEST_F(StrColTest, damagedDictionaryDescriptorsAreCorrupt) {
  TestIndex index;
  TestField pair(index, "pair_sc");
  TestField same(index, "same_sc");
  pair.startIndexing();
  same.startIndexing();
  for (int32_t doc = 0; doc < 100; doc++) {
    pair.add(doc, doc % 2 ? "bb" : "aa");
    same.add(doc, "cc");
  }
  index.flush();
  auto info = readDurableIndexInfo(index.dir);
  SegmentCore core(index.dir, info->segments[0].seg_id, info->segments[0].creator_epoch);
  auto& postings = core.rootReader();
  using Record = OrdColumnFormat::PredictedBlockInfo;
  auto expectCorrupt = [&](std::string_view field, auto&& damage) {
    SCOPED_TRACE(field);
    const auto& record = *postings.fieldInfo(field);
    const auto& column = *record.bytesColumn();
    ASSERT_TRUE(column.dictionary());
    auto view = core.slice(field_parts::ordBlockMetadata(column, record.numValues), PartKind::COLUMN_INDEX);
    ASSERT_EQ(sizeof(Record), view.size());
    auto* descriptor = const_cast<char*>(view.data());
    Record saved;
    std::memcpy(&saved, descriptor, sizeof(saved));
    auto restore = scope_guard([&] { std::memcpy(descriptor, &saved, sizeof(saved)); });
    StrColReader reader(postings, record);
    EXPECT_EQ(0, reader.entryOf(0));
    Record damaged = saved;
    damage(damaged);
    std::memcpy(descriptor, &damaged, sizeof(damaged));
    EXPECT_THROW(reader.entryOf(0), SegmentCorruptError);
  };
  expectCorrupt("pair_sc", [](Record& r) { r.bits = 33; });
  expectCorrupt("pair_sc", [](Record& r) { r.payloadOffset = 14; });
  expectCorrupt("pair_sc", [](Record& r) { r = {0, 0, 0, 0}; });
  expectCorrupt("pair_sc", [](Record& r) { r = {0, 3, 0, 0}; });
  expectCorrupt("same_sc", [](Record& r) { r.bits = 1; });
  expectCorrupt("same_sc", [](Record& r) { r.intercept = 0; });
}

TEST_F(StrColTest, mergeKeepsOnlyTheEntriesOfLiveValues) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 1000; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "value_sc", i < 10 ? "rare" : "common"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "last", "value_sc", "common"), UpdateMessage::COMMIT).success);
  ASSERT_EQ(2u, bytesColumns(helper, "value_sc")[0].entries);
  std::vector<std::string> rare;
  for (int i = 0; i < 10; i++) rare.push_back(std::to_string(i));
  ASSERT_TRUE(helper.deleteByIds(rare, UpdateMessage::COMMIT).success);
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  auto columns = bytesColumns(helper, "value_sc");
  ASSERT_EQ(1u, columns.size());
  EXPECT_EQ(1u, columns[0].entries);
  EXPECT_EQ(991u * 6, columns[0].valueBytes);
  auto values = fetchValues(helper, "value_sc");
  EXPECT_EQ(991u, values.size());
  EXPECT_EQ(vecs("common"), values["last"]);
}

TEST_F(StrColTest, mergeFoldsSmallPlainInputsIntoADictionary) {
  CollectionHelper helper;
  // Two distinct values do not pay for a dictionary alone.
  ASSERT_TRUE(helper.index(flatdoc("id", "a", "value_sc", "alpha"), UpdateMessage::NO_COMMIT).success);
  ASSERT_TRUE(helper.index(flatdoc("id", "b", "value_sc", "beta"), UpdateMessage::COMMIT).success);
  std::vector<Doc> docs;
  for (int i = 0; i < 1000; i++) {
    docs.push_back(flatdoc("id", std::to_string(i), "value_sc", i % 2 ? "gamma" : "alpha"));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto columns = bytesColumns(helper, "value_sc");
  ASSERT_EQ(2u, columns.size());
  EXPECT_FALSE(columns[0].dictionary());
  EXPECT_TRUE(columns[1].dictionary());

  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  columns = bytesColumns(helper, "value_sc");
  ASSERT_EQ(1u, columns.size());
  EXPECT_EQ(3u, columns[0].entries);
  auto values = fetchValues(helper, "value_sc");
  EXPECT_EQ(vecs("alpha"), values["a"]);
  EXPECT_EQ(vecs("beta"), values["b"]);
  EXPECT_EQ(vecs("gamma"), values["1"]);
}

TEST_F(StrColTest, mergeRefusesToMixIndexedAndColumnOnlySegments) {
  for (bool indexedFirst : {false, true}) {
    CollectionHelper helper;
    helper.clear();
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = true;
    for (bool indexed : {indexedFirst, !indexedFirst}) {
      field.index = indexed ? api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
      schema.set(helper.collection());
      // Only column-only segments have "a", which shifts the field's ordinal.
      auto doc = indexed ? flatdoc("id", "indexed", "value", "y") : flatdoc("id", "plain", "a_i", 1, "value", "x");
      ASSERT_TRUE(helper.index(doc, UpdateMessage::COMMIT).success);
    }
    auto writer = helper.getIndexWriter();
    auto before = readDurableIndexInfo(writer->dir);
    ASSERT_EQ(2u, before->segments.size());
    CollectionHelper::UpdateBuilder merge;
    merge.add(flatdoc("id", "committed", "value", "z"));
    ExpectLog quiet("Cannot merge segments that index the string field 'value'");
    auto refused = helper.submit(merge.commit(true, 1));
    EXPECT_FALSE(refused.success);
    EXPECT_EQ(ErrorKind::FAILED_PRECONDITION, refused.error_kind);
    EXPECT_EQ("mixed_string_storage", refused.error_code);
    EXPECT_TRUE(refused.error_message.contains("'value'")) << refused.error_message;
    EXPECT_TRUE(refused.error_message.contains("Data commit succeeded")) << refused.error_message;
    auto after = readDurableIndexInfo(writer->dir);
    ASSERT_EQ(3u, after->segments.size());
    for (const auto& seg : before->segments) {
      EXPECT_TRUE(std::ranges::contains(after->segments, seg.seg_id, &api::SegmentInfo::seg_id));
    }
    auto failure = writer->testLastMergeFailure();
    ASSERT_TRUE(failure);
    EXPECT_EQ("select_sources", failure->phase);
    EXPECT_EQ(0u, failure->outputSegId);
    EXPECT_EQ(3u, failure->sourceSegIds.size());

    writer->setMergeFactor(3);
    writer->testDrain();
    EXPECT_EQ(2u, helper.durableSegmentCount());
    auto values = fetchValues(helper, "value");
    EXPECT_EQ(vecs("x"), values["plain"]);
    EXPECT_EQ(vecs("y"), values["indexed"]);
    EXPECT_EQ(vecs("z"), values["committed"]);
  }
}

TEST_F(StrColTest, mixedLevelMergesBothLayouts) {
  for (bool indexedFirst : {false, true}) {
    SCOPED_TRACE(indexedFirst);
    CollectionHelper helper;
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(5);
    SchemaBuilder schema;
    auto& field = schema.field("value");
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = true;
    std::map<std::string, std::vector<std::string>> expected;
    auto add = [&](int i) {
      auto id = std::to_string(i);
      auto value = "value" + id;
      ASSERT_TRUE(helper.index(flatdoc("id", id, "value", value), UpdateMessage::COMMIT).success);
      writer->testDrain();
      expected[id] = vecs(value);
    };
    for (int i = 0; i < 5; ++i) {
      if (i == 0 || i == 2) {
        field.index = (i == 0 ? indexedFirst : !indexedFirst) ?
            api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
        schema.set(helper.collection());
      }
      add(i);
    }
    auto layouts = [&] {
      std::vector<std::pair<int32_t, bool>> out;
      auto reader = writer->snapshots.readers.getReader();
      for (const auto& seg : reader->segments()) {
        const auto* info = seg.postingsReader().fieldInfo("value");
        EXPECT_NE(nullptr, info);
        if (info) out.emplace_back(seg.postingsReader().maxDoc(), (bool)info->ordColumn());
      }
      std::ranges::sort(out);
      return out;
    };
    EXPECT_EQ((std::vector<std::pair<int32_t, bool>>{{1, !indexedFirst}, {1, !indexedFirst},
                                                   {1, !indexedFirst}, {2, indexedFirst}}), layouts());
    add(5);
    EXPECT_EQ((std::vector<std::pair<int32_t, bool>>{{2, indexedFirst}, {4, !indexedFirst}}), layouts());
    EXPECT_EQ(expected, fetchValues(helper, "value"));
    EXPECT_FALSE(writer->testLastMergeFailure());
  }
}

// After an `index` change a string field is terms in some segments and a
// bytes column, dictionary or plain, in others. A sort reads each segment in
// its own layout, so every document sorts by its value.
TEST_F(StrColTest, sortReadsBothLayoutsAfterAnIndexChange) {
  CollectionHelper helper;
  helper.clear();
  helper.getIndexWriter()->setMergeFactor(100);
  SchemaBuilder schema;
  using Multi = api::FieldDef::MultiMode;
  // rep repeats (a dictionary column), uniq does not (a plain one).
  std::vector<std::pair<std::string, Multi>> specs{
      {"rep", Multi::SINGLE}, {"uniq", Multi::SINGLE}, {"rep_set", Multi::SET}, {"uniq_arr", Multi::ARRAY}};
  std::vector<api::FieldDef*> defs;
  for (const auto& [name, multi] : specs) {
    auto& field = schema.field(name);
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = true;
    field.multi = multi;
    defs.push_back(&field);
  }
  std::map<std::string, std::map<std::string, std::vector<std::string>>> values;  // field -> id -> values
  auto hex = [](int i, int salt) { return std::format("{:08x}", (uint32_t)((i + salt) * 2654435761u)); };
  for (int segment = 0; segment < 4; segment++) {
    for (auto* field : defs) {
      field->index = segment < 2 ? api::FieldDef::IndexMode::NONE : api::FieldDef::IndexMode::MATCH;
    }
    schema.set(helper.collection());
    std::vector<Doc> docs;
    for (int i = segment * 150; i < (segment + 1) * 150; i++) {
      auto id = std::format("{:04}", i);
      std::map<std::string, std::vector<std::string>> row;
      if (i % 7 != 3) row["rep"] = {std::format("r{:02}", i * 37 % 13)};
      if (i % 11 != 5) row["uniq"] = {"u" + hex(i, 0)};
      if (i % 9 != 0) row["rep_set"] = {std::format("r{:02}", i * 7 % 17), std::format("r{:02}", i * 3 % 17)};
      if (i % 13 != 2) row["uniq_arr"] = {"a" + hex(i, 1), "a" + hex(i, 2)};
      Doc doc = flatdoc("id", id);
      for (auto& [name, list] : row) {
        if (name == "rep" || name == "uniq") doc.push_back(NameVal{name, list[0]});
        else doc.push_back(NameVal{name, list});
        values[name][id] = list;
      }
      docs.push_back(std::move(doc));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  std::vector<std::string> deletes;
  for (int i = 1; i < 600; i += 5) deletes.push_back(std::format("{:04}", i));
  ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  std::set<std::string> live;
  for (int i = 0; i < 600; i++) if (i % 5 != 1) live.insert(std::format("{:04}", i));

  for (const auto& [name, multi] : specs) {
    int32_t terms = 0, dictionaries = 0, plain = 0;
    auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
    for (const auto& segment : reader->segments()) {
      const auto* info = segment.postingsReader().fieldInfo(name);
      ASSERT_NE(nullptr, info);
      if (info->ordColumn()) terms++;
      else if (info->bytesColumn()->dictionary()) dictionaries++;
      else plain++;
    }
    EXPECT_EQ(2, terms) << name;
    EXPECT_EQ(name.starts_with("rep") ? 2 : 0, dictionaries) << name;
    EXPECT_EQ(name.starts_with("rep") ? 0 : 2, plain) << name;
  }

  using Key = std::optional<std::string>;
  auto keyOf = [&](const std::string& field, const std::string& id, bool desc,
                   const std::optional<std::string>& literal) -> Key {
    auto it = values[field].find(id);
    if (it == values[field].end()) return literal;
    return desc ? *std::ranges::max_element(it->second) : *std::ranges::min_element(it->second);
  };
  auto top = [&](const std::string& json, bool parallel) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(parallel);
    EXPECT_OK(req);
    std::vector<std::string> out;
    for (const auto& batch : req->responses) {
      for (auto id : std::get<api::ColStr>(batch->proto.ops.at("q")->docList()->columns.at("id").kind).v) {
        out.emplace_back(id);
      }
    }
    return out;
  };
  struct ModeGuard {
    StringSortMode saved;
    explicit ModeGuard(StringSortMode mode) : saved(SortField::setStringSortModeForTests(mode)) {}
    ~ModeGuard() { SortField::setStringSortModeForTests(saved); }
  };
  for (auto mode : {StringSortMode::GLOBAL, StringSortMode::SEGMENT}) {
    ModeGuard guard(mode);
    for (const auto& [field, multi] : specs) {
      for (bool desc : {false, true}) {
        for (std::string missing : {"_first", "_last", "r05"}) {
          std::optional<std::string> literal;
          if (!missing.starts_with("_")) literal = missing;
          bool missingFirst = missing == "_first";
          std::vector<std::string> expected(live.begin(), live.end());
          // Ids ascending, so a stable sort breaks key ties by id.
          std::ranges::stable_sort(expected, [&](const std::string& a, const std::string& b) {
            Key ka = keyOf(field, a, desc, literal), kb = keyOf(field, b, desc, literal);
            if (!ka || !kb) return ka.has_value() != kb.has_value() && (ka.has_value() != missingFirst);
            return desc ? *ka > *kb : *ka < *kb;
          });
          for (bool byId : {false, true}) {
            for (int limit : {1, 7, 1000}) {
              for (bool parallel : {false, true}) {
                auto json = std::format(
                    R"({{"ops":{{"q":{{"top_docs":{{"query":{{"all":true}},"limit":{},"fields":["id"],)"
                    R"("sort":[{{"field":"{}","dir":"{}","missing":"{}"}}{}]}}}}}}}})",
                    limit, field, desc ? "desc" : "asc", missing, byId ? R"(,{"field":"id","dir":"asc"})" : "");
                auto got = top(json, parallel);
                size_t n = std::min<size_t>(limit, expected.size());
                ASSERT_EQ(n, got.size()) << json;
                std::vector<std::string> want(expected.begin(), expected.begin() + (ptrdiff_t)n);
                auto show = [&](const std::string& id) {
                  auto key = keyOf(field, id, desc, literal);
                  return id + "=" + key.value_or("<missing>");
                };
                std::vector<Key> wantKeys, gotKeys;
                for (const auto& id : want) wantKeys.push_back(keyOf(field, id, desc, literal));
                for (const auto& id : got) gotKeys.push_back(keyOf(field, id, desc, literal));
                bool same = byId ? want == got : wantKeys == gotKeys;
                if (!same) {
                  size_t at = 0;
                  while (at < n && (byId ? want[at] == got[at] : wantKeys[at] == gotKeys[at])) at++;
                  ADD_FAILURE() << json << " mode " << (int)mode << " parallel " << parallel << " differs at " << at
                                << ": want " << show(want[at]) << " got " << show(got[at]);
                }
              }
            }
          }
        }
      }
    }
  }
}

// After a string field changes from column-only to indexed, the segments
// written before hold it column-only. Readers of its terms or term ordinals
// do not see those segments, so they fail until no live document is left in
// them, instead of leaving their documents out. Changed the other way, the
// schema rejects these readers as it does for any column-only field. Sorting
// and value counts read both layouts.
TEST_F(StrColTest, termReadersRejectLiveColumnOnlySegments) {
  for (bool indexedFirst : {false, true}) {
    SCOPED_TRACE(indexedFirst);
    CollectionHelper helper;
    helper.clear();
    helper.getIndexWriter()->setMergeFactor(100);
    SchemaBuilder schema;
    auto& field = schema.field("v");
    field.type = api::FieldDef::FieldClass::STRING;
    field.column = true;
    const char* values[2][6] = {{"a", "b", "a", "c", "b", "a"}, {"a", "d", "a", "c", "d", "e"}};
    for (int segment = 0; segment < 2; segment++) {
      field.index = (segment == 0) == indexedFirst ? api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
      schema.set(helper.collection());
      std::vector<Doc> docs{flatdoc("id", std::format("none{}", segment))};
      for (int i = 0; i < 6; i++) docs.push_back(flatdoc("id", std::format("{}{}", segment, i), "v", values[segment][i]));
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    }
    auto run = [&](std::string_view json) {
      auto req = localReq(helper.getSearchEngine());
      parseQueryRequest(json, req->rawRequest(), req->mr);
      req->collection("main").execute(false);
      return req;
    };
    const char* readers[] = {
        R"({"limit":0,"ops":{"f":{"field_facet":{"field":"v"}}}})",
        R"({"limit":10,"collapse":{"field":"v"}})",
        R"({"limit":0,"ops":{"f":{"field_facet":{"field":"id","count_distinct":"v"}}}})",
        R"j({"limit":0,"ops":{"c":"cardinality(v)"}})j",
        R"({"query":"v:a","limit":0,"count_limit":-1})",
        R"({"query":"v:a*","limit":0,"count_limit":-1})",
        R"({"query":"v:[a TO b]","limit":0,"count_limit":-1})",
    };
    auto expectRejected = [&] {
      for (auto json : readers) {
        auto req = run(json);
        EXPECT_FALSE(req->ok()) << json;
        if (!indexedFirst) {
          EXPECT_EQ("mixed_string_storage", req->errorCode()) << json << " " << req->errorMsg();
        }
      }
    };
    expectRejected();
    auto counted = run(R"j({"limit":0,"ops":{"n":"value_count(v)"}})j");
    ASSERT_TRUE(counted->ok()) << counted->errorMsg();
    EXPECT_EQ(12, std::get<int64_t>(counted->docList()->ops.at("n")->kind));
    auto sorted = run(R"({"limit":3,"fields":["id"],"sort":[{"field":"v","dir":"desc"}]})");
    ASSERT_TRUE(sorted->ok()) << sorted->errorMsg();
    auto ids = std::get<api::ColStr>(sorted->docList()->columns.at("id").kind).v;
    EXPECT_EQ(vecs("15", "11", "14"), std::vector<std::string>(ids.begin(), ids.end()));
    if (indexedFirst) continue;
    // A column-only segment whose documents with the field are all deleted
    // no longer counts, even with other live documents.
    ASSERT_TRUE(helper.deleteByIds(vecs("00", "01", "02", "03", "04"), UpdateMessage::COMMIT).success);
    expectRejected();
    ASSERT_TRUE(helper.deleteByIds(vecs("05"), UpdateMessage::COMMIT).success);
    auto facet = run(readers[0]);
    ASSERT_TRUE(facet->ok()) << facet->errorMsg();
    auto counts = facet->docList()->ops.at("f")->facetResult()->counts;
    EXPECT_EQ(vec_i(2, 2, 1, 1), std::vector<int64_t>(counts.begin(), counts.end()));
    auto term = run(readers[4]);
    ASSERT_TRUE(term->ok()) << term->errorMsg();
    EXPECT_EQ(2, term->getMatchCount());
  }
}

TEST_F(StrColTest, deletedLayoutDoesNotBlockMerge) {
  for (bool indexedFirst : {false, true}) {
    SCOPED_TRACE(indexedFirst);
    CollectionHelper helper;
    helper.clear();
    auto writer = helper.getIndexWriter();
    writer->setMergeFactor(100);
    SchemaBuilder schema;
    for (auto path : {"items", "items.parts"}) schema.field(path).type = api::FieldDef::FieldClass::NESTED;
    auto& root = schema.field("value");
    auto& child = schema.field("items.parts.value");
    auto setLayout = [&](bool indexed, bool column) {
      for (auto* field : {&root, &child}) {
        field->type = api::FieldDef::FieldClass::STRING;
        field->column = column;
        field->index = indexed ? api::FieldDef::IndexMode::MATCH : api::FieldDef::IndexMode::NONE;
      }
      schema.set(helper.collection());
    };
    setLayout(indexedFirst, !indexedFirst);
    CollectionHelper::UpdateBuilder old;
    nested_test::add(old, R"({"id":"dead","value":"old","items":{"parts":{"value":"old"}}})");
    old.add(flatdoc("id", "other"));
    ASSERT_TRUE(helper.submit(old.commit(true)).success);
    setLayout(!indexedFirst, true);
    CollectionHelper::UpdateBuilder fresh;
    nested_test::add(fresh, R"({"id":"kept","value":"new","items":{"parts":{"value":"new"}}})");
    ASSERT_TRUE(helper.submit(fresh.commit(true)).success);
    ASSERT_TRUE(helper.deleteById("dead", UpdateMessage::COMMIT).success);
    if (indexedFirst) {
      CollectionHelper::UpdateBuilder force;
      ASSERT_TRUE(helper.submit(force.commit(true, 1)).success);
    } else {
      writer->setMergeFactor(2);
      writer->testDrain();
    }
    ASSERT_EQ(1u, helper.durableSegmentCount());
    auto reader = writer->snapshots.readers.getReader();
    ASSERT_EQ(1u, reader->segments().size());
    auto& core = reader->segments()[0].segmentCore();
    auto* parts = core.spaceReader("items.parts");
    ASSERT_NE(nullptr, parts);
    EXPECT_EQ(1, parts->maxDoc());
    for (const auto* info : {core.rootReader().fieldInfo("value"), parts->fieldInfo("items.parts.value")}) {
      ASSERT_NE(nullptr, info);
      EXPECT_EQ(indexedFirst, (bool)info->bytesColumn());
      EXPECT_EQ(!indexedFirst, (bool)info->ordColumn());
      EXPECT_EQ(1, info->docsWithField);
    }
    auto values = fetchValues(helper, "value");
    EXPECT_EQ(2u, values.size());
    EXPECT_EQ(vecs("new"), values.at("kept"));
    EXPECT_TRUE(values.contains("other"));
    EXPECT_FALSE(writer->testLastMergeFailure());
  }
}

TEST_F(StrColTest, mergeTriesInputsThatStayedPlain) {
  CollectionHelper helper;
  // Each flush holds 100 distinct values, which no dictionary of its own pays for.
  for (int segment = 0; segment < 8; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < 100; i++) {
      docs.push_back(flatdoc("id", std::to_string(segment * 100 + i), "ip_sc", "10.0." + std::to_string(i) + ".1"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (const auto& column : bytesColumns(helper, "ip_sc")) EXPECT_FALSE(column.dictionary());
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  auto columns = bytesColumns(helper, "ip_sc");
  ASSERT_EQ(1u, columns.size());
  EXPECT_EQ(100u, columns[0].entries);
  auto values = fetchValues(helper, "ip_sc");
  EXPECT_EQ(800u, values.size());
  EXPECT_EQ(vecs("10.0.42.1"), values["742"]);
}

TEST_F(StrColTest, aQuarterDistinctColumnStillWritesADictionary) {
  // Uniform draws from n/4 values: most sampled values are new, yet the
  // dictionary pays. Only a near-unique sample skips the build.
  CollectionHelper helper;
  constexpr int DOCS = 65536;
  std::mt19937 random(7);
  std::vector<Doc> docs;
  for (int i = 0; i < DOCS; i++) {
    auto value = std::to_string(random() % (DOCS / 4));
    value.insert(0, 33 - value.size(), 'v');
    docs.push_back(flatdoc("id", std::to_string(i), "drawn_sc", value, "unique_sc", "u" + std::to_string(i * 7919)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto drawn = bytesColumns(helper, "drawn_sc");
  ASSERT_EQ(1u, drawn.size());
  EXPECT_TRUE(drawn[0].dictionary());
  for (const auto& column : bytesColumns(helper, "unique_sc")) EXPECT_FALSE(column.dictionary());
}

TEST_F(StrColTest, repeatsFarApartStillWriteADictionary) {
  // Hosts in round-robin order: the first 4096 values are all distinct, yet
  // every host repeats 7 times further on and the dictionary pays.
  CollectionHelper helper;
  constexpr int DOCS = 60000, HOSTS = 8000;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = 0; i < DOCS / 2; i++) {
      int row = segment * DOCS / 2 + i;
      docs.push_back(flatdoc("id", std::to_string(row), "host_sc", std::format("host-{:05}.example.com", row % HOSTS)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (const auto& column : bytesColumns(helper, "host_sc")) EXPECT_TRUE(column.dictionary());
  CollectionHelper::UpdateBuilder merge;
  ASSERT_TRUE(helper.submit(merge.commit(true, 1)).success);
  auto columns = bytesColumns(helper, "host_sc");
  ASSERT_EQ(1u, columns.size());
  EXPECT_EQ((uint64_t)HOSTS, columns[0].entries);
  EXPECT_EQ(vecs("host-01234.example.com"), fetchValues(helper, "host_sc")["9234"]);
}

TEST_F(StrColTest, mergeSampleReadsAboutItsShareOfTheColumn) {
  // A merge reads its sample through whole ColumnRange pages. Short tiles put
  // a sampled value in every page of a near-unique column, so the sample
  // fetched all of it; page-sized tiles keep it near its 1/16 share.
  constexpr uint64_t VALUES = 2'000'000, VALUE_BYTES = 36, PAGE = ColumnRange::PAGE_BYTES;
  constexpr uint64_t COLUMN_PAGES = (VALUES * VALUE_BYTES + PAGE - 1) / PAGE;
  auto touched = [&](const DictionarySample& sample, uint64_t& sampled, uint64_t& runs) {
    std::set<uint64_t> pages;
    sampled = runs = 0;
    sample.forEachRun(0, VALUES, [&](uint64_t begin, uint64_t end) {
      sampled += end - begin;
      runs++;
      for (auto page = begin * VALUE_BYTES / PAGE; page <= (end * VALUE_BYTES - 1) / PAGE; page++) pages.insert(page);
    });
    return (uint64_t)pages.size();
  };
  uint64_t sampled, runs;
  DictionarySample shortTiles(VALUES, VALUES * VALUE_BYTES);
  EXPECT_EQ(COLUMN_PAGES, touched(shortTiles, sampled, runs));
  DictionarySample pageTiles(VALUES, VALUES * VALUE_BYTES, 4 * PAGE);
  EXPECT_LT(touched(pageTiles, sampled, runs) * 8, COLUMN_PAGES);
  EXPECT_NEAR(1.0 / 16, (double)sampled / VALUES, 0.01);
  EXPECT_GE(runs, DictionarySample::MIN_GROUPS);
}

TEST_F(StrColTest, windowedReaderMatchesAWholeReader) {
  CollectionHelper helper;
  std::vector<Doc> docs;
  for (int i = 0; i < 10000; i++) {
    std::vector<std::string> hosts{"host-" + std::to_string(i % 300), "host-" + std::to_string(i / 7 % 300)};
    std::ranges::sort(hosts);
    hosts.erase(std::unique(hosts.begin(), hosts.end()), hosts.end());
    docs.push_back(flatdoc("id", std::to_string(i), "host_sc", hosts[0], "hosts_ssc", hosts,
                           "unique_sc", "u" + std::to_string(i * 7919)));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
  for (auto field : {"host_sc", "hosts_ssc", "unique_sc"}) {
    const auto& segment = reader->segments()[0];
    const auto& info = *segment.postingsReader().fieldInfo(field);
    EXPECT_EQ(std::string_view(field) != "unique_sc", info.bytesColumn()->dictionary()) << field;
    OperationReadScope pins;
    ReadFrameBinding binding(ReadFrame::independent(&pins.scope));
    StrColReader whole(segment.postingsReader(), info);
    ColumnRange window;
    StrColReader windowed(segment.postingsReader(), info, &window);
    ASSERT_EQ(whole.numValues(), windowed.numValues());
    for (int64_t rank = 0; rank < whole.numValues(); rank++) {
      ASSERT_EQ(whole.entryOf(rank), windowed.entryOf(rank)) << field << " " << rank;
      ASSERT_EQ(whole.valueAt(rank), windowed.stringAt(windowed.entryOf(rank))) << field << " " << rank;
    }
  }
}

TEST_F(StrColTest, collapsedSortOnADictionaryMatchesTheIndexedCopy) {
  CollectionHelper helper;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = segment * 3000; i < (segment + 1) * 3000; i++) {
      auto host = "host-" + std::to_string((i * 37) % 200);
      docs.push_back(flatdoc("id", std::to_string(i), "host_sc", host, "host_s", host,
                             "group_s", std::to_string(i % 50)));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  for (const auto& column : bytesColumns(helper, "host_sc")) ASSERT_TRUE(column.dictionary());
  for (auto dir : {"asc", "desc"}) {
    auto top = [&](std::string_view field) {
      auto req = localReq(helper.getSearchEngine());
      auto json = std::string(R"({"ops":{"q":{"top_docs":{"query":{"all":true},"limit":20,"collapse":"group_s",)")
          + R"("fields":["id"],"sort":[")" + std::string(field) + " " + dir + R"(","id asc"]}}}})";
      parseQueryRequest(json, req->rawRequest(), req->mr);
      req->collection("main").execute();
      EXPECT_OK(req);
      auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
      return std::vector<std::string>(ids.begin(), ids.end());
    };
    auto indexed = top("host_s");
    EXPECT_EQ(20u, indexed.size());
    EXPECT_EQ(indexed, top("host_sc")) << dir;
  }
}

TEST_F(StrColTest, dictionarySortSkipsBlocksAndMatchesTheIndexedCopy) {
  // Hosts clustered by doc: most 4096-row blocks hold none of the best hosts.
  // Every block holds both flags, so only the tie rule can skip there.
  CollectionHelper helper;
  for (int segment = 0; segment < 2; segment++) {
    std::vector<Doc> docs;
    for (int i = segment * 20000; i < (segment + 1) * 20000; i++) {
      auto host = std::format("web-{:03}", (i / 1000 + i % 3) % 300);
      auto flag = i % 10 ? "no" : "yes";
      docs.push_back(flatdoc("id", std::to_string(i), "host_sc", host, "host_s", host,
                             "flag_sc", flag, "flag_s", flag, "same_sc", "same", "same_s", "same",
                             "host_ssc", host, "flag_ssc", flag, "same_ssc", "same"));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  std::vector<std::string> deletes;
  for (int i = 0; i < 40000; i += 3) deletes.push_back(std::to_string(i));
  ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
  auto top = [&](std::string_view field, std::string_view dir, int limit, std::string_view more) {
    auto req = localReq(helper.getSearchEngine());
    auto json = std::format(R"({{"ops":{{"q":{{"top_docs":{{"query":{{"all":true}},"limit":{},)"
                            R"("fields":["id"],"sort":["{} {}"{}]}}}}}}}})", limit, field, dir, more);
    parseQueryRequest(json, req->rawRequest(), req->mr);
    req->collection("main").execute(false);  // One thread, for the skip counts.
    EXPECT_OK(req);
    auto ids = std::get<api::ColStr>(req->docList("q")->columns.at("id").kind).v;
    return std::vector<std::string>(ids.begin(), ids.end());
  };
  for (std::string field : {"host", "flag", "same"}) {
    for (auto suffix : {"_sc", "_ssc"}) {
      for (const auto& column : bytesColumns(helper, field + suffix)) ASSERT_TRUE(column.dictionary());
    }
    for (auto dir : {"asc", "desc"}) {
      for (auto more : {"", R"(,"id desc")"}) {
        for (int limit : {1, 25, 100}) {
          auto indexed = top(field + "_s", dir, limit, more);
          EXPECT_EQ((size_t)limit, indexed.size());
          EXPECT_EQ(indexed, top(field + "_sc", dir, limit, more)) << field << " " << dir << more << " " << limit;
          EXPECT_EQ(indexed, top(field + "_ssc", dir, limit, more)) << field << " " << dir << more << " " << limit;
        }
      }
    }
  }
  // A sole clause skips the blocks that only tie with the bottom. One value per
  // doc skips in a field declared multi-valued too.
  for (auto field : {"flag_sc", "same_sc", "host_ssc", "flag_ssc", "same_ssc"}) {
    SkipStatsScope stats;
    top(field, "asc", 25, "");
    EXPECT_GT(SkipStats::fieldSortBlocksSkipped, 0) << field;
  }
}

// A field declared multi-valued stores a segment whose docs hold one value each
// in the single-valued layout; what it returns does not change.
TEST_F(StrColTest, declaredMultiLayoutFollowsTheValues) {
  // `name_ssc` repeats, a dictionary; `uniq_ssc` does not, plain values. Every
  // fifth doc has neither, and every seventh of those that do has an empty array
  // instead.
  using Values = std::map<std::string, std::vector<std::string>>;
  for (bool multiFirst : {false, true}) {
    CollectionHelper helper;
    std::map<std::string, Values> expected;
    auto add = [&](int from, int count, bool multi) {
      std::vector<Doc> docs;
      for (int i = from; i < from + count; i++) {
        auto id = std::to_string(i);
        std::vector<std::string> names{std::format("name-{:02}", i % 10)}, uniques{std::format("u{}-{}", i, i * 7919)};
        if (multi && i % 3 == 0) {
          names.push_back("other");
          uniques.push_back(std::format("v{}", i));
        }
        if (i % 7 == 0) names.clear(), uniques.clear();
        auto doc = flatdoc("id", id, "num_i", (int64_t)i);
        if (i % 5 != 0) {
          doc.push_back({"name_ssc", names});
          doc.push_back({"uniq_ssc", uniques});
          if (!names.empty()) {
            expected["name_ssc"][id] = names;
            expected["uniq_ssc"][id] = uniques;
          }
        }
        docs.push_back(doc);
      }
      ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
    };
    auto check = [&](std::vector<bool> ranks) {
      auto reader = helper.getIndexWriter()->snapshots.readers.getReader();
      ASSERT_EQ(ranks.size(), reader->segments().size());
      for (auto field : {"name_ssc", "uniq_ssc"}) {
        SCOPED_TRACE(field);
        for (size_t i = 0; i < ranks.size(); i++) {
          const auto* info = reader->segments()[i].postingsReader().fieldInfo(field);
          ASSERT_TRUE(info && info->bytesColumn());
          EXPECT_EQ(ranks[i], (bool)info->endValueRanks()) << i;
          EXPECT_EQ(std::string_view(field) == "name_ssc", info->bytesColumn()->dictionary()) << i;
        }
        auto got = fetchValues(helper, field);
        std::erase_if(got, [](const auto& row) { return row.second.empty(); });
        EXPECT_EQ(expected[field], got);
        // Sorted by the least value ascending and the greatest descending.
        for (bool desc : {false, true}) {
          std::vector<std::pair<std::string, int>> order;
          for (const auto& [id, values] : expected[field]) order.emplace_back(desc ? values.back() : values.front(), std::stoi(id));
          std::ranges::sort(order, [&](const auto& a, const auto& b) {
            return a.first != b.first ? (a.first < b.first) != desc : a.second < b.second;
          });
          auto sorted = localReq(helper.getSearchEngine());
          parseQueryRequest(std::format(R"({{"query":{{"all":true}},"limit":50,"fields":["id","{}"],"sort":["{} {}","num_i asc"]}})",
                                        field, field, desc ? "desc" : "asc"), sorted->rawRequest(), sorted->mr);
          sorted->collection("main").execute(false);
          ASSERT_OK(sorted);
          const auto& columns = sorted->docList("q")->columns;
          // An array per doc, whatever the segment's layout.
          EXPECT_TRUE(std::holds_alternative<api::ArrArrStr>(columns.at(field).kind));
          const auto& ids = std::get<api::ColStr>(columns.at("id").kind).v;
          ASSERT_EQ(50u, ids.size());
          for (size_t i = 0; i < ids.size(); i++) EXPECT_EQ(std::to_string(order[i].second), ids[i]) << desc << " " << i;
        }
        auto req = localReq(helper.getSearchEngine());
        parseQueryRequest(std::format(R"({{"query":{{"exists":{{"field":"{}"}}}},"limit":3000}})", field),
                          req->rawRequest(), req->mr);
        req->collection("main").execute();
        ASSERT_OK(req);
        EXPECT_EQ(expected[field].size(), req->getAllDocs().size());
      }
    };
    auto merge = [&] {
      std::vector<std::string> deletes;
      for (int i = 0; i < 2000; i += 11) deletes.push_back(std::to_string(i));
      for (auto& [field, values] : expected) {
        for (const auto& id : deletes) values.erase(id);
      }
      ASSERT_TRUE(helper.deleteByIds(deletes, UpdateMessage::COMMIT).success);
      CollectionHelper::UpdateBuilder update;
      ASSERT_TRUE(helper.submit(update.commit(true, 1)).success);
    };
    add(0, 1000, false);
    add(1000, 1000, false);
    check({false, false});
    merge();
    check({false});
    helper.clear();
    expected.clear();
    add(0, 1000, multiFirst);
    add(1000, 1000, !multiFirst);
    check({multiFirst, !multiFirst});
    merge();
    check({true});
  }
}

// A column-only string has no terms, so a query on its values must fail
// rather than match nothing.
TEST_F(StrColTest, columnOnlyStringRejectsTermQueries) {
  CollectionHelper helper;
  helper.index(flatdoc("id", "1", "color_s", "red", "color_sc", "red"), UpdateMessage::COMMIT);
  auto run = [&](std::string query) {
    auto req = localReq(helper.getSearchEngine());
    parseQueryRequest(R"({"query":)" + query + "}", req->rawRequest(), req->mr);
    req->collection("main").execute();
    return req;
  };
  for (std::string_view query : {
      R"({{"match":{{"field":"{}","val":"red"}}}})",
      R"({{"match":{{"field":"{}","val":"RED","case_insensitive":true}}}})",
      R"({{"match":{{"field":"{}","val":"rad","fuzziness":"1"}}}})",
      R"({{"multi_match":{{"fields":["{}"],"text":"red"}}}})",
      R"({{"fuzzy":{{"field":"{}","term":"rad"}}}})",
      R"({{"range":{{"field":"{}","gte":"a"}}}})"}) {
    SCOPED_TRACE(query);
    auto indexed = run(std::vformat(query, std::make_format_args("color_s")));
    ASSERT_OK(indexed);
    EXPECT_EQ(1u, indexed->getDocs().size());
    auto columnOnly = run(std::vformat(query, std::make_format_args("color_sc")));
    EXPECT_FALSE(columnOnly->ok());
    EXPECT_NE(std::string::npos, columnOnly->errorMsg().find("requires an indexed field")) << columnOnly->errorMsg();
  }
  // A range with no bounds is an exists query, which reads the column.
  auto exists = run(R"({"range":{"field":"color_sc"}})");
  ASSERT_OK(exists);
  EXPECT_EQ(1u, exists->getDocs().size());
}
