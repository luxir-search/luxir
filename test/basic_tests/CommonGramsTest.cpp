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
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/reader/SegmentCore.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/GeneratedFieldName.h"
#include "luxir/server/JsonRequest.h"
#include "luxir/server/LuxirNode.h"
#include "luxir/store/ScratchBytes.h"
#include "luxir/store/SortedScratchRanges.h"
#include "luxir/store/StorageReadError.h"
#include "test/CollectionHelper.h"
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

} // namespace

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
