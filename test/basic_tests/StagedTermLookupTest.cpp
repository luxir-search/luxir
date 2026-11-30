// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "test/CollectionHelper.h"
#include "test/RawTermField.h"
#include "test/StrictStorage.h"
#include "test/ReadSources.h"
#include "test/TestReadScope.h"
#include "luxir/query/TermFactsCache.h"
#include "luxir/query/QueryPruning.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/FileIOException.h"
#include "test/CacheTestUtils.h"
#include <future>

using namespace luxir;
using namespace luxir::test;

namespace {

class StagedTermLookupTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> counters() {
    auto previous = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = previous; });
    return std::make_shared<StrictStorageCounters>(4096);
  }
};

std::shared_ptr<SegmentCore> openRaw(Directory& dir, SegmentCore& original) {
  SegmentCore::Source source;
  source.range = original.catalogRange();
  source.maxDoc = 1000000;
  original.forEachBaseFile([&](uint32_t number, uint64_t bytes) {
    source.files.resize(number + 1);
    source.files[number] = bytes;
  });
  return SegmentCore::create(dir, 0, 1, source);
}

std::vector<RawTermSpec> rawTerms(int count, bool longNames = false) {
  std::vector<RawTermSpec> terms;
  for (int i = 0; i < count; ++i) {
    auto name = std::format("t{:05d}", i);
    if (longNames) name += std::string(180, (char)('a' + i % 26));
    RawTermSpec term{name, {{800000 + i * 2, i % 3 == 0 ? 3 : 1}}};
    if (i % 3 == 2) term.docs.push_back({800001 + i * 2, 2});
    terms.push_back(std::move(term));
  }
  return terms;
}

void checkDocs(const TermsEnum::PostingsState& state, const RawTermSpec& expected) {
  DocsPosEnum docs(state);
  std::optional<PosEnum> positions;
  if (state.hasPositions) positions.emplace(docs);
  for (const auto& doc : expected.docs) {
    ASSERT_EQ(doc.docid, docs.nextDoc());
    if (state.hasFreqs) { EXPECT_EQ(doc.tf, docs.termFreq()); }
    if (state.hasPositions) {
      positions->startPositions();
      for (int i = 0; i < doc.tf; ++i) EXPECT_EQ(i * 2, positions->nextPosition());
    }
  }
  EXPECT_EQ(DocsEnumMeta::END, docs.nextDoc());
}

TEST_P(StagedTermLookupTest, ColdAndWarmCodecParityAcrossPartialBlocksAndRunSplits) {
  for (auto flags : {FieldType::INDEX_DOCS, FieldType::INDEX_DOCS_FREQS_POSITIONS}) {
    for (int blockTerms : {7, 32}) {
      auto saved = TextWriter::setRunSplitBytesForTests(blockTerms == 7 ? 0 : UINT64_MAX);
      auto restore = scope_guard([&] { TextWriter::setRunSplitBytesForTests(saved); });
      auto ram = std::make_shared<RAMDir>();
      MemPool writerPool;
      std::unique_ptr<SegmentCore> original;
      auto terms = rawTerms(67);
      buildRawField(*ram, writerPool, flags, terms, original, blockTerms);
      auto counts = counters();
      StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
      auto opened = openRaw(dir, *original);
    auto& core = *opened;
      auto& postings = core.rootReader();
      auto* field = postings.fieldInfo("f");
      for (int pass = 0; pass < 2; ++pass) {
        OperationReadScope reads;
        MemPool pool;
        TermsEnum exact(pool, postings, *field, TermsEnum::Exact{});
        auto before = counts->readCounts();
        auto sources = counts->sourceReads();
        for (const auto& term : terms) {
          auto facts = exact.lookupExact(term.name, reads.scope, pool);
          ASSERT_TRUE(facts) << term.name;
          checkDocs(facts->pinPostings(core, reads.scope, true, FieldType::hasPositions(flags)), term);
        }
        EXPECT_FALSE(exact.lookupExact("t00000!", reads.scope, pool));
        EXPECT_FALSE(exact.lookupExact("t99999", reads.scope, pool));
        if (pass) {
          EXPECT_EQ(sources, counts->sourceReads());
          EXPECT_EQ(before.rounds, counts->readCounts().rounds);
          EXPECT_EQ(before.ledgers + 1, counts->readCounts().ledgers);
        }
      }
    }
  }
}

TEST_P(StagedTermLookupTest, SingleBlockZeroWidthOffsetsAndInlineOrExternalPulse) {
  for (int tf : {1, 3}) {
    auto ram = std::make_shared<RAMDir>();
    MemPool pool;
    std::unique_ptr<SegmentCore> original;
    RawTermSpec term{"only", {{900000, tf}}};
    buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, {term}, original);
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    auto opened = openRaw(dir, *original);
    auto& core = *opened;
    auto* field = core.rootReader().fieldInfo("f");
    EXPECT_EQ(0u, field->terms()->blockOffsets(1).bytes);
    OperationReadScope reads;
    TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
    auto facts = exact.lookupExact(term.name, reads.scope, pool);
    ASSERT_TRUE(facts);
    EXPECT_EQ(0u, facts->docs.bytes);
    EXPECT_EQ(tf != 1, facts->positions.bytes != 0);
    checkDocs(facts->pinPostings(core, reads.scope, true, true), term);
  }
}

TEST_P(StagedTermLookupTest, ColdFrontierSurvivesReclamationBeforeStreamBinding) {
  for (auto cutoff : {(uint64_t)0, UINT64_MAX}) {
    auto saved = TermsEnum::setSmallDictionaryBytesForTests(cutoff);
    auto restore = scope_guard([&] { TermsEnum::setSmallDictionaryBytesForTests(saved); });
    auto ram = std::make_shared<RAMDir>();
    MemPool pool;
    std::unique_ptr<SegmentCore> original;
    auto terms = rawTerms(1025, true);
    buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    auto opened = openRaw(dir, *original);
    auto& core = *opened;
    counts->discardUnpinned();
    auto* field = core.rootReader().fieldInfo("f");
    OperationReadScope reads;
    TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
    auto facts = exact.lookupExact(terms[500].name, reads.scope, pool);
    ASSERT_TRUE(facts);
    auto frontier = facts->state.termImpactFrontier;
    ASSERT_GT(frontier.len, 0u);
    EXPECT_LE(frontier.len, 1538u);
    std::string copy(frontier.ptr, frontier.len);
    EXPECT_GT(counts->discardUnpinned(), 0u);
    // The reference engine only discards explicitly; production executes its real retire/scan/discard protocol.
    auto part = exact.seekPart(terms[500].name);
    ASSERT_TRUE(part);
    OperationReadScope probe;
    EXPECT_FALSE(probe.scope.tryPin(core.part(part->slice, PartKind::TERM_BLOCKS).whole()));
    EXPECT_EQ(copy, std::string(frontier.ptr, frontier.len));
    auto state = facts->pinPostings(core, reads.scope, true, true);
    checkDocs(state, terms[500]);
    EXPECT_EQ(copy, std::string(state.termImpactFrontier.ptr, state.termImpactFrontier.len));
    for (auto [part, run] : {std::pair{facts->docs, field->terms()->runs[0].docs},
                             std::pair{facts->positions, field->terms()->runs[0].positions}}) {
      ASSERT_LT(part.bytes, run.bytes);
      auto name = Postings::getIndexFileName(core.segmentName(), part.location.filenum());
      auto asked = counts->fileStats(name).parts;
      EXPECT_TRUE(asked.contains({part.location.offset(), part.bytes}));
      EXPECT_FALSE(asked.contains({run.location.offset(), run.bytes}));
    }
  }
}

TEST_P(StagedTermLookupTest, WarmBlockIsBorrowedWithNoRoundAndOneRoutingPin) {
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  auto terms = rawTerms(67);
  buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  auto opened = openRaw(dir, *original);
  auto& core = *opened;
  auto* field = core.rootReader().fieldInfo("f");
  {
    TestReadScope warm;
    TermsEnum whole(pool, core.rootReader(), *field);
    ASSERT_TRUE(whole.seek(terms[2].name));
    whole.postingsState();
  }
  OperationReadScope reads;
  auto before = counts->readCounts();
  auto sources = counts->sourceReads();
  auto checks = counts->totalChecks();
  TermsEnum exact(pool, core.rootReader(), *field, TermsEnum::Exact{});
  auto facts = exact.lookupExact(terms[2].name, reads.scope, pool);
  ASSERT_TRUE(facts);
  auto state = facts->pinPostings(core, reads.scope, true, true);
  auto after = counts->readCounts();
  EXPECT_EQ(GetParam() ? 0u : 4u, after.virtualPins - before.virtualPins);
  EXPECT_EQ(5u, counts->totalChecks() - checks); // Two routing kinds share one pin; block, docs and positions each pin.
  EXPECT_EQ(0u, after.rounds - before.rounds);
  EXPECT_EQ(1u, after.ledgers - before.ledgers);
  EXPECT_EQ(sources, counts->sourceReads());
  counts->discardUnpinned();
  auto part = exact.seekPart(terms[2].name);
  auto block = reads.scope.tryPin(core.part(part->slice, PartKind::TERM_BLOCKS).whole());
  ASSERT_TRUE(block);
  EXPECT_GE(state.termImpactFrontier.ptr, block->data());
  EXPECT_LE(state.termImpactFrontier.ptr + state.termImpactFrontier.len, block->data() + block->size());
  checkDocs(state, terms[2]);
}

TEST_P(StagedTermLookupTest, StatsDocsPositionsUpgradeWithoutReseekingOrDoubleCounting) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", "alpha alpha beta"), UpdateMessage::COMMIT).success);
  ASSERT_TRUE(collection.index(flatdoc("id", "two", "body_w", "alpha beta"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  ASSERT_TRUE(field && field->staged);
  auto* stats = cache.getCachedTerminfo(*field, "alpha", TERM_STATS);
  ASSERT_TRUE(stats);
  EXPECT_EQ(2, stats->termStats.docFreq);
  EXPECT_EQ(3, stats->termStats.totalTermFreq);
  for (size_t i = 0; i < reader.segments().size(); ++i) {
    EXPECT_EQ(TERM_STATS, stats->available(i));
    EXPECT_EQ(nullptr, stats->postingsStates[i]);
  }
  auto* docs = cache.getCachedTerminfo(*field, "alpha", TERM_DOCS);
  ASSERT_EQ(stats, docs);
  auto* state = docs->postingsStates[0];
  ASSERT_NE(nullptr, state);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, docs->available(0));
  auto pins = counts->totalChecks();
  auto* phrase = cache.getCachedTerminfo(*field, "alpha", TERM_DOCS | TERM_POSITIONS);
  ASSERT_EQ(docs, phrase);
  EXPECT_EQ(state, phrase->postingsStates[0]);
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, phrase->available(0));
  EXPECT_LE(counts->totalChecks() - pins, reader.segments().size()); // Only previously unbound positions.
  Similarity::TermStats totals;
  EXPECT_TRUE(cache.lookupTermStats(*field, "alpha", totals));
  EXPECT_EQ(2, totals.docFreq);
  EXPECT_EQ(3, totals.totalTermFreq);
  auto checks = counts->totalChecks();
  EXPECT_EQ(nullptr, cache.getCachedTerminfo(*field, "zzzz"));
  EXPECT_EQ(checks, counts->totalChecks()); // Catalog absence before constructing a cursor or reading routing.
}

TEST_P(StagedTermLookupTest, FailedBindingKeepsFoundFactsAndCanRetry) {
  CollectionHelper collection;
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", "alpha alpha beta"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto* field = cache.getCachedFieldInfo("body_w");
  auto* stats = cache.getCachedTerminfo(*field, "alpha", TERM_STATS);
  ASSERT_TRUE(stats);
  counts->failNextRounds(1);
  EXPECT_THROW(cache.getCachedTerminfo(*field, "alpha"), FileIOException);
  EXPECT_EQ(CachedTermInfo::SegmentFacts::Status::FOUND, stats->segments[0].status);
  EXPECT_EQ(TERM_STATS, stats->available(0));
  EXPECT_EQ(stats, cache.getCachedTerminfo(*field, "alpha"));
  EXPECT_EQ(1, stats->termStats.docFreq);
  EXPECT_EQ(2, stats->termStats.totalTermFreq);
}

TEST_P(StagedTermLookupTest, AChildViewSkipsSegmentsWithoutItsRowSpace) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"one","child_nested":[{"body_w":"alpha alpha"}]})", arena));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  ASSERT_TRUE(collection.index(flatdoc("id", "two", "parent_w", "alpha"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
  IndexReader root(dir, snapshot);
  auto reader = root.view("child_nested");
  ASSERT_TRUE(reader);
  ASSERT_EQ(2u, reader->segments().size());
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, *reader);
  auto* field = cache.getCachedFieldInfo("child_nested.body_w");
  ASSERT_NE(nullptr, field);
  auto* term = cache.getCachedTerminfo(*field, "alpha");
  ASSERT_NE(nullptr, term);
  EXPECT_EQ(1, term->termStats.docFreq);
  EXPECT_EQ(2, term->termStats.totalTermFreq);
  int absent = 0;
  for (const auto& segment : term->segments) absent += segment.status == CachedTermInfo::SegmentFacts::Status::ABSENT;
  EXPECT_EQ(1, absent);
}

TEST_P(StagedTermLookupTest, SmallDictionaryJoinsColdRoutingAtThePolicyBoundary) {
  CollectionHelper collection;
  std::string body, tail;
  for (const auto& term : rawTerms(257, true)) body += term.name + ' ';
  for (const auto& term : rawTerms(1025, true)) tail += term.name + ' ';
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", body, "tail_w", tail), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot(); snapshot.openCores.clear();
  for (bool small : {false, true}) {
    auto counts = counters();
    StrictDirectory dir(std::shared_ptr<Directory>(&writer->dir, [](auto*) {}), counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, snapshot);
    counts->discardUnpinned();
    auto& postings = reader.segments()[0].postingsReader();
    auto* field = postings.fieldInfo("body_w");
    auto dictionary = field->terms()->dictionaryBlocks();
    ASSERT_LT(dictionary.bytes, TermsEnum::SMALL_DICTIONARY_BYTES);
    auto saved = TermsEnum::setSmallDictionaryBytesForTests(dictionary.bytes - (small ? 0 : 1));
    auto restore = scope_guard([&] { TermsEnum::setSmallDictionaryBytesForTests(saved); });
    MemPool pool;
    OperationReadScope reads;
    TermsEnum exact(pool, postings, *field, TermsEnum::Exact{});
    bool coldRouting = false;
    exact.routingParts([&](auto part, auto kind) {
      coldRouting |= !reads.scope.tryPin(postings.core().part(part, kind).whole()).has_value();
    });
    ASSERT_TRUE(coldRouting); // A second field separates routing from the catalog's pinned chunk.
    std::vector<std::vector<PartKind>> rounds;
    counts->observeRounds([&](auto asks) {
      rounds.emplace_back();
      for (const auto& ask : asks) rounds.back().push_back(ask.kind);
    });
    auto clear = scope_guard([&] { counts->observeRounds({}); });
    auto facts = exact.lookupExact(rawTerms(1, true)[0].name, reads.scope, pool);
    ASSERT_TRUE(facts);
    ASSERT_FALSE(rounds.empty());
    EXPECT_EQ(small, std::ranges::find(rounds[0], PartKind::TERM_BLOCKS) != rounds[0].end());
    EXPECT_EQ(small ? 1u : 2u, rounds.size());
  }
}

TEST_P(StagedTermLookupTest, SourceFailureDrainsAndTheNextDemandRetries) {
  class Sources final : public DelegatingDirectory {
  public:
    std::map<std::string, std::shared_ptr<GatedReadSource>, std::less<>> gates;
    explicit Sources(std::shared_ptr<Directory> inner) : DelegatingDirectory(inner) {
      std::vector<Directory::FileInfo> files;
      inner->listFiles(files);
      for (const auto& file : files) gates[file.name] = std::make_shared<GatedReadSource>(
          std::make_shared<CountingReadSource>(inner->openSource(file.name)));
    }
    std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions = {}) override {
      auto it = gates.find(name);
      return it == gates.end() ? nullptr : it->second;
    }
  };
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  auto terms = rawTerms(1025, true);
  buildRawField(*ram, pool, FieldType::INDEX_DOCS_FREQS_POSITIONS, terms, original);
  auto sources = std::make_shared<Sources>(ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto drive = [&](auto&& work, bool fail) {
    auto future = std::async(std::launch::async, work);
    auto drain = scope_guard([&] {
      for (const auto& [name, source] : sources->gates) source->setEnqueueLimit(0);
      for (const auto& [name, source] : sources->gates) for (auto ticket : source->pending()) source->complete(ticket);
      if (future.valid()) future.wait();
      for (const auto& [name, source] : sources->gates) source->setEnqueueLimit(SIZE_MAX);
    });
    EXPECT_TRUE(waitForCache([&] {
      for (const auto& [name, source] : sources->gates) {
        auto pending = source->pending();
        for (auto it = pending.rbegin(); it != pending.rend(); ++it) {
          source->complete(*it, fail ? std::make_exception_ptr(FileIOException("staged source failure")) : nullptr);
        }
      }
      return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }));
    future.get();
  };
  std::shared_ptr<SegmentCore> core;
  ASSERT_NO_THROW(drive([&] { core = openRaw(dir, *original); }, false));
  counts->discardUnpinned();
  auto saved = TermsEnum::setSmallDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermsEnum::setSmallDictionaryBytesForTests(saved); });
  OperationReadScope reads;
  TermsEnum exact(pool, core->rootReader(), *core->rootReader().fieldInfo("f"), TermsEnum::Exact{});
  EXPECT_THROW(drive([&] { exact.lookupExact(terms[500].name, reads.scope, pool); }, true), FileIOException);
  ASSERT_NO_THROW(drive([&] {
    auto facts = exact.lookupExact(terms[500].name, reads.scope, pool);
    ASSERT_TRUE(facts);
    checkDocs(facts->pinPostings(*core, reads.scope, true, true), terms[500]);
  }, false));
  for (const auto& [name, source] : sources->gates) EXPECT_TRUE(source->pending().empty());
}

INSTANTIATE_TEST_SUITE_P(Engines, StagedTermLookupTest, ::testing::Bool(), [](const auto& info) {
  return info.param ? "Production" : "Reference";
});

} // namespace
