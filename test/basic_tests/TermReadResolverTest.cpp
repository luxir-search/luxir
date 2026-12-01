// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/RawTermField.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/cache/CacheDirectory.h"

#include <future>
#include <set>

namespace luxir::test {
namespace {

constexpr uint64_t CHUNK = 4096;
constexpr auto POSITIONED = FieldType::INDEX_DOCS_FREQS_POSITIONS;
using Event = TermReadResolver::WaveEvent;

class TrackedSources : public DelegatingDirectory {
public:
  static constexpr uint64_t NO_FAILURE_BYTE = UINT64_MAX;
  static constexpr uint64_t FAIL_FILE = UINT64_MAX - 1;

  struct Source : ReadSource {
    CountingReadSource count;
    GatedReadSource gate;
    const std::atomic<bool>& gated;
    bool partial;
    bool split;
    bool failOnce = false;
    std::atomic<uint64_t> failureAt = NO_FAILURE_BYTE;
    std::atomic<uint64_t> rejected = 0;
    std::atomic<bool> rejectSingle = false;

    Source(std::shared_ptr<ReadSource> source, const std::atomic<bool>& gated, bool partial, bool split)
        : count(std::move(source)), gate(std::shared_ptr<ReadSource>(std::shared_ptr<ReadSource>(), &count)),
          gated(gated), partial(partial), split(split) {
      if (partial) gate.setEnqueueLimit(1);
    }
    uint64_t size() const override { return count.size(); }
    const ReadIdentity& identity() const override { return count.identity(); }
    Shape shape() const override { return partial || split ? Shape{0, CHUNK, 4} : count.shape(); }
    void read(std::span<const ReadOp> ops, ReadDone done) noexcept override {
      if (failureAt.load() != NO_FAILURE_BYTE) {
        for (size_t i = 0; i < ops.size(); ++i) {
          auto at = failureAt.load();
          bool fail = at == FAIL_FILE || (at >= ops[i].offset && at - ops[i].offset < ops[i].length);
          if (fail && (!failOnce || failureAt.compare_exchange_strong(at, NO_FAILURE_BYTE))) {
            done(i, std::make_exception_ptr(std::runtime_error("premature source EOF")));
          } else {
            count.read(ops.subspan(i, 1), [done, i](size_t, std::exception_ptr error) { done(i, error); });
          }
        }
        return;
      }
      if (gated) {
        // The production engine issues one op per call. Reject one enqueue
        // there and use the bounded batch gate for the reference engine.
        if (ops.size() == 1 && rejectSingle.exchange(false)) {
          ++rejected;
          done(0, readSourceError(identity(), EAGAIN));
          return;
        }
        if (partial && ops.size() > 1 && rejected.load() == 0) {
          rejected += ops.size() - 1;
          gate.read(ops, std::move(done));
          gate.setEnqueueLimit(SIZE_MAX);
          return;
        }
        gate.read(ops, std::move(done));
      } else {
        count.read(ops, std::move(done));
      }
    }
  };

  std::atomic<bool> gated = false;
  bool partial;
  bool split;
  std::map<std::string, std::shared_ptr<Source>, std::less<>> sources;

  explicit TrackedSources(std::shared_ptr<Directory> inner, bool partial = false, bool split = false)
      : DelegatingDirectory(std::move(inner)), partial(partial), split(split) {}
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto source = delegate->openSource(name, options);
    if (!source) return nullptr;
    return sources.try_emplace(std::string(name), std::make_shared<Source>(std::move(source), gated, partial, split)).first->second;
  }
};

using Logical = std::tuple<std::string, PartKind, uint64_t, uint64_t>;
using Chunk = std::pair<std::string, uint64_t>;

struct WaveTrace {
  struct Slot {
    ReadIdentity identity;
    Logical range;
    bool transient;
    std::exception_ptr error;
  };
  struct Owner {
    size_t slot;
    const TermFactsCache* cache;
    size_t segment;
    std::string field;
    std::optional<std::string> term;
  };
  std::set<Logical> asks;
  std::set<Chunk> fetched;
  std::vector<Slot> slots;
  std::vector<Owner> recipients;
  size_t submitted = 0;
  size_t settled = 0;
  size_t failed = 0;
  size_t decoded = 0;
  uint64_t bytes = 0;
};

class Trace {
  const TrackedSources& source;
  std::map<const InputFile*, std::string> names;
  std::map<std::string, size_t> baseline;
  TermReadResolver::Observer observer;
  const TermReadResolver::Observer* previous;

  void observe(const Event& event) {
    if (event.phase == Event::Phase::SEALED) {
      auto& wave = waves.emplace_back();
      wave.submitted = event.registered != 0;
      for (const auto& entry : event.frontier) {
        auto range = entry.range;
        EXPECT_EQ(range.kind() == PartKind::TERM_BLOCKS, entry.transient);
        const auto& name = names.at(&range.file());
        Logical ask(name, range.kind(), range.extent().offset(), range.extent().length());
        wave.slots.push_back({source.sources.at(name)->identity(), ask, entry.transient, {}});
        wave.asks.insert(std::move(ask));
      }
      for (const auto& recipient : event.recipients) {
        EXPECT_LT(recipient.slot, event.frontier.size());
        EXPECT_FALSE(recipient.field.empty());
        EXPECT_NE(nullptr, recipient.cache);
        wave.recipients.push_back({recipient.slot, recipient.cache, recipient.segment, std::string(recipient.field),
            recipient.term ? std::make_optional<std::string>(*recipient.term) : std::nullopt});
      }
      return;
    }
    auto& wave = waves.back();
    wave.settled++;
    for (size_t i = 0; i < event.results.size(); ++i) {
      wave.slots[i].error = event.results[i].error;
      wave.failed += (bool)event.results[i].error;
    }
    wave.decoded = event.blocksDecoded;
    for (const auto& [name, file] : source.sources) {
      auto counts = file->count.snapshot();
      auto& seen = baseline[name];
      for (; seen < counts.submissions.size(); ++seen) {
        const auto& op = counts.submissions[seen];
        wave.bytes += op.length;
        EXPECT_EQ(0u, op.offset % CHUNK);
        EXPECT_TRUE(op.offset + op.length == file->size() || op.length % CHUNK == 0);
        for (auto off = op.offset; off < op.offset + op.length; off += CHUNK) {
          EXPECT_TRUE(wave.fetched.emplace(name, off).second);
        }
      }
    }
  }

public:
  std::vector<WaveTrace> waves;

  Trace(IndexReader& reader, const TrackedSources& source)
      : source(source), observer(*this), previous(TermReadResolver::setObserverForTests(&observer)) {
    for (auto& segment : reader.segments()) {
      auto& core = segment.postingsReader().core();
      core.forEachBaseFile([&](uint32_t number, uint64_t) {
        names.emplace(core.getFile(number), Postings::getIndexFileName(core.segmentName(), number));
      });
    }
    for (const auto& [name, file] : source.sources) baseline[name] = file->count.snapshot().submissions.size();
  }
  ~Trace() { TermReadResolver::setObserverForTests(previous); }
  void operator()(const Event& event) { observe(event); }
};

std::vector<RawTermSpec> terms(int size) {
  std::vector<RawTermSpec> result;
  for (int i = 0; i < size; ++i) {
    RawTermSpec term{std::format("t{:04}{}", i, std::string(170, (char)('a' + i % 26))), {}};
    for (int doc = 0; doc < 64; ++doc) term.docs.push_back({doc * 2, 3});
    result.push_back(std::move(term));
  }
  return result;
}

class Corpus {
  std::vector<std::unique_ptr<SegmentCore>> cores;
public:
  std::shared_ptr<RAMDir> ram = std::make_shared<RAMDir>();
  std::vector<RawTermSpec> small;
  std::vector<RawTermSpec> large = terms(832);
  CommitSnapshot snapshot;

  explicit Corpus(int segments, int smallTerms = 192) : small(terms(smallTerms)) {
    std::array<char, 2 * CHUNK> padding = {};
    std::vector<SegmentCore*> pointers;
    for (int i = 0; i < segments; ++i) {
      MemPool pool;
      PostingsWriter writer(*ram, i, 1, 128);
      auto pad = [&] {
        auto stream = writer.getOutputStream();
        stream->write(padding.data(), padding.size());
        writer.finishStream(std::move(stream));
      };
      auto write = [&](std::string_view field, const std::vector<RawTermSpec>& specs, bool flat) {
        auto& record = writeRawTermField(writer, pool, field, POSITIONED, specs);
        pad();
        auto stream = writer.getOutputStream();
        for (int doc = 0; doc < (flat ? 128 : 64); ++doc) {
          stream->write((char)(!flat || doc % 2 == 0 ? 3 : 0));
        }
        auto part = writer.finishStream(std::move(stream));
        record.setNorms({part.location, flat ? field_parts::NormsMode::FLAT : field_parts::NormsMode::SPARSE});
        pad();
      };
      pad();
      write("small", small, true);
      write("large", large, false);
      writeUnversionedRuns(writer);
      writer.finish();
      cores.push_back(std::make_unique<SegmentCore>(*ram, i, 1));
      pointers.push_back(cores.back().get());
    }
    snapshot = rawTermSnapshot(pointers);
  }
};

class TermReadResolverTest : public ::testing::TestWithParam<bool> {
protected:
  std::shared_ptr<StrictStorageCounters> counters() {
    auto old = std::exchange(StrictStorageCounters::productionEngine, GetParam());
    auto restore = scope_guard([&] { StrictStorageCounters::productionEngine = old; });
    return std::make_shared<StrictStorageCounters>(CHUNK, 1.0);
  }
};

struct Declarations {
  MemPool pool;
  std::optional<TermFactsCache> cache;
  Query::PlanningContext planning;
  ReadDeclarer reads;
  google::protobuf::Arena arena;

  explicit Declarations(IndexReader& reader) : planning(pool, reader) { planning.sharedTermFacts = &cache; }
  void resolve(ReadScope& scope, TermReadResolver::Checkpoint checkpoint = {}) {
    TermFactsCache* input[] = {&cache.value()};
    TermReadResolver::resolveDeclared(scope, input, checkpoint);
  }
};

void add(std::set<Logical>& expected, SegmentCore& core, field_parts::Slice slice, PartKind kind) {
  if (slice.bytes) expected.emplace(Postings::getIndexFileName(core.segmentName(), slice.location.filenum()),
                                   kind, slice.location.offset(), slice.bytes);
}

void verifyWaves(const Trace& trace, const TrackedSources& source, std::span<const std::set<Logical>> expected,
                 std::set<Chunk> unavailable) {
  ASSERT_EQ(expected.size(), trace.waves.size());
  for (size_t wave = 0; wave < expected.size(); ++wave) {
    SCOPED_TRACE(wave);
    const auto& actual = trace.waves[wave];
    EXPECT_EQ(expected[wave], actual.asks);
    EXPECT_EQ(expected[wave].size(), actual.slots.size());
    EXPECT_GE(actual.recipients.size(), actual.slots.size());
    EXPECT_EQ(1u, actual.submitted);
    EXPECT_EQ(1u, actual.settled);
    EXPECT_EQ(0u, actual.failed);
    std::set<Chunk> wanted;
    for (const auto& [file, kind, offset, length] : expected[wave]) {
      auto eof = source.sources.at(file)->size();
      auto end = std::min(eof, offset + length + kReadViewSlack);
      for (auto chunk = offset / CHUNK * CHUNK; chunk < end; chunk += CHUNK) wanted.emplace(file, chunk);
    }
    uint64_t bytes = 0;
    for (const auto& [file, off] : wanted) {
      ASSERT_TRUE(unavailable.emplace(file, off).second) << file << ':' << off;
      bytes += std::min(CHUNK, source.sources.at(file)->size() - off);
    }
    EXPECT_EQ(wanted, actual.fetched);
    EXPECT_EQ(bytes, actual.bytes);
  }
}

TEST_P(TermReadResolverTest, PhysicalWavesAndFreshWarmRequests) {
  for (int segments : {1, 2, 10}) {
    SCOPED_TRACE(segments);
    Corpus corpus(segments);
    IndexReader direct(*corpus.ram, corpus.snapshot);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader cached(dir, corpus.snapshot);
    for (int mode = 0; mode < 6; ++mode) {
      SCOPED_TRACE(mode);
      const bool useSmall = mode == 0 || mode == 2 || mode == 3;
      const bool useLarge = mode == 1 || mode == 2 || mode == 4;
      const bool statsOnly = mode == 3 || mode == 4;
      const bool catalogMiss = mode == 5;
      uint8_t products = statsOnly || catalogMiss ? TERM_STATS : TERM_STATS | TERM_DOCS | TERM_POSITIONS | FIELD_NORMS;
      std::vector<std::set<Logical>> expected(catalogMiss ? 0 : (useLarge ? 2 : 1) + (statsOnly ? 0 : 1));
      std::set<Chunk> opened;
      counts->discardUnpinned();
      for (auto& segment : direct.segments()) {
        auto& core = segment.postingsReader().core();
        auto primary = Postings::getIndexFileName(core.segmentName(), 0);
        const auto& catalog = core.catalogRange();
        for (uint64_t offset = catalog.offset / CHUNK * CHUNK; offset < catalog.offset + catalog.length; offset += CHUNK) {
          opened.emplace(primary, offset);
        }
        core.forEachBaseFile([&](uint32_t file, uint64_t) {
          opened.emplace(Postings::getIndexFileName(core.segmentName(), file), 0);
        });
        for (bool small : {true, false}) {
          if (small ? !useSmall : !useLarge) continue;
          auto& field = *segment.postingsReader().fieldInfo(small ? "small" : "large");
          auto dictionary = field.terms()->dictionaryBlocks();
          EXPECT_EQ(small, dictionary.bytes <= TermReadResolver::SMALL_DICTIONARY_BYTES);
          add(expected[0], core, field.termBlockOffsets(), PartKind::TERM_OFFSETS);
          add(expected[0], core, field.termTrie(), PartKind::TERM_TRIE);
          if (small) add(expected[0], core, dictionary, PartKind::TERM_BLOCKS);
          if (!statsOnly) {
            auto& finalData = expected[small ? 1 : 2];
            add(finalData, core, field.normsValues(segment.maxDoc()), PartKind::NORMS);
            add(finalData, core, field.docsBitmap(), PartKind::DOCS_BITMAP);
          }
          MemPool pool;
          TermsEnum cursor(pool, segment.postingsReader(), field, TermsEnum::Exact{});
          cursor.bindRouting(core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                             core.slice(field.termTrie(), PartKind::TERM_TRIE));
          TermsEnum whole(pool, segment.postingsReader(), field);
          for (int index : {80, 81, 120}) {
            const auto& target = (small ? corpus.small : corpus.large)[index];
            auto block = cursor.blockPart(cursor.routeBlock(target.name));
            if (!small) add(expected[1], core, block.slice, PartKind::TERM_BLOCKS);
            if (statsOnly) continue;
            ASSERT_TRUE(whole.seek(target.name));
            auto state = whole.postingsState();
            auto [start, end] = whole.positionsExtent();
            ASSERT_EQ(1u, field.terms()->runs.size());
            const auto& run = field.terms()->runs.front();
            auto& wave = expected[small ? 1 : 2];
            add(wave, core, run.docs.subSlice(state.docsStart, state.docsEnd - state.docsStart), PartKind::DOCS);
            add(wave, core, run.positions.subSlice(start, end - start), PartKind::POSITIONS);
          }
        }
      }
      for (bool warm : {false, true}) {
        TestReadScope scope;
        Trace trace(cached, *sources);
        Declarations declared(cached);
        if (catalogMiss) declared.reads.term(declared.planning, "small", "zz", products);
        for (bool small : {true, false}) {
          if (small ? !useSmall : !useLarge) continue;
          for (int index : {80, 81, 120}) {
            auto& term = (small ? corpus.small : corpus.large)[index];
            declared.reads.term(declared.planning, small ? "small" : "large", term.name,
                                small ? products : (uint8_t)(products & ~FIELD_NORMS));
          }
        }
        if (useLarge && !statsOnly) declared.reads.field(declared.planning, "large", FIELD_NORMS);
        auto before = counts->sourceReads(), checks = counts->totalChecks();
        declared.resolve(*currentReadScope);
        if (warm) {
          EXPECT_TRUE(trace.waves.empty());
          EXPECT_EQ(before, counts->sourceReads());
        } else {
          verifyWaves(trace, *sources, expected, opened);
        }
        if (catalogMiss) {
          auto* field = declared.cache->getCachedFieldInfo("small");
          EXPECT_FALSE(declared.cache->getCachedTerminfo(*field, "zz", products));
          EXPECT_EQ(checks, counts->totalChecks());
        }
        before = counts->sourceReads(), checks = counts->totalChecks();
        for (bool small : {true, false}) {
          if (small ? !useSmall : !useLarge) continue;
          auto* field = declared.cache->getCachedFieldInfo(small ? "small" : "large");
          for (int index : {80, 81, 120}) {
            const auto& spec = (small ? corpus.small : corpus.large)[index];
            auto* term = declared.cache->getCachedTerminfo(*field, spec.name,
                small ? products : (uint8_t)(products & ~FIELD_NORMS));
            ASSERT_NE(nullptr, term);
            EXPECT_EQ(64 * segments, term->termStats.docFreq);
            EXPECT_EQ(192 * segments, term->termStats.totalTermFreq);
            EXPECT_EQ(products & ~FIELD_NORMS, term->available(0));
            if (statsOnly) continue;
            auto* docs = term->useDocsEnum<DocsEnumTier::POSITIONS>(declared.pool, cached.segments()[0]);
            ASSERT_NE(nullptr, docs);
            PosEnum positions(*docs);
            for (const auto& expectedDoc : spec.docs) {
              EXPECT_EQ(expectedDoc.docid, docs->nextDoc());
              positions.startPositions();
              for (int pos : {0, 2, 4}) EXPECT_EQ(pos, positions.nextPosition());
            }
          }
        }
        EXPECT_EQ(before, counts->sourceReads());
        EXPECT_EQ(checks, counts->totalChecks());
        if (!statsOnly && useLarge) {
          auto& field = *declared.cache->getCachedFieldInfo("large");
          declared.cache->bindFieldNorms(field);
          EXPECT_EQ(checks, counts->totalChecks());
          auto& segment = cached.segments().front();
          NormsReader norms(segment.postingsReader(), *field.segInfos.at(segment));
          EXPECT_EQ(3, norms.value(0));
          EXPECT_EQ(before, counts->sourceReads());
        }
      }
    }
    counts->discardUnpinned();
    TestReadScope scope;
    Trace trace(cached, *sources);
    MemPool pool;
    TermFactsCache demand(pool, cached);
    auto* field = demand.getCachedFieldInfo("large");
    auto key = corpus.large[80].name;
    auto* term = demand.getCachedTerminfo(*field, key, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
    ASSERT_NE(nullptr, term);
    EXPECT_EQ(64 * segments, term->termStats.docFreq);
    ASSERT_EQ(3u, trace.waves.size());
    EXPECT_EQ((size_t)segments, trace.waves[1].slots.size());
    EXPECT_EQ((size_t)segments * 2, trace.waves[2].slots.size());
  }
}

TEST_P(TermReadResolverTest, BoundedMergeCannotSkipAPresentKeyAfterACollidingMiss) {
  Corpus corpus(1);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto& postings = direct.segments()[0].postingsReader();
  auto& core = postings.core();
  const auto& field = *postings.fieldInfo("large");
  MemPool pool;
  TermsEnum cursor(pool, postings, field, TermsEnum::Exact{});
  cursor.bindRouting(core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                     core.slice(field.termTrie(), PartKind::TERM_TRIE));
  auto& terms = corpus.large;
  auto hash = [](std::string_view key) { return (uint8_t)XXH3_64bits(key.data(), key.size()); };
  std::string miss;
  for (int attempt = 0; miss.empty(); ++attempt) {
    auto candidate = terms[80].name + std::to_string(attempt);
    if (hash(candidate) == hash(terms[95].name)) miss = std::move(candidate);
  }
  auto ordinal = cursor.routeBlock(terms[81].name);
  std::string lower = terms[64].name.substr(0, 5);
  std::string upper = terms[95].name + 'x';
  ASSERT_LT(lower, terms[64].name);
  ASSERT_GT(upper, terms[95].name);
  ASSERT_LT(miss, terms[81].name);
  for (auto key : {lower, miss, upper}) ASSERT_EQ(ordinal, cursor.routeBlock(key)) << key.substr(0, 8);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader cached(dir, corpus.snapshot);
  counts->discardUnpinned();
  auto slice = cursor.blockPart(ordinal).slice;
  auto& cachedCore = cached.segments()[0].postingsReader().core();
  for (bool residentBlock : {false, true}) {
    counts->discardUnpinned();
    TestReadScope scope;
    if (residentBlock) currentReadScope->pin(cachedCore.part(slice, PartKind::TERM_BLOCKS).whole());
    Trace trace(cached, *sources);
    Declarations declared(cached);
    for (auto key : {lower, miss, terms[81].name, upper}) declared.reads.term(declared.planning, "large", key, TERM_STATS);
    declared.resolve(*currentReadScope);
    ASSERT_EQ(residentBlock ? 1u : 2u, trace.waves.size());
    const auto& decoded = trace.waves.back();
    EXPECT_EQ(1u, decoded.decoded);
    if (!residentBlock) {
      EXPECT_EQ(1u, decoded.slots.size());
      EXPECT_EQ(4u, decoded.recipients.size());
      for (const auto& owner : decoded.recipients) {
        EXPECT_EQ(0u, owner.slot);
        EXPECT_EQ(&declared.cache.value(), owner.cache);
        EXPECT_EQ(0u, owner.segment);
        EXPECT_EQ("large", owner.field);
        EXPECT_TRUE(owner.term);
      }
    }
    auto* facts = declared.cache->getCachedFieldInfo("large");
    for (auto key : {lower, miss, upper}) EXPECT_EQ(0, facts->termInfos.at(key).termStats.docFreq);
    EXPECT_EQ(64, facts->termInfos.at(terms[81].name).termStats.docFreq);
  }
}


TEST_P(TermReadResolverTest, MixedWaveRetainsStreamsAndCopiedFrontiers) {
  Corpus corpus(2);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  TestReadScope scope;
  Trace trace(reader, *sources);
  Declarations declared(reader);
  auto small = corpus.small[80].name;
  auto large = corpus.large[80].name;
  auto first = SegmentSet::select(declared.pool, 2, [](size_t i) { return i == 0; });
  declared.cache.emplace(declared.pool, reader);
  declared.cache->declareTerm("small", small, TERM_STATS | TERM_DOCS, first);
  declared.reads.term(declared.planning, "large", large, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
  declared.resolve(*currentReadScope);
  ASSERT_EQ(3u, trace.waves.size());
  EXPECT_TRUE(std::ranges::any_of(trace.waves[1].asks, [](const auto& ask) {
    return std::get<1>(ask) == PartKind::DOCS;
  }));
  EXPECT_TRUE(std::ranges::none_of(trace.waves[1].asks, [](const auto& ask) {
    return std::get<1>(ask) == PartKind::POSITIONS;
  }));
  auto& smallField = *declared.cache->getCachedFieldInfo("small");
  auto& smallTerm = smallField.termInfos.at(small);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, smallTerm.available(0));
  EXPECT_EQ(TERM_STATS, smallTerm.available(1));
  EXPECT_TRUE(smallTerm.cold->requestedReady);
  auto& largeField = *declared.cache->getCachedFieldInfo("large");
  auto& largeTerm = largeField.termInfos.at(large);
  EXPECT_GT(counts->discardUnpinned(), 0u);
  auto& segment = reader.segments()[0];
  auto& postings = segment.postingsReader();
  auto& core = postings.core();
  auto& record = *largeField.segInfos.at(0);
  OperationReadScope probe;
  auto offsets = probe.scope.tryPin(core.part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
  auto trie = probe.scope.tryPin(core.part(record.termTrie(), PartKind::TERM_TRIE).whole());
  ASSERT_TRUE(offsets && trie);
  TermsEnum cursor(declared.pool, postings, record, TermsEnum::Exact{});
  cursor.bindRouting(*offsets, *trie);
  auto block = cursor.blockPart(cursor.routeBlock(large));
  EXPECT_FALSE(probe.scope.tryPin(core.part(block.slice, PartKind::TERM_BLOCKS).whole()));
  auto smallDocs = smallTerm.cold->segments[0].facts.docs;
  EXPECT_TRUE(probe.scope.tryPin(core.part(smallDocs, PartKind::DOCS).whole()));
  auto* positions = largeTerm.useDocsEnum<DocsEnumTier::POSITIONS>(declared.pool, segment);
  ASSERT_NE(nullptr, positions);
  EXPECT_GT(positions->visitTermImpactFrontier([](int32_t tf, int32_t) { EXPECT_GE(tf, 3); }), 0);
  auto before = counts->sourceReads();
  auto* docs = smallTerm.useDocsEnum<DocsEnumTier::DOCS>(declared.pool, reader.segments()[0]);
  ASSERT_NE(nullptr, docs);
  EXPECT_EQ(0, docs->nextDoc());
  EXPECT_EQ(before, counts->sourceReads());

  declared.cache->declareTerm("small", small, TERM_DOCS | TERM_POSITIONS);
  EXPECT_FALSE(smallTerm.cold->requestedReady);
  size_t waves = trace.waves.size();
  declared.resolve(*currentReadScope);
  ASSERT_GT(trace.waves.size(), waves);
  for (const auto& wave : std::span(trace.waves).subspan(waves)) {
    for (const auto& ask : wave.asks) {
      auto kind = std::get<1>(ask);
      EXPECT_TRUE(kind == PartKind::DOCS || kind == PartKind::POSITIONS);
    }
  }
  EXPECT_TRUE(smallTerm.cold->requestedReady);
  EXPECT_EQ(128, smallTerm.termStats.docFreq);
  EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, smallTerm.available(1));
  EXPECT_EQ(&smallTerm, declared.cache->getCachedTerminfo(smallField, small, TERM_DOCS | TERM_POSITIONS));
}

TEST_P(TermReadResolverTest, RootAndChildWeightsConsumeDeclaredFactsAndNorms) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder input;
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"one","root_w":"alpha beta","child_nested":[{"body_w":"alpha beta beta"}]})", arena));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  ASSERT_TRUE(collection.index(flatdoc("id", "two", "root_w", "alpha alpha beta",
                                       "sparse_w", "gamma delta"), UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counts, StrictWholeFiles::DENY);
  IndexReader direct(writer->dir, snapshot), cached(dir, snapshot);
  auto directChild = direct.view("child_nested");
  auto cachedChild = cached.view("child_nested");
  ASSERT_TRUE(cachedChild);
  TestReadScope scope;
  counts->discardUnpinned();
  Declarations roots(cached), children(*cachedChild);
  TermQuery root("root_w", "alpha"), child("child_nested.body_w", "beta");
  int32_t flags = Query::NEED_SCORES;
  root.validateLogical(roots.planning);
  child.validateLogical(children.planning);
  roots.reads.root(root, roots.planning, flags);
  children.reads.root(child, children.planning, flags);
  roots.reads.field(roots.planning, "sparse_w", FIELD_NORMS);
  TermFactsCache* caches[] = {&roots.cache.value(), &children.cache.value()};
  TermReadResolver::resolveDeclared(*currentReadScope, caches);
  auto before = counts->sourceReads();
  auto& sparse = *roots.cache->getCachedFieldInfo("sparse_w");
  ASSERT_TRUE(sparse.cold->requestedReady);
  roots.cache->bindFieldNorms(sparse);
  for (auto [query, directView, declared] : {std::tuple{&root, &direct, &roots},
                                            std::tuple{&child, directChild.get(), &children}}) {
    MemPool pool;
    Query::Context expected(pool, *directView);
    query->validateLogical(expected.planningContext());
    auto* lhs = expected.createRootWeight(*query, flags);
    auto* context = Query::Context::create(&declared->arena, declared->planning);
    auto* rhs = context->createRootWeight(*query, flags);
    auto scores = [&](IndexReader& view, Query::Weight& weight) {
      std::vector<std::tuple<int32_t, int32_t, float>> result;
      for (auto& segment : view.segments()) {
        if (!segment.hasSpace()) continue;
        if (auto* scorer = weight.createScorer(pool, segment)) {
          for (auto doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
            result.emplace_back(segment.ord, doc, scorer->score());
          }
        }
      }
      return result;
    };
    EXPECT_EQ(scores(*directView, *lhs), scores(declared->planning.topReader, *rhs));
  }
  auto& childField = *children.cache->getCachedFieldInfo("child_nested.body_w");
  auto& childTerm = childField.termInfos.at("beta");
  EXPECT_EQ(1, childTerm.termStats.docFreq);
  EXPECT_EQ(2, childTerm.termStats.totalTermFreq);
  EXPECT_EQ(before, counts->sourceReads());
}

TEST_P(TermReadResolverTest, IndependentFilesAreIssuedBeforeCompletionAndCancellationStopsAfterDrain) {
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    bool cancel = mode == 1;
    bool expire = mode == 2;
    Corpus corpus(2);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    counts->discardUnpinned();
    sources->gated = true;
    std::atomic<bool> stopped = false;
    auto checkpoint = TermReadResolver::Checkpoint{&stopped, [](void* context) {
      if (static_cast<std::atomic<bool>*>(context)->load()) throw RequestError("checkpoint expired");
    }};
    auto future = std::async(std::launch::async, [&] {
      TestReadScope scope;
      Trace trace(reader, *sources);
      Declarations declared(reader);
      auto key = corpus.large[80].name;
      declared.reads.term(declared.planning, "large", key, TERM_STATS | TERM_DOCS);
      if (cancel) {
        EXPECT_THROW(declared.resolve(*currentReadScope, checkpoint), RequestError);
        EXPECT_EQ(1u, trace.waves.size());
        return;
      }
      declared.resolve(*currentReadScope);
      auto& field = *declared.cache->getCachedFieldInfo("large");
      auto& term = field.termInfos.at(key);
      EXPECT_TRUE(term.unresolved);
      EXPECT_FALSE(term.cold->requestedReady);
      EXPECT_EQ(0, term.termStats.docFreq);
      EXPECT_EQ(TERM_STATS | TERM_DOCS, term.available(1));
      EXPECT_EQ(0, term.available(0));
      auto earlier = trace.waves.size();
      sources->gated = false;
      if (expire) {
        auto before = counts->sourceReads();
        EXPECT_THROW(declared.cache->getCachedTerminfo(field, key, TERM_STATS | TERM_DOCS), StorageReadExpiredError);
        EXPECT_EQ(before, counts->sourceReads());
        return;
      }
      auto* bound = declared.cache->getCachedTerminfo(field, key, TERM_STATS | TERM_DOCS);
      ASSERT_EQ(&term, bound);
      EXPECT_EQ(128, bound->termStats.docFreq);
      ASSERT_GT(trace.waves.size(), earlier);
      const auto& core = reader.segments()[1].postingsReader().core();
      auto healthy = Postings::getIndexFileNamePrefix(core.id(), core.epoch());
      for (const auto& wave : std::span(trace.waves).subspan(earlier)) for (const auto& ask : wave.asks) {
        EXPECT_FALSE(std::get<0>(ask).starts_with(healthy));
        EXPECT_NE(PartKind::POSITIONS, std::get<1>(ask));
      }
    });

    auto complete = [&](std::exception_ptr error = {}, std::string_view prefix = {}) {
      for (auto it = sources->sources.rbegin(); it != sources->sources.rend(); ++it) {
        if (!it->first.starts_with(prefix)) continue;
        auto pending = it->second->gate.pending();
        for (auto ticket = pending.rbegin(); ticket != pending.rend(); ++ticket) it->second->gate.complete(*ticket, error);
      }
    };
    auto drain = scope_guard([&] {
      for (const auto& [name, file] : sources->sources) file->gate.setEnqueueLimit(0);
      complete();
      if (future.valid()) future.wait();
    });
    auto prefix = [&](size_t segment) {
      const auto& core = reader.segments()[segment].postingsReader().core();
      return Postings::getIndexFileNamePrefix(core.id(), core.epoch());
    };
    auto first = prefix(0);
    auto second = prefix(1);
    auto pending = [&](std::string_view prefix) {
      return std::ranges::any_of(sources->sources, [&](const auto& pair) {
        return pair.first.starts_with(prefix) && !pair.second->gate.pending().empty();
      });
    };
    ASSERT_TRUE(waitForCache([&] { return pending(first) && pending(second); }));
    if (cancel) {
      stopped = true;
    } else if (expire) {
      auto source = sources->sources.lower_bound(first)->second;
      complete(std::make_exception_ptr(ReadExpiredError(source->identity(), ESTALE)), first);
    } else complete(std::make_exception_ptr(FileIOException("one segment routing failed")), first);
    EXPECT_EQ(std::future_status::timeout, future.wait_for(std::chrono::seconds(0)));
    complete();
    ASSERT_TRUE(waitForCache([&] {
      complete();
      return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
    }));
    future.get();
  }
}

TEST_P(TermReadResolverTest, PartialEnqueueSettlesWithoutAnExtraWave) {
  Corpus corpus(1);
  auto sources = std::make_shared<TrackedSources>(corpus.ram, true);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  if (GetParam()) {
    for (const auto& [name, file] : sources->sources) file->rejectSingle = true;
  }
  sources->gated = true;
  auto future = std::async(std::launch::async, [&] {
    TestReadScope scope;
    Trace trace(reader, *sources);
    Declarations declared(reader);
    for (auto n : {80, 280, 480}) {
      declared.reads.term(declared.planning, "large", corpus.large[n].name, TERM_STATS);
    }
    declared.resolve(*currentReadScope);
    EXPECT_EQ(2u, trace.waves.size());
    auto& field = *declared.cache->getCachedFieldInfo("large");
    for (auto n : {80, 280, 480}) {
      auto& term = field.termInfos.at(corpus.large[n].name);
      EXPECT_TRUE(term.cold->requestedReady);
      EXPECT_EQ(64, term.termStats.docFreq);
    }
  });
  auto complete = [&] {
    for (const auto& [name, file] : sources->sources) {
      for (auto ticket : file->gate.pending()) file->gate.complete(ticket);
    }
  };
  auto drain = scope_guard([&] {
    for (const auto& [name, file] : sources->sources) file->gate.setEnqueueLimit(0);
    complete();
    if (future.valid()) future.wait();
  });
  ASSERT_TRUE(waitForCache([&] {
    complete();
    return future.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }));
  future.get();
  EXPECT_TRUE(std::ranges::any_of(sources->sources, [](const auto& source) {
    return source.second->rejected.load() != 0;
  }));
}

TEST_P(TermReadResolverTest, UnusedStorageErrorLeavesOtherTermsUsable) {
  Corpus corpus(2);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  TestReadScope scope;
  Declarations declared(reader);
  auto& cache = declared.cache.emplace(declared.pool, reader);
  auto& field = *cache.getCachedFieldInfo("large");
  auto bad = corpus.large[80].name;
  auto good = corpus.large[280].name;
  ASSERT_TRUE(cache.getCachedTerminfo(field, bad, TERM_STATS));
  ASSERT_TRUE(cache.getCachedTerminfo(field, good, TERM_STATS));
  auto first = SegmentSet::select(declared.pool, 2, [](size_t i) { return i == 0; });
  auto second = SegmentSet::select(declared.pool, 2, [](size_t i) { return i == 1; });
  cache.declareTerm("large", bad, TERM_DOCS, first);
  cache.declareTerm("large", good, TERM_DOCS, second);
  auto& core = reader.segments()[0].postingsReader().core();
  auto prefix = Postings::getIndexFileNamePrefix(core.id(), core.epoch());
  for (auto& [file, source] : sources->sources) {
    if (file.starts_with(prefix)) source->failureAt = TrackedSources::FAIL_FILE;
  }
  Trace trace(reader, *sources);
  ASSERT_NO_THROW(declared.resolve(*currentReadScope));
  ASSERT_EQ(1u, trace.waves.size());
  EXPECT_EQ(2u, trace.waves[0].slots.size());
  EXPECT_EQ(1u, trace.waves[0].failed);
  auto* goodTerm = cache.getCachedTerminfo(field, good, TERM_DOCS, second);
  ASSERT_NE(nullptr, goodTerm);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, goodTerm->available(1));
  try {
    cache.getCachedTerminfo(field, bad, TERM_DOCS, first);
    FAIL() << "demand should surface the storage error";
  } catch (const std::runtime_error& error) {
    EXPECT_STREQ("premature source EOF", error.what());
  }
}

TEST_P(TermReadResolverTest, WholeDictionaryFailureRetriesOnlyNarrowerBlocks) {
  for (int size : {32, 192}) {
    Corpus corpus(1, size);
    auto sources = std::make_shared<TrackedSources>(corpus.ram, false, true);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    counts->discardUnpinned();
    TestReadScope scope;
    Trace trace(reader, *sources);
    Declarations declared(reader);
    auto& cache = declared.cache.emplace(declared.pool, reader);
    auto& field = *cache.getCachedFieldInfo("small");
    auto& core = reader.segments()[0].postingsReader().core();
    auto& record = *field.segInfos.at(0);
    auto dictionary = record.terms()->dictionaryBlocks();
    ASSERT_GT(dictionary.bytes, CHUNK);
    auto file = Postings::getIndexFileName(core.segmentName(), dictionary.location.filenum());
    auto source = sources->sources.at(file);
    source->failOnce = true;
    source->failureAt = dictionary.location.offset();
    auto key = corpus.small[16].name;
    if (size == 32) {
      EXPECT_THROW(cache.getCachedTerminfo(field, key, TERM_STATS), std::runtime_error);
      ASSERT_EQ(1u, trace.waves.size());
      EXPECT_TRUE(field.termInfos.at(key).unresolved);
    } else {
      ASSERT_NE(nullptr, cache.getCachedTerminfo(field, key, TERM_STATS));
      ASSERT_EQ(2u, trace.waves.size());
      ASSERT_EQ(1u, trace.waves[1].slots.size());
      EXPECT_LT(std::get<3>(trace.waves[1].slots[0].range), dictionary.bytes);
    }
    EXPECT_EQ(1u, trace.waves[0].failed);
    Logical ask(file, PartKind::TERM_BLOCKS, dictionary.location.offset(), dictionary.bytes);
    EXPECT_EQ(1, std::ranges::count_if(trace.waves, [&](const auto& wave) { return wave.asks.contains(ask); }));
  }
}

TEST_P(TermReadResolverTest, FailedNormComponentIsAskedOnlyOncePerInvocation) {
  for (bool synchronous : {false, true}) {
    Corpus corpus(1);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    counts->discardUnpinned();
    TestReadScope scope;
    Declarations declared(reader);
    auto& cache = declared.cache.emplace(declared.pool, reader);
    auto& field = *cache.getCachedFieldInfo("large");
    auto first = corpus.large[80].name;
    auto second = corpus.large[280].name;
    ASSERT_TRUE(cache.getCachedTerminfo(field, first, TERM_STATS));
    cache.declareTerm("large", first, FIELD_NORMS);
    cache.declareTerm("large", second, FIELD_NORMS);
    cache.declareField("large", FIELD_NORMS);
    auto& segment = reader.segments()[0];
    auto& core = segment.postingsReader().core();
    auto part = field.segInfos.at(0)->normsValues(segment.maxDoc());
    auto file = Postings::getIndexFileName(core.segmentName(), part.location.filenum());
    auto source = sources->sources.at(file);
    if (synchronous) counts->failNextRounds(1);
    else source->failureAt = part.location.offset();
    Trace trace(reader, *sources);
    ASSERT_NO_THROW(declared.resolve(*currentReadScope));
    EXPECT_FALSE(field.cold->requestedReady);
    EXPECT_FALSE(field.termInfos.at(first).cold->requestedReady);
    EXPECT_FALSE(field.termInfos.at(second).unresolved);
    EXPECT_FALSE(field.termInfos.at(second).cold->requestedReady);
    Logical ask(file, PartKind::NORMS, part.location.offset(), part.bytes);
    auto asks = [&] {
      return std::ranges::count_if(trace.waves, [&](const auto& wave) { return wave.asks.contains(ask); });
    };
    EXPECT_EQ(synchronous ? 0 : 1, asks());
    source->failureAt = TrackedSources::NO_FAILURE_BYTE;
    ASSERT_TRUE(cache.getCachedTerminfo(field, second, FIELD_NORMS));
    EXPECT_EQ(synchronous ? 1 : 2, asks());
  }
}

TEST_P(TermReadResolverTest, FailedSecondMaskUnionPreservesTheCertificate) {
  Corpus corpus(3);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  TestReadScope scope;
  RequestMemTracker tracker(1 << 20);
  RequestMemResource upstream(tracker, "term facts");
  MemPool pool(&upstream);
  TermFactsCache cache(pool, reader);
  auto selected = [&](size_t segment) {
    return SegmentSet::select(pool, 3, [&](size_t i) { return i == segment; });
  };
  auto docs = selected(0);
  auto positions = selected(1);
  auto upgrade = selected(2);
  auto key = corpus.large[80].name;
  cache.declareTerm("large", key, TERM_DOCS, docs);
  cache.declareTerm("large", key, TERM_POSITIONS, positions);
  TermFactsCache* views[] = {&cache};
  TermReadResolver::resolveDeclared(*currentReadScope, views);
  auto& field = *cache.getCachedFieldInfo("large");
  auto& term = field.termInfos.at(key);
  ASSERT_TRUE(term.cold->requestedReady);
  pool.reserve(2 * sizeof(uint64_t));
  pool.alloc(pool.spaceLeft() - sizeof(uint64_t));
  auto fill = tracker.ceiling() - tracker.bytes();
  tracker.charge(fill, "test", "fill heap budget");
  auto restore = scope_guard([&] { tracker.release(fill); });
  EXPECT_THROW(cache.declareTerm("large", key, TERM_DOCS | TERM_POSITIONS, upgrade), ResourceExhaustedError);
  EXPECT_EQ(0u, pool.spaceLeft());
  EXPECT_TRUE(term.cold->requestedReady);
  EXPECT_FALSE(term.cold->requested->covers(TERM_DOCS, upgrade));
  tracker.release(fill);
  fill = 0;
  EXPECT_EQ(&term, cache.getCachedTerminfo(field, key, TERM_DOCS, upgrade));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term.available(2));
}

TEST_P(TermReadResolverTest, HeapBreakerPropagatesBeforeAnySpeculativeSubmission) {
  Corpus corpus(1);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  RequestMemTracker memory(1);
  MemPool pool;
  TestReadScope scope;
  TermFactsCache cache(pool, reader, false, &memory);
  cache.declareTerm("large", corpus.large[80].name, TERM_STATS);
  TermFactsCache* input[] = {&cache};
  auto before = counts->readCounts();
  EXPECT_THROW(TermReadResolver::resolveDeclared(*currentReadScope, input), ResourceExhaustedError);
  EXPECT_EQ(before.rounds, counts->readCounts().rounds);
  EXPECT_EQ(0u, memory.bytes());
}


TEST_P(TermReadResolverTest, CorruptBlockParksOnlyItsTermsUntilDemand) {
  Corpus corpus(1);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto& postings = direct.segments()[0].postingsReader();
  auto& core = postings.core();
  auto& field = *postings.fieldInfo("large");
  MemPool pool;
  TermsEnum cursor(pool, postings, field, TermsEnum::Exact{});
  cursor.bindRouting(core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                     core.slice(field.termTrie(), PartKind::TERM_TRIE));
  auto bad = corpus.large[800].name;
  auto good = corpus.large[120].name;
  auto block = cursor.blockPart(cursor.routeBlock(bad)).slice;
  auto file = Postings::getIndexFileName(core.segmentName(), block.location.filenum());
  auto bytes = corpus.ram->readAll(file);
  ASSERT_TRUE(bytes);
  InputStream input(bytes->data() + block.location.offset(), bytes->data() + block.end().offset());
  input.readPackedTerm();
  auto start = input.offset();
  input.readVlong();
  auto width = input.offset() - start;
  ASSERT_LE(width, 8);
  ASSERT_LT(field.terms()->runs.back().docs.bytes, (1ULL << (7 * width)) - 1);
  auto base = bytes->begin() + block.location.offset() + start;
  std::fill_n(base, width - 1, (char)0xff);
  base[width - 1] = (char)0x7f;
  ASSERT_TRUE(corpus.ram->publishFile(file, std::as_bytes(std::span(*bytes)), Directory::PublishMode::REPLACE));

  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  TestReadScope scope;
  Declarations declared(reader);
  declared.reads.term(declared.planning, "large", bad, TERM_STATS);
  declared.reads.term(declared.planning, "large", good, TERM_STATS | TERM_DOCS);
  declared.resolve(*currentReadScope);
  auto& cached = *declared.cache->getCachedFieldInfo("large");
  EXPECT_TRUE(cached.termInfos.at(bad).unresolved);
  EXPECT_TRUE(cached.termInfos.at(good).cold->requestedReady);
  EXPECT_THROW(declared.cache->getCachedTerminfo(cached, bad, TERM_STATS), SegmentCorruptError);
  EXPECT_EQ(64, declared.cache->getCachedTerminfo(cached, good, TERM_DOCS)->termStats.docFreq);
}

TEST_P(TermReadResolverTest, OverCapTermPreservesOtherResolvedFacts) {
  struct Pins final : PinAccount {
    uint64_t retained = 0;
    uint64_t limit = UINT64_MAX;
    void charge(uint64_t bytes) override {
      if (bytes > limit - retained) throw ResourceExhaustedError("fixture pin limit", "request_pin_limit_exceeded");
      retained += bytes;
    }
    void release(uint64_t bytes) noexcept override { retained -= bytes; }
  };
  Corpus corpus(1);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  auto account = std::make_shared<Pins>();
  ReadScope scope(ReadRole::REQUEST, account);
  ReadScopeBinding binding(&scope);
  Declarations declared(reader);
  auto key = corpus.large[80].name;
  auto& cache = declared.cache.emplace(declared.pool, reader);
  auto& field = *cache.getCachedFieldInfo("large");
  auto* term = cache.getCachedTerminfo(field, key, TERM_STATS);
  ASSERT_TRUE(term);
  account->limit = account->retained;
  declared.reads.term(declared.planning, "large", key, TERM_STATS | TERM_DOCS);
  declared.resolve(scope);
  EXPECT_FALSE(term->cold->requestedReady);
  EXPECT_EQ(TERM_STATS, term->available(0));
  EXPECT_THROW(cache.getCachedTerminfo(field, key, TERM_DOCS), ResourceExhaustedError);
  account->limit = UINT64_MAX;
  EXPECT_EQ(term, cache.getCachedTerminfo(field, key, TERM_DOCS));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term->available(0));
}

TEST(TermReadResolverPressureTest, HeadroomDrainIsReturnedToTheDemandedTerm) {
  Corpus corpus(1);
  cache::CacheOptions options;
  options.chunkBytes = CHUNK;
  options.capacityBytes = 2ULL << 20;
  options.reclaimReserveBytes = 0;
  auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
  CacheDirectory dir(corpus.ram, storage);
  IndexReader reader(dir, corpus.snapshot);
  auto& postings = reader.segments()[0].postingsReader();
  auto& field = *postings.fieldInfo("large");
  auto trie = postings.core().part(field.termTrie(), PartKind::TERM_TRIE).whole();
  {
    TestReadScope scope;
    postings.core().slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    currentReadScope->pin(trie);
  }
  // Leave a request in headroom while an independent range drives the real cache into drain.
  ReadScope old(ReadRole::REQUEST, {});
  ASSERT_TRUE(old.tryPin(trie));
  ASSERT_STREQ("headroom", old.protection());
  auto bytes = std::make_shared<char[]>(2 * options.capacityBytes);
  auto file = std::make_shared<RAMReadSource>(bytes, 2 * options.capacityBytes,
      ReadIdentity{"ram", "resolver-test", "one", "pressure"});
  CachedInputFile pressure(storage->engine(), file, {});
  EXPECT_THROW(old.pin(ReadPart::wholeFile(pressure, PartKind::DOCS).whole()), CacheMemoryLimitError);
  ASSERT_TRUE(storage->engine()->stats().draining);
  ReadScope fill(ReadRole::OPERATION, {});
  auto fillPart = ReadPart::wholeFile(pressure, PartKind::DOCS);
  for (size_t off = 0; off < options.capacityBytes; off += CHUNK) {
    try {
      fill.pin(fillPart.subrange(off, CHUNK - kReadViewSlack));
    } catch (const CacheMemoryLimitError&) {
      break;
    }
  }
  ReadScope scope(ReadRole::REQUEST, {});
  ReadScopeBinding binding(&scope);
  Declarations declared(reader);
  auto key = corpus.large[80].name;
  declared.reads.term(declared.planning, "large", key, TERM_STATS);
  declared.resolve(scope);
  auto& fieldInfo = *declared.cache->getCachedFieldInfo("large");
  EXPECT_TRUE(fieldInfo.termInfos.at(key).unresolved);
  try {
    declared.cache->getCachedTerminfo(fieldInfo, key, TERM_STATS);
    FAIL() << "term block should exceed available cache space during drain";
  } catch (const CacheMemoryLimitError& error) {
    EXPECT_TRUE(error.details().draining());
    EXPECT_NE(nullptr, error.cause());
  }
}

INSTANTIATE_TEST_SUITE_P(Engines, TermReadResolverTest, ::testing::Bool(),
    [](const auto& info) { return info.param ? "Production" : "Reference"; });

} // namespace
} // namespace luxir::test
