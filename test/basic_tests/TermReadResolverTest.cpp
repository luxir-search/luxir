// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "test/BenchmarkReadIndex.h"
#include "test/CacheTestUtils.h"
#include "test/CollectionHelper.h"
#include "test/LocalReq.h"
#include "test/QueryBuild.h"
#include "test/RawTermField.h"
#include "test/ReadSources.h"
#include "test/SchemaBuilder.h"
#include "test/StrictStorage.h"
#include "test/TestReadScope.h"
#include "luxir/api/RequestFlags.h"
#include "luxir/index/SegmentMerger.h"
#include "luxir/query/BooleanQuery.h"
#include "luxir/query/AutomatonQuery.h"
#include "luxir/query/FuzzyQuery.h"
#include "luxir/query/NumericPredicateQuery.h"
#include "luxir/query/PhraseQuery.h"
#include "luxir/reader/DfaBlockCover.h"
#include "luxir/reader/DocsGroupEntries.h"
#include "luxir/reader/FilteredTermsEnum.h"
#include "luxir/reader/NormsReader.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/query/TermQuery.h"
#include "luxir/reader/PosEnum.h"
#include "luxir/store/FileIOException.h"
#include "luxir/store/FetchOutcome.h"
#include "luxir/store/StorageReadError.h"
#include "luxir/store/RAMReadSource.h"
#include "luxir/store/cache/CacheDirectory.h"
#include "luxir/util/Signal.h"
#include "luxir/util/automaton/RegExpParser.h"
#include "luxir/query/PrefixQuery.h"
#include "luxir/util/automaton/WildcardCompiler.h"

#include <deque>
#include <future>
#include <numeric>
#include <random>
#include <semaphore>
#include <set>

namespace luxir::test {
namespace {

const uint64_t CHUNK = minCacheChunk();
constexpr auto POSITIONED = FieldType::INDEX_DOCS_FREQS_POSITIONS;
using Event = TermReadResolver::WaveEvent;

class TrackedSources : public DelegatingDirectory {
public:
  static constexpr uint64_t NO_FAILURE_BYTE = UINT64_MAX;
  static constexpr uint64_t FAIL_FILE = UINT64_MAX - 1;

  struct Source : ReadSource {
    CountingReadSource count;
    GatedReadSource gate;
    std::shared_ptr<const std::atomic<bool>> gated;  // A fill can outlive the directory.
    bool partial;
    bool split;
    bool failOnce = false;
    std::atomic<uint64_t> failureAt = NO_FAILURE_BYTE;
    std::atomic<uint64_t> rejected = 0;
    std::atomic<bool> rejectSingle = false;

    Source(std::shared_ptr<ReadSource> source, std::shared_ptr<const std::atomic<bool>> gated, bool partial,
           bool split)
        : count(std::move(source)), gate(std::shared_ptr<ReadSource>(std::shared_ptr<ReadSource>(), &count)),
          gated(std::move(gated)), partial(partial), split(split) {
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
      if (*gated) {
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

  std::shared_ptr<std::atomic<bool>> gated = std::make_shared<std::atomic<bool>>(false);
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
  uint64_t bytesBeforeSeal = 0;
};

class Trace {
  const TrackedSources& source;
  StrictStorageCounters* reclaimAfterSettle;
  std::map<const InputFile*, std::string> names;
  std::map<std::string, size_t> baseline;
  TermReadResolver::Observer observer;
  const TermReadResolver::Observer* previous;

  void observe(const Event& event) {
    if (event.phase == Event::Phase::SEALED) {
      auto& wave = waves.emplace_back();
      wave.submitted = event.registered != 0;
      for (const auto& [name, file] : source.sources) {
        auto counts = file->count.snapshot();
        auto& seen = baseline[name];
        for (; seen < counts.submissions.size(); ++seen) wave.bytesBeforeSeal += counts.submissions[seen].length;
      }
      for (const auto& entry : event.frontier) {
        auto range = entry.range;
        auto kind = range.kind();
        // Docs read by windows are transient too.
        bool dictionary = kind == PartKind::TERM_OFFSETS || kind == PartKind::TERM_TRIE
            || kind == PartKind::TERM_BLOCKS || kind == PartKind::TERM_GUIDE;
        EXPECT_TRUE(dictionary ? entry.transient : !entry.transient || kind == PartKind::DOCS);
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
    if (reclaimAfterSettle) reclaimAfterSettle->discardUnpinned();
  }

public:
  std::vector<WaveTrace> waves;

  Trace(IndexReader& reader, const TrackedSources& source, StrictStorageCounters* reclaimAfterSettle = nullptr)
      : source(source), reclaimAfterSettle(reclaimAfterSettle), observer(*this),
        previous(TermReadResolver::setObserverForTests(&observer)) {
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

std::vector<RawTermSpec> terms(int size, int suffix = 170) {
  std::vector<RawTermSpec> result;
  for (int i = 0; i < size; ++i) {
    RawTermSpec term{std::format("t{:04}{}", i, std::string(suffix, (char)('a' + i % 26))), {}};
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
  std::vector<RawTermSpec> large;
  std::vector<RawTermSpec> pulsed;
  CommitSnapshot snapshot;

  explicit Corpus(int segments, int smallTerms = 192, bool varyNorms = false, bool extraField = false,
                  bool pulseField = false, int suffix = 170)
      : small(terms(smallTerms, suffix)), large(terms(832, suffix)) {
    if (pulseField) {
      pulsed = terms(832);
      for (auto& term : pulsed) {
        term.docs.resize(1);
        term.docs.front().tf = 1;
      }
    }
    std::string padding(2 * CHUNK, '\0');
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
          stream->write((char)(!flat || doc % 2 == 0 ? (varyNorms && i == segments - 1 ? 1 : 3) : 0));
        }
        auto part = writer.finishStream(std::move(stream));
        record.setNorms({part.location, flat ? field_parts::NormsMode::FLAT : field_parts::NormsMode::SPARSE});
        pad();
      };
      pad();
      write("small_w", small, true);
      write("large_w", large, false);
      if (extraField) write("extra_w", small, true);
      if (pulseField) writeRawTermField(writer, pool, "pulse_w", FieldType::INDEX_DOCS, pulsed);
      PostingsWriter::VersionRunsWriter versions(writer);
      for (uint32_t doc = 0; doc < 128; ++doc) versions.add(doc, (uint64_t)i * 128 + doc + 1);
      versions.finish();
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

std::vector<RawTermSpec> guideTerms(int count) {
  std::vector<RawTermSpec> specs;
  for (int i = 0; i < count; ++i) {
    auto name = std::format("{:04x}{}{:03x}{}", i / 64, std::string(210, 'x'),
                            2 * (i % 64), std::string(38, (char)('a' + i % 26)));
    RawTermSpec spec{std::move(name), {{0, i % 3 + 1}}};
    if (i % 2) spec.docs.push_back({1, 4});
    specs.push_back(std::move(spec));
  }
  return specs;
}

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

std::set<Chunk> openChunks(IndexReader& reader) {
  std::set<Chunk> opened;
  for (auto& segment : reader.segments()) {
    auto& core = segment.segmentCore();
    auto primary = Postings::getIndexFileName(core.segmentName(), 0);
    const auto& catalog = core.catalogRange();
    for (uint64_t off = catalog.offset / CHUNK * CHUNK; off < catalog.offset + catalog.length; off += CHUNK) {
      opened.emplace(primary, off);
    }
    core.forEachBaseFile([&](uint32_t file, uint64_t) {
      opened.emplace(Postings::getIndexFileName(core.segmentName(), file), 0);
    });
  }
  return opened;
}

void addExactRanges(std::span<std::set<Logical>> expected, IndexReader& direct,
                    std::string_view fieldName, std::span<const RawTermSpec> specs,
                    std::initializer_list<int> indices, uint8_t products, bool small) {
  for (auto& segment : direct.segments()) {
    auto& core = segment.segmentCore();
    auto& field = *segment.postingsReader().fieldInfo(fieldName);
    auto dictionary = field.terms()->dictionaryBlocks();
    ASSERT_EQ(small, dictionary.bytes <= TermReadResolver::SMALL_DICTIONARY_BYTES);
    add(expected[0], core, field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    add(expected[0], core, field.termTrie(), PartKind::TERM_TRIE);
    if (small) add(expected[0], core, dictionary, PartKind::TERM_BLOCKS);
    size_t dataWave = small ? 1 : 2;
    if (products & FIELD_NORMS) {
      add(expected[dataWave], core, field.normsValues(segment.maxDoc()), PartKind::NORMS);
      add(expected[dataWave], core, field.docsBitmap(), PartKind::DOCS_BITMAP);
    }
    MemPool pool;
    TermsEnum cursor(pool, segment.postingsReader(), field, TermsEnum::Exact{});
    cursor.bindRouting(core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                       core.slice(field.termTrie(), PartKind::TERM_TRIE));
    TermsEnum whole(pool, segment.postingsReader(), field);
    ASSERT_EQ(1u, field.terms()->runs.size());
    const auto& run = field.terms()->runs.front();
    for (int i : indices) {
      const auto& target = specs[i];
      if (!small) add(expected[1], core, cursor.blockPart(cursor.routeBlock(target.name)).slice, PartKind::TERM_BLOCKS);
      if (!(products & TERM_DOCS)) continue;
      ASSERT_TRUE(whole.seek(target.name));
      auto state = whole.postingsState();
      ASSERT_GT(state.docsEnd, state.docsStart);
      add(expected[dataWave], core, run.docs.subSlice(state.docsStart, state.docsEnd - state.docsStart), PartKind::DOCS);
      if (products & TERM_POSITIONS) {
        auto [start, end] = whole.positionsExtent();
        ASSERT_GT(end, start);
        add(expected[dataWave], core, run.positions.subSlice(start, end - start), PartKind::POSITIONS);
      }
    }
  }
}

uint64_t sourceBytes(const TrackedSources& sources) {
  uint64_t bytes = 0;
  for (const auto& [name, file] : sources.sources) bytes += file->count.snapshot().bytes;
  return bytes;
}

struct SmallRouting {
  uint64_t previous;
  explicit SmallRouting(uint64_t bytes) : previous(TermReadResolver::setSmallRoutingBytesForTests(bytes)) {}
  ~SmallRouting() { TermReadResolver::setSmallRoutingBytesForTests(previous); }
};

// The directory serves a field's first lookups. A field in use gets its routing back.
TEST_P(TermReadResolverTest, RepeatedColdLookupsLoadTheRouting) {
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  auto sources = std::make_shared<TrackedSources>(ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  auto& field = *reader.segments().front().postingsReader().fieldInfo("f");
  auto routing = field.termTrie().bytes + field.termBlockOffsets().bytes;
  TestReadScope reads;
  Trace trace(reader, *sources);
  auto guided = [&](size_t term) {
    auto first = trace.waves.size();
    MemPool pool;
    TermFactsCache cache(pool, reader);
    EXPECT_TRUE(cache.getCachedTerminfo(*cache.getCachedFieldInfo("f"), specs[term].name, TERM_STATS));
    for (; first < trace.waves.size(); ++first) {
      for (const auto& ask : trace.waves[first].asks) if (std::get<1>(ask) == PartKind::TERM_GUIDE) return true;
    }
    return false;
  };
  counts->discardUnpinned();
  EXPECT_FALSE(guided(1)); // Routing this small is read whole.
  SmallRouting small(0);
  counts->discardUnpinned();
  uint64_t lookups = 0;
  while (guided(lookups * 97 % specs.size())) ASSERT_LE(++lookups * 1024, routing);
  EXPECT_GE(lookups, routing / Postings::TERM_GUIDE_SPAN_BYTES);
  auto waves = trace.waves.size();
  EXPECT_FALSE(guided(5'000));
  EXPECT_LE(trace.waves.size(), waves + 1); // Only the block, if that.
}

TEST_P(TermReadResolverTest, ScannedDictionaryNeedsNoTermDirectory) {
  SmallRouting small(0);
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  counts->discardUnpinned();
  std::set<PartKind> asked;
  auto observe = [&](const Event& event) {
    if (event.phase == Event::Phase::SEALED) for (const auto& ask : event.frontier) asked.insert(ask.range.kind());
  };
  TermReadResolver::Observer observer(observe);
  auto* old = TermReadResolver::setObserverForTests(&observer);
  auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
  TestReadScope reads;
  TermFactsCache cache(pool, reader);
  auto& term = cache.declareTerm("f", specs[777].name, TERM_STATS);
  cache.declareField("f", TERM_DICTIONARY);
  TermFactsCache* caches[] = {&cache};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches);
  EXPECT_EQ(2, term.termStats.docFreq);
  EXPECT_EQ((std::set{PartKind::TERM_OFFSETS, PartKind::TERM_TRIE, PartKind::TERM_BLOCKS}), asked);
}

TEST_P(TermReadResolverTest, DirectoryRoutesTwoScanWindowsAndAnExactLookupTogether) {
  SmallRouting small(0);
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  const auto& terms = *record.terms();
  ASSERT_GT(terms.guideBytes, 0u);
  counts->discardUnpinned();
  TermInterval low{specs[777].name, specs[777].name}, high{specs[9501].name, specs[9501].name};
  TestReadScope reads;
  Declarations declared(reader);
  declared.reads.dictionary(declared.planning, "f", low);
  declared.reads.dictionary(declared.planning, "f", high);
  declared.reads.term(declared.planning, "f", specs[4001].name, TERM_STATS);
  size_t guides = 0;
  uint64_t guided = 0;
  std::vector<ReadExtent> windows;
  auto observe = [&](const Event& event) {
    if (event.phase != Event::Phase::SEALED) return;
    for (const auto& entry : event.frontier) {
      if (entry.range.kind() == PartKind::TERM_GUIDE) ++guides;
      if (entry.range.kind() == PartKind::TERM_BLOCKS) {
        guided += entry.range.extent().length();
        if (!entry.transient) windows.push_back(entry.range.extent());
      }
    }
  };
  TermReadResolver::Observer observer(observe);
  auto* old = TermReadResolver::setObserverForTests(&observer);
  auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
  auto& cache = *declared.cache;
  TermFactsCache* caches[] = {&cache};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &declared.reads);
  EXPECT_EQ(1u, guides);
  ASSERT_EQ(2u, windows.size());
  EXPECT_LT(windows[0].end(), windows[1].offset());
  for (auto extent : windows) EXPECT_LE(extent.length(), 2u * Postings::TERM_GUIDE_SPAN_BYTES);
  EXPECT_EQ(guided, terms.guidedBytes); // Each singleton selects its endpoint and guard group.
  ASSERT_GE(terms.guidedBytes, record.termBlockOffsets().bytes + record.termTrie().bytes);
  auto& field = *cache.getCachedFieldInfo("f");
  EXPECT_TRUE(field.cold->dictionaryReady.empty());
  auto compare = [&](DictionaryBindings binding, size_t index) {
    ASSERT_NE(nullptr, binding.at(0));
    TermsEnum cursor(pool, postings, record, binding.at(0));
    cursor.seekOrd((int64_t)index);
    EXPECT_EQ(specs[index].name, (std::string_view)cursor.term());
    EXPECT_EQ(specs[index].docs.size(), (size_t)cursor.docFreq());
  };
  auto fetched = counts->sourceReads();
  compare(cache.bindDictionaryScan(field, {low, {}}), 777);
  compare(cache.bindDictionaryScan(field, {high, {}}), 9501);
  EXPECT_EQ(fetched, counts->sourceReads());
  ASSERT_TRUE(cache.getCachedTerminfo(field, specs[4001].name, TERM_STATS));
  {
    MemPool nextPool;
    TermFactsCache next(nextPool, reader);
    auto& nextField = *next.getCachedFieldInfo("f");
    TermInterval middle{specs[6100].name, specs[6100].name};
    ASSERT_TRUE(next.bindDictionaryScan(nextField, {middle, {}}).at(0));
    EXPECT_EQ(1u, guides); // The next cold window uses the promoted routing.
  }
  cache.bindDictionaries(field);
  auto full = cache.bindDictionaryScan(field, {low, {}}).at(0);
  ASSERT_NE(nullptr, full);
  EXPECT_EQ(0, full->endBlock);
  EXPECT_EQ(terms.dictionaryBytes, full->blocks.size());
}

TEST_P(TermReadResolverTest, ManyDisjointIntervalsAndReverseBindsKeepStableViews) {
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  counts->discardUnpinned();
  TestReadScope reads;
  Declarations declared(reader), alias(reader);
  constexpr size_t first = 4000, past = 5000;
  auto interval = [&](size_t i) -> TermInterval { return {specs[i].name, specs[i].name}; };
  for (size_t i = first; i < past; ++i) declared.reads.dictionary(declared.planning, "f", interval(i));
  declared.reads.dictionary(alias.planning, "f", interval(first));
  TermFactsCache* caches[] = {&*declared.cache, &*alias.cache};
  SkipStatsScope work;
  TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &declared.reads);
  RecordProperty("projection_bound_comparisons", std::to_string(SkipStats::termScanIntervalComparisons));
  EXPECT_LT(SkipStats::termScanIntervalComparisons, 50 * (past - first));
  auto& other = *alias.cache->getCachedFieldInfo("f");
  ASSERT_TRUE(other.dictionaryView(0, interval(first)));
  auto before = SkipStats::termScanIntervalComparisons;
  auto fetched = counts->sourceReads();
  TermFactsCache late(pool, reader);
  auto& field = *late.getCachedFieldInfo("f");
  std::vector<const TermsEnum::DictionaryView*> earlier;
  for (size_t i = past; i-- > first;) {
    auto* view = late.bindDictionaryScan(field, {interval(i), {}}).at(0);
    ASSERT_TRUE(view && view->endBlock);
    earlier.push_back(view);
  }
  EXPECT_EQ(fetched, counts->sourceReads());
  RecordProperty("reverse_bind_bound_comparisons", std::to_string(SkipStats::termScanIntervalComparisons - before));
  EXPECT_LT(SkipStats::termScanIntervalComparisons - before, 80 * (past - first));
  TermInterval hull{specs[first].name, specs[past - 1].name};
  ASSERT_TRUE(late.bindDictionaryScan(field, {hull, {}}).at(0));
  EXPECT_EQ(1u, field.cold->dictionaryWindows[0].tree->size());
  for (size_t i : {first, past - 1, (first + past) / 2}) {
    TermsEnum cursor(pool, postings, record, earlier[past - 1 - i]);
    EXPECT_TRUE(cursor.seek(specs[i].name));
    EXPECT_EQ(i, (size_t)cursor.ord());
  }
}

TEST_P(TermReadResolverTest, PinCeilingKeepsBothSmallScanBodiesWindowed) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(2);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("large_w");
  const auto& body = record.terms()->dictionaryBlocks();
  ASSERT_LT(body.bytes, TermReadResolver::SMALL_SCAN_DICTIONARY_BYTES);
  auto end = record.termTrie().end().offset() + kReadViewSlack;
  auto ceiling = ((end + CHUNK - 1) / CHUNK - body.location.offset() / CHUNK) * CHUNK;
  counts->discardUnpinned();
  LuxirNode node;
  auto req = localReq(node.getSearchEngine());
  req->setReadPinLimit(ceiling);
  auto scope = req->makeReadScope();
  ReadFrameBinding binding({&scope, &req->control});
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("large_w");
  TermInterval key{corpus.large[400].name, corpus.large[400].name};
  auto dictionaries = cache.bindDictionaryScan(field, {key, {}});
  for (size_t i = 0; i < 2; ++i) {
    auto* view = dictionaries.at(i);
    ASSERT_TRUE(view && view->endBlock);
    EXPECT_LT(view->blocks.size(), body.bytes / 4);
  }
  EXPECT_LE(req->readPinnedBytes(), ceiling);
}

TEST_P(TermReadResolverTest, ResidentRoutingSelectsWindowBelowSmallBodyCutoff) {
  Corpus corpus(1);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("large_w");
  ASSERT_LT(record.terms()->dictionaryBytes, TermReadResolver::SMALL_SCAN_DICTIONARY_BYTES);
  counts->discardUnpinned();
  {
    TestReadScope preload;
    postings.core().slice(record.termBlockOffsets(), PartKind::TERM_OFFSETS);
    postings.core().slice(record.termTrie(), PartKind::TERM_TRIE);
  }
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("large_w");
  TermInterval key{corpus.large[400].name, corpus.large[400].name};
  auto* view = cache.bindDictionaryScan(field, {key, {}}).at(0);
  ASSERT_TRUE(view && view->endBlock);
  auto fetched = counts->sourceReads();
  TermFactsCache repeat(pool, reader);
  ASSERT_TRUE(repeat.bindDictionaryScan(*repeat.getCachedFieldInfo("large_w"), {key, {}}).at(0));
  EXPECT_EQ(fetched, counts->sourceReads());
}

TEST_P(TermReadResolverTest, LargeDictionaryWithoutDirectoryReadsRoutingThenWindow) {
  std::vector<RawTermSpec> specs;
  for (int i = 0; i < 6000; ++i) {
    specs.push_back({std::format("{:05x}{}", i, std::string(180, (char)('a' + i % 26))), {{0, 1}}});
  }
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  ASSERT_EQ(0u, record.terms()->guideBytes);
  ASSERT_GT(record.terms()->dictionaryBytes, 1u << 20);
  counts->discardUnpinned();
  TestReadScope reads;
  TermInterval interval{specs[4800].name, specs[4800].name};
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("f");
  auto binding = cache.bindDictionaryScan(field, {interval, {}});
  ASSERT_NE(nullptr, binding.at(0));
  EXPECT_LT(binding.at(0)->blocks.size(), 16u << 10);
  EXPECT_GT(binding.at(0)->blockOrigin, 768u << 10);
  TermsEnum cursor(pool, postings, record, binding.at(0));
  EXPECT_TRUE(cursor.seek(*interval.lower));
  EXPECT_EQ(4800, cursor.ord());
  EXPECT_THROW(cursor.seek(specs[0].name), std::out_of_range);
  auto fetched = counts->sourceReads();
  MemPool retryPool;
  TermFactsCache retry(retryPool, reader);
  auto& retryField = *retry.getCachedFieldInfo("f");
  EXPECT_TRUE(retry.bindDictionaryScan(retryField, {interval, {}}).at(0));
  EXPECT_EQ(fetched, counts->sourceReads());
}

TEST(DfaBlockCoverTest, JoinsTheNearestPiecesPastTheLimit) {
  automaton::Budget work;
  auto dfa = automaton::compileRegex("[ -~]t[0-9]", work);
  // Ten units per first byte; the digits after t lie in the seventh.
  auto floor = [](std::string_view key) {
    if (key.empty()) return 0;
    return 10 * (uint8_t)key[0] + (key.size() > 1 && key[1] >= 't' ? key[1] == 't' ? 6 : 7 : 0);
  };
  DfaBlockCover cover;
  planDfaBlockCover(dfa.view(), 2560, 4096, floor, [](int32_t last) { return last + 2; }, cover);
  EXPECT_FALSE(cover.whole);
  EXPECT_GE(cover.pieces.size(), DfaBlockCover::MAX_PIECES / 2);
  for (size_t i = 1; i < cover.pieces.size(); ++i) {
    EXPECT_LT(cover.pieces[i - 1].end, cover.pieces[i].first);
    EXPECT_LT(*cover.pieces[i - 1].upper.view(), *cover.pieces[i].lower.view());
  }
  auto covered = [&](const std::string& key) {
    return std::ranges::any_of(cover.pieces, [&](const auto& piece) {
      return piece.interval().permitsSeek(key) && piece.first <= floor(key) && floor(key) + 2 <= piece.end;
    });
  };
  for (char c = ' '; c <= '~'; ++c) {
    EXPECT_TRUE(covered({c}));
    EXPECT_TRUE(covered({c, 't'}));
    for (char d = '0'; d <= '9'; ++d) EXPECT_TRUE(covered({c, 't', d}));
  }
}

TEST(DfaBlockCoverTest, ClosesTheSmallestGapsAmongTies) {
  automaton::Budget work;
  auto dfa = automaton::compileRegex("[!-a]", work);
  // First units of the keys' runs: 48 of eight units, 15 of four, two of eight.
  std::vector<int32_t> starts{0};
  for (int i = 0; i < 65; ++i) starts.push_back(starts.back() + (i < 48 || i >= 63 ? 8 : 4));
  auto floor = [&](std::string_view key) {
    int lead = key.empty() ? 0 : std::clamp((uint8_t)key[0] - '!', 0, 65);
    return lead == 65 ? starts.back() - 1 : starts[lead];
  };
  DfaBlockCover cover;
  planDfaBlockCover(dfa.view(), starts.back(), 4096, floor, [](int32_t last) { return last + 3; }, cover);
  int covered = 0;
  for (const auto& piece : cover.pieces) covered += piece.end - piece.first;
  EXPECT_EQ(49u, cover.pieces.size());
  EXPECT_EQ(65 * 3 + 15 * 1 + 1 * 5, covered);
}

TEST_P(TermReadResolverTest, DfaCoverMatchesClassifiedTermsOnBothRoutes) {
  auto specs = guideTerms(11'200);
  std::mt19937 random(612);
  for (size_t i = 0; i < specs.size(); ++i) {
    auto lead = std::string_view("025BCDHKNRSTUbcdhknrstu")[random() % 23];
    specs[i].name.insert(0, 1, lead);
    specs[i].name.pop_back();
  }
  for (auto key : {"A!", "AA", "AB", "Nh", "Ni", "STAINKEA", "atain", "bgg", "bxxxxfoo",
                   "bxxxxz0000", "byz0000", "nhl", "nice", "nike", "ntain", "stainkea", "ya", "z",
                   "\xc3\xbf" "tain", "\xc4\x80" "tain", "\xff"}) {
    specs.push_back({key, {{0, 1}}});
  }
  specs.push_back({std::string("\0tain", 5), {{0, 1}}});
  for (int i = 1; i <= 4200; ++i) {
    specs.push_back({std::format("bxxxxz{:06}", i), {{0, 1}}});
    specs.push_back({std::format("byz{:06}", i), {{0, 1}}});
  }
  std::string longKey(PackedTerm::MAX_LEN, 'A');
  specs.push_back({longKey, {{0, 1}}});
  auto longPattern = "(" + longKey + "[bz]|z)";
  // These keys exercise shared beginnings.
  for (size_t i = 0; i < 40'000; ++i) {
    auto name = std::format("prod-{:06}", 963000 + i);
    if (i != 10151) name.append(170, (char)('a' + i % 26));
    specs.push_back({std::move(name), {{0, 1}}});
  }
  // Force an exact live key, a shorter separator and a cut inside UTF-8.
  for (auto [firstTerm, pad] : {std::pair{"ya", "xpad"}, {"z", "ybpad"}, {"\xc4\x80" "tain", "\xc1pad"}}) {
    auto lower = std::ranges::count_if(specs, [&](const auto& spec) { return spec.name < firstTerm; });
    while (lower % Postings::TERMS_BLOCK_SIZE) {
      specs.push_back({std::format("{}{}", pad, lower++), {{0, 1}}});
    }
  }
  std::ranges::sort(specs, {}, &RawTermSpec::name);
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto& direct = original->rootReader();
  const auto& directField = *direct.fieldInfo("f");
  TermsEnum cuts(writerPool, direct, directField);
  for (auto [separator, first] : {std::pair{"y", "ya"}, {"z", "z"}, {"\xc4", "\xc4\x80" "tain"}}) {
    ASSERT_TRUE(cuts.seekCeil(separator));
    EXPECT_EQ(first, (std::string_view)cuts.term());
    EXPECT_EQ(cuts.blockForOrd((int32_t)cuts.ord()).ordinal, cuts.routeBlock(separator));
  }
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  ASSERT_GT(record.terms()->guideBytes, 0u);
  auto cutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(cutoff); });
  struct Pattern { const char* name; const char* text; bool regex; bool caseless; };
  const Pattern cases[] = {
      {"A1 linear cycle", "[ab]x*foo", true, false},
      {"F1 class cycle", "[ab][a-y]*foo", true, false},
      {"A2 F2 last child gap", "nike", false, true},
      {"A3 F3 live endpoint", "[az]", true, false},
      {"A5 F4 shortened separator", "[ay]a", true, false},
      {"A6 intermediate prefixes", "AB", false, true},
      {"A6 accepted empty root", "A*", true, false},
      {"256-byte comparison key", longPattern.c_str(), true, false},
      {"NI", "NI", false, true},
      {"STAINKEA", "STAINKEA", false, true},
      {"?tain*", "?tain*", false, false},
      {"PROD-973151", "PROD-973151", false, true},
      {"fixed beginning with a suffix", "prod-.*151", true, false},
  };
  for (bool guide : {false, true}) {
    SmallRouting routing(guide ? 0 : UINT64_MAX);
    SCOPED_TRACE(guide);
    for (const auto& pattern : cases) {
      SCOPED_TRACE(pattern.name);
      counts->discardUnpinned();
      record.terms()->guidedBytes = 0;
      TestReadScope reads;
      MemPool pool;
      automaton::Budget work;
      auto dfa = pattern.regex ? automaton::compileRegex(pattern.text, work)
                               : automaton::compileWildcard(pattern.text, work, nullptr, pattern.caseless);
      auto [prefix, start] = dfa.commonPrefixAndState();
      auto suffix = dfa.commonSuffix();
      ASSERT_EQ(automaton::ByteDfaKind::NORMAL, dfa.view().classify());
      AutomatonQuery query("f", AutomatonQuery::Kind::REGEX, pattern.caseless, pattern.text, dfa.view(),
                           automaton::ByteDfaKind::NORMAL, {}, {prefix, suffix, start});
      TermFactsCache cache(pool, reader);
      auto& field = *cache.getCachedFieldInfo("f");
      std::string successor;
      auto interval = query.dictionaryInterval(successor);
      auto* automaton = query.dictionaryCover();
      const TermsEnum::DictionaryView* supplied = nullptr;
      if (automaton || !interval.whole()) {
        SkipStatsScope stats;
        supplied = cache.bindDictionaryScan(field, {interval, {}, automaton}).at(0);
        ASSERT_NE(nullptr, supplied);
        if (automaton) {
          EXPECT_FALSE(supplied->pieces.empty());
          RecordProperty(std::string(pattern.name) + (guide ? "_guide_floors" : "_trie_floors"),
                         std::to_string(SkipStats::termCoverFloors));
          RecordProperty(std::string(pattern.name) + (guide ? "_guide_pieces" : "_trie_pieces"),
                         std::to_string(SkipStats::termCoverPieces));
        }
      } else {
        EXPECT_FALSE(suffix.empty());
        cache.bindDictionaries(field);
      }
      using Visit = std::tuple<std::string, int64_t, int32_t>;
      struct Trace {
        std::vector<Visit> classified, accepted;
        int64_t visits;
        bool limited;
        bool operator==(const Trace&) const = default;
      };
      auto collect = [&](PostingsReader& source, const DecodedFieldRecord& fieldInfo,
                         const TermsEnum::DictionaryView* view, int64_t limit) {
        MemPool scratch;
        TermsEnum cursor(scratch, source, fieldInfo, view);
        DfaIntersectEnum scan(scratch, cursor, dfa.view(), {prefix, suffix, start});
        MultiTermBudget allowance(MultiTermLimits{.maxTermsExamined = limit});
        scan.setAllowance(allowance.scanAllowance());
        Trace trace{};
#ifndef NDEBUG
        auto recordVisit = [&](std::string_view key, int64_t ord) {
          trace.classified.emplace_back(key, ord, cursor.docFreq());
        };
        DfaIntersectEnum::VisitObserver observer{recordVisit};
        auto* previous = std::exchange(DfaIntersectEnum::visitObserverForTests, &observer);
        auto reset = scope_guard([&] { DfaIntersectEnum::visitObserverForTests = previous; });
#endif
        while (scan.next()) trace.accepted.emplace_back(scan.termView(), cursor.ord(), cursor.docFreq());
        trace.visits = scan.termsVisited();
        trace.limited = scan.stoppedAtVisitLimit();
        return trace;
      };
      auto full = collect(direct, directField, nullptr, 0);
      EXPECT_TRUE(full == collect(postings, record, supplied, 0));
      for (auto limit : {full.visits - 1, full.visits, full.visits + 1}) {
        if (limit <= 0) continue;
        EXPECT_TRUE(collect(direct, directField, nullptr, limit) == collect(postings, record, supplied, limit));
      }
      if (supplied && supplied->pieces.size() > 1) {
        const auto& first = supplied->pieces.front();
        TermsEnum cursor(pool, postings, record, supplied);
        ASSERT_TRUE(first.interval.upper);
        std::string between(*first.interval.upper);
        between += '\0';
        ASSERT_LT(between, *supplied->pieces[1].interval.lower);
        EXPECT_THROW(cursor.seekCeil(between), std::out_of_range);
        for (int64_t ord = 0; ord < record.indexedTotals().numTerms; ++ord) {
          if (cursor.blockForOrd((int32_t)ord).ordinal == first.endBlock) {
            EXPECT_THROW(cursor.seekOrd(ord), std::out_of_range);
            break;
          }
        }
      }
    }
  }
}

TEST_P(TermReadResolverTest, PinLimitedScanRetriesAnUnpublishedWindow) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(1);
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restoreSize = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  for (bool interrupt : {false, true}) {
    SCOPED_TRACE(interrupt);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    auto& postings = reader.segments().front().postingsReader();
    const auto& record = *postings.fieldInfo("large_w");
    ASSERT_GT(record.terms()->dictionaryBytes, 8 * CHUNK);
    auto file = sources->sources.at(Postings::getIndexFileName(postings.core().segmentName(),
        record.terms()->dictionaryBlocks().location.filenum()));
    counts->discardUnpinned();
    const auto& key = corpus.large[400].name;
    auto pattern = "(" + key + "|z)";
    automaton::Budget work;
    auto dfa = automaton::compileRegex(pattern, work);
    AutomatonQuery query("large_w", AutomatonQuery::Kind::REGEX, false, pattern, dfa.view(),
                         automaton::ByteDfaKind::NORMAL, {}, {});
    const auto* cover = interrupt ? &query : nullptr;
    TermInterval interval = cover ? TermInterval{} : TermInterval{key, key};
    Declarations declared(reader);
    declared.reads.dictionary(declared.planning, "large_w", interval, false, cover);
    auto& cache = *declared.cache;
    auto& field = *cache.getCachedFieldInfo("large_w");
    TermFactsCache* caches[] = {&cache};
    LuxirNode node;
    auto ceiling = (cover ? 16 : 8) * CHUNK;
    {
      auto req = localReq(node.getSearchEngine());
      req->setReadPinLimit(ceiling);
      std::stop_source stop;
      req->control.setStopToken(stop.get_token());
      auto scope = req->makeReadScope();
      ReadFrameBinding binding({&scope, &req->control});
      bool injected = false;
      auto observe = [&](const Event& event) {
        if (event.phase != Event::Phase::SEALED || injected) return;
        for (const auto& entry : event.frontier) {
          if (entry.range.kind() != PartKind::TERM_BLOCKS) continue;
          injected = true;
          EXPECT_FALSE(entry.transient);
          if (interrupt) stop.request_stop();
          else file->failureAt = entry.range.extent().offset() + 64;
          break;
        }
      };
      TermReadResolver::Observer observer(observe);
      auto* old = TermReadResolver::setObserverForTests(&observer);
      auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
      auto resolve = [&] {
        TermReadResolver::resolveDeclared(scope, caches, {nullptr, [](void*) { pollReadRequest(); }},
                                          nullptr, &declared.reads);
      };
      if (interrupt) {
        EXPECT_THROW(resolve(), RequestInterrupted);
      } else {
        EXPECT_NO_THROW(resolve());
      }
      EXPECT_TRUE(injected);
      EXPECT_EQ(nullptr, field.dictionaryView(0, interval, cover));
    }
    file->failureAt = TrackedSources::NO_FAILURE_BYTE;
    counts->discardUnpinned();
    auto req = localReq(node.getSearchEngine());
    req->setReadPinLimit(ceiling);
    auto scope = req->makeReadScope();
    ReadFrameBinding binding({&scope, &req->control});
    auto view = cache.bindDictionaryScan(field, {interval, {}, cover}).at(0);
    ASSERT_NE(nullptr, view);
    if (cover) {
      EXPECT_GT(view->pieces.size(), 1u);
    } else {
      EXPECT_GT(view->firstBlock, 0);
    }
    TermsEnum cursor(declared.pool, postings, record, view);
    ASSERT_TRUE(cursor.seek(key));
    EXPECT_EQ(400, cursor.ord());
    EXPECT_LE(req->readPinnedBytes(), ceiling);
  }
}

TEST_P(TermReadResolverTest, A7FullSpanCoverStillRequiresWholeRouting) {
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  ASSERT_GT(record.terms()->guideBytes, 0u);
  counts->discardUnpinned();
  SmallRouting routing(0);
  LuxirNode node;
  auto req = localReq(node.getSearchEngine());
  req->setReadPinLimit(16 << 20);
  auto scope = req->makeReadScope();
  ReadFrameBinding frame({&scope, &req->control});
  MemPool pool;
  automaton::Budget work;
  auto dfa = automaton::compileWildcard("???????q", work);
  // With no floor calls, the remaining frontier covers the full dictionary.
  auto previous = TermReadResolver::setCoverFloorCallsForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setCoverFloorCallsForTests(previous); });
  AutomatonQuery query("f", AutomatonQuery::Kind::WILDCARD, false, "???????q", dfa.view(),
                       automaton::ByteDfaKind::NORMAL, {}, {});
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("f");
  auto* cover = cache.bindDictionaryScan(field, {{}, {}, &query}).at(0);
  ASSERT_TRUE(cover && cover->pieces.size() == 1);
  EXPECT_EQ(0, cover->pieces.front().firstBlock);
  EXPECT_EQ(record.termBlockCount(), cover->pieces.front().endBlock);
  EXPECT_EQ(nullptr, field.dictionaryView(0, {}));
  cache.bindDictionaries(field);
  auto* whole = field.dictionaryView(0, {});
  ASSERT_NE(nullptr, whole);
  EXPECT_EQ(record.termTrie().bytes, whole->trie.size());
  EXPECT_EQ(record.terms()->dictionaryBytes, whole->blocks.size());
}

TEST_P(TermReadResolverTest, AbandonedCoverAttemptKeepsNoMemory) {
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  counts->discardUnpinned();
  auto cutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(cutoff); });
  SmallRouting routing(UINT64_MAX);
  MemPool pool;
  automaton::Budget work;
  // The first bind leaves the routing resident. The second then finds its
  // pieces at once, misses their blocks and hands over to the batch.
  auto bind = [&](size_t first, TermReadBatch* batch) {
    auto lead = [&](size_t i) { return specs[i].name.substr(0, 4); };
    auto pattern = std::format("({}|{}|{})x.*", lead(first), lead(first + 3000), lead(first + 6000));
    auto dfa = automaton::compileRegex(pattern, work);
    AutomatonQuery query("f", AutomatonQuery::Kind::REGEX, false, pattern, dfa.view(),
                         automaton::ByteDfaKind::NORMAL, {}, {});
    TestReadScope scope;
    RequestMemTracker memory(1 << 20);
    TermFactsCache cache(pool, reader, false, &memory, {}, batch);
    auto& field = *cache.getCachedFieldInfo("f");
    auto* cover = cache.bindDictionaryScan(field, {{}, {}, &query}).at(0);
    EXPECT_TRUE(cover && cover->pieces.size() > 1);
    return memory.bytes();
  };
  bind(0, nullptr);
  bool missed = false;
  TermReadBatch batch{.owner = &missed, .onMiss = [](void* owner, const TermReadBatch::Demand&) { *(bool*)owner = true; }};
  auto retried = bind(1500, &batch);
  EXPECT_TRUE(missed);
  EXPECT_EQ(bind(1500, nullptr), retried);
}

TEST_P(TermReadResolverTest, A8DistinctDfaDemandsAndAnIntervalShareRouting) {
  auto specs = guideTerms(48'000);
  for (size_t i = 0; i < specs.size(); ++i) {
    std::string_view prefix = i < 12000 ? "a" : i < 36000 ? "t" : i < 46800 ? "y" : "zz";
    specs[i].name.resize(specs[i].name.size() - prefix.size());
    specs[i].name.insert(0, prefix);
  }
  specs.insert(specs.begin() + 46800, {"z", {{0, 1}}});
  specs.insert(specs.begin() + 12000, {"m", {{0, 1}}});
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto sources = std::make_shared<TrackedSources>(ram, true, true);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  counts->discardUnpinned();
  auto cutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(cutoff); });
  SmallRouting routing(UINT64_MAX);
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  automaton::Budget work;
  auto first = automaton::compileWildcard("m", work, nullptr, true);
  auto second = automaton::compileWildcard("z", work, nullptr, true);
  AutomatonQuery a("f", AutomatonQuery::Kind::MATCH, true, "m", first.view(),
                   automaton::ByteDfaKind::NORMAL, {}, {});
  AutomatonQuery b("f", AutomatonQuery::Kind::MATCH, true, "z", second.view(),
                   automaton::ByteDfaKind::NORMAL, {}, {});
  Declarations declared(reader);
  auto interval = TermInterval{specs[15200].name, specs[15201].name};
  auto& planning = declared.planning;
  declared.reads.dictionary(planning, "f", interval);
  declared.reads.dictionary(planning, "f", {}, false, &a);
  declared.reads.dictionary(planning, "f", {}, false, &b);
  declared.reads.term(planning, "f", specs[17600].name, TERM_STATS);
  auto& cache = *declared.cache;
  auto& field = *cache.getCachedFieldInfo("f");
  TermFactsCache* caches[] = {&cache};
  LuxirNode node;
  auto req = localReq(node.getSearchEngine());
  auto trieRange = postings.core().part(record.termTrie(), PartKind::TERM_TRIE).whole();
  auto triePin = ReadScopeAccess::protectedRange(trieRange);
  bool splitRouting = triePin && CHUNK == 4096;
  if (splitRouting) req->setReadPinLimit(triePin->past - triePin->first);
  auto scope = req->makeReadScope();
  ReadFrameBinding frame({&scope, &req->control});
  auto& direct = original->rootReader();
  TermsEnum cursor(writerPool, direct, *direct.fieldInfo("f"));
  auto lastBlock = cursor.blockPart(cursor.routeBlock("z")).slice;
  auto bodyFile = sources->sources.at(Postings::getIndexFileName(postings.core().segmentName(),
                                                                 lastBlock.location.filenum()));
  bool injected = false, trieSettledFirst = false;
  {
    auto observe = [&](const Event& event) {
      if (event.phase == Event::Phase::SETTLED && !event.frontier.empty()) {
        trieSettledFirst |= std::ranges::all_of(event.frontier, [](const auto& slot) {
          return slot.range.kind() == PartKind::TERM_TRIE;
        }) && !event.results.front().error;
      }
      if (event.phase != Event::Phase::SEALED || injected) return;
      for (const auto& slot : event.frontier) {
        auto extent = slot.range.extent();
        if (slot.range.kind() != PartKind::TERM_BLOCKS || extent.offset() > lastBlock.location.offset()
            || extent.end() <= lastBlock.location.offset()) continue;
        bodyFile->failureAt = lastBlock.location.offset();
        injected = true;
        break;
      }
    };
    TermReadResolver::Observer observer(observe);
    auto* old = TermReadResolver::setObserverForTests(&observer);
    auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
    TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &declared.reads);
  }
  if (splitRouting) {
    EXPECT_TRUE(trieSettledFirst);
  }
  EXPECT_TRUE(injected);
  EXPECT_EQ(nullptr, field.dictionaryView(0, {}, &b));
  bodyFile->failureAt = TrackedSources::NO_FAILURE_BYTE;
  // The first scope still owns the products published before the failed read.
  TestReadScope retryReads;
  auto* va = field.dictionaryView(0, {}, &a);
  auto* vb = cache.bindDictionaryScan(field, {{}, {}, &b}).at(0);
  auto* vi = field.dictionaryView(0, interval);
  ASSERT_TRUE(va && vb && vi);
  EXPECT_NE(va, vb);
  EXPECT_TRUE(vi->pieces.empty());
  EXPECT_FALSE(va->pieces.empty());
  EXPECT_FALSE(vb->pieces.empty());
  EXPECT_EQ(nullptr, field.dictionaryView(0, {specs[16300].name, specs[16300].name}));
  for (auto [key, view] : {std::pair{"m", va}, std::pair{"z", vb}}) {
    TermsEnum cursor(declared.pool, postings, record, view);
    EXPECT_TRUE(cursor.seek(key));
  }
  Similarity::TermStats stats;
  EXPECT_TRUE(cache.lookupTermStats("f", specs[17600].name, stats));

  Declarations bulk(reader);
  std::deque<AutomatonQuery> queries;
  for (int i = 0; i < 2048; ++i) {
    auto& query = queries.emplace_back("f", AutomatonQuery::Kind::MATCH, true, "m", first.view(),
                                      automaton::ByteDfaKind::NORMAL, std::string_view{}, DfaScanPlan{});
    bulk.reads.dictionary(bulk.planning, "f", {}, false, &query);
  }
  TermFactsCache* many[] = {&*bulk.cache};
  SkipStatsScope measured;
  TermReadResolver::resolveDeclared(*currentReadScope(), many, {}, nullptr, &bulk.reads);
  auto& bound = *bulk.cache->getCachedFieldInfo("f");
  for (const auto& query : queries) EXPECT_TRUE(bound.dictionaryView(0, {}, &query));
  EXPECT_EQ(2048u, bound.cold->dictionaryCovers[0]->size());
  EXPECT_LT(SkipStats::termCoverFloors, 8 * (int64_t)queries.size());
  EXPECT_LT(SkipStats::termScanIntervalComparisons, 50 * (int64_t)queries.size());
}

TEST(TermReadResolverPressureTest, ScanUsesItsReadPastTheCacheView) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  auto specs = guideTerms(12'000);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  cache::CacheOptions options;
  options.chunkBytes = CHUNK;
  options.capacityBytes = 64 * CHUNK;
  options.reclaimReserveBytes = 0;
  options.headroom = false;
  auto storage = std::make_shared<CacheStorage>(options, std::make_shared<StorageMemory>());
  auto temp = std::filesystem::temp_directory_path() / ("luxir-dictionary-window-" + newUuid());
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(temp); });
  ASSERT_TRUE(storage->engine()->setOverflowDirectory(temp));
  CacheDirectory dir(ram, storage);
  IndexReader reader(dir, rawTermSnapshot(*original));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  TestReadScope reads;
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("f");
  TermInterval interval{specs[2500].name, specs[11'000].name};
  auto before = storage->engine()->stats().overflowReads;
  auto view = cache.bindDictionaryScan(field, {interval, {}}).at(0);
  ASSERT_NE(nullptr, view);
  EXPECT_GT(view->blocks.size(), options.capacityBytes);
  EXPECT_GT(view->blockOrigin, 0u);
  EXPECT_GT(storage->engine()->stats().overflowReads, before);
  TermsEnum cursor(pool, postings, record, view);
  RangeTermsEnum range(cursor, interval.lower, true, interval.upper, true);
  size_t ord = 2500;
  while (range.next()) {
    ASSERT_LE(ord, 11'000u);
    EXPECT_EQ((int64_t)ord, cursor.ord());
    EXPECT_EQ(specs[ord++].name, range.termView());
  }
  EXPECT_EQ(11'001u, ord);
  EXPECT_EQ(8502, range.termsVisited());
  EXPECT_EQ(view, cache.bindDictionaryScan(field, {interval, {}}).at(0));
}

TEST_P(TermReadResolverTest, WindowKeepsOrdinalsAcrossShortMergedRuns) {
  CollectionHelper source;
  source.getIndexWriter()->setMergeFactor(100);
  auto key = [](int ord) {
    if (ord == 32) return std::string("d");
    if (ord == 225) return std::string("z");
    if (ord < 32) return std::format("0{:03}", ord);
    return std::format("e{:03}{}", ord, std::string(140, (char)('a' + ord % 26)));
  };
  for (auto [first, end] : {std::pair{0, 33}, std::pair{33, 226}}) {
    std::vector<Doc> docs;
    for (int i = first; i < end; ++i) {
      docs.push_back(flatdoc("id", std::to_string(i), "body_w", key(i)));
    }
    if (!first) {
      for (int i = 0; i < 600; ++i) {
        docs.push_back(flatdoc("id", std::format("heavy{}", i), "body_w", "d d d"));
      }
    }
    ASSERT_TRUE(source.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto sourceReader = source.getIndexWriter()->snapshots.readers.getReader();
  std::vector<MergeInput> inputs;
  for (auto& segment : sourceReader->segments()) inputs.emplace_back(segment.segmentCoreShared());
  auto output = std::make_shared<RAMDir>();
  PostingsWriter writer(*output, 900, 1, -1);
  IndexRamBudget budget;
  MergeReservations reserves(budget);
  auto schema = source.collection().getSchema();
  StoredDictionaryRegistry dictionaries;
  dictionaries.setSchema(StoredDictionaryRegistry::prepareSchema(*schema));
  SegmentMerger merger(inputs, writer, reserves, 1, 1, 2, *schema, dictionaries);
  merger.merge();
  writer.finish();
  SegmentCore merged(*output, 900, 1);
  auto counts = counters();
  StrictDirectory dir(output, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(merged));
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("body_w");
  ASSERT_EQ(2u, record.terms()->runs.size());
  ASSERT_EQ(33, record.terms()->runs[1].firstTermOrd);
  ASSERT_EQ(2, record.terms()->runs[1].firstBlockOrd);
  auto previous = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(previous); });
  TestReadScope reads;
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto& field = *cache.getCachedFieldInfo("body_w");
  auto low = key(33), high = key(72);
  auto view = cache.bindDictionaryScan(field, {{low, high}, {}}).at(0);
  ASSERT_NE(nullptr, view);
  EXPECT_EQ(2, view->firstBlock);
  TermsEnum cursor(pool, postings, record, view);
  for (int i : {33, 72, 34, 65}) {
    cursor.seekOrd(i);
    EXPECT_EQ(i, cursor.ord());
    EXPECT_EQ(key(i), (std::string_view)cursor.term());
  }
  EXPECT_THROW(cursor.seekOrd(32), std::out_of_range);

  SCOPED_TRACE("A4 singleton landing and following step");
  automaton::Budget work;
  auto dfa = automaton::compileRegex("[az]", work);
  AutomatonQuery query("body_w", AutomatonQuery::Kind::REGEX, false, "[az]", dfa.view(),
                       automaton::ByteDfaKind::NORMAL, {}, {});
  auto cover = cache.bindDictionaryScan(field, {{}, {}, &query}).at(0);
  ASSERT_NE(nullptr, cover);
  ASSERT_EQ(2u, cover->pieces.size()) << record.termBlockCount();
  EXPECT_EQ(3, cover->pieces.front().endBlock);
  TermsEnum supplied(pool, postings, record, cover);
  DfaIntersectEnum scan(pool, supplied, dfa.view(), {});
  ASSERT_TRUE(scan.next());
  EXPECT_EQ("z", scan.termView());
  EXPECT_EQ(225, supplied.ord());
  EXPECT_FALSE(scan.next());
  EXPECT_EQ(2, scan.termsVisited());
}

TEST_P(TermReadResolverTest, ColdTermDirectoryAndWarmRepeat) {
  SmallRouting small(0);
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool writerPool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, writerPool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  auto& postings = original->rootReader();
  const auto& field = *postings.fieldInfo("f");
  auto guide = field.terms()->guide(field.termTrie());
  ASSERT_GT(guide.bytes, PackedTerm::MAX_BYTES);
  ASSERT_GT(field.terms()->dictionaryBytes, TermReadResolver::SMALL_DICTIONARY_BYTES);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(ram);
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  ASSERT_TRUE(reader.segments().front().postingsReader().fieldInfo("f"));
  counts->discardUnpinned();
  {
    TestReadScope reads;
    Trace trace(reader, *sources);
    auto lookup = [&] {
      MemPool pool;
      TermFactsCache cache(pool, reader);
      auto* info = cache.getCachedFieldInfo("f");
      auto* term = cache.getCachedTerminfo(*info, specs[777].name, TERM_STATS);
      ASSERT_TRUE(term);
      EXPECT_EQ(2, term->termStats.docFreq);
    };
    lookup();
    ASSERT_EQ(2u, trace.waves.size());
    std::set<Logical> expected;
    add(expected, *original, guide, PartKind::TERM_GUIDE);
    EXPECT_EQ(expected, trace.waves[0].asks);
    EXPECT_GT(trace.waves[0].bytes, 0u);
    ASSERT_EQ(1u, trace.waves[1].asks.size());
    EXPECT_EQ(PartKind::TERM_BLOCKS, std::get<1>(*trace.waves[1].asks.begin()));
    EXPECT_GT(trace.waves[1].bytes, 0u);
    RecordProperty("guide_logical_bytes", std::to_string(guide.bytes));
    RecordProperty("cold_guide_source_bytes", std::to_string(trace.waves[0].bytes));
    RecordProperty("cold_span_source_bytes", std::to_string(trace.waves[1].bytes));
    auto fetched = counts->sourceReads();
    lookup();
    EXPECT_EQ(fetched, counts->sourceReads());
  }

  // Resolve sorted hits and in-bounds neighbors together through a cold cache.
  counts->discardUnpinned();
  TestReadScope reads;
  Trace trace(reader, *sources);
  Declarations declared(reader);
  // A key between a group's separator and its first term is absent without a look at any block.
  std::vector<std::string> separators;
  {
    auto view = original->slice(guide, PartKind::TERM_GUIDE);
    InputStream input(view.data(), view.data() + view.size());
    while (input.left()) {
      separators.emplace_back((std::string_view)input.checkedPackedTerm());
      input.skip(sizeof(uint16_t));
      input.checkedVint();
    }
  }
  ASSERT_GT(separators.size(), 2u);
  for (const auto& separator : separators) declared.reads.term(declared.planning, "f", separator, TERM_STATS);
  std::vector<std::string> gaps;
  gaps.reserve(specs.size() - 1);
  for (size_t i = 0; i < specs.size(); ++i) {
    declared.reads.term(declared.planning, "f", specs[i].name, TERM_STATS);
    if (i + 1 < specs.size()) {
      auto& gap = gaps.emplace_back(specs[i].name);
      ++gap[216];
      declared.reads.term(declared.planning, "f", gap, TERM_STATS);
    }
  }
  declared.resolve(*currentReadScope());
  ASSERT_EQ(2u, trace.waves.size());
  EXPECT_EQ(PartKind::TERM_GUIDE, std::get<1>(*trace.waves[0].asks.begin()));
  counts->discardUnpinned();
  TermsEnum resident(writerPool, postings, field);
  auto& cache = *declared.cache;
  auto& cached = *cache.getCachedFieldInfo("f");
  for (size_t i = 0; i < specs.size(); ++i) {
    ASSERT_TRUE(resident.seek(specs[i].name));
    auto* hit = cache.getCachedTerminfo(cached, specs[i].name, TERM_STATS);
    ASSERT_TRUE(hit);
    auto* state = hit->statsState(0);
    ASSERT_TRUE(state);
    ASSERT_EQ(resident.ord(), state->termOrdinal);
    ASSERT_EQ(resident.docFreq(), state->docFreq);
    ASSERT_EQ(resident.totalTermFreq(), state->totalTermFreq);
    if (i == 777) {
      DocsOnlyEnum docs(*state);
      int32_t maxTf = 0;
      EXPECT_GT(docs.visitTermImpactFrontier([&](int32_t tf, int32_t) { maxTf = std::max(maxTf, tf); }), 0);
      EXPECT_EQ(4, maxTf);
    }
    if (i < gaps.size()) {
      ASSERT_FALSE(resident.seek(gaps[i]));
      ASSERT_FALSE(cache.getCachedTerminfo(cached, gaps[i], TERM_STATS));
    }
  }
  for (const auto& separator : separators) {
    ASSERT_EQ(resident.seek(separator), cache.getCachedTerminfo(cached, separator, TERM_STATS) != nullptr);
  }
  EXPECT_EQ(2u, trace.waves.size());
}

TEST_P(TermReadResolverTest, DamagedTermDirectoryOrBlockFailsExactLookup) {
  SmallRouting small(0);
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  const auto& field = *original->rootReader().fieldInfo("f");
  auto guide = field.terms()->guide(field.termTrie());
  ASSERT_GT(guide.bytes, 0u);
  auto dictionary = field.terms()->dictionaryBlocks();
  auto file = Postings::getIndexFileName(original->segmentName(), dictionary.location.filenum());
  auto bytes = ram->readAll(file);
  ASSERT_TRUE(bytes);
  for (int damage : {0, 1, 2}) {
    auto damaged = *bytes;
    if (damage == 0) {
      // The empty separator occupies one byte. Zero the first span length.
      damaged[guide.location.offset() + 1] = damaged[guide.location.offset() + 2] = 0;
    } else {
      InputStream input(bytes->data() + dictionary.location.offset(), bytes->data() + dictionary.end().offset());
      input.checkedPackedTerm();
      input.checkedVlong();  // Docs base.
      input.checkedVlong();  // Positions base.
      if (damage == 1) {
        damaged[dictionary.location.offset() + input.offset() + 1] = (char)0xff;
      } else {
        input.skip(1);  // Shared prefix.
        if (input.readByte() == Postings::PULSED_MASK_EXPLICIT) input.skip(sizeof(uint32_t));
        auto suffixBytes = input.checkedVint();
        input.skip(3 * Postings::TERMS_BLOCK_SIZE - 2 + suffixBytes);
        std::fill_n(damaged.begin() + dictionary.location.offset() + input.offset(), 5, (char)0xff);
      }
    }
    ASSERT_TRUE(ram->publishFile(file, std::as_bytes(std::span(damaged)), Directory::PublishMode::REPLACE));
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, snapshot);
    ASSERT_TRUE(reader.segments().front().postingsReader().fieldInfo("f"));
    counts->discardUnpinned();
    TestReadScope reads;
    TermFactsCache cache(pool, reader);
    auto& cached = *cache.getCachedFieldInfo("f");
    EXPECT_THROW(cache.getCachedTerminfo(cached, specs[1].name, TERM_STATS), SegmentCorruptError);
  }
}

TEST_P(TermReadResolverTest, ShiftedDirectoryBlockCountsFailWindowBinding) {
  SmallRouting small(0);
  auto specs = guideTerms(11'200);
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  const auto& field = *original->rootReader().fieldInfo("f");
  auto guide = field.terms()->guide(field.termTrie());
  auto file = Postings::getIndexFileName(original->segmentName(), guide.location.filenum());
  auto bytes = ram->readAll(file);
  ASSERT_TRUE(bytes && guide.bytes);
  auto damaged = *bytes;
  auto origin = guide.location.offset();
  InputStream input(bytes->data() + origin, bytes->data() + guide.end().offset());
  auto countAt = [&] {
    input.checkedPackedTerm();
    input.skip(sizeof(uint16_t));
    auto offset = origin + input.offset();
    return std::pair{offset, input.checkedVint()};
  };
  auto [firstAt, firstCount] = countAt();
  auto [secondAt, secondCount] = countAt();
  ASSERT_LT(firstCount + 1, 128u);
  ASSERT_GT(secondCount, 1u);
  ASSERT_LT(secondCount, 128u);
  damaged[firstAt] = (char)(firstCount + 1);
  damaged[secondAt] = (char)(secondCount - 1);
  ASSERT_TRUE(ram->publishFile(file, std::as_bytes(std::span(damaged)), Directory::PublishMode::REPLACE));
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, snapshot);
  auto& postings = reader.segments().front().postingsReader();
  const auto& record = *postings.fieldInfo("f");
  counts->discardUnpinned();
  TestReadScope reads;
  TermFactsCache cache(pool, reader);
  auto& info = *cache.getCachedFieldInfo("f");
  auto key = std::string_view(specs[firstCount * Postings::TERMS_BLOCK_SIZE].name);
  auto view = cache.bindDictionaryScan(info, {{key, key}, {}}).at(0);
  ASSERT_NE(nullptr, view);
  EXPECT_THROW(TermsEnum(pool, postings, record, view), SegmentCorruptError);
}

TEST_P(TermReadResolverTest, CorruptDocsBaseFailsOnScanDemand) {
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, {{"aa", {{1, 1}, {7, 1}}}}, original);
  const auto& record = *original->rootReader().fieldInfo("f");
  auto dictionary = record.terms()->dictionaryBlocks();
  auto name = Postings::getIndexFileName(original->segmentName(), dictionary.location.filenum());
  auto bytes = ram->readAll(name);
  ASSERT_TRUE(bytes);
  InputStream input(bytes->data() + dictionary.location.offset(), bytes->data() + dictionary.end().offset());
  input.checkedPackedTerm();
  auto base = dictionary.location.offset() + input.offset();
  ASSERT_EQ(0, (*bytes)[base]);
  ASSERT_LT(record.terms()->runs.front().docs.bytes, 127u);
  (*bytes)[base] = 127;
  ASSERT_TRUE(ram->publishFile(name, std::as_bytes(std::span(*bytes)), Directory::PublishMode::REPLACE));
  auto counts = counters();
  StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, rawTermSnapshot(*original));
  TestReadScope reads;
  Query::Context context(pool, reader);
  PrefixQuery query("f", "a");
  auto* weight = query.buildWeight(context, 0);
  EXPECT_THROW(weight->createScorer(pool, reader.segments().front()), SegmentCorruptError);
  EXPECT_EQ(0u, counts->checksOf(PartKind::DOCS));
}

#ifndef NDEBUG
TEST_P(TermReadResolverTest, DocsPlanningSharesVisitAllowanceAcrossSegments) {
  Corpus corpus(3, 4096, false, false, false, 0);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, reader);
  automaton::Budget budget;
  auto dfa = automaton::compileWildcard("*z", budget);
  AutomatonQuery query("small_w", AutomatonQuery::Kind::WILDCARD, false, "*z",
      dfa.view(), automaton::ByteDfaKind::NORMAL, {}, {{}, "z", dfa.view().start()});
  int64_t visits = 0;
  auto record = [&](std::string_view, int64_t) { ++visits; };
  DfaIntersectEnum::VisitObserver observer{record};
  auto* previous = std::exchange(DfaIntersectEnum::visitObserverForTests, &observer);
  auto restore = scope_guard([&] { DfaIntersectEnum::visitObserverForTests = previous; });
  ASSERT_NE(nullptr, query.buildWeight(context, 0));
  EXPECT_GT(visits, 4096);
  EXPECT_LE(visits, 256 * Postings::TERMS_BLOCK_SIZE + 1);

  visits = 0;
  MultiTermBudget limited({.maxTermsExamined = 1});
  Query::Context limitedContext(pool, reader, {&limited});
  ASSERT_NE(nullptr, query.buildWeight(limitedContext, 0));
  EXPECT_LE(visits, 2);
}
#endif

TEST_P(TermReadResolverTest, FuzzyLeadRespectsWindowAndGuards) {
  SmallRouting small(0);
  auto scanCutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(scanCutoff); });
  auto specs = terms(520);
  auto first = std::string("a") + std::string(254, 'x');
  auto last = std::string(2, (char)0xff) + "end";
  std::string nonAscii = "\xc3\xa9" "clair";
  specs.insert(specs.begin(), {first, {{1, 1}, {7, 1}}});
  specs.push_back({nonAscii, {{3, 1}, {9, 1}}});
  specs.push_back({last, {{5, 1}, {11, 1}}});
  auto ram = std::make_shared<RAMDir>();
  MemPool pool;
  std::unique_ptr<SegmentCore> original;
  buildRawField(*ram, pool, POSITIONED, specs, original);
  auto snapshot = rawTermSnapshot(*original);
  IndexReader direct(*ram, snapshot);

  struct Pattern { std::string text; int lead, edits; bool whole = false; };
  std::vector<Pattern> patterns{{first, 1, 2}, {last, 2, 2}, {"absent", 2, 1}, {nonAscii, 1, 2, true}};
  std::minstd_rand rng(21);
  for (int i = 0; i < 8; ++i) {
    auto text = specs[1 + rng() % 520].name;
    text.back() = 'z';
    patterns.push_back({std::move(text), 3 + (int)(rng() % 3), 1 + i % 2});
  }
  for (const auto& pattern : patterns) {
    SCOPED_TRACE(pattern.lead);
    SCOPED_TRACE(pattern.edits);
    auto counts = counters();
    StrictDirectory dir(ram, counts, StrictWholeFiles::DENY);
    IndexReader cached(dir, snapshot);
    auto scan = [&](IndexReader& reader, bool warm) {
      TestReadScope reads;
      MemPool scratch;
      MultiTermBudget budget({.maxTermsExamined = 100'000});
      Query::Context context(scratch, reader, {&budget});
      auto* field = context.getCachedFieldInfo("f");
      if (warm) context.bindDictionaries(*field);
      uint64_t bytes = 0;
      counts->observeRounds([&](auto ranges) {
        for (auto& read : ranges) if (read.kind == PartKind::TERM_BLOCKS) bytes += read.extent.length();
      });
      auto reset = scope_guard([&] { counts->observeRounds({}); });
      FuzzyQuery fuzzy("f", pattern.text, pattern.edits, pattern.lead);
      auto* weight = fuzzy.buildWeight(context, Query::NEED_SCORES);
      std::vector<std::pair<int32_t, float>> hits;
      auto* scorer = weight->createScorer(scratch, reader.segments().front());
      if (scorer) for (auto doc = scorer->next(); doc != PostingsReader::END; doc = scorer->next()) {
        hits.emplace_back(doc, scorer->score());
      }
      if (&reader == &cached) {
        auto lead = std::string_view(pattern.text).substr(0, fuzzy_units::prefixBytes(pattern.text, pattern.lead));
        std::string successor;
        auto* view = field->dictionaryView(0, TermInterval::prefix(lead, successor));
        EXPECT_NE(nullptr, view);
        if (warm || pattern.whole) {
          if (view) {
            EXPECT_EQ(0, view->endBlock);
          }
          EXPECT_EQ(warm ? 0u : original->rootReader().fieldInfo("f")->terms()->dictionaryBytes, bytes);
        } else {
          if (view) {
            EXPECT_GT(view->endBlock, view->firstBlock);
          }
          EXPECT_GT(bytes, 0u);
          EXPECT_LT(bytes, original->rootReader().fieldInfo("f")->terms()->dictionaryBytes / 2);
        }
      }
      return std::pair(std::move(hits), budget.termsExamined());
    };
    counts->discardUnpinned();
    auto expected = scan(direct, false);
    EXPECT_EQ(expected, scan(cached, false));
    EXPECT_EQ(expected, scan(cached, true));
  }
}

TEST(TermDirectoryTest, RoutingSizeCutoff) {
  auto specs = guideTerms(8'192);
  auto routingAt = [&](size_t count) {
    RAMDir dir;
    MemPool pool;
    PostingsWriter writer(dir, 0, 1, 2);
    std::vector<RawTermSpec> prefix(specs.begin(), specs.begin() + count);
    auto& field = writeRawTermField(writer, pool, "f", FieldType::INDEX_DOCS, prefix);
    auto& terms = field.terms;
    auto routing = terms.trieBytes + terms.blockOffsets((int32_t)Postings::termBlockCount(count)).bytes;
    EXPECT_EQ(routing > Postings::TERM_GUIDE_SPAN_BYTES, terms.guideBytes != 0);
    return routing;
  };
  // Find the first full block that puts the actual encoded routing over budget.
  size_t under = 1, over = specs.size() / Postings::TERMS_BLOCK_SIZE;
  auto routing = [&](size_t blocks) { return routingAt(blocks * Postings::TERMS_BLOCK_SIZE); };
  ASSERT_LE(routing(under), Postings::TERM_GUIDE_SPAN_BYTES);
  ASSERT_GT(routing(over), Postings::TERM_GUIDE_SPAN_BYTES);
  while (over - under > 1) {
    auto mid = (over + under) / 2;
    (routing(mid) > Postings::TERM_GUIDE_SPAN_BYTES ? over : under) = mid;
  }
  EXPECT_LE(routing(under), Postings::TERM_GUIDE_SPAN_BYTES);
  EXPECT_GT(routing(over), Postings::TERM_GUIDE_SPAN_BYTES);
}

TEST(TermDirectoryTest, FlushAndMergeUseTheSameRouting) {
  constexpr std::string_view name = "body_w";
  auto specs = guideTerms(11'200);
  LuxirNode node;
  CollectionHelper single(node, "single"), sources(node, "sources");
  auto flush = [&](CollectionHelper& collection, std::span<const size_t> ends) {
    auto writer = collection.getIndexWriter();
    writer->setMergeFactor(1000);
    std::vector<Inverter*> inverters;
    size_t i = 0;
    for (size_t end : ends) {
      auto& inverter = *inverters.emplace_back(&writer->obtainInverter());
      auto& field = inverter.getIndexHandler(name);
      for (; i < end; ++i) {
        inverter.startDoc();
        field.index(inverter, specs[i].name + " " + specs[i].name);
        inverter.finishDoc();
      }
    }
    for (auto* inverter : inverters) writer->releaseInverter(*inverter, true);
    collection.commit();
    return std::make_unique<IndexReader>(writer->dir, *writer->snapshots.snapshot());
  };
  auto flushed = flush(single, std::array{specs.size()});
  auto inputs = flush(sources, std::array{size_t{3801}, size_t{7602}, specs.size()});
  ASSERT_EQ(1u, flushed->segments().size());
  ASSERT_EQ(3u, inputs->segments().size());
  std::vector<MergeInput> segments;
  for (auto& segment : inputs->segments()) segments.emplace_back(segment.segmentCoreShared());

  auto verify = [&](PostingsReader& postings) -> std::string {
    MemPool pool;
    auto& field = *postings.fieldInfo(name);
    auto& terms = *field.terms();
    auto slice = terms.guide(field.termTrie());
    EXPECT_GT(slice.bytes, 0u);
    if (!slice.bytes) return {};
    auto& core = postings.core();
    auto view = core.slice(slice, PartKind::TERM_GUIDE);
    TermsEnum exact(pool, postings, field, TermsEnum::Exact{});
    exact.bindRouting(core.slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS),
                      core.slice(field.termTrie(), PartKind::TERM_TRIE));
    TermsEnum resident(pool, postings, field);
    int32_t ordinal = 0;
    uint64_t start = terms.location.offset();
    uint32_t previousBytes = 0;
    auto run = terms.runs.begin();
    InputStream input(view.data(), view.data() + view.size());
    while (input.left()) {
      auto separator = (std::string_view)input.checkedPackedTerm();
      auto bytes = loadUnaligned<uint16_t>(input.ptr());
      input.skip(2);
      auto count = input.checkedVint();
      auto first = exact.blockPart(ordinal).slice;
      EXPECT_EQ(start, first.location.offset());
      EXPECT_EQ(ordinal, exact.routeBlock(separator));
      if (ordinal) {
        while (run + 1 != terms.runs.end() && (run + 1)->firstBlockOrd <= ordinal) ++run;
        auto firstTerm = run->firstTermForBlock(ordinal);
        resident.seekOrd(firstTerm - 1);
        std::string last((std::string_view)resident.term());
        resident.seekOrd(firstTerm);
        EXPECT_EQ(TextWriter::separatorKey(last, (std::string_view)resident.term()), separator);
        EXPECT_GT(previousBytes + first.bytes, Postings::TERM_GUIDE_SPAN_BYTES);
      } else {
        EXPECT_TRUE(separator.empty());
      }
      ordinal += (int32_t)count;
      start += bytes;
      EXPECT_EQ(start, exact.blockPart(ordinal - 1).slice.end().offset());
      previousBytes = bytes;
    }
    EXPECT_EQ(field.termBlockCount(), ordinal);
    EXPECT_EQ(terms.dictionaryBlocks().end().offset(), start);
    return {view.data(), view.size()};
  };
  auto expected = verify(flushed->segments().front().postingsReader());
  ASSERT_FALSE(expected.empty());
  auto schema = sources.collection().getSchema();
  for (bool partitioned : {false, true}) {
    auto output = std::make_shared<RAMDir>();
    PostingsWriter writer(*output, 900, 1, -1);
    IndexRamBudget budget;
    MergeReservations reserves(budget);
    StoredDictionaryRegistry dictionaries;
    dictionaries.setSchema(StoredDictionaryRegistry::prepareSchema(*schema));
    SegmentMerger merger(segments, writer, reserves, partitioned ? 1 : INT64_MAX, 1, 4, *schema, dictionaries);
    merger.merge();
    writer.finish();
    SegmentCore merged(*output, 900, 1);
    auto actual = verify(merged.rootReader());
    ASSERT_FALSE(actual.empty());
    if (!partitioned) {
      EXPECT_EQ(expected, actual);
      continue;
    }
    const auto& runs = merged.rootReader().fieldInfo(name)->terms()->runs;
    ASSERT_GT(runs.size(), 1u);
    ASSERT_TRUE(std::ranges::any_of(runs.subspan(1), [&](const auto& run) {
      return run.firstTermOrd < run.firstBlockOrd * Postings::TERMS_BLOCK_SIZE;
    }));
    auto counts = std::make_shared<StrictStorageCounters>(CHUNK);
    StrictDirectory dir(output, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, rawTermSnapshot(merged));
    ASSERT_TRUE(reader.segments().front().postingsReader().fieldInfo(name));
    counts->discardUnpinned();
    TestReadScope reads;
    Declarations declared(reader);
    for (const auto& spec : specs) declared.reads.term(declared.planning, name, spec.name, TERM_STATS);
    declared.resolve(*currentReadScope());
    auto& cache = *declared.cache;
    auto& field = *cache.getCachedFieldInfo(name);
    for (size_t i = 0; i < specs.size(); ++i) {
      auto* term = cache.getCachedTerminfo(field, specs[i].name, TERM_STATS);
      ASSERT_TRUE(term);
      ASSERT_EQ((int64_t)i, term->statsState(0)->termOrdinal);
    }
  }
}

void rawPhrase(LocalReq& req, std::string_view op, std::string_view field,
               const std::string& first, const std::string& second, bool versions = false) {
  auto& top = req.topDocs(op).phraseTerms(field, {first, second}).fields({"_score_"}).limit(4).withStats();
  if (versions) top.fields({"_version_"});
  auto& phrase = std::get<api::PhraseQuery>(top.rawQuery().kind);
  auto* positions = build::allocArray(phrase.positions, 2, req.mr);
  positions[0] = 0;
  positions[1] = 2;
}

void rawTerm(LocalReq& req, std::string_view op, std::string_view field, const std::string& term, bool versions = false) {
  auto& top = req.topDocs(op).matchQuery(field, term).fields({"_score_"}).limit(4).withStats();
  if (versions) top.fields({"_version_"});
}

void appendJsonOp(LocalReq& req, std::string_view name, std::string_view json) {
  ASSERT_TRUE(api::read_json(req.rawOp(name), build::arenaStr(req.mr, json), req.mr));
}

void compareSearch(LocalReq& actual, LocalReq& expected, std::string_view op, int64_t count, int64_t limit = 4) {
  ASSERT_TRUE(actual.ok()) << actual.errorMsg();
  ASSERT_TRUE(expected.ok()) << expected.errorMsg();
  EXPECT_EQ(count, actual.getMatchCount(op));
  EXPECT_EQ(expected.getMatchCount(op), actual.getMatchCount(op));
  auto hits = [&](LocalReq& req) {
    auto* list = req.docList(op);
    EXPECT_NE(nullptr, list);
    std::vector<std::pair<int64_t, float>> pairs;
    if (!list || !list->row_count) return pairs;
    auto versions = std::get<api::ColInt>(list->columns.at("_version_").kind).v;
    auto scores = std::get<api::ColFloat>(list->columns.at("_score_").kind).v;
    EXPECT_EQ((size_t)list->row_count, versions.size());
    EXPECT_EQ(versions.size(), scores.size());
    for (auto [version, score] : std::views::zip(versions, scores)) pairs.emplace_back(version, score);
    return pairs;
  };
  auto control = hits(expected);
  EXPECT_EQ((size_t)std::min(count, limit), control.size());
  EXPECT_EQ(control, hits(actual));
}

bool hasRecipient(const WaveTrace& wave, std::string_view field, std::optional<std::string_view> term,
                  const TermFactsCache* cache = nullptr, std::optional<size_t> segment = std::nullopt) {
  return std::ranges::any_of(wave.recipients, [&](const auto& owner) {
    return owner.field == field && owner.term == term && (!cache || owner.cache == cache)
        && (!segment || owner.segment == *segment);
  });
}

TEST_P(TermReadResolverTest, DeadPhraseUsesInLiveBooleans) {
  LuxirNode node;
  CollectionHelper helper(node);
  SchemaBuilder schema;
  auto& paired = schema.field("body_w");
  paired.parent = "_w";
  paired.common_grams = 1500;
  auto& stored = schema.field("stored_body");
  stored.type = api::FieldDef::FieldClass::TEXT;
  stored.index_options = api::FieldDef::IndexOptions::FREQS;
  stored.stored = true;
  stored.stored_phrases = true;
  schema.set(helper.collection());
  auto requiredTerms = terms(640);
  auto requiredWord = requiredTerms[320].name + "x";
  std::string requiredDictionary;
  for (const auto& term : requiredTerms) requiredDictionary.append(term.name).push_back(' ');
  for (int segment = 0; segment < 2; ++segment) {
    std::vector<Doc> docs;
    for (int doc = 0; doc < 96; ++doc) {
      auto row = flatdoc("id", std::format("{}:{}", segment, doc));
      if (doc % 2 == 0) {
        std::string body = segment ? "alpha beta alpha zulu" : "alpha zulu";
        row.emplace_back("body_w", body);
        row.emplace_back("stored_body", std::move(body));
        if (segment) row.emplace_back("required_w", requiredWord);
        else if (!doc) row.emplace_back("required_w", requiredDictionary);
      }
      if (doc % 4 == 0) row.emplace_back("driver_w", "live gate");
      docs.push_back(std::move(row));
    }
    ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto ram = std::make_shared<RAMDir>();
  for (const auto& file : snapshot.files) ram->copyFile(writer->dir, file.name);
  auto direct = std::make_shared<IndexReader>(*ram, snapshot);
  ASSERT_EQ(2u, direct->segments().size());
  std::vector<RawTermSpec> alpha{{"alpha", {}}};
  std::array<std::set<Logical>, 3> parts;
  addExactRanges(parts, *direct, "body_w", alpha, {0}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, true);
  std::array<std::set<Logical>, 3> storedParts;
  addExactRanges(storedParts, *direct, "stored_body", alpha, {0}, TERM_DOCS | FIELD_NORMS, true);
  std::string missingSegment;
  std::set<Logical> firstPair;
  size_t missingOrd = 0;
  {
    TestReadScope scope;
    for (auto& segment : direct->segments()) {
      auto& postings = segment.postingsReader();
      MemPool pool;
      TermsEnum terms(pool, postings, *postings.fieldInfo("body_w"));
      if (!terms.seek("beta")) {
        missingOrd = segment.ord;
        missingSegment = Postings::getIndexFileName(segment.segmentCore().segmentName(), "_");
        auto pairs = direct->field("body_w__cgram_");
        TermsEnum grams(pool, postings, *pairs.at(segment));
        char bytes[PackedTerm::MAX_BYTES];
        ASSERT_TRUE(grams.seek((std::string_view)field_parts::CommonGrams::key(bytes, "alpha", "zulu")));
        TermsEnum::PostingsFacts facts;
        grams.postingsFacts(facts);
        add(firstPair, segment.segmentCore(), facts.docs, PartKind::DOCS);
      }
    }
  }
  ASSERT_FALSE(missingSegment.empty());
  auto deadRanges = [&](const auto& parts) {
    std::set<Logical> selected;
    for (const auto& part : parts[1]) {
      if (std::get<0>(part).starts_with(missingSegment)) selected.insert(part);
    }
    return selected;
  };
  auto absentParts = deadRanges(parts);
  auto storedAbsentParts = deadRanges(storedParts);
  ASSERT_EQ(4u, absentParts.size());
  ASSERT_EQ(3u, storedAbsentParts.size());

  enum Mode { DEAD, PRESENT, SHARED, REQUIRED, EXCLUSION, MINIMUM, FILTERED, STORED };
  for (auto mode : {DEAD, PRESENT, SHARED, REQUIRED, EXCLUSION, MINIMUM, FILTERED, STORED}) {
    SCOPED_TRACE(mode);
    auto sources = std::make_shared<TrackedSources>(ram);
    auto counts = counters();
    StrictDirectory directory(sources, counts, StrictWholeFiles::DENY);
    auto filters = mode == FILTERED ? std::make_shared<FilterCache>(FilterCacheConfig{.minSegmentDocs = 1}) : nullptr;
    auto cached = std::make_shared<IndexReader>(directory, snapshot, nullptr, ReaderCaches{filters});
    if (filters) {
      ASSERT_TRUE(filters->onReaderPublished(*cached));
    }
    auto search = [&](const auto& reader) {
      auto req = localReq(node.getSearchEngine());
      req->reader = reader;
      auto& top = req->topDocs().limit(96).withStats().documentFormat(api::DocFormat::COLUMNS)
          .fields({"_version_", "_score_"});
      auto phrase = qb::phraseWords(req->mr, mode == STORED ? "stored_body" : "body_w",
                                    {"alpha", mode == PRESENT || mode == REQUIRED ? "zulu" : "beta"});
      auto live = qb::match(req->mr, "driver_w", "live");
      if (mode == EXCLUSION) top.rawQuery() = qb::boolean(req->mr, {live}, {}, {phrase});
      else if (mode == REQUIRED)
        top.rawQuery() = qb::boolean(req->mr, {phrase, qb::match(req->mr, "required_w", requiredWord)});
      else if (mode == MINIMUM) {
        top.rawQuery() = qb::boolean(req->mr, {}, {phrase, live, qb::match(req->mr, "driver_w", "gate")}, {}, {}, 2);
      } else {
        auto other = mode == SHARED ? qb::match(req->mr, "body_w", "alpha") : live;
        top.rawQuery() = qb::boolean(req->mr, {}, {phrase, other}, {}, {}, 1);
      }
      if (mode == FILTERED) top.filter(qb::match(req->mr, "driver_w", "gate"));
      req->execute(-2);
      return req;
    };
    auto expected = search(direct);
    ASSERT_TRUE(expected->ok()) << expected->errorMsg();
    std::optional<Trace> trace;
    if (mode == REQUIRED && CHUNK == 4096) {
      // Leave the absent sibling's in-bounds block as the last cold dictionary
      // read. The phrase's two words and its pair have resident dictionaries.
      TestReadScope scope;
      MemPool pool;
      auto pairs = cached->field("body_w__cgram_");
      for (auto& segment : cached->segments()) {
        auto& postings = segment.postingsReader();
        TermsEnum words(pool, postings, *postings.fieldInfo("body_w"));
        ASSERT_TRUE(words.seek("alpha"));
        ASSERT_TRUE(words.seek("zulu"));
        TermsEnum grams(pool, postings, *pairs.at(segment));
        char bytes[PackedTerm::MAX_BYTES];
        ASSERT_TRUE(grams.seek((std::string_view)field_parts::CommonGrams::key(bytes, "alpha", "zulu")));
        if ((size_t)segment.ord != missingOrd) {
          TermsEnum sibling(pool, postings, *postings.fieldInfo("required_w"));
          ASSERT_TRUE(sibling.seek(requiredWord));
        }
      }
      trace.emplace(*cached, *sources);
    }
    const auto& deadParts = mode == STORED ? storedAbsentParts : absentParts;
    std::set<Logical> checked;
    bool usedStoredSource = false;
    counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
      Logical ask(std::string(file), kind, extent.offset(), extent.length());
      if (deadParts.contains(ask) || firstPair.contains(ask)) checked.insert(ask);
      if (mode == SHARED && kind == PartKind::POSITIONS) {
        EXPECT_FALSE(parts[1].contains(ask));
      }
      if (mode == STORED && kind == PartKind::STORED) {
        EXPECT_FALSE(file.starts_with(missingSegment));
        usedStoredSource = true;
      }
    });
    auto clear = scope_guard([&] { counts->observeChecks({}); });
    int64_t expectedCount = mode == DEAD || mode == STORED ? 72
        : mode == EXCLUSION ? 24 : mode == MINIMUM || mode == FILTERED || mode == REQUIRED ? 48 : 96;
    for (int attempt = 0; attempt < (filters ? 3 : 1); ++attempt) {
      checked.clear();
      auto req = search(cached);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      compareSearch(*req, *expected, "q", expectedCount, 96);
      for (const auto& part : deadParts) {
        auto kind = std::get<1>(part);
        EXPECT_EQ((mode == PRESENT && (kind == PartKind::NORMS || kind == PartKind::DOCS_BITMAP))
                  || (mode == SHARED && kind != PartKind::POSITIONS), checked.contains(part));
      }
      for (const auto& part : firstPair) EXPECT_EQ(mode == PRESENT, checked.contains(part));
      auto* shared = req->createPlanningContext(*cached)->sharedTermFacts;
      ASSERT_TRUE(shared && *shared);
      auto& facts = **shared;
      auto* field = facts.getCachedFieldInfo(mode == STORED ? "stored_body" : "body_w");
      ASSERT_NE(nullptr, field);
      EXPECT_EQ(96, field->termInfos.at("alpha").termStats.docFreq);
      EXPECT_EQ(144, field->termInfos.at("alpha").termStats.totalTermFreq);
      const auto& directStats = direct->lookupField(field->segInfos.name()).segments.stats();
      EXPECT_EQ(directStats.maxDoc, field->fieldStats.maxDoc);
      EXPECT_EQ(directStats.docsWithField, field->fieldStats.docsWithField);
      EXPECT_EQ(directStats.sumTotalTermFreq, field->fieldStats.sumTotalTermFreq);
      EXPECT_EQ(directStats.sumDocFreq, field->fieldStats.sumDocFreq);
      EXPECT_EQ(288, field->fieldStats.sumTotalTermFreq);
      if (filters) {
        auto stats = filters->counters();
        EXPECT_EQ(attempt > 0 ? 2u : 0u, stats.builds);
        EXPECT_EQ(attempt == 2 ? 2u : 0u, stats.hits);
      }
    }
    if (mode == STORED) {
      EXPECT_TRUE(usedStoredSource);
    }
    if (trace) {
      auto blocks = [](const auto& wave) {
        return std::ranges::any_of(wave.asks, [](const auto& ask) { return std::get<1>(ask) == PartKind::TERM_BLOCKS; });
      };
      auto last = std::ranges::find_if(trace->waves | std::views::reverse, blocks);
      ASSERT_NE(trace->waves.rend(), last);
      EXPECT_TRUE(hasRecipient(*last, "required_w", requiredWord, nullptr, missingOrd));
    }
  }
}

TEST_P(TermReadResolverTest, SharedPhraseKeepsEachParentsSegments) {
  LuxirNode node;
  CollectionHelper helper(node);
  for (auto side : {"left", "right"}) {
    ASSERT_TRUE(helper.indexAll({
        flatdoc("id", std::string(side) + "1", "side_s", side, "body_w", "alpha beta"),
        flatdoc("id", std::string(side) + "2", "side_s", side, "body_w", "alpha beta")
    }, UpdateMessage::COMMIT).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  StrictDirectory directory(sources, counters(), StrictWholeFiles::DENY);
  IndexReader reader(directory, snapshot);
  ASSERT_EQ(2u, reader.segments().size());
  TestReadScope reads;
  MemPool pool;
  Query::Context context(pool, reader);
  std::string_view words[] = {"alpha", "beta"};
  int32_t positions[] = {0, 1};
  PhraseQuery phrase("body_w", words, positions);
  TermQuery left("side_s", "left"), right("side_s", "right");
  Query* required[] = {&phrase};
  Query* leftFilter[] = {&left};
  Query* rightFilter[] = {&right};
  BooleanQuery leftParent(required, {}, {}, leftFilter);
  BooleanQuery rightParent(required, {}, {}, rightFilter);
  Query* options[] = {&leftParent, &rightParent};
  BooleanQuery query({}, options, {}, {});
  auto& planning = context.planningContext();
  query.validateLogical(planning);
  ReadVerification verification(false);
  verification.root(query, planning, 0);
  auto* weight = context.createRootWeight(query, 0);
  for (auto& segment : reader.segments()) {
    auto* scorer = weight->createScorer(pool, segment);
    ASSERT_NE(nullptr, scorer);
    EXPECT_EQ(0, scorer->next());
    EXPECT_EQ(1, scorer->next());
    EXPECT_EQ(PostingsReader::END, scorer->next());
  }
}

TEST_P(TermReadResolverTest, SharedOptionalCompoundUsesBothProofs) {
  CollectionHelper collection;
  constexpr int rows = 8;
  for (int segment : {0, 1, 2}) {
    const char* side = segment == 0 ? "left live" : segment == 1 ? "right live" : "left right live";
    const char* body = segment == 2 ? "alpha zulu" : "alpha beta zulu";
    std::vector<Doc> docs;
    for (int row = 0; row < rows; ++row)
      docs.push_back(flatdoc("id", std::format("{}:{}", segment, row), "side_w", side, "body_w", body));
    ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  }
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counter = counters();
  StrictDirectory directory(std::shared_ptr<Directory>(writer, &writer->dir), counter, StrictWholeFiles::DENY);
  IndexReader reader(directory, snapshot), direct(writer->dir, snapshot);
  std::string_view words[] = {"alpha", "beta"};
  int32_t offsets[] = {0, 1};
  PhraseQuery phrase("body_w", words, offsets);
  TermQuery zulu("body_w", "zulu");
  TermQuery left("side_w", "left"), right("side_w", "right"), live("side_w", "live");
  Query* compoundTerms[] = {&phrase, &zulu};
  BooleanQuery shared(compoundTerms, {}, {}, {});
  Query* options[] = {&shared, &live};
  Query* leftFilters[] = {&left};
  Query* rightFilters[] = {&right};
  BooleanQuery a({}, options, {}, leftFilters, 1), b({}, options, {}, rightFilters, 1);
  Query* parents[] = {&a, &b};
  BooleanQuery root({}, parents, {}, {}, 1);
  TestReadScope reads;
  Declarations declared(reader);
  ReadDeclarer projection(std::pmr::new_delete_resource());
  auto& planning = declared.planning;
  root.validateLogical(planning);
  projection.root(root, planning, Query::NEED_SCORES);
  TermFactsCache* caches[] = {&declared.cache.value()};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &projection);
  ReadVerification verifier(false);
  verifier.root(root, planning, Query::NEED_SCORES);
  auto* context = Query::Context::create(&declared.arena, planning);
  auto* weight = context->createRootWeight(root, Query::NEED_SCORES);
  MemPool pool;
  Query::Context expected(pool, direct);
  root.validateLogical(expected.planningContext());
  verifier.root(root, expected.planningContext(), Query::NEED_SCORES);
  auto* control = expected.createRootWeight(root, Query::NEED_SCORES);
  auto& alpha = declared.cache->getCachedFieldInfo("body_w")->termInfos.at("alpha");
  EXPECT_EQ(3 * rows, alpha.termStats.docFreq);
  for (size_t ord = 0; ord < 3; ++ord) {
    auto& segment = reader.segments()[ord];
    auto* actual = weight->createScorer(pool, segment);
    auto* reference = control->createScorer(pool, direct.segments()[ord]);
    ASSERT_NE(nullptr, actual);
    ASSERT_NE(nullptr, reference);
    for (int row = 0; row < rows; ++row) {
      ASSERT_EQ(row, actual->next());
      ASSERT_EQ(row, reference->next());
      EXPECT_EQ(reference->score(), actual->score());
    }
    EXPECT_EQ(PostingsReader::END, actual->next());
    auto part = alpha.foundFacts(ord).positions;
    auto name = Postings::getIndexFileName(segment.segmentCore().segmentName(), part.location.filenum());
    EXPECT_EQ(ord != 2, counter->fileStats(name).parts.contains({part.location.offset(), part.bytes}));
  }
}

TEST_P(TermReadResolverTest, ChildViewPrunesItsOwnDeadPhrase) {
  LuxirNode node;
  CollectionHelper helper(node);
  for (int segment = 0; segment < 2; ++segment) {
    CollectionHelper::UpdateBuilder input;
    for (int i = 0; i < 8; ++i) {
      input.addRaw([&](auto& doc, auto& arena) {
        auto json = std::format(
            R"({{"id":"{}:{}","body_w":"alpha beta","child_nested":[{{"body_w":"alpha {}","driver_w":"live"}},{{"body_w":"alpha zulu"}}]}})",
            segment, i, segment ? "beta" : "zulu");
        ASSERT_TRUE(api::read_json(doc, build::arenaStr(arena, json), arena));
      });
    }
    ASSERT_TRUE(helper.submit(input.commit()).success);
  }
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto direct = std::make_shared<IndexReader>(writer->dir, snapshot);
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto children = direct->view("child_nested");
  ASSERT_NE(nullptr, children);
  constexpr std::string_view childField = "child_nested.body_w";
  for (auto& segment : children->segments()) ASSERT_NE(nullptr, segment.postingsReader().fieldInfo(childField));
  std::vector<RawTermSpec> alpha{{"alpha", {}}};
  std::array<std::set<Logical>, 3> parts;
  addExactRanges(parts, *children, childField, alpha, {0}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, true);
  std::string absent;
  {
    TestReadScope scope;
    for (auto& segment : children->segments()) {
      auto& postings = segment.postingsReader();
      MemPool pool;
      TermsEnum terms(pool, postings, *postings.fieldInfo(childField));
      if (!terms.seek("beta")) absent = Postings::getIndexFileName(segment.segmentCore().segmentName(), "_");
    }
  }
  ASSERT_FALSE(absent.empty());
  auto search = [&](const auto& reader) {
    auto req = localReq(node.getSearchEngine());
    req->reader = reader;
    auto inner = qb::boolean(req->mr, {}, {
        qb::phraseWords(req->mr, "body_w", {"alpha", "beta"}), qb::match(req->mr, "driver_w", "live")
    }, {}, {}, 1);
    req->topDocs().limit(16).withStats().documentFormat(api::DocFormat::COLUMNS)
        .fields({"_version_", "_score_"}).rawQuery() = qb::toParent(req->mr, "child_nested", inner);
    req->execute(-2);
    return req;
  };
  auto expected = search(direct);
  counts->observeChecks([&](std::string_view file, ReadExtent range, PartKind kind) {
    if (file.starts_with(absent)) {
      EXPECT_FALSE(parts[1].contains({std::string(file), kind, range.offset(), range.length()}));
    }
  });
  auto clear = scope_guard([&] { counts->observeChecks({}); });
  auto req = search(cached);
  compareSearch(*req, *expected, "q", 16, 16);
}

TEST_P(TermReadResolverTest, EngineWavesAndWarmAndDirectBypass) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirNode node;
  for (int segments : {1, 2, 10}) {
    SCOPED_TRACE(segments);
    Corpus corpus(segments);
    auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
    auto sources = std::make_shared<TrackedSources>(corpus.ram, false, true);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
    for (auto& segment : cached->segments()) segment.segmentCore().versionRuns();
    EXPECT_FALSE(direct->hasCachedBaseImages());
    ASSERT_TRUE(cached->hasCachedBaseImages());
    for (bool small : {true, false}) {
      SCOPED_TRACE(small);
      auto field = small ? "small_w" : "large_w";
      const auto& specs = small ? corpus.small : corpus.large;
      for (int mode : {0, 1, 2}) {
        SCOPED_TRACE(mode);
        std::vector<std::set<Logical>> expected(small ? 2 : 3);
        if (mode != 1) addExactRanges(expected, *direct, field, specs, {120}, TERM_DOCS | FIELD_NORMS, small);
        if (mode != 0) addExactRanges(expected, *direct, field, specs, {80, 81},
                                     TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, small);
        counts->discardUnpinned();
        auto makeRequest = [&](const std::shared_ptr<IndexReader>& reader) {
          auto req = localReq(node.getSearchEngine());
          req->reader = reader;
          if (mode != 1) rawTerm(*req, "a_term", field, specs[120].name, true);
          if (mode != 0) rawPhrase(*req, "b_phrase", field, specs[80].name, specs[81].name, true);
          return req;
        };
        auto control = makeRequest(direct);
        {
          SkipStatsScope stats;
          control->execute(-2);
          ASSERT_TRUE(control->ok()) << control->errorMsg();
          EXPECT_STREQ("none", control->readScope.protection());
          EXPECT_EQ(0, SkipStats::termSourceSelectionSweeps);
          EXPECT_EQ(0, SkipStats::termReadProjections);
          EXPECT_EQ(0, SkipStats::termReadBatches);
          EXPECT_EQ(0, SkipStats::termReadRounds);
        }
        for (bool warm : {false, true}) {
          SkipStatsScope stats;
          Trace trace(*cached, *sources);
          auto before = sourceBytes(*sources);
          auto request = makeRequest(cached);
          request->execute(-2);
          if (mode != 1) compareSearch(*request, *control, "a_term", 64 * segments);
          if (mode != 0) compareSearch(*request, *control, "b_phrase", 64 * segments);
          ASSERT_TRUE(request->ok()) << request->errorMsg();
          EXPECT_EQ(1, SkipStats::termSourceSelectionSweeps);
          EXPECT_EQ(warm ? 0 : (mode == 2 ? 2 : 1), SkipStats::termReadProjections);
          EXPECT_EQ(warm ? 0 : 1, SkipStats::termReadBatches);
          EXPECT_EQ(warm ? 0 : (int)expected.size(), SkipStats::termReadRounds);
          if (warm) {
            EXPECT_TRUE(trace.waves.empty());
            EXPECT_EQ((mode == 0 ? 1 : mode == 1 ? 2 : 3) * segments, SkipStats::termDictionarySeeks);
          } else {
            verifyWaves(trace, *sources, expected, openChunks(*direct));
          }
          uint64_t traced = 0;
          for (const auto& wave : trace.waves) {
            EXPECT_EQ(0u, wave.bytesBeforeSeal);
            traced += wave.bytes;
          }
          EXPECT_EQ(traced, sourceBytes(*sources) - before);
        }
      }
    }
  }
}

TEST_P(TermReadResolverTest, GreedyQualifierBatchesWholeValueProbesBeforeLowering) {
  LuxirNode node;
  CollectionHelper helper(node);
  std::vector<Doc> docs{flatdoc("id", "a", "brand_s", "Calvin Klein", "title_w", "jeans"),
                        flatdoc("id", "b", "brand_s", "Calvin", "title_w", "klein jeans")};
  for (int i = 0; i < 512; ++i) {
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", std::format("Other{:04} {}", i, std::string(128, 'x'))));
  }
  ASSERT_TRUE(helper.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  ASSERT_TRUE(cached->hasCachedBaseImages());
  counts->discardUnpinned();
  auto req = localReq(node.getSearchEngine());
  req->reader = cached;
  ASSERT_TRUE(api::read_json(req->topDocs().fields({"id"}).withStats().rawQuery(), R"({"instant_query":{
      "q":"brand:Calvin Klein jeans","fields":["title_w"],"prefix":false,"relax":false,
      "qualifiers":{"brand":{"fields":["brand_s"],"filter":true}}}})", req->mr));
  SkipStatsScope stats;
  bool checked = false;
  Signal::listen("firstFoundDictionaryLookup", [&](void*, void*, void*) -> void* {
    if (std::exchange(checked, true)) return nullptr;
    EXPECT_EQ(1, SkipStats::termReadBatches);
    auto& facts = *req->createPlanningContext(*cached)->sharedTermFacts;
    EXPECT_TRUE(facts.has_value());
    if (facts) {
      for (auto [text, df] : {std::pair("Calvin", 1), {"Calvin Klein", 1}, {"Calvin Klein jeans", 0}}) {
        auto* term = facts->findTerm("brand_s", text);
        EXPECT_TRUE(term && !term->unresolved) << text;
        if (term) {
          EXPECT_EQ(df, term->termStats.docFreq);
        }
      }
    }
    return nullptr;
  });
  auto restore = scope_guard([] { Signal::unlisten("firstFoundDictionaryLookup"); });
  req->execute(-2);
  ASSERT_OK(req);
  EXPECT_TRUE(checked);
  EXPECT_EQ(1, req->getMatchCount());
  ASSERT_EQ(1u, req->docList()->typed_values.size());
  EXPECT_EQ(18, req->docList()->typed_values.front().end);
}

TEST_P(TermReadResolverTest, WantedTypedFilterReadsCannotFailAnExactAnswer) {
  LuxirConfig config;
  config.queryCacheBytes = 0;
  LuxirNode node(config);
  CollectionHelper collection(node);
  std::vector<Doc> docs{flatdoc("id", "exact", "brand_s", "ni", "missing_s", "nz"),
                        flatdoc("id", "beginning", "brand_s", "Nike", "missing_s", "Nike")};
  for (int i = 0; i < 5000; ++i) {
    auto value = std::format("{}{:05}{}", i < 800 ? "Ni" : i < 2000 ? "Na" : i < 3200 ? "Ny" : "pa", i,
                             std::string(130, (char)('a' + i % 26)));
    docs.push_back(flatdoc("id", std::to_string(i), "brand_s", value, "missing_s", value));
  }
  ASSERT_TRUE(collection.indexAll(docs, UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto source = std::shared_ptr<Directory>(writer, &writer->dir);
  IndexReader direct(*source, snapshot);
  auto cutoff = TermReadResolver::setSmallScanDictionaryBytesForTests(0);
  auto restore = scope_guard([&] { TermReadResolver::setSmallScanDictionaryBytesForTests(cutoff); });
  for (auto [field, typed, limit] : {std::tuple{"brand_s", false, uint64_t(0)}, {"brand_s", true, 0},
                                     {"missing_s", true, 0}, {"brand_s", true, 12 * CHUNK}}) {
    SCOPED_TRACE(std::format("{} typed={} pins={}", field, typed, limit));
    auto counts = counters();
    auto sources = std::make_shared<TrackedSources>(source, false, true);
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, snapshot);
    counts->discardUnpinned();
    auto& postings = direct.segments().front().postingsReader();
    MemPool pool;
    TermsEnum terms(pool, postings, *postings.fieldInfo(field));
    ASSERT_TRUE(terms.seek("Nike"));
    auto block = terms.blockPart(terms.routeBlock("Nike")).slice;
    auto exact = terms.blockPart(terms.routeBlock("ni")).slice;
    ASSERT_GT(exact.location.offset(), block.end().offset() + CHUNK);
    auto file = sources->sources.at(Postings::getIndexFileName(postings.core().segmentName(), block.location.filenum()));
    file->failureAt = block.location.offset();
    int failures = 0;
    auto observe = [&](const Event& event) {
      if (event.phase != Event::Phase::SETTLED) return;
      for (size_t i = 0; i < event.results.size(); ++i) {
        if (event.frontier[i].range.kind() == PartKind::TERM_BLOCKS && event.results[i].error) ++failures;
      }
    };
    TermReadResolver::Observer observer(observe);
    auto* previous = TermReadResolver::setObserverForTests(&observer);
    auto reset = scope_guard([&] { TermReadResolver::setObserverForTests(previous); });
    auto req = localReq(node.getSearchEngine());
    req->reader = cached;
    req->setReadPinLimit(limit);
    auto& q = req->topDocs().fields({"id"}).countLimit().limit(-1);
    ASSERT_TRUE(api::read_json(q.rawQuery(), std::format(R"({{"instant_query":{{"q":"brand:ni", "fields":["title_un"],
      "prefix":{},"relax":false,"qualifiers":{{"brand":{{"fields":["{}"],"filter":true}}}}}}}})", typed, field), req->mr));
    SkipStatsScope stats;
    req->execute(-2);
    if (std::string_view(field) == "missing_s") {
      EXPECT_FALSE(req->ok());
      EXPECT_NE(std::string::npos, req->errorMsg().find("premature source EOF"));
      EXPECT_GE(failures, 2);
    } else {
      ASSERT_OK(req);
      EXPECT_EQ(1, req->getMatchCount());
      auto results = req->getAllDocs();
      ASSERT_EQ(1u, results.size());
      auto* id = find(results.front(), "id");
      ASSERT_NE(nullptr, id);
      EXPECT_EQ("exact", std::get<std::string>(*id));
      EXPECT_TRUE(req->docList()->typed_values.empty());
      EXPECT_EQ(typed && !limit ? 1 : 0, failures);
      if (!typed || limit) {
        EXPECT_EQ(0, SkipStats::termCoverFloors);
      }
    }
  }
}

TEST(TermReadRequestTest, MmapAndEmptyReadersSkipTheHandoff) {
  CollectionHelper collection;
  auto writer = collection.getIndexWriter();
  auto empty = writer->snapshots.readers.getReader();
  ASSERT_TRUE(collection.index(flatdoc("id", "one", "body_w", "alpha beta"), UpdateMessage::COMMIT).success);
  BenchmarkReadIndex mmap(*writer, "mmap");
  for (const auto& reader : {empty, mmap.reader()}) {
    SCOPED_TRACE(reader->segments().size());
    ASSERT_FALSE(reader->hasCachedBaseImages());
    SkipStatsScope stats;
    auto req = localReq(collection.getSearchEngine());
    req->reader = reader;
    rawTerm(*req, "q", "body_w", "alpha");
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ((int64_t)reader->segments().size(), req->getMatchCount());
    EXPECT_STREQ("none", req->readScope.protection());
    EXPECT_EQ(0, SkipStats::termSourceSelectionSweeps);
    EXPECT_EQ(0, SkipStats::termReadProjections);
    EXPECT_EQ(0, SkipStats::termReadBatches);
    EXPECT_EQ(0, SkipStats::termReadRounds);
  }
}

TEST_P(TermReadResolverTest, EngineMixedBaseImagesAndCatalogAbsence) {
  Corpus corpus(2);
  LuxirNode node;
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  class MixedDirectory final : public StrictDirectory {
  public:
    using StrictDirectory::StrictDirectory;
    std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options) override {
      if (name.starts_with(Postings::getIndexFileNamePrefix(0, 1))) return delegate->openFile(name, options);
      return StrictDirectory::openFile(name, options);
    }
  } dir(sources, counts, StrictWholeFiles::DENY);
  auto mixed = std::make_shared<IndexReader>(dir, corpus.snapshot);
  ASSERT_TRUE(mixed->hasCachedBaseImages());
  ASSERT_FALSE(mixed->segments()[0].segmentCore().hasCachedBaseImages());
  ASSERT_TRUE(mixed->segments()[1].segmentCore().hasCachedBaseImages());
  for (bool absent : {false, true}) {
    counts->discardUnpinned();
    Trace trace(*mixed, *sources);
    SkipStatsScope stats;
    auto req = localReq(node.getSearchEngine());
    req->reader = mixed;
    rawTerm(*req, "q", "small_w", absent ? std::string("zz") : corpus.small[80].name);
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(absent ? 0 : 128, req->getMatchCount());
    EXPECT_EQ(1, SkipStats::termSourceSelectionSweeps);
    EXPECT_EQ(absent ? 0 : 1, SkipStats::termReadBatches);
    EXPECT_EQ(absent ? 0u : 2u, trace.waves.size());
    for (const auto& wave : trace.waves) for (const auto& owner : wave.recipients) {
      EXPECT_EQ(1u, owner.segment);
    }
  }
}

TEST_P(TermReadResolverTest, EngineHandoffAtRoutingBlocksOrDataKeepsEarlierWeights) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(2, 192, true);
  LuxirNode node;
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  for (auto& segment : cached->segments()) segment.segmentCore().versionRuns();
  std::array<std::set<Logical>, 3> expected;
  addExactRanges(expected, *direct, "large_w", corpus.large, {80, 81}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, false);
  auto buildRequest = [&](const std::shared_ptr<IndexReader>& reader, bool upgrade) {
    auto req = localReq(node.getSearchEngine());
    req->reader = reader;
    rawTerm(*req, "a_ready", "small_w", corpus.small[80].name, true);
    rawPhrase(*req, "b_cold", "large_w", corpus.large[80].name, corpus.large[81].name, true);
    if (upgrade) rawPhrase(*req, "c_upgrade", "small_w", corpus.small[80].name, corpus.small[81].name, true);
    return req;
  };
  auto control = buildRequest(direct, true);
  control->execute(-2);
  ASSERT_TRUE(control->ok()) << control->errorMsg();
  auto winning = std::get<api::ColInt>(control->docList("b_cold")->columns.at("_version_").kind).v;
  ASSERT_FALSE(winning.empty());
  EXPECT_GT(winning.front(), 128);
  for (size_t resident = 0; resident < expected.size(); ++resident) {
    SCOPED_TRACE(resident);
    counts->discardUnpinned();
    {
      auto warm = localReq(node.getSearchEngine());
      warm->reader = cached;
      rawTerm(*warm, "q", "small_w", corpus.small[80].name);
      warm->execute(-2);
      ASSERT_TRUE(warm->ok()) << warm->errorMsg();
    }
    std::map<std::string, InputFile*> files;
    for (auto& segment : cached->segments()) {
      auto& core = segment.segmentCore();
      core.forEachBaseFile([&](uint32_t file, uint64_t) {
        files.emplace(Postings::getIndexFileName(core.segmentName(), file), core.getFile(file));
      });
    }
    auto pending = expected[resident];
    auto& first = cached->segments().front().segmentCore();
    auto firstPrefix = Postings::getIndexFileNamePrefix(first.id(), first.epoch());
    {
      OperationReadScope preload;
      for (size_t wave = 0; wave <= resident; ++wave) {
        for (const auto& [name, kind, offset, bytes] : expected[wave]) {
          if (wave == resident) {
            // Leave only the second segment's streams cold at the last frontier.
            if (resident != 2 || !name.starts_with(firstPrefix)) continue;
            pending.erase({name, kind, offset, bytes});
          }
          preload.scope.pin(ReadPart(*files.at(name), offset, bytes, kind).whole());
        }
      }
    }
    bool upgrade = resident == 2;
    auto request = buildRequest(cached, upgrade);
    SkipStatsScope stats;
    Trace trace(*cached, *sources, upgrade ? counts.get() : nullptr);
    request->execute(-2);
    compareSearch(*request, *control, "a_ready", 128);
    compareSearch(*request, *control, "b_cold", 128);
    ASSERT_EQ(expected.size() - resident, trace.waves.size());
    if (upgrade) {
      compareSearch(*request, *control, "c_upgrade", 128);
      EXPECT_TRUE(std::ranges::includes(trace.waves.front().asks, pending));
      EXPECT_TRUE(hasRecipient(trace.waves.front(), "small_w", corpus.small[80].name));
    } else {
      EXPECT_EQ(pending, trace.waves.front().asks);
    }
    EXPECT_EQ(1, SkipStats::termReadBatches);
    EXPECT_EQ(upgrade ? 2 : 1, SkipStats::termReadProjections);
  }
}

TEST_P(TermReadResolverTest, PresentAndWithColdLastWitnessWaitsBeforeDocs) {
  Corpus corpus(1, 192, false, false, true);
  LuxirNode node;
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  auto& core = cached->segments().front().segmentCore();
  std::map<std::string, InputFile*> files;
  core.forEachBaseFile([&](uint32_t number, uint64_t) {
    files.emplace(Postings::getIndexFileName(core.segmentName(), number), core.getFile(number));
  });
  std::array<std::set<Logical>, 3> a, b;
  addExactRanges(a, *direct, "large_w", corpus.large, {80}, TERM_STATS | TERM_DOCS, false);
  addExactRanges(b, *direct, "pulse_w", corpus.pulsed, {(int)corpus.pulsed.size() - 1}, TERM_STATS, false);
  {
    TestReadScope scope;
    MemPool pool;
    auto& postings = direct->segments().front().postingsReader();
    TermsEnum term(pool, postings, *postings.fieldInfo("pulse_w"));
    ASSERT_TRUE(term.seek(corpus.pulsed.back().name));
    TermsEnum::PostingsFacts facts;
    term.postingsFacts(facts);
    EXPECT_EQ(0u, facts.docs.bytes);
  }
  {
    OperationReadScope preload;
    auto range = [&](const Logical& ask) {
      const auto& [name, kind, offset, bytes] = ask;
      return ReadPart(*files.at(name), offset, bytes, kind).whole();
    };
    for (const auto* wave : {&a[0], &a[1], &b[0]}) {
      for (const auto& ask : *wave) preload.scope.pin(range(ask));
    }
    ASSERT_EQ(1u, a[2].size());
    ASSERT_EQ(1u, b[1].size());
    ASSERT_FALSE(preload.scope.tryPin(range(*a[2].begin())));
    ASSERT_FALSE(preload.scope.tryPin(range(*b[1].begin())));
  }
  auto request = [&](auto reader) {
    auto req = localReq(node.getSearchEngine());
    req->reader = reader;
    req->topDocs().limit(0).countLimit().rawQuery() = qb::boolean(req->mr,
        {qb::match(req->mr, "large_w", corpus.large[80].name),
         qb::match(req->mr, "pulse_w", corpus.pulsed.back().name)});
    return req;
  };
  auto control = request(direct);
  control->execute(-2);
  auto req = request(cached);
  Trace trace(*cached, *sources);
  req->execute(-2);
  ASSERT_TRUE(control->ok()) << control->errorMsg();
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(1, control->getMatchCount());
  EXPECT_EQ(control->getMatchCount(), req->getMatchCount());
  // The second wave is the accepted cost of keeping A's docs behind B's last block.
  ASSERT_EQ(2u, trace.waves.size());
  EXPECT_EQ(b[1], trace.waves[0].asks);
  EXPECT_EQ(a[2], trace.waves[1].asks);
}

TEST_P(TermReadResolverTest, LiveOrWithLastColdPhraseBlock) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(1);
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  const auto& alpha = corpus.large[80].name;
  const auto& last = corpus.large[corpus.large.size() - 2].name;
  std::array<std::set<Logical>, 3> alphaRanges, lastRanges, liveRanges;
  addExactRanges(alphaRanges, *direct, "large_w", corpus.large, {80}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, false);
  addExactRanges(lastRanges, *direct, "large_w", corpus.large, {(int)corpus.large.size() - 2},
                 TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, false);
  addExactRanges(liveRanges, *direct, "small_w", corpus.small, {20}, TERM_DOCS | FIELD_NORMS, true);
  ASSERT_EQ(1u, lastRanges[1].size());
  for (int mode : {0, 1, 2, 3, 4, 5, 6, 7}) {
    bool present = mode % 2 != 0;
    bool exactTerms = mode >= 2;
    bool warmProducts = mode >= 4;
    bool coldDocs = mode >= 6;
    SCOPED_TRACE(mode);
    SCOPED_TRACE(present);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory directory(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(directory, corpus.snapshot);
    auto& core = reader.segments().front().segmentCore();
    std::map<std::string, InputFile*> files;
    core.forEachBaseFile([&](uint32_t number, uint64_t) {
      files.emplace(Postings::getIndexFileName(core.segmentName(), number), core.getFile(number));
    });
    auto range = [&](const Logical& ask) {
      const auto& [name, kind, offset, bytes] = ask;
      return ReadPart(*files.at(name), offset, bytes, kind).whole();
    };
    {
      OperationReadScope preload;
      for (auto* wave : {&alphaRanges[0], &alphaRanges[1], &liveRanges[0], &liveRanges[1], &liveRanges[2]}) {
        for (const auto& ask : *wave) preload.scope.pin(range(ask));
      }
      if (warmProducts) {
        for (auto* group : {&alphaRanges[2], &lastRanges[1], &lastRanges[2]}) {
          for (const auto& ask : *group) {
            if (coldDocs && group == &alphaRanges[2] && std::get<1>(ask) == PartKind::DOCS) continue;
            preload.scope.pin(range(ask));
          }
        }
      } else {
        ASSERT_FALSE(preload.scope.tryPin(range(*lastRanges[1].begin())));
      }
    }
    std::set<Logical> asks;
    counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind kind) {
      asks.emplace(name, kind, extent.offset(), extent.length());
    });
    auto stopChecks = scope_guard([&] { counts->observeChecks({}); });
    auto missing = last + "x";
    std::string_view words[] = {alpha, present ? last : missing};
    int32_t offsets[] = {0, 2};
    PhraseQuery phrase("large_w", words, offsets);
    TermQuery first("large_w", words[0]), second("large_w", words[1]);
    Query* required[] = {&first};
    Query* filter[] = {&second};
    BooleanQuery conjunction(required, {}, {}, filter);
    TermQuery driver("small_w", corpus.small[20].name);
    Query* alternatives[] = {exactTerms ? (Query*)&conjunction : &phrase, &driver};
    BooleanQuery root({}, alternatives, {}, {}, 1);
    TestReadScope read;
    Declarations declared(reader);
    auto& planning = declared.planning;
    root.validateLogical(planning);
    bool projected = !warmProducts || coldDocs;
    bool previousVerification = Query::verifyReadDeclarationsForTests;
    if (!projected) Query::verifyReadDeclarationsForTests = false;
    auto restoreVerification = scope_guard([&] { Query::verifyReadDeclarationsForTests = previousVerification; });
    ReadVerification verification(false);
    Trace trace(reader, *sources);
    auto* context = Query::Context::create(&declared.arena, planning);
    for (int flags : {(int)Query::NEED_SCORES, 0}) {
      if (projected) {
        verification.root(root, planning, flags);
        ReadDeclarer projection(std::pmr::new_delete_resource());
        projection.root(root, planning, flags);
        TermFactsCache* caches[] = {&declared.cache.value()};
        TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, nullptr, &projection);
      }
      auto* weight = context->createRootWeight(root, flags);
      auto* scorer = weight->createScorer(declared.pool, reader.segments().front());
      ASSERT_NE(nullptr, scorer);
      EXPECT_EQ(0, scorer->next());
      if (!warmProducts) {
        EXPECT_EQ(present ? 2u : 1u, trace.waves.size());
      }
      if (coldDocs) {
        EXPECT_EQ(present ? 1u : 0u, trace.waves.size());
      }
    }
    if (!warmProducts) {
      ASSERT_FALSE(trace.waves.empty());
      EXPECT_EQ(lastRanges[1], trace.waves.front().asks);
    }
    auto& term = declared.cache->getCachedFieldInfo("large_w")->termInfos.at(alpha);
    EXPECT_EQ(present ? TERM_STATS | TERM_DOCS | (exactTerms ? 0 : TERM_POSITIONS) : TERM_STATS, term.available(0));
    for (const auto& part : alphaRanges[2]) {
      const auto& [file, kind, offset, size] = part;
      EXPECT_EQ(present && (!exactTerms || kind != PartKind::POSITIONS), asks.contains(part));
    }
  }
}

TEST_P(TermReadResolverTest, EngineInitiatingNormsJoinSiblingRouting) {
  Corpus corpus(1, 192, false, true);
  LuxirNode node;
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  auto& key = corpus.small[80].name;
  auto absent = corpus.large[120].name + 'x';
  counts->discardUnpinned();
  cached->segments()[0].segmentCore().versionRuns();
  {
    TestReadScope scope;
    MemPool pool;
    TermFactsCache warm(pool, *cached);
    for (std::string_view field : {"small_w", "extra_w"}) {
      auto* info = warm.getCachedFieldInfo(field);
      ASSERT_NE(nullptr, warm.getCachedTerminfo(*info, key, TERM_STATS | TERM_DOCS));
      if (field == "extra_w") warm.bindFieldNorms(*info);
    }
  }
  auto buildRequest = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(node.getSearchEngine());
    req->reader = reader;
    auto& top = req->topDocs("combined").fields({"_version_", "_score_"}).limit(4).withStats();
    top.rawQuery() = qb::multiMatch(req->mr, key, {{"small_w", {}}, {"extra_w", {}}});
    rawTerm(*req, "absent", "large_w", absent);
    return req;
  };
  auto control = buildRequest(direct);
  control->execute(-2);
  Trace trace(*cached, *sources);
  auto request = buildRequest(cached);
  request->execute(-2);
  compareSearch(*request, *control, "combined", 64);
  ASSERT_TRUE(request->ok()) << request->errorMsg();
  EXPECT_EQ(0, request->getMatchCount("absent"));
  ASSERT_EQ(2u, trace.waves.size());
  const auto& first = trace.waves.front();
  EXPECT_TRUE(hasRecipient(first, "large_w", absent, nullptr, 0));
  EXPECT_TRUE(hasRecipient(first, "small_w", std::nullopt, nullptr, 0));
  for (auto kind : {PartKind::TERM_TRIE, PartKind::NORMS, PartKind::DOCS_BITMAP}) {
    EXPECT_TRUE(std::ranges::any_of(first.asks, [&](const auto& ask) { return std::get<1>(ask) == kind; }));
  }
}

TEST_P(TermReadResolverTest, StatsOnlyInitiatorJoinsFirstSeal) {
  Corpus corpus(1);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  TestReadScope scope;
  MemPool pool;
  TermReadBatch batch;
  TermFactsCache cache(pool, reader, false, nullptr, {}, &batch);
  const auto& key = corpus.small[80].name;
  const auto& sibling = corpus.large[120].name;
  cache.declareTerm("large_w", sibling, TERM_STATS);
  batch.onMiss = [](void*, const TermReadBatch::Demand& initiating) {
    TermFactsCache* caches[] = {&initiating.cache};
    TermReadResolver::resolveDeclared(*currentReadScope(), caches, {}, &initiating);
  };
  Trace trace(reader, *sources);
  Similarity::TermStats stats;
  ASSERT_TRUE(cache.lookupTermStats("small_w", key, stats));
  EXPECT_EQ(64, stats.docFreq);
  ASSERT_EQ(2u, trace.waves.size());
  EXPECT_TRUE(hasRecipient(trace.waves.front(), "small_w", key, &cache, 0));
  EXPECT_TRUE(hasRecipient(trace.waves.front(), "large_w", sibling, &cache, 0));
  for (const auto& wave : trace.waves) for (const auto& ask : wave.asks) {
    EXPECT_TRUE(std::get<1>(ask) == PartKind::TERM_OFFSETS || std::get<1>(ask) == PartKind::TERM_TRIE
                || std::get<1>(ask) == PartKind::TERM_BLOCKS);
  }
}

TEST_P(TermReadResolverTest, EngineBatchesFusionSourcesSharedFilterAndFacetBucket) {
  Corpus corpus(2);
  LuxirNode node;
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  for (bool small : {true, false}) {
    SCOPED_TRACE(small);
    counts->discardUnpinned();
    auto field = small ? "small_w" : "large_w";
    const auto& specs = small ? corpus.small : corpus.large;
    auto req = localReq(node.getSearchEngine());
    req->reader = cached;
    appendJsonOp(*req, "fusion", std::format(R"({{"fusion":{{"rrf":{{}},"limit":4,"fields":["_score_"],
      "sources":{{"a":{{"query":"{}:{}","limit":8}}}},"filter":["{}:{}"]}}}})",
        field, specs[16].name, field, specs[80].name));
    appendJsonOp(*req, "facet", std::format(R"({{"query_facet":{{"buckets":{{"match":"{}:{}"}}}}}})",
        field, specs[150].name));
    Trace trace(*cached, *sources);
    SkipStatsScope stats;
    auto before = sourceBytes(*sources);
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    ASSERT_EQ(small ? 2u : 3u, trace.waves.size());
    EXPECT_EQ(1, SkipStats::termReadBatches);
    auto* cache = trace.waves.front().recipients.front().cache;
    for (size_t segment : {0u, 1u}) for (int term : {16, 80, 150}) {
      EXPECT_TRUE(hasRecipient(trace.waves.front(), field, specs[term].name, cache, segment));
    }
    uint64_t bytes = 0;
    for (const auto& wave : trace.waves) {
      EXPECT_EQ(0u, wave.bytesBeforeSeal);
      bytes += wave.bytes;
    }
    EXPECT_EQ(bytes, sourceBytes(*sources) - before);
  }
}

TEST_P(TermReadResolverTest, EngineHeapBreakerChargesSpeculativeTermReads) {
  Corpus corpus(6);
  LuxirConfig config;
  // Leave space for charged projection bookkeeping so the speculative batch,
  // its retained term state and its wave, trips the breaker before any round.
  config.search.request_memory_max_bytes = 128 << 10;
  LuxirNode node(config);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  auto req = localReq(node.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir, corpus.snapshot);
  counts->discardUnpinned();
  rawTerm(*req, "first", "small_w", corpus.small[80].name);
  auto& top = req->topDocs("speculative").limit(4).getScores();
  auto& phrase = top.rawQuery().kind.emplace<api::PhraseQuery>();
  phrase.field = "large_w";
  auto* words = build::allocArray(phrase.terms, 160, req->mr);
  for (size_t i = 0; i < 160; ++i) words[i] = corpus.large[i + 80].name;
  SkipStatsScope stats;
  req->execute(-2);
  EXPECT_EQ("request_memory_exceeded", req->errorCode());
  EXPECT_NE(std::string::npos, req->errorMsg().find("breaker 'term reads'")) << req->errorMsg();
  EXPECT_EQ(1, SkipStats::termReadBatches);
  EXPECT_EQ(0, SkipStats::termReadRounds);
}

TEST_P(TermReadResolverTest, EngineOpaqueOwnerJoinsOnlyWhenItInitiates) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(1);
  LuxirNode node;
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  const auto& key = corpus.large[600].name;
  auto makeRequest = [&](bool opaqueFirst) {
    auto req = localReq(node.getSearchEngine());
    req->reader = cached;
    auto json = std::format(R"({{"query_count":{{"query":"large_w:{}"}}}})", key);
    if (opaqueFirst) appendJsonOp(*req, "opaque", json);
    rawTerm(*req, "b_term", "large_w", corpus.large[80].name);
    rawPhrase(*req, "b_phrase", "small_w", corpus.small[80].name, corpus.small[81].name);
    if (!opaqueFirst) appendJsonOp(*req, "opaque", json);
    return req;
  };
  for (bool opaqueFirst : {true, false}) {
    SCOPED_TRACE(opaqueFirst);
    counts->discardUnpinned();
    auto req = makeRequest(opaqueFirst);
    Trace trace(*cached, *sources);
    SkipStatsScope stats;
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(64, req->scalar<int64_t>("opaque"));
    EXPECT_EQ(64, req->getMatchCount("b_term"));
    EXPECT_EQ(64, req->getMatchCount("b_phrase"));
    EXPECT_EQ(1, SkipStats::termReadBatches);
    ASSERT_EQ(opaqueFirst ? 3u : 5u, trace.waves.size());
    EXPECT_TRUE(hasRecipient(trace.waves.front(), "small_w", corpus.small[80].name));
    EXPECT_TRUE(hasRecipient(trace.waves.front(), "large_w", corpus.large[80].name));
    EXPECT_EQ(opaqueFirst, hasRecipient(trace.waves.front(), "large_w", key));
  }
#ifndef NDEBUG
  counts->discardUnpinned();
  bool previous = std::exchange(Query::verifyReadDeclarationsForTests, true);
  ReadVerification::suppressForTests(QueryKind::TERM);
  auto restore = scope_guard([&] {
    Query::verifyReadDeclarationsForTests = previous;
    ReadVerification::suppressForTests(std::nullopt);
  });
  ReadVerification verification(false);
  Trace trace(*cached, *sources);
  auto req = makeRequest(true);
  req->execute(-2);
  EXPECT_FALSE(req->ok());
  EXPECT_NE(std::string::npos, req->errorMsg().find("undeclared lookup"));
  ASSERT_EQ(3u, trace.waves.size());
  EXPECT_TRUE(hasRecipient(trace.waves.front(), "large_w", corpus.large[80].name));
#endif
}

TEST_P(TermReadResolverTest, EngineResidentFilterOmitsReadsAndFreezesSharedKey) {
  Corpus corpus(1);
  LuxirNode node;
  auto filters = std::make_shared<FilterCache>();
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot, nullptr, ReaderCaches{filters});
  ASSERT_TRUE(filters->onReaderPublished(*direct));
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot, nullptr, ReaderCaches{filters});
  const auto& first = corpus.large[80].name;
  const auto& second = corpus.large[81].name;
  TermQuery a("large_w", first), b("large_w", second);
  Query* required[] = {&a, &b};
  BooleanQuery conjunction(required, {}, {}, {});
  publishWholeMembershipForTests(*direct, conjunction);
  auto conjunctionQuery = [&](LocalReq& req) {
    return qb::boolean(req.mr, {qb::match(req.mr, "large_w", first), qb::match(req.mr, "large_w", second)});
  };
  for (int mode : {0, 1, 2}) {
    bool reset = mode == 1;
    bool rank = mode == 2;
    for (const auto& reader : {direct, cached}) {
      SCOPED_TRACE(mode);
      SCOPED_TRACE(reader->hasCachedBaseImages());
      counts->discardUnpinned();
      auto req = localReq(node.getSearchEngine());
      req->reader = reader;
      rawTerm(*req, "a_cold", "small_w", corpus.small[80].name);
      if (reset) {
        auto& op = req->topDocs("b_reset").allQuery().countLimit().limit(0).rawOp();
        auto* query = build::allocMessage<api::Query>(req->mr);
        *query = conjunctionQuery(*req);
        op.domain.emplace().query = query;
      }
      auto& count = req->topDocs("c_count").countLimit().limit(rank ? 4 : 0).fields({"_score_"});
      if (rank) count.getScores();
      count.rawQuery() = conjunctionQuery(*req);
      Trace trace(*cached, *sources);
      SkipStatsScope stats;
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(64, req->getMatchCount("c_count"));
      if (reset) {
        EXPECT_EQ(64, req->getMatchCount("b_reset"));
      }
      EXPECT_EQ(!rank && (!reset || reader == cached) ? 1 : 0, SkipStats::cacheFirstQueryContextsOmitted);
      EXPECT_EQ(rank ? 1 : 0, SkipStats::cacheFirstTopKRankingWeights);
      if (reader == direct) continue;
      ASSERT_EQ(mode == 0 ? 2u : 3u, trace.waves.size());
      bool sawLarge = std::ranges::any_of(trace.waves.front().recipients,
          [](const auto& owner) { return owner.field == "large_w"; });
      EXPECT_EQ(mode != 0, sawLarge);
    }
  }
}

static auto onOutcomeRegistration(std::atomic<bool>& registered) {
  using Outcome = cache::FetchOutcome;
  return Outcome::WaitProbe{&registered, [](void* context, Outcome::WaitPoint point) noexcept {
    if (point == Outcome::WaitPoint::REGISTERED) static_cast<std::atomic<bool>*>(context)->store(true);
  }};
}

TEST_P(TermReadResolverTest, EngineCancellationLeavesIssuedReads) {
  Corpus corpus(2);
  LuxirNode node;
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto req = localReq(node.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir, corpus.snapshot);
  rawTerm(*req, "a", "large_w", corpus.large[80].name);
  rawPhrase(*req, "b", "small_w", corpus.small[80].name, corpus.small[81].name);
  std::stop_source stopSource;
  req->control.setStopToken(stopSource.get_token());
  counts->discardUnpinned();
  *sources->gated = true;
  std::atomic<bool> registered = false;
  auto future = std::async(std::launch::async, [&] {
    auto probe = onOutcomeRegistration(registered);
    cache::FetchOutcome::waitProbeForTests = &probe;
    auto unprobe = scope_guard([] { cache::FetchOutcome::waitProbeForTests = nullptr; });
    Trace trace(*req->reader, *sources);
    req->execute(-2);
    EXPECT_EQ(1u, trace.waves.size());
  });
  auto release = [&] {
    for (auto& [name, file] : sources->sources) {
      for (auto ticket : file->gate.pending()) file->gate.complete(ticket);
    }
  };
  auto drain = scope_guard([&] {
    for (auto& [name, file] : sources->sources) file->gate.setEnqueueLimit(0);
    release();
    if (future.valid()) future.wait();
  });
  ASSERT_TRUE(waitForCache([&] {
    return registered.load() && std::ranges::count_if(sources->sources, [](const auto& entry) {
      return !entry.second->gate.pending().empty();
    }) >= 2;
  }));
  stopSource.request_stop();
  ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)))
      << "search needed source progress to leave";
  EXPECT_GE(std::ranges::count_if(sources->sources, [](const auto& entry) {
    return !entry.second->gate.pending().empty();
  }), 2);
  future.get();
  EXPECT_FALSE(req->ok());
  EXPECT_EQ(1u, req->responses.size());
  EXPECT_EQ("request_cancelled", req->errorCode());
  EXPECT_EQ(ErrorKind::UNAVAILABLE, req->errorKind());
}

static void buildNumericPartRound(CollectionHelper& helper) {
  SchemaBuilder schema;
  auto& numeric = schema.field("number_i");
  numeric.type = api::FieldDef::FieldClass::INT;
  numeric.index = api::FieldDef::IndexMode::RANGE;
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setMergeFactor(10);
  // Enough chunks that the open does not bring in the column with its own reads.
  const int docs = 3000 * (int)(minCacheChunk() / 4096);
  for (int seg : {0, 1}) {
    std::vector<Doc> rows;
    for (int i = 0; i < docs; ++i) {
      rows.push_back(flatdoc("id", std::format("s{}d{}", seg, i), "number_i", (int64_t)((i * 7919 + seg) % 6000)));
    }
    ASSERT_TRUE(helper.indexAll(rows).success);
    helper.commit();
  }
}

TEST_P(TermReadResolverTest, EngineLeavesSharedNumericPartRound) {
  CollectionHelper helper("cancel_numeric_part_round");
  ASSERT_NO_FATAL_FAILURE(buildNumericPartRound(helper));
  auto writer = helper.getIndexWriter();
  auto directory = std::shared_ptr<Directory>(writer, &writer->dir);
  auto sources = std::make_shared<TrackedSources>(directory);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  std::optional<LocalReqHandle> owner(localReq(helper.getSearchEngine()));
  auto& req = *owner;
  req->reader = std::make_shared<IndexReader>(dir);
  auto& top = req->topDocs();
  auto& mr = top.mr();
  top.limit(5).countLimit().fields({"_score_"});
  top.rawQuery() = qb::range(mr, "number_i", qb::valI64(mr, 1000), nullptr, nullptr, qb::valI64(mr, 2500));
  counts->discardUnpinned();
  auto rounds = counts->readCounts().rounds;
  std::atomic<bool> numericRound = false;
  counts->observeRounds([&](std::span<const cache::CacheRead> reads) {
    if (std::ranges::any_of(reads, [](const auto& read) {
          return read.kind == PartKind::COLUMN || read.kind == PartKind::POINTS;
        })) numericRound = true;
  });
  auto unobserve = scope_guard([&] { counts->observeRounds({}); });
  *sources->gated = true;
  std::stop_source stop;
  req->control.bindCancellation(stop.get_token());
  std::atomic<bool> registered = false;
  auto work = std::async(std::launch::async, [&] {
    auto probe = onOutcomeRegistration(registered);
    cache::FetchOutcome::waitProbeForTests = &probe;
    auto unprobe = scope_guard([] { cache::FetchOutcome::waitProbeForTests = nullptr; });
    req->execute(-2);
  });
  auto drain = scope_guard([&] {
    for (auto& [name, file] : sources->sources) {
      file->gate.setEnqueueLimit(0);
      for (auto ticket : file->gate.pending()) file->gate.complete(ticket);
    }
    if (work.valid()) work.wait();
  });
  ASSERT_TRUE(waitForCache([&] {
    return registered.load() && std::ranges::any_of(sources->sources, [](const auto& entry) {
      return !entry.second->gate.pending().empty();
    });
  }));
  stop.request_stop();
  ASSERT_EQ(std::future_status::ready, work.wait_for(std::chrono::seconds(5)))
      << "the shared part round needed source progress to leave";
  work.get();
  EXPECT_EQ("request_cancelled", req->errorCode());
  EXPECT_EQ(1u, counts->readCounts().rounds - rounds);
  EXPECT_TRUE(numericRound.load());
  EXPECT_TRUE(req->responses.front()->proto.ops.empty());
  owner.reset();
  EXPECT_TRUE(std::ranges::any_of(sources->sources, [](const auto& entry) {
    return !entry.second->gate.pending().empty();
  }));
}

TEST_P(TermReadResolverTest, SharedNumericSuppliersUnwindOneInitializer) {
  using namespace std::chrono_literals;
  CollectionHelper helper("cancel_two_numeric_suppliers");
  ASSERT_NO_FATAL_FAILURE(buildNumericPartRound(helper));
  auto writer = helper.getIndexWriter();
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto req = localReq(helper.getSearchEngine());
  req->reader = std::make_shared<IndexReader>(dir);
  auto& reader = *req->reader;
  ASSERT_GE(reader.segments().size(), 2u);
  std::stop_source stop;
  req->control.bindCancellation(stop.get_token());
  MemPool pool;
  Query::Context context(pool, reader);
  NumericPredicateQuery query("number_i", 1000, 2500);
  Query::Weight* weight;
  {
    auto planning = req->makeReadScope();
    ReadFrameBinding binding({&planning, &req->control});
    query.validateLogical(context.planningContext());
    weight = context.createRootWeight(query, Query::NEED_SCORES);
  }
  counts->discardUnpinned();
  auto rounds = counts->readCounts().rounds;
  *sources->gated = true;
  auto supplier = [&](int segment) {
    MemPool scratch;
    ReadFrameBinding binding({&req->readScope, &req->control});
    EXPECT_THROW(weight->scorerSupplier(scratch, reader.segments()[segment]), RequestInterrupted);
  };

  std::binary_semaphore parked(0), secondEntered(0);
  std::counting_semaphore<> resume(0);
  std::future<void> first, second;
  auto drain = scope_guard([&] {
    stop.request_stop();
    resume.release();
    for (auto& [name, file] : sources->sources) {
      file->gate.setEnqueueLimit(0);
      for (auto ticket : file->gate.pending()) file->gate.complete(ticket);
    }
    if (first.valid()) first.wait();
    if (second.valid()) second.wait();
  });
  first = std::async(std::launch::async, [&] {
    using Outcome = cache::FetchOutcome;
    struct Registration {
      std::binary_semaphore& parked;
      std::counting_semaphore<>& resume;
    } registration{parked, resume};
    Outcome::WaitProbe probe = {&registration, [](void* context, Outcome::WaitPoint point) noexcept {
      if (point != Outcome::WaitPoint::REGISTERED) return;
      auto& gate = *static_cast<Registration*>(context);
      gate.parked.release();
      gate.resume.acquire();
    }};
    Outcome::waitProbeForTests = &probe;
    auto unprobe = scope_guard([] { Outcome::waitProbeForTests = nullptr; });
    supplier(0);
  });
  ASSERT_TRUE(parked.try_acquire_for(5s));
  ASSERT_TRUE(waitForCache([&] {
    return std::ranges::any_of(sources->sources, [](const auto& entry) { return !entry.second->gate.pending().empty(); });
  }));
  second = std::async(std::launch::async, [&] {
#ifndef NDEBUG
    OnceFlag::contendedForTests = &secondEntered;
    auto unprobe = scope_guard([] { OnceFlag::contendedForTests = nullptr; });
#else
    secondEntered.release();
#endif
    supplier(1);
  });
  ASSERT_TRUE(secondEntered.try_acquire_for(5s));
  stop.request_stop();
  resume.release();
  ASSERT_EQ(std::future_status::ready, first.wait_for(5s));
  ASSERT_EQ(std::future_status::ready, second.wait_for(5s));
  first.get();
  second.get();
  EXPECT_EQ(1u, counts->readCounts().rounds - rounds);
}

TEST_P(TermReadResolverTest, EngineSpeculativeFailureRetriesOnlyIfRequired) {
  Corpus corpus(1);
  LuxirNode node;
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  auto sources = std::make_shared<TrackedSources>(corpus.ram, false, true);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  std::array<std::set<Logical>, 3> parts;
  addExactRanges(parts, *direct, "large_w", corpus.large, {600}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, false);
  ASSERT_EQ(1u, parts[1].size());
  auto [file, kind, offset, bytes] = *parts[1].begin();
  auto& bad = *sources->sources.at(file);
  std::string missing = corpus.large[80].name + 'x';
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    counts->discardUnpinned();
    bad.failOnce = mode == 1;
    bad.failureAt = offset;
    auto req = localReq(node.getSearchEngine());
    req->reader = cached;
    rawTerm(*req, "a_cold", "small_w", corpus.small[80].name);
    rawPhrase(*req, "b_phrase", "large_w", mode == 0 ? missing : corpus.large[601].name,
              corpus.large[600].name);
    Trace trace(*cached, *sources);
    req->execute(-2);
    ASSERT_GE(trace.waves.size(), 2u);
    EXPECT_EQ(1u, trace.waves[1].failed);
    auto blockAsks = std::ranges::count_if(trace.waves, [&](const auto& wave) {
      return wave.asks.contains(*parts[1].begin());
    });
    EXPECT_EQ(mode == 0 ? 1 : 2, blockAsks);
    if (mode != 2) {
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(64, req->getMatchCount("a_cold"));
      EXPECT_EQ(mode == 0 ? 0 : 64, req->getMatchCount("b_phrase"));
    } else {
      EXPECT_FALSE(req->ok());
      EXPECT_EQ(1u, req->responses.size());
      EXPECT_NE(std::string::npos, req->errorMsg().find("premature source EOF"));
    }
    bad.failureAt = TrackedSources::NO_FAILURE_BYTE;
  }
}

TEST_P(TermReadResolverTest, ParkedWitnessCanPruneOnDemandBeforeSiblingStreams) {
  Corpus corpus(1);
  LuxirNode node;
  auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
  auto sources = std::make_shared<TrackedSources>(corpus.ram, false, true);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
  const auto& sibling = corpus.large[80].name;
  const auto& nearMiss = corpus.large[600].name;
  auto missing = nearMiss + 'x';
  std::array<std::set<Logical>, 3> parts;
  addExactRanges(parts, *direct, "large_w", corpus.large, {600}, TERM_STATS, false);
  ASSERT_EQ(1u, parts[1].size());
  auto [file, kind, offset, bytes] = *parts[1].begin();
  auto& source = *sources->sources.at(file);
  source.failOnce = true;
  source.failureAt = offset;

  auto search = [&](auto reader) {
    auto req = localReq(node.getSearchEngine());
    req->reader = reader;
    rawTerm(*req, "a_cold", "small_w", corpus.small[80].name, true);
    rawPhrase(*req, "b_phrase", "large_w", sibling, missing, true);
    return req;
  };
  auto control = search(direct);
  control->execute(-2);
  std::array<std::set<Logical>, 3> siblingParts;
  addExactRanges(siblingParts, *direct, "large_w", corpus.large, {80}, TERM_DOCS | TERM_POSITIONS | FIELD_NORMS, false);
  std::set<Logical> dead;
  counts->observeChecks([&](std::string_view name, ReadExtent extent, PartKind part) {
    Logical ask(std::string(name), part, extent.offset(), extent.length());
    if (siblingParts[2].contains(ask)) dead.insert(std::move(ask));
  });
  auto clear = scope_guard([&] { counts->observeChecks({}); });
  auto req = search(cached);
  Trace trace(*cached, *sources);
  req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  compareSearch(*req, *control, "a_cold", 64);
  ASSERT_TRUE(control->ok()) << control->errorMsg();
  EXPECT_EQ(0, control->getMatchCount("b_phrase"));
  EXPECT_EQ(0, req->getMatchCount("b_phrase"));
  EXPECT_TRUE(dead.empty());
  EXPECT_EQ(2, std::ranges::count_if(trace.waves, [&](const auto& wave) { return wave.asks.contains(*parts[1].begin()); }));
  EXPECT_EQ(1, std::ranges::count_if(trace.waves, [](const auto& wave) { return wave.failed != 0; }));
  auto& cache = **req->createPlanningContext(*cached)->sharedTermFacts;
  auto* field = cache.getCachedFieldInfo("large_w");
  ASSERT_NE(nullptr, field);
  EXPECT_EQ(64, field->termInfos.at(sibling).termStats.docFreq);
  EXPECT_EQ(192, field->termInfos.at(sibling).termStats.totalTermFreq);
  EXPECT_EQ(0, field->termInfos.at(missing).termStats.docFreq);
  EXPECT_EQ(0, field->termInfos.at(missing).termStats.totalTermFreq);
}

TEST_P(TermReadResolverTest, EngineProjectsScopedResetBeforeBindingItsMapper) {
  CollectionHelper collection;
  CollectionHelper::UpdateBuilder input;
  auto text = std::string("alpha");
  for (const auto& spec : terms(192)) text += " " + spec.name;
  input.addRaw([&](auto& doc, auto& arena) {
    auto json = std::format(
        R"({{"id":"one","root_w":"{}","child_nested":[{{"body_w":"alpha alpha beta eligible"}},{{"body_w":"alpha beta"}}]}})", text);
    ASSERT_TRUE(api::read_json(doc, build::arenaStr(arena, json), arena));
  });
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc,
        R"({"id":"two","root_w":"alpha","child_nested":[{"body_w":"alpha beta eligible"},{"body_w":"background"}]})",
        arena));
  });
  input.addRaw([](auto& doc, auto& arena) {
    ASSERT_TRUE(api::read_json(doc, R"({"id":"dead","root_w":"alpha","child_nested":[{"body_w":"alpha beta eligible"}]})", arena));
  });
  ASSERT_TRUE(collection.submit(input.commit()).success);
  ASSERT_TRUE(collection.deleteById("dead", UpdateMessage::COMMIT).success);
  auto writer = collection.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto direct = std::make_shared<IndexReader>(writer->dir, snapshot);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto run = [&](const std::shared_ptr<IndexReader>& reader) {
    auto req = localReq(collection.getSearchEngine());
    req->reader = reader;
    rawTerm(*req, "root", "root_w", "alpha", true);
    auto& child = req->topDocs("child").countLimit().limit(0);
    child.rawQuery() = qb::boolean(req->mr, {qb::match(req->mr, "body_w", "alpha"),
                                           qb::match(req->mr, "body_w", "beta")});
    auto& domain = child.rawOp().domain.emplace();
    domain.to = "child_nested";
    auto* eligibility = build::allocMessage<api::Query>(req->mr);
    *eligibility = qb::match(req->mr, "body_w", "eligible");
    domain.query = eligibility;
    req->execute(-2);
    return req;
  };
  auto control = run(direct);
  ASSERT_TRUE(control->ok()) << control->errorMsg();
  ASSERT_EQ(2, control->getMatchCount("child"));
  for (bool rawIds : {true, false}) {
    SCOPED_TRACE(rawIds);
    auto filters = std::make_shared<FilterCache>(FilterCacheConfig{.admissionThreshold = 1});
    IndexReader publisher(writer->dir, snapshot, nullptr, ReaderCaches{filters});
    ASSERT_TRUE(filters->onReaderPublished(publisher));
    auto publishChild = publisher.view("child_nested");
    TermQuery alpha("child_nested.body_w", "alpha"), beta("child_nested.body_w", "beta");
    Query* required[] = {&alpha, &beta};
    BooleanQuery conjunction(required, {}, {}, {});
    if (rawIds) {
      publishWholeMembershipForTests(*publishChild, conjunction);
    } else {
      MemPool pool;
      Query::PlanningContext planning(pool, *publishChild, {}, nullptr,
          FilterKeyContext{.schemaGen = publishChild->schema()->gen_, .timeZone = {}});
      auto* use = planning.getFilterUse(conjunction, FilterCache::AdmissionLane::WHOLE);
      ASSERT_NE(nullptr, use);
      ASSERT_TRUE(use->recordCardinality(0, 4));
    }
    {
      MemPool pool;
      Query::PlanningContext planning(pool, *publishChild, {}, nullptr,
          FilterKeyContext{.schemaGen = publishChild->schema()->gen_, .timeZone = {}});
      ASSERT_TRUE(planning.lookupExistingFilterUse(conjunction, false, true));
      EXPECT_EQ(rawIds, planning.lookupExistingFilterUse(conjunction, false).has_value());
    }
    auto cached = std::make_shared<IndexReader>(dir, snapshot, nullptr, ReaderCaches{filters});
    auto child = cached->view("child_nested");
    ASSERT_EQ(1u, child->segments().size());
    auto& children = child->segments().front();
    ASSERT_EQ((std::pair{0, 5}), children.liveCountBounds());
    counts->discardUnpinned();
    bool sawExact = false;
    counts->observeRounds([&](std::span<const cache::CacheRead> asks) {
      if (!sawExact && std::ranges::any_of(asks, [](const auto& ask) { return ask.kind == PartKind::TERM_BLOCKS; })) {
        sawExact = true;
        EXPECT_EQ((std::pair{0, 5}), children.liveCountBounds());
      }
    });
    auto observe = scope_guard([&] { counts->observeRounds({}); });
    SkipStatsScope stats;
    Trace trace(*cached, *sources);
    auto request = run(cached);
    compareSearch(*request, *control, "root", 2);
    ASSERT_TRUE(request->ok()) << request->errorMsg();
    EXPECT_EQ(2, request->getMatchCount("child"));
    EXPECT_EQ((int)rawIds, SkipStats::cacheFirstMembershipWeightSkips);
    EXPECT_EQ((int)rawIds, SkipStats::cacheFirstQueryContextsOmitted);
    EXPECT_EQ(1u, request->scopedViewCountForTests());
    EXPECT_EQ(1, SkipStats::termReadBatches);
    EXPECT_TRUE(sawExact);
    EXPECT_EQ((std::pair{4, 4}), children.liveCountBounds());
    auto checkFacts = [&](IndexReader& view, std::string_view field, int64_t freq, uint8_t products) {
      auto& slot = *request->createPlanningContext(view)->sharedTermFacts;
      ASSERT_TRUE(slot.has_value());
      for (const auto& wave : trace.waves) for (const auto& owner : wave.recipients) {
        if (owner.field != field) continue;
        EXPECT_EQ(&*slot, owner.cache);
        EXPECT_EQ(0u, owner.segment);
        if (owner.term && *owner.term == "alpha") {
          EXPECT_TRUE(products & TERM_STATS);
        }
      }
      auto* fieldInfo = slot->getCachedFieldInfo(field);
      ASSERT_NE(nullptr, fieldInfo);
      if (!products) {
        EXPECT_FALSE(fieldInfo->termInfos.contains("alpha"));
        return;
      }
      const auto& term = fieldInfo->termInfos.at("alpha");
      ASSERT_TRUE(term.cold && term.cold->requested);
      EXPECT_EQ(freq, term.termStats.totalTermFreq);
      EXPECT_EQ(products, term.cold->requested->products);
    };
    checkFacts(*cached, "root_w", 3, TERM_STATS | TERM_DOCS | FIELD_NORMS);
    checkFacts(*child, "child_nested.body_w", 5, rawIds ? 0 : TERM_STATS | TERM_DOCS);
  }
}

TEST_P(TermReadResolverTest, PhysicalWavesAndFreshWarmRequests) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
      auto opened = openChunks(direct);
      counts->discardUnpinned();
      if (useSmall) addExactRanges(expected, direct, "small_w", corpus.small, {80, 81, 120}, products, true);
      if (useLarge) addExactRanges(expected, direct, "large_w", corpus.large, {80, 81, 120}, products, false);
      for (bool warm : {false, true}) {
        TestReadScope scope;
        Trace trace(cached, *sources);
        Declarations declared(cached);
        if (catalogMiss) declared.reads.term(declared.planning, "small_w", "zz", products);
        for (bool small : {true, false}) {
          if (small ? !useSmall : !useLarge) continue;
          for (int index : {80, 81, 120}) {
            auto& term = (small ? corpus.small : corpus.large)[index];
            declared.reads.term(declared.planning, small ? "small_w" : "large_w", term.name,
                                small ? products : (uint8_t)(products & ~FIELD_NORMS));
          }
        }
        if (useLarge && !statsOnly) declared.reads.field(declared.planning, "large_w", FIELD_NORMS);
        auto before = counts->sourceReads(), checks = counts->totalChecks();
        declared.resolve(*currentReadScope());
        if (warm) {
          EXPECT_TRUE(trace.waves.empty());
          EXPECT_EQ(before, counts->sourceReads());
        } else {
          verifyWaves(trace, *sources, expected, opened);
        }
        if (catalogMiss) {
          auto* field = declared.cache->getCachedFieldInfo("small_w");
          EXPECT_FALSE(declared.cache->getCachedTerminfo(*field, "zz", products));
          EXPECT_EQ(checks, counts->totalChecks());
        }
        before = counts->sourceReads(), checks = counts->totalChecks();
        for (bool small : {true, false}) {
          if (small ? !useSmall : !useLarge) continue;
          auto* field = declared.cache->getCachedFieldInfo(small ? "small_w" : "large_w");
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
          auto& field = *declared.cache->getCachedFieldInfo("large_w");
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
    auto* field = demand.getCachedFieldInfo("large_w");
    auto key = corpus.large[80].name;
    auto* term = demand.getCachedTerminfo(*field, key, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
    ASSERT_NE(nullptr, term);
    EXPECT_EQ(64 * segments, term->termStats.docFreq);
    ASSERT_EQ(3u, trace.waves.size());
    EXPECT_EQ((size_t)segments, trace.waves[1].slots.size());
    EXPECT_EQ((size_t)segments * 2, trace.waves[2].slots.size());
  }
}

struct ExactParts {
  field_parts::Slice block;
  field_parts::Slice docs;
};

ExactParts exactParts(IndexReader& direct, size_t segment, std::string_view field, std::string_view key) {
  auto& postings = direct.segments()[segment].postingsReader();
  const auto& record = *postings.fieldInfo(field);
  MemPool pool;
  TermsEnum cursor(pool, postings, record);
  if (!cursor.seek(key)) throw std::logic_error("fixture term missing");
  TermsEnum::PostingsFacts facts;
  cursor.postingsFacts(facts);
  return {cursor.blockPart(cursor.routeBlock(key)).slice, facts.docs};
}

uint64_t chargedChunks(field_parts::Slice slice) {
  return (slice.end().offset() + kReadViewSlack - 1) / CHUNK - slice.location.offset() / CHUNK + 1;
}

bool separateChunks(field_parts::Slice a, field_parts::Slice b) {
  return a.location.filenum() != b.location.filenum() ||
      a.location.offset() / CHUNK + chargedChunks(a) <= b.location.offset() / CHUNK ||
      b.location.offset() / CHUNK + chargedChunks(b) <= a.location.offset() / CHUNK;
}

TEST_P(TermReadResolverTest, StatisticsReleaseResidentAndColdDictionaryBytes) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirNode node;
  for (int segments : {1, 10}) {
    Corpus corpus(segments);
    IndexReader direct(*corpus.ram, corpus.snapshot);
    auto counts = counters();
    StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    for (bool small : {true, false}) {
      auto name = small ? "small_w" : "large_w";
      const auto& key = (small ? corpus.small : corpus.large)[80].name;
      for (int warm : {0, 1, 2}) {
        SCOPED_TRACE(std::format("segments={} field={} warm={}", segments, name, warm));
        counts->discardUnpinned();
        auto req = localReq(node.getSearchEngine());
        {
          auto scope = req->makeReadScope();
          ReadFrameBinding binding(ReadFrame::independent(&scope));
          auto& first = reader.segments().front().postingsReader();
          auto& norms = *first.fieldInfo(small ? "large_w" : "small_w");
          scope.pin(first.core().part(norms.normsValues(first.maxDoc()), PartKind::NORMS).whole());
          auto before = req->readPinnedBytes();
          ASSERT_GT(before, 0u);
          if (warm) {
            OperationReadScope prefetch;
            for (int i = 0; i < segments; ++i) {
              if (warm == 1 && i % 2) continue;
              auto& postings = reader.segments()[i].postingsReader();
              auto& core = postings.core();
              auto& record = *postings.fieldInfo(name);
              prefetch.scope.pin(core.part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
              prefetch.scope.pin(core.part(record.termTrie(), PartKind::TERM_TRIE).whole());
              if (warm == 2 || segments > 1) {
                prefetch.scope.pin(core.part(exactParts(direct, i, name, key).block, PartKind::TERM_BLOCKS).whole());
              }
            }
          }
          auto rounds = counts->readCounts().rounds;
          MemPool pool;
          TermFactsCache cache(pool, reader);
          auto& field = *cache.getCachedFieldInfo(name);
          auto* term = cache.getCachedTerminfo(field, key, TERM_STATS);
          ASSERT_NE(nullptr, term);
          EXPECT_EQ(64 * segments, term->termStats.docFreq);
          EXPECT_EQ(before, req->readPinnedBytes());
          if (warm == 2) {
            EXPECT_EQ(rounds, counts->readCounts().rounds);
          }
          EXPECT_GT(counts->discardUnpinned(), 0u);
          auto block = first.core().part(exactParts(direct, 0, name, key).block, PartKind::TERM_BLOCKS).whole();
          EXPECT_FALSE(scope.tryPin(block));
          DocsOnlyEnum docs(*term->statsState(0));
          int32_t maxTf = 0;
          EXPECT_GT(docs.visitTermImpactFrontier([&](int32_t tf, int32_t) { maxTf = std::max(maxTf, tf); }), 0);
          EXPECT_EQ(3, maxTf);
          TermFactsCache again(pool, reader);
          auto& againField = *again.getCachedFieldInfo(name);
          auto* reread = again.getCachedTerminfo(againField, key, TERM_STATS);
          ASSERT_NE(nullptr, reread);
          EXPECT_EQ(term->termStats.docFreq, reread->termStats.docFreq);
          EXPECT_EQ(before, req->readPinnedBytes());
        }
        EXPECT_EQ(0u, req->readPinnedBytes());
      }
    }
  }
}

TEST_P(TermReadResolverTest, StatisticsAcrossTenSegmentsUnderTwoChunks) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(10);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  auto counts = counters();
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  LuxirNode node;
  for (bool small : {true, false}) {
    auto name = small ? "small_w" : "large_w";
    auto& terms = small ? corpus.small : corpus.large;
    auto fits = [&](const RawTermSpec& term) {
      auto block = exactParts(direct, 0, name, term.name).block;
      return chargedChunks(block) <= 2;
    };
    auto key = std::ranges::find_if(terms, fits);
    ASSERT_NE(terms.end(), key);
    counts->discardUnpinned();
    Trace trace(reader, *sources);
    auto req = localReq(node.getSearchEngine());
    req->setReadPinLimit(2 * CHUNK);
    auto scope = req->makeReadScope();
    ReadFrameBinding binding(ReadFrame::independent(&scope));
    MemPool pool;
    TermFactsCache cache(pool, reader);
    auto& field = *cache.getCachedFieldInfo(name);
    auto* term = cache.getCachedTerminfo(field, key->name, TERM_STATS);
    ASSERT_NE(nullptr, term);
    EXPECT_EQ(640, term->termStats.docFreq);
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_LE(req->readPinnedPeak(), 2 * CHUNK);
    EXPECT_GT(trace.waves.size(), 2u);
    EXPECT_TRUE(std::ranges::all_of(trace.waves, [](const auto& wave) { return wave.settled == 1; }));

    counts->discardUnpinned();
    auto tooSmall = localReq(node.getSearchEngine());
    tooSmall->setReadPinLimit(CHUNK - 1);
    auto limited = tooSmall->makeReadScope();
    ReadFrameBinding limitedBinding(ReadFrame::independent(&limited));
    TermFactsCache limitedFacts(pool, reader);
    auto& limitedField = *limitedFacts.getCachedFieldInfo(name);
    try {
      limitedFacts.getCachedTerminfo(limitedField, key->name, TERM_STATS);
      FAIL() << "expected an indivisible dictionary part to exceed the allowance";
    } catch (const ResourceExhaustedError& error) {
      EXPECT_EQ("request_pin_limit_exceeded", error.code);
    }
    EXPECT_EQ(0u, tooSmall->readPinnedBytes());
  }
}

TEST_P(TermReadResolverTest, PairPhrasePinsOnlyTheChosenListsUnderAnIsolatedCap) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.parent = "_w";
  body.common_grams = 1500;
  body.norms = false;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder docs;
  uint32_t rng = 19;
  int matches = 0;
  for (int i = 0; i < 32768; ++i) {
    rng = 1664525u * rng + 1013904223u;
    bool forward = rng >> 31;
    matches += forward;
    docs.add(flatdoc("id", std::to_string(i), "body_w", forward ? "a b" : "b a"));
  }
  ASSERT_TRUE(helper.submit(docs.commit()).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  ASSERT_EQ(1u, cached->segments().size());
  auto run = [&](bool pairs, uint64_t cap, std::set<Logical>& data) {
    counts->discardUnpinned();
    counts->observeChecks([&](std::string_view file, ReadExtent extent, PartKind kind) {
      if (kind == PartKind::DOCS || kind == PartKind::POSITIONS)
        data.emplace(file, kind, extent.offset(), extent.length());
    });
    auto reset = scope_guard([&] { counts->observeChecks({}); });
    auto req = localReq(helper.getSearchEngine());
    req->reader = cached;
    if (!pairs) req->rawRequest().flags = req->rawRequest().flags_set = RequestFlags::DISABLE_COMMON_GRAMS;
    req->setReadPinLimit(cap);
    req->topDocs().limit(0).countLimit().rawQuery() = qb::phraseWords(req->mr, "body_w", {"a", "b"});
    req->execute(-2);
    EXPECT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(matches, req->getMatchCount());
    return req->readPinnedPeak();
  };
  std::set<Logical> words, pairs, capped;
  auto wordPeak = run(false, 0, words);
  auto pairPeak = run(true, 0, pairs);
  ASSERT_EQ(1u, pairs.size());
  EXPECT_EQ(PartKind::DOCS, std::get<1>(*pairs.begin()));
  EXPECT_FALSE(words.contains(*pairs.begin()));
  std::set<Chunk> chunks;
  for (const auto* source : {&words, &pairs}) for (const auto& [file, kind, off, size] : *source) {
    for (auto chunk = off / CHUNK; chunk <= (off + size + kReadViewSlack - 1) / CHUNK; ++chunk)
      chunks.emplace(file, chunk * CHUNK);
  }
  uint64_t cap = std::max(wordPeak, pairPeak) + 1;
  ASSERT_LT(cap, chunks.size() * CHUNK);
  EXPECT_LE(run(true, cap, capped), cap);
  EXPECT_EQ(pairs, capped);
}

TEST_P(TermReadResolverTest, ChosenListsOfAPhraseShareTheFirstMiss) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.parent = "_w";
  body.common_grams = 1500;
  schema.set(helper.collection());
  CollectionHelper::UpdateBuilder docs;
  std::minstd_rand rng(7);
  for (int i = 0; i < 32768; ++i) docs.add(flatdoc("id", std::to_string(i), "body_w", rng() % 3 ? "a b c" : "b c a b"));
  ASSERT_TRUE(helper.submit(docs.commit()).success);
  auto writer = helper.getIndexWriter();
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(std::shared_ptr<Directory>(writer, &writer->dir));
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  auto cached = std::make_shared<IndexReader>(dir, snapshot);
  auto& segment = cached->segments()[0];
  {
    TestReadScope scope;
    MemPool pool;
    auto& postings = segment.postingsReader();
    TermsEnum words(pool, postings, *postings.fieldInfo("body_w"));
    for (auto word : {"a", "b", "c"}) ASSERT_TRUE(words.seek(word));
    auto pairs = cached->field("body_w__cgram_");
    TermsEnum grams(pool, postings, *pairs.at(segment));
    char bytes[PackedTerm::MAX_BYTES];
    ASSERT_TRUE(grams.seek((std::string_view)field_parts::CommonGrams::key(bytes, "a", "b")));
    ASSERT_TRUE(grams.seek((std::string_view)field_parts::CommonGrams::key(bytes, "b", "c")));
  }
  auto req = localReq(helper.getSearchEngine());
  req->reader = cached;
  req->topDocs().limit(10).fields({"id"}).rawQuery() = qb::phraseWords(req->mr, "body_w", {"a", "b", "c"});
  Trace trace(*cached, *sources);
  req->execute(-2);
  ASSERT_TRUE(req->ok()) << req->errorMsg();
  EXPECT_EQ(10u, std::get<api::ColStr>(req->docList()->columns.at("id").kind).v.size());
  // With the dictionaries resident, the docs and positions of both pairs and the norms are one round.
  EXPECT_EQ(1u, trace.waves.size());
}

TEST_P(TermReadResolverTest, RepeatedPairPlanningChargesScratchAndPollsWork) {
  CollectionHelper helper;
  SchemaBuilder schema;
  auto& body = schema.field("body_w");
  body.parent = "_w";
  body.common_grams = 1500;
  schema.set(helper.collection());
  auto writer = helper.getIndexWriter();
  writer->setAutomaticMerges(false);
  for (auto id : {"one", "two", "three"})
    ASSERT_TRUE(helper.index(flatdoc("id", id, "body_w", "a a a"), UpdateMessage::COMMIT).success);
  auto snapshot = *writer->snapshots.snapshot();
  snapshot.openCores.clear();
  auto counts = counters();
  StrictDirectory dir(std::shared_ptr<Directory>(writer, &writer->dir), counts, StrictWholeFiles::DENY);
  IndexReader cached(dir, snapshot);
  std::vector<std::string_view> words(8192, "a");
  std::vector<int32_t> positions(words.size());
  std::iota(positions.begin(), positions.end(), 0);
  for (int mode : {0, 1, 2}) {
    SCOPED_TRACE(mode);
    counts->discardUnpinned();
    TestReadScope scope;
    SkipStatsScope stats;
    MemPool pool;
    google::protobuf::Arena arena;
    RequestMemTracker tracker(mode == 1 ? 32768 : 0);
    std::optional<TermFactsCache> facts;
    Query::PlanningContext planning(pool, cached, {}, nullptr, {}, nullptr, &tracker);
    planning.sharedTermFacts = &facts;
    if (mode == 2) planning.termReadCheckpoint = {&tracker, [](void* state) {
      if (((RequestMemTracker*)state)->bytes() > 128 * 1024u)
        throw RequestInterrupted(RequestControl::StopReason::EXTERNAL_STOP);
    }};
    auto* context = Query::Context::create(&arena, planning);
    PhraseQuery phrase("body_w", words, positions);
    if (mode == 1) EXPECT_THROW(context->createRootWeight(phrase, 0), ResourceExhaustedError);
    else if (mode == 2) EXPECT_THROW(context->createRootWeight(phrase, 0), RequestInterrupted);
    else {
      ASSERT_NE(nullptr, context->createRootWeight(phrase, 0));
      // One word key and one pair key per segment, even when the blocks are resident.
      EXPECT_EQ(2 * cached.segments().size(), SkipStats::termDictionarySeeks);
      EXPECT_GT(tracker.peak(), 128 * 1024u);
    }
    facts.reset();
    EXPECT_EQ(0u, tracker.bytes());
  }
}

TEST_P(TermReadResolverTest, TightLookupCompletesDictionariesBeforeKeepingDocs) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(2);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto record = direct.segments().front().postingsReader().fieldInfo("large_w");
  auto term = std::ranges::find_if(corpus.large, [&](const auto& spec) {
    auto parts = exactParts(direct, 0, "large_w", spec.name);
    return chargedChunks(parts.docs) == 1 && chargedChunks(parts.block) == 2 &&
        separateChunks(parts.block, record->termTrie()) && separateChunks(parts.block, record->termBlockOffsets()) &&
        separateChunks(parts.block, parts.docs);
  });
  ASSERT_NE(corpus.large.end(), term);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  LuxirNode node;
  for (size_t warm : {0u, 1u}) for (int mode : {0, 1, 2, 3}) {
    bool residentDocs = mode & 1;
    bool failProjection = mode & 2;
    SCOPED_TRACE(std::format("warm={}, resident docs={}, failed projection={}", warm, residentDocs, failProjection));
    counts->discardUnpinned();
    {
      OperationReadScope preload;
      for (size_t i : {0u, 1u}) {
        auto& postings = reader.segments()[i].postingsReader();
        auto& core = postings.core();
        auto* field = postings.fieldInfo("large_w");
        preload.scope.pin(core.part(field->termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
        preload.scope.pin(core.part(field->termTrie(), PartKind::TERM_TRIE).whole());
        if (i != warm) continue;
        auto parts = exactParts(direct, i, "large_w", term->name);
        preload.scope.pin(core.part(parts.block, PartKind::TERM_BLOCKS).whole());
        if (residentDocs) preload.scope.pin(core.part(parts.docs, PartKind::DOCS).whole());
      }
    }
    auto req = localReq(node.getSearchEngine());
    req->setReadPinLimit(2 * CHUNK);
    auto scope = req->makeReadScope();
    ReadFrameBinding binding(ReadFrame::independent(&scope));
    Trace trace(reader, *sources);
    MemPool pool;
    size_t projections = 0;
    auto project = [&](const TermReadBatch::Demand& initiating) {
      TermFactsCache* caches[] = {&initiating.cache};
      TermReadResolver::resolveDeclared(scope, caches, {}, &initiating);
      ++projections;
      ASSERT_NE(nullptr, initiating.term);
      EXPECT_TRUE(initiating.term->unresolved);
      EXPECT_EQ(0u, req->readPinnedBytes());
    };
    TermReadBatch batch;
    if (failProjection) {
      auto cold = 1 - warm;
      auto block = exactParts(direct, cold, "large_w", term->name).block;
      auto& core = reader.segments()[cold].segmentCore();
      auto name = Postings::getIndexFileName(core.segmentName(), block.location.filenum());
      auto& source = *sources->sources.at(name);
      source.failOnce = true;
      source.failureAt = block.location.offset();
      batch.owner = &project;
      batch.onMiss = [](void* owner, const TermReadBatch::Demand& initiating) {
        (*static_cast<decltype(project)*>(owner))(initiating);
      };
    }
    TermFactsCache cache(pool, reader, false, nullptr, {}, &batch);
    auto& field = *cache.getCachedFieldInfo("large_w");
    auto* facts = cache.getCachedTerminfo(field, term->name, TERM_DOCS);
    ASSERT_NE(nullptr, facts);
    EXPECT_EQ(failProjection ? 1u : 0u, projections);
    EXPECT_EQ(128, facts->termStats.docFreq);
    EXPECT_EQ(2 * CHUNK, req->readPinnedBytes());
    for (auto& segment : reader.segments()) {
      auto* docs = facts->useDocsEnum<DocsEnumTier::DOCS>(pool, segment);
      ASSERT_NE(nullptr, docs);
      EXPECT_EQ(0, docs->nextDoc());
    }
  }
}

TEST_P(TermReadResolverTest, RepeatedWordStreamsReserveOnlyDistinctTargets) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(1);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader cached(dir, corpus.snapshot), direct(*corpus.ram, corpus.snapshot);
  TestReadScope scope;
  MemPool pool;
  google::protobuf::Arena arena;
  RequestMemTracker tracker(1024 * 1024);
  std::optional<TermFactsCache> facts;
  Query::PlanningContext planning(pool, cached, {}, nullptr, {}, nullptr, &tracker);
  planning.sharedTermFacts = &facts;
  auto& cache = planning.useSharedTermFacts();
  auto* field = cache.getCachedFieldInfo("large_w");
  ASSERT_NE(nullptr, field);
  auto keys = std::span(corpus.large).subspan(80, 5);
  for (const auto& key : keys) ASSERT_NE(nullptr, cache.getCachedTerminfo(*field, key.name, TERM_STATS));
  auto docs = exactParts(direct, 0, "large_w", keys.front().name).docs;
  ASSERT_FALSE(currentReadScope()->tryPin(cached.segments()[0].segmentCore().part(docs, PartKind::DOCS).whole()));
  std::vector<std::string_view> words(8192);
  for (size_t i = 0; i < words.size(); ++i) words[i] = keys[i % keys.size()].name;
  std::vector<int32_t> positions(words.size());
  std::iota(positions.begin(), positions.end(), 0);
  PhraseQuery phrase("large_w", words, positions);
  auto* context = Query::Context::create(&arena, planning);
  ASSERT_NE(nullptr, context->createRootWeight(phrase, 0));
  for (const auto& key : keys)
    EXPECT_EQ(TERM_STATS | TERM_DOCS | TERM_POSITIONS, field->termInfos.at(key.name).available(0));
}

TEST_P(TermReadResolverTest, OneBlockProvidesTwoTermsAndAnAliasAfterEviction) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(1);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  auto first = corpus.large[80].name;
  auto second = corpus.large[81].name;
  auto part = exactParts(direct, 0, "large_w", first).block;
  ASSERT_EQ(part.location, exactParts(direct, 0, "large_w", second).block.location);
  TestReadScope scope;
  Trace trace(reader, *sources);
  MemPool pool;
  TermFactsCache original(pool, reader), alias(pool, reader);
  auto& a = original.declareTerm("large_w", first, TERM_STATS);
  auto& b = original.declareTerm("large_w", second, TERM_STATS);
  auto& c = alias.declareTerm("large_w", first, TERM_STATS);
  TermFactsCache* caches[] = {&original, &alias};
  TermReadResolver::resolveDeclared(*currentReadScope(), caches);
  ASSERT_EQ(2u, trace.waves.size());
  EXPECT_EQ(1u, trace.waves.back().slots.size());
  EXPECT_EQ(3u, trace.waves.back().recipients.size());
  EXPECT_EQ(1u, trace.waves.back().decoded);
  EXPECT_GT(counts->discardUnpinned(), 0u);
  auto& core = reader.segments().front().segmentCore();
  EXPECT_FALSE(currentReadScope()->tryPin(core.part(part, PartKind::TERM_BLOCKS).whole()));
  for (const auto* term : {&a, &b, &c}) {
    ASSERT_NE(nullptr, term->statsState(0));
    EXPECT_EQ(64, term->termStats.docFreq);
    DocsOnlyEnum docs(*term->statsState(0));
    int32_t maxTf = 0;
    EXPECT_GT(docs.visitTermImpactFrontier([&](int32_t tf, int32_t) { maxTf = std::max(maxTf, tf); }), 0);
    EXPECT_EQ(3, maxTf);
  }
}

TEST_P(TermReadResolverTest, TwoChunksAdmitTenDictionariesWithoutRepeatedFetches) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  if (!GetParam()) GTEST_SKIP() << "physical admission needs native chunk geometry";
  Corpus corpus(10);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto record = direct.segments().front().postingsReader().fieldInfo("large_w");
  ASSERT_EQ(1u, chargedChunks(record->termTrie()));
  ASSERT_EQ(record->termTrie().location.offset() / CHUNK, record->termBlockOffsets().location.offset() / CHUNK);
  auto term = std::ranges::find_if(corpus.large, [&](const auto& spec) {
    auto block = exactParts(direct, 0, "large_w", spec.name).block;
    return chargedChunks(block) == 2 && separateChunks(block, record->termTrie());
  });
  ASSERT_NE(corpus.large.end(), term);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  LuxirNode node;
  for (bool evict : {false, true}) {
    SCOPED_TRACE(evict);
    counts->discardUnpinned();
    auto req = localReq(node.getSearchEngine());
    req->setReadPinLimit(2 * CHUNK);
    auto scope = req->makeReadScope();
    ReadFrameBinding binding(ReadFrame::independent(&scope));
    Trace trace(reader, *sources, evict ? counts.get() : nullptr);
    MemPool pool;
    TermFactsCache cache(pool, reader);
    auto& field = *cache.getCachedFieldInfo("large_w");
    auto* facts = cache.getCachedTerminfo(field, term->name, TERM_STATS);
    ASSERT_NE(nullptr, facts);
    EXPECT_EQ(640, facts->termStats.docFreq);
    EXPECT_EQ(0u, req->readPinnedBytes());
    EXPECT_EQ(15u, trace.waves.size());
    std::set<Chunk> fetched;
    size_t slots = 0;
    for (const auto& wave : trace.waves) {
      EXPECT_EQ(0u, wave.failed);
      EXPECT_FALSE(wave.fetched.empty());
      slots += wave.slots.size();
      for (const auto& chunk : wave.fetched) EXPECT_TRUE(fetched.insert(chunk).second);
    }
    EXPECT_EQ(30u, slots);
    EXPECT_EQ(30u, fetched.size());
  }
}

// Under a pin limit a scanned dictionary fetched beside an exact term's
// routing waits for the term's blocks, and is then held as a dictionary.
TEST_P(TermReadResolverTest, BoundedWaveDefersADeclaredDictionary) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  Corpus corpus(2);
  auto counts = counters();
  auto sources = std::make_shared<TrackedSources>(corpus.ram);
  StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  LuxirNode node;
  auto req = localReq(node.getSearchEngine());
  req->setReadPinLimit(256 * CHUNK);
  auto scope = req->makeReadScope();
  ReadFrameBinding binding(ReadFrame::independent(&scope));
  // Whole dictionary blocks asked per sealed wave.
  std::vector<size_t> asked;
  auto observe = [&](const Event& event) {
    if (event.phase != Event::Phase::SEALED) return;
    asked.push_back(std::ranges::count_if(event.frontier, [](const auto& entry) {
      return entry.range.kind() == PartKind::TERM_BLOCKS && !entry.transient;
    }));
  };
  TermReadResolver::Observer observer(observe);
  auto* old = TermReadResolver::setObserverForTests(&observer);
  auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
  MemPool pool;
  TermFactsCache cache(pool, reader);
  auto& term = cache.declareTerm("large_w", corpus.large[80].name, TERM_STATS);
  auto& field = cache.declareField("small_w", TERM_DICTIONARY);
  TermFactsCache* caches[] = {&cache};
  TermReadResolver::resolveDeclared(scope, caches);
  EXPECT_EQ(64 * 2, term.termStats.docFreq);
  // Fetched beside the routing data, then asked again behind the term's blocks.
  ASSERT_GE(asked.size(), 2u);
  EXPECT_EQ(2u, asked[0]);
  EXPECT_EQ(2u, asked[1]);
  EXPECT_TRUE(field.cold->requestedReady);
  EXPECT_TRUE(field.cold->normsReady.empty());
  ASSERT_EQ(2u, field.cold->dictionaryReady.size());
  for (auto ready : field.cold->dictionaryReady) EXPECT_EQ(7, ready);
  EXPECT_GT(counts->discardUnpinned(), 0u);
  for (auto& segment : reader.segments()) {
    auto& postings = segment.postingsReader();
    auto* record = postings.fieldInfo("small_w");
    auto blocks = postings.core().part(record->terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole();
    EXPECT_TRUE(scope.tryPin(blocks));
  }
}

TEST_P(TermReadResolverTest, InterruptedDictionaryWaveReleasesUnpublishedPins) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  for (bool retry : {false, true}) {
    SCOPED_TRACE(retry);
    Corpus corpus(3, 192, false, false, false, retry ? 64 : 170);
    IndexReader direct(*corpus.ram, corpus.snapshot);
    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    counts->discardUnpinned();
    LuxirNode node;
    auto req = localReq(node.getSearchEngine());
    req->setReadPinLimit(2 * CHUNK);
    std::stop_source stop;
    req->control.setStopToken(stop.get_token());
    Declarations declared(reader);
    auto* record = direct.segments().front().postingsReader().fieldInfo("large_w");
    auto key = corpus.large[80].name;
    if (retry) {
      auto term = std::ranges::find_if(corpus.large, [&](const auto& spec) {
        auto block = exactParts(direct, 0, "large_w", spec.name).block;
        return chargedChunks(block) == 1 && separateChunks(block, record->termTrie()) &&
            separateChunks(block, record->termBlockOffsets());
      });
      ASSERT_NE(corpus.large.end(), term);
      key = term->name;
      OperationReadScope preload;
      for (auto& segment : reader.segments()) {
        auto& postings = segment.postingsReader();
        auto& core = postings.core();
        auto* field = postings.fieldInfo("large_w");
        preload.scope.pin(core.part(field->termBlockOffsets(), PartKind::TERM_OFFSETS).whole());
        preload.scope.pin(core.part(field->termTrie(), PartKind::TERM_TRIE).whole());
      }
    }
    declared.reads.term(declared.planning, "large_w", key, TERM_STATS);
    std::atomic<bool> waiting = false;
    auto future = std::async(std::launch::async, [&] {
      auto scope = req->makeReadScope();
      ReadFrameBinding binding({&scope, &req->control});
      if (retry) {
        auto& postings = reader.segments().front().postingsReader();
        auto& field = *postings.fieldInfo("small_w");
        scope.pin(postings.core().part(field.normsValues(postings.maxDoc()), PartKind::NORMS).whole());
        EXPECT_EQ(CHUNK, req->readPinnedBytes());
      }
      auto baseline = req->readPinnedBytes();
      auto waitProbe = onOutcomeRegistration(waiting);
      cache::FetchOutcome::waitProbeForTests = &waitProbe;
      auto unprobe = scope_guard([] { cache::FetchOutcome::waitProbeForTests = nullptr; });
      size_t sealed = 0, settled = 0;
      auto observe = [&](const Event& event) {
        if (event.phase == Event::Phase::SEALED) {
          if (++sealed == (retry ? 2u : 1u)) {
            waiting = false;
            *sources->gated = true;
          }
        } else {
          ++settled;
          ASSERT_TRUE(retry);
          EXPECT_TRUE(std::ranges::all_of(event.frontier, [](const auto& entry) {
            return entry.range.kind() == PartKind::TERM_BLOCKS;
          }));
          EXPECT_TRUE(std::ranges::any_of(event.results, [](const auto& result) { return result.error != nullptr; }));
          counts->discardUnpinned();
        }
      };
      TermReadResolver::Observer observer(observe);
      auto* old = TermReadResolver::setObserverForTests(&observer);
      auto restore = scope_guard([&] { TermReadResolver::setObserverForTests(old); });
      EXPECT_THROW(declared.resolve(scope), RequestInterrupted);
      EXPECT_EQ(retry ? 2u : 1u, sealed);
      EXPECT_EQ(retry ? 1u : 0u, settled);
      EXPECT_EQ(baseline, req->readPinnedBytes());
      const auto& term = declared.cache->getCachedFieldInfo("large_w")->termInfos.at(key);
      EXPECT_EQ(0, term.termStats.docFreq);
      EXPECT_TRUE(term.unresolved);
      int published = 0;
      for (size_t i = 0; i < 3; ++i) published += term.statsState(i) != nullptr;
      EXPECT_EQ(retry ? 1 : 0, published);
    });
    auto drain = scope_guard([&] {
      stop.request_stop();
      for (const auto& [name, file] : sources->sources) {
        file->gate.setEnqueueLimit(0);
        for (auto ticket : file->gate.pending()) file->gate.complete(ticket);
      }
      if (future.valid()) future.wait();
    });
    ASSERT_TRUE(waitForCache([&] {
      return *sources->gated && waiting.load() && std::ranges::any_of(sources->sources, [](const auto& entry) {
        return !entry.second->gate.pending().empty();
      });
    }));
    stop.request_stop();
    ASSERT_EQ(std::future_status::ready, future.wait_for(std::chrono::seconds(5)));
    future.get();
    EXPECT_EQ(0u, req->readPinnedBytes());
  }
}

TEST_P(TermReadResolverTest, BoundedMergeCannotSkipAPresentKeyAfterACollidingMiss) {
  Corpus corpus(1);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto& postings = direct.segments()[0].postingsReader();
  auto& core = postings.core();
  const auto& field = *postings.fieldInfo("large_w");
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
    if (residentBlock) currentReadScope()->pin(cachedCore.part(slice, PartKind::TERM_BLOCKS).whole());
    Trace trace(cached, *sources);
    Declarations declared(cached);
    for (auto key : {lower, miss, terms[81].name, upper}) declared.reads.term(declared.planning, "large_w", key, TERM_STATS);
    declared.resolve(*currentReadScope());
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
        EXPECT_EQ("large_w", owner.field);
        EXPECT_TRUE(owner.term);
      }
    }
    auto* facts = declared.cache->getCachedFieldInfo("large_w");
    for (auto key : {lower, miss, upper}) EXPECT_EQ(0, facts->termInfos.at(key).termStats.docFreq);
    EXPECT_EQ(64, facts->termInfos.at(terms[81].name).termStats.docFreq);
  }
}


TEST_P(TermReadResolverTest, MixedWaveRetainsStreamsAndCopiedFrontiers) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
  declared.cache->declareTerm("small_w", small, TERM_STATS | TERM_DOCS, first);
  declared.reads.term(declared.planning, "large_w", large, TERM_STATS | TERM_DOCS | TERM_POSITIONS);
  declared.resolve(*currentReadScope());
  ASSERT_EQ(3u, trace.waves.size());
  EXPECT_TRUE(std::ranges::any_of(trace.waves[1].asks, [](const auto& ask) {
    return std::get<1>(ask) == PartKind::DOCS;
  }));
  EXPECT_TRUE(std::ranges::none_of(trace.waves[1].asks, [](const auto& ask) {
    return std::get<1>(ask) == PartKind::POSITIONS;
  }));
  auto& smallField = *declared.cache->getCachedFieldInfo("small_w");
  auto& smallTerm = smallField.termInfos.at(small);
  EXPECT_EQ(TERM_STATS | TERM_DOCS, smallTerm.available(0));
  EXPECT_EQ(TERM_STATS, smallTerm.available(1));
  EXPECT_TRUE(smallTerm.cold->requestedReady);
  auto& largeField = *declared.cache->getCachedFieldInfo("large_w");
  auto& largeTerm = largeField.termInfos.at(large);
  EXPECT_GT(counts->discardUnpinned(), 0u);
  auto& segment = reader.segments()[0];
  auto& postings = segment.postingsReader();
  auto& core = postings.core();
  auto& record = *largeField.segInfos.at(0);
  OperationReadScope probe;
  auto offsets = core.part(record.termBlockOffsets(), PartKind::TERM_OFFSETS).whole();
  auto trie = core.part(record.termTrie(), PartKind::TERM_TRIE).whole();
  EXPECT_FALSE(probe.scope.tryPin(trie));
  TermsEnum cursor(declared.pool, postings, record, TermsEnum::Exact{});
  cursor.bindRouting(probe.scope.pin(offsets), probe.scope.pin(trie));
  auto block = cursor.blockPart(cursor.routeBlock(large));
  EXPECT_FALSE(probe.scope.tryPin(core.part(block.slice, PartKind::TERM_BLOCKS).whole()));
  auto smallDocs = smallTerm.foundFacts(0).docs;
  EXPECT_TRUE(probe.scope.tryPin(core.part(smallDocs, PartKind::DOCS).whole()));
  auto* positions = largeTerm.useDocsEnum<DocsEnumTier::POSITIONS>(declared.pool, segment);
  ASSERT_NE(nullptr, positions);
  EXPECT_GT(positions->visitTermImpactFrontier([](int32_t tf, int32_t) { EXPECT_GE(tf, 3); }), 0);
  auto before = counts->sourceReads();
  auto* docs = smallTerm.useDocsEnum<DocsEnumTier::DOCS>(declared.pool, reader.segments()[0]);
  ASSERT_NE(nullptr, docs);
  EXPECT_EQ(0, docs->nextDoc());
  EXPECT_EQ(before, counts->sourceReads());

  declared.cache->declareTerm("small_w", small, TERM_DOCS | TERM_POSITIONS);
  EXPECT_FALSE(smallTerm.cold->requestedReady);
  size_t waves = trace.waves.size();
  declared.resolve(*currentReadScope());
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
  TermReadResolver::resolveDeclared(*currentReadScope(), caches);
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
    *sources->gated = true;
    std::atomic<bool> stopped = false;
    auto checkpoint = TermReadResolver::Checkpoint{&stopped, [](void* context) {
      if (static_cast<std::atomic<bool>*>(context)->load()) throw RequestError("checkpoint expired");
    }};
    auto future = std::async(std::launch::async, [&] {
      TestReadScope scope;
      Trace trace(reader, *sources);
      Declarations declared(reader);
      auto key = corpus.large[80].name;
      declared.reads.term(declared.planning, "large_w", key, TERM_STATS | TERM_DOCS);
      if (cancel) {
        EXPECT_THROW(declared.resolve(*currentReadScope(), checkpoint), RequestError);
        EXPECT_EQ(1u, trace.waves.size());
        return;
      }
      declared.resolve(*currentReadScope());
      auto& field = *declared.cache->getCachedFieldInfo("large_w");
      auto& term = field.termInfos.at(key);
      EXPECT_TRUE(term.unresolved);
      EXPECT_FALSE(term.cold->requestedReady);
      EXPECT_EQ(0, term.termStats.docFreq);
      EXPECT_EQ(TERM_STATS | TERM_DOCS, term.available(1));
      EXPECT_EQ(0, term.available(0));
      auto earlier = trace.waves.size();
      *sources->gated = false;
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
  *sources->gated = true;
  auto future = std::async(std::launch::async, [&] {
    TestReadScope scope;
    Trace trace(reader, *sources);
    Declarations declared(reader);
    for (auto n : {80, 280, 480}) {
      declared.reads.term(declared.planning, "large_w", corpus.large[n].name, TERM_STATS);
    }
    declared.resolve(*currentReadScope());
    EXPECT_EQ(2u, trace.waves.size());
    auto& field = *declared.cache->getCachedFieldInfo("large_w");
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
  auto& field = *cache.getCachedFieldInfo("large_w");
  auto bad = corpus.large[80].name;
  auto good = corpus.large[280].name;
  ASSERT_TRUE(cache.getCachedTerminfo(field, bad, TERM_STATS));
  ASSERT_TRUE(cache.getCachedTerminfo(field, good, TERM_STATS));
  auto first = SegmentSet::select(declared.pool, 2, [](size_t i) { return i == 0; });
  auto second = SegmentSet::select(declared.pool, 2, [](size_t i) { return i == 1; });
  cache.declareTerm("large_w", bad, TERM_DOCS, first);
  cache.declareTerm("large_w", good, TERM_DOCS, second);
  auto& core = reader.segments()[0].postingsReader().core();
  auto prefix = Postings::getIndexFileNamePrefix(core.id(), core.epoch());
  for (auto& [file, source] : sources->sources) {
    if (file.starts_with(prefix)) source->failureAt = TrackedSources::FAIL_FILE;
  }
  Trace trace(reader, *sources);
  ASSERT_NO_THROW(declared.resolve(*currentReadScope()));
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
  SKIP_UNLESS_4K_CACHE_CHUNKS();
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
    auto& field = *cache.getCachedFieldInfo("small_w");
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

TEST_P(TermReadResolverTest, FailedSpeculativeCoverWaitsForDemand) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  for (bool demand : {false, true}) {
    Corpus corpus(1, 192, false, true);
    auto sources = std::make_shared<TrackedSources>(corpus.ram, false, true);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    IndexReader reader(dir, corpus.snapshot);
    counts->discardUnpinned();
    TestReadScope scope;
    Trace trace(reader, *sources);
    Declarations declared(reader);
    auto& postings = reader.segments().front().postingsReader();
    auto cover = postings.fieldInfo("small_w")->terms()->dictionaryBlocks();
    auto file = Postings::getIndexFileName(postings.core().segmentName(), cover.location.filenum());
    auto source = sources->sources.at(file);
    source->failOnce = true;
    source->failureAt = cover.location.offset();
    const auto& key = corpus.small.front().name; // Its block starts at the failed byte.
    declared.reads.term(declared.planning, "small_w", key, TERM_STATS);
    declared.reads.term(declared.planning, "extra_w", key, TERM_STATS);
    declared.resolve(*currentReadScope());
    ASSERT_EQ(1u, trace.waves.size());
    auto& cache = *declared.cache;
    auto& unused = *cache.getCachedFieldInfo("small_w");
    auto& good = *cache.getCachedFieldInfo("extra_w");
    EXPECT_TRUE(unused.termInfos.at(key).unresolved);
    ASSERT_FALSE(good.termInfos.at(key).unresolved);
    if (demand) {
      ASSERT_NE(nullptr, cache.getCachedTerminfo(unused, key, TERM_STATS));
      ASSERT_EQ(2u, trace.waves.size());
      ASSERT_EQ(1u, trace.waves.back().slots.size());
      EXPECT_LT(std::get<3>(trace.waves.back().slots[0].range), cover.bytes);
    }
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
    auto& field = *cache.getCachedFieldInfo("large_w");
    auto first = corpus.large[80].name;
    auto second = corpus.large[280].name;
    ASSERT_TRUE(cache.getCachedTerminfo(field, first, TERM_STATS));
    cache.declareTerm("large_w", first, FIELD_NORMS);
    cache.declareTerm("large_w", second, FIELD_NORMS);
    cache.declareField("large_w", FIELD_NORMS);
    auto& segment = reader.segments()[0];
    auto& core = segment.postingsReader().core();
    auto part = field.segInfos.at(0)->normsValues(segment.maxDoc());
    auto file = Postings::getIndexFileName(core.segmentName(), part.location.filenum());
    auto source = sources->sources.at(file);
    if (synchronous) counts->failNextRounds(1);
    else source->failureAt = part.location.offset();
    Trace trace(reader, *sources);
    ASSERT_NO_THROW(declared.resolve(*currentReadScope()));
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
  cache.declareTerm("large_w", key, TERM_DOCS, docs);
  cache.declareTerm("large_w", key, TERM_POSITIONS, positions);
  TermFactsCache* views[] = {&cache};
  TermReadResolver::resolveDeclared(*currentReadScope(), views);
  auto& field = *cache.getCachedFieldInfo("large_w");
  auto& term = field.termInfos.at(key);
  ASSERT_TRUE(term.cold->requestedReady);
  pool.reserve(2 * sizeof(uint64_t));
  pool.alloc(pool.spaceLeft() - sizeof(uint64_t));
  auto fill = tracker.ceiling() - tracker.bytes();
  tracker.charge(fill, "test", "fill heap budget");
  auto restore = scope_guard([&] { tracker.release(fill); });
  EXPECT_THROW(cache.declareTerm("large_w", key, TERM_DOCS | TERM_POSITIONS, upgrade), ResourceExhaustedError);
  EXPECT_EQ(0u, pool.spaceLeft());
  EXPECT_TRUE(term.cold->requestedReady);
  EXPECT_FALSE(term.cold->requested->covers(TERM_DOCS, upgrade));
  tracker.release(fill);
  fill = 0;
  EXPECT_EQ(&term, cache.getCachedTerminfo(field, key, TERM_DOCS, upgrade));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term.available(2));
}

TEST_P(TermReadResolverTest, PartialTermDemandChargesRetainedWordsUntilRequestEnds) {
  Corpus corpus(4);
  StrictDirectory dir(corpus.ram, counters(), StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  TestReadScope scope;
  RequestMemTracker tracker(1 << 20);
  {
    MemPool pool;
    Query::PlanningContext planning(pool, reader, {}, nullptr, {}, nullptr, &tracker);
    std::optional<TermFactsCache> cache;
    planning.sharedTermFacts = &cache;
    auto& facts = planning.useSharedTermFacts();
    auto key = corpus.large[80].name;
    auto one = [&](size_t segment) {
      return SegmentSet::select(pool, reader.segments().size(), [&](size_t i) { return i == segment; });
    };
    auto first = one(0), second = one(1), third = one(2);
    auto& term = facts.declareTerm("large_w", key, TERM_DOCS | TERM_POSITIONS, first);
    size_t before = tracker.bytes();
    facts.declareTerm("large_w", key, TERM_DOCS | TERM_POSITIONS, second);
    EXPECT_EQ(before + sizeof(uint64_t), tracker.bytes());
    EXPECT_TRUE(term.cold->requested->covers(TERM_DOCS | TERM_POSITIONS, second));
    size_t fill = tracker.ceiling() - tracker.bytes();
    tracker.charge(fill, "test", "fill request budget");
    auto release = scope_guard([&] { tracker.release(fill); });
    try {
      facts.declareTerm("large_w", key, TERM_DOCS | TERM_POSITIONS, third);
      ADD_FAILURE() << "expected the partial union to exceed the request budget";
    } catch (const ResourceExhaustedError& error) {
      EXPECT_NE(std::string_view(error.what()).find("retained term masks"), std::string_view::npos);
    }
    EXPECT_TRUE(term.cold->requested->covers(TERM_DOCS | TERM_POSITIONS, first));
    EXPECT_FALSE(term.cold->requested->covers(TERM_DOCS | TERM_POSITIONS, third));
  }
  EXPECT_EQ(0u, tracker.bytes());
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
  cache.declareTerm("large_w", corpus.large[80].name, TERM_STATS);
  TermFactsCache* input[] = {&cache};
  auto before = counts->readCounts();
  EXPECT_THROW(TermReadResolver::resolveDeclared(*currentReadScope(), input), ResourceExhaustedError);
  EXPECT_EQ(before.rounds, counts->readCounts().rounds);
  EXPECT_EQ(0u, memory.bytes());
}

TEST_P(TermReadResolverTest, DocsStayPublishedWhenQueueingPositionsTripsHeapBreaker) {
  Corpus corpus(1);
  auto counts = counters();
  StrictDirectory dir(corpus.ram, counts, StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  counts->discardUnpinned();
  RequestMemTracker memory(64 << 10);
  MemPool pool;
  TestReadScope scope;
  TermFactsCache cache(pool, reader, false, &memory);
  auto& segment = reader.segments()[0];
  auto& core = segment.segmentCore();
  auto& field = *cache.getCachedFieldInfo("large_w");
  const auto& key = corpus.large[80].name;
  auto* term = cache.getCachedTerminfo(field, key, TERM_STATS);
  ASSERT_NE(nullptr, term);
  const auto& facts = term->foundFacts(0);
  currentReadScope()->pin(core.part(facts.docs, PartKind::DOCS).whole());
  ASSERT_FALSE(currentReadScope()->tryPin(core.part(facts.positions, PartKind::POSITIONS).whole()));
  auto rest = memory.ceiling() - memory.bytes();
  memory.charge(rest, "test", "leave no space for pending positions");
  auto release = scope_guard([&] { memory.release(rest); });
  EXPECT_THROW(cache.getCachedTerminfo(field, key, TERM_DOCS | TERM_POSITIONS), ResourceExhaustedError);
  ASSERT_EQ(term, cache.getCachedTerminfo(field, key, TERM_DOCS));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term->available(0));
  auto* docs = term->useDocsEnum<DocsEnumTier::DOCS>(pool, segment);
  ASSERT_NE(nullptr, docs);
  EXPECT_EQ(0, docs->nextDoc());
}

// A term keeps three state pointers and a two-byte status per segment. Facts
// are allocated only in the segments that hold the term, whether the catalog
// or a block probe settles a miss.
TEST_P(TermReadResolverTest, TermFactsAreAllocatedOnlyWhereFound) {
  Corpus corpus(4);
  StrictDirectory dir(corpus.ram, counters(), StrictWholeFiles::DENY);
  IndexReader reader(dir, corpus.snapshot);
  RequestMemTracker memory(1 << 20);
  MemPool pool;
  TestReadScope scope;
  TermFactsCache cache(pool, reader, false, &memory);
  auto& field = *cache.getCachedFieldInfo("large_w");
  constexpr size_t perSegment = 3 * sizeof(void*) + sizeof(CachedTermInfo::SegmentStatus);
  static_assert(perSegment == 26);
  for (std::string_view absent : {std::string_view("t0080"), std::string_view("zzz")}) {
    size_t before = memory.bytes();
    EXPECT_EQ(nullptr, cache.getCachedTerminfo(field, absent, TERM_STATS));
    EXPECT_EQ(before + 4 * perSegment, memory.bytes()) << absent;
  }
  size_t before = memory.bytes();
  auto* found = cache.getCachedTerminfo(field, corpus.large[80].name, TERM_STATS);
  ASSERT_NE(nullptr, found);
  // A found term keeps its impact frontier after its dictionary block is released.
  size_t frontiers = 0;
  for (size_t i = 0; i < 4; ++i) frontiers += found->foundFacts(i).state.termImpactFrontier.len;
  EXPECT_EQ(before + 4 * (perSegment + sizeof(TermsEnum::PostingsFacts)) + frontiers, memory.bytes());
}


TEST_P(TermReadResolverTest, CorruptBlockParksOnlyItsTermsUntilDemand) {
  Corpus corpus(1);
  IndexReader direct(*corpus.ram, corpus.snapshot);
  auto& postings = direct.segments()[0].postingsReader();
  auto& core = postings.core();
  auto& field = *postings.fieldInfo("large_w");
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
  declared.reads.term(declared.planning, "large_w", bad, TERM_STATS);
  declared.reads.term(declared.planning, "large_w", good, TERM_STATS | TERM_DOCS);
  declared.resolve(*currentReadScope());
  auto& cached = *declared.cache->getCachedFieldInfo("large_w");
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
  ReadFrameBinding binding(ReadFrame::independent(&scope));
  Declarations declared(reader);
  auto key = corpus.large[80].name;
  auto& cache = declared.cache.emplace(declared.pool, reader);
  auto& field = *cache.getCachedFieldInfo("large_w");
  auto* term = cache.getCachedTerminfo(field, key, TERM_STATS);
  ASSERT_TRUE(term);
  account->limit = account->retained;
  declared.reads.term(declared.planning, "large_w", key, TERM_STATS | TERM_DOCS);
  declared.resolve(scope);
  EXPECT_FALSE(term->cold->requestedReady);
  EXPECT_EQ(TERM_STATS, term->available(0));
  EXPECT_THROW(cache.getCachedTerminfo(field, key, TERM_DOCS), ResourceExhaustedError);
  account->limit = UINT64_MAX;
  EXPECT_EQ(term, cache.getCachedTerminfo(field, key, TERM_DOCS));
  EXPECT_EQ(TERM_STATS | TERM_DOCS, term->available(0));
}

// A rare lead and two common followers that span many postings groups.
class ConjunctionCorpus {
  std::vector<std::unique_ptr<SegmentCore>> cores;
public:
  static constexpr int32_t DOCS = 1 << 18;
  static constexpr std::array<int32_t, 3> LEAD = {513, 130002, 200003};
  std::shared_ptr<RAMDir> ram = std::make_shared<RAMDir>();
  CommitSnapshot snapshot;

  // padScored keeps the scored field's cache chunks apart from everything else the request reads.
  explicit ConjunctionCorpus(int segments, bool padScored = false) {
    std::vector<RawTermSpec> specs{{"a", {}}, {"b", {}}, {"lead", {}}};
    for (int32_t doc = 0; doc < DOCS; ++doc) {
      if (doc % 4) specs[0].docs.push_back({doc, 1});
      if (doc % 4 == 1 || doc % 4 == 2) specs[1].docs.push_back({doc, 1});
    }
    for (int32_t doc : LEAD) specs[2].docs.push_back({doc, 1});
    std::string padding(2 * CHUNK, '\0');
    std::vector<SegmentCore*> pointers;
    for (int i = 0; i < segments; ++i) {
      MemPool pool;
      PostingsWriter writer(*ram, i, 1, DOCS);
      auto pad = [&] {
        if (!padScored) return;
        auto stream = writer.getOutputStream();
        stream->write(padding.data(), padding.size());
        writer.finishStream(std::move(stream));
      };
      writeRawTermField(writer, pool, "and_w", FieldType::INDEX_DOCS, specs);
      pad();
      // A scored lead: its frequencies rank the matches.
      std::vector<RawTermSpec> scored{{"lead", {}}};
      for (size_t k = 0; k < LEAD.size(); ++k) scored[0].docs.push_back({LEAD[k], (int32_t)k + 1});
      writeRawTermField(writer, pool, "scored_w", FieldType::INDEX_DOCS_FREQS | FieldType::OMIT_NORMS, scored);
      pad();
      PostingsWriter::VersionRunsWriter versions(writer);
      for (uint32_t doc = 0; doc < (uint32_t)DOCS; ++doc) versions.add(doc, (uint64_t)i * DOCS + doc + 1);
      versions.finish();
      writer.finish();
      cores.push_back(std::make_unique<SegmentCore>(*ram, i, 1));
      pointers.push_back(cores.back().get());
    }
    snapshot = rawTermSnapshot(pointers);
  }
};

// Under a pin limit that the followers' whole docs exceed, an unscored AND
// reads the lead's docs and the followers' group entries, then only the
// groups the lead lands in. With room for the whole docs it reads them whole.
TEST_P(TermReadResolverTest, PinLimitedConjunctionReadsFollowerWindows) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirNode node;
  for (int segments : {1, 3}) {
    SCOPED_TRACE(segments);
    ConjunctionCorpus corpus(segments);
    auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
    std::set<Logical> whole, first, second;
    uint64_t followerChunks = 0;
    for (auto& segment : direct->segments()) {
      TestReadScope scope;
      auto& core = segment.segmentCore();
      auto& postings = segment.postingsReader();
      MemPool pool;
      TermsEnum terms(pool, postings, *postings.fieldInfo("and_w"));
      for (auto key : {"lead", "a", "b"}) {
        ASSERT_TRUE(terms.seek(key));
        TermsEnum::PostingsFacts facts;
        terms.postingsFacts(facts);
        add(whole, core, facts.docs, PartKind::DOCS);
        if (key == std::string_view("lead")) {
          add(first, core, facts.docs, PartKind::DOCS);
          continue;
        }
        if (segment.ord == 0) followerChunks += chargedChunks(facts.docs);
        auto range = DocsGroupEntries::entryRange(facts, segment.maxDoc());
        ASSERT_TRUE(range);
        auto rows = facts.docs.subSlice(range->offset, range->length);
        add(first, core, rows, PartKind::DOCS);
        DocsGroupEntries entries(facts, segment.maxDoc(), core.slice(rows, PartKind::DOCS));
        std::span<const int32_t> targets = ConjunctionCorpus::LEAD;
        int32_t from = 0;
        while (auto landing = entries.next(targets, from)) {
          auto body = landing->group.bodyRange();
          add(second, core, facts.docs.subSlice(body.offset, body.length), PartKind::DOCS);
        }
      }
    }
    ASSERT_EQ(6u * segments, second.size());
    // Room for either window wave whole, not for one segment's followers.
    auto chunks = [](const std::set<Logical>& reads) {
      std::set<std::pair<std::string, uint64_t>> covered;
      for (const auto& [file, kind, offset, bytes] : reads) {
        for (uint64_t chunk = offset / CHUNK; chunk <= (offset + bytes + kReadViewSlack - 1) / CHUNK; ++chunk) {
          covered.emplace(file, chunk);
        }
      }
      return (uint64_t)covered.size();
    };
    const uint64_t limit = std::max(chunks(first), chunks(second)) * CHUNK;
    ASSERT_GT(followerChunks * CHUNK, limit);

    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
    auto request = [&](const std::shared_ptr<IndexReader>& reader, uint64_t pins) {
      auto req = localReq(node.getSearchEngine());
      req->reader = reader;
      if (pins) req->setReadPinLimit(pins);
      req->topDocs().limit(0).countLimit().rawQuery() = qb::boolean(req->mr, {qb::match(req->mr, "and_w", "a"),
          qb::match(req->mr, "and_w", "lead"), qb::match(req->mr, "and_w", "b")});
      return req;
    };
    auto control = request(direct, 0);
    control->execute(-2);
    ASSERT_TRUE(control->ok()) << control->errorMsg();
    ASSERT_EQ(2 * segments, control->getMatchCount());

    for (uint64_t pins : {(uint64_t)0, 2 * followerChunks * segments * CHUNK}) {
      SCOPED_TRACE(pins);
      counts->discardUnpinned();
      SkipStatsScope stats;
      Trace trace(*cached, *sources);
      auto req = request(cached, pins);
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(control->getMatchCount(), req->getMatchCount());
      EXPECT_EQ(0, SkipStats::termWindowSegments);
      ASSERT_EQ(2u, trace.waves.size());
      EXPECT_EQ(whole, trace.waves[1].asks);
      for (const auto& slot : trace.waves[1].slots) EXPECT_FALSE(slot.transient);
    }

    {
      counts->discardUnpinned();
      auto previous = std::exchange(TermReadResolver::disableWindowsForTests, true);
      auto restore = scope_guard([&] { TermReadResolver::disableWindowsForTests = previous; });
      auto req = request(cached, limit);
      req->execute(-2);
      EXPECT_FALSE(req->ok());
      EXPECT_EQ("request_pin_limit_exceeded", req->errorCode());
    }

    for (bool warm : {false, true}) {
      SCOPED_TRACE(warm);
      if (!warm) counts->discardUnpinned();
      SkipStatsScope stats;
      Trace trace(*cached, *sources);
      auto req = request(cached, limit);
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(control->getMatchCount(), req->getMatchCount());
      EXPECT_EQ(segments, SkipStats::termWindowSegments);
      EXPECT_EQ(6 * segments, SkipStats::termWindowGroups);
      EXPECT_LE(req->readPinnedPeak(), limit);
      EXPECT_EQ(0u, req->readPinnedBytes());
      // A warm repeat finds the dictionary resident and windows the same groups.
      ASSERT_EQ(warm ? 2u : 3u, trace.waves.size());
      size_t windows = trace.waves.size() - 2;
      EXPECT_EQ(first, trace.waves[windows].asks);
      EXPECT_EQ(second, trace.waves[windows + 1].asks);
      for (size_t wave : {windows, windows + 1}) {
        for (const auto& slot : trace.waves[wave].slots) EXPECT_TRUE(slot.transient);
      }
      if (warm) {
        for (const auto& wave : trace.waves) EXPECT_EQ(0u, wave.bytes);
      }
    }
  }
}


// A scored lead with term filters: under the same kind of limit the lead is
// read and bound whole while the filters are read by windows, and the ranked
// answer is the unlimited one. The bound lead stays pinned by the request even
// though the window read the same docs transiently in the same wave.
TEST_P(TermReadResolverTest, PinLimitedScoredLeadReadsFilterWindows) {
  SKIP_UNLESS_4K_CACHE_CHUNKS();
  LuxirNode node;
  for (int segments : {1, 3}) {
    SCOPED_TRACE(segments);
    ConjunctionCorpus corpus(segments, true);
    auto direct = std::make_shared<IndexReader>(*corpus.ram, corpus.snapshot);
    std::set<Logical> lead, first, second;
    std::vector<field_parts::Slice> leadDocs; // Per segment.
    uint64_t followerChunks = 0;
    for (auto& segment : direct->segments()) {
      TestReadScope scope;
      auto& core = segment.segmentCore();
      auto& postings = segment.postingsReader();
      MemPool pool;
      TermsEnum leads(pool, postings, *postings.fieldInfo("scored_w"));
      ASSERT_TRUE(leads.seek("lead"));
      TermsEnum::PostingsFacts leadFacts;
      leads.postingsFacts(leadFacts);
      ASSERT_GT(leadFacts.docs.bytes, 0u);
      add(lead, core, leadFacts.docs, PartKind::DOCS);
      leadDocs.push_back(leadFacts.docs);
      TermsEnum terms(pool, postings, *postings.fieldInfo("and_w"));
      for (auto key : {"a", "b"}) {
        ASSERT_TRUE(terms.seek(key));
        TermsEnum::PostingsFacts facts;
        terms.postingsFacts(facts);
        if (segment.ord == 0) followerChunks += chargedChunks(facts.docs);
        auto range = DocsGroupEntries::entryRange(facts, segment.maxDoc());
        ASSERT_TRUE(range);
        auto rows = facts.docs.subSlice(range->offset, range->length);
        add(first, core, rows, PartKind::DOCS);
        DocsGroupEntries entries(facts, segment.maxDoc(), core.slice(rows, PartKind::DOCS));
        std::span<const int32_t> targets = ConjunctionCorpus::LEAD;
        int32_t from = 0;
        while (auto landing = entries.next(targets, from)) {
          auto body = landing->group.bodyRange();
          add(second, core, facts.docs.subSlice(body.offset, body.length), PartKind::DOCS);
        }
      }
    }
    ASSERT_EQ(6u * segments, second.size());
    auto chunks = [](const std::set<Logical>& reads) {
      std::set<std::pair<std::string, uint64_t>> covered;
      for (const auto& [file, kind, offset, bytes] : reads) {
        for (uint64_t chunk = offset / CHUNK; chunk <= (offset + bytes + kReadViewSlack - 1) / CHUNK; ++chunk) {
          covered.emplace(file, chunk);
        }
      }
      return (uint64_t)covered.size();
    };
    // The lead stays pinned while the filters' windows are read.
    std::set<Logical> withLead = first;
    withLead.insert(lead.begin(), lead.end());
    std::set<Logical> landingsWithLead = second;
    landingsWithLead.insert(lead.begin(), lead.end());
    // One segment's window waves at a time, beside every segment's pinned lead.
    const uint64_t limit = (std::max(chunks(withLead), chunks(landingsWithLead)) / segments + chunks(lead)) * CHUNK;
    ASSERT_GT(followerChunks * CHUNK, limit);

    auto sources = std::make_shared<TrackedSources>(corpus.ram);
    auto counts = counters();
    StrictDirectory dir(sources, counts, StrictWholeFiles::DENY);
    auto cached = std::make_shared<IndexReader>(dir, corpus.snapshot);
    auto request = [&](const std::shared_ptr<IndexReader>& reader, uint64_t pins) {
      auto req = localReq(node.getSearchEngine());
      req->reader = reader;
      if (pins) req->setReadPinLimit(pins);
      auto& top = req->topDocs();
      top.limit(10).countLimit().fields({"_score_"}).getScores();
      top.rawQuery() = qb::boolean(req->mr, {qb::match(req->mr, "scored_w", "lead")}, {}, {},
          {qb::match(req->mr, "and_w", "a"), qb::match(req->mr, "and_w", "b")});
      return req;
    };
    auto scores = [](LocalReq& req) {
      const auto* docs = req.docList();
      std::vector<float> out;
      if (docs) {
        const auto& values = std::get<api::ColFloat>(docs->columns.at("_score_").kind).v;
        out.assign(values.begin(), values.end());
      }
      return out;
    };
    auto control = request(direct, 0);
    control->execute(-2);
    ASSERT_TRUE(control->ok()) << control->errorMsg();
    ASSERT_EQ(2 * segments, control->getMatchCount());
    auto expected = scores(*control);
    ASSERT_EQ((size_t)(2 * segments), expected.size());
    EXPECT_NE(expected.front(), expected.back());

    {
      counts->discardUnpinned();
      SkipStatsScope stats;
      auto req = request(cached, 0);
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(expected, scores(*req));
      EXPECT_EQ(0, SkipStats::termWindowSegments);
    }
    {
      counts->discardUnpinned();
      auto previous = std::exchange(TermReadResolver::disableWindowsForTests, true);
      auto restore = scope_guard([&] { TermReadResolver::disableWindowsForTests = previous; });
      auto req = request(cached, limit);
      req->execute(-2);
      EXPECT_FALSE(req->ok());
      EXPECT_EQ("request_pin_limit_exceeded", req->errorCode());
    }
    for (bool warm : {false, true}) {
      SCOPED_TRACE(warm);
      if (!warm) counts->discardUnpinned();
      SkipStatsScope stats;
      Trace trace(*cached, *sources);
      auto req = request(cached, limit);
      req->execute(-2);
      ASSERT_TRUE(req->ok()) << req->errorMsg();
      EXPECT_EQ(control->getMatchCount(), req->getMatchCount());
      EXPECT_EQ(expected, scores(*req));
      EXPECT_EQ(segments, SkipStats::termWindowSegments);
      EXPECT_EQ(6 * segments, SkipStats::termWindowGroups);
      EXPECT_LE(req->readPinnedPeak(), limit);
      std::set<Logical> asked;
      for (const auto& wave : trace.waves) {
        for (const auto& ask : wave.asks) {
          if (std::get<1>(ask) == PartKind::DOCS) asked.insert(ask);
        }
      }
      std::set<Logical> windowed = withLead;
      windowed.insert(second.begin(), second.end());
      if (warm) {
        for (const auto& wave : trace.waves) EXPECT_EQ(0u, wave.bytes);
      } else {
        EXPECT_EQ(windowed, asked);
      }
    }
    // The scorer iterates the bound lead docs: while the request lives they
    // are pinned and survive eviction of everything unpinned.
    counts->discardUnpinned();
    auto req = request(cached, limit);
    req->execute(-2);
    ASSERT_TRUE(req->ok()) << req->errorMsg();
    EXPECT_EQ(expected, scores(*req));
    counts->discardUnpinned();
    for (auto& segment : cached->segments()) {
      SCOPED_TRACE(segment.ord);
      auto range = segment.segmentCore().part(leadDocs[(size_t)segment.ord], PartKind::DOCS).whole();
      std::optional<ReadView> held;
      try {
        held = req->readScope.tryPin(range);
      } catch (const std::exception&) {
      }
      EXPECT_TRUE(held.has_value());
    }
  }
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
  auto& field = *postings.fieldInfo("large_w");
  auto trie = postings.core().part(field.termTrie(), PartKind::TERM_TRIE).whole();
  {
    TestReadScope scope;
    postings.core().slice(field.termBlockOffsets(), PartKind::TERM_OFFSETS);
    currentReadScope()->pin(trie);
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
  ReadFrameBinding binding(ReadFrame::independent(&scope));
  Declarations declared(reader);
  auto key = corpus.large[80].name;
  declared.reads.term(declared.planning, "large_w", key, TERM_STATS);
  declared.resolve(scope);
  auto& fieldInfo = *declared.cache->getCachedFieldInfo("large_w");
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
