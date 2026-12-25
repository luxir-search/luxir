// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include <barrier>
#include <set>
#include "luxir/reader/FieldMetadataMemory.h"
#include "luxir/reader/StoredFieldsReader.h"
#include "luxir/reader/TestOverlayAuxReader.h"
#include "luxir/index/LiveDocsWriter.h"
#include "luxir/search/IndexReader.h"
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/OperationReadScope.h"
#include "test/CacheTestUtils.h"
#include "test/ReadSources.h"
#include "test/StrictStorage.h"
#include "luxir/store/FSDirectory.h"
#include "test/ReferenceCacheCore.h"
#include "test/RowSpaceFixture.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
const uint64_t CHUNK = minCacheChunk();

class Allocations final : public AllocationAccount {
public:
  bool tryReserve(uint64_t) noexcept override { return true; }
  void release(uint64_t) noexcept override {}
};
class RequestPins final : public PinAccount {
public:
  std::atomic<uint64_t> bytes = 0;
  void charge(uint64_t n) override { bytes += n; }
  void release(uint64_t n) noexcept override { bytes -= n; }
};

struct Bundle {
  uint64_t id;
  CatalogRange catalog;
  std::vector<FileDescriptor> files;
  std::vector<api::FileDescriptor> inventory; // Borrows the names owned by files.
  api::SegmentInfo info() const {
    api::SegmentInfo result;
    result.seg_id = id;
    result.creator_epoch = 1;
    result.max_doc = 3;
    result.catalog = {catalog.offset, catalog.length, catalog.xxh3.value()};
    result.files = inventory;
    return result;
  }
};

Bundle writeBundle(Directory& dir, uint64_t id, bool spill = false, bool invalid = false) {
  PostingsWriter writer(dir, id, 1, 3);
  auto padding = [&](size_t bytes = CHUNK) {
    auto out = writer.getOutputStream();
    out->writeBytes(std::string(bytes, 'x'));
    writer.finishStream(std::move(out));
  };
  if (spill) padding(PostingsWriter::RAM_SPILL_BYTES + CHUNK);
  // Separate resources from headers and each other so physical chunk overlap cannot hide a borrowed pin.
  padding();
  PostingsWriter::VersionRunsWriter versions(writer);
  versions.add(0, 11); versions.add(1, 27); versions.add(2, 14); versions.finish();
  auto mono = [&](std::initializer_list<int64_t> values) {
    padding();
    return RowSpaceFixture::mono(writer, std::span(values.begin(), values.size()));
  };
  OwnershipDescriptor parent{mono({2, 2, invalid ? 5 : 4}), mono({0, 0, 2, 2})};
  writer.finishSpace(writer.addSpace("items"), 4, parent);
  OwnershipDescriptor child{mono({1, 1, 2, 2}), mono({0, 2})};
  writer.finishSpace(writer.addSpace("items.deep"), 2, child);
  padding();
  Bundle result{id, {}, {}, {}};
  if (!writer.finish(nullptr, &result.files)) throw std::runtime_error("empty test segment");
  result.catalog = writer.catalogRange();
  for (const auto& file : result.files) result.inventory.push_back({file.name, file.size, file.xxh3});
  return result;
}

std::string dictionaryBytes() {
  std::string bytes;
  for (int i = 0; i < 512; ++i) bytes += std::format("record {}: stored dictionary content for persistent readers\n", i);
  return bytes;
}

Bundle writeMetadataBundle(Directory& dir) {
  PostingsWriter writer(dir, 1, 1, 3);
  auto padding = [&] {
    auto out = writer.getOutputStream();
    out->writeBytes(std::string(CHUNK, 'x'));
    writer.finishStream(std::move(out));
  };
  padding();
  auto out = writer.getOutputStream();
  IntColWriter numbers(*out, true);
  for (auto value : {4, 11, 29}) numbers.addInt64(value);
  auto written = numbers.finish(writer, std::move(out));
  auto& field = writer.addField(SpaceOrdinal::ROOT, "number");
  field.header.type = FieldType::INT;
  field.header.flags = FieldType::COLUMN_STORED;
  field.setColumn(WrittenColumn{written.column, 3, {3, {}}, {}, {}, written.bounds});
  padding();
  StoredChunkFormat format{.codec = StoredChunkFormat::ZSTD};
  auto bytes = std::make_shared<const StoredDictionary>(dictionaryBytes());
  auto prepared = std::make_shared<const StoredCompressionDictionary>(bytes, format);
  StoredFieldsWriter stored(writer, format, prepared);
  for (int doc = 0; doc < 3; ++doc) stored.addValue(doc, "payload", bytes->bytes().substr(doc * 1000, 1000));
  writer.addStoredField(SpaceOrdinal::ROOT, "_stored_", 3, *stored.finish(3));
  padding();
  writeUnversionedRuns(writer);
  padding();
  Bundle result{1, {}, {}, {}};
  if (!writer.finish(nullptr, &result.files)) throw std::runtime_error("empty metadata test segment");
  result.catalog = writer.catalogRange();
  for (const auto& file : result.files) result.inventory.push_back({file.name, file.size, file.xxh3});
  return result;
}

class SourceDirectory final : public DelegatingDirectory {
public:
  struct Entry {
    std::shared_ptr<CountingReadSource> counted;
    std::shared_ptr<GatedReadSource> gate;
    std::shared_ptr<InputFile> file;
  };
  std::shared_ptr<AllocationAccount> allocations = std::make_shared<Allocations>();
  std::shared_ptr<cache::CacheCore> core;
  std::map<std::string, Entry, std::less<>> entries;
  std::set<std::string, std::less<>> missing;

  SourceDirectory(std::shared_ptr<Directory> dir, bool gated = false, uint64_t budget = 64 << 20)
      : DelegatingDirectory(std::move(dir)), core(makeReferenceCacheCore(budget, CHUNK, allocations)) {
    std::vector<FileInfo> files;
    delegate->listFiles(files);
    for (const auto& info : files) {
      Entry entry;
      entry.counted = std::make_shared<CountingReadSource>(delegate->openSource(info.name));
      std::shared_ptr<ReadSource> source = entry.counted;
      if (gated) source = entry.gate = std::make_shared<GatedReadSource>(source);
      entry.file = std::make_shared<InputFile>(core, std::move(source), allocations);
      entries.emplace(info.name, std::move(entry));
    }
  }
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto it = entries.find(name);
    if (it == entries.end() || missing.contains(name)) return {};
    if (options.size && it->second.file->size() != options.size) throw FileIOException("wrong test file size");
    return it->second.file;
  }
  bool catalogPending(uint64_t id) const {
    auto name = Postings::getIndexFileName(Postings::segmentKey(id, 1), 0u);
    return !entries.at(name).gate->pending().empty();
  }
  bool pending() const {
    return std::ranges::any_of(entries, [](const auto& pair) { return pair.second.gate && !pair.second.gate->pending().empty(); });
  }
  void complete(std::string_view name, std::exception_ptr error = {}) {
    auto& gate = *entries.at(std::string(name)).gate;
    for (auto ticket : std::views::reverse(gate.pending())) gate.complete(ticket, error);
  }
  template<class T> void drain(std::future<T>& task) {
    while (task.valid() && task.wait_for(0ms) != std::future_status::ready) {
      for (const auto& [name, entry] : std::views::reverse(entries)) if (entry.gate) complete(name);
      std::this_thread::sleep_for(1ms);
    }
  }
};

bool waitFor(auto&& predicate) {
  auto end = std::chrono::steady_clock::now() + 5s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= end) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

using Coverage = std::map<std::pair<std::string, uint64_t>, size_t>;
Coverage pins(SourceDirectory& dir) {
  Coverage result;
  for (const auto& chunk : referenceResidentChunks(*dir.core)) {
    if (chunk.pins) result.emplace(std::pair(chunk.identity.version, chunk.offset), chunk.pins);
  }
  return result;
}
void addCoverage(Coverage& result, SourceDirectory& dir, const Bundle& bundle,
                 std::initializer_list<field_parts::Slice> parts) {
  std::set<std::pair<std::string, uint64_t>> unique;
  for (auto part : parts) {
    if (!part) continue;
    auto name = Postings::getIndexFileName(Postings::segmentKey(bundle.id, 1), part.location.filenum());
    const auto& entry = dir.entries.at(name);
    ReadExtent extent(entry.file->size(), part.location.offset(), part.bytes);
    for (auto offset = extent.offset() / CHUNK * CHUNK; offset < extent.offset() + extent.protectedLength(); offset += CHUNK)
      unique.emplace(entry.counted->identity().version, offset);
  }
  for (const auto& key : unique) ++result[key];
}
field_parts::Slice catalogPart(const Bundle& bundle) { return {{0, bundle.catalog.offset}, bundle.catalog.length}; }

TEST(SegmentResourceTest, OpenFrontierSpansCatalogsAndKeepsOnlyCatalogPins) {
  auto ram = std::make_shared<RAMDir>();
  auto first = writeBundle(*ram, 1, true), second = writeBundle(*ram, 2, true);
  SourceDirectory dir(ram, true);
  ASSERT_GE(dir.entries.size(), 4u);
  std::array infos{first.info(), second.info()};
  std::array<std::shared_ptr<SegmentCore>, 2> cores;
  auto task = std::async(std::launch::async, [&] { SegmentCore::open(dir, infos, cores); });
  auto cleanup = scope_guard([&] { dir.drain(task); });
  ASSERT_TRUE(waitFor([&] { return dir.catalogPending(first.id) && dir.catalogPending(second.id); }));
  auto firstCatalog = Postings::getIndexFileName(Postings::segmentKey(first.id, 1), 0u);
  auto secondCatalog = Postings::getIndexFileName(Postings::segmentKey(second.id, 1), 0u);
  for (const auto& [name, entry] : dir.entries) {
    if (name == firstCatalog || name == secondCatalog) continue;
    EXPECT_TRUE(entry.gate->pending().empty()) << name;
  }
  EXPECT_EQ(std::future_status::timeout, task.wait_for(0ms));
  dir.drain(task);
  task.get();
  Coverage expected;
  addCoverage(expected, dir, first, {catalogPart(first)});
  addCoverage(expected, dir, second, {catalogPart(second)});
  EXPECT_EQ(expected, pins(dir));
  EXPECT_EQ("items.deep", cores[1]->spaces()[2].path);
  cores = {};
  EXPECT_TRUE(pins(dir).empty());
}

TEST(SegmentResourceTest, LowestSegmentErrorWinsAndAllStartedReadsDrain) {
  auto ram = std::make_shared<RAMDir>();
  auto first = writeBundle(*ram, 1, true), second = writeBundle(*ram, 2, true);
  for (auto [missing, missingOK] : {std::pair{false, false}, std::pair{true, false}, std::pair{true, true}}) {
    SourceDirectory dir(ram, true);
    auto firstName = Postings::getIndexFileName(Postings::segmentKey(1, 1), 0u);
    auto secondName = Postings::getIndexFileName(Postings::segmentKey(2, 1), 0u);
    if (missing) dir.missing.insert(secondName);
    std::array infos{first.info(), second.info()};
    std::array<std::shared_ptr<SegmentCore>, 2> cores;
    auto task = std::async(std::launch::async, [&] { SegmentCore::open(dir, infos, cores, missingOK); });
    auto cleanup = scope_guard([&] { dir.drain(task); });
    ASSERT_TRUE(waitFor([&] { return dir.catalogPending(first.id) && (missing || dir.catalogPending(second.id)); }));
    if (!missing) dir.complete(secondName, std::make_exception_ptr(std::runtime_error("later failure")));
    EXPECT_EQ(std::future_status::timeout, task.wait_for(0ms));
    ASSERT_TRUE(waitFor([&] { return !dir.entries.at(firstName).gate->pending().empty(); }));
    dir.complete(firstName, std::make_exception_ptr(std::runtime_error("earlier failure")));
    dir.drain(task);
    try { task.get(); FAIL() << "open succeeded"; }
    catch (const std::runtime_error& error) {
      EXPECT_NE(std::string::npos, std::string(error.what()).find("earlier failure"));
      EXPECT_NE(std::string::npos, std::string(error.what()).find(Postings::segmentKey(1, 1)));
    }
    EXPECT_FALSE(dir.pending());
    EXPECT_TRUE(pins(dir).empty());
  }
}

TEST(SegmentResourceTest, MissingLaterSegmentPreservesEarlierCatalog) {
  auto ram = std::make_shared<RAMDir>();
  auto first = writeBundle(*ram, 1), second = writeBundle(*ram, 2);
  SourceDirectory dir(ram);
  dir.missing.insert(Postings::getIndexFileName(Postings::segmentKey(2, 1), 0u));
  std::array infos{first.info(), second.info()};
  std::array<std::shared_ptr<SegmentCore>, 2> cores;
  SegmentCore::open(dir, infos, cores, true);
  ASSERT_TRUE(cores[0]);
  EXPECT_FALSE(cores[1]);
  Coverage expected;
  addCoverage(expected, dir, first, {catalogPart(first)});
  EXPECT_EQ(expected, pins(dir));
}

TEST(SegmentResourceTest, DiscoveredCatalogDoesNotKeepTheWholeFilePinned) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeBundle(*ram, 1);
  SourceDirectory dir(ram);
  auto core = SegmentCore::create(dir, 1, 1);
  Coverage expected;
  addCoverage(expected, dir, bundle, {catalogPart(bundle)});
  EXPECT_EQ(expected, pins(dir));
  EXPECT_GT(discardReferenceUnpinned(*dir.core), 0u);
  EXPECT_EQ("items.deep", core->spaces()[2].path);
  core.reset();
  EXPECT_TRUE(pins(dir).empty());
}

TEST(SegmentResourceTest, PersistentResourcesOutliveTheBuildingRequestAndUnpinnedChurn) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeBundle(*ram, 1);
  SourceDirectory dir(ram);
  std::shared_ptr<SegmentCore> core;
  const VersionRuns* versions = nullptr;
  const OwnershipShape* shape = nullptr;
  field_parts::Slice versionPart;
  auto requestPins = std::make_shared<RequestPins>();
  {
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    core = SegmentCore::create(dir, bundle.info());
    request.pin(ReadPart::wholeFile(*core->getFile(0), PartKind::CONTROL).whole());
    versionPart = core->versionRunsPart();
    versions = &core->versionRuns();
    shape = core->ownership("items.deep");
  }
  EXPECT_EQ(0u, requestPins->bytes.load());
  Coverage expected;
  addCoverage(expected, dir, bundle, {catalogPart(bundle)});
  addCoverage(expected, dir, bundle, {versionPart});
  auto child = core->spaces()[2].ownership;
  addCoverage(expected, dir, bundle, {child.ends, child.owners});
  EXPECT_EQ(expected, pins(dir)); // Ancestor advice did not become part of the child's owner.
  EXPECT_GT(discardReferenceUnpinned(*dir.core), 0u);
  {
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    EXPECT_EQ(versions, &core->versionRuns());
    VersionRuns::Cursor cursor(*versions);
    EXPECT_EQ(11u, cursor.birth(0)); EXPECT_EQ(27u, cursor.birth(1)); EXPECT_EQ(14u, cursor.birth(2));
    EXPECT_EQ(shape, core->ownership("items.deep"));
    EXPECT_EQ((std::pair<int32_t, int32_t>{1, 2}), shape->range(2));
    EXPECT_EQ(2, shape->owner(1));
    EXPECT_EQ(2, core->ownership("items")->owner(3));
    EXPECT_EQ(0u, requestPins->bytes.load());
  }
  core.reset();
  EXPECT_TRUE(pins(dir).empty());
}

TEST(SegmentResourceTest, FailedBuildsPublishNothingAndIndependentCandidatesReleaseTheirOwnPins) {
  for (bool invalid : {false, true}) {
    auto ram = std::make_shared<RAMDir>();
    auto bundle = writeBundle(*ram, 1, false, invalid);
    SourceDirectory dir(ram);
    auto core = SegmentCore::create(dir, bundle.info());
    core->versionRuns();
    auto baseline = pins(dir);
    if (invalid) {
      for (int i = 0; i < 2; ++i) {
        EXPECT_THROW(core->ownership("items"), SegmentCorruptError);
        EXPECT_EQ(baseline, pins(dir));
      }
    } else {
      auto winner = core->ownership("items");
      baseline = pins(dir);
      const auto& descriptor = core->spaces()[1].ownership;
      // SharedLazyCell coalesces contenders; an independent candidate exercises the same destruction path.
      {
        OwnershipShape candidate(*core, descriptor, 3, 4);
        EXPECT_NE(baseline, pins(dir));
      }
      EXPECT_EQ(baseline, pins(dir));
      EXPECT_THROW(OwnershipShape(*core, descriptor, 3, 5), SegmentCorruptError);
      EXPECT_EQ(baseline, pins(dir));
      discardReferenceUnpinned(*dir.core);
      EXPECT_EQ(winner, core->ownership("items"));
      EXPECT_EQ(2, winner->owner(3));
    }
    core.reset();
    EXPECT_TRUE(pins(dir).empty());
  }
}

TEST(SegmentResourceTest, ConcurrentLazyWaitersShareFailureThenRetryWithoutRequestPins) {
  for (bool version : {false, true}) {
    auto ram = std::make_shared<RAMDir>();
    auto bundle = writeBundle(*ram, 1);
    SourceDirectory dir(ram, true);
    auto opening = std::async(std::launch::async, [&] { return SegmentCore::create(dir, bundle.info()); });
    dir.drain(opening);
    auto core = opening.get();
    auto catalogPins = pins(dir);
    auto name = Postings::getIndexFileName(Postings::segmentKey(1, 1), 0u);
    auto requestPins = std::make_shared<RequestPins>();
    for (bool fail : {true, false}) {
      std::atomic<int> waiting = 0;
      Signal::listen("sharedLazyBuildWait", [&](void*, void*, void*) -> void* { ++waiting; return nullptr; });
      auto unlisten = scope_guard([] { Signal::unlisten("sharedLazyBuildWait"); });
      auto get = [&]() -> const void* {
        ReadScope request(ReadRole::REQUEST, requestPins);
        ReadFrameBinding binding(ReadFrame::independent(&request));
        try { return version ? (const void*)&core->versionRuns() : (const void*)core->ownership("items"); }
        catch (const std::runtime_error&) { if (!fail) throw; return nullptr; }
      };
      auto builder = std::async(std::launch::async, get);
      auto drainBuilder = scope_guard([&] { dir.drain(builder); });
      ASSERT_TRUE(waitFor([&] { return dir.pending(); }));
      std::array<std::future<const void*>, 3> waiters;
      for (auto& waiter : waiters) waiter = std::async(std::launch::async, get);
      auto drainWaiters = scope_guard([&] { for (auto& waiter : waiters) dir.drain(waiter); });
      ASSERT_TRUE(waitFor([&] { return waiting.load() == 3; }));
      if (fail) dir.complete(name, std::make_exception_ptr(std::runtime_error("failed lazy read")));
      dir.drain(builder);
      auto value = builder.get();
      EXPECT_EQ(!fail, value != nullptr);
      for (auto& waiter : waiters) { dir.drain(waiter); EXPECT_EQ(value, waiter.get()); }
      EXPECT_EQ(0u, requestPins->bytes.load());
      if (fail) { EXPECT_EQ(catalogPins, pins(dir)); }
    }
    core.reset();
    EXPECT_TRUE(pins(dir).empty());
  }
}

TEST(SegmentResourceTest, FieldResourcesOutliveRequestsAndRawDictionaryDoesNotBuildDecoder) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeMetadataBundle(*ram);
  SourceDirectory dir(ram);
  auto before = fieldMetadataMemory.openedEntryBytes.load();
  auto requestPins = std::make_shared<RequestPins>();
  std::shared_ptr<SegmentCore> core;
  const NumColumnFormat::LeafMeta* leaves = nullptr;
  const StoredFieldsMetadata* metadata = nullptr;
  std::span<const PackedTerm> names;
  std::string_view dictionary;
  {
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    core = SegmentCore::create(dir, bundle.info());
    request.pin(ReadPart::wholeFile(*core->getFile(0), PartKind::CONTROL).whole());
    auto& reader = core->rootReader();
    leaves = reader.openNumericLeafMeta(*reader.fieldInfo("number"));
    metadata = reader.openStoredMetadata(*reader.fieldInfo("_stored_"));
    names = metadata->fieldNames();
    EXPECT_EQ(2u, reader.fieldCacheStats().openedEntries);
    dictionary = metadata->dictionary();
    EXPECT_EQ(3u, reader.fieldCacheStats().openedEntries); // Raw backing only, without a prepared DDict.
  }
  EXPECT_EQ(0u, requestPins->bytes.load());
  auto& reader = core->rootReader();
  auto* number = reader.fieldInfo("number");
  auto* stored = reader.fieldInfo("_stored_")->stored();
  Coverage expected;
  addCoverage(expected, dir, bundle, {catalogPart(bundle)});
  addCoverage(expected, dir, bundle, {number->numberColumn()->index()});
  addCoverage(expected, dir, bundle, {stored->names()});
  addCoverage(expected, dir, bundle, {stored->dictionary()});
  EXPECT_EQ(expected, pins(dir));
  EXPECT_GT(discardReferenceUnpinned(*dir.core), 0u);

  const StoredDecompressionDictionary* decoder = nullptr;
  for (int attempt = 0; attempt < 2; ++attempt) {
    if (attempt) discardReferenceUnpinned(*dir.core);
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    EXPECT_EQ(leaves, reader.openNumericLeafMeta(*number));
    EXPECT_EQ(4, leaves->leafZone(0).min);
    EXPECT_EQ(29, leaves->leafZone(0).max);
    ASSERT_EQ(1u, names.size());
    EXPECT_EQ("payload", std::string_view(names[0]));
    EXPECT_EQ(dictionaryBytes(), dictionary);
    auto* built = metadata->decompressionDictionary();
    ASSERT_NE(nullptr, built);
    if (attempt) { EXPECT_EQ(decoder, built); }
    decoder = built;
    EXPECT_EQ(4u, reader.fieldCacheStats().openedEntries);
    EXPECT_EQ(expected, pins(dir)); // Preparing the decoder shares the raw dictionary's pin.
    auto part = stored->chunks();
    auto bytes = request.pin(ReadPart(*core->getFile(part.location.filenum()), part.location.offset(), part.bytes,
                                      PartKind::STORED).whole());
    int32_t size;
    memcpy(&size, bytes.data(), sizeof(size));
    std::string decoded((size_t)size, '\0');
    StoredChunkDecompressor decompressor;
    decompressor.decompress(stored->codec, decoder, bytes.data() + sizeof(size), bytes.size() - sizeof(size),
                            decoded.data(), decoded.size());
    EXPECT_NE(std::string::npos, decoded.find(dictionaryBytes().substr(2000, 1000)));
  }
  EXPECT_EQ(0u, requestPins->bytes.load());
  EXPECT_EQ(expected, pins(dir));
  core.reset();
  EXPECT_TRUE(pins(dir).empty());
  EXPECT_EQ(before, fieldMetadataMemory.openedEntryBytes.load());
}

TEST(SegmentResourceTest, CopyingStoredReaderDoesNotPrepareDictionaryDecoder) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeMetadataBundle(*ram);
  SourceDirectory dir(ram);
  auto core = SegmentCore::create(dir, bundle.info());
  auto& reader = core->rootReader();
  auto* field = reader.fieldInfo("_stored_");
  std::string_view dictionary;
  std::span<const PackedTerm> names;
  {
    StoredFieldsReader copying(reader, *field, StoredFieldsReader::Access::COPY_CHUNKS);
    EXPECT_EQ(1u, reader.fieldCacheStats().openedEntries);
    dictionary = copying.dictionary();
    names = copying.fieldNames();
    EXPECT_EQ(2u, reader.fieldCacheStats().openedEntries); // Names and raw backing, without a DDict.
  }
  discardReferenceUnpinned(*dir.core);
  EXPECT_EQ(dictionaryBytes(), dictionary);
  EXPECT_EQ("payload", std::string_view(names[0]));
  EXPECT_EQ(dictionary.data(), reader.openStoredMetadata(*field)->dictionary().data());
  EXPECT_EQ(2u, reader.fieldCacheStats().openedEntries);
}

TEST(SegmentResourceTest, ConcurrentFieldResourceCandidatesKeepOnlyPublishedPins) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeMetadataBundle(*ram);
  SourceDirectory dir(ram);
  auto core = SegmentCore::create(dir, bundle.info());
  auto& reader = core->rootReader();
  auto* number = reader.fieldInfo("number");
  auto* storedField = reader.fieldInfo("_stored_");
  constexpr size_t THREADS = 8;
  std::barrier start(THREADS);
  std::array<const NumColumnFormat::LeafMeta*, THREADS> leaves{};
  std::array<const StoredFieldsMetadata*, THREADS> metadata{};
  std::array<const StoredDecompressionDictionary*, THREADS> decoders{};
  auto requestPins = std::make_shared<RequestPins>();
  std::vector<std::jthread> threads;
  for (size_t i = 0; i < THREADS; ++i) {
    threads.emplace_back([&, i] {
      ReadScope request(ReadRole::REQUEST, requestPins);
      ReadFrameBinding binding(ReadFrame::independent(&request));
      start.arrive_and_wait();
      leaves[i] = reader.openNumericLeafMeta(*number);
      metadata[i] = reader.openStoredMetadata(*storedField);
      start.arrive_and_wait();
      metadata[i]->dictionary();
      decoders[i] = metadata[i]->decompressionDictionary();
    });
  }
  threads.clear();
  for (size_t i = 0; i < THREADS; ++i) {
    EXPECT_EQ(leaves[0], leaves[i]);
    EXPECT_EQ(metadata[0], metadata[i]);
    EXPECT_EQ(decoders[0], decoders[i]);
  }
  Coverage expected;
  addCoverage(expected, dir, bundle, {catalogPart(bundle)});
  addCoverage(expected, dir, bundle, {number->numberColumn()->index()});
  addCoverage(expected, dir, bundle, {storedField->stored()->names()});
  addCoverage(expected, dir, bundle, {storedField->stored()->dictionary()});
  EXPECT_EQ(expected, pins(dir));
  EXPECT_EQ(0u, requestPins->bytes.load());
  EXPECT_EQ(4u, reader.fieldCacheStats().openedEntries);
  discardReferenceUnpinned(*dir.core);
  EXPECT_EQ(29, leaves[0]->leafZone(0).max);
  EXPECT_EQ("payload", std::string_view(metadata[0]->fieldNames()[0]));
  core.reset();
  EXPECT_TRUE(pins(dir).empty());
}

TEST(SegmentResourceTest, LiveDocsKeepIdentityAndOnlyDenseBytesStayPinned) {
  constexpr int MAX_DOC = 65536;
  for (bool dense : {false, true}) {
    auto ram = std::make_shared<RAMDir>();
    auto write = [&](int first) {
      auto words = FixedBitSet::allocate(MAX_DOC, true);
      FixedBitSet bits(words.get(), MAX_DOC);
      int deleted = dense ? MAX_DOC / 2 : 1;
      for (int i = 0; i < deleted; ++i) bits.clear(first + i * 2);
      return LiveDocsWriter::writeLiveDocs(*ram, 1, 1, 1, 1, bits, MAX_DOC, MAX_DOC - deleted);
    };
    auto size = write(0);
    auto name = Postings::getLiveDocsFileName(Postings::segmentKey(1, 1), 1, 1);
    SourceDirectory dir(ram);
    auto lazy = SegmentLive::open(dir, 1, 1, 1, 1, MAX_DOC, dense ? MAX_DOC / 2 : MAX_DOC - 1, size, false, {});
    ASSERT_TRUE(lazy);
    EXPECT_FALSE(lazy->decoded());
    EXPECT_EQ(0u, dir.entries.at(name).counted->snapshot().calls);
    std::weak_ptr<InputFile> file = dir.entries.at(name).file;
    dir.entries.clear(); // SegmentLive is now the only owner of the unopened image.
    ASSERT_TRUE(ram->deleteFile(name));
    EXPECT_EQ(size, write(1)); // A replacement of the same size must not supply first-decode bytes.
    auto requestPins = std::make_shared<RequestPins>();
    std::shared_ptr<LiveDocs> docs;
    {
      ReadScope request(ReadRole::REQUEST, requestPins);
      ReadFrameBinding binding(ReadFrame::independent(&request));
      docs = lazy->shared();
    }
    lazy.reset();
    EXPECT_EQ(!dense, file.expired());
    EXPECT_EQ(!dense, pins(dir).empty());
    EXPECT_EQ(0u, requestPins->bytes.load());
    discardReferenceUnpinned(*dir.core);
    {
      ReadScope request(ReadRole::REQUEST, requestPins);
      ReadFrameBinding binding(ReadFrame::independent(&request));
      EXPECT_FALSE(docs->bitset().get(0));
      EXPECT_TRUE(docs->bitset().get(1));
      EXPECT_EQ(dense ? MAX_DOC / 2 : MAX_DOC - 1, docs->numLive());
      EXPECT_EQ(!dense, docs->heapBytes() > 0);
    }
    docs.reset();
    EXPECT_TRUE(file.expired());
    EXPECT_TRUE(pins(dir).empty());
  }
}

TEST(SegmentResourceTest, TestOverlayRetainsOpenedIdentityAcrossReplacementAndRequests) {
  auto ram = std::make_shared<RAMDir>();
  auto write = [&](std::string_view bytes) {
    auto file = ram->createFile("overlay");
    OutputStream out(file.get());
    out.writeBytes(bytes);
    out.close();
    ram->finishFile(*file);
  };
  write(TestOverlayAuxReader::PAYLOAD);
  SourceDirectory dir(ram);
  api::FileDescriptor descriptor{"overlay", TestOverlayAuxReader::PAYLOAD.size(), 0};
  api::AuxIndexInfo info;
  info.name = TestOverlayAuxReader::NAME;
  info.kind = TestOverlayAuxReader::KIND;
  info.files = std::span(&descriptor, 1);
  auto overlay = SegmentOverlay::open(dir, info, "s1", false);
  ASSERT_TRUE(overlay);
  EXPECT_EQ(0u, dir.entries.at("overlay").counted->snapshot().calls);
  std::weak_ptr<InputFile> file = dir.entries.at("overlay").file;
  dir.entries.clear();
  ASSERT_TRUE(ram->deleteFile("overlay"));
  write(std::string(TestOverlayAuxReader::PAYLOAD.size(), 'x'));
  auto requestPins = std::make_shared<RequestPins>();
  std::shared_ptr<AuxReader> published;
  {
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    published = overlay->get(); // The old handle still contains the valid payload.
  }
  overlay.reset();
  EXPECT_FALSE(file.expired());
  EXPECT_FALSE(pins(dir).empty());
  EXPECT_EQ(0u, requestPins->bytes.load());
  discardReferenceUnpinned(*dir.core);
  {
    ReadScope request(ReadRole::REQUEST, requestPins);
    ReadFrameBinding binding(ReadFrame::independent(&request));
    EXPECT_EQ(TestOverlayAuxReader::PAYLOAD.size(), dynamic_cast<TestOverlayAuxReader&>(*published).size());
    auto replacement = std::make_shared<InputFile>(dir.core, ram->openSource("overlay"), dir.allocations);
    EXPECT_THROW(TestOverlayAuxReader::open(replacement, info, "s1"), SegmentCorruptError);
  }
  published.reset();
  EXPECT_TRUE(file.expired());
  EXPECT_TRUE(pins(dir).empty());
}
} // namespace

TEST(SegmentResourceTest, ReaderSlicesRequireOnlyTheCallingScope) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeMetadataBundle(*ram);
  SourceDirectory dir(ram);
  auto core = SegmentCore::create(dir, bundle.info());
  auto* field = core->rootReader().fieldInfo("number");
  auto part = field->numberColumn()->blocks();
  auto baseline = pins(dir);
  {
    ReadFrameBinding missing(ReadFrame::independent());
    EXPECT_THROW(core->slice(part, PartKind::COLUMN), std::logic_error);
    auto direct = SegmentCore::create(*ram, bundle.info());
    EXPECT_EQ(part.bytes, direct->slice(part, PartKind::COLUMN).size());
  }
  auto account = std::make_shared<RequestPins>();
  std::string copy;
  {
    ReadScope scope(ReadRole::REQUEST, account);
    ReadFrameBinding binding(ReadFrame::independent(&scope));
    auto first = core->slice(part, PartKind::COLUMN);
    auto repeat = core->slice(part, PartKind::COLUMN);
    EXPECT_EQ(first.data(), repeat.data());
    copy.assign(first.data(), first.size());
    EXPECT_GT(account->bytes.load(), 0u);
  }
  EXPECT_EQ(0u, account->bytes.load());
  EXPECT_EQ(baseline, pins(dir));
  EXPECT_GT(discardReferenceUnpinned(*dir.core), 0u);
  {
    OperationReadScope reads;
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    auto view = core->slice(part, PartKind::COLUMN);
    EXPECT_EQ(copy, std::string_view(view.data(), view.size()));
  }
  EXPECT_EQ(baseline, pins(dir));
}

TEST(SegmentResourceTest, WholeReaderPartOverBudgetFails) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeBundle(*ram, 1, true);
  SourceDirectory dir(ram, false, 1 << 20);
  auto core = SegmentCore::create(dir, bundle.info());
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  bool checked = false;
  core->forEachBaseFile([&](uint32_t number, uint64_t bytes) {
    if (bytes <= (1 << 20)) return;
    checked = true;
    try {
      core->slice({{number, 0}, bytes}, PartKind::COLUMN);
      ADD_FAILURE() << "whole part exceeded the hard cap";
    } catch (const std::runtime_error& error) {
      EXPECT_NE(std::string_view::npos, std::string_view(error.what()).find("cache resource exhausted"));
    }
  });
  EXPECT_TRUE(checked);
}

TEST(SegmentResourceTest, AdjacentDirectPartsNeedNoScopeOrAllocation) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeMetadataBundle(*ram);
  std::string path = (std::filesystem::temp_directory_path() / "luxir-adjacent-XXXXXX").string();
  ASSERT_NE(nullptr, ::mkdtemp(path.data()));
  auto cleanup = scope_guard([&] { std::filesystem::remove_all(path); });
  auto fs = std::make_shared<FSDirectory>(path);
  for (const auto& file : bundle.files) fs->copyFile(*ram, file.name);
  for (std::shared_ptr<Directory> dir : {std::shared_ptr<Directory>(ram), std::shared_ptr<Directory>(fs)}) {
    auto core = SegmentCore::create(*dir, bundle.info());
    auto part = core->rootReader().fieldInfo("number")->numberColumn()->blocks();
    ASSERT_GE(part.bytes, 2u);
    std::array parts{
        SegmentCore::TypedSlice{part.subSlice(0, 1), PartKind::COLUMN},
        SegmentCore::TypedSlice{part.subSlice(1, 0), PartKind::COLUMN_INDEX},
        SegmentCore::TypedSlice{part.subSlice(1, part.bytes - 1), PartKind::COLUMN}};
    ReadFrameBinding missing(ReadFrame::independent());
    std::array<ReadView, 3> views;
    long allocated;
    {
      memtrack::AllocScope allocations;
      views = core->adjacentSlices(parts);
      allocated = allocations.bytes();
    }
    if (memtrack::counting_enabled) { EXPECT_EQ(0, allocated); }
    auto whole = core->slice(part, PartKind::COLUMN);
    EXPECT_EQ(whole.data(), views[0].data());
    EXPECT_TRUE(views[1].empty());
    EXPECT_EQ(whole.data() + 1, views[2].data());
    EXPECT_EQ(whole.size() - 1, views[2].size());
    EXPECT_TRUE(core->adjacentSlices(std::array<SegmentCore::TypedSlice, 0>{}).empty());
    parts.back().slice.bytes = UINT64_MAX;
    EXPECT_THROW(core->adjacentSlices(parts), std::out_of_range);
  }
}

TEST(SegmentResourceTest, AdjacentCachedPartsShareOneMissRoundAndKeepTheirKinds) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeBundle(*ram, 1, true);
  auto counters = std::make_shared<StrictStorageCounters>();
  StrictDirectory dir(ram, counters, StrictWholeFiles::DENY);
  auto core = SegmentCore::create(dir, bundle.info());
  uint32_t number = 0;
  constexpr uint64_t chunk = 64 << 10;
  core->forEachBaseFile([&](uint32_t n, uint64_t bytes) { if (bytes > 5 * chunk) number = n; });
  std::array parts{
      SegmentCore::TypedSlice{{{number, chunk}, chunk}, PartKind::TERM_OFFSETS},
      SegmentCore::TypedSlice{{{number, 2 * chunk}, chunk}, PartKind::TERM_TRIE},
      SegmentCore::TypedSlice{{{number, 3 * chunk}, chunk}, PartKind::COLUMN}};
  {
    ReadFrameBinding missing(ReadFrame::independent());
    EXPECT_THROW(core->adjacentSlices(parts), std::logic_error);
  }
  OperationReadScope reads;
  ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
  // The first part becomes a warm hit; the other kinds must still be issued together.
  auto first = core->slice(parts[0].slice, parts[0].kind);
  size_t rounds = 0;
  counters->observeRounds([&](auto required) {
    ++rounds;
    ASSERT_EQ(2u, required.size());
    EXPECT_EQ(PartKind::TERM_TRIE, required[0].kind);
    EXPECT_EQ(PartKind::COLUMN, required[1].kind);
  });
  auto reset = scope_guard([&] { counters->observeRounds({}); });
  auto views = core->adjacentSlices(parts);
  EXPECT_EQ(1u, rounds);
  EXPECT_EQ(first.data(), views[0].data());
  EXPECT_EQ(first.data() + chunk, views[1].data());
  EXPECT_EQ(first.data() + 2 * chunk, views[2].data());
  auto ops = counters->sourceReads();
  auto again = core->adjacentSlices(parts);
  for (size_t i = 0; i < views.size(); ++i) EXPECT_EQ(views[i].data(), again[i].data());
  EXPECT_EQ(1u, rounds);
  EXPECT_EQ(ops, counters->sourceReads());
}

TEST(SegmentResourceTest, AdjacentFailedRoundDrainsAndAdoptsSuccessfulParts) {
  auto ram = std::make_shared<RAMDir>();
  auto bundle = writeBundle(*ram, 1, true);
  SourceDirectory dir(ram, true);
  auto opened = std::async(std::launch::async, [&] { return SegmentCore::create(dir, bundle.info()); });
  dir.drain(opened);
  auto core = opened.get();
  uint32_t number = 0;
  core->forEachBaseFile([&](uint32_t n, uint64_t bytes) { if (bytes > 5 * CHUNK) number = n; });
  auto name = Postings::getIndexFileName(core->segmentName(), number);
  auto& entry = dir.entries.at(name);
  std::array parts{
      SegmentCore::TypedSlice{{{number, CHUNK}, CHUNK}, PartKind::TERM_OFFSETS},
      SegmentCore::TypedSlice{{{number, 2 * CHUNK}, CHUNK}, PartKind::TERM_TRIE}};
  OperationReadScope reads;
  auto task = std::async(std::launch::async, [&] {
    ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
    try { core->adjacentSlices(parts); return std::exception_ptr{}; }
    catch (...) { return std::current_exception(); }
  });
  auto cleanup = scope_guard([&] { dir.drain(task); });
  ASSERT_TRUE(waitFor([&] { return !entry.gate->pending().empty(); }));
  entry.gate->complete(entry.gate->pending().front(), readSourceError(entry.gate->identity(), EIO));
  EXPECT_EQ(std::future_status::timeout, task.wait_for(1ms));
  dir.drain(task);
  EXPECT_NE(nullptr, task.get());
  EXPECT_FALSE(dir.pending());
  auto hit = reads.scope.tryPin(core->part(parts[1].slice, parts[1].kind).whole());
  ASSERT_TRUE(hit);
  EXPECT_EQ('x', hit->front());
}
