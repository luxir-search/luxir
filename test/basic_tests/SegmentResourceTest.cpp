// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include <future>
#include <set>
#include "luxir/store/DelegatingDirectory.h"
#include "luxir/store/ReadScopeBinding.h"
#include "test/ReadSources.h"
#include "test/ReferenceCacheCore.h"
#include "test/RowSpaceFixture.h"

using namespace luxir;
using namespace luxir::test;
using namespace std::chrono_literals;

namespace {
constexpr uint64_t CHUNK = 4096;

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

class SourceDirectory final : public DelegatingDirectory {
public:
  struct Entry {
    std::shared_ptr<CountingReadSource> counted;
    std::shared_ptr<GatedReadSource> gate;
    std::shared_ptr<InputFile> file;
  };
  std::shared_ptr<AllocationAccount> allocations = std::make_shared<Allocations>();
  std::shared_ptr<cache::CacheCore> core = makeReferenceCacheCore(64 << 20, CHUNK, allocations);
  std::map<std::string, Entry, std::less<>> entries;
  std::set<std::string, std::less<>> missing;

  SourceDirectory(std::shared_ptr<Directory> dir, bool gated = false) : DelegatingDirectory(std::move(dir)) {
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
  bool pendingEverywhere() const {
    return std::ranges::all_of(entries, [](const auto& pair) { return !pair.second.gate->pending().empty(); });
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

TEST(SegmentResourceTest, OpenFrontierSpansFilesAndSegmentsAndKeepsOnlyCatalogPins) {
  auto ram = std::make_shared<RAMDir>();
  auto first = writeBundle(*ram, 1, true), second = writeBundle(*ram, 2, true);
  SourceDirectory dir(ram, true);
  ASSERT_GE(dir.entries.size(), 4u);
  std::array infos{first.info(), second.info()};
  std::array<std::shared_ptr<SegmentCore>, 2> cores;
  auto task = std::async(std::launch::async, [&] { SegmentCore::open(dir, infos, cores); });
  auto cleanup = scope_guard([&] { dir.drain(task); });
  ASSERT_TRUE(waitFor([&] { return dir.pendingEverywhere(); }));
  EXPECT_EQ(std::future_status::timeout, task.wait_for(0ms));
  dir.drain(task);
  task.get();
  Coverage expected;
  addCoverage(expected, dir, first, {catalogPart(first)});
  addCoverage(expected, dir, second, {catalogPart(second)});
  EXPECT_EQ(expected, pins(dir));
  EXPECT_GT(discardReferenceUnpinned(*dir.core), 0u); // Headers are unpinned even while both catalogs remain usable.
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
    ASSERT_TRUE(waitFor([&] { return missing ? dir.pending() : dir.pendingEverywhere(); }));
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
    ReadScopeBinding binding(&request);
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
    ReadScopeBinding binding(&request);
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
        ReadScopeBinding binding(&request);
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
} // namespace
