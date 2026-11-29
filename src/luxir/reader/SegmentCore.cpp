// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SegmentCore.h"

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include "Postings.h"
#include "ReaderErrors.h"
#include "OwnershipShape.h"
#include "luxir/store/AcquireJoin.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadRound.h"
#include "luxir/api/luxir_index.hpp"
#include "luxir/util/ApiError.h"

namespace luxir {

namespace {

void validateSegmentFileHeader(std::span<const char> bytes, std::string_view segment, uint32_t fileNumber) {
  std::string_view header = Postings::LUXIR_HEADER;
  if (bytes.size() < header.size() || std::memcmp(bytes.data(), header.data(), header.size()) != 0) {
    corruptSegment(segment, std::format("invalid Luxir magic; expected '{}'", header), {}, fileNumber);
  }
}

field_parts::Slice headerOf(uint32_t fileNumber) {
  return {{fileNumber, 0}, Postings::LUXIR_HEADER.size()};
}

// A backend's error does not know the segment, so it is rethrown with the
// segment named and the original nested. An ApiError keeps its kind and code.
[[noreturn]] void rethrowForSegment(std::exception_ptr error, std::string_view segment) {
  auto named = [&](const std::exception& e) {
    return std::format("Segment '{}' failed to open: {}", segment, e.what());
  };
  try {
    std::rethrow_exception(error);
  } catch (const std::bad_alloc&) {
    throw;
  } catch (const ApiError& e) {
    std::throw_with_nested(ApiError(e.kind, e.code, named(e)));
  } catch (const std::exception& e) {
    std::throw_with_nested(std::runtime_error(named(e)));
  }
}

} // namespace

// One segment of a manifest open, from beginOpen() to finishOpen().
struct SegmentCore::PendingOpen {
  std::shared_ptr<SegmentCore> core;
  Source source;
  std::string name;     // The segment's name, formatted once for file names and errors.
  size_t slot;          // Where the caller stores the core.
  size_t firstSlot = 0; // Cached header slots followed by the catalog slot, in the shared round.
  size_t endSlot = 0;

  PendingOpen(uint64_t segId, uint64_t creatorEpoch, Source source, size_t slot = 0)
      : core(new SegmentCore(segId, creatorEpoch)), source(std::move(source)), name(core->segmentName()),
        slot(slot) {}
};

// Direct files need neither a round allocation nor slots; cached files share one frontier.
struct SegmentCore::OpenRound {
  OperationReadScope reads;
  std::optional<ReadRound> round;
  size_t slots = 0;

  void require(SegmentCore& core, field_parts::Slice part, PartKind kind) {
    auto& base = core.files[part.location.filenum()];
    if (base.holdsFree) return;
    if (!round) round.emplace(reads.scope);
    round->require(ReadPart(*base.file, part.location.offset(), part.bytes, kind).whole());
    ++slots;
  }
  ReadView view(SegmentCore& core, field_parts::Slice part, size_t& slot) {
    auto& base = core.files[part.location.filenum()];
    if (base.holdsFree) return base.file->directView(part.location.offset(), part.bytes);
    return round->view(slot++);
  }
  void settle() {
    if (!round) return;
    round->submit();
    round->wait();
  }
  std::exception_ptr error(size_t first, size_t end) const {
    for (size_t i = first; i < end; ++i) if (!round->ok(i)) return round->error(i);
    return {};
  }
};

struct SegmentCore::ChildSpace {
  PostingsReader reader;
  SpaceOrdinal parent;
  SharedLazyCell<OwnershipShape> shape;

  ChildSpace(SegmentCore& core, SpaceOrdinal ordinal, SpaceOrdinal parent)
      : reader(core, ordinal), parent(parent) {}
};

SegmentCore::SegmentCore(uint64_t segId, uint64_t creatorEpoch)
    : catalogReads(ReadRole::PERSISTENT), segId(segId), creatorEpoch(creatorEpoch), root(*this, SpaceOrdinal::ROOT) {}

SegmentCore::~SegmentCore() = default;

void SegmentCore::acquireSlices(std::span<const field_parts::Slice> parts, ReadClass readClass, AcquireJoin& join,
                                std::exception_ptr* error) {
  using Key = std::pair<uint64_t, uint64_t>;
  std::vector<Key> keys;
  for (auto part : parts) {
    auto number = part.location.filenum();
    assert(number < files.size() && files[number].file);
    if (!files[number].holdsFree) keys.emplace_back(part.location.raw(), part.bytes);  // See BaseFile.
  }
  if (keys.empty()) return;
  // raw() keeps the file number in its high bits, so sorted keys run by file.
  std::ranges::sort(keys);
  keys.erase(std::ranges::unique(keys).begin(), keys.end());
  {
    std::lock_guard lock(holdsMutex);
    std::erase_if(keys, [&](const Key& key) { return holds.contains(key); });
  }
  auto fileOf = [](const Key& key) { return seg_location::fromRaw(key.first).filenum(); };
  for (auto begin = keys.begin(); begin != keys.end();) {
    auto number = fileOf(*begin);
    auto end = std::find_if(begin, keys.end(), [&](const Key& key) { return fileOf(key) != number; });
    std::vector<ByteRange> ranges;
    ranges.reserve((size_t)(end - begin));
    for (auto key = begin; key != end; ++key) {
      ranges.push_back({seg_location::fromRaw(key->first).offset(), key->second, readClass});
    }
    auto take = [this, batch = std::vector(begin, end)](std::vector<HeldRange>&& acquired) {
      std::lock_guard lock(holdsMutex);
      for (size_t i = 0; i < batch.size(); ++i) holds.try_emplace(batch[i], std::move(acquired[i]));
    };
    join.acquire(*files[number].file, ranges, std::move(take), error);
    begin = end;
  }
}

void SegmentCore::acquireSlices(std::span<const field_parts::Slice> parts, ReadClass readClass) {
  AcquireJoin join;
  acquireSlices(parts, readClass, join);
  join.wait();
}

std::span<const char> SegmentCore::retain(InputFile& file, field_parts::Slice part, ReadClass readClass) {
  auto key = std::pair(part.location.raw(), part.bytes);
  {
    std::lock_guard lock(holdsMutex);
    auto found = holds.find(key);
    if (found != holds.end()) return found->second.bytes();
  }
  // Acquire outside the lock: on a backend where an acquire is a request, a
  // miss must not hold up other slices of the segment, hits included. Two
  // threads missing the same part both acquire it; the first to store wins.
  auto hold = file.acquire({part.location.offset(), part.bytes, readClass});
  // Declared after `hold`, so it unlocks before a duplicate hold releases.
  std::lock_guard lock(holdsMutex);
  return holds.try_emplace(key, std::move(hold)).first->second.bytes();
}

SegmentCore::VersionResource::VersionResource(const SegmentCore& core) : reads(ReadRole::PERSISTENT) {
  const auto& version = core.catalog.versionRuns();
  if (!version.slice) return;
  file = core.files[version.slice.location.filenum()].file;
  auto bytes = reads.scope.pin(ReadPart(*file, version.slice.location.offset(), version.slice.bytes, PartKind::VERSIONS).whole());
  SegmentReadContext context{&core, PackedTerm(nullptr), version.slice.location.filenum()};
  view = VersionRuns(bytes.data(), bytes.size(), version.trailerOffset, version.count, core.spaces()[0].maxDoc, context);
  if (view.byteSize() != bytes.size()) context.invalid("version runs slice does not match its header");
}

const VersionRuns& SegmentCore::buildVersionRuns() const {
  return versions.getOrCreate([this] { return std::make_shared<VersionResource>(*this); })->view;
}

std::optional<SpaceOrdinal> SegmentCore::spaceOrdinal(std::string_view path) const noexcept {
  return catalog.findSpace(path);
}

PostingsReader* SegmentCore::spaceReader(SpaceOrdinal ordinal) noexcept {
  if (ordinal == SpaceOrdinal::ROOT) return &root;
  return (size_t)ordinal < spaces().size() ? &children[(size_t)ordinal - 1]->reader : nullptr;
}

PostingsReader* SegmentCore::spaceReader(std::string_view path) noexcept {
  auto ordinal = spaceOrdinal(path);
  return ordinal ? spaceReader(*ordinal) : nullptr;
}

const OwnershipShape* SegmentCore::ownership(SpaceOrdinal child) const {
  if (child == SpaceOrdinal::ROOT || (size_t)child >= spaces().size()) return nullptr;
  auto* built = children[(size_t)child - 1]->shape.peek();
  return built ? built : buildOwnership(child);
}

const OwnershipShape* SegmentCore::buildOwnership(SpaceOrdinal child) const {
  auto& core = const_cast<SegmentCore&>(*this);
  auto& space = *children[(size_t)child - 1];
  return space.shape.getOrCreate([&] {
    // Ancestors are likely next, but their bytes remain unpinned until their own build.
    std::vector<ReadPart> advisory;
    for (auto ordinal = space.parent; ordinal != SpaceOrdinal::ROOT; ordinal = children[(size_t)ordinal - 1]->parent) {
      if (children[(size_t)ordinal - 1]->shape.peek()) continue;
      const auto& descriptor = spaces()[(size_t)ordinal].ownership;
      for (auto part : {descriptor.ends, descriptor.owners}) {
        if (!part) continue;
        const auto& base = files[part.location.filenum()];
        if (!base.holdsFree) advisory.emplace_back(*base.file, part.location.offset(), part.bytes, PartKind::COLUMN_INDEX);
      }
    }
    return std::make_shared<OwnershipShape>(core, spaces()[(size_t)child].ownership,
                                            spaces()[(size_t)space.parent].maxDoc, spaces()[(size_t)child].maxDoc, advisory);
  }).get();
}

const OwnershipShape* SegmentCore::ownership(std::string_view path) const {
  auto ordinal = spaceOrdinal(path);
  return ordinal ? ownership(*ordinal) : nullptr;
}

namespace {
template <class File>
SegmentCore::Source makeSource(uint64_t id, uint64_t epoch, CatalogRange range,
                               int32_t maxDoc, std::span<const File> files) {
  SegmentCore::Source result{range, maxDoc, {}};
  auto prefix = Postings::getIndexFileNamePrefix(id, epoch);
  for (const auto& file : files) {
    std::string_view name(file.name);
    if (!name.starts_with(prefix)) continue;
    auto suffix = name.substr(prefix.size());
    auto number = Postings::parseSortableString(suffix);
    if (number > seg_location::maxFilenum() || Postings::getSortableString(number) != suffix) continue;
    if (number >= result.files.size()) result.files.resize(number + 1);
    if (result.files[number]) {
      corruptSegment(Postings::segmentKey(id, epoch), "duplicate segment file in manifest", {}, (uint32_t)number);
    }
    if (!file.size) corruptSegment(Postings::segmentKey(id, epoch), "zero segment file size", {}, (uint32_t)number);
    result.files[number] = file.size;
  }
  return result;
}
} // namespace

SegmentCore::Source SegmentCore::source(uint64_t id, uint64_t epoch, CatalogRange range,
                                        int32_t maxDoc, std::span<const FileDescriptor> files) {
  return makeSource(id, epoch, range, maxDoc, files);
}

bool SegmentCore::openBaseFile(Directory& dir, std::string_view segment, uint32_t number, uint64_t expected,
                               bool missingFileOK, bool expectSynced) {
  auto name = Postings::getIndexFileName(segment, number);
  // With the manifest's size, size() needs no request; see Directory::openFile.
  auto file = dir.openFile(name, {.expectSynced = expectSynced, .size = expected});
  if (!file) {
    if (missingFileOK) return false;
    throw std::filesystem::filesystem_error(
        std::format("Can't find/open segment file '{}'", name),
        std::make_error_code(std::errc::no_such_file_or_directory));
  }
  auto size = (uint64_t)file->size();
  if (expected && size != expected) {
    corruptSegment(segment, "file size differs from manifest", {}, number);
  }
  if (size <= Postings::LUXIR_HEADER.size()) {
    corruptSegment(segment, "segment file is too short", {}, number);
  }
  bool holdsFree = file->directImage;
  if (number >= files.size()) files.resize(number + 1);
  files[number] = {std::move(file), size, holdsFree};
  return true;
}

// Name every file's header and file 0's catalog before submitting the shared frontier.
bool SegmentCore::beginOpen(Directory& dir, PendingOpen& pending, bool missingFileOK, bool expectSynced,
                            OpenRound& round) {
  constexpr uint32_t primary = Postings::PRIMARY_FILE;
  const auto& source = pending.source;
  if (source.files.empty() || !source.files[primary]) corruptSegment(pending.name, "missing primary file in manifest");
  files.resize(source.files.size());
  for (uint32_t number = 0; number < files.size(); ++number) {
    if (!source.files[number]) continue;
    if (!openBaseFile(dir, pending.name, number, source.files[number], missingFileOK, expectSynced)) {
      return false;
    }
  }
  auto primarySize = files[primary].size;
  range = source.range;
  SegmentReadContext primaryContext{this, PackedTerm(nullptr), primary};
  if (range.offset > seg_location::maxOffset() || range.offset > primarySize
      || range.length > primarySize - range.offset) {
    primaryContext.invalid("catalog range lies outside file 0", "invalid segment catalog");
  }
  if (range.offset < Postings::LUXIR_HEADER.size()) {
    primaryContext.invalid("catalog starts inside file header", "invalid segment catalog");
  }
  for (uint32_t number = 0; number < files.size(); ++number) {
    if (files[number].file) round.require(*this, headerOf(number), PartKind::HEADER);
  }
  round.require(*this, {{primary, range.offset}, range.length}, PartKind::CATALOG);
  return true;
}

void SegmentCore::finishOpen(const PendingOpen& pending, OpenRound& round) {
  constexpr uint32_t primary = Postings::PRIMARY_FILE;
  size_t slot = pending.firstSlot;
  for (uint32_t number = 0; number < files.size(); ++number) {
    if (!files[number].file) continue;
    validateSegmentFileHeader(round.view(*this, headerOf(number), slot), pending.name, number);
  }
  SegmentReadContext primaryContext{this, PackedTerm(nullptr), primary};
  // The round keeps coverage resident while only the catalog is pinned into its persistent owner.
  auto bytes = catalogReads.scope.pin(ReadPart(*files[primary].file, range.offset, range.length, PartKind::CATALOG).whole());
  auto head = SegmentCatalog::readDirectory(bytes, range, files[primary].size, primaryContext);
  catalog = SegmentCatalog::decode(head, pending.source.files, primaryContext);
  if (spaces().front().maxDoc != pending.source.maxDoc) {
    corruptSegment(pending.name, "segment row count differs from manifest");
  }
  initializeSpaces();
}

// Segments fail in order, as if opened one at a time: issuing stops at the
// first that cannot open (a throw, or a missing file the caller retries on),
// and after the wait the lowest segment that failed decides, whichever batch
// completed first.
void SegmentCore::openPending(Directory& dir, std::span<PendingOpen> opens, bool missingFileOK, bool expectSynced) {
  size_t stop = opens.size();
  std::exception_ptr thrown;
  {
    OpenRound round; // The caller's cores and files outlive every started read, including failures.
    for (size_t i = 0; i < opens.size(); ++i) {
      auto& pending = opens[i];
      pending.firstSlot = round.slots;
      bool opened = false;
      try { opened = pending.core->beginOpen(dir, pending, missingFileOK, expectSynced, round); }
      catch (...) { thrown = std::current_exception(); }
      pending.endSlot = round.slots;
      if (opened) continue;
      stop = i;
      break;
    }
    round.settle();
    for (size_t i = 0; i < opens.size(); ++i) {
      auto& pending = opens[i];
      if (auto error = round.error(pending.firstSlot, pending.endSlot)) rethrowForSegment(error, pending.name);
      if (i == stop) {
        if (thrown) std::rethrow_exception(thrown);
        break;
      }
      pending.core->finishOpen(pending, round);
    }
  }
  for (size_t i = stop; i < opens.size(); ++i) opens[i].core = nullptr;
}

bool SegmentCore::initializeFromFiles(Directory& dir, bool missingFileOK, bool expectSynced) {
  constexpr uint32_t primary = Postings::PRIMARY_FILE;
  auto segment = segmentName();
  SegmentReadContext primaryContext{this, PackedTerm(nullptr), primary};
  if (!openBaseFile(dir, segment, primary, 0, missingFileOK, expectSynced)) return false;
  OperationReadScope discovery;
  auto file0 = discovery.scope.pin(ReadPart::wholeFile(*files[primary].file, PartKind::CONTROL).whole());
  validateSegmentFileHeader(file0, segment, primary);
  auto head = SegmentCatalog::readDirectory(file0, primaryContext);
  auto offset = head.catalogOffset();
  range = {offset, file0.size() - offset, std::nullopt};
  auto numbers = head.fileNumbers();
  files.resize((size_t)numbers.back() + 1);
  std::vector<uint64_t> sizes(files.size());
  sizes[primary] = files[primary].size;
  OpenRound round;
  for (auto number : numbers.subspan(1)) {
    if (!openBaseFile(dir, segment, number, 0, missingFileOK, expectSynced)) return false;
    sizes[number] = files[number].size;
    round.require(*this, headerOf(number), PartKind::HEADER);
  }
  round.settle();
  if (auto error = round.error(0, round.slots)) rethrowForSegment(error, segment);
  size_t slot = 0;
  for (auto number : numbers.subspan(1)) validateSegmentFileHeader(round.view(*this, headerOf(number), slot), segment, number);
  // Stable addresses preserve head's catalog spans after the discovery scope is released.
  catalogReads.scope.pin(ReadPart(*files[primary].file, range.offset, range.length, PartKind::CATALOG).whole());
  catalog = SegmentCatalog::decode(head, sizes, primaryContext);
  initializeSpaces();
  return true;
}

// Reads nothing beyond the catalog: version runs and ownership shapes are
// built on first use.
void SegmentCore::initializeSpaces() {
  root.initialize(spaces()[0].maxDoc, spaces()[0].fields.size());
  children.reserve(spaces().size() - 1);
  for (size_t i = 1; i < spaces().size(); ++i) {
    const auto& space = spaces()[i];
    auto parent = spaceOrdinal(spaceParentPath(space.path));
    auto child = std::make_unique<ChildSpace>(*this, (SpaceOrdinal)i, *parent);
    child->reader.initialize(space.maxDoc, space.fields.size());
    children.push_back(std::move(child));
  }
}

std::optional<IdFilter> SegmentCore::idFilter() {
  const auto* info = root.fieldInfo("id");
  auto part = info ? info->idFilter() : field_parts::Slice();
  if (!part) return std::nullopt;
  // Writers only write filters that parse, so one that does not is damaged.
  auto filter = IdFilter::parse(slice(part, ReadClass::METADATA));
  if (!filter) segmentReadContext(*this, *info, part.location.filenum()).invalid("id filter does not parse");
  return filter;
}

std::shared_ptr<SegmentCore> SegmentCore::create(Directory& dir, const api::SegmentInfo& segment,
                                                 bool missingFileOK, bool expectSynced) {
  auto source = makeSource(segment.seg_id, segment.creator_epoch, catalogRangeFromManifest(segment.catalog), segment.max_doc, segment.files);
  return create(dir, segment.seg_id, segment.creator_epoch, source, missingFileOK, expectSynced);
}

std::shared_ptr<SegmentCore> SegmentCore::create(Directory& dir, uint64_t segId, uint64_t creatorEpoch,
                                                 const Source& source, bool missingFileOK, bool expectSynced) {
  PendingOpen pending(segId, creatorEpoch, source);
  openPending(dir, std::span(&pending, 1), missingFileOK, expectSynced);
  return std::move(pending.core);
}

void SegmentCore::open(Directory& dir, std::span<const api::SegmentInfo> segments,
                       std::span<std::shared_ptr<SegmentCore>> cores, bool missingFileOK, bool expectSynced) {
  assert(segments.size() == cores.size());
  auto missing = (size_t)std::ranges::count(cores, nullptr);
  if (!missing) return;  // A reopen that carries every core over allocates nothing.
  std::vector<PendingOpen> opens;
  opens.reserve(missing);
  for (size_t i = 0; i < segments.size(); ++i) {
    if (cores[i]) continue;
    const auto& segment = segments[i];
    opens.emplace_back(segment.seg_id, segment.creator_epoch,
                       makeSource(segment.seg_id, segment.creator_epoch, catalogRangeFromManifest(segment.catalog),
                                  segment.max_doc, segment.files), i);
  }
  openPending(dir, opens, missingFileOK, expectSynced);
  for (auto& pending : opens) cores[pending.slot] = std::move(pending.core);
}

std::shared_ptr<SegmentCore> SegmentCore::create(Directory& dir, uint64_t segId, uint64_t creatorEpoch,
                                                 bool missingFileOK, bool expectSynced) {
  auto core = std::shared_ptr<SegmentCore>(new SegmentCore(segId, creatorEpoch));
  if (!core->initializeFromFiles(dir, missingFileOK, expectSynced)) return nullptr;
  return core;
}

SegmentCore::SegmentCore(Directory& dir, uint64_t segId, uint64_t creatorEpoch)
    : SegmentCore(segId, creatorEpoch) {
  initializeFromFiles(dir, false, false);
}

} // namespace luxir
