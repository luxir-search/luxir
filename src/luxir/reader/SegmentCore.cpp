// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SegmentCore.h"
#include "OrdinalReadObserver.h"
#include "luxir/store/ReadScopeAccess.h"

#include <algorithm>
#include <tuple>
#include <cstring>
#include <filesystem>
#include <format>
#include <stdexcept>
#include "Postings.h"
#include "ReaderErrors.h"
#include "OwnershipShape.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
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
  } catch (const RequestInterrupted&) {
    throw;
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
    if (base.file->directImage) return;
    if (!round) round.emplace(reads.scope);
    round->require(ReadPart(*base.file, part.location.offset(), part.bytes, kind).whole());
    ++slots;
  }
  ReadView view(SegmentCore& core, field_parts::Slice part, size_t& slot) {
    auto& base = core.files[part.location.filenum()];
    if (base.file->directImage) return base.file->directView(part.location.offset(), part.bytes);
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

ReadView SegmentCore::pinSlice(InputFile& file, field_parts::Slice part, PartKind kind) {
  auto* scope = currentReadScope();
  if (!scope) throw std::logic_error("cached segment read requires a bound ReadScope");
  try {
    return ReadScopeAccess::pin(*scope, file,
        ReadScopeAccess::extent(file, part.location.offset(), part.bytes), kind);
  } catch (...) { rethrowStorageReadError(); }
}

template <typename TryCover>
bool SegmentCore::tryAdjacentSlices(std::span<const TypedSlice> parts, std::span<ReadView> views, TryCover&& tryCover) {
  assert(parts.size() == views.size());
  if (parts.empty()) return true;
#ifndef NDEBUG
  for (size_t i = 1; i < parts.size(); ++i) assert(parts[i].slice.location == parts[i - 1].slice.end());
#endif
  auto& file = *getFile(parts.front().slice.location.filenum());
  if (file.directImage) {
    adjacentSlices(parts, views);
    return true;
  }
  // Check kinds separately; one covering resident pin protects all the adjacent views.
  try {
    auto begin = parts.front().slice.location.offset();
    auto end = ReadScopeAccess::extent(file, parts.back().slice.location.offset(), parts.back().slice.bytes).end();
    auto extent = ReadScopeAccess::extent(file, begin, end - begin);
    for (const auto& part : parts) {
      ReadScopeAccess::checkPart(file,
          ReadScopeAccess::extent(file, part.slice.location.offset(), part.slice.bytes), part.kind);
    }
    if (!extent.length()) {
      for (auto& view : views) view = {};
      return true;
    }
    if (auto covering = tryCover(file, extent, parts.front().kind)) {
      for (size_t i = 0; i < parts.size(); ++i) {
        auto& part = parts[i].slice;
        views[i] = part.bytes ? covering->subspan(part.location.offset() - begin, part.bytes) : ReadView();
      }
      return true;
    }
  } catch (...) { rethrowStorageReadError(); }
  return false;
}

bool SegmentCore::tryAdjacentSlices(ReadScopeAccess& pins, std::span<const TypedSlice> parts, std::span<ReadView> views,
                                    ScopedReadPin* loan) {
  if (!tryAdjacentSlices(parts, views, [&](InputFile& file, ReadExtent extent, PartKind kind) {
    if (loan) return loan->tryChecked(pins, file, extent, kind);
    return ReadScopeAccess::tryChecked(pins.owner(file), file, extent, kind);
  })) return false;
  if (auto* observer = ordinalReadObserver.load(std::memory_order_acquire)) [[unlikely]] {
    for (const auto& [part, kind] : parts) {
      if (!part.bytes || !isOrdinalRead(kind) || !isCached(part)) continue;
      (*observer)(this->part(part, kind).whole());
    }
  }
  return true;
}

void SegmentCore::pinAdjacent(InputFile& file, std::span<const TypedSlice> parts, std::span<ReadView> views) {
  auto* scope = currentReadScope();
  if (!scope) throw std::logic_error("cached segment read requires a bound ReadScope");
  if (tryAdjacentSlices(parts, views, [&](InputFile& input, ReadExtent extent, PartKind kind) {
    return ReadScopeAccess::tryChecked(ReadScopeAccess::owner(*scope, input), input, extent, kind);
  })) return;
  // Cold parts retain individual kinds and failure slots; successful slots are still adopted.
  std::optional<ReadRound> round;
  std::vector<std::pair<size_t, size_t>> missing;
  for (size_t i = 0; i < parts.size(); ++i) {
    const auto& part = parts[i];
    auto range = ReadPart(file, part.slice.location.offset(), part.slice.bytes, part.kind).whole();
    if (auto view = scope->tryPin(range)) views[i] = *view;
    else {
      if (!round) round.emplace(*scope);
      missing.emplace_back(i, round->require(range));
    }
  }
  if (!round) return;
  round->submit();
  round->wait();
  round->adopt();
  for (auto [part, slot] : missing) {
    if (!round->ok(slot)) std::rethrow_exception(round->error(slot));
    views[part] = round->view(slot);
  }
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
        if (!base.file->directImage) advisory.emplace_back(*base.file, part.location.offset(), part.bytes, PartKind::COLUMN_INDEX);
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
                               bool missingFileOK, OpenOptions options) {
  auto name = Postings::getIndexFileName(segment, number);
  // With the manifest's size, size() needs no request; see Directory::openFile.
  options.size = expected;
  auto file = dir.openFile(name, options);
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
  if (number >= files.size()) files.resize(number + 1);
  cachedBaseImages |= !ReadAdvice::isDirect(*file);
  files[number] = {std::move(file), size};
  return true;
}

// Name the eager headers and file 0's catalog before submitting the shared frontier.
bool SegmentCore::beginOpen(Directory& dir, PendingOpen& pending, bool missingFileOK, OpenOptions options,
                            OpenRound& round) {
  constexpr uint32_t primary = Postings::PRIMARY_FILE;
  const auto& source = pending.source;
  if (source.files.empty() || !source.files[primary]) corruptSegment(pending.name, "missing primary file in manifest");
  files.resize(source.files.size());
  for (uint32_t number = 0; number < files.size(); ++number) {
    if (!source.files[number]) continue;
    if (!openBaseFile(dir, pending.name, number, source.files[number], missingFileOK, options)) {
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
    const auto& file = files[number].file;
    // The hashed catalog and manifest sizes identify the layout for cached files.
    if (file && (file->directImage || !range.xxh3)) round.require(*this, headerOf(number), PartKind::HEADER);
  }
  round.require(*this, {{primary, range.offset}, range.length}, PartKind::CATALOG);
  return true;
}

void SegmentCore::finishOpen(const PendingOpen& pending, OpenRound& round) {
  constexpr uint32_t primary = Postings::PRIMARY_FILE;
  size_t slot = pending.firstSlot;
  for (uint32_t number = 0; number < files.size(); ++number) {
    const auto& file = files[number].file;
    if (!file || (!file->directImage && range.xxh3)) continue;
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
void SegmentCore::openPending(Directory& dir, std::span<PendingOpen> opens, bool missingFileOK, OpenOptions options) {
  size_t stop = opens.size();
  std::exception_ptr thrown;
  {
    OpenRound round; // The caller's cores and files outlive every started read, including failures.
    for (size_t i = 0; i < opens.size(); ++i) {
      auto& pending = opens[i];
      pending.firstSlot = round.slots;
      bool opened = false;
      try { opened = pending.core->beginOpen(dir, pending, missingFileOK, options, round); }
      catch (const RequestInterrupted&) { throw; }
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
  if (!openBaseFile(dir, segment, primary, 0, missingFileOK, {.expectSynced = expectSynced})) return false;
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
    if (!openBaseFile(dir, segment, number, 0, missingFileOK, {.expectSynced = expectSynced})) return false;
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

void SegmentCore::listParts(const std::function<bool(std::string_view space, std::string_view field)>& data,
                            const std::function<void(const ListedPart&)>& visit) {
  // A part with no bytes asks nothing. A null location is not tested: file 0's
  // header and any part at file 0 offset 0 are real parts.
  auto emit = [&](field_parts::Slice slice, PartKind kind, std::string_view space, std::string_view field = {}) {
    if (slice.bytes) visit({slice, kind, space, field});
  };
  forEachBaseFile([&](uint32_t number, uint64_t) { emit(headerOf(number), PartKind::HEADER, {}); });
  emit({{Postings::PRIMARY_FILE, range.offset}, range.length}, PartKind::CATALOG, {});
  emit(catalog.versionRuns().slice, PartKind::VERSIONS, {});
  std::vector<std::tuple<std::string_view, int32_t, const DecodedFieldRecord*>> selected;
  for (size_t ordinal = 0; ordinal < spaces().size(); ++ordinal) {
    const auto& space = spaces()[ordinal];
    std::string_view path = space.path;
    emit(space.ownership.ends, PartKind::COLUMN_INDEX, path);
    emit(space.ownership.owners, PartKind::COLUMN_INDEX, path);
    auto* reader = spaceReader((SpaceOrdinal)ordinal);
    for (int32_t i = 0; i < reader->numFields(); ++i) {
      const auto* record = reader->fieldInfo(i);
      if (!record) continue;
      std::string_view name(record->name);
      auto navigation = [&](field_parts::Slice slice, PartKind kind) { emit(slice, kind, path, name); };
      navigation(record->termBlockOffsets(), PartKind::TERM_OFFSETS);
      navigation(record->termTrie(), PartKind::TERM_TRIE);
      if (const auto* number = record->numberColumn()) navigation(number->index(), PartKind::COLUMN_INDEX);
      navigation(record->ordBlockMetadata(space.maxDoc), PartKind::COLUMN_INDEX);
      if (!record->valueEnds()) navigation(record->endValueRanks(), PartKind::COLUMN_INDEX);
      navigation(record->owners(), PartKind::COLUMN_INDEX);
      if (record->points()) navigation(record->pointsDirectory(), PartKind::POINTS_INDEX);
      if (const auto* stored = record->stored()) {
        navigation(stored->names(), PartKind::STORED_INDEX);
        navigation(stored->firstDocs, PartKind::STORED_INDEX);
        navigation(stored->chunkOffsets, PartKind::STORED_INDEX);
      }
      navigation(record->idFilter(), PartKind::ID_FILTER);
      if (data(path, name)) selected.emplace_back(path, space.maxDoc, record);
    }
  }
  for (const auto& [path, maxDoc, record] : selected) {
    std::string_view name(record->name);
    auto extent = [&](field_parts::Slice slice, PartKind kind) { emit(slice, kind, path, name); };
    if (const auto* terms = record->terms()) {
      extent(terms->dictionaryBlocks(), PartKind::TERM_BLOCKS);
      for (const auto& run : terms->runs) {
        extent(run.docs, PartKind::DOCS);
        extent(run.positions, PartKind::POSITIONS);
      }
    }
    extent(record->docsBitmap(), PartKind::DOCS_BITMAP);
    extent(record->normsValues(maxDoc), PartKind::NORMS);
    if (const auto* number = record->numberColumn()) extent(number->blocks(), PartKind::COLUMN);
    if (const auto* ends = record->valueEnds()) {
      extent(record->frequentTerms(), PartKind::COLUMN);
      extent(ends->number.index(), PartKind::COLUMN_INDEX);
      extent(record->endValueRanks(), PartKind::COLUMN_INDEX);
      extent(ends->number.blocks(), PartKind::COLUMN);
    }
    if (const auto* ord = record->ordColumn()) extent(ord->values(), PartKind::COLUMN);
    if (const auto* bytes = record->bytesColumn()) {
      extent(bytes->values, record->type == FieldType::VECTOR ? PartKind::VECTORS : PartKind::COLUMN);
      extent(bytes->endOffsets, PartKind::COLUMN_INDEX);
      extent(bytes->ordValues(), PartKind::COLUMN);
    }
    if (const auto* points = record->points()) extent(points->leaves(), PartKind::POINTS);
    if (const auto* stored = record->stored()) {
      extent(stored->chunks(), PartKind::STORED);
      extent(stored->dictionary(), PartKind::STORED);
    }
  }
}

std::optional<IdFilter> SegmentCore::idFilter() {
  const auto* info = root.fieldInfo("id");
  auto part = info ? info->idFilter() : field_parts::Slice();
  if (!part) return std::nullopt;
  // Writers only write filters that parse, so one that does not is damaged.
  auto filter = IdFilter::parse(slice(part, PartKind::ID_FILTER));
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
  openPending(dir, std::span(&pending, 1), missingFileOK, {.expectSynced = expectSynced});
  return std::move(pending.core);
}

void SegmentCore::open(Directory& dir, std::span<const api::SegmentInfo> segments,
                       std::span<std::shared_ptr<SegmentCore>> cores, bool missingFileOK, OpenOptions options) {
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
  openPending(dir, opens, missingFileOK, options);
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
