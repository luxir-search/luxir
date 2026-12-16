// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "PostingsReader.h"
#include "SegmentCatalog.h"
#include "CatalogRange.h"
#include "IdFilter.h"
#include "VersionRuns.h"
#include <functional>
#include <span>
#include <array>
#include "luxir/store/Directory.h"
#include "luxir/store/ResourceReadScope.h"
#include "luxir/util/SharedLazyCell.h"

namespace luxir {
class OwnershipShape;
class ReadScopeAccess;
struct ScopedReadPin;
namespace api { struct SegmentInfo; }

// Immutable segment bundle. Shared across snapshots and with the writer;
// liveness and overlays belong to the snapshot, not these base files.
class SegmentCore {
public:
  struct TypedSlice {
    field_parts::Slice slice;
    PartKind kind;
  };

  struct Source {
    CatalogRange range;
    int32_t maxDoc = 0;
    std::vector<uint64_t> files;  // Expected size by file number, zero when absent.
  };

private:
  friend class PostingsReader;
  friend class OwnershipShape;
  // Indexed by physical filenum and intentionally sparse. Segment finalize
  // folds buffered streams without renaming survivors, which keeps already
  // spilled filesystem/object-store keys stable.
  struct BaseFile {
    std::shared_ptr<InputFile> file;
    uint64_t size = 0;  // Read once at open; checked against the manifest when it records one.
  };
  std::vector<BaseFile> files;
  bool cachedBaseImages = false;
  ResourceReadScope catalogReads; // Pins only the catalog, never open headers or reader parts.
  SegmentCatalog catalog;
  CatalogRange range;
  // Built on first use. A build that throws publishes nothing, so the next
  // use retries it.
  struct VersionResource {
    std::shared_ptr<InputFile> file;
    ResourceReadScope reads;
    VersionRuns view;
    explicit VersionResource(const SegmentCore& core);
  };
  mutable SharedLazyCell<VersionResource> versions;

  const uint64_t segId;
  const uint64_t creatorEpoch;
  struct ChildSpace;
  std::vector<std::unique_ptr<ChildSpace>> children;
  PostingsReader root;

  struct PendingOpen;
  struct OpenRound;

  SegmentCore(uint64_t segId, uint64_t creatorEpoch);
  bool openBaseFile(Directory& dir, std::string_view segment, uint32_t number, uint64_t expected,
                    bool missingFileOK, OpenOptions options);
  static void openPending(Directory& dir, std::span<PendingOpen> opens, bool missingFileOK, OpenOptions options);
  bool beginOpen(Directory& dir, PendingOpen& pending, bool missingFileOK, OpenOptions options, OpenRound& round);
  void finishOpen(const PendingOpen& pending, OpenRound& round);
  bool initializeFromFiles(Directory& dir, bool missingFileOK, bool expectSynced);
  void initializeSpaces();
  ReadView pinSlice(InputFile& file, field_parts::Slice part, PartKind kind);
  template <typename TryCover>
  bool tryAdjacentSlices(std::span<const TypedSlice> parts, std::span<ReadView> views, TryCover&& tryCover);
  void pinAdjacent(InputFile& file, std::span<const TypedSlice> parts, std::span<ReadView> views);
  const VersionRuns& buildVersionRuns() const;
  const OwnershipShape* buildOwnership(SpaceOrdinal child) const;

public:
  static Source source(uint64_t id, uint64_t epoch, CatalogRange range, int32_t maxDoc,
                       std::span<const FileDescriptor> files);
  static std::shared_ptr<SegmentCore> create(Directory& dir, const api::SegmentInfo& segment,
                                            bool missingFileOK = false, bool expectSynced = false);
  static std::shared_ptr<SegmentCore> create(Directory& dir, uint64_t segId, uint64_t creatorEpoch,
                                            const Source& source, bool missingFileOK = false,
                                            bool expectSynced = false);
  static std::shared_ptr<SegmentCore> create(Directory& dir, uint64_t segId, uint64_t creatorEpoch,
                                            bool missingFileOK = false, bool expectSynced = false);
  // Opens together each segment whose entry in `cores` is null, and stores
  // its core there. Every file's header and every file 0's catalog go out in
  // one round of batches before any catalog is decoded. The segments fail in
  // order, as if opened one at a time: the first that fails throws, naming
  // the segment, and from the first with a missing file (when missingFileOK
  // is set) the entries stay null.
  static void open(Directory& dir, std::span<const api::SegmentInfo> segments,
                   std::span<std::shared_ptr<SegmentCore>> cores, bool missingFileOK = false,
                   OpenOptions options = {});
  explicit SegmentCore(Directory& dir, uint64_t segId, uint64_t creatorEpoch);
  ~SegmentCore();
  SegmentCore(const SegmentCore&) = delete;
  SegmentCore& operator=(const SegmentCore&) = delete;

  std::span<const SpaceDescriptor> spaces() const noexcept { return catalog.rowSpaces(); }
  bool hasCachedBaseImages() const noexcept { return cachedBaseImages; }
  const CatalogRange& catalogRange() const noexcept { return range; }
  std::optional<SpaceOrdinal> spaceOrdinal(std::string_view path) const noexcept;
  PostingsReader* spaceReader(SpaceOrdinal ordinal) noexcept;
  PostingsReader* spaceReader(std::string_view path) noexcept;
  // The child space's ownership shape, null for the root or an absent space.
  // Built on first use, which may acquire its columns and throws
  // SegmentCorruptError when they are invalid.
  const OwnershipShape* ownership(SpaceOrdinal child) const;
  const OwnershipShape* ownership(std::string_view path) const;

  std::string segmentName() const { return Postings::segmentKey(segId, creatorEpoch); }

  uint64_t id() const noexcept { return segId; }
  uint64_t epoch() const noexcept { return creatorEpoch; }
  PostingsReader& rootReader() noexcept { return root; }
  const PostingsReader& rootReader() const noexcept { return root; }
  // The part versionRuns() acquires on first use. Empty when the runs are built or the segment has none.
  field_parts::Slice versionRunsPart() const {
    return versions.peek() ? field_parts::Slice{} : catalog.versionRuns().slice;
  }
  // Built on first use, which may acquire the version runs part.
  const VersionRuns& versionRuns() const {
    auto* built = versions.peek();
    return built ? built->view : buildVersionRuns();
  }

  // The root "id" field's membership filter, or none when the segment wrote no
  // filter part. Throws SegmentCorruptError when the part does not parse.
  std::optional<IdFilter> idFilter();

  // A part of the segment's files, as listParts() lists it.
  struct ListedPart {
    field_parts::Slice slice;
    PartKind kind;
    std::string_view space;  // Row space path, empty for the root.
    std::string_view field;  // Empty for a part of the segment rather than of a field.
  };
  // Visits the file headers, the catalog and version runs, each row space's
  // ownership columns, and each field's navigation parts (isMetadata kinds);
  // with `data` accepting a field, also its data parts. Built on the decoded
  // catalog, so it reads nothing from storage. A slice is listed when
  // Slice::has_value(), so a header at file 0 offset 0 is listed while an
  // absent part is not. Parts may overlap (a run's docs lie within a field's
  // postings).
  void listParts(const std::function<bool(std::string_view space, std::string_view field)>& data,
                 const std::function<void(const ListedPart&)>& visit);

  void forEachBaseFile(auto&& visit) const {
    for (uint32_t number = 0; number < files.size(); ++number) {
      if (files[number].file) visit(number, files[number].size);
    }
  }

  // Total bytes in the physical base-segment files this core owns.
  uint64_t sizeInBytes() const noexcept {
    uint64_t total = 0;
    forEachBaseFile([&](uint32_t, uint64_t bytes) {
      total = bytes > std::numeric_limits<uint64_t>::max() - total
          ? std::numeric_limits<uint64_t>::max() : total + bytes;
    });
    return total;
  }

  InputFile* getFile(uint32_t fnum) {
    assert(fnum < files.size());
    assert(files[fnum].file != nullptr);
    return files[fnum].file.get();
  }

  ReadPart part(field_parts::Slice slice, PartKind kind) {
    return ReadPart(*getFile(slice.location.filenum()), slice.location.offset(), slice.bytes, kind);
  }

  bool isCached(field_parts::Slice slice) {
    return !getFile(slice.location.filenum())->directImage;
  }

  // Pins one covering extent without waiting; each adjacent part keeps its own kind check.
  bool tryAdjacentSlices(ReadScopeAccess& pins, std::span<const TypedSlice> parts, std::span<ReadView> views,
                         ScopedReadPin* loan = nullptr);

  // Direct images return their address before any scope or thread-local access.
  ReadView slice(field_parts::Slice part, PartKind kind) {
    auto number = part.location.filenum();
    assert(number < files.size());
    const auto& base = files[number];
    assert(base.file);
    if (base.file->directImage) {
      return base.file->directView(part.location.offset(), part.bytes);
    }
    return pinSlice(*base.file, part, kind);
  }

  // Catalog layout supplies adjacency; views borrow the same owner as slice().
  [[gnu::always_inline]] void adjacentSlices(std::span<const TypedSlice> parts, std::span<ReadView> views) {
    assert(parts.size() == views.size());
    if (parts.empty()) return;
    auto* file = getFile(parts.front().slice.location.filenum());
#ifndef NDEBUG
    for (size_t i = 1; i < parts.size(); ++i) {
      assert(parts[i].slice.location == parts[i - 1].slice.end());
    }
#endif
    if (file->directImage) {
      const auto& last = parts.back().slice;
      // Ordered adjacency makes checking the last end sufficient for the covering extent.
      auto tail = file->directView(last.location.offset(), last.bytes);
      for (size_t i = 0; i < parts.size(); ++i) {
        const auto& part = parts[i].slice;
        views[i] = {tail.data() - (last.location.offset() - part.location.offset()), (size_t)part.bytes};
      }
      return;
    }
    pinAdjacent(*file, parts, views);
  }

  template<size_t N>
  std::array<ReadView, N> adjacentSlices(const std::array<TypedSlice, N>& parts) {
    std::array<ReadView, N> views;
    adjacentSlices(parts, views);
    return views;
  }

};

} // namespace luxir
