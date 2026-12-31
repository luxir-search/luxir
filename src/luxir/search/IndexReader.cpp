// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "IndexReader.h"
#include "luxir/index/SegmentOverlayRegistry.h"
#include "luxir/reader/TermMembership.h"
#include "luxir/store/Manifest.h"
#include "luxir/index/CommitSnapshot.h"
#include "luxir/index/LiveDocsWriter.h"
#include "luxir/index/MergeCompatibility.h"
#include "luxir/reader/DocsReader.h"
#include "luxir/reader/FieldMetadataMemory.h"
#include "luxir/reader/FrequentTerms.h"
#include "luxir/index/IndexSortEligibility.h"
#include "luxir/schema/ValueEndsName.h"
#include "luxir/reader/Postings.h"
#include "luxir/reader/OwnershipMapper.h"
#include "luxir/reader/ReaderErrors.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/schema/Schema.h"
#include "luxir/schema/SchemaCache.h"
#include "luxir/store/OperationReadScope.h"
#include "luxir/store/ReadAdvice.h"
#include "luxir/store/ReadRound.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/RequestControl.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/MemPool.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"

#include "luxir/api/padded_input.h"
#include "luxir/api/luxir_index.hpp"
#include <boost/unordered/unordered_flat_map.hpp>
#include <algorithm>
#include <cstring>
#include <bit>
#include <cstring>
#include <map>
#include <memory_resource>
#include <set>
#include <span>

#include "OrdMapImpl.h"

namespace luxir {

namespace {

std::string segmentAuxKey(uint64_t segId, std::string_view name) {
  std::string key = std::to_string(segId);
  key.push_back(':');
  key.append(name);
  return key;
}

} // namespace

DomainHandle canonicalLiveDomain(DomainHandle domain) {
  if (!domain.get()) return domain;
  assert(domain.scope());
  const auto& segment = *domain.scope();
  auto [minimum, maximum] = segment.liveCountBounds();
  if (minimum != maximum || domain.get()->cachedCard() != minimum) return domain;
  if (minimum == segment.maxDoc()) return DomainHandle().scoped(segment);
  auto live = segment.liveDocsShared();
  if (domain.get() == &live->docset() && domain.isDeliverable()) return domain;
  return DomainHandle::pinned(&live->docset(), live).scoped(segment);
}

std::shared_ptr<SegmentOverlay> SegmentOverlay::open(Directory& dir, const luxir::api::AuxIndexInfo& entry,
                                                     std::string segment, bool missingFileOK, OpenOptions options) {
  // Callers skip unknown kinds first.
  const auto* row = findOverlayKind(entry.kind);
  if (!row) throw std::logic_error(std::format("Unknown overlay kind '{}' for '{}'", entry.kind, entry.name));
  std::vector<std::shared_ptr<InputFile>> files;
  files.reserve(entry.files.size());
  for (const auto& descriptor : entry.files) {
    // Overlay files were synced before the manifest naming them was published.
    options.size = descriptor.size;
    auto file = dir.openFile(descriptor.name, options);
    if (!file) {
      if (missingFileOK) {
        IREADER_DEBUG("Overlay file {} missing for '{}', will retry", descriptor.name, entry.name);
        return nullptr;
      }
      throw std::filesystem::filesystem_error(
          std::format("Missing overlay file '{}' for overlay '{}'", descriptor.name, entry.name),
          std::make_error_code(std::errc::no_such_file_or_directory));
    }
    files.push_back(std::move(file));
  }
  return std::make_shared<SegmentOverlay>(fromWire(entry), *row, std::move(segment),
                                          std::move(files));
}

std::shared_ptr<AuxReader> SegmentOverlay::get() {
  return reader.getOrCreate([this]() -> std::shared_ptr<AuxReader> {
    std::pmr::monotonic_buffer_resource arena;
    auto entry = toWire(info, arena);
    try {
      std::shared_ptr<AuxReader> opened;
      {
        // Parts the open reads but does not keep are released when it returns.
        OperationReadScope staging;
        ReadRound round(staging.scope);
        opened = row->openOverlay(*row, files, entry, segment, round);
      }
      // A kind that opens nothing has nothing to serve: treated as invalid
      // bytes, so an advisory overlay is cached as unusable, not just absent.
      if (!opened) corruptSegment(segment, std::format("overlay '{}' (kind '{}') opened no reader", info.name, info.kind));
      return opened;
    } catch (const SegmentCorruptError& e) {
      if (row->policy != OverlayPolicy::ADVISORY) throw;
      LOG_WARN("Advisory overlay '{}' is unusable and reads as absent: {}", info.name, e.what());
      unusable.store(true, std::memory_order_relaxed);
      return nullptr;
    }
  });
}

bool SegmentOverlay::provesTerms() const noexcept {
  return row->plugin != nullptr && row->plugin->termMembership;
}

bool Segment::membershipProvesAbsent(std::string_view field, std::string_view term, FailedOverlays& failed,
                                     std::string* why) const noexcept {
  try {
    for (const auto& overlay : sharedOverlays) {
      if (!overlay->provesTerms() || failed.contains(overlay.get())) continue;
      std::shared_ptr<AuxReader> reader;
      try {
        reader = overlay->get();  // null: advisory overlay with invalid bytes
      } catch (const std::bad_alloc&) {
        throw;
      } catch (const std::exception& e) {
        LOG_DEBUG("Overlay '{}' proves nothing for this request: {}", overlay->name(), e.what());
        failed.insert(overlay.get());
      } catch (...) {
        failed.insert(overlay.get());
      }
      const auto* membership = reader ? reader->termMembership() : nullptr;
      if (membership == nullptr || !membership->provesAbsent(field, term)) continue;
      if (why != nullptr) why->assign(membership->label());
      return true;
    }
  } catch (const std::bad_alloc&) {
    // Out of memory proves nothing, and is not remembered.
  }
  return false;
}

LiveDocs::LiveDocs(std::shared_ptr<InputFile> file, uint64_t bitmapOffset, int32_t maxDoc, int32_t numLive)
    : deleteFile(std::move(file)),
      docSet(FixedBitSet((uint64_t*)reads.scope.pin(ReadPart(*deleteFile, bitmapOffset,
          FixedBitSet::sizeInWords(maxDoc) * sizeof(uint64_t), PartKind::LIVE_DOCS).whole()).data(), maxDoc), numLive) {}

LiveDocs::LiveDocs(std::unique_ptr<uint64_t[]> words, int32_t maxDoc, int32_t numLive, LiveDocsMemory::Counter& counter)
    : ownedWords(std::move(words)), docSet(FixedBitSet(ownedWords.get(), maxDoc), numLive), memory(&counter) {
  counter.add(heapBytes());
}

LiveDocs::~LiveDocs() {
  if (memory) memory->remove(heapBytes());
  for (const auto& [name, view] : rankLiveViews) liveDocsMemory.views.remove(rankLiveBytes(name, *view));
  if (!valueEndsCoverage.empty())
    liveDocsMemory.views.remove(valueEndsCoverage.capacity() * sizeof(ValueEndsCoverageEntry));
  for (const auto& entry : valueEndsCoverage) liveDocsMemory.views.remove(entry.first.capacity());
}

std::shared_ptr<LiveDocs> ChildLiveDocs::get() {
  return value.getOrCreate([&]() -> std::shared_ptr<LiveDocs> {
    auto rootLive = root->shared();
    OwnershipMapper mapper(*core, "", path);
    int32_t count = core->spaceReader(path)->maxDoc();
    auto words = FixedBitSet::allocate(count, true);
    int32_t live = count;
    // Only dead roots decode individual ranges; all-live words need no mapping.
    for (int32_t word = 0; word < (int32_t)FixedBitSet::sizeInWords(rootLive->size()); word++) {
      int32_t end = (int32_t)std::min((int64_t)(word + 1) * 64, (int64_t)rootLive->size());
      uint64_t dead = ~rootLive->bitset().words[word];
      if (end & 63) dead &= (1ULL << (end & 63)) - 1;
      while (dead) {
        int32_t parent = word * 64 + (int32_t)std::countr_zero(dead);
        dead &= dead - 1;
        auto [first, last] = mapper.range(parent);
        live -= last - first;
        // Disjoint ranges clear each full child word at most once. Partial
        // words handle the family boundaries without visiting child rows.
        while (first < last && (first & 63)) {
          words[first >> 6] &= ~(1ULL << (first & 63));
          ++first;
        }
        int32_t fullEnd = last & ~63;
        if (first < fullEnd) {
          std::fill(words.get() + (first >> 6), words.get() + (fullEnd >> 6), 0);
          first = fullEnd;
        }
        if (first < last) words[first >> 6] &= ~((1ULL << (last - first)) - 1);
      }
    }
    auto result = live == count ? nullptr : std::make_shared<LiveDocs>(std::move(words), count, live, liveDocsMemory.views);
    knownCard.store(live, std::memory_order_release);
    return result;
  });
}

namespace {

struct LiveFile {
  std::shared_ptr<InputFile> file;  // Null when the file is missing.
  std::string name;
  std::string segment;
};

// Opens the live docs file of generation `liveGen`, whose manifest records
// `size` bytes; a file of another size is corrupt.
LiveFile openLiveFile(Directory& dir, uint64_t segId, uint64_t creatorEpoch, uint64_t liveGen, uint64_t liveEpoch,
                      uint64_t size, bool missingFileOK, OpenOptions options) {
  LiveFile live;
  live.segment = Postings::segmentKey(segId, creatorEpoch);
  live.name = Postings::getLiveDocsFileName(live.segment, liveGen, liveEpoch);
  // With the manifest's size, size() needs no request; see Directory::openFile.
  options.size = size;
  live.file = dir.openFile(live.name, options);
  if (!live.file) {
    if (missingFileOK) {
      IREADER_DEBUG("Delete file {} not found for segment s{} (liveGen={})", live.name, live.segment, liveGen);
      return live;
    }
    throw std::filesystem::filesystem_error(
        std::format("Delete file {} not found for segment s{} (liveGen={})", live.name, live.segment, liveGen),
        std::make_error_code(std::errc::no_such_file_or_directory));
  }
  auto actualSize = live.file->size();
  if (actualSize != size) {
    corruptSegment(live.segment, std::format("live docs file '{}': size {} differs from the manifest's {}",
                                             live.name, actualSize, size));
  }
  return live;
}

} // namespace

std::optional<FileDescriptor> SegmentLive::splitFiles(const api::SegmentInfo& segment,
                                                      std::vector<FileDescriptor>& baseFiles) {
  assert(baseFiles.empty());
  if (segment.live_gen ? segment.live_docs < 0 || segment.live_docs >= segment.max_doc
                       : segment.live_docs != segment.max_doc) {
    corruptSegment(Postings::segmentKey(segment.seg_id, segment.creator_epoch),
                   std::format("manifest records {} live of {} rows at live generation {}",
                               segment.live_docs, segment.max_doc, segment.live_gen));
  }
  if (!segment.live_gen) {
    baseFiles = fromWire(segment.files);
    return std::nullopt;
  }
  auto key = Postings::segmentKey(segment.seg_id, segment.creator_epoch);
  auto name = Postings::getLiveDocsFileName(key, segment.live_gen, segment.live_epoch);
  std::optional<FileDescriptor> live;
  baseFiles.reserve(segment.files.size());
  for (const auto& file : segment.files) {
    FileDescriptor descriptor{std::string(file.name), file.size, file.xxh3};
    if (file.name == name) {
      if (live) corruptSegment(key, std::format("duplicate live docs descriptor for '{}'", name));
      live = std::move(descriptor);
    } else {
      baseFiles.push_back(std::move(descriptor));
    }
  }
  if (!live || !live->size) {
    corruptSegment(key, std::format("missing or zero-sized live docs descriptor for '{}'", name));
  }
  return live;
}

SegmentLive::SegmentLive(std::shared_ptr<InputFile> file, std::string name, std::string segment, uint64_t fileSize,
                         int32_t maxDoc, int32_t liveCount)
    : file(std::move(file)),
      adviceFile(fileSize && fileSize <= MAX_ADVICE_FILE_BYTES && !ReadAdvice::isDirect(*this->file)
                     ? std::weak_ptr<InputFile>(this->file) : std::weak_ptr<InputFile>()),
      name(std::move(name)), segment(std::move(segment)), fileSize(fileSize), maxDoc(maxDoc), liveCount(liveCount) {}

uint64_t SegmentLive::adviceBytes() const noexcept {
  return !decoded() && !adviceFile.expired() ? fileSize : 0;
}

void SegmentLive::advise(ReadRound& round) const {
  if (decoded()) return;
  if (auto image = adviceFile.lock()) round.advise(ReadPart(*image, 0, fileSize, PartKind::LIVE_DOCS).whole());
}

std::shared_ptr<SegmentLive> SegmentLive::open(Directory& dir, uint64_t segId, uint64_t creatorEpoch, uint64_t liveGen,
                                               uint64_t liveEpoch, int32_t maxDoc, int32_t numLive, uint64_t size,
                                               bool missingFileOK, OpenOptions options) {
  assert(liveGen > 0 && maxDoc > 0 && numLive >= 0 && size > 0);
  auto live = openLiveFile(dir, segId, creatorEpoch, liveGen, liveEpoch, size, missingFileOK, options);
  if (!live.file) return nullptr;
  return std::make_shared<SegmentLive>(std::move(live.file), std::move(live.name), std::move(live.segment),
                                       size, maxDoc, numLive);
}

std::shared_ptr<LiveDocs> LiveDocs::create(Directory& dir, uint64_t segId, uint64_t creatorEpoch, uint64_t liveGen,
                                           uint64_t liveEpoch, int32_t maxDoc, int32_t numLive, uint64_t size,
                                           bool missingFileOK, bool expectSynced, const std::function<void(size_t)>& reserve) {
  assert(liveGen > 0 && maxDoc > 0 && numLive >= 0 && size > 0);
  auto live = openLiveFile(dir, segId, creatorEpoch, liveGen, liveEpoch, size, missingFileOK, {.expectSynced = expectSynced});
  return live.file ? decode(std::move(live.file), size, live.name, live.segment, maxDoc, numLive, reserve) : nullptr;
}

std::vector<IndexReader::ListedPart> IndexReader::listParts(std::span<const std::string_view> dataFields,
                                                            bool allData) {
  std::vector<ListedPart> parts;
  auto data = [&](std::string_view, std::string_view field) {
    return allData || std::ranges::find(dataFields, field) != dataFields.end();
  };
  for (auto& segment : segments()) {
    auto& core = segment.segmentCore();
    auto name = core.segmentName();
    core.listParts(data, [&](const SegmentCore::ListedPart& part) {
      parts.push_back({Postings::getIndexFileName(name, part.slice.location.filenum()), part.slice.location.offset(),
                       part.slice.bytes, part.kind, std::string(part.space), std::string(part.field)});
    });
  }
  return parts;
}

size_t IndexReader::warm(std::span<const std::string_view> dataFields, bool allData) {
  size_t advised = 0;
  auto data = [&](std::string_view, std::string_view field) {
    return allData || std::ranges::find(dataFields, field) != dataFields.end();
  };
  OperationReadScope operation;
  ReadFrameBinding binding(ReadFrame::independent(&operation.scope));
  ReadRound round(operation.scope);
  for (auto& segment : segments()) {
    auto& core = segment.segmentCore();
    core.listParts(data, [&](const SegmentCore::ListedPart& part) {
      try {
        round.advise(core.part(part.slice, part.kind).whole());
        ++advised;
      } catch (...) { /* A failed hint leaves the demand path available. */ }
    });
  }
  round.submit();
  return advised;
}

std::shared_ptr<LiveDocs> SegmentLive::shared() {
  return value.getOrCreate([this] {
    auto docs = LiveDocs::decode(file, fileSize, name, segment, maxDoc, liveCount);
    // A mapped bitmap keeps its own reference, and an expanded one is done with the file.
    file.reset();
    return docs;
  });
}

std::shared_ptr<LiveDocs> LiveDocs::decode(std::shared_ptr<InputFile> file, uint64_t size, std::string_view name,
                                           std::string_view segment, int32_t maxDoc, int32_t numLive,
                                           const std::function<void(size_t)>& reserve) {
  auto invalid = [&](std::string_view reason) {
    corruptSegment(segment, std::format("live docs file '{}': {}", name, reason));
  };
  constexpr auto headerSize = Postings::LUXIR_HEADER.size() + sizeof(uint64_t) + sizeof(int32_t) + sizeof(int32_t);
  if (size < headerSize) invalid(std::format("too small: {} bytes", size));
  OperationReadScope operation;
  auto bytes = operation.scope.pin(ReadPart(*file, 0, size, PartKind::LIVE_DOCS).whole());
  InputStream in(bytes.data(), bytes.data() + bytes.size());
  if (std::memcmp(in.ptr(), Postings::LUXIR_HEADER.data(), Postings::LUXIR_HEADER.size()) != 0) {
    invalid("invalid magic number");
  }
  in.skip(Postings::LUXIR_HEADER.size());
  uint64_t format = (uint64_t)in.readLong();
  int32_t fileMaxDoc = in.readInt();
  int32_t fileLive = in.readInt();
  if (format != LiveDocsWriter::DENSE && format != LiveDocsWriter::SPARSE) {
    invalid(std::format("unsupported format {}", format));
  }
  if (fileMaxDoc != maxDoc) invalid(std::format("maxDoc {} differs from the segment's {}", fileMaxDoc, maxDoc));
  if (fileLive < 0 || fileLive > maxDoc) invalid(std::format("invalid live count {} (maxDoc={})", fileLive, maxDoc));
  if (fileLive != numLive) {
    invalid(std::format("live count {} differs from the manifest's {}", fileLive, numLive));
  }
  int32_t numDeleted = maxDoc - numLive;
  uint64_t expectedSize = (uint64_t)in.offset() + (format == LiveDocsWriter::SPARSE
      ? (uint64_t)numDeleted * sizeof(uint32_t)
      : FixedBitSet::sizeInWords(maxDoc) * sizeof(uint64_t));
  if (size != expectedSize) invalid(std::format("size {} bytes, expected {}", size, expectedSize));

  IREADER_DEBUG("Loaded {} deleted documents from {} for segment s{}, {} live docs",
                numDeleted, name, segment, numLive);

  if (format == LiveDocsWriter::SPARSE) {
    // Expand the sorted deleted ids into an owned bitmap; the operation releases all source pins.
    if (reserve) reserve(sizeof(LiveDocs) + FixedBitSet::sizeInWords(maxDoc) * sizeof(uint64_t));
    auto words = FixedBitSet::allocate(maxDoc, true);
    const char* ids = in.ptr();
    int64_t prev = -1;
    for (int32_t i = 0; i < numDeleted; i++) {
      uint32_t doc;
      std::memcpy(&doc, ids + (size_t)i * sizeof(uint32_t), sizeof(doc));
      if ((int64_t)doc <= prev || doc >= (uint32_t)maxDoc) {
        invalid(std::format("invalid deleted doc {} at {} (previous {}, maxDoc={})", doc, i, prev, maxDoc));
      }
      words[doc >> 6] &= ~(1ULL << (doc & 63));
      prev = doc;
    }
    return std::make_shared<LiveDocs>(std::move(words), maxDoc, numLive, liveDocsMemory.sparseRoots);
  }

  // Pin the resident bitmap into its persistent owner before the operation releases it.
  return std::make_shared<LiveDocs>(std::move(file), in.offset(), maxDoc, numLive);
}


namespace {

ReaderCaches inherited(ReaderCaches caches, const ReaderCaches& previous) {
  if (!caches.filters) caches.filters = previous.filters;
  if (!caches.termHeads) caches.termHeads = previous.termHeads;
  if (!caches.wordRows) caches.wordRows = previous.wordRows;
  if (!caches.columnCodes) caches.columnCodes = previous.columnCodes;
  return caches;
}

} // namespace

IndexReader::IndexReader(OpenedSnapshot opened, const IndexReader* previous, ReaderCaches caches)
  : snapshot(std::make_shared<Snapshot>(std::move(opened),
                                        previous ? inherited(std::move(caches), previous->snapshot->caches) : std::move(caches))),
    space(snapshot->core->root) {}

IndexReader::IndexReader(std::shared_ptr<Snapshot> snapshot, std::shared_ptr<SpaceState> space)
  : snapshot(std::move(snapshot)), space(std::move(space)) {}

std::shared_ptr<IndexReader> IndexReader::view(std::string_view path) {
  std::lock_guard lock(snapshot->viewsMutex);
  if (auto self = weak_from_this().lock()) snapshot->views[std::string(this->path())] = self;
  auto& cached = snapshot->views[std::string(path)];
  if (auto reader = cached.lock()) return reader;
  if (path == this->path()) {
    if (auto reader = weak_from_this().lock()) {
      cached = reader;
      return reader;
    }
  }
  auto reader = std::shared_ptr<IndexReader>(new IndexReader(snapshot, snapshot->core->space(path)));
  cached = reader;
  return reader;
}

IndexReader::IndexReader(Directory& dir, const CommitSnapshot& snapshot, IndexReader* previousReader,
                         ReaderCaches caches)
  : IndexReader(openSnapshot(dir, previousReader, snapshot.schema, snapshot.bytes, snapshot.openCores),
                previousReader, std::move(caches)) {}

IndexReader::IndexReader(Directory& dir, IndexReader* previousReader, ReaderCaches caches)
  : IndexReader(openSnapshot(dir, previousReader, nullptr, nullptr), previousReader, std::move(caches)) {}

IndexReader::OpenedSnapshot IndexReader::openSnapshot(Directory& dir, const IndexReader* previousReader,
                                                std::shared_ptr<Schema> preferredSchema,
                                                std::shared_ptr<const std::vector<std::byte>> manifest,
                                                std::span<const std::weak_ptr<SegmentCore>> published) {
  const OpenOptions fileOptions = {.expectSynced = true, .allowDeferredMissing = (bool)manifest};
  assert(published.empty() || manifest);  // aligned with that manifest's segments
  auto core = std::make_shared<PhysicalCore>();
  const auto* previous = previousReader ? previousReader->snapshot->core.get() : nullptr;
  core->root = std::make_shared<SpaceState>();
  auto& segs = core->bundles;
  auto& auxReadersList = core->auxReadersList;
  auto& totalMaxDoc = core->root->totalMaxDoc;
  auto& livedocs = core->root->livedocs;
  uint64_t commitTimeUs = 0;
  uint64_t indexGen = 0;
  std::shared_ptr<Schema> schema;
  // because old segments could be merged away before we have a chance to read them, we need
  // to check if there is a new index info file and retry the open if so.
  // This could be optimized by saving the segments we did read properly in case they are still in the index.
  uint64_t lastCommitTime = 0;
  bool retry = false;

  // Index previous reader's aux readers by name for cheap reuse when the new
  // commit carried the entry forward (same gen + built_core_gen).  FAISS
  // deserialization is the expensive part; reuse keeps reopens cheap.
  boost::unordered_flat_map<std::string, std::shared_ptr<AuxReader>> prevAuxByName;
  boost::unordered_flat_map<std::string, std::shared_ptr<SegmentOverlay>> prevSegAuxByKey;
  if (previous) {
    assert(previous->segmentFiles.size() == previous->bundles.size());
    for (const auto& r : previous->auxReadersList) {
      prevAuxByName.emplace(std::string(r->getName()), r);
    }
    for (const auto& seg : previous->bundles) {
      for (const auto& overlay : seg.aux) {
        prevSegAuxByKey.emplace(segmentAuxKey(seg.info.seg_id, overlay->name()), overlay);
      }
    }
  }

  do {
    if (retry) {
      IREADER_DEBUG("Retrying IndexReader open");
      segs.clear();
      auxReadersList.clear();
      totalMaxDoc = 0;
      livedocs = 0;
      retry = false;
    }

    // Non-owning IndexInfo view; its repeated messages and padded input copy live in
    // indexInfoArena, which is alive through the loop.
    std::pmr::monotonic_buffer_resource indexInfoArena;
    luxir::api::IndexInfo indexInfo;

    auto bytes = manifest ? manifest : Manifest::load(dir).bytes;
    if (!bytes) {
      schema = preferredSchema ? preferredSchema : Schema::createDefaultSchema();
    } else {
      indexInfo = Manifest::decode(bytes, indexInfoArena);
      if (!indexInfo.schema || indexInfo.incarnation.empty()) {
        throw std::runtime_error("Incomplete commit manifest");
      }
      core->incarnation = indexInfo.incarnation;
      if (previous && previous->incarnation != indexInfo.incarnation) {
        previous = nullptr;
        prevAuxByName.clear();
        prevSegAuxByKey.clear();
      }
      if (preferredSchema && preferredSchema->binding == SchemaBinding(*indexInfo.schema)) {
        schema = preferredSchema;
      } else if (previous && previousReader->schema()->binding == SchemaBinding(*indexInfo.schema)) {
        schema = previousReader->schema();
      } else {
        SchemaCache schemas; // standalone readers have no node owner
        schema = schemas.load(dir, indexInfo, fileOptions.allowDeferredMissing);
      }
      indexGen = indexInfo.index_gen;
      core->segmentFiles.clear();
      core->auxFiles.clear();
      for (size_t i = 0; i < indexInfo.segments.size(); ++i) {
        const auto& segment = indexInfo.segments[i];
        auto& files = core->segmentFiles.emplace_back();
        files.segId = segment.seg_id;
        if (!segment.index_sort.empty()) {
          IndexSortPtr old;
          if (previous) {
            if (i < previous->segmentFiles.size() && previous->segmentFiles[i].segId == segment.seg_id) {
              old = previous->segmentFiles[i].sort;
            } else if (auto* bundle = previous->bundle(segment.seg_id)) {
              old = bundle->info.sort;
            }
          }
          files.sort = indexSortFromManifest(segment.index_sort, old);
        }
        files.catalog = catalogRangeFromManifest(segment.catalog);
        files.maxDoc = segment.max_doc;
        files.liveDocs = SegmentLive::splitFiles(segment, files.files);
        for (const auto& overlay : segment.overlays) files.overlays.push_back(fromWire(overlay.files));
      }
      for (const auto& aux : indexInfo.aux_indexes) core->auxFiles.push_back(fromWire(aux.files));
      if (previous && previous->segmentFiles == core->segmentFiles && previous->auxFiles == core->auxFiles) {
        return {previousReader->snapshot->core, std::move(schema), indexInfo.commit_time, indexGen};
      }
      commitTimeUs = indexInfo.commit_time;
      core->coreGeneration = indexInfo.core_gen;
      core->commitTime = commitTimeUs;
      bool missingFileOK = !manifest; // Allow missing files on first attempt
      IREADER_DEBUG("\tOpening IndexReader, commitTime={} nSegs={} gen={}", indexInfo.commit_time,
                    indexInfo.segments.size(), indexInfo.index_gen);
      if (commitTimeUs == lastCommitTime) {
        // No new commit, continue with missingFileOK=false so we get proper exceptions
        IREADER_DEBUG("Retry index open did not get new IndexInfo file, will try with missingFileOK=false.");
        missingFileOK = false; // On retry, we expect files to be present
      }
      lastCommitTime = commitTimeUs;

      // Every holder of a physical segment shares one open SegmentCore.
      // The publisher's (the writer's) comes first: it opened the segment for
      // deletes, a merge or an overlay build, possibly while a reader opened
      // it too, so preferring it converges all holders by the next reopen.
      // Then the previous snapshot's, when the base files are identical (a
      // delete or overlay commit leaves them unchanged); without descriptors
      // the identity is unknown and nothing is shared. The rest open together,
      // so their headers and catalogs are acquired in one round.
      std::vector<std::shared_ptr<SegmentCore>> segmentCores(indexInfo.segments.size());
      std::vector<const PhysicalCore::Bundle*> prevSegs(indexInfo.segments.size());
      for (size_t i = 0; i < indexInfo.segments.size(); i++) {
        const auto& segment = indexInfo.segments[i];
        const auto& files = core->segmentFiles[i];
        const auto* prevSeg = prevSegs[i] = previous ? previous->bundle(segment.seg_id) : nullptr;
        const auto* prevFiles = prevSeg ? &previous->segmentFiles[(size_t)prevSeg->ord] : nullptr;
        auto& segmentCore = segmentCores[i];
        if (i < published.size()) {
          segmentCore = published[i].lock();
          if (segmentCore && (segmentCore->rootReader().maxDoc() != segment.max_doc
                              || segmentCore->catalogRange() != files.catalog)) segmentCore = nullptr;
        }
        if (!segmentCore && prevSeg && !files.files.empty() && prevFiles->files == files.files
            && prevFiles->catalog == files.catalog && prevFiles->maxDoc == segment.max_doc) {
          segmentCore = prevSeg->core;
        }
      }
      SegmentCore::open(dir, indexInfo.segments, segmentCores, missingFileOK, fileOptions);

      segs.reserve(indexInfo.segments.size());
      for (int i = 0; i < (int)indexInfo.segments.size(); i++) {
        const auto& segment = indexInfo.segments[i];
        uint64_t segId = segment.seg_id;
        uint64_t liveGen = segment.live_gen;
        int32_t nDocs = segment.max_doc;
        const auto& files = core->segmentFiles[i];

        // Live docs carry over when the generation's file is unchanged.
        const auto* prevSeg = prevSegs[(size_t)i];
        const auto* prevFiles = prevSeg ? &previous->segmentFiles[(size_t)prevSeg->ord] : nullptr;
        auto segmentCore = std::move(segmentCores[i]);
        if (!segmentCore) {
          // Failed to create SegmentCore (segment files not found) - trigger retry
          retry = true;
          break; // Break out of the segments loop to retry
        }

        // Opened here and decoded on first use; the live count is the manifest's.
        std::shared_ptr<SegmentLive> liveDocs;
        if (files.liveDocs && prevSeg && prevSeg->live && prevFiles->liveDocs == files.liveDocs) {
          liveDocs = prevSeg->live;
        } else if (files.liveDocs) {
          liveDocs = SegmentLive::open(dir, segId, segment.creator_epoch, liveGen, segment.live_epoch, nDocs,
                                       segment.live_docs, files.liveDocs->size, missingFileOK, fileOptions);
          if (!liveDocs) {
            // Failed to create LiveDocs (delete file not found) - trigger retry
            retry = true;
            break; // Break out of the segments loop to retry
          }
        }
        // If liveGen == 0, liveDocs remains nullptr (no deletes)

        // Overlay files are opened here and their readers on first use.
        std::vector<std::shared_ptr<SegmentOverlay>> segmentAuxReaders;
        segmentAuxReaders.reserve(segment.overlays.size());
        for (int j = 0; j < (int)segment.overlays.size(); j++) {
          const auto& info = segment.overlays[j];
          if (!SegmentOverlay::knownKind(info.kind)) {
            IREADER_DEBUG("Skipping unknown overlay kind '{}' for '{}'", info.kind, info.name);
            continue;
          }

          auto prevIt = prevSegAuxByKey.find(segmentAuxKey(segId, info.name));
          if (prevIt != prevSegAuxByKey.end()
              && prevIt->second->gen() == info.gen
              && prevIt->second->builtCoreGen() == info.built_core_gen) {
            IREADER_DEBUG("Reusing segment overlay '{}' for seg=s{} (gen={}) from previous IndexReader",
                          info.name, Postings::segmentKey(segId, segment.creator_epoch), info.gen);
            segmentAuxReaders.push_back(prevIt->second);
            continue;
          }

          auto overlay = SegmentOverlay::open(dir, info, Postings::segmentKey(segId, segment.creator_epoch),
                                              missingFileOK, fileOptions);
          if (!overlay) {
            IREADER_DEBUG("Segment overlay file missing for '{}' seg=s{} - triggering retry",
                          info.name, Postings::segmentKey(segId, segment.creator_epoch));
            retry = true;
            break;
          }
          segmentAuxReaders.push_back(std::move(overlay));
        }
        if (retry) break;

        // The previous snapshot's reader is shared while the map is the same and
        // nothing it opened or read failed; a reader that failed is retried. A
        // new one takes handles on its files and reads nothing yet.
        std::shared_ptr<SourceReader> source;
        if (segment.source_gen != 0) {
          auto mapName = Postings::getSourceMapFileName(Postings::segmentKey(segId, segment.creator_epoch), segment.source_gen);
          if (prevSeg && prevSeg->source && prevSeg->source->healthy() && prevSeg->source->name() == mapName) {
            source = prevSeg->source;
          } else {
            source = std::make_shared<SourceReader>(dir, std::move(mapName), nDocs, files.files, fileOptions.allowDeferredMissing);
          }
        }

        Segment::SegmentInfo segmentInfo;
        segmentInfo.seg_id = segId;
        segmentInfo.live_gen = liveGen;
        segmentInfo.source_gen = segment.source_gen;
        segmentInfo.schema = segment.schema.version;
        segmentInfo.min_version = segment.min_version;
        segmentInfo.max_version = segment.max_version;
        segmentInfo.max_doc = nDocs;
        segmentInfo.commit_time = segment.commit_time;
        segmentInfo.live_docs = segment.live_docs;
        segmentInfo.sort = files.sort;

        auto childLives = prevSeg && prevSeg->core == segmentCore && prevSeg->live == liveDocs
            ? prevSeg->childLives : liveDocs && segmentCore->spaces().size() > 1
                ? std::make_shared<PhysicalCore::ChildLives>() : nullptr;
        segs.push_back({std::move(segmentCore), std::move(liveDocs),
                        std::move(segmentAuxReaders), segmentInfo, i, std::move(childLives), std::move(source)});
        assert(nDocs == segs.back().core->rootReader().maxDoc());
      }

      // Aux indexes: open inside the same retry loop so a missing aux file
      // converts to a re-parse of IndexInfo (writer deletes orphaned aux files
      // only after publishing the new IndexInfo, so the retry will see a
      // referenceable list).  Unknown-kind entries are skipped silently.
      if (!retry) {
        for (int i = 0; i < (int)indexInfo.aux_indexes.size(); i++) {
          const auto& info = indexInfo.aux_indexes[i];

          // Reuse from the previous reader when name + gen + built_core_gen
          // all match - the writer carry-forward logic guarantees the files
          // are byte-identical in that case.
          auto prevIt = prevAuxByName.find(std::string(info.name));
          if (prevIt != prevAuxByName.end()
              && prevIt->second->getGen() == info.gen
              && prevIt->second->getBuiltCoreGen() == info.built_core_gen) {
            IREADER_DEBUG("Reusing aux reader '{}' (gen={}) from previous IndexReader",
                          info.name, info.gen);
            auxReadersList.push_back(prevIt->second);
            continue;
          }

          // Dispatch by kind.  Unknown kinds are silently skipped so older
          // binaries can read indexes that contain newer aux kinds.
          const auto* row = findOverlayKind(info.kind);
          if (!row || !row->openAux) {
            IREADER_DEBUG("Skipping unknown aux kind '{}' for '{}'", info.kind, info.name);
            continue;
          }
          std::shared_ptr<AuxReader> aux = row->openAux(dir, info, missingFileOK, fileOptions);

          if (!aux) {
            IREADER_DEBUG("Aux file missing for '{}' - triggering retry", info.name);
            retry = true;
            break;
          }
          auxReadersList.push_back(std::move(aux));
        }
      }
    }
  }
  while (retry);

  core->segOrds.reserve(segs.size());
  for (const auto& seg : segs) core->segOrds.emplace_back(seg.info.seg_id, seg.ord);
  std::ranges::sort(core->segOrds);

  // Base-segment metadata is unchanged by deletes and overlays.
  if (previous && previous->coreGeneration == core->coreGeneration) {
    core->root->fields = previous->root->fields;
  } else {
    core->root->fields = std::make_shared<FieldCache>();
  }

  core->root->segs.reserve(segs.size());
  uint8_t readFlags = 0;
  uint64_t adviceBytes = 0;
  for (auto& bundle : segs) {
    if (bundle.core->hasCachedBaseImages()) readFlags |= BASE;
    if (bundle.source) readFlags |= SOURCE;
    if (bundle.live && core->liveAdviceOrds.size() < SegmentLive::MAX_ADVICE_FILES
        && adviceBytes < SegmentLive::MAX_ADVICE_BYTES) {
      uint64_t bytes = bundle.live->adviceBytes();
      if (bytes && bytes <= SegmentLive::MAX_ADVICE_BYTES - adviceBytes) {
        core->liveAdviceOrds.push_back(bundle.ord);
        adviceBytes += bytes;
      }
    }
    assert((bundle.info.live_gen != 0) == (bundle.live != nullptr));
    assert(bundle.info.live_gen == 0 || bundle.info.live_docs < bundle.info.max_doc);
    assert(bundle.info.live_docs == (bundle.live ? bundle.live->numLive() : bundle.info.max_doc));
    core->root->segs.emplace_back(std::shared_ptr(bundle.core), std::shared_ptr(bundle.live),
        std::vector(bundle.aux), bundle.info, totalMaxDoc, bundle.ord, &bundle.core->rootReader(), nullptr, bundle.source);
    totalMaxDoc += bundle.info.max_doc;
    livedocs += bundle.info.live_docs;
  }
  if (!core->liveAdviceOrds.empty()) readFlags |= LIVE_ADVICE_PENDING;
  core->readFlags.store(readFlags, std::memory_order_relaxed);

  IREADER_DEBUG("IndexReader opened with {} segments and {} docs, commitTime={}", segs.size(), totalMaxDoc, commitTimeUs);
  return {std::move(core), std::move(schema), commitTimeUs, indexGen};
}

void IndexReader::adviseSmallLiveDocs() const noexcept {
  assert(path().empty());
  auto& core = *snapshot->core;
  if (!(core.readFlags.fetch_and((uint8_t)~LIVE_ADVICE_PENDING, std::memory_order_relaxed) & LIVE_ADVICE_PENDING)) return;
  try {
    OperationReadScope operation;
    ReadFrameBinding binding(ReadFrame::independent(&operation.scope));
    ReadRound round(operation.scope);
    for (int32_t ord : core.liveAdviceOrds) {
      try {
        core.bundles[(size_t)ord].live->advise(round);
      } catch (...) { /* A failed hint leaves the demand path available. */ }
    }
    round.submit();
  } catch (...) { /* Advice is best effort, including round construction. */ }
}


const IndexReader::PhysicalCore::Bundle* IndexReader::PhysicalCore::bundle(uint64_t segId) const {
  auto it = std::ranges::lower_bound(segOrds, segId, {}, &std::pair<uint64_t, int32_t>::first);
  return it != segOrds.end() && it->first == segId ? &bundles[(size_t)it->second] : nullptr;
}

std::shared_ptr<IndexReader::SpaceState> IndexReader::PhysicalCore::space(std::string_view path) {
  if (path.empty()) return root;
  std::lock_guard lock(spacesMutex);
  auto found = spaces.find(path);
  if (found != spaces.end()) return found->second;
  auto state = std::make_shared<SpaceState>();
  state->path = path;
  state->fields = std::make_shared<FieldCache>();
  state->segs.reserve(bundles.size());
  for (const auto& bundle : bundles) {
    auto* postings = bundle.core->spaceReader(path);
    std::shared_ptr<ChildLiveDocs> live;
    if (postings && bundle.live) {
      std::lock_guard liveLock(bundle.childLives->mutex);
      auto& entry = bundle.childLives->paths[std::string(path)];
      if (!entry) entry = std::make_shared<ChildLiveDocs>(bundle.core, bundle.live, std::string(path));
      live = entry;
    }
    // Segment metadata remains the root manifest metadata. Row counts and
    // readers belong to this space; overlays are shared by the bundle.
    state->segs.emplace_back(std::shared_ptr(bundle.core), nullptr,
        std::vector(bundle.aux), bundle.info,
        state->totalMaxDoc, bundle.ord, postings, std::move(live));
    state->totalMaxDoc += state->segs.back().maxDoc();
  }
  spaces.emplace(path, state);
  return state;
}

IndexReader::FieldNameEntry::FieldNameEntry(std::string_view name, size_t hash, size_t numSegments,
                                      size_t first, int32_t ordinal)
    : name(name), hash(hash), numSegments(numSegments),
      ordinals(std::make_unique<std::atomic<int32_t>[]>(numSegments)) {
  for (size_t i = 0; i < numSegments; i++) {
    ordinals[i].store(i < first ? -1 : UNRESOLVED, std::memory_order_relaxed);
  }
  ordinals[first].store(ordinal, std::memory_order_relaxed);
  bytes = sizeof(FieldNameEntry) + numSegments * sizeof(std::atomic<int32_t>)
      + FieldCache::BYTES_PER_FIELD
      + (name.size() > std::string().capacity() ? name.size() + 1 : 0);
  fieldMetadataMemory.names.fetch_add(1, std::memory_order_relaxed);
  fieldMetadataMemory.nameBytes.fetch_add(bytes, std::memory_order_relaxed);
}

IndexReader::FieldNameEntry::~FieldNameEntry() {
  auto* resolved = totals.load(std::memory_order_relaxed);
  fieldMetadataMemory.names.fetch_sub(1, std::memory_order_relaxed);
  fieldMetadataMemory.nameBytes.fetch_sub(bytes + (resolved ? sizeof(*resolved) : 0), std::memory_order_relaxed);
  delete resolved;
}

IndexReader::FieldCache::Table::Table(size_t capacity)
    : mask(capacity - 1), slots(std::make_unique<std::atomic<const FieldNameEntry*>[]>(capacity)) {
  assert(std::has_single_bit(capacity));
}

// Linear probing; tables stay at most half full, so every probe ends.
const IndexReader::FieldNameEntry* IndexReader::FieldCache::Table::find(
    std::string_view name, size_t hash) const noexcept {
  for (size_t i = hash & mask;; i = (i + 1) & mask) {
    const FieldNameEntry* entry = slots[i].load(std::memory_order_acquire);
    if (!entry) return nullptr;
    if (entry->hash == hash && entry->name == name) return entry;
  }
}

void IndexReader::FieldCache::Table::place(const FieldNameEntry* entry) noexcept {
  size_t i = entry->hash & mask;
  while (slots[i].load(std::memory_order_relaxed)) i = (i + 1) & mask;
  slots[i].store(entry, std::memory_order_release);
}

const IndexReader::FieldNameEntry* IndexReader::FieldCache::insert(std::unique_ptr<FieldNameEntry> entry) {
  std::lock_guard lock(insertMutex);
  Table* table = tables.empty() ? nullptr : tables.back().get();
  if (table) {
    if (auto* existing = table->find(entry->name, entry->hash)) return existing;
  }
  size_t needed = 2 * (entries.size() + 1);
  if (!table || needed > table->mask + 1) {
    tables.push_back(std::make_unique<Table>(std::max<size_t>(16, std::bit_ceil(needed))));
    table = tables.back().get();
    for (const auto& kept : entries) table->place(kept.get());
  }
  const FieldNameEntry* kept = entry.get();
  entries.push_back(std::move(entry));
  table->place(kept);
  current.store(table, std::memory_order_release);
  return kept;
}

void IndexReader::requireStringTerms(const FieldSegments& fields) const {
  bool indexed = false;
  if (snapshot->schema) {
    auto* type = snapshot->schema->getFieldTypePtr(fields.name());
    indexed = type && type->isSet(FieldType::INDEX_DOCS);
  }
  bool columnOnly = false;
  for (size_t i = 0; i < fields.size() && !(indexed && columnOnly); i++) {
    const auto* info = fields.at(i);
    if (!info || FieldType::storage(info->type) != FieldType::Storage::TERMS) continue;
    if (!info->bytesColumn()) {
      indexed |= info->terms() != nullptr;
      continue;
    }
    if (columnOnly) continue;
    const auto& segment = fields.segments[i];
    int32_t live = segment.numLive();
    columnOnly = live && info->docsWithField;
    if (columnOnly && info->docsWithField <= segment.maxDoc() - live) {
      // Too few live rows to prove one has a value: look for one.
      OperationReadScope reads;
      ReadFrameBinding binding(ReadFrame::independent(&reads.scope));
      const auto& bits = segment.liveDocs()->bitset();
      DocsReader docs(segment.postingsReader(), *info);
      auto rows = docs.bitmapIterator();
      columnOnly = false;
      for (int32_t row = rows.next(); row != screaming::BitSet::END && !columnOnly; row = rows.next()) {
        columnOnly = bits.get(row);
      }
    }
  }
  if (indexed && columnOnly) {
    throw ApiError(ErrorKind::FAILED_PRECONDITION, MIXED_STRING_STORAGE, std::format(
        "String field '{}' is column-only in segments written before its `index` setting changed, "
        "so its terms leave out their documents; reindex them to query, facet, collapse or "
        "aggregate the field's terms", fields.name()));
  }
}

Bm25Params IndexReader::bm25(std::string_view name) const {
  if (!snapshot->schema) return {};
  auto* type = snapshot->schema->getFieldTypePtr(name);
  return type ? type->bm25 : Bm25Params{};
}

IndexReader::FieldSegments IndexReader::physicalField(std::string_view name) const {
  size_t hash = PackedTermHash{}(name);
  const FieldNameEntry* entry = space->fields->find(name, hash);
  if (!entry) {
    for (size_t i = 0; i < space->segs.size(); i++) {
      if (!space->segs[i].hasSpace()) continue;
      int32_t ordinal = space->segs[i].postingsReader().findOrdinal(name);
      if (ordinal < 0) continue;
      entry = space->fields->insert(
          std::make_unique<FieldNameEntry>(name, hash, space->segs.size(), i, ordinal));
      break;
    }
  }
  return entry ? FieldSegments(entry, space->segs.data()) : FieldSegments{};
}

IndexReader::EndProjection::Record::~Record() {
  if (auto* record = projected.load(std::memory_order_relaxed)) {
    fieldMetadataMemory.nameBytes.fetch_sub(record->allocatedBytes(), std::memory_order_relaxed);
    delete record;
  }
}

IndexReader::EndProjection::EndProjection(std::string_view name, size_t segments, FieldType::flag_type flags)
    : packedName(name.size() + 1, '\0'), records(std::make_unique<Record[]>(segments)),
      numSegments(segments), flags(flags) {
  PackedTerm::write(packedName.data(), name.data(), (uint32_t)name.size());
  totals.type = FieldType::INT;
}

size_t IndexReader::EndProjection::allocatedBytes() const {
  size_t bytes = sizeof(*this) + numSegments * sizeof(Record);
  if (packedName.size() > std::string().capacity()) bytes += packedName.capacity() + 1;
  return bytes;
}

const DecodedFieldRecord* IndexReader::EndProjection::at(size_t segment) const {
  auto& entry = records[segment];
  if (!entry.source) return nullptr;
  auto* record = entry.projected.load(std::memory_order_acquire);
  if (record) return record;
  auto alias = PackedTerm(const_cast<char*>(packedName.data()));
  auto created = FieldRecordCodec::projectValueEnds(alias, *entry.source, flags);
  if (entry.projected.compare_exchange_strong(record, created.get(), std::memory_order_acq_rel)) {
    record = created.release();
    fieldMetadataMemory.nameBytes.fetch_add(record->allocatedBytes(), std::memory_order_relaxed);
  }
  return record;
}

namespace {

void checkValueEndsCancellation() {
  if (auto* caller = currentReadFrame.caller) caller->check();
}

// A scalar projection can keep the old rank map. Only the live rows must
// have one value, so dead arrays need neither rewriting nor a new bitmap.
bool hasLiveEndArray(const IndexReader::Segment& segment, const DecodedFieldRecord& field) {
  if (field.numValues == field.docsWithField || segment.numLive() == 0) return false;
  const auto* live = segment.liveDocs();
  if (!live) return true;
  OperationReadScope reads;
  return withReadScope(&reads.scope, [&] {
    auto& postings = segment.postingsReader();
    auto ranks = MonoReader::openEndValueRanks(postings, field);
    DocsReader docs(postings, field);
    uint32_t checked = 0;
    auto check = [&] {
      if (!(checked++ & 127)) checkValueEndsCancellation();
    };
    auto multiple = [&](int32_t rank) {
      auto [first, past] = ranks.valuesAt(rank);
      return past - first > 1;
    };
    if (docs.allRows()) {
      for (int32_t doc = live->bitset().nextSetBit(0, segment.maxDoc()); doc < segment.maxDoc();
           doc = live->bitset().nextSetBit(doc + 1, segment.maxDoc())) {
        check();
        if (multiple(doc)) return true;
      }
    } else {
      auto rows = docs.bitmapIterator();
      for (int32_t doc = rows.next(); doc < segment.maxDoc(); doc = rows.next()) {
        check();
        if (live->bitset().get(doc) && multiple(rows.rank())) return true;
      }
    }
    return false;
  });
}

} // namespace

IndexReader::FieldSegments IndexReader::projectValueEnds(std::string_view name, const ValueEndsFieldType& type) const {
  {
    std::lock_guard lock(valueEndsCoverage.mutex);
    auto cached = valueEndsCoverage.projections.find(name);
    if (cached != valueEndsCoverage.projections.end()) return {cached->second.get(), space->segs.data()};
  }
  std::string physical(name.substr(0, name.rfind("__")));
  if (type.sourceLabel != "self") physical.append("__").append(type.sourceLabel);
  auto source = requireValueEnds(physical);
  if (!source.exists()) return {};

  auto result = std::make_unique<EndProjection>(name, source.size(), type.flags_);
  for (size_t i = 0; i < source.size(); ++i) {
    result->totals.stats.maxDoc += space->segs[i].maxDoc();
    const auto* record = source.at(i);
    if (!record || !record->valueEnds()) continue;
    if (!(type.flags_ & FieldType::MULTI_VALUED) && hasLiveEndArray(space->segs[i], *record)) {
      throw ApiError(ErrorKind::INVALID_REQUEST, "field_type_mismatch",
          std::format("Field '{}': segment '{}' has multiple ends per row",
                      name, space->segs[i].segmentCore().segmentName()));
    }
    result->records[i].source = record;
    result->totals.stats.docsWithField += record->docsWithField;
  }
  if (!result->totals.stats.docsWithField) return {};
  std::lock_guard lock(valueEndsCoverage.mutex);
  auto [entry, inserted] = valueEndsCoverage.projections.try_emplace(std::string(name), std::move(result));
  if (inserted) {
    auto bytes = entry->second->allocatedBytes() + sizeof(*entry) + 3 * sizeof(void*)
        + (entry->first.size() > std::string().capacity() ? entry->first.capacity() + 1 : 0);
    valueEndsCoverage.bytes += bytes;
    fieldMetadataMemory.nameBytes.fetch_add(bytes, std::memory_order_relaxed);
  }
  return {entry->second.get(), space->segs.data()};
}

IndexReader::FieldLookup IndexReader::lookupField(std::string_view name) const {
  if (snapshot->schema && name.find("__endpos") != std::string_view::npos) {
    auto* type = snapshot->schema->getFieldTypePtr(name);
    if (auto* ends = dynamic_cast<const ValueEndsFieldType*>(type)) return {projectValueEnds(name, *ends)};
    auto label = name.substr(name.rfind("__") + 2);
    if (!type && (label == "endpos" || label.starts_with("endpos_"))) return {};
  }
  auto result = physicalField(name);
  if (!result.exists()) return {};
  if (snapshot->schema) {
    if (auto* expected = snapshot->schema->getFieldTypePtr(name)) {
      const auto& persisted = result.totals();
      if (expected->type() != persisted.type
          || expected->segmentTypeParameters() != persisted.typeParameters) {
        return {result, expected};
      }
    }
  }
  return {result};
}

IndexReader::FieldSegments IndexReader::field(std::string_view name) const {
  auto [segments, mismatch] = lookupField(name);
  if (mismatch) {
    const auto& persisted = segments.totals();
    throw RequestError(std::format(
        "Field '{}': schema {} does not match persisted {}",
        name, FieldType::describeType(mismatch->type(), mismatch->segmentTypeParameters()),
        FieldType::describeType(persisted.type, persisted.typeParameters)), "field_type_mismatch");
  }
  return segments;
}

IndexReader::ValueEndsCoverage::~ValueEndsCoverage() {
  fieldMetadataMemory.nameBytes.fetch_sub(bytes, std::memory_order_relaxed);
}

namespace {

bool hasLiveUnknownEnds(PostingsReader& postings, const DecodedFieldRecord& field, const LiveDocs& live) {
  OperationReadScope reads;
  return withReadScope(&reads.scope, [&] {
    ColumnRange window;
    const auto& descriptor = *field.valueEnds();
    Signal::emit("inspectValueEndsCoverage", &postings, (void*)&field);
    IntColReader column(postings, field, descriptor, &window);
    auto* ends = column.getEndValueRankReader();
    const auto& docs = column.docsReader();
    std::vector<int32_t> prefix;
    std::optional<screaming::BitSet::Selector> sparse;
    if (auto* bits = docs.bitset()) {
      prefix.resize((size_t)bits->nBuckets + 1);
      sparse.emplace(*bits, prefix);
    }
    IntColReader::BlockValues cursor(column, false);
    int64_t docRank = 0;
    for (int64_t leaf = 0; leaf < column.numLeafZones(); ++leaf) {
      checkValueEndsCancellation();
      if (column.leafMeta().leafZone(leaf).min >= 0) continue;
      int64_t start = leaf * NumColumnFormat::LEAF_ZONE_SIZE;
      auto end = std::min<int64_t>(start + NumColumnFormat::LEAF_ZONE_SIZE, column.numValues());
      int64_t frame[NumColumnFormat::BULK_SIZE];
      for (int64_t first = start; first < end;) {
        auto values = std::span(frame).first((size_t)std::min<int64_t>(end - first, std::size(frame)));
        cursor.read(first, values);
        for (auto value : values) {
          int64_t rank = first++;
          if (value >= 0) continue;
          docRank = ends ? screaming::gallopLowerBound(docRank, docs.docsWithField(), rank + 1,
                               [&](int64_t doc) { return ends->valueAt(doc); }) : rank;
          if (value != field_parts::ValueEnds::UNKNOWN || docRank >= docs.docsWithField()
              || (ends && ends->valuesAt(docRank) != std::pair{rank, rank + 1})) {
            segmentReadContext(postings.core(), field, descriptor.number.location.filenum())
                .invalid("unknown text end must be a singleton row");
          }
          auto doc = sparse ? sparse->select((int32_t)docRank) : (int32_t)docRank;
          if (live.bitset().get(doc)) return true;
        }
      }
    }
    return false;
  });
}

} // namespace

IndexReader::FieldSegments IndexReader::requireValueEnds(std::string_view physicalName) const {
  return valueEndsSource(physicalName, true);
}

IndexReader::FieldSegments IndexReader::valueEndsSource(std::string_view physicalName, bool required) const {
  auto* type = snapshot->schema ? snapshot->schema->getFieldTypePtr(physicalName) : nullptr;
  if (!type || type->type() != FieldType::TEXT || !type->hasPositions() || type->isPluginOutput()
      || !static_cast<const TextFieldType&>(*type).endpos) {
    if (!required) return {};
    throw RequestError(std::format("Field '{}': value ends require positional TEXT with endpos enabled", physicalName),
                       "value_ends_disabled");
  }
  auto source = physicalField(physicalName);
  if (!source.exists()) return source;
  using Missing = ValueEndsCoverage::Missing;
  std::optional<Missing> uncovered;
  bool cached;
  {
    std::lock_guard lock(valueEndsCoverage.mutex);
    auto it = valueEndsCoverage.missing.find(physicalName);
    cached = it != valueEndsCoverage.missing.end();
    if (cached) uncovered = it->second;
  }
  if (!cached) {
    for (size_t i = 0; i < space->segs.size(); ++i) {
      checkValueEndsCancellation();
      int32_t ordinal = source.ordinalAt(i);
      if (ordinal < 0) continue;
      const auto& seg = space->segs[i];
      auto& postings = seg.postingsReader();
      auto liveCount = seg.numLive();
      if (liveCount == 0) continue;
      const auto& field = *postings.fieldInfo(ordinal);
      if (const auto* ends = field.valueEnds()) {
        if (ends->bounds.min >= 0) continue;
        if (liveCount != seg.maxDoc()) {
          const auto& live = *seg.liveDocs();
          if (!live.hasUncoveredValueEnds(physicalName, [&] {
                auto missing = hasLiveUnknownEnds(postings, field, live);
                checkValueEndsCancellation();
                return missing;
              })) continue;
        }
      } else {
        if (!field.docsWithField) continue;
        if (field.docsWithField <= seg.maxDoc() - liveCount) {
          const auto& live = *seg.liveDocs();
          if (!live.hasUncoveredValueEnds(physicalName, [&] {
                uint32_t checked = 0;
                auto missing = hasLiveFieldValue(postings, field, liveCount, [&](int32_t doc) {
                  if (!(checked++ & 127)) checkValueEndsCancellation();
                  return live.bitset().get(doc);
                });
                checkValueEndsCancellation();
                return missing;
              })) continue;
        }
      }
      uncovered = Missing{i, !(field.flags & FieldType::INDEX_DOCS) || FieldType::hasPositions(field.flags)};
      break;
    }
    checkValueEndsCancellation();
    std::lock_guard lock(valueEndsCoverage.mutex);
    auto [entry, inserted] = valueEndsCoverage.missing.emplace(physicalName, uncovered);
    if (inserted) {
      auto bytes = sizeof(*entry) + 3 * sizeof(void*)
          + (entry->first.size() > std::string().capacity() ? entry->first.capacity() + 1 : 0);
      valueEndsCoverage.bytes += bytes;
      fieldMetadataMemory.nameBytes.fetch_add(bytes, std::memory_order_relaxed);
    }
  }
  if (uncovered) {
    if (!required) return {};
    std::string_view advice = uncovered->positions ? "reindex the field"
        : "reindex into a new collection because this segment lacks indexed positions";
    // Coverage is a property of the reader. Expression parsers wrap
    // RequestError as syntax errors, so report this through ApiError.
    throw ApiError(ErrorKind::INVALID_REQUEST, "value_ends_incomplete",
        std::format("Field '{}': segment '{}' has live rows without value ends; {}",
            physicalName, space->segs[uncovered->segment].segmentCore().segmentName(), advice));
  }
  return source;
}

IndexReader::FrequentWords::~FrequentWords() {
  fieldMetadataMemory.nameBytes.fetch_sub(bytes, std::memory_order_relaxed);
}

std::shared_ptr<const IndexReader::FrequentWords> IndexReader::requireFrequentWords(
    std::string_view physicalName) const {
  return frequentWords(physicalName, true);
}

std::shared_ptr<const IndexReader::FrequentWords> IndexReader::findFrequentWords(
    std::string_view physicalName) const {
  return frequentWords(physicalName, false);
}

std::shared_ptr<const IndexReader::FrequentWords> IndexReader::frequentWords(
    std::string_view physicalName, bool required) const {
  auto source = valueEndsSource(physicalName, required);
  if (!source.exists()) return {};
  const auto& totals = source.totals();
  if (totals.missingFrequentWords >= 0) {
    if (!required) return {};
    const auto& segment = space->segs[(size_t)totals.missingFrequentWords];
    throw ApiError(ErrorKind::INVALID_REQUEST, "value_ends_incomplete",
        std::format("Field '{}': segment '{}' contributes statistics without a frequent-word summary; "
                    "rewrite the segment or reindex the field",
                    physicalName, segment.segmentCore().segmentName()));
  }
  checkValueEndsCancellation();
  auto words = totals.frequentWords.getOrCreate([&] {
    OperationReadScope operation;
    return withReadScope(&operation.scope, [&] {
      struct Lookup {
        PostingsReader* postings = nullptr;
        const DecodedFieldRecord* field = nullptr;
        int32_t omittedMax = 0;
        std::optional<TermsEnum> terms;
        std::optional<OperationReadScope> pin;
        int32_t block = -1;
        ReadView view;

        bool seek(MemPool& pool, std::string_view term) {
          if (!terms) {
            terms.emplace(pool, *postings, *field, TermsEnum::Exact{});
            auto* descriptor = field->terms();
            auto offsets = descriptor->blockOffsets(field->termBlockCount());
            auto trie = field->termTrie();
            terms->bindRouting(postings->core().slice(offsets, PartKind::TERM_OFFSETS),
                               postings->core().slice(trie, PartKind::TERM_TRIE));
          }
          auto next = terms->routeBlock(term);
          auto part = terms->blockPart(next);
          if (next != block) {
            terms->discardBlock();
            view = pin.emplace().scope.pin(postings->core().part(part.slice, PartKind::TERM_BLOCKS).whole());
            block = next;
          }
          terms->bindBlock(part, view);
          bool found = false;
          terms->probeSortedBlock(1, [&](size_t) { return term; },
                                  [&](size_t, bool hit) { found = hit; });
          return found;
        }
      };

      auto result = std::make_shared<FrequentWords>();
      ReadRequestPoll check;
      for (size_t i = 0; i < source.size(); ++i) {
        check();
        auto* record = source.at(i);
        if (record && record->valueEnds()) result->valueCount += record->numValues;
      }
      int64_t docs = totals.stats.docsWithField;
      if (docs <= 1) {
        result->bytes = sizeof(FrequentWords);
        fieldMetadataMemory.nameBytes.fetch_add(result->bytes, std::memory_order_relaxed);
        return result;
      }
      int64_t cutoff = (docs - 1) / 50 + 2;
      MemPool pool;
      std::map<std::string, std::vector<FrequentWords::Hit>, std::less<>> candidates;
      std::unique_ptr<Lookup[]> lookups = std::make_unique<Lookup[]>(source.size());
      int64_t omittedMax = 0;
      std::vector<std::pair<int32_t, size_t>> bySize;
      bySize.reserve(source.size());
      for (size_t i = 0; i < source.size(); ++i) {
        check();
        auto* field = source.at(i);
        if (!field || !field->terms()) continue;
        auto& postings = space->segs[i].postingsReader();
        auto& lookup = lookups[i];
        lookup.postings = &postings;
        lookup.field = field;
        lookup.omittedMax = field_parts::frequentTermLocalCutoff(field->docsWithField) - 1;
        omittedMax += lookup.omittedMax;
        bySize.emplace_back(field->docsWithField, i);
      }

      // Leave enough listed evidence that every term which can reach the
      // global cutoff has a name. A small unread segment can contribute at
      // most its document count. Probe it for the names that can qualify.
      std::ranges::sort(bySize, [&](const auto& a, const auto& b) {
        check();
        return a < b;
      });
      for (const auto& [size, index] : bySize) {
        check();
        auto& lookup = lookups[index];
        if (omittedMax + size - lookup.omittedMax >= cutoff) break;
        omittedMax += size - lookup.omittedMax;
        lookup.omittedMax = size;
      }
      for (size_t i = 0; i < source.size(); ++i) {
        check();
        auto& lookup = lookups[i];
        if (!lookup.field || lookup.omittedMax == lookup.field->docsWithField) continue;
        TermsEnum terms(pool, *lookup.postings, *lookup.field, TermsEnum::Exact{});
        TermsEnum::OrdinalCursor block;
        forEachFrequentTerm(*lookup.postings, *lookup.field, [&](field_parts::FrequentTerm entry) {
          check();
          terms.seekOrd(entry.ordinal, block);
          std::string_view key(terms.term());
          auto found = candidates.lower_bound(key);
          if (found == candidates.end() || found->first != key) {
            found = candidates.emplace_hint(found, key, std::vector<FrequentWords::Hit>{});
          }
          found->second.push_back({(uint32_t)i, entry.ordinal, entry.df});
        });
      }

      size_t bytes = sizeof(FrequentWords);
      while (!candidates.empty()) {
        check();
        auto node = candidates.extract(candidates.begin());
        auto& term = node.key();
        auto& hits = node.mapped();
        int64_t df = 0;
        int64_t remaining = omittedMax;
        for (const auto& hit : hits) {
          check();
          df += hit.df;
          remaining -= lookups[hit.segment].omittedMax;
        }
        if (df + remaining < cutoff) continue;
        size_t known = 0;
        size_t listed = hits.size();
        for (size_t i = 0; i < source.size(); ++i) {
          check();
          if (known < listed && hits[known].segment == i) {
            ++known;
            continue;
          }
          auto& lookup = lookups[i];
          // Dense lists certify absence. Only a sparse list can have omitted this term.
          if (lookup.omittedMax && lookup.seek(pool, term)) {
            auto localDF = (uint32_t)lookup.terms->docFreq();
            if (localDF > (uint32_t)lookup.omittedMax) {
              auto& postings = *lookup.postings;
              segmentReadContext(postings.core(), *lookup.field, lookup.field->frequentTerms().location.filenum())
                  .invalid("frequent-term summary omitted a qualifying term");
            }
            df += localDF;
            hits.push_back({(uint32_t)i, (uint32_t)lookup.terms->ord(), localDF});
          }
        }
        if (df < cutoff) continue;
        if (hits.size() > listed) std::ranges::sort(hits, {}, &FrequentWords::Hit::segment);
        bytes += hits.capacity() * sizeof(FrequentWords::Hit);
        if (term.capacity() > std::string().capacity()) bytes += term.capacity() + 1;
        result->words.push_back({std::move(term), df, std::move(hits)});
      }
      bytes += result->words.capacity() * sizeof(FrequentWords::Word);
      if (!result->words.empty()) {
        result->bySegment.resize(source.size());
        for (size_t w = 0; w < result->words.size(); ++w) {
          for (const auto& hit : result->words[w].hits) {
            check();
            result->bySegment[hit.segment].push_back({hit.ordinal, w});
          }
        }
        bytes += result->bySegment.capacity() * sizeof(std::vector<FrequentWords::LocalWord>);
        for (auto& local : result->bySegment) {
          checkValueEndsCancellation();
          std::ranges::sort(local, [&](const auto& a, const auto& b) {
            check();
            return a.ordinal < b.ordinal;
          });
          bytes += local.capacity() * sizeof(FrequentWords::LocalWord);
        }
      }
      result->bytes = bytes;
      fieldMetadataMemory.nameBytes.fetch_add(bytes, std::memory_order_relaxed);
      return result;
    });
  });
  checkValueEndsCancellation();
  return words;
}

std::shared_ptr<OrdMap> IndexReader::getOrdMap(std::string_view name) {
  auto fields = field(name);
  if (!fields.entry) return {};
  return fields.entry->ordMap.getOrCreate([&] {
    requireStringTerms(fields);
    OperationReadScope operation;
    ReadFrameBinding binding(ReadFrame::independent(&operation.scope));
    return OrdMap::build(fields, *this);
  });
}

std::string_view IndexReader::FieldSegments::name() const noexcept {
  if (projection) return std::string_view(projection->packedName).substr(1);
  return entry ? std::string_view(entry->name) : std::string_view{};
}

int32_t IndexReader::FieldSegments::ordinalAt(size_t segment) const {
  assert(entry);
  assert(segment < entry->numSegments);
  int32_t ordinal = entry->ordinals[segment].load(std::memory_order_relaxed);
  if (ordinal == FieldNameEntry::UNRESOLVED) {
    ordinal = segments[segment].hasSpace()
        ? segments[segment].postingsReader().findOrdinal(entry->name) : -1;
    entry->ordinals[segment].store(ordinal, std::memory_order_relaxed);
  }
  return ordinal;
}

const DecodedFieldRecord* IndexReader::FieldSegments::at(size_t segment) const {
  if (projection) return projection->at(segment);
  if (!entry) return nullptr;
  int32_t ordinal = ordinalAt(segment);
  return ordinal < 0 ? nullptr : segments[segment].postingsReader().fieldInfo(ordinal);
}

bool IndexReader::FieldSegments::exists() const noexcept {
  return entry || projection;
}

size_t IndexReader::FieldSegments::size() const noexcept {
  if (projection) return projection->numSegments;
  return entry ? entry->numSegments : 0;
}

const IndexReader::FieldTotals& IndexReader::FieldSegments::totals() const {
  if (projection) return projection->totals;
  assert(entry);
  auto* totals = entry->totals.load(std::memory_order_acquire);
  if (!totals) {
    auto fresh = std::make_unique<FieldTotals>();
    std::optional<FieldRecordHeader> first;
    for (size_t i = 0; i < size(); i++) {
      fresh->stats.maxDoc += segments[i].maxDoc();
      int32_t ordinal = ordinalAt(i);
      if (ordinal < 0) continue;
      auto header = segments[i].postingsReader().fieldHeader(ordinal);
      if (first) requireCompatibleType(*first, header);
      else {
        first = header;
        fresh->type = header.type;
        fresh->typeParameters = header.typeParameters;
      }
      fresh->stats.docsWithField += header.docsWithField;
      if (fresh->missingFrequentWords < 0 && header.docsWithField
          && !header.parts.has(FieldPart::FREQUENT_TERMS)) {
        fresh->missingFrequentWords = (int32_t)i;
      }
      fresh->stats.sumDocFreq += header.indexedTotals.sumDocFreq;
      fresh->stats.sumTotalTermFreq += header.indexedTotals.sumTotalTermFreq;
      fresh->segFlags |= header.segFlags;
      fresh->normFreeText |= header.type == FieldType::TEXT
          && (header.flags & FieldType::INDEX_DOCS) && !header.parts.has(FieldPart::NORMS);
    }
    if (entry->totals.compare_exchange_strong(totals, fresh.get(),
                                               std::memory_order_release,
                                               std::memory_order_acquire)) {
      totals = fresh.release();
      fieldMetadataMemory.nameBytes.fetch_add(sizeof(*totals), std::memory_order_relaxed);
    }
  }
  return *totals;
}

const Similarity::FieldStats& IndexReader::FieldSegments::stats() const {
  return totals().stats;
}

FieldType::Type IndexReader::FieldSegments::type() const {
  return totals().type;
}

uint8_t IndexReader::FieldSegments::segFlags() const {
  return entry ? totals().segFlags : 0;
}

bool IndexReader::FieldSegments::hasNormFreeText() const {
  return entry && totals().normFreeText;
}

void IndexReader::SpaceState::buildFieldNameLists() {
  callOnce(fieldNamesOnce, [this] {
    ReadFrameBinding binding(ReadFrame::independent());
    // Both name sources are views into segment files held open by the
    // segment core's space reader: the field table and the stored
    // resource's cached metadata. No copies needed.
    std::map<std::string_view, ProjectableField> sources;
    auto addStored = [&](std::string_view physicalName, const StoredFieldsMetadata& metadata) {
      for (auto term : metadata.fieldNames()) {
        if (term.empty()) continue;
        auto& resources = sources[std::string_view(term)].storedResources;
        if (std::ranges::find(resources, physicalName) == resources.end()) resources.push_back(physicalName);
      }
    };
    struct MissingNames {
      PostingsReader* reader;
      const DecodedFieldRecord* field;
      std::string_view physicalName;
    };
    std::vector<MissingNames> missing;
    std::optional<ResourceReadScope> staging;
    std::optional<ReadRound> round;
    for (auto& seg : segs) {
      if (!seg.hasSpace()) continue;
      auto& postingsReader = seg.postingsReader();
      for (int32_t ordinal = 0; ordinal < postingsReader.numFields(); ++ordinal) {
        auto header = postingsReader.fieldHeader(ordinal);
        auto physicalName = std::string_view(header.name);
        if (header.parts.has(FieldPart::STORED)) {
          const auto* field = postingsReader.fieldInfo(ordinal);
          if (auto* metadata = postingsReader.openStoredMetadata(*field, postingsReader.core().hasCachedBaseImages())) {
            addStored(physicalName, *metadata);
          } else {
            if (!round) {
              staging.emplace(ReadRole::PERSISTENT);
              round.emplace(staging->scope);
            }
            round->require(postingsReader.core().part(field->stored()->names(), PartKind::STORED_INDEX).whole());
            missing.push_back({&postingsReader, field, physicalName});
          }
        } else if (FieldType::storage(header.type) != FieldType::Storage::BIN) {
          sources[physicalName].column |= (header.flags & FieldType::COLUMN_STORED) != 0;
        }
      }
    }
    if (round) {
      round->submit();
      round->wait();
      for (size_t i = 0; i < missing.size(); ++i) {
        if (!round->ok(i)) std::rethrow_exception(round->error(i));
        const auto& item = missing[i];
        addStored(item.physicalName, *item.reader->openStoredMetadata(*item.field));
      }
    }
    std::vector<ProjectableField> fields;
    fields.reserve(sources.size());
    for (auto& [name, source] : sources) {
      if (source.column || !source.storedResources.empty()) {
        source.name = name;
        fields.push_back(std::move(source));
      }
    }
    projectable = std::move(fields);
  });
}

void IndexReader::SpaceState::buildPhysicalNames() {
  callOnce(physicalNamesOnce, [this] {
    std::set<std::string_view> names;
    for (auto& seg : segs) if (seg.hasSpace()) {
      auto& postings = seg.postingsReader();
      for (int32_t i = 0; i < postings.numFields(); ++i) {
        auto field = postings.fieldHeader(i);
        if (!field.parts.has(FieldPart::STORED) && FieldType::storage(field.type) != FieldType::Storage::BIN) {
          names.insert(std::string_view(field.name));
        }
      }
    }
    physicalNames.assign(names.begin(), names.end());
  });
}

std::span<const IndexReader::RetrievableField> IndexReader::retrievableFields() {
  assert(snapshot->schema);
  callOnce(retrievableOnce, [this] {
    std::vector<RetrievableField> fields;
    for (const auto& source : projectableFields()) {
      auto split = source.name.rfind("__");
      bool derived = split != std::string_view::npos;
      auto root = derived ? source.name.substr(0, split) : source.name;
      if (root.empty() || root[0] == '_') continue;
      auto* type = snapshot->schema->getFieldTypePtr(source.name);
      if (!type || dynamic_cast<ValueEndsFieldType*>(type)) continue;
      // A plugin type's output is listed only when public and retrievable.
      if (derived && type->isPluginOutput()
          && (type->hiddenOutput() || (type->flags_ & FieldType::NOT_RETRIEVABLE))) {
        continue;
      }
      // Variants have no stored copy; only a primary's own source admits a root.
      bool stored = !derived && type->isStored() && std::ranges::find(source.storedResources,
          std::string_view(type->storedResource_)) != source.storedResources.end();
      bool retrievable = false;
      switch (FieldType::storage(type->type())) {
        case FieldType::Storage::TEXT:
          retrievable = stored;
          break;
        case FieldType::Storage::TERMS:
          // Stored STRING/ID also fall back to their own older segment columns
          // even if the current schema no longer enables a column.
          retrievable = stored || (source.column && (type->isStored() || type->hasColumn()));
          break;
        case FieldType::Storage::INT64:
          retrievable = source.column && type->hasColumn();
          break;
        default:
          break;
      }
      if (retrievable) fields.push_back({source.name, type, derived});
    }
    std::vector<std::unique_ptr<std::string>> aliasNames;
    size_t aliasBytes = 0;
    for (auto name : space->physicalFieldNames()) {
      auto* type = snapshot->schema->getFieldTypePtr(name);
      if (!type || type->type() != FieldType::TEXT || !static_cast<TextFieldType*>(type)->endpos || type->isPluginOutput()) continue;
      auto alias = valueEndsName(name);
      auto* projected = dynamic_cast<ValueEndsFieldType*>(snapshot->schema->getFieldTypePtr(alias));
      if (!projected) continue;
      auto& saved = aliasNames.emplace_back(std::make_unique<std::string>(std::move(alias)));
      aliasBytes += sizeof(std::string) + (saved->size() > std::string().capacity() ? saved->capacity() + 1 : 0);
      fields.push_back({*saved, projected, true});
    }
    aliasBytes += aliasNames.capacity() * sizeof(aliasNames.front());
    if (aliasBytes) {
      std::ranges::sort(fields, {}, &RetrievableField::name);
      std::lock_guard lock(valueEndsCoverage.mutex);
      valueEndsCoverage.bytes += aliasBytes;
      fieldMetadataMemory.nameBytes.fetch_add(aliasBytes, std::memory_order_relaxed);
    }
    retrievableEnds = std::move(aliasNames);
    retrievable = std::move(fields);
  });
  return retrievable;
}

std::span<const std::string> IndexReader::searchableFields() {
  assert(snapshot->schema);
  callOnce(searchableOnce, [this] {
    searchable = snapshot->schema->searchableFields(space->physicalFieldNames(), path());
  });
  return searchable;
}

} // namespace luxir
