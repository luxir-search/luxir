// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalBatch.h"

#include <map>
#include <ranges>
#include <tuple>

#include "EmitDocs.h"
#include "RetrievalBatchParts.h"
#include "RetrievalOrdinal.h"
#include "luxir/reader/NumericPoints.h"
#include "luxir/reader/OrdinalPoints.h"
#include "luxir/reader/OrdinalReadObserver.h"
#include "luxir/store/ReadRound.h"
#include "luxir/util/Signal.h"

namespace luxir {

using namespace retrieval;

namespace {

// Match the direct reader's allocation path for ordinary alignment. The PMR
// default sends even those requests through aligned new on libstdc++.
class RetrievalScratchUpstream final : public std::pmr::memory_resource {
  void* do_allocate(size_t bytes, size_t alignment) override {
    if (alignment <= __STDCPP_DEFAULT_NEW_ALIGNMENT__) return std::allocator<std::byte>().allocate(bytes);
    return ::operator new(bytes, std::align_val_t(alignment));
  }

  void do_deallocate(void* ptr, size_t bytes, size_t alignment) override {
    if (alignment <= __STDCPP_DEFAULT_NEW_ALIGNMENT__) std::allocator<std::byte>().deallocate((std::byte*)ptr, bytes);
    else ::operator delete(ptr, std::align_val_t(alignment));
  }

  bool do_is_equal(const memory_resource& other) const noexcept override { return this == &other; }
};

RetrievalScratchUpstream retrievalScratchUpstream;

std::optional<ReadView> tryOrdinalPart(ReadScopeAccess& pins, const ReadRange& range) {
  auto view = pins.tryPin(range);
  if (view) observeOrdinalRead([&] { return range; });
  return view;
}

// Keep a resident part pinned and put just the missing parts in the same wave.
template <class Frontier>
class WholeRead {
  struct Part {
    ReadView resident;
    std::optional<size_t> slot;

    ReadView view(const Frontier& wave) const { return slot ? wave.view(*slot) : resident; }
  };
  Part blocks;
  Part offsets;

  static Part require(Frontier& wave, ReadScopeAccess& pins, ReadRange range) {
    if (auto view = tryOrdinalPart(pins, range)) return {*view, std::nullopt};
    return {{}, wave.require(range)};
  }

public:
  WholeRead(Frontier& wave, ReadScopeAccess& pins, ReadRange blocks, ReadRange offsets)
      : blocks(require(wave, pins, blocks)), offsets(require(wave, pins, offsets)) {}

  ReadView blockView(const Frontier& wave) const { return blocks.view(wave); }
  ReadView offsetView(const Frontier& wave) const { return offsets.view(wave); }
};

} // namespace

class RetrievalBatch::Frontier {
  using Key = std::tuple<uintptr_t, PartKind, uint64_t, uint64_t>;
  ReadScope& scope;
  std::optional<ReadRound> round;
  std::pmr::map<Key, size_t> slots;

public:
  Frontier(ReadScope& scope, std::pmr::memory_resource& scratch) : scope(scope), slots(&scratch) {}
  size_t require(ReadRange range);
  bool pending() const { return round.has_value(); }
  void submit();
  void wait();
  ReadView view(size_t slot) const { return round->view(slot); }
  void adopt() { round->adopt(); }
};


namespace {

struct StoredHit {
  int32_t doc;
  RowIndex row;
};

struct StoredBody {
  StoredChunkRoute route;
  uint64_t offset;
  uint64_t bytes;
  size_t first, end; // Interval in the run's owned hits.
  size_t slot = 0;
};

struct StoredDirectories {
  std::optional<ReadView> firstDocs;
  std::optional<ReadView> offsets;
};

auto storedDirectoryParts(const field_parts::Stored& part) {
  // Whole-directory policy for this slice.
  return std::array{SegmentCore::TypedSlice{part.firstDocs, PartKind::STORED_INDEX},
                    SegmentCore::TypedSlice{part.chunkOffsets, PartKind::STORED_INDEX}};
}

StoredDirectories tryStoredDirectories(SegmentCore& core, const field_parts::Stored& part, ReadScopeAccess& pins) {
  const auto slices = storedDirectoryParts(part);
  auto first = slices[0].slice;
  auto offsets = slices[1].slice;
  if (first.end() == offsets.location) {
    if (auto view = pins.tryPin(core.part({first.location, first.bytes + offsets.bytes}, slices[0].kind).whole())) {
      return {view->first(first.bytes), view->subspan(first.bytes)};
    }
  }
  return {pins.tryPin(core.part(first, slices[0].kind).whole()),
          pins.tryPin(core.part(offsets, slices[1].kind).whole())};
}

struct StoredProjection {
  PostingsReader& reader;
  const DecodedFieldRecord& field;
  std::span<const StoredReq> fields;
  std::pmr::memory_resource& output;
  const StoredFieldsMetadata* metadata;
  const StoredReq* single = nullptr; // The sole requested member, when fid is nonnegative.
  int32_t fid = -1; // -1 for no matches, -2 for multiple.
  const StoredDecompressionDictionary* dictionary = nullptr;

  bool hasStored() const { return fid != -1; }

  template <class Fallback>
  bool partition(Fallback&& fallback) {
    for (const auto& r : fields) {
      int32_t found = metadata->fieldId(r.fieldName);
      if (found >= 0) {
        fid = single ? -2 : found;
        single = &r;
      } else if (FieldType::storage(r.fieldType->type()) == FieldType::Storage::TERMS) {
        fallback(r);
      }
    }
    return hasStored();
  }

  void loadFallback(const StoredReq& r, SearchRequest& req, IndexReader& index, size_t segment,
                    std::span<RowIndex> rows, std::span<const segdoc> segDocs, uint64_t flags,
                    RetrievalBatch& batch) const {
    loadStrColForSegment(req, index, r.infos.at(segment), *r.fieldType, rows, segDocs,
                         r.starget, r.mtarget, r.present, output, flags, &batch);
  }

  template <class Hits, class Visitor>
  void routeBodies(const StoredDirectories& dirs, const Hits& hits, Visitor&& visit) const {
    const auto& part = *field.stored();
    auto& core = reader.core();
    auto firstContext = segmentReadContext(core, field, part.firstDocs.location.filenum());
    auto offsetContext = segmentReadContext(core, field, part.chunkOffsets.location.filenum());
    StoredChunkDirectory routing(part, field.docsWithField, MonoReader(*dirs.firstDocs, part.numChunks, firstContext),
                                 MonoReader(*dirs.offsets, (int64_t)part.numChunks + 1, offsetContext), offsetContext);
    assert(!hits.empty());
    auto route = routing.at(0);
    for (size_t i = 0; i < hits.size();) {
      route = routing.route(hits[i].doc, route);
      size_t end = i + 1;
      while (end < hits.size() && hits[end].doc < route.endDoc) ++end;
      auto [start, limit] = routing.extent(route.number);
      visit(route, (uint64_t)start, (uint64_t)(limit - start), i, end);
      i = end;
    }
  }

  template <class View, class Scratch>
  DecodedStoredChunk decode(const View& view, StoredChunkRoute route, Scratch& scratch) const {
    return DecodedStoredChunk::decode({view.data(), view.size()}, route, *field.stored(),
                                      dictionary, scratch.decoder, scratch.decoded);
  }

  template <class Hits, class Scratch>
  void copy(ReadView view, StoredChunkRoute route, const Hits& hits, size_t first, size_t end, Scratch& scratch) const {
    copyDecoded(decode(view, route, scratch), route, hits, first, end, scratch);
  }

  template <class Hits, class Buffers, class Defer>
  void readBodies(const StoredDirectories& dirs, const Hits& hits, ReadScopeAccess& pins, Buffers&& buffers,
                  Defer&& defer) const {
    const auto& stored = *field.stored();
    auto part = reader.core().part(stored.chunks(), PartKind::STORED);
    ReadScopeAccess::ItemRead body;
    if (!stored.dictionaryBytes || dictionary) body.open(pins, part.whole().file(), 1);
    routeBodies(dirs, hits, [&](auto route, uint64_t start, uint64_t bytes, size_t first, size_t end) {
      if (const char* data = body.tryBindScratch(part, start, bytes)) {
        Signal::emit("retrievalStoredFrameBound");
        auto& scratch = buffers();
        // The decoded chunk views the decoder's scratch. A throw releases the frame with the loan.
        auto chunk = decode(ReadView(data, (size_t)bytes), route, scratch);
        body.resetScratch();
        Signal::emit("retrievalStoredFrameReleased");
        copyDecoded(chunk, route, hits, first, end, scratch);
      } else {
        defer(route, start, bytes, first, end);
      }
    });
  }

  template <class Hits, class Scratch>
  void copyDecoded(const DecodedStoredChunk& chunk, StoredChunkRoute route, const Hits& hits,
                   size_t first, size_t end, Scratch& scratch) const {
    auto names = metadata->fieldNames();
    if (fid >= 0) {
      const auto& r = *single;
      for (size_t i = first; i < end; ++i) {
        auto hit = hits[i];
        chunk.readFieldById(hit.doc - route.firstDoc, fid, names.size(), scratch.values, [&](auto values) {
          storeValuesInReq(r, hit.row, values, output);
        });
      }
    } else {
      for (size_t i = first; i < end; ++i) {
        auto hit = hits[i];
        chunk.readDoc(hit.doc - route.firstDoc, names, scratch.values, [&](std::string_view name, auto values) {
          for (const auto& r : fields) {
            if (r.fieldName == name) storeValuesInReq(r, hit.row, values, output);
          }
        });
      }
    }
    Signal::emit("retrievalStoredChunkDecoded", &reader, &scratch.values, &route.number);
  }
};

} // namespace

struct RetrievalBatch::StoredScratch {
  std::pmr::vector<char> decoded;
  std::pmr::vector<std::string_view> values;
  StoredChunkDecompressor decoder;

  explicit StoredScratch(std::pmr::memory_resource* mr) : decoded(mr), values(mr), decoder(mr) {}
};

struct RetrievalBatch::StoredRun {
  StoredProjection projection;
  IndexReader& index;
  size_t segment;
  std::span<const segdoc> segDocs; // Batch-stable mapping for the column fallback.
  uint64_t flags;
  StoredDirectories dirs;
  std::optional<size_t> firstDocsSlot, offsetsSlot;
  bool openingDictionary = false;
  std::pmr::vector<StoredHit> hits;
  std::pmr::vector<StoredBody> bodies;

  StoredRun(StoredProjection projection, IndexReader& index, size_t segment, std::span<const segdoc> segDocs,
            uint64_t flags, StoredDirectories dirs, std::pmr::memory_resource* scratch)
      : projection(projection), index(index), segment(segment), segDocs(segDocs), flags(flags), dirs(dirs),
        hits(scratch), bodies(scratch) {}

  bool needsDictionary() const {
    return projection.hasStored() && !projection.dictionary && projection.field.stored()->dictionaryBytes;
  }

  bool needsPersistent() const { return !projection.metadata || needsDictionary(); }

  std::pmr::vector<RowIndex> rows(std::pmr::memory_resource& scratch) const {
    std::pmr::vector<RowIndex> rows(&scratch);
    rows.reserve(hits.size());
    for (auto hit : hits) rows.push_back(hit.row);
    return rows;
  }

  void requireDirectories(Frontier& reads) {
    auto& core = projection.reader.core();
    const auto slices = storedDirectoryParts(*projection.field.stored());
    if (!dirs.firstDocs) firstDocsSlot = reads.require(core.part(slices[0].slice, slices[0].kind).whole());
    if (!dirs.offsets) offsetsSlot = reads.require(core.part(slices[1].slice, slices[1].kind).whole());
  }

  void bindDirectories(const Frontier& reads) {
    if (firstDocsSlot) dirs.firstDocs = reads.view(*firstDocsSlot);
    if (offsetsSlot) dirs.offsets = reads.view(*offsetsSlot);
  }

  void requireBodies(Frontier& reads) {
    auto chunkPart = projection.reader.core().part(projection.field.stored()->chunks(), PartKind::STORED);
    for (auto& body : bodies) body.slot = reads.require(chunkPart.subrange(body.offset, body.bytes));
  }

  void copyBodies(const Frontier& reads, StoredScratch& buffers) const {
    for (const auto& body : bodies) {
      auto view = checkedView(reads.view(body.slot), body.bytes);
      projection.copy(view, body.route, hits, body.first, body.end, buffers);
    }
  }
};

struct RetrievalBatch::StoredState {
  std::pmr::vector<StoredRun> spills;
  explicit StoredState(std::pmr::memory_resource* scratch) : spills(scratch) {}
};

ReadView RetrievalBatch::Dictionary::PreloadedPart::view(const Frontier& reads) const {
  return slot ? reads.view(*slot) : resident;
}

RetrievalBatch::Dictionary::Preload RetrievalBatch::Dictionary::preload(Frontier& reads) {
  auto preloadPart = [&](ReadRange range) -> PreloadedPart {
    if (auto resident = tryOrdinalPart(pins, range)) return {*resident, std::nullopt};
    return {{}, reads.require(range)};
  };
  Preload parts{};
  if (coldWholeDictionary) parts[0] = preloadPart(blockPart.whole());
  if (coldWholeDictionary || wholeOffsets) parts[1] = preloadPart(offsetPart.whole());
  return parts;
}

void RetrievalBatch::Dictionary::bindPreload(const Preload& parts, const Frontier& reads) {
  if (coldWholeDictionary) {
    bindDictionaryViews(parts[0].view(reads), parts[1].view(reads));
  } else if (wholeOffsets) {
    offsetData = checkedView(parts[1].view(reads), offsetTable.bytes).data();
  }
  triedOffsets = true;
}

void RetrievalBatch::Dictionary::retainPreload(Preload& parts) {
  auto retain = [&](PreloadedPart& part, ReadRange range) {
    if (!part.slot) return;
    auto view = tryOrdinalPart(pins, range);
    if (!view) throw std::logic_error("retrieval lost a dictionary view");
    part = {*view, std::nullopt};
  };
  retain(parts[0], blockPart.whole());
  retain(parts[1], offsetPart.whole());
}

struct RetrievalBatch::OrdinalRun {
  struct Hit {
    int32_t doc;
    RowIndex row;
  };

  struct Input {
    field_parts::Slice slice;
    LinearPack::Window window;
    OrdColReader::PredictedBlockInfo prediction{};
    size_t first = 0, end = 0; // Interval of rows served by this input.
    size_t slot = 0;

  };

  PostingsReader* reader;
  const DecodedFieldRecord* field;
  OrdColReader::Points points;
  OrdinalOutput output;
  bool knownPresent; // A value is known to need a dictionary even while some inputs are missing.
  bool needsMetadata = false; // The owned hits still need the whole prediction table.
  size_t metadataSlot = 0;
  std::optional<Dictionary::Preload> dictionaryReads; // Bound during the producing wave.
  std::pmr::vector<Hit> hits; // Own only the rows that still need an ordinal input.
  std::pmr::vector<Input> inputs;

  OrdinalRun(PostingsReader& reader, const DecodedFieldRecord& field, OrdinalOutput output,
             std::pmr::memory_resource& scratch)
      : reader(&reader), field(&field), points(field, reader.maxDoc()), output(output),
        knownPresent(points.allPresent()), hits(&scratch), inputs(&scratch) {}

  ReadRange range(const Input& input) const { return reader->core().part(input.slice, PartKind::COLUMN).whole(); }

  ReadRange metadataRange() const {
    return reader->core().part(points.metadataSlice(), PartKind::COLUMN_INDEX).whole();
  }

  bool pending() const { return needsMetadata || !inputs.empty(); }

  void addInput(size_t index, const OrdColReader::PredictedBlockInfo& prediction) {
    int32_t doc = hits[index].doc;
    bool predicted = points.predicted();
    if (!inputs.empty()) {
      auto& previous = inputs.back();
      if (previous.end == index &&
          (predicted ? doc / OrdColReader::BLOCK_SIZE == hits[previous.first].doc / OrdColReader::BLOCK_SIZE &&
                       doc % OrdColReader::BLOCK_SIZE < previous.window.end
                     : (uint64_t)doc < previous.window.end)) {
        ++previous.end;
        return;
      }
    }
    auto [window, slice] = predicted ? points.residualWindow(doc, prediction) : points.directWindow(doc);
    inputs.push_back({slice, window, prediction, index, index + 1});
  }

  static size_t before(size_t first, size_t end, int64_t limit, const auto& hitAt) {
    return screaming::gallopLowerBound((int64_t)first, (int64_t)end, limit,
                                      [&](int64_t i) { return (int64_t)hitAt(i).doc; });
  }

  void decodeValues(const Input& input, ReadView bytes, const auto& hitAt, auto&& write) const {
    auto values = input.window.bind(bytes);
    int32_t lastDoc = -1;
    int32_t ord = 0;
    for (size_t i = input.first; i < input.end; ++i) {
      auto hit = hitAt(i);
      if (hit.doc != lastDoc) {
        ord = points.predicted()
            ? points.predictedOrd(hit.doc, input.prediction, values.select64(hit.doc % OrdColReader::BLOCK_SIZE))
            : points.directOrd(hit.doc, values);
        lastDoc = hit.doc;
      }
      if (ord) write(hit, ord);
    }
  }

  void visitWindows(ReadView metadata, size_t count, const auto& hitAt, auto&& visit) const {
    if (!points.predicted()) {
      for (size_t i = 0; i < count;) {
        auto [window, slice] = points.directWindow(hitAt(i).doc);
        size_t end = before(i + 1, count, window.end, hitAt);
        visit(Input{slice, window, {}, i, end});
        i = end;
      }
      return;
    }
    auto predictions = points.bindMetadata(metadata);
    for (size_t i = 0; i < count;) {
      uint64_t block = hitAt(i).doc / OrdColReader::BLOCK_SIZE;
      auto info = predictions.blockAt(block);
      int64_t start = block * OrdColReader::BLOCK_SIZE;
      size_t end = before(i + 1, count, start + OrdColReader::BLOCK_SIZE, hitAt);
      while (i < end) {
        auto [window, slice] = points.residualWindow(hitAt(i).doc, info);
        size_t next = before(i + 1, end, start + window.end, hitAt);
        visit(Input{slice, window, info, i, next});
        i = next;
      }
    }
  }

  void prepare(RetrievalBatch& batch, Frontier& reads, bool unlimited) {
    if (needsMetadata) metadataSlot = reads.require(metadataRange());
    for (auto& input : inputs) input.slot = reads.require(range(input));
    if (!unlimited || !knownPresent || dictionaryReads) return;
    auto pool = MemPool::threadLocalPoolGuard();
    Dictionary dictionary(batch, pool.pool(), *reader, *field);
    dictionaryReads = dictionary.preload(reads);
  }

  void consume(RetrievalBatch& batch, const Frontier& reads, bool unlimited) {
    auto pool = MemPool::threadLocalPoolGuard();
    Dictionary dictionary(batch, pool.pool(), *reader, *field, hits.size());
    if (dictionaryReads) dictionary.bindPreload(*dictionaryReads, reads);
    auto hitAt = [&](size_t i) { return hits[i]; };
    auto consume = [&](const auto& valueOutput) {
      auto writeValue = [&](Hit hit, int32_t ord) {
        knownPresent = true;
        auto& memory = *output.memory;
        auto& slot = output.multiple.empty()
            ? ordinalSlot<false>(hit.row, output.single, output.multiple, memory)
            : ordinalSlot<true>(hit.row, output.single, output.multiple, memory);
        if (unlimited) {
          writeOrdinal(batch, dictionary, ord, slot, memory, valueOutput, [&] { return output.source; });
        } else {
          int32_t target = ord - 1;
          auto block = dictionary.terms.blockForOrd(target);
          dictionary.misses.push_back({reader, field, block.ordinal, target,
                                       {&slot, &memory, output.writer, output.source}, {}});
        }
        if (output.multiple.empty() && output.present) output.present[hit.row] = 1;
      };
      if (needsMetadata) {
        needsMetadata = false;
        auto metadata = reads.view(metadataSlot);
        if (unlimited) {
          ReadScopeAccess pins(batch.req.readScope);
          OrdColReader::Points::Cursor cursor(points, reader->core(), pins, metadata);
          for (size_t i = 0; i < hits.size(); ++i) {
            auto hit = hits[i];
            int32_t ord = cursor.ordAt<true>(hit.doc);
            if (ord == OrdColReader::Points::Cursor::MISS) addInput(i, cursor.prediction());
            else if (ord) writeValue(hit, ord);
          }
        } else {
          visitWindows(metadata, hits.size(), hitAt, [&](Input input) {
            if (input.slice.bytes) inputs.push_back(input);
            else decodeValues(input, {}, hitAt, writeValue);
          });
        }
      } else {
        for (const auto& input : inputs) decodeValues(input, reads.view(input.slot), hitAt, writeValue);
        inputs.clear();
      }
    };
    if (output.writer) consume(NativeValueOutput());
    else consume(IpValueOutput(ValueOutputContext{std::string(output.source), *output.memory}));
    // Preserve only dictionary inputs needed by a later residual wave.
    if (pending() && dictionaryReads) dictionary.retainPreload(*dictionaryReads);
    batch.finish(dictionary);
  }
};

struct RetrievalBatch::OrdinalState {
  std::pmr::vector<OrdinalRun> spills;
  explicit OrdinalState(std::pmr::memory_resource* scratch) : spills(scratch) {}
};

RetrievalBatch::OrdinalSource RetrievalBatch::ordinalSource(PostingsReader& reader,
                                                             const DecodedFieldRecord& field, size_t rows) {
  return OrdinalSource(*this, reader, field, rows);
}

RetrievalBatch::OrdinalSource::OrdinalSource(RetrievalBatch& batch, PostingsReader& reader,
                                             const DecodedFieldRecord& field, size_t rows) try {
  int32_t maxDoc = reader.maxDoc();
  if (!OrdColReader::Points::supports(field, maxDoc)) return;
  auto& req = batch.req;
  points = true;
  if (req.hasReadPinLimit() || req.testForceOrdinalPoints) return;

  const auto& column = *field.ordColumn();
  auto& core = reader.core();
  auto values = column.values();
  auto& file = *core.getFile(values.location.filenum());
  uint64_t records = column.mode == field_parts::OrdMode::PREDICTED ? OrdColumnFormat::metadataBytes(maxDoc) : 0;
  if (!core.isCached(values)) {
    whole = core.slice({values.location, values.bytes + records}, PartKind::COLUMN).data();
    points = false;
    return;
  }
  ReadScopeAccess pins(req.readScope);
  auto& owner = pins.owner(file);
  if (owner.headroom() || !values.bytes) {
    auto extent = ReadScopeAccess::extent(file, values.location.offset(), values.bytes + records);
    if (!values.bytes || !records) {
      auto kind = values.bytes ? PartKind::COLUMN : PartKind::COLUMN_INDEX;
      if (!extent.length()) {
        points = false;
        return;
      }
      ReadScopeAccess::check(file, extent, kind);
      if (auto view = ReadScopeAccess::tryChecked(owner, file, extent, kind)) {
        observeOrdinalRead([&] { return ReadPart(file, extent.offset(), extent.length(), kind).whole(); });
        whole = view->data();
        points = false;
        return;
      }
      auto parts = std::array{SegmentCore::TypedSlice{{values.location, extent.length()}, kind}};
      std::span<const SegmentCore::TypedSlice> checked(parts);
      Signal::emit("ordinalCoverMiss", &file, &checked);
    } else {
      auto parts = std::array{SegmentCore::TypedSlice{values, PartKind::COLUMN},
                              SegmentCore::TypedSlice{{values.end(), records}, PartKind::COLUMN_INDEX}};
      std::array<ReadView, 2> views;
      if (core.tryAdjacentSlices(pins, parts, views)) {
        whole = views[0].data();
        points = false;
        return;
      }
      std::span<const SegmentCore::TypedSlice> checked(parts);
      Signal::emit("ordinalCoverMiss", &file, &checked);
    }
    return;
  }

  // A backend without native records uses the point reader's ordinary typed pins.
  if (!owner.pinNodes()) return;
  auto payload = core.part(values, PartKind::COLUMN).whole();
  auto metadata = core.part({values.end(), records}, PartKind::COLUMN_INDEX).whole();
  uint32_t chunkLimit = 2 * (uint32_t)std::min<size_t>(rows, 64);
  cover.emplace(pins, payload, metadata, chunkLimit);
  if (!*cover) {
    cover.reset();
    return;
  }
  if (auto views = cover->tryBindAdjacent(payload, metadata)) {
    observeOrdinalRead([&] { return payload; });
    if (records) observeOrdinalRead([&] { return metadata; });
    whole = (*views)[0].data();
    points = false;
    return;
  }
  cover.reset();
  if (Signal::observed()) [[unlikely]] {
    auto parts = std::array{SegmentCore::TypedSlice{values, PartKind::COLUMN},
                            SegmentCore::TypedSlice{{values.end(), records}, PartKind::COLUMN_INDEX}};
    std::span<const SegmentCore::TypedSlice> checked(parts);
    if (!records) checked = checked.first(1);
    Signal::emit("ordinalCoverMiss", &file, &checked);
  }
} catch (...) {
  rethrowStorageReadError();
}

RetrievalBatch::OrdinalSource::~OrdinalSource() = default;

void RetrievalBatch::OrdinalSource::dropCover() noexcept {
  whole = nullptr;
  cover.reset();
}

void RetrievalBatch::OrdinalMisses::Delete::operator()(OrdinalRun* run) const noexcept { delete run; }

void RetrievalBatch::deferOrdinalPoint(OrdinalMisses& misses, PostingsReader& reader, const DecodedFieldRecord& field,
    int32_t doc, uint32_t row, const OrdColumnFormat::PredictedBlockInfo& prediction, OrdinalOutput output) {
  if (!misses.run) misses.run.reset(new OrdinalRun(reader, field, output, scratch));
  auto& run = *misses.run;
  size_t index = run.hits.size();
  run.hits.push_back({doc, row});
  run.addInput(index, prediction);
}

void RetrievalBatch::deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> segDocs, OrdinalOutput output) {
  OrdinalRun run(reader, field, output, scratch);
  run.hits.reserve(rows.size());
  for (auto row : rows) run.hits.push_back({segDocs[row].docId(), row});
  if (run.points.predicted()) {
    run.needsMetadata = true;
  } else {
    auto hitAt = [&](size_t i) { return run.hits[i]; };
    run.visitWindows({}, rows.size(), hitAt, [&](OrdinalRun::Input input) {
      if (input.slice.bytes) run.inputs.push_back(input);
    });
  }
  enqueueOrdinal(std::move(run));
}

void RetrievalBatch::finish(OrdinalMisses misses, bool knownPresent) {
  assert(misses.run);
  misses.run->knownPresent |= knownPresent;
  enqueueOrdinal(std::move(*misses.run));
}

void RetrievalBatch::enqueueOrdinal(OrdinalRun&& run) {
  if (!run.pending()) return;
  std::lock_guard lock(mutex);
  if (!ordinals) ordinals = std::make_unique<OrdinalState>(&scratch);
  ordinals->spills.push_back(std::move(run));
  deferred.store(true, std::memory_order_release);
}

struct RetrievalBatch::NumericRun {
  struct Hit {
    int32_t doc;
    int32_t rank; // Negative until a sparse column's docs bitmap is bound.
    RowIndex row;
  };

  struct Input {
    NumBlockInfo block;
    uint64_t start = 0, bytes = 0; // Relative to the payload.
    size_t first = 0, end = 0; // Interval of hits served by this input.
    size_t slot = 0;
  };

  PostingsReader* reader;
  const DecodedFieldRecord* field;
  NumericPoints points;
  std::unique_ptr<NumericWriter> writer;
  bool needsMetadata = false; // The hits still need the directory, and ranks from a sparse bitmap.
  size_t directorySlot = 0;
  size_t bitmapSlot = 0;
  std::pmr::vector<Hit> hits; // Own only the rows that still need a value.
  std::pmr::vector<Input> inputs;

  NumericRun(PostingsReader& reader, const DecodedFieldRecord& field, const NumericWriter& writer,
             std::pmr::memory_resource& scratch)
      : reader(&reader), field(&field), points(field, reader.maxDoc()), writer(writer.clone()),
        hits(&scratch), inputs(&scratch) {}

  bool pending() const { return needsMetadata || !inputs.empty(); }

  ReadRange range(field_parts::Slice slice, PartKind kind) const { return reader->core().part(slice, kind).whole(); }

  // Hits arrive in rank order. A window that overlaps or abuts the last one in its block extends it.
  void addInput(size_t index, const NumBlockInfo& block) {
    int32_t rank = hits[index].rank;
    auto [start, bytes, shift] = NumericPoints::window(rank, block);
    if (!bytes) {
      writer->write(hits[index].row, NumericPoints::value(rank, block, nullptr, shift));
      return;
    }
    if (!inputs.empty()) {
      auto& previous = inputs.back();
      if (previous.end == index &&
          hits[previous.first].rank / NumericPoints::BLOCK_SIZE == rank / NumericPoints::BLOCK_SIZE &&
          start >= previous.start && start <= previous.start + previous.bytes) {
        previous.bytes = std::max(previous.start + previous.bytes, start + bytes) - previous.start;
        ++previous.end;
        return;
      }
    }
    inputs.push_back({block, start, bytes, index, index + 1});
  }

  void decode(const Input& input, ReadView view) const {
    if (view.size() != input.bytes || !view.data()) {
      throw std::out_of_range("numeric point view does not match its window");
    }
    for (size_t i = input.first; i < input.end; ++i) {
      int32_t rank = hits[i].rank;
      auto [start, bytes, shift] = NumericPoints::window(rank, input.block);
      writer->write(hits[i].row, NumericPoints::value(rank, input.block, view.data() + (start - input.start), shift));
    }
  }

  void prepare(Frontier& reads) {
    if (needsMetadata) {
      directorySlot = reads.require(range(points.directory, PartKind::COLUMN_INDEX));
      if (!points.dense()) bitmapSlot = reads.require(range(points.bitmap, PartKind::DOCS_BITMAP));
      return;
    }
    auto payload = reader->core().part(points.payload, PartKind::COLUMN);
    for (auto& input : inputs) input.slot = reads.require(payload.subrange(input.start, input.bytes));
  }

  void bindRanks(ReadView bitmap) {
    DocsReader docs(bitmap, field->docsWithField, reader->maxDoc());
    auto iter = docs.bitmapIterator();
    int32_t found = -1;
    size_t kept = 0;
    for (auto hit : hits) {
      if (found < hit.doc) found = iter.advance(hit.doc);
      if (found != hit.doc) continue;
      hit.rank = iter.rank();
      hits[kept++] = hit;
    }
    hits.resize(kept);
  }

  void consume(RetrievalBatch& batch, const Frontier& reads, bool unlimited) {
    if (!needsMetadata) {
      for (const auto& input : inputs) decode(input, reads.view(input.slot));
      inputs.clear();
      return;
    }
    needsMetadata = false;
    if (!points.dense()) bindRanks(reads.view(bitmapSlot));
    auto directory = reads.view(directorySlot);
    if (unlimited) {
      // Values that are resident by now are read in place.
      ReadScopeAccess pins(batch.req.readScope);
      NumericPoints::Cursor cursor(points, reader->core(), pins, directory);
      for (size_t i = 0; i < hits.size(); ++i) {
        int64_t value;
        if (cursor.tryValue(hits[i].rank, value)) writer->write(hits[i].row, value);
        else addInput(i, cursor.block());
      }
      return;
    }
    NumericPoints::Blocks blocks(points, directory);
    int64_t current = -1;
    NumBlockInfo block{};
    for (size_t i = 0; i < hits.size(); ++i) {
      int64_t index = hits[i].rank / NumericPoints::BLOCK_SIZE;
      if (index != current) {
        block = blocks.blockAt(index);
        current = index;
      }
      addInput(i, block);
    }
  }
};

struct RetrievalBatch::NumericState {
  std::pmr::vector<NumericRun> spills;
  explicit NumericState(std::pmr::memory_resource* scratch) : spills(scratch) {}
};

void RetrievalBatch::NumericMisses::Delete::operator()(NumericRun* run) const noexcept { delete run; }

void RetrievalBatch::deferNumericPoint(NumericMisses& misses, PostingsReader& reader, const DecodedFieldRecord& field,
    int32_t rank, uint32_t row, const NumBlockInfo& block, const NumericWriter& writer) {
  if (!misses.run) misses.run.reset(new NumericRun(reader, field, writer, scratch));
  auto& run = *misses.run;
  size_t index = run.hits.size();
  run.hits.push_back({-1, rank, row});
  run.addInput(index, block);
}

void RetrievalBatch::deferNumericRows(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> segDocs, const NumericWriter& writer) {
  NumericRun run(reader, field, writer, scratch);
  bool dense = run.points.dense();
  run.hits.reserve(rows.size());
  for (auto row : rows) {
    int32_t doc = segDocs[row].docId();
    run.hits.push_back({doc, dense ? doc : -1, row});
  }
  run.needsMetadata = !run.hits.empty();
  enqueueNumeric(std::move(run));
}

void RetrievalBatch::finish(NumericMisses misses) {
  assert(misses.run);
  enqueueNumeric(std::move(*misses.run));
}

void RetrievalBatch::enqueueNumeric(NumericRun&& run) {
  if (!run.pending()) return;
  std::lock_guard lock(mutex);
  if (!numerics) numerics = std::make_unique<NumericState>(&scratch);
  numerics->spills.push_back(std::move(run));
  deferred.store(true, std::memory_order_release);
}

RetrievalBatch::~RetrievalBatch() = default;

void RetrievalBatch::loadStored(IndexReader& index, size_t segment, const DecodedFieldRecord& field,
    std::span<const StoredReq> fields,
    std::span<RowIndex> rows, std::span<const segdoc> segDocs, std::pmr::memory_resource& output, uint64_t flags) {
  auto& reader = index.segments()[segment].postingsReader();
  auto& core = reader.core();
  const auto& part = *field.stored();
  StoredProjection projection{reader, field, fields, output, reader.openStoredMetadata(field, true)};
  if (projection.metadata) {
    if (!projection.partition([&](const StoredReq& r) {
      projection.loadFallback(r, req, index, segment, rows, segDocs, flags, *this);
    })) return;
    if (part.dictionaryBytes) projection.dictionary = projection.metadata->decompressionDictionary(true);
  }
  ReadScopeAccess pins(req.readScope);
  auto dirs = tryStoredDirectories(core, part, pins);
  auto hits = rows | std::views::transform([&](RowIndex row) { return StoredHit{segDocs[row].docId(), row}; });
  std::optional<StoredRun> miss;
  auto pending = [&]() -> StoredRun& {
    if (!miss) miss.emplace(projection, index, segment, segDocs, flags, dirs, &scratch);
    return *miss;
  };
  if (projection.metadata && dirs.firstDocs && dirs.offsets) {
    std::optional<StoredScratch> buffers;
    projection.readBodies(dirs, hits, pins, [&]() -> StoredScratch& {
      if (!buffers) buffers.emplace(&scratch);
      return *buffers;
    }, [&](auto route, uint64_t start, uint64_t bytes, size_t first, size_t end) {
      auto& defer = pending();
      size_t dest = defer.hits.size();
      for (size_t i = first; i < end; ++i) defer.hits.push_back(hits[i]);
      defer.bodies.push_back({route, start, bytes, dest, defer.hits.size()});
    });
    if (!miss) return;
  } else {
    pending().hits.assign(hits.begin(), hits.end());
  }

  enqueueStored(std::move(*miss));
}

void RetrievalBatch::deferLimitedStored(IndexReader& index, size_t segment, const DecodedFieldRecord& field,
    std::span<const StoredReq> fields, std::span<RowIndex> rows, std::span<const segdoc> segDocs,
    std::pmr::memory_resource& output, uint64_t flags) {
  auto& reader = index.segments()[segment].postingsReader();
  StoredRun run({reader, field, fields, output, nullptr}, index, segment, segDocs, flags, {}, &scratch);
  run.hits.reserve(rows.size());
  for (auto row : rows) run.hits.push_back({segDocs[row].docId(), row});
  enqueueStored(std::move(run));
}

void RetrievalBatch::enqueueStored(StoredRun&& run) {
  std::lock_guard lock(mutex);
  if (!stored) stored = std::make_unique<StoredState>(&scratch);
  stored->spills.push_back(std::move(run));
  deferred.store(true, std::memory_order_release);
}

void RetrievalBatch::prepareStored(StoredRun& run, Frontier& reads, Frontier* persistent) {
  auto& p = run.projection;
  const auto& part = *p.field.stored();
  auto& core = p.reader.core();
  if (!p.metadata) persistent->require(core.part(part.names(), PartKind::STORED_INDEX).whole());
  if (run.needsDictionary()) {
    persistent->require(core.part(part.dictionary(), PartKind::STORED).whole());
    run.openingDictionary = true;
  }
  if (run.bodies.empty()) run.requireDirectories(reads);
  else run.requireBodies(reads);
}

bool RetrievalBatch::consumeStored(StoredRun& run, const Frontier& reads, StoredScratch& buffers) {
  auto& p = run.projection;
  if (!p.metadata) {
    p.metadata = p.reader.openStoredMetadata(p.field);
    auto rows = run.rows(scratch);
    if (!p.partition([&](const StoredReq& r) {
      p.loadFallback(r, req, run.index, run.segment, rows, run.segDocs, run.flags, *this);
    })) return false;
  }
  if (run.openingDictionary) {
    p.dictionary = p.metadata->decompressionDictionary();
    run.openingDictionary = false;
  }
  if (!run.bodies.empty()) {
    run.copyBodies(reads, buffers);
    return false;
  }
  run.bindDirectories(reads);
  if (run.needsDictionary()) p.dictionary = p.metadata->decompressionDictionary(true);
  ReadScopeAccess pins(req.readScope);
  p.readBodies(run.dirs, run.hits, pins, [&]() -> StoredScratch& { return buffers; },
      [&](auto route, uint64_t start, uint64_t bytes, size_t first, size_t end) {
    run.bodies.push_back({route, start, bytes, first, end});
  });
  run.dirs = {};
  return !run.bodies.empty();
}

// A finite entitlement makes each round's lifetime part of admission. Resident
// ranges go through the same rounds, so residency cannot change pin overlap.
void RetrievalBatch::resolveLimitedStored(std::pmr::vector<StoredRun>& runs, StoredScratch& buffers) {
  auto open = [&](auto&& require, auto&& finish) {
    ResourceReadScope staging(ReadRole::PERSISTENT);
    Frontier metadata(staging.scope, scratch);
    for (auto& run : runs) require(run, metadata);
    settle(metadata);
    for (auto& run : runs) finish(run);
  };
  open([](StoredRun& run, Frontier& names) {
    auto& p = run.projection;
    p.metadata = p.reader.openStoredMetadata(p.field, true);
    if (!p.metadata) names.require(p.reader.core().part(p.field.stored()->names(), PartKind::STORED_INDEX).whole());
  }, [](StoredRun& run) {
    auto& p = run.projection;
    if (!p.metadata) p.metadata = p.reader.openStoredMetadata(p.field);
    p.partition([](const StoredReq&) {});
  });
  if (std::ranges::any_of(runs, &StoredRun::needsDictionary)) {
    open([](StoredRun& run, Frontier& dictionaries) {
      if (!run.needsDictionary()) return;
      auto& p = run.projection;
      p.dictionary = p.metadata->decompressionDictionary(true);
      if (!p.dictionary) {
        dictionaries.require(p.reader.core().part(p.field.stored()->dictionary(), PartKind::STORED).whole());
      }
    }, [](StoredRun& run) {
      if (run.needsDictionary()) run.projection.dictionary = run.projection.metadata->decompressionDictionary();
    });
  }
  {
    Frontier routing(req.readScope, scratch);
    for (auto& run : runs) {
      if (run.projection.hasStored()) run.requireDirectories(routing);
    }
    settle(routing);
    for (auto& run : runs) {
      if (!run.projection.hasStored()) continue;
      run.bindDirectories(routing);
      run.projection.routeBodies(run.dirs, run.hits, [&](auto route, auto start, auto bytes, auto first, auto end) {
        run.bodies.push_back({route, start, bytes, first, end});
      });
      run.dirs = {};
    }
  }
  {
    Frontier bodies(req.readScope, scratch);
    for (auto& run : runs) {
      if (run.projection.hasStored()) run.requireBodies(bodies);
    }
    settle(bodies);
    for (const auto& run : runs) run.copyBodies(bodies, buffers);
  }
  // A column fallback may retain other request pins. Run it after body copy-out.
  for (const auto& run : runs) {
    const auto& p = run.projection;
    for (const auto& r : p.fields) {
      if (FieldType::storage(r.fieldType->type()) == FieldType::Storage::TERMS
          && p.metadata->fieldId(r.fieldName) < 0) {
        auto rows = run.rows(scratch);
        p.loadFallback(r, req, run.index, run.segment, rows, run.segDocs, run.flags, *this);
      }
    }
  }
  runs.clear();
}

size_t RetrievalBatch::Frontier::require(ReadRange range) {
  if (!round) round.emplace(scope);
  auto extent = range.extent();
  auto [entry, inserted] = slots.try_emplace(Key((uintptr_t)&range.file(), range.kind(),
                                                 extent.offset(), extent.length()), 0);
  if (inserted) entry->second = round->require(range);
  return entry->second;
}

void RetrievalBatch::Frontier::submit() {
  if (round) round->submit();
}

void RetrievalBatch::Frontier::wait() {
  if (!round) return;
  round->wait();
  for (const auto& [key, slot] : slots) {
    if (!round->ok(slot)) std::rethrow_exception(round->error(slot));
  }
}

void RetrievalBatch::settle(Frontier& reads, Frontier* persistent) const {
  checkCancelled();
  if (reads.pending() || (persistent && persistent->pending())) {
    Signal::emit("retrievalReadWave");
    reads.submit();
    if (persistent) persistent->submit();
    reads.wait();
    if (persistent) persistent->wait();
    checkCancelled();
  }
}

RetrievalBatch::RetrievalBatch(SearchRequest& req)
    : req(req), scratch(req.memoryTracker, "lookup scratch", "retrieval", &retrievalScratchUpstream), spills(&scratch) {
  Signal::emit("retrievalBatch", &req);
}

void RetrievalBatch::checkCancelled() const {
  if (req.waitCancellation.stop_requested()) {
    throw RequestError("request cancelled");
  }
}

ReadView RetrievalBatch::readOrdinalMetadata(Dictionary& dict, field_parts::Slice metadata) {
  auto& core = dict.reader.core();
  auto column = core.part(metadata, PartKind::COLUMN_INDEX).whole();
  if (auto ready = tryOrdinalPart(dict.pins, column)) return *ready;
  dict.releaseCover();
  checkCancelled();
  auto readColumn = [&] {
    auto view = req.readScope.pin(column);
    checkCancelled();
    return view;
  };
  if (dict.field.docsWithField != dict.reader.maxDoc()) return readColumn();
  if (dict.coldWholeDictionary) {
    Frontier eager(req.readScope, scratch);
    size_t columnSlot = eager.require(column);
    WholeRead whole(eager, dict.pins, dict.blockPart.whole(), dict.offsetPart.whole());
    settle(eager);
    dict.bindDictionaryViews(whole.blockView(eager), whole.offsetView(eager));
    auto result = eager.view(columnSlot);
    eager.adopt();
    return result;
  }
  if (!dict.offsetTable.bytes || !dict.wholeOffsets) return readColumn();

  auto offsets = dict.offsetPart.whole();
  dict.triedOffsets = true;
  if (auto ready = tryOrdinalPart(dict.pins, offsets)) {
    dict.offsetData = checkedView(*ready, dict.offsetTable.bytes).data();
    return readColumn();
  }

  ReadRound round(req.readScope);
  size_t columnSlot = round.require(column);
  size_t offsetSlot = round.require(offsets);
  Signal::emit("retrievalReadWave");
  round.submit();
  round.wait();
  if (!round.ok(columnSlot)) std::rethrow_exception(round.error(columnSlot));
  if (!round.ok(offsetSlot)) std::rethrow_exception(round.error(offsetSlot));
  checkCancelled();
  dict.offsetData = checkedView(round.view(offsetSlot), dict.offsetTable.bytes).data();
  auto result = round.view(columnSlot);
  round.adopt();
  return result;
}

void RetrievalBatch::writePoints(TermsEnum& terms, std::span<const Miss> points) {
  int32_t lastOrd = -1;
  Destination last{};
  std::string_view value;
  for (const auto& point : points) {
    auto dest = point.destination;
    if (point.ordinal != lastOrd) terms.advanceOrdInBlock(point.ordinal);
    if (point.ordinal != lastOrd || dest.memory != last.memory || dest.write != last.write || dest.source != last.source) {
      auto term = (std::string_view)terms.term();
      value = dest.write ? dest.write(term, *dest.memory)
                         : IpValueOutput(ValueOutputContext{std::string(dest.source), *dest.memory})(term);
    }
    *dest.slot = value;
    lastOrd = point.ordinal;
    last = dest;
  }
}

void RetrievalBatch::drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& runs,
                           std::pmr::vector<OrdinalRun>& pointRuns, std::pmr::vector<NumericRun>& numberRuns) {
  std::lock_guard lock(mutex);
  deferred.store(false, std::memory_order_relaxed);
  if (misses.empty() && spills.size() == 1) {
    misses = std::move(spills.front());
  } else {
    size_t size = misses.size();
    for (const auto& run : spills) size += run.size();
    misses.reserve(size);
    for (const auto& run : spills) misses.insert(misses.end(), run.begin(), run.end());
  }
  spills.clear();
  if (stored && !stored->spills.empty()) {
    assert(runs.empty());
    runs.swap(stored->spills);
  }
  if (ordinals && !ordinals->spills.empty()) {
    if (pointRuns.empty()) pointRuns.swap(ordinals->spills);
    else {
      for (auto& run : ordinals->spills) pointRuns.push_back(std::move(run));
      ordinals->spills.clear();
    }
  }
  if (numerics && !numerics->spills.empty()) {
    for (auto& run : numerics->spills) numberRuns.push_back(std::move(run));
    numerics->spills.clear();
  }
}

void RetrievalBatch::resolveSpills() {
  checkCancelled();
  auto& memory = scratch;
  std::pmr::vector<Miss> misses(&memory);
  std::pmr::vector<StoredRun> runs(&memory);
  std::pmr::vector<OrdinalRun> pointRuns(&memory);
  std::pmr::vector<NumericRun> numberRuns(&memory);
  StoredScratch buffers(&memory);
  drain(misses, runs, pointRuns, numberRuns);
  bool allowWhole = !req.hasReadPinLimit();
  if (!allowWhole && !runs.empty()) {
    resolveLimitedStored(runs, buffers);
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs, pointRuns, numberRuns);
  }
  auto dictionaryKey = [](const Miss& point) {
    return std::pair((uintptr_t)point.reader, (uintptr_t)point.field);
  };
  struct Work {
    std::span<const Miss> points;
    TermsEnum::OrdinalBlock block;
    size_t slot;
    uint64_t bytes; // Expected length of the pending view.
    std::optional<uint64_t> firstBit; // Engaged when the slot holds offsets.
    std::optional<ReadRange> blockRange; // A routed block to submit in the next wave.
  };
  struct WholeWork {
    std::span<const Miss> points;
    WholeRead<Frontier> read;
  };
  // A dictionary's blocks and offset table share a file. Engagement also remembers a declined loan.
  using SpillBorrow = std::optional<ReadScopeAccess::ItemRead>;
  auto byBlock = [](auto points) {
    return points | std::views::chunk_by([](const Miss& a, const Miss& b) { return a.block == b.block; });
  };
  auto decode = [](TermsEnum& terms, TermsEnum::OrdinalBlock block, ReadView view, std::span<const Miss> points) {
    terms.bindBlock(block, view);
    writePoints(terms, points);
  };
  auto byDictionary = [&](auto entries, auto&& pointAt, auto&& visit) {
    for (auto group : entries | std::views::chunk_by([&](const auto& a, const auto& b) {
           return dictionaryKey(pointAt(a)) == dictionaryKey(pointAt(b));
         })) {
      const auto& point = pointAt(group.front());
      auto pool = MemPool::threadLocalPoolGuard();
      SpillBorrow borrow;
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      visit(terms, borrow, point.reader->core(), point.field->termBlockOffsets(), group);
    }
  };
  ReadScopeAccess pins(req.readScope);
  auto tryExact = [&](SpillBorrow& borrow, const ReadPart& part, uint64_t start, const ReadRange& range) {
    if (!borrow) borrow.emplace(pins, range.file(), 1);
    auto bytes = range.extent().length();
    auto* data = borrow->tryBindScratch(part, start, bytes, [&] {
      auto view = pins.tryPin(range);
      return view ? checkedView(*view, bytes).data() : nullptr;
    });
    if (data) observeOrdinalRead([&] { return range; });
    return data;
  };
  auto decodeResident = [&](TermsEnum& terms, SpillBorrow& borrow, TermsEnum::OrdinalBlock block,
                            const ReadPart& part, uint64_t start, const ReadRange& range, std::span<const Miss> hits) {
    auto* data = tryExact(borrow, part, start, range);
    if (!data) return false;
    decode(terms, block, ReadView(data, (size_t)range.extent().length()), hits);
    terms.discardBlock();
    borrow->reset();
    return true;
  };
  auto missAt = [](const Miss& point) -> const Miss& { return point; };
  auto workAt = [](const Work& work) -> const Miss& { return work.points.front(); };
  std::pmr::vector<Work> blocks(&memory);
  std::pmr::vector<Miss> blockPoints(&memory);
  while (!misses.empty() || !blocks.empty() || !runs.empty() || !pointRuns.empty() || !numberRuns.empty()) {
    // Under a finite limit, release each ordinal phase before routing any blocks.
    bool ordinalPhase = !allowWhole && !pointRuns.empty();
    auto activeMisses = ordinalPhase ? std::span<Miss>() : std::span(misses);
    std::ranges::sort(activeMisses, {}, [&](const Miss& point) {
      return std::tuple(dictionaryKey(point), point.block, point.ordinal);
    });

    Frontier first(req.readScope, memory);
    for (auto& run : pointRuns) run.prepare(*this, first, allowWhole);
    for (auto& run : numberRuns) run.prepare(first);
    // Keep an independent persistent owner for lazy names and dictionaries.
    std::optional<ResourceReadScope> staging;
    std::optional<Frontier> persistent;
    if (std::ranges::any_of(runs, &StoredRun::needsPersistent)) {
      staging.emplace(ReadRole::PERSISTENT);
      persistent.emplace(staging->scope, memory);
    }
    for (auto& run : runs) prepareStored(run, first, persistent ? &*persistent : nullptr);
    std::pmr::vector<Work> work(&memory);
    work.swap(blocks);
    for (auto& item : work) item.slot = first.require(*item.blockRange);
    std::pmr::vector<WholeWork> wholeWork(&memory);
    byDictionary(activeMisses, missAt, [&](TermsEnum& terms, SpillBorrow& borrow, SegmentCore& core,
                                           auto table, auto points) {
      auto data = points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      auto offsetPart = core.part(table, PartKind::TERM_OFFSETS);
      if (allowWhole && demandWholeDictionary(data, table)) {
        wholeWork.push_back({points, WholeRead(first, pins, blockPart.whole(), offsetPart.whole())});
        return;
      }
      bool wholeTable = allowWhole && table.bytes <= WHOLE_OFFSETS_BYTES;
      std::optional<ReadView> wholeView;
      bool triedTable = false;
      for (auto group : byBlock(points)) {
        auto hits = std::span<const Miss>(group);
        auto block = terms.blockForOrd(hits.front().ordinal);
        BlockExtent extent;
        for (const auto& point : hits) {
          if (point.extent.bytes) {
            extent = point.extent;
            break;
          }
        }
        if (!extent.bytes) {
          if (wholeTable && !triedTable) {
            triedTable = true;
            wholeView = tryOrdinalPart(pins, offsetPart.whole());
            if (wholeView) checkedView(*wholeView, table.bytes);
          }
          uint64_t firstBit = terms.offsetBit(block.ordinal);
          auto range = offsetPart.whole();
          auto offsets = wholeView;
          if (!wholeTable) {
            auto [start, bytes] = terms.offsetWindow(block.ordinal, firstBit);
            range = offsetPart.subrange(start, bytes);
            firstBit &= 7;
            if (!bytes) offsets = ReadView();
            else if (allowWhole) {
              if (auto* data = tryExact(borrow, offsetPart, start, range)) offsets.emplace(data, (size_t)bytes);
            }
          }
          if (!offsets) {
            work.push_back({hits, block, first.require(range), range.extent().length(), firstBit, std::nullopt});
            continue;
          }
          auto [start, bytes] = terms.blockExtent(block.ordinal, offsets->data(), firstBit);
          extent = {start, bytes};
        }
        auto blockRange = blockPart.subrange(extent.start, extent.bytes);
        if (!allowWhole) {
          blocks.push_back({hits, block, 0, extent.bytes, std::nullopt, blockRange});
        } else if (!decodeResident(terms, borrow, block, blockPart, extent.start, blockRange, hits)) {
          work.push_back({hits, block, first.require(blockRange), extent.bytes, std::nullopt, std::nullopt});
        }
      }
    });
    settle(first, persistent ? &*persistent : nullptr);

    for (const auto& item : wholeWork) {
      const auto& point = item.points.front();
      auto pool = MemPool::threadLocalPoolGuard();
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      auto data = checkedView(item.read.blockView(first), point.field->terms()->dictionaryBytes);
      auto offsets = checkedView(item.read.offsetView(first), point.field->termBlockOffsets().bytes);
      for (auto group : byBlock(item.points)) {
        auto block = terms.blockForOrd(group.front().ordinal);
        auto [start, bytes] = terms.blockExtent(block.ordinal, offsets.data(), terms.offsetBit(block.ordinal));
        decode(terms, block, data.subspan(start, bytes), group);
      }
    }

    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SpillBorrow& borrow, SegmentCore& core,
                                              auto table, auto entries) {
      auto data = entries.front().points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      bool wholeTable = allowWhole && table.bytes <= WHOLE_OFFSETS_BYTES;
      const char* tableData = nullptr;
      for (const auto& item : entries) {
        if (!item.firstBit) {
          decode(terms, item.block, checkedView(first.view(item.slot), item.bytes), item.points);
          continue;
        }
        const char* offsets = tableData;
        if (!offsets) {
          offsets = checkedView(first.view(item.slot), item.bytes).data();
          if (wholeTable) tableData = offsets;
        }
        auto [start, bytes] = terms.blockExtent(item.block.ordinal, offsets, *item.firstBit);
        auto range = blockPart.subrange(start, bytes);
        if (allowWhole && decodeResident(terms, borrow, item.block, blockPart, start, range, item.points)) continue;
        blocks.push_back({item.points, item.block, 0, bytes, std::nullopt, range});
      }
    });
    for (auto& run : pointRuns) run.consume(*this, first, allowWhole);
    std::erase_if(pointRuns, [](const OrdinalRun& run) { return !run.pending(); });
    for (auto& run : numberRuns) run.consume(*this, first, allowWhole);
    std::erase_if(numberRuns, [](const NumericRun& run) { return !run.pending(); });
    std::pmr::vector<StoredRun> remaining(&memory);
    for (auto& run : runs) {
      if (consumeStored(run, first, buffers)) remaining.push_back(std::move(run));
    }
    runs.swap(remaining);

    // Keep points routed through offsets alive until their blocks are decoded.
    if (!ordinalPhase) {
      blockPoints.clear();
      if (!blocks.empty()) misses.swap(blockPoints);
      misses.clear();
    }
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs, pointRuns, numberRuns);
  }
}

void loadCachedStoredFields(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos,
                            const std::vector<StoredReq>& fields, std::span<const segdoc> segDocs, SegmentRuns runs,
                            FieldLoaders* loaders, std::pmr::memory_resource& mr, uint64_t flags,
                            RetrievalBatch& retrieval) {
  // A pin-limited request takes every stored step through the rounds, so that what is
  // resident cannot change which pins are held together.
  bool limited = req.hasReadPinLimit();
  addFieldLoader(loaders, runs, [&req, &reader, infos, &fields, segDocs, &mr, flags, &retrieval, limited](std::span<RowIndex> rows) {
    auto segment = segDocs[rows.front()].segment();
    auto* info = infos.at(segment);
    if (!info || !info->stored() || !reader.segments()[segment].segmentCore().isCached(info->stored()->chunks())) {
      loadStoredFieldsForSegment(req, reader, segment, info, fields, rows, segDocs, mr, flags, &retrieval);
    } else if (limited) {
      retrieval.deferLimitedStored(reader, segment, *info, fields, rows, segDocs, mr, flags);
    } else {
      retrieval.loadStored(reader, segment, *info, fields, rows, segDocs, mr, flags);
    }
  });
}

} // namespace luxir
