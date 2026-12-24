// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalArrayTile.h"
#include "RetrievalFrontier.h"

#include <deque>
#include <map>
#include <ranges>
#include <tuple>

#include "EmitDocs.h"
#include "RetrievalBatchParts.h"
#include "RetrievalOrdinal.h"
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
    auto* info = r.infos.at(segment);
    if (info && info->ordColumn() && info->endValueRanks()) {
      withNatureOutput<std::string_view>(r.fieldType->valueNature(), flags, r.memory,
          [&] { return r.fieldType->name(); }, [&](auto conversion) {
        auto& postings = index.segments()[segment].postingsReader();
        batch.loadOrdinalArrays(postings, *info, rows, segDocs,
            ordinalDestination<decltype(conversion)>(*r.fieldType, r.target.starget, r.target.mtarget, r.target.present, r.memory), true);
      });
      return;
    }
    loadStrColForSegment(req, index, info, *r.fieldType, rows, segDocs,
                         r.target.starget, r.target.mtarget, r.target.present, r.memory, flags, &batch);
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
          storeValuesInReq(r, hit.row, values);
        });
      }
    } else {
      for (size_t i = first; i < end; ++i) {
        auto hit = hits[i];
        chunk.readDoc(hit.doc - route.firstDoc, names, scratch.values, [&](std::string_view name, auto values) {
          for (const auto& r : fields) {
            if (r.fieldName == name) storeValuesInReq(r, hit.row, values);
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

// Each run owns the preload until its last ordinal window routes its keys.
struct RetrievalBatch::OrdinalPreload {
  ReadScope scope;
  Frontier reads;
  WholeRead<Frontier> dictionary;

  OrdinalPreload(RetrievalBatch& batch, PostingsReader& reader, const DecodedFieldRecord& field, bool whole)
      : scope(batch.req.makeReadScope()), reads(scope, batch.scratch),
        dictionary(reads, ReadScopeAccess(batch.req.readScope), ReadScopeAccess(scope),
            reader.core().part(field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS).whole(),
            reader.core().part(field.termBlockOffsets(), PartKind::TERM_OFFSETS).whole(), whole) {}
};

struct RetrievalBatch::OrdinalRun {
  using Points = OrdColReader::Points;
  using Block = Points::CheckedBlock;
  static constexpr uint32_t blockSize = OrdColReader::BLOCK_SIZE;
  static constexpr size_t recordBytes = sizeof(OrdColReader::PredictedBlockInfo);

  struct Input {
    field_parts::Slice slice;
    LinearPack::Window window;
    std::optional<Block> prediction;
    size_t first, end; // Positions in hits.
    size_t slot = 0;
  };

  struct Record {
    size_t first, end; // All hits served by this prediction block.
    size_t slot = 0;
    size_t bytes = 0; // Only the first record of a coalesced extent names its view.
  };

  PostingsReader* reader;
  const DecodedFieldRecord* field;
  Points points;
  OrdinalOutput output;
  bool knownPresent; // Membership may be known before any ordinal is decoded.
  std::optional<size_t> recordFirst; // First hit that still needs a prediction record.
  std::optional<Block> previous; // Last locally checked record before the first record miss.
  std::unique_ptr<OrdinalPreload> preload;
  std::pmr::vector<uint32_t> unclassified; // Owns the remaining row permutation.
  std::span<const segdoc> docs; // Borrowed batch-stable doc map for membership.
  RankedRows hits; // Row and encoded index, in increasing index order.
  std::pmr::vector<Input> inputs;
  std::pmr::vector<Record> records;

  OrdinalRun(PostingsReader& reader, const DecodedFieldRecord& field, OrdinalOutput output,
             std::pmr::memory_resource& scratch)
      : reader(&reader), field(&field), points(field, reader.core(), reader.maxDoc()), output(output),
        knownPresent(points.allDocsPresent()), unclassified(&scratch), hits(&scratch), inputs(&scratch), records(&scratch) {}

  uint64_t blockAt(size_t i) const { return hits[i].index / blockSize; }
  ReadRange range(const Input& input) const { return reader->core().part(input.slice, PartKind::COLUMN).whole(); }
  ReadRange recordRange(field_parts::Slice slice) const {
    return reader->core().part(slice, PartKind::COLUMN_INDEX).whole();
  }
  ReadRange recordRange(const Record& record) const { return recordRange(points.recordSlice(blockAt(record.first))); }

  bool pending() const { return !unclassified.empty() || recordFirst || !inputs.empty(); }

  size_t before(size_t begin, size_t end, uint64_t limit) const {
    return screaming::gallopLowerBound((int64_t)begin, (int64_t)end, limit,
                                      [&](int64_t i) { return (uint64_t)hits[i].index; });
  }

  Input planInput(size_t first, const std::optional<Block>& block, size_t end) const {
    uint32_t index = hits[first].index;
    auto [window, slice] = block ? points.residualWindow(index % blockSize, *block) : points.directWindow(index);
    uint64_t limit = window.end + (block ? block->block() * blockSize : 0);
    return {slice, window, block, first, before(first + 1, end, limit)};
  }

  void addInput(size_t i, const std::optional<Block>& block) {
    if (!inputs.empty()) {
      auto& last = inputs.back();
      uint64_t limit = last.window.end + (last.prediction ? last.prediction->block() * blockSize : 0);
      if (last.end == i && hits[i].index < limit) {
        ++last.end;
        return;
      }
    }
    inputs.push_back(planInput(i, block, i + 1));
  }

  struct KeySink {
    OrdinalRun& run;
    std::pmr::vector<Miss>& misses;
    TermsEnum terms;
    const char* offsets = nullptr;
    ReadView blocks;
      int32_t routedBlock = -1; // Cached offset pair for consecutive keys in one block.
    BlockExtent extent;

    KeySink(OrdinalRun& run, std::pmr::vector<Miss>& misses, MemPool& pool)
        : run(run), misses(misses), terms(pool, *run.reader, *run.field, TermsEnum::Exact()) {
      if (auto& preload = run.preload) {
        offsets = checkedView(preload->dictionary.offsetView(preload->reads), run.field->termBlockOffsets().bytes).data();
        if (preload->dictionary.hasBlocks()) {
          blocks = checkedView(preload->dictionary.blockView(preload->reads), run.field->terms()->dictionaryBytes);
        }
      }
    }

    void operator()(RankedRow hit, int32_t ord) {
      run.knownPresent = true;
      auto& output = run.output;
      auto& memory = *output.memory;
      auto& slot = output.multiple.empty() ? ordinalSlot<false>(hit.row, output.single, output.multiple, memory)
                                          : ordinalSlot<true>(hit.row, output.single, output.multiple, memory);
      if (output.multiple.empty() && output.present) output.present[hit.row] = 1;
      int32_t key = ord - 1;
      Destination dest{&slot, &memory, output.writer, output.source};
      if (!blocks.empty()) {
        terms.seekOrdCovered(key, blocks.data(), offsets);
        slot = dest.convert((std::string_view)terms.term());
        return;
      }
      auto block = terms.blockForOrd(key);
      if (run.preload && routedBlock != block.ordinal) {
        extent = terms.blockExtent(block.ordinal, offsets);
        routedBlock = block.ordinal;
      }
      misses.push_back({run.reader, run.field, block.ordinal, key, dest, extent});
    }
  };

  void decodeValues(RetrievalBatch& batch, const Input& input, ReadView bytes, KeySink& sink) const {
    if (input.prediction) {
      Points::BlockOrds ords(points, *input.prediction, input.window, bytes);
      decodeHits(batch, input, sink, [&](uint32_t index) { return ords.ordAt(index % blockSize); });
    } else {
      auto values = input.window.bind(bytes);
      decodeHits(batch, input, sink, [&](uint32_t index) { return points.directOrd(index, values); });
    }
  }

  void decodeHits(RetrievalBatch& batch, const Input& input, KeySink& sink, auto&& ordAt) const {
    uint32_t lastIndex = UINT32_MAX;
    int32_t ord = 0;
    for (size_t i = input.first; i < input.end; ++i) {
      if (!((i - input.first) & 127)) batch.checkCancelled();
      auto hit = hits[i];
      if (hit.index != lastIndex) {
        ord = ordAt(hit.index);
        lastIndex = hit.index;
      }
      if (ord) sink(hit, ord);
    }
  }

  void planValues(RetrievalBatch& batch) {
    if (hits.empty()) return;
    if (points.hasBlockRecords()) {
      recordFirst = 0;
      return;
    }
    uint32_t visited = 0;
    for (size_t i = 0; i < hits.size();) {
      if (!(visited++ & 127)) batch.checkCancelled();
      // A 0-bit column (one term, no missing entries) reads no bytes.
      inputs.push_back(planInput(i, std::nullopt, hits.size()));
      i = inputs.back().end;
    }
  }

  void prepareRecords(RetrievalBatch& batch, Frontier* reads) {
    if (!recordFirst) return;
    size_t first = *recordFirst;
    while (first < hits.size()) {
      batch.checkCancelled();
      size_t begin = records.size();
      uint64_t block = blockAt(first);
      auto slice = points.recordSlice(block);
      for (;;) {
        size_t end = before(first + 1, hits.size(), (block + 1) * blockSize);
        records.push_back({first, end});
        first = end;
        if (!reads || first == hits.size() || blockAt(first) != block + 1) break;
        ++block;
        slice.bytes += recordBytes;
        if (!(records.size() & 127)) batch.checkCancelled();
      }
      if (reads) {
        records[begin].slot = reads->require(recordRange(slice));
        records[begin].bytes = slice.bytes;
      }
    }
  }

  void prepare(RetrievalBatch& batch, Frontier& reads) {
    prepareRecords(batch, &reads);
    for (size_t i = 0; i < inputs.size(); ++i) {
      if (!(i & 127)) batch.checkCancelled();
      if (inputs[i].slice.bytes) inputs[i].slot = reads.require(range(inputs[i]));
    }
    if (!knownPresent || preload) return;
    auto data = field->terms()->dictionaryBlocks();
    auto offsets = field->termBlockOffsets();
    bool whole = demandWholeDictionary(data, offsets);
    if (whole || wholeOffsets(*reader->core().getFile(offsets.location.filenum()), offsets)) {
      preload = std::make_unique<OrdinalPreload>(batch, *reader, *field, whole);
    }
  }

  void consumeRecord(RetrievalBatch& batch, const Record& record, ReadView bytes, KeySink& sink,
                     Points::Cursor* cursor = nullptr) {
    batch.checkCancelled();
    previous = points.decodeRecord(blockAt(record.first), bytes, previous ? &*previous : nullptr);
    uint32_t visited = 0;
    for (size_t i = record.first; i < record.end;) {
      if (!(visited++ & 127)) batch.checkCancelled();
      if (cursor) {
        auto hit = hits[i++];
        int32_t ord = cursor->ordInBlock(*previous, hit.index % blockSize);
        if (ord == Points::Cursor::MISS) addInput(i - 1, previous);
        else if (ord) sink(hit, ord);
      } else {
        auto input = planInput(i, previous, record.end);
        if (input.slice.bytes) inputs.push_back(input);
        else decodeValues(batch, input, {}, sink);
        i = input.end;
      }
    }
  }

  void consume(RetrievalBatch& batch, const Frontier& reads, std::pmr::vector<Miss>& misses) {
    auto pool = MemPool::threadLocalPoolGuard();
    KeySink sink(*this, misses, pool.pool());
    for (const auto& input : inputs) {
      decodeValues(batch, input, input.slice.bytes ? reads.view(input.slot) : ReadView(), sink);
    }
    inputs.clear();
    if (!recordFirst) return;
    ReadScopeAccess pins(batch.req.readScope);
    Points::Cursor cursor(points, reader->core(), pins);
    ReadView extent;
    for (const auto& record : records) {
      if (record.bytes) extent = points.checkedRecordExtent(reads.view(record.slot), record.bytes);
      consumeRecord(batch, record, extent.first(recordBytes), sink, &cursor);
      extent = extent.subspan(recordBytes);
    }
    records.clear();
    recordFirst.reset();
  }

};

struct RetrievalBatch::OrdinalState {
  std::pmr::vector<OrdinalRun> spills;
  explicit OrdinalState(std::pmr::memory_resource* scratch) : spills(scratch) {}
};

RetrievalBatch::OrdinalSource::OrdinalSource(RetrievalBatch& batch, PostingsReader& reader,
                                             const DecodedFieldRecord& field, size_t rows) try {
  int32_t maxDoc = reader.maxDoc();
  assert(OrdColReader::Points::addressableByDoc(field, maxDoc));
  auto& req = batch.req;
  if (req.hasReadPinLimit() || req.testForceOrdinalPoints) return;

  const auto& column = *field.ordColumn();
  auto& core = reader.core();
  auto values = column.values();
  auto& file = *core.getFile(values.location.filenum());
  uint64_t records = field_parts::ordBlockMetadata(column, (uint64_t)maxDoc).bytes;
  if (!core.isCached(values)) {
    whole = core.slice({values.location, values.bytes + records}, PartKind::COLUMN).data();
    return;
  }
  ReadScopeAccess pins(req.readScope);
  auto& owner = pins.owner(file);
  const auto metadata = field_parts::Slice{values.end(), records};
  const std::array parts{SegmentCore::TypedSlice{values, PartKind::COLUMN},
                         SegmentCore::TypedSlice{metadata, PartKind::COLUMN_INDEX}};
  size_t first = values.bytes ? 0 : 1;
  size_t count = (size_t)(values.bytes != 0) + (records != 0);
  auto selected = std::span(parts).subspan(first, count);
  if (owner.headroom()) {
    std::array<ReadView, 2> views;
    if (core.tryAdjacentSlices(pins, selected, std::span(views).first(count))) {
      whole = count ? views[0].data() : nullptr;
      return;
    }
  } else {
    if (!owner.pinNodes()) return;
    auto payload = core.part(values, PartKind::COLUMN).whole();
    auto table = core.part(metadata, PartKind::COLUMN_INDEX).whole();
    uint32_t chunkLimit = 2 * (uint32_t)std::min<size_t>(rows, 64);
    cover.emplace();
    auto views = cover->openAndBindAdjacent(pins, payload, table, chunkLimit);
    if (views) {
      observeOrdinalRead([&] { return payload; });
      if (records) observeOrdinalRead([&] { return table; });
      whole = (*views)[first].data();
      return;
    }
    cover.reset();
    if (views.error() != ReadScopeAccess::ItemRead::AdjacentDecline::CHECKED_MISS) return;
  }
  std::span<const SegmentCore::TypedSlice> checked = selected;
  Signal::emit("ordinalCoverMiss", &file, &checked);

} catch (...) {
  rethrowStorageReadError();
}

RetrievalBatch::OrdinalSource::~OrdinalSource() = default;

void RetrievalBatch::OrdinalMisses::Delete::operator()(OrdinalRun* run) const noexcept { delete run; }

void RetrievalBatch::deferOrdinalPoint(OrdinalMisses& misses, PostingsReader& reader, const DecodedFieldRecord& field,
    uint32_t index, uint32_t row, const std::optional<OrdColReader::Points::CheckedBlock>& prediction,
    OrdinalOutput output, bool needsRecord) {
  if (!misses.run) misses.run.reset(new OrdinalRun(reader, field, output, scratch));
  auto& run = *misses.run;
  size_t i = run.hits.size();
  run.hits.push_back({row, index});
  if (needsRecord) {
    if (!run.recordFirst) {
      run.recordFirst = i;
      run.previous = prediction;
    }
  } else {
    run.addInput(i, prediction);
  }
}

void RetrievalBatch::deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output) {
  RankedRows indexed(&scratch);
  indexed.reserve(rows.size());
  for (auto row : rows) {
    if (!(indexed.size() & 127)) checkCancelled();
    indexed.push_back({row, (uint32_t)docs[row].docId()});
  }
  deferOrdinalRows(reader, field, std::move(indexed), output);
}

void RetrievalBatch::deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field,
    RankedRows&& rows, OrdinalOutput output) {
  OrdinalRun run(reader, field, output, scratch);
  run.hits = std::move(rows);
  run.knownPresent = run.points.positiveEntries() && !run.hits.empty();
  run.planValues(*this);
  if (run.pending()) enqueueOrdinal(std::move(run));
}

void RetrievalBatch::deferOrdinalPresence(PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output, RankedRows&& ranked) {
  OrdinalRun run(reader, field, output, scratch);
  run.unclassified.assign(rows.begin(), rows.end());
  run.docs = docs;
  run.hits = std::move(ranked);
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

RetrievalBatch::~RetrievalBatch() = default;

void RetrievalBatch::loadStored(IndexReader& index, size_t segment, const DecodedFieldRecord& field,
    std::span<const StoredReq> fields,
    std::span<RowIndex> rows, std::span<const segdoc> segDocs, uint64_t flags) {
  auto& reader = index.segments()[segment].postingsReader();
  auto& core = reader.core();
  const auto& part = *field.stored();
  StoredProjection projection{reader, field, fields, reader.openStoredMetadata(field, true)};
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
    uint64_t flags) {
  auto& reader = index.segments()[segment].postingsReader();
  StoredRun run({reader, field, fields, nullptr}, index, segment, segDocs, flags, {}, &scratch);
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
  if (pending()) {
    submitted = true;
    round->submit();
  }
}

std::exception_ptr RetrievalBatch::Frontier::wait(bool retryPinLimit) {
  if (!round) return {};
  round->wait();
  std::exception_ptr refusal;
  for (const auto& [key, slot] : slots) {
    if (round->ok(slot)) continue;
    auto error = round->error(slot);
    if (!retryPinLimit) std::rethrow_exception(error);
    try {
      std::rethrow_exception(error);
    } catch (const ResourceExhaustedError& e) {
      if (e.code != "request_pin_limit_exceeded") throw;
      if (!refusal) refusal = error;
    }
  }
  return refusal;
}

std::exception_ptr RetrievalBatch::settle(std::span<Frontier* const> frontiers, bool retryPinLimit) const try {
  if (!std::ranges::any_of(frontiers, [](auto* frontier) { return frontier && frontier->pending(); })) {
    checkCancelled();
    return {};
  }
  req.control.check();
  Signal::emit("retrievalReadWave");
  for (auto* frontier : frontiers) if (frontier) frontier->submit();
  std::exception_ptr failure;
  std::exception_ptr refusal;
  for (auto* frontier : frontiers) {
    if (!frontier) continue;
    try {
      auto error = frontier->wait(retryPinLimit);
      if (!refusal) refusal = error;
    } catch (const RequestInterrupted&) {
      throw;
    } catch (...) {
      if (!failure) failure = std::current_exception();
    }
  }
  req.control.check();
  if (failure) std::rethrow_exception(failure);
  return refusal;
} catch (const RequestInterrupted&) {
  for (auto* frontier : frontiers) if (frontier) frontier->discard();
  throw;
}

RetrievalBatch::RetrievalBatch(SearchRequest& req)
    : req(req), scratch(req.memoryTracker, "lookup scratch", "retrieval", &retrievalScratchUpstream), spills(&scratch) {
  Signal::emit("retrievalBatch", &req);
}

bool RetrievalBatch::cancellable() const {
  return req.control.stopToken().stop_possible() ||
         req.control.stopDeadline() != RequestControl::Clock::time_point::max();
}

void RetrievalBatch::checkCancelled() const {
  if (req.control.observe() != RequestControl::StopReason::NONE) [[unlikely]] req.control.check();
}

void RetrievalBatch::writePoints(TermsEnum& terms, std::span<const Miss> points, std::span<const TermKey> array) {
  int32_t lastOrd = -1;
  Destination last{};
  std::string_view value;
  auto write = [&]<bool Poll> {
    uint32_t count = 0;
    auto emit = [&](const TermKey& point) {
      if constexpr (Poll) if (!(count++ & 127)) checkCancelled();
      auto dest = point.destination;
      if (point.ordinal != lastOrd) terms.advanceOrdInBlock(point.ordinal);
      if (point.ordinal != lastOrd || dest.memory != last.memory || dest.write != last.write || dest.source != last.source) {
        value = dest.convert((std::string_view)terms.term());
      }
      *dest.slot = value;
      lastOrd = point.ordinal;
      last = dest;
    };
    while (!points.empty() && !array.empty()) {
      if (points.front().ordinal <= array.front().ordinal) {
        emit(points.front());
        points = points.subspan(1);
      } else {
        emit(array.front());
        array = array.subspan(1);
      }
    }
    for (const auto& point : points) emit(point);
    for (const auto& point : array) emit(point);
    if constexpr (Poll) checkCancelled();
  };
  if (cancellable()) write.template operator()<true>();
  else write.template operator()<false>();
}

void RetrievalBatch::drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& runs,
                           std::pmr::vector<OrdinalRun>& pointRuns, OrdinalArrayRuns& arrays) {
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
  if (ordinalArrays) arrays.splice(arrays.end(), ordinalArrays->runs);
}

void RetrievalBatch::resolveFiniteOrdinals(std::pmr::vector<OrdinalRun>& points, OrdinalArrayTile& tile,
                                           std::pmr::vector<Miss>& misses) {
  using Window = OrdinalArrayRun::Window;
  using Run = OrdinalRun;
  struct PointRead {
    Run::KeySink* sink;
    std::variant<const Run::Record*, const Run::Input*> input;
  };
  using Input = std::variant<PointRead, const Window*>;
  auto pool = MemPool::threadLocalPoolGuard();
  std::pmr::deque<Run::KeySink> sinks(&scratch);
  for (auto& run : points) {
    sinks.emplace_back(run, misses, pool.pool());
    run.prepareRecords(*this, nullptr);
    assert(run.records.empty() || run.inputs.empty());
  }
  do {
    std::pmr::vector<Input> inputs(&scratch);
    auto add = [&](auto item) {
      if (!(inputs.size() & 127)) checkCancelled();
      inputs.emplace_back(item);
    };
    for (auto& sink : sinks) {
      for (const auto& record : sink.run.records) add(PointRead{&sink, &record});
      for (const auto& value : sink.run.inputs) {
        if (value.slice.bytes) add(PointRead{&sink, &value});
        else sink.run.decodeValues(*this, value, {}, sink);  // A 0-bit column reads nothing.
      }
    }
    for (const auto& item : tile.wave()) add(&item.window);

    std::optional<std::pmr::deque<Window>> splits; // Narrowed windows live through their settled retry.
    readArrayStage(std::span<const Input>(inputs), [](const Input& item) {
      if (auto* point = std::get_if<PointRead>(&item)) {
        auto& run = point->sink->run;
        if (auto* record = std::get_if<const Run::Record*>(&point->input)) return run.recordRange(**record);
        return run.range(*std::get<const Run::Input*>(point->input));
      }
      return std::get<const Window*>(item)->range();
    }, [&](const Input& item, ReadView view) {
      if (auto* point = std::get_if<PointRead>(&item)) {
        auto& sink = *point->sink;
        if (auto* record = std::get_if<const Run::Record*>(&point->input)) sink.run.consumeRecord(*this, **record, view, sink);
        else sink.run.decodeValues(*this, *std::get<const Run::Input*>(point->input), view, sink);
      } else {
        tile.consume(*std::get<const Window*>(item), view);
      }
    }, [&](const Input& item) -> std::optional<std::array<Input, 2>> {
      auto* array = std::get_if<const Window*>(&item);
      if (!array || (*array)->needsRecord() ||
          (*array)->past <= (*array)->start.begin((*array)->run.input.intervals) + 1) return {};
      auto halves = (*array)->split();
      if (!splits) splits.emplace(&scratch);
      return std::array{Input(&splits->emplace_back(halves[0])), Input(&splits->emplace_back(halves[1]))};
    }, [](const Input& item) {
      // Scalar points remain required reads, including on a resident ticket.
      return std::holds_alternative<const Window*>(item);
    });

    for (auto& sink : sinks) {
      auto& run = sink.run;
      if (run.records.empty()) run.inputs.clear();
      else {
        run.records.clear();
        run.recordFirst.reset();
      }
    }
    if (!tile.wave().empty()) tile.finishWave();
    if (tile.pendingResiduals()) {
      ArrayReadBudget budget(scratch);
      tile.planResiduals(budget);
    }
  } while (!tile.wave().empty() || std::ranges::any_of(points, &OrdinalRun::pending));
  points.clear();
}

void RetrievalBatch::resolveSpills() {
  checkCancelled();
  auto& memory = scratch;
  std::pmr::vector<Miss> misses(&memory);
  std::pmr::vector<StoredRun> runs(&memory);
  std::pmr::vector<OrdinalRun> pointRuns(&memory);
  StoredScratch buffers(&memory);
  OrdinalArrayRuns awaitingEnds(&memory);
  OrdinalArrayRuns arrays(&memory);
  drain(misses, runs, pointRuns, awaitingEnds);
  bool allowWhole = !req.hasReadPinLimit();
  if (!allowWhole && !runs.empty()) {
    resolveLimitedStored(runs, buffers);
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs, pointRuns, awaitingEnds);
  }
  OrdinalArrayTile tile(*this);
  auto dictionaryKey = OrdinalArrayTile::dictionaryKey;
  auto blockKey = OrdinalArrayTile::blockKey;
  auto key = OrdinalArrayTile::key;
  struct Group {
    std::span<const Miss> points;
    std::span<const TermKey> keys;
    OrdinalArrayTile::Group* pending = nullptr;

    const TermKey& front() const { return points.empty() ? keys.front() : points.front(); }
    size_t size() const { return points.size() + keys.size(); }
  };
  struct Work {
    Group group;
    TermsEnum::OrdinalBlock block;
    size_t slot;
    uint64_t bytes; // Expected length of the pending view.
    std::optional<uint64_t> firstBit; // Engaged when the slot holds offsets.
    std::optional<ReadRange> blockRange; // A routed block to submit in the next wave.
  };
  struct WholeWork {
    Group group;
    WholeRead<Frontier> read;
  };
  // A dictionary's blocks and offset table share a file. Engagement also remembers a declined loan.
  struct SpillBorrow {
    std::optional<ReadScopeAccess::ItemRead> item; // Engagement also remembers a declined checkout.
    ReadScopeAccess::ScopedPin fallback;
  };
  auto checkGrouping = [&] { tile.checkGrouping(); };
  auto sameBlock = [&](const TermKey& a, const TermKey& b) {
    checkGrouping();
    return blockKey(a) == blockKey(b);
  };
  auto decode = [&](TermsEnum& terms, TermsEnum::OrdinalBlock block, ReadView view, const Group& group) {
    terms.bindBlock(block, view);
    writePoints(terms, group.points, group.keys);
  };
  auto byDictionary = [&](auto entries, auto&& pointAt, auto&& visit) {
    for (auto group : entries | std::views::chunk_by([&](const auto& a, const auto& b) {
           checkGrouping();
           return dictionaryKey(pointAt(a)) == dictionaryKey(pointAt(b));
         })) {
      const auto& point = pointAt(group.front());
      auto pool = MemPool::threadLocalPoolGuard();
      SpillBorrow borrow;
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      visit(terms, borrow, point.reader->core(), point.field->termBlockOffsets(), group);
    }
  };
  ReadScopeAccess requestPins(req.readScope);
  std::optional<ReadScopeAccess::LocalRead> probes;
  auto tryExact = [&](SpillBorrow& borrow, const ReadPart& part, uint64_t start, const ReadRange& range) {
    if (!borrow.item) {
      borrow.item.emplace();
      borrow.item->open(requestPins, range.file(), 1);
    }
    auto* data = borrow.item->tryBindScoped(requestPins, borrow.fallback, part, start, range.extent().length());
    if (data) observeOrdinalRead([&] { return range; });
    return data;
  };
  auto decodeResident = [&](TermsEnum& terms, SpillBorrow& borrow, TermsEnum::OrdinalBlock block,
                            const ReadPart& part, uint64_t start, const ReadRange& range, const Group& hits) {
    auto* data = tryExact(borrow, part, start, range);
    if (!data) return false;
    decode(terms, block, ReadView(data, (size_t)range.extent().length()), hits);
    terms.discardBlock();
    borrow.item->reset();
    borrow.fallback.reset();
    return true;
  };
  auto finiteReads = [&]<class Item>(std::span<Item> items, auto&& range, auto&& consume) {
    auto attempt = [&](std::span<Item> batch) -> std::exception_ptr {
      std::pmr::vector<size_t> slots(&memory);
      return readAttempt(req.readScope, true, [&](Frontier& reads) {
        slots.reserve(batch.size());
        for (auto& item : batch) {
          if (!(slots.size() & 127)) checkCancelled();
          slots.push_back(reads.require(range(item)));
        }
      }, [&](const Frontier& reads) {
        for (size_t i = 0; i < batch.size(); ++i) {
          if (!(i & 127)) checkCancelled();
          consume(batch[i], reads.view(slots[i]));
        }
      });
    };
    splitRefusedRead(items, attempt, [](const Item&) { return std::optional<std::array<Item, 2>>(); },
                     [&] { checkCancelled(); });
  };
  std::pmr::vector<Work> blocks(&memory);
  std::pmr::vector<Miss> blockPoints(&memory);
  std::pmr::vector<Miss> nextMisses(&memory);
  auto retryGroup = [&](const Group& group, BlockExtent extent = {}) {
    if (auto* pending = group.pending) {
      if (extent.bytes) pending->extent = extent;
      pending->retry = true;
    }
    for (auto miss : group.points) {
      checkGrouping();
      if (extent.bytes) miss.extent = extent;
      nextMisses.push_back(miss);
    }
  };
  auto continueBlock = [&](TermsEnum& terms, SpillBorrow* borrow, const Work& item, ReadView view, const ReadPart& part,
                           auto& next) {
    if (!item.firstBit) {
      decode(terms, item.block, view, item.group);
      return;
    }
    auto [start, bytes] = terms.blockExtent(item.block.ordinal, view.data(), *item.firstBit);
    auto range = part.subrange(start, bytes);
    if (borrow && item.group.pending) {
      retryGroup(item.group, {start, bytes});
      return;
    }
    if (borrow && decodeResident(terms, *borrow, item.block, part, start, range, item.group)) return;
    next.push_back({{item.group.points, item.group.keys}, item.block, 0, bytes, std::nullopt, range});
  };
  auto workAt = [](const Work& work) -> const TermKey& { return work.group.front(); };
  while (!misses.empty() || !blocks.empty() || !runs.empty() || !pointRuns.empty() ||
         !arrays.empty() || !awaitingEnds.empty()) {
    [[maybe_unused]] bool advanced = false;
    if (!arrays.empty() || !awaitingEnds.empty()) {
      Signal::emit("retrievalArrayIteration");
      checkCancelled();
    }
    bool canStartEnds = !tile.pendingResiduals() &&
        std::ranges::none_of(pointRuns, [](const OrdinalRun& run) { return (bool)run.preload; });
    advanced |= tile.retire(arrays, !blocks.empty());
    std::pmr::vector<PresenceInput> membership(&memory);
    for (auto& run : pointRuns) {
      checkCancelled();
      if (!run.unclassified.empty()) {
        membership.push_back({*run.reader, *run.field, run.unclassified, run.docs, run.hits});
      }
    }
    bool arrayMembership = false;
    if (canStartEnds) for (auto& run : awaitingEnds) {
      if (run.membershipPending()) {
        membership.push_back(run.presence());
        arrayMembership = true;
      }
    }
    if (!membership.empty()) {
      resolveSparsePresence(membership, arrayMembership);
      advanced = true;
      if (arrayMembership) for (auto& run : awaitingEnds) {
        if (run.membershipPending()) run.input.rows = {};
      }
      for (auto& run : pointRuns) {
        checkCancelled();
        if (run.unclassified.empty()) continue;
        run.unclassified.clear();
        run.knownPresent = !run.hits.empty();
        run.planValues(*this);
      }
      std::erase_if(pointRuns, [](const OrdinalRun& run) { return !run.pending(); });
    }
    if (canStartEnds && !awaitingEnds.empty()) {
      advanced = true;
      std::erase_if(awaitingEnds, [](const OrdinalArrayRun& run) { return !run.present(); });
      if (!awaitingEnds.empty()) resolveArrayEnds(awaitingEnds);
      arrays.splice(arrays.end(), awaitingEnds);
    }
    ArrayReadBudget arrayBudget(memory);
    if (tile.pendingResiduals()) tile.planResiduals(arrayBudget);
    else tile.plan(arrays, arrayBudget);
    bool hasArrayWave = !tile.wave().empty();
    if (!allowWhole && (!pointRuns.empty() || hasArrayWave)) {
      resolveFiniteOrdinals(pointRuns, tile, misses);
      advanced = true;
      if (deferred.load(std::memory_order_relaxed)) drain(misses, runs, pointRuns, awaitingEnds);
    }
    auto activeMisses = std::span(misses);
    if (cancellable()) {
      uint32_t count = 0;
      std::ranges::sort(activeMisses, {}, [&](const Miss& point) {
        if (!(count++ & 127)) checkCancelled();
        return key(point);
      });
    } else {
      std::ranges::sort(activeMisses, {}, key);
    }

    auto arrayGroups = tile.groups(!blocks.empty());
    auto takePrefix = [&](auto& pending, const auto& target, auto&& projection) {
      size_t end = screaming::gallopLowerBound(0, (int64_t)pending.size(), true, [&](int64_t i) {
        checkGrouping();
        return projection(pending[i]) != target;
      });
      tile.checkGrouping(end);
      auto found = pending.first(end);
      pending = pending.subspan(end);
      return found;
    };
    auto arrayDictionary = [&](const auto& group) { return dictionaryKey(group.keys.front()); };
    auto arrayBlock = [](const auto& group) { return group.keys.front().block; };
    auto pointBlock = [](const Miss& point) { return point.block; };

    probes.emplace(requestPins);
    auto& pins = probes->access;
    Frontier first(req.readScope, memory);
    for (auto& run : pointRuns) run.prepare(*this, first);
    if (allowWhole && hasArrayWave) tile.prepare(arrayBudget, requestPins, pins, first);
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
    if (allowWhole) {
      size_t visited = 0;
      for (auto& item : work) {
        if (!(visited++ & 127)) checkCancelled();
        item.slot = first.require(*item.blockRange);
      }
    }
    std::pmr::vector<WholeWork> wholeWork(&memory);
    size_t postponed = 0;
    bool narrowed = false;
    size_t active = 0;
    auto postpone = [&](const Group& group, BlockExtent extent = {}) {
      postponed += group.size();
      if (extent.bytes) narrowed |= group.pending && !group.pending->extent.bytes;
      retryGroup(group, extent);
    };
    bool arrayBatch = tile.hasKeys();
    while (!activeMisses.empty() || !arrayGroups.empty()) {
      auto id = arrayGroups.empty() || (!activeMisses.empty() && dictionaryKey(activeMisses.front()) < arrayDictionary(arrayGroups.front()))
          ? dictionaryKey(activeMisses.front()) : arrayDictionary(arrayGroups.front());
      auto points = takePrefix(activeMisses, id, dictionaryKey);
      auto arrays = takePrefix(arrayGroups, id, arrayDictionary);
      const auto& key = points.empty() ? arrays.front().keys.front() : points.front();
      auto pool = MemPool::threadLocalPoolGuard();
      TermsEnum terms(pool.pool(), *key.reader, *key.field, TermsEnum::Exact());
      SpillBorrow borrow;
      auto& core = key.reader->core();
      auto data = key.field->terms()->dictionaryBlocks();
      auto table = key.field->termBlockOffsets();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      auto offsetPart = core.part(table, PartKind::TERM_OFFSETS);
      active += points.size();
      for (const auto& group : arrays) active += group.keys.size();
      bool whole = allowWhole && demandWholeDictionary(data, table);
      bool wholeTable = allowWhole && wholeOffsets(offsetPart.whole().file(), table);
      if (whole && arrays.empty()) {
        wholeWork.push_back({{points, {}}, WholeRead(first, requestPins, pins, blockPart.whole(), offsetPart.whole())});
        continue;
      }
      std::optional<ReadView> wholeView;
      ReadScopeAccess::ScopedPin tablePin;
      bool triedTable = false;
      auto probeTable = [&] {
        triedTable = true;
        auto range = offsetPart.whole();
        wholeView = tablePin.tryPin(requestPins, range);
        if (wholeView) {
          checkedView(*wholeView, table.bytes);
          observeOrdinalRead([&] { return range; });
        }
      };
      while (!points.empty() || !arrays.empty()) {
        int32_t ordinal = arrays.empty() || (!points.empty() && points.front().block < arrayBlock(arrays.front()))
            ? points.front().block : arrayBlock(arrays.front());
        Group hits{takePrefix(points, ordinal, pointBlock), {}};
        if (!arrays.empty() && arrayBlock(arrays.front()) == ordinal) {
          hits.keys = arrays.front().keys;
          hits.pending = &arrays.front();
          arrays = arrays.subspan(1);
        }
        auto block = terms.blockForOrd(hits.front().ordinal);
        bool arrayGroup = hits.pending != nullptr;
        BlockExtent extent = arrayGroup ? hits.pending->extent : BlockExtent();
        for (const auto& point : hits.points) {
          if (extent.bytes) break;
          checkGrouping();
          if (point.extent.bytes) {
            extent = point.extent;
            break;
          }
        }
        if (!extent.bytes) {
          uint64_t firstBit = terms.offsetBit(block.ordinal);
          auto range = offsetPart.whole();
          std::optional<ReadView> offsets;
          if (!arrayGroup && wholeTable) {
            if (!triedTable) probeTable();
            offsets = wholeView;
          } else {
            auto [start, bytes] = terms.offsetWindow(block.ordinal, firstBit);
            range = offsetPart.subrange(start, bytes);
            firstBit &= 7;
            if (!bytes) offsets = ReadView();
            else if (allowWhole) {
              if (arrayGroup) offsets = requestPins.tryHeld(range);
              if (!offsets) {
                if (auto* data = tryExact(borrow, offsetPart, start, range)) offsets.emplace(data, (size_t)bytes);
              }
            }
          }
          if (!offsets) {
            if (arrayGroup && allowWhole) {
              // The exact pair has missed. Follow the existing cold policy where its wider ask fits.
              auto suffix = offsetPart.whole();
              bool fitted = wholeTable && (offsetPart.directlyMapped() || ReadScopeAccess::ItemRead::fitsSlot(suffix));
              if (whole && fitted) {
                auto covering = ReadPart(blockPart.whole().file(), data.location.offset(), data.bytes + table.bytes,
                                         PartKind::TERM_BLOCKS).whole();
                if (arrayBudget.take(covering)) {
                  wholeWork.push_back({hits, WholeRead(first, requestPins, pins, blockPart.whole(), suffix)});
                  continue;
                }
              }
              if (fitted && arrayBudget.take(suffix)) {
                range = suffix;
                firstBit = terms.offsetBit(block.ordinal);
              } else if (!arrayBudget.take(range, true)) {
                postpone(hits);
                continue;
              }
            }
            work.push_back({hits, block, allowWhole ? first.require(range) : 0, range.extent().length(), firstBit,
                            allowWhole ? std::nullopt : std::optional(range)});
            continue;
          }
          extent = terms.blockExtent(block.ordinal, offsets->data(), firstBit);
          if (arrayGroup && borrow.item) borrow.item->resetScratch();
          borrow.fallback.reset();
        }
        auto blockRange = blockPart.subrange(extent.start, extent.bytes);
        if (!allowWhole) {
          blocks.push_back({{hits.points, hits.keys}, block, 0, extent.bytes, std::nullopt, blockRange});
        } else if (arrayGroup) {
          if (auto view = requestPins.tryHeld(blockRange)) {
            decode(terms, block, *view, hits);
            terms.discardBlock();
          } else if (!decodeResident(terms, borrow, block, blockPart, extent.start, blockRange, hits)) {
            if (arrayBudget.take(blockRange, true)) {
              work.push_back({hits, block, first.require(blockRange), extent.bytes, std::nullopt, std::nullopt});
            } else {
              postpone(hits, extent);
            }
          }
        } else if (!decodeResident(terms, borrow, block, blockPart, extent.start, blockRange, hits)) {
          work.push_back({hits, block, first.require(blockRange), extent.bytes, std::nullopt, std::nullopt});
        }
      }
    }
    if (!allowWhole) {
      auto range = [](const Work& item) { return *item.blockRange; };
      auto consume = [&](const Work& item, ReadView bytes) {
        const auto& hit = item.group.front();
        auto pool = MemPool::threadLocalPoolGuard();
        TermsEnum terms(pool.pool(), *hit.reader, *hit.field, TermsEnum::Exact());
        auto part = hit.reader->core().part(hit.field->terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS);
        continueBlock(terms, nullptr, item, checkedView(bytes, item.bytes), part, blocks);
      };
      if (arrayBatch) {
        readArrayStage(std::span<const Work>(work), range, consume, [](const Work&) {
          return std::optional<std::array<Work, 2>>();
        });
      } else {
        finiteReads(std::span(work), range, consume);
      }
      blockPoints.clear();
      if (!blocks.empty()) misses.swap(blockPoints);
      misses.clear();
      tile.compactGroups();
      advanced |= active > 0 || !work.empty();
      assert(advanced);
      continue;
    }
    std::pmr::vector<Frontier*> frontiers(&memory);
    frontiers.push_back(&first);
    if (persistent) frontiers.push_back(&*persistent);
    for (auto& run : pointRuns) if (run.preload) frontiers.push_back(&run.preload->reads);
    settle(frontiers);

    for (const auto& item : wholeWork) {
      const auto& point = item.group.front();
      auto pool = MemPool::threadLocalPoolGuard();
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      auto data = checkedView(item.read.blockView(first), point.field->terms()->dictionaryBytes);
      auto offsets = checkedView(item.read.offsetView(first), point.field->termBlockOffsets().bytes);
      auto decodeGroup = [&](const Group& group) {
        auto block = terms.blockForOrd(group.front().ordinal);
        auto [start, bytes] = terms.blockExtent(block.ordinal, offsets.data());
        decode(terms, block, data.subspan(start, bytes), group);
      };
      if (item.group.pending) decodeGroup(item.group);
      else for (auto group : item.group.points | std::views::chunk_by(sameBlock)) decodeGroup({group, {}});
    }

    size_t routed = 0;
    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SpillBorrow& borrow, SegmentCore& core,
                                              auto table, auto entries) {
      auto data = entries.front().group.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      ReadView tableView;
      for (const auto& item : entries) {
        if (!(routed++ & 127)) checkCancelled();
        bool wholeTable = item.firstBit && item.bytes == table.bytes &&
                          wholeOffsets(*core.getFile(table.location.filenum()), table);
        auto view = wholeTable && !tableView.empty() ? tableView : checkedView(first.view(item.slot), item.bytes);
        if (wholeTable) tableView = view;
        continueBlock(terms, &borrow, item, view, blockPart, blocks);
      }
    });
    for (auto& run : pointRuns) {
      auto hadReads = !run.inputs.empty() || !run.records.empty();
      run.consume(*this, first, nextMisses);
      advanced |= hadReads;
    }
    if (hasArrayWave) {
      tile.consume(first);
      advanced = true;
    }
    advanced |= postponed < active || narrowed || !work.empty();

    std::erase_if(pointRuns, [](const OrdinalRun& run) { return !run.pending(); });
    std::pmr::vector<StoredRun> remaining(&memory);
    for (auto& run : runs) {
      if (consumeStored(run, first, buffers)) remaining.push_back(std::move(run));
      advanced = true;
    }
    runs.swap(remaining);

    // Keep points routed through offsets alive until their blocks are decoded.
    blockPoints.clear();
    if (!blocks.empty()) misses.swap(blockPoints);
    misses.clear();
    misses.swap(nextMisses);
    tile.compactGroups();
    assert(advanced);
    probes.reset();
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs, pointRuns, awaitingEnds);
  }
  checkCancelled();
}

void loadCachedStoredFields(SearchRequest& req, IndexReader& reader, IndexReader::FieldSegments infos,
                            const std::vector<StoredReq>& fields, std::span<const segdoc> segDocs, SegmentRuns runs,
                            FieldLoaders* loaders, uint64_t flags,
                            RetrievalBatch& retrieval) {
  // A pin-limited request takes every stored step through the rounds, so that what is
  // resident cannot change which pins are held together.
  bool limited = req.hasReadPinLimit();
  addFieldLoader(loaders, runs, [&req, &reader, infos, &fields, segDocs, flags, &retrieval, limited](std::span<RowIndex> rows) {
    auto segment = segDocs[rows.front()].segment();
    auto* info = infos.at(segment);
    if (!info || !info->stored() || !reader.segments()[segment].segmentCore().isCached(info->stored()->chunks())) {
      loadStoredFieldsForSegment(req, reader, segment, info, fields, rows, segDocs, flags, &retrieval);
    } else if (limited) {
      retrieval.deferLimitedStored(reader, segment, *info, fields, rows, segDocs, flags);
    } else {
      retrieval.loadStored(reader, segment, *info, fields, rows, segDocs, flags);
    }
  });
}

} // namespace luxir
