// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalBatch.h"

#include <map>
#include <ranges>
#include <tuple>

#include "EmitDocs.h"
#include "RetrievalBatchParts.h"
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
    if (auto view = pins.tryPin(range)) return {*view, std::nullopt};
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

  template <class Hits, class Scratch>
  void copy(ReadView view, StoredChunkRoute route, const Hits& hits, size_t first, size_t end, Scratch& scratch) const {
    auto chunk = DecodedStoredChunk::decode({view.data(), view.size()}, route, *field.stored(),
                                           dictionary, scratch.decoder, scratch.decoded);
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
    bool dictionaryReady = !part.dictionaryBytes || projection.dictionary;
    auto chunkPart = core.part(part.chunks(), PartKind::STORED);
    auto& file = chunkPart.whole().file();
    std::optional<ReadScopeAccess::Temporary> body;
    if (dictionaryReady) body.emplace(pins.temporary(file, bodyPins));
    std::optional<StoredScratch> buffers;
    projection.routeBodies(dirs, hits, [&](auto route, uint64_t start, uint64_t bytes, size_t first, size_t end) {
      if (body) {
        if (auto view = body->tryPin(chunkPart.subrange(start, bytes))) {
          if (!buffers) buffers.emplace(&scratch);
          projection.copy(*view, route, hits, first, end, *buffers);
          return;
        }
      }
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
  const auto& part = *p.field.stored();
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
  bool dictionaryReady = !run.needsDictionary();
  ReadScopeAccess pins(req.readScope);
  auto chunkPart = p.reader.core().part(part.chunks(), PartKind::STORED);
  auto& file = chunkPart.whole().file();
  std::optional<ReadScopeAccess::Temporary> body;
  if (dictionaryReady) body.emplace(pins.temporary(file, bodyPins));
  p.routeBodies(run.dirs, run.hits, [&](auto route, uint64_t start, uint64_t bytes, size_t first, size_t end) {
    if (body) {
      if (auto view = body->tryPin(chunkPart.subrange(start, bytes))) {
        p.copy(*view, route, run.hits, first, end, buffers);
        return;
      }
    }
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
    : req(req), scratch(req.memoryTracker, "lookup scratch", "retrieval", &retrievalScratchUpstream), spills(&scratch), bodyPins(req.makeReadScope()) {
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
  if (auto ready = dict.pins.tryPin(column)) return *ready;
  checkCancelled();
  auto readColumn = [&] {
    auto view = req.readScope.pin(column);
    checkCancelled();
    return view;
  };
  if (dict.field.docsWithField != dict.reader.maxDoc()) return readColumn();
  if (dict.wholeDictionary) {
    if (dict.tryWholeDictionary()) return readColumn();
    Frontier eager(req.readScope, scratch);
    size_t columnSlot = eager.require(column);
    WholeRead whole(eager, dict.pins, dict.blockPart.whole(), dict.offsetPart.whole());
    settle(eager);
    dict.bindWholeDictionary(whole.blockView(eager), whole.offsetView(eager));
    auto result = eager.view(columnSlot);
    eager.adopt();
    return result;
  }
  if (!dict.offsetTable.bytes || !dict.wholeOffsets) return readColumn();

  auto offsets = dict.offsetPart.whole();
  dict.triedWhole = true;
  if (auto ready = dict.pins.tryPin(offsets)) {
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
    if (point.ordinal != lastOrd || dest.memory != last.memory || dest.write != last.write) {
      value = dest.write((std::string_view)terms.term(), *dest.memory);
    }
    *dest.slot = value;
    lastOrd = point.ordinal;
    last = dest;
  }
}

void RetrievalBatch::drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& runs) {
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
}

void RetrievalBatch::resolveSpills() {
  checkCancelled();
  auto& memory = scratch;
  std::pmr::vector<Miss> misses(&memory);
  std::pmr::vector<StoredRun> runs(&memory);
  StoredScratch buffers(&memory);
  drain(misses, runs);
  bool allowWhole = !req.hasReadPinLimit();
  if (!allowWhole && !runs.empty()) {
    resolveLimitedStored(runs, buffers);
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs);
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
      TermsEnum terms(pool.pool(), *point.reader, *point.field, TermsEnum::Exact());
      visit(terms, point.reader->core(), point.field->termBlockOffsets(), group);
    }
  };
  auto missAt = [](const Miss& point) -> const Miss& { return point; };
  auto workAt = [](const Work& work) -> const Miss& { return work.points.front(); };
  ReadScopeAccess pins(req.readScope);
  std::pmr::vector<Work> blocks(&memory);
  std::pmr::vector<Miss> blockPoints(&memory);
  while (!misses.empty() || !blocks.empty() || !runs.empty()) {
    std::ranges::sort(misses, {}, [&](const Miss& point) {
      return std::tuple(dictionaryKey(point), point.block, point.ordinal);
    });

    Frontier first(req.readScope, memory);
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
    byDictionary(std::span(misses), missAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto points) {
      auto data = points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      auto offsetPart = core.part(table, PartKind::TERM_OFFSETS);
      if (allowWhole && readWholeDictionary(data, table)) {
        wholeWork.push_back({points, WholeRead(first, pins, blockPart.whole(), offsetPart.whole())});
        return;
      }
      bool wholeTable = table.bytes <= WHOLE_OFFSETS_BYTES;
      std::optional<ReadView> wholeView;
      if (wholeTable) {
        wholeView = pins.tryPin(offsetPart.whole());
        if (wholeView) checkedView(*wholeView, table.bytes);
      }
      for (auto group : byBlock(points)) {
        auto hits = std::span<const Miss>(group);
        auto block = terms.blockForOrd(hits.front().ordinal);
        uint64_t firstBit = terms.offsetBit(block.ordinal);
        auto range = offsetPart.whole();
        auto offsets = wholeView;
        if (!wholeTable) {
          auto [start, bytes] = terms.offsetWindow(block.ordinal, firstBit);
          range = offsetPart.subrange(start, bytes);
          firstBit &= 7;
          offsets = pins.tryPin(range);
          if (offsets) checkedView(*offsets, bytes);
        }
        if (!offsets) {
          work.push_back({hits, block, first.require(range), range.extent().length(), firstBit, std::nullopt});
          continue;
        }
        auto [start, bytes] = terms.blockExtent(block.ordinal, offsets->data(), firstBit);
        auto blockRange = blockPart.subrange(start, bytes);
        if (auto view = pins.tryPin(blockRange)) decode(terms, block, checkedView(*view, bytes), hits);
        else work.push_back({hits, block, first.require(blockRange), bytes, std::nullopt, std::nullopt});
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

    byDictionary(std::span(work), workAt, [&](TermsEnum& terms, SegmentCore& core, auto table, auto entries) {
      auto data = entries.front().points.front().field->terms()->dictionaryBlocks();
      auto blockPart = core.part(data, PartKind::TERM_BLOCKS);
      bool wholeTable = table.bytes <= WHOLE_OFFSETS_BYTES;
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
        if (auto resident = pins.tryPin(range)) {
          decode(terms, item.block, checkedView(*resident, bytes), item.points);
        } else {
          blocks.push_back({item.points, item.block, 0, bytes, std::nullopt, range});
        }
      }
    });
    std::pmr::vector<StoredRun> remaining(&memory);
    for (auto& run : runs) {
      if (consumeStored(run, first, buffers)) remaining.push_back(std::move(run));
    }
    runs.swap(remaining);

    // Keep points routed through offsets alive until their blocks are decoded.
    blockPoints.clear();
    if (!blocks.empty()) misses.swap(blockPoints);
    misses.clear();
    if (deferred.load(std::memory_order_relaxed)) drain(misses, runs);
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
