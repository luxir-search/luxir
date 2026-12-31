// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// The whole ordinal projection is shared by direct and headroom readers.
// Exact cached reads use the point and dictionary cursors.
#include "EmitDocs.h"
#include "RetrievalOrdinal.h"
#include "luxir/reader/OrdinalReadObserver.h"

namespace luxir {

// Decode the selected value run before visiting the dictionary.
class OrdColReader::Points::ArrayPrediction {
  const Points& points;
  ReadView payload, metadata;
  CheckedBlock current;
  uint64_t decodedStart = UINT64_MAX; // Global rank of the cached unpacked run.
  uint32_t decoded[BULK_SIZE];

  void seek(uint64_t block) {
    if (current.block() == block) return;
    if (block >= metadata.size() / sizeof(PredictedBlockInfo)) [[unlikely]] {
      points.invalid("prediction block outside the column");
    }
    auto at = block * sizeof(PredictedBlockInfo);
    current = points.decodeRecordBounds(block, metadata.subspan(at, sizeof(PredictedBlockInfo)));
  }

  uint32_t boundedOrdinal(uint64_t value) const {
    // Defer the check until visitation so only selected ordinals can fail it.
    return value - 1 <= points.ordinalRange ? (uint32_t)value : 0;
  }

  void reconstructRun(const PredictedBlockInfo& info, uint32_t rank, uint32_t count) {
    constexpr uint64_t slopeLimit = INT64_MAX / (BLOCK_SIZE - 1);
    if ((uint64_t)info.scaledSlope + slopeLimit <= 2 * slopeLimit) {
      uint64_t intercept = (uint64_t)info.intercept;
      for (uint32_t i = 0; i < count; ++i) {
        int64_t prediction = ((int64_t)(rank + i) * info.scaledSlope) >> OrdColumnFormat::BLOCK_SLOPE_SHIFT;
        decoded[i] = boundedOrdinal(intercept + (uint64_t)prediction + decoded[i]);
      }
    } else {
      for (uint32_t i = 0; i < count; ++i) decoded[i] = boundedOrdinal(reconstruct(info, rank + i, decoded[i]));
    }
  }

public:
  ArrayPrediction(const Points& points, ReadView payload, ReadView metadata)
      : points(points), payload(payload), metadata(metadata) {
    if (!points.hasBlockRecords() || !points.positiveEntries() || payload.size() != points.values.bytes ||
        metadata.size() != points.metadata.bytes) [[unlikely]] {
      points.invalid("invalid bound predicted ordinal parts");
    }
  }

  [[gnu::noinline]] std::span<const uint32_t> valuesAt(uint64_t first, uint64_t end, bool bulk) {
    static_assert(BLOCK_SIZE % BULK_SIZE == 0);
    assert(first < end);
    if (end > points.count) [[unlikely]] points.invalid("encoded index outside the column");
    uint64_t runStart = first / BULK_SIZE * BULK_SIZE;
    uint32_t runOffset = (uint32_t)(first - runStart);
    if (decodedStart == runStart) return {decoded + runOffset, (size_t)std::min<uint64_t>(end - first, BULK_SIZE - runOffset)};

    seek(first / BLOCK_SIZE);
    const auto& info = current.record();
    uint32_t rank = (uint32_t)(first % BLOCK_SIZE);
    const char* base = info.bits ? payload.data() + info.payloadOffset : nullptr;
    if (info.runs && info.bits) {
      uint32_t count = (uint32_t)std::min<uint64_t>({end - first, BLOCK_SIZE - rank, BULK_SIZE});
      uint32_t span = points.blockSpan(current.block());
      const char* residuals = base + BlockRuns::bytes(span, info.runs);
      BlockRuns(base, span, info.runs).forEach(rank, rank + count, [&](uint32_t run, uint32_t from, uint32_t to) {
        uint32_t residual = LinearPack::select32(residuals, run, info.bits, current.mask());
        std::fill(decoded + (from - rank), decoded + (to - rank), boundedOrdinal(reconstruct(info, from, residual)));
      });
      decodedStart = UINT64_MAX;
      return {decoded, count};
    }
    if (bulk) {
      uint32_t count = (uint32_t)std::min<uint64_t>(BULK_SIZE, points.count - runStart);
      uint32_t aligned = rank - runOffset;
      LinearPack::unpack128(base, aligned, count, info.bits, current.mask(), decoded);
      reconstructRun(info, aligned, count);
      decodedStart = runStart;
      return {decoded + runOffset, (size_t)std::min<uint64_t>(end - first, count - runOffset)};
    }

    uint32_t count = (uint32_t)std::min<uint64_t>({end - first, BLOCK_SIZE - rank, BULK_SIZE});
    auto mask = current.mask();
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t residual = info.bits ? LinearPack::select32(base, rank + i, info.bits, mask) : 0;
      decoded[i] = boundedOrdinal(reconstruct(info, rank + i, residual));
    }
    decodedStart = UINT64_MAX;
    return {decoded, count};
  }

  [[noreturn]] void invalidOrdinal() const { points.invalid("encoded ordinal outside the dictionary"); }
};


namespace retrieval {

struct RankOrdinalViews {
  ReadView bitmap;
  std::array<ReadView, 2> ordinals; // Payload and prediction records.
  std::array<ReadView, 2> dictionary; // Blocks and packed offsets.
};

static std::optional<RankOrdinalViews> openRankViews(PostingsReader& reader, const DecodedFieldRecord& field,
                                                     ReadScopeAccess* pins = nullptr) {
  auto& core = reader.core();
  auto bitmap = field.docsBitmap();
  auto bitmapPart = core.part(bitmap, PartKind::DOCS_BITMAP);
  RankOrdinalViews views;
  if (pins) {
    if (!bitmapPart.directlyMapped() && !pins->owner(bitmapPart.whole().file()).headroom()) return {};
    auto view = pins->tryPin(bitmapPart.whole());
    if (!view) return {};
    views.bitmap = *view;
  } else {
    views.bitmap = core.slice(bitmap, PartKind::DOCS_BITMAP);
  }
  auto read = [&](std::array<SegmentCore::TypedSlice, 2> parts, std::array<ReadView, 2>& result) {
    size_t first = parts[0].slice.bytes ? 0 : 1;
    size_t end = parts[1].slice.bytes ? 2 : 1;
    if (first == end) return true;
    if (pins) {
      auto& [slice, kind] = parts[first];
      return (slice.location.filenum() == bitmap.location.filenum() || pins->canProbeWhole(core.part(slice, kind))) &&
          core.tryAdjacentSlices(*pins, std::span(parts).subspan(first, end - first),
                                 std::span(result).subspan(first, end - first));
    }
    for (size_t i = first; i < end; ++i) result[i] = core.slice(parts[i].slice, parts[i].kind);
    return true;
  };
  if (!read({{{field.ordColumn()->values(), PartKind::COLUMN},
              {field.ordBlockMetadata(reader.maxDoc()), PartKind::COLUMN_INDEX}}}, views.ordinals) ||
      !read({{{field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS},
              {field.termBlockOffsets(), PartKind::TERM_OFFSETS}}}, views.dictionary)) return {};
  return views;
}

template<bool Multiple, class Output>
[[gnu::noinline]] void projectOrdinalRows(SearchRequest& req, PostingsReader& postings,
    const DecodedFieldRecord& field, const RankOrdinalViews& views, std::span<const RowIndex> rows,
    std::span<const segdoc> docs, std::span<std::string_view> single, std::span<api::ArrStr> multiple,
    uint8_t* present, std::pmr::memory_resource& memory, const Output& output) {
  auto& core = postings.core();
  auto context = segmentReadContext(core, field, field.docsBitmap().location.filenum());
  DocsReader membership(views.bitmap, field.docsWithField, postings.maxDoc(), context);
  auto iter = membership.bitmapIterator();
  OrdColReader::Points points(field, core, postings.maxDoc());
  auto pool = MemPool::threadLocalPoolGuard();
  TermsEnum terms(pool.pool(), postings, field, TermsEnum::Exact());
  auto checkCancelled = [&] {
    if (req.control.stopRequested()) [[unlikely]] req.control.check();
  };
  int32_t found = -1;
  auto project = [&](auto& ordinals, std::span<const RowIndex> page) {
    for (auto row : page) {
      int32_t doc = docs[row].docId();
      if (found < doc) found = iter.advance(doc);
      if (found != doc) continue;
      int32_t ord = ordinals.ordAt((uint32_t)iter.rank());
      terms.seekOrdCovered(ord - 1, views.dictionary[0].data(), views.dictionary[1].data());
      ordinalSlot<Multiple>(row, single, multiple, memory) =
          outputTerm((std::string_view)terms.term(), memory, output);
      if constexpr (!Multiple) if (present) present[row] = 1;
    }
  };
  auto walk = [&](auto& ordinals) {
    if (rows.size() <= 128 || !req.control.stopToken().stop_possible()) {
      project(ordinals, rows);
    } else {
      while (!rows.empty()) {
        checkCancelled();
        size_t count = std::min<size_t>(128, rows.size());
        project(ordinals, rows.first(count));
        rows = rows.subspan(count);
      }
    }
  };
  if (points.hasBlockRecords()) {
    OrdColReader::Points::Projection::Bound ordinals(points.bindMetadata(views.ordinals[1]), views.ordinals[0]);
    walk(ordinals);
  } else {
    OrdColReader::Points::Projection ordinals(points, views.ordinals[0]);
    walk(ordinals);
  }
  checkCancelled();
}

template<class Output>
static void projectRankViews(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    const RankOrdinalViews& views, std::span<const RowIndex> rows, std::span<const segdoc> docs,
    std::span<std::string_view> single, std::span<api::ArrStr> multiple, uint8_t* present,
    std::pmr::memory_resource& memory, const Output& output) {
  auto project = multiple.empty() ? &projectOrdinalRows<false, Output> : &projectOrdinalRows<true, Output>;
  project(req, postings, field, views, rows, docs, single, multiple, present, memory, output);
}

template<class Output>
void loadMappedRankOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& memory, const Output& output) {
  auto views = openRankViews(postings, field);
  projectRankViews(req, postings, field, *views, rows, docs, single, multiple, present, memory, output);
}

template void loadMappedRankOrdinals<NativeValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    std::span<const RowIndex>, std::span<const segdoc>, std::span<std::string_view>, std::span<api::ArrStr>,
    uint8_t*, std::pmr::memory_resource&, const NativeValueOutput&);
template void loadMappedRankOrdinals<IpValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    std::span<const RowIndex>, std::span<const segdoc>, std::span<std::string_view>, std::span<api::ArrStr>,
    uint8_t*, std::pmr::memory_resource&, const IpValueOutput&);

struct OrdinalArrayViews {
  ReadView ends;
  ReadView ordinals;
  ReadView predictions;
  std::array<ReadView, 2> dictionary;
};

static auto arrayDictionary(const DecodedFieldRecord& field) {
  return std::array{SegmentCore::TypedSlice{field.terms()->dictionaryBlocks(), PartKind::TERM_BLOCKS},
                    SegmentCore::TypedSlice{field.termBlockOffsets(), PartKind::TERM_OFFSETS}};
}

struct ArrayMembership {
  screaming::BitSet bitmap;
  screaming::BitSet::Iterator cursor;

  ArrayMembership() : cursor(bitmap) {}

  bool contains(int32_t doc) {
    auto found = cursor.val();
    if (found >= doc) return found == doc;
    try {
      return cursor.advanceBounded(doc) == doc;
    } catch (const std::out_of_range&) {
      throw SegmentCorruptError("bitmap container exceeds its view");
    }
  }

  bool exhausted() const { return cursor.val() == screaming::BitSet::END; }

  std::span<const RowIndex> firstPresent(ReadView view, std::span<const RowIndex> rows,
      std::span<const segdoc> docs, RequestControl& control) {
    if (!bitmap.setBounded(view) || bitmap.empty()) throw SegmentCorruptError("invalid bitmap directory");
    size_t i = 0;
    for (; i < rows.size() && !contains(docs[rows[i]].docId()); ++i) {
      if (exhausted()) return {};
      if (!(i & 127)) control.check();
    }
    return rows.subspan(i);
  }
};

template<class Output>
[[gnu::noinline]] static void projectOrdinalArrays(SearchRequest& req, PostingsReader& reader,
    const DecodedFieldRecord& field, const OrdinalArrayViews& views, ArrayMembership& membership,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<api::ArrStr> multiple,
    std::pmr::memory_resource& memory, const Output& output) {
  auto& core = reader.core();
  auto endContext = segmentReadContext(core, field, field.endValueRanks().location.filenum());
  MonoReader ends(views.ends, field.docsWithField, endContext);
  ends.requireLast(field.numValues, endContext, "last end-value rank differs from the number of values");
  MonoReader::BoundedPairs endpoints(ends, endContext);
  OrdColReader::Points points(field, core, reader.maxDoc());
  auto pool = MemPool::threadLocalPoolGuard();
  TermsEnum terms(pool.pool(), reader, field, TermsEnum::Exact());
  TermsEnum::BoundedOrdinals dictionaryBounds;
  const auto dictionaryBlocks = views.dictionary[0];
  const char* dictionaryOffsets = views.dictionary[1].data();
  auto check = [&] {
    if (req.control.observe() != RequestControl::StopReason::NONE) [[unlikely]] req.control.check();
  };
  auto project = [&]<bool Sparse, bool Poll>(auto&& visitValues) {
    uint32_t visited = 0;
    auto poll = [&] {
      if constexpr (Poll) if (!(visited++ & 127)) check();
    };
    int32_t previousDoc = -1;
    RowIndex previousRow = 0;
    for (auto row : rows) {
      poll();
      int32_t doc = docs[row].docId();
      if (doc == previousDoc) {
        multiple[row].v = multiple[previousRow].v;
        continue;
      }
      uint32_t rank = doc;
      if constexpr (Sparse) {
        if (!membership.contains(doc)) {
          if (membership.exhausted()) break;
          continue;
        }
        rank = (uint32_t)membership.cursor.rank();
      }
      auto [start, end] = endpoints.valuesAt(rank);
      if ((uint64_t)start > (uint64_t)end || (uint64_t)end > (uint64_t)field.numValues) [[unlikely]] {
        endContext.invalid("array ends exceed the value count");
      }
      if ((uint64_t)(end - start) > SIZE_MAX / sizeof(std::string_view)) throw std::bad_array_new_length();
      std::span<const std::string_view> unpublished;
      auto* values = api::build::allocArray(unpublished, (size_t)(end - start), memory);
      visitValues((uint64_t)start, (uint64_t)end, poll, [&](int32_t ordinal) {
        terms.seekOrdBounded(ordinal - 1, dictionaryBlocks, dictionaryOffsets, dictionaryBounds);
        *values++ = outputTerm((std::string_view)terms.term(), memory, output);
      });
      if constexpr (Poll) check();
      multiple[row].v = unpublished;
      previousDoc = doc;
      previousRow = row;
    }
  };
  auto walk = [&]<bool Poll>() {
    auto run = [&](auto&& visitValues) {
      if (field.docsBitmap()) project.template operator()<true, Poll>(visitValues);
      else project.template operator()<false, Poll>(visitValues);
    };
    if (points.hasBlockRecords()) {
      OrdColReader::Points::ArrayPrediction ordinals(points, views.ordinals, views.predictions);
      bool clustered = rows.size() >= 16 &&
          (uint64_t)(docs[rows.back()].docId() - docs[rows.front()].docId()) + 1 <= 2 * rows.size();
      run([&](uint64_t start, uint64_t end, const auto& poll, const auto& emit) {
        bool bulk = clustered || end - start >= OrdColReader::BULK_SIZE / 2;
        while (start < end) {
          auto values = ordinals.valuesAt(start, end, bulk);
          for (uint32_t ordinal : values) {
            poll();
            if (!ordinal) [[unlikely]] ordinals.invalidOrdinal();
            emit((int32_t)ordinal);
          }
          start += values.size();
        }
      });
    } else {
      OrdColReader::Points::DirectValues column(points, views.ordinals);
      OrdColReader::BulkValues ordinals(column);
      run([&](uint64_t start, uint64_t end, const auto& poll, const auto& emit) {
        for (auto at = start; at < end; ++at) {
          poll();
          emit((int32_t)ordinals.rawAt((int64_t)at));
        }
      });
    }
  };
  try {
    check();
    if (req.control.stopToken().stop_possible() || req.control.stopDeadline() != RequestControl::Clock::time_point::max()) {
      walk.template operator()<true>();
    } else walk.template operator()<false>();
  } catch (const InputStream::DataError& error) {
    throw SegmentCorruptError(error.what());
  }
  check();
}

template<class Output>
void loadMappedOrdinalArrays(SearchRequest& req, PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<api::ArrStr> multiple,
    std::pmr::memory_resource& memory, const Output& output) {
  auto& core = reader.core();
  ArrayMembership membership;
  if (auto bitmap = field.docsBitmap()) {
    rows = membership.firstPresent(core.slice(bitmap, PartKind::DOCS_BITMAP), rows, docs, req.control);
    if (rows.empty()) {
      if (req.control.observe() != RequestControl::StopReason::NONE) [[unlikely]] req.control.check();
      return;
    }
  }
  auto values = field.ordColumn()->values();
  auto metadata = field.ordBlockMetadata(reader.maxDoc());
  OrdinalArrayViews views{core.slice(field.endValueRanks(), PartKind::COLUMN_INDEX),
                         values ? core.slice(values, PartKind::COLUMN) : ReadView(),
                         metadata ? core.slice(metadata, PartKind::COLUMN_INDEX) : ReadView(),
                         core.adjacentSlices(arrayDictionary(field))};
  projectOrdinalArrays(req, reader, field, views, membership, rows, docs, multiple, memory, output);
}

template void loadMappedOrdinalArrays<NativeValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    std::span<const RowIndex>, std::span<const segdoc>, std::span<api::ArrStr>, std::pmr::memory_resource&,
    const NativeValueOutput&);
template void loadMappedOrdinalArrays<IpValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    std::span<const RowIndex>, std::span<const segdoc>, std::span<api::ArrStr>, std::pmr::memory_resource&,
    const IpValueOutput&);

template<class Output>
static bool tryOrdinalArrays(SearchRequest& req, PostingsReader& reader, const DecodedFieldRecord& field,
    std::span<const RowIndex> rows, std::span<const segdoc> docs, std::span<api::ArrStr> multiple,
    std::pmr::memory_resource& memory, const Output& output) try {
  if (req.hasReadPinLimit() || req.testForceOrdinalPoints) return false;
  auto& core = reader.core();
  ReadScopeAccess pins(req.readScope);
  cache::ScopeOwner* ticket = nullptr;
  auto ticketFor = [&](InputFile& file) -> cache::ScopeOwner* {
    auto& owner = pins.owner(file);
    if (&owner != ticket) {
      if (!owner.headroom()) return nullptr;
      ticket = &owner;
    }
    return ticket;
  };
  OrdinalArrayViews views;
  auto bind = [&](field_parts::Slice slice, PartKind kind, ReadView& view) {
    if (!slice.bytes) return true;
    auto part = core.part(slice, kind);
    if (part.directlyMapped()) {
      view = core.slice(slice, kind);
      return true;
    }
    auto range = part.whole();
    auto& file = range.file();
    auto extent = range.extent();
    auto* owner = ticketFor(file);
    if (!owner) return false;
    ReadScopeAccess::checkPart(file, extent, kind);
    auto hit = ReadScopeAccess::tryChecked(*owner, file, extent, kind);
    if (!hit) return false;
    if (kind == PartKind::TERM_BLOCKS) observeOrdinalRead([&] { return range; });
    view = *hit;
    return true;
  };
  ArrayMembership membership;
  if (auto bitmap = field.docsBitmap()) {
    ReadView view;
    if (!bind(bitmap, PartKind::DOCS_BITMAP, view)) return false;
    rows = membership.firstPresent(view, rows, docs, req.control);
    if (rows.empty()) {
      req.control.check();
      return true;
    }
  }
  if (!bind(field.endValueRanks(), PartKind::COLUMN_INDEX, views.ends)) return false;
  auto values = field.ordColumn()->values();
  auto metadata = field.ordBlockMetadata(reader.maxDoc());
  if (values.bytes && metadata.bytes) {
    auto part = core.part(values, PartKind::COLUMN);
    if (!part.directlyMapped() && !ticketFor(part.whole().file())) return false;
    std::array<ReadView, 2> column;
    const std::array parts{SegmentCore::TypedSlice{values, PartKind::COLUMN},
                           SegmentCore::TypedSlice{metadata, PartKind::COLUMN_INDEX}};
    if (!core.tryAdjacentSlices(pins, parts, column)) return false;
    views.ordinals = column[0];
    views.predictions = column[1];
  } else if (!bind(values, PartKind::COLUMN, views.ordinals) ||
             !bind(metadata, PartKind::COLUMN_INDEX, views.predictions)) return false;
  auto slices = arrayDictionary(field);
  if (!slices[1].slice.bytes) {
    if (!bind(slices[0].slice, slices[0].kind, views.dictionary[0])) return false;
  } else {
    auto part = core.part(slices[0].slice, slices[0].kind);
    if (!part.directlyMapped() && !ticketFor(part.whole().file())) return false;
    if (!core.tryAdjacentSlices(pins, slices, views.dictionary)) return false;
  }
  projectOrdinalArrays(req, reader, field, views, membership, rows, docs, multiple, memory, output);
  return true;
} catch (...) { rethrowStorageReadError(); }

} // namespace retrieval

template<class Output>
[[gnu::noinline]] static void loadWholeOrdinals(PostingsReader& postings, const DecodedFieldRecord& info,
    FieldType& fieldType, std::span<RowIndex> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval, RetrievalBatch::OrdinalSource& source, bool dense) {
  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, info, rows.size());
  OrdColReader ordinals(postings, info, source.whole);
  auto indexed = retrieval::docOrdinalRows(rows, segDocs);
  auto load = [&]<auto Read, bool Positive = false> [[gnu::always_inline]] (auto& values) {
    if (multiple.empty()) {
      retrieval::loadOrdinalRows<false, Read, Positive>(values, nullptr, fieldType, indexed, single, multiple,
                                                        present, mr, output, retrieval, dictionary);
    } else {
      retrieval::loadOrdinalRows<true, Read, Positive>(values, nullptr, fieldType, indexed, single, multiple,
                                                       present, mr, output, retrieval, dictionary);
    }
  };
  // The reader checks each decoded ordinal against the dictionary.
  OrdColReader::PointOrds values(ordinals);
  if (ordinals.runEncoded()) {
    load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::RUNS>>(values);
  } else if (info.ordColumn()->mode == field_parts::OrdMode::PREDICTED) {
    load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::PREDICTED>>(values);
  } else if (dense) {
    load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::DIRECT>, true>(values);
  } else {
    load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::DIRECT>>(values);
  }
  source.releaseCover();
  retrieval.finish(dictionary);
  retrieval.checkCancelled();
}

template<class Output>
[[gnu::noinline]] static void loadCachedRankOrArray(SearchRequest& req, PostingsReader& postings,
    const DecodedFieldRecord& info, FieldType& fieldType, std::span<RowIndex> rows, std::span<const segdoc> segDocs,
    std::span<std::string_view> single, std::span<api::ArrStr> multiple, uint8_t* present,
    std::pmr::memory_resource& mr, const Output& output, RetrievalBatch& retrieval, field_parts::Slice ends) {
  auto& core = postings.core();
  auto bitmap = info.docsBitmap();
  auto metadata = info.ordBlockMetadata(postings.maxDoc());
  bool cached = core.isCached(info.terms()->dictionaryBlocks()) || core.isCached(info.ordColumn()->values()) ||
      (metadata.bytes && core.isCached(metadata)) || (bitmap.bytes && core.isCached(bitmap));
  if (ends) {
    if (multiple.empty()) {
      retrieval.loadOrdinalArrays(postings, info, rows, segDocs,
                                  retrieval::ordinalDestination<Output>(fieldType, single, multiple, present, mr));
      return;
    }
    if (!cached && !core.isCached(ends)) {
      retrieval::loadMappedOrdinalArrays(req, postings, info, rows, segDocs, multiple, mr, output);
    } else if (!retrieval::tryOrdinalArrays(req, postings, info, rows, segDocs, multiple, mr, output)) {
      retrieval.loadOrdinalArrays(postings, info, rows, segDocs,
                                  retrieval::ordinalDestination<Output>(fieldType, single, multiple, present, mr));
    }
    return;
  }
  if (!cached) {
    return retrieval::loadMappedRankOrdinals(req, postings, info, rows, segDocs, single, multiple, present, mr, output);
  }
  if (!req.hasReadPinLimit() && !req.testForceOrdinalPoints) {
    ReadScopeAccess pins(req.readScope);
    try {
      auto views = retrieval::openRankViews(postings, info, &pins);
      if (views) {
        retrieval::projectRankViews(req, postings, info, *views, rows, segDocs, single, multiple, present, mr, output);
        return;
      }
    } catch (...) {
      rethrowStorageReadError();
    }
  }
  auto presence = retrieval.ordinalPresence(postings, info, rows, segDocs);
  if (presence.consumed != rows.size()) {
    retrieval.deferOrdinalPresence(postings, info, rows.subspan(presence.consumed), segDocs,
        retrieval::ordinalDestination<Output>(fieldType, single, multiple, present, mr), std::move(presence.ranked));
  } else if (!presence.ranked.empty()) {
    retrieval::loadRankedPointOrdinals(req, postings, info, fieldType, std::move(presence.ranked),
                                       single, multiple, present, mr, output, retrieval);
  }
}

template <typename Output>
void loadCachedStrColForSegment(SearchRequest& req, IndexReader& reader,
    const DecodedFieldRecord* info, FieldType& fieldType, std::span<RowIndex> rows,
    std::span<const segdoc> segDocs, std::span<std::string_view> single, std::span<api::ArrStr> multiple,
    uint8_t* present, std::pmr::memory_resource& mr, const Output& output, RetrievalBatch& retrieval) {
  if (!info) return;
  auto& postings = reader.segments()[segDocs[rows.front()].segment()].postingsReader();
  auto* column = info->ordColumn();
  if (column && info->terms()) {
    auto ends = info->endValueRanks();
    bool dense = info->docsWithField == postings.maxDoc();
    if (ends || (!dense && column->indexing == field_parts::OrdIndexing::RANK)) [[unlikely]] {
      return loadCachedRankOrArray(req, postings, *info, fieldType, rows, segDocs, single, multiple,
                                   present, mr, output, retrieval, ends);
    }
    auto& core = postings.core();
    if (core.isCached(info->terms()->dictionaryBlocks()) || core.isCached(column->values())) {
      auto source = retrieval.ordinalSource(postings, *info, rows.size());
      if (source.whole) {
        return loadWholeOrdinals(postings, *info, fieldType, rows, segDocs, single, multiple,
                                 present, mr, output, retrieval, source, dense);
      }
      return retrieval::loadPointOrdinals(req, postings, *info, fieldType, rows, segDocs, single, multiple,
                                          present, mr, output, retrieval);
    }
  }
  loadMappedStrColForSegment(postings, *info, fieldType, rows, segDocs, single, multiple, present, mr, output);
}

template void loadCachedStrColForSegment<NativeValueOutput>(SearchRequest&, IndexReader&,
    const DecodedFieldRecord*, FieldType&, std::span<RowIndex>, std::span<const segdoc>,
    std::span<std::string_view>, std::span<api::ArrStr>, uint8_t*, std::pmr::memory_resource&,
    const NativeValueOutput&, RetrievalBatch&);
template void loadCachedStrColForSegment<IpValueOutput>(SearchRequest&, IndexReader&,
    const DecodedFieldRecord*, FieldType&, std::span<RowIndex>, std::span<const segdoc>,
    std::span<std::string_view>, std::span<api::ArrStr>, uint8_t*, std::pmr::memory_resource&,
    const IpValueOutput&, RetrievalBatch&);

} // namespace luxir
