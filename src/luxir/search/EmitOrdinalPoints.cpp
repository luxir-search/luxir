// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalOrdinal.h"
#include "luxir/reader/OrdinalPoints.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/util/MemPool.h"

namespace luxir::retrieval {

template<class Output>
static void loadIndexedPoints(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    FieldType& fieldType, auto&& rows, std::span<std::string_view> single, std::span<api::ArrStr> multiple,
    uint8_t* present, std::pmr::memory_resource& memory, const Output& output, RetrievalBatch& batch, bool knownPresent) {
  OrdColReader::Points points(field, postings.core(), postings.maxDoc());
  ReadScopeAccess pins(req.readScope);
  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(batch, pool.pool(), postings, field, rows.size());
  RetrievalBatch::OrdinalMisses misses;
  auto load = [&]<class Cursor> [[gnu::always_inline]] (Cursor& cursor) {
    constexpr auto read = &Cursor::ordAt;
    auto miss = [&](int64_t index, uint32_t row) {
      bool needsRecord = false;
      if constexpr (std::is_same_v<Cursor, OrdColReader::Points::Cursor::Selected>) needsRecord = cursor.needsRecord();
      batch.deferOrdinalPoint(misses, postings, field, (uint32_t)index, row, cursor.prediction(),
                              ordinalDestination<Output>(fieldType, single, multiple, present, memory), needsRecord);
    };
    if (multiple.empty()) {
      knownPresent |= loadOrdinalRows<false, read>(cursor, miss, fieldType, rows, single, multiple,
                                              present, memory, output, batch, dictionary);
    } else {
      knownPresent |= loadOrdinalRows<true, read>(cursor, miss, fieldType, rows, single, multiple,
                                             present, memory, output, batch, dictionary);
    }
  };
  if (!points.hasBlockRecords()) {
    OrdColReader::Points::Cursor cursor(points, postings.core(), pins);
    load(cursor);
  } else {
    auto part = postings.core().part(points.metadataSlice(), PartKind::COLUMN_INDEX);
    auto range = part.whole();
    std::optional<ReadScopeAccess::ItemRead> loan;
    ReadView table;
    if (pins.canProbeWhole(part)) {
      if (auto view = pins.tryPin(range)) table = *view;
    } else if (ReadScopeAccess::ItemRead::fitsSlot(range)) {
      loan.emplace(pins, range.file(), 1);
      if (auto* bytes = loan->tryBindScratch(part, 0, range.extent().length())) {
        table = ReadView(bytes, range.extent().length());
      }
    }
    if (!table.empty()) {
      observeOrdinalRead([&] { return range; });
      OrdColReader::Points::Cursor::Bound cursor(postings.core(), pins, points.bindMetadata(table));
      load(cursor);
    } else {
      loan.reset();
      OrdColReader::Points::Cursor::Selected cursor(points, postings.core(), pins);
      load(cursor);
    }
  }
  batch.checkCancelled();
  batch.finish(dictionary);
  if (misses) batch.finish(std::move(misses), knownPresent);
}

template<class Output>
void loadPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    FieldType& fieldType, std::span<uint32_t> rows, std::span<const segdoc> docs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& memory, const Output& output,
    RetrievalBatch& batch) {
  batch.checkCancelled();
  if (req.hasReadPinLimit()) {
    batch.deferOrdinalRows(postings, field, rows, docs, ordinalDestination<Output>(fieldType, single, multiple, present, memory));
  } else {
    loadIndexedPoints(req, postings, field, fieldType, docOrdinalRows(rows, docs), single, multiple,
                      present, memory, output, batch, false);
  }
}

template<class Output>
void loadRankedPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& field,
    FieldType& fieldType, RetrievalBatch::RankedRows&& rows, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& memory, const Output& output,
    RetrievalBatch& batch) {
  batch.checkCancelled();
  if (req.hasReadPinLimit()) {
    batch.deferOrdinalRows(postings, field, std::move(rows), ordinalDestination<Output>(fieldType, single, multiple, present, memory));
  } else {
    loadIndexedPoints(req, postings, field, fieldType, rows, single, multiple, present, memory, output, batch, true);
  }
}

#define INSTANTIATE_POINTS(Output) \
  template void loadPointOrdinals<Output>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&, \
      FieldType&, std::span<uint32_t>, std::span<const segdoc>, std::span<std::string_view>, std::span<api::ArrStr>, \
      uint8_t*, std::pmr::memory_resource&, const Output&, RetrievalBatch&); \
  template void loadRankedPointOrdinals<Output>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&, \
      FieldType&, RetrievalBatch::RankedRows&&, std::span<std::string_view>, std::span<api::ArrStr>, \
      uint8_t*, std::pmr::memory_resource&, const Output&, RetrievalBatch&)
INSTANTIATE_POINTS(NativeValueOutput);
INSTANTIATE_POINTS(IpValueOutput);
#undef INSTANTIATE_POINTS

} // namespace luxir::retrieval
