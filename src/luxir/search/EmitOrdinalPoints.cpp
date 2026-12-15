// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "RetrievalOrdinal.h"
#include "luxir/reader/OrdinalPoints.h"
#include "luxir/search/SearchRequest.h"
#include "luxir/util/MemPool.h"

namespace luxir::retrieval {

template<class Cursor, class Output>
[[gnu::always_inline]] static inline bool loadPointRows(Cursor& cursor, RetrievalBatch::OrdinalMisses& misses,
    PostingsReader& postings, const DecodedFieldRecord& info, FieldType& fieldType,
    std::span<uint32_t> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr, const Output& output,
    RetrievalBatch& retrieval, RetrievalBatch::Dictionary& dictionary) {
  constexpr auto read = &Cursor::ordAt;
  auto miss = [&](int32_t doc, uint32_t row) {
    retrieval.deferOrdinalPoint(misses, postings, info, doc, row, cursor.prediction(),
        {single, multiple, present, &mr, ordinalWriter<Output>(),
         std::is_same_v<Output, IpValueOutput> ? fieldType.name() : std::string_view()});
  };
  if (fieldType.multiValued()) {
    return loadOrdinalRows<true, read>(cursor, miss, fieldType, rows, segDocs, single, multiple, present,
                                       mr, output, retrieval, dictionary);
  }
  return loadOrdinalRows<false, read>(cursor, miss, fieldType, rows, segDocs, single, multiple, present,
                                      mr, output, retrieval, dictionary);
}

template<class Output>
void loadPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& info,
    FieldType& fieldType, std::span<uint32_t> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval) {
  auto deferredOutput = [&] {
    return RetrievalBatch::OrdinalOutput{single, multiple, present, &mr, ordinalWriter<Output>(),
                                         std::is_same_v<Output, IpValueOutput> ? fieldType.name() : std::string_view()};
  };

  retrieval.checkCancelled();
  if (req.hasReadPinLimit()) {
    retrieval.deferOrdinalRows(postings, info, rows, segDocs, deferredOutput());
    return;
  }
  OrdColReader::Points points(info, postings.core(), postings.maxDoc());
  ReadScopeAccess pins(req.readScope);
  ReadView metadata;
  if (points.predicted()) {
    auto range = postings.core().part(points.metadataSlice(), PartKind::COLUMN_INDEX).whole();
    auto view = pins.tryPin(range);
    if (!view) {
      retrieval.deferOrdinalRows(postings, info, rows, segDocs, deferredOutput());
      return;
    }
    observeOrdinalRead([&] { return range; });
    metadata = *view;
  }

  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, info, rows.size());
  RetrievalBatch::OrdinalMisses misses;
  bool knownPresent;
  {
    if (points.predicted()) {
      OrdColReader::Points::Cursor::Bound cursor(postings.core(), pins, points.bindMetadata(metadata));
      knownPresent = loadPointRows(cursor, misses, postings, info, fieldType, rows, segDocs, single, multiple,
                                        present, mr, output, retrieval, dictionary);
    } else {
      OrdColReader::Points::Cursor cursor(points, postings.core(), pins);
      knownPresent = loadPointRows(cursor, misses, postings, info, fieldType, rows, segDocs, single, multiple,
                                         present, mr, output, retrieval, dictionary);
    }
  }
  retrieval.finish(dictionary);
  if (misses) retrieval.finish(std::move(misses), knownPresent);
}

template void loadPointOrdinals<NativeValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    FieldType&, std::span<uint32_t>, std::span<const segdoc>, std::span<std::string_view>, std::span<api::ArrStr>,
    uint8_t*, std::pmr::memory_resource&, const NativeValueOutput&, RetrievalBatch&);
template void loadPointOrdinals<IpValueOutput>(SearchRequest&, PostingsReader&, const DecodedFieldRecord&,
    FieldType&, std::span<uint32_t>, std::span<const segdoc>, std::span<std::string_view>, std::span<api::ArrStr>,
    uint8_t*, std::pmr::memory_resource&, const IpValueOutput&, RetrievalBatch&);

} // namespace luxir::retrieval
