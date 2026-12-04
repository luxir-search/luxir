// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Column loaders for cached images. They stay out of EmitDocs.h so the direct loaders
// compile the same with or without them.
#include "EmitDocs.h"
#include "RetrievalOrdinal.h"
#include "luxir/reader/OrdinalPoints.h"

namespace luxir {

// Keep array emission out of the scalar ID loader's inlining budget.
[[gnu::noinline]] static void loadCachedArrays(PostingsReader& postings, const DecodedFieldRecord& info,
    std::span<RowIndex> rows, std::span<api::ArrStr> multiple, std::pmr::memory_resource& mr,
    const auto& docs, auto&& readMetadata, auto&& write) {
  OrdColReader::getValues(postings, info, docs, [&](size_t idx, int32_t doc, int32_t ord, int64_t valueIdx, int64_t count) {
    assert(doc == docs[idx] && ord > 0);
    auto& values = multiple[rows[idx]].v;
    if (valueIdx == 0) build::allocArray(values, count, mr);
    write(ord, const_cast<std::string_view*>(values.data())[valueIdx]);
  }, readMetadata);
}

template <typename Output>
void loadCachedStrColForSegment(SearchRequest& req, IndexReader& reader,
    const DecodedFieldRecord* info, FieldType& fieldType, std::span<RowIndex> rows,
    std::span<const segdoc> segDocs, std::span<std::string_view> single, std::span<api::ArrStr> multiple,
    uint8_t* present, std::pmr::memory_resource& mr, const Output& output, RetrievalBatch& retrieval) {
  if (!info) return;
  auto& postings = reader.segments()[segDocs[rows.front()].segment()].postingsReader();
  auto* column = info->ordColumn();
  if (!column || !info->terms() ||
      (!postings.core().isCached(info->terms()->dictionaryBlocks()) &&
       !postings.core().isCached(column->values()))) {
    loadStrColForSegment(req, reader, info, fieldType, rows, segDocs, single, multiple, present, mr, output);
    return;
  }

  using Points = OrdColReader::Points;
  using retrieval::ordinalSlot;
  using retrieval::ordinalWriter;
  using retrieval::writeOrdinal;

  auto source = retrieval.ordinalSource(postings, *info);
  auto schemaSource = [&] { return fieldType.name(); };
  auto deferredOutput = [&] {
    return RetrievalBatch::OrdinalOutput{single, multiple, present, &mr, ordinalWriter<Output>(),
                                         std::is_same_v<Output, IpValueOutput> ? schemaSource() : std::string_view()};
  };

  auto loadRows = [&]<bool Multiple, bool Point>(auto&& ordAt, auto&& miss,
                                                 RetrievalBatch::Dictionary& dictionary) LUXIR_INLINE {
    bool knownPresent = false;
    for (auto row : rows) {
      int32_t doc = segDocs[row].docId();
      int32_t ord = ordAt(doc);
      if constexpr (Point) {
        if (ord == Points::Cursor::MISS) [[unlikely]] {
          miss(doc, row);
          continue;
        }
      }
      if (!ord) continue;
      if constexpr (Point) knownPresent = true;
      auto& slot = ordinalSlot<Multiple>(row, single, multiple, mr);
      writeOrdinal(retrieval, dictionary, ord, slot, mr, output, schemaSource);
      if constexpr (!Multiple) if (present) present[row] = 1;
    }
    return knownPresent;
  };

  if (source.points) {
    retrieval.checkCancelled();
    if (req.hasReadPinLimit()) {
      retrieval.deferOrdinalRows(postings, *info, rows, segDocs, deferredOutput());
      return;
    }
    Points points(*info, postings.maxDoc());
    ReadScopeAccess pins(req.readScope);
    ReadView metadata;
    if (points.predicted()) {
      auto range = postings.core().part(points.metadataSlice(), PartKind::COLUMN_INDEX).whole();
      auto view = pins.tryPin(range);
      if (!view) {
        retrieval.deferOrdinalRows(postings, *info, rows, segDocs, deferredOutput());
        return;
      }
      observeOrdinalRead([&] { return range; });
      metadata = *view;
    }

    auto pool = MemPool::threadLocalPoolGuard();
    RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, *info, rows.size());
    RetrievalBatch::OrdinalMisses misses;
    bool knownPresent;
    {
      Points::Cursor cursor(points, postings.core(), pins, metadata);
      auto miss = [&](int32_t doc, uint32_t row) {
        retrieval.deferOrdinalPoint(misses, postings, *info, doc, row, cursor.prediction(), deferredOutput());
      };
      auto chooseOutput = [&]<bool Predicted>() {
        auto ordAt = [&](int32_t doc) LUXIR_INLINE { return cursor.ordAt<Predicted>(doc); };
        if (fieldType.multiValued()) return loadRows.template operator()<true, true>(ordAt, miss, dictionary);
        return loadRows.template operator()<false, true>(ordAt, miss, dictionary);
      };
      knownPresent = points.predicted() ? chooseOutput.template operator()<true>() : chooseOutput.template operator()<false>();
    }
    retrieval.finish(dictionary);
    if (misses) retrieval.finish(misses, knownPresent);
    return;
  }

  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, *info, rows.size());
  auto readMetadata = [&](field_parts::Slice metadata) {
    // The metadata wave can carry dictionary reads for dense PREDICTED columns.
    return retrieval.readOrdinalMetadata(dictionary, metadata);
  };
  if (fieldType.multiValued() && !source.whole) {
    auto docs = rows | std::views::transform([&](RowIndex row) { return segDocs[row].docId(); });
    loadCachedArrays(postings, *info, rows, multiple, mr, docs, readMetadata, [&](int32_t ord, std::string_view& slot) {
      writeOrdinal(retrieval, dictionary, ord, slot, mr, output, schemaSource);
    });
  } else {
    OrdColReader ordinals(postings, *info, readMetadata, source.whole);
    auto ordAt = [&](int32_t doc) LUXIR_INLINE { return ordinals.ordAt(doc); };
    auto noMiss = [](int32_t, uint32_t) {};
    if (fieldType.multiValued()) loadRows.template operator()<true, false>(ordAt, noMiss, dictionary);
    else loadRows.template operator()<false, false>(ordAt, noMiss, dictionary);
  }
  retrieval.finish(dictionary);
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
