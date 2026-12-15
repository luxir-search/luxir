// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Column loaders for cached images. They stay out of EmitDocs.h so the direct loaders
// compile the same with or without them.
#include "EmitDocs.h"
#include "RetrievalOrdinal.h"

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

template<class Output>
static void loadWholeOrdinals(PostingsReader& postings, const DecodedFieldRecord& info, FieldType& fieldType,
    std::span<RowIndex> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval, RetrievalBatch::OrdinalSource& source) {
  const char* whole = source.whole;
  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, info, rows.size());
  auto readMetadata = [&](field_parts::Slice metadata) {
    return retrieval.readOrdinalMetadata(dictionary, metadata);
  };
  if (fieldType.multiValued() && !whole) {
    auto docs = rows | std::views::transform([&](RowIndex row) { return segDocs[row].docId(); });
    loadCachedArrays(postings, info, rows, multiple, mr, docs, readMetadata, [&](int32_t ord, std::string_view& slot) {
      retrieval::writeOrdinal(retrieval, dictionary, ord, slot, mr, output, [&] { return fieldType.name(); });
    });
  } else {
    OrdColReader ordinals(postings, info, readMetadata, whole);
    auto load = [&]<auto Read>(auto& values) {
      if (fieldType.multiValued()) {
        retrieval::loadOrdinalRows<true, Read>(values, nullptr, fieldType, rows, segDocs, single, multiple,
                                               present, mr, output, retrieval, dictionary);
      } else {
        retrieval::loadOrdinalRows<false, Read>(values, nullptr, fieldType, rows, segDocs, single, multiple,
                                                present, mr, output, retrieval, dictionary);
      }
    };
    if (whole) {
      // A bound column has one ordinal per present doc and is dense or indexed by doc ID.
      assert(OrdColReader::Points::addressableByDoc(info, postings.maxDoc()));
      OrdColReader::PointOrds values(ordinals);
      if (info.ordColumn()->mode == field_parts::OrdMode::DIRECT) {
        load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::DIRECT>>(values);
      } else {
        load.template operator()<&OrdColReader::PointOrds::valueAt<field_parts::OrdMode::PREDICTED>>(values);
      }
    } else {
      load.template operator()<&OrdColReader::ordAt>(ordinals);
    }
  }
  source.releaseCover();
  retrieval.finish(dictionary);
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

  auto source = retrieval.ordinalSource(postings, *info, rows.size());
  if (source.points) {
    retrieval::loadPointOrdinals(req, postings, *info, fieldType, rows, segDocs, single, multiple,
                                 present, mr, output, retrieval);
  } else {
    loadWholeOrdinals(postings, *info, fieldType, rows, segDocs, single, multiple,
                      present, mr, output, retrieval, source);
  }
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
