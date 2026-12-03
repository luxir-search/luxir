// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

// Column loaders for cached images. They stay out of EmitDocs.h so the direct loaders
// compile the same with or without them.
#include "EmitDocs.h"

namespace luxir {

// Keep array emission out of the scalar ID loader's inlining budget.
[[gnu::noinline]] static void loadCachedArrays(PostingsReader& postings, const DecodedFieldRecord& info,
    std::span<RowIndex> rows, std::span<api::ArrStr> multiple, std::pmr::memory_resource& mr,
    const char* whole, const auto& docs, auto&& readMetadata, auto&& write) {
  if (whole) {
    OrdColReader::getSingleValues(postings, info, docs, [&](size_t idx, int32_t, int32_t ord) {
      auto* slot = build::allocArray(multiple[rows[idx]].v, 1, mr);
      write(ord, *slot);
    }, readMetadata, whole);
  } else {
    OrdColReader::getValues(postings, info, docs, [&](size_t idx, int32_t doc, int32_t ord, int64_t valueIdx, int64_t count) {
      assert(doc == docs[idx] && ord > 0);
      auto& values = multiple[rows[idx]].v;
      if (valueIdx == 0) build::allocArray(values, count, mr);
      write(ord, const_cast<std::string_view*>(values.data())[valueIdx]);
    }, readMetadata);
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
  if (!column || !info->terms() ||
      (!postings.core().isCached(info->terms()->dictionaryBlocks()) &&
       !postings.core().isCached(column->values()))) {
    loadStrColForSegment(req, reader, info, fieldType, rows, segDocs, single, multiple, present, mr, output);
    return;
  }

  auto source = retrieval.ordinalSource(postings, *info);
  if (source.points) {
    retrieval.loadOrdinalPoints(postings, *info, fieldType, rows, segDocs, single, multiple, present, mr, output);
    return;
  }

  auto pool = MemPool::threadLocalPoolGuard();
  RetrievalBatch::Dictionary dictionary(retrieval, pool.pool(), postings, *info, rows.size());
  auto readMetadata = [&](field_parts::Slice metadata) {
    // The metadata wave can carry dictionary reads for dense PREDICTED columns.
    return retrieval.readOrdinalMetadata(dictionary, metadata);
  };
  auto writer = +[](std::string_view term, std::pmr::memory_resource& memory) {
    if constexpr (std::is_same_v<Output, NativeValueOutput>) {
      return outputTerm(term, memory, NativeValueOutput());
    } else {
      static_assert(std::is_same_v<Output, IpValueOutput>);
      return outputTerm(term, memory, IpValueOutput(ValueOutputContext{{}, memory}));
    }
  };
  auto docs = rows | std::views::transform([&](RowIndex row) { return segDocs[row].docId(); });
  auto write = [&](int32_t ord, std::string_view& slot) {
    if (dictionary.seekOrd(ord - 1)) [[likely]] {
      slot = outputTerm(dictionary.term(), mr, output);
    } else {
      retrieval.defer(dictionary, ord - 1, {&slot, &mr, writer});
    }
  };
  if (fieldType.multiValued()) {
    loadCachedArrays(postings, *info, rows, multiple, mr, source.whole, docs, readMetadata, write);
  } else {
    OrdColReader::getSingleValues(postings, *info, docs, [&](size_t idx, int32_t doc, int32_t ord) {
      assert(doc == docs[idx] && ord > 0);
      write(ord, single[rows[idx]]);
      if (present) present[rows[idx]] = 1;
    }, readMetadata, source.whole);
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
