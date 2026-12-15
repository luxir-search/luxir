// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "Collector.h"
#include "RetrievalBatch.h"
#include "ValueOutput.h"

namespace luxir::retrieval {

template<bool Multiple>
[[gnu::always_inline]] inline std::string_view& ordinalSlot(uint32_t row, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, std::pmr::memory_resource& memory) {
  if constexpr (Multiple) {
    return *api::build::allocArray(multiple[row].v, 1, memory);
  } else {
    return single[row];
  }
}

template<class Output>
constexpr RetrievalBatch::Destination::Writer ordinalWriter() {
  if constexpr (std::is_same_v<Output, NativeValueOutput>) {
    return +[](std::string_view term, std::pmr::memory_resource& memory) {
      return outputTerm(term, memory, NativeValueOutput());
    };
  } else {
    static_assert(std::is_same_v<Output, IpValueOutput>);
    return nullptr;
  }
}

template<class Output>
[[gnu::always_inline]] inline void writeOrdinal(RetrievalBatch& batch, RetrievalBatch::Dictionary& dict,
    int32_t ord, std::string_view& slot, std::pmr::memory_resource& memory, const Output& output,
    auto&& schemaSource) {
  if (dict.seekOrd(ord - 1)) [[likely]] {
    slot = outputTerm(dict.term(), memory, output);
  } else {
    if constexpr (std::is_same_v<Output, NativeValueOutput>) {
      batch.defer(dict, ord - 1, {&slot, &memory, ordinalWriter<Output>()});
    } else {
      batch.defer(dict, ord - 1, {&slot, &memory, nullptr, schemaSource()});
    }
  }
}

template<bool Multiple, auto Read, class Output, class Miss>
[[gnu::always_inline]] inline bool loadOrdinalRows(auto& ordinals, const Miss& miss, FieldType& fieldType,
    std::span<uint32_t> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval, RetrievalBatch::Dictionary& dictionary) {
  using Ordinals = std::remove_cvref_t<decltype(ordinals)>;
  constexpr bool point = !std::is_same_v<Miss, std::nullptr_t>;
  bool knownPresent = false;
  for (auto row : rows) {
    int32_t doc = segDocs[row].docId();
    int32_t ord = (ordinals.*Read)(doc);
    if constexpr (point) {
      if (ord == 0 || ord == Ordinals::MISS) [[unlikely]] {
        if (ord) miss(doc, row);
        continue;
      }
      knownPresent = true;
    } else if (!ord) {
      continue;
    }
    auto& slot = ordinalSlot<Multiple>(row, single, multiple, mr);
    writeOrdinal(retrieval, dictionary, ord, slot, mr, output, [&] { return fieldType.name(); });
    if constexpr (!Multiple) if (present) present[row] = 1;
  }
  return knownPresent;
}

template<class Output>
void loadPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& info,
    FieldType& fieldType, std::span<uint32_t> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval);

} // namespace luxir::retrieval
