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
inline RetrievalBatch::OrdinalOutput ordinalDestination(FieldType& fieldType, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& memory) {
  return {single, multiple, present, &memory, ordinalWriter<Output>(),
          std::is_same_v<Output, IpValueOutput> ? fieldType.name() : std::string_view()};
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

template<bool Multiple, auto Read, bool Positive, bool Poll, class Output, class Miss>
[[gnu::always_inline]] inline bool scatterOrdinalRows(auto& ordinals, const Miss& miss, FieldType& fieldType,
    auto&& rows, std::span<std::string_view> single, std::span<api::ArrStr> multiple, uint8_t* present,
    std::pmr::memory_resource& mr, const Output& output, RetrievalBatch& retrieval,
    RetrievalBatch::Dictionary& dictionary) {
  constexpr bool point = !std::is_same_v<Miss, std::nullptr_t>;
  bool knownPresent = false;
  uint32_t pos = 0;
  for (auto [row, index] : rows) {
    if constexpr (Poll) if (!(pos++ & 127)) retrieval.checkCancelled();
    int32_t ord = (ordinals.*Read)(index);
    if constexpr (point) {
      if (ord <= 0) [[unlikely]] {
        if (ord) miss(index, row);
        continue;
      }
      knownPresent = true;
    } else if constexpr (!Positive) {
      if (!ord) continue;
    }
    auto& slot = ordinalSlot<Multiple>(row, single, multiple, mr);
    writeOrdinal(retrieval, dictionary, ord, slot, mr, output, [&] { return fieldType.name(); });
    if constexpr (!Multiple) if (present) present[row] = 1;
  }
  return knownPresent;
}

template<bool Multiple, auto Read, bool Positive>
[[gnu::noinline]] bool pollOrdinalRows(auto&&... args) {
  return scatterOrdinalRows<Multiple, Read, Positive, true>(args...);
}

template<bool Multiple, auto Read, bool Positive = false>
[[gnu::always_inline]] inline bool loadOrdinalRows(auto& ordinals, const auto& miss, FieldType& fieldType,
    auto&& rows, std::span<std::string_view> single, std::span<api::ArrStr> multiple, uint8_t* present,
    std::pmr::memory_resource& mr, const auto& output, RetrievalBatch& retrieval, RetrievalBatch::Dictionary& dictionary) {
  if (rows.size() > 128 && retrieval.cancellable()) [[unlikely]] {
    return pollOrdinalRows<Multiple, Read, Positive>(ordinals, miss, fieldType, rows, single, multiple, present,
                                                     mr, output, retrieval, dictionary);
  }
  return scatterOrdinalRows<Multiple, Read, Positive, false>(ordinals, miss, fieldType, rows, single, multiple,
                                                              present, mr, output, retrieval, dictionary);
}

struct OrdinalRow {
  uint32_t row;
  int32_t index;
};

inline auto docOrdinalRows(std::span<const uint32_t> rows, std::span<const segdoc> docs) {
  return rows | std::views::transform([docs](auto row) { return OrdinalRow{row, docs[row].docId()}; });
}

template<class Output>
void loadRankedPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& info,
    FieldType& fieldType, RetrievalBatch::RankedRows&& rows, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval);

template<class Output>
void loadPointOrdinals(SearchRequest& req, PostingsReader& postings, const DecodedFieldRecord& info,
    FieldType& fieldType, std::span<uint32_t> rows, std::span<const segdoc> segDocs, std::span<std::string_view> single,
    std::span<api::ArrStr> multiple, uint8_t* present, std::pmr::memory_resource& mr,
    const Output& output, RetrievalBatch& retrieval);

} // namespace luxir::retrieval
