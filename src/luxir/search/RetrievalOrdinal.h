// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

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

} // namespace luxir::retrieval
