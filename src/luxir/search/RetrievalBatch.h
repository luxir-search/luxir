// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/reader/TermsEnum.h"
#include "luxir/search/RequestMemTracker.h"
#include "luxir/store/ReadScopeAccess.h"

namespace luxir {

class SearchRequest;

class RetrievalBatch {
public:
  struct Destination {
    using Writer = std::string_view (*)(std::string_view, std::pmr::memory_resource&);
    std::string_view* slot;
    std::pmr::memory_resource* memory;
    Writer write;
  };

private:
  struct Miss {
    PostingsReader* reader;
    const DecodedFieldRecord* field;
    int32_t block;
    int32_t ordinal;
    Destination destination;
  };

  SearchRequest& req;
  RequestMemResource scratch; // Charges deferred lookups. Nothing is allocated until one misses.
  std::mutex mutex;
  std::pmr::vector<std::pmr::vector<Miss>> spills; // One entry per field/run that deferred lookups.
  std::atomic<bool> deferred = false; // Lets a page whose lookups were all resident skip the lock.

  void resolveSpills();
  void checkCancelled() const;
  static void decode(TermsEnum& terms, const TermsEnum::BlockPart& part, ReadView view,
                     std::span<const Miss> points);

public:
  // One field/run on the loader's stack. Only its deferred destinations survive the loader.
  class Dictionary {
    friend class RetrievalBatch;
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    TermsEnum terms;
    ReadScopeAccess pins;
    field_parts::Slice offsetTable;
    const field_parts::TermRun* routing = nullptr; // Independent of the decoder's current run.
    // A disengaged view missed or has not been probed. An engaged empty view is a width-zero table.
    std::optional<ReadView> offsets;
    int32_t lastBlock = -1; // Last attempted block. The enum keeps its bound interval across a miss.
    bool triedTable = false;
    std::pmr::vector<Miss> misses;

    bool seekBlock(int32_t ordinal);

  public:
    Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
               const DecodedFieldRecord& field);
    [[gnu::always_inline]] bool seekOrd(int32_t ordinal) {
      return terms.seekOrdInBoundBlock(ordinal) || seekBlock(ordinal);
    }
    std::string_view term() const { return (std::string_view)terms.term(); }
  };

  explicit RetrievalBatch(SearchRequest& req);
  ReadView readOrdinalMetadata(Dictionary& dictionary, field_parts::Slice metadata);
  void defer(Dictionary& dictionary, int32_t ord, Destination destination);
  void finish(Dictionary& dictionary);
  // Reads what the loaders deferred. A page whose lookups were all resident pays one load.
  void resolve() {
    if (deferred.load(std::memory_order_acquire)) resolveSpills();
  }
};

} // namespace luxir
