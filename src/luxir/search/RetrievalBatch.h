// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <memory>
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
class IndexReader;
class segdoc;
struct StoredReq;
struct NativeValueOutput;
struct IpValueOutput;
namespace api { struct ArrStr; }

class RetrievalBatch {
public:
  struct Destination {
    using Writer = std::string_view (*)(std::string_view, std::pmr::memory_resource&);
    std::string_view* slot;
    std::pmr::memory_resource* memory;
    Writer write;
    std::string_view source{}; // Stable schema name for a deferred IP conversion.
  };

private:
  struct Miss {
    PostingsReader* reader;
    const DecodedFieldRecord* field;
    int32_t block;
    int32_t ordinal;
    Destination destination;
  };

  class Frontier;
  struct StoredRun;
  struct StoredScratch;
  struct StoredState;
  struct OrdinalRun;
  struct OrdinalState;

  SearchRequest& req;
  RequestMemResource scratch; // Charges lookup spills and reusable stored decode buffers.
  std::mutex mutex;
  std::pmr::vector<std::pmr::vector<Miss>> spills; // One entry per field/run that deferred lookups.
  std::unique_ptr<StoredState> stored; // Created on the first stored miss.
  std::unique_ptr<OrdinalState> ordinals; // Created on the first ordinal miss.
  ReadScope bodyPins; // Short-lived pins for stored bodies and ordinal points.
  std::atomic<bool> deferred = false; // Lets a page whose lookups were all resident skip the lock.

  void resolveSpills();
  void settle(Frontier& reads, Frontier* persistent = nullptr) const;
  void enqueueStored(StoredRun&& run);
  void resolveLimitedStored(std::pmr::vector<StoredRun>& runs, StoredScratch& buffers);
  void prepareStored(StoredRun& run, Frontier& reads, Frontier* persistent);
  bool consumeStored(StoredRun& run, const Frontier& reads, StoredScratch& buffers);
  void drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& stored,
             std::pmr::vector<OrdinalRun>& ordinals);
  void checkCancelled() const;
  static void writePoints(TermsEnum& terms, std::span<const Miss> points);

public:
  // One field/run on the loader's stack. Only its deferred destinations survive the loader.
  class Dictionary {
    friend class RetrievalBatch;
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    TermsEnum terms;
    ReadScopeAccess pins;
    field_parts::Slice blockData; // Dictionary payload used to locate the covering pin.
    field_parts::Slice offsetTable;
    ReadPart blockPart; // Typed parent range for individual block reads.
    ReadPart offsetPart; // Typed parent range for the table or a packed start pair.
    bool wholeDictionary; // The request can pin the dictionary payload and offsets together.
    bool wholeOffsets; // The full table fits the offset read policy.
    ReadView wholeBlocks; // Resident dictionary payload when a whole read succeeds.
    const char* offsetData = nullptr; // A null pointer represents a miss or a width-zero table.
    int32_t lastBlock = -1; // Last attempted block. The enum keeps its bound interval across a miss.
    bool triedWhole = false; // Probe a whole dictionary or offsets table only once.
    std::pmr::vector<Miss> misses;

    struct PreloadedPart {
      ReadView resident;
      std::optional<size_t> slot;
      ReadView view(const Frontier& reads) const;
    };
    using Preload = std::array<PreloadedPart, 2>; // Dictionary blocks, then offsets.

    Preload preload(Frontier& reads);
    void bindPreload(const Preload& parts, const Frontier& reads);
    void retainPreload(Preload& parts);
    bool tryWholeDictionary();
    void bindWholeDictionary(ReadView blocks, ReadView offsets);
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
  ~RetrievalBatch();
  void loadStored(IndexReader& index, size_t segment, const DecodedFieldRecord& field,
                  std::span<const StoredReq> fields,
                  std::span<uint32_t> rows, std::span<const segdoc> segDocs,
                  std::pmr::memory_resource& output, uint64_t flags);
  void deferLimitedStored(IndexReader& index, size_t segment, const DecodedFieldRecord& field,
                          std::span<const StoredReq> fields, std::span<uint32_t> rows, std::span<const segdoc> segDocs,
                          std::pmr::memory_resource& output, uint64_t flags);
  struct OrdinalSource {
    const char* whole = nullptr; // Values followed by records, protected by the request.
    bool points = false;
  };
  OrdinalSource ordinalSource(PostingsReader& reader, const DecodedFieldRecord& field);
  template <typename Output>
  void loadOrdinalPoints(PostingsReader& reader, const DecodedFieldRecord& field, FieldType& type,
                         std::span<uint32_t> rows, std::span<const segdoc> segDocs,
                         std::span<std::string_view> single, std::span<api::ArrStr> multiple,
                         uint8_t* present, std::pmr::memory_resource& outputMemory, const Output& output);
  ReadView readOrdinalMetadata(Dictionary& dictionary, field_parts::Slice metadata);
  void defer(Dictionary& dictionary, int32_t ord, Destination destination);
  void finish(Dictionary& dictionary);
  // Reads what the loaders deferred. A page whose lookups were all resident pays one load.
  void resolve() {
    if (deferred.load(std::memory_order_acquire)) resolveSpills();
  }
};

} // namespace luxir
