// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <exception>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/codec/OrdColumnFormat.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/search/RequestMemTracker.h"

namespace luxir {

class SearchRequest;
class IndexReader;
class segdoc;
struct StoredReq;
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
  struct BlockExtent {
    uint64_t start = 0; // Relative to the dictionary payload.
    uint64_t bytes = 0; // Zero means the offset pair was unreadable.
  };

  struct Miss {
    PostingsReader* reader;
    const DecodedFieldRecord* field;
    int32_t block;
    int32_t ordinal;
    Destination destination;
    BlockExtent extent;
  };

  class Frontier;
  struct StoredRun;
  struct StoredScratch;
  struct StoredState;
  struct OrdinalRun;
  struct OrdinalState;
  struct SparsePresence;
  struct NumericRun;
  struct NumericState;
  struct NumericArrays;
  struct DeleteNumeric { void operator()(NumericState* state) const noexcept; };

  SearchRequest& req;
  RequestMemResource scratch; // Charges lookup spills and reusable stored decode buffers.
  std::mutex mutex;
  std::pmr::vector<std::pmr::vector<Miss>> spills; // One entry per field/run that deferred lookups.
  std::unique_ptr<StoredState> stored; // Created on the first stored miss.
  std::unique_ptr<NumericState, DeleteNumeric> numeric; // Created on the first deferred numeric run.
  std::unique_ptr<OrdinalState> ordinals; // Created on the first ordinal miss.
  std::atomic<bool> deferred = false; // Lets a page whose lookups were all resident skip the lock.

  void resolveSpills();
  void resolveNumeric();
  struct RankedRow {
    uint32_t row, rank;
  };
  using RankedRows = std::pmr::vector<RankedRow>;
  struct SparseNumericInput {
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    std::span<const uint32_t> rows; // Output positions in segment doc order.
    std::span<const segdoc> docs;
    RankedRows& ranks; // Filled with present destinations and copied ranks.
  };
  bool readSparsePresenceWhole(ReadScopeAccess& pins, ReadPart part, const SparseNumericInput& input);
  size_t readSparsePresenceLocal(ReadPart part, ReadScopeAccess::ItemRead& item, const SparseNumericInput& input);
  void resolveSparsePresence(std::span<const SparseNumericInput> runs);
  struct ArrayOutput {
    std::shared_ptr<const void> state; // Owns the converter and response destinations.
    size_t elementBytes;
    void* (*allocate)(const void*, size_t);
    void (*write)(const void*, void*, size_t, int64_t);
    void (*publish)(const void*, uint32_t, const void*, size_t);
  };
  struct ArrayNumericInput {
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    std::span<const uint32_t> rows; // Output positions in segment doc order.
    std::span<const segdoc> docs;
    ArrayOutput output;
    RankedRows ranked; // Copied only for sparse membership.
  };
  void enqueueArrayNumeric(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                           std::span<const segdoc> docs, ArrayOutput output);
  void resolveArrayNumeric(std::span<ArrayNumericInput> runs);
  using NumericWriter = void (*)(const void*, uint32_t, int64_t);
  template<class Writer>
  static void writeNumeric(const void* state, uint32_t row, int64_t value) {
    (*static_cast<const Writer*>(state))(row, value);
  }
  size_t readSparseNumeric(const SparseNumericInput& input, const void* writer, NumericWriter write);
  size_t readNumericLocal(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                          std::span<const segdoc> docs, const void* writer, NumericWriter write);
  std::exception_ptr settle(Frontier& reads, Frontier* persistent = nullptr, bool retryPinLimit = false) const;
  void enqueueStored(StoredRun&& run);
  void enqueueOrdinal(OrdinalRun&& run);
  void resolveLimitedStored(std::pmr::vector<StoredRun>& runs, StoredScratch& buffers);
  void prepareStored(StoredRun& run, Frontier& reads, Frontier* persistent);
  bool consumeStored(StoredRun& run, const Frontier& reads, StoredScratch& buffers);
  void drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& stored,
             std::pmr::vector<OrdinalRun>& ordinals);
  static void writePoints(TermsEnum& terms, std::span<const Miss> points);

public:
  // One field/run on the loader's stack. Only its deferred destinations survive the loader.
  class Dictionary {
    friend class RetrievalBatch;
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    std::optional<ReadScopeAccess::ItemRead> cover; // The cover outlives the enum.
    ReadScopeAccess::ItemRead itemRead; // Its record outlives the enum's exact block.
    TermsEnum terms;
    ReadScopeAccess pins;
    bool entitled; // Checked once for this dictionary.
    field_parts::Slice blockData; // Dictionary payload used to locate the covering pin.
    field_parts::Slice offsetTable;
    ReadPart blockPart; // Typed parent range for individual block reads.
    ReadPart offsetPart; // Typed parent range for the table or a packed start pair.
    bool coldWholeDictionary; // A cold demand may fetch the payload and offsets together.
    bool wholeOffsets; // The full table fits the offset read policy.
    bool triedCover = false; // A declined warm probe stays declined for this run.
    bool triedOffsets = false; // The bounded table probe ran.
    uint32_t coverChunks; // Maximum physical chunk count for the run's input rows.
    const char* wholeBlocks = nullptr; // Dictionary payload borrowed from the cover or from durable pins.
    const char* offsetData = nullptr; // A null pointer represents a miss or a width-zero table.
    int32_t lastAttemptedBlock = -1; // Independent of the block still bound after a miss.
    BlockExtent attemptedExtent; // Validated location to carry across a payload miss.
    bool choseExact = false; // File support and request mode were determined once.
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
    void tryCover();
    void releaseCover() noexcept;
    void discardOnError() noexcept;
    void selectExact();
    const char* pinData(const ReadPart& part, uint64_t start, uint64_t bytes);
    const char* routeBlock(int32_t block, uint64_t firstBit);
    void bindDictionaryViews(ReadView blocks, ReadView offsets);
    bool seekBlock(int32_t ordinal);
    void seekCoveredBlock(int32_t ordinal, const char* blocks);

  public:
    Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
               const DecodedFieldRecord& field, size_t rows = 1);
    ~Dictionary();
    [[gnu::always_inline]] bool seekOrd(int32_t ordinal) try {
      if (terms.seekOrdInBoundBlock(ordinal)) return true;
      if (wholeBlocks) {
        seekCoveredBlock(ordinal, wholeBlocks);
        return true;
      }
      return seekBlock(ordinal);
    } catch (...) {
      discardOnError();
      throw;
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
  static bool cachedNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field);
  static bool cachedNumericArrays(PostingsReader& reader, const DecodedFieldRecord& field);
  template<class Writer>
  void loadNumericArrays(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                         std::span<const segdoc> docs, Writer writer) {
    checkCancelled();
    if (rows.empty()) return;
    auto state = std::allocate_shared<Writer>(std::pmr::polymorphic_allocator<Writer>(&scratch), std::move(writer));
    enqueueArrayNumeric(reader, field, rows, docs, {
        std::move(state), sizeof(typename Writer::Element),
        [](const void* s, size_t count) { return (void*)static_cast<const Writer*>(s)->allocate(count); },
        [](const void* s, void* data, size_t i, int64_t value) {
          static_cast<const Writer*>(s)->write((typename Writer::Element*)data, i, value);
        },
        [](const void* s, uint32_t row, const void* data, size_t count) {
          static_cast<const Writer*>(s)->publish(row, (const typename Writer::Element*)data, count);
        }});
  }
  static bool cachedSparseNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field);
  template<class Writer>
  void loadSparseNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                               std::span<const segdoc> docs, Writer writer) {
    RankedRows ranked(&scratch);
    auto pending = readSparseNumeric({reader, field, rows, docs, ranked}, &writer, writeNumeric<Writer>);
    if (pending < rows.size() || !ranked.empty()) {
      enqueueNumeric(reader, field, rows.subspan(pending), docs, numericOutput(std::move(writer)), std::move(ranked));
    }
  }
  struct NumericSource {
    std::optional<std::array<ReadView, 2>> whole; // Headroom views for the dense bulk loop.
    bool local = false; // Recording can fill a prefix before handing off to the coordinator.
  };
  NumericSource numericSource(PostingsReader& reader,
      const DecodedFieldRecord& field, std::span<const uint32_t> rows, std::span<const segdoc> docs);
  struct NumericOutput {
    std::shared_ptr<const void> state; // Owns the conversion and destination through batch completion.
    NumericWriter write;
  };
  template<class Writer>
  NumericOutput numericOutput(Writer writer) {
    auto state = std::allocate_shared<Writer>(std::pmr::polymorphic_allocator<Writer>(&scratch), std::move(writer));
    return {std::move(state), writeNumeric<Writer>};
  }
  void deferNumeric(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                    std::span<const segdoc> docs, NumericOutput output) {
    enqueueNumeric(reader, field, rows, docs, std::move(output), RankedRows(&scratch));
  }
  template<class Writer>
  void loadNumericPoints(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                         std::span<const segdoc> docs, bool local, Writer writer) {
    if (local) rows = rows.subspan(readNumericLocal(reader, field, rows, docs, &writer, writeNumeric<Writer>));
    if (!rows.empty()) deferNumeric(reader, field, rows, docs, numericOutput(std::move(writer)));
  }

private:
  void enqueueNumeric(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                      std::span<const segdoc> docs, NumericOutput output, RankedRows&& ranked);

public:
  class OrdinalSource {
    friend class RetrievalBatch;
    std::optional<ReadScopeAccess::ItemRead> cover; // A one-slot recording loan through this run's decode.

    void dropCover() noexcept;
    OrdinalSource(RetrievalBatch& batch, PostingsReader& reader, const DecodedFieldRecord& field, size_t rows);

  public:
    const char* whole = nullptr; // Values followed by records, protected through decode.
    bool points = false;
    ~OrdinalSource();
    void releaseCover() noexcept { if (cover) dropCover(); }
  };
  OrdinalSource ordinalSource(PostingsReader& reader, const DecodedFieldRecord& field, size_t rows);
  struct OrdinalOutput {
    std::span<std::string_view> single;
    std::span<api::ArrStr> multiple;
    uint8_t* present; // Optional presence bitmap for scalar output rows.
    std::pmr::memory_resource* memory;
    Destination::Writer writer; // Null selects IP conversion in deferred work.
    std::string_view source; // Stable schema name for deferred IP conversion.
  };
  class OrdinalMisses {
    friend class RetrievalBatch;
    struct Delete { void operator()(OrdinalRun* run) const noexcept; };
    std::unique_ptr<OrdinalRun, Delete> run; // Allocated on the first missing point.
  public:
    explicit operator bool() const noexcept { return run != nullptr; }
  };
  void deferOrdinalPoint(OrdinalMisses& misses, PostingsReader& reader, const DecodedFieldRecord& field,
                         int32_t doc, uint32_t row, const OrdColumnFormat::PredictedBlockInfo& prediction,
                         OrdinalOutput output);
  void deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                        std::span<const segdoc> segDocs, OrdinalOutput output);
  void finish(OrdinalMisses misses, bool knownPresent);
  void checkCancelled() const;
  ReadView readOrdinalMetadata(Dictionary& dictionary, field_parts::Slice metadata);
  void defer(Dictionary& dictionary, int32_t ord, Destination destination);
  void finish(Dictionary& dictionary);
  // Reads what the loaders deferred. A page whose lookups were all resident pays one load.
  void resolve() {
    if (numeric) resolveNumeric();
    if (deferred.load(std::memory_order_acquire)) resolveSpills();
  }
};

} // namespace luxir
