// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <atomic>
#include <exception>
#include <list>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <optional>
#include <span>
#include <string_view>
#include <vector>

#include "luxir/reader/OrdColReader.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/store/ReadScopeAccess.h"
#include "luxir/search/RequestMemTracker.h"

namespace luxir {

class SearchRequest;
class IndexReader;
class segdoc;
struct StoredReq;
namespace api { struct ArrStr; }
namespace test { struct RetrievalFrontierTest; }

class RetrievalBatch {
public:
  struct Destination {
    using Writer = std::string_view (*)(std::string_view, std::pmr::memory_resource&);
    std::string_view* slot;
    std::pmr::memory_resource* memory;
    Writer write;
    std::string_view source{}; // Stable schema name for a deferred IP conversion.

    std::string_view convert(std::string_view term) const;
  };

private:
  friend struct test::RetrievalFrontierTest;
  using BlockExtent = TermsEnum::BlockExtent;

  struct TermKey {
    PostingsReader* reader;
    const DecodedFieldRecord* field;
    int32_t block;
    int32_t ordinal;
    Destination destination;
  };

  struct Miss : TermKey {
    BlockExtent extent;

    Miss(PostingsReader* reader, const DecodedFieldRecord* field, int32_t block, int32_t ordinal,
         Destination destination, BlockExtent extent)
        : TermKey{reader, field, block, ordinal, destination}, extent(extent) {}
  };

  class Frontier;
  struct OrdinalArrayRun;
  struct OrdinalArrayState;
  class OrdinalArrayTile;
  class ArrayReadBudget;
  using OrdinalArrayRuns = std::pmr::list<OrdinalArrayRun>;
  struct DeleteOrdinalArrays { void operator()(OrdinalArrayState* state) const noexcept; };
  void enqueueOrdinalArrays(OrdinalArrayRun&& run);
  template<class Item, class Range, class Consume, class Split, class Probe = std::nullptr_t>
  void readArrayStage(std::span<const Item> items, const Range& range, const Consume& consume, const Split& split,
                      const Probe& probe = {});
  void resolveArrayEnds(OrdinalArrayRuns& arrays);
  template<class Prepare, class Consume>
  std::exception_ptr readAttempt(ReadScope& scope, bool retryPinLimit, const Prepare& prepare, const Consume& consume);
  struct StoredRun;
  struct StoredScratch;
  struct StoredState;
  struct OrdinalRun;
  void resolveFiniteOrdinals(std::pmr::vector<OrdinalRun>& points, OrdinalArrayTile& tile,
                             std::pmr::vector<Miss>& misses);
  struct OrdinalState;
  struct OrdinalPreload;
  struct SparsePresence;
  struct NumericRun;
  struct NumericState;
  struct NumericArrays;
  struct NumericArrayPlan;
  struct NumericArrayLocal;
  struct ValueIntervals;
  struct DeleteNumeric { void operator()(NumericState* state) const noexcept; };

  SearchRequest& req;
  RequestMemResource scratch; // Charges lookup spills and reusable stored decode buffers.
  std::mutex mutex;
  std::pmr::vector<std::pmr::vector<Miss>> spills; // One entry per field/run that deferred lookups.
  std::unique_ptr<StoredState> stored; // Created on the first stored miss.
  std::unique_ptr<NumericState, DeleteNumeric> numeric; // Created on the first deferred numeric run.
  std::unique_ptr<OrdinalArrayState, DeleteOrdinalArrays> ordinalArrays; // Allocated on the first array handoff.
  std::unique_ptr<OrdinalState> ordinals; // Created on the first ordinal miss.
  std::atomic<bool> deferred = false; // Lets a page whose lookups were all resident skip the lock.

  void resolveSpills();
  void resolveNumeric();
public:
  struct RankedRow {
    uint32_t row;
    uint32_t index; // Present-doc rank, or the doc ID when the column is doc-addressed.
  };
  using RankedRows = std::pmr::vector<RankedRow>;
private:
  struct PresenceInput {
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    std::span<const uint32_t> rows; // Output positions in segment doc order.
    std::span<const segdoc> docs;
    RankedRows& ranks; // Filled with present destinations and copied ranks.
  };
  bool readSparsePresenceWhole(ReadScopeAccess& pins, ReadPart part, const PresenceInput& input);
  size_t readSparsePresenceLocal(ReadPart part, ReadScopeAccess::ItemRead& item, const PresenceInput& input);
  void resolveSparsePresence(std::span<const PresenceInput> runs, bool bounded = false);
  struct ArrayOutput {
    std::shared_ptr<const void> state; // Owns the converter and response destinations.
    size_t elementBytes;
    void* (*allocate)(const void*, size_t);
    void (*write)(const void*, void*, size_t, std::span<const int64_t>);
    void (*publish)(const void*, uint32_t, const void*, size_t);
  };
  struct ValueInterval {
    uint64_t firstOccurrence, pastOccurrence; // Destinations in sorted input order.
    uint32_t docRank;
    uint64_t begin = 0, end = 0; // Checked positions in the selected value stream.
  };
  struct IntervalInput {
    PostingsReader& reader;
    const DecodedFieldRecord& field;
    std::span<const uint32_t> rows; // Unclassified output positions for sparse runs.
    std::span<const segdoc> docs;
    RankedRows ranked; // Copied only for sparse membership.
    std::pmr::vector<ValueInterval> intervals;
    bool intervalsReady = false; // Ends can legally be zero.
    uint64_t filledInterval = 0;
    uint64_t filledThrough = 0; // First unfilled value rank, possibly inside a row.
  };
  struct ArrayNumericInput : IntervalInput {
    ArrayOutput output;
    std::pmr::vector<void*> destinations; // Private until the entire run has decoded.
  };
  void enqueueArrayNumeric(ArrayNumericInput&& input);
  void resolveArrayNumeric(std::span<ArrayNumericInput> runs);
  using NumericWriter = void (*)(const void*, uint32_t, int64_t);
  template<class Writer>
  static void writeNumeric(const void* state, uint32_t row, int64_t value) {
    (*static_cast<const Writer*>(state))(row, value);
  }
  size_t readSparseNumeric(const PresenceInput& input, const void* writer, NumericWriter write);
  size_t readNumericLocal(PostingsReader& reader, const DecodedFieldRecord& field, std::span<const uint32_t> rows,
                          std::span<const segdoc> docs, const void* writer, NumericWriter write);
  std::exception_ptr settle(std::span<Frontier* const> frontiers, bool retryPinLimit = false) const;
  std::exception_ptr settle(Frontier& reads, Frontier* persistent = nullptr, bool retryPinLimit = false) const {
    const std::array frontiers{&reads, persistent};
    return settle(frontiers, retryPinLimit);
  }
  void enqueueStored(StoredRun&& run);
  void enqueueOrdinal(OrdinalRun&& run);
  void resolveLimitedStored(std::pmr::vector<StoredRun>& runs, StoredScratch& buffers);
  void prepareStored(StoredRun& run, Frontier& reads, Frontier* persistent);
  bool consumeStored(StoredRun& run, const Frontier& reads, StoredScratch& buffers);
  void drain(std::pmr::vector<Miss>& misses, std::pmr::vector<StoredRun>& stored,
             std::pmr::vector<OrdinalRun>& ordinals, OrdinalArrayRuns& arrays);
  void writePoints(TermsEnum& terms, std::span<const Miss> points, std::span<const TermKey> array = {});

public:
  // One field/run on the loader's stack. Only its deferred destinations survive the loader.
  class Dictionary {
    friend class RetrievalBatch;
    friend struct OrdinalArrayRun;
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
    std::optional<ReadScopeAccess::ScopedPin> offsetPin; // Ordinary fallback for the bounded offset table.
    struct BlockPins {
      ReadScopeAccess::ScopedPin slots[2];
      unsigned current = 0;
    };
    std::optional<BlockPins> blockPins; // Cold fallback retains the current block across a miss.

    void tryCover();
    void releaseCover() noexcept;
    void selectExact();
    BlockExtent routeBlock(int32_t block, uint64_t firstBit);
    const char* pinBlock(uint64_t start, uint64_t bytes);
    void bindDictionaryViews(ReadView blocks, ReadView offsets);
    bool seekBlock(int32_t ordinal);

  public:
    Dictionary(RetrievalBatch& batch, MemPool& pool, PostingsReader& reader,
               const DecodedFieldRecord& field, size_t rows = 1);
    ~Dictionary();
    [[gnu::always_inline]] bool seekOrd(int32_t ordinal) try {
      if (terms.seekOrdInBoundBlock(ordinal)) return true;
      if (wholeBlocks) {
        terms.bindCoveredBlock(ordinal, wholeBlocks, offsetData);
        return true;
      }
      return seekBlock(ordinal);
    } catch (...) {
      terms.discardBlock();
      releaseCover();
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
                         std::span<const segdoc> docs, Writer writer);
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

    OrdinalSource(RetrievalBatch& batch, PostingsReader& reader, const DecodedFieldRecord& field, size_t rows);

  public:
    const char* whole = nullptr; // Values followed by records, protected through decode.
    ~OrdinalSource();
    void releaseCover() noexcept { whole = nullptr; cover.reset(); }
  };
  OrdinalSource ordinalSource(PostingsReader& reader, const DecodedFieldRecord& field, size_t rows) {
    return OrdinalSource(*this, reader, field, rows);
  }
  struct OrdinalOutput {
    std::span<std::string_view> single;
    std::span<api::ArrStr> multiple;
    uint8_t* present; // Optional presence bitmap for scalar output rows.
    std::pmr::memory_resource* memory;
    Destination::Writer writer; // Null selects IP conversion in deferred work.
    std::string_view source; // Stable schema name for deferred IP conversion.
  };
  void loadOrdinalArrays(PostingsReader& reader, const DecodedFieldRecord& field,
                        std::span<const uint32_t> rows, std::span<const segdoc> docs, OrdinalOutput output,
                        bool deferredOnly = false);
  struct OrdinalPresence {
    RankedRows ranked;
    size_t consumed; // First unclassified position in the row permutation.
  };
  OrdinalPresence ordinalPresence(PostingsReader& reader, const DecodedFieldRecord& field,
                                 std::span<const uint32_t> rows, std::span<const segdoc> docs);
  void deferOrdinalPresence(PostingsReader& reader, const DecodedFieldRecord& field,
                            std::span<const uint32_t> rows, std::span<const segdoc> docs,
                            OrdinalOutput output, RankedRows&& ranked);
  class OrdinalMisses {
    friend class RetrievalBatch;
    struct Delete { void operator()(OrdinalRun* run) const noexcept; };
    std::unique_ptr<OrdinalRun, Delete> run; // Allocated on the first missing point.
  public:
    explicit operator bool() const noexcept { return run != nullptr; }
  };
  void deferOrdinalPoint(OrdinalMisses& misses, PostingsReader& reader, const DecodedFieldRecord& field,
                         uint32_t index, uint32_t row, const std::optional<OrdColReader::Points::CheckedBlock>& prediction,
                         OrdinalOutput output, bool needsRecord);
  void deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field,
                        std::span<const uint32_t> rows, std::span<const segdoc> segDocs,
                        OrdinalOutput output);
  void deferOrdinalRows(PostingsReader& reader, const DecodedFieldRecord& field, RankedRows&& rows,
                        OrdinalOutput output);
  void finish(OrdinalMisses misses, bool knownPresent);
  bool cancellable() const;
  void checkCancelled() const;
private:
  Miss missingTerm(Dictionary& dictionary, int32_t ordinal, Destination destination);

public:
  void defer(Dictionary& dictionary, int32_t ord, Destination destination);
  void finish(Dictionary& dictionary);
  // Reads what the loaders deferred. A page whose lookups were all resident pays one load.
  void resolve() {
    if (numeric) resolveNumeric();
    if (deferred.load(std::memory_order_acquire)) resolveSpills();
    checkCancelled();
  }
};

} // namespace luxir
