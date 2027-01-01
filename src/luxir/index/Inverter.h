// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <atomic>
#include <exception>
#include <limits>
#include <boost/unordered/unordered_flat_map.hpp>
#include "luxir/util/MemPool.h"
#include "luxir/util/geo.h"
#include "luxir/util/ProcessAllocator.h"
#include "luxir/schema/Schema.h"
#include "IndexRamBudget.h"
#include "PostingsWriter.h"
#include "SourceWriter.h"
#include "StoredFieldsWriter.h"

// so IndexHandler can consume protobuf types
#include "SortedDeletes.h"
#include "luxir/api/luxir_types.hpp"

namespace luxir {

// The indexing path reads field values straight out of the inbound UpdateRequest
// bytes, which are kept alive for the duration of (synchronous) indexing, so the
// indexing Val is a non-owning view (string_t = std::string_view, arrays = spans).
// Handlers take a `const IndexVal&` and dispatch on its `kind` std::variant.
using IndexVal = luxir::api::Val;


class CommitInfo;
class NestedState;

class Inverter {
private:
  int currDoc = -1;  // the current document being indexed
  SpaceOrdinal inputSpace = SpaceOrdinal::ROOT;
  int32_t maxChildRows = 0;
  std::vector<int> deleted; // use a docstream for this?
  std::exception_ptr failure_;

public:
  MemPool pool{&indexingArena()};

private:
  friend class NestedState;
  std::unique_ptr<NestedState> nested;

public:

  // Running total of RAM held OUTSIDE `pool` (heap hash tables, IdHandler's idPool,
  // string column RAMFiles). Handlers that hold such memory bump this via
  // IndexHandler::accountExtraRam at their allocation sites, so memSize()
  // never walks the index handlers.
  size_t extraRamBytes = 0;
  void addExtraRam(int64_t delta) { extraRamBytes = (size_t)((int64_t)extraRamBytes + delta); }

  // Staging updates the reservation as buffers grow and are released.
  // IndexWriter resyncs the rest at batch release. The guard is owned by the
  // indexing task, then IndexWriter while idle, then the flush task.
  IndexRamBudget::Guard ramGuard;
  std::atomic<int64_t> stagedRamBytes = 0;

  // Having a handle to the postings writer means that we can start flushing whenever we want or
  // even directly write certain dense columns without uninverting first.
  // For now, we'll directly contain it, but in the future we may want to pass it in.
  PostingsWriter postingsWriter;

  const std::shared_ptr<Schema> schema;
  std::function<bool(std::string_view)> existingField;

  using StoredDictionaryProvider = std::function<std::shared_ptr<const StoredCompressionDictionary>(
      std::string_view, const StoredChunkFormat&)>;
  StoredDictionaryProvider storedDictionaryProvider;
  // The numbering that the segments of the collection share, by space path and resource.
  std::function<std::shared_ptr<StoredFieldIds>(std::string_view, std::string_view)> storedFieldIds;

  // Fixed by ProtoUpdateMessage for the duration of one update so every NOW
  // in every document/value resolves identically. Direct test indexing leaves
  // this unset and DATE coercion captures the clock at the call site.
  CoerceContext coerceContext;

  // If the flush of this inverter is part of a commit, then this will point to the CommitInfo
  // It is set asynchronously and consumed by the IndexWriter and is not used by the Inverter itself.
  CommitInfo* commitInfo = nullptr;

  // Unversioned direct indexing starts at zero; acquisitions replace empty runs.
  VersionRunBuilder versionRuns;

  // High-water mark of transient flush memory charged to ramGuard.
  size_t flushWorkspaceBytes = 0;

  // The lowest and highest update numbers for this inverter, including deletes.
  // Should be updated by calls to updateVersions() after obtaining the inverter.
  // minVersion starts at the max sentinel ("no updates seen yet") so the first
  // updateVersions() call adopts the real minimum; obtainInverter() always calls
  // it before the inverter is used or flushed, so the sentinel never reaches a
  // consumer. A version of 0 (the obtainInverter default / unversioned) is the
  // absorbing element of min and sticks, keeping the inverter an always-candidate
  // for commits and deletes.
  uint64_t currVersion = 0;
  uint64_t minVersion = std::numeric_limits<uint64_t>::max();
  uint64_t maxVersion = 0;
  // Published at release under indexMutex; never inspect a busy builder.
  uint64_t minDocVersion = UINT64_MAX;
  int32_t acquisitionMaxDoc = 0;
  // The version of the last request split across several inverters at once,
  // 0 if none. A failed flush of such a request's inverter cannot be confined
  // to that request: its other inverters may already be installed.
  uint64_t splitVersion = 0;

  // When true, indexing an id field will automatically queue a delete for previous
  // versions. Set before indexing docs.
  bool overwrite = false;

  // Populated by IdHandler::flush() with sorted delete lists.
  std::unique_ptr<SortedDeletes> sortedDeletes;

  // Populated after flush() if there were deleted documents
  uint64_t liveGen = 0;
  int32_t liveDocs = 0;
  // Size of the live docs file written for liveGen; 0 when there is none.
  uint64_t liveDocsBytes = 0;

  // Allocates sequence numbers for source files ("v<seq>.<epoch>"): the
  // IndexWriter's durable counter. Required before a segment with sources flushes.
  std::atomic<uint64_t>* sourceSeq = nullptr;

  // The generation of the source map written by flush(), 0 if the segment has none.
  uint64_t sourceGen = 0;

  // Keeps the document being indexed as submitted, when the pinned schema keeps
  // sources. `flags` are source::kFlag* bits. Call once per started document,
  // after startDoc(); a document that never calls it gets a placeholder.
  // Throws if the call would put the record anywhere but at the document's ID.
  void addSource(std::string_view id, std::string_view body, uint64_t version, uint8_t flags);

  Inverter(luxir::Directory& dir, uint64_t segId, uint64_t creatorEpoch,
           const std::function<std::shared_ptr<Schema>()>& schemaProvider = {},
           IndexRamBudget* ramBudget = nullptr, StoredDictionaryProvider dictionaryProvider = {});

  Inverter(luxir::Directory& dir, uint64_t segId, uint64_t creatorEpoch, std::shared_ptr<Schema> schema,
           IndexRamBudget* ramBudget = nullptr, StoredDictionaryProvider dictionaryProvider = {});
  ~Inverter();

  PostingsWriter& getPostingsWriter() { return postingsWriter; }

  std::optional<IndexRamBudget::Guard> tryReserveFlushWorkspace(int64_t bytes) const {
    return ramGuard.tryAcquireAdditional(bytes);
  }

  // Charges transient flush memory a handler holds at once (sort scratch,
  // uninverted ords, point buffers) to the draining reservation. Handlers
  // flush one at a time and the reservation is held until the inverter is
  // destroyed, so it grows to the largest such peak, never shrinking per field.
  void noteFlushWorkspace(size_t bytes) {
    if (bytes <= flushWorkspaceBytes) return;
    if (ramGuard) ramGuard.adjustSize((int64_t)(bytes - flushWorkspaceBytes));
    flushWorkspaceBytes = bytes;
  }

  // An exception that escapes request processing makes this append-only
  // segment unsafe to reuse. The flush pipeline consumes the failed inverter
  // to preserve commit accounting, but never publishes it.
  void fail(std::exception_ptr failure) noexcept { failure_ = std::move(failure); }
  bool failed() const noexcept { return failure_ != nullptr; }
  const std::exception_ptr& failure() const noexcept { return failure_; }

  // for segmentVersions, adds, and deletes to be versioned correctly, this should be called after
  // obtaining the inverter
  void updateVersions(uint64_t version) {
    versionRuns.add((uint32_t)getMaxDoc(), version);
    minVersion = std::min(minVersion, version);
    maxVersion = std::max(maxVersion, version);
    currVersion = version;
  }

  bool hasDeletions() {
    return sortedDeletes != nullptr;
  }

  // Record an explicit delete-by-id. Routes through IdHandler's delete hash
  // so all deletes end up as sorted lists after flush.
  void deleteId(std::string_view id, uint64_t version);
  // Indexes an engine-generated id for the current document. Generated ids are
  // new by construction, so no older document is looked up or replaced.
  void indexGeneratedId(std::string_view id);
  size_t retainedDeleteBytes() const;
  size_t deleteCount() const;

  /// This is what clients should call to index the fields of a document.
  class IndexHandler {
    protected:
    friend Inverter;

    PackedTerm fieldName;
    std::shared_ptr<FieldType> fieldType;
    const SpaceOrdinal space;

    IndexHandler(IndexHandler& other) = delete; // let's not move any of these
  public:
    IndexHandler(PackedTerm fieldName, const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space)
    : fieldName(fieldName), fieldType(fieldType), space(space) {
    }
    virtual ~IndexHandler() = default;

    auto operator<=>(const IndexHandler& other) const {
      return this->fieldName <=> other.fieldName;
    }

    auto operator<=>(std::string_view sv) const {
      return this->fieldName <=> sv;
    }

    auto operator<=>(const PackedTerm& fname) const {
      return this->fieldName <=> fname;
    }

    auto operator==(std::string_view sv) const {
      return this->fieldName == sv;
    }

    auto operator==(const PackedTerm& fname) const {
      return this->fieldName == fname;
    }

    // index() implementations should validate a value before mutating any stream
    // state: ordinary value errors are recovered by marking the doc deleted, so
    // streams must stay appendable for subsequent docs. FileIOException and
    // bad_alloc abort the entire segment because a value may be partially appended.
    // Data already appended for an ordinary failed doc is fine (the doc is dead).
    // Cross-doc constraints learned from values (e.g. vector dims) must only be
    // committed once a value is actually appended, so a failed doc does not
    // constrain later docs; see VectorHandler.
    virtual void index(Inverter& inverter, std::string_view val) {
      unused(inverter, val);
      unsupportedValue("string");
    }
    // handles an array of strings without creating a new list. non_owning hpp arrays
    // are span<const string_view>, so this takes a const span.
    virtual void index(Inverter& inverter, std::span<const std::string_view> vals) {
      unused(inverter,vals);
      unsupportedValue("string array");
    }
    virtual void index(Inverter& inverter, int64_t val) {
      unused(inverter, val);
      unsupportedValue("integer");
    }
    virtual void index(Inverter& inverter, std::span<const int64_t> vals) {
      unused(inverter, vals);
      unsupportedValue("integer array");
    }
    virtual void index(Inverter& inverter, double latitude, double longitude) {
      unused(inverter, latitude, longitude);
      unsupportedValue("typed geo point");
    }
    virtual void index(Inverter& inverter, std::span<const GeoPoint> points) {
      unused(inverter, points);
      unsupportedValue("typed geo point array");
    }
    // One value as analyzed tokens with their positions (non-decreasing,
    // >= 0), for a plugin field type's text output.
    virtual void indexTokens(Inverter& inverter, std::span<const std::string_view> terms,
                             std::span<const int32_t> positions) {
      unused(inverter, terms, positions);
      unsupportedValue("token");
    }

    virtual void index(Inverter& inverter, const IndexVal& val) {
      if (std::holds_alternative<std::string_view>(val.kind)) {
        index(inverter, std::get<std::string_view>(val.kind));
      } else if (std::holds_alternative<luxir::api::ArrStr>(val.kind)) {
        const auto& arr = std::get<luxir::api::ArrStr>(val.kind).v;
        index(inverter, std::span<const std::string_view>(arr.data(), arr.size()));
      } else if (!std::holds_alternative<std::monostate>(val.kind)
                 && !std::holds_alternative<google::protobuf::NullValue>(val.kind)) {
        unsupportedValue("input");
      }
    }

    [[noreturn]] void unsupportedValue(std::string_view kind) const {
      throw DocumentError(fmt::format("field '{}': unsupported {} value",
          std::string_view(fieldName), kind));
    }

    // End the indexing phase before any field starts flushing. Handlers that
    // stream large values directly to segment files use this hook to publish
    // their slice and return the checked-out stream to PostingsWriter.
    virtual void finishIndexing(Inverter& inverter) {
      unused(inverter);
    }

    virtual void flush(Inverter &inverter) = 0;

    // Text handlers of a stored field record position checkpoints per
    // document; the field's input handler stores them beside its value.
    virtual void recordCheckpoints() {}
    virtual void storeCheckpoints(Inverter& inverter, StoredFieldsWriter& writer) {
      unused(inverter, writer);
    }

    // Extra (non-pool) RAM accounting. A handler that holds memory outside the
    // inverter's pool tracks its current such size and calls accountExtraRam once
    // per index() with the new total; the delta since the last call is folded into
    // inverter.extraRamBytes. Grows monotonically during indexing (tables rehash up,
    // pools/RAMFiles grow); the signed delta also lets a flush that frees memory
    // decrement correctly. A flushed inverter is destroyed, and an idle inverter
    // reused across messages keeps accumulating, so the baseline is never reset.
    size_t lastExtraBytes_ = 0;
    void accountExtraRam(Inverter& inverter, size_t nowBytes) {
      inverter.addExtraRam((int64_t)nowBytes - (int64_t)lastExtraBytes_);
      lastExtraBytes_ = nowBytes;
    }

    // TermValHash::destructiveSort, with any scratch beyond the table charged
    // as flush workspace.
    template <class Hash>
    static auto sortForFlush(Inverter& inverter, Hash& hash) {
      inverter.noteFlushWorkspace(hash.sortScratchBytes());
      return hash.destructiveSort();
    }

    friend std::ostream& operator<<(std::ostream &out, const IndexHandler &sf) {
      return out << "{IndexHandler field:" << sf.fieldName << "}";
    }
  };



  // Logical input only. Physical handlers are owned exclusively by indexHandlers;
  // a dispatcher never finishes or flushes them.
  class InputHandler {
    friend Inverter;
    // A physical destination for one logical input.
    struct Branch {
      std::string label;
      IndexHandler* handler;
    };
    PackedTerm fieldName;
    std::shared_ptr<FieldType> fieldType;
    SpaceOrdinal space;  // Row space of the input, including stored-only inputs.
    LogicalField::Shape shape;
    bool multi;
    StoredFieldsWriter* writer;
    // Stored values come from the document's source when it holds them (see
    // FieldType::storedCopy_); the writer lists the field as source-backed.
    bool sourceBacked = false;
    std::vector<Branch> branches;
    std::vector<GeoPoint> geoPoints;
    size_t geoScratchBytes = 0;
    // The document that last claimed this field, and the slot it claimed (see claim).
    int32_t claimedDoc = -1;
    uint32_t claimedSlot = 0;

    void store(Inverter& inverter, const IndexVal& val);
    void checkShape(const IndexVal& val) const;
    void indexPoints(Inverter& inverter, std::span<const GeoPoint> points);
    void indexFlattened(Inverter& inverter, const IndexVal& val, const FlattenedFieldType& type);

    template<typename F>
    void forEachBranch(F&& index) {
      for (const auto& branch : branches) {
        try {
          index(*branch.handler);
        } catch (const DocumentError& e) {
          throw DocumentError(fmt::format("Field '{}' branch '{}': {}",
              std::string_view(fieldName), branch.label, e.what()), e.code);
        } catch (const RequestError& e) {
          throw RequestError(fmt::format("Field '{}' branch '{}': {}",
              std::string_view(fieldName), branch.label, e.what()), e.code);
        }
        // FileIOException, bad_alloc and engine faults retain their class.
      }
    }

  public:
    InputHandler(Inverter& inverter, const ResolvedFieldHandle& resolved,
                 std::shared_ptr<FieldType> fieldType, SpaceOrdinal space, StoredFieldsWriter* writer);
    bool operator==(std::string_view name) const { return fieldName == name; }

    // Last-wins dedup of a document's input fields by handler, which is one per input
    // name: claims this field for the current document at the caller's `slot` and
    // returns it, or returns the earlier slot if the document already claimed it.
    uint32_t claim(const Inverter& inverter, uint32_t slot) {
      if (claimedDoc != inverter.getDoc()) {
        claimedDoc = inverter.getDoc();
        claimedSlot = slot;
      }
      return claimedSlot;
    }

    void index(Inverter& inverter, std::string_view val);
    void index(Inverter& inverter, std::span<const std::string_view> vals);
    void index(Inverter& inverter, int64_t val);
    void index(Inverter& inverter, std::span<const int64_t> vals);
    void index(Inverter& inverter, double latitude, double longitude);
    void index(Inverter& inverter, std::span<const GeoPoint> points);
    void index(Inverter& inverter, const IndexVal& val);
  };

  // Handlers are pool-allocated; u_ptr destroys them without freeing. Neither
  // map moves its handlers, so callers may retain pointers throughout indexing.
  boost::unordered_flat_map<std::string, u_ptr<IndexHandler>,
                            PackedTermHash, PackedTermEqual> indexHandlers;
  boost::unordered_flat_map<std::string, u_ptr<InputHandler>,
                            PackedTermHash, PackedTermEqual> inputHandlers;
  // The plugin field types' split branches, which own no field of their own.
  std::vector<u_ptr<IndexHandler>> pluginSplits;

  InputHandler& getIndexHandler(std::string_view name) {
    auto iter = inputHandlers.find(name);
    if (iter != inputHandlers.end()) {
      if (iter->second->space != inputSpace) rejectInputSpace(name);
      return *iter->second;
    }
    return createInputHandler(name);
  }


  // Doc ids are gated by the soft MAX_SEGMENT_DOCS cap (merge admission, and the
  // per-inverter flush cap, which one batch may overshoot).  Like ord overflow
  // these are assert-only tripwires for a runaway id, so they check HARD_MAX_DOC,
  // where the arithmetic contract actually ends.
  void setDoc(int32_t docid) {
    assert (docid >= currDoc);
    assert (docid < PostingsReader::HARD_MAX_DOC);
    if (docid != currDoc) sourceHoldsFields_ = false;
    currDoc = docid;
  }

  void startDoc() {
    currDoc++;
    sourceHoldsFields_ = false;
    assert (currDoc < PostingsReader::HARD_MAX_DOC);
  }

  void finishDoc() {
  }

  int32_t getMaxDoc() const {
    return currDoc + 1;
  }

  int32_t getDoc() const {
    return currDoc;
  }

  int64_t getSegId() const {
    return postingsWriter.segId;
  }

  /// mark the doc as deleted if something went wrong indexing it.
  /// A partially indexed doc cannot be backed out of the append-only postings and
  /// column streams; deleting it via liveDocs is the recovery mechanism.
  void deleteDoc(int docid) {
    deleted.push_back(docid);
  }

  // Rollback support for failed documents / failed all_or_none requests.
  // A mark captures the undo state at a point in time; rollbackTo restores the
  // id map (occupancy and watermarks are restored) and un-marks docs
  // deleted after the mark (in-inverter overwrites mark superseded docs deleted;
  // a rolled-back update must resurrect them).  Postings and column data of
  // rolled-back docs stay in the segment; callers mark those docs deleted.
  // The undo scope is a single update message: IndexWriter::releaseInverter
  // clears the log, so marks must not be held across obtain/release.
  struct UndoMark {
    size_t idUndoSize = 0;
    size_t numDeleted = 0;
  };
  UndoMark undoMark() const;
  void rollbackTo(const UndoMark& mark);
  void clearUndoLog();

  // Rough (conservative) RAM estimate: the inverter's pool plus everything handlers
  // hold outside it (extraRamBytes). Streaming output also samples the open files.
  size_t memSize() {
    return pool.size() + extraRamBytes + versionRuns.allocatedBytes()
        + (size_t)stagedRamBytes.load(std::memory_order_relaxed) + postingsWriter.retainedOutputBytes();
  }

  // True when this inverter has grown past a size cap and should be flushed to a
  // segment. Checked once at the end of an update batch, never mid-request: a
  // whole message stays in one inverter so within-request id overwrites resolve
  // in memory (see ProtoUpdateMessage::handle).
  bool shouldFlush(size_t ramCap, size_t docCap);

  // Counts stay below the hard limit, including retained rows of failed roots.
  static bool rowsFit(uint64_t current, uint64_t added) {
    return current < (uint64_t)PostingsReader::HARD_MAX_DOC
        && added < (uint64_t)PostingsReader::HARD_MAX_DOC - current;
  }
  bool hasChildRows() const;


  /// finishes indexing this segment (also calls finish on the underlying postings writer)
  /// returns true on success if anything was written.
  /// If filenames is provided, appends the names of all files written (for fsync at commit time).
  bool flush(std::vector<std::string>* filenames = nullptr, std::vector<FileDescriptor>* descriptors = nullptr);

private:
  std::unique_ptr<SourceWriter> sourceWriter_;
  // The current doc's source record holds its field values as indexed
  // (source::holdsFieldValues), so source-backed fields skip their stored copy.
  bool sourceHoldsFields_ = false;
  size_t sourceRamAccounted_ = 0;
  void flushSource(std::vector<std::string>* filenames, std::vector<FileDescriptor>* descriptors);

  IndexHandler* idHandler_ = nullptr;  // cached pointer to the IdHandler, set in createPhysicalHandler
  // Stored-fields writers, keyed by space and resource name. Lazily populated
  // when fields with the STORED flag are first indexed. Transparent lookup
  // avoids constructing a resource name on a hit.
  struct StoredResourceKey {
    SpaceOrdinal space;
    std::string name;
    struct View {
      SpaceOrdinal space;
      std::string_view name;
      bool operator==(const View&) const = default;
    };
    operator View() const { return {space, name}; }
  };
  struct StoredResourceHash {
    using is_transparent = void;
    size_t operator()(StoredResourceKey::View key) const noexcept {
      // Keep root resource hashing, and hence its iteration order, unchanged.
      return PackedTermHash{}(key.name) ^ (size_t)key.space;
    }
  };
  struct StoredResourceEqual {
    using is_transparent = void;
    bool operator()(StoredResourceKey::View a, StoredResourceKey::View b) const noexcept { return a == b; }
  };
  boost::unordered_flat_map<StoredResourceKey, std::unique_ptr<StoredFieldsWriter>,
                            StoredResourceHash, StoredResourceEqual> storedFields_;

public:
  // Get-or-create the StoredFieldsWriter for the named resource (column
  // family). config may be null to use defaults. Called from
  // createInputHandler for the logical storage owner.
  StoredFieldsWriter& getOrCreateStoredFields(SpaceOrdinal space, std::string_view resourceName,
                                              const StoredFieldType* config = nullptr) {
    auto it = storedFields_.find(StoredResourceKey::View{space, resourceName});
    if (it != storedFields_.end()) return *it->second;
    const auto& format = config ? config->format_ : StoredChunkFormat{};
    // Four chunk buffers with growth headroom, doc offsets, and the codec context.
    // This is a fixed estimate per child resource, independent of batch boundaries.
    int64_t bytes = space == SpaceOrdinal::ROOT ? 0 : sizeof(StoredFieldsWriter)
        + (int64_t)8 * format.chunkTarget + (int64_t)2 * format.maxDocsPerChunk * sizeof(int32_t)
        + StoredChunkCompressor::contextBytes(format, format.chunkTarget);
    auto dictionary = storedDictionaryProvider ? storedDictionaryProvider(resourceName, format) : nullptr;
    auto fieldIds = storedFieldIds ? storedFieldIds(postingsWriter.spacePath(space), resourceName) : nullptr;
    auto writer = std::make_unique<StoredFieldsWriter>(postingsWriter, format, std::move(dictionary), std::move(fieldIds));
    auto [newIt, _] = storedFields_.emplace(StoredResourceKey{space, std::string(resourceName)}, std::move(writer));
    if (bytes) addExtraRam(bytes);
    return *newIt->second;
  }

private:
  void requireInputSpace(std::string_view name) const;
  [[noreturn]] void rejectInputSpace(std::string_view name) const;
  InputHandler& createInputHandler(std::string_view name);
  IndexHandler* createPhysicalHandler(std::string_view name,
                                      const std::shared_ptr<FieldType>& fieldType, SpaceOrdinal space);

};

inline std::string format_as(const Inverter& inverter) {
  return fmt::format("(seg=s{} max={})", Postings::segmentKey(inverter.getSegId(), inverter.postingsWriter.creatorEpoch), inverter.getMaxDoc());
}

} // end namespace
