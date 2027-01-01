// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <chrono>

#include <algorithm>
#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <memory_resource>
#include <mutex>

#include <boost/container/small_vector.hpp>
#include <boost/unordered/unordered_flat_map.hpp>

#include "luxir/api/luxir_types.hpp"
#include "luxir/api/build.h"
#include "luxir/LuxirConfig.h"
#include "luxir/util/Metrics.h"
#include "IndexReader.h"
#include "luxir/index/CommitSnapshot.h"
#include "FilterCache.h"
#include "OpRecord.h"
#include "RequestMemTracker.h"
#include "luxir/store/ReadScope.h"
#include "luxir/store/RequestControl.h"
#include "luxir/query/ListStep.h"
#include "luxir/query/Query.h"
#include "luxir/query/SimpleQueryInput.h"
#include "luxir/query/MultiTermBudget.h"
#include "luxir/schema/Schema.h"
#include "luxir/util/Clock.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/log.h"
#include "luxir/util/InflightRegistry.h"
#include "luxir/util/proto.h"

namespace luxir {

class FanoutScope;
class SearchEngine;
class SearchOp;
class SearchResponse;
class OwnershipRelation;
class ProtobufSearchParser;
class RootOp;
struct TopDocsPinPlans;
enum class SourceSelectionTiming { ORDERED, EARLY };

// Cumulative count of emitter pauses caused by reply() flow control.
// Process-wide; read by tests and (eventually) server stats.
inline std::atomic<int64_t> streamPauseCount{0};

// --- Request/response proto model (concrete luxir::api, non-owning) ---
// The request proto is parsed once (by the gRPC handler) into a NON-OWNING concrete
// struct that views the kept-alive request bytes (+ a per-call arena for nested messages).
// The handler owns those bytes; SearchRequest only borrows `proto`.
//
// The response proto is ALSO a non-owning concrete struct: the ops build it via
// build-by-backing (see luxir/api/build.h) into the SearchResponse's own monotonic arena
// (`mr`), then it is serialized (luxir::api::encode / write_json) and dropped. Every
// luxir::api type is trivially destructible, so the response arena is released wholesale
// with zero per-object destructors. google::protobuf::Arena remains the per-request
// OBJECT allocator (ops, wrappers) - unrelated to proto message storage.
using ReqProto = luxir::api::SearchRequest;
using RespProto = luxir::api::SearchResponse;

// Short alias for the response build-by-backing helpers (luxir/api/build.h).
namespace build = luxir::api::build;

// The top-level request for the SearchEngine.
class Collection;
class SearchRequest {
  using Stage = Query::PlanningContext::Stage;

  struct MaterializationActions {
    void (*run)(void*);
    void (*select)(void*, SourceSelectionTiming) = nullptr;
    void (*declare)(void*, ReadDeclarer&) = nullptr;
  };
  struct MaterializationStep {
    // An arena-owned op or domain plan.
    void* owner;
    const MaterializationActions* actions;
  };

  class ReadPins final : public PinAccount {
    std::atomic<uint64_t> retained = 0;
    std::atomic<uint64_t> highWater = 0;
    uint64_t limit = 0;  // Independent of the heap breaker; zero means unlimited.
  public:
    explicit ReadPins(uint64_t limit) : limit(limit) {}
    ~ReadPins() override { assert(bytes() == 0); }
    bool hasLimit() const { return limit != 0; }
    bool allowsResidentRead() const noexcept override { return !hasLimit(); }
    uint64_t pinCeiling() const noexcept override { return hasLimit() ? limit : UINT64_MAX; }
    uint64_t pinnedBytes() const noexcept override { return bytes(); }
    uint64_t bytes() const { return retained.load(std::memory_order_relaxed); }
    uint64_t peak() const {
      auto current = retained.load(std::memory_order_acquire);
      return std::max(current, highWater.load(std::memory_order_relaxed));
    }
    void setLimit(uint64_t bytes);
    void charge(uint64_t bytes) override;
    void release(uint64_t bytes) noexcept override;
  };

  struct ScopedState {
    std::shared_ptr<IndexReader> reader;
    std::shared_ptr<FilterCache::UseRegistry> uses;
    // Engaged by a declaration or a Context using this view.
    std::optional<TermFactsCache> termFacts;
    // Request-arena owned; the pair of paths fixes the direction of reduction.
    std::map<std::pair<std::string, std::string>, OwnershipRelation*> relations;
  };
  friend class SearchEngine;
  friend class ProtobufSearchParser;
  void count(MetricOutcome outcome, std::chrono::steady_clock::time_point end);
  void setErrorLocked(const ErrorInfo& info);
  void logIfSlow(std::chrono::steady_clock::time_point end);
  void settleFilterUses(bool completed) noexcept;
  static void checkTermRead(void* request);
  void runMaterializationSteps(bool cachedBase);
  void materializeCached();
  void resolveRemainingTermReads(const TermReadBatch::Demand& initiating);
  void resolveDeclaredTermReads(const ReadDeclarer&, const TermReadBatch::Demand* initiating = nullptr);

public:
  RequestControl control;  // Outlives the read scope and all request tasks.
  // The request's tenant, owned for asynchronous resolution; empty is the
  // default tenant.
  std::string tenant;
  std::shared_ptr<Collection> floorCollection;
  // The resolved collection's metrics, held until the request ends so the
  // search counts in that collection's stats. Only the metrics, not the
  // Collection: a slow stream must not keep a deleted collection's shard alive.
  std::shared_ptr<CollectionMetrics> collectionMetrics;
  // Set when the engine accepts the request (SearchEngine::dispatch): it
  // counts from then until its final response, or as cancelled without one.
  // An explain is prepared but never dispatched, so it does not count.
  std::chrono::steady_clock::time_point submitted;
  // When the request became ready to run: submission, or the end of its
  // min_commit wait. Its queue wait runs from here to execution.
  std::chrono::steady_clock::time_point ready;
  bool counting = false;
  // Its searchShape() if the scheduler places it, else zero.
  uint64_t shape = 0;
  // Where it runs, for the metrics.
  std::optional<MetricStage> placement;
  // Every returned document must have a stored _source (an export): one without
  // fails the request instead of coming back null.
  bool requireSource = false;
  // The transport that received the request, as the in-flight table shows it.
  InflightTransport transport = InflightTransport::INTERNAL;
  // The request's slot in the node's in-flight table, claimed by dispatch()
  // and released with the request.
  InflightRegistry::Entry inflight;
  SearchEngine& engine;
  const SearchConfig searchConfig;
  RequestMemTracker memoryTracker;
  uint64_t flags = 0;             // effective packed options, resolved during parsing
  // One allowance for all dictionary work of the request; each operation at the
  // root charges its share (see OpRecord).
  MultiTermBudget multiTermBudget;
  std::shared_ptr<QueryPruning> pruning;
  std::shared_ptr<TermHeadsSearch> similarTerms;  // The same for all query trees.
  std::shared_ptr<WordRowsSearch> wordRows;
  std::shared_ptr<ColumnCodesSearch> columnCodes;
  const ReqProto& proto;            // borrowed non-owning view over the request bytes
  std::optional<decltype(ReqProto::ops)> resolvedOps;  // with named settings merged in, for all rounds
  const auto& ops() const { return resolvedOps ? *resolvedOps : proto.ops; }
  bool checkingSettings = false;     // a stored list is being checked, not searched
  google::protobuf::Arena& arena;   // engine object allocator (NOT proto storage)
  std::shared_ptr<IndexReader> reader;
private:
  AdviceBudget adviceBudget;  // search.read-ahead-max-bytes, shared by every scope of the request.
  ReadPins readPins;  // Embedded account outlives readScope, with no shared control-block allocation.
  // The request's deadline and stop token, for the sources of every fill its read scopes start.
  // Taken from `control` when the body is submitted; fills keep it alive after the request ends.
  std::shared_ptr<ReadContext> readContext;
  ReadOwnerStorage readOwner;  // Holds readScope's first cache owner, with no allocation per request.
public:
  ReadCounts readCounts;  // Cached reads every scope of the request waited for; outlives them.
  ReadScope readScope;  // Outlives calculators, caches and pools; releases before reader and tracker.
  // One Use per distinct filter key for the whole request, even with the shared
  // cache disabled: duplicate filters in separate operation trees share the
  // same borrowed or owned raw value and request-composed sets (admission also
  // counts once when a cache backend is active). shared_ptr because a standalone
  // Query::Context (tests, non-request embedders) creates and owns its own
  // registry, while request-backed Contexts all reference this one.
  std::shared_ptr<FilterCache::UseRegistry> filterUses;
  // The reader's schema (IndexReader::schema()): immutable, so query objects
  // may keep FieldType references derived from it for the request lifetime.
  std::shared_ptr<Schema> schema;
  // One clock snapshot for every query tree/op in this request. Parsers are
  // short-lived and numerous, so NOW belongs here rather than in a parser.
  const int64_t dateMathNowEpochMillis;
  // When the transport received the request; the final response's took_us is
  // measured from here (stamped in finish(), just before reply()).
  const std::chrono::steady_clock::time_point startTime;
  // Resolved eagerly from proto.time_zone. Invalid IANA/fixed specifications
  // retain an error for the body to surface as a whole-request failure.
  std::optional<TimeZone> timeZone;
  std::string timeZoneError;
  MemPool requestPool;
private:
  // Lazy term facts for the root view, using requestPool.
  std::optional<TermFactsCache> termFacts;
  // Destroy the view caches and registries before the request pool and tracker.
  std::unique_ptr<std::map<std::string, ScopedState, std::less<>>> scopedStates;
public:
  FanoutScope* tg = nullptr; // optional top-level fan-out scope for this request.
  // Resolved parallelism for this submission (see SearchEngine::submit).
  int32_t maxParallel = 0;
  SearchResponse* lastResponse = nullptr;
  std::mutex mutex;
  // What belongs to none of the operations at the root.
  OpRecord ownRecord{*this, {}, &multiTermBudget};
  // That of the request itself, then one for each operation at the root and,
  // behind that of a list with steps, the one that these share.
  boost::container::small_vector<OpRecord*, 3> records{&ownRecord};
  // The one that whatever is parsed now belongs to: outside parse(), which alone
  // changes this, that of the request.
  OpRecord* record = &ownRecord;
  // Root operations whose child result belongs under a visible list, by their
  // own names. The final response takes the results over.
  struct PlacedResult {
    std::string_view list;
    std::string_view name;
    api::Val result;
  };
  boost::unordered_flat_map<std::string_view, PlacedResult> placed;
  // Starts the record of an operation at the root, in place of the one from an
  // earlier round.
  OpRecord& openRecord(std::string_view name);
  // All warnings so far, or those that concern one operation at the root. Under
  // mutex while tasks run.
  std::vector<api::Warning> warnings(std::optional<std::string_view> op = {}) const;
  // Log lines about this request (slow search, failure, slow reader refresh),
  // written only after its final reply is sent so a blocked log write never
  // delays the response.
  logs::DeferredLog deferredLogs;
  // Optional sink for explain; filled by actual parse/lowering, never execution.
  std::vector<std::string>* resolvedFields = nullptr;
  TopDocsPinPlans* pinPlans = nullptr;

  // An expression can splice a copy of the box into the request. Its input
  // views and read settings survive the copy.
  struct GreedyInputKey {
    std::string_view text;
    const void* qualifiers;
    const void* fields;
    const IndexReader* view;
    std::optional<size_t> caret;
    std::optional<size_t> valuePosition;
    int32_t minPrefix;
    bool instant;

    auto operator<=>(const GreedyInputKey&) const = default;
  };
  std::map<GreedyInputKey, SimpleQueryInput> greedyInputs;
  void lexicalReads(std::function_ref<void(ReadDeclarer&)> declare, std::function_ref<void()> resolve);

  // Record the latched cause once on the final response. A paused emitter may
  // be assembling that response, so both entry points take mutex.
  std::optional<ErrorInfo> setFailure(ErrorKind fallback, const std::exception_ptr& escape = {},
                                     const std::exception* caught = nullptr);
  void setError(const ErrorInfo& info);

  // Transport default for DocList field placement when an op leaves
  // document_format at DEFAULT: gRPC serves COLUMNS; the HTTP/JSON layer sets
  // ROWS (doc-oriented JSON consumers; row rendering becomes a passthrough).
  luxir::api::DocFormat docFormatDefault = luxir::api::DocFormat::COLUMNS;

  // TEST-ONLY: wrap each top-docs root query in ForcePrepareQuery so tests
  // can assert prepared execution matches normal execution end-to-end.  This
  // is the engine seam that replaced the force_prepare wire arm (debug
  // machinery does not belong on the public API); nothing wire-facing sets it.
  bool testForcePrepare = false;
  bool testForceOrdinalPoints = false; // Exercise point costs with all inputs resident.

  SearchRequest(SearchEngine& engine, const ReqProto& proto,
                google::protobuf::Arena& arena,
                std::chrono::steady_clock::time_point startTime = std::chrono::steady_clock::now());

  virtual ~SearchRequest();

  ReadScope makeReadScope() { return ReadScope(ReadScope::Stage{}, readScope); }
  uint64_t adviceDeclaredBytes() const { return adviceBudget.bytes(); }

  uint64_t readPinnedBytes() const { return readPins.bytes(); }
  uint64_t readPinnedPeak() const { return readPins.peak(); }
  bool hasReadPinLimit() const { return readPins.hasLimit(); }
  // Set before submitting the request or pinning any parts; zero means unlimited.
  void setReadPinLimit(uint64_t bytes) { readPins.setLimit(bytes); }

  void addMaterializationStep(SearchOp& op);

  template <auto Run, auto Declare = nullptr, typename Owner>
  void addMaterializationStep(Owner& owner) {
    assert(round.stage == Stage::LOGICAL);
    static constexpr auto actions = [] {
      MaterializationActions result{[](void* object) { (static_cast<Owner*>(object)->*Run)(); }};
      if constexpr (Declare != nullptr) {
        result.declare = [](void* object, ReadDeclarer& reads) { (static_cast<Owner*>(object)->*Declare)(reads); };
      }
      return result;
    }();
    round.materializationSteps.push_back({&owner, &actions});
  }

  // Run the logical plan's recorded steps serially with readScope bound.
  void materialize();

  // Parsing and returned fields pin each additional view once, under mutex.
  // The map has no allocation until
  // a request crosses a space boundary; registry identities never cross it.
  const std::shared_ptr<IndexReader>& pinView(std::string_view path);
  OwnershipRelation& ownershipRelation(IndexReader& many, IndexReader& one);
  Query::PlanningContext* createPlanningContext(IndexReader& view);
  size_t scopedViewCountForTests() const noexcept { return scopedStates ? scopedStates->size() : 0; }

  void fillExecutionProfile(SearchResponse& response);

  /// Flow-control advice returned by reply().  The response is always accepted
  /// (or dropped, for CANCEL); the status only tells a streaming producer what
  /// to do next.
  enum class ReplyStatus {
    OK,      // keep producing
    PAUSE,   // connection is over its buffer high-water mark: park via
             // resumeWhenDrained() before producing the next response
    CANCEL   // connection is gone: stop producing; further replies are dropped
  };

  /// Call this to send a response back to the client (or cause it to be buffered).  This can be called multiple times for a single request.
  /// reply() takes ownership of `response` on every path and must not throw:
  /// once it has run, the transport has called replyCallback(response), which
  /// releases a non-final response's own arena and completes the request on
  /// the last one. A producer cannot recover from an exception here because
  /// it cannot tell whether that release already happened.
  virtual ReplyStatus reply(SearchResponse& response) = 0;
  virtual void onSettingsResolved() {}
  bool addSettingsContext(ErrorInfo& error) const;

  /// Called by a streaming producer after reply() returned PAUSE.  The
  /// transport must invoke `resume` exactly once when the connection drains
  /// below its low-water mark (or immediately on error - the producer's next
  /// reply() then observes CANCEL).  Which thread fires it is the transport's
  /// placement choice (HTTP uses its connection shard if the search ran there;
  /// gRPC uses an arena worker); producers must not assume one.
  /// The default is for transports without flow control: resume immediately.
  virtual void resumeWhenDrained(std::function<void()> resume) { resume(); }

  /// This is called when the reply has completed (e.g. it has been written to a socket and not just buffered)
  /// This may be called from a gRPC server thread (and with a mutex locked), so it should be fast.
  virtual void replyCallback(SearchResponse& response);

  /// This will be called last after all responses have been sent back to the client.
  /// This is the place to do final cleanup (such as deleting or resetting the Arena)
  /// It may delete *this*, so nothing else should be accessed after this is called.
  virtual void done() {
    rootCalc.reset();
    releaseArena(&arena);
  };

  // Last resort when the final response cannot be completed, not even with an
  // error; called only inside a catch block, with the failure in flight.
  // Transports must terminate their outstanding request before releasing this
  // arena. Local callers retain ownership and can inspect the absence of a
  // response.
  virtual void failDelivery() noexcept {}

  // --- Streaming-emit completion protocol -----------------------------------
  //
  // A paused emitter outlives the request body: its op task returns after
  // parking, the task group drains, and the body ends while batches remain
  // unproduced.  The final response therefore goes out when BOTH the body has
  // ended (bodyDone) AND every registered emit stream has ended - whichever
  // happens last finishes the request.

  // Keeps the calculator tree (collector output, getTarget chain) alive for
  // paused emitters; the body moves the root calculator here and done()
  // releases it before the arena.  Type-erased so this header does not depend
  // on SearchOp.h; the shared_ptr's deleter runs ~Calculator (virtual).
  std::shared_ptr<void> rootCalc;

  /// A streaming emitter is starting; the final response is held until every
  /// started stream has ended.
  void streamStarted() {
    std::lock_guard<std::mutex> lock(mutex);
    activeStreams++;
  }

  /// The emitter produced its final batch (or was cancelled).  May send the
  /// final response, which may delete *this* - callers must not touch the
  /// request afterwards.
  void streamEnded();

  /// The body has ended and left its results in lastResponse.  True when the
  /// caller runs the next round.  Otherwise this may have sent the final
  /// response, which may delete *this* - callers must not touch the request
  /// afterwards.
  bool bodyDone();

  /// Ends a request that has no body running, with this error unless it has
  /// one already.
  void fail(ErrorInfo info) {
    addSettingsContext(info);
    setError(info);
    [[maybe_unused]] bool again = bodyDone();
    assert(!again);
  }

  // --- Rounds ---------------------------------------------------------------
  //
  // A list can leave its results out and ask to run again. Once the current
  // work drains, a new round runs those lists and their children.
  void runAgain(ListStep& list) {
    std::lock_guard<std::mutex> lock(mutex);
    repeats.push_back(&list);
  }

private:
  // What the body of a round plans. Each round starts with a new one.
  struct Round {
    // The lists of a later round; none in the first.
    std::vector<ListStep*> lists;
    // The parser appends in execution construction order, including bindings.
    boost::container::small_vector<MaterializationStep, 1> materializationSteps;
    // The first unfinished step, including a failed step.
    size_t materializationCursor = 0;
    // Published after logical construction and kept through failure cleanup.
    RootOp* logicalRoot = nullptr;
    // INACTIVE permits standalone query planning before any op tree is parsed.
    Stage stage = Stage::INACTIVE;
    TermReadBatch termReadBatch;
  };
  Round round;

  // guarded by mutex:
  int activeStreams = 0;
  bool bodyEnded = false;
  bool finalSent = false;
  // The lists of the next round. A failed request has no next round.
  std::vector<ListStep*> repeats;

  // What follows when the body or a stream has ended. Decided under mutex, and
  // whoever gets another answer than WAIT is alone with the request.
  enum class Next { WAIT, ROUND, FINISH };
  Next partEnded(bool stream);
  // Starts the round of the lists in `repeats`, without their last results.
  void beginRound();
  // Fills in the profile and the warnings.
  void completeFinalResponse() noexcept;
  // Completes the final response, with what the request did.
  void prepareReply();
  // Sends the final response, or ends the request without one; that may
  // delete *this*.
  void finish();
};

// A response object that can be used to send back results to the client.
// One or more responses can be sent back for a single request.
//
// `proto` is a NON-OWNING concrete SearchResponse: ops assemble into it via the getTarget()
// bubble-to-root mechanism (see SearchOp.h Calculator), under req.mutex, with all message
// storage backed by this object's `mr` (build-by-backing, see luxir/api/build.h).  For
// incremental emission an op makes a FRESH SearchResponse, getTarget()s into it, fills its
// slot, the handler encode's it and respondRaw(more=true), then it is dropped; the
// accumulating/final response is untouched and goes out with more=false.
class SearchResponse {
public:
  SearchRequest& req;
  google::protobuf::Arena& arena; // allocator for this wrapper object AND response data
  // pmr view over `arena` for this response's NON-OWNING message data (Vals, columns,
  // span backing). Thread-safe (parallel column loaders allocate concurrently); released
  // wholesale with the arena. All luxir::api types are trivially destructible.
  ArenaResource mr;
  RespProto proto;                // non-owning concrete response, backed by `mr`
  bool last = true; // if true, this is the last response for the request.

  SearchResponse(SearchRequest& req, google::protobuf::Arena& arena, bool last)
    : req(req), arena(arena), mr(&arena), last(last) {
    // echo the request id: non-owning view over the (kept-alive) request bytes, no copy.
    proto.request_id = req.proto.request_id;
    if (req.reader) proto.commit = api::build::arenaStr(mr, CommitId{std::string(req.reader->incarnation()), req.reader->commitId()}.token());
  }

  // Arena allocate a Response wrapper object.
  static SearchResponse* create(SearchRequest& req, bool last = true) {
    // If this is the last message, just use the same arena as the request since they will
    // have the same lifetimes.
    if (last) return luxir::arenaCreate<SearchResponse>(req.arena, req, req.arena, true);
    std::unique_ptr<google::protobuf::Arena, decltype(&releaseArena)> arena(createArena(), releaseArena);
    auto* response = luxir::arenaCreate<SearchResponse>(*arena, req, *arena, false);
    arena.release(); // The completed response now carries ownership to reply().
    return response;
  }

  // named columns, part of DocList or part of a FacetResult.
  using ColumnsType = decltype(std::declval<luxir::api::DocList>().columns);
};


inline void SearchRequest::fillExecutionProfile(SearchResponse& response) {
  if (!proto.profile) return;

  auto& profile = response.proto.profile.emplace();
  profile.heap_bytes = memoryTracker.bytes();
  profile.heap_peak_bytes = memoryTracker.peak();
  profile.pinned_bytes = readPinnedBytes();
  profile.pinned_peak_bytes = readPinnedPeak();
  profile.pin_protection = readScope.protection();
  struct Op {
    std::string_view name;
    std::vector<const ExecutionProfileRun*> runs = {};
    void add(const std::vector<std::unique_ptr<ExecutionProfileRun>>& of) {
      for (const auto& run : of) runs.push_back(run.get());
    }
  };
  std::vector<Op> ops;
  Op pruning{"pruning"};  // One op for the request.
  for (auto* record : records) {
    for (const auto& op : record->profileOps) {
      std::lock_guard<std::mutex> lock(op->mutex);
      ops.emplace_back(op->name).add(op->runs);
    }
    pruning.add(record->pruned);
  }
  if (!pruning.runs.empty()) ops.push_back(std::move(pruning));
  auto* outOps = build::allocArray(profile.ops, ops.size(), response.mr);
  for (std::size_t opIndex = 0; opIndex < ops.size(); opIndex++) {
    const auto& op = ops[opIndex];
    auto& outOp = outOps[opIndex];
    outOp.name = op.name;

    std::size_t numPieces = 0;
    for (const auto* run : op.runs) {
      for (const auto& piece : run->pieces) numPieces += piece.complete;
    }
    auto* outPieces = build::allocArray(outOp.pieces, numPieces, response.mr);
    std::size_t pieceIndex = 0;
    for (const auto* run : op.runs) {
      for (const auto& piece : run->pieces) {
        if (!piece.complete) continue;
        outPieces[pieceIndex] = piece.wire;
        if (!piece.details.empty()) {
          // Views into request-owned strings: the piece state outlives
          // response serialization (same lifetime rule as warnings).
          auto* views = build::allocArray(outPieces[pieceIndex].details,
                                          piece.details.size(), response.mr);
          for (std::size_t d = 0; d < piece.details.size(); d++) {
            views[d] = piece.details[d];
          }
        }
        pieceIndex++;
      }
    }
  }
}

}
