// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "SearchRequest.h"
#include "luxir/query/QueryPruning.h"
#include "luxir/query/ReadDeclarer.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/store/ReadScopeBinding.h"

#include <cassert>

#include "SearchEngine.h"
#include "OwnershipRelation.h"
#include "TermHeadsCache.h"
#include "luxir/api/build.h"
#include "luxir/search/SearchOverrides.h"
#include "luxir/search/ops/SearchOp.h"
#include "luxir/util/log.h"

namespace luxir {

const std::shared_ptr<IndexReader>& SearchRequest::pinView(std::string_view path) {
  if (path == reader->path()) return reader;
  const std::lock_guard lock(mutex);
  if (!scopedStates) scopedStates = std::make_unique<std::map<std::string, ScopedState, std::less<>>>();
  auto found = scopedStates->find(path);
  if (found != scopedStates->end()) return found->second.reader;
  reader->schema()->requirePath(path);
  auto scoped = reader->view(path);
  // A view shares the request's segment observations once the request has them.
  auto uses = filterUses ? std::make_shared<FilterCache::UseRegistry>(scoped->filterCache(), *scoped, *filterUses)
      : std::make_shared<FilterCache::UseRegistry>(scoped->filterCache(), *scoped);
  auto& state = scopedStates->try_emplace(std::string(path)).first->second;
  state.reader = std::move(scoped);
  state.uses = std::move(uses);
  return state.reader;
}

OwnershipRelation& SearchRequest::ownershipRelation(IndexReader& many, IndexReader& one) {
  if (many.path() == one.path()) throw RequestError("domain transform requires different spaces");
  if (pinView(many.path()).get() != &many || pinView(one.path()).get() != &one) {
    throw RequestError("relation views must belong to this request");
  }
  const std::lock_guard lock(mutex);
  auto& state = scopedStates->find(&many == reader.get() ? one.path() : many.path())->second;
  auto key = std::pair{std::string(many.path()), std::string(one.path())};
  auto found = state.relations.find(key);
  if (found != state.relations.end()) return *found->second;
  auto* relation = arenaCreate<OwnershipRelation>(arena, many, one, memoryTracker);
  if (stage == Stage::LOGICAL) {
    addMaterializationStep<&OwnershipRelation::bindMappers>(*relation);
  } else {
    // Standalone query planning has no logical op tree or step list to run.
    relation->bindMappers();
  }
  state.relations.emplace(std::move(key), relation);
  return *relation;
}

Query::PlanningContext* SearchRequest::createPlanningContext(IndexReader& view) {
  ScopedState* scoped = nullptr;
  if (&view != reader.get()) {
    const auto& pinned = pinView(view.path());
    assert(pinned.get() == &view);
    const std::lock_guard lock(mutex);
    scoped = &scopedStates->find(pinned->path())->second;
  }
  Query::PlanningContext::Limits limits;
  limits.multiTermBudget = &multiTermBudget;
  auto* planning = arenaCreate<Query::PlanningContext>(arena, requestPool, view, limits, &warnings,
      FilterKeyContext{.schemaGen = schema->gen_, .timeZone = proto.time_zone,
                       .limitedScans = searchConfig.multiterm_max_terms_examined > 0},
      scoped ? scoped->uses : filterUses, &memoryTracker, proto.profile ? this : nullptr);
  planning->pruning = pruning;
  planning->similarTerms = similarTerms;
  planning->proofNotes = resolvedFields;
  planning->sharedTermFacts = scoped ? &scoped->termFacts : &termFacts;
  planning->termReadCheckpoint = {this, checkTermRead};
  planning->termReadBatch = &termReadBatch;
#ifndef NDEBUG
  planning->requestStage = &stage;
#endif
  return planning;
}

void SearchRequest::checkTermRead(void* request) {
  auto& req = *static_cast<SearchRequest*>(request);
  req.control.check();
  if (oneapi::tbb::is_current_task_group_canceling()) [[unlikely]] req.control.taskCancelled();
}

void SearchRequest::addMaterializationStep(SearchOp& op) {
  assert(stage == Stage::LOGICAL);
  static constexpr MaterializationActions actions{
    [](void* object) { static_cast<SearchOp*>(object)->materialize(); },
    [](void* object, SourceSelectionTiming timing) { static_cast<SearchOp*>(object)->selectSources(timing); },
    [](void* object, ReadDeclarer& reads) { static_cast<SearchOp*>(object)->declareReads(reads); },
  };
  materializationSteps.push_back({&op, &actions});
}

void SearchRequest::materialize() {
  assert(stage == Stage::LOGICAL && logicalRoot != nullptr);
  stage = Stage::MATERIALIZING;
  auto flags = reader->readFlags();
  if ((flags & IndexReader::LIVE_ADVICE_PENDING) && reader->path().empty()) {
    checkTermRead(this);
    reader->adviseSmallLiveDocs();
  }
  if (flags & IndexReader::BASE) materializeCached();
  else runMaterializationSteps(false);
  stage = Stage::MATERIALIZED;
}

void SearchRequest::materializeCached() {
  assert(currentReadScope() == &readScope);
  checkTermRead(this);
  skipCount(SkipStats::termSourceSelectionSweeps);
  for (const auto& step : materializationSteps) {
    checkTermRead(this);
    if (step.actions->select) step.actions->select(step.owner, SourceSelectionTiming::EARLY);
  }
  termReadBatch.owner = this;
  termReadBatch.onMiss = [](void* request, const TermReadBatch::Demand& initiating) {
    static_cast<SearchRequest*>(request)->resolveRemainingTermReads(initiating);
  };
  auto disarm = scope_guard([&] { termReadBatch.onMiss = nullptr; });
  runMaterializationSteps(true);
}

void SearchRequest::runMaterializationSteps([[maybe_unused]] bool cachedBase) {
  for (; materializationCursor < materializationSteps.size(); ++materializationCursor) {
    const auto& step = materializationSteps[materializationCursor];
#ifndef NDEBUG
    if (Query::verifyReadDeclarationsForTests) {
      std::optional<ReadVerification> local;
      auto* reads = ReadVerification::active();
      if (!reads) reads = &local.emplace();
      ReadVerification::OwnerScope owner(*reads);
      if (step.actions->declare) {
        if (step.actions->select && !cachedBase) {
          step.actions->select(step.owner, SourceSelectionTiming::ORDERED);
        }
        step.actions->declare(step.owner, *reads);
      }
      step.actions->run(step.owner);
      continue;
    }
#endif
    step.actions->run(step.owner);
  }
}

void SearchRequest::resolveRemainingTermReads(const TermReadBatch::Demand& initiating) {
  assert(currentReadScope() == &readScope && !termReadBatch.onMiss);
  TermReadResolver::Checkpoint checkpoint{this, checkTermRead};
  checkpoint();
  RequestMemResource projectionMemory(memoryTracker, "term reads", "term read projection");
  ReadDeclarer reads(&projectionMemory);
  {
#ifndef NDEBUG
    termReadBatch.projecting = true;
    auto reset = scope_guard([&] { termReadBatch.projecting = false; });
#endif
    for (size_t i = materializationCursor; i < materializationSteps.size(); ++i) {
      checkpoint();
      const auto& step = materializationSteps[i];
      if (step.actions->declare) {
        skipCount(SkipStats::termReadProjections);
        step.actions->declare(step.owner, reads);
      }
    }
  }
  boost::container::small_vector<TermFactsCache*, 1> caches;
  if (termFacts) caches.push_back(&*termFacts);
  if (scopedStates) {
    for (auto& [path, state] : *scopedStates) {
      if (state.termFacts) caches.push_back(&*state.termFacts);
    }
  }
  TermReadResolver::resolveDeclared(readScope, {caches.data(), caches.size()}, checkpoint, &initiating, &reads);
}

// One profile op for the request and one run per calculator that actually skips.
void SearchRequest::recordPrunedSegment(ExecutionProfileRun*& run, IndexReader::Segment& segment,
                                        std::vector<std::string> details) {
  std::lock_guard lock(mutex);
  if (!pruningProfile) pruningProfile = addExecutionProfileOp("pruning");
  if (!run) run = addExecutionProfileRun(pruningProfile);
  auto& piece = run->pieces[(size_t)segment.ord];
  piece.wire.kind = "segment";
  piece.wire.segment = segment.ord;
  piece.wire.max_doc = segment.maxDoc();
  piece.wire.strategy = "pruned";
  piece.details = std::move(details);
  piece.complete = true;
}

void SearchRequest::ReadPins::setLimit(uint64_t bytes) {
  if (retained.load(std::memory_order_relaxed)) throw std::logic_error("set pin limit before acquiring reads");
  limit = bytes;
}

void SearchRequest::ReadPins::charge(uint64_t bytes) {
  auto current = retained.load(std::memory_order_relaxed);
  uint64_t total;
  do {
    if (bytes > UINT64_MAX - current || (limit && (current > limit || bytes > limit - current))) {
      throw ResourceExhaustedError(std::format(
          "request pin limit exceeded: retained={} bytes, requested={} bytes, ceiling={} bytes (0 is unlimited)",
          current, bytes, limit), "request_pin_limit_exceeded");
    }
    total = current + bytes;
  } while (!retained.compare_exchange_weak(current, total, std::memory_order_relaxed));
}

void SearchRequest::ReadPins::release(uint64_t bytes) noexcept {
  auto current = retained.load(std::memory_order_relaxed);
  do {
    assert(current >= bytes);
    auto peak = highWater.load(std::memory_order_relaxed);
    while (peak < current && !highWater.compare_exchange_weak(peak, current, std::memory_order_relaxed)) {}
    // Publish this peak before its decrement; retry also captures charges racing the release.
  } while (!retained.compare_exchange_weak(current, current - bytes,
      std::memory_order_release, std::memory_order_relaxed));
}

SearchRequest::SearchRequest(SearchEngine& engine, const ReqProto& proto,
                             google::protobuf::Arena& arena,
                             std::chrono::steady_clock::time_point startTime)
    : engine(engine), searchConfig(engine.searchConfig()),
      memoryTracker(forcedRequestMemoryMaxBytes != 0
                        ? forcedRequestMemoryMaxBytes
                        : searchConfig.request_memory_max_bytes,
                    &engine.nodeRequestMemory()),
      multiTermBudget(MultiTermLimits{
          .maxExpansions = searchConfig.multiterm_max_expansions,
          .maxTermsExamined = searchConfig.multiterm_max_terms_examined,
          .maxPostings = searchConfig.multiterm_max_postings,
      }),
      pruning(std::make_shared<QueryPruning>()),
      similarTerms(std::make_shared<TermHeadsSearch>()),
      proto(proto), arena(arena),
      adviceBudget(searchConfig.read_ahead_max_bytes),
      readPins(engine.requestPinBytes()),
      readContext(std::make_shared<ReadContext>()),
      readScope(ReadRole::REQUEST, std::shared_ptr<PinAccount>(std::shared_ptr<PinAccount>(), &readPins), readContext,
                &adviceBudget, &readOwner, &readCounts),
      dateMathNowEpochMillis(
          forcedDateMathNowEpochMillis.value_or(currentEpochMillis())),
      startTime(startTime),
      timeZone(resolveTimeZone(proto.time_zone)) {
  if (!timeZone) timeZoneError = timeZoneResolutionError(proto.time_zone);
}

// A dispatched search that never sent its final response was abandoned.
SearchRequest::~SearchRequest() {
  settleFilterUses(false);
  if (counting && !finalSent) count(MetricOutcome::CANCELLED, std::chrono::steady_clock::now());
}

// Counts the search for the node and, once resolved, for its collection.
void SearchRequest::count(MetricOutcome outcome, std::chrono::steady_clock::time_point end) {
  auto nanos = nanosSince(submitted, end);
  engine.metrics().complete(metricActivity(MetricStage::SEARCH), outcome, nanos);
  if (collectionMetrics) collectionMetrics->search(outcome, nanos);
}

// One WARN line for a search slower than --log.slow-search-ms: where the time
// went (queued before dispatch vs. running) and the request itself, truncated
// to --log.slow-search-source-chars.
void SearchRequest::logIfSlow(std::chrono::steady_clock::time_point end) {
  auto& settings = logs::settings();
  uint64_t nanos = nanosSince(startTime, end);
  if (!logs::slow(settings.slowSearchMs, nanos)) return;
  uint64_t queuedNanos = counting && submitted > startTime ? nanosSince(startTime, submitted) : 0;
  std::string ops;
  for (const auto& entry : proto.ops) {
    if (!ops.empty()) ops += ',';
    ops += entry.first;
  }
  std::string source;
  if (auto limit = settings.slowSearchSourceChars.load(std::memory_order_relaxed); limit > 0) {
    std::string json;
    if (api::write_json(proto, json)) {
      if (json.size() > (size_t)limit) {
        json.resize((size_t)limit);
        json += "...";
      }
      source = std::move(json);
    }
  }
  const auto& error = lastResponse->proto.error;
  LOG_DEFERRED(&deferredLogs, warn,
               "slow search: tenant='{}' collection='{}' request_id='{}' took={:.1f}ms queued={:.1f}ms "
               "outcome={} segments={} max_parallel={} ops=[{}] warnings={} request={}",
               tenant, proto.collection, proto.request_id, logs::millis(nanos), logs::millis(queuedNanos),
               error ? std::string(error->code) : std::string("ok"), reader ? reader->segments().size() : 0,
               maxParallel, ops, warnings.size(), source);
}

void SearchRequest::replyCallback(SearchResponse& response) {
  bool last = response.last;
  // if this response used a different Arena, release it.
  if (&response.arena != &arena) {
    releaseArena(&response.arena);
  }
  if (last) {
    done();
  }
}

void SearchRequest::warnOnce(std::string_view code, std::string_view message) {
  std::lock_guard<std::mutex> lock(mutex);
  for (const api::Warning& warning : warnings) {
    if (warning.code == code && warning.message == message) return;
  }
  warnings.push_back({build::arenaStr(requestPool, code),
                      build::arenaStr(requestPool, message)});
}

void SearchRequest::settleFilterUses(bool completed) noexcept {
  if (filterUses) filterUses->settle(completed);
  if (scopedStates) {
    for (auto& [path, state] : *scopedStates) state.uses->settle(completed);
  }
}

void SearchRequest::maybeSendFinal(bool endingStream) {
  bool send;
  {
    std::lock_guard<std::mutex> lock(mutex);
    if (endingStream) {
      assert(activeStreams > 0);
      activeStreams--;
    } else {
      finalReady = true;
    }
    send = finalReady && activeStreams == 0 && !finalSent;
    if (send) {
      finalSent = true;
      // A failed request reports no op results.  setError cleared them, but an
      // emitter still running at that point may have re-created its target
      // since; this is the last point under the mutex before the send.
      if (lastResponse->proto.error.has_value()) lastResponse->proto.ops = {};
    }
  }
  if (!send) return;
  // Log lines are formatted before the reply but written after it: a log write
  // can block on a contended disk, and the client must not wait on it.
  // reply() may delete *this*, so the lines move to a local first.
  logs::DeferredLog afterReply;
  try {
    prepareReply();
    deferredLogs.moveTo(afterReply);
    Signal::emit("searchReply");
  } catch (...) {
    failDelivery();  // may delete *this*
    return;
  }
  reply(*lastResponse);  // may delete *this*; nothing after this call
}

void SearchRequest::prepareReply() {
  settleFilterUses(!lastResponse->proto.error.has_value() && !control.stopRequested());
  // The only clock read at the end of a request: no other thread touches
  // lastResponse once finalSent is decided.
  auto end = std::chrono::steady_clock::now();
  lastResponse->proto.took_us = microsSince(startTime, end);
  if (!warnings.empty()) engine.metrics().add(MetricCounter::SEARCH_WARNINGS);
  // Every task and stream has ended: the read counts are final.
  uint64_t readRounds = readCounts.rounds.load(std::memory_order_relaxed);
  uint64_t readRanges = readCounts.ranges.load(std::memory_order_relaxed);
  uint64_t readBytes = readCounts.bytes.load(std::memory_order_relaxed);
  // Readahead still in flight may add to these later; the reply does not wait for it.
  uint64_t sourceRequests = readContext->requests.load(std::memory_order_relaxed);
  uint64_t sourceBytes = readContext->bytes.load(std::memory_order_relaxed);
  if (auto& profile = lastResponse->proto.profile) {
    profile->source_requests = sourceRequests;
    profile->source_bytes = sourceBytes;
    profile->read_rounds = readRounds;
    profile->read_ranges = readRanges;
    profile->read_bytes = readBytes;
  }
  if (sourceRequests) {
    auto& metrics = engine.metrics();
    metrics.add(MetricCounter::SEARCH_SOURCE_REQUESTS, sourceRequests);
    metrics.add(MetricCounter::SEARCH_SOURCE_BYTES, sourceBytes);
  }
  if (readRounds) {
    auto& metrics = engine.metrics();
    metrics.add(MetricCounter::SEARCH_READ_ROUNDS, readRounds);
    metrics.add(MetricCounter::SEARCH_READ_RANGES, readRanges);
    metrics.add(MetricCounter::SEARCH_READ_BYTES, readBytes);
  }
  if (counting) {
    const auto& error = lastResponse->proto.error;
    auto outcome = !error ? MetricOutcome::OK
        : error->code == "request_cancelled" ? MetricOutcome::CANCELLED : MetricOutcome::ERROR;
    count(outcome, end);
  }
  logIfSlow(end);
  inflight.phase(InflightPhase::REPLYING);
}

static ErrorInfo failureInfo(const RequestControl& control, ErrorKind fallback,
                             const std::exception_ptr& escape, const std::exception* caught) {
  using Reason = RequestControl::StopReason;
  auto reason = control.latchedReason();
  assert(reason != Reason::NONE);
  if (reason == Reason::DEADLINE) {
    return {ErrorKind::UNAVAILABLE, "deadline_exceeded", "request deadline exceeded"};
  }
  if (reason == Reason::SIBLING_FAILURE) {
    if (auto primary = control.primaryFailure()) {
      if (primary != escape) {
        try { std::rethrow_exception(primary); }
        catch (const std::exception& e) { return classifyException(e, fallback); }
        catch (...) {}
      } else if (caught) return classifyException(*caught, fallback);
      return ErrorInfo::of(fallback, "unknown non-standard exception");
    }
  }
  // Ambient scheduler cancellation without a primary has the cancelled result.
  return {ErrorKind::UNAVAILABLE, "request_cancelled", "request cancelled"};
}

std::optional<ErrorInfo> SearchRequest::setFailure(ErrorKind fallback, const std::exception_ptr& escape,
                                                  const std::exception* caught) {
  std::lock_guard lock(mutex);
  if (lastResponse && lastResponse->proto.error) return std::nullopt;
  auto info = failureInfo(control, fallback, escape, caught);
  setErrorLocked(info);
  return info;
}

void SearchRequest::setError(const ErrorInfo& info) {
  std::lock_guard<std::mutex> lock(mutex);
  setErrorLocked(info);
}

void SearchRequest::setErrorLocked(const ErrorInfo& info) {
  if (lastResponse == nullptr) lastResponse = SearchResponse::create(*this, true);
  if (lastResponse->proto.error.has_value()) return;  // the first failure wins
  if (info.kind == ErrorKind::RESOURCE_EXHAUSTED)
    engine.metrics().add(MetricCounter::SEARCH_RESOURCE_EXHAUSTED);
  lastResponse->proto.error = api::build::arenaError(lastResponse->mr, info);
  lastResponse->proto.ops = {};
}

} // namespace luxir
