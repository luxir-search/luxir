// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include <cstring>
#include <format>
#include <algorithm>
#include <limits>
#include <variant>
#include <optional>

#include "luxir/api/padded_input.h"
#include "luxir/api/settings_merge.h"
#include "luxir/index/CommitSnapshot.h"
#include "luxir/store/Directory.h"
#include "luxir/store/IncarnationState.h"

#include "SearchEngine.h"
#include "SearchShape.h"
#include "luxir/store/ReadScopeBinding.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/server/CommitWaits.h"
#include "luxir/util/BackgroundGate.h"
#include "luxir/server/MemoryPressure.h"
#include "ProtobufSearchParser.h"
#include "luxir/search/ops/RootOp.h"
#include "luxir/reader/SkipStats.h"
#include "luxir/util/ErrorLog.h"
#include "luxir/util/Signal.h"

namespace luxir {

SearchEngine::SearchEngine(LuxirNode& node)
    : node(node), requestMemory((size_t)std::max<int64_t>(0, node.getConfig().search.node_request_memory_max_bytes)),
      scheduler(node.getTaskArena(), node.getWorkers(), (uint64_t)node.getConfig().search.cheap_max_us) {
  if (auto* cache = node.collections().storage().find<CacheDirFactory>()) readPinLimit = cache->requestPinBytes();
}

namespace {

// "name:kind,..." for the in-flight table, truncated to its field.
void summarizeOps(const ReqProto& proto, char (&out)[InflightRegistry::kOperationBytes]) {
  size_t n = 0;
  auto append = [&](std::string_view text) {
    size_t take = std::min(text.size(), sizeof(out) - 1 - n);
    memcpy(out + n, text.data(), take);
    n += take;
  };
  for (const auto& [name, op] : proto.ops) {
    if (n) append(",");
    append(name);
    append(":");
    append(op->kind.index() == 0 ? "none" : api::searchOpArms[op->kind.index()]);
  }
  out[n] = '\0';
}

void decodeSettings(api::TopDocs& list, const std::vector<std::byte>& bytes, std::pmr::memory_resource& mr) {
  auto data = std::span(bytes).first(bytes.size() - api::PADDED_PROTO_INPUT_BYTES);
  if (!api::decode(list, data, mr)) {
    throw ApiError(ErrorKind::INTERNAL, "internal", "failed to decode stored search settings");
  }
}

class PreparationRequest final : public SearchRequest {
public:
  std::string* requestJson = nullptr;

  using SearchRequest::SearchRequest;
  ReplyStatus reply(SearchResponse&) override { return ReplyStatus::OK; }

  void onSettingsResolved() override {
    if (!requestJson) return;
    auto resolved = proto;
    resolved.ops = ops();
    if (!api::write_json(resolved, *requestJson)) {
      throw ApiError(ErrorKind::INTERNAL, "internal", "failed to serialize resolved request");
    }
  }
};

} // namespace

const SearchConfig& SearchEngine::searchConfig() const {
  return node.getConfig().search;
}

RootOp* SearchEngine::prepare(SearchRequest& req) {
  Signal::emit("searchPrepare", &req);
  if (!req.timeZone) throw RequestError(req.timeZoneError);
  if (req.maxParallel > 1 || req.maxParallel < -2) {
    throw RequestError(
      "max_parallel must be 0 (adaptive), 1 (serial on an arena worker), "
      "-1 (publish every sibling), or -2 (serial inline)");
  }
  getResources(req);
  if (!req.resolvedOps) {
    auto lookup = [&](std::string_view list, std::string_view name, api::TopDocs& stored) {
      auto found = req.schema->searchSettings.find(name);
      if (found == req.schema->searchSettings.end()) {
        throw RequestError(std::format("List '{}': unknown search settings '{}'", list, name));
      }
      decodeSettings(stored, found->second, req.requestPool);
    };
    req.resolvedOps = api::resolveSettings(req.proto.ops, lookup, req.requestPool);
    req.onSettingsResolved();
  }
  if (!req.lastResponse) req.lastResponse = SearchResponse::create(req, true);

  auto* root = ProtobufSearchParser(req).parse();
  req.materialize();
  root->init();
  return root;
}

SearchEngine::Explanation SearchEngine::explain(const ReqProto& proto, std::string tenant) {
  // An expr splices its expansion into the request. Give preparation a
  // disposable deep copy so its pool can die without changing caller views.
  std::pmr::monotonic_buffer_resource source;
  std::vector<std::byte> encoded;
  ReqProto copy;
  if (!api::encode(proto, encoded)
      || !api::decode(copy, api::copyToPaddedInput(encoded, source), source)) {
    throw ApiError(ErrorKind::INTERNAL, "internal", "failed to copy explain request");
  }
  Explanation result;
  google::protobuf::Arena arena;
  auto* req = arenaCreate<PreparationRequest>(arena, *this, copy, arena);
  req->maxParallel = proto.max_parallel;
  req->tenant = std::move(tenant);
  req->resolvedFields = &result.notes;
  req->requestJson = &result.request;
  ReadFrameBinding binding({&req->readScope, &req->control});
  try {
    prepare(*req);
  } catch (const std::exception& e) {
    auto info = classifyException(e, ErrorKind::INVALID_REQUEST);
    if (req->addSettingsContext(info)) throw ApiError(info);
    throw;
  }
  return result;
}

void SearchEngine::checkSettings(const std::shared_ptr<Schema>& candidate, const Schema* current,
                                 std::string_view tenant) {
  if (candidate->searchSettings.empty()) return;
  RAMDir directory;
  IncarnationState::create(directory);
  auto emptyReader = [&](std::shared_ptr<Schema> schema) {
    CommitSnapshot snapshot{};
    snapshot.schema = std::move(schema);
    return std::make_shared<IndexReader>(directory, snapshot);
  };
  auto nextReader = emptyReader(candidate);
  std::shared_ptr<IndexReader> currentReader;
  auto check = [&](std::string_view name, const std::vector<std::byte>& encoded,
                   const std::shared_ptr<IndexReader>& reader) -> std::optional<std::string> {
    bool hasQuery = false;
    auto prepareSample = [&](bool addBox) -> std::optional<std::string> {
      std::pmr::monotonic_buffer_resource source;
      api::SearchOp op;
      auto& list = op.kind.emplace<api::TopDocs>();
      decodeSettings(list, encoded, source);
      hasQuery = list.query.has_value();
      api::sampleSettingsQueries(list, addBox, source);
      std::pair<std::string_view, hpp_proto::indirect_view<api::SearchOp>> entry{name, &op};
      ReqProto proto;
      proto.ops = std::span<const decltype(entry)>(&entry, 1);
      google::protobuf::Arena arena;
      auto* req = arenaCreate<PreparationRequest>(arena, *this, proto, arena);
      req->reader = reader;
      req->tenant = tenant;
      req->checkingSettings = true;
      ReadFrameBinding binding({&req->readScope, &req->control});
      try {
        prepare(*req);
        return std::nullopt;
      } catch (const std::exception& e) {
        auto info = classifyException(e, ErrorKind::INVALID_REQUEST);
        if (info.kind != ErrorKind::INVALID_REQUEST) throw;
        return info.message;
      }
    };
    auto error = prepareSample(false);
    if (error && !hasQuery && !prepareSample(true)) return std::nullopt;
    return error;
  };
  for (const auto& [name, bytes] : candidate->searchSettings) {
    auto error = check(name, bytes, nextReader);
    if (!error) continue;
    auto message = std::format("Search settings '{}': {}", name, *error);
    // An unchanged entry that failed before does not stand in the way of other changes.
    if (current) {
      auto old = current->searchSettings.find(name);
      if (old != current->searchSettings.end() && old->second == bytes) {
        // The schema transaction keeps current alive until all checks finish.
        if (!currentReader) currentReader = emptyReader(
            std::shared_ptr<Schema>(std::shared_ptr<Schema>{}, const_cast<Schema*>(current)));
        if (check(name, old->second, currentReader)) {
          candidate->updateWarnings.emplace_back("invalid_search_settings", std::move(message));
          continue;
        }
      }
    }
    throw SchemaError(message);
  }
}

Metrics& SearchEngine::metrics() const { return *node.metrics; }

void SearchEngine::runBody(SearchRequest& req) {
  MetricScope execution(*node.metrics, metricActivity(MetricStage::SEARCH_EXECUTION));
  ReadFrameBinding binding({&req.readScope, &req.control});
  std::optional<FanoutScope> tasks;
  std::optional<FanoutCreditScope> credit;
  // SkipStats counters are single-threaded; adaptive instrumented runs stay serial.
  if (req.maxParallel == -1 || (req.maxParallel == 0 && !SkipStats::enabled)) {
    req.tg = &tasks.emplace(&node.getTaskArena(),
        req.maxParallel == -1 ? FanoutPolicy::EVERY : FanoutPolicy::ADAPTIVE);
    credit.emplace(execution.startNs());
  }
  // Until the calculators start, an unclassified failure is the request's
  // fault: parsers and planners reject authored input with bare exceptions.
  // Once execution is under way it is the engine's.  Throw sites that know
  // better say so with an ApiError, which classifies itself in either phase.
  ErrorKind fallback = ErrorKind::INVALID_REQUEST;
  auto report = [&](const std::exception_ptr& escape = {}, const std::exception* caught = nullptr) {
    if (auto info = req.setFailure(fallback, escape, caught)) {
      if (info->kind == ErrorKind::INTERNAL) {
        LOG_DEFERRED(&req.deferredLogs, err, "Search request failed: tenant='{}' collection='{}' request_id='{}': {}",
                     req.tenant, req.proto.collection, req.proto.request_id, info->message);
      } else {
        // Rejections are the client's doing and can arrive in storms: rate-limit them.
        LOG_LIMITED_DEFERRED(&req.deferredLogs, warn,
                             "Search request rejected ({}): tenant='{}' collection='{}' request_id='{}': {}",
                             info->code, req.tenant, req.proto.collection, req.proto.request_id, info->message);
      }
    }
  };
  auto drain = [&] {
    // The handler has recorded the escape before joining any sibling on a fill.
    if (!req.tg) return;
    req.tg->cancel();
    try { req.tg->join(); }
    catch (const RequestInterrupted& stop) { req.control.taskFailed(stop); }
    catch (...) { req.control.taskFailed(std::current_exception()); }
  };
  try {
    req.control.check();
    if (!req.repeats.empty()) {
      auto* last = static_cast<RootOp::Calc*>(req.rootCalc.get());
      for (const auto* list : req.repeats) last->drop(list->name);
      req.beginRound();
    }
    auto* root = prepare(req);
    std::unique_ptr<RootOp::Calc> calc(root->createCalculator(nullptr, -1));
    calc->earlier = std::move(req.rootCalc);
    // The request owns the calculator tree: a flow-controlled emitter can
    // outlive this function, and its callbacks reach into collector output and
    // the getTarget chain.  Released in done().
    auto* rootCalc = calc.get();
    req.rootCalc = std::move(calc);
    fallback = ErrorKind::INTERNAL;
    auto wait = [&] {
      bool published = req.tg->published();
      uint64_t start = published ? TaskClock{}() : 0;
      auto finish = scope_guard([&] {
        if (published) {
          fanoutShareWaitNsSum.fetch_add(TaskClock{}() - start, std::memory_order_relaxed);
          fanoutShareWaitCount.fetch_add(1, std::memory_order_relaxed);
        }
      });
      req.tg->join();
    };
    rootCalc->start(req.tg);

    if (req.tg) {
      LOG_TRACE("SearchRequest: waiting for task group to finish for req={}", (void*)&req);
      wait();
      LOG_TRACE("SearchRequest: DONE! will call reply next. req={}", (void*)&req);
      if (req.tg->getPolicy() == FanoutPolicy::ADAPTIVE && req.tg->treeHasPublished()) {
        fanoutParallelSearches.fetch_add(1, std::memory_order_relaxed);
      }
    }
    if (req.control.observe() != RequestControl::StopReason::NONE) [[unlikely]] report();
  } catch (const RequestInterrupted& stop) {
    req.control.taskFailed(stop);
    drain();
    report();
  } catch (const std::exception& caught) {
    auto error = std::current_exception();
    req.control.taskFailed(error);
    drain();
    report(error, &caught);
  } catch (...) {
    auto error = std::current_exception();
    req.control.taskFailed(error);
    drain();
    report(error);
  }

  if (auto* root = req.round.logicalRoot) {
    for (auto& segment : req.reader->segments()) root->releaseSegmentState(segment);
  }
  // The fan-out scope is stack-owned; the read scope belongs to the request.
  req.tg = nullptr;
  execution.finish();
}

// Completes a request whose body never ran with exactly one final reply.  If
// even the error response cannot be built, the transport terminates the
// request instead (failDelivery).
static void failUnstarted(SearchRequest& req) noexcept {
  try {
    req.fail(currentExceptionInfo(ErrorKind::INTERNAL));
  } catch (...) {
    req.failDelivery();
  }
}

template<class Run>
static void enqueue(SearchRequest& req, Run run) {
  try {
    Signal::emit("searchEnqueue");
    // Isolation also covers waits outside the request's fan-out scope.
    req.engine.getNode().getTaskArena().enqueue([run] { oneapi::tbb::this_task_arena::isolate(run); });
  } catch (...) {
    // Nothing was queued: complete the request here so its transport still
    // sees exactly one final reply.
    failUnstarted(req);
  }
}

void SearchEngine::enqueueSubmit(SearchRequest& req, int32_t maxParallel) {
  auto run = [this, &req, maxParallel] { submit(req, maxParallel); };
  if (!req.shape) {
    enqueue(req, run);
    return;
  }
  try {
    Signal::emit("searchEnqueue");
    if (scheduler.cheap(req.shape)) {
      req.placement = MetricStage::SEARCH_LIGHT_WAIT;
      scheduler.runLight(run);
    } else {
      req.placement = MetricStage::SEARCH_FAIR_WAIT;
      scheduler.enqueue(LuxirNode::target(req.tenant, req.proto.collection).label(), run);
    }
  } catch (...) {
    failUnstarted(req);
  }
}

void SearchEngine::enqueueRounds(SearchRequest& req) {
  enqueue(req, [this, &req] { runRounds(req); });
}

void SearchEngine::dispatch(SearchRequest& req, int32_t maxParallel, Receiver receiver) {
  bool runOnReceiver;
  try {
    req.counting = true;
    req.submitted = std::chrono::steady_clock::now();
    req.ready = req.submitted;
    metrics().start(metricActivity(MetricStage::SEARCH));
    {
      char operation[InflightRegistry::kOperationBytes];
      summarizeOps(req.proto, operation);
      req.inflight = node.inflight().track({
          .tenant = req.tenant.empty() ? CollectionId::kDefaultTenant : std::string_view(req.tenant),
          .collection = req.proto.collection.empty() ? LuxirNode::kDefaultCollectionName : req.proto.collection,
          .requestId = req.proto.request_id, .operation = operation, .maxParallel = maxParallel,
          .kind = InflightKind::SEARCH, .transport = req.transport, .phase = InflightPhase::QUEUED});
    }
    if (auto rejected = node.getMemoryPressure().admit(MemoryPressure::Work::SEARCH)) {
      req.fail(*rejected);
      return;
    }
    if (receiver != Receiver::MAY_EXECUTE && scheduler.enabled()) req.shape = searchShape(req.tenant, req.proto);
    if (!req.proto.min_commit.empty()) {
      try {
        auto floor = CommitId::parse(req.proto.min_commit);
        auto collection = LuxirNode::target(req.tenant, req.proto.collection);
        auto& waits = node.getCommitWaits();
        waits.awaitCommit(std::move(collection), std::move(floor),
            waits.deadlineAfter(req.proto.min_commit_timeout_ms.value_or(30000)), req.control.stopToken(),
            [this, &req, maxParallel](CommitWaits::CommitResult result) {
              if (!result.error) {
                req.floorCollection = result.collection;
                req.ready = std::chrono::steady_clock::now();
                enqueueSubmit(req, maxParallel);
                return;
              }
              // CommitWaits swallows a throw from here, which would strand the
              // request: if the enqueue fails, fail the request on this thread.
              auto fail = [&req, error = *result.error]() noexcept {
                try {
                  req.fail(error);
                } catch (...) {
                  req.failDelivery();
                }
              };
              try {
                node.getTaskArena().enqueue(fail);  // copies; fail stays valid if this throws
              } catch (...) {
                fail();
              }
            });
        return;

      } catch (const std::exception& e) {
        req.fail(classifyException(e, ErrorKind::INVALID_REQUEST));
        return;
      }
    }
    runOnReceiver = receiver != Receiver::OFFLOAD && maxParallel != 1;
    if (runOnReceiver && req.shape) {
      runOnReceiver = maxParallel != 0 || scheduler.cheap(req.shape);
      if (runOnReceiver) {
        scheduler.countReceiver();
        req.placement = MetricStage::SEARCH_RECEIVER_HELD;
      }
    }
  } catch (...) {
    failUnstarted(req);
    return;
  }
  if (!runOnReceiver) {
    enqueueSubmit(req, maxParallel);
  } else {
    submit(req, maxParallel);
  }
}

void SearchEngine::submit(SearchRequest& req, int32_t maxParallel) {
  // Ideas: we could keep track of executing requests here, and provide ways to list / cancel them?
  req.maxParallel = maxParallel;
  if (req.counting) {
    node.metrics->complete(metricActivity(MetricStage::SEARCH_QUEUE_WAIT), MetricOutcome::OK, nanosSince(req.ready));
    if (req.placement && *req.placement != MetricStage::SEARCH_RECEIVER_HELD) {
      node.metrics->complete(metricActivity(*req.placement), MetricOutcome::OK, nanosSince(req.ready));
    }
  }
  req.inflight.phase(InflightPhase::RUNNING);
  // Before any read: the sources of this request's cold reads see its deadline and stop token.
  req.readContext->stop = req.control.stopToken();
  req.readContext->deadline = req.control.stopDeadline();
  if (!req.shape) {
    runRounds(req);
    return;
  }
  // The request may be gone when its rounds have run.
  auto shape = req.shape;
  bool onReceiver = req.placement == MetricStage::SEARCH_RECEIVER_HELD;
  auto started = std::chrono::steady_clock::now();
  auto held = threadHeldNanos();
  // One that failed, say as its deadline passed in the queue, may have done
  // little of its work.
  bool complete = runRounds(req);
  scheduler.learn(shape, threadHeldNanos() - held, complete);
  if (onReceiver) {
    node.metrics->complete(metricActivity(MetricStage::SEARCH_RECEIVER_HELD), MetricOutcome::OK, nanosSince(started));
  }
}

bool SearchEngine::runRounds(SearchRequest& req) {
  LoadScope load(LoadKind::REQUEST);
  SearchActivity::Scope searching;  // narrows background work (BackgroundGate)
  // Paused emitters hand off to the last stream. Otherwise bodyDone() sends
  // the final response and may delete the request.
  bool ok;
  do {
    runBody(req);
    std::lock_guard lock(req.mutex);
    ok = req.lastResponse && !req.lastResponse->proto.error;
  } while (req.bodyDone());
  return ok;
}

void SearchEngine::getResources(SearchRequest& req) {
  if (!req.reader) {
    // look up the correct index reader and the associated schema
    auto& request = req.proto;
    auto& node = req.engine.node;
    auto collection = req.floorCollection ? req.floorCollection : node.getCollection(LuxirNode::target(req.tenant, request.collection));
    req.collectionMetrics = collection->sharedMetrics();

    // get the index reader
    // The API freshness tolerance is milliseconds; the reader clock domain is
    // microseconds (commit times).  Saturate: an absurd tolerance means "any".
    constexpr uint64_t maxUs = std::numeric_limits<uint64_t>::max();
    uint64_t freshnessUs = request.freshness_ms > maxUs / 1000
        ? maxUs : request.freshness_ms * 1000;
    // A reopen in progress holds this worker only until the request's deadline
    // or cancellation; past either the published reader serves, and the
    // request's own stop checks end it. A min_commit request that still sees
    // an older reader then fails stale_replica below.
    auto deadline = req.control.stopDeadline();
    const auto& stop = req.control.stopToken();
    req.reader = collection->getReaderManager().getReader(freshnessUs, deadline, stop);
    if (!request.min_commit.empty()) {
      auto floor = CommitId::parse(request.min_commit);
      if (req.reader->incarnation() != floor.incarnation || req.reader->commitId() < floor.index_gen)
        req.reader = collection->getReaderManager().getReader(0, deadline, stop);
      if (req.reader->incarnation() != floor.incarnation) throw ApiError(ErrorKind::FAILED_PRECONDITION,
          "commit_incarnation_mismatch", "min_commit belongs to a different collection incarnation");
      if (req.reader->commitId() < floor.index_gen) throw ApiError(ErrorKind::UNAVAILABLE,
          "stale_replica", "reader is older than min_commit");
    }
  }
  if (!req.filterUses) {
    req.schema = req.reader->schema();
    req.filterUses = std::make_shared<FilterCache::UseRegistry>(req.reader->filterCache(), *req.reader);
  }
}


} // namespace luxir
