// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "luxir/server/ReplicationSource.h"
#include "CommitWaits.h"
#include "luxir/util/BackgroundGate.h"
#include "LuxirNode.h"
#include "luxir/search/WordRows.h"
#include "luxir/search/ColumnCodes.h"
#include "BucketSyncer.h"
#include "ReplicationFollower.h"
#include "Scrubber.h"
#include "Stats.h"
#include "UpdateSubmission.h"
#include "luxir/api/build.h"
#include "luxir/api/luxir_types.hpp"
#include <format>
#include "luxir/plugin/Plugin.h"
#include "luxir/util/ApiError.h"
#include "luxir/util/DateTime.h"
#include "luxir/util/Uuid.h"
#include "luxir/util/log.h"
#include "oneapi/tbb/global_control.h"

#include <omp.h>
#include <unistd.h>

namespace luxir {

void PluginNodeStates::create(LuxirNode& node, const PluginRegistry& plugins) {
  if (!states.empty()) throw std::logic_error("plugin node states have already been created");
  {
    std::unique_lock lock(mutex);
    states.reserve(plugins.plugins().size());
  }
  try {
    for (const auto& plugin : plugins.plugins()) {
      // Constructed unlisted: its hooks are asked once it is complete.
      auto state = plugin->createNodeState(node);
      std::unique_lock lock(mutex);
      states.emplace_back(plugin->info().name, std::move(state));
      listed.store(states.size(), std::memory_order_release);
    }
  } catch (...) {
    clear();
    throw;
  }
}

void PluginNodeStates::clear() noexcept {
  while (true) {
    std::unique_ptr<PluginNodeState> state;
    {
      // Unlisted once no hook call holds the list, then destroyed outside the
      // lock: its threads may still submit updates the remaining states check.
      std::unique_lock lock(mutex);
      if (states.empty()) return;
      state = std::move(states.back().second);
      states.pop_back();
      listed.store(states.size(), std::memory_order_release);
    }
    state.reset();
  }
}

bool PluginNodeStates::empty() const { return listed.load(std::memory_order_acquire) == 0; }

PluginNodeState* PluginNodeStates::find(std::string_view name) const {
  std::shared_lock lock(mutex);
  for (const auto& [key, state] : states) {
    if (key == name) return state.get();
  }
  return nullptr;
}

bool PluginNodeStates::checkWriterPrecondition(const CollectionId& id, std::string_view precondition) const {
  if (empty()) return false;
  std::shared_lock lock(mutex);
  for (const auto& [key, state] : states) {
    if (state && state->checkWriterPrecondition(id, precondition)) return true;
  }
  return false;
}

void PluginNodeStates::checkUpdate(const CollectionId& id) const {
  if (empty()) return;
  std::shared_lock lock(mutex);
  for (const auto& [key, state] : states) {
    if (state) state->checkUpdate(id);
  }
}

void LuxirNode::checkWriterPrecondition(const CollectionId& id, std::string_view precondition) const {
  if (precondition.empty()) return;
  if (!pluginStates.checkWriterPrecondition(id, precondition)) {
    // Nothing here can tell whether it holds: admitting the request could
    // apply it on a writer the caller did not mean.
    throw ApiError(ErrorKind::FAILED_PRECONDITION, "writer_precondition_unchecked",
                   "no plugin on this node checks the writer precondition of collection '" + id.label() + "'");
  }
}

// One arena slot per thread that enters the task arena from outside: each
// HTTP shard of the configured listeners (the admin one has a single shard), plus
// the embedding (main or test) thread, and each light thread of the search
// scheduler (as many as workers).
// gRPC threads never enter: they enqueue their work.
static int lightSearchThreads(const LuxirConfig& config, int workers) {
  return config.search.cheap_max_us > 0 ? workers : 0;
}
static int reservedArenaSlots(const LuxirConfig& config, int workers) {
  const auto& server = config.server;
  int shards = 0;
  if (server.http.enabled) {
    shards = server.http.resolveThreads() * (server.search.http_port ? 2 : 1) + (server.admin.combined ? 0 : 1);
  }
  return shards + 1 + lightSearchThreads(config, workers);
}

// TBB's global pool lends at most max_allowed_parallelism - 1 workers to all
// arenas, and that defaults to the affinity width: one CPU is kept for a
// master thread, as in a default arena.  Arena slots past it stay empty, so a
// node whose workers fill every CPU (the small-node default) would still get
// one fewer.  Raise the pool to the widest node's workers.  It is never
// lowered: each arena caps its own concurrency, and a global_control lowers
// the limit for every arena in the process (the smallest active value wins),
// so a narrow node must not starve a wider one.  The high-water mark is kept
// here rather than read from active_value(), which also reflects controls this
// function does not own.  Leaked on purpose: a static would be destroyed after
// the TBB runtime may have shut down.
static void ensureWorkerPool(int workers) {
  using oneapi::tbb::global_control;
  static std::mutex mutex;
  static global_control* control = nullptr;
  static std::size_t raised = (std::size_t)std::max(1, oneapi::tbb::info::default_concurrency());
  std::lock_guard<std::mutex> lock(mutex);
  std::size_t wanted = (std::size_t)workers + 1;
  if (wanted <= raised) return;
  auto* next = new global_control(global_control::max_allowed_parallelism, wanted);
  delete control;  // the smaller limit holds until here
  control = next;
  raised = wanted;
}

LuxirNode::ArenaEntrants::ArenaEntrants(LuxirNode& node, int n, std::string_view server)
  : node(node), n(n) {
  int total = node.arenaEntrants.fetch_add(n, std::memory_order_relaxed) + n;
  if (total > node.reservedSlots) {
    LOG_WARN("{} with {} threads brings task arena entrants to {}, past the {} reserved slots; "
             "excess entrants can block behind arena work",
             server, n, total, node.reservedSlots);
  }
}

void LuxirNode::ArenaThreadNamer::on_scheduler_entry(bool worker) {
  omp_set_num_threads(1);
  if (!worker) return;
  if (loadActivity) loadActivity->begin(LoadRegistry::local());
  char name[16];
  snprintf(name, sizeof(name), "%s%d", prefix,
           oneapi::tbb::this_task_arena::current_thread_index() - reservedSlots);
  nameThisThread(name);
}

void LuxirNode::ArenaThreadNamer::on_scheduler_exit(bool worker) {
  if (worker && loadActivity) loadActivity->end(LoadRegistry::local());
}

// host:port of the listener, so a restarted node keeps its identity (and a
// follower its acknowledgment rows). Without a fixed port, a per-process id.
static std::string defaultNodeId(const ServerConfig& server, bool& random) {
  int port = server.http.enabled ? server.http.port : server.grpc.port;
  char host[256] = {};
  if (port <= 0 || ::gethostname(host, sizeof(host) - 1) != 0 || !*host) {
    random = true;
    return newUuid();
  }
  return std::string(host) + ":" + std::to_string(port);
}

namespace {
class NodeCollectionEvents final : public CollectionEvents {
  std::shared_ptr<ReplicationSource> source;
  std::shared_ptr<CommitWaits> waits;
  BucketSyncer* bucket = nullptr; // Set when bucket sync is configured. Its worker joins before the collections go away.
public:
  NodeCollectionEvents(std::shared_ptr<ReplicationSource> source, std::shared_ptr<CommitWaits> waits)
      : source(std::move(source)), waits(std::move(waits)) {}
  void setBucket(BucketSyncer& value) { bucket = &value; }
  void registered(const CollectionId& id, const std::shared_ptr<Collection>& collection, uint64_t revision) noexcept override {
    waits->registered(id, collection, revision);
    source->registered(id, collection, revision);
    if (bucket) bucket->changed(id.tenant);
  }
  void remapped(std::string_view tenant, uint64_t revision, std::span<const Binding> changes) noexcept override {
    source->remapped(tenant, revision, changes);
    waits->remapped(tenant, revision, changes);
    if (bucket) bucket->changed(tenant);
  }
  void updated(const CollectionId& id, const Collection& collection,
               const CommitSnapshotRegistry* registry) noexcept override {
    waits->updated(id, collection);
    source->updated(id, collection);
    if (bucket) bucket->updated(id, registry);
  }
  void removed(const CollectionId& id, uint64_t revision) noexcept override {
    waits->removed(id, revision);
    source->removed(id, revision);
    if (bucket) bucket->changed(id.tenant);
  }
};
}  // namespace

LuxirNode::LuxirNode(LuxirConfig config, Mode mode, Now clock, std::shared_ptr<ObjectStore> bucketTransport)
  : config(std::move(config)), mode(mode), clock(std::move(clock)), workers(std::max(1, this->config.server.resolveWorkers())),
    controlThreads(std::max(1, this->config.server.control_threads)),
    pluginControlThreads(std::max(1, this->config.server.plugin_control_threads)),
    reservedSlots(reservedArenaSlots(this->config, workers)),
    arenaEntrants(1 + lightSearchThreads(this->config, workers)),
    taskArena(workers + reservedSlots, reservedSlots,
              oneapi::tbb::task_arena::priority::normal, oneapi::tbb::task_arena::leave_policy::fast),
    indexArena(workers + 1 + controlThreads + pluginControlThreads, 1 + controlThreads + pluginControlThreads,
               oneapi::tbb::task_arena::priority::low),
    wordRows(std::make_shared<WordRowsCache>(indexArena, metrics)),
    columnCodes(std::make_shared<ColumnCodesCache>(indexArena, metrics)) {
  if (this->config.node.id.empty()) this->config.node.id = defaultNodeId(this->config.server, this->config.node.random);
  this->config.node.validate();
  if (!this->config.read_only) lifetime = newUuid();
  ensureWorkerPool(workers + 1);
  // Process-wide, like the worker pool: the last node constructed sets it.
  BackgroundGate::configure(this->config.index.resolveBackgroundThreads(workers));
  control = std::make_unique<ControlExecutor>(controlThreads);
  pluginControl = std::make_unique<ControlExecutor>(pluginControlThreads, 0, "luxir_pctl_");
  if (following() && this->config.read_only) throw std::invalid_argument("replication.source cannot be combined with read-only");
  // A config assembled in code (tests, embedding) has not been through
  // normalize(), so resolve the RAM sentinels here too - before the writers
  // opened below take a pointer to the budget.
  this->config.resolveRamBudgets();
  this->config.server.validate();
  auto& replicationConfig = this->config.replication;
  replicationConfig.validate();
  replication = std::make_shared<ReplicationSource>(std::chrono::milliseconds(
      replicationConfig.follower_timeout_ms), this->clock, replicationConfig.max_acknowledgments);
  commitWaits = std::make_shared<CommitWaits>(*replication, following(), this->clock);
  replication->onAcknowledgmentsChanged([weak = std::weak_ptr(commitWaits)](const CollectionId* id) {
    if (auto waits = weak.lock()) waits->acknowledged(id);
  });
  auto hasBucket = this->config.bucket_sync.enabled();
  if (hasBucket && (this->config.read_only || following() || this->config.store.backend != "fs")) {
    throw std::invalid_argument("bucket sync requires a local exclusive fs writer");
  }
  auto nodeEvents = std::make_shared<NodeCollectionEvents>(replication, commitWaits);
  events = nodeEvents;
  indexRamBudget.setTotalBytes(this->config.index.max_ram_mb * 1024 * 1024);
  termHeads->setMaxBytes((size_t)this->config.search.fuzzy_tables_max_bytes);
  wordRows->setMaxBytes((size_t)this->config.search.word_rows_max_bytes);
  columnCodes->setMaxBytes((size_t)this->config.search.column_codes_max_bytes);
  updateAdmission.setLimits(this->config.ingest.max_inflight_updates, this->config.ingest.max_inflight_update_bytes);
  submissionGate = std::make_shared<UpdateSubmissionGate>(this);
  preWarmTimeZoneDatabase();
  collections_ = std::make_unique<Collections>(this->config, lifetime, *events, indexRamBudget, indexArena,
                                               termHeads, wordRows, columnCodes, metrics, this->clock);
  {
    // The storage owns the directory now (write lock), so no other process
    // shares the request file.
    InflightRegistry::Options inflightOptions;
    if (auto* fs = collections_->storage().find<FSDirFactory>()) inflightOptions.directory = fs->nodePrivatePath();
    if (!inflightOptions.directory.empty()) inflightOptions.cgroupDirectory = cgroupDirectoryPath();
    inflightRegistry = std::make_unique<InflightRegistry>(std::move(inflightOptions));
    inflightRegistry->holdPrevious();
    if (const auto& exit = inflightRegistry->previousExit()) LOG_WARN("{}", exit->describe());
  }

  if (collections_->storage().freshness.enabled()) commitWaits->onFloorParked([this] { collections_->refreshSoon(); });
  if (hasBucket) {
    auto& storage = collections_->storage();
    if (!storage.exclusive() || storage.diskPath().empty()) {
      throw std::invalid_argument("bucket sync requires an exclusive on-disk writer");
    }
    bucketSyncer = std::make_unique<BucketSyncer>(*collections_, this->config.bucket_sync, this->clock, std::move(bucketTransport));
    commitWaits->setBucket(*bucketSyncer);
    bucketSyncer->onPublication([weak = std::weak_ptr(commitWaits)](std::optional<std::string_view> tenant) {
      if (auto waits = weak.lock()) waits->bucketChanged(tenant);
    });
    nodeEvents->setBucket(*bucketSyncer);
  }

  if (following()) {
    // The follower first checks that it owns the data directory.
    follower = std::make_unique<ReplicationFollower>(*this);
    follower->seed(collections_->open(Collections::Role::FOLLOWER));
  } else {
    // A follower directory becomes a writer only through offline promotion,
    // which completes for every collection before any writer opens one.
    // Only durable node metadata can outlive a follower process.
    if (!this->config.read_only) {
      auto nodeDir = collections_->storage().directory(StorageRoot::NODE_PRIVATE, "");
      if (nodeDir->openFile("replication.json")) {
        throw std::runtime_error("Follower data directory (" + collections_->storage().describe()
                                 + "): run 'luxir promote' on it to make it a writer");
      }
    }
    if (this->config.read_only && collections_->storage().sharedReads()) {
      collections_->refreshSharedStorage(*control, true).get();
    } else {
      collections_->open(this->config.read_only ? Collections::Role::READ_ONLY : Collections::Role::WRITER);
    }
  }
  searchEngine = std::make_unique<SearchEngine>(*this);
  memoryPressure = std::make_unique<MemoryPressure>(this->config.server, indexRamBudget,
                                                    this->config.index.max_ram_mb * 1024 * 1024);
  scrubber = std::make_unique<Scrubber>(*this);
  if (mode == Mode::SERVE) scrubber->start();
  if (follower && mode == Mode::SERVE) follower->start();
  pluginStates.create(*this, PluginRegistry::global());
  // The writers ask the plugin states' update gate through Collections. A
  // node without plugin states installs nothing: its writers pay one flag
  // load per update request.
  if (!pluginStates.empty()) {
    collections_->setUpdateGate([this](const CollectionId& id) { pluginStates.checkUpdate(id); });
  }
  try {
    collections_->startRefresh(*control, mode == Mode::SERVE);
    if (bucketSyncer) bucketSyncer->start();
    if (mode == Mode::SERVE) inflightRegistry->served();
  } catch (...) {
    // No destructor runs: the states go before the writers that ask the gate.
    collections_->setUpdateGate(nullptr);
    throw;
  }
}

LuxirNode::~LuxirNode() {
  memoryPressure.reset();
  if (bucketSyncer) bucketSyncer->stop();
  // Complete pending waits while they can still enqueue replies. A control
  // task registering a wait during the drain gets an immediate cancellation.
  commitWaits->close();
  // Construction can fail before there is one.
  if (searchEngine) searchEngine->stopScheduling();
  // Drain before tearing down the node state used by queued control work.
  // Plugin routes first: one may still queue engine control work.
  pluginControl->stop();
  collections_->stopRefresh();
  control->stop();
  // The writers outlive the plugin states (members below): detach the gate
  // first. This returns once no writer is inside a gate call.
  collections_->setUpdateGate(nullptr);
  pluginStates.clear();
  {
    const std::unique_lock lock(submissionGate->mutex);
    submissionGate->node = nullptr;
  }
  scrubber->stop();
  if (follower) follower->stop();
  termHeads->stop();
  wordRows->stop();
  columnCodes->stop();
  // The data directory lock goes with the members below.
  inflightRegistry->markClean();
}

std::shared_ptr<Collection> LuxirNode::checkLoaded(std::shared_ptr<Collection> collection) {
  if (collection) {
    auto reason = collection->getUnavailableReason();
    if (!reason.empty()) throw CollectionUnavailableError(
        "collection '" + collection->getId().label() + "' is unavailable: " + reason);
  }
  return collection;
}

CollectionId LuxirNode::target(std::string_view tenant, std::string_view name) {
  return {std::string(tenant.empty() ? CollectionId::kDefaultTenant : tenant),
          std::string(name.empty() ? kDefaultCollectionName : name)};
}

std::shared_ptr<Collection> LuxirNode::getCollection(const CollectionId& id) {
  // Resolution is lookup-only on the hot path: an invalid name can never be in
  // the map, so the validation scan runs only on a miss, to tell "you wrote a
  // name that cannot exist" (INVALID_REQUEST) from "no such collection"
  // (NOT_FOUND) the same way every route does.
  if (auto collection = collections_->get(id)) return checkLoaded(std::move(collection));
  Collections::validate(id);
  throw CollectionNotFoundError("collection '" + id.label() + "' does not exist");
}

bool LuxirNode::keepsSource(const CollectionId& id) {
  try {
    auto collection = collections_->get(id);
    if (!collection) return config.ingest.auto_create_collection && !following() && config.index.source_default;
    if (!collection->getShard()) return false;  // an unavailable placeholder
    return collection->getSchema()->source.enabled;
  } catch (...) {
    return false;
  }
}

std::shared_ptr<Collection> LuxirNode::getOrCreateCollection(const CollectionId& id) {
  if (following()) return getCollection(id);
  return checkLoaded(collections_->getOrCreate(id, config.ingest.auto_create_collection));
}

LuxirNode::SchemaPublication LuxirNode::updateSchema(const CollectionId& id, const api::SchemaDef& def,
    api::SchemaRequest_::Mode mode, std::optional<uint64_t> expectedGeneration) {
  if (readOnly()) throw ReadOnlyError("cannot update schemas on a read-only node");
  // The gate may refuse a request before its target is resolved or created.
  checkUpdate(id);
  auto [collection, snapshot] = collections_->getOrCreateWriter(id,
      !expectedGeneration && !following() && config.ingest.auto_create_collection, {&def, mode, searchEngine.get()});
  if (snapshot) return {id, std::move(snapshot), true};
  snapshot = checkLoaded(collection)->updateSchema(def, mode, expectedGeneration, searchEngine.get());
  return {collection->getId(), std::move(snapshot), false};
}

std::shared_ptr<Collection> LuxirNode::createCollection(const CollectionId& id, const api::SchemaDef* schema) {
  if (following()) throw ReadOnlyError("cannot create collections on a follower");
  return collections_->create(id, schema, searchEngine.get());
}

void LuxirNode::renameCollection(const CollectionId& from, const CollectionId& to) {
  if (following() || config.read_only) throw ReadOnlyError("cannot rename collections on a read-only node or follower");
  collections_->rename(from, to);
}
void LuxirNode::swapCollections(const CollectionId& a, const CollectionId& b, bool allowDifferentSettings) {
  if (following() || config.read_only) throw ReadOnlyError("cannot swap collections on a read-only node or follower");
  collections_->swap(a, b, allowDifferentSettings);
}
std::vector<Collections::SplitPart> LuxirNode::splitCollection(const CollectionId& from, std::span<const CollectionId> to,
                                                              std::string_view key) {
  if (following() || config.read_only) throw ReadOnlyError("cannot split collections on a read-only node or follower");
  return collections_->split(from, to, key);
}

api::SplitCollectionResponse LuxirNode::splitCollection(const api::SplitCollectionRequest& request, std::pmr::memory_resource& mr) {
  auto from = adminTarget(request.tenant, request.from);
  if (!request.to.empty() && request.parts != 0) throw RequestError("split takes either `to` or `parts`, not both");
  std::vector<CollectionId> to;
  for (auto name : request.to) to.push_back(adminTarget(request.tenant, name));
  if (request.to.empty()) {
    if (request.parts > Collections::kMaxSplitParts) throw RequestError(std::format("a split needs 2 to {} parts", Collections::kMaxSplitParts));
    for (uint32_t i = 0; i < request.parts; i++) to.push_back(adminTarget(request.tenant, std::format("{}_{}", request.from, i)));
  }
  auto parts = splitCollection(from, to, request.key);
  api::SplitCollectionResponse response{request.from, {}};
  auto* out = api::build::allocArray(response.parts, parts.size(), mr);
  for (size_t i = 0; i < parts.size(); i++) {
    out[i] = {parts[i].docs, api::build::arenaStr(mr, parts[i].id.name), parts[i].segments};
  }
  return response;
}

void LuxirNode::deleteCollection(const CollectionId& id) {
  if (follower) follower->deleteOrphan(id);
  else collections_->remove(id);
}

void LuxirNode::detachCollection(const CollectionId& id, std::string_view target, bool discard) {
  collections_->detach(id, target, discard);
}

void LuxirNode::closeCollection(const CollectionId& id, bool discard) {
  collections_->close(id, discard);
}

std::shared_ptr<Collection> LuxirNode::attachCollection(const CollectionId& id, bool force) {
  return collections_->attach(id, force);
}

std::shared_ptr<Collection> LuxirNode::attachCollection(const CollectionId& id, Collections::Role role, bool force) {
  return collections_->attach(id, role, force);
}

std::shared_ptr<Collection> LuxirNode::reopenCollection(const CollectionId& id) {
  if (following()) throw ReadOnlyError("a follower node repairs its collections by syncing them");
  return collections_->reopen(id);
}

void LuxirNode::demoteCollection(const CollectionId& id) {
  if (following()) throw ReadOnlyError("a follower node has no writers to demote");
  collections_->demote(id);
}

} // namespace luxir
