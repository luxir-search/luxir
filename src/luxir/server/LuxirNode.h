// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>
#include "Collections.h"
#include "MemoryPressure.h"
#include "ControlExecutor.h"
#include "PluginNodeState.h"
#include "UpdateAdmission.h"
#include "luxir/index/IndexRamBudget.h"
#include "oneapi/tbb/task_arena.h"
#include "oneapi/tbb/task_scheduler_observer.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/LuxirConfig.h"
#include "luxir/util/InflightRegistry.h"
#include "luxir/util/Metrics.h"
#include "luxir/util/SharedLazyMap.h"
#include "luxir/util/thread.h"

namespace luxir {

// A node hosts many collections. A process may run several independent nodes.

class SearchEngine;
class LuxirNode;
class ReplicationSource;
class CommitWaits;
class ReplicationFollower;
class BucketSyncer;
class ObjectStore;
class Scrubber;
struct UpdateSubmissionGate;

class LuxirNode {
public:
  // Shared with retained collections so instrumentation outlives their work.
  const std::shared_ptr<Metrics> metrics = std::make_shared<Metrics>();
  static constexpr std::string_view kDefaultCollectionName = Collections::kDefaultCollectionName;
  using CollectionEntry = Collections::Entry;

  using Clock = std::chrono::steady_clock;
  using Now = std::function<Clock::time_point()>;

  LuxirNode() : LuxirNode(LuxirConfig{}) {}
  enum class Mode { SERVE, PULL };
  // `clock` times replication waits/retries and authoritative shared-store observation age.
  explicit LuxirNode(LuxirConfig config, Mode mode = Mode::SERVE, Now clock = Clock::now,
                     std::shared_ptr<ObjectStore> bucketTransport = {});
  ~LuxirNode();

  const LuxirConfig& getConfig() const { return config; }
  const std::string& nodeId() const { return config.node.id; }
  const std::string& nodeLifetime() const { return lifetime; }
  Mode getMode() const { return mode; }
  // Null for a missing state or a different concrete state type.
  template <class T>
  T* pluginState(std::string_view pluginName) const {
    return dynamic_cast<T*>(pluginStates.find(pluginName));
  }
  // Checks an update request's writer precondition (empty: none) with the
  // plugins' node states before the request is admitted: a plugin's refusal
  // propagates, and one no plugin checks is refused
  // (FAILED_PRECONDITION writer_precondition_unchecked).
  void checkWriterPrecondition(const CollectionId& id, std::string_view precondition) const;
  // The update gate: asks every plugin state's PluginNodeState::checkUpdate
  // about an update request or schema change to `id`; a refusal propagates.
  void checkUpdate(const CollectionId& id) const { pluginStates.checkUpdate(id); }
  // Whether any plugin state could refuse an update (checkUpdate): a
  // transport can skip building the collection's id when none can.
  bool gatesUpdates() const { return !pluginStates.empty(); }
  Clock::time_point now() const { return clock(); }
  BucketSyncer* getBucketSyncer() const { return bucketSyncer.get(); }
  ReplicationFollower* getFollower() { return follower.get(); }
  // Checksum scrub of published snapshots; runs periodically only when
  // store.scrub-interval-s is set, but scrub() works on demand regardless.
  Scrubber& getScrubber() { return *scrubber; }
  bool following() const { return !config.replication.source.empty(); }
  ReplicationSource& getReplication() { return *replication; }
  // The node's running requests; with an owned filesystem data directory the
  // table survives the process, and previousExit() reports an unclean exit.
  InflightRegistry& inflight() { return *inflightRegistry; }
  CommitWaits& getCommitWaits() { return *commitWaits; }
  Collections& collections() { return *collections_; }

  // True when this node serves a data directory it does not own (no write lock).
  // The transports use it to refuse mutating requests up front; the actual
  // guarantee is enforced by ReadOnlyDirectory, not by this flag.
  bool readOnly() const { return config.read_only; }

  // The process is stopping: GET /ready fails from here on, so load balancers
  // move traffic away while in-flight requests drain.
  void beginDrain() { draining.store(true, std::memory_order_relaxed); }
  bool isDraining() const { return draining.load(std::memory_order_relaxed); }

  uint64_t storageBytes() const { return collections_->storage().storageBytes(); }
  uint64_t storageBytes(const CollectionId& id) const { return collections_->storageBytes(id); }

  // A request's target: an empty tenant is the default tenant (the request
  // scope supplies it), and an empty name the default collection.
  static CollectionId target(std::string_view tenant, std::string_view name);
  // An administration target: the tenant defaults, the name never does.
  static CollectionId adminTarget(std::string_view tenant, std::string_view name) {
    return {std::string(tenant.empty() ? CollectionId::kDefaultTenant : tenant), std::string(name)};
  }

  // Resolution: an unavailable collection throws CollectionUnavailableError.
  // Requests resolve a complete identity built at ingress with target(); the
  // name-only overloads address the default tenant for embedding and tests.
  std::shared_ptr<Collection> getCollection(const CollectionId& id);
  std::shared_ptr<Collection> getCollection(std::string_view name) { return getCollection(CollectionId::of(name)); }
  std::shared_ptr<Collection> getOrCreateCollection(const CollectionId& id);
  // Whether documents indexed into the collection now keep their source: its
  // current schema says so, or, for a collection that does not exist yet, the node
  // default does. Transports use it to decide whether to retain raw document
  // bytes; an unavailable or unknown collection answers false.
  bool keepsSource(const CollectionId& id);
  std::shared_ptr<Collection> getOrCreateCollection(std::string_view name) { return getOrCreateCollection(CollectionId::of(name)); }

  // Snapshot fully-created collections without waiting for creations in
  // flight. Unavailable placeholders retain their recorded error.
  std::vector<CollectionEntry> collectionEntries() { return collections_->entries(); }
  std::vector<CollectionEntry> collectionEntries(std::string_view tenant) { return collections_->entries(tenant); }
  std::vector<std::string> tenants() { return collections_->tenants(); }

  struct SchemaPublication {
    CollectionId id;
    std::shared_ptr<const CommitSnapshot> snapshot;
    bool created;
  };
  // Publishes the change, using it as the initial schema on an auto-created collection.
  SchemaPublication updateSchema(const CollectionId& id, const api::SchemaDef& def, api::SchemaRequest_::Mode mode,
                                 std::optional<uint64_t> expectedGeneration = {});

  std::shared_ptr<Collection> createCollection(const CollectionId& id, const api::SchemaDef* schema = nullptr);
  std::shared_ptr<Collection> createCollection(std::string_view name, const api::SchemaDef* schema = nullptr) {
    return createCollection(CollectionId::of(name), schema);
  }
  void deleteCollection(const CollectionId& id);
  void renameCollection(const CollectionId& from, const CollectionId& to);
  void swapCollections(const CollectionId& a, const CollectionId& b, bool allowDifferentSettings = false);
  std::vector<Collections::SplitPart> splitCollection(const CollectionId& from, std::span<const CollectionId> to,
                                                      std::string_view key = {});
  // The SplitCollection request: `to`, or `parts` names <from>_<i>. The
  // response's strings live in `mr`.
  api::SplitCollectionResponse splitCollection(const api::SplitCollectionRequest& request, std::pmr::memory_resource& mr);
  void deleteCollection(std::string_view name) { deleteCollection(CollectionId::of(name)); }
  void detachCollection(const CollectionId& id, std::string_view target, bool discard = false);
  void detachCollection(std::string_view name, std::string_view target, bool discard = false) {
    detachCollection(CollectionId::of(name), target, discard);
  }
  // Closes a loaded collection here without a handoff (Collections::close).
  void closeCollection(const CollectionId& id, bool discard = false);
  void closeCollection(std::string_view name, bool discard = false) { closeCollection(CollectionId::of(name), discard); }
  std::shared_ptr<Collection> attachCollection(const CollectionId& id, bool force = false);
  std::shared_ptr<Collection> attachCollection(std::string_view name, bool force = false) { return attachCollection(CollectionId::of(name), force); }
  // READ_ONLY attaches are allowed on a read-only node too; a writer attach
  // needs a writer node.
  std::shared_ptr<Collection> attachCollection(const CollectionId& id, Collections::Role role, bool force = false);
  std::shared_ptr<Collection> attachCollection(std::string_view name, Collections::Role role, bool force = false) {
    return attachCollection(CollectionId::of(name), role, force);
  }
  // Opens a failed collection again in place once its objects are repaired
  // (Collections::reopen). Drops the updates a failed writer accepted but
  // did not publish.
  std::shared_ptr<Collection> reopenCollection(const CollectionId& id);
  std::shared_ptr<Collection> reopenCollection(std::string_view name) { return reopenCollection(CollectionId::of(name)); }
  // Commits and closes the collection's writer and keeps serving it
  // read-only (the first half of a writer handoff).
  void demoteCollection(const CollectionId& id);
  void demoteCollection(std::string_view name) { demoteCollection(CollectionId::of(name)); }

  oneapi::tbb::task_arena& getTaskArena() {
    return taskArena;
  }
  oneapi::tbb::task_arena& getIndexArena() { return indexArena; }
  // Administration, collection lifecycle, schema changes, replication
  // transfers and timers, and detailed stats run off the search arena.
  ControlExecutor& getControlExecutor() { return *control; }
  // Plugin HTTP routes registered with HttpRouteExecutor::CONTROL run here
  // (server.plugin_control_threads), apart from the engine's control work.
  ControlExecutor& getPluginControlExecutor() { return *pluginControl; }

  // The task arena's worker threads (server.workers, resolved).
  int getWorkers() const { return workers; }

  // Counts a transport server's threads against the task arena's reserved
  // slots for the holder's lifetime.  Warns when entrants outnumber the slots
  // (servers run with more threads than the config the node was built from):
  // the excess take worker slots, or when none is free hand their work to the
  // arena and block behind its backlog.
  class ArenaEntrants {
    LuxirNode& node;
    int n;
  public:
    ArenaEntrants(LuxirNode& node, int n, std::string_view server);
    ~ArenaEntrants() { node.arenaEntrants.fetch_sub(n, std::memory_order_relaxed); }
    ArenaEntrants(const ArenaEntrants&) = delete;
    ArenaEntrants& operator=(const ArenaEntrants&) = delete;
  };

  IndexRamBudget& getIndexRamBudget() {
    return indexRamBudget;
  }

  TermHeadsCache& getTermHeads() { return *termHeads; }
  WordRowsCache& getWordRows() { return *wordRows; }
  ColumnCodesCache& getColumnCodes() { return *columnCodes; }

  // Every transport admits updates through this before submitting them.
  UpdateAdmission& getUpdateAdmission() { return updateAdmission; }
  // For submitUpdate() (UpdateSubmission.h), the in-process update path.
  const std::shared_ptr<UpdateSubmissionGate>& updateSubmissionGate() { return submissionGate; }

  SearchEngine& getSearchEngine() {
    return *searchEngine;
  }

  // Node-wide memory pressure; transports and the search engine consult it
  // before admitting new work.
  MemoryPressure& getMemoryPressure() { return *memoryPressure; }

private:
  // Returns the collection unchanged, or throws if it is unavailable.
  static std::shared_ptr<Collection> checkLoaded(std::shared_ptr<Collection> collection);

  LuxirConfig config;
  std::string lifetime;
  const Mode mode;
  std::atomic<bool> draining{false};
  Now clock;
  // Declared first among the node's state: requests hold entries in it until
  // the very end, and destroying it marks the shutdown clean.
  std::unique_ptr<InflightRegistry> inflightRegistry;

  // Query work.  Workers: server.workers (resolveWorkers(); at least
  // one, since an arena of only reserved slots never serves enqueued tasks).
  // Plus a reserved slot per thread that enters from outside (each configured
  // HTTP shard, the embedding thread and the search scheduler's light threads;
  // gRPC threads only enqueue), so an
  // execute() from a transport thread always finds a free slot instead of handing its
  // functor to the arena and blocking behind arena backlog.  Reserved slots
  // are seats, not threads: they add no workers.  Workers that run out of
  // work leave at once (leave_policy::fast) instead of yielding for up to a
  // millisecond first: with request-sized fan-outs the linger burned far more
  // CPU than the work.  The arenas are declared ahead of the collections and
  // the search engine so they outlive the work those run in them.
  int workers;
  int controlThreads;
  int pluginControlThreads;
  int reservedSlots;
  std::atomic<int> arenaEntrants;  // the embedding thread and the light ones; see ArenaEntrants
  oneapi::tbb::task_arena taskArena;

  // Labels arena worker threads for ps/top/gdb. Masters (transport threads
  // executing in the arena) keep their own names. Declared after taskArena:
  // observation detaches before the arena tears down. Also pins FAISS's
  // OpenMP to one thread on every thread that enters the arena, masters
  // included: build and query parallelism comes from TBB tasks alone.
  class ArenaThreadNamer : public oneapi::tbb::task_scheduler_observer {
    const char* prefix;
    int reservedSlots;  // workers occupy the slots after these
    // apply() installs startup flags before node construction. Capture enable
    // for this observer's lifetime so its entries and exits always pair.
    std::unique_ptr<LoadRegistry::ArenaActivity> loadActivity;
  public:
    ArenaThreadNamer(oneapi::tbb::task_arena& arena, const char* prefix, int reservedSlots, bool trackLoad)
      : oneapi::tbb::task_scheduler_observer(arena), prefix(prefix), reservedSlots(reservedSlots) {
      if (trackLoad && LoadRegistry::enabled.load(std::memory_order_relaxed)) {
        loadActivity = std::make_unique<LoadRegistry::ArenaActivity>(LoadRegistry::global());
      }
      observe(true);
    }
    ~ArenaThreadNamer() override { observe(false); }
    void on_scheduler_entry(bool worker) override;
    void on_scheduler_exit(bool worker) override;
  };
  ArenaThreadNamer arenaThreadNamer{taskArena, "luxir_tbb_", reservedSlots, false};

  // Every collection's indexing: update batches, flushes, merges (each
  // writer's update graph runs here; see Collections).  Its own arena at low
  // priority, so TBB lends workers to queries in taskArena first and recalls
  // them from indexing at task boundaries; the worker pool has one more thread
  // than either arena uses, so a query hop finds a free worker at once even
  // while indexing holds all of its own.  Reserved seats for threads waiting
  // on a graph: one for the embedding thread (tests), one per control thread
  // and plugin control thread (a collection's close).
  oneapi::tbb::task_arena indexArena;
  ArenaThreadNamer indexThreadNamer{indexArena, "luxir_idx_", 1 + controlThreads + pluginControlThreads, true};

  IndexRamBudget indexRamBudget;
  const std::shared_ptr<TermHeadsCache> termHeads = std::make_shared<TermHeadsCache>(indexArena, metrics);
  const std::shared_ptr<WordRowsCache> wordRows;
  const std::shared_ptr<ColumnCodesCache> columnCodes;
  // Limits set from the resolved config in the constructor.  Declared ahead
  // of the collections: tickets of messages a closing writer drains release
  // into it.
  UpdateAdmission updateAdmission{0, 0, &indexRamBudget};
  // Closed first in the destructor, after the plugin states: a parked
  // in-process update then completes with node_closing instead of submitting.
  std::shared_ptr<UpdateSubmissionGate> submissionGate;
  std::shared_ptr<ReplicationSource> replication;
  std::shared_ptr<CommitWaits> commitWaits;
  std::unique_ptr<BucketSyncer> bucketSyncer;
  std::shared_ptr<CollectionEvents> events; // ordered feed of the collection map
  std::unique_ptr<Collections> collections_;
  std::unique_ptr<ReplicationFollower> follower;
  std::unique_ptr<Scrubber> scrubber;
  std::unique_ptr<SearchEngine> searchEngine;
  // Drained before tearing down the node state used by its tasks.
  std::unique_ptr<ControlExecutor> control;
  std::unique_ptr<ControlExecutor> pluginControl;
  PluginNodeStates pluginStates;
  // Last: its sampler stops first, while the indexing budget it hints is alive.
  std::unique_ptr<MemoryPressure> memoryPressure;
};

}
