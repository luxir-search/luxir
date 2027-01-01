// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <vector>
#include <future>
#include <condition_variable>
#include <thread>
#include <oneapi/tbb/task_arena.h>
#include "Collection.h"
#include "CollectionEvents.h"
#include "luxir/LuxirConfig.h"
#include "luxir/index/IndexRamBudget.h"
#include "TenantCatalog.h"
#include "luxir/util/SharedLazyMap.h"

namespace luxir {

namespace api { struct SchemaDef; }
class ControlExecutor;
class SearchEngine;
class TermHeadsCache;
class WordRowsCache;
class ColumnCodesCache;

// Owns a node's collections: storage, the name -> collection map, and every
// transition of it (startup discovery, creation, activation of a new
// incarnation, removal), announced in order through CollectionEvents.
//
// Creation, removal and activation own their name for their whole duration
// and announce their result before releasing it: a second transition of the
// same name fails fast instead of waiting. Lifecycle mutations serialize per
// tenant through catalog publication and announcement, except that an attach
// opens its collection outside that lock; lookup locks never cover I/O.
// Concurrent auto-creators wait on the map's creation slot instead.
// Staged candidates hold leases on their incarnation directories, and
// retirement removes only directories nothing selects, leases or retains.
// Publications within an incarnation are not transitions; they reach the
// events feed from the collection's registry.
class Collections {
public:
  uint64_t schemaBytes() const { return schemas->bytes(); }
  uint64_t schemaBytes(std::string_view tenant) { return schemas->tenantBytes(tenant); }
  static constexpr std::string_view kDefaultCollectionName = "main";
  enum class Role { WRITER, READ_ONLY, FOLLOWER };

  struct Entry {
    CollectionId id;
    std::shared_ptr<Collection> collection;
    std::string error;
  };
  // A startup row. A follower collection without an active catalog entry has neither a
  // collection nor an error: its incarnations are retained download candidates.
  struct Opened {
    CollectionId id;
    std::shared_ptr<Collection> collection; // null for a staged-only follower collection
    std::optional<std::string> incarnation; // active incarnation, when it could be read
    std::string error;
  };

private:
  // Keeps a staged incarnation directory from retirement until released.
  struct Lease {
    Collections& owner;
    CollectionId id;
    std::string incarnation;
    bool active = false;
    ~Lease() { if (active) owner.release(id, incarnation); }
  };

public:
  // An unregistered incarnation of a collection for an installer to fill.
  class Candidate {
    CollectionId id_;
    std::string incarnation_;
    std::shared_ptr<Collection> collection_;
    std::unique_ptr<Lease> lease;
    friend class Collections;
    Candidate(CollectionId id, std::string incarnation, std::shared_ptr<Collection> collection, std::unique_ptr<Lease> lease)
        : id_(std::move(id)), incarnation_(std::move(incarnation)), collection_(std::move(collection)), lease(std::move(lease)) {}
  public:
    Candidate(Candidate&&) = default;
    Candidate& operator=(Candidate&&) = default;
    const std::string& incarnation() const { return incarnation_; }
    Directory& dir() const { return collection_->getShard()->getSnapshots().dir; }
    // The snapshot an interrupted activation already committed, if any.
    std::shared_ptr<const CommitSnapshot> committed() const { return collection_->getShard()->getSnapshots().snapshot(); }
  };

  // A candidate whose snapshot is durable and published to its own, still
  // unregistered, reader view. Only prepare() makes one; install() consumes it.
  class Prepared {
    Candidate candidate;
    friend class Collections;
    explicit Prepared(Candidate candidate) : candidate(std::move(candidate)) {}
  public:
    Prepared(Prepared&&) = default;
  };

private:
  struct Slot {
    bool busy = false;                 // a removal or activation owns the name
    std::multiset<std::string> leased; // staged candidate incarnations
    std::set<std::string> retained;    // a local copy that could not be opened
  };
  // Owns a name for one transition; fails fast if another transition does.
  class Transition {
    Collections& owner;
    CollectionId name;
    std::unique_lock<std::recursive_mutex> catalogLock;
    friend class Collections;
  public:
    Transition(Collections& owner, CollectionId name);
    ~Transition();
  };

  CommitSnapshotRegistry::Now now;
  std::mutex refreshMutex; // Serializes control passes, including explicit refreshes.
  std::optional<std::vector<std::string>> initialTenants; // Discovered alongside LAYOUT at startup.
  std::mutex refreshWaitMutex;
  std::condition_variable_any refreshWake;
  bool refreshWanted = false; // A request waits for a commit that this node has not observed.
  std::jthread refreshThread; // Only schedules work; storage I/O runs on the control executor.
  void refreshShared(bool startup);
  using Bindings = std::map<std::string, std::shared_ptr<Collection>>;
  void refreshReadOnly(bool startup);
  void refreshTenant(const std::string& tenant, Bindings& bindings, bool startup, size_t width);
  std::shared_ptr<SchemaCache> schemas = std::make_shared<SchemaCache>();
  std::shared_ptr<Metrics> metrics;
  const std::shared_ptr<TermHeadsCache> termHeads;
  const std::shared_ptr<WordRowsCache> wordRows;
  const std::shared_ptr<ColumnCodesCache> columnCodes;
  const LuxirConfig& config;
  const std::string lifetime;
  CollectionEvents& events;
  IndexRamBudget& indexRamBudget;
  oneapi::tbb::task_arena& arena;  // runs every writer's indexing (the node's index arena)
  bool verifyOnOpen; // store.verify-on-open=full
  std::unique_ptr<DirectoryFactory> factory;
  std::shared_ptr<MergeStagePool> mergeStagePool; // Node allowance for direct writer merge inputs.
  std::mutex catalogsMutex;
  std::map<std::string, std::unique_ptr<TenantCatalog>, std::less<>> catalogs;
  SharedLazyMap<CollectionId, Collection> map;
  std::mutex slotsMutex;
  std::map<CollectionId, Slot> slots;
  // Policy setters and final publication serialize independently of searches.
  std::mutex cachePolicyMutex;
  size_t cacheDefaultBytes;
  std::map<CollectionId, size_t> cacheExceptions;
  // Announced collections by tenant and name, changed only with their
  // announcements, so a listing reads its tenant without visiting the others.
  std::mutex listingMutex;
  std::map<std::string, std::map<std::string, std::shared_ptr<Collection>>, std::less<>> listing;

  // The update gate each writer asks when it admits an update request or a
  // client schema change (IndexWriter::admissionCheck). LuxirNode installs
  // its plugin states' PluginNodeState::checkUpdate here; the transports ask
  // the states directly (LuxirNode::checkUpdate). Shared with the writers.
  using UpdateGate = std::function<void(const CollectionId&)>;
  struct UpdateGateSlot {
    // A plain flag the writers read first, so a node without a gate pays no
    // more per update than this load.
    std::atomic<bool> installed = false;
    std::atomic<std::shared_ptr<const UpdateGate>> gate;
    std::shared_ptr<const UpdateGate> get() const {
      return installed.load(std::memory_order_acquire) ? gate.load(std::memory_order_acquire) : nullptr;
    }
  };
  std::shared_ptr<UpdateGateSlot> updateGate = std::make_shared<UpdateGateSlot>();
  // Replaces the gate (null removes it) and returns once no writer is inside
  // a call of the previous one, so what it captured may then be destroyed.
  void setUpdateGate(UpdateGate gate);
  friend class LuxirNode;

  std::shared_ptr<Collection> makeCollection(const CollectionId& id, std::shared_ptr<Directory> directory);
  struct InitialSchema {
    const api::SchemaDef* def = nullptr;
    api::SchemaRequest_::Mode mode = api::SchemaRequest_::Mode::SET;
    SearchEngine* engine = nullptr;
  };
  struct WriterInitialization {
    std::shared_ptr<Collection> collection;
    std::shared_ptr<const CommitSnapshot> initialSnapshot; // set only by the creator
  };
  std::shared_ptr<Schema> newCollectionSchema(InitialSchema requested, std::string_view tenant) const;
  std::shared_ptr<Collection> inCreationSlot(const CollectionId& id,
      const std::function<std::shared_ptr<Collection>()>& build);
  WriterInitialization getOrCreateWriter(const CollectionId& id, bool autoCreate, InitialSchema requested);
  WriterInitialization openOrCreateWriter(const CollectionId& id, InitialSchema requested, bool startup = false);
  void openOne(Opened& row, Role role, const std::shared_ptr<Collection>& expected = {});
  std::shared_ptr<Collection> openCollection(const CollectionId& id, Role role, const std::optional<TenantCatalog::Entry>& selected);
  WriterInitialization initWriter(const CollectionId& id, const TenantCatalog::Entry& entry,
                                  std::shared_ptr<Schema> initialSchema = {}, bool startup = false);
  void unload(const Transition& transition, const std::shared_ptr<Collection>& expected, std::string reason);
  // Closes a shard's writer, if any, without a commit: refuses new updates
  // and drops what it accepted but did not publish. reopen's close step.
  static void dropWriter(const CollectionId& id, Shard& shard) noexcept;
  // A writer whose newest root is invalid continues from the newest valid one
  // under a new incarnation. Updates opened to match the returned incarnation.
  std::string recoverWriter(const CollectionId& id, TenantCatalog& storage, const std::string& selected, WriterOpen& opened);
  void observe(const CollectionId& id, Collection& collection);
  void watch(Collection& collection);
  // The policy helpers require cachePolicyMutex. Listing locks nest inside it.
  size_t cacheBytes(const CollectionId& id) const;
  void applyCachePolicy(const CollectionId& id, const std::shared_ptr<Collection>& collection);
  void listCollection(const CollectionId& id, const std::shared_ptr<Collection>& collection);
  // Lists and announces a registration, or a removal.
  void registered(const CollectionId& id, const std::shared_ptr<Collection>& collection);
  void removed(const CollectionId& id);
  uint64_t revision(std::string_view tenant);
  void publishMapping(std::string_view tenant, const Bindings& next,
                      const std::function<uint64_t()>& publish);
  void changeNames(const CollectionId& from, const CollectionId& to, bool exchange, bool allowDifferentSettings = false);
  bool reclaimStorage();
  void release(const CollectionId& id, const std::string& incarnation) noexcept;
  // Removes incarnation directories that nothing selects, leases or retains.
  // The caller owns the name's transition.
  void retire(const CollectionId& id, const std::string& selected) noexcept;

public:
  std::optional<api::ObjectMergeStageStats> objectMergeStageStats() const;
  Collections(const LuxirConfig& config, std::string lifetime, CollectionEvents& events, IndexRamBudget& indexRamBudget,
              oneapi::tbb::task_arena& arena, std::shared_ptr<TermHeadsCache> termHeads, std::shared_ptr<WordRowsCache> wordRows,
              std::shared_ptr<ColumnCodesCache> columnCodes,
              std::shared_ptr<Metrics> metrics = Metrics::detached(),
              CommitSnapshotRegistry::Now now = CommitSnapshotRegistry::Clock::now);
  ~Collections();
  void startRefresh(ControlExecutor& control, bool background);
  void stopRefresh();
  std::future<void> refreshSharedStorage(ControlExecutor& control, bool startup = false);
  void refreshSoon(); // Brings the next background pass forward.

  // A tenant or collection name: [a-z][a-z0-9_]*, at most 255 bytes.
  static void validateName(std::string_view name, std::string_view kind = "collection");
  static void validate(const CollectionId& id);
  DirectoryFactory& storage() { return *factory; }
  TenantCatalog& catalog(std::string_view tenant = CollectionId::kDefaultTenant);
  void expireRetirements();
  uint64_t storageBytes(const CollectionId& id);
  uint64_t storageBytes(const Collection& collection);

  // The single startup discovery path. Writers recover identities, remove
  // unselected leftovers and create the default collection; read-only nodes
  // never mutate; followers retain incomplete downloads. A collection that
  // cannot be opened is registered unavailable and all of its data is kept.
  std::vector<Opened> open(Role role);

  // The registered entry, which may be an unavailable placeholder.
  std::shared_ptr<Collection> get(const CollectionId& id) { return map.get(id); }
  // Announced collections in tenant and name order: all, or one tenant's.
  std::vector<Entry> entries();
  std::vector<Entry> entries(std::string_view tenant);
  // Changes session policy and resizes the current selection. Empty selectors
  // change the default for future collections and clear individual exceptions.
  // Named unavailable collections are selectable; unknown names are refused.
  std::vector<Entry> setCacheBytes(std::string_view tenant, std::string_view collection, size_t bytes);
  // Tenants with an announced collection, in order.
  std::vector<std::string> tenants();

  // Writers. getOrCreate() creates only when `autoCreate`.
  std::shared_ptr<Collection> getOrCreate(const CollectionId& id, bool autoCreate);
  std::shared_ptr<Collection> create(const CollectionId& id, const api::SchemaDef* schema = nullptr, SearchEngine* engine = nullptr);

  // Removes the entry and all storage. Without `mustExist`, an absent entry
  // still removes leftover storage. Refused while a candidate is staged.
  void remove(const CollectionId& id, bool mustExist = true);
  // Final commit, close, and hand off the existing incarnation.
  // Update requests are refused (ReadOnlyError) from before the final commit,
  // so each is in it or refused whole (IndexWriter::stopAdmission).
  // A failed final commit is thrown with nothing changed: the writer stays and
  // takes updates, unless `discard` drops what it has not published and hands
  // off anyway. A writer that cannot commit again is handed off regardless:
  // one that had already failed silently, one this commit failed with the
  // failure thrown after the handoff. Assignment failures also unload.
  void detach(const CollectionId& id, std::string_view target, bool discard = false);
  // Final commit of a writer (skipped when demoted), close, and
  // unload, leaving the catalog entry and its assignment as they are: for a
  // caller that coordinates ownership itself and reopens with attach (force
  // to take the assignment). A read-only view just closes. A failed commit
  // leaves the collection loaded, and `discard` is as for detach.
  void close(const CollectionId& id, bool discard = false);
  // Closes the writer of a registered collection after a commit and keeps
  // serving its last snapshot read-only (updates get ReadOnlyError). Every
  // update request is in that commit or refused whole, as for detach and
  // close. The first half of a writer handoff. Idempotent.
  void demote(const CollectionId& id);
  // Open an active catalog entry. As WRITER, optionally taking its assignment
  // first. As READ_ONLY the selected snapshot is served without a writer and
  // without touching the assignment; this is also allowed on a read-only
  // node. Shared-store refresh advances it as on a read-only node; otherwise
  // it does not advance by itself: a publisher other than a writer (a
  // replica refresher) publishes newer commits of the same incarnation into
  // the shard's snapshot registry. stage/prepare/install
  // are for the node that owns the collection and refuse another node's
  // incarnation. Registered as read-only (Shard::isReadOnly), updates are
  // refused.
  std::shared_ptr<Collection> attach(const CollectionId& id, Role role, bool force = false);
  std::shared_ptr<Collection> attach(const CollectionId& id, bool force = false) { return attach(id, Role::WRITER, force); }
  // Opens a failed collection again from its catalog selection, in place and
  // in one transition, after the damaged or missing objects were repaired or
  // a transient error has passed: no restart, detach or attach. Applies to a
  // loaded collection that failed (Collection::fail or a failed writer) and
  // to a placeholder a failed load left. Never commits: a failed writer is
  // closed as it is, so the updates it accepted but did not publish are
  // dropped; the reopened collection serves the last published snapshot.
  // Files named by corruption markers are verified again. A loaded read-only
  // view (or demoted writer) reopens read-only, anything else in the node's
  // role. Refuses a healthy collection (CollectionExistsError), another
  // node's assignment (CollectionServedByError), also when it moved while
  // opening (the new writer is closed again), and a concurrent transition.
  // On failure the name is left as an unavailable placeholder with the new
  // reason, which reopen or attach can retry. A placeholder does not remember
  // that it was a read-only view: reopen opens it in the node's role, so a
  // view of another node's collection is retried with a read-only attach.
  std::shared_ptr<Collection> reopen(const CollectionId& id);

  // One collection made by split().
  struct SplitPart {
    CollectionId id;
    std::shared_ptr<Collection> collection;
    uint64_t docs = 0;     // live documents
    uint32_t segments = 0;
  };
  static constexpr size_t kMaxSplitParts = 256;
  // Divides the committed documents of `from` among new collections `to`
  // (at least two, all free names of its tenant), whose files are linked
  // rather than copied, under the source's schema and update versions. Without
  // a `key` each part receives whole segments, balanced by live documents.
  // With one, the part of a document is xxh3-64 of its value of `key` (the id
  // or a string field) modulo the number of parts; a segment shared by several
  // parts carries a live docs generation per part. The source commits first
  // and is otherwise unchanged; updates it accepts after that commit are not in
  // any part. Creates every part or, on failure, none.
  std::vector<SplitPart> split(const CollectionId& from, std::span<const CollectionId> to, std::string_view key = {});
  void rename(const CollectionId& from, const CollectionId& to) { changeNames(from, to, false); }
  void swap(const CollectionId& a, const CollectionId& b, bool allowDifferentSettings = false) {
    changeNames(a, b, true, allowDifferentSettings);
  }
  // Empty incarnation ids leave unavailable names. Running installers retain
  // their directories until they finish, even if the mapping removes them.
  void applyMapping(std::string_view tenant, const std::map<std::string, std::string>& names,
                    const std::map<std::string, std::string>& desired,
                    std::vector<Prepared> prepared, std::span<const std::string> retained);

  Candidate stage(const CollectionId& id, std::string_view incarnation);
  // Makes `snapshot` durable in the candidate's directory, whose files the
  // caller verified and synced, and opens its readers. Clears the markers
  // read for that verification. On failure the candidate stays staged.
  Prepared prepare(Candidate& candidate, std::shared_ptr<const CommitSnapshot> snapshot, std::span<const std::string> markers);
  // Activates a prepared candidate in place of `expected` (null: absent):
  // the catalog durably selects it, the map points at it, the events feed
  // announces it, and incarnations nothing else needs are retired.
  std::shared_ptr<Collection> install(Prepared prepared, const std::shared_ptr<Collection>& expected);
  // Closes an abandoned candidate and removes its directory unless something
  // selects, leases or retains it.
  void discard(Candidate& candidate) noexcept;
  // Registers an unavailable placeholder unless something is already registered.
  std::shared_ptr<Collection> unavailable(const CollectionId& id, std::string reason);

  // A check found `suspects` of the registered `collection` damaged: the
  // names are recorded durably in its incarnation directory first, then the
  // collection fails with `reason` and the change is announced. A failed
  // marker write is warned but does not prevent failing the collection.
  void fail(const CollectionId& id, const std::shared_ptr<Collection>& collection, const std::string& reason,
            std::span<const std::string> suspects);
  // Replaces the registered `expected` with an unavailable placeholder and
  // retains its incarnation, as a failed load does: a follower then repairs
  // it in place by staging the same incarnation again.
  void unload(const CollectionId& id, const std::shared_ptr<Collection>& expected, std::string reason);
};

}
