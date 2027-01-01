// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "Collections.h"
#include "BucketSyncer.h"
#include "luxir/index/MergeStage.h"
#include "luxir/reader/Postings.h"
#include <format>
#include <thread>
#include "Promotion.h"
#include "ControlExecutor.h"
#include <xxhash.h>
#include "luxir/api/index_files.h"
#include "luxir/index/LiveDocsWriter.h"
#include "luxir/reader/DocsEnum.h"
#include "luxir/reader/TermsEnum.h"
#include "luxir/search/IndexReader.h"
#include "luxir/search/SearchEngine.h"
#include "luxir/search/TermHeadsCache.h"
#include "luxir/search/WordRows.h"
#include "luxir/search/ColumnCodes.h"
#include "luxir/api/luxir_types.hpp"
#include "luxir/api/settings_merge.h"
#include "luxir/reader/IdFilter.h"
#include "luxir/schema/Schema.h"
#include "luxir/store/CheckedDirFactory.h"
#include "luxir/store/CorruptionMarker.h"
#include "luxir/store/FileVerifier.h"
#include "luxir/store/IndexFormat.h"
#include "luxir/store/ReadOnlyDirectory.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/cache/CacheDirFactory.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"

#include <chrono>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <stop_token>
#include <thread>

namespace luxir {

std::optional<api::ObjectMergeStageStats> Collections::objectMergeStageStats() const {
  if (!mergeStagePool) return {};
  return mergeStagePool->stats();
}

static constexpr std::string_view DELETING_REASON = "being deleted";

namespace {
void parallelOpens(size_t size, size_t limit, auto&& open) {
  auto width = std::min(size, std::max<size_t>(1, limit));
  // Join all started workers before propagating a failure.
  std::atomic<size_t> next = 0;
  std::mutex failedMutex;
  std::exception_ptr failed;
  auto run = [&]() noexcept {
    try {
      for (size_t i; (i = next.fetch_add(1)) < size;) {
        open(i);
      }
    } catch (...) {
      next.store(size);
      std::lock_guard lock(failedMutex);
      if (!failed) failed = std::current_exception();
    }
  };
  std::vector<std::thread> threads;
  try {
    threads.reserve(width);
    for (size_t t = 1; t < width; t++) threads.emplace_back(run);
  } catch (...) {} // No thread (or memory) to spare: fewer at a time.
  run();
  for (auto& thread : threads) thread.join();
  if (failed) std::rethrow_exception(failed);
}
// The load failure as clients may see it. Checksum, verification and format
// failures name only files and versions, and an ApiError names itself unless
// marked redact; anything else can carry paths or OS errors, so its detail
// stays in the log.
std::string loadFailureReason(const std::exception& e) {
  const auto* api = dynamic_cast<const ApiError*>(&e);
  bool describable = dynamic_cast<const ChecksumMismatchError*>(&e) != nullptr ||
                     dynamic_cast<const FileVerifyError*>(&e) != nullptr ||
                     dynamic_cast<const IndexFormatError*>(&e) != nullptr ||
                     (api != nullptr && !api->redact);
  return describable ? "failed to load: " + std::string(e.what())
                     : std::string("failed to load (see server log)");
}

} // namespace

std::shared_ptr<Collection> Collection::placeholder(CollectionId id, std::string reason) {
  auto collection = std::make_shared<Collection>();
  collection->id = std::move(id);
  collection->fail(reason);
  return collection;
}

void Collection::fail(const std::string& reason, bool superseded) {
  {
    std::lock_guard lock(failureMutex);
    if (shard && failed.load(std::memory_order_relaxed)) return;
    failure = reason;
    failed.store(true, std::memory_order_release);
  }
  if (shard && shard->iw) shard->iw->fail(reason, superseded);
}

std::string Collection::getUnavailableReason() const {
  if (isFailed()) {
    std::lock_guard lock(failureMutex);
    return failure;
  }
  if (shard && shard->iw) {
    if (auto failure = shard->iw->getFailureReason()) return *failure;
  }
  return {};
}

static std::shared_ptr<Schema> compileSchemaChange(const api::SchemaDef& def, api::SchemaRequest_::Mode mode,
    const Schema* current, const api::StoredResourceDef* sourceFallback = nullptr) {
  bool replace = mode != api::SchemaRequest_::Mode::SET;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef existing;
  api::SchemaDef replacement = def;
  std::vector<std::pair<std::string_view, api::StoredResourceDef>> resources;
  if (!def.stored_resources.contains(Postings::SOURCE_RESOURCE)) {
    // A replacement must explicitly disable the source store before merges may drop it.
    if (replace && current) {
      current->toProto(&existing, arena);
      sourceFallback = existing.stored_resources.find(Postings::SOURCE_RESOURCE);
    }
    if (sourceFallback) {
      resources.assign(def.stored_resources.begin(), def.stored_resources.end());
      resources.emplace_back(Postings::SOURCE_RESOURCE, *sourceFallback);
      replacement.stored_resources = api::map_view<std::string_view, api::StoredResourceDef>(
          std::span<const std::pair<std::string_view, api::StoredResourceDef>>(resources));
    }
  }
  auto schema = Schema::fromProto(replacement, replace ? nullptr : current);
  if (replace && current && current->indexSort && !def.index_sort) {
    schema->updateWarnings.emplace_back("index_sort_cleared",
        "REPLACE_ALL without index_sort cleared the index sort; future merges keep arrival order");
  }
  return schema;
}

std::shared_ptr<const CommitSnapshot> Collection::updateSchema(const api::SchemaDef& def, api::SchemaRequest_::Mode mode,
                                                               std::optional<uint64_t> expectedGeneration,
                                                               SearchEngine* engine) {
  return shard->requireIndexWriter()->updateSchema([&](const Schema* current) {
    if (expectedGeneration && current->gen_ != *expectedGeneration) {
      throw ApiError(ErrorKind::FAILED_PRECONDITION, kSchemaGenerationConflict,
                     std::format("Expected schema generation {}, current generation is {}", *expectedGeneration, current->gen_));
    }
    auto schema = compileSchemaChange(def, mode, current);
    if (engine) engine->checkSettings(schema, current, getId().tenant);
    return schema;
  }, /*request=*/true);
}

void Collection::setSchema(std::shared_ptr<Schema> newSchema) {
  shard->requireIndexWriter()->setSchema(std::move(newSchema));
}

void Collections::validateName(std::string_view name, std::string_view kind) {
  constexpr std::size_t kMaxCollectionNameBytes = 255;
  std::string what(kind);
  if (name.empty()) {
    throw InvalidCollectionNameError(what + " name is empty");
  }
  if (name.size() > kMaxCollectionNameBytes) {
    throw InvalidCollectionNameError(what + " '" + std::string(name) + "' exceeds maximum length");
  }
  if (name[0] == '_') {
    throw InvalidCollectionNameError(what + " '" + std::string(name) + "' is reserved");
  }
  // Lowercase names keep tenant paths portable to case-insensitive filesystems.
  if (name[0] < 'a' || name[0] > 'z') {
    throw InvalidCollectionNameError(what + " '" + std::string(name) +
                                     "' must start with a lowercase letter");
  }
  for (char c : name) {
    if ((c < 'a' || c > 'z') && (c < '0' || c > '9') && c != '_') {
      throw InvalidCollectionNameError(what + " '" + std::string(name) +
          "' may only contain lowercase letters, digits, and underscores");
    }
  }
}

void Collections::validate(const CollectionId& id) {
  validateName(id.tenant, "tenant");
  validateName(id.name);
}

Collections::Collections(const LuxirConfig& config, std::string lifetime, CollectionEvents& events, IndexRamBudget& indexRamBudget,
                         oneapi::tbb::task_arena& arena, std::shared_ptr<TermHeadsCache> termHeads,
                         std::shared_ptr<WordRowsCache> wordRows, std::shared_ptr<ColumnCodesCache> columnCodes,
                         std::shared_ptr<Metrics> metrics, CommitSnapshotRegistry::Now now)
    : now(std::move(now)), metrics(std::move(metrics)), termHeads(std::move(termHeads)), wordRows(std::move(wordRows)),
      columnCodes(std::move(columnCodes)),
      config(config), lifetime(std::move(lifetime)), events(events), indexRamBudget(indexRamBudget), arena(arena),
      verifyOnOpen(config.store.verify_on_open == "full"), cacheDefaultBytes((size_t)config.queryCacheBytes) {
  if (!verifyOnOpen && config.store.verify_on_open != "none") throw std::invalid_argument("store.verify-on-open must be none or full");
  // Backend, then plugin layers (innermost first), then the core wrappers below.
  const auto& storage = StorageRegistry::global();
  // Before any maker runs, so a mistyped component fails before a backend takes its lock.
  for (const auto& [component, params] : config.store.options) {
    if (component == config.store.backend || std::ranges::find(config.store.layers, component) != config.store.layers.end()) continue;
    std::string configured = config.store.backend;
    for (const auto& layer : config.store.layers) configured += ", " + layer;
    throw ParamError("store options for unconfigured component '" + component + "'; configured components: " + configured);
  }
  StorageOptions options(config.store);
  std::vector<ParamReader> readers;
  readers.reserve(1 + config.store.layers.size());
  readers.push_back(options.reader(config.store.backend, "store backend '" + config.store.backend + "'"));
  factory = storage.makeBackend(config.store.backend, {config, readers.back(), [this] { return reclaimStorage(); }});
  for (const auto& layer : config.store.layers) {
    readers.push_back(options.reader(layer, "store layer '" + layer + "'"));
    factory = storage.makeLayer(layer, std::move(factory), {config, readers.back(), [this] { return reclaimStorage(); }});
  }
  for (const auto& reader : readers) reader.rejectUnknown();
  auto* objectStore = factory->find<ObjectDirFactory>();
  if (objectStore) {
    auto* cache = factory->find<CacheDirFactory>();
    if ((!config.read_only && !objectStore->writesIndex()) || !cache) {
      throw std::invalid_argument("object storage requires the cache layer and read-only mode or s3.write=true");
    }
    if (verifyOnOpen || config.store.scrub_interval_s) {
      throw std::invalid_argument("full verification and scrub are unavailable on object storage");
    }
    if (objectStore->writesIndex()) {
      auto scratch = factory->directory(StorageRoot::NODE_PRIVATE, "")->privateTemps;
      mergeStagePool = std::make_shared<MergeStagePool>(objectStore->mergeStageBytes(), cache->capacityBytes(), scratch);
    }
  }
  if (config.store.checked_dir.sync != "off") {
    auto mode = config.store.checked_dir.sync == "throw" ? CheckedDirMode::THROW : CheckedDirMode::WARN;
    factory = std::make_unique<CheckedDirFactory>(std::move(factory), mode);
  }
  // Outermost, so a mutation is refused before any wrapper does bookkeeping for it.
  if (config.read_only) factory = std::make_unique<ReadOnlyDirFactory>(std::move(factory));
  if (!config.read_only && !factory->exclusive() && config.node.random) throw std::invalid_argument("shared storage requires a stable node.id; random UUID fallback is not allowed");
  if (config.store.retention_ms < -1 || config.store.retention_ms > INT64_MAX / 1000) throw std::invalid_argument("store.retention-ms is out of range");
  factory->retention = std::chrono::milliseconds(config.store.retention_ms < 0 ? (factory->exclusive() ? 0 : 300'000) : config.store.retention_ms);
  if (factory->sharedReads()) {
    auto retention = factory->retention.count();
    auto poll = config.store.refresh_poll_ms == -1 ? std::min((int64_t)1000, retention / 4) : config.store.refresh_poll_ms;
    auto margin = config.store.refresh_margin_ms == -1 ? retention / 2 : config.store.refresh_margin_ms;
    if (poll <= 0 || poll >= margin || margin >= retention) {
      throw std::invalid_argument("shared-store freshness requires 0 < store.refresh-poll-ms < store.refresh-margin-ms < store.retention-ms");
    }
    factory->freshness = {std::chrono::milliseconds(poll), std::chrono::milliseconds(margin), factory->retention};
    LOG_INFO("shared-store freshness: poll_ms={} admission_margin_ms={} retention_ms={}", poll, margin, retention);
  } else if (config.store.refresh_poll_ms != -1 || config.store.refresh_margin_ms != -1) {
    throw std::invalid_argument("store.refresh-poll-ms and store.refresh-margin-ms require shared storage");
  }
  if (config.read_only && factory->sharedReads() && config.store.open_threads > 1) {
    parallelOpens(2, 2, [&](size_t i) {
      if (i == 0) TenantCatalog::initialize(*factory, false);
      else initialTenants = TenantCatalog::tenants(*factory);
    });
  } else if (objectStore && objectStore->writesIndex()) {
    objectStore->reservePrefix("direct:" + config.node.id);
    TenantCatalog::initialize(*factory, true, ObjectDirFactory::writerReservation);
    objectStore->proveWriterConditions();
  } else TenantCatalog::initialize(*factory, !config.read_only);
  LOG_INFO("storage: {}", factory->describe());
}

Collections::~Collections() {
  stopRefresh();
  // Publication callbacks hold a collection briefly. Drain the writers while the
  // map still owns them, so that no writer task drops the last reference.
  for (const auto& entry : entries()) {
    if (auto shard = entry.collection->getShard(); shard && shard->iw) shard->iw->close();
  }
}

std::future<void> Collections::refreshSharedStorage(ControlExecutor& control, bool startup) {
  auto task = std::packaged_task<void()>([this, startup] { refreshShared(startup); });
  auto result = task.get_future();
  control.enqueue([task = std::move(task)]() mutable { task(); });
  return result;
}

void Collections::startRefresh(ControlExecutor& control, bool background) {
  if (!factory->freshness.enabled()) return;
  if (!config.read_only) refreshSharedStorage(control).get();
  if (!background || refreshThread.joinable()) return;
  refreshThread = std::jthread([this, &control](std::stop_token stop) {
    nameThisThread("luxir_refresh");
    while (!stop.stop_requested()) {
      {
        std::unique_lock lock(refreshWaitMutex);
        auto poll = factory->freshness.poll;
        auto spacing = std::min(poll, std::chrono::milliseconds(100)); // Of passes that requests bring forward.
        refreshWake.wait_for(lock, stop, spacing, [] { return false; });
        refreshWake.wait_for(lock, stop, poll - spacing, [&] { return refreshWanted; });
        refreshWanted = false;
      }
      if (stop.stop_requested()) break;
      try { refreshSharedStorage(control).get(); }
      catch (const std::exception& e) { LOG_WARN("Shared-store refresh failed: {}", e.what()); }
    }
  });
}

void Collections::refreshSoon() {
  {
    std::lock_guard lock(refreshWaitMutex);
    refreshWanted = true;
  }
  refreshWake.notify_one();
}

void Collections::stopRefresh() {
  if (!refreshThread.joinable()) return;
  refreshThread.request_stop();
  refreshWake.notify_all();
  refreshThread.join();
}

void Collections::refreshShared(bool startup) {
  if (!factory->freshness.enabled()) return;
  std::lock_guard pass(refreshMutex);
  if (config.read_only) {
    refreshReadOnly(startup);
    return;
  }
  std::set<CollectionId> names;
  for (const auto& entry : entries()) names.insert(entry.id);
  for (const auto& name : names) {
    auto current = map.get(name);
    try {
      auto started = now();
      auto& storage = catalog(name.tenant);
      auto transition = storage.transition();
      current = map.get(name);
      auto shard = current ? current->getShard() : nullptr;
      if (!shard) continue;
      // A view (a read-only attach, or a demoted writer) on a writer node
      // follows the commits of its own incarnation as a read-only node does,
      // without the assignment: it is never refreshed as a local writer, and
      // another node taking the assignment does not fail it. Once its
      // incarnation is no longer the selected one its readers close; serving
      // the new one is left to the caller (close, then attach again).
      if (shard->isReadOnly() && config.replication.source.empty()) {
        if (current->isFailed() || shard->getReaderManager().isClosed()) continue;
        auto& registry = shard->getSnapshots();
        auto previous = registry.snapshot();
        auto isSelected = [&] {
          auto selection = storage.find(name.name);
          return previous && selection && selection->state == "active" && selection->id == previous->id.incarnation;
        };
        if (!isSelected()) {
          registry.readers.close();
          continue;
        }
        auto selected = [&] { return isSelected() && map.get(name) == current; };
        if (!registry.refreshShared(started, selected, false)) registry.readers.observationFailed();
        continue;
      }
      if (current->isFailed()) continue;
      auto& registry = shard->getSnapshots();
      auto previous = registry.snapshot();
      auto selected = [&] {
        auto confirmed = storage.findForWriter(name.name);
        if (map.get(name) != current) return false;
        if (previous && confirmed && confirmed->state == "active" && confirmed->id == previous->id.incarnation
            && confirmed->node == config.node.id) return true;
        current->fail("collection binding no longer belongs to this writer", true);
        registry.readers.close();
        return false;
      };
      if (!selected()) continue;
      if (!registry.refreshShared(started, selected, true)) registry.readers.observationFailed();
    } catch (const NodeSupersededError& e) {
      if (current) current->fail(e.what(), true);
    } catch (const std::exception& e) {
      if (current && current->getShard()) current->getReaderManager().observationFailed();
      LOG_WARN("Shared-store observation of '{}' failed: {}", name.label(), e.what());
    }
  }
}

void Collections::refreshReadOnly(bool startup) {
  std::map<std::string, Bindings> tenants;
  for (const auto& entry : entries()) tenants[entry.id.tenant].emplace(entry.id.name, entry.collection);
  try {
    auto discovered = initialTenants ? std::move(*initialTenants) : TenantCatalog::tenants(*factory);
    initialTenants.reset();
    for (auto& name : discovered) tenants.try_emplace(std::move(name));
  } catch (const std::exception& e) {
    if (startup) throw;
    LOG_WARN("Shared-store tenant discovery failed: {}", e.what());
  }

  std::vector<decltype(tenants)::value_type*> work;
  for (auto& tenant : tenants) work.push_back(&tenant);
  size_t limit = verifyOnOpen ? 1 : std::max<size_t>(1, config.store.open_threads);
  size_t tenantWidth = std::clamp(work.size(), size_t(1), limit);
  parallelOpens(work.size(), tenantWidth, [&](size_t i) {
    auto& [name, bindings] = *work[i];
    refreshTenant(name, bindings, startup, limit / tenantWidth);
  });
}

void Collections::refreshTenant(const std::string& tenant, Bindings& bindings, bool startup, size_t width) {
  auto& storage = catalog(tenant);
  auto missedCatalog = [&] {
    for (const auto& [name, collection] : bindings) {
      if (auto shard = collection->getShard()) shard->getReaderManager().observationFailed();
    }
  };

  // Advance known incarnations even if new ones keep appearing in the catalog.
  for (int attempt = 0; attempt < 2; ++attempt) {
    TenantCatalog::State selected;
    Directory::PublicationVersion version;
    try {
      std::tie(selected, version) = storage.readVersioned();
      if (version.empty() && !bindings.empty()) throw std::runtime_error("tenant CATALOG disappeared");
    } catch (const std::exception& e) {
      if (startup) throw;
      missedCatalog();
      LOG_WARN("Shared-store catalog observation for '{}' failed: {}", tenant, e.what());
      return;
    }
    auto active = TenantCatalog::activeNames(selected);
    if (active.empty() && bindings.empty()) return;

    TenantCatalog::Names current;
    std::map<std::string, std::shared_ptr<Collection>, std::less<>> opened; // Readers keyed by incarnation.
    for (const auto& [name, collection] : bindings) {
      auto shard = collection->getShard();
      auto fixed = shard ? shard->getSnapshots().snapshot() : nullptr;
      if (fixed && !shard->getReaderManager().isClosed() && !collection->isFailed()) {
        current.emplace(name, fixed->id.incarnation);
        opened.emplace(fixed->id.incarnation, collection);
      }
    }
    struct Open {
      CollectionId id;
      std::string_view incarnation;
      std::shared_ptr<Collection> collection;
      bool served;
      CommitSnapshotRegistry::Clock::time_point started = {};
      std::string tip = "";
      CommitSnapshotRegistry::SharedObservation observation = {};
      std::string failure = "";
    };
    std::vector<Open> work;
    for (const auto& [name, incarnation] : active) {
      auto it = opened.find(incarnation);
      work.push_back({{tenant, name}, incarnation, it == opened.end() ? nullptr : it->second, it != opened.end()});
    }
    parallelOpens(work.size(), width, [&](size_t i) {
      auto& row = work[i];
      try {
        row.started = now();
        if (!row.collection) row.collection = makeCollection(row.id, storage.directory(row.incarnation));
        auto& registry = row.collection->getShard()->getSnapshots();
        row.tip = registry.readSharedTip();
        Signal::emit("sharedSnapshotConfirming", &registry);
      } catch (const std::exception& e) {
        LOG_WARN("Shared-store open of '{}' failed: {}", row.id.label(), e.what());
        row.failure = loadFailureReason(e);
      }
    });

    // Confirm the CATALOG around STATE while the immutable manifests and segments open.
    std::optional<TenantCatalog::State> confirmed;
    bool confirmationRead = false;
    parallelOpens(work.size() + 1, width, [&](size_t i) {
      if (i == 0) {
        try {
          confirmed = storage.rereadIfChanged(version);
          confirmationRead = true;
        } catch (const std::exception& e) {
          if (startup) throw;
          LOG_WARN("Shared-store catalog confirmation for '{}' failed: {}", tenant, e.what());
        }
        return;
      }
      auto& row = work[i - 1];
      if (row.tip.empty()) return;
      try {
        row.observation = row.collection->getShard()->getSnapshots().prepareShared(row.started, row.incarnation,
                                                                             row.tip, false, verifyOnOpen);
      } catch (const std::exception& e) {
        LOG_WARN("Shared-store open of '{}' failed: {}", row.id.label(), e.what());
        row.failure = loadFailureReason(e);
      }
    });
    if (!confirmationRead) {
      missedCatalog();
      return;
    }
    auto revision = confirmed ? confirmed->rev : selected.rev;
    auto finalNames = confirmed ? TenantCatalog::activeNames(*confirmed) : active;
    std::map<std::string_view, std::string_view> finalRoutes; // Incarnation -> confirmed name.
    for (const auto& [name, incarnation] : finalNames) finalRoutes.emplace(incarnation, name);
    std::map<std::string_view, std::string> failed;
    std::vector<Open*> moving;
    auto publish = [&](Open& row) {
      auto& registry = row.collection->getShard()->getSnapshots();
      if (registry.publishShared(std::move(row.observation))) return true;
      if (row.served) registry.readers.observationFailed();
      return false;
    };
    for (auto& row : work) {
      if (auto route = finalRoutes.find(row.incarnation); route != finalRoutes.end()) {
        if (row.collection && row.failure.empty()) {
          if (row.served && row.collection->getId().name != route->second) {
            moving.push_back(&row);
            continue;
          }
          if (publish(row)) {
            if (!row.served) {
              watch(*row.collection);
              opened.emplace(row.incarnation, std::move(row.collection));
            }
            continue;
          }
          if (row.served) continue;
        }
        if (!row.failure.empty()) LOG_WARN("Shared-store observation of '{}' failed: {}", row.id.label(), row.failure);
        if (!row.served) failed.emplace(row.incarnation, row.failure.empty() ? "failed to load: shared snapshot was not admitted" : row.failure);
      }
      if (row.served) row.collection->getReaderManager().observationFailed();
    }

    auto names = TenantCatalog::projectNames(finalNames, current, [&](const std::string& id) { return opened.contains(id); });
    Bindings next;
    for (const auto& [name, id] : names) next.emplace(name, opened.at(id));
    for (const auto& [name, id] : finalNames) {
      if (next.contains(name)) continue;
      auto failure = failed.find(id);
      auto reason = failure == failed.end() ? "confirmed incarnation has no reader" : failure->second;
      auto old = bindings.find(name);
      bool same = old != bindings.end() && old->second->getUnavailableReason() == reason;
      next.emplace(name, same ? old->second : Collection::placeholder({tenant, name}, std::move(reason)));
    }
    bool retry = std::ranges::any_of(finalRoutes, [&](const auto& route) {
      return !opened.contains(route.first) && !failed.contains(route.first);
    });
    if (next != bindings) {
      publishMapping(tenant, next, [revision] { return revision; });
      bindings.swap(next);
    }
    // Publication invokes the commit feed. A moving reader now has its new name.
    for (auto* row : moving) publish(*row);
    if (!retry) return;
  }
}

void Collections::expireRetirements() {
  if (config.read_only) return;
  std::vector<std::pair<std::string, TenantCatalog*>> pending;
  {
    std::lock_guard guard(catalogsMutex);
    for (const auto& [tenant, storage] : catalogs) if (storage->hasPendingRetirements()) pending.emplace_back(tenant, storage.get());
  }
  for (const auto& [tenant, catalog] : pending) {
    auto& storage = *catalog;
    // A delete holds the transition through its fsyncs and tree removal, which
    // can take minutes on a slow disk. Waiting here would pin a second control
    // thread and queue every other control request behind the delete; the
    // retirement stays pending, so the next tick sweeps it.
    auto lock = storage.tryTransition();
    if (!lock.owns_lock()) continue;
    storage.expire([&](const auto& entry) {
      std::lock_guard guard(slotsMutex);
      auto slot = slots.find({tenant, *entry.name});
      return slot == slots.end() || (!slot->second.leased.contains(entry.id) && !slot->second.retained.contains(entry.id));
    });
  }
}

TenantCatalog& Collections::catalog(std::string_view tenant) {
  std::lock_guard lock(catalogsMutex);
  auto it = catalogs.find(tenant);
  if (it == catalogs.end()) it = catalogs.emplace(std::string(tenant), std::make_unique<TenantCatalog>(*factory, tenant, config.node.id, lifetime)).first;
  return *it->second;
}

Collections::Transition::Transition(Collections& owner, CollectionId name) : owner(owner), name(std::move(name)) {
  {
    std::lock_guard lock(owner.slotsMutex);
    auto& slot = owner.slots[this->name];
    if (slot.busy) throw CollectionUnavailableError("collection '" + this->name.label() + "' is changing");
    slot.busy = true;
  }
  catalogLock = owner.catalog(this->name.tenant).transition();
}

Collections::Transition::~Transition() {
  std::lock_guard lock(owner.slotsMutex);
  auto it = owner.slots.find(name);
  it->second.busy = false;
  if (it->second.leased.empty() && it->second.retained.empty()) owner.slots.erase(it);
}

void Collections::release(const CollectionId& name, const std::string& incarnation) noexcept {
  std::lock_guard lock(slotsMutex);
  auto it = slots.find(name);
  if (it == slots.end()) return;
  if (auto leased = it->second.leased.find(incarnation); leased != it->second.leased.end()) it->second.leased.erase(leased);
  if (!it->second.busy && it->second.leased.empty() && it->second.retained.empty()) slots.erase(it);
}

void Collections::retire(const CollectionId& name, const std::string& selected) noexcept {
  try {
    auto& storage = catalog(name.tenant);
    for (const auto& incarnation : storage.incarnations(name.name)) {
      if (incarnation == selected) continue;
      {
        std::lock_guard lock(slotsMutex);
        auto it = slots.find(name);
        if (it != slots.end() && (it->second.leased.contains(incarnation) || it->second.retained.contains(incarnation))) continue;
      }
      try { storage.removeIncarnation(incarnation); }
      catch (const std::exception& e) { LOG_WARN("Incarnation cleanup '{}/{}' failed: {}", name.label(), incarnation, e.what()); }
    }
  } catch (const std::exception& e) { LOG_WARN("Incarnation cleanup '{}' failed: {}", name.label(), e.what()); }
}

bool Collections::reclaimStorage() {
  std::shared_ptr<Collection> oldest;
  auto time = CommitSnapshotRegistry::Clock::time_point::max();
  for (const auto& entry : entries()) if (auto shard = entry.collection->getShard()) {
    auto created = shard->getSnapshots().oldestReclaimablePin();
    if (created && *created < time) { time = *created; oldest = entry.collection; }
  }
  if (!oldest) return false;
  oldest->getShard()->getSnapshots().reclaimOldestPin();
  return true; // A concurrent drop also warrants retrying the allocation.
}

size_t Collections::cacheBytes(const CollectionId& id) const {
  auto it = cacheExceptions.find(id);
  return it == cacheExceptions.end() ? cacheDefaultBytes : it->second;
}

void Collections::applyCachePolicy(const CollectionId& id, const std::shared_ptr<Collection>& collection) {
  if (auto shard = collection->getShard()) {
    if (auto cache = shard->getReaderManager().filterCache) cache->resize(cacheBytes(id));
  }
}

void Collections::listCollection(const CollectionId& id, const std::shared_ptr<Collection>& collection) {
  std::lock_guard lock(listingMutex);
  listing[id.tenant].insert_or_assign(id.name, collection);
}

void Collections::registered(const CollectionId& id, const std::shared_ptr<Collection>& collection) {
  {
    std::lock_guard lock(cachePolicyMutex);
    applyCachePolicy(id, collection);
    listCollection(id, collection);
  }
  events.registered(id, collection, revision(id.tenant));
}

void Collections::removed(const CollectionId& id) {
  {
    std::lock_guard policyLock(cachePolicyMutex);
    cacheExceptions.erase(id);
    std::lock_guard lock(listingMutex);
    if (auto tenant = listing.find(id.tenant); tenant != listing.end()) {
      tenant->second.erase(id.name);
      if (tenant->second.empty()) listing.erase(tenant);
    }
  }
  events.removed(id, revision(id.tenant));
}

std::vector<Collections::Entry> Collections::setCacheBytes(
    std::string_view tenant, std::string_view collection, size_t bytes) {
  std::vector<Entry> selected;
  {
    std::lock_guard policyLock(cachePolicyMutex);
    {
      std::lock_guard lock(listingMutex);
      if (!collection.empty()) {
        CollectionId id{std::string(tenant.empty() ? CollectionId::kDefaultTenant : tenant),
                        std::string(collection)};
        if (auto t = listing.find(id.tenant); t != listing.end()) {
          if (auto c = t->second.find(id.name); c != t->second.end()) {
            selected.push_back({id, c->second, {}});
          }
        }
        if (selected.empty()) {
          validate(id);
          throw CollectionNotFoundError("collection '" + id.label() + "' does not exist");
        }
      } else {
        for (const auto& [t, collections] : listing) {
          if (!tenant.empty() && t != tenant) continue;
          for (const auto& [name, current] : collections) selected.push_back({{t, name}, current, {}});
        }
      }
    }
    if (tenant.empty() && collection.empty()) {
      cacheDefaultBytes = bytes;
      cacheExceptions.clear();
    } else {
      for (const auto& entry : selected) {
        if (bytes == cacheDefaultBytes) cacheExceptions.erase(entry.id);
        else cacheExceptions.insert_or_assign(entry.id, bytes);
      }
    }
    for (const auto& entry : selected) applyCachePolicy(entry.id, entry.collection);
  }
  for (auto& entry : selected) entry.error = entry.collection->getUnavailableReason();
  return selected;
}

std::vector<Collections::Entry> Collections::entries() {
  std::vector<Entry> result;
  {
    std::lock_guard lock(listingMutex);
    for (const auto& [tenant, collections] : listing)
      for (const auto& [name, collection] : collections) result.push_back({{tenant, name}, collection, {}});
  }
  for (auto& entry : result) entry.error = entry.collection->getUnavailableReason();
  return result;
}

std::vector<Collections::Entry> Collections::entries(std::string_view tenant) {
  std::vector<Entry> result;
  {
    std::lock_guard lock(listingMutex);
    if (auto it = listing.find(tenant); it != listing.end())
      for (const auto& [name, collection] : it->second) result.push_back({{it->first, name}, collection, {}});
  }
  for (auto& entry : result) entry.error = entry.collection->getUnavailableReason();
  return result;
}

std::vector<std::string> Collections::tenants() {
  std::lock_guard lock(listingMutex);
  std::vector<std::string> result;
  result.reserve(listing.size());
  for (const auto& entry : listing) result.push_back(entry.first);
  return result;
}

std::shared_ptr<Collection> Collections::makeCollection(const CollectionId& name, std::shared_ptr<Directory> directory) {
  auto col = std::make_shared<Collection>();
  col->id = name;
  col->shard = std::make_shared<Shard>(*col);
  col->shard->dir = std::move(directory);
  size_t bytes;
  {
    std::lock_guard lock(cachePolicyMutex);
    bytes = cacheBytes(name);
  }
  col->shard->snapshots = std::make_unique<CommitSnapshotRegistry>(*col->shard->dir,
      FilterCacheConfig{.maxBytes = bytes}, now, schemas, name.tenant, factory->retention);
  col->shard->getReaderManager().metrics = metrics;
  col->shard->getReaderManager().termHeads = std::make_shared<TermHeadsFields>(termHeads);
  col->shard->getReaderManager().wordRows = std::make_shared<WordRowsFields>(wordRows);
  col->shard->getReaderManager().columnCodes = std::make_shared<ColumnCodesFields>(columnCodes);
  col->shard->getReaderManager().logName = name.label();
  if (factory->freshness.enabled()) col->shard->getReaderManager().enableFreshness(factory->freshness, now);
  const auto& policy = config.replication;
  col->shard->snapshots->setPolicy({std::chrono::milliseconds(policy.pin_idle_timeout_ms), policy.pin_retained_bytes});
  return col;
}

void Collections::watch(Collection& collection) {
  // The registry belongs to this collection, so the hook never outlives it.
  auto& registry = collection.getShard()->getSnapshots();
  registry.onChange = [&events = events, &collection, &registry]() noexcept {
    events.updated(collection.getId(), collection, &registry);
  };
}

void Collections::observe(const CollectionId& name, Collection& collection) {
  watch(collection);
  if (factory->freshness.enabled()) {
    auto started = now();
    auto& registry = collection.getShard()->getSnapshots();
    auto snapshot = registry.snapshot();
    bool writer = collection.getShard()->getIndexWriter() != nullptr;
    auto selected = [&] {
      auto& storage = catalog(name.tenant);
      auto entry = writer ? storage.findForWriter(name.name) : storage.find(name.name);
      bool match = entry && entry->state == "active" && entry->id == snapshot->id.incarnation
          && (!writer || entry->node == config.node.id);
      if (writer && !match) throw WriterSupersededError();
      return match;
    };
    if (writer) selected();
    if (!registry.refreshShared(started, selected, writer)) {
      registry.readers.observationFailed();
    }
  }
}

std::string Collections::recoverWriter(const CollectionId& name, TenantCatalog& storage, const std::string& selected,
                                       WriterOpen& opened) {
  const auto& manifest = opened.manifest;
  if (!manifest.bytes || manifest.generation == manifest.highestGeneration) return selected;
  IncarnationState claimed;
  auto recovered = copySnapshot(storage, name.name, selected, manifest, false, &claimed);
  if (config.bucket_sync.enabled()) {
    auto prior = storage.directory(selected)->readPublished(BucketSyncer::predecessorsFile);
    auto predecessors = prior ? selected + '\n' + prior->bytes : selected;
    auto next = storage.directory(recovered);
    next->publishFile(BucketSyncer::predecessorsFile, std::as_bytes(std::span(predecessors)),
                      Directory::PublishMode::CREATE_ONLY);
    auto generation = std::to_string(manifest.generation);
    next->publishFile(BucketSyncer::holdFile, std::as_bytes(std::span(generation)), Directory::PublishMode::CREATE_ONLY);
  }
  LOG_ERROR("Recovered collection '{}' from snapshot {} below {}; using new incarnation {}",
            name.label(), manifest.generation, manifest.highestGeneration, recovered);
  storage.activate(name.name, recovered, selected);
  opened = WriterOpen(*storage.directory(recovered), std::move(claimed));
  return recovered;
}

static IdFilter::Options idFilterOptions(const IndexConfig& config) {
  IdFilter::Options options;
  options.kind = config.id_filter == "none" ? IdFilter::Kind::NONE
                 : config.id_filter == "bloom" ? IdFilter::Kind::BLOOM
                                               : IdFilter::Kind::FUSE;
  options.fingerprintBits = config.id_filter == "fuse8" ? 8 : 16;
  options.bitsPerKey = config.id_filter_bits_per_key;
  options.minBytes = config.id_filter_min_kb * 1024;
  options.maxFuseKeys = IdFilter::maxFuseKeysFor(config.max_ram_mb * 1024 * 1024);
  return options;
}

// Best-effort marker cleanup after snapshot verification.
static void clearMarkers(const CollectionId& name, Directory& dir, std::span<const std::string> markers) {
  if (markers.empty()) return;
  try { dir.deleteDurably(markers); }
  catch (const ReadOnlyError&) {}
  catch (const std::exception& e) { LOG_WARN("Cannot clear corruption markers of '{}': {}", name.label(), e.what()); }
}

// SET starts with the built-in fields and templates. The source default also
// applies to REPLACE_ALL, just as if the default schema had already been saved.
std::shared_ptr<Schema> Collections::newCollectionSchema(InitialSchema requested, std::string_view tenant) const {
  auto base = requested.mode == api::SchemaRequest_::Mode::SET ? Schema::createDefaultSchema(true) : nullptr;
  if (!requested.def && !config.index.source_default) return base;
  api::StoredResourceDef defaultSource;
  auto schema = compileSchemaChange(requested.def ? *requested.def : api::SchemaDef{}, requested.mode, base.get(),
      config.index.source_default ? &defaultSource : nullptr);
  if (requested.engine) requested.engine->checkSettings(schema, nullptr, tenant);
  return schema;
}

Collections::WriterInitialization Collections::openOrCreateWriter(const CollectionId& name,
    InitialSchema requested, bool startup) {
  auto& storage = catalog(name.tenant);
  std::shared_ptr<Schema> schema;
  for (;;) {
    if (auto entry = storage.findForWriter(name.name)) return initWriter(name, *entry, {}, startup);
    if (!schema) {
      if (requested.def) Signal::emit("initialSchemaPreparing", this);
      schema = newCollectionSchema(requested, name.tenant);
    }
    if (requested.def) {
      if (auto gate = updateGate->get()) (*gate)(name);
    }
    std::string reserved;
    try {
      reserved = storage.reserve(name.name, {}, true);
    } catch (const CollectionExistsError&) {
      // Open the winner without an initial schema so the change applies to
      // its current schema. If it has already gone, retry the reservation.
      continue;
    }
    return initWriter(name, storage.owned(reserved), std::move(schema), startup);
  }
}

Collections::WriterInitialization Collections::initWriter(const CollectionId& name, const TenantCatalog::Entry& entry,
    std::shared_ptr<Schema> initialSchema, bool startup) {
  auto& storage = catalog(name.tenant);
  if (entry.node != config.node.id) throw CollectionServedByError(entry.node);
  bool creating = entry.state == "reserved";
  if (creating && !initialSchema) throw CollectionUnavailableError("collection is being created");
  auto selected = entry.id;
  // A healthy reopen shares one root read and one listing. Copying a fallback
  // snapshot requires additional listings of the source and destination.
  WriterOpen opened(*storage.directory(selected), storage.claim(name.name, selected, creating ? "reserved" : "active"));
  if (!creating) selected = recoverWriter(name, storage, selected, opened);
  auto col = makeCollection(name, storage.directory(selected, factory->find<ObjectDirFactory>() != nullptr));
  CorruptionMarker::Observation observed;
  if (!creating) {
    auto& manifest = opened.manifest;
    if (!manifest.bytes) throw std::runtime_error("catalog selects an empty index directory");
    if (startup) {
      auto& dir = *col->shard->dir;
      observed = manifest.avoidListing(dir) ? CorruptionMarker::read(dir) : CorruptionMarker::read(dir, manifest.listingOf(dir));
      arena.execute([&] { verifyFiles(*col->shard->dir, Manifest::files(manifest.bytes), verifyOnOpen, observed.suspects); });
    }
  }
  col->shard->iw = std::make_shared<IndexWriter>(*col->shard->snapshots,
    std::move(initialSchema), &indexRamBudget,
    config.index.merge_factor, creating ? selected : std::string{}, &arena, std::move(opened), mergeStagePool);
  col->shard->iw->onSuperseded = storage.supersededLogger(selected);
  // Renames change the collection's name: the gate is asked with the current one.
  col->shard->iw->admissionCheck = [slot = updateGate, collection = std::weak_ptr<Collection>(col)] {
    auto gate = slot->get();
    if (!gate) return;
    if (auto current = collection.lock()) (*gate)(current->getId());
  };
  col->shard->iw->metrics = metrics;
  col->shard->iw->collectionMetrics = col->metrics;
  col->shard->iw->logName = name.label();
  col->shard->iw->perInverterRamBytes = (size_t)config.index.max_inverter_ram_mb * 1024 * 1024;
  col->shard->iw->pressureFlushFloorBytes = (size_t)config.index.pressure_flush_floor_mb * 1024 * 1024;
  col->shard->iw->parallelUpdateChunkDocs = (size_t)config.index.parallel_update_chunk_docs;
  col->shard->iw->parallelUpdateMaxChunks = config.index.parallel_update_max_chunks;
  col->shard->iw->idFilterOptions = idFilterOptions(config.index);
  if (config.index.rabitq_blocks != "auto") col->shard->iw->rabitqBlocks = config.index.rabitq_blocks == "always";
  col->shard->iw->maxMergeWorkingSetBytes = config.index.max_merge_working_set_mb * 1024 * 1024;
  col->shard->iw->minFreeDiskBytes = (uint64_t)config.index.min_free_disk_mb * 1024 * 1024;
  col->shard->iw->setMergeLimitDefaults(config.index.mergeLimitDefaults());
  auto openedSnapshot = col->shard->snapshots->snapshot();
  if (openedSnapshot->id.incarnation != selected) throw std::runtime_error("Snapshot incarnation does not match catalog selection");
  if (creating) storage.activate(name.name, selected);
  retire(name, selected);
  observe(name, *col);
  // Marked files still referenced by the selected snapshot passed verification.
  clearMarkers(name, *col->shard->dir, observed.markers);
  col->shard->iw->activateQuietMerges();
  Signal::emit("collectionInitialized", col.get());
  return {std::move(col), creating ? std::move(openedSnapshot) : nullptr};
}

// Read-only and follower collections serve their selected local snapshot.
std::shared_ptr<Collection> Collections::openCollection(const CollectionId& name, Role role,
                                                        const std::optional<TenantCatalog::Entry>& selected) {
  std::shared_ptr<Collection> col;
  if (role == Role::WRITER) {
    if (selected && selected->state != "active") throw CollectionUnavailableError("collection is being created");
    col = selected ? initWriter(name, *selected, {}, true).collection
                   : openOrCreateWriter(name, {}, true).collection;
  } else {
    if (!selected || selected->state != "active") throw ReadOnlyError("Collection has no catalog selection");
    col = makeCollection(name, catalog(name.tenant).directory(selected->id));
    auto markers = arena.execute([&] { return col->shard->snapshots->openLocalSnapshot(verifyOnOpen); });
    if (col->shard->snapshots->snapshot()->id.incarnation != selected->id) throw std::runtime_error("Snapshot incarnation does not match catalog selection");
    observe(name, *col);
    if (role == Role::FOLLOWER) clearMarkers(name, *col->shard->dir, markers);
  }
  return col;
}

// The open itself needs no tenant lock. Registering does: a rename, swap or
// restore replaces the tenant's whole listing with one it built earlier under
// that lock, and would drop a collection registered in between.
void Collections::openOne(Opened& row, Role role, const std::shared_ptr<Collection>& expected) {
  // Keep the name and its data on failure. Attach updates the existing
  // placeholder in place; only a successful open replaces its map binding.
  auto failed = [&](std::string reason) {
    row.error = std::move(reason);
    auto registering = catalog(row.id.tenant).transition();
    if (expected) {
      expected->fail(row.error);
      row.collection = expected;
      registered(row.id, expected);
    } else row.collection = unavailable(row.id, row.error);
    if (role == Role::FOLLOWER) try {
      auto incarnations = catalog(row.id.tenant).incarnations(row.id.name);
      std::lock_guard lock(slotsMutex);
      slots[row.id].retained.insert(incarnations.begin(), incarnations.end());
    } catch (const std::exception& e) { LOG_WARN("Cannot list incarnations of '{}': {}", row.id.label(), e.what()); }
  };
  try {
    validate(row.id);
    auto& storage = catalog(row.id.tenant);
    auto selected = row.incarnation ? std::optional(storage.owned(*row.incarnation)) : storage.find(row.id.name);
    if (role != Role::READ_ONLY && selected && selected->node != config.node.id) throw CollectionServedByError(selected->node);
    if (selected && selected->state == "active") row.incarnation = selected->id;
    if (row.incarnation && !CommitId::validIncarnation(*row.incarnation)) throw std::runtime_error("catalog selects an invalid incarnation");
    if (!row.incarnation && role == Role::FOLLOWER) return; // Preserve a restarted download's reservation.
    auto collection = openCollection(row.id, role, selected);
    auto registering = storage.transition();
    {
      std::lock_guard lock(cachePolicyMutex);
      applyCachePolicy(row.id, collection);
      bool installed = expected ? map.replace(row.id, expected, collection) : map.insert(row.id, collection);
      if (!installed) throw CollectionUnavailableError("collection changed while opening");
      listCollection(row.id, collection);
    }
    row.collection = std::move(collection);
    events.registered(row.id, row.collection, revision(row.id.tenant));
    registering.unlock();
    if (expected) {
      {
        std::lock_guard lock(slotsMutex);
        slots[row.id].retained.clear();
      }
      retire(row.id, row.collection->getShard()->getSnapshots().snapshot()->id.incarnation);
    }
    LOG_INFO("Loaded collection: {}", row.id.label());
  } catch (const CollectionServedByError& e) {
    failed(e.what());
    throw;
  } catch (const std::exception& e) {
    LOG_ERROR("Failed to load collection '{}': {}", row.id.label(), e.what());
    failed(loadFailureReason(e));
    throw;
  }
}

std::vector<Collections::Opened> Collections::open(Role role) {
  if (role != Role::READ_ONLY) {
    for (const auto& tenant : TenantCatalog::tenants(*factory)) catalog(tenant).recover(role == Role::FOLLOWER);
  }
  auto names = TenantCatalog::collections(*factory);
  if (!config.bucket_sync.enabled() && names.empty() && role != Role::FOLLOWER) {
    names.push_back(CollectionId::of(kDefaultCollectionName));
  }
  std::vector<Opened> rows;
  rows.reserve(names.size());
  for (const auto& name : names) rows.push_back(Opened{name, nullptr, std::nullopt, {}});
  // Several at a time: on a remote store an open is a series of round trips,
  // and nothing ties one collection's open to another's (each has its own
  // name, map slot and incarnation; catalog changes are conditional). Full
  // verification stays one collection at a time, which bounds the checksum
  // descriptors it holds. A follower seeds its downloads one at a time.
  parallelOpens(rows.size(), role == Role::FOLLOWER || verifyOnOpen ? 1 : config.store.open_threads, [&](size_t i) {
    try { openOne(rows[i], role); }
    catch (const std::exception&) {} // The failed row is registered and kept in the result.
  });
  return rows;
}

std::shared_ptr<Collection> Collections::unavailable(const CollectionId& name, std::string reason) {
  auto placeholder = Collection::placeholder(name, std::move(reason));
  if (!map.insert(name, placeholder)) return map.get(name);
  registered(name, placeholder);
  return placeholder;
}

void Collections::fail(const CollectionId& name, const std::shared_ptr<Collection>& collection, const std::string& reason,
                       std::span<const std::string> suspects) {
  unused(name);
  if (auto shard = collection->getShard(); shard && !suspects.empty()) {
    try { CorruptionMarker::write(*shard->dir, suspects, reason); }
    catch (const ReadOnlyError&) {}
    catch (const std::exception& e) { LOG_WARN("Cannot record suspect files of '{}': {}", collection->getId().label(), e.what()); }
  }
  collection->fail(reason);
  events.updated(collection->getId(), *collection);
}

void Collections::unload(const CollectionId& name, const std::shared_ptr<Collection>& expected, std::string reason) {
  Transition transition(*this, name);
  unload(transition, expected, std::move(reason));
}

void Collections::unload(const Transition& transition, const std::shared_ptr<Collection>& expected, std::string reason) {
  const auto& name = transition.name;
  auto shard = expected->getShard();
  auto snapshot = shard ? shard->getSnapshots().snapshot() : nullptr;
  auto placeholder = Collection::placeholder(name, std::move(reason));
  if (!map.replace(name, expected, placeholder)) throw std::runtime_error("collection '" + name.label() + "' changed before unloading");
  if (snapshot) {
    std::lock_guard lock(slotsMutex);
    slots[name].retained.insert(snapshot->id.incarnation);
  }
  registered(name, placeholder);
  if (shard) shard->snapshots->detach();
}

std::shared_ptr<Collection> Collections::inCreationSlot(const CollectionId& key,
    const std::function<std::shared_ptr<Collection>()>& build) {
  for (;;) {
    bool builder = false;
    try {
      return map.getOrCreate(key, [&] {
        builder = true;
        return build();
      });
    } catch (const ApiError& e) {
      // Invalid request data belongs to the builder. Waiters retry with their
      // own request once the failed attempt releases the slot.
      if (builder || e.kind != ErrorKind::INVALID_REQUEST) throw;
    }
  }
}

Collections::WriterInitialization Collections::getOrCreateWriter(const CollectionId& key, bool autoCreate,
    InitialSchema requested) {
  validate(key);
  if (auto existing = map.get(key)) return {std::move(existing), nullptr};
  if (!autoCreate) throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  // Concurrent first writers wait on the map's creation slot, which lets them
  // help run work rather than block. The builder owns the name's transition and
  // announces the collection before the map publishes it.
  WriterInitialization opened;
  auto collection = inCreationSlot(key, [&] {
    Transition transition(*this, key);
    try {
      opened = openOrCreateWriter(key, requested);
      LOG_INFO("{} collection: {}", opened.initialSnapshot ? "Created" : "Opened", key.label());
    } catch (const CollectionServedByError& e) { opened.collection = Collection::placeholder(key, e.what()); }
    registered(key, opened.collection);
    return opened.collection;
  });
  // A schema write that created the collection already published its change.
  // Return that exact snapshot even if a waiter has since changed the schema.
  if (requested.def && opened.initialSnapshot) return opened;
  // A removal can follow the creation before this caller re-reads the entry.
  if (!collection) throw CollectionUnavailableError("collection '" + key.label() + "' changed during creation");
  return {std::move(collection), nullptr};
}

std::shared_ptr<Collection> Collections::getOrCreate(const CollectionId& key, bool autoCreate) {
  return getOrCreateWriter(key, autoCreate, {}).collection;
}

std::shared_ptr<Collection> Collections::create(const CollectionId& key, const api::SchemaDef* schema, SearchEngine* engine) {
  validate(key);
  bool createdHere = false;
  std::shared_ptr<Collection> created;
  std::exception_ptr createFailure;
  inCreationSlot(key, [&] {
    createdHere = true;
    Transition transition(*this, key);
    auto initialSchema = newCollectionSchema({.def = schema, .engine = engine}, key.tenant);
    std::string reserved;
    try {
      reserved = catalog(key.tenant).reserve(key.name, {}, true);
      created = initWriter(key, catalog(key.tenant).owned(reserved), std::move(initialSchema)).collection;
      LOG_INFO("Created collection: {}", key.label());
      registered(key, created);
      return created;
    } catch (...) {
      createFailure = std::current_exception();
      std::shared_ptr<Collection> failed;
      try {
        if (created && created->shard && created->shard->iw) created->shard->iw->close();
        if (!reserved.empty()) {
          auto& storage = catalog(key.tenant);
          storage.retire(key.name, reserved);
          storage.removeIncarnation(reserved);
        }
      } catch (const std::exception& e) {
        LOG_ERROR("collection '{}': create failed and cleanup failed: {}", key.label(), e.what());
        failed = Collection::placeholder(key, "create failed and cleanup failed (see server log)");
      } catch (...) {
        failed = Collection::placeholder(key, "create failed and cleanup failed: unknown non-standard exception");
      }
      if (!failed) std::rethrow_exception(createFailure);
      registered(key, failed);
      return failed;
    }
  });
  if (createFailure) std::rethrow_exception(createFailure);
  if (!createdHere) throw CollectionExistsError("collection '" + key.label() + "' already exists");
  // The collection this call built, even if a removal has since replaced it.
  return created;
}

namespace {
// What each part of a split keeps: whole segments, and segments shared by
// several parts, of which it keeps the documents it owns.
struct SplitPlan {
  static constexpr uint16_t NONE = UINT16_MAX;
  struct Shared {
    std::vector<uint16_t> owner;  // per document: its part, NONE when deleted
    std::vector<int32_t> live;    // per part: documents owned
  };
  std::vector<std::set<uint64_t>> whole;
  std::map<uint64_t, Shared> shared;
  std::vector<uint64_t> docs;
  std::vector<uint32_t> segments;
  explicit SplitPlan(size_t parts) : whole(parts), docs(parts), segments(parts) {}
};

// Whole segments, largest first, each to the part with the fewest documents.
SplitPlan planBySegments(const api::IndexInfo& info, size_t parts) {
  std::vector<const api::SegmentInfo*> segments;
  for (const auto& seg : info.segments) if (seg.live_docs > 0) segments.push_back(&seg);
  if (segments.size() < parts) {
    throw RequestError(std::format("a split into {} collections needs at least {} segments with documents; the collection has {}",
                                   parts, parts, segments.size()));
  }
  std::ranges::sort(segments, [](const auto* a, const auto* b) {
    return a->live_docs != b->live_docs ? a->live_docs > b->live_docs : a->seg_id < b->seg_id;
  });
  SplitPlan plan(parts);
  for (const auto* seg : segments) {
    auto part = (size_t)(std::ranges::min_element(plan.docs) - plan.docs.begin());
    plan.whole[part].insert(seg->seg_id);
    plan.docs[part] += (uint64_t)seg->live_docs;
    plan.segments[part]++;
  }
  return plan;
}

// Each document goes to the part xxh3-64 (seed 1) of its key value selects,
// modulo the number of parts, so a client can route later updates the same way.
// The seed keeps routing apart from the seed-0 hashes of a part's own terms
// (the dictionary's check byte, the id filter), which would otherwise hold few
// distinct values among the keys of one part.
// Terms ascend, so a document with several values goes with its least one;
// a document without the key goes to the first part.
SplitPlan planByKey(IndexReader& reader, std::string_view key, size_t parts, const std::function<void()>& progress) {
  SplitPlan plan(parts);
  for (auto& seg : reader.segments()) {
    progress();
    if (seg.numLive() == 0) continue;
    int32_t maxDoc = seg.maxDoc();
    std::vector<uint16_t> owner((size_t)maxDoc, SplitPlan::NONE);
    auto& postings = seg.postingsReader();
    if (const auto* info = postings.fieldInfo(key); info && (info->terms() || info->docsWithField > 0)) {
      // A segment written before the field's current definition. Without
      // postings its documents would all go to the first part, whatever
      // their values, and later routed updates would miss them.
      if ((info->type != FieldType::ID && info->type != FieldType::STRING) || !(info->flags & FieldType::INDEX_DOCS)
          || !info->terms()) {
        throw RequestError("split key '" + std::string(key) + "' is not an indexed string field in every segment");
      }
      auto guard = MemPool::threadLocalPoolGuard();
      TermsEnum terms(guard.pool(), postings, *info);
      while (terms.nextTerm()) {
        auto term = (std::string_view)terms.term();
        auto part = (uint16_t)(XXH3_64bits_withSeed(term.data(), term.size(), 1) % parts);
        DocsOnlyEnum docs(terms);
        for (int32_t doc = docs.next(); doc != DocsEnumMeta::END; doc = docs.next()) {
          if (owner[(size_t)doc] == SplitPlan::NONE) owner[(size_t)doc] = part;
        }
      }
    }
    const auto* live = seg.liveDocs();
    std::vector<int32_t> counts(parts);
    for (int32_t doc = 0; doc < maxDoc; doc++) {
      auto& part = owner[(size_t)doc];
      if (live && !live->bitset().get(doc)) part = SplitPlan::NONE;
      else counts[part == SplitPlan::NONE ? (part = 0) : part]++;
    }
    size_t holders = 0, holder = 0;
    for (size_t part = 0; part < parts; part++) {
      if (counts[part] == 0) continue;
      plan.docs[part] += (uint64_t)counts[part];
      plan.segments[part]++;
      holders++;
      holder = part;
    }
    if (holders == 1) plan.whole[holder].insert(seg.segInfo.seg_id);
    else plan.shared.emplace(seg.segInfo.seg_id, SplitPlan::Shared{std::move(owner), std::move(counts)});
  }
  return plan;
}

// Keeps a part's segments, writing a live docs generation of the new lifetime
// for each shared one. The composition changed, so index-scope aux indexes,
// which cover the whole source, are dropped.
SnapshotEdit keepSegments(const SplitPlan& plan, size_t part) {
  return [&plan, part](api::IndexInfo& info, Directory& dir, uint64_t writerEpoch, std::pmr::memory_resource& mr) {
    std::span<const api::SegmentInfo> kept;
    auto* out = api::build::allocArray(kept, plan.segments[part], mr);
    size_t n = 0;
    for (const auto& seg : info.segments) {
      if (plan.whole[part].contains(seg.seg_id)) { out[n++] = seg; continue; }
      auto shared = plan.shared.find(seg.seg_id);
      if (shared == plan.shared.end() || shared->second.live[part] == 0) continue;
      auto& copy = out[n++] = seg;
      int32_t live = shared->second.live[part];
      screaming::RAMFixedBitSet bits(seg.max_doc);
      for (int32_t doc = 0; doc < seg.max_doc; doc++) if (shared->second.owner[(size_t)doc] == part) bits.set(doc);
      std::vector<FileDescriptor> written;
      LiveDocsWriter::writeLiveDocs(dir, seg.seg_id, seg.creator_epoch, seg.live_gen + 1, writerEpoch, bits,
                                    seg.max_doc, live, &written);
      auto previous = seg.live_gen == 0 ? std::string{}
          : Postings::getLiveDocsFileName(Postings::segmentKey(seg.seg_id, seg.creator_epoch), seg.live_gen, seg.live_epoch);
      std::span<const api::FileDescriptor> files;
      auto* file = api::build::allocArray(files, seg.files.size() + 1, mr);
      size_t f = 0;
      for (const auto& existing : seg.files) if (existing.name != previous) file[f++] = existing;
      file[f++] = {api::build::arenaStr(mr, written[0].name), written[0].size, written[0].xxh3};
      copy.files = files.first(f);
      copy.live_gen = seg.live_gen + 1;
      copy.live_epoch = writerEpoch;
      copy.live_docs = live;
    }
    assert(n == plan.segments[part]);
    info.segments = kept;
    info.aux_indexes = {};
    info.core_gen++;
  };
}

// A routing key must be a root-level id or indexed string field: a key under
// a nested path holds the values of child rows, not of the document, and a
// flattened field indexes key paths with its leaves, not values a client can
// hash.
void requireSplitKey(const Schema* schema, std::string_view key) {
  auto* type = schema ? schema->getFieldTypePtr(key) : nullptr;
  bool nested = false;
  for (auto dot = key.find('.'); schema && dot != std::string_view::npos; dot = key.find('.', dot + 1)) {
    nested = nested || schema->isNestedPath(key.substr(0, dot));
  }
  if (!type || nested || (type->type() != FieldType::ID && type->type() != FieldType::STRING) || !type->indexed()
      || flattenedType(type)) {
    throw RequestError("split key '" + std::string(key) + "' must be the id or an indexed string field of the document");
  }
}
}

std::vector<Collections::SplitPart> Collections::split(const CollectionId& from, std::span<const CollectionId> to,
                                                       std::string_view key) {
  validate(from);
  if (to.size() < 2 || to.size() > kMaxSplitParts) {
    throw RequestError(std::format("a split needs 2 to {} target collections", kMaxSplitParts));
  }
  std::set<std::string_view> names;
  for (const auto& id : to) {
    validate(id);
    if (id.tenant != from.tenant) throw RequestError("split targets must be in the tenant of the split collection");
    if (id.name == from.name || !names.insert(id.name).second) {
      throw RequestError("split targets must be distinct and differ from the split collection");
    }
  }
  auto source = map.get(from);
  if (!source) throw CollectionNotFoundError("collection '" + from.label() + "' does not exist");
  auto shard = source->getShard();
  if (!shard || source->isFailed()) throw CollectionUnavailableError("collection '" + from.label() + "' is unavailable");
  if (shard->isReadOnly()) throw ReadOnlyError("collection '" + from.label() + "' is not written by this node");

  // Every acknowledged update is in the snapshot. Its pin keeps the files
  // linkable while the parts are made. One step (copying a part's files from a
  // backend without hard links, or scanning a large segment's key terms) can
  // outlast the pin idle timeout, so a keepalive touches the pin until the
  // split returns; each step checks it is still held.
  shard->iw->commit();
  auto snapshot = shard->snapshots->acquire();
  if (!snapshot) throw CollectionUnavailableError("collection '" + from.label() + "' has no snapshot");
  std::jthread keepAlive([&registry = *shard->snapshots, id = snapshot->id](std::stop_token finished) {
    std::mutex mutex;
    std::condition_variable_any timer;
    std::unique_lock lock(mutex);
    auto tick = std::max(std::chrono::milliseconds(1), registry.pinIdleTimeout() / 3);
    while (!finished.stop_requested()) {
      timer.wait_for(lock, finished, tick, [] { return false; });
      // A revoked pin stays revoked: the next step reports it.
      if (!finished.stop_requested() && !registry.touch(id)) return;
    }
  });
  auto refreshPin = [&] {
    if (!shard->snapshots->touch(snapshot->id, 1)) {
      throw CollectionUnavailableError("the snapshot of '" + from.label() + "' being split expired; retry the split");
    }
  };
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(snapshot->bytes, arena);
  if (!key.empty()) requireSplitKey(snapshot->schema.get(), key);
  auto plan = key.empty() ? planBySegments(info, to.size())
                          : planByKey(*std::make_shared<IndexReader>(shard->snapshots->dir, *snapshot), key, to.size(), refreshPin);
  Manifest manifest;
  manifest.bytes = snapshot->bytes;
  manifest.generation = manifest.highestGeneration = snapshot->id.index_gen;
  for (const auto& target : to) {
    if (map.get(target)) throw CollectionExistsError("collection '" + target.label() + "' already exists");
  }

  // Copy every part outside the catalog lock. A reserved incarnation is
  // discarded at writer startup, so a crash here leaves nothing behind.
  auto& storage = catalog(from.tenant);
  std::vector<std::pair<std::string, std::string>> reserved;
  // Returns the parts whose removal failed.
  auto discard = [&]() noexcept {
    std::vector<size_t> failed;
    for (size_t i = 0; i < reserved.size(); i++) {
      try {
        storage.retire(reserved[i].first, reserved[i].second);
        storage.removeIncarnation(reserved[i].second);
      } catch (const std::exception& e) {
        LOG_WARN("Cannot remove split part '{}': {}", reserved[i].first, e.what());
        failed.push_back(i);
      }
    }
    return failed;
  };
  try {
    for (size_t i = 0; i < to.size(); i++) {
      refreshPin();
      reserved.emplace_back(to[i].name, copySnapshotAs(storage, to[i].name, snapshot->id.incarnation, manifest, keepSegments(plan, i)));
    }
    refreshPin();
  } catch (...) {
    discard();
    throw;
  }

  // One catalog update activates every part, so a restart finds all or none.
  // Parts are registered only once every one of them is open.
  std::vector<std::unique_ptr<Transition>> transitions;
  std::vector<std::shared_ptr<Collection>> created;
  try {
    for (const auto& target : to) {
      transitions.push_back(std::make_unique<Transition>(*this, target));
      if (map.get(target)) throw CollectionExistsError("collection '" + target.label() + "' already exists");
    }
    storage.activate(reserved);
    for (size_t i = 0; i < to.size(); i++) {
      created.push_back(initWriter(to[i], storage.owned(reserved[i].second)).collection);
    }
  } catch (...) {
    for (const auto& collection : created) {
      try { collection->shard->iw->close(); }
      catch (const std::exception& e) { LOG_WARN("Cannot close split part '{}': {}", collection->getId().label(), e.what()); }
    }
    // As a failed create: a part that could not be removed stays unavailable
    // until deleted, rather than reappearing at the next start.
    for (size_t i : discard()) unavailable(to[i], "split failed and its cleanup failed");
    throw;
  }
  std::vector<SplitPart> parts;
  for (size_t i = 0; i < to.size(); i++) {
    // The transitions turn away other creators; one may still be leaving.
    while (!map.insert(to[i], created[i])) {
      if (map.get(to[i])) throw std::logic_error("collection '" + to[i].label() + "' registered during its split");
      std::this_thread::yield();
    }
    registered(to[i], created[i]);
    LOG_INFO("Created collection {} from {} segments of {}", to[i].label(), plan.segments[i], from.label());
    parts.push_back({to[i], created[i], plan.docs[i], plan.segments[i]});
  }
  return parts;
}

void Collections::remove(const CollectionId& key, bool mustExist) {
  // Empty means the request never named a collection - a malformed request,
  // not a missing collection.
  if (key.name.empty()) throw InvalidCollectionNameError("collection name is empty");
  // Otherwise lookup-only: every map key came from a validated create or catalog.
  auto& storage = catalog(key.tenant);
  Transition transition(*this, key);
  {
    std::lock_guard lock(slotsMutex);
    if (!slots[key].leased.empty()) throw CollectionUnavailableError("collection '" + key.label() + "' has a staged replacement");
  }
  auto collection = map.get(key);
  if (!collection) {
    if (mustExist) {
      validate(key);
      throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
    }
    storage.remove(key.name);
    return;
  }
  if (auto entry = storage.find(key.name); entry && entry->node != config.node.id) throw CollectionServedByError(entry->node);
  // The placeholder answers resolution while the transition holds the name.
  auto deleting = Collection::placeholder(key, std::string(DELETING_REASON));
  if (!map.replace(key, collection, deleting)) {
    throw CollectionUnavailableError("collection '" + key.label() + "' changed while deletion started");
  }
  registered(key, deleting);
  // Logged up front: the fsyncs and tree removal below can block for minutes.
  LOG_INFO("Deleting collection: {}", key.label());
  auto started = std::chrono::steady_clock::now();
  auto fail = [&](std::string reason) {
    LOG_WARN("Delete of collection '{}' failed: {}", key.label(), reason);
    auto failed = Collection::placeholder(key, "delete failed: " + reason);
    if (map.replace(key, deleting, failed)) registered(key, failed);
  };
  try {
    if (auto shard = collection->getShard()) {
      if (shard->iw) shard->iw->close();
      shard->snapshots->close();
    }
    storage.remove(key.name);
  } catch (const std::exception& e) {
    LOG_ERROR("collection '{}': delete failed: {}", key.label(), e.what());
    fail("see server log");
    throw;
  } catch (...) {
    fail("unknown non-standard exception");
    throw;
  }
  {
    std::lock_guard lock(slotsMutex);
    slots[key].retained.clear();
  }
  if (!map.erase(key, deleting)) {
    throw std::runtime_error("collection '" + key.label() + "' tombstone disappeared during deletion");
  }
  removed(key);
  LOG_INFO("Deleted collection: {} in {} ms", key.label(),
           (int64_t)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - started).count());
}

void Collections::detach(const CollectionId& key, std::string_view target, bool discard) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("collection detach is unavailable while bucket sync is configured");
  if (factory->find<ObjectDirFactory>()) throw ReadOnlyError("collection detach is unavailable on a direct bucket writer");
  if (config.read_only || !config.replication.source.empty()) throw ReadOnlyError("cannot detach collections on a read-only node or follower");
  validate(key);
  NodeConfig{std::string(target)}.validate();
  if (target == config.node.id) throw std::invalid_argument("detach target must differ from this node's id");
  Transition transition(*this, key);
  {
    std::lock_guard lock(slotsMutex);
    if (!slots[key].leased.empty()) throw CollectionUnavailableError("collection '" + key.label() + "' has a staged replacement");
  }
  auto& storage = catalog(key.tenant);
  auto entry = storage.find(key.name);
  if (!entry || entry->state != "active") throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  if (entry->node != config.node.id) throw CollectionServedByError(entry->node);
  auto collection = map.get(key);
  auto shard = collection ? collection->getShard() : nullptr;
  if (!shard || !shard->iw) throw CollectionNotFoundError("collection '" + key.label() + "' is not loaded here");
  auto snapshot = shard->snapshots->snapshot();
  if (!snapshot || snapshot->id.incarnation != entry->id) throw CollectionUnavailableError("loaded incarnation is no longer selected");
  std::exception_ptr commitFailure;
  // A demoted writer committed and closed already. Otherwise refuse new
  // updates before the final commit (as demote does), so each is in it or
  // refused whole, never admitted after it and then dropped by the close.
  bool demoted = shard->readOnly.exchange(true, std::memory_order_acq_rel);
  shard->iw->stopAdmission();
  if (!demoted) {
    if (auto failure = shard->iw->getFailureReason()) {
      LOG_WARN("Detaching '{}' to '{}' without a final commit after writer failure: {}", key.label(), target, *failure);
    } else {
      try { shard->iw->commit(); }
      catch (const std::exception& e) {
        if (!discard) {
          // Keep a writer that can still commit, with its unpublished updates.
          // One the failure left unable to has nothing to keep it for.
          if (!shard->iw->getFailureReason()) {
            shard->iw->resumeAdmission();
            shard->readOnly.store(false, std::memory_order_release);
            throw;
          }
          commitFailure = std::current_exception();
        }
        LOG_WARN("Detaching '{}' to '{}', discarding unpublished updates, the final commit failed: {}", key.label(), target, e.what());
      }
    }
  }
  try { shard->iw->close(); }
  catch (...) { if (!commitFailure) commitFailure = std::current_exception(); }

  std::exception_ptr handoffFailure;
  bool assigned = false;
  try { assigned = storage.assign(entry->id, config.node.id, target); }
  catch (...) { handoffFailure = std::current_exception(); }
  std::string reason = CollectionServedByError(target).what();
  if (!assigned) {
    reason = "assignment unavailable after detach";
    try {
      auto state = storage.read();
      auto current = std::ranges::find(state.entries, entry->id, &TenantCatalog::Entry::id);
      if (current != state.entries.end()) reason = CollectionServedByError(current->node).what();
      else reason = "incarnation is no longer in the catalog";
    } catch (...) {} // A failed catalog read must not leave a closed writer registered.
    if (!handoffFailure) handoffFailure = std::make_exception_ptr(CollectionUnavailableError("handoff failed: " + reason));
  }
  unload(transition, collection, std::move(reason));
  if (handoffFailure) std::rethrow_exception(handoffFailure);
  if (commitFailure) std::rethrow_exception(commitFailure);
}

void Collections::close(const CollectionId& key, bool discard) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("collection close is unavailable while bucket sync is configured");
  if (!config.replication.source.empty()) throw ReadOnlyError("cannot close collections on a follower");
  validate(key);
  Transition transition(*this, key);
  auto collection = map.get(key);
  auto shard = collection ? collection->getShard() : nullptr;
  if (!shard) throw CollectionNotFoundError("collection '" + key.label() + "' is not loaded here");
  {
    std::lock_guard lock(slotsMutex);
    if (!slots[key].leased.empty()) throw CollectionUnavailableError("collection '" + key.label() + "' has a staged replacement");
  }
  std::exception_ptr commitFailure;
  // A demoted writer committed and closed already. Otherwise refuse new
  // updates before the final commit, as demote does: the flag refuses
  // requests that start from now, stopAdmission those that passed it
  // already, so each is in the final commit or refused whole. A writer that
  // has already failed cannot publish: its unpublished updates are dropped,
  // as on any writer failure, and close succeeds.
  if (shard->iw && !shard->readOnly.exchange(true, std::memory_order_acq_rel)) {
    shard->iw->stopAdmission();
    if (!shard->iw->getFailureReason()) {
      try { shard->iw->commit(); }
      catch (const std::exception& e) {
        if (!discard) {
          // Keep a writer that can still commit, with its unpublished updates.
          // One the failure left unable to has nothing to keep it for.
          if (!shard->iw->getFailureReason()) {
            shard->iw->resumeAdmission();
            shard->readOnly.store(false, std::memory_order_release);
            throw;
          }
          commitFailure = std::current_exception();
        }
        LOG_WARN("Closing '{}', discarding unpublished updates, the final commit failed: {}", key.label(), e.what());
      }
    }
    try { shard->iw->close(); }
    catch (...) { if (!commitFailure) commitFailure = std::current_exception(); }
  }
  unload(transition, collection, "collection '" + key.label() + "' was closed on this node");
  LOG_INFO("Closed collection: {}", key.label());
  if (commitFailure) std::rethrow_exception(commitFailure);
}

void Collections::setUpdateGate(UpdateGate gate) {
  // Cleared before the slot when removing, set after it when installing: a
  // writer that sees the flag loads either a gate it then holds or nothing.
  const bool installing = static_cast<bool>(gate);
  if (!installing) updateGate->installed.store(false, std::memory_order_release);
  auto previous = updateGate->gate.exchange(installing ? std::make_shared<const UpdateGate>(std::move(gate)) : nullptr,
                                            std::memory_order_acq_rel);
  if (installing) updateGate->installed.store(true, std::memory_order_release);
  // Every call holds a copy loaded from the slot, and none can load this one
  // any more: it is idle once this is the last reference.
  while (previous && previous.use_count() > 1) std::this_thread::yield();
  std::atomic_thread_fence(std::memory_order_acquire);
}

void Collections::demote(const CollectionId& key) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("collection demote is unavailable while bucket sync is configured");
  validate(key);
  Transition transition(*this, key);
  auto collection = map.get(key);
  if (!collection) throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  auto shard = collection->getShard();
  if (!shard || !shard->iw || shard->readOnly.load(std::memory_order_acquire)) return;
  // Refuse new updates first, then make what was accepted durable, then
  // let the writer go. The registry and its readers stay: searches go on.
  // The flag refuses requests that start from now; stopAdmission refuses, at
  // the writer's admission, those that passed it already: an update is
  // sequenced before the final commit (and is in it) or refused whole.
  shard->readOnly.store(true, std::memory_order_release);
  shard->iw->stopAdmission();
  try { shard->iw->commit(); }
  catch (...) {
    shard->iw->resumeAdmission();
    shard->readOnly.store(false, std::memory_order_release);
    throw;
  }
  // Once the close has begun the writer is unusable, so the flag stays set.
  shard->iw->close();
  LOG_INFO("Demoted collection to read-only: {}", key.label());
}

std::shared_ptr<Collection> Collections::attach(const CollectionId& key, Role role, bool force) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("collection attach is unavailable while bucket sync is configured");
  if (role == Role::FOLLOWER) throw std::invalid_argument("attach opens a writer or a read-only collection");
  if (!config.replication.source.empty() || (config.read_only && role == Role::WRITER)) {
    throw ReadOnlyError("cannot attach collections on a read-only node or follower");
  }
  validate(key);
  Transition transition(*this, key);
  auto& storage = catalog(key.tenant);
  auto entry = storage.find(key.name);
  if (!entry || entry->state != "active") throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  auto expected = map.get(key);
  if (expected && expected->getShard()) throw CollectionExistsError("collection '" + key.label() + "' is already loaded");
  if (role == Role::WRITER && entry->node != config.node.id) {
    if (!force) throw CollectionServedByError(entry->node);
    if (!storage.assign(entry->id, entry->node, config.node.id)) throw CollectionUnavailableError("collection assignment changed before attach");
  }
  // The transition keeps the name for this attach. Opening is a series of round
  // trips on a remote store, so the tenant's other collections change meanwhile.
  transition.catalogLock.unlock();
  // A read-only view follows the catalog selection; owned() would refuse another node's incarnation.
  Opened row{key, nullptr, role == Role::WRITER ? std::optional(entry->id) : std::nullopt, {}};
  openOne(row, role, expected);
  return row.collection;
}

void Collections::dropWriter(const CollectionId& id, Shard& shard) noexcept {
  if (!shard.iw) return;
  shard.readOnly.store(true, std::memory_order_release);
  shard.iw->stopAdmission();
  try { shard.iw->close(); }
  catch (const std::exception& e) { LOG_WARN("Closing the writer of '{}' without a commit: {}", id.label(), e.what()); }
  catch (...) { LOG_WARN("Closing the writer of '{}' without a commit failed", id.label()); }
}

std::shared_ptr<Collection> Collections::reopen(const CollectionId& key) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("collection reopen is unavailable while bucket sync is configured");
  if (!config.replication.source.empty()) throw ReadOnlyError("cannot reopen collections on a follower");
  validate(key);
  Transition transition(*this, key);
  {
    std::lock_guard lock(slotsMutex);
    if (!slots[key].leased.empty()) throw CollectionUnavailableError("collection '" + key.label() + "' has a staged replacement");
  }
  auto collection = map.get(key);
  if (!collection) throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  auto shard = collection->getShard();
  bool writerFailed = shard && shard->iw && shard->iw->getFailureReason();
  if (!collection->isFailed() && !writerFailed) {
    throw CollectionExistsError("collection '" + key.label() + "' is loaded and has not failed");
  }
  auto role = config.read_only || (shard && shard->isReadOnly()) ? Role::READ_ONLY : Role::WRITER;
  auto& storage = catalog(key.tenant);
  auto entry = storage.find(key.name);
  if (!entry || entry->state != "active") throw CollectionNotFoundError("collection '" + key.label() + "' does not exist");
  if (role == Role::WRITER && entry->node != config.node.id) throw CollectionServedByError(entry->node);
  if (shard) {
    // The close step: a failed writer cannot publish, so nothing is committed.
    auto reason = collection->getUnavailableReason();
    LOG_WARN("Reopening collection '{}' after failure; updates it accepted but did not publish are dropped: {}",
             key.label(), reason);
    dropWriter(key, *shard);
    unload(transition, collection, std::move(reason));
    collection = map.get(key);
  }
  Opened row{key, nullptr, role == Role::WRITER ? std::optional(entry->id) : std::nullopt, {}};
  openOne(row, role, collection);
  if (role == Role::WRITER) {
    // A controller can move the assignment while the open runs; the new
    // writer is fenced then and must not stay registered here.
    auto opened = row.collection;
    auto incarnation = opened->getShard()->getSnapshots().snapshot()->id.incarnation;
    std::optional<TenantCatalog::Entry> current;
    try { current = storage.find(key.name); }
    catch (const std::exception& e) {
      LOG_WARN("Cannot confirm the assignment of reopened collection '{}': {}", key.label(), e.what());
      return opened; // Fencing still refuses a moved writer's commits.
    }
    if (!current || current->id != incarnation || current->node != config.node.id) {
      std::string node = current ? current->node : std::string();
      dropWriter(key, *opened->getShard());
      if (current && current->id == incarnation) {
        unload(transition, opened, CollectionServedByError(node).what());
        throw CollectionServedByError(node);
      }
      unload(transition, opened, "collection changed while reopening");
      throw CollectionUnavailableError("collection '" + key.label() + "' changed while reopening");
    }
  }
  LOG_INFO("Reopened collection: {}", key.label());
  return row.collection;
}

uint64_t Collections::revision(std::string_view tenant) {
  try { return catalog(tenant).read().rev; }
  catch (...) { return 0; } // An unreadable catalog still announces an unavailable collection.
}

uint64_t Collections::storageBytes(const CollectionId& id) {
  auto collection = get(id);
  return collection ? storageBytes(*collection) : 0;
}

uint64_t Collections::storageBytes(const Collection& collection) {
  auto shard = collection.getShard();
  auto snapshot = shard ? shard->getSnapshots().snapshot() : nullptr;
  return snapshot ? catalog(collection.getId().tenant).bytes(snapshot->id.incarnation) : 0;
}

void Collections::publishMapping(std::string_view tenant,
    const Bindings& next, const std::function<uint64_t()>& publish) {
  struct Change { CollectionId key; std::shared_ptr<Collection> expected, replacement; };
  std::vector<Change> changes;
  std::vector<CollectionEvents::Binding> bindings;
  std::vector<std::pair<CollectionId, std::shared_ptr<Collection>>> reserved;
  auto rollback = scope_guard([&] { for (const auto& [id, collection] : reserved) map.erase(id, collection); });
  for (const auto& entry : entries(tenant)) {
    auto it = next.find(entry.id.name);
    auto replacement = it == next.end() ? nullptr : it->second;
    if (replacement != entry.collection) changes.push_back({entry.id, entry.collection, replacement});
  }
  for (const auto& [name, collection] : next) {
    CollectionId id{std::string(tenant), name};
    if (map.get(id)) continue;
    auto placeholder = Collection::placeholder(id, "being installed");
    if (!map.insert(id, placeholder)) throw CollectionUnavailableError("collection is changing");
    reserved.emplace_back(id, placeholder);
    changes.push_back({id, placeholder, collection});
  }
  for (const auto& change : changes) bindings.push_back({change.key, change.replacement});
  // Prepare the listing before publication; lookups continue to see the old map.
  auto nextListing = next;
  auto rev = publish();
  Signal::emit("collectionMappingPublished", this);
  {
    std::lock_guard policyLock(cachePolicyMutex);
    std::lock_guard lock(listingMutex);
    for (const auto& change : changes) if (auto& collection = change.replacement) {
      if (collection->getId() != change.key) collection->setId(change.key);
      applyCachePolicy(change.key, collection);
      Signal::emit("collectionPublishing", collection.get());
    }
    // Transitions own all affected names. Each lookup sees its old or new
    // binding; two names may briefly resolve to the same collection during a swap.
    // Install destinations before removing sources, including for a rename.
    for (const auto& change : changes) if (change.replacement) {
      if (!map.replace(change.key, change.expected, change.replacement)) throw std::logic_error("collection mapping changed during publication");
    }
    for (const auto& change : changes) if (!change.replacement) {
      if (!map.erase(change.key, change.expected)) throw std::logic_error("collection mapping changed during publication");
    }
    listing[std::string(tenant)].swap(nextListing);
    if (listing[std::string(tenant)].empty()) listing.erase(std::string(tenant));
  }
  events.remapped(tenant, rev, bindings);
  for (const auto& change : changes) if (auto shard = change.expected->getShard()) {
    bool reused = std::ranges::any_of(next, [&](const auto& e) { return e.second == change.expected; });
    if (!reused) {
      if (config.read_only) shard->getReaderManager().close();
      shard->snapshots->detach();
    }
  }
}

static void checkSwapSettings(const Schema& first, const Schema& second) {
  size_t count = 0;
  std::string differences;
  auto add = [&](std::string_view kind, std::string_view name) {
    if (count++ >= 4) return;
    if (!differences.empty()) differences += ", ";
    differences += std::format("{} '{}'", kind, name);
  };
  if (first.searchSettings.empty() && second.searchSettings.empty()
      && first.synonymSets.empty() && second.synonymSets.empty()) return;
  std::pmr::monotonic_buffer_resource arena;
  api::SchemaDef a, b;
  first.toProto(&a, arena);
  second.toProto(&b, arena);
  auto compare = [&](std::string_view kind, auto left, auto right) {
    for (const auto& [name, value] : left) {
      const auto* other = right.find(name);
      if (!other || !api::sameSettings(value, *other)) add(kind, name);
    }
    for (const auto& [name, value] : right) {
      if (!left.contains(name)) add(kind, name);
    }
  };
  compare("search settings", a.search_settings, b.search_settings);
  compare("synonym set", a.synonyms, b.synonyms);
  if (count == 0) return;
  if (count > 4) differences += std::format(", and {} more", count - 4);
  throw ApiError(ErrorKind::FAILED_PRECONDITION, kSettingsDiffer,
      "Collections differ in " + differences
      + ". Write the ones to keep into both collections or pass allow_different_settings.");
}

void Collections::changeNames(const CollectionId& from, const CollectionId& to, bool exchange,
                              bool allowDifferentSettings) {
  validate(from); validate(to);
  if (from.tenant != to.tenant || from == to) throw InvalidCollectionNameError("names must differ and belong to one tenant");
  Transition first(*this, std::min(from, to)), second(*this, std::max(from, to));
  {
    std::lock_guard lock(slotsMutex);
    if (!slots[from].leased.empty() || !slots[to].leased.empty()) throw CollectionUnavailableError("collection has a staged replacement");
  }
  auto source = map.get(from), target = map.get(to);
  if (!source || (exchange && !target)) throw CollectionNotFoundError("collection does not exist");
  if (!exchange && target) throw CollectionExistsError("destination collection already exists");
  if (auto reason = source->getUnavailableReason(); !reason.empty()) throw CollectionUnavailableError(reason);
  if (target) if (auto reason = target->getUnavailableReason(); !reason.empty()) throw CollectionUnavailableError(reason);
  if (exchange && !allowDifferentSettings) checkSwapSettings(*source->getSchema(), *target->getSchema());
  std::map<std::string, std::shared_ptr<Collection>> next;
  for (const auto& entry : entries(from.tenant)) next.emplace(entry.id.name, entry.collection);
  next[to.name] = source;
  if (exchange) next[from.name] = target;
  else next.erase(from.name);
  publishMapping(from.tenant, next, [&] {
    auto& storage = catalog(from.tenant);
    return exchange ? storage.swap(from.name, to.name) : storage.rename(from.name, to.name);
  });
}

void Collections::applyMapping(std::string_view tenant, const std::map<std::string, std::string>& names,
                               const std::map<std::string, std::string>& desired,
                               std::vector<Prepared> prepared, std::span<const std::string> retained) {
  auto lock = catalog(tenant).transition();
  std::set<CollectionId> keys;
  for (const auto& entry : entries(tenant)) keys.insert(entry.id);
  for (const auto& [name, id] : names) keys.emplace(std::string(tenant), name);
  std::vector<std::unique_ptr<Transition>> transitions;
  for (const auto& key : keys) transitions.push_back(std::make_unique<Transition>(*this, key));
  std::map<std::string, std::shared_ptr<Collection>> byId, next;
  auto previous = catalog(tenant).read();
  for (const auto& entry : entries(tenant)) {
    if (auto shard = entry.collection->getShard()) {
      if (auto snapshot = shard->snapshots->snapshot()) byId.emplace(snapshot->id.incarnation, entry.collection);
    } else {
      auto selected = std::ranges::find_if(previous.entries, [&](const auto& e) { return e.name == entry.id.name && e.state == "active"; });
      if (selected != previous.entries.end()) byId.emplace(selected->id, entry.collection);
    }
  }
  for (auto& item : prepared) {
    auto& candidate = item.candidate;
    observe(candidate.id_, *candidate.collection_);
    byId.insert_or_assign(candidate.incarnation_, candidate.collection_);
  }
  std::map<std::string, std::string> selected;
  for (const auto& [name, id] : names) {
    if (id.empty()) {
      auto old = get({std::string(tenant), name});
      next.emplace(name, old && !old->getShard() ? old : Collection::placeholder({std::string(tenant), name}, "waiting for replicated data"));
    } else {
      auto it = byId.find(id);
      if (it == byId.end()) throw std::runtime_error("mapping incarnation is not ready");
      next.emplace(name, it->second);
      selected.emplace(name, id);
    }
  }
  publishMapping(tenant, next, [&] { return catalog(tenant).apply(selected, desired); });
  for (auto& item : prepared) {
    item.candidate.lease.reset();
    try { item.candidate.collection_->getShard()->getSnapshots().sweepOrphans(); }
    catch (const std::exception& e) { LOG_WARN("Follower file retirement failed: {}", e.what()); }
  }
  {
    std::lock_guard lock(slotsMutex);
    for (const auto& key : keys) slots[key].retained.clear();
  }
  // Once the mapping is published, retirement failures cannot undo it.
  try {
    for (const auto& entry : catalog(tenant).read().entries) if (entry.state == "retiring" && std::ranges::find(retained, entry.id) == retained.end()) {
      try { catalog(tenant).removeIncarnation(entry.id); }
      catch (const std::exception& e) { LOG_WARN("Follower retirement failed: {}", e.what()); }
    }
  } catch (const std::exception& e) { LOG_WARN("Cannot list retired follower incarnations: {}", e.what()); }
}

Collections::Candidate Collections::stage(const CollectionId& key, std::string_view incarnation) {
  if (config.bucket_sync.enabled()) throw ReadOnlyError("restore is unavailable while bucket sync is configured");
  auto lease = std::unique_ptr<Lease>(new Lease{*this, key, std::string(incarnation)});
  {
    // Admission and the lease are one step: no removal or retirement of this
    // name is in progress, and none can start without seeing the lease.
    std::lock_guard lock(slotsMutex);
    auto& slot = slots[key];
    if (slot.busy) throw CollectionUnavailableError("collection '" + key.label() + "' is changing");
    slot.leased.insert(lease->incarnation);
    lease->active = true;
  }
  auto& tenant = catalog(key.tenant);
  tenant.reserve(key.name, incarnation);
  auto collection = makeCollection(key, tenant.directory(incarnation));
  return Candidate(key, std::string(incarnation), std::move(collection), std::move(lease));
}

Collections::Prepared Collections::prepare(Candidate& candidate, std::shared_ptr<const CommitSnapshot> snapshot,
                                           std::span<const std::string> markers) {
  if (snapshot->id.incarnation != candidate.incarnation_) throw std::logic_error("snapshot of another incarnation");
  auto& registry = candidate.collection_->getShard()->getSnapshots();
  // An interrupted activation may already have committed this snapshot.
  auto committed = registry.snapshot();
  if (!committed || committed->id != snapshot->id) {
    snapshot = registry.resolve(snapshot->bytes);
    auto opened = registry.readers.prepare(*snapshot);
    registry.commit(std::move(snapshot), std::move(opened));
  }
  clearMarkers(candidate.id_, registry.dir, markers);
  return Prepared(std::move(candidate));
}

std::shared_ptr<Collection> Collections::install(Prepared prepared, const std::shared_ptr<Collection>& expected) {
  auto& candidate = prepared.candidate;
  const auto& name = candidate.id_;
  auto collection = candidate.collection_;
  auto& storage = catalog(name.tenant);
  Transition transition(*this, name);
  if (map.get(name) != expected) throw std::runtime_error("collection changed during installation");
  observe(name, *collection);
  std::map<std::string, std::shared_ptr<Collection>> next;
  for (const auto& entry : entries(name.tenant)) next.emplace(entry.id.name, entry.collection);
  next[name.name] = collection;
  publishMapping(name.tenant, next, [&] { storage.activate(name.name, candidate.incarnation_); return storage.read().rev; });
  {
    std::lock_guard lock(slotsMutex);
    slots[name].retained.clear();
  }
  candidate.lease.reset();
  retire(name, candidate.incarnation_);
  return collection;
}

void Collections::discard(Candidate& candidate) noexcept {
  if (!candidate.collection_) return;
  candidate.collection_->shard->snapshots->close();
  candidate.collection_.reset();
  candidate.lease.reset();
  try {
    Transition transition(*this, candidate.id_);
    auto& storage = catalog(candidate.id_.tenant);
    // An unreadable catalog selection keeps the directory: it may be the selected one.
    if (storage.current(candidate.id_.name) == candidate.incarnation_) return;
    {
      std::lock_guard lock(slotsMutex);
      auto it = slots.find(candidate.id_);
      if (it != slots.end() && (it->second.leased.contains(candidate.incarnation_) || it->second.retained.contains(candidate.incarnation_))) return;
    }
    storage.removeIncarnation(candidate.incarnation_);
  } catch (const std::exception& e) {
    LOG_WARN("Candidate cleanup '{}/{}' skipped: {}", candidate.id_.label(), candidate.incarnation_, e.what());
  }
}

}
