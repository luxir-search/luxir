// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BucketSyncer.h"

#include <algorithm>
#include <atomic>
#include <map>
#include <glaze/glaze.hpp>

#include "Collection.h"
#include "TenantCatalog.h"
#include "luxir/store/CorruptionMarker.h"
#include "luxir/store/Manifest.h"
#include "luxir/store/StorageRegistry.h"
#include "luxir/store/object/ObjectDirectory.h"
#include "luxir/store/object/ObjectUpload.h"
#include "luxir/util/Signal.h"
#include "luxir/util/Uuid.h"

namespace luxir {
namespace {

using namespace std::chrono_literals;
using Mode = Directory::PublishMode;
using Condition = Directory::PublishCondition;
using Outcome = ObjectStore::Outcome;
constexpr auto root = StorageRoot::AUTHORITATIVE;
constexpr std::string_view reservationName = "BUCKET_SYNC";
constexpr std::string_view probePrefix = ".luxir-sync-probe-";
constexpr uint64_t buffers = 64ULL << 20;

struct Fenced : std::runtime_error { using std::runtime_error::runtime_error; };

struct Journal {
  std::string target;
  std::string reservation; // Prefix ownership nonce.
  std::optional<std::string> expected;
  std::optional<std::string> candidate;
  bool publishing = false; // This candidate advances the bucket tip.
  int64_t publishedMs = 0; // Persists the minimum interval across a restart.
};

void checkStop(std::stop_token stop) {
  if (stop.stop_requested()) throw ObjectStoreError(ObjectStoreError::Kind::CANCELLED, "bucket sync cancelled");
}

std::span<const std::byte> bytes(std::string_view text) { return std::as_bytes(std::span(text)); }
int64_t wallMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

std::pair<uint64_t, uint64_t> tipOf(std::string_view tip) {
  return Manifest::candidate(std::string(Manifest::kPrefix) + std::string(tip));
}

std::string describe(const std::optional<Directory::Publication>& publication) {
  if (!publication) return "absent";
  try {
    auto state = IncarnationState::decode(*publication).value;
    return std::format("revision {}, epoch {}, generation {}", state.rev, state.epoch, tipOf(state.tip).first);
  } catch (const std::exception&) { return "invalid STATE"; }
}

void proveConditions(ObjectStore& store, std::string_view prefix, std::stop_token stop) {
  auto key = std::string(prefix) + std::string(probePrefix) + newUuid();
  auto cleanup = scope_guard([&] {
    try { store.remove(key, stop); } catch (...) {}
  });
  auto expect = [&](const ObjectStore::Mutation& result, Outcome wanted) {
    if (result.outcome == Outcome::UNKNOWN) {
      throw ObjectStoreError(ObjectStoreError::Kind::RETRY_EXHAUSTED, "bucket capability probe has an unknown outcome");
    }
    if (result.outcome != wanted) throw Fenced("bucket does not honor conditional publication");
  };
  auto create = ObjectStore::Condition::createOnly();
  auto first = store.put(key, bytes("one"), create, stop);
  expect(first, Outcome::APPLIED);
  expect(store.put(key, bytes("two"), create, stop), Outcome::REFUSED);
  auto second = store.put(key, bytes("two"), ObjectStore::Condition::match(first.version), stop);
  expect(second, Outcome::APPLIED);
  expect(store.put(key, bytes("three"), ObjectStore::Condition::match(first.version), stop), Outcome::REFUSED);
  auto upload = store.beginUpload(key, stop);
  auto abort = scope_guard([&] { try { store.abortUpload(upload); } catch (...) {} });
  auto part = store.putPart(upload, 1, bytes("three"), stop);
  expect(store.completeUpload(upload, std::span(&part, 1), {5, part.checksum}, stop), Outcome::REFUSED);
  auto observed = store.getWhole(key, 32, stop);
  if (!observed || observed->bytes != "two" || observed->version != second.version) {
    throw Fenced("bucket capability probe changed the protected object");
  }
}

} // namespace

struct BucketSyncer::Target {
  std::shared_ptr<ObjectStore> store;
  ObjectDirFactory bucket;
  std::shared_ptr<Directory> rootDir;
  std::string identity; // Bucket and prefix, independent of endpoint spelling.
  std::string journalName;
  std::string reservation; // Confirmed prefix owner, after the capability check.

  Target(BucketSyncer& syncer, std::stop_token stop, std::shared_ptr<ObjectStore> client)
      : store(client ? std::move(client) : std::make_shared<S3ObjectStore>(syncer.options)),
        bucket(store, "s3", syncer.options.bucket, syncer.prefix, 64ULL << 20, ObjectAccess::PUBLISH, stop),
        rootDir(bucket.directory(root, "")), identity(syncer.options.bucket + '/' + syncer.prefix),
        journalName(std::format("bucket-sync-{:016x}.json", XXH3_64bits(identity.data(), identity.size()))) {}

  ~Target() { store->shutdown(); }

  void prepare(BucketSyncer& syncer, const Journal& journal, std::stop_token stop) {
    if (reservation == journal.reservation) return;
    if (journal.expected && !rootDir->readPublished("LAYOUT")) throw Fenced("bucket LAYOUT disappeared");
    TenantCatalog::initialize(bucket, true);
    proveConditions(*store, syncer.prefix, stop);
    auto encoded = glz::write_json(journal.reservation).value();
    auto current = rootDir->readPublished(reservationName);
    if (!current) {
      if (journal.expected) throw Fenced("bucket reservation disappeared");
      rootDir->publishFile(reservationName, bytes(encoded), Mode::CREATE_ONLY);
      current = rootDir->readPublished(reservationName);
    }
    if (!current || current->bytes != encoded) throw Fenced("bucket has a different reservation");
    reservation = journal.reservation;
    Signal::emit("bucketReserved", &syncer);
  }
};

struct BucketSyncer::Replica {
  BucketSyncer& syncer;
  Target& target;
  std::stop_token stop;
  std::string incarnation;
  std::string path; // Path of this incarnation in the bucket.
  std::unique_ptr<TenantCatalog> catalog;
  std::shared_ptr<Directory> remote;
  std::optional<std::string> claiming; // This process's fresh owner, kept across transient failures.
  bool claimed = false;
  bool active = false;
  std::optional<Clock::time_point> nextPublish;
  std::string baseTip;
  std::map<std::string, FileDescriptor, std::less<>> proven;
  std::shared_ptr<const CommitSnapshot> uncertainManifest; // Retry these exact bytes before selecting a new tip.
  std::string stopped;

  Replica(BucketSyncer& syncer, Target& target, std::stop_token stop, const CollectionId& id, std::string incarnation)
      : syncer(syncer), target(target), stop(stop), incarnation(std::move(incarnation)),
        path("t/" + id.tenant + "/i/" + this->incarnation) {}

  void save(Directory& local, const Journal& journal) {
    auto encoded = glz::write_json(journal).value();
    local.publishFile(target.journalName, bytes(encoded), Mode::REPLACE);
  }

  Journal readJournal(Directory& local) {
    if (auto data = local.readPublished(target.journalName)) {
      Journal journal;
      if (glz::read_json(journal, data->bytes) || journal.target != target.identity ||
          !isUuid(journal.reservation)) throw Fenced("invalid local bucket reservation or intent");
      // An earlier local publication may have been visible before its directory sync failed.
      std::array names{target.journalName};
      local.sync(names);
      return journal;
    }
    auto existing = target.store->list(syncer.prefix, 0, {}, stop);
    if (!existing.objects.empty() || !existing.prefixes.empty() || existing.next) {
      throw Fenced("bucket prefix is occupied and has no matching local intent");
    }
    Journal journal{target.identity, newUuid(), {}, {}};
    save(local, journal);
    Signal::emit("bucketReservationIntent", &syncer);
    return journal;
  }

  void bootstrap(const Journal& journal, const CollectionId& id) {
    if (catalog) return;
    auto view = std::make_unique<TenantCatalog>(target.bucket, id.tenant, "bucket-sync", journal.reservation);
    auto state = view->read();
    if (state.entries.empty()) {
      if (journal.expected) throw Fenced("bucket catalog reservation disappeared");
      view->reserveEntry(id.name, incarnation, false);
      state = view->read();
    }
    if (state.entries.size() != 1 || state.entries.front().id != incarnation ||
        state.entries.front().name != id.name || state.entries.front().node != "bucket-sync" ||
        (state.entries.front().state != "reserved" && state.entries.front().state != "active")) {
      throw Fenced("bucket catalog names a different collection or incarnation");
    }
    auto owner = state.nodes.find("bucket-sync");
    if (owner == state.nodes.end() || owner->second != journal.reservation) throw Fenced("bucket catalog reservation owner changed");
    remote = view->directory(incarnation);
    active = state.entries.front().state == "active";
    catalog = std::move(view);
    Signal::emit("bucketCatalogReserved", &syncer);
  }

  void beginIntent(Directory& local, Journal& journal, IncarnationState::Value value, bool publishing) {
    journal.candidate = IncarnationState::encode(value);
    journal.publishing = publishing;
    save(local, journal);
    Signal::emit("bucketStateIntent", &syncer, &value);
  }

  void confirm(Directory& local, Journal& journal) {
    journal.expected = std::move(journal.candidate);
    journal.candidate.reset();
    bool publishing = journal.publishing;
    if (publishing) {
      journal.publishedMs = wallMs();
      nextPublish = Clock::now() + syncer.interval;
    }
    journal.publishing = false;
    save(local, journal);
    Signal::emit("bucketStateConfirmed", &syncer, &publishing);
  }

  void resolve(Directory& local, Journal& journal) {
    if (!journal.candidate) return;
    checkStop(stop);
    auto matches = [](const std::optional<Directory::Publication>& observed,
                      const std::optional<std::string>& expected) {
      return observed ? expected && observed->bytes == *expected : !expected;
    };
    auto observed = remote->readPublished("STATE");
    if (matches(observed, journal.candidate)) {
      confirm(local, journal);
      return;
    }
    if (!matches(observed, journal.expected)) {
      throw Fenced("bucket STATE differs from the intent, found " + describe(observed));
    }
    auto condition = observed ? Condition::match(observed->version) : Condition(Mode::CREATE_ONLY);
    Signal::emit("bucketStateBeforeSwap", &syncer);
    std::exception_ptr unknown;
    try {
      if (remote->publishFile("STATE", bytes(*journal.candidate), condition)) {
        Signal::emit("bucketStateApplied", &syncer, &journal.publishing);
        confirm(local, journal);
        return;
      }
    } catch (const PublicationOutcomeUnknown&) {
      unknown = std::current_exception();
    }
    try { observed = remote->readPublished("STATE"); }
    catch (...) {
      if (unknown) std::rethrow_exception(unknown);
      throw;
    }
    if (matches(observed, journal.candidate)) {
      confirm(local, journal);
      return;
    }
    if (!matches(observed, journal.expected)) {
      throw Fenced("bucket STATE differs after a swap, found " + describe(observed));
    }
    if (unknown) std::rethrow_exception(unknown);
    throw std::runtime_error("bucket STATE swap refused while expected bytes remain");
  }

  IncarnationState::Value checkBase(const Journal& journal, const CommitSnapshot& localSnapshot) {
    auto observed = remote->readPublished("STATE");
    if (!observed || !journal.expected || observed->bytes != *journal.expected) {
      throw Fenced("bucket STATE differs from confirmed bytes, found " + describe(observed));
    }
    auto state = IncarnationState::decode(std::move(*observed)).value;
    if (!state.tip.empty()) {
      auto [generation, epoch] = tipOf(state.tip);
      if (!generation || generation > localSnapshot.id.index_gen ||
          (generation == localSnapshot.id.index_gen && Manifest::name(generation, epoch) != localSnapshot.manifestName())) {
        throw Fenced("local snapshot does not contain the confirmed bucket tip, found generation " + std::to_string(generation));
      }
      if (baseTip != state.tip) {
        auto manifest = Manifest::read(*remote, generation, epoch);
        if (!manifest) throw Fenced("confirmed bucket manifest is missing or invalid");
        auto snapshot = CommitSnapshot::fromBytes(std::move(manifest));
        if (snapshot->id.incarnation != localSnapshot.id.incarnation) throw Fenced("confirmed bucket manifest has a different incarnation");
        for (const auto& file : snapshot->files) remember(file);
        baseTip = state.tip;
      }
    }
    return state;
  }

  IncarnationState::Value own(Journal& journal, const CommitSnapshot& latest, Directory& source) {
    resolve(source, journal);
    if (!journal.expected) {
      beginIntent(source, journal, {1, 0, journal.reservation, ""}, false);
      resolve(source, journal);
      Signal::emit("bucketInitialState", &syncer);
    }
    auto state = checkBase(journal, latest);
    if (claimed || (claiming && state.owner == *claiming)) {
      claimed = true;
      return state;
    }
    auto localState = IncarnationState::read(source);
    if (!localState || localState->value.epoch <= state.epoch) {
      throw Fenced("local writer epoch does not advance the bucket epoch " + std::to_string(state.epoch));
    }
    if (state.rev == UINT64_MAX) throw Fenced("bucket STATE revision exhausted");
    state.rev++;
    state.epoch = localState->value.epoch;
    state.owner = newUuid();
    claiming = state.owner;
    beginIntent(source, journal, state, false);
    resolve(source, journal);
    claimed = true;
    Signal::emit("bucketClaimed", &syncer);
    return state;
  }

  void activate(const CollectionId& id) {
    if (active) return;
    catalog->activate(id.name, incarnation);
    active = true;
    Signal::emit("bucketActivated", &syncer);
  }

  void remember(const FileDescriptor& file) {
    auto [it, inserted] = proven.try_emplace(file.name, file);
    if (!inserted && it->second != file) throw Fenced("immutable file descriptor changed: " + file.name);
  }

  void copyFiles(CommitSnapshotRegistry& registry, const CommitSnapshot& snapshot, std::stop_source& cancel) {
    std::vector<const FileDescriptor*> pending;
    uint64_t total = 0;
    for (const auto& file : snapshot.files) {
      if (auto found = proven.find(file.name); found != proven.end()) {
        if (found->second != file) throw Fenced("immutable file descriptor changed: " + file.name);
        continue;
      }
      pending.push_back(&file);
      total += file.size;
    }
    syncer.advance(tipOf(baseTip).first, total);
    if (pending.empty()) return;
    auto token = cancel.get_token();
    std::ranges::sort(pending, std::greater{}, &FileDescriptor::size); // A large file left for last would run alone.
    UploadBudget budget(buffers);
    std::atomic<size_t> next = 0;
    std::mutex mutex;
    std::exception_ptr failure;
    auto copy = [&] {
      try {
        for (size_t i; (i = next++) < pending.size();) {
          auto file = pending[i];
          checkStop(token);
          auto source = registry.openSource(snapshot.id, file->name);
          if (source->size() != file->size) throw std::runtime_error("local file size differs from manifest: " + file->name);
          Signal::emit("bucketFileUploading", &syncer, (void*)file);
          uploadObject(*target.store, target.bucket.objectKey(path, file->name), *source, token,
                       {&budget, file->xxh3, [&](uint64_t count) {
                         syncer.completeBytes(count);
                         if (!registry.touch(snapshot.id)) cancel.request_stop();
                       }});
          {
            std::lock_guard lock(mutex);
            remember(*file);
          }
          Signal::emit("bucketFileUploaded", &syncer, (void*)file);
        }
      } catch (...) {
        {
          std::lock_guard lock(mutex);
          if (!failure) failure = std::current_exception();
        }
        cancel.request_stop();
      }
    };
    {
      std::vector<std::jthread> lanes;
      auto count = std::min<size_t>(pending.size(), 8);
      try {
        for (size_t i = 1; i < count; ++i) lanes.emplace_back(copy);
      } catch (...) {
        cancel.request_stop();
        throw;
      }
      copy();
    }
    if (failure) std::rethrow_exception(failure);
  }

  void publishManifest(const std::shared_ptr<const CommitSnapshot>& snapshot) {
    try {
      auto [generation, epoch] = Manifest::candidate(snapshot->manifestName());
      Manifest::commit(*remote, generation, *snapshot->bytes, epoch);
    } catch (const PublicationOutcomeUnknown&) {
      uncertainManifest = snapshot;
      throw;
    }
    uncertainManifest.reset();
  }

  Clock::time_point step(const CollectionId& id, CommitSnapshotRegistry& registry,
                         std::shared_ptr<const CommitSnapshot> latest) {
    auto& local = registry.dir;
    auto journal = readJournal(local);
    target.prepare(syncer, journal, stop);
    bootstrap(journal, id);
    auto state = own(journal, *latest, local);
    auto generation = tipOf(state.tip).first;
    syncer.advance(generation, 0);
    if (generation) activate(id);
    if (uncertainManifest) publishManifest(uncertainManifest);
    if (generation == latest->id.index_gen) {
      syncer.report("in sync");
      return Clock::time_point::max();
    }
    if (!nextPublish && journal.publishedMs) {
      auto remaining = std::clamp<int64_t>(journal.publishedMs + syncer.interval.count() - wallMs(), 0,
                                          syncer.interval.count());
      nextPublish = Clock::now() + std::chrono::milliseconds(remaining);
    }
    if (nextPublish && Clock::now() < *nextPublish) return *nextPublish;
    checkStop(stop);

    std::stop_token pin;
    latest = registry.acquire(&pin);
    if (CorruptionMarker::present(local)) throw std::runtime_error("local snapshot has a corruption marker");
    {
      std::stop_source cancel;
      std::stop_callback shutdown(stop, [&] { cancel.request_stop(); });
      std::stop_callback revoke(pin, [&] { cancel.request_stop(); });
      std::jthread keepAlive([&](std::stop_token finished) {
        std::mutex mutex;
        std::condition_variable_any wake;
        std::unique_lock lock(mutex);
        auto tick = std::max(1ms, registry.pinIdleTimeout() / 3);
        while (!finished.stop_requested()) {
          wake.wait_for(lock, finished, tick, [] { return false; });
          if (!finished.stop_requested() && !registry.touch(latest->id)) {
            cancel.request_stop();
            return;
          }
        }
      });
      try {
        copyFiles(registry, *latest, cancel);
        if (cancel.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
        checkStop(stop);
        if (CorruptionMarker::present(local)) throw std::runtime_error("local snapshot has a corruption marker");
        publishManifest(latest);
        Signal::emit("bucketManifest", &syncer);
      } catch (...) {
        if (pin.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
        throw;
      }
      if (cancel.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
    }
    checkStop(stop);
    if (state.rev == UINT64_MAX) throw Fenced("bucket STATE revision exhausted");
    state.rev++;
    auto manifestName = latest->manifestName();
    state.tip = manifestName.substr(Manifest::kPrefix.size());
    if (pin.stop_requested()) throw SnapshotExpiredError();
    beginIntent(local, journal, state, true);
    // The journal now owns this candidate even if the pin is revoked.
    resolve(local, journal);
    baseTip = state.tip;
    proven.clear();
    for (const auto& file : latest->files) remember(file);
    syncer.advance(latest->id.index_gen, 0);
    activate(id);
    if (auto current = registry.snapshot(); current && current->id == latest->id) {
      syncer.report("in sync");
      return Clock::time_point::max();
    }
    return *nextPublish;
  }
};

BucketSyncer::BucketSyncer(const BucketSyncConfig& config, std::shared_ptr<ObjectStore> client)
    : interval(config.interval_ms), client(std::move(client)) {
  StorageOptions settings(ComponentOptions{{"s3", config.options}});
  auto params = settings.reader("s3", "bucket-sync");
  prefix = params.getString("prefix");
  if (prefix.ends_with('/')) prefix.pop_back();
  DirectoryFactory::checkedPath(root, prefix);
  if (!prefix.empty()) prefix += '/';
  options = readS3Options(params);
  if (options.bucket.empty() || interval.count() < 0 || interval.count() > INT32_MAX) {
    throw std::invalid_argument("bucket sync needs a bucket and a nonnegative interval in milliseconds");
  }
}

BucketSyncer::~BucketSyncer() { stop(); }

void BucketSyncer::start() { thread = std::jthread([this](std::stop_token stop) { run(stop); }); }

void BucketSyncer::stop() noexcept {
  thread.request_stop();
  if (thread.joinable()) thread.join();
}

void BucketSyncer::registered(const std::shared_ptr<Collection>& collection) noexcept {
  std::lock_guard lock(mutex);
  binding = collection;
  ++bindingRevision;
  ++revision;
  wake.notify_all();
}

void BucketSyncer::updated() noexcept {
  std::lock_guard lock(mutex);
  ++revision;
  wake.notify_all();
}

void BucketSyncer::report(std::string_view state, std::string error) {
  std::lock_guard lock(mutex);
  progress.state = state;
  progress.error = std::move(error);
  if (state == "in sync") lastInSync = Clock::now();
}

void BucketSyncer::advance(uint64_t generation, uint64_t bytes) {
  std::lock_guard lock(mutex);
  progress.remote = generation;
  progress.pending = bytes;
}

void BucketSyncer::completeBytes(uint64_t bytes) {
  std::lock_guard lock(mutex);
  progress.pending -= bytes;
}

BucketSyncer::Status BucketSyncer::status() {
  Status result;
  std::shared_ptr<Collection> selected;
  std::optional<Clock::time_point> synced;
  {
    std::lock_guard lock(mutex);
    result = progress;
    selected = binding.lock();
    synced = lastInSync;
  }
  if (selected) if (auto shard = selected->getShard()) {
    if (auto latest = shard->getSnapshots().snapshot()) result.local = latest->id.index_gen;
  }
  if (result.state == "in sync" && result.local != result.remote) result.state = "syncing";
  if (synced) result.secondsBehind = result.state == "in sync" ? 0 :
      std::chrono::duration<double>(Clock::now() - *synced).count();
  return result;
}

void BucketSyncer::run(std::stop_token stop) {
  std::optional<Target> target;
  std::optional<Replica> replica;
  auto delay = 100ms;
  auto due = Clock::time_point::max();
  uint64_t selectedBinding = 0;
  uint64_t seen = 0;
  while (!stop.stop_requested()) {
    std::shared_ptr<Collection> selected;
    {
      std::unique_lock lock(mutex);
      wake.wait_until(lock, stop, due, [&] {
        return bindingRevision != selectedBinding ||
               (due == Clock::time_point::max() && (!replica || replica->stopped.empty()) && revision != seen);
      });
      if (stop.stop_requested()) return;
      selectedBinding = bindingRevision;
      seen = revision;
      selected = binding.lock();
    }
    due = Clock::time_point::max();
    if (!selected) continue;
    try {
      auto shard = selected->getShard();
      if (!shard) throw std::runtime_error("local bucket collection is unavailable");
      auto& registry = shard->getSnapshots();
      auto latest = registry.snapshot();
      if (!latest) throw SnapshotExpiredError();
      if (!target) target.emplace(*this, stop, client);
      if (!replica || replica->incarnation != latest->id.incarnation) {
        replica.emplace(*this, *target, stop, selected->getId(), latest->id.incarnation);
      }
      if (!replica->stopped.empty()) continue;
      {
        std::lock_guard lock(mutex);
        progress.state = "syncing";
      }
      due = replica->step(selected->getId(), registry, std::move(latest));
      delay = 100ms;
    } catch (const Fenced& e) {
      replica->stopped = e.what();
      report("stopped", e.what());
      LOG_ERROR("Bucket synchronization stopped: {}", e.what());
    } catch (const std::exception& e) {
      if (stop.stop_requested()) return;
      report("retrying", e.what());
      LOG_WARN("Bucket synchronization retrying: {}", e.what());
      due = Clock::now() + delay;
      delay = std::min(delay * 2, 60'000ms);
    }
  }
}

} // namespace luxir
