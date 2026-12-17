// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "BucketSyncer.h"

#include <algorithm>
#include <atomic>
#include <latch>
#include <map>
#include <ranges>
#include <glaze/glaze.hpp>

#include "Collections.h"
#include "ControlExecutor.h"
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

struct Fenced : std::runtime_error { using std::runtime_error::runtime_error; };

struct Removed : std::exception {};
struct Held : std::runtime_error { using std::runtime_error::runtime_error; };

struct Job {
  using Clock = std::chrono::steady_clock;
  Clock::time_point due = Clock::now();
  std::chrono::milliseconds backoff = 100ms;
  bool busy = false;
  bool fenced = false;
  bool retrying = false;
  std::string_view stopReason;

  // Runs now, or keeps its place if it is due already. Backoff and holds stay.
  void expedite() {
    if (!busy && !fenced && !retrying && stopReason.empty()) due = std::min(due, Clock::now());
  }
};

void checkStop(std::stop_token stop) {
  if (stop.stop_requested()) throw ObjectStoreError(ObjectStoreError::Kind::CANCELLED, "bucket sync cancelled");
}

std::span<const std::byte> bytes(std::string_view text) { return std::as_bytes(std::span(text)); }
int64_t wallMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
      std::chrono::system_clock::now().time_since_epoch()).count();
}

bool copiesMultipart(const CommitSnapshot& snapshot) {
  return std::ranges::any_of(snapshot.files, [](const auto& file) { return file.size > objectSinglePutBytes; });
}

std::pair<uint64_t, uint64_t> tipOf(std::string_view tip) {
  return Manifest::candidate(std::string(Manifest::kPrefix) + std::string(tip));
}

void mergeStatus(BucketSyncer::Status& into, const BucketSyncer::Status& from) {
  auto rank = [](std::string_view state) {
    if (state == "stopped") return 3;
    if (state == "retrying") return 2;
    return state == "syncing" ? 1 : 0;
  };
  if (rank(from.state) > rank(into.state)) {
    into.state = from.state;
    into.error = from.error;
  }
  into.local = std::max(into.local, from.local);
  into.remote = std::max(into.remote, from.remote);
  into.pending += from.pending;
  into.secondsBehind = std::max(into.secondsBehind, from.secondsBehind);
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

struct Journal {
  std::optional<std::string> expected;
  std::optional<std::string> candidate;
  bool publishing = false; // STATE candidate advances the tip.
  int64_t publishedMs = 0;
};

Journal loadJournal(Directory& dir, const std::string& name) {
  auto record = dir.readPublished(name);
  if (!record) return {};
  Journal journal;
  if (glz::read_json(journal, record->bytes)) throw Fenced("invalid bucket journal " + name);
  dir.sync(std::span(&name, 1)); // A previous fsync may have failed after publishing the file.
  return journal;
}

void saveJournal(Directory& dir, const std::string& name, const Journal& journal) {
  auto encoded = glz::write_json(journal).value();
  dir.publishFile(name, bytes(encoded), Mode::REPLACE);
}

struct GuardedFile {
  Directory& remote;
  const std::string_view name;
  BucketSyncer& syncer;
  std::stop_token stop;
  std::function<void(const Journal&)> persist;
  Journal journal;

  GuardedFile(Directory& remote, std::string_view name, BucketSyncer& syncer, std::stop_token stop,
              std::function<void(const Journal&)> persist)
      : remote(remote), name(name), syncer(syncer), stop(stop), persist(std::move(persist)) {}

  bool state() const { return name == "STATE"; }

  static bool matches(const std::optional<Directory::Publication>& observed, const std::optional<std::string>& expected) {
    return observed ? expected && observed->bytes == *expected : !expected;
  }

  Fenced differs(const std::optional<Directory::Publication>& observed) const {
    std::string found = "absent";
    if (observed) try {
      if (state()) {
        auto value = IncarnationState::decode(*observed).value;
        found = std::format("revision {}, epoch {}, generation {}", value.rev, value.epoch, tipOf(value.tip).first);
      } else {
        auto value = TenantCatalog::decode(observed->bytes);
        found = std::format("revision {}", value.rev);
      }
    } catch (const std::exception&) { found = "invalid control file"; }
    return Fenced(std::format("bucket {} differs from the intent, found {}", name, found));
  }

  Directory::Publication verify() {
    checkStop(stop);
    auto observed = remote.readPublished(name);
    if (!matches(observed, journal.expected)) throw differs(observed);
    return observed ? std::move(*observed) : Directory::Publication();
  }

  void confirm() {
    journal.expected = std::move(journal.candidate);
    journal.candidate.reset();
    bool publishing = std::exchange(journal.publishing, false);
    if (publishing) journal.publishedMs = wallMs();
    persist(journal);
    Signal::emit(state() ? "bucketStateConfirmed" : "bucketCatalogConfirmed", &syncer, &publishing);
  }

  void resolve() {
    if (!journal.candidate) return;
    checkStop(stop);
    auto observed = remote.readPublished(name);
    if (matches(observed, journal.candidate)) {
      confirm();
      return;
    }
    if (!matches(observed, journal.expected)) throw differs(observed);
    auto condition = observed ? Condition::match(observed->version) : Condition(Mode::CREATE_ONLY);
    Signal::emit(state() ? "bucketStateBeforeSwap" : "bucketCatalogBeforeSwap", &syncer, &*journal.candidate);
    std::exception_ptr unknown;
    bool applied = false;
    try { applied = !!remote.publishFile(name, bytes(*journal.candidate), condition); }
    catch (const PublicationOutcomeUnknown&) { unknown = std::current_exception(); }
    if (applied) {
      Signal::emit(state() ? "bucketStateApplied" : "bucketCatalogApplied", &syncer, &journal.publishing);
      confirm();
      return;
    }
    try { observed = remote.readPublished(name); }
    catch (...) {
      if (unknown) std::rethrow_exception(unknown);
      throw;
    }
    if (matches(observed, journal.candidate)) {
      confirm();
      return;
    }
    if (!matches(observed, journal.expected)) throw differs(observed);
    if (unknown) std::rethrow_exception(unknown);
    throw std::runtime_error(std::format("bucket {} swap refused while expected bytes remain", name));
  }

  void swap(std::string bytes, bool publishing = false) {
    journal.candidate = std::move(bytes);
    journal.publishing = publishing;
    persist(journal);
    if (state()) {
      auto value = IncarnationState::decode({*journal.candidate, {}}).value;
      Signal::emit("bucketStateIntent", &syncer, &value);
    } else {
      Signal::emit("bucketCatalogIntent", &syncer, &*journal.candidate);
    }
    resolve();
  }
};

} // namespace

struct BucketSyncer::Target {
  std::shared_ptr<ObjectStore> store;
  ObjectDirFactory bucket;
  UploadBudget buffers;
  ControlExecutor uploads;
  std::string identity; // Bucket and prefix, independent of the endpoint.
  std::string journalName;

  Target(BucketSyncer& syncer, std::stop_token stop)
      : store(syncer.client ? syncer.client : std::make_shared<S3ObjectStore>(syncer.options)),
        bucket(store, "s3", syncer.options.bucket, syncer.prefix, 64ULL << 20, ObjectAccess::PUBLISH, stop),
        buffers(64ULL << 20, objectSinglePutBytes), uploads(8, 1), identity(syncer.options.bucket + '/' + syncer.prefix),
        journalName(std::format("bucket-sync-{:016x}.json", XXH3_64bits(identity.data(), identity.size()))) {}

  ~Target() {
    uploads.stop();
    store->shutdown();
  }

  void prepare(BucketSyncer& syncer, std::stop_token stop) {
    auto local = syncer.collections.storage().directory(root, "");
    auto remote = bucket.directory(root, "");
    auto journal = local->readPublished(journalName);
    if (!journal) {
      auto existing = store->list(syncer.prefix, 0, {}, stop);
      if (!existing.objects.empty() || existing.next) throw Fenced("bucket prefix is occupied and has no matching local intent");
      auto nonce = newUuid();
      local->publishFile(journalName, bytes(nonce), Mode::CREATE_ONLY);
      journal = local->readPublished(journalName);
      Signal::emit("bucketReservationIntent", &syncer);
    }
    if (!journal || !isUuid(journal->bytes)) throw Fenced("invalid bucket prefix reservation");
    local->sync(std::span(&journalName, 1));
    auto observed = remote->readPublished(reservationName);
    if (observed && observed->bytes != journal->bytes) throw Fenced("bucket has a different reservation");
    if (!observed) {
      auto page = store->list(syncer.prefix, 0, {}, stop);
      if (page.next || std::ranges::any_of(page.objects, [&](const auto& object) {
            auto name = std::string_view(object.key).substr(syncer.prefix.size());
            return name != "LAYOUT" && !name.starts_with(probePrefix);
          })) throw Fenced("bucket reservation disappeared");
    }
    TenantCatalog::initialize(bucket, true);
    proveConditions(*store, syncer.prefix, stop);
    if (!observed) {
      remote->publishFile(reservationName, bytes(journal->bytes), Mode::CREATE_ONLY);
      observed = remote->readPublished(reservationName);
    }
    if (!observed || observed->bytes != journal->bytes) throw Fenced("bucket has a different reservation");
    Signal::emit("bucketReserved", &syncer);
  }
};

struct BucketSyncer::Tenant {
  std::string name;
  std::map<std::string, std::shared_ptr<Replica>, std::less<>> replicas;
  struct Demand {
    std::multiset<uint64_t> floors;
    uint64_t proven = 0;
    uint64_t wanted() const { return floors.empty() ? 0 : *floors.rbegin(); }
    bool needsProof(uint64_t generation) const {
      return !floors.empty() && generation > proven && generation >= *floors.begin();
    }
  };
  std::map<std::string, Demand, std::less<>> demands; // Includes wants received before a replica exists.
  TenantCatalog::Names desired;
  TenantCatalog::Names served;
  std::set<std::string, std::less<>> draining; // Removed replicas still using their incarnation.
  std::optional<uint64_t> scannedRevision; // Local catalog at the latest scan request.
  TenantCatalog::Names scannedNames; // The bucket's names then.
  std::set<std::string> ready; // Confirmed tips, including ones not bound to a name yet.
  Job job;
  std::optional<Journal> journal; // Set while this process knows the bucket's exact CATALOG.
  std::string claiming; // Fresh claim op retained if its reply is lost.
  bool claimed = false; // Scheduler may dispatch replicas after this claim.
  bool dirty = false;
  Status progress;

  explicit Tenant(std::string name) : name(std::move(name)) {}
  void schedule() {
    dirty = true;
    if (!job.busy && job.due == Clock::time_point::max()) job.due = Clock::now();
  }
  void step(BucketSyncer& syncer, Target& target, std::stop_token stop);
};

struct BucketSyncer::Replica {
  BucketSyncer& syncer;
  Tenant& tenant;
  std::string incarnation;
  std::string path;
  std::weak_ptr<Collection> collection;
  std::stop_source cancelled;
  Job job;
  Status progress;
  std::optional<Clock::time_point> lastInSync;
  bool dirty = false; // A commit arrived since the last step started.
  bool bulk = false; // The latest observed snapshot contains a multipart file.
  std::optional<std::string> claiming; // Fresh STATE owner retained if its reply is lost.
  bool claimed = false;
  std::optional<Clock::time_point> nextPublish;
  int64_t publishedMs = 0; // The journal timestamp reflected in nextPublish.
  std::shared_ptr<const CommitSnapshot> confirmedTip;
  std::shared_ptr<const CommitSnapshot> scannedTip; // The tip of the latest scan request.
  std::map<std::string, FileDescriptor, std::less<>> proven;
  std::shared_ptr<const CommitSnapshot> uncertainManifest;

  Replica(BucketSyncer& syncer, Tenant& tenant, std::string incarnation)
      : syncer(syncer), tenant(tenant), incarnation(std::move(incarnation)),
        path("t/" + tenant.name + "/i/" + this->incarnation) {}

  void checkLocal(TenantCatalog& catalog) {
    auto current = catalog.read();
    if (std::ranges::none_of(current.entries, [&](const auto& entry) {
          return entry.id == incarnation && entry.state == "active";
        })) throw Removed();
  }

  // The scheduler mutex guards both the confirmed generation and the wants.
  bool wanted() const {
    auto it = tenant.demands.find(incarnation);
    return it != tenant.demands.end() && it->second.wanted() > progress.remote;
  }

  bool intervalDelays() {
    if (!nextPublish || Clock::now() >= *nextPublish) return false;
    std::lock_guard lock(syncer.mutex);
    return !wanted();
  }

  // The scheduler mutex is held by both publication events and the tenant pass.
  void schedule(uint64_t generation, bool multipart) {
    if (generation >= progress.local) {
      progress.local = generation;
      bulk = multipart;
    }
    if (job.fenced || progress.local <= progress.remote) return;
    if (job.busy) dirty = true;
    else if (job.due == Clock::time_point::max() || wanted()) {
      job.expedite();
      ++syncer.changes;
      syncer.wake.notify_all();
    }
  }

  void publishReady(uint64_t generation) {
    bool added = false;
    {
      std::lock_guard lock(syncer.mutex);
      auto current = tenant.replicas.find(incarnation);
      if (current == tenant.replicas.end() || current->second.get() != this) return;
      progress.remote = generation;
      progress.pending = 0;
      added = generation && tenant.ready.insert(incarnation).second;
      auto demand = tenant.demands.find(incarnation);
      if (added || (demand != tenant.demands.end() && demand->second.needsProof(generation))) {
        tenant.schedule();
        ++syncer.changes;
        syncer.wake.notify_all();
      }
    }
    if (added) Signal::emit("bucketReplicaReady", &syncer, this);
  }

  void setInSync() {
    std::lock_guard lock(syncer.mutex);
    progress.state = "in sync";
    progress.error.clear();
    lastInSync = Clock::now();
  }

  IncarnationState::Value own(GuardedFile& state, const CommitSnapshot& latest, Directory& source) {
    bool replayingTip = state.journal.publishing;
    state.resolve();
    if (replayingTip) {
      publishedMs = state.journal.publishedMs;
      nextPublish = Clock::now() + syncer.interval;
    }
    if (!state.journal.expected) {
      state.swap(IncarnationState::encode({1, 0, newUuid(), ""}));
      Signal::emit("bucketInitialState", &syncer);
    }
    auto base = IncarnationState::decode(state.verify()).value;
    if (!base.tip.empty()) {
      auto [generation, epoch] = tipOf(base.tip);
      if (!generation || generation > latest.id.index_gen ||
          (generation == latest.id.index_gen && Manifest::name(generation, epoch) != latest.manifestName())) {
        throw Fenced("local snapshot does not contain the confirmed bucket tip, found generation " + std::to_string(generation));
      }
      if (!confirmedTip || confirmedTip->manifestName() != Manifest::name(generation, epoch)) {
        auto manifest = Manifest::read(state.remote, generation, epoch);
        if (!manifest) throw Fenced("confirmed bucket manifest is missing or invalid");
        auto snapshot = CommitSnapshot::fromBytes(std::move(manifest));
        if (snapshot->id.incarnation != incarnation) throw Fenced("confirmed bucket manifest has a different incarnation");
        for (const auto& file : snapshot->files) remember(file);
        confirmedTip = std::move(snapshot);
      }
    }
    if (claimed || (claiming && base.owner == *claiming)) {
      claimed = true;
      return base;
    }
    auto localState = IncarnationState::read(source);
    if (!localState || localState->value.epoch <= base.epoch) {
      throw Fenced("local writer epoch does not advance the bucket epoch " + std::to_string(base.epoch));
    }
    if (base.rev == UINT64_MAX) throw Fenced("bucket STATE revision exhausted");
    ++base.rev;
    base.epoch = localState->value.epoch;
    base.owner = newUuid();
    claiming = base.owner;
    state.swap(IncarnationState::encode(base));
    claimed = true;
    Signal::emit("bucketClaimed", &syncer);
    return base;
  }

  void remember(const FileDescriptor& file) {
    auto [it, inserted] = proven.try_emplace(file.name, file);
    if (!inserted && it->second != file) throw Fenced("immutable file descriptor changed: " + file.name);
  }

  void copyFiles(Target& target, CommitSnapshotRegistry& registry, const CommitSnapshot& snapshot, std::stop_source& cancel) {
    struct Queue {
      std::vector<const FileDescriptor*> files;
      std::atomic<size_t> next = 0;

      const FileDescriptor* take() {
        auto i = next.fetch_add(1, std::memory_order_relaxed);
        return i < files.size() ? files[i] : nullptr;
      }
      bool pending() const { return next.load(std::memory_order_relaxed) < files.size(); }
    };
    Queue bulk, small;
    uint64_t total = 0;
    for (const auto& file : snapshot.files) {
      if (auto found = proven.find(file.name); found != proven.end()) {
        if (found->second != file) throw Fenced("immutable file descriptor changed: " + file.name);
        continue;
      }
      auto& queue = file.size <= objectSinglePutBytes ? small : bulk;
      queue.files.push_back(&file);
      total += file.size;
    }
    {
      std::lock_guard lock(syncer.mutex);
      progress.pending = total;
    }
    std::ranges::sort(bulk.files, std::greater{}, &FileDescriptor::size);
    auto token = cancel.get_token();
    std::mutex mutex;
    std::exception_ptr failure;
    auto smallLanes = std::min<size_t>(8, small.files.size());
    auto lanes = std::min<size_t>(7, bulk.files.size()) + smallLanes;
    std::latch done((ptrdiff_t)lanes);
    auto copy = [&](this auto self, bool priority) -> void {
      try {
        auto& queue = priority ? small : bulk;
        auto file = queue.take();
        if (file && !token.stop_requested()) {
          auto source = registry.openSource(snapshot.id, file->name);
          if (source->size() != file->size) throw std::runtime_error("local file size differs from manifest: " + file->name);
          Signal::emit("bucketFileUploading", &syncer, (void*)file, this);
          uploadObject(*target.store, target.bucket.objectKey(path, file->name), *source, token,
                       {&target.buffers, file->xxh3, [&](uint64_t count) {
                         {
                           std::lock_guard lock(syncer.mutex);
                           progress.pending -= count;
                         }
                         if (!registry.touch(snapshot.id)) cancel.request_stop();
                       }, priority});
          {
            std::lock_guard lock(mutex);
            remember(*file);
          }
          Signal::emit("bucketFileUploaded", &syncer, (void*)file, this);
          if (queue.pending()) {
            auto next = [self, priority] { self(priority); };
            if (priority) target.uploads.enqueuePriority(std::move(next));
            else target.uploads.enqueue(std::move(next));
            return;
          }
        }
      } catch (...) {
        {
          std::lock_guard lock(mutex);
          if (!failure) failure = std::current_exception();
        }
        cancel.request_stop();
      }
      done.count_down();
    };
    size_t scheduled = 0;
    try {
      for (; scheduled < smallLanes; ++scheduled) target.uploads.enqueuePriority([copy] { copy(true); });
      for (; scheduled < lanes; ++scheduled) target.uploads.enqueue([copy] { copy(false); });
    } catch (...) {
      cancel.request_stop();
      done.count_down((ptrdiff_t)(lanes - scheduled));
      done.wait();
      throw;
    }
    done.wait();
    if (failure) std::rethrow_exception(failure);
  }

  void publishManifest(Directory& remote, const std::shared_ptr<const CommitSnapshot>& snapshot) {
    try {
      auto [generation, epoch] = Manifest::candidate(snapshot->manifestName());
      Manifest::commit(remote, generation, *snapshot->bytes, epoch);
    } catch (const PublicationOutcomeUnknown&) {
      uncertainManifest = snapshot;
      throw;
    }
    uncertainManifest.reset();
  }

  // Once for each confirmed tip, also one that a replay confirmed.
  void scanFiles() {
    if (scannedTip == confirmedTip) return;
    scannedTip = confirmedTip;
    std::lock_guard lock(syncer.mutex);
    auto it = tenant.replicas.find(incarnation);
    if (it != tenant.replicas.end() && it->second.get() == this) syncer.cleanup.scan(path + '/', confirmedTip);
  }

  // A file that the writer has deleted is never used again, but a copy of the writer made
  // before that could publish it. The swap fences such a copy. It is separate from the next
  // publication, so that one which keeps failing does not keep cleanup from making room.
  void authorizeCleanup(GuardedFile& state, IncarnationState::Value& base, const CommitSnapshot& latest,
                        CommitSnapshotRegistry& registry) {
    auto key = path + '/';
    auto batch = syncer.cleanup.take(key);
    if (!batch) return;
    bool revisit = true; // The writer still has some of them, or checking failed.
    auto finish = scope_guard([&] { syncer.cleanup.finish(key, std::move(*batch), revisit); });
    try {
      registry.expire();
      std::set<std::string, std::less<>> referenced;
      for (auto snapshot : {confirmedTip.get(), &latest}) if (snapshot) {
        referenced.insert(snapshot->manifestName());
        for (const auto& file : snapshot->files) referenced.insert(file.name);
      }
      std::erase_if(*batch, [&](const auto& item) { return referenced.contains(item.name); });
      revisit = std::erase_if(*batch, [&](const auto& item) { return bool(registry.dir.openSource(item.name)); }) > 0;
    } catch (const std::exception& e) {
      syncer.cleanup.error(key, e.what());
      batch->clear();
      return;
    }
    if (batch->empty()) return;
    try {
      if (base.rev == UINT64_MAX) throw Fenced("bucket STATE revision exhausted");
      ++base.rev;
      Signal::emit("bucketCleanupAuthorizing", &syncer, &key);
      state.swap(IncarnationState::encode(base));
    } catch (...) {
      batch->clear();
      revisit = true;
      throw;
    }
    for (const auto& item : *batch) proven.erase(item.name);
  }

  Clock::time_point step(Target& target, const std::shared_ptr<Collection>& selected,
                         std::stop_token shutdown, bool& bulkSlot) {
    if (!selected) throw SnapshotExpiredError();
    auto& registry = selected->getShard()->getSnapshots();
    auto latest = registry.snapshot();
    if (!latest || latest->id.incarnation != incarnation) throw SnapshotExpiredError();
    auto& local = registry.dir;
    auto& catalog = syncer.collections.catalog(tenant.name);
    if (auto hold = local.readPublished(holdFile)) {
      throw Held(std::format("local snapshot recovered at generation {}; remove {}/{} to accept rollback",
                             hold->bytes, path, holdFile));
    }
    {
      std::lock_guard lock(syncer.mutex);
      job.stopReason = {};
    }
    std::stop_callback stopping(shutdown, [&] { cancelled.request_stop(); });
    auto stop = cancelled.get_token();
    ObjectDirFactory bucket(target.store, "s3", target.identity, syncer.prefix, 64ULL << 20, ObjectAccess::PUBLISH, stop);
    auto remote = bucket.directory(root, path);
    GuardedFile state(*remote, "STATE", syncer, stop, [&](const Journal& journal) {
      auto guard = catalog.transition();
      checkLocal(catalog);
      saveJournal(local, target.journalName, journal);
    });
    {
      auto guard = catalog.transition();
      checkLocal(catalog);
      state.journal = loadJournal(local, target.journalName);
    }
    auto base = own(state, *latest, local);
    if (state.journal.publishedMs != publishedMs) {
      auto remaining = std::clamp<int64_t>(state.journal.publishedMs + syncer.interval.count() - wallMs(), 0,
                                          syncer.interval.count());
      nextPublish = Clock::now() + std::chrono::milliseconds(remaining);
      publishedMs = state.journal.publishedMs;
    }
    auto generation = tipOf(base.tip).first;
    publishReady(generation);
    if (uncertainManifest) publishManifest(*remote, uncertainManifest);

    scanFiles();
    authorizeCleanup(state, base, *latest, registry);
    if (generation == latest->id.index_gen) {
      setInSync();
      return Clock::time_point::max();
    }
    if (intervalDelays()) return *nextPublish;
    checkStop(stop);

    std::stop_token pin;
    latest = registry.acquire(&pin);
    // Claiming or replaying STATE can take long enough for the next snapshot to grow.
    if (!bulkSlot && copiesMultipart(*latest)) {
      std::lock_guard lock(syncer.mutex);
      schedule(latest->id.index_gen, true);
      if (syncer.copyingBulk >= 2) return Clock::now();
      ++syncer.copyingBulk;
      bulkSlot = true;
    }
    if (CorruptionMarker::present(local)) throw std::runtime_error("local snapshot has a corruption marker");
    {
      std::stop_source cancel;
      std::stop_callback shutdownCallback(stop, [&] { cancel.request_stop(); });
      std::stop_callback revoke(pin, [&] { cancel.request_stop(); });
      std::jthread keepAlive([&](std::stop_token finished) {
        std::mutex mutex;
        std::condition_variable_any timer;
        std::unique_lock lock(mutex);
        auto tick = std::max(1ms, registry.pinIdleTimeout() / 3);
        while (!finished.stop_requested()) {
          timer.wait_for(lock, finished, tick, [] { return false; });
          if (!finished.stop_requested() && !registry.touch(latest->id)) {
            cancel.request_stop();
            return;
          }
        }
      });
      try {
        copyFiles(target, registry, *latest, cancel);
        if (cancel.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
        checkStop(stop);
        if (CorruptionMarker::present(local)) throw std::runtime_error("local snapshot has a corruption marker");
        publishManifest(*remote, latest);
        Signal::emit("bucketManifest", &syncer);
      } catch (...) {
        if (pin.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
        throw;
      }
      if (cancel.stop_requested() && !stop.stop_requested()) throw SnapshotExpiredError();
    }
    checkStop(stop);
    if (pin.stop_requested()) throw SnapshotExpiredError();
    if (base.rev == UINT64_MAX) throw Fenced("bucket STATE revision exhausted");
    ++base.rev;
    const auto name = latest->manifestName();
    base.tip = name.substr(Manifest::kPrefix.size());
    state.swap(IncarnationState::encode(base), true);
    publishedMs = state.journal.publishedMs;
    nextPublish = Clock::now() + syncer.interval;
    confirmedTip = latest;
    scanFiles();
    proven.clear();
    for (const auto& file : latest->files) remember(file);
    publishReady(latest->id.index_gen);
    if (auto current = registry.snapshot(); current && current->id == latest->id) {
      setInSync();
      return Clock::time_point::max();
    }
    return *nextPublish;
  }
};

void BucketSyncer::Tenant::step(BucketSyncer& syncer, Target& target, std::stop_token stop) {
  auto path = "t/" + name;
  auto local = syncer.collections.storage().directory(root, path);
  auto remote = target.bucket.directory(root, path);
  GuardedFile file(*remote, "CATALOG", syncer, stop, [&](const Journal& journal) {
    saveJournal(*local, target.journalName, journal);
  });
  // A failure below leaves the journal unset, so the next step reads both sides again.
  if (auto known = std::exchange(journal, std::nullopt)) file.journal = std::move(*known);
  else {
    file.journal = loadJournal(*local, target.journalName);
    file.resolve();
    file.verify();
  }
  auto previous = file.journal.expected ? TenantCatalog::decode(*file.journal.expected) : TenantCatalog::State{};
  auto current = TenantCatalog::activeNames(previous);
  std::set<std::string_view, std::less<>> boundIds;
  for (const auto& [key, id] : current) boundIds.insert(id);

  // Capture identities and local weak handles consistently with the name transition.
  TenantCatalog::State selected;
  TenantCatalog::Names names;
  struct Local {
    std::weak_ptr<Collection> collection;
    uint64_t generation;
    bool bulk;
  };
  std::map<std::string, Local, std::less<>> handles;
  std::set<std::string_view, std::less<>> desiredIds;
  auto cleanupPath = path + "/i/";
  auto batch = syncer.cleanup.take(cleanupPath);
  bool revisit = false;
  auto retryCleanup = scope_guard([&] {
    if (batch) syncer.cleanup.finish(cleanupPath, {}, true);
  });
  std::set<std::string, std::less<>> ancestors; // Protect all recovery predecessors until the successor is bound.
  std::set<std::string_view, std::less<>> localIds;
  std::map<std::string_view, std::string_view> predecessors; // Recovery ID -> last ancestor bound in the bucket.
  {
    auto& catalog = syncer.collections.catalog(name);
    auto guard = catalog.transition();
    selected = catalog.read();
    names = TenantCatalog::activeNames(selected);
    for (const auto& entry : selected.entries) localIds.insert(entry.id);
    for (const auto& [key, id] : names) desiredIds.insert(id);
    for (auto id : desiredIds) {
      if (boundIds.contains(id)) continue;
      auto record = catalog.directory(id)->readPublished(predecessorsFile);
      if (!record) continue;
      bool nearest = true;
      for (auto ancestor : std::views::split(record->bytes, '\n')) {
        auto value = std::string_view(ancestor);
        auto found = boundIds.find(value);
        if (found != boundIds.end() && std::exchange(nearest, false) && !desiredIds.contains(*found)) {
          predecessors.emplace(id, *found);
        }
        if (batch) ancestors.emplace(value);
      }
    }
    for (const auto& entry : syncer.collections.entries(name)) {
      auto it = names.find(entry.id.name);
      if (it != names.end()) {
        auto shard = entry.collection->getShard();
        auto snapshot = shard ? shard->getSnapshots().snapshot() : nullptr;
        if (snapshot && snapshot->id.incarnation == it->second) {
          handles.emplace(it->second, Local{entry.collection, snapshot->id.index_gen, copiesMultipart(*snapshot)});
        }
      } else if (entry.error.starts_with("delete failed:")) {
        names.emplace(entry.id.name, ""); // Keep the old binding while local deletion is incomplete.
      }
    }
  }

  auto projected = names;
  TenantCatalog::Names next;
  std::map<std::string, uint64_t, std::less<>> sampled;
  {
    std::lock_guard lock(syncer.mutex);
    desired = names;
    std::erase_if(ready, [&](const auto& id) { return !desiredIds.contains(id) && !boundIds.contains(id); });
    for (auto id : boundIds) ready.emplace(id);
    for (auto& [key, id] : projected) {
      auto fallback = predecessors.find(id);
      if (fallback != predecessors.end() && !ready.contains(id)) id = fallback->second;
    }
    next = TenantCatalog::projectNames(projected, current, [&](const std::string& id) { return ready.contains(id); });
    std::erase_if(replicas, [&](const auto& item) {
      if (desiredIds.contains(item.first)) return false;
      item.second->cancelled.request_stop();
      if (item.second->job.busy) draining.insert(item.first);
      syncer.cleanup.forget(item.second->path + '/');
      return true;
    });
    if (batch) {
      std::erase_if(*batch, [&](const auto& item) {
        auto id = std::string_view(item.name);
        if (boundIds.contains(id) || ancestors.contains(id) || draining.contains(id) ||
            TenantCatalog::incarnationNumber(id) > selected.high) return true;
        if (localIds.contains(id)) {
          revisit = true;
          return true;
        }
        return replicas.contains(id);
      });
    }
    for (const auto& [id, handle] : handles) {
      auto& replica = replicas[id];
      if (!replica) replica = std::make_shared<Replica>(syncer, *this, id);
      replica->collection = handle.collection;
      replica->schedule(handle.generation, handle.bulk);
    }
    std::erase_if(demands, [&](const auto& item) {
      return item.second.floors.empty() && !desiredIds.contains(item.first);
    });
    if (!demands.empty()) for (const auto& [name, id] : next) {
      auto demand = demands.find(id);
      auto replica = replicas.find(id);
      if (demand == demands.end() || replica == replicas.end()) continue;
      auto& entry = *replica->second;
      if (entry.job.stopReason.empty() && demand->second.needsProof(entry.progress.remote)) {
        sampled.emplace(id, entry.progress.remote);
      }
    }
  }

  bool claim = !claimed && (claiming.empty() || previous.op != claiming);
  uint64_t high = std::max(previous.high, selected.high);
  bool changedMap = current != next;
  if (claim || changedMap || high != previous.high || (batch && !batch->empty())) {
    if (previous.rev == UINT64_MAX) throw Fenced("bucket CATALOG revision exhausted");
    TenantCatalog::State candidate;
    candidate.rev = previous.rev + 1;
    candidate.high = high;
    candidate.op = newUuid();
    for (const auto& [key, id] : next) if (!id.empty()) candidate.entries.push_back({id, key, "active", ""});
    std::ranges::sort(candidate.entries, {}, &TenantCatalog::Entry::id);
    if (claim) claiming = candidate.op;
    if (batch && !batch->empty()) Signal::emit("bucketCleanupAuthorizing", &syncer, &cleanupPath);
    file.swap(TenantCatalog::encode(candidate));
    // An applying response can arrive after another process has claimed.
    if (claim) file.verify();
  } else if (!sampled.empty()) file.verify();
  if (batch) {
    syncer.cleanup.finish(cleanupPath, std::move(*batch), revisit);
    batch.reset();
  }
  if (scannedRevision != selected.rev || scannedNames != next) {
    syncer.cleanup.scan(cleanupPath);
    scannedRevision = selected.rev;
    scannedNames = next;
  }
  journal = std::move(file.journal);
  bool first = !claimed;
  {
    std::lock_guard lock(syncer.mutex);
    claimed = true;
    served = std::move(next);
    // The CATALOG observation covers only the tips sampled before it.
    for (const auto& [id, generation] : sampled) {
      if (auto it = demands.find(id); it != demands.end()) it->second.proven = std::max(it->second.proven, generation);
    }
    progress.state = served == desired ? "in sync" : "syncing";
    progress.error.clear();
    // Local changes during the CAS and arrivals concurrent with it are observed again.
    dirty |= claim || changedMap || high != previous.high;
    ++syncer.changes;
    syncer.wake.notify_all();
  }
  if (!sampled.empty()) syncer.notifyPublication(name);
  if (first) {
    Signal::emit("bucketCatalogClaimed", &syncer);
    Signal::emit("bucketCatalogReserved", &syncer);
  }
  if (changedMap && !served.empty()) Signal::emit("bucketActivated", &syncer);
}

BucketSyncer::BucketSyncer(Collections& collections, const BucketSyncConfig& config, BucketCleanup::Now now,
                           std::shared_ptr<ObjectStore> client)
    : collections(collections), interval(config.interval_ms), client(std::move(client)),
      cleanup(std::chrono::milliseconds(config.retention_ms), std::move(now)) {
  auto maxRetention = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::duration::max() / 2);
  if (config.retention_ms <= 0 || config.retention_ms > maxRetention.count()) {
    throw std::invalid_argument("bucket sync retention must be positive and fit the steady clock");
  }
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
  bool notify;
  {
    std::lock_guard lock(mutex);
    notify = !std::exchange(closing, true);
  }
  if (notify) notifyPublication();
  thread.request_stop();
  if (thread.joinable()) thread.join();
}

void BucketSyncer::notifyPublication(std::optional<std::string_view> tenant) {
  if (publicationChanged) try { publicationChanged(tenant); }
  catch (...) { LOG_ERROR("Bucket publication notification failed"); }
}

api::BucketResult BucketSyncer::publication(std::string_view name, const CommitId& commit) {
  using Outcome = api::BucketResult::Outcome;
  std::lock_guard lock(mutex);
  api::BucketResult result;
  auto tenant = tenants.find(name);
  if (tenant != tenants.end()) {
    if (auto it = tenant->second->demands.find(commit.incarnation);
        it != tenant->second->demands.end() && it->second.proven) result.generation = it->second.proven;
  }
  if (closing) result.reason = "shutting down";
  else if (targetStatus.state == "stopped") result.reason = "stopped";
  else if (tenant != tenants.end()) {
    if (tenant->second->job.fenced) result.reason = "stopped";
    else if (auto it = tenant->second->replicas.find(commit.incarnation);
             it != tenant->second->replicas.end()) result.reason = it->second->job.stopReason;
  }
  if (!result.reason.empty()) result.outcome = Outcome::CANCELLED;
  else if (result.generation && *result.generation >= commit.index_gen) result.outcome = Outcome::SATISFIED;
  return result;
}

void BucketSyncer::want(std::string_view name, const CommitId& commit) {
  std::lock_guard lock(mutex);
  auto& slot = tenants[std::string(name)];
  if (!slot) slot = std::make_unique<Tenant>(std::string(name));
  auto& tenant = *slot;
  auto& demand = tenant.demands[commit.incarnation];
  demand.floors.insert(commit.index_gen);
  auto it = tenant.replicas.find(commit.incarnation);
  if (it == tenant.replicas.end()) tenant.schedule();
  else {
    auto& replica = *it->second;
    if (demand.needsProof(replica.progress.remote)) tenant.schedule();
    if (replica.wanted()) replica.job.expedite();
  }
  ++changes;
  wake.notify_all();
}

void BucketSyncer::unwant(std::string_view name, const CommitId& commit) {
  std::lock_guard lock(mutex);
  auto tenant = tenants.find(name);
  if (tenant == tenants.end()) return;
  auto it = tenant->second->demands.find(commit.incarnation);
  if (it == tenant->second->demands.end()) return;
  auto& floors = it->second.floors;
  if (auto floor = floors.find(commit.index_gen); floor != floors.end()) floors.erase(floor);
}

void BucketSyncer::changed(std::string_view name) noexcept {
  try {
    std::lock_guard lock(mutex);
    auto& tenant = tenants[std::string(name)];
    if (!tenant) tenant = std::make_unique<Tenant>(std::string(name));
    tenant->schedule();
    ++changes;
    wake.notify_all();
  } catch (const std::exception& e) { LOG_ERROR("Unable to wake bucket sync: {}", e.what()); }
}

void BucketSyncer::updated(const CollectionId& id, const CommitSnapshotRegistry* registry) noexcept {
  auto snapshot = registry ? registry->snapshot() : nullptr;
  if (snapshot) {
    bool bulk = copiesMultipart(*snapshot);
    std::lock_guard lock(mutex);
    if (auto tenant = tenants.find(id.tenant); tenant != tenants.end()) {
      auto& replicas = tenant->second->replicas;
      if (auto it = replicas.find(snapshot->id.incarnation); it != replicas.end()) {
        it->second->schedule(snapshot->id.index_gen, bulk);
        return;
      }
    }
  }
  changed(id.tenant); // The tenant's next pass finds new incarnations.
}

BucketSyncer::Status BucketSyncer::collectionStatus(const CollectionId& id, std::string_view incarnation, uint64_t generation) {
  Status result;
  result.local = generation;
  if (targetStatus.state == "stopped" || targetStatus.state == "retrying") {
    result.state = targetStatus.state;
    result.error = targetStatus.error;
    return result;
  }
  auto found = tenants.find(id.tenant);
  if (found == tenants.end()) return result;
  auto& tenant = *found->second;
  auto wanted = tenant.desired.find(id.name);
  if (wanted != tenant.desired.end() && wanted->second == incarnation) {
    if (auto replica = tenant.replicas.find(wanted->second); replica != tenant.replicas.end()) {
      auto& entry = *replica->second;
      result = entry.progress;
      result.local = generation;
      bool published = tenant.served.contains(id.name) && tenant.served.at(id.name) == wanted->second;
      if (result.state == "in sync" && (!published || result.remote != generation)) result.state = "syncing";
      if (entry.lastInSync) result.secondsBehind = result.state == "in sync" ? 0 :
          std::chrono::duration<double>(Clock::now() - *entry.lastInSync).count();
    }
  }
  if (tenant.progress.state == "stopped" || tenant.progress.state == "retrying") mergeStatus(result, tenant.progress);
  return result;
}

BucketSyncer::Status BucketSyncer::status(const CollectionId& id) {
  auto collection = collections.get(id);
  auto shard = collection ? collection->getShard() : nullptr;
  auto snapshot = shard ? shard->getSnapshots().snapshot() : nullptr;
  std::lock_guard lock(mutex);
  return collectionStatus(id, snapshot ? std::string_view(snapshot->id.incarnation) : std::string_view(),
                          snapshot ? snapshot->id.index_gen : 0);
}

BucketSyncer::Status BucketSyncer::status() {
  auto entries = collections.entries();
  Status result;
  result.state = "in sync";
  for (const auto& entry : entries) mergeStatus(result, status(entry.id));
  std::lock_guard lock(mutex);
  mergeStatus(result, targetStatus);
  for (const auto& [name, tenant] : tenants) {
    mergeStatus(result, tenant->progress);
    if ((tenant->dirty || tenant->job.busy) && result.state == "in sync") result.state = "syncing";
  }
  return result;
}

void BucketSyncer::cleanupReady(std::string_view path) {
  path.remove_prefix(2); // t/
  auto slash = path.find('/');
  auto name = path.substr(0, slash);
  auto incarnation = path.substr(slash + 3); // /i/
  if (incarnation.empty()) {
    changed(name);
    return;
  }
  incarnation.remove_suffix(1);
  std::lock_guard lock(mutex);
  auto tenant = tenants.find(name);
  if (tenant == tenants.end()) return;
  auto replica = tenant->second->replicas.find(incarnation);
  if (replica == tenant->second->replicas.end()) return;
  auto& entry = *replica->second;
  if (entry.job.busy) entry.dirty = true;
  else entry.job.expedite();
  ++changes;
  wake.notify_all();
}

void BucketSyncer::run(std::stop_token stop) {
  try {
    for (const auto& name : TenantCatalog::tenants(collections.storage())) changed(name);
    {
      std::unique_lock lock(mutex);
      if (!wake.wait(lock, stop, [&] { return !tenants.empty(); })) return;
    }
    std::unique_ptr<Target> target;
    for (auto delay = 100ms; !stop.stop_requested(); delay = std::min(delay * 2, 60'000ms)) {
      try {
        if (!target) target = std::make_unique<Target>(*this, stop);
        target->prepare(*this, stop);
        break;
      } catch (const Fenced&) { throw; }
      catch (const std::exception& e) {
        if (stop.stop_requested()) return;
        std::unique_lock lock(mutex);
        targetStatus.state = "retrying";
        targetStatus.error = e.what();
        wake.wait_for(lock, stop, delay, [] { return false; });
      }
    }
    if (stop.stop_requested()) return;
    {
      std::lock_guard lock(mutex);
      targetStatus.state = "in sync";
      targetStatus.error.clear();
    }
    cleanup.start(*target->store, prefix, [this](std::string_view path) { cleanupReady(path); });
    auto stopCleanup = scope_guard([&] { cleanup.stop(); });
    std::vector<std::jthread> workers;
    for (unsigned i = 0; i < 4; ++i) {
      workers.emplace_back([&, stop](std::stop_token closing) {
        std::stop_source cancel;
        std::stop_callback shutdown(stop, [&] { cancel.request_stop(); });
        std::stop_callback close(closing, [&] { cancel.request_stop(); });
        work(*target, cancel.get_token());
      });
    }
    // Keep the job workers alive until the node stops.
    std::unique_lock lock(mutex);
    wake.wait(lock, stop, [] { return false; });
  } catch (const std::exception& e) {
    if (stop.stop_requested()) return;
    {
      std::lock_guard lock(mutex);
      targetStatus.state = "stopped";
      targetStatus.error = e.what();
    }
    notifyPublication();
    LOG_ERROR("Bucket synchronization stopped: {}", e.what());
  }
}

void BucketSyncer::work(Target& target, std::stop_token stop) {
  while (!stop.stop_requested()) {
    Tenant* tenant = nullptr;
    std::shared_ptr<Replica> replica;
    std::shared_ptr<Collection> selected;
    bool bulk = false;
    {
      std::unique_lock lock(mutex);
      auto now = Clock::now();
      auto due = Clock::time_point::max(); // Earliest due job, which is also the one to run.
      for (auto& [name, entry] : tenants) {
        if (entry->job.busy || entry->job.fenced) continue;
        if (entry->job.due <= now) { tenant = entry.get(); break; }
        due = std::min(due, entry->job.due);
      }
      // A job worker remains available to publish names even when file jobs stall.
      if (!tenant && copying < 3) {
        for (auto& [name, entry] : tenants) {
          if (!entry->claimed || entry->job.fenced) continue;
          for (auto& [id, candidate] : entry->replicas) {
            if (candidate->job.busy || candidate->job.fenced || (candidate->bulk && copyingBulk >= 2)) continue;
            if (candidate->job.due <= now && candidate->job.due < due) {
              tenant = entry.get();
              replica = candidate;
            }
            due = std::min(due, candidate->job.due);
          }
        }
        if (replica) selected = replica->collection.lock();
      }
      if (!tenant) {
        auto seen = changes;
        wake.wait_until(lock, stop, due, [&] { return changes != seen; });
        continue;
      }
      auto& job = replica ? replica->job : tenant->job;
      job.busy = true;
      job.due = Clock::time_point::max();
      if (replica) {
        ++copying;
        bulk = replica->bulk;
        copyingBulk += bulk;
        replica->dirty = false;
        auto& progress = replica->progress; // A step that only authorizes cleanup stays in sync.
        if (progress.local > progress.remote) progress.state = "syncing";
      } else tenant->dirty = false;
    }

    auto next = Clock::time_point::max();
    bool stopped = false;
    bool retry = false;
    std::string_view stopReason;
    std::string error;
    try {
      if (replica) next = replica->step(target, selected, stop, bulk);
      else tenant->step(*this, target, stop);
    } catch (const Removed&) {
      stopped = true;
      stopReason = "removed";
    } catch (const Held& e) {
      stopReason = "on hold";
      next = Clock::now() + 1s;
      error = e.what();
    } catch (const Fenced& e) {
      stopped = true;
      stopReason = "stopped";
      error = e.what();
    } catch (const std::exception& e) {
      retry = true;
      if (!stop.stop_requested()) error = e.what();
    }
    {
      std::lock_guard lock(mutex);
      auto& job = replica ? replica->job : tenant->job;
      auto& progress = replica ? replica->progress : tenant->progress;
      job.busy = false;
      job.fenced = stopped;
      job.retrying = retry;
      job.stopReason = stopReason;
      if (replica) {
        --copying;
        copyingBulk -= bulk;
        if (tenant->draining.erase(replica->incarnation)) cleanup.scan("t/" + tenant->name + "/i/");
      }
      if (retry) {
        next = Clock::now() + job.backoff;
        job.backoff = std::min(job.backoff * 2, 60'000ms);
      } else job.backoff = 100ms;
      if (!error.empty()) {
        progress.state = retry ? "retrying" : "stopped";
        progress.error = error;
      }
      if (stopped && !replica) {
        for (auto& [id, entry] : tenant->replicas) entry->cancelled.request_stop();
      }
      if (!stopped && !retry) {
        if (!replica && tenant->dirty) next = Clock::now();
        if (replica && stopReason.empty()) {
          bool expedite = replica->progress.local > replica->progress.remote && replica->wanted();
          if (expedite || (replica->dirty && next == Clock::time_point::max())) next = Clock::now();
        }
      }
      job.due = next;
      ++changes;
      wake.notify_all();
    }
    if (retry) Signal::emit("bucketSyncRetryScheduled", this, &next);
    if (!stopReason.empty()) notifyPublication(tenant->name);
    if (!error.empty() && (retry || stopped)) LOG_WARN("Bucket sync for '{}': {}", replica ? replica->path : tenant->name, error);
  }
}

} // namespace luxir
