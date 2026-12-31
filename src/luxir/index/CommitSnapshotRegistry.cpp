// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#include "CommitSnapshotRegistry.h"
#include "luxir/store/CorruptionMarker.h"
#include "luxir/store/VerifiedDirectory.h"
#include "luxir/store/Manifest.h"
#include "luxir/util/Signal.h"
#include "luxir/util/log.h"
#include "luxir/util/luxir_util.h"

namespace luxir {

std::shared_ptr<const CommitSnapshot> CommitSnapshotRegistry::resolve(CommitSnapshot::Bytes bytes, Directory& source) {
  std::pmr::monotonic_buffer_resource arena;
  auto info = Manifest::decode(bytes, arena);
  auto schema = schemas->load(source, info, true);
  return CommitSnapshot::fromBytes(std::move(bytes), std::move(schema));
}

void CommitSnapshotRegistry::publish(std::shared_ptr<const CommitSnapshot> snapshot,
                                     std::shared_ptr<IndexReader> opened, bool idle) {
  if (retention.count()) {
    auto previous = this->snapshot();
    if (previous && previous->manifestName() != snapshot->manifestName()) {
      retain(*previous, retentionDeadline());
    }
  }
  // With retention disabled, publication takes no pin lock.
  readers.publish(std::move(snapshot), std::move(opened), idle);
  notifyChange();
  // Publication also ends expired holds: the periodic expiry runs only with HTTP.
  if (retention.count()) expire();
}

auto CommitSnapshotRegistry::retentionDeadline() -> Clock::time_point {
  auto time = now();
  auto maximum = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::time_point::max() - time);
  return retention >= maximum ? Clock::time_point::max() : time + retention;
}

void CommitSnapshotRegistry::retain(const CommitSnapshot& snapshot, Clock::time_point until) {
  std::lock_guard lock(mutex);
  if (closed) return;
  for (const auto& file : snapshot.files) holdLocked(file.name, file.size, until);
  holdLocked(snapshot.manifestName(), snapshot.bytes->size() + 16, until);
}

void CommitSnapshotRegistry::holdLocked(const std::string& name, uint64_t size, Clock::time_point until) {
  auto& ref = files.try_emplace(name, FileRef{size}).first->second;
  if (!ref.until && ref.retired && ref.pins) counters.retainedBytes -= ref.size;
  ref.until = std::max(ref.until.value_or(until), until);
  nextExpiry = std::min(nextExpiry.value_or(until), until);
}

auto CommitSnapshotRegistry::historyWindowLocked() -> std::optional<Clock::time_point> {
  if (closed || !retention.count()) return {};
  // Publication times are unknown after restart. History found on disk gets
  // one window from the first sweep. A later sweep that meets a manifest
  // again (its unlink failed) never holds it or its files past that.
  if (!historyDeadline) historyDeadline = retentionDeadline();
  if (*historyDeadline <= now()) return {};
  return historyDeadline;
}

void CommitSnapshotRegistry::retainListed(std::span<const Directory::FileInfo> listing, const CommitSnapshot& current) {
  auto history = [&](const auto& file) {
    auto generation = Manifest::generationOf(file.name);
    return generation && generation < current.id.index_gen;
  };
  if (std::ranges::none_of(listing, history)) return;
  auto root = current.manifestName();
  boost::unordered_flat_set<std::string_view> live{root};
  for (const auto& file : current.files) live.insert(file.name);
  std::lock_guard lock(mutex);
  auto until = historyWindowLocked();
  if (!until) return;
  for (const auto& file : listing) {
    if (Manifest::indexFile(file.name) && !live.contains(file.name)) holdLocked(file.name, file.size, *until);
  }
}

void CommitSnapshotRegistry::retainHistory(std::span<const Directory::FileInfo> listing, const CommitSnapshot& current) {
  std::optional<Clock::time_point> until;
  {
    std::lock_guard lock(mutex);
    until = historyWindowLocked();
  }
  if (!until) return;
  for (const auto& file : listing) {
    auto [generation, epoch] = Manifest::candidate(file.name);
    if (!generation || generation >= current.id.index_gen) continue;
    {
      // Publication or an earlier import already holds it.
      std::lock_guard lock(mutex);
      if (files.contains(file.name)) continue;
    }
    if (auto bytes = Manifest::read(dir, generation, epoch)) retain(*CommitSnapshot::fromBytes(std::move(bytes)), *until);
  }
}

void CommitSnapshotRegistry::commit(std::shared_ptr<const CommitSnapshot> snapshot, std::shared_ptr<IndexReader> opened) {
  auto previous = this->snapshot();
  Manifest::install(dir, snapshot->bytes);
  Signal::emit("snapshotRootDurable", this);
  publish(snapshot, std::move(opened));
  // Best-effort: obsolete names that reappear after a crash are unreferenced.
  try {
    if (previous) {
      auto names = obsoleteFiles(*previous, *snapshot);
      if (previous->id.index_gen != snapshot->id.index_gen) names.push_back(previous->manifestName());
      retire(names);
    }
  } catch (const std::exception& e) { LOG_WARN("Snapshot retirement failed: {}", e.what()); }
}

void CommitSnapshotRegistry::notifyChange() noexcept {
  if (onChange) onChange();
}

void CommitSnapshotRegistry::fail() noexcept {
  close();
  notifyChange();
}

std::vector<std::string> CommitSnapshotRegistry::openLocalSnapshot(bool verify) {
  auto manifest = Manifest::load(dir);
  auto changed = [&] {
    auto latest = Manifest::load(dir);
    if (!latest.bytes || *latest.bytes == *manifest.bytes) return false;
    manifest = std::move(latest);
    return true;
  };
  for (;;) {
    if (!manifest.bytes) throw ReadOnlyError("collection has no snapshot");
    auto snapshot = CommitSnapshot::fromBytes(manifest.bytes);
    std::shared_ptr<IndexReader> reader;
    CorruptionMarker::Observation observed;
    {
      FileVerification verification;
      try {
        observed = manifest.avoidListing(dir) ? CorruptionMarker::read(dir)
                                              : CorruptionMarker::read(dir, manifest.listingOf(dir));
        verification.open(dir, snapshot->files, verify, observed.suspects);
      } catch (...) {
        if (!changed()) throw;
        continue;
      }
      // Verify before mapping or parsing any checked file. A hash failure is
      // final; successful handles survive retirement and supply the mappings.
      verification.run();
      try {
        VerifiedDirectory source(dir, verification);
        snapshot = resolve(snapshot->bytes, source);
        reader = readers.prepare(*snapshot, source);
      } catch (...) {
        // Full holds every file: a prepare failure is final. Under none an
        // unchecked file may have been retired while hashing, so retry it.
        if (verify || !changed()) throw;
        continue;
      }
    }
    publish(std::move(snapshot), std::move(reader));
    return std::move(observed.markers);
  }
}

std::string CommitSnapshotRegistry::readSharedTip() {
  auto state = IncarnationState::read(dir);
  if (!state || state->value.tip.empty()) throw std::runtime_error("shared snapshot has no STATE tip");
  return std::move(state->value.tip);
}

CommitSnapshotRegistry::SharedObservation CommitSnapshotRegistry::prepareShared(
    Clock::time_point started, std::string_view incarnation, std::string_view tip, bool localWriter, bool verify) {
  auto current = snapshot();
  auto next = current;
  std::shared_ptr<IndexReader> reader;
  auto name = std::string(Manifest::kPrefix) + std::string(tip);
  if (!current || current->manifestName() != name) {
    // The local publisher owns writer serialization. A poll never rolls it back or takes over publication.
    if (localWriter) return {nullptr, nullptr, started};
    auto [gen, epoch] = Manifest::candidate(name);
    if (!gen) throw std::runtime_error("invalid shared STATE tip");
    if (current && gen <= current->id.index_gen) throw std::runtime_error("shared STATE tip regressed");
    auto bytes = Manifest::read(dir, gen, epoch);
    if (!bytes) throw std::runtime_error("shared STATE tip is missing or invalid: " + name);
    auto checkIncarnation = [&](const CommitSnapshot& fixed) {
      if (fixed.id.incarnation != incarnation) throw std::runtime_error("shared snapshot incarnation changed");
    };
    // Local layouts can carry persisted scrub markers. Whole-object stores
    // do not support scrub or full verification.
    if (!current && (verify || !(dir.capabilities() & Directory::WHOLE_GET))) {
      auto fixed = CommitSnapshot::fromBytes(bytes);
      checkIncarnation(*fixed);
      auto markers = CorruptionMarker::read(dir);
      FileVerification verification;
      verification.open(dir, fixed->files, verify, markers.suspects);
      verification.run();
      VerifiedDirectory source(dir, verification);
      next = resolve(std::move(bytes), source);
      reader = readers.prepare(*next, source);
    } else {
      next = resolve(std::move(bytes));
      checkIncarnation(*next);
      reader = readers.prepare(*next);
    }
  }
  return {std::move(next), std::move(reader), started};
}

bool CommitSnapshotRegistry::publishShared(SharedObservation observation) {
  auto& [next, reader, started] = observation;
  Signal::emit("sharedSnapshotObserved", this);
  if (reader) {
    // Observers own no remote retirement holds; the writer's retention governs these files.
    readers.publish(next, std::move(reader));
    notifyChange();
  }
  return readers.observed(next, started);
}

bool CommitSnapshotRegistry::refreshShared(Clock::time_point started, const std::function<bool()>& selected,
                                           bool localWriter) {
  auto current = snapshot();
  auto observation = prepareShared(started, current ? current->id.incarnation : std::string_view(), readSharedTip(), localWriter);
  // Requiring an unchanged tip across reader construction can starve a busy writer's readers.
  // The tip was authoritative at started and needs confirmation of its catalog binding.
  if (!observation.snapshot) return false;
  Signal::emit("sharedSnapshotConfirming", this);
  return selected() && publishShared(std::move(observation));
}

void CommitSnapshotRegistry::sweepOrphans(Manifest& manifest, uint64_t writerEpoch) {
  if (!manifest.bytes) return;
  if (manifest.generation != manifest.highestGeneration) {
    LOG_ERROR("Recovered snapshot {} below newest generation {}; skipping orphan cleanup",
              manifest.generation, manifest.highestGeneration);
    return;
  }
  sweepOrphans(manifest.listingOf(dir), writerEpoch);
}

void CommitSnapshotRegistry::sweepOrphans(const CommitSnapshot& opened, uint64_t writerEpoch) {
  std::vector<Directory::FileInfo> listing;
  dir.listFiles(listing);
  // A merge can still read, and its output reference, files of the opened
  // commit that a later commit dropped. The writer retires those itself.
  boost::unordered_flat_set<std::string_view> owned;
  for (const auto& file : opened.files) owned.insert(file.name);
  auto root = opened.manifestName();
  owned.insert(root);
  std::erase_if(listing, [&](const auto& file) { return owned.contains(file.name); });
  sweepOrphans(std::move(listing), writerEpoch);
}

void CommitSnapshotRegistry::sweepOrphans(std::vector<Directory::FileInfo> listing, uint64_t writerEpoch) {
  // The listing supplies best-effort cleanup candidates. Late files from
  // older epochs stay for a later sweep. The writer's own files are never
  // candidates: it may have committed since the open.
  std::erase_if(listing, [&](const auto& file) {
    auto epoch = Manifest::fileEpoch(file.name);
    return !epoch || epoch >= writerEpoch;
  });
  // A new writer never references an older epoch's unreferenced file again, so
  // holding all of them covers every older commit without reading its root.
  // On an object store those reads would each delay the open by a round trip.
  retainListed(listing, *snapshot());
  retireUnreferenced(listing);
}

void CommitSnapshotRegistry::sweepOrphans() {
  std::vector<Directory::FileInfo> listing;
  dir.listFiles(listing);
  retireUnreferenced(listing);
}

void CommitSnapshotRegistry::retireUnreferenced(std::span<const Directory::FileInfo> listing) {
  boost::unordered_flat_set<std::string> retained;
  auto installed = snapshot();
  retainHistory(listing, *installed);
  retained.insert(installed->manifestName());
  for (const auto& file : installed->files) retained.insert(file.name);
  std::vector<std::string> obsolete;
  for (const auto& file : listing) {
    if (Manifest::indexFile(file.name) && !retained.contains(file.name)) {
      obsolete.push_back(file.name);
    }
  }
  retire(obsolete);
}

std::vector<std::string> CommitSnapshotRegistry::obsoleteFiles(const CommitSnapshot& previous,
    const CommitSnapshot& next, boost::unordered_flat_set<std::string> retained) {
  for (const auto& file : next.files) retained.insert(file.name);
  std::vector<std::string> result;
  for (const auto& file : previous.files) {
    if (!retained.contains(file.name)) result.push_back(file.name);
  }
  return result;
}

std::shared_ptr<const CommitSnapshot> CommitSnapshotRegistry::acquire(std::stop_token* cancellation) {
  std::vector<std::string> retired;
  auto cleanup = scope_guard([&] { unlink(retired); });
  std::lock_guard lock(mutex);
  expireLocked(retired);
  auto commit = snapshot();
  if (closed || !commit) throw SnapshotExpiredError();
  if (auto it = pins.find(commit->id); it != pins.end()) {
    it->second.lastRead = now();
    if (cancellation) *cancellation = it->second.cancellation.get_token();
    return commit;
  }
  auto time = now();
  Pin pin{commit, {}, time, time, {}};
  if (cancellation) *cancellation = pin.cancellation.get_token();
  size_t added = 0;
  try {
    // Transfer lookup belongs to the pin, so local publications pay
    // nothing for it. Views borrow immutable names from its owning snapshot.
    pin.files.reserve(commit->files.size());
    for (const auto& file : commit->files) {
      pin.files.emplace(file.name, &file);
      auto [it, inserted] = files.try_emplace(file.name, FileRef{file.size});
      it->second.pins++;
      added++;
    }
    pins.emplace(commit->id, std::move(pin));
  } catch (...) {
    for (size_t i = 0; i < added; i++) {
      auto it = files.find(commit->files[i].name);
      if (--it->second.pins == 0 && !it->second.until) files.erase(it);
    }
    throw;
  }
  return commit;
}

auto CommitSnapshotRegistry::openPinned(const CommitId& id, std::string_view name, std::stop_token* cancellation, auto&& open) {
  using Handle = decltype(open(OpenOptions{}));
  struct PinnedFile {
    Handle file;
    std::shared_ptr<Pin::OpenFiles> lease;
  };
  auto owner = std::make_shared<PinnedFile>();
  uint64_t size = 0;
  // Validate against revocation before opening; eviction may then revoke the
  // pin, but cannot unlink until this in-flight open owns its file.
  std::lock_guard retirementLock(retirementMutex);
  std::vector<std::string> retired;
  auto cleanup = scope_guard([&] { unlinkFiles(retired); });
  {
    std::lock_guard lock(mutex);
    expireLocked(retired);
    auto it = pins.find(id);
    if (closed || it == pins.end()) throw SnapshotExpiredError();
    auto descriptor = it->second.files.find(name);
    if (descriptor == it->second.files.end()) {
      throw ApiError(ErrorKind::NOT_FOUND, "file_not_in_snapshot", "file is not in the pinned snapshot");
    }
    size = descriptor->second->size;
    if (cancellation) *cancellation = it->second.cancellation.get_token();
    owner->lease = it->second.openFiles;
  }
  auto file = open({.expectSynced = true, .allowDeferredMissing = true, .size = size});
  if (!file) throw std::runtime_error("pinned snapshot file is missing");
  owner->file = file;
  return Handle(std::move(owner), file.get());
}

std::shared_ptr<InputFile> CommitSnapshotRegistry::openFile(const CommitId& id, std::string_view name, std::stop_token* cancellation) {
  return openPinned(id, name, cancellation, [&](OpenOptions options) { return dir.openFile(name, options); });
}

std::shared_ptr<ReadSource> CommitSnapshotRegistry::openSource(const CommitId& id, std::string_view name,
                                                               std::stop_token* cancellation) {
  return openPinned(id, name, cancellation, [&](OpenOptions options) { return dir.openSource(name, options); });
}

auto CommitSnapshotRegistry::currentFilesLocked() -> const decltype(indexedFiles)& {
  auto published = snapshot();
  if (published != indexed) {
    indexedFiles.clear();
    if (published) for (const auto& file : published->files) indexedFiles.emplace(file.name, &file);
    indexed = std::move(published);
  }
  return indexedFiles;
}

void CommitSnapshotRegistry::requireHeld(const FileDescriptor& descriptor) {
  std::lock_guard lock(mutex);
  const auto& current = currentFilesLocked();
  auto holds = [&](const auto& files) {
    auto it = files.find(descriptor.name);
    return it != files.end() && *it->second == descriptor;
  };
  bool held = !closed && (holds(current) || std::ranges::any_of(pins, [&](const auto& pin) { return holds(pin.second.files); }));
  if (!held) throw ApiError(ErrorKind::NOT_FOUND, "file_not_held", "no current or pinned snapshot holds this file");
}

std::shared_ptr<InputFile> CommitSnapshotRegistry::openFile(const FileDescriptor& descriptor) {
  // Joined with retirement, so a referenced file cannot be unlinked between
  // the check and the open; once open, its bytes outlive an unlink.
  std::lock_guard retirementLock(retirementMutex);
  requireHeld(descriptor);
  auto file = dir.openFile(descriptor.name, {.expectSynced = true, .allowDeferredMissing = true, .size = descriptor.size});
  if (!file) throw std::runtime_error("held snapshot file is missing");
  return file;
}

std::shared_ptr<ChecksumReader> CommitSnapshotRegistry::openChecksum(const FileDescriptor& descriptor, bool direct) {
  std::lock_guard retirementLock(retirementMutex);
  requireHeld(descriptor);
  return dir.openChecksum(descriptor.name, direct);
}

bool CommitSnapshotRegistry::touch(const CommitId& id, bool activity) {
  std::lock_guard lock(mutex);
  auto it = pins.find(id);
  if (closed || it == pins.end()) return false;
  auto time = now();
  if (time - it->second.lastRead >= policy.idleTimeout) return false;
  if (activity) it->second.lastRead = time;
  return true;
}

std::chrono::milliseconds CommitSnapshotRegistry::pinIdleTimeout() {
  std::lock_guard lock(mutex);
  return policy.idleTimeout;
}

void CommitSnapshotRegistry::releaseLocked(const CommitId& id, std::vector<std::string>& retired) {
  auto pin = pins.find(id);
  if (pin == pins.end()) return;
  retired.reserve(retired.size() + pin->second.snapshot->files.size());
  for (const auto& file : pin->second.snapshot->files) {
    auto it = files.find(file.name);
    auto& ref = it->second;
    if (--ref.pins == 0) {
      if (ref.until) continue;
      if (ref.retired) {
        counters.retainedBytes -= ref.size;
        retired.push_back(std::move(files.extract(it).key()));
      } else files.erase(it);
    }
  }
  pin->second.cancellation.request_stop();
  pins.erase(pin);
}

void CommitSnapshotRegistry::enforceBudgetLocked(std::vector<std::string>& retired) {
  while (counters.retainedBytes > policy.retainedBytes && !pins.empty()) {
    auto oldest = std::ranges::min_element(pins, {}, [](const auto& entry) { return entry.second.created; });
    LOG_LIMITED(LOG_WARN, "dropped snapshot pin {} early: retired files held only by pins ({} bytes) exceed "
                "pin-retained-bytes ({}); a follower copying it starts over",
                oldest->first.token(), counters.retainedBytes, policy.retainedBytes);
    releaseLocked(oldest->first, retired);
    counters.budgetDrops++;
  }
}

auto CommitSnapshotRegistry::oldestReclaimableLocked() -> decltype(pins)::iterator {
  auto oldest = pins.end();
  if (closed || counters.retainedBytes == 0) return oldest;
  auto published = snapshot();
  for (auto it = pins.begin(); it != pins.end(); ++it) {
    const auto& pin = it->second;
    if ((published && it->first == published->id) || pin.openFiles.use_count() != 1) continue;
    if (oldest != pins.end() && pin.created >= oldest->second.created) continue;
    for (const auto& file : pin.snapshot->files) {
      auto ref = files.find(file.name);
      if (ref != files.end() && ref->second.retired && !ref->second.until && ref->second.size) {
        oldest = it;
        break;
      }
    }
  }
  return oldest;
}

std::optional<CommitSnapshotRegistry::Clock::time_point> CommitSnapshotRegistry::oldestReclaimablePin() {
  std::lock_guard lock(mutex);
  auto oldest = oldestReclaimableLocked();
  if (oldest == pins.end()) return {};
  return oldest->second.created;
}

bool CommitSnapshotRegistry::reclaimOldestPin() {
  std::vector<std::string> retired;
  {
    std::lock_guard lock(mutex);
    auto oldest = oldestReclaimableLocked();
    if (oldest == pins.end()) return false;
    LOG_LIMITED(LOG_WARN, "dropped snapshot pin {} early to reclaim storage; a follower copying it starts over",
                oldest->first.token());
    releaseLocked(oldest->first, retired);
    counters.budgetDrops++;
  }
  unlink(retired);
  return true;
}

bool CommitSnapshotRegistry::testEvictOldest() {
  std::vector<std::string> retired;
  {
    std::lock_guard lock(mutex);
    if (closed || pins.empty()) return false;
    auto oldest = std::ranges::min_element(pins, {}, [](const auto& entry) { return entry.second.created; });
    releaseLocked(oldest->first, retired);
    counters.budgetDrops++;
  }
  Signal::emit("snapshotPinDropped", this);
  unlink(retired);
  return true;
}

void CommitSnapshotRegistry::expireLocked(std::vector<std::string>& retired) {
  if (closed) return;
  auto time = now();
  if (nextExpiry && *nextExpiry <= time) {
    std::optional<Clock::time_point> earliest;
    for (auto it = files.begin(); it != files.end();) {
      auto& ref = it->second;
      if (!ref.until || *ref.until > time) {
        if (ref.until) earliest = std::min(earliest.value_or(*ref.until), *ref.until);
        ++it;
      } else if (ref.pins) {
        ref.until.reset();
        if (ref.retired) counters.retainedBytes += ref.size;
        ++it;
      } else {
        if (ref.retired) retired.push_back(it->first);
        it = files.erase(it);
      }
    }
    nextExpiry = earliest;
  }
  for (auto it = pins.begin(); it != pins.end();) {
    auto pin = it++;
    if (time - pin->second.lastRead >= policy.idleTimeout) {
      releaseLocked(pin->first, retired);
      counters.idleDrops++;
    }
  }
  if (retention.count()) enforceBudgetLocked(retired);
}

void CommitSnapshotRegistry::expire() {
  std::vector<std::string> retired;
  auto cleanup = scope_guard([&] { unlink(retired); });
  std::lock_guard lock(mutex);
  expireLocked(retired);
}

void CommitSnapshotRegistry::setPolicy(Policy value) {
  if (value.idleTimeout.count() <= 0) throw std::invalid_argument("pin idle timeout must be positive");
  std::vector<std::string> retired;
  auto cleanup = scope_guard([&] { unlink(retired); });
  std::lock_guard lock(mutex);
  policy = value;
  expireLocked(retired);
  enforceBudgetLocked(retired);
}

CommitSnapshotRegistry::Stats CommitSnapshotRegistry::stats(bool expire) {
  std::vector<std::string> retired;
  auto cleanup = scope_guard([&] { unlink(retired); });
  std::lock_guard lock(mutex);
  if (expire) expireLocked(retired);
  auto result = counters;
  result.pins = pins.size();
  return result;
}

void CommitSnapshotRegistry::retire(std::span<const std::string> names) {
  std::vector<std::string> retired;
  retired.reserve(names.size());
  auto cleanup = scope_guard([&] { unlinkRetired(retired); });
  std::lock_guard lock(mutex);
  if (closed) return;
  expireLocked(retired);
  auto published = snapshot();
  for (const auto& name : names) {
    assert(!published || std::ranges::none_of(published->files,
        [&](const auto& file) { return file.name == name; }));
    auto it = files.find(name);
    if (it == files.end()) retired.push_back(name);
    else if (!it->second.retired) {
      it->second.retired = true;
      if (!it->second.until && it->second.pins) counters.retainedBytes += it->second.size;
    }
  }
  enforceBudgetLocked(retired);
}

bool CommitSnapshotRegistry::holds(std::string_view name) {
  std::lock_guard lock(mutex);
  return files.contains(std::string(name));
}

void CommitSnapshotRegistry::testReset() {
  close();
  std::lock_guard lock(mutex);
  closed = false;
  counters = {};
  retirementOwner = std::stop_source();
  readers.testReset();
}

void CommitSnapshotRegistry::unlink(std::span<const std::string> names) noexcept {
  if (names.empty()) return;
  std::lock_guard retirementLock(retirementMutex);
  {
    std::lock_guard lock(mutex);
    if (closed) return;
  }
  unlinkFiles(names);
}

void CommitSnapshotRegistry::unlinkRetired(std::vector<std::string>& retired) noexcept {
  try {
    // Selection and unlinks under one retirementMutex hold: overlapping
    // retirements take turns, each with its own share of the retries.
    std::lock_guard retirementLock(retirementMutex);
    {
      std::lock_guard lock(mutex);
      if (closed) return;
      if (!unlinkFailures.empty()) {
        // Names are never reused, but never unlink one a snapshot holds again.
        const auto& current = currentFilesLocked();
        boost::unordered::erase_if(unlinkFailures, [&](const auto& failure) {
          return files.contains(failure.first) || current.contains(failure.first);
        });
      }
    }
    std::vector<std::string> retries;
    if (!unlinkFailures.empty()) {
      // A recorded name waits its turn, even when a sweep finds it again.
      std::erase_if(retired, [&](const std::string& name) { return unlinkFailures.contains(name); });
      std::vector<std::pair<uint64_t, const std::string*>> order;
      order.reserve(unlinkFailures.size());
      for (const auto& [name, tried] : unlinkFailures) order.emplace_back(tried, &name);
      auto count = std::min(order.size(), kUnlinkRetriesPerRetire);
      std::ranges::partial_sort(order, order.begin() + (ptrdiff_t)count);
      for (size_t i = 0; i < count; i++) retries.push_back(*order[i].second);
    }
    unlinkFiles(retries);
    unlinkFiles(retired);
  } catch (...) {}
}

void CommitSnapshotRegistry::unlinkFiles(std::span<const std::string> names) noexcept {
  for (const auto& name : names) {
    std::exception_ptr failure;
    try {
      dir.retireFile(name, retirementOwner.get_token());  // a missing file is not a failure
    } catch (...) {
      failure = std::current_exception();
    }
    try {
      auto it = unlinkFailures.find(name);
      bool retried = it != unlinkFailures.end();
      if (!failure) {
        if (retried) unlinkFailures.erase(it);
        continue;
      }
      if (retried) it->second = ++unlinkTries;  // to the back of the turn order
      else if (unlinkFailures.size() < kMaxUnlinkRetries) unlinkFailures.emplace(name, ++unlinkTries);
      std::string what = "unknown exception";
      try {
        std::rethrow_exception(failure);
      } catch (const std::exception& e) {
        what = e.what();
      } catch (...) {}
      // Warn once per name; its retries fail on every retirement.
      if (retried) LOG_DEBUG("Snapshot file cleanup failed again for {}: {}", name, what);
      else LOG_WARN("Snapshot file cleanup failed for {}: {}", name, what);
    } catch (...) {}
  }
}

void CommitSnapshotRegistry::close() noexcept {
  readers.close();
  detach();
}

void CommitSnapshotRegistry::detach() noexcept {
  retirementOwner.request_stop();
  {
    std::lock_guard lock(mutex);
    closed = true;
  }
  // Wait out directory access. A release already holding collected names can
  // arrive later, but unlink() will see closed and never touch a reused path.
  std::lock_guard retirementLock(retirementMutex);
  // Move retained-file bookkeeping out without allocating during cleanup.
  decltype(files) retired;
  {
    std::lock_guard lock(mutex);
    for (auto& [id, pin] : pins) pin.cancellation.request_stop();
    pins.clear();
    retired.swap(files);
    historyDeadline.reset();
    nextExpiry.reset();
    counters.retainedBytes = 0;
    // Admitted metadata requests can still hold the collection after close.
    // Keep its immutable current snapshot until the owner is destroyed.
  }
  for (const auto& [name, ref] : retired) {
    if (ref.retired && !ref.until) unlinkFiles({&name, 1});
  }
  unlinkFailures.clear();  // a closed registry retries nothing
}

}
