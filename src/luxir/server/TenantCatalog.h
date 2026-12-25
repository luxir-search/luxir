// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <atomic>
#include <span>
#include "luxir/store/DirectoryFactory.h"
#include "luxir/store/CollectionId.h"
#include "luxir/store/IncarnationState.h"

namespace luxir {

// Engine-owned names and incarnation lifecycles. A factory owns only paths.
class TenantCatalog {
public:
  using Clock = std::chrono::system_clock;
  using Now = std::function<Clock::time_point()>;
  struct Entry {
    std::string id;
    std::optional<std::string> name;
    std::string state;
    std::string node;
    // Absent: never active. Zero: retirement visible, timestamp not yet finalized.
    std::optional<int64_t> retired_ms = {};
  };
  struct State {
    uint64_t rev = 0;
    uint64_t high = 0;
    std::string op; // distinguishes identical competing mutations after an unknown outcome
    std::map<std::string, std::string> nodes;
    std::vector<Entry> entries;
  };
private:
  DirectoryFactory& factory;
  std::string tenant;
  std::string node;
  std::string lifetime;
  std::shared_ptr<std::atomic<bool>> supersededLogged = std::make_shared<std::atomic<bool>>(false);
  std::mutex mutex;
  std::recursive_mutex lifecycle;
  std::shared_ptr<StorageMemory> tenantAccount;
  std::string path;
  Now now;
  // Nonzero means pending. Count observations so a sweep cannot clear a new one.
  std::atomic<uint64_t> pendingRetirements{0};
  struct Snapshot { State state; std::optional<Directory::Publication> publication; };

  Snapshot snapshot();
  State mutate(const std::function<bool(State&)>& mutation);
  State update(const std::function<bool(State&)>& mutation);
  bool hasRetirements(const State& state) const;
  void observe(const State& state);
  static void retiring(Entry& entry);
  bool removalDue(const Entry& entry);
  std::shared_ptr<StorageMemory> account(std::string_view id);
  void requireOwner(const Entry& entry) const;
  void requireLifetime(const State& state, bool diagnose = true);
public:
  TenantCatalog(DirectoryFactory& factory, std::string_view tenant = CollectionId::kDefaultTenant,
                std::string_view node = {}, std::string_view lifetime = {}, Now now = Clock::now);
  static std::string encode(const State& state);
  static State decode(std::string_view bytes);
  using Names = std::map<std::string, std::string>;
  static Names activeNames(const State& state);
  // Ready IDs take their desired names. A lagging name can keep an ID that
  // the desired map has not assigned elsewhere.
  static Names projectNames(const Names& desired, const Names& current,
                            const std::function<bool(const std::string&)>& ready);
  static void initialize(DirectoryFactory& factory, bool writable, std::string_view reservation = {});
  static std::vector<CollectionId> collections(DirectoryFactory& factory);
  static void recover(DirectoryFactory& factory, bool follower, std::string_view node, std::string_view lifetime);
  static std::vector<std::string> tenants(DirectoryFactory& factory);
  static bool empty(DirectoryFactory& factory);
  static uint64_t incarnationNumber(std::string_view id);

  std::unique_lock<std::recursive_mutex> transition() { return std::unique_lock(lifecycle); }
  // Background sweeps skip a tenant whose lifecycle change is still running.
  std::unique_lock<std::recursive_mutex> tryTransition() { return std::unique_lock(lifecycle, std::try_to_lock); }
  State read();
  std::pair<State, Directory::PublicationVersion> readVersioned();
  // On whole-object stores an exact probe confirms a stable CATALOG without fetching its body again.
  std::optional<State> rereadIfChanged(const Directory::PublicationVersion& version);
  bool hasPendingRetirements() const { return pendingRetirements.load(std::memory_order_relaxed) != 0; }
  void recover(bool follower);
  void adopt();
  bool assign(std::string_view id, std::string_view expectedNode, std::string_view node);
  std::optional<Entry> find(std::string_view name);
  std::optional<Entry> findForWriter(std::string_view name);
  Entry owned(std::string_view id);
  // Read STATE before confirming the entry, then claim only that version.
  IncarnationState claim(std::string_view name, std::string_view id, std::string_view state);
  // Captures a directory view, so a retained writer does not borrow this catalog.
  std::function<void()> supersededLogger(std::string id);
  uint64_t rename(std::string_view from, std::string_view to);
  uint64_t swap(std::string_view a, std::string_view b);
  // Installs ready bindings and reserves desired incarnations still being staged.
  uint64_t apply(const std::map<std::string, std::string>& names,
                 const std::map<std::string, std::string>& desired);
  std::optional<std::string> current(std::string_view name);
  std::vector<std::string> incarnations(std::string_view name);
  // A supplied source id resumes a follower candidate or its active incarnation.
  std::string reserve(std::string_view name, std::string_view sourceId = {}, bool exclusive = false);
  void activate(std::string_view name, std::string_view id, std::string_view replacing = {});
  // Selects reserved incarnations of free names, by name, in one update.
  void activate(std::span<const std::pair<std::string, std::string>> names);
  void retire(std::string_view name, std::string_view id = {});
  void remove(std::string_view name);
  void removeIncarnation(std::string_view id);
  void expire(const std::function<bool(const Entry&)>& canRemove = {});
  void cleanup(bool follower);
  std::shared_ptr<Directory> directory(std::string_view id, bool writer = false);
  uint64_t bytes(std::string_view id);
};

} // namespace luxir
