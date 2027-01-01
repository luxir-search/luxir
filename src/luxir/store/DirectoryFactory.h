// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include <chrono>
#include <mutex>
#include "Directory.h"
#include "FileLock.h"
#include "SnapshotFreshness.h"
#include "FSDirectory.h"

namespace luxir {

enum class StorageRoot { AUTHORITATIVE, NODE_PRIVATE };
struct DirectoryViewOptions {
  std::shared_ptr<StorageMemory> account;
  bool writer = false; // Give a new claim its own write cancellation.
};

class DirectoryFactory {
public:
  // Resolved once on the configured store, shared by catalogs and snapshots.
  std::chrono::milliseconds retention{};
  SnapshotFreshnessPolicy freshness;
  // Layers preserve the backend policy; a read-only local filesystem is still local.
  virtual bool sharedReads() { auto* wrapped = inner(); return wrapped && wrapped->sharedReads(); }
  using ViewOptions = DirectoryViewOptions;
  struct Child { std::string name; bool directory; };
  virtual ~DirectoryFactory() = default;
  // True only when this process owns the whole authoritative store.
  virtual bool exclusive() const { return false; }
  // Opening a view creates no namespace entries. Paths are relative to the root.
  virtual std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) = 0;
  virtual std::vector<Child> children(StorageRoot root, std::string_view path) = 0;
  // Removes a subtree durably. False means retirement must retry later.
  virtual bool removeTree(StorageRoot root, std::string_view path) = 0;
  virtual std::shared_ptr<StorageMemory> memory() { return {}; }
  virtual std::string describe() const = 0;
  // Local path for disk statistics, or empty for a backend without one.
  virtual std::string diskPath() const { return {}; }
  // The wrapped factory, or null for a backend. find<T>() walks the stack, so a
  // plugin reaches its own factory (and state kept there) through the core wrappers.
  virtual DirectoryFactory* inner() { return nullptr; }
  template <class T> T* find() {
    for (auto* factory = this; factory; factory = factory->inner()) {
      if (auto* found = dynamic_cast<T*>(factory)) return found;
    }
    return nullptr;
  }
  uint64_t storageBytes() { auto account = memory(); return account ? account->bytes() : 0; }

  static std::string checkedPath(StorageRoot root, std::string_view path) {
    if (path.find_first_of("\\\0", 0, 2) != std::string_view::npos) throw std::invalid_argument("invalid storage path");
    size_t start = 0;
    while (start < path.size()) {
      auto end = path.find('/', start);
      if (end == std::string_view::npos) end = path.size();
      auto part = path.substr(start, end - start);
      if (part.empty() || part == "." || part == ".." || (start == 0 && root == StorageRoot::AUTHORITATIVE && part == "node")) {
        throw std::invalid_argument("invalid storage path: " + std::string(path));
      }
      start = end + 1;
    }
    if (!path.empty() && path.back() == '/') throw std::invalid_argument("invalid storage path");
    return std::string(path);
  }
};

class RAMDirFactory : public DirectoryFactory {
  std::mutex mutex;
  std::map<std::pair<StorageRoot, std::string>, std::shared_ptr<RAMDir>> views;
  std::shared_ptr<StorageMemory> account;
  std::string sourceNamespace = newUuid();  // Distinguishes independent in-memory backends.
public:
  explicit RAMDirFactory(uint64_t limit = 0, std::function<bool()> reclaim = {})
      : account(std::make_shared<StorageMemory>(limit, nullptr, std::move(reclaim))) {}
  std::string describe() const override { return "ram"; }
  bool exclusive() const override { return true; }
  std::shared_ptr<StorageMemory> memory() override { return account; }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    auto key = std::pair(root, checkedPath(root, path));
    std::lock_guard lock(mutex);
    auto& dir = views[key];
    if (!dir) {
      ReadIdentity identity{"ram", sourceNamespace + (root == StorageRoot::AUTHORITATIVE ? "/store" : "/node"), key.second, ""};
      dir = std::make_shared<RAMDir>(options.account ? std::move(options.account) : account, std::move(identity));
    }
    return dir;
  }
  std::vector<Child> children(StorageRoot root, std::string_view path) override {
    auto key = checkedPath(root, path);
    auto prefix = key.empty() ? key : key + '/';
    std::lock_guard lock(mutex);
    std::map<std::string, bool> found;
    for (const auto& [view, dir] : views) {
      if (view.first != root || !dir->exists()) continue;
      if (view.second == key) {
        std::vector<Directory::FileInfo> files;
        dir->listFiles(files);
        for (const auto& file : files) found.emplace(file.name, false);
      } else if (view.second.starts_with(prefix)) {
        auto rest = std::string_view(view.second).substr(prefix.size());
        found[std::string(rest.substr(0, rest.find('/')))] = true;
      }
    }
    std::vector<Child> result;
    for (const auto& [name, directory] : found) result.push_back({name, directory});
    return result;
  }
  bool removeTree(StorageRoot root, std::string_view path) override {
    auto key = checkedPath(root, path);
    if (key.empty()) throw std::invalid_argument("cannot remove a storage root");
    std::lock_guard lock(mutex);
    std::erase_if(views, [&](const auto& view) {
      if (view.first.first != root || (view.first.second != key && !view.first.second.starts_with(key + '/'))) return false;
      view.second->clear();
      return true;
    });
    return true;
  }
};

// Both modes share the authoritative root; each shared node owns node/<id>/.
// An unowned open creates nothing and takes no lock. ReadOnlyDirFactory rejects writes.
class FSDirFactory : public DirectoryFactory {
public:
  enum class Mode { EXCLUSIVE, SHARED };
private:
  std::filesystem::path basePath;
  std::filesystem::path privatePath;
  std::filesystem::path publishTemps;
  std::optional<FileLock> lock;
  std::optional<FileLock> nodeLock;
  bool unowned;
  Mode mode;
  std::mutex mutex;
  std::map<std::filesystem::path, std::shared_ptr<FSDirectory::ParentSync>> parentSync;
  std::shared_ptr<FSReadContext> reads = std::make_shared<FSReadContext>();

  std::shared_ptr<FSDirectory::ParentSync> parentsOf(const std::filesystem::path& path) {
    std::lock_guard guard(mutex);
    auto& state = parentSync[path];
    if (!state) state = std::make_shared<FSDirectory::ParentSync>();
    return state;
  }

  std::filesystem::path rootPath(StorageRoot root) const {
    return root == StorageRoot::AUTHORITATIVE ? basePath : privatePath;
  }
  std::filesystem::path pathOf(StorageRoot root, std::string_view relative) const {
    auto base = rootPath(root);
    auto key = checkedPath(root, relative);
    auto path = key.empty() ? base : base / key;
    auto within = std::filesystem::weakly_canonical(path).lexically_relative(base);
    if (within.empty() || *within.begin() == ".."
        || (root == StorageRoot::AUTHORITATIVE && *within.begin() == "node")) {
      throw std::invalid_argument("storage path escapes its root");
    }
    return path; // removeTree must unlink a final symlink, not remove its target.
  }
public:
  explicit FSDirFactory(std::filesystem::path path, bool unowned = false, Mode mode = Mode::EXCLUSIVE,
                        std::string_view node = {})
      : basePath(std::filesystem::weakly_canonical(std::filesystem::absolute(path))),
        privatePath(basePath / "node"), unowned(unowned), mode(mode) {
    if (mode == Mode::SHARED) {
      checkedPath(StorageRoot::NODE_PRIVATE, node);
      if (node.empty() || node.find('/') != std::string_view::npos || node == "write.lock" || node == "tmp"
          || node == "replication.json" || node == "inflight" || node == "crash.txt"
          || node == FSDirectory::kPublicationLock) {
        throw std::invalid_argument("invalid or reserved shared_fs node id: " + std::string(node));
      }
      privatePath /= node;
    }
    publishTemps = privatePath / "tmp";
    if (unowned) {
      if (!std::filesystem::is_directory(basePath)) throw ReadOnlyError("data directory does not exist: " + basePath.string());
    } else {
      if (std::filesystem::is_symlink(basePath / "node")) throw std::invalid_argument("node-private root must not be a symlink");
      FSDirectory(basePath / "node", {}, parentsOf(basePath / "node")).sync({});
      lock.emplace(basePath / "node/write.lock", mode == Mode::SHARED ? FileLock::Mode::SHARED : FileLock::Mode::EXCLUSIVE);
      if (mode == Mode::SHARED) {
        if (std::filesystem::is_symlink(privatePath)) throw std::invalid_argument("node-private root must not be a symlink");
        FSDirectory(privatePath, basePath, parentsOf(privatePath)).sync({});
        nodeLock.emplace(privatePath / "write.lock");
      }
    }
    if (mode == Mode::SHARED && std::filesystem::exists(privatePath / "replication.json")) {
      throw std::invalid_argument("shared_fs refuses a follower private root containing replication.json: " + privatePath.string());
    }
    if (!unowned) {
      if (std::filesystem::is_symlink(publishTemps)) throw std::invalid_argument("publication temp directory must not be a symlink");
      std::filesystem::create_directories(publishTemps);
      // Unfinished data files are written here: keep them private to this node's user.
      std::filesystem::permissions(publishTemps, std::filesystem::perms::owner_all);
      for (const auto& entry : std::filesystem::directory_iterator(publishTemps)) std::filesystem::remove_all(entry.path());
      FSDirectory(publishTemps, basePath, parentsOf(publishTemps)).sync({});
    }
  }
  std::string describe() const override { return (mode == Mode::SHARED ? "shared_fs:" : "fs:") + basePath.string(); }
  bool exclusive() const override { return mode == Mode::EXCLUSIVE && lock.has_value(); }
  bool sharedReads() override { return mode == Mode::SHARED; }
  std::string diskPath() const override { return basePath.string(); }
  // Threads of the positional read pool, before the first source is opened.
  void setReadThreads(uint32_t count) { reads->setThreads(count); }
  // This node's private root, or empty when the factory does not own it.
  std::string nodePrivatePath() const { return unowned ? std::string() : privatePath.string(); }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view relative, ViewOptions options = {}) override {
    auto path = pathOf(root, relative);
    ReadIdentity identity{mode == Mode::SHARED ? "shared_fs" : "fs", rootPath(root).string(), checkedPath(root, relative), ""};
    return std::make_shared<FSDirectory>(path, basePath, parentsOf(path), publishTemps, reads, std::move(identity));
  }
  std::vector<Child> children(StorageRoot root, std::string_view relative) override {
    auto path = pathOf(root, relative);
    if (!std::filesystem::exists(path)) return {};
    std::vector<Child> result;
    for (const auto& entry : std::filesystem::directory_iterator(path)) {
      auto name = entry.path().filename().string();
      if (name == FSDirectory::kPublicationLock || (relative.empty()
          && ((root == StorageRoot::AUTHORITATIVE && name == "node") || (root == StorageRoot::NODE_PRIVATE && name == "tmp")))) continue;
      result.push_back({name, entry.symlink_status().type() == std::filesystem::file_type::directory});
    }
    std::ranges::sort(result, {}, &Child::name);
    return result;
  }
  bool removeTree(StorageRoot root, std::string_view relative) override {
    if (relative.empty()) throw std::invalid_argument("cannot remove a storage root");
    auto path = pathOf(root, relative);
    std::vector<std::shared_ptr<FSDirectory::ParentSync>> forgotten;
    {
      std::lock_guard guard(mutex);
      auto removed = [&](const auto& item) { return item == path || item.string().starts_with(path.string() + '/'); };
      std::erase_if(parentSync, [&](const auto& entry) {
        if (!removed(entry.first)) return false;
        forgotten.push_back(entry.second);
        return true;
      });
    }
    // Invalidate before removal, including views still held if removal fails.
    for (const auto& state : forgotten) {
      std::lock_guard guard(state->mutex);
      state->durable = false;
    }
    std::filesystem::remove_all(path);
    // An interrupted removal still needs its surviving ancestor synced.
    auto parent = path.parent_path();
    while (!std::filesystem::is_directory(parent)) parent = parent.parent_path();
    FSDirectory(parent).sync({});
    return true;
  }
};

} // namespace luxir
