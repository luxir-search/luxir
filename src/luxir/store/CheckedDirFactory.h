// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <boost/unordered/unordered_flat_set.hpp>
#include "DelegatingDirectory.h"
#include "luxir/util/Signal.h"

namespace luxir {

enum class CheckedDirMode {
  WARN,  // Log a warning (suitable for production)
  THROW  // Throw an exception (suitable for tests)
};

/// Directory wrapper that validates fsync correctness and optionally logs operations.
/// Tracks files that have been finished via finishFile() but not yet synced via sync().
/// When openFile() is called with expectSynced set on such a file, it reports the
/// gap - either as a log warning (production) or an exception (tests).
///
/// Files that already existed in the directory before this wrapper was created
/// (e.g. from a previous session) are assumed to have been properly synced.
class CheckedDirectory : public Directory {
  std::shared_ptr<Directory> delegate;
  CheckedDirMode mode_;
  bool verbose_;

  struct Writes {
    // Shared by all checked views of one namespace, including successive claims.
    boost::unordered_flat_set<std::string> unsynced;
    std::mutex mutex;
  };
  std::shared_ptr<Writes> writes;

  void forgetPrefix(std::string_view prefix) {
    std::lock_guard lock(writes->mutex);
    boost::unordered::erase_if(writes->unsynced, [&](const auto& name) { return name.starts_with(prefix); });
  }

  void reportUnsynced(std::string_view operation, const std::string& name) {
    std::string msg = "CheckedDirectory: " + std::string(operation) + " of unsynced file: " + name;
    if (mode_ == CheckedDirMode::THROW) {
      throw std::runtime_error(msg);
    } else {
      LOG_WARN("{}", msg);
    }
  }

  void checkOpen(std::string_view name, OpenOptions options, std::string_view operation) {
    if (options.expectSynced) {
      std::lock_guard lock(writes->mutex);
      auto it = writes->unsynced.find(std::string(name));
      if (it != writes->unsynced.end()) {
        reportUnsynced(std::string("expectSynced ") + std::string(operation), *it);
      }
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: {}({}, expectSynced={})", operation, name, options.expectSynced);
  }

public:
  CheckedDirectory(std::shared_ptr<Directory> inner, CheckedDirMode mode, bool verbose = false)
      : Directory(inner->privateTemps), delegate(std::move(inner)), mode_(mode), verbose_(verbose),
        writes(std::make_shared<Writes>()) {}

  std::shared_ptr<CheckedDirectory> checkedClaim(std::shared_ptr<Directory> inner) const {
    auto claim = std::make_shared<CheckedDirectory>(std::move(inner), mode_, verbose_);
    claim->writes = writes;
    return claim;
  }

  void listFiles(std::vector<FileInfo>& target) override { delegate->listFiles(target); }
  void listPrefix(std::string_view namePrefix, std::vector<FileInfo>& target) override {
    delegate->listPrefix(namePrefix, target);
  }
  Directory& underlying() override { return delegate->underlying(); }
  Capabilities capabilities() const override { return delegate->capabilities(); }
  std::optional<uint64_t> availableBytes() const override { return delegate->availableBytes(); }
  uint64_t preferredMergeOutputFiles() const override { return delegate->preferredMergeOutputFiles(); }
  std::chrono::milliseconds uploadMaxAge() const override { return delegate->uploadMaxAge(); }
  void watchUploadFailures(std::function<void()> wake) override { delegate->watchUploadFailures(std::move(wake)); }
  ManifestRecovery manifestRecovery() const override { return delegate->manifestRecovery(); }
  void abandonFile(const std::string& name) override {
    delegate->abandonFile(name);
    std::lock_guard lock(writes->mutex);
    writes->unsynced.erase(name);
  }
  void abandonPrefix(std::string_view prefix) override {
    delegate->abandonPrefix(prefix);
    forgetPrefix(prefix);
  }
  void stopWrites() noexcept override { delegate->stopWrites(); }
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override {
    return delegate->openChecksum(name, direct);
  }

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    checkOpen(name, options, "openFile");
    return delegate->openFile(name, options);
  }

  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    checkOpen(name, options, "openSource");
    return delegate->openSource(name, options);
  }

  // Readers share an open segment rather than reopening it, so most reads
  // never reach openFile(expectSynced): publication checks every file.
  void expectSynced(std::span<const FileDescriptor> files) override {
    std::lock_guard lock(writes->mutex);
    for (const auto& file : files) {
      if (writes->unsynced.contains(file.name)) reportUnsynced("publication", file.name);
    }
  }


  std::unique_ptr<File> createFile(std::string_view name) override {
    // A non-null test listener result injects a file creation failure.
    if (Signal::emit("checkedCreateFile", this, &name)) return nullptr;
    if (verbose_) LOG_DEBUG("CheckedDirectory: createFile({})", name);
    return delegate->createFile(name);
  }

  std::unique_ptr<File> createFile(
      std::string_view name, FileCreateOptions options) override {
    if (Signal::emit("checkedCreateFile", this, &name)) return nullptr;
    if (verbose_) LOG_DEBUG("CheckedDirectory: createFile({})", name);
    return delegate->createFile(name, std::move(options));
  }

  bool deleteFile(std::string_view name) override {
    {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.erase(std::string(name));
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: deleteFile({})", name);
    return delegate->deleteFile(name);
  }

  void retireFile(std::string_view name, std::stop_token owner) override {
    {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.erase(std::string(name));
    }
    delegate->retireFile(name, owner);
  }

  void deletePrefix(std::string_view prefix) override {
    forgetPrefix(prefix);
    if (verbose_) LOG_DEBUG("CheckedDirectory: deletePrefix({})", prefix);
    delegate->deletePrefix(prefix);
  }

  void finishFile(File& file) override {
    delegate->finishFile(file);
    {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.insert(std::string(file.name()));
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: finishFile({}) size={}", file.name(), file.size());
  }

  std::optional<PublicationVersion> publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) override {
    std::optional<PublicationVersion> applied;
    try { applied = delegate->publishFile(name, bytes, condition); }
    catch (const PublicationNotApplied&) { throw; }
    catch (...) {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.insert(std::string(name)); // installation may have preceded the failure
      throw;
    }
    if (applied) {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.erase(std::string(name));
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: publishFile({}, applied={})", name, applied.has_value());
    return applied;
  }
  std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept override {
    return delegate->publicationRetryDelay(rounds);
  }

  std::optional<Publication> readPublished(std::string_view name) override { return delegate->readPublished(name); }

  void deleteDurably(std::span<const std::string> names) override {
    delegate->deleteDurably(names);
    std::lock_guard lock(writes->mutex);
    for (const auto& name : names) writes->unsynced.erase(name);
  }

  void sync(std::span<const std::string> filenames) override {
    delegate->sync(filenames);
    {
      std::lock_guard lock(writes->mutex);
      for (auto& name : filenames) {
        writes->unsynced.erase(name);
      }
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: sync({} files)", filenames.size());
  }

  void clear() override {
    {
      std::lock_guard lock(writes->mutex);
      writes->unsynced.clear();
    }
    if (verbose_) LOG_DEBUG("CheckedDirectory: clear()");
    delegate->clear();
  }

  void linkFile(Directory& source, std::string_view name) override {
    source.openFile(name, {.expectSynced = true});
    delegate->linkFile(source, name);
  }
};


/// Factory wrapper that creates CheckedDirectory instances around another factory's directories.
class CheckedDirFactory : public DelegatingDirFactory {
  CheckedDirMode mode_;
  bool verbose_;
  std::mutex mu_;
  // Reopening must not forget unsynced files until the namespace is removed.
  std::map<std::pair<StorageRoot, std::string>, std::shared_ptr<CheckedDirectory>> opened_;
public:
  CheckedDirFactory(std::unique_ptr<DirectoryFactory> inner, CheckedDirMode mode, bool verbose = false)
      : DelegatingDirFactory(std::move(inner)), mode_(mode), verbose_(verbose) {}
  std::string describe() const override { return "checked(" + delegate->describe() + ")"; }
  bool exclusive() const override { return delegate->exclusive(); }
  DirectoryFactory* inner() override { return delegate.get(); }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    auto key = std::pair(root, checkedPath(root, path));
    bool writer = options.writer;
    auto dir = delegate->directory(root, path, std::move(options));
    std::lock_guard lock(mu_);
    auto& checked = opened_[key];
    if (!checked) checked = std::make_shared<CheckedDirectory>(dir, mode_, verbose_);
    return writer ? checked->checkedClaim(std::move(dir)) : checked;
  }
  bool removeTree(StorageRoot root, std::string_view path) override {
    if (!delegate->removeTree(root, path)) return false;
    std::lock_guard lock(mu_);
    std::erase_if(opened_, [&](const auto& entry) {
      return entry.first.first == root && (entry.first.second == path || entry.first.second.starts_with(std::string(path) + '/'));
    });
    return true;
  }

};

} // namespace luxir
