// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "DirectoryFactory.h"

namespace luxir {

/// A Directory that forwards every virtual to another one. Plugin layers
/// derive from it and override only what they change.
///
/// Core wrappers that refuse or track mutations implement the bare interface;
/// layers derive from the delegating bases. New virtuals must not silently
/// bypass the core wrappers' checks.
class DelegatingDirectory : public Directory {
protected:
  std::shared_ptr<Directory> delegate;
  // A scoped view can borrow a directory owned by its caller.
  explicit DelegatingDirectory(Directory& inner) : Directory(inner.privateTemps), delegate(std::shared_ptr<Directory>(), &inner) {}

public:
  explicit DelegatingDirectory(std::shared_ptr<Directory> inner) : Directory(inner->privateTemps), delegate(std::move(inner)) {}

  void listFiles(std::vector<FileInfo>& target) override { delegate->listFiles(target); }
  void listPrefix(std::string_view namePrefix, std::vector<FileInfo>& target) override {
    delegate->listPrefix(namePrefix, target);
  }
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    return delegate->openFile(name, options);
  }
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    return delegate->openSource(name, options);
  }
  void expectSynced(std::span<const FileDescriptor> files) override { delegate->expectSynced(files); }
  std::unique_ptr<File> createFile(std::string_view name) override { return delegate->createFile(name); }
  std::unique_ptr<File> createFile(std::string_view name, FileCreateOptions options) override {
    return delegate->createFile(name, std::move(options));
  }
  bool deleteFile(std::string_view name) override { return delegate->deleteFile(name); }
  void retireFile(std::string_view name, std::stop_token owner) override { delegate->retireFile(name, owner); }
  void deletePrefix(std::string_view prefix) override { delegate->deletePrefix(prefix); }
  void finishFile(File& file) override { delegate->finishFile(file); }
  void stopWrites() noexcept override { delegate->stopWrites(); }
  std::optional<PublicationVersion> publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) override {
    return delegate->publishFile(name, bytes, condition);
  }
  std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept override {
    return delegate->publicationRetryDelay(rounds);
  }
  std::optional<Publication> readPublished(std::string_view name) override { return delegate->readPublished(name); }
  void deleteDurably(std::span<const std::string> names) override { delegate->deleteDurably(names); }
  void sync(std::span<const std::string> filenames) override { delegate->sync(filenames); }
  void clear() override { delegate->clear(); }
  Directory& underlying() override { return delegate->underlying(); }
  void linkFile(Directory& source, std::string_view name) override { delegate->linkFile(source, name); }
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override {
    return delegate->openChecksum(name, direct);
  }
  Capabilities capabilities() const override { return delegate->capabilities(); }
  std::optional<uint64_t> availableBytes() const override { return delegate->availableBytes(); }
  uint64_t preferredMergeOutputFiles() const override { return delegate->preferredMergeOutputFiles(); }
  std::chrono::milliseconds uploadMaxAge() const override { return delegate->uploadMaxAge(); }
  void watchUploadFailures(std::function<void()> wake) override { delegate->watchUploadFailures(std::move(wake)); }
  ManifestRecovery manifestRecovery() const override { return delegate->manifestRecovery(); }
  void abandonFile(const std::string& name) override { delegate->abandonFile(name); }
  void abandonPrefix(std::string_view prefix) override { delegate->abandonPrefix(prefix); }
};


/// A DirectoryFactory that forwards virtuals except exclusive(). Layer
/// factories derive from it, override what they change (usually directory(),
/// to wrap the views they hand out) and inherit the rest. Forward exclusive()
/// explicitly only when the layer preserves ownership of the whole store.
class DelegatingDirFactory : public DirectoryFactory {
protected:
  std::unique_ptr<DirectoryFactory> delegate;

public:
  explicit DelegatingDirFactory(std::unique_ptr<DirectoryFactory> inner) : delegate(std::move(inner)) {}

  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override {
    return delegate->directory(root, path, std::move(options));
  }
  std::vector<Child> children(StorageRoot root, std::string_view path) override { return delegate->children(root, path); }
  bool removeTree(StorageRoot root, std::string_view path) override { return delegate->removeTree(root, path); }
  std::shared_ptr<StorageMemory> memory() override { return delegate->memory(); }
  std::string describe() const override { return delegate->describe(); }
  std::string diskPath() const override { return delegate->diskPath(); }
  DirectoryFactory* inner() override { return delegate.get(); }
};

} // namespace luxir
