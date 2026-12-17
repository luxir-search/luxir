// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectStore.h"
#include "luxir/store/DirectoryFactory.h"

namespace luxir {

enum class ObjectAccess { READ_ONLY, PUBLISH };

class ObjectDirectory final : public Directory {
  std::shared_ptr<ObjectStore> store;
  std::string prefix;  // Full directory prefix, with a trailing slash when nonempty.
  ReadIdentity identity;  // Backend and store namespace shared by the directory's files.
  uint64_t maxWholeBytes;
  ObjectAccess access;  // Controls publication only.
  std::stop_token stop; // Lifetime cancellation for this object client view.

  friend class ObjectDirFactory;
  std::string key(std::string_view name) const;
  [[noreturn]] static void reject();
public:
  ObjectDirectory(std::shared_ptr<ObjectStore> store, std::string prefix, ReadIdentity identity, uint64_t maxWholeBytes,
                  ObjectAccess access = ObjectAccess::READ_ONLY, std::stop_token stop = {});

  Capabilities capabilities() const override { return REMOTE | WHOLE_GET; }
  void listFiles(std::vector<FileInfo>& target) override;
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override;
  std::optional<Publication> readPublished(std::string_view name) override;
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override;

  std::unique_ptr<File> createFile(std::string_view) override { reject(); }
  bool deleteFile(std::string_view) override { reject(); }
  void deletePrefix(std::string_view) override { reject(); }
  void deleteDurably(std::span<const std::string>) override { reject(); }
  void finishFile(File&) override { reject(); }
  std::optional<PublicationVersion> publishFile(std::string_view, std::span<const std::byte>,
                                                PublishCondition) override;
  void sync(std::span<const std::string>) override;
  void clear() override { reject(); }
  void linkFile(Directory&, std::string_view) override { reject(); }
};

class ObjectDirFactory final : public DirectoryFactory {
  std::shared_ptr<ObjectStore> store;
  std::string prefix;  // Root prefix, with a trailing slash when nonempty.
  ReadIdentity identity;
  uint64_t maxWholeBytes;
  ObjectAccess access;  // Controls publication only.
  std::stop_token stop; // Lifetime cancellation for this object client view.

  std::string directoryPrefix(StorageRoot root, std::string_view path) const;
public:
  ObjectDirFactory(std::shared_ptr<ObjectStore> store, std::string backend, std::string nameSpace,
                   std::string prefix = {}, uint64_t maxWholeBytes = 64ULL << 20,
                   ObjectAccess access = ObjectAccess::READ_ONLY, std::stop_token stop = {});
  bool sharedReads() override { return true; }
  std::string describe() const override { return identity.backend + "(" + identity.nameSpace + "/" + prefix + ")"; }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override;
  std::vector<Child> children(StorageRoot root, std::string_view path) override;
  std::string objectKey(std::string_view path, std::string_view name) const;
  void removeTree(StorageRoot, std::string_view) override { throw ReadOnlyError("object store is read-only"); }
};

} // namespace luxir
