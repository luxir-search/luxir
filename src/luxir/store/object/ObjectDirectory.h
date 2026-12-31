// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectRetirement.h"
#include "ObjectStore.h"
#include "luxir/store/DirectoryFactory.h"

namespace luxir {

enum class ObjectAccess { READ_ONLY, PUBLISH, WRITE };
struct ObjectReservationConflict : std::runtime_error { using std::runtime_error::runtime_error; };
struct ObjectFileWrites;

constexpr uint64_t defaultObjectMergeTailBytes = 128ULL << 20;
constexpr std::chrono::milliseconds defaultObjectUploadMaxAge = std::chrono::minutes(15);

class ObjectDirectory final : public Directory {
  std::shared_ptr<ObjectStore> store;
  std::string prefix;  // Full directory prefix, with a trailing slash when nonempty.
  ReadIdentity identity;  // Backend and store namespace shared by the directory's files.
  uint64_t maxWholeBytes;
  ObjectAccess access;
  std::shared_ptr<ObjectRetirement> retirement;
  std::stop_token stop; // Lifetime cancellation for this object client view.
  std::shared_ptr<ObjectFileWrites> fileWrites; // Cancellation is scoped to this writer claim.
  uint64_t mergeTailAllowance;
  std::chrono::milliseconds uploadAge;

  friend class ObjectDirFactory;
  std::string key(std::string_view name) const;
  [[noreturn]] static void reject();
  void requireWriter() const;
public:
  ObjectDirectory(std::shared_ptr<ObjectStore> store, std::string prefix, ReadIdentity identity, uint64_t maxWholeBytes,
                  ObjectAccess access = ObjectAccess::READ_ONLY, std::stop_token stop = {},
                  std::shared_ptr<ObjectRetirement> retirement = {}, std::filesystem::path temps = {},
                  uint64_t mergeTailAllowance = defaultObjectMergeTailBytes,
                  std::chrono::milliseconds uploadAge = defaultObjectUploadMaxAge);

  Capabilities capabilities() const override {
    return REMOTE | WHOLE_GET | (access == ObjectAccess::WRITE ? DURABLE_SYNC | STREAMING_OUTPUT : 0);
  }
  uint64_t preferredMergeOutputFiles() const override;
  std::chrono::milliseconds uploadMaxAge() const override { return fileWrites ? uploadAge : std::chrono::milliseconds(0); }
  void watchUploadFailures(std::function<void()> wake) override;
  ManifestRecovery manifestRecovery() const override { return ManifestRecovery::TIP_ONLY; }
  // A late PUT can still create an abandoned name. The next claim sweeps older epochs.
  void abandonFile(const std::string&) override;
  void abandonPrefix(std::string_view) override;
  void listFiles(std::vector<FileInfo>& target) override;
  void listPrefix(std::string_view namePrefix, std::vector<FileInfo>& target) override;
  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override;
  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override;
  std::optional<Publication> readPublished(std::string_view name) override;
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override;

  std::unique_ptr<File> createFile(std::string_view name) override;
  std::unique_ptr<File> createFile(std::string_view name, FileCreateOptions options) override;
  bool deleteFile(std::string_view name) override;
  void retireFile(std::string_view name, std::stop_token owner) override;
  void deletePrefix(std::string_view prefix) override;
  void deleteDurably(std::span<const std::string> names) override;
  void finishFile(File& file) override;
  void stopWrites() noexcept override;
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
  ObjectAccess access;
  std::unique_ptr<FSDirFactory> privateStore; // Writes only the node-private root.
  std::filesystem::path temps;
  std::shared_ptr<ObjectRetirement> retirement;
  std::stop_token stop; // Lifetime cancellation for this object client view.
  uint64_t mergeTailAllowance;
  uint64_t mergeStageAllowance;
  std::chrono::milliseconds uploadAge;

  std::string directoryPrefix(StorageRoot root, std::string_view path) const;
public:
  static constexpr uint64_t defaultMaxWholeBytes = 64ULL << 20;

  ObjectDirFactory(std::shared_ptr<ObjectStore> store, std::string backend, std::string nameSpace,
                   std::string prefix = {}, uint64_t maxWholeBytes = defaultMaxWholeBytes,
                   ObjectAccess access = ObjectAccess::READ_ONLY, std::stop_token stop = {},
                   std::filesystem::path privateRoot = {}, uint64_t mergeTailAllowance = defaultObjectMergeTailBytes,
                   std::chrono::milliseconds uploadAge = defaultObjectUploadMaxAge, uint64_t mergeStageAllowance = 0);
  uint64_t mergeStageBytes() const { return mergeStageAllowance; }
  static constexpr std::string_view writerReservation = "BUCKET_OWNER";
  bool writesIndex() const { return access == ObjectAccess::WRITE; }
  void reservePrefix(std::string_view owner);
  ObjectRetirement::Stats retirementStats() const;
  void proveWriterConditions();
  ObjectStore& transport() const { return *store; }
  bool sharedReads() override { return true; }
  std::string describe() const override { return identity.backend + "(" + identity.nameSpace + "/" + prefix + ")"; }
  std::shared_ptr<Directory> directory(StorageRoot root, std::string_view path, ViewOptions options = {}) override;
  std::vector<Child> children(StorageRoot root, std::string_view path) override;
  std::string objectKey(std::string_view path, std::string_view name) const;
  bool removeTree(StorageRoot root, std::string_view path) override;
};

} // namespace luxir
