// Copyright 2020-2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <map>
#include "FileVerifier.h"

namespace luxir {

// After run() succeeds, opens checked files through the verified handles.
// Only the preparation borrows this view and its verification; the resulting
// readers retain InputFiles, which outlive both. Unchecked names use delegate.
class VerifiedDirectory : public Directory {
  Directory& delegate;
  std::map<std::string_view, const FileVerification::Item*, std::less<>> held;
public:
  VerifiedDirectory(Directory& delegate, const FileVerification& verification) : Directory(delegate.privateTemps), delegate(delegate) {
    for (const auto& item : verification.items) held.emplace(item.file.name, &item);
  }

  std::shared_ptr<InputFile> openFile(std::string_view name, OpenOptions options = {}) override {
    auto it = held.find(name);
    if (it == held.end()) return delegate.openFile(name, options);
    const auto& item = *it->second;
    if (options.expectSynced) delegate.expectSynced(std::span(&item.file, 1));
    return item.reader->map();
  }

  std::shared_ptr<ReadSource> openSource(std::string_view name, OpenOptions options = {}) override {
    auto it = held.find(name);
    if (it == held.end()) return delegate.openSource(name, options);
    const auto& item = *it->second;
    if (options.expectSynced) delegate.expectSynced(std::span(&item.file, 1));
    if (options.size && options.size != item.reader->size()) {
      throw FileIOException("Source size differs from expected size: " + std::string(name));
    }
    return item.reader->source();
  }

  void listFiles(std::vector<FileInfo>& target) override { delegate.listFiles(target); }
  void listPrefix(std::string_view namePrefix, std::vector<FileInfo>& target) override {
    delegate.listPrefix(namePrefix, target);
  }
  std::shared_ptr<ChecksumReader> openChecksum(std::string_view name, bool direct = false) override {
    return delegate.openChecksum(name, direct);
  }
  void expectSynced(std::span<const FileDescriptor> files) override { delegate.expectSynced(files); }
  std::unique_ptr<File> createFile(std::string_view name) override { return delegate.createFile(name); }
  std::unique_ptr<File> createFile(std::string_view name, FileCreateOptions options) override {
    return delegate.createFile(name, std::move(options));
  }
  bool deleteFile(std::string_view name) override { return delegate.deleteFile(name); }
  void deletePrefix(std::string_view prefix) override { delegate.deletePrefix(prefix); }
  void finishFile(File& file) override { delegate.finishFile(file); }
  std::optional<PublicationVersion> publishFile(std::string_view name, std::span<const std::byte> bytes, PublishCondition condition) override {
    return delegate.publishFile(name, bytes, condition);
  }
  std::optional<std::chrono::milliseconds> publicationRetryDelay(int rounds) const noexcept override {
    return delegate.publicationRetryDelay(rounds);
  }
  std::optional<Publication> readPublished(std::string_view name) override { return delegate.readPublished(name); }

  void deleteDurably(std::span<const std::string> names) override { delegate.deleteDurably(names); }
  void sync(std::span<const std::string> names) override { delegate.sync(names); }
  void clear() override { delegate.clear(); }
  Directory& underlying() override { return delegate.underlying(); }
  void linkFile(Directory& source, std::string_view name) override { delegate.linkFile(source, name); }
  Capabilities capabilities() const override { return delegate.capabilities(); }
  uint64_t preferredMergeOutputFiles() const override { return delegate.preferredMergeOutputFiles(); }
  std::chrono::milliseconds uploadMaxAge() const override { return delegate.uploadMaxAge(); }
  void watchUploadFailures(std::function<void()> wake) override { delegate.watchUploadFailures(std::move(wake)); }
  ManifestRecovery manifestRecovery() const override { return delegate.manifestRecovery(); }
  void abandonFile(const std::string& name) override { delegate.abandonFile(name); }
  void abandonPrefix(std::string_view prefix) override { delegate.abandonPrefix(prefix); }
  void stopWrites() noexcept override { delegate.stopWrites(); }
};

}
