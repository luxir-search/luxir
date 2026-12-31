// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ObjectUpload.h"
#include "luxir/store/OutputStream.h"

#include <map>

namespace luxir {

struct ObjectFileWrites {
  using Active = std::multimap<std::string, std::stop_source, std::less<>>;
  std::mutex mutex;
  Active active;
  bool stopped = false; // Future files on this claim start cancelled.
  std::function<void()> wake; // Called under mutex so detaching waits for an in-flight notification.

  void cancel(std::string_view name, bool prefix) noexcept;
  void stop() noexcept;
  void notifyFailure();
};

class ObjectDirectory;

class ObjectFile final : public File {
  std::shared_ptr<ObjectStore> store; // Outlives the session, including its abort.
  std::shared_ptr<ObjectFileWrites> owner;
  std::stop_source cancellation;
  ObjectUpload upload;
  ObjectFileWrites::Active::iterator registration;
  std::unique_ptr<char[]> cursor; // Contiguous reservation when a part boundary splits a span.
  size_t cursorCapacity = 0;
  bool usingCursor = false;
  uint64_t hash = 0;
  bool sealed = false;
  bool finishAttempted = false;

  friend class ObjectDirectory;
  void accept(OutputStream& out);
  void append(std::span<const char> bytes);
  void flush(OutputStream& out, bool defer, size_t minCapacity) override;
  void close(OutputStream& out) override;
  void appendFile(OutputStream& out, RAMFile& in) override;
  void finish();
  template<class Action> void writing(Action&& action);
public:
  ObjectFile(std::string_view name, std::string_view key, std::shared_ptr<ObjectStore> store,
             std::shared_ptr<ObjectFileWrites> owner, UploadLane lane);
  ~ObjectFile() override;
  size_t size() override { return upload.size(); }
  uint64_t digest() const override { return hash; }
  size_t pendingWriteBytes() const noexcept override { return upload.tailCapacity() + cursorCapacity; }
  PendingWrite pendingWrite() const noexcept override;
  void cancelWrite() noexcept override { upload.cancel(); }
  void destructiveAppend(RAMFile& in) override;
};

} // namespace luxir
