// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "luxir/store/OutputStream.h"

namespace luxir {

class ObjectDirectory;

class ObjectFile final : public File {
  ObjectDirectory& directory; // The directory that can finish this file.
  std::shared_ptr<StorageMemory> memory;
  StorageCharge charge; // Covers the allocated buffer through the PUT.
  std::unique_ptr<char[]> buffer;
  size_t capacity = 0;
  size_t written = 0; // Bytes before the attached stream's current window.
  uint64_t hash = 0;
  bool sealed = false;
  bool tooLarge = false; // An over-limit stream cannot publish its buffered prefix.
  bool installed = false; // The create-only PUT is confirmed.

  friend class ObjectDirectory;
  [[noreturn]] void sizeLimit();
  void grow(size_t needed);
  void flush(OutputStream& out, bool defer, size_t minCapacity) override;
  void close(OutputStream& out) override;
  void appendFile(OutputStream& out, RAMFile& in) override;
public:
  static constexpr size_t maxBytes = 8 << 20;
  ObjectFile(std::string_view name, ObjectDirectory& directory, std::shared_ptr<StorageMemory> memory);
  size_t size() override { return written; }
  uint64_t digest() const override { return hash; }
  void destructiveAppend(RAMFile& in) override;
};

} // namespace luxir
