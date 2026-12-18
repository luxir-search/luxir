// Copyright 2026 Yonik Seeley and Luxir contributors
// SPDX-License-Identifier: Apache-2.0
#include "ObjectFile.h"

namespace luxir {

ObjectFile::ObjectFile(std::string_view name, ObjectDirectory& directory, std::shared_ptr<StorageMemory> memory)
    : File(name), directory(directory), memory(std::move(memory)) {}

void ObjectFile::sizeLimit() {
  tooLarge = true;
  throw FileIOException("object output exceeds the 8 MiB limit: " + name());
}

void ObjectFile::grow(size_t needed) {
  if (needed <= capacity) return;
  auto next = std::min(maxBytes, std::max({needed, capacity * 2, (size_t)RAMFile::START_BUFFER_SIZE}));
  StorageCharge growing(memory, next);
  auto replacement = std::make_unique_for_overwrite<char[]>(next);
  if (written) memcpy(replacement.get(), buffer.get(), written);
  buffer = std::move(replacement);
  charge = std::move(growing);
  capacity = next;
}

void ObjectFile::flush(OutputStream& out, bool defer, size_t minCapacity) {
  written = out.size();
  out.flushedSize = written;
  out.start = out.pos = out.end = nullptr;
  if (defer) return;
  if (tooLarge || std::max(minCapacity, (size_t)1) > maxBytes - written) sizeLimit();
  grow(written + std::max(minCapacity, (size_t)1));
  out.start = out.pos = buffer.get() + written;
  out.end = buffer.get() + capacity;
}

void ObjectFile::close(OutputStream& out) {
  if (tooLarge) sizeLimit();
  flush(out, true, 0);
  hash = XXH3_64bits(buffer.get(), written);
  sealed = true;
}

void ObjectFile::appendFile(OutputStream& out, RAMFile& in) {
  flush(out, true, 0);
  destructiveAppend(in);
  out.flushedSize = written;
  if (written < maxBytes) flush(out, false, 0);
}

void ObjectFile::destructiveAppend(RAMFile& in) {
  if (tooLarge || in.size() > maxBytes - written) sizeLimit();
  if (!in.size()) return;
  grow(written + in.size());
  in.copyTo(buffer.get() + written);
  written += in.size();
  in.clear();
}

} // namespace luxir
